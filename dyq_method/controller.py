"""Minimal joint precision-and-compensation controller for DyQ-VLA.

The controller has exactly two runtime states:

* two causal motion-risk ratios used to select a precision plan; and
* one signed three-dimensional rotation debt used for temporal compensation.

Every precision plan is represented by an offline, task-agnostic directional
error envelope and a measured latency.  At runtime we select the fastest plan
whose translation and rotation envelopes fit the current motion budget.  This
does not assume that aggregate error is monotone in bit-width, which is
important for the structured A2 path where cross-layer errors may cancel.

No current policy output is read before precision selection.  After inference,
a high-to-low precision transition supplies a zero-extra-forward signed probe
from the overlapping action chunks.  Translation is corrected only locally;
rotation is accumulated with the Analysis-1 retention and repaid with the
frozen half-dose treatment.  There is no phase classifier, cooldown, maximum
low-bit run, task-specific rule, or failure detector.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Iterable

import numpy as np

from analysis1.constants import ACTION_SCALES, REPLAN_STEPS
from analysis1.rotation_repayment_validation import half_treatments


EPS = 1e-12


@dataclass(frozen=True)
class DirectionalPlanProfile:
    """Offline envelope and latency for one executable precision plan."""

    prefix_bits: int
    flow_bits: int
    latency_ms: float
    translation_error_q90: float
    rotation_error_q90: float
    safe_fallback: bool = False

    @property
    def plan(self) -> tuple[int, int]:
        return (self.prefix_bits, self.flow_bits)

    def __post_init__(self) -> None:
        if self.prefix_bits not in (2, 4, 8, 16):
            raise ValueError(f"unsupported prefix bits: {self.prefix_bits}")
        if self.flow_bits not in (2, 4, 8, 16):
            raise ValueError(f"unsupported flow bits: {self.flow_bits}")
        if not np.isfinite(self.latency_ms) or self.latency_ms <= 0.0:
            raise ValueError("latency_ms must be finite and positive")
        for name, value in (
            ("translation_error_q90", self.translation_error_q90),
            ("rotation_error_q90", self.rotation_error_q90),
        ):
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")


@dataclass(frozen=True)
class DyQControllerConfig:
    """Frozen constants justified by the two causal analyses."""

    profiles: tuple[DirectionalPlanProfile, ...]
    reference_plan: tuple[int, int] = (4, 4)
    translation_deficit_threshold: float = 0.25
    angular_acceleration_threshold: float = 0.02
    rotation_retention: float = 0.967
    repay_rotation_debt: bool = True
    correct_transition_translation: bool = True

    def __post_init__(self) -> None:
        if not self.profiles:
            raise ValueError("at least one precision profile is required")
        plans = [profile.plan for profile in self.profiles]
        if len(plans) != len(set(plans)):
            raise ValueError("precision profiles must have unique plans")
        if plans.count(self.reference_plan) != 1:
            raise ValueError("reference_plan must identify exactly one profile")
        if sum(profile.safe_fallback for profile in self.profiles) != 1:
            raise ValueError("exactly one profile must be the safe fallback")
        if self.translation_deficit_threshold <= 0.0:
            raise ValueError("translation_deficit_threshold must be positive")
        if self.angular_acceleration_threshold <= 0.0:
            raise ValueError("angular_acceleration_threshold must be positive")
        if not 0.0 <= self.rotation_retention <= 1.0:
            raise ValueError("rotation_retention must be in [0,1]")
        reference = self.profile(self.reference_plan)
        if reference.translation_error_q90 <= 0.0:
            raise ValueError("reference translation envelope must be positive")
        if reference.rotation_error_q90 <= 0.0:
            raise ValueError("reference rotation envelope must be positive")

    def profile(self, plan: tuple[int, int]) -> DirectionalPlanProfile:
        selected = [profile for profile in self.profiles if profile.plan == plan]
        if len(selected) != 1:
            raise KeyError(f"unknown precision plan: {plan}")
        return selected[0]


class DyQController:
    """Causal direction-aware precision selector with rotation-debt repayment."""

    def __init__(self, config: DyQControllerConfig) -> None:
        self.config = config
        self.previous_state: np.ndarray | None = None
        self.previous_actions: np.ndarray | None = None
        self.previous_plan: tuple[int, int] | None = None
        self.free_translation_gain = 0.0
        self.rotation_debt = np.zeros(3, dtype=np.float64)
        self.held_rotation_probe = np.zeros(3, dtype=np.float64)
        self.held_probe_plan: tuple[int, int] | None = None
        self._pending_plan: tuple[int, int] | None = None
        self._pending_state: np.ndarray | None = None
        self.last_translation_risk = float("inf")
        self.last_rotation_risk = float("inf")
        self.last_plan_violation: dict[tuple[int, int], float] = {}

    @property
    def fallback(self) -> DirectionalPlanProfile:
        return next(profile for profile in self.config.profiles if profile.safe_fallback)

    def _motion_risks(self, state: np.ndarray) -> tuple[float, float]:
        if self.previous_state is None or self.previous_actions is None:
            return float("inf"), float("inf")

        commanded = np.sum(self.previous_actions[:REPLAN_STEPS, :3], axis=0)
        realized = state[:3] - self.previous_state[:3]
        gain = float(
            np.dot(realized, commanded)
            / (float(np.dot(commanded, commanded)) + EPS)
        )
        self.free_translation_gain = max(self.free_translation_gain, gain, EPS)
        deficit = max(0.0, 1.0 - gain / (self.free_translation_gain + EPS))

        rotation_tail = self.previous_actions[
            REPLAN_STEPS : 2 * REPLAN_STEPS, 3:6
        ]
        angular_acceleration = float(
            np.mean(np.linalg.norm(np.diff(rotation_tail, axis=0), axis=1))
        )
        return (
            deficit / self.config.translation_deficit_threshold,
            angular_acceleration / self.config.angular_acceleration_threshold,
        )

    def _violation(
        self,
        profile: DirectionalPlanProfile,
        translation_risk: float,
        rotation_risk: float,
    ) -> float:
        reference = self.config.profile(self.config.reference_plan)
        # Analysis 1 and Analysis 2 meet in the same budget inequality.  The
        # signed state is collapsed to a per-action rotation RMS only here;
        # its vector form is retained for direction and cancellation.
        rotation_debt_rms = float(
            np.linalg.norm(self.rotation_debt)
            / np.sqrt(REPLAN_STEPS * 3.0)
        )
        return max(
            translation_risk
            * profile.translation_error_q90
            / reference.translation_error_q90,
            rotation_risk
            * (profile.rotation_error_q90 + rotation_debt_rms)
            / reference.rotation_error_q90,
        )

    def select_before_forward(
        self, current_state: np.ndarray
    ) -> tuple[tuple[int, int], float]:
        """Choose the fastest directionally feasible plan before inference."""

        if self._pending_plan is not None:
            raise RuntimeError("observe_after_forward is required before selecting again")
        state = np.asarray(current_state, dtype=np.float64)
        if state.shape != (8,) or not np.isfinite(state).all():
            raise ValueError(f"current_state must be finite [8], got {state.shape}")

        translation_risk, rotation_risk = self._motion_risks(state)
        self.last_translation_risk = translation_risk
        self.last_rotation_risk = rotation_risk
        self.last_plan_violation = {
            profile.plan: self._violation(profile, translation_risk, rotation_risk)
            for profile in self.config.profiles
        }
        feasible = [
            profile
            for profile in self.config.profiles
            if self.last_plan_violation[profile.plan] <= 1.0
        ]
        selected = min(feasible, key=lambda item: item.latency_ms) if feasible else self.fallback
        self._pending_plan = selected.plan
        self._pending_state = state.copy()
        return selected.plan, float(self.last_plan_violation[selected.plan])

    def _is_measured_low_transition(self, plan: tuple[int, int]) -> bool:
        if self.previous_plan is None:
            return False
        previous = self.config.profile(self.previous_plan)
        current = self.config.profile(plan)
        no_better_direction = (
            previous.translation_error_q90 <= current.translation_error_q90
            and previous.rotation_error_q90 <= current.rotation_error_q90
        )
        strictly_worse_direction = (
            previous.translation_error_q90 < current.translation_error_q90
            or previous.rotation_error_q90 < current.rotation_error_q90
        )
        return no_better_direction and strictly_worse_direction

    @staticmethod
    def _collapsed_realized_rotation(
        base: np.ndarray, treated: np.ndarray
    ) -> np.ndarray:
        baseline = np.clip(base[:REPLAN_STEPS, 3:6], -1.0, 1.0)
        actual = np.clip(treated[:REPLAN_STEPS, 3:6], -1.0, 1.0)
        return np.sum((actual - baseline) / ACTION_SCALES[None, 3:6], axis=0)

    def observe_after_forward(
        self, plan: tuple[int, int], actions: np.ndarray
    ) -> tuple[np.ndarray, dict[str, object]]:
        """Update the sole temporal state and apply causal compensation."""

        selected = (int(plan[0]), int(plan[1]))
        if self._pending_plan != selected or self._pending_state is None:
            raise RuntimeError(
                f"observed plan {selected} does not match pending {self._pending_plan}"
            )
        raw = np.asarray(actions, dtype=np.float32)
        if raw.shape != (10, 7) or not np.isfinite(raw).all():
            raise ValueError(f"actions must be finite [10,7], got {raw.shape}")

        executed = raw.copy()
        debt_before = self.config.rotation_retention * self.rotation_debt
        transition = bool(
            self.previous_actions is not None
            and self._is_measured_low_transition(selected)
        )
        rotation_probe = np.zeros(3, dtype=np.float64)
        current_rotation_revision = np.zeros(3, dtype=np.float64)
        injected_rotation_probe = np.zeros(3, dtype=np.float64)
        translation_dose = 0.0
        if self.previous_actions is not None:
            assert self.previous_actions is not None
            revision = raw[:REPLAN_STEPS, :6].astype(np.float64) - self.previous_actions[
                REPLAN_STEPS : 2 * REPLAN_STEPS, :6
            ]
            normalized = revision / ACTION_SCALES[None, :]
            current_rotation_revision = np.sum(normalized[:, 3:6], axis=0)
        if transition:
            rotation_probe = current_rotation_revision.copy()
            self.held_rotation_probe = rotation_probe.copy()
            self.held_probe_plan = selected
            if self.config.correct_transition_translation:
                executed[:REPLAN_STEPS, :3] = self.previous_actions[
                    REPLAN_STEPS : 2 * REPLAN_STEPS, :3
                ]
                realized_translation = (
                    executed[:REPLAN_STEPS, :3].astype(np.float64)
                    - raw[:REPLAN_STEPS, :3].astype(np.float64)
                ) / ACTION_SCALES[None, :3]
                translation_dose = float(
                    np.sqrt(np.mean(np.square(realized_translation)))
                )

        rotation_dose = 0.0
        rotation_capacity = float("nan")
        selected_profile = self.config.profile(selected)
        if not selected_profile.safe_fallback and self.held_probe_plan is not None:
            probe_profile = self.config.profile(self.held_probe_plan)
            scale = (
                selected_profile.rotation_error_q90
                / max(probe_profile.rotation_error_q90, EPS)
            )
            injected_rotation_probe = scale * self.held_rotation_probe
            debt_before = debt_before + injected_rotation_probe
        # Precision and compensation answer different temporal questions.
        # Repayment is not tied to the single P8F8 fallback, but it does need
        # a directionally reliable action.  The criterion below introduces no
        # phase or task threshold: a profile may repay history iff its frozen
        # translation and rotation envelopes both strictly dominate the
        # reference low-precision profile.  With the current calibration this
        # admits P8F4/P8F8 and rejects the noisier P2F4/P4F4 paths.  The
        # intermediate plan repays only when the current overlap revision has
        # positive signed work on the debt; the safe fallback remains able to
        # repay unconditionally.  This is the Analysis-1 stale-compensation
        # guard, not a task/phase heuristic.
        reference_profile = self.config.profile(self.config.reference_plan)
        repayment_capable = (
            selected_profile.translation_error_q90
            < reference_profile.translation_error_q90
            and selected_profile.rotation_error_q90
            < reference_profile.rotation_error_q90
        )
        signed_repayment_work = float(
            np.dot(debt_before, current_rotation_revision)
        )
        repayment_supported = bool(
            selected_profile.safe_fallback or signed_repayment_work > 0.0
        )
        if (
            self.config.repay_rotation_debt
            and repayment_capable
            and repayment_supported
            and np.linalg.norm(debt_before) > EPS
        ):
            corrected, _, rotation_dose, rotation_capacity = half_treatments(
                executed, debt_before
            )
            realized = self._collapsed_realized_rotation(executed, corrected)
            executed = corrected
            self.rotation_debt = debt_before + realized
        else:
            self.rotation_debt = debt_before

        diagnostics: dict[str, object] = {
            "risk": float(self.last_plan_violation[selected]),
            "translation_risk": float(self.last_translation_risk),
            "rotation_risk": float(self.last_rotation_risk),
            "rotation_debt_rms": float(
                np.linalg.norm(self.rotation_debt)
                / np.sqrt(REPLAN_STEPS * 3.0)
            ),
            "plan_violation": {
                f"P{prefix}F{flow}": float(value)
                for (prefix, flow), value in self.last_plan_violation.items()
            },
            "transition": transition,
            "rotation_probe": rotation_probe.copy(),
            "current_rotation_revision": current_rotation_revision.copy(),
            "signed_repayment_work": signed_repayment_work,
            "repayment_supported": repayment_supported,
            "injected_rotation_probe": injected_rotation_probe.copy(),
            "rotation_debt": self.rotation_debt.copy(),
            "rotation_dose": float(rotation_dose),
            "rotation_capacity": float(rotation_capacity),
            "local_correction_dose": float(translation_dose),
        }
        self.previous_state = self._pending_state
        self.previous_actions = np.asarray(executed, dtype=np.float64)
        self.previous_plan = selected
        self._pending_plan = None
        self._pending_state = None
        return np.asarray(executed, dtype=np.float32), diagnostics


def profiles_from_iterable(
    profiles: Iterable[DirectionalPlanProfile],
) -> tuple[DirectionalPlanProfile, ...]:
    """Small manifest-loader helper that also freezes iteration order."""

    return tuple(profiles)


def load_controller_config(path: str | Path) -> DyQControllerConfig:
    """Load the frozen task-agnostic calibration manifest."""

    source = Path(path)
    payload = json.loads(source.read_text(encoding="utf-8"))
    if payload.get("schema") != "dyq-clean-controller-profile-v1":
        raise ValueError(f"unsupported DyQ profile schema: {source}")
    profiles = tuple(
        DirectionalPlanProfile(
            prefix_bits=int(row["prefix_bits"]),
            flow_bits=int(row["flow_bits"]),
            latency_ms=float(row["latency_ms"]),
            translation_error_q90=float(row["translation_error_q90"]),
            rotation_error_q90=float(row["rotation_error_q90"]),
            safe_fallback=bool(row.get("safe_fallback", False)),
        )
        for row in payload["profiles"]
    )
    constants = payload.get("constants", {})
    return DyQControllerConfig(
        profiles=profiles,
        reference_plan=tuple(int(value) for value in payload["reference_plan"]),
        translation_deficit_threshold=float(
            constants.get("translation_deficit_threshold", 0.25)
        ),
        angular_acceleration_threshold=float(
            constants.get("angular_acceleration_threshold", 0.02)
        ),
        rotation_retention=float(constants.get("rotation_retention", 0.967)),
        repay_rotation_debt=bool(constants.get("repay_rotation_debt", True)),
        correct_transition_translation=bool(
            constants.get("correct_transition_translation", True)
        ),
    )
