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
the configured causal signal may come from overlapping action chunks, an
internal QDQ residual, or a precision-plan-specific action observer.  The
observer path can correct a calibrated, confidence-bounded rotation residual
in the same control step while retaining a separate conservative uncertainty
budget for scheduling.  Legacy retained-debt repayment remains independently
configurable.  There is no task-specific rule or failure detector.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Iterable

import numpy as np

from .constants import ACTION_SCALES, REPLAN_STEPS
from .repayment import half_treatments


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
class InitialKinematicGate:
    """Frozen task-agnostic gate for the history-free first request."""

    feature: str
    center: tuple[float, ...]
    scale: tuple[float, ...]
    threshold: float
    low_score_plan: tuple[int, int]
    high_score_plan: tuple[int, int]

    def __post_init__(self) -> None:
        if self.feature != "kinematic_home_distance":
            raise ValueError(
                "initial kinematic gate only supports kinematic_home_distance"
            )
        center = np.asarray(self.center, dtype=np.float64)
        scale = np.asarray(self.scale, dtype=np.float64)
        if center.shape != (6,) or scale.shape != (6,):
            raise ValueError("initial gate center and scale must contain 6 values")
        if not np.isfinite(center).all() or not np.isfinite(scale).all():
            raise ValueError("initial gate center and scale must be finite")
        if np.any(scale <= 0.0):
            raise ValueError("initial gate scale must be positive")
        if not np.isfinite(self.threshold) or self.threshold < 0.0:
            raise ValueError("initial gate threshold must be finite and non-negative")
        if self.low_score_plan == self.high_score_plan:
            raise ValueError("initial gate plans must differ")

    def score(self, state: np.ndarray) -> float:
        value = np.asarray(state, dtype=np.float64)
        center = np.asarray(self.center, dtype=np.float64)
        scale = np.asarray(self.scale, dtype=np.float64)
        return float(np.linalg.norm((value[:6] - center) / scale))

    def select(self, state: np.ndarray) -> tuple[tuple[int, int], float]:
        score = self.score(state)
        plan = (
            self.low_score_plan
            if score <= self.threshold
            else self.high_score_plan
        )
        return plan, score


@dataclass(frozen=True)
class PlanActionChunkObserver:
    """One precision-plan-specific causal rotation residual observer."""

    prefix_bits: int
    flow_bits: int
    matrix: tuple[tuple[float, ...], ...]
    bias: tuple[float, ...]

    @property
    def plan(self) -> tuple[int, int]:
        return (self.prefix_bits, self.flow_bits)

    def __post_init__(self) -> None:
        expected = REPLAN_STEPS * 3
        matrix = np.asarray(self.matrix, dtype=np.float64)
        bias = np.asarray(self.bias, dtype=np.float64)
        if matrix.shape != (expected, expected) or not np.isfinite(matrix).all():
            raise ValueError("plan chunk observer matrix must be finite [15,15]")
        if bias.shape != (expected,) or not np.isfinite(bias).all():
            raise ValueError("plan chunk observer bias must be finite [15]")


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
    transition_translation_fraction: float = 1.0
    transition_translation_gate: str = "measured_low_transition"
    compensation_signal: str = "overlap"
    compensation_gate: str = "joint"
    rotation_probe_scale: float = 1.0
    rotation_residual_matrix: (
        tuple[tuple[float, float, float], ...] | None
    ) = None
    rotation_action_observer_matrix: (
        tuple[tuple[float, float, float], ...] | None
    ) = None
    rotation_action_observer_bias: tuple[float, float, float] | None = None
    rotation_action_chunk_observer_matrix: (
        tuple[tuple[float, ...], ...] | None
    ) = None
    rotation_action_chunk_observer_bias: tuple[float, ...] | None = None
    rotation_action_chunk_observers: tuple[PlanActionChunkObserver, ...] = ()
    reverse_rotation_compensation: bool = False
    selection_policy: str = "feasible"
    infeasible_selection_policy: str = "fallback"
    infeasible_latency_weight_per_ms: float = 0.0
    periodic_plans: tuple[tuple[int, int], ...] = ()
    periodic_override_threshold: float = 1.0
    selection_enter_threshold: float = 1.0
    selection_exit_threshold: float = 1.0
    minimum_plan_dwell_replans: int = 0
    maximum_reference_run_replans: int = 0
    initial_plan: tuple[int, int] | None = None
    initial_kinematic_gate: InitialKinematicGate | None = None
    rotation_debt_nrmse_cap: float = float("inf")
    history_budget_compensation: bool = True
    budget_aggregation: str = "directional_max"
    budget_scalar_threshold: float = 1.0
    correction_reduces_history_budget: bool = True
    repayment_fraction: float = 0.5
    repayment_max_nrmse: float = float("inf")
    repayment_min_alignment: float = -1.0
    repayment_gain_policy: str = "constant"
    residual_consistency_min_alignment: float = -1.0
    repayment_min_consistent_residuals: int = 1
    reset_debt_on_residual_misalignment: bool = False
    repayment_max_translation_risk: float = float("inf")
    repayment_min_debt_nrmse: float = 0.0
    same_step_correction_fraction: float = 0.0
    same_step_correction_max_nrmse: float = float("inf")
    same_step_correction_skip_above_nrmse: float = float("inf")
    same_step_correction_gain_policy: str = "constant"
    same_step_correction_direction: str = "subtract_proxy"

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
        if self.budget_aggregation not in ("directional_max", "scalar_l2"):
            raise ValueError(
                "budget_aggregation must be 'directional_max' or 'scalar_l2'"
            )
        if (
            not np.isfinite(self.budget_scalar_threshold)
            or self.budget_scalar_threshold <= 0.0
        ):
            raise ValueError("budget_scalar_threshold must be finite and positive")
        if (
            not np.isfinite(self.transition_translation_fraction)
            or not 0.0 <= self.transition_translation_fraction <= 1.0
        ):
            raise ValueError("transition_translation_fraction must be in [0,1]")
        if self.transition_translation_gate not in (
            "measured_low_transition",
            "rotation_upgrade",
        ):
            raise ValueError(
                "transition_translation_gate must be 'measured_low_transition' "
                "or 'rotation_upgrade'"
            )
        if self.compensation_signal not in (
            "overlap",
            "internal_qdq",
            "action_observer",
        ):
            raise ValueError(
                "compensation_signal must be 'overlap', 'internal_qdq', or "
                "'action_observer'"
            )
        if self.compensation_gate not in ("joint", "rotation"):
            raise ValueError("compensation_gate must be 'joint' or 'rotation'")
        if not np.isfinite(self.rotation_probe_scale) or self.rotation_probe_scale <= 0.0:
            raise ValueError("rotation_probe_scale must be finite and positive")
        if self.rotation_residual_matrix is not None:
            rotation_residual_matrix = np.asarray(
                self.rotation_residual_matrix, dtype=np.float64
            )
            if (
                rotation_residual_matrix.shape != (3, 3)
                or not np.isfinite(rotation_residual_matrix).all()
            ):
                raise ValueError(
                    "rotation_residual_matrix must be finite [3,3]"
                )
        observer_matrix = self.rotation_action_observer_matrix
        observer_bias = self.rotation_action_observer_bias
        if (observer_matrix is None) != (observer_bias is None):
            raise ValueError(
                "rotation_action_observer_matrix and bias must be provided together"
            )
        if observer_matrix is not None and observer_bias is not None:
            matrix = np.asarray(observer_matrix, dtype=np.float64)
            bias = np.asarray(observer_bias, dtype=np.float64)
            if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
                raise ValueError(
                    "rotation_action_observer_matrix must be finite [3,3]"
                )
            if bias.shape != (3,) or not np.isfinite(bias).all():
                raise ValueError(
                    "rotation_action_observer_bias must be finite [3]"
                )
        if (
            self.compensation_signal == "action_observer"
            and observer_matrix is None
            and not self.rotation_action_chunk_observers
        ):
            raise ValueError(
                "action_observer compensation requires a collapsed or chunk observer"
            )
        chunk_matrix = self.rotation_action_chunk_observer_matrix
        chunk_bias = self.rotation_action_chunk_observer_bias
        if (chunk_matrix is None) != (chunk_bias is None):
            raise ValueError(
                "rotation_action_chunk_observer_matrix and bias must be provided together"
            )
        if chunk_matrix is not None and chunk_bias is not None:
            matrix = np.asarray(chunk_matrix, dtype=np.float64)
            bias = np.asarray(chunk_bias, dtype=np.float64)
            expected = REPLAN_STEPS * 3
            if matrix.shape != (expected, expected) or not np.isfinite(matrix).all():
                raise ValueError(
                    "rotation_action_chunk_observer_matrix must be finite [15,15]"
                )
            if bias.shape != (expected,) or not np.isfinite(bias).all():
                raise ValueError(
                    "rotation_action_chunk_observer_bias must be finite [15]"
                )
        observer_plans = [
            observer.plan for observer in self.rotation_action_chunk_observers
        ]
        if len(observer_plans) != len(set(observer_plans)):
            raise ValueError("plan chunk observers must have unique plans")
        available_plans = set(plans)
        unknown_observer_plans = set(observer_plans) - available_plans
        if unknown_observer_plans:
            raise ValueError(
                "plan chunk observers reference unavailable plans: "
                f"{sorted(unknown_observer_plans)}"
            )
        if self.selection_policy not in (
            "feasible",
            "hysteretic_feasible",
            "periodic",
            "periodic_risk_override",
            "regularized_objective",
        ):
            raise ValueError(
                "selection_policy must be 'feasible', 'hysteretic_feasible', "
                "'periodic', 'periodic_risk_override', or "
                "'regularized_objective'"
            )
        if self.infeasible_selection_policy not in (
            "fallback",
            "regularized_min_violation",
        ):
            raise ValueError(
                "infeasible_selection_policy must be 'fallback' or "
                "'regularized_min_violation'"
            )
        if (
            not np.isfinite(self.infeasible_latency_weight_per_ms)
            or self.infeasible_latency_weight_per_ms < 0.0
        ):
            raise ValueError(
                "infeasible_latency_weight_per_ms must be finite and non-negative"
            )
        if (
            self.selection_policy in ("periodic", "periodic_risk_override")
            and not self.periodic_plans
        ):
            raise ValueError("periodic selection requires periodic_plans")
        if self.selection_policy in ("feasible", "hysteretic_feasible") and self.periodic_plans:
            raise ValueError(
                "periodic_plans must be empty for feasible selection"
            )
        for plan in self.periodic_plans:
            self.profile(plan)
        if (
            not np.isfinite(self.periodic_override_threshold)
            or self.periodic_override_threshold <= 0.0
        ):
            raise ValueError(
                "periodic_override_threshold must be finite and positive"
            )
        if (
            not np.isfinite(self.selection_enter_threshold)
            or self.selection_enter_threshold <= 0.0
        ):
            raise ValueError("selection_enter_threshold must be finite and positive")
        if (
            not np.isfinite(self.selection_exit_threshold)
            or self.selection_exit_threshold < self.selection_enter_threshold
        ):
            raise ValueError(
                "selection_exit_threshold must be finite and no smaller than "
                "selection_enter_threshold"
            )
        if self.minimum_plan_dwell_replans < 0:
            raise ValueError("minimum_plan_dwell_replans must be non-negative")
        if self.maximum_reference_run_replans < 0:
            raise ValueError("maximum_reference_run_replans must be non-negative")
        if (
            np.isnan(self.rotation_debt_nrmse_cap)
            or self.rotation_debt_nrmse_cap <= 0.0
        ):
            raise ValueError("rotation_debt_nrmse_cap must be positive")
        if (
            not np.isfinite(self.repayment_fraction)
            or not 0.0 <= self.repayment_fraction <= 0.5
        ):
            raise ValueError("repayment_fraction must be in [0, 0.5]")
        if np.isnan(self.repayment_max_nrmse) or self.repayment_max_nrmse <= 0.0:
            raise ValueError("repayment_max_nrmse must be positive")
        if (
            not np.isfinite(self.repayment_min_alignment)
            or not -1.0 <= self.repayment_min_alignment <= 1.0
        ):
            raise ValueError("repayment_min_alignment must be in [-1, 1]")
        if self.repayment_gain_policy not in ("constant", "positive_alignment"):
            raise ValueError(
                "repayment_gain_policy must be 'constant' or 'positive_alignment'"
            )
        if (
            not np.isfinite(self.residual_consistency_min_alignment)
            or not -1.0 <= self.residual_consistency_min_alignment <= 1.0
        ):
            raise ValueError(
                "residual_consistency_min_alignment must be in [-1, 1]"
            )
        if self.repayment_min_consistent_residuals < 1:
            raise ValueError(
                "repayment_min_consistent_residuals must be at least one"
            )
        if (
            np.isnan(self.repayment_max_translation_risk)
            or self.repayment_max_translation_risk < 0.0
        ):
            raise ValueError(
                "repayment_max_translation_risk must be non-negative"
            )
        if (
            not np.isfinite(self.repayment_min_debt_nrmse)
            or self.repayment_min_debt_nrmse < 0.0
        ):
            raise ValueError(
                "repayment_min_debt_nrmse must be finite and non-negative"
            )
        if (
            not np.isfinite(self.same_step_correction_fraction)
            or not 0.0 <= self.same_step_correction_fraction <= 1.0
        ):
            raise ValueError("same_step_correction_fraction must be in [0, 1]")
        if (
            np.isnan(self.same_step_correction_max_nrmse)
            or self.same_step_correction_max_nrmse <= 0.0
        ):
            raise ValueError("same_step_correction_max_nrmse must be positive")
        if (
            np.isnan(self.same_step_correction_skip_above_nrmse)
            or self.same_step_correction_skip_above_nrmse <= 0.0
        ):
            raise ValueError(
                "same_step_correction_skip_above_nrmse must be positive"
            )
        if (
            self.same_step_correction_fraction > 0.0
            and self.compensation_signal not in ("internal_qdq", "action_observer")
        ):
            raise ValueError(
                "same-step correction requires an internal or action observer signal"
            )
        if (
            self.same_step_correction_fraction > 0.0
            and self.compensation_signal == "action_observer"
            and self.rotation_action_chunk_observer_matrix is None
            and not self.rotation_action_chunk_observers
        ):
            raise ValueError(
                "same-step action_observer correction requires its chunk observer"
            )
        if self.same_step_correction_gain_policy not in (
            "constant",
            "history_alignment",
        ):
            raise ValueError(
                "same_step_correction_gain_policy must be 'constant' or "
                "'history_alignment'"
            )
        if self.same_step_correction_direction not in (
            "subtract_proxy",
            "add_proxy",
        ):
            raise ValueError(
                "same_step_correction_direction must be 'subtract_proxy' or "
                "'add_proxy'"
            )
        if self.initial_plan is not None:
            self.profile(self.initial_plan)
        if self.initial_kinematic_gate is not None:
            if self.initial_plan is not None:
                raise ValueError(
                    "initial_plan and initial_kinematic_gate are mutually exclusive"
                )
            self.profile(self.initial_kinematic_gate.low_score_plan)
            self.profile(self.initial_kinematic_gate.high_score_plan)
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
        self.rotation_budget_debt = np.zeros(3, dtype=np.float64)
        self.consistent_residual_streak = 0
        self.held_rotation_probe = np.zeros(3, dtype=np.float64)
        self.held_probe_plan: tuple[int, int] | None = None
        self._pending_plan: tuple[int, int] | None = None
        self._pending_state: np.ndarray | None = None
        self.last_translation_risk = float("inf")
        self.last_rotation_risk = float("inf")
        self.last_plan_violation: dict[tuple[int, int], float] = {}
        self.replan_index = 0
        self.plan_dwell_replans = 0
        self.reference_run_replans = 0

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
        rotation_debt_rms = (
            float(
                np.linalg.norm(
                    self.rotation_debt
                    if self.config.correction_reduces_history_budget
                    else self.rotation_budget_debt
                )
                / np.sqrt(REPLAN_STEPS * 3.0)
            )
            if self.config.history_budget_compensation
            else 0.0
        )
        translation_violation = (
            translation_risk
            * profile.translation_error_q90
            / reference.translation_error_q90
        )
        rotation_violation = (
            rotation_risk
            * (profile.rotation_error_q90 + rotation_debt_rms)
            / reference.rotation_error_q90
        )
        if self.config.budget_aggregation == "scalar_l2":
            combined = math.sqrt(
                0.5
                * (
                    translation_violation * translation_violation
                    + rotation_violation * rotation_violation
                )
            )
        else:
            combined = max(translation_violation, rotation_violation)
        return combined / self.config.budget_scalar_threshold

    def _hysteretic_selection(self) -> DirectionalPlanProfile:
        """Retain the current plan, entering faster plans only with margin."""

        if self.previous_plan is None:
            return self.fallback
        current = self.config.profile(self.previous_plan)
        current_violation = self.last_plan_violation[current.plan]
        reference_run_exhausted = bool(
            current.plan == self.config.reference_plan
            and self.config.maximum_reference_run_replans > 0
            and self.reference_run_replans
            >= self.config.maximum_reference_run_replans
        )
        if reference_run_exhausted:
            return self.fallback
        if current_violation > self.config.selection_exit_threshold:
            feasible_upgrades = [
                profile
                for profile in self.config.profiles
                if profile.plan != current.plan
                and profile.prefix_bits >= current.prefix_bits
                and profile.flow_bits >= current.flow_bits
                and self.last_plan_violation[profile.plan] <= 1.0
            ]
            return (
                min(feasible_upgrades, key=lambda item: item.latency_ms)
                if feasible_upgrades
                else self.fallback
            )
        if self.plan_dwell_replans < self.config.minimum_plan_dwell_replans:
            return current
        faster_with_margin = [
            profile
            for profile in self.config.profiles
            if profile.latency_ms < current.latency_ms - EPS
            and self.last_plan_violation[profile.plan]
            <= self.config.selection_enter_threshold
        ]
        return (
            min(faster_with_margin, key=lambda item: item.latency_ms)
            if faster_with_margin
            else current
        )

    def _infeasible_selection(self) -> DirectionalPlanProfile:
        if self.config.infeasible_selection_policy == "fallback":
            return self.fallback
        return self._regularized_selection()

    def _regularized_selection(self) -> DirectionalPlanProfile:
        fastest_latency = min(profile.latency_ms for profile in self.config.profiles)
        weight = self.config.infeasible_latency_weight_per_ms
        return min(
            self.config.profiles,
            key=lambda profile: (
                self.last_plan_violation[profile.plan]
                + weight * (profile.latency_ms - fastest_latency),
                profile.latency_ms,
            ),
        )

    @staticmethod
    def _debt_nrmse(debt: np.ndarray) -> float:
        return float(
            np.linalg.norm(np.asarray(debt, dtype=np.float64))
            / (REPLAN_STEPS * math.sqrt(6.0))
        )

    def _clip_rotation_debt(self, debt: np.ndarray) -> tuple[np.ndarray, bool]:
        value = np.asarray(debt, dtype=np.float64)
        norm = float(np.linalg.norm(value))
        cap = (
            self.config.rotation_debt_nrmse_cap
            * REPLAN_STEPS
            * math.sqrt(6.0)
        )
        if norm <= cap or norm <= EPS:
            return value.copy(), False
        return value * (cap / norm), True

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
        initial_gate_score: float | None = None
        if (
            self.previous_state is None
            and self.config.initial_kinematic_gate is not None
        ):
            initial_plan, initial_gate_score = (
                self.config.initial_kinematic_gate.select(state)
            )
            selected = self.config.profile(initial_plan)
        elif self.previous_state is None and self.config.initial_plan is not None:
            selected = self.config.profile(self.config.initial_plan)
        elif (
            self.previous_state is None
            and self.config.selection_policy == "regularized_objective"
        ):
            selected = self.fallback
        elif self.config.selection_policy == "periodic":
            periodic_plan = self.config.periodic_plans[
                self.replan_index % len(self.config.periodic_plans)
            ]
            selected = self.config.profile(periodic_plan)
        elif self.config.selection_policy == "periodic_risk_override":
            periodic_plan = self.config.periodic_plans[
                self.replan_index % len(self.config.periodic_plans)
            ]
            periodic_profile = self.config.profile(periodic_plan)
            if (
                self.previous_state is None
                or self.last_plan_violation[periodic_plan]
                <= self.config.periodic_override_threshold
            ):
                selected = periodic_profile
            else:
                feasible_upgrades = [
                    profile
                    for profile in self.config.profiles
                    if profile.prefix_bits >= periodic_profile.prefix_bits
                    and profile.flow_bits >= periodic_profile.flow_bits
                    and self.last_plan_violation[profile.plan] <= 1.0
                ]
                selected = (
                    min(feasible_upgrades, key=lambda item: item.latency_ms)
                    if feasible_upgrades
                    else self.fallback
                )
        elif self.config.selection_policy == "hysteretic_feasible":
            selected = self._hysteretic_selection()
        elif self.config.selection_policy == "regularized_objective":
            selected = self._regularized_selection()
        else:
            feasible = [
                profile
                for profile in self.config.profiles
                if self.last_plan_violation[profile.plan] <= 1.0
            ]
            selected = (
                min(feasible, key=lambda item: item.latency_ms)
                if feasible
                else self._infeasible_selection()
            )
        self._pending_plan = selected.plan
        self._pending_state = state.copy()
        score = (
            initial_gate_score
            if initial_gate_score is not None
            else float(self.last_plan_violation[selected.plan])
        )
        return selected.plan, score

    def _is_measured_low_transition(self, plan: tuple[int, int]) -> bool:
        if self.previous_plan is None:
            return False
        previous = self.config.profile(self.previous_plan)
        current = self.config.profile(plan)
        if self.config.compensation_gate == "rotation":
            return bool(
                previous.safe_fallback
                and current.plan == self.config.reference_plan
                and previous.rotation_error_q90 < current.rotation_error_q90
            )
        no_better_direction = (
            previous.translation_error_q90 <= current.translation_error_q90
            and previous.rotation_error_q90 <= current.rotation_error_q90
        )
        strictly_worse_direction = (
            previous.translation_error_q90 < current.translation_error_q90
            or previous.rotation_error_q90 < current.rotation_error_q90
        )
        return no_better_direction and strictly_worse_direction

    def _is_rotation_upgrade(self, plan: tuple[int, int]) -> bool:
        """Whether the new plan trades translation accuracy for rotation accuracy."""

        if self.previous_plan is None:
            return False
        previous = self.config.profile(self.previous_plan)
        current = self.config.profile(plan)
        return bool(
            current.rotation_error_q90 < previous.rotation_error_q90 - EPS
            and current.translation_error_q90
            > previous.translation_error_q90 + EPS
        )

    @staticmethod
    def _collapsed_realized_rotation(
        base: np.ndarray, treated: np.ndarray
    ) -> np.ndarray:
        baseline = np.clip(base[:REPLAN_STEPS, 3:6], -1.0, 1.0)
        actual = np.clip(treated[:REPLAN_STEPS, 3:6], -1.0, 1.0)
        return np.sum((actual - baseline) / ACTION_SCALES[None, 3:6], axis=0)

    def observe_after_forward(
        self,
        plan: tuple[int, int],
        actions: np.ndarray,
        rotation_residual: np.ndarray | None = None,
        action_residual_chunk: np.ndarray | None = None,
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
        debt_signal_enabled = self.config.compensation_signal in (
            "internal_qdq",
            "action_observer",
        )
        internal_rotation_residual = np.zeros(3, dtype=np.float64)
        internal_rotation_chunk = np.zeros((REPLAN_STEPS, 3), dtype=np.float64)
        action_observer_input = np.zeros(3, dtype=np.float64)
        action_chunk_observer_input = np.zeros(
            (REPLAN_STEPS, 3), dtype=np.float64
        )
        if self.config.compensation_signal == "internal_qdq":
            if rotation_residual is None:
                raise ValueError(
                    "internal_qdq compensation requires a rotation_residual"
                )
            internal_rotation_residual = np.asarray(
                rotation_residual, dtype=np.float64
            )
            if (
                internal_rotation_residual.shape != (3,)
                or not np.isfinite(internal_rotation_residual).all()
            ):
                raise ValueError(
                    "rotation_residual must be finite [3], got "
                    f"{internal_rotation_residual.shape}"
                )
            if action_residual_chunk is not None:
                internal_rotation_chunk = np.asarray(
                    action_residual_chunk, dtype=np.float64
                )
                if (
                    internal_rotation_chunk.shape != (REPLAN_STEPS, 3)
                    or not np.isfinite(internal_rotation_chunk).all()
                ):
                    raise ValueError(
                        "action_residual_chunk must be finite [5,3], got "
                        f"{internal_rotation_chunk.shape}"
                    )
            elif self.config.same_step_correction_fraction > 0.0:
                raise ValueError(
                    "same-step correction requires action_residual_chunk"
                )
        elif self.config.compensation_signal == "action_observer":
            action_observer_input = np.sum(
                np.clip(
                    raw[:REPLAN_STEPS, 3:6].astype(np.float64), -1.0, 1.0
                )
                / ACTION_SCALES[None, 3:6],
                axis=0,
            )
            if self.config.rotation_action_observer_matrix is not None:
                assert self.config.rotation_action_observer_bias is not None
                internal_rotation_residual = (
                    np.asarray(
                        self.config.rotation_action_observer_matrix,
                        dtype=np.float64,
                    )
                    @ action_observer_input
                    + np.asarray(
                        self.config.rotation_action_observer_bias,
                        dtype=np.float64,
                    )
                )
            chunk_matrix = self.config.rotation_action_chunk_observer_matrix
            chunk_bias = self.config.rotation_action_chunk_observer_bias
            if self.config.rotation_action_chunk_observers:
                chunk_matrix = None
                chunk_bias = None
                for observer in self.config.rotation_action_chunk_observers:
                    if observer.plan == selected:
                        chunk_matrix = observer.matrix
                        chunk_bias = observer.bias
                        break
            if chunk_matrix is not None:
                assert chunk_bias is not None
                action_chunk_observer_input = (
                    np.clip(
                        raw[:REPLAN_STEPS, 3:6].astype(np.float64),
                        -1.0,
                        1.0,
                    )
                    / ACTION_SCALES[None, 3:6]
                )
                flat_chunk = (
                    np.asarray(
                        chunk_matrix,
                        dtype=np.float64,
                    )
                    @ action_chunk_observer_input.reshape(-1)
                    + np.asarray(
                        chunk_bias,
                        dtype=np.float64,
                    )
                )
                internal_rotation_chunk = flat_chunk.reshape(REPLAN_STEPS, 3)
                internal_rotation_residual = np.sum(
                    internal_rotation_chunk, axis=0
                )

        executed = raw.copy()
        retained_rotation_debt = (
            self.config.rotation_retention * self.rotation_debt
        )
        retained_rotation_budget_debt = (
            self.config.rotation_retention * self.rotation_budget_debt
        )
        same_step_history_alignment = float(
            np.dot(retained_rotation_debt, internal_rotation_residual)
            / (
                float(np.linalg.norm(retained_rotation_debt))
                * float(np.linalg.norm(internal_rotation_residual))
                + EPS
            )
        )
        same_step_correction_gain = (
            max(0.0, same_step_history_alignment)
            if self.config.same_step_correction_gain_policy
            == "history_alignment"
            else 1.0
        )
        same_step_correction_dose = 0.0
        requested_dose = 0.0
        same_step_realized_rotation = np.zeros(3, dtype=np.float64)
        if self.config.same_step_correction_fraction > 0.0:
            proxy_sign = (
                1.0
                if self.config.same_step_correction_direction == "add_proxy"
                else -1.0
            )
            requested_normalized = (
                proxy_sign
                * self.config.same_step_correction_fraction
                * same_step_correction_gain
                * internal_rotation_chunk
            )
            requested_dose = float(
                np.sqrt(
                    np.sum(np.square(requested_normalized))
                    / (REPLAN_STEPS * 6.0)
                )
            )
            correction_scale = min(
                1.0,
                self.config.same_step_correction_max_nrmse
                / max(requested_dose, EPS),
            )
            if (
                requested_dose
                > self.config.same_step_correction_skip_above_nrmse
            ):
                correction_scale = 0.0
            physical_base = np.clip(
                executed[:REPLAN_STEPS, 3:6].astype(np.float64), -1.0, 1.0
            )
            corrected_rotation = np.clip(
                physical_base
                + correction_scale
                * requested_normalized
                * ACTION_SCALES[None, 3:6],
                -1.0,
                1.0,
            )
            realized_normalized = (
                corrected_rotation - physical_base
            ) / ACTION_SCALES[None, 3:6]
            executed[:REPLAN_STEPS, 3:6] = corrected_rotation.astype(np.float32)
            same_step_correction_dose = float(
                np.sqrt(
                    np.sum(np.square(realized_normalized))
                    / (REPLAN_STEPS * 6.0)
                )
            )
            same_step_realized_rotation = np.sum(
                realized_normalized, axis=0
            )
        debt_before = retained_rotation_debt
        budget_debt_before = retained_rotation_budget_debt
        transition = bool(
            self.previous_actions is not None
            and self._is_measured_low_transition(selected)
        )
        translation_transition = bool(
            self.previous_actions is not None
            and (
                transition
                if self.config.transition_translation_gate
                == "measured_low_transition"
                else self._is_rotation_upgrade(selected)
            )
        )
        rotation_probe = np.zeros(3, dtype=np.float64)
        mapped_rotation_probe = np.zeros(3, dtype=np.float64)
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
        if transition and self.config.compensation_signal == "overlap":
            rotation_probe = current_rotation_revision.copy()
            self.held_rotation_probe = rotation_probe.copy()
            self.held_probe_plan = selected
        if (
            translation_transition
            and self.config.compensation_signal == "overlap"
            and self.config.correct_transition_translation
            and self.config.transition_translation_fraction > 0.0
        ):
            current_translation = raw[:REPLAN_STEPS, :3].astype(np.float64)
            previous_translation = self.previous_actions[
                REPLAN_STEPS : 2 * REPLAN_STEPS, :3
            ]
            executed[:REPLAN_STEPS, :3] = (
                current_translation
                + self.config.transition_translation_fraction
                * (previous_translation - current_translation)
            ).astype(np.float32)
            realized_translation = (
                executed[:REPLAN_STEPS, :3].astype(np.float64)
                - current_translation
            ) / ACTION_SCALES[None, :3]
            translation_dose = float(
                np.sqrt(np.mean(np.square(realized_translation)))
            )

        rotation_dose = 0.0
        rotation_capacity = float("nan")
        selected_profile = self.config.profile(selected)
        fallback_profile = self.fallback
        accumulating_internal_residual = False
        residual_history_alignment = float("nan")
        residual_history_reset = False
        debt_clipped = False
        if debt_signal_enabled:
            # Compensation is rotation-only, so a plan is an accumulation
            # plan exactly when its calibrated rotation envelope is worse
            # than the safe fallback.  A crossing translation envelope must
            # not disable this direction-specific history state.
            accumulating_internal_residual = bool(
                selected_profile.rotation_error_q90
                > fallback_profile.rotation_error_q90 + EPS
            )
            if accumulating_internal_residual:
                rotation_probe = internal_rotation_residual.copy()
                if self.config.compensation_signal == "action_observer":
                    mapped_rotation_probe = rotation_probe.copy()
                    injected_rotation_probe = (
                        self.config.rotation_probe_scale * mapped_rotation_probe
                        + same_step_realized_rotation
                    )
                elif self.config.rotation_residual_matrix is None:
                    # Exact compatibility path for all profiles frozen before
                    # action-space residual calibration was introduced.
                    mapped_rotation_probe = rotation_probe.copy()
                    injected_rotation_probe = (
                        self.config.rotation_probe_scale
                        * (rotation_probe + same_step_realized_rotation)
                    )
                else:
                    # The learned map targets candidate-minus-P16 action debt.
                    # A realized same-step correction is already in that action
                    # space and therefore must not be mapped or rescaled again.
                    mapped_rotation_probe = np.asarray(
                        self.config.rotation_residual_matrix,
                        dtype=np.float64,
                    ) @ rotation_probe
                    injected_rotation_probe = (
                        self.config.rotation_probe_scale * mapped_rotation_probe
                        + same_step_realized_rotation
                    )
                retained_norm = float(np.linalg.norm(debt_before))
                injected_norm = float(np.linalg.norm(injected_rotation_probe))
                if injected_norm > EPS:
                    if retained_norm <= EPS:
                        residual_history_alignment = 1.0
                        self.consistent_residual_streak = 1
                    else:
                        residual_history_alignment = float(
                            np.dot(debt_before, injected_rotation_probe)
                            / (retained_norm * injected_norm + EPS)
                        )
                        if (
                            residual_history_alignment
                            >= self.config.residual_consistency_min_alignment
                        ):
                            self.consistent_residual_streak += 1
                        else:
                            self.consistent_residual_streak = 1
                            if self.config.reset_debt_on_residual_misalignment:
                                debt_before = np.zeros(3, dtype=np.float64)
                                residual_history_reset = True
                    debt_before = debt_before + injected_rotation_probe
                if not self.config.correction_reduces_history_budget:
                    budget_debt_before = budget_debt_before + (
                        self.config.rotation_probe_scale * mapped_rotation_probe
                    )
        elif not selected_profile.safe_fallback and self.held_probe_plan is not None:
            probe_profile = self.config.profile(self.held_probe_plan)
            scale = (
                selected_profile.rotation_error_q90
                / max(probe_profile.rotation_error_q90, EPS)
            )
            injected_rotation_probe = scale * self.held_rotation_probe
            debt_before = debt_before + injected_rotation_probe
        debt_before, debt_clipped = self._clip_rotation_debt(debt_before)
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
        if debt_signal_enabled:
            repayment_capable = bool(
                selected_profile.rotation_error_q90
                <= fallback_profile.rotation_error_q90 + EPS
            )
        elif self.config.compensation_gate == "rotation":
            repayment_capable = bool(
                selected_profile.rotation_error_q90
                < reference_profile.rotation_error_q90
            )
        else:
            repayment_capable = bool(
                selected_profile.translation_error_q90
                < reference_profile.translation_error_q90
                and selected_profile.rotation_error_q90
                < reference_profile.rotation_error_q90
            )
        signed_repayment_work = float(
            np.dot(debt_before, current_rotation_revision)
        )
        repayment_alignment = float(
            signed_repayment_work
            / (
                float(np.linalg.norm(debt_before))
                * float(np.linalg.norm(current_rotation_revision))
                + EPS
            )
        )
        if debt_signal_enabled:
            repayment_supported = bool(
                repayment_alignment >= self.config.repayment_min_alignment
                and self.consistent_residual_streak
                >= self.config.repayment_min_consistent_residuals
                and self.last_translation_risk
                <= self.config.repayment_max_translation_risk
                and self._debt_nrmse(debt_before)
                >= self.config.repayment_min_debt_nrmse
            )
        else:
            repayment_supported = bool(
                selected_profile.safe_fallback or signed_repayment_work > 0.0
            )
        if (
            self.config.repay_rotation_debt
            and repayment_capable
            and repayment_supported
            and self.config.repayment_fraction > 0.0
            and np.linalg.norm(debt_before) > EPS
        ):
            corrected, reverse, half_dose, rotation_capacity = half_treatments(
                executed, debt_before
            )
            half_treated = (
                reverse
                if self.config.reverse_rotation_compensation
                else corrected
            )
            scale = min(
                self.config.repayment_fraction / 0.5,
                self.config.repayment_max_nrmse / max(half_dose, EPS),
            )
            repayment_gain = (
                max(0.0, repayment_alignment)
                if self.config.repayment_gain_policy == "positive_alignment"
                else 1.0
            )
            scale *= repayment_gain
            treated = executed + scale * (
                np.asarray(half_treated, dtype=np.float64)
                - np.asarray(executed, dtype=np.float64)
            )
            rotation_dose = float(scale * half_dose)
            realized = self._collapsed_realized_rotation(executed, treated)
            executed = np.asarray(treated, dtype=np.float32)
            self.rotation_debt, clipped_after_repayment = self._clip_rotation_debt(
                debt_before + realized
            )
            if np.linalg.norm(self.rotation_debt) <= EPS:
                self.consistent_residual_streak = 0
            debt_clipped = debt_clipped or clipped_after_repayment
        else:
            self.rotation_debt = debt_before
        if self.config.correction_reduces_history_budget:
            self.rotation_budget_debt = self.rotation_debt.copy()
        else:
            self.rotation_budget_debt, budget_clipped = self._clip_rotation_debt(
                budget_debt_before
            )
            debt_clipped = debt_clipped or budget_clipped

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
            "translation_transition": translation_transition,
            "transition_translation_fraction": float(
                self.config.transition_translation_fraction
            ),
            "transition_translation_gate": (
                self.config.transition_translation_gate
            ),
            "rotation_probe": rotation_probe.copy(),
            "mapped_rotation_probe": mapped_rotation_probe.copy(),
            "current_rotation_revision": current_rotation_revision.copy(),
            "signed_repayment_work": signed_repayment_work,
            "repayment_alignment": repayment_alignment,
            "repayment_gain": (
                max(0.0, repayment_alignment)
                if self.config.repayment_gain_policy == "positive_alignment"
                else 1.0
            ),
            "repayment_gain_policy": self.config.repayment_gain_policy,
            "repayment_supported": repayment_supported,
            "repayment_translation_risk_supported": bool(
                self.last_translation_risk
                <= self.config.repayment_max_translation_risk
            ),
            "repayment_debt_magnitude_supported": bool(
                self._debt_nrmse(debt_before)
                >= self.config.repayment_min_debt_nrmse
            ),
            "residual_history_alignment": residual_history_alignment,
            "residual_history_reset": residual_history_reset,
            "consistent_residual_streak": int(self.consistent_residual_streak),
            "compensation_signal": self.config.compensation_signal,
            "compensation_gate": self.config.compensation_gate,
            "selection_policy": self.config.selection_policy,
            "infeasible_selection_policy": (
                self.config.infeasible_selection_policy
            ),
            "infeasible_latency_weight_per_ms": float(
                self.config.infeasible_latency_weight_per_ms
            ),
            "replan_index": int(self.replan_index),
            "accumulating_internal_residual": accumulating_internal_residual,
            "internal_rotation_residual": internal_rotation_residual.copy(),
            "action_observer_input": action_observer_input.copy(),
            "action_chunk_observer_input": action_chunk_observer_input.copy(),
            "injected_rotation_probe": injected_rotation_probe.copy(),
            "rotation_debt": self.rotation_debt.copy(),
            "rotation_budget_debt": self.rotation_budget_debt.copy(),
            "rotation_debt_nrmse": self._debt_nrmse(self.rotation_debt),
            "rotation_debt_clipped": debt_clipped,
            "rotation_dose": float(rotation_dose),
            "same_step_correction_dose": float(same_step_correction_dose),
            "same_step_correction_fraction": float(
                self.config.same_step_correction_fraction
            ),
            "same_step_correction_requested_dose": float(requested_dose),
            "same_step_correction_gain": float(same_step_correction_gain),
            "same_step_history_alignment": float(same_step_history_alignment),
            "same_step_correction_gain_policy": (
                self.config.same_step_correction_gain_policy
            ),
            "same_step_correction_direction": (
                self.config.same_step_correction_direction
            ),
            "same_step_realized_rotation": same_step_realized_rotation.copy(),
            "rotation_capacity": float(rotation_capacity),
            "local_correction_dose": float(translation_dose),
            "plan_dwell_replans": int(self.plan_dwell_replans),
            "reference_run_replans": int(self.reference_run_replans),
        }
        plan_changed = self.previous_plan != selected
        self.previous_state = self._pending_state
        self.previous_actions = np.asarray(executed, dtype=np.float64)
        self.previous_plan = selected
        if plan_changed:
            self.plan_dwell_replans = 1
        else:
            self.plan_dwell_replans += 1
        if selected == self.config.reference_plan:
            self.reference_run_replans += 1
        else:
            self.reference_run_replans = 0
        self.replan_index += 1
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
    initial_gate_payload = constants.get("initial_kinematic_gate")
    chunk_observer_matrix = constants.get(
        "rotation_action_chunk_observer_matrix"
    )
    chunk_observer_bias = constants.get("rotation_action_chunk_observer_bias")
    chunk_observer_path = constants.get("rotation_action_chunk_observer_path")
    plan_chunk_observer_paths = constants.get(
        "rotation_action_chunk_observer_paths", {}
    )
    if not isinstance(plan_chunk_observer_paths, dict):
        raise ValueError("rotation_action_chunk_observer_paths must be an object")
    if plan_chunk_observer_paths and (
        chunk_observer_path is not None
        or chunk_observer_matrix is not None
        or chunk_observer_bias is not None
    ):
        raise ValueError(
            "plan-specific and plan-agnostic chunk observers are mutually exclusive"
        )
    if chunk_observer_path is not None:
        if chunk_observer_matrix is not None or chunk_observer_bias is not None:
            raise ValueError(
                "chunk observer path and inline parameters are mutually exclusive"
            )
        observer_source = (source.parent / str(chunk_observer_path)).resolve()
        observer_payload = json.loads(
            observer_source.read_text(encoding="utf-8")
        )
        if observer_payload.get("schema") != "dyq-action-chunk-debt-observer-v1":
            raise ValueError(f"unsupported chunk observer schema: {observer_source}")
        chunk_observer_matrix = observer_payload[
            "rotation_action_chunk_observer_matrix"
        ]
        chunk_observer_bias = observer_payload[
            "rotation_action_chunk_observer_bias"
        ]
    plan_chunk_observers: list[PlanActionChunkObserver] = []
    for plan_name, relative_path in sorted(plan_chunk_observer_paths.items()):
        if not (
            isinstance(plan_name, str)
            and plan_name.startswith("P")
            and "F" in plan_name
        ):
            raise ValueError(f"invalid chunk observer plan name: {plan_name!r}")
        prefix_text, flow_text = plan_name[1:].split("F", 1)
        observer_source = (source.parent / str(relative_path)).resolve()
        observer_payload = json.loads(
            observer_source.read_text(encoding="utf-8")
        )
        if observer_payload.get("schema") != "dyq-action-chunk-debt-observer-v1":
            raise ValueError(f"unsupported chunk observer schema: {observer_source}")
        calibrated_plan = observer_payload.get("candidate_plan")
        if calibrated_plan is not None and calibrated_plan != plan_name:
            raise ValueError(
                f"chunk observer {observer_source} calibrates {calibrated_plan}, "
                f"not {plan_name}"
            )
        plan_chunk_observers.append(
            PlanActionChunkObserver(
                prefix_bits=int(prefix_text),
                flow_bits=int(flow_text),
                matrix=tuple(
                    tuple(float(value) for value in row)
                    for row in observer_payload[
                        "rotation_action_chunk_observer_matrix"
                    ]
                ),
                bias=tuple(
                    float(value)
                    for value in observer_payload[
                        "rotation_action_chunk_observer_bias"
                    ]
                ),
            )
        )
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
        transition_translation_fraction=float(
            constants.get("transition_translation_fraction", 1.0)
        ),
        transition_translation_gate=str(
            constants.get(
                "transition_translation_gate", "measured_low_transition"
            )
        ),
        compensation_signal=str(constants.get("compensation_signal", "overlap")),
        compensation_gate=str(constants.get("compensation_gate", "joint")),
        rotation_probe_scale=float(constants.get("rotation_probe_scale", 1.0)),
        rotation_residual_matrix=(
            None
            if constants.get("rotation_residual_matrix") is None
            else tuple(
                tuple(float(value) for value in row)
                for row in constants["rotation_residual_matrix"]
            )
        ),
        rotation_action_observer_matrix=(
            None
            if constants.get("rotation_action_observer_matrix") is None
            else tuple(
                tuple(float(value) for value in row)
                for row in constants["rotation_action_observer_matrix"]
            )
        ),
        rotation_action_observer_bias=(
            None
            if constants.get("rotation_action_observer_bias") is None
            else tuple(
                float(value)
                for value in constants["rotation_action_observer_bias"]
            )
        ),
        rotation_action_chunk_observer_matrix=(
            None
            if chunk_observer_matrix is None
            else tuple(
                tuple(float(value) for value in row)
                for row in chunk_observer_matrix
            )
        ),
        rotation_action_chunk_observer_bias=(
            None
            if chunk_observer_bias is None
            else tuple(float(value) for value in chunk_observer_bias)
        ),
        rotation_action_chunk_observers=tuple(plan_chunk_observers),
        reverse_rotation_compensation=bool(
            constants.get("reverse_rotation_compensation", False)
        ),
        selection_policy=str(constants.get("selection_policy", "feasible")),
        infeasible_selection_policy=str(
            constants.get("infeasible_selection_policy", "fallback")
        ),
        infeasible_latency_weight_per_ms=float(
            constants.get("infeasible_latency_weight_per_ms", 0.0)
        ),
        periodic_plans=tuple(
            tuple(int(value) for value in plan)
            for plan in constants.get("periodic_plans", [])
        ),
        periodic_override_threshold=float(
            constants.get("periodic_override_threshold", 1.0)
        ),
        selection_enter_threshold=float(
            constants.get("selection_enter_threshold", 1.0)
        ),
        selection_exit_threshold=float(
            constants.get("selection_exit_threshold", 1.0)
        ),
        minimum_plan_dwell_replans=int(
            constants.get("minimum_plan_dwell_replans", 0)
        ),
        maximum_reference_run_replans=int(
            constants.get("maximum_reference_run_replans", 0)
        ),
        initial_plan=(
            None
            if constants.get("initial_plan") is None
            else tuple(int(value) for value in constants["initial_plan"])
        ),
        initial_kinematic_gate=(
            None
            if initial_gate_payload is None
            else InitialKinematicGate(
                feature=str(initial_gate_payload["feature"]),
                center=tuple(float(value) for value in initial_gate_payload["center"]),
                scale=tuple(float(value) for value in initial_gate_payload["scale"]),
                threshold=float(initial_gate_payload["threshold"]),
                low_score_plan=tuple(
                    int(value) for value in initial_gate_payload["low_score_plan"]
                ),
                high_score_plan=tuple(
                    int(value) for value in initial_gate_payload["high_score_plan"]
                ),
            )
        ),
        rotation_debt_nrmse_cap=float(
            constants.get("rotation_debt_nrmse_cap", float("inf"))
        ),
        history_budget_compensation=bool(
            constants.get("history_budget_compensation", True)
        ),
        budget_aggregation=str(
            constants.get("budget_aggregation", "directional_max")
        ),
        budget_scalar_threshold=float(
            constants.get("budget_scalar_threshold", 1.0)
        ),
        correction_reduces_history_budget=bool(
            constants.get("correction_reduces_history_budget", True)
        ),
        repayment_fraction=float(constants.get("repayment_fraction", 0.5)),
        repayment_max_nrmse=float(
            constants.get("repayment_max_nrmse", float("inf"))
        ),
        repayment_min_alignment=float(
            constants.get("repayment_min_alignment", -1.0)
        ),
        repayment_gain_policy=str(
            constants.get("repayment_gain_policy", "constant")
        ),
        residual_consistency_min_alignment=float(
            constants.get("residual_consistency_min_alignment", -1.0)
        ),
        repayment_min_consistent_residuals=int(
            constants.get("repayment_min_consistent_residuals", 1)
        ),
        reset_debt_on_residual_misalignment=bool(
            constants.get("reset_debt_on_residual_misalignment", False)
        ),
        repayment_max_translation_risk=float(
            constants.get("repayment_max_translation_risk", float("inf"))
        ),
        repayment_min_debt_nrmse=float(
            constants.get("repayment_min_debt_nrmse", 0.0)
        ),
        same_step_correction_fraction=float(
            constants.get("same_step_correction_fraction", 0.0)
        ),
        same_step_correction_max_nrmse=float(
            constants.get("same_step_correction_max_nrmse", float("inf"))
        ),
        same_step_correction_skip_above_nrmse=float(
            constants.get(
                "same_step_correction_skip_above_nrmse", float("inf")
            )
        ),
        same_step_correction_gain_policy=str(
            constants.get("same_step_correction_gain_policy", "constant")
        ),
        same_step_correction_direction=str(
            constants.get("same_step_correction_direction", "subtract_proxy")
        ),
    )
