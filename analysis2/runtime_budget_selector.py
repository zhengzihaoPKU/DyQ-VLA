from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from analysis1.constants import ACTION_SCALES, REPLAN_STEPS
from analysis1.rotation_repayment_validation import half_treatments


PANDA_GRIPPER_TRAVEL_M = 0.08
GRIPPER_ANCHORED_FRACTION = 0.90
P8_RECOVERY_REVISION_THRESHOLD = 0.055
P8_TRANSLATION_RECOVERY_THRESHOLD = 0.03478523051558755
P8_ROTATION_RECOVERY_THRESHOLD = 0.045655342705767286
# Frozen physical thresholds for the pre-forward kinematic budget controller.
# The translation score measures how much of the preceding commanded EEF
# displacement the plant failed to realize, relative to the best directional
# gain already observed in the same episode.  A 25% loss is treated as a
# contact/constraint transition.  The rotation score uses the unexecuted half
# of the preceding chunk as a one-replan look-ahead and raises precision when
# its mean angular acceleration exceeds 0.02 action units.
KINEMATIC_TRANSLATION_DEFICIT_THRESHOLD = 0.25
KINEMATIC_ANGULAR_ACCELERATION_THRESHOLD = 0.02
KINEMATIC_GAIN_EPS = 1e-8
# Global q95 of per-axis overlap revision on the ten same-server static-P8F8
# development controls.  It is an outcome-blind stability certificate, not a
# task-specific trajectory bank or a fitted failure threshold.
KINEMATIC_TRANSLATION_REVISION_THRESHOLD = 0.13911272
KINEMATIC_ROTATION_REVISION_THRESHOLD = 0.14446928
# Prospectively frozen on development before the independent equal-dose
# confirmation.  It is the norm of the final unexecuted translation action in
# the preceding chunk.  A larger value means that the local plan still has
# continuation reserve; it is not an instantaneous EEF-speed threshold.
TRANSLATION_TERMINAL_RESERVE_THRESHOLD = 0.5158805721188771
# q95 directional bands of the actually executed, P8-tail-corrected P4 head.
# They are measured on matched inputs and are not fitted to closed-loop
# outcomes.  The debt controller uses them as conservative phase capacities.
CORRECTED_P4_TRANSLATION_DEBT_CAPACITY = 0.15617278489269326
CORRECTED_P4_ROTATION_DEBT_CAPACITY = 0.16697297785472628
ROTATION_RETENTION = 0.967
# Development-only trigger for the online three-value rotation-debt RMS.  The
# earlier q95 trigger (0.0841) almost never repaid debt and therefore reduced
# the signed state to passive logging.  A frozen 0.04 trigger was selected on
# LIBERO-10 init-0, then opened once on init 1--5: it preserved the official
# 48/50 success vector while making the already validated half-dose repayment
# operational.  It is task-agnostic and is not changed on held-out episodes.
QUANTVLA_ROTATION_DEBT_RMS_THRESHOLD = 0.04
# Frozen Analysis-1 action-space calibration.  A half repayment along the
# signed debt direction reduced future rotation drift on all ten tasks.
ROTATION_REPAYMENT_GAMMA = 34.18133143797358
EPS = 1e-12


@dataclass(frozen=True)
class PrecisionTransitionConfig:
    """Frozen zero-extra-forward P4F4/P8F4 controller configuration."""

    risk_threshold: float
    max_p4_run: int
    p8_cooldown: int
    flow_bits: int = 4
    rotation_retention: float = ROTATION_RETENTION
    rotation_gamma: float = 1.0
    enable_rotation_debt: bool = False
    anti_rotation_debt: bool = False
    enable_local_correction: bool = False
    local_correction_beta: float = 1.0
    anti_local_correction: bool = False
    local_correct_translation: bool = True
    local_correct_rotation: bool = True

    def __post_init__(self) -> None:
        if self.max_p4_run < 1:
            raise ValueError("max_p4_run must be positive")
        if self.p8_cooldown < 1:
            raise ValueError("p8_cooldown must be positive")
        if self.flow_bits != 4:
            raise ValueError("the frozen controller keeps Flow at A4")
        if not 0.0 <= self.rotation_retention <= 1.0:
            raise ValueError("rotation_retention must be in [0,1]")
        if self.rotation_gamma <= 0.0:
            raise ValueError("rotation_gamma must be positive")
        if not 0.0 <= self.local_correction_beta <= 1.0:
            raise ValueError("local_correction_beta must be in [0,1]")
        if self.anti_local_correction and not self.enable_local_correction:
            raise ValueError("anti local correction requires local correction")
        if self.enable_local_correction and not (
            self.local_correct_translation or self.local_correct_rotation
        ):
            raise ValueError("local correction must enable translation or rotation")


def precision_transition_features(
    previous_a8: np.ndarray, current_a4: np.ndarray
) -> tuple[float, np.ndarray]:
    """Return PTW and an A4-oriented signed rotation probe.

    Both outputs use only action chunks selected at two consecutive replans.
    The score is the translation work used by Analysis 2.  The three-vector is
    the overlapping rotation revision in normalized action-error coordinates
    and is used by Analysis 1 as a sparse direction/magnitude probe.
    """

    high = np.asarray(previous_a8, dtype=np.float64)
    low = np.asarray(current_a4, dtype=np.float64)
    if high.shape != (10, 7) or low.shape != (10, 7):
        raise ValueError(
            "precision-transition chunks must both have shape [10,7], "
            f"got {high.shape}/{low.shape}"
        )
    revision = low[:REPLAN_STEPS, :6] - high[
        REPLAN_STEPS : 2 * REPLAN_STEPS, :6
    ]
    translation = revision[:, :3] / ACTION_SCALES[None, :3]
    tail = low[REPLAN_STEPS : 2 * REPLAN_STEPS, :3] / ACTION_SCALES[None, :3]
    risk = float(np.sum(translation * tail))
    rotation = np.sum(revision[:, 3:6] / ACTION_SCALES[None, 3:6], axis=0)
    return risk, rotation


def plan_anchor_revision_components(
    previous_high: np.ndarray,
    current_candidate: np.ndarray,
) -> dict[str, object]:
    """Measure a candidate head relative to the cached high-precision tail.

    This is the quantity available *after* a low-bit forward but before any of
    its actions are executed.  It contains no FP output and launches no extra
    model call.  Translation and rotation are deliberately kept separate;
    collapsing them into one six-dimensional norm would silently assume equal
    physical budgets for metres and radians.
    """

    anchor = np.asarray(previous_high, dtype=np.float64)
    candidate = np.asarray(current_candidate, dtype=np.float64)
    if anchor.shape != (10, 7) or candidate.shape != (10, 7):
        raise ValueError(
            "plan-anchor chunks must both have shape [10,7], "
            f"got {anchor.shape}/{candidate.shape}"
        )
    if not np.isfinite(anchor).all() or not np.isfinite(candidate).all():
        raise ValueError("plan-anchor chunks must be finite")
    revision = (
        candidate[:REPLAN_STEPS, :6]
        - anchor[REPLAN_STEPS : 2 * REPLAN_STEPS, :6]
    ) / np.asarray(ACTION_SCALES[:6], dtype=np.float64)[None, :]
    translation = revision[:, :3]
    rotation = revision[:, 3:6]
    return {
        "revision": revision,
        "translation": translation,
        "rotation": rotation,
        "translation_rms": float(np.sqrt(np.mean(np.square(translation)))),
        "rotation_rms": float(np.sqrt(np.mean(np.square(rotation)))),
    }


@dataclass(frozen=True)
class PlanAnchorCertificate:
    """Outcome-blind normal-plan tube around a cached A8 action tail."""

    translation_threshold: float
    rotation_threshold: float

    def __post_init__(self) -> None:
        for name, value in (
            ("translation_threshold", self.translation_threshold),
            ("rotation_threshold", self.rotation_threshold),
        ):
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")

    def assess(
        self,
        previous_high: np.ndarray,
        current_candidate: np.ndarray,
    ) -> tuple[bool, float, dict[str, object]]:
        components = plan_anchor_revision_components(
            previous_high, current_candidate
        )
        translation_ratio = (
            float(components["translation_rms"]) / self.translation_threshold
        )
        rotation_ratio = (
            float(components["rotation_rms"]) / self.rotation_threshold
        )
        risk = float(max(translation_ratio, rotation_ratio))
        return risk <= 1.0, risk, components

    @staticmethod
    def cached_tail_fallback(
        previous_high: np.ndarray,
        current_candidate: np.ndarray,
    ) -> np.ndarray:
        """Return an already-computed backup action without a model retry."""

        anchor = np.asarray(previous_high, dtype=np.float32)
        candidate = np.asarray(current_candidate, dtype=np.float32)
        if anchor.shape != (10, 7) or candidate.shape != (10, 7):
            raise ValueError("fallback chunks must both have shape [10,7]")
        output = candidate.copy()
        # Use all seven action dimensions: a backup is only a meaningful
        # counterfactual if it reproduces the cached high-precision command,
        # including the gripper, rather than mixing two incompatible plans.
        output[:REPLAN_STEPS] = anchor[REPLAN_STEPS : 2 * REPLAN_STEPS]
        return output


def _collapsed_realized_rotation(
    base: np.ndarray, treated: np.ndarray
) -> np.ndarray:
    baseline = np.clip(
        np.asarray(base, dtype=np.float64)[:REPLAN_STEPS, 3:6], -1.0, 1.0
    )
    actual = np.clip(
        np.asarray(treated, dtype=np.float64)[:REPLAN_STEPS, 3:6], -1.0, 1.0
    )
    return np.sum((actual - baseline) / ACTION_SCALES[None, 3:6], axis=0)


class PrecisionTransitionController:
    """Causal P4F4/P8F4 selector with optional signed rotation repayment.

    ``select_before_forward`` never reads the current observation or policy
    result.  ``observe_after_forward`` updates the score for the *next* call
    and may apply a rotation-only action correction at a selected P8 boundary.
    """

    def __init__(self, config: PrecisionTransitionConfig) -> None:
        self.config = config
        self.previous_plan: tuple[int, int] | None = None
        self.previous_actions: np.ndarray | None = None
        self.last_risk = float("nan")
        self.held_rotation_probe = np.zeros(3, dtype=np.float64)
        self.rotation_debt = np.zeros(3, dtype=np.float64)
        self.p4_run = 0
        self.p8_since_a4 = 0
        self.replan = 0
        self._pending_plan: tuple[int, int] | None = None

    def select_before_forward(self) -> tuple[tuple[int, int], float]:
        if self._pending_plan is not None:
            raise RuntimeError("observe_after_forward is required before selecting again")
        if self.previous_plan is None:
            prefix = 8
        elif self.previous_plan[0] == 4:
            extend = (
                self.p4_run < self.config.max_p4_run
                and np.isfinite(self.last_risk)
                and self.last_risk <= self.config.risk_threshold
            )
            prefix = 4 if extend else 8
        else:
            prefix = 4 if self.p8_since_a4 >= self.config.p8_cooldown else 8
        plan = (prefix, self.config.flow_bits)
        self._pending_plan = plan
        return plan, float(self.last_risk)

    def _repay_rotation(self, actions: np.ndarray) -> tuple[np.ndarray, float, float]:
        retained = self.config.rotation_retention * self.rotation_debt
        scaled = self.config.rotation_gamma * retained
        if not self.config.enable_rotation_debt or np.linalg.norm(scaled) <= EPS:
            self.rotation_debt = retained
            return actions.copy(), 0.0, float("nan")
        correct, reverse, dose, capacity = half_treatments(actions, scaled)
        treated = reverse if self.config.anti_rotation_debt else correct
        realized = _collapsed_realized_rotation(actions, treated)
        self.rotation_debt = (scaled + realized) / self.config.rotation_gamma
        return treated, float(dose), float(capacity)

    def _correct_transition_head(
        self, actions: np.ndarray
    ) -> tuple[np.ndarray, float]:
        """Correct the executable P4 head with the preceding P8 tail.

        This is only defined at a genuine P8->P4 transition.  It consumes no
        second forward: both chunks already belong to the deployed schedule.
        """

        current = np.asarray(actions, dtype=np.float64)
        if (
            not self.config.enable_local_correction
            or self.previous_plan is None
            or self.previous_plan[0] != 8
            or self.previous_actions is None
        ):
            return current.astype(np.float32), 0.0
        revision = current[:REPLAN_STEPS, :6] - self.previous_actions[
            REPLAN_STEPS : 2 * REPLAN_STEPS, :6
        ]
        sign = 1.0 if self.config.anti_local_correction else -1.0
        corrected = current.copy()
        axes = []
        if self.config.local_correct_translation:
            axes.extend((0, 1, 2))
        if self.config.local_correct_rotation:
            axes.extend((3, 4, 5))
        corrected[:REPLAN_STEPS, axes] = np.clip(
            corrected[:REPLAN_STEPS, axes]
            + sign * self.config.local_correction_beta * revision[:, axes],
            -1.0,
            1.0,
        )
        realized = corrected[:REPLAN_STEPS, :6] - current[:REPLAN_STEPS, :6]
        dose = float(
            np.sqrt(
                np.mean(
                    np.square(realized / ACTION_SCALES[None, :])
                )
            )
        )
        return corrected.astype(np.float32), dose

    def observe_after_forward(
        self, plan: tuple[int, int], actions: np.ndarray
    ) -> tuple[np.ndarray, dict[str, object]]:
        selected = (int(plan[0]), int(plan[1]))
        if self._pending_plan != selected:
            raise RuntimeError(
                f"observed plan {selected} does not match pending {self._pending_plan}"
            )
        raw = np.asarray(actions, dtype=np.float32)
        if raw.shape != (10, 7) or not np.isfinite(raw).all():
            raise ValueError(f"actions must be finite [10,7], got {raw.shape}")

        transition = False
        if (
            selected[0] == 4
            and self.previous_plan is not None
            and self.previous_plan[0] == 8
            and self.previous_actions is not None
        ):
            self.last_risk, self.held_rotation_probe = precision_transition_features(
                self.previous_actions, raw
            )
            transition = True

        local_dose = 0.0
        if selected[0] == 4:
            executed, local_dose = self._correct_transition_head(raw)
            corrected_fraction = (
                self.config.local_correction_beta
                if (
                    self.config.enable_local_correction
                    and self.config.local_correct_rotation
                    and transition
                )
                else 0.0
            )
            self.rotation_debt = (
                self.config.rotation_retention * self.rotation_debt
                + (1.0 - corrected_fraction) * self.held_rotation_probe
            )
            dose = 0.0
            capacity = float("nan")
            self.p4_run = self.p4_run + 1 if self.previous_plan == selected else 1
            self.p8_since_a4 = 0
        else:
            executed, dose, capacity = self._repay_rotation(raw)
            self.p4_run = 0
            self.p8_since_a4 += 1

        diagnostics: dict[str, object] = {
            "risk": float(self.last_risk),
            "transition": transition,
            "rotation_probe": self.held_rotation_probe.copy(),
            "rotation_debt": self.rotation_debt.copy(),
            "rotation_dose": float(dose),
            "rotation_capacity": float(capacity),
            "local_correction_dose": float(local_dose),
            "p4_run": int(self.p4_run),
            "p8_since_a4": int(self.p8_since_a4),
        }
        self.previous_plan = selected
        self.previous_actions = executed.copy()
        self.replan += 1
        self._pending_plan = None
        return executed.astype(np.float32), diagnostics


class GripperAnchoredTransitionController:
    """Two-tier P8F8/P4F4 controller for the locally corrected P4 path.

    The threshold is mechanical rather than outcome-fitted: P4 is admitted
    only after the gripper has moved at least ten percent away from its fully
    open travel.  Every P4 must immediately follow P8, so its executable head
    can reuse the cached high-precision tail and consecutive P4 is impossible.
    """

    def __init__(
        self,
        anchored_fraction: float = GRIPPER_ANCHORED_FRACTION,
    ) -> None:
        if not 0.0 < anchored_fraction < 1.0:
            raise ValueError("anchored_fraction must be strictly between 0 and 1")
        self.anchored_fraction = float(anchored_fraction)
        self.opening_threshold_m = (
            PANDA_GRIPPER_TRAVEL_M * self.anchored_fraction
        )
        self.previous_plan: tuple[int, int] | None = None
        self.previous_actions: np.ndarray | None = None
        self._pending_plan: tuple[int, int] | None = None

    def select_before_forward(
        self, current_gripper_opening: float
    ) -> tuple[tuple[int, int], float]:
        if self._pending_plan is not None:
            raise RuntimeError("observe_after_forward is required before selecting again")
        opening = float(current_gripper_opening)
        if not np.isfinite(opening):
            raise ValueError("current_gripper_opening must be finite")
        anchored = opening <= self.opening_threshold_m
        has_high_precision_anchor = (
            self.previous_plan is not None
            and self.previous_plan[0] == 8
            and self.previous_actions is not None
        )
        plan = (4, 4) if anchored and has_high_precision_anchor else (8, 8)
        self._pending_plan = plan
        score = (self.opening_threshold_m - opening) / PANDA_GRIPPER_TRAVEL_M
        return plan, float(score)

    def observe_after_forward(
        self, plan: tuple[int, int], actions: np.ndarray
    ) -> tuple[np.ndarray, dict[str, object]]:
        selected = (int(plan[0]), int(plan[1]))
        if self._pending_plan != selected:
            raise RuntimeError(
                f"observed plan {selected} does not match pending {self._pending_plan}"
            )
        raw = np.asarray(actions, dtype=np.float32)
        if raw.shape != (10, 7) or not np.isfinite(raw).all():
            raise ValueError(f"actions must be finite [10,7], got {raw.shape}")
        transition = selected == (4, 4)
        if transition:
            if self.previous_plan is None or self.previous_plan[0] != 8:
                raise RuntimeError("P4 local correction lacks a preceding P8 anchor")
            if self.previous_actions is None:
                raise RuntimeError("P4 local correction lacks a cached P8 chunk")
            executed = raw.copy()
            executed[:REPLAN_STEPS, :6] = self.previous_actions[
                REPLAN_STEPS : 2 * REPLAN_STEPS, :6
            ]
            realized = executed[:REPLAN_STEPS, :6] - raw[:REPLAN_STEPS, :6]
            local_dose = float(
                np.sqrt(
                    np.mean(
                        np.square(realized / ACTION_SCALES[None, :])
                    )
                )
            )
        else:
            executed = raw.copy()
            local_dose = 0.0
        diagnostics: dict[str, object] = {
            "risk": float("nan"),
            "transition": transition,
            "rotation_probe": np.zeros(3, dtype=np.float64),
            "rotation_debt": np.zeros(3, dtype=np.float64),
            "rotation_dose": 0.0,
            "rotation_capacity": float("nan"),
            "local_correction_dose": local_dose,
            "p4_run": int(transition),
            "p8_since_a4": int(not transition),
        }
        self.previous_plan = selected
        self.previous_actions = executed.copy()
        self._pending_plan = None
        return executed.astype(np.float32), diagnostics


class RateMatchedPeriodicTransitionController(GripperAnchoredTransitionController):
    """Outcome-blind periodic control for directional-capacity experiments.

    One corrected P4 request is issued every ``period`` replans.  Like the
    capacity controller, every P4 immediately follows P8 and executes the
    cached P8 continuous tail, so precision mix and local correction are held
    constant.  Only the placement rule differs.
    """

    def __init__(self, period: int = 12, offset: int = 11) -> None:
        super().__init__()
        if period < 2:
            raise ValueError("period must be at least two")
        if not 1 <= offset < period:
            raise ValueError("offset must be in [1, period)")
        self.period = int(period)
        self.offset = int(offset)
        self.replan = 0
        self.probes = 0

    def select_before_forward(
        self, current_gripper_opening: float
    ) -> tuple[tuple[int, int], float]:
        if self._pending_plan is not None:
            raise RuntimeError("observe_after_forward is required before selecting again")
        opening = float(current_gripper_opening)
        if not np.isfinite(opening):
            raise ValueError("current_gripper_opening must be finite")
        scheduled = self.replan % self.period == self.offset
        anchored = self.previous_plan == (8, 8) and self.previous_actions is not None
        plan = (4, 4) if scheduled and anchored else (8, 8)
        self._pending_plan = plan
        return plan, float(self.replan % self.period) / float(self.period)

    def observe_after_forward(
        self, plan: tuple[int, int], actions: np.ndarray
    ) -> tuple[np.ndarray, dict[str, object]]:
        executed, diagnostics = super().observe_after_forward(plan, actions)
        if bool(diagnostics["transition"]):
            self.probes += 1
        diagnostics["probes"] = int(self.probes)
        diagnostics["period"] = int(self.period)
        diagnostics["period_offset"] = int(self.offset)
        self.replan += 1
        return executed, diagnostics


class FlowPhasePrecisionController:
    """Causal P8F4/P8F8 phase screen with no high-precision prerequisite.

    This controller is intentionally narrower than the locally corrected P4
    controllers above.  Prefix activations remain A8 for every request; only
    the ten-step action-flow precision changes.  Consequently an F4 request
    does not consume a cached A8 action tail and consecutive F4 requests are
    valid.  The two frozen modes form an edge-cut experiment: they use the
    same mechanical threshold and differ only in which side receives F4.
    """

    def __init__(
        self,
        *,
        a4_when_anchored: bool,
        anchored_fraction: float = GRIPPER_ANCHORED_FRACTION,
    ) -> None:
        if not 0.0 < anchored_fraction < 1.0:
            raise ValueError("anchored_fraction must be strictly between 0 and 1")
        self.a4_when_anchored = bool(a4_when_anchored)
        self.anchored_fraction = float(anchored_fraction)
        self.opening_threshold_m = (
            PANDA_GRIPPER_TRAVEL_M * self.anchored_fraction
        )
        self._pending_plan: tuple[int, int] | None = None

    def select_before_forward(
        self, current_gripper_opening: float
    ) -> tuple[tuple[int, int], float]:
        if self._pending_plan is not None:
            raise RuntimeError("observe_after_forward is required before selecting again")
        opening = float(current_gripper_opening)
        if not np.isfinite(opening):
            raise ValueError("current_gripper_opening must be finite")
        anchored = opening <= self.opening_threshold_m
        use_a4 = anchored == self.a4_when_anchored
        plan = (8, 4) if use_a4 else (8, 8)
        self._pending_plan = plan
        # Positive scores denote the mechanically anchored side of the split.
        score = (self.opening_threshold_m - opening) / PANDA_GRIPPER_TRAVEL_M
        return plan, float(score)

    def observe_after_forward(
        self, plan: tuple[int, int], actions: np.ndarray
    ) -> tuple[np.ndarray, dict[str, object]]:
        selected = (int(plan[0]), int(plan[1]))
        if self._pending_plan != selected:
            raise RuntimeError(
                f"observed plan {selected} does not match pending {self._pending_plan}"
            )
        raw = np.asarray(actions, dtype=np.float32)
        if raw.shape != (10, 7) or not np.isfinite(raw).all():
            raise ValueError(f"actions must be finite [10,7], got {raw.shape}")
        self._pending_plan = None
        return raw.copy(), {
            "risk": float("nan"),
            "transition": False,
            "rotation_probe": np.zeros(3, dtype=np.float64),
            "rotation_debt": np.zeros(3, dtype=np.float64),
            "rotation_dose": 0.0,
            "rotation_capacity": float("nan"),
            "local_correction_dose": 0.0,
        }


class KinematicBudgetController:
    """Select a low/high precision pair from a causal plant-motion budget.

    The selector is evaluated before the current policy call.  It uses only
    the preceding executed action chunk and the previous/current proprioceptive
    state.  Its scalar risk is the maximum of two direction-separated terms:

    * translation realization deficit, which rises when contact or a physical
      constraint prevents the commanded EEF displacement;
    * angular acceleration in the preceding plan tail, which anticipates a
      direction-changing rotation phase.

    No task identity, reference trajectory, learned coefficient, extra model
    forward, or action correction is used.  The default pair changes Flow
    precision (P8F4/P8F8); the DyQ production pair changes the dominant Prefix
    precision (P4F4/P8F4) while keeping the validated Flow-A4 floor.
    """

    def __init__(
        self,
        *,
        translation_deficit_threshold: float = (
            KINEMATIC_TRANSLATION_DEFICIT_THRESHOLD
        ),
        angular_acceleration_threshold: float = (
            KINEMATIC_ANGULAR_ACCELERATION_THRESHOLD
        ),
        translation_revision_threshold: float = (
            KINEMATIC_TRANSLATION_REVISION_THRESHOLD
        ),
        rotation_revision_threshold: float = (
            KINEMATIC_ROTATION_REVISION_THRESHOLD
        ),
        use_revision_certificate: bool = True,
        correct_f8_to_f4_transition: bool = False,
        transition_correction_beta: float = 1.0,
        direction_conditioned_translation_gain: bool = False,
        direction_gain_min_observations: int = 4,
        translation_gain_retention: float = 1.0,
        reset_translation_gain_on_release: bool = False,
        low_plan: tuple[int, int] = (8, 4),
        high_plan: tuple[int, int] = (8, 8),
    ) -> None:
        if translation_deficit_threshold <= 0.0:
            raise ValueError("translation_deficit_threshold must be positive")
        if angular_acceleration_threshold <= 0.0:
            raise ValueError("angular_acceleration_threshold must be positive")
        if translation_revision_threshold <= 0.0:
            raise ValueError("translation_revision_threshold must be positive")
        if rotation_revision_threshold <= 0.0:
            raise ValueError("rotation_revision_threshold must be positive")
        self.translation_deficit_threshold = float(
            translation_deficit_threshold
        )
        self.angular_acceleration_threshold = float(
            angular_acceleration_threshold
        )
        self.translation_revision_threshold = float(
            translation_revision_threshold
        )
        self.rotation_revision_threshold = float(rotation_revision_threshold)
        self.use_revision_certificate = bool(use_revision_certificate)
        self.correct_f8_to_f4_transition = bool(correct_f8_to_f4_transition)
        if not np.isfinite(transition_correction_beta) or not (
            0.0 < transition_correction_beta <= 1.0
        ):
            raise ValueError("transition_correction_beta must be in (0,1]")
        self.transition_correction_beta = float(transition_correction_beta)
        if direction_gain_min_observations < 1:
            raise ValueError("direction_gain_min_observations must be positive")
        self.direction_conditioned_translation_gain = bool(
            direction_conditioned_translation_gain
        )
        self.direction_gain_min_observations = int(
            direction_gain_min_observations
        )
        if not 0.0 < translation_gain_retention <= 1.0:
            raise ValueError("translation_gain_retention must be in (0,1]")
        self.translation_gain_retention = float(translation_gain_retention)
        self.reset_translation_gain_on_release = bool(
            reset_translation_gain_on_release
        )
        self.low_plan = (int(low_plan[0]), int(low_plan[1]))
        self.high_plan = (int(high_plan[0]), int(high_plan[1]))
        if self.low_plan == self.high_plan:
            raise ValueError("low/high precision plans must differ")
        if any(
            value not in (2, 4, 8, 16)
            for value in (*self.low_plan, *self.high_plan)
        ):
            raise ValueError("precision plans must use 2/4/8/16-bit activations")
        self.previous_plan: tuple[int, int] | None = None
        self.previous_state: np.ndarray | None = None
        self.previous_actions: np.ndarray | None = None
        self.preprevious_actions: np.ndarray | None = None
        self.free_translation_gain = 0.0
        self.directional_free_translation_gain = np.zeros(6, dtype=np.float64)
        self.directional_gain_observations = np.zeros(6, dtype=np.int64)
        self.last_translation_direction_bin = -1
        self.last_translation_direction_observations = 0
        self.last_translation_gain_baseline = float("nan")
        self.last_translation_gain_reset = False
        self._pending_plan: tuple[int, int] | None = None
        self._pending_state: np.ndarray | None = None
        self.last_translation_deficit = float("nan")
        self.last_angular_acceleration = float("nan")
        self.last_translation_revision = float("nan")
        self.last_rotation_revision = float("nan")

    def _risk(self, current_state: np.ndarray) -> float:
        if self.previous_state is None or self.previous_actions is None:
            return float("inf")

        commanded = np.sum(self.previous_actions[:REPLAN_STEPS, :3], axis=0)
        realized = current_state[:3] - self.previous_state[:3]
        commanded_energy = float(np.vdot(commanded, commanded))
        gain = float(
            np.vdot(realized, commanded)
            / (commanded_energy + KINEMATIC_GAIN_EPS)
        )
        current_opening = float(current_state[-2] - current_state[-1])
        previous_opening = float(
            self.previous_state[-2] - self.previous_state[-1]
        )
        self.last_translation_gain_reset = bool(
            self.reset_translation_gain_on_release
            and current_opening > GRIPPER_ANCHORED_FRACTION * PANDA_GRIPPER_TRAVEL_M
            and previous_opening <= GRIPPER_ANCHORED_FRACTION * PANDA_GRIPPER_TRAVEL_M
        )
        if self.last_translation_gain_reset:
            # A fully reopened gripper marks the end of the preceding physical
            # interaction.  Start a new free-motion plant-gain envelope from
            # the response that was actually observed at that boundary.  In
            # contrast to unconditional temporal decay, the envelope remains
            # frozen throughout grasp/contact and cannot forget a restrictive
            # history merely because several replans elapsed.
            self.free_translation_gain = 0.0
        self.free_translation_gain = max(
            self.translation_gain_retention * self.free_translation_gain,
            gain,
            KINEMATIC_GAIN_EPS,
        )
        direction_axis = int(np.argmax(np.abs(commanded)))
        direction_bin = 2 * direction_axis + int(commanded[direction_axis] < 0.0)
        self.directional_gain_observations[direction_bin] += 1
        self.directional_free_translation_gain[direction_bin] = max(
            self.directional_free_translation_gain[direction_bin],
            gain,
            KINEMATIC_GAIN_EPS,
        )
        use_directional = bool(
            self.direction_conditioned_translation_gain
            and self.directional_gain_observations[direction_bin]
            >= self.direction_gain_min_observations
        )
        gain_baseline = (
            self.directional_free_translation_gain[direction_bin]
            if use_directional
            else self.free_translation_gain
        )
        self.last_translation_direction_bin = direction_bin
        self.last_translation_direction_observations = int(
            self.directional_gain_observations[direction_bin]
        )
        self.last_translation_gain_baseline = float(gain_baseline)
        self.last_translation_deficit = max(
            0.0,
            1.0
            - gain
            / (gain_baseline + KINEMATIC_GAIN_EPS),
        )

        planned_rotation = self.previous_actions[
            REPLAN_STEPS : 2 * REPLAN_STEPS, 3:6
        ]
        self.last_angular_acceleration = float(
            np.mean(np.linalg.norm(np.diff(planned_rotation, axis=0), axis=1))
        )
        kinematic_risk = max(
            self.last_translation_deficit
            / self.translation_deficit_threshold,
            self.last_angular_acceleration
            / self.angular_acceleration_threshold,
        )
        if not self.use_revision_certificate:
            return kinematic_risk
        if self.preprevious_actions is None:
            return float("inf")
        revision = (
            self.previous_actions[:REPLAN_STEPS, :6]
            - self.preprevious_actions[
                REPLAN_STEPS : 2 * REPLAN_STEPS, :6
            ]
        ) / ACTION_SCALES[None, :]
        self.last_translation_revision = float(
            np.sqrt(np.mean(np.square(revision[:, :3])))
        )
        self.last_rotation_revision = float(
            np.sqrt(np.mean(np.square(revision[:, 3:6])))
        )
        return max(
            kinematic_risk,
            self.last_translation_revision
            / self.translation_revision_threshold,
            self.last_rotation_revision
            / self.rotation_revision_threshold,
        )

    def select_before_forward(
        self, current_state: np.ndarray
    ) -> tuple[tuple[int, int], float]:
        if self._pending_plan is not None:
            raise RuntimeError("observe_after_forward is required before selecting again")
        state = np.asarray(current_state, dtype=np.float64)
        if state.shape != (8,) or not np.isfinite(state).all():
            raise ValueError(f"current_state must be finite [8], got {state.shape}")
        risk = self._risk(state)
        plan = self.low_plan if risk <= 1.0 else self.high_plan
        self._pending_plan = plan
        self._pending_state = state.copy()
        return plan, float(risk)

    def observe_after_forward(
        self, plan: tuple[int, int], actions: np.ndarray
    ) -> tuple[np.ndarray, dict[str, object]]:
        selected = (int(plan[0]), int(plan[1]))
        if self._pending_plan != selected or self._pending_state is None:
            raise RuntimeError(
                f"observed plan {selected} does not match pending {self._pending_plan}"
            )
        raw = np.asarray(actions, dtype=np.float32)
        if raw.shape != (10, 7) or not np.isfinite(raw).all():
            raise ValueError(f"actions must be finite [10,7], got {raw.shape}")
        executed = raw.copy()
        local_dose = 0.0
        transition = bool(
            self.correct_f8_to_f4_transition
            and selected == self.low_plan
            and self.previous_plan == self.high_plan
            and self.previous_actions is not None
        )
        if transition:
            revision = (
                raw[:REPLAN_STEPS, :6].astype(np.float64)
                - self.previous_actions[
                    REPLAN_STEPS : 2 * REPLAN_STEPS, :6
                ]
            ) / ACTION_SCALES[None, :]
            executed[:REPLAN_STEPS, :6] = (
                raw[:REPLAN_STEPS, :6].astype(np.float64)
                - self.transition_correction_beta
                * revision
                * ACTION_SCALES[None, :]
            )
            realized = (
                executed[:REPLAN_STEPS, :6]
                - raw[:REPLAN_STEPS, :6]
            )
            local_dose = float(
                np.sqrt(
                    np.mean(
                        np.square(
                            realized
                            / ACTION_SCALES[None, :]
                        )
                    )
                )
            )

        self.previous_state = self._pending_state
        self.preprevious_actions = self.previous_actions
        self.previous_actions = executed.astype(np.float64)
        self.previous_plan = selected
        self._pending_plan = None
        self._pending_state = None
        return executed, {
            "risk": float("nan"),
            "transition": transition,
            "rotation_probe": np.zeros(3, dtype=np.float64),
            "rotation_debt": np.zeros(3, dtype=np.float64),
            "rotation_debt_rms": 0.0,
            "rotation_dose": 0.0,
            "rotation_capacity": float("nan"),
            "local_correction_dose": local_dose,
            "kinematic_translation_deficit": float(
                self.last_translation_deficit
            ),
            "kinematic_angular_acceleration": float(
                self.last_angular_acceleration
            ),
            "kinematic_translation_revision": float(
                self.last_translation_revision
            ),
            "kinematic_rotation_revision": float(
                self.last_rotation_revision
            ),
            "translation_direction_bin": int(
                self.last_translation_direction_bin
            ),
            "translation_direction_observations": int(
                self.last_translation_direction_observations
            ),
            "translation_gain_baseline": float(
                self.last_translation_gain_baseline
            ),
            "translation_gain_reset": bool(
                self.last_translation_gain_reset
            ),
        }


class RuntimeAwareKinematicController(KinematicBudgetController):
    """Analysis-1 debt plus an Analysis-2 directional precision frontier.

    The controller adds exactly one state to the motion-only selector: a
    signed three-value rotation debt.  A4 updates it from the internal QDQ
    projection.  With a frozen plan profile, each executable precision is
    compared against the same translation/rotation motion budget and the
    fastest feasible plan is selected.  This restores structured Prefix A2
    without assuming that bit-width and directional action error are monotone.
    Accumulated debt independently forces the safe fallback, where the frozen
    half-dose Analysis-1 treatment repays it in its negative direction.  There
    is no task ID, phase rule, cooldown, run-length cap, second model call, or
    trajectory bank.
    """

    def __init__(
        self,
        *,
        debt_rms_threshold: float = QUANTVLA_ROTATION_DEBT_RMS_THRESHOLD,
        rotation_retention: float = ROTATION_RETENTION,
        repayment_gamma: float = ROTATION_REPAYMENT_GAMMA,
        motion_budget_scale: float = 1.0,
        plan_profiles: tuple[object, ...] | None = None,
        reference_plan: tuple[int, int] = (8, 4),
        correct_f8_to_f4_transition: bool = False,
        transition_correction_beta: float = 1.0,
        direction_conditioned_translation_gain: bool = False,
        direction_gain_min_observations: int = 4,
        local_rotation_correction: bool = False,
        translation_gain_retention: float = 1.0,
        reset_translation_gain_on_release: bool = False,
    ) -> None:
        if not np.isfinite(motion_budget_scale) or motion_budget_scale <= 0.0:
            raise ValueError("motion_budget_scale must be finite and positive")
        super().__init__(
            translation_deficit_threshold=(
                KINEMATIC_TRANSLATION_DEFICIT_THRESHOLD * motion_budget_scale
            ),
            angular_acceleration_threshold=(
                KINEMATIC_ANGULAR_ACCELERATION_THRESHOLD * motion_budget_scale
            ),
            use_revision_certificate=False,
            correct_f8_to_f4_transition=correct_f8_to_f4_transition,
            transition_correction_beta=transition_correction_beta,
            direction_conditioned_translation_gain=(
                direction_conditioned_translation_gain
            ),
            direction_gain_min_observations=direction_gain_min_observations,
            translation_gain_retention=translation_gain_retention,
            reset_translation_gain_on_release=(
                reset_translation_gain_on_release
            ),
            low_plan=(8, 4),
            high_plan=(8, 8),
        )
        if not np.isfinite(debt_rms_threshold) or debt_rms_threshold <= 0.0:
            raise ValueError("debt_rms_threshold must be finite and positive")
        if not 0.0 <= rotation_retention <= 1.0:
            raise ValueError("rotation_retention must be in [0,1]")
        if not np.isfinite(repayment_gamma) or repayment_gamma <= 0.0:
            raise ValueError("repayment_gamma must be finite and positive")
        self.debt_rms_threshold = float(debt_rms_threshold)
        self.rotation_retention = float(rotation_retention)
        self.repayment_gamma = float(repayment_gamma)
        self.motion_budget_scale = float(motion_budget_scale)
        self.local_rotation_correction = bool(local_rotation_correction)
        self.rotation_debt = np.zeros(3, dtype=np.float64)
        self.last_motion_risk = float("nan")
        self.last_debt_risk = 0.0
        self._pending_debt_trigger = False
        self.plan_profiles = tuple(plan_profiles or ())
        self.reference_plan = (int(reference_plan[0]), int(reference_plan[1]))
        self.last_plan_violation: dict[tuple[int, int], float] = {}
        if self.plan_profiles:
            plans = [self._profile_plan(profile) for profile in self.plan_profiles]
            if len(plans) != len(set(plans)):
                raise ValueError("runtime-aware plan profiles must be unique")
            if self.reference_plan not in plans:
                raise ValueError("reference_plan is absent from plan_profiles")
            fallbacks = [
                profile
                for profile in self.plan_profiles
                if bool(getattr(profile, "safe_fallback", False))
            ]
            if len(fallbacks) != 1:
                raise ValueError("exactly one runtime-aware profile must be fallback")
            self.profile_fallback = self._profile_plan(fallbacks[0])
        else:
            self.profile_fallback = self.high_plan

    @staticmethod
    def _profile_plan(profile: object) -> tuple[int, int]:
        plan = getattr(profile, "plan", None)
        if plan is None:
            raise ValueError("runtime-aware profile must expose a plan")
        return (int(plan[0]), int(plan[1]))

    @staticmethod
    def _profile_value(profile: object, name: str) -> float:
        value = float(getattr(profile, name))
        if not np.isfinite(value) or value < 0.0:
            raise ValueError(f"invalid runtime-aware profile {name}: {value}")
        return value

    def _profile(self, plan: tuple[int, int]) -> object:
        matches = [
            profile
            for profile in self.plan_profiles
            if self._profile_plan(profile) == plan
        ]
        if len(matches) != 1:
            raise KeyError(f"unknown runtime-aware plan: {plan}")
        return matches[0]

    def _profile_violation(
        self,
        profile: object,
        translation_risk: float,
        rotation_risk: float,
    ) -> float:
        reference = self._profile(self.reference_plan)
        reference_translation = max(
            self._profile_value(reference, "translation_error_q90"), EPS
        )
        reference_rotation = max(
            self._profile_value(reference, "rotation_error_q90"), EPS
        )
        translation = (
            translation_risk
            * self._profile_value(profile, "translation_error_q90")
            / reference_translation
        )
        rotation = (
            rotation_risk
            * self._profile_value(profile, "rotation_error_q90")
            / reference_rotation
        )
        return float(max(translation, rotation))

    @staticmethod
    def _rms(vector: np.ndarray) -> float:
        return float(np.sqrt(np.mean(np.square(vector))))

    def select_before_forward(
        self, current_state: np.ndarray
    ) -> tuple[tuple[int, int], float]:
        if self._pending_plan is not None:
            raise RuntimeError("observe_after_forward is required before selecting again")
        state = np.asarray(current_state, dtype=np.float64)
        if state.shape != (8,) or not np.isfinite(state).all():
            raise ValueError(f"current_state must be finite [8], got {state.shape}")
        self.last_motion_risk = self._risk(state)
        retained = self.rotation_retention * self.rotation_debt
        self.last_debt_risk = self._rms(retained) / self.debt_rms_threshold
        self._pending_debt_trigger = self.last_debt_risk > 1.0
        if self.plan_profiles:
            translation_risk = float(
                self.last_translation_deficit
                / self.translation_deficit_threshold
            )
            rotation_risk = float(
                self.last_angular_acceleration
                / self.angular_acceleration_threshold
            )
            self.last_plan_violation = {
                self._profile_plan(profile): self._profile_violation(
                    profile, translation_risk, rotation_risk
                )
                for profile in self.plan_profiles
            }
            feasible = [
                profile
                for profile in self.plan_profiles
                if self.last_plan_violation[self._profile_plan(profile)] <= 1.0
            ]
            if self._pending_debt_trigger or not feasible:
                plan = self.profile_fallback
            else:
                selected = min(
                    feasible,
                    key=lambda profile: float(getattr(profile, "latency_ms")),
                )
                plan = self._profile_plan(selected)
            risk = max(self.last_plan_violation.get(plan, float("inf")), self.last_debt_risk)
        else:
            self.last_plan_violation = {
                self.low_plan: float(self.last_motion_risk),
                self.high_plan: 0.0,
            }
            risk = max(self.last_motion_risk, self.last_debt_risk)
            plan = self.low_plan if risk <= 1.0 else self.high_plan
        self._pending_plan = plan
        self._pending_state = state.copy()
        return plan, float(risk)

    def observe_after_forward(
        self,
        plan: tuple[int, int],
        actions: np.ndarray,
        rotation_residual: np.ndarray | None = None,
    ) -> tuple[np.ndarray, dict[str, object]]:
        selected = (int(plan[0]), int(plan[1]))
        residual = np.zeros(3, dtype=np.float64)
        if rotation_residual is not None:
            residual = np.asarray(rotation_residual, dtype=np.float64)
        if residual.shape != (3,) or not np.isfinite(residual).all():
            raise ValueError(
                f"rotation_residual must be finite [3], got {residual.shape}"
            )

        executed, diagnostics = super().observe_after_forward(selected, actions)
        retained = self.rotation_retention * self.rotation_debt
        dose = 0.0
        capacity = float("nan")
        local_rotation_work = float(np.dot(retained, residual))
        local_rotation_gate = False
        local_rotation_dose = 0.0
        selected_is_fallback = bool(selected[1] != 4)
        if not selected_is_fallback:
            self.rotation_debt = retained + residual
            # Repay the current signed-QDQ rotation proxy only when it is
            # reinforcing the retained historical direction.  Cancelling and
            # orthogonal residuals are left untouched.  The realized action
            # correction is deducted immediately, preventing double counting.
            local_rotation_gate = bool(
                self.local_rotation_correction
                and np.linalg.norm(retained) > EPS
                and np.linalg.norm(residual) > EPS
                and local_rotation_work > 0.0
            )
            if local_rotation_gate:
                scaled_current = self.repayment_gamma * residual
                correct, _, local_rotation_dose, capacity = half_treatments(
                    executed, scaled_current
                )
                realized = _collapsed_realized_rotation(executed, correct)
                self.rotation_debt = (
                    self.repayment_gamma * (retained + residual) + realized
                ) / self.repayment_gamma
                executed = correct.astype(np.float32)
                self.previous_actions = executed.astype(np.float64)
        else:
            self.rotation_debt = retained
            if self._pending_debt_trigger and np.linalg.norm(retained) > EPS:
                scaled = self.repayment_gamma * retained
                correct, _, dose, capacity = half_treatments(executed, scaled)
                realized = _collapsed_realized_rotation(executed, correct)
                self.rotation_debt = (
                    scaled + realized
                ) / self.repayment_gamma
                executed = correct.astype(np.float32)
                # The action actually sent to the plant is the only valid
                # command history for the next kinematic realization test.
                self.previous_actions = executed.astype(np.float64)

        diagnostics.update(
            {
                "risk": float(max(self.last_motion_risk, self.last_debt_risk)),
                "rotation_probe": residual.copy(),
                "rotation_debt": self.rotation_debt.copy(),
                "rotation_debt_rms": self._rms(self.rotation_debt),
                "translation_risk": float(
                    self.last_translation_deficit
                    / self.translation_deficit_threshold
                ),
                "rotation_risk": float(
                    self.last_angular_acceleration
                    / self.angular_acceleration_threshold
                ),
                "motion_risk": float(self.last_motion_risk),
                "debt_risk": float(self.last_debt_risk),
                "debt_trigger": bool(self._pending_debt_trigger),
                "plan_violation": {
                    f"P{prefix}F{flow}": float(value)
                    for (prefix, flow), value in self.last_plan_violation.items()
                },
                "rotation_dose": float(dose),
                "rotation_capacity": float(capacity),
                "local_rotation_work": float(local_rotation_work),
                "local_rotation_gate": bool(local_rotation_gate),
                "local_rotation_dose": float(local_rotation_dose),
            }
        )
        self._pending_debt_trigger = False
        return executed.astype(np.float32), diagnostics


class OneShotGripperProbeController(GripperAnchoredTransitionController):
    """Causal edge cut that permits at most one corrected P4 probe.

    This controller changes no threshold or action correction relative to
    :class:`GripperAnchoredTransitionController`.  It only removes repeated
    P4 exposure, allowing the closed-loop experiment to isolate whether the
    cross-suite failure is caused by accumulation across probes.
    """

    def __init__(
        self,
        anchored_fraction: float = GRIPPER_ANCHORED_FRACTION,
    ) -> None:
        super().__init__(anchored_fraction=anchored_fraction)
        self.probes = 0

    def select_before_forward(
        self, current_gripper_opening: float
    ) -> tuple[tuple[int, int], float]:
        if self._pending_plan is not None:
            raise RuntimeError("observe_after_forward is required before selecting again")
        opening = float(current_gripper_opening)
        if not np.isfinite(opening):
            raise ValueError("current_gripper_opening must be finite")
        anchored = opening <= self.opening_threshold_m
        has_high_precision_anchor = (
            self.previous_plan is not None
            and self.previous_plan[0] == 8
            and self.previous_actions is not None
        )
        admissible = self.probes == 0 and anchored and has_high_precision_anchor
        plan = (4, 4) if admissible else (8, 8)
        self._pending_plan = plan
        score = (self.opening_threshold_m - opening) / PANDA_GRIPPER_TRAVEL_M
        return plan, float(score)

    def observe_after_forward(
        self, plan: tuple[int, int], actions: np.ndarray
    ) -> tuple[np.ndarray, dict[str, object]]:
        executed, diagnostics = super().observe_after_forward(plan, actions)
        if bool(diagnostics["transition"]):
            self.probes += 1
        diagnostics["probes"] = int(self.probes)
        return executed, diagnostics


class PhaseLatchedGripperProbeController(GripperAnchoredTransitionController):
    """Allow one corrected P4 probe per mechanically observed anchored phase.

    The latch is a coarse historical-debt state.  P8 action consistency never
    clears it because a policy can become internally stable at an incorrect
    physical offset.  Permission is renewed only after the gripper leaves the
    anchored region and subsequently enters a new interaction phase.
    """

    def __init__(
        self,
        anchored_fraction: float = GRIPPER_ANCHORED_FRACTION,
        max_probes: int | None = None,
    ) -> None:
        super().__init__(anchored_fraction=anchored_fraction)
        if max_probes is not None and max_probes < 1:
            raise ValueError("max_probes must be positive when provided")
        self.max_probes = max_probes
        self.phase_spent = False
        self.phase_id = -1
        self.was_anchored = False
        self.probes = 0

    def select_before_forward(
        self, current_gripper_opening: float
    ) -> tuple[tuple[int, int], float]:
        if self._pending_plan is not None:
            raise RuntimeError("observe_after_forward is required before selecting again")
        opening = float(current_gripper_opening)
        if not np.isfinite(opening):
            raise ValueError("current_gripper_opening must be finite")
        anchored = opening <= self.opening_threshold_m
        if anchored and not self.was_anchored:
            self.phase_id += 1
            self.phase_spent = False
        elif not anchored:
            self.phase_spent = False
        self.was_anchored = anchored
        has_high_precision_anchor = (
            self.previous_plan is not None
            and self.previous_plan[0] == 8
            and self.previous_actions is not None
        )
        has_global_capacity = self.max_probes is None or self.probes < self.max_probes
        admissible = (
            anchored
            and not self.phase_spent
            and has_high_precision_anchor
            and has_global_capacity
        )
        plan = (4, 4) if admissible else (8, 8)
        self._pending_plan = plan
        score = 1.0 if self.phase_spent else 0.0
        return plan, score

    def observe_after_forward(
        self, plan: tuple[int, int], actions: np.ndarray
    ) -> tuple[np.ndarray, dict[str, object]]:
        executed, diagnostics = super().observe_after_forward(plan, actions)
        if bool(diagnostics["transition"]):
            self.phase_spent = True
            self.probes += 1
        diagnostics["probes"] = int(self.probes)
        diagnostics["phase_id"] = int(self.phase_id)
        diagnostics["phase_spent"] = bool(self.phase_spent)
        return executed, diagnostics


class DirectionalPhaseLatchedGripperProbeController(
    PhaseLatchedGripperProbeController
):
    """One corrected P4 probe per physical phase, gated by P8 plan stability.

    The physical phase latch remains the only historical permission state: a
    stable policy output cannot clear a spent phase.  The directional P8
    overlap is used only *before* the phase's single probe to avoid reusing a
    cached tail while the plan is changing sharply in either translation or
    rotation.  This adds no policy forward and keeps the two Analysis results
    separate: the gripper defines the temporal scope, while per-axis chunk
    revision supplies the step-wise admission certificate.
    """

    def __init__(
        self,
        anchored_fraction: float = GRIPPER_ANCHORED_FRACTION,
        translation_threshold: float = P8_TRANSLATION_RECOVERY_THRESHOLD,
        rotation_threshold: float = P8_ROTATION_RECOVERY_THRESHOLD,
        max_probes: int | None = None,
    ) -> None:
        super().__init__(
            anchored_fraction=anchored_fraction,
            max_probes=max_probes,
        )
        if not np.isfinite(translation_threshold) or translation_threshold <= 0.0:
            raise ValueError("translation_threshold must be finite and positive")
        if not np.isfinite(rotation_threshold) or rotation_threshold <= 0.0:
            raise ValueError("rotation_threshold must be finite and positive")
        self.translation_threshold = float(translation_threshold)
        self.rotation_threshold = float(rotation_threshold)
        self.translation_revision = float("nan")
        self.rotation_revision = float("nan")
        self.direction_certified = False

    def select_before_forward(
        self, current_gripper_opening: float
    ) -> tuple[tuple[int, int], float]:
        if self._pending_plan is not None:
            raise RuntimeError("observe_after_forward is required before selecting again")
        opening = float(current_gripper_opening)
        if not np.isfinite(opening):
            raise ValueError("current_gripper_opening must be finite")
        anchored = opening <= self.opening_threshold_m
        entered_phase = bool(anchored and not self.was_anchored)
        if entered_phase:
            self.phase_id += 1
            self.phase_spent = False
            # A certificate measured before the physical transition must not
            # authorize a probe after it.
            self.direction_certified = False
        elif not anchored:
            self.phase_spent = False
            self.direction_certified = False
        self.was_anchored = anchored

        has_high_precision_anchor = (
            self.previous_plan is not None
            and self.previous_plan[0] == 8
            and self.previous_actions is not None
        )
        has_global_capacity = self.max_probes is None or self.probes < self.max_probes
        admissible = (
            anchored
            and not self.phase_spent
            and has_high_precision_anchor
            and self.direction_certified
            and has_global_capacity
        )
        plan = (4, 4) if admissible else (8, 8)
        self._pending_plan = plan
        if np.isfinite(self.translation_revision) and np.isfinite(
            self.rotation_revision
        ):
            score = max(
                self.translation_revision / self.translation_threshold,
                self.rotation_revision / self.rotation_threshold,
            )
        else:
            score = float("nan")
        return plan, float(score)

    def observe_after_forward(
        self, plan: tuple[int, int], actions: np.ndarray
    ) -> tuple[np.ndarray, dict[str, object]]:
        selected = (int(plan[0]), int(plan[1]))
        raw = np.asarray(actions, dtype=np.float32)
        if raw.shape != (10, 7) or not np.isfinite(raw).all():
            raise ValueError(f"actions must be finite [10,7], got {raw.shape}")
        previous_plan = self.previous_plan
        previous_actions = (
            None if self.previous_actions is None else self.previous_actions.copy()
        )
        executed, diagnostics = super().observe_after_forward(selected, raw)

        if (
            selected == (8, 8)
            and previous_plan == (8, 8)
            and previous_actions is not None
            and self.was_anchored
        ):
            (
                _,
                self.translation_revision,
                self.rotation_revision,
            ) = overlap_revision_components(previous_actions, raw)
            self.direction_certified = bool(
                self.translation_revision <= self.translation_threshold
                and self.rotation_revision <= self.rotation_threshold
            )
        elif selected == (4, 4):
            # The certificate is consumed by the sole probe.  It cannot clear
            # the phase latch or authorize a repeated low-precision exposure.
            self.direction_certified = False

        diagnostics["recovery_translation_revision"] = float(
            self.translation_revision
        )
        diagnostics["recovery_rotation_revision"] = float(self.rotation_revision)
        diagnostics["recovery_certified"] = bool(self.direction_certified)
        diagnostics["direction_translation_threshold"] = float(
            self.translation_threshold
        )
        diagnostics["direction_rotation_threshold"] = float(
            self.rotation_threshold
        )
        return executed, diagnostics


class DirectionalDebtBudgetController(GripperAnchoredTransitionController):
    """Spend a per-axis plan-staleness budget within each physical phase.

    Consecutive P8 chunks estimate the translation/rotation change of the
    cached tail that a corrected P4 request would execute.  A P4 probe spends
    that signed-axis magnitude from a phase-local debt account.  Subsequent P8
    agreement may estimate the next increment but never erases debt already
    spent; only leaving the mechanically anchored phase resets the account.

    This is the continuous counterpart of the conservative one-bit phase
    latch.  It has no learned parameters, task identity, extra forward, or
    outcome-fitted probe cap.  The two capacities are the independently
    frozen P8F8 translation/rotation q95 bands.
    """

    def __init__(
        self,
        anchored_fraction: float = GRIPPER_ANCHORED_FRACTION,
        translation_budget: float = CORRECTED_P4_TRANSLATION_DEBT_CAPACITY,
        rotation_budget: float = CORRECTED_P4_ROTATION_DEBT_CAPACITY,
        max_probes: int | None = None,
    ) -> None:
        super().__init__(anchored_fraction=anchored_fraction)
        if not np.isfinite(translation_budget) or translation_budget <= 0.0:
            raise ValueError("translation_budget must be finite and positive")
        if not np.isfinite(rotation_budget) or rotation_budget <= 0.0:
            raise ValueError("rotation_budget must be finite and positive")
        if max_probes is not None and max_probes < 1:
            raise ValueError("max_probes must be positive when provided")
        self.translation_budget = float(translation_budget)
        self.rotation_budget = float(rotation_budget)
        self.max_probes = max_probes
        self.translation_debt = 0.0
        self.rotation_debt_scalar = 0.0
        self.translation_revision = float("nan")
        self.rotation_revision = float("nan")
        self.direction_certified = False
        self.was_anchored = False
        self.phase_id = -1
        self.probes = 0
        self.phase_probes = 0

    def _reset_phase_debt(self) -> None:
        self.translation_debt = 0.0
        self.rotation_debt_scalar = 0.0
        self.translation_revision = float("nan")
        self.rotation_revision = float("nan")
        self.direction_certified = False
        self.phase_probes = 0

    def select_before_forward(
        self, current_gripper_opening: float
    ) -> tuple[tuple[int, int], float]:
        if self._pending_plan is not None:
            raise RuntimeError("observe_after_forward is required before selecting again")
        opening = float(current_gripper_opening)
        if not np.isfinite(opening):
            raise ValueError("current_gripper_opening must be finite")
        anchored = opening <= self.opening_threshold_m
        if anchored and not self.was_anchored:
            self.phase_id += 1
            self._reset_phase_debt()
        elif not anchored and self.was_anchored:
            self._reset_phase_debt()
        self.was_anchored = anchored

        projected_translation = self.translation_debt + self.translation_revision
        projected_rotation = self.rotation_debt_scalar + self.rotation_revision
        within_budget = bool(
            np.isfinite(projected_translation)
            and np.isfinite(projected_rotation)
            and projected_translation <= self.translation_budget
            and projected_rotation <= self.rotation_budget
        )
        has_high_precision_anchor = (
            self.previous_plan == (8, 8) and self.previous_actions is not None
        )
        has_global_capacity = self.max_probes is None or self.probes < self.max_probes
        admissible = (
            anchored
            and has_high_precision_anchor
            and self.direction_certified
            and within_budget
            and has_global_capacity
        )
        plan = (4, 4) if admissible else (8, 8)
        self._pending_plan = plan
        if np.isfinite(projected_translation) and np.isfinite(projected_rotation):
            score = max(
                projected_translation / self.translation_budget,
                projected_rotation / self.rotation_budget,
            )
        else:
            score = float("nan")
        return plan, float(score)

    def observe_after_forward(
        self, plan: tuple[int, int], actions: np.ndarray
    ) -> tuple[np.ndarray, dict[str, object]]:
        selected = (int(plan[0]), int(plan[1]))
        raw = np.asarray(actions, dtype=np.float32)
        if raw.shape != (10, 7) or not np.isfinite(raw).all():
            raise ValueError(f"actions must be finite [10,7], got {raw.shape}")
        previous_plan = self.previous_plan
        previous_actions = (
            None if self.previous_actions is None else self.previous_actions.copy()
        )
        executed, diagnostics = super().observe_after_forward(selected, raw)

        if selected == (4, 4):
            if not self.direction_certified:
                raise RuntimeError("P4 probe consumed without a direction certificate")
            self.translation_debt += self.translation_revision
            self.rotation_debt_scalar += self.rotation_revision
            self.probes += 1
            self.phase_probes += 1
            self.direction_certified = False
        elif (
            selected == (8, 8)
            and previous_plan == (8, 8)
            and previous_actions is not None
            and self.was_anchored
        ):
            (
                _,
                self.translation_revision,
                self.rotation_revision,
            ) = overlap_revision_components(previous_actions, raw)
            self.direction_certified = bool(
                self.translation_debt + self.translation_revision
                <= self.translation_budget
                and self.rotation_debt_scalar + self.rotation_revision
                <= self.rotation_budget
            )

        diagnostics["probes"] = int(self.probes)
        diagnostics["phase_id"] = int(self.phase_id)
        diagnostics["phase_spent"] = bool(
            self.translation_debt >= self.translation_budget
            or self.rotation_debt_scalar >= self.rotation_budget
        )
        diagnostics["recovery_translation_revision"] = float(
            self.translation_revision
        )
        diagnostics["recovery_rotation_revision"] = float(self.rotation_revision)
        diagnostics["recovery_certified"] = bool(self.direction_certified)
        diagnostics["direction_translation_debt"] = float(self.translation_debt)
        diagnostics["direction_rotation_debt"] = float(self.rotation_debt_scalar)
        diagnostics["direction_translation_budget"] = float(self.translation_budget)
        diagnostics["direction_rotation_budget"] = float(self.rotation_budget)
        diagnostics["phase_probes"] = int(self.phase_probes)
        return executed, diagnostics


def overlap_revision_nrmse(
    previous_actions: np.ndarray, current_actions: np.ndarray
) -> float:
    """Continuous-action revision between consecutive overlapping chunks."""

    previous = np.asarray(previous_actions, dtype=np.float64)
    current = np.asarray(current_actions, dtype=np.float64)
    if previous.shape != (10, 7) or current.shape != (10, 7):
        raise ValueError(
            "overlap chunks must both have shape [10,7], "
            f"got {previous.shape}/{current.shape}"
        )
    revision = current[:REPLAN_STEPS, :6] - previous[
        REPLAN_STEPS : 2 * REPLAN_STEPS, :6
    ]
    return float(
        np.sqrt(np.mean(np.square(revision / ACTION_SCALES[None, :])))
    )


def overlap_revision_components(
    previous_actions: np.ndarray, current_actions: np.ndarray
) -> tuple[float, float, float]:
    """Return total, translation and rotation overlap revisions."""

    previous = np.asarray(previous_actions, dtype=np.float64)
    current = np.asarray(current_actions, dtype=np.float64)
    if previous.shape != (10, 7) or current.shape != (10, 7):
        raise ValueError(
            "overlap chunks must both have shape [10,7], "
            f"got {previous.shape}/{current.shape}"
        )
    revision = current[:REPLAN_STEPS, :6] - previous[
        REPLAN_STEPS : 2 * REPLAN_STEPS, :6
    ]
    normalized = revision / ACTION_SCALES[None, :]
    return (
        float(np.sqrt(np.mean(np.square(normalized)))),
        float(np.sqrt(np.mean(np.square(normalized[:, :3])))),
        float(np.sqrt(np.mean(np.square(normalized[:, 3:6])))),
    )


class RecoveryCertifiedProbeController(GripperAnchoredTransitionController):
    """Permit repeated corrected P4 probes only after observed P8 recovery.

    A corrected P4 intervention is always followed by two P8F8 replans.  The
    second P8 supplies a same-precision overlap revision relative to the first
    P8.  Another P4 probe is admissible only after that revision returns below
    the independently frozen P8F8 error-band threshold.  Thus generic action
    overlap is not treated as an error-state estimator; it is used narrowly as
    a post-intervention recovery certificate.
    """

    def __init__(
        self,
        anchored_fraction: float = GRIPPER_ANCHORED_FRACTION,
        recovery_threshold: float = P8_RECOVERY_REVISION_THRESHOLD,
        max_probes: int | None = None,
    ) -> None:
        super().__init__(anchored_fraction=anchored_fraction)
        if not np.isfinite(recovery_threshold) or recovery_threshold <= 0.0:
            raise ValueError("recovery_threshold must be finite and positive")
        self.recovery_threshold = float(recovery_threshold)
        if max_probes is not None and max_probes < 1:
            raise ValueError("max_probes must be positive when provided")
        self.max_probes = max_probes
        self.probes = 0
        self.p8_after_probe = 0
        self.recovery_revision = float("nan")
        self.recovery_translation_revision = float("nan")
        self.recovery_rotation_revision = float("nan")
        self.recovery_certified = True

    def select_before_forward(
        self, current_gripper_opening: float
    ) -> tuple[tuple[int, int], float]:
        if self._pending_plan is not None:
            raise RuntimeError("observe_after_forward is required before selecting again")
        opening = float(current_gripper_opening)
        if not np.isfinite(opening):
            raise ValueError("current_gripper_opening must be finite")
        anchored = opening <= self.opening_threshold_m
        has_high_precision_anchor = (
            self.previous_plan is not None
            and self.previous_plan[0] == 8
            and self.previous_actions is not None
        )
        forced_recovery = self.probes > 0 and self.p8_after_probe < 2
        admissible = (
            anchored
            and has_high_precision_anchor
            and not forced_recovery
            and self.recovery_certified
            and (self.max_probes is None or self.probes < self.max_probes)
        )
        plan = (4, 4) if admissible else (8, 8)
        self._pending_plan = plan
        return plan, float(self.recovery_revision)

    def observe_after_forward(
        self, plan: tuple[int, int], actions: np.ndarray
    ) -> tuple[np.ndarray, dict[str, object]]:
        selected = (int(plan[0]), int(plan[1]))
        raw = np.asarray(actions, dtype=np.float32)
        if raw.shape != (10, 7) or not np.isfinite(raw).all():
            raise ValueError(f"actions must be finite [10,7], got {raw.shape}")

        previous_plan = self.previous_plan
        previous_actions = (
            None if self.previous_actions is None else self.previous_actions.copy()
        )
        executed, diagnostics = super().observe_after_forward(selected, raw)

        if selected == (4, 4):
            self.probes += 1
            self.p8_after_probe = 0
            self.recovery_revision = float("nan")
            self.recovery_translation_revision = float("nan")
            self.recovery_rotation_revision = float("nan")
            self.recovery_certified = False
        elif self.probes > 0:
            self.p8_after_probe += 1
            if (
                previous_plan == (8, 8)
                and previous_actions is not None
            ):
                (
                    self.recovery_revision,
                    self.recovery_translation_revision,
                    self.recovery_rotation_revision,
                ) = overlap_revision_components(
                    previous_actions, raw
                )
                self.recovery_certified = (
                    self.recovery_revision <= self.recovery_threshold
                )
            else:
                self.recovery_certified = False

        diagnostics["risk"] = float(self.recovery_revision)
        diagnostics["probes"] = int(self.probes)
        diagnostics["p8_after_probe"] = int(self.p8_after_probe)
        diagnostics["recovery_revision"] = float(self.recovery_revision)
        diagnostics["recovery_translation_revision"] = float(
            self.recovery_translation_revision
        )
        diagnostics["recovery_rotation_revision"] = float(
            self.recovery_rotation_revision
        )
        diagnostics["recovery_certified"] = bool(self.recovery_certified)
        diagnostics["recovery_threshold"] = float(self.recovery_threshold)
        return executed, diagnostics


class DirectionalRecoveryCertifiedProbeController(
    RecoveryCertifiedProbeController
):
    """Recovery probe with separate translation and rotation certificates."""

    def __init__(
        self,
        anchored_fraction: float = GRIPPER_ANCHORED_FRACTION,
        translation_threshold: float = P8_TRANSLATION_RECOVERY_THRESHOLD,
        rotation_threshold: float = P8_ROTATION_RECOVERY_THRESHOLD,
        max_probes: int | None = None,
    ) -> None:
        super().__init__(
            anchored_fraction=anchored_fraction,
            recovery_threshold=P8_RECOVERY_REVISION_THRESHOLD,
            max_probes=max_probes,
        )
        if translation_threshold <= 0.0 or rotation_threshold <= 0.0:
            raise ValueError("directional recovery thresholds must be positive")
        self.translation_threshold = float(translation_threshold)
        self.rotation_threshold = float(rotation_threshold)

    def observe_after_forward(
        self, plan: tuple[int, int], actions: np.ndarray
    ) -> tuple[np.ndarray, dict[str, object]]:
        executed, diagnostics = super().observe_after_forward(plan, actions)
        if np.isfinite(self.recovery_translation_revision) and np.isfinite(
            self.recovery_rotation_revision
        ):
            self.recovery_certified = bool(
                self.recovery_translation_revision <= self.translation_threshold
                and self.recovery_rotation_revision <= self.rotation_threshold
            )
        diagnostics["recovery_certified"] = bool(self.recovery_certified)
        diagnostics["recovery_translation_threshold"] = float(
            self.translation_threshold
        )
        diagnostics["recovery_rotation_threshold"] = float(
            self.rotation_threshold
        )
        return executed, diagnostics


class SignedLowBitRecoveryProbeController:
    """Use an actually executed P8F4 request as a causal recovery probe.

    The controller alternates a safe P8F8 anchor with an *uncorrected* P8F4
    probe. At the following P8F8 replan it compares the time-aligned signed
    vectors ``q = low[:5] - anchor[5:10]`` and
    ``r = recovery[:5] - low[5:10]``. A new low-bit probe is admissible only
    when ``q + r`` contracts relative to ``q`` in translation and rotation.
    """

    HIGH_PLAN = (8, 8)
    LOW_PLAN = (8, 4)
    _NUMERICAL_EPS = 1.0e-12

    def __init__(self) -> None:
        self.previous_plan: tuple[int, int] | None = None
        self.previous_actions: np.ndarray | None = None
        self._pending_plan: tuple[int, int] | None = None
        self.awaiting_response = False
        self.frozen_high = False
        self.probes = 0
        self.recovery_revision = float("nan")
        self.recovery_translation_revision = float("nan")
        self.recovery_rotation_revision = float("nan")
        self.recovery_parallel_gain = float("nan")
        self.recovery_translation_parallel_gain = float("nan")
        self.recovery_rotation_parallel_gain = float("nan")
        self.recovery_certified = True
        self._probe: np.ndarray | None = None

    def select_before_forward(
        self, current_gripper_opening: float
    ) -> tuple[tuple[int, int], float]:
        del current_gripper_opening
        if self._pending_plan is not None:
            raise RuntimeError("observe_after_forward is required before selecting again")
        if self.previous_plan is None or self.awaiting_response or self.frozen_high:
            plan = self.HIGH_PLAN
        else:
            if self.previous_plan != self.HIGH_PLAN:
                raise RuntimeError("a low-bit probe requires a preceding P8F8 anchor")
            plan = self.LOW_PLAN
        self._pending_plan = plan
        risk = max(
            self.recovery_translation_revision,
            self.recovery_rotation_revision,
        )
        return plan, float(risk)

    @classmethod
    def _response_stats(
        cls, probe: np.ndarray, response: np.ndarray
    ) -> tuple[float, float]:
        q = np.asarray(probe, dtype=np.float64).reshape(-1)
        r = np.asarray(response, dtype=np.float64).reshape(-1)
        if q.shape != r.shape or not np.isfinite(q).all() or not np.isfinite(r).all():
            raise ValueError("probe and response must be finite and shape matched")
        energy = float(np.dot(q, q))
        if energy <= cls._NUMERICAL_EPS:
            return 0.0, 0.0
        residual_ratio = float(np.linalg.norm(q + r) / np.sqrt(energy))
        parallel_gain = float(-np.dot(r, q) / energy)
        return residual_ratio, parallel_gain

    def observe_after_forward(
        self, plan: tuple[int, int], actions: np.ndarray
    ) -> tuple[np.ndarray, dict[str, object]]:
        selected = (int(plan[0]), int(plan[1]))
        if selected != self._pending_plan:
            raise RuntimeError(
                f"observed plan {selected} does not match pending {self._pending_plan}"
            )
        raw = np.asarray(actions, dtype=np.float32)
        if raw.shape != (10, 7) or not np.isfinite(raw).all():
            raise ValueError(f"actions must be finite [10,7], got {raw.shape}")

        response_observed = False
        if selected == self.LOW_PLAN:
            if self.previous_plan != self.HIGH_PLAN or self.previous_actions is None:
                raise RuntimeError("P8F4 probe lacks a preceding P8F8 anchor")
            self._probe = (
                raw[:REPLAN_STEPS, :6]
                - self.previous_actions[REPLAN_STEPS : 2 * REPLAN_STEPS, :6]
            ) / ACTION_SCALES[None, :]
            self.awaiting_response = True
            self.probes += 1
            self.recovery_certified = False
        elif selected == self.HIGH_PLAN and self.awaiting_response:
            if self.previous_plan != self.LOW_PLAN or self.previous_actions is None:
                raise RuntimeError("P8F8 recovery lacks the preceding P8F4 probe")
            if self._probe is None:
                raise RuntimeError("signed low-bit probe vector is missing")
            response = (
                raw[:REPLAN_STEPS, :6]
                - self.previous_actions[REPLAN_STEPS : 2 * REPLAN_STEPS, :6]
            ) / ACTION_SCALES[None, :]
            (
                self.recovery_revision,
                self.recovery_parallel_gain,
            ) = self._response_stats(self._probe, response)
            (
                self.recovery_translation_revision,
                self.recovery_translation_parallel_gain,
            ) = self._response_stats(self._probe[:, :3], response[:, :3])
            (
                self.recovery_rotation_revision,
                self.recovery_rotation_parallel_gain,
            ) = self._response_stats(self._probe[:, 3:6], response[:, 3:6])
            self.recovery_certified = bool(
                self.recovery_translation_revision < 1.0
                and self.recovery_rotation_revision < 1.0
            )
            self.frozen_high = not self.recovery_certified
            self.awaiting_response = False
            self._probe = None
            response_observed = True

        executed = raw.copy()
        risk = max(
            self.recovery_translation_revision,
            self.recovery_rotation_revision,
        )
        diagnostics: dict[str, object] = {
            "risk": float(risk),
            "transition": selected == self.LOW_PLAN,
            "rotation_probe": np.zeros(3, dtype=np.float64),
            "rotation_debt": np.zeros(3, dtype=np.float64),
            "rotation_dose": 0.0,
            "rotation_capacity": float("nan"),
            "local_correction_dose": 0.0,
            "recovery_revision": float(self.recovery_revision),
            "recovery_translation_revision": float(
                self.recovery_translation_revision
            ),
            "recovery_rotation_revision": float(self.recovery_rotation_revision),
            "recovery_parallel_gain": float(self.recovery_parallel_gain),
            "recovery_translation_parallel_gain": float(
                self.recovery_translation_parallel_gain
            ),
            "recovery_rotation_parallel_gain": float(
                self.recovery_rotation_parallel_gain
            ),
            "recovery_certified": bool(self.recovery_certified),
            "recovery_response_observed": bool(response_observed),
            "probes": int(self.probes),
            "frozen_high": bool(self.frozen_high),
        }
        self.previous_plan = selected
        self.previous_actions = executed.copy()
        self._pending_plan = None
        return executed, diagnostics


class PlanEncodedBudgetController:
    """Minimal axis-separated budget certificate for P8F4/P8F8.

    Translation is protected *before* the current forward by the prospectively
    confirmed terminal-motion reserve in the preceding action chunk.  A low
    P8F4 result is then accepted only when its current signed rotation residual
    is opposed by the current overlap revision.  Rejection asks the caller to
    rerun the same request at P8F8 before any low-bit action is executed.

    The controller keeps only the Analysis-1 three-value signed rotation debt.
    It has no task identity, progress, trajectory bank, learned coefficient, or
    reference-model output.  The zero rotation-alignment boundary is physical,
    not fitted: positive means that replanning works against the error.
    """

    HIGH_PLAN = (8, 8)
    LOW_PLAN = (8, 4)

    def __init__(
        self,
        *,
        translation_reserve_threshold: float = (
            TRANSLATION_TERMINAL_RESERVE_THRESHOLD
        ),
        rotation_alignment_threshold: float = 0.0,
        rotation_retention: float = ROTATION_RETENTION,
        debt_rms_threshold: float = QUANTVLA_ROTATION_DEBT_RMS_THRESHOLD,
        correct_failed_rotation: bool = False,
        rotation_correction_beta: float = 0.5,
    ) -> None:
        if not np.isfinite(translation_reserve_threshold) or (
            translation_reserve_threshold < 0.0
        ):
            raise ValueError("translation reserve threshold must be nonnegative")
        if not np.isfinite(rotation_alignment_threshold):
            raise ValueError("rotation alignment threshold must be finite")
        if not 0.0 <= rotation_retention <= 1.0:
            raise ValueError("rotation retention must be in [0,1]")
        if not np.isfinite(debt_rms_threshold) or debt_rms_threshold <= 0.0:
            raise ValueError("debt RMS threshold must be positive")
        self.translation_reserve_threshold = float(
            translation_reserve_threshold
        )
        self.rotation_alignment_threshold = float(
            rotation_alignment_threshold
        )
        self.rotation_retention = float(rotation_retention)
        self.debt_rms_threshold = float(debt_rms_threshold)
        self.correct_failed_rotation = bool(correct_failed_rotation)
        if not 0.0 < rotation_correction_beta <= 1.0:
            raise ValueError("rotation correction beta must be in (0,1]")
        self.rotation_correction_beta = float(rotation_correction_beta)
        self.previous_actions: np.ndarray | None = None
        self.previous_plan: tuple[int, int] | None = None
        self.rotation_debt = np.zeros(3, dtype=np.float64)
        self._pending_plan: tuple[int, int] | None = None
        self._pending_retained = np.zeros(3, dtype=np.float64)
        self._pending_low_accepted: bool | None = None
        self._pending_residual = np.zeros(3, dtype=np.float64)
        self.last_translation_reserve = 0.0
        self.last_rotation_alignment = float("nan")
        self.last_debt_risk = 0.0
        self.low_attempts = 0
        self.low_accepts = 0
        self.high_retries = 0

    @staticmethod
    def _rms(vector: np.ndarray) -> float:
        return float(np.sqrt(np.mean(np.square(vector))))

    def select_before_forward(self) -> tuple[tuple[int, int], float]:
        if self._pending_plan is not None:
            raise RuntimeError("observe_after_forward is required before selecting again")
        self._pending_retained = self.rotation_retention * self.rotation_debt
        self.last_debt_risk = (
            self._rms(self._pending_retained) / self.debt_rms_threshold
        )
        self.last_translation_reserve = (
            0.0
            if self.previous_actions is None
            else float(np.linalg.norm(self.previous_actions[-1, :3]))
        )
        translation_safe = bool(
            self.last_translation_reserve
            >= self.translation_reserve_threshold
        )
        plan = (
            self.LOW_PLAN
            if translation_safe and self.last_debt_risk <= 1.0
            else self.HIGH_PLAN
        )
        self._pending_plan = plan
        self._pending_low_accepted = None
        self._pending_residual.fill(0.0)
        translation_risk = (
            self.translation_reserve_threshold
            / max(self.last_translation_reserve, EPS)
        )
        return plan, float(max(translation_risk, self.last_debt_risk))

    def assess_low_result(
        self,
        actions: np.ndarray,
        rotation_residual: np.ndarray,
    ) -> tuple[bool, float]:
        if self._pending_plan != self.LOW_PLAN:
            raise RuntimeError("rotation certificate requires a pending P8F4")
        if self.previous_actions is None:
            raise RuntimeError("rotation certificate lacks the preceding chunk")
        raw = np.asarray(actions, dtype=np.float64)
        residual = np.asarray(rotation_residual, dtype=np.float64)
        if raw.shape != (10, 7) or not np.isfinite(raw).all():
            raise ValueError("low actions must be finite [10,7]")
        if residual.shape != (3,) or not np.isfinite(residual).all():
            raise ValueError("rotation residual must be finite [3]")
        revision = (
            raw[:REPLAN_STEPS, 3:6]
            - self.previous_actions[REPLAN_STEPS : 2 * REPLAN_STEPS, 3:6]
        ) / np.asarray(ACTION_SCALES[3:6], dtype=np.float64)[None, :]
        revision_direction = np.mean(revision, axis=0)
        denominator = float(
            np.linalg.norm(revision_direction) * np.linalg.norm(residual)
        )
        alignment = (
            0.0
            if denominator <= EPS
            else float(-np.dot(revision_direction, residual) / denominator)
        )
        candidate_debt = self._pending_retained + residual
        debt_safe = self._rms(candidate_debt) <= self.debt_rms_threshold
        accepted = bool(
            alignment > self.rotation_alignment_threshold and debt_safe
        )
        self.last_rotation_alignment = alignment
        self._pending_low_accepted = accepted
        self._pending_residual = residual.copy()
        self.low_attempts += 1
        if accepted:
            self.low_accepts += 1
        else:
            self.high_retries += 1
        return accepted, alignment

    def observe_after_forward(
        self,
        executed_plan: tuple[int, int],
        actions: np.ndarray,
    ) -> tuple[np.ndarray, dict[str, object]]:
        if self._pending_plan is None:
            raise RuntimeError("select_before_forward is required")
        selected = (int(executed_plan[0]), int(executed_plan[1]))
        raw = np.asarray(actions, dtype=np.float32)
        if raw.shape != (10, 7) or not np.isfinite(raw).all():
            raise ValueError("executed actions must be finite [10,7]")
        attempted_low = self._pending_plan == self.LOW_PLAN
        if attempted_low:
            if self._pending_low_accepted is None:
                raise RuntimeError("pending P8F4 result was not assessed")
            expected = (
                self.LOW_PLAN
                if self._pending_low_accepted or self.correct_failed_rotation
                else self.HIGH_PLAN
            )
            if selected != expected:
                raise RuntimeError(
                    f"executed plan {selected} does not match certificate {expected}"
                )
        elif selected != self.HIGH_PLAN:
            raise RuntimeError("a protected high request must execute P8F8")

        executed = raw.copy()
        local_dose = 0.0
        rotation_tail_corrected = bool(
            attempted_low
            and not self._pending_low_accepted
            and self.correct_failed_rotation
        )
        if rotation_tail_corrected:
            assert self.previous_actions is not None
            before = executed[:REPLAN_STEPS, 3:6].astype(np.float64)
            replacement = self.previous_actions[
                REPLAN_STEPS : 2 * REPLAN_STEPS, 3:6
            ]
            executed[:REPLAN_STEPS, 3:6] = (
                before
                + self.rotation_correction_beta * (replacement - before)
            )
            realized = (
                executed[:REPLAN_STEPS, 3:6].astype(np.float64) - before
            ) / np.asarray(ACTION_SCALES[3:6], dtype=np.float64)[None, :]
            local_dose = float(np.sqrt(np.mean(np.square(realized))))

        if attempted_low and self._pending_low_accepted:
            self.rotation_debt = (
                self._pending_retained + self._pending_residual
            )
        else:
            self.rotation_debt = self._pending_retained.copy()
        self.previous_actions = executed.astype(np.float64)
        self.previous_plan = selected
        diagnostics: dict[str, object] = {
            "risk": float(max(self.last_debt_risk, 0.0)),
            "transition": bool(attempted_low),
            "rotation_probe": self._pending_residual.copy(),
            "rotation_debt": self.rotation_debt.copy(),
            "rotation_debt_rms": self._rms(self.rotation_debt),
            "rotation_dose": 0.0,
            "rotation_capacity": float("nan"),
            "local_correction_dose": local_dose,
            "rotation_tail_corrected": rotation_tail_corrected,
            "translation_terminal_reserve": float(
                self.last_translation_reserve
            ),
            "rotation_revision_alignment": float(
                self.last_rotation_alignment
            ),
            "low_attempted": bool(attempted_low),
            "low_accepted": bool(
                attempted_low and self._pending_low_accepted
            ),
            "high_retry": bool(
                attempted_low
                and not self._pending_low_accepted
                and not self.correct_failed_rotation
            ),
            "low_attempts": int(self.low_attempts),
            "low_accepts": int(self.low_accepts),
            "high_retries": int(self.high_retries),
            # Reuse the generic recovery-diagnostic storage in the LIBERO
            # benchmark so the immutable episode records this new certificate
            # without introducing a second output schema.
            "recovery_revision": float("nan"),
            "recovery_translation_revision": float(
                self.last_translation_reserve
            ),
            "recovery_rotation_revision": float(
                self.last_rotation_alignment
            ),
            "recovery_parallel_gain": float("nan"),
            "recovery_translation_parallel_gain": float(
                self.last_translation_reserve
            ),
            "recovery_rotation_parallel_gain": float(
                self.last_rotation_alignment
            ),
            "recovery_response_observed": bool(attempted_low),
            "recovery_certified": bool(
                attempted_low and self._pending_low_accepted
            ),
            "frozen_high": bool(
                attempted_low and not self._pending_low_accepted
            ),
            "probes": int(self.low_attempts),
        }
        self._pending_plan = None
        self._pending_low_accepted = None
        self._pending_residual.fill(0.0)
        return executed, diagnostics


class RateMatchedPlanEncodedController(PlanEncodedBudgetController):
    """Outcome-blind Flow-A4 placement with identical rotation correction.

    A deterministic Beatty sequence fixes the P8F4 rate.  The post-forward
    signed-rotation certificate and half-tail correction are inherited without
    modification, isolating the value of the terminal-reserve placement rule.
    """

    def __init__(self, *, low_fraction: float = 0.4831, **kwargs: object) -> None:
        if not 0.0 < float(low_fraction) < 1.0:
            raise ValueError("low_fraction must be in (0,1)")
        super().__init__(correct_failed_rotation=True, **kwargs)
        self.low_fraction = float(low_fraction)
        self._eligible_replans = 0

    def select_before_forward(self) -> tuple[tuple[int, int], float]:
        if self._pending_plan is not None:
            raise RuntimeError("observe_after_forward is required before selecting again")
        self._pending_retained = self.rotation_retention * self.rotation_debt
        self.last_debt_risk = (
            self._rms(self._pending_retained) / self.debt_rms_threshold
        )
        self.last_translation_reserve = (
            0.0
            if self.previous_actions is None
            else float(np.linalg.norm(self.previous_actions[-1, :3]))
        )
        if self.previous_actions is None:
            plan = self.HIGH_PLAN
        else:
            before = int(np.floor(self._eligible_replans * self.low_fraction))
            self._eligible_replans += 1
            after = int(np.floor(self._eligible_replans * self.low_fraction))
            plan = self.LOW_PLAN if after > before else self.HIGH_PLAN
        self._pending_plan = plan
        self._pending_low_accepted = None
        self._pending_residual.fill(0.0)
        return plan, float(self._eligible_replans * self.low_fraction)


def gripper_phase_precision(
    previous_actions: np.ndarray | None,
    previous_gripper_opening: float | None,
    current_gripper_opening: float,
) -> tuple[tuple[int, int], float]:
    """Select P4F4 in the high-budget closing/holding phase.

    The frozen rule uses only the previous action chunk and current/previous
    proprioception, so it is available before the current policy forward.
    """

    if previous_actions is None or previous_gripper_opening is None:
        return (8, 8), float("nan")

    actions = np.asarray(previous_actions, dtype=np.float32)
    if actions.ndim != 2 or actions.shape[1] < 7:
        raise ValueError(
            "previous_actions must have shape [chunk, >=7], "
            f"got {actions.shape}"
        )
    score = float(
        np.mean(actions[:, 6])
        + (float(previous_gripper_opening) - float(current_gripper_opening))
        / PANDA_GRIPPER_TRAVEL_M
    )
    return ((4, 4) if score > 0.0 else (8, 8)), score
