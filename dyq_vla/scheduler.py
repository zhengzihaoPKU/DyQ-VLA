"""Drop-in physical-feedback risk proxy with the frozen v10 controller.

Only ``_motion_risks`` is replaced.  Precision feasibility, plan profiles,
signed rotation debt, overlap compensation, and repayment are inherited
unchanged from the upstream v10 controller.
"""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .constants import ACTION_SCALES, REPLAN_STEPS
from .controller import (
    DyQController,
    DyQControllerConfig,
    load_controller_config,
)


EPS = 1e-12
SCHEMA = "dyq-physical-feedback-controller-v1"


def axis_angle_to_quaternion(axis_angle: np.ndarray) -> np.ndarray:
    value = np.asarray(axis_angle, dtype=np.float64)
    angle = float(np.linalg.norm(value))
    if angle <= EPS:
        return np.asarray((0.0, 0.0, 0.0, 1.0), dtype=np.float64)
    half = 0.5 * angle
    return np.concatenate((value * (math.sin(half) / angle), [math.cos(half)]))


def relative_rotation_vector(current_axis_angle: np.ndarray, previous_axis_angle: np.ndarray) -> np.ndarray:
    current = axis_angle_to_quaternion(current_axis_angle)
    previous = axis_angle_to_quaternion(previous_axis_angle)
    current_xyz, current_w = current[:3], float(current[3])
    previous_xyz, previous_w = previous[:3], float(previous[3])
    vector = (
        -current_w * previous_xyz
        + previous_w * current_xyz
        - np.cross(current_xyz, previous_xyz)
    )
    scalar = current_w * previous_w + float(np.dot(current_xyz, previous_xyz))
    if scalar < 0.0:
        scalar = -scalar
        vector = -vector
    vector_norm = float(np.linalg.norm(vector))
    if vector_norm <= EPS:
        return np.zeros(3, dtype=np.float64)
    angle = 2.0 * math.atan2(vector_norm, max(scalar, 0.0))
    return vector * (angle / vector_norm)


def relative_tracking_error(command: np.ndarray, realized: np.ndarray) -> float:
    command = np.asarray(command, dtype=np.float64)
    realized = np.asarray(realized, dtype=np.float64)
    return float(
        np.linalg.norm(realized - command) / (float(np.linalg.norm(command)) + EPS)
    )


class PhysicalFeedbackController(DyQController):
    """v10 controller with causal command/response physical risk ratios."""

    def __init__(
        self,
        config: DyQControllerConfig,
        *,
        translation_command_threshold: float,
        rotation_tracking_threshold: float,
        translation_feature: str = "executed_command_norm",
        rotation_feature: str = "tracking_residual",
        maximum_consecutive_reference_replans: int = 0,
        minimum_fallback_replans_after_reference: int = 0,
        minimum_initial_fallback_replans: int = 0,
        maximum_rotation_debt_for_p8: float = float("inf"),
        translation_tracking_override_threshold: float = float("inf"),
        rotation_debt_risk_threshold_nrmse: float = float("inf"),
        observer_uncertainty_threshold_nrmse: float = float("inf"),
        maximum_reference_replans_total: int = 0,
    ) -> None:
        super().__init__(config)
        for name, value in (
            ("translation_command_threshold", translation_command_threshold),
            ("rotation_tracking_threshold", rotation_tracking_threshold),
        ):
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        self.translation_command_threshold = float(translation_command_threshold)
        self.rotation_tracking_threshold = float(rotation_tracking_threshold)
        if translation_feature not in (
            "executed_command_norm",
            "tail_rms",
            "tail_roughness",
            "mobility_ratio",
        ):
            raise ValueError(
                "translation_feature must be 'executed_command_norm', "
                "'tail_rms', 'tail_roughness', or 'mobility_ratio'"
            )
        if rotation_feature not in (
            "tracking_residual",
            "tracking_one_minus_cosine",
            "tail_roughness",
        ):
            raise ValueError(
                "rotation_feature must be 'tracking_residual' or "
                "'tracking_one_minus_cosine', or 'tail_roughness'"
            )
        self.translation_feature = translation_feature
        self.rotation_feature = rotation_feature
        if maximum_consecutive_reference_replans < 0:
            raise ValueError(
                "maximum_consecutive_reference_replans must be non-negative"
            )
        self.maximum_consecutive_reference_replans = int(
            maximum_consecutive_reference_replans
        )
        if minimum_fallback_replans_after_reference < 0:
            raise ValueError(
                "minimum_fallback_replans_after_reference must be non-negative"
            )
        self.minimum_fallback_replans_after_reference = int(
            minimum_fallback_replans_after_reference
        )
        self.fallback_replans_since_reference = int(
            minimum_fallback_replans_after_reference
        )
        if minimum_initial_fallback_replans < 0:
            raise ValueError("minimum_initial_fallback_replans must be non-negative")
        self.minimum_initial_fallback_replans = int(
            minimum_initial_fallback_replans
        )
        if maximum_rotation_debt_for_p8 <= 0.0 or np.isnan(maximum_rotation_debt_for_p8):
            raise ValueError("maximum_rotation_debt_for_p8 must be positive")
        if (
            translation_tracking_override_threshold <= 0.0
            or np.isnan(translation_tracking_override_threshold)
        ):
            raise ValueError("translation_tracking_override_threshold must be positive")
        if (
            rotation_debt_risk_threshold_nrmse <= 0.0
            or np.isnan(rotation_debt_risk_threshold_nrmse)
        ):
            raise ValueError("rotation_debt_risk_threshold_nrmse must be positive")
        if (
            observer_uncertainty_threshold_nrmse <= 0.0
            or np.isnan(observer_uncertainty_threshold_nrmse)
        ):
            raise ValueError("observer_uncertainty_threshold_nrmse must be positive")
        self.maximum_rotation_debt_for_p8 = float(maximum_rotation_debt_for_p8)
        self.translation_tracking_override_threshold = float(
            translation_tracking_override_threshold
        )
        self.rotation_debt_risk_threshold_nrmse = float(
            rotation_debt_risk_threshold_nrmse
        )
        self.observer_uncertainty_threshold_nrmse = float(
            observer_uncertainty_threshold_nrmse
        )
        if maximum_reference_replans_total < 0:
            raise ValueError("maximum_reference_replans_total must be non-negative")
        self.maximum_reference_replans_total = int(maximum_reference_replans_total)
        self.reference_total_replans = 0
        self.previous_observer_uncertainty_nrmse = 0.0
        self.previous_observer_rejected = False
        self.last_translation_tracking_error = 0.0
        self.last_translation_mobility_ratio = 0.0
        self.last_translation_tail_rms = 0.0
        self.last_translation_tail_roughness = 0.0
        self.last_rotation_tail_roughness = 0.0
        self.last_physical_rotation_tracking_error = 0.0
        self.last_physical_rotation_tracking_one_minus_cosine = 0.0
        self.last_rotation_debt_risk = 0.0
        self.last_debt_gate_applied = False
        self.last_reference_run_guard_applied = False
        self.last_reference_cooldown_guard_applied = False
        self.last_initial_warmup_guard_applied = False
        self.last_observer_uncertainty_guard_applied = False
        self.last_reference_total_budget_guard_applied = False

    def set_previous_observer_feedback(
        self, *, rejected: bool, uncertainty_nrmse: float
    ) -> None:
        """Expose only the completed previous replan to the next selection.

        This is a scheduler input.  It neither changes the same-step observer
        correction nor writes observer uncertainty into rotation debt.
        """

        uncertainty = float(uncertainty_nrmse)
        if not np.isfinite(uncertainty) or uncertainty < 0.0:
            raise ValueError("observer uncertainty must be finite and non-negative")
        self.previous_observer_rejected = bool(rejected)
        self.previous_observer_uncertainty_nrmse = uncertainty

    def _motion_risks(self, state: np.ndarray) -> tuple[float, float]:
        if self.previous_state is None or self.previous_actions is None:
            return float("inf"), float("inf")
        normalized = (
            self.previous_actions[:REPLAN_STEPS, :6].astype(np.float64)
            / ACTION_SCALES[None, :6]
        )
        normalized_tail = (
            self.previous_actions[REPLAN_STEPS : 2 * REPLAN_STEPS, :6].astype(
                np.float64
            )
            / ACTION_SCALES[None, :6]
        )
        self.last_translation_tail_rms = float(
            np.sqrt(np.mean(np.square(normalized_tail[:, :3])))
        )
        self.last_translation_tail_roughness = float(
            np.mean(
                np.linalg.norm(
                    np.diff(normalized_tail[:, :3], axis=0), axis=1
                )
            )
        )
        self.last_rotation_tail_roughness = float(
            np.mean(
                np.linalg.norm(
                    np.diff(normalized_tail[:, 3:6], axis=0), axis=1
                )
            )
        )
        translation_command = np.sum(normalized[:, :3], axis=0)
        rotation_command = np.sum(normalized[:, 3:6], axis=0)
        realized_translation = (
            state[:3] - self.previous_state[:3]
        ) / ACTION_SCALES[:3]
        realized_rotation = relative_rotation_vector(
            state[3:6], self.previous_state[3:6]
        ) / ACTION_SCALES[3:6]
        self.last_translation_tracking_error = relative_tracking_error(
            translation_command, realized_translation
        )
        self.last_physical_rotation_tracking_error = relative_tracking_error(
            rotation_command, realized_rotation
        )
        rotation_denominator = (
            float(np.linalg.norm(rotation_command))
            * float(np.linalg.norm(realized_rotation))
            + EPS
        )
        rotation_cosine = float(
            np.dot(rotation_command, realized_rotation) / rotation_denominator
        )
        self.last_physical_rotation_tracking_one_minus_cosine = float(
            1.0 - np.clip(rotation_cosine, -1.0, 1.0)
        )
        if self.translation_feature == "mobility_ratio":
            # Exact causal complement of the production-v10 translation
            # deficit: free_gain is the historical best command/response
            # projection, while the current ratio measures how freely the
            # previous translation command was physically realized.  High
            # mobility means an action-space error can propagate farther.
            raw_command = np.sum(
                self.previous_actions[:REPLAN_STEPS, :3].astype(np.float64),
                axis=0,
            )
            raw_realized = state[:3] - self.previous_state[:3]
            gain = float(
                np.dot(raw_realized, raw_command)
                / (float(np.dot(raw_command, raw_command)) + EPS)
            )
            self.free_translation_gain = max(self.free_translation_gain, gain, EPS)
            self.last_translation_mobility_ratio = float(
                np.clip(gain / (self.free_translation_gain + EPS), 0.0, 1.0)
            )
            translation_signal = self.last_translation_mobility_ratio
        elif self.translation_feature == "tail_roughness":
            translation_signal = self.last_translation_tail_roughness
        elif self.translation_feature == "tail_rms":
            translation_signal = self.last_translation_tail_rms
        else:
            translation_signal = float(np.linalg.norm(translation_command))
        if self.rotation_feature == "tail_roughness":
            rotation_signal = self.last_rotation_tail_roughness
        elif self.rotation_feature == "tracking_one_minus_cosine":
            rotation_signal = (
                self.last_physical_rotation_tracking_one_minus_cosine
            )
        else:
            rotation_signal = self.last_physical_rotation_tracking_error
        translation_risk = (
            translation_signal / self.translation_command_threshold
        )
        state_rotation_risk = rotation_signal / self.rotation_tracking_threshold
        self.last_rotation_debt_risk = float(
            self._debt_nrmse(self.rotation_debt)
            / self.rotation_debt_risk_threshold_nrmse
        )
        # Historical residual and current tolerance meet before inference: a
        # low-motion state may admit P4 only while retained error also remains
        # within its budget.  Exceeding that budget naturally makes P8 the
        # inherited fallback; no precision is hard-disabled.
        rotation_risk = max(state_rotation_risk, self.last_rotation_debt_risk)
        return translation_risk, rotation_risk

    def select_before_forward(
        self, current_state: np.ndarray
    ) -> tuple[tuple[int, int], float]:
        selected, score = super().select_before_forward(current_state)
        self.last_observer_uncertainty_guard_applied = bool(
            selected == self.config.reference_plan
            and self.previous_observer_rejected
            and self.previous_observer_uncertainty_nrmse
            > self.observer_uncertainty_threshold_nrmse
        )
        if self.last_observer_uncertainty_guard_applied:
            selected = self.fallback.plan
            self._pending_plan = selected
            score = float(self.last_plan_violation[selected])
        self.last_reference_total_budget_guard_applied = bool(
            selected == self.config.reference_plan
            and self.maximum_reference_replans_total > 0
            and self.reference_total_replans
            >= self.maximum_reference_replans_total
        )
        if self.last_reference_total_budget_guard_applied:
            selected = self.fallback.plan
            self._pending_plan = selected
            score = float(self.last_plan_violation[selected])
        self.last_initial_warmup_guard_applied = bool(
            selected == self.config.reference_plan
            and self.replan_index < self.minimum_initial_fallback_replans
        )
        if self.last_initial_warmup_guard_applied:
            selected = self.fallback.plan
            self._pending_plan = selected
            score = float(self.last_plan_violation[selected])
        self.last_reference_cooldown_guard_applied = bool(
            selected == self.config.reference_plan
            and self.fallback_replans_since_reference
            < self.minimum_fallback_replans_after_reference
        )
        if self.last_reference_cooldown_guard_applied:
            selected = self.fallback.plan
            self._pending_plan = selected
            score = float(self.last_plan_violation[selected])
        self.last_reference_run_guard_applied = bool(
            selected == self.config.reference_plan
            and self.maximum_consecutive_reference_replans > 0
            and self.previous_plan == self.config.reference_plan
            and self.reference_run_replans
            >= self.maximum_consecutive_reference_replans
        )
        if self.last_reference_run_guard_applied:
            selected = self.fallback.plan
            self._pending_plan = selected
            score = float(self.last_plan_violation[selected])
        debt_rms = float(
            np.linalg.norm(self.rotation_debt) / math.sqrt(REPLAN_STEPS * 3.0)
        )
        self.last_debt_gate_applied = bool(
            selected == self.fallback.plan
            and debt_rms > self.maximum_rotation_debt_for_p8
            and self.last_translation_tracking_error
            < self.translation_tracking_override_threshold
        )
        if self.last_debt_gate_applied:
            selected = self.config.reference_plan
            self._pending_plan = selected
            score = float(self.last_plan_violation[selected])
        return selected, score

    def observe_after_forward(self, *args, **kwargs):
        gate_applied = self.last_debt_gate_applied
        translation_tracking = self.last_translation_tracking_error
        rotation_tracking = self.last_physical_rotation_tracking_error
        executed, diagnostics = super().observe_after_forward(*args, **kwargs)
        observed_plan = args[0] if args else kwargs["plan"]
        selected_plan = tuple(int(value) for value in observed_plan)
        if selected_plan == self.config.reference_plan:
            self.fallback_replans_since_reference = 0
            self.reference_total_replans += 1
        else:
            self.fallback_replans_since_reference += 1
        diagnostics["physical_debt_gate_applied"] = bool(gate_applied)
        diagnostics["physical_reference_run_guard_applied"] = bool(
            self.last_reference_run_guard_applied
        )
        diagnostics["physical_reference_cooldown_guard_applied"] = bool(
            self.last_reference_cooldown_guard_applied
        )
        diagnostics["physical_initial_warmup_guard_applied"] = bool(
            self.last_initial_warmup_guard_applied
        )
        diagnostics["physical_observer_uncertainty_guard_applied"] = bool(
            self.last_observer_uncertainty_guard_applied
        )
        diagnostics["physical_reference_total_budget_guard_applied"] = bool(
            self.last_reference_total_budget_guard_applied
        )
        diagnostics["physical_reference_total_replans"] = int(
            self.reference_total_replans
        )
        diagnostics["physical_previous_observer_rejected"] = bool(
            self.previous_observer_rejected
        )
        diagnostics["physical_previous_observer_uncertainty_nrmse"] = float(
            self.previous_observer_uncertainty_nrmse
        )
        diagnostics["physical_translation_tracking_error"] = float(
            translation_tracking
        )
        diagnostics["physical_translation_mobility_ratio"] = float(
            self.last_translation_mobility_ratio
        )
        diagnostics["physical_translation_tail_rms"] = float(
            self.last_translation_tail_rms
        )
        diagnostics["physical_translation_tail_roughness"] = float(
            self.last_translation_tail_roughness
        )
        diagnostics["physical_rotation_tail_roughness"] = float(
            self.last_rotation_tail_roughness
        )
        diagnostics["physical_rotation_tracking_error"] = float(rotation_tracking)
        diagnostics["physical_rotation_tracking_one_minus_cosine"] = float(
            self.last_physical_rotation_tracking_one_minus_cosine
        )
        diagnostics["physical_rotation_debt_risk"] = float(
            self.last_rotation_debt_risk
        )
        return executed, diagnostics


def _local_payload(path: Path) -> dict[str, Any] | None:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload if payload.get("schema") == SCHEMA else None


def make_controller(
    profile_path: Path,
    *,
    config_overrides: dict[str, object] | None = None,
    suite_name: str | None = None,
) -> DyQController:
    """Load either the immutable upstream profile or a local proxy wrapper."""

    profile_path = Path(profile_path)
    payload = _local_payload(profile_path)
    if payload is None:
        config = load_controller_config(profile_path)
        if config_overrides:
            config = dataclasses.replace(config, **config_overrides)
        return DyQController(config)

    suite_overrides = payload.get("suite_overrides", {})
    if not isinstance(suite_overrides, dict):
        raise ValueError("suite_overrides must be an object")
    if suite_overrides and suite_name is None:
        raise ValueError("suite_name is required by a suite-aware controller profile")
    local = dict(payload)
    if suite_name is not None and suite_name in suite_overrides:
        override = suite_overrides[suite_name]
        if not isinstance(override, dict):
            raise ValueError(f"suite override for {suite_name} must be an object")
        allowed = {
            "translation_feature",
            "rotation_feature",
            "translation_command_threshold",
            "rotation_tracking_threshold",
            "budget_aggregation",
            "history_budget_compensation",
            "observer_uncertainty_threshold_nrmse",
            "maximum_reference_replans_total",
            "maximum_consecutive_reference_replans",
            "minimum_fallback_replans_after_reference",
            "minimum_initial_fallback_replans",
        }
        unknown = set(override) - allowed
        if unknown:
            raise ValueError(
                f"unsupported suite override fields for {suite_name}: {sorted(unknown)}"
            )
        local.update(override)

    base_path = (profile_path.parent / str(local["base_controller_profile"])).resolve(
        strict=True
    )
    config = load_controller_config(base_path)
    merged_config_overrides = dict(config_overrides or {})
    for field in ("budget_aggregation", "history_budget_compensation"):
        if field in local:
            merged_config_overrides[field] = local[field]
    if merged_config_overrides:
        config = dataclasses.replace(config, **merged_config_overrides)
    return PhysicalFeedbackController(
        config,
        translation_command_threshold=float(local["translation_command_threshold"]),
        rotation_tracking_threshold=float(local["rotation_tracking_threshold"]),
        translation_feature=str(
            local.get("translation_feature", "executed_command_norm")
        ),
        rotation_feature=str(
            local.get("rotation_feature", "tracking_residual")
        ),
        maximum_consecutive_reference_replans=int(
            local.get("maximum_consecutive_reference_replans", 0)
        ),
        minimum_fallback_replans_after_reference=int(
            local.get("minimum_fallback_replans_after_reference", 0)
        ),
        minimum_initial_fallback_replans=int(
            local.get("minimum_initial_fallback_replans", 0)
        ),
        maximum_rotation_debt_for_p8=float(
            local.get("maximum_rotation_debt_for_p8", float("inf"))
        ),
        translation_tracking_override_threshold=float(
            local.get(
                "translation_tracking_override_threshold", float("inf")
            )
        ),
        rotation_debt_risk_threshold_nrmse=float(
            local.get("rotation_debt_risk_threshold_nrmse", float("inf"))
        ),
        observer_uncertainty_threshold_nrmse=float(
            local.get("observer_uncertainty_threshold_nrmse", float("inf"))
        ),
        maximum_reference_replans_total=int(
            local.get("maximum_reference_replans_total", 0)
        ),
    )


def base_profile_payload(profile_path: Path) -> dict[str, Any]:
    """Return the directional-plan payload used by analysis scripts."""

    path = Path(profile_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != SCHEMA:
        return payload
    base = (path.parent / str(payload["base_controller_profile"])).resolve(
        strict=True
    )
    return json.loads(base.read_text(encoding="utf-8"))
