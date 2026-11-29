"""Minimal Analysis-1 state used by the deployed DyQ controller.

The state consumes the signed action proxy already emitted by an A4 forward.
It never reads an FP/A8 shadow, an action-chunk revision, task identity, or a
trajectory bank.  Translation is intentionally not accumulated.  At a later
A8 boundary, the frozen half-dose controller repays the retained rotation
debt and subtracts the correction that was actually executable.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from analysis1.constants import ACTION_SCALES, REPLAN_STEPS
from analysis1.rotation_repayment_validation import (
    FROZEN_GAMMA,
    ROTATION_RETENTION,
    half_treatments,
)


EPS = 1e-12


def signed_q_step(action_residual: np.ndarray) -> np.ndarray:
    """Collapse one monitor payload to the six executed action directions."""

    value = np.asarray(action_residual, dtype=np.float64)
    if value.ndim != 2 or value.shape[0] < REPLAN_STEPS or value.shape[1] < 6:
        raise ValueError(f"signed action residual must cover [5,6], got {value.shape}")
    return np.sum(value[:REPLAN_STEPS, :6], axis=0)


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


@dataclass
class RotationDebtState:
    """Three-dimensional signed history with the frozen causal repayment law."""

    retention: float = ROTATION_RETENTION
    gamma: float = FROZEN_GAMMA

    def __post_init__(self) -> None:
        if not 0.0 <= self.retention <= 1.0:
            raise ValueError("retention must be in [0,1]")
        if not np.isfinite(self.gamma) or self.gamma <= 0.0:
            raise ValueError("gamma must be finite and positive")
        self.state = np.zeros(3, dtype=np.float64)

    def observe_a4(self, action_residual: np.ndarray) -> dict[str, object]:
        """Record the current A4 error after its single policy forward."""

        q_step = signed_q_step(action_residual)
        self.state = self.retention * self.state + q_step[3:6]
        return {
            "q_rotation": q_step[3:6].copy(),
            "rotation_debt": self.state.copy(),
            "accumulation_degree": float(self.gamma * np.linalg.norm(self.state)),
        }

    def repay_at_a8(self, base_action: np.ndarray) -> tuple[np.ndarray, dict[str, object]]:
        """Repay past A4 debt at an A8 step without evaluating A4 again."""

        base = np.asarray(base_action, dtype=np.float32)
        if base.shape != (10, 7) or not np.isfinite(base).all():
            raise ValueError(f"base action must be finite [10,7], got {base.shape}")
        debt = self.gamma * self.retention * self.state
        if float(np.linalg.norm(debt)) <= EPS:
            self.state = self.retention * self.state
            return base.copy(), {
                "scaled_rotation_debt": debt.copy(),
                "accumulation_degree": 0.0,
                "dose_nrmse": 0.0,
                "capacity_nrmse": float("inf"),
            }

        correct, _, dose, capacity = half_treatments(base, debt)
        realized = _collapsed_realized_rotation(base, correct)
        # ``realized`` points against the debt for the correct treatment.  Its
        # exact clipped value is used, so an A8 boundary never repays twice.
        self.state = (debt + realized) / self.gamma
        return correct, {
            "scaled_rotation_debt": debt.copy(),
            "accumulation_degree": float(np.linalg.norm(debt)),
            "dose_nrmse": float(dose),
            "capacity_nrmse": float(capacity),
            "realized_rotation": realized.copy(),
            "rotation_debt": self.state.copy(),
        }
