"""Controlled action-space runtime-error injection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from analysis1.constants import (
    ACTION_HORIZON,
    ACTION_SCALES,
    CONTINUOUS_ACTION_DIMS,
    REPLAN_STEPS,
    stable_seed,
)


@dataclass
class PerturbationState:
    previous_direction: Optional[np.ndarray] = None


def _normalize_half(direction: np.ndarray, sigma: float) -> np.ndarray:
    centered = np.asarray(direction, dtype=np.float64) - float(np.mean(direction))
    rms = float(np.sqrt(np.mean(np.square(centered))))
    if rms < 1e-12:
        centered = np.ones_like(centered)
        centered.flat[0] = -(centered.size - 1)
        rms = float(np.sqrt(np.mean(np.square(centered))))
    return (centered * (sigma / rms)).astype(np.float32)


def make_perturbation(
    sigma: float,
    task_suite: str,
    task_id: int,
    init_index: int,
    replan_index: int,
    perturb_seed: int,
    rho: float = 0.0,
    state: Optional[PerturbationState] = None,
) -> Tuple[np.ndarray, PerturbationState]:
    """Generate a fixed-RMS perturbation for the two halves of a 10-step chunk."""

    if not 0.0 <= rho < 1.0:
        raise ValueError("rho must be in [0, 1)")
    if sigma < 0.0:
        raise ValueError("sigma must be non-negative")
    if state is None:
        state = PerturbationState()
    rng = np.random.default_rng(
        stable_seed("perturb", task_suite, task_id, init_index, replan_index, perturb_seed)
    )
    fresh = rng.standard_normal((ACTION_HORIZON, CONTINUOUS_ACTION_DIMS)).astype(np.float32)
    if rho > 0.0 and state.previous_direction is not None:
        direction = rho * state.previous_direction + np.sqrt(1.0 - rho * rho) * fresh
    else:
        direction = fresh
    state.previous_direction = np.asarray(direction, dtype=np.float32)

    normalized = np.empty_like(direction, dtype=np.float32)
    normalized[:REPLAN_STEPS] = _normalize_half(direction[:REPLAN_STEPS], sigma)
    normalized[REPLAN_STEPS:] = _normalize_half(direction[REPLAN_STEPS:], sigma)
    physical = normalized * ACTION_SCALES[None, :]
    return physical.astype(np.float32), state


def apply_perturbation(actions: np.ndarray, perturbation: np.ndarray) -> np.ndarray:
    """Apply a perturbation after policy output transforms and controller clipping."""

    result = np.asarray(actions, dtype=np.float32).copy()
    if result.shape != (ACTION_HORIZON, 7):
        raise ValueError(f"Expected actions with shape (10, 7), got {result.shape}")
    if perturbation.shape != (ACTION_HORIZON, CONTINUOUS_ACTION_DIMS):
        raise ValueError(f"Unexpected perturbation shape: {perturbation.shape}")
    result[:, :CONTINUOUS_ACTION_DIMS] = np.clip(
        result[:, :CONTINUOUS_ACTION_DIMS] + perturbation, -1.0, 1.0
    )
    return result
