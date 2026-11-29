"""Pure helpers for replaying action errors measured from real quantization."""

from __future__ import annotations

import numpy as np

from analysis1.constants import ACTION_SCALES, REPLAN_STEPS


def prepare_replay_errors(
    raw_errors: np.ndarray,
    mode: str,
    target_rms: float,
) -> np.ndarray:
    """Return raw errors or equalize every executed prefix to a fixed nRMSE.

    Equalized replay preserves each real quantization error's continuous-action
    direction and scales the entire H=10 chunk using the RMS of its executed
    first R=5 actions.  Gripper error is zeroed so no uncontrolled discrete
    error remains in the fixed-budget intervention.
    """

    errors = np.asarray(raw_errors, dtype=np.float32)
    if errors.ndim != 3 or errors.shape[1:] != (10, 7):
        raise ValueError(f"Expected replay errors [K,10,7], got {errors.shape}")
    if mode == "raw":
        return errors.copy()
    if mode != "equalized":
        raise ValueError(f"Unknown replay mode: {mode}")
    if target_rms <= 0:
        raise ValueError("Equalized replay requires a positive target RMS")

    result = np.zeros_like(errors)
    for index, error in enumerate(errors):
        continuous = error[:, :6]
        normalized_prefix = continuous[:REPLAN_STEPS] / ACTION_SCALES[None, :]
        current_rms = float(np.sqrt(np.mean(np.square(normalized_prefix))))
        if current_rms < 1e-8:
            raise ValueError(f"Replay error {index} has near-zero continuous RMS")
        result[index, :, :6] = continuous * (target_rms / current_rms)
    return result
