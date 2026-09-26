import math
import numpy as np
from analysis1.constants import ACTION_SCALES, REPLAN_STEPS, CONTINUOUS_ACTION_DIMS
ACTION_TOLERANCE = 1e-06
FROZEN_BETA = 0.5

def equivalent_prefix_nrmse(rotation_debt: np.ndarray) -> float:
    value = np.asarray(rotation_debt, dtype=np.float64)
    if value.shape != (3,):
        raise ValueError(f'Expected a rotation three-vector, got {value.shape}')
    return float(np.linalg.norm(value) / (REPLAN_STEPS * math.sqrt(CONTINUOUS_ACTION_DIMS)))

def _rotation_per_nrmse(debt: np.ndarray, sign: float) -> np.ndarray:
    value = np.asarray(debt, dtype=np.float64)
    norm = float(np.linalg.norm(value))
    if norm <= 1e-12:
        return np.zeros(3, dtype=np.float64)
    return float(sign) * value / norm * math.sqrt(CONTINUOUS_ACTION_DIMS) * ACTION_SCALES[3:6]

def directional_capacity(base_action: np.ndarray, debt: np.ndarray, sign: float) -> float:
    base = np.asarray(base_action, dtype=np.float64)
    if base.shape != (10, 7):
        raise ValueError(f'Expected (10,7), got {base.shape}')
    direction = _rotation_per_nrmse(debt, sign)
    if np.max(np.abs(direction)) <= 1e-15:
        return float('inf')
    physical_base = np.clip(base[:REPLAN_STEPS, 3:6], -1.0, 1.0)
    limits = []
    for column in range(3):
        velocity = float(direction[column])
        if abs(velocity) <= 1e-15:
            continue
        if velocity > 0.0:
            available = (1.0 - physical_base[:, column]) / velocity
        else:
            available = (-1.0 - physical_base[:, column]) / velocity
        limits.extend(np.maximum(available, 0.0).tolist())
    return max(float(min(limits)), 0.0) if limits else float('inf')

def apply_rotation_treatment(base_action: np.ndarray, debt: np.ndarray, magnitude_nrmse: float, *, anti: bool=False) -> tuple[np.ndarray, float]:
    base = np.asarray(base_action, dtype=np.float64)
    action = base.copy()
    sign = 1.0 if anti else -1.0
    delta = float(magnitude_nrmse) * _rotation_per_nrmse(debt, sign)
    physical_base = np.clip(base[:REPLAN_STEPS, 3:6], -1.0, 1.0)
    requested = physical_base + delta[None, :]
    if np.max(np.abs(requested)) > 1.0 + ACTION_TOLERANCE:
        raise ValueError('Treatment exceeds frozen controller headroom')
    action[:REPLAN_STEPS, 3:6] = requested
    action[:, 6] = base[:, 6]
    realized = np.clip(action[:REPLAN_STEPS, 3:6], -1.0, 1.0) - np.clip(base[:REPLAN_STEPS, 3:6], -1.0, 1.0)
    realized_nrmse = float(np.sqrt(np.sum(np.square(realized / ACTION_SCALES[None, 3:6])) / (REPLAN_STEPS * CONTINUOUS_ACTION_DIMS)))
    return (action.astype(np.float32), realized_nrmse)

def paired_history_treatments(base_action: np.ndarray, scaled_rotation_debt: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
    base = np.asarray(base_action, dtype=np.float32)
    debt = np.asarray(scaled_rotation_debt, dtype=np.float64)
    if base.shape != (10, 7) or debt.shape != (3,):
        raise ValueError(f'Unexpected base/debt shape: {base.shape}/{debt.shape}')
    common_capacity = min(directional_capacity(base, debt, -1.0), directional_capacity(base, debt, 1.0))
    requested = min(equivalent_prefix_nrmse(debt), common_capacity)
    correct, correct_realized = apply_rotation_treatment(base, debt, requested, anti=False)
    reverse, reverse_realized = apply_rotation_treatment(base, debt, requested, anti=True)
    if abs(correct_realized - reverse_realized) > ACTION_TOLERANCE:
        raise RuntimeError('Correct/reverse treatments do not realize the same dose')
    return (correct, reverse, correct_realized, common_capacity)

def half_treatments(base_action: np.ndarray, debt: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
    _, _, full_dose, capacity = paired_history_treatments(base_action, debt)
    dose = FROZEN_BETA * full_dose
    correct, correct_realized = apply_rotation_treatment(base_action, debt, dose, anti=False)
    reverse, reverse_realized = apply_rotation_treatment(base_action, debt, dose, anti=True)
    if abs(correct_realized - reverse_realized) > 1e-06 or abs(correct_realized - dose) > 1e-06:
        raise RuntimeError('Half-dose treatment realization failed')
    return (correct, reverse, correct_realized, capacity)
