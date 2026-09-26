from __future__ import annotations
import numpy as np

def compensate_rotation_error(actions: np.ndarray, residual: np.ndarray, *, horizon: int, eta: float, rotation_scales: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    raw = np.asarray(actions, dtype=np.float32)
    residual_calibration = np.asarray(residual, dtype=np.float64)
    scales = np.asarray(rotation_scales, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] < 6 or (not np.isfinite(raw).all()):
        raise ValueError('actions must be finite [tokens, >=6]')
    if not isinstance(horizon, int) or not 1 <= horizon <= len(raw):
        raise ValueError('horizon must cover the executed tokens')
    if residual_calibration.shape != (3,) or not np.isfinite(residual_calibration).all():
        raise ValueError('residual must be finite [3]')
    if scales.shape != (3,) or not np.isfinite(scales).all() or np.any(scales <= 0):
        raise ValueError('rotation_scales must be finite positive [3]')
    if not np.isfinite(eta) or not 0 < eta <= 1:
        raise ValueError('eta must be in (0, 1]')
    base = np.clip(raw[:horizon, 3:6].astype(np.float64), -1.0, 1.0)
    e_hat_t = residual_calibration * scales
    active = np.abs(e_hat_t) > 0
    alpha_max = 1.0
    if np.any(active):
        bounds = (1.0 - np.abs(base[:, active])) * horizon / np.abs(e_hat_t[active])
        alpha_max = float(min(1.0, bounds.min()))
    alpha_t = eta * alpha_max
    executed = raw.copy()
    executed[:horizon, 3:6] = np.clip(base - alpha_t * e_hat_t / horizon, -1.0, 1.0)
    realized = np.sum((executed[:horizon, 3:6].astype(np.float64) - base) / scales, axis=0)
    remaining = residual_calibration + realized
    diagnostics = {'alpha_t': alpha_t, 'alpha_max': alpha_max, 'eta': float(eta), 'h': horizon, 'e_hat_t': e_hat_t.copy(), 'realized_rotation_correction': realized.copy(), 'compensation_alpha_max': alpha_max, 'compensation_alpha': alpha_t, 'compensation_eta': float(eta), 'rotation_residual_pre': residual_calibration.copy(), 'rotation_baseline_clipped': bool(np.any(raw[:horizon, 3:6] != base)), 'rotation_dose': float(np.sqrt(np.mean(((executed[:horizon, 3:6].astype(np.float64) - base) / scales) ** 2)))}
    return (executed, remaining, diagnostics)

def rotation_budget_rms(residual: np.ndarray, horizon: int) -> float:
    return float(np.linalg.norm(residual) / (horizon * np.sqrt(3.0)))

def validate_dyq_vla_config(config) -> None:
    required = {'compensation_signal': 'internal_qdq', 'selection_policy': 'feasible', 'infeasible_selection_policy': 'fallback', 'budget_aggregation': 'directional_max', 'budget_scalar_threshold': 1.0, 'history_budget_compensation': True, 'correction_reduces_history_budget': True, 'repay_rotation_debt': True, 'correct_transition_translation': False, 'reverse_rotation_compensation': False, 'same_step_correction_fraction': 0.0, 'reset_debt_on_residual_misalignment': False, 'rotation_debt_nrmse_cap': float('inf'), 'repayment_max_nrmse': float('inf'), 'repayment_min_alignment': -1.0, 'repayment_gain_policy': 'constant', 'repayment_min_consistent_residuals': 1, 'repayment_max_translation_risk': float('inf'), 'repayment_min_debt_nrmse': 0.0, 'initial_plan': None, 'initial_kinematic_gate': None, 'rotation_probe_scale': 1.0}
    for name, expected in required.items():
        if getattr(config, name) != expected:
            raise ValueError(f'DyQ-VLA requires {name}={expected!r}')
    if config.method_contract == 'section4_20260925' and any((p.flow_bits != 4 for p in config.profiles)):
        raise ValueError('historical section4 profile requires its original residual monitor')
    if config.method_contract == 'dyq_vla' and any((p.prefix_bits != p.flow_bits for p in config.profiles)):
        raise ValueError('DyQ-VLA uses one dynamically selected activation bit width')

def update_rotation_residual_and_compensate(controller, selected, raw, rotation_residual, residual_chunk):
    from analysis1.constants import ACTION_SCALES, REPLAN_STEPS
    cfg = controller.config
    if rotation_residual is None or residual_chunk is None:
        raise ValueError('DyQ-VLA requires a live residual and its [5,3] token chunk')
    q_t = np.asarray(rotation_residual, dtype=np.float64)
    chunk = np.asarray(residual_chunk, dtype=np.float64)
    if q_t.shape != (3,) or chunk.shape != (REPLAN_STEPS, 3):
        raise ValueError('DyQ-VLA residual shapes must be [3] and [5,3]')
    if not np.isfinite(q_t).all() or not np.isfinite(chunk).all():
        raise ValueError('DyQ-VLA residuals must be finite')
    if not np.allclose(q_t, chunk.sum(axis=0), atol=1e-07, rtol=1e-05):
        raise ValueError('DyQ-VLA residual must equal the signed sum of token residuals')
    C_R_q_t = q_t.copy()
    if cfg.rotation_residual_matrix is not None:
        C_R_q_t = np.asarray(cfg.rotation_residual_matrix, dtype=np.float64) @ C_R_q_t
    C_R_q_t *= cfg.rotation_probe_scale
    H_t_minus = cfg.rotation_retention * controller.rotation_residual + C_R_q_t
    executed, H_t_plus, diagnostics = compensate_rotation_error(raw, H_t_minus, horizon=REPLAN_STEPS, eta=cfg.compensation_eta, rotation_scales=ACTION_SCALES[3:6])
    controller.rotation_residual = H_t_plus
    controller.rotation_budget_debt = H_t_plus.copy()
    H_t_plus_record = H_t_plus.copy()
    diagnostics.update({'method_contract': cfg.method_contract, 'risk': float(controller.last_plan_violation[selected]), 'budget_feasible': bool(controller.last_plan_violation[selected] <= 1.0), 'translation_risk': float(controller.last_translation_risk), 'rotation_risk': float(controller.last_rotation_risk), 'plan_violation': {str(p) if cfg.method_contract == 'dyq_vla' else f'P{p}F{f}': float(v) for (p, f), v in controller.last_plan_violation.items()}, 'r_t_R': rotation_budget_rms(H_t_plus, REPLAN_STEPS), 'H_t_minus': diagnostics['rotation_residual_pre'], 'H_t_plus': H_t_plus_record, 'estimated_rotation_residual': H_t_plus_record, 's_hat_t_d': [float(controller.last_translation_risk), float(controller.last_rotation_risk)], 'rotation_debt_rms': rotation_budget_rms(H_t_plus, REPLAN_STEPS), 'rotation_debt': H_t_plus.copy(), 'rotation_probe': q_t.copy(), 'injected_rotation_probe': C_R_q_t.copy(), 'accumulating_internal_residual': True, 'compensation_signal': 'internal_qdq', 'repayment_supported': True, 'transition': controller.previous_plan is not None and controller.previous_plan != selected, 'rotation_capacity': diagnostics['compensation_alpha_max'], 'local_correction_dose': 0.0})
    controller.previous_state = controller._pending_state.copy()
    controller.previous_actions = executed.astype(np.float64)
    controller.previous_plan = selected
    controller.replan_index += 1
    controller._pending_plan = None
    controller._pending_state = None
    return (executed, diagnostics)
