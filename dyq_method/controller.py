from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .dynamic_quantization import DynamicQuantizationStrategy
from .residual_compensation import compensate_rotation_error

@dataclass(frozen=True)
class ActivationConfiguration:
    b: int
    E_T: float
    E_R: float
    L_ms: float

    def __post_init__(self):
        if type(self.b) is not int or self.b not in (2, 4, 8, 16):
            raise ValueError('activation precision must be A2, A4, A8 or A16')
        if not np.isfinite([self.E_T, self.E_R, self.L_ms]).all():
            raise ValueError('calibration values must be finite')
        if min(self.E_T, self.E_R) < 0 or self.L_ms <= 0:
            raise ValueError('errors must be nonnegative and latency positive')

@dataclass(frozen=True)
class DyQVLAConfig:
    configurations: tuple[ActivationConfiguration, ...]
    reference_b: int
    fallback_b: int
    h: int
    eta: float
    theta_T: float
    theta_R: float
    rotation_residual_scale: float
    initial_sensitivity: tuple[float, float]
    calibration_id: str
    rotation_tail_length: int | None = None

    def __post_init__(self):
        if sorted(c.b for c in self.configurations) != [2, 4, 8, 16]:
            raise ValueError('four unique activation configurations are required')
        if self.reference_b not in (2, 4, 8, 16) or self.fallback_b not in (2, 4, 8, 16):
            raise ValueError('reference and fallback must identify candidates')
        if type(self.h) is not int or self.h < 1:
            raise ValueError('execution horizon must be a positive integer')
        if not 0 < self.eta <= 1:
            raise ValueError('eta must be in (0,1]')
        scales = [self.theta_T, self.theta_R, self.rotation_residual_scale]
        if not np.isfinite(scales).all() or min(scales) <= 0:
            raise ValueError('calibrated sensitivity and residual scales must be positive')
        initial = np.asarray(self.initial_sensitivity, dtype=float)
        if initial.shape != (2,) or not np.isfinite(initial).all() or np.any(initial < 0):
            raise ValueError('initial sensitivity must be finite nonnegative [T,R]')
        tail = self.h if self.rotation_tail_length is None else self.rotation_tail_length
        if type(tail) is not int or tail < 2:
            raise ValueError('Eq.15 needs at least two unexecuted rotation commands; h=1 needs an explicit rotation_tail_length')
        if not self.calibration_id:
            raise ValueError('a frozen calibration identity is required')
        reference = next(c for c in self.configurations if c.b == self.reference_b)
        if min(reference.E_T, reference.E_R) <= 0:
            raise ValueError('reference error thresholds must be strictly positive')

    @property
    def tau_d(self):
        row = next(c for c in self.configurations if c.b == self.reference_b)
        return np.array([row.E_T, row.E_R], dtype=float)

    @property
    def tail_length(self):
        return self.h if self.rotation_tail_length is None else self.rotation_tail_length


def response_sensitivity(position_before, position_after, executed_actions, action_plan, maximum_gain, *, h, tail_length, theta_T, theta_R):
    before = np.asarray(position_before, dtype=float)
    after = np.asarray(position_after, dtype=float)
    applied = np.asarray(executed_actions, dtype=float)
    plan = np.asarray(action_plan, dtype=float)
    if before.shape != (3,) or after.shape != (3,) or not np.isfinite([before, after]).all():
        raise ValueError('execution feedback must provide finite positions in one coordinate frame')
    if plan.ndim != 2 or plan.shape[1] < 6 or len(plan) < h + tail_length or tail_length < 2:
        raise ValueError('action plan does not contain the required unexecuted rotation tail')
    if applied.shape != (h, plan.shape[1]) or not np.isfinite(applied).all():
        raise ValueError('sensitivity feedback must cover exactly the executed h commands')
    if not np.isfinite([theta_T, theta_R]).all() or min(theta_T, theta_R) <= 0:
        raise ValueError('response normalization scales must be positive')
    if not np.isfinite(plan).all() or not np.isfinite(maximum_gain) or maximum_gain < 0:
        raise ValueError('response estimator inputs must be finite')
    command = plan[:h, :3].sum(axis=0)
    displacement = after - before
    gain = float(displacement @ command / (command @ command + 1e-12))
    maximum = max(float(maximum_gain), gain, 1e-12)
    shortfall = max(0., 1. - gain / (maximum + 1e-12))
    tail = plan[h:h + tail_length, 3:6]
    change = float(np.linalg.norm(np.diff(tail, axis=0), axis=1).mean())
    return np.array([shortfall / theta_T, change / theta_R]), maximum


class DyQVLAController:
    def __init__(self, config: DyQVLAConfig):
        self.config = config
        self.dynamic_quantization_strategy = DynamicQuantizationStrategy(config.configurations, config.reference_b, config.fallback_b)
        self.reset()

    def reset(self):
        self.H_t = np.zeros(3, dtype=float)
        self.r_previous_d = np.zeros(2, dtype=float)
        self.s_hat_t_d = np.array(self.config.initial_sensitivity, dtype=float)
        self.maximum_gain = 0.
        self.query_index = 0
        self.terminated = False
        self._pending = None

    def select_activation_precision(self, position):
        if self.terminated:
            raise RuntimeError('reset the controller before starting a new episode')
        if self._pending is not None:
            raise RuntimeError('execution feedback must commit the preceding query first')
        position = np.asarray(position, dtype=float)
        if position.shape != (3,) or not np.isfinite(position).all():
            raise ValueError('position must be finite [3] in the residual coordinate frame')
        bit, violation, by_bit = self.dynamic_quantization_strategy.select_activation_precision(self.s_hat_t_d, self.r_previous_d)
        self._pending = {'b_t': bit, 'position': position.copy(), 'H_previous': self.H_t.copy(), 's_hat_t_d': self.s_hat_t_d.copy(), 'r_previous_d': self.r_previous_d.copy(), 'violation': violation, 'violations': by_bit, 'prepared': False}
        return bit, {'b_t': bit, 'budget_violation': violation, 'budget_feasible': violation <= 1., 'budget_violation_by_b': by_bit, 's_hat_t_d': self.s_hat_t_d.copy(), 'r_previous_d': self.r_previous_d.copy()}

    def compensate_rotation_error(self, b_t, actions, projected_residual_chunk):
        pending = self._pending
        if pending is None or pending['prepared'] or b_t != pending['b_t']:
            raise RuntimeError('compensation requires the selected, unprepared query')
        plan = np.asarray(actions, dtype=np.float64)
        chunk = np.asarray(projected_residual_chunk, dtype=float)
        if plan.ndim != 2 or plan.shape[1] < 6 or len(plan) < self.config.h + self.config.tail_length:
            raise ValueError('action chunk must include the execution prefix and rotation tail')
        if not np.isfinite(plan).all() or np.any(np.abs(plan[:, :6]) > 1.):
            raise ValueError('action commands must already be in the normalized controller bounds')
        if chunk.ndim != 2 or chunk.shape[1] != 3 or len(chunk) < self.config.h or not np.isfinite(chunk).all():
            raise ValueError('projected residual must preserve at least h signed [3] token contributions')
        e_hat = pending['H_previous'] + chunk[:self.config.h].sum(axis=0)
        corrected, diagnostics = compensate_rotation_error(plan, e_hat, horizon=self.config.h, eta=self.config.eta)
        pending.update(prepared=True, action_plan=plan.copy(), projected_residual_chunk=chunk.copy(), corrected=corrected.copy(), compensation=diagnostics)
        return corrected, {**diagnostics, 'e_hat_t': e_hat.copy(), 'H_previous': pending['H_previous'].copy()}

    def record_execution(self, position_after, applied_actions, *, terminated=False):
        pending = self._pending
        if pending is None or not pending['prepared']:
            raise RuntimeError('execution feedback requires a prepared action chunk')
        after = np.asarray(position_after, dtype=float)
        applied = np.asarray(applied_actions, dtype=float)
        plan = pending['action_plan']
        if after.shape != (3,) or not np.isfinite(after).all():
            raise ValueError('post-execution position must be finite [3]')
        if applied.ndim != 2 or applied.shape[1] != plan.shape[1] or not np.isfinite(applied).all():
            raise ValueError('applied commands must preserve action channel order')
        m_t = len(applied)
        if not 0 <= m_t <= self.config.h or (m_t < self.config.h and not terminated):
            raise ValueError('a shortened execution prefix must terminate the current episode')
        if np.any(np.abs(applied[:, :6]) > 1.):
            raise ValueError('applied commands exceed the normalized controller bounds')
        correction = (applied[:, 3:6] - plan[:m_t, 3:6]).sum(axis=0)
        projected = pending['projected_residual_chunk'][:m_t].sum(axis=0)
        updated = pending['H_previous'] + projected + correction
        next_sensitivity = self.s_hat_t_d.copy()
        maximum = self.maximum_gain
        if m_t == self.config.h:
            next_sensitivity, maximum = response_sensitivity(pending['position'], after, applied, plan, maximum, h=self.config.h, tail_length=self.config.tail_length, theta_T=self.config.theta_T, theta_R=self.config.theta_R)
        self.H_t = updated
        self.r_previous_d = np.array([0., self.config.rotation_residual_scale * np.linalg.norm(updated)])
        self.s_hat_t_d = next_sensitivity
        self.maximum_gain = maximum
        self.query_index += 1
        self.terminated = bool(terminated)
        self._pending = None
        return {'query_index': self.query_index, 'm_t': m_t, 'b_t': pending['b_t'], 'H_t': updated.copy(), 'projected_executed_residual': projected, 'actual_rotation_correction': correction, 'r_t_d': self.r_previous_d.copy(), 's_hat_next_d': next_sensitivity.copy(), 'maximum_gain': maximum, 'terminated': self.terminated}
