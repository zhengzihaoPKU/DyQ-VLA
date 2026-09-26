from __future__ import annotations
from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np
from analysis1.constants import ACTION_SCALES, REPLAN_STEPS
from .controller import DirectionalPlanProfile, DyQController, DyQControllerConfig
from .dynamic_quantization import DynamicQuantizationStrategy
from .residual_compensation import rotation_budget_rms

@dataclass(frozen=True)
class DyQVLAConfig(DyQControllerConfig):
    method_contract: str = 'dyq_vla'
    compensation_signal: str = 'internal_qdq'
    correct_transition_translation: bool = False

    @property
    def eta(self):
        return self.compensation_eta

    @property
    def h(self):
        return REPLAN_STEPS

def load_dyq_vla_config(path: str | Path) -> DyQVLAConfig:
    payload = json.loads(Path(path).read_text())
    if payload.get('schema') != 'dyq-vla-calibration-v2':
        raise ValueError('expected dyq-vla-calibration-v2 with dynamic activation bits')
    compensation = payload['residual_compensation_strategy']
    quantization = payload['dynamic_quantization_strategy']
    if compensation['h'] != REPLAN_STEPS:
        raise ValueError('this calibrated runtime executes h=5 actions')
    rows = quantization['candidate_configurations']
    bits = [row['b'] for row in rows]
    if sorted(bits) != [2, 4, 8, 16] or any((type(b) is not int for b in bits)):
        raise ValueError('dynamic activation candidates must be exactly 2, 4, 8, 16')
    profiles = tuple((DirectionalPlanProfile(prefix_bits=row['b'], flow_bits=row['b'], latency_ms=row['L_ms'], translation_error_q90=row['E_d']['T'], rotation_error_q90=row['E_d']['R'], safe_fallback=row['b'] == quantization['fallback_b']) for row in rows))
    by_bits = {row['b']: profile for row, profile in zip(rows, profiles)}
    reference = by_bits[quantization['reference_b']]
    if quantization['tau_d'] != {'T': reference.translation_error_q90, 'R': reference.rotation_error_q90}:
        raise ValueError('tau_d must equal the reference calibration E_d')
    if not np.array_equal(compensation['action_scales_R'], ACTION_SCALES[3:6].astype(float)):
        raise ValueError('rotation residual and action scales must match the deployed checkpoint')
    sensitivity = quantization['response_sensitivity']
    return DyQVLAConfig(profiles=profiles, reference_plan=reference.plan, translation_deficit_threshold=sensitivity['translation_deficit_threshold'], angular_acceleration_threshold=sensitivity['rotation_change_threshold'], compensation_eta=compensation['eta'], rotation_retention=compensation['rho'], rotation_residual_matrix=tuple((tuple(row) for row in compensation['C_R'])))

class DyQVLAController(DyQController):

    def __init__(self, config: DyQVLAConfig):
        if config.method_contract != 'dyq_vla':
            raise ValueError('DyQVLAController requires the DyQ-VLA profile')
        super().__init__(config)
        self.dynamic_quantization_strategy = DynamicQuantizationStrategy(config.profiles, config.reference_plan)

    def select_activation_precision(self, current_state):
        if self._pending_plan is not None:
            raise RuntimeError('compensation is required before the next precision selection')
        state = np.asarray(current_state, dtype=np.float64)
        if state.shape != (8,) or not np.isfinite(state).all():
            raise ValueError('current_state must be finite [8]')
        self.last_translation_risk, self.last_rotation_risk = self.estimate_response_sensitivity(state)
        self.s_hat_t_d = np.array([self.last_translation_risk, self.last_rotation_risk])
        self.r_previous_d = np.array([0.0, rotation_budget_rms(self.rotation_residual, self.config.h)])
        plan, score, self.last_plan_violation = self.dynamic_quantization_strategy.select_activation_precision(self.s_hat_t_d, self.r_previous_d)
        self._pending_plan, self._pending_state = (plan, state.copy())
        return (plan[0], score)

    def compensate_rotation_error(self, b_t, actions, rotation_residual, action_residual_chunk):
        selected = (int(b_t), int(b_t)) if isinstance(b_t, (int, np.integer)) else tuple(b_t)
        if selected[0] != selected[1]:
            raise ValueError('DyQ-VLA selects one dynamic activation bit width per inference')
        executed, diagnostics = super().observe_after_forward(selected, actions, rotation_residual, action_residual_chunk)
        diagnostics.update(b_t=selected[0], r_previous_d=self.r_previous_d.copy(), budget_violation_by_b=np.array([self.last_plan_violation[p.plan] for p in self.config.profiles]), tau_d=self.dynamic_quantization_strategy.tau_d.copy())
        return (executed, diagnostics)

    def select_before_forward(self, current_state):
        bits, score = self.select_activation_precision(current_state)
        return ((bits, bits), score)
    observe_after_forward = compensate_rotation_error
