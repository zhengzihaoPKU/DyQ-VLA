from __future__ import annotations
import json
import hashlib
from pathlib import Path
from .controller import ActivationConfiguration, DyQVLAConfig, DyQVLAController

def load_dyq_vla_config(path):
    payload = json.loads(Path(path).read_text())
    if payload.get('schema') != 'dyq-vla-paper-v3':
        raise ValueError('profile must be recalibrated with the paper-v3 execution protocol')
    if payload.get('status') != 'frozen':
        raise ValueError('a completed frozen calibration profile is required')
    frozen = {key: value for key, value in payload.items() if key != 'calibration_id'}
    identity = hashlib.sha256(json.dumps(frozen, sort_keys=True, allow_nan=False).encode()).hexdigest()
    if payload.get('calibration_id') != identity:
        raise ValueError('frozen calibration contents changed without recalibration')
    if payload['error_units'] != {'T': 'meter', 'R': 'radian'}:
        raise ValueError('calibrated errors must use end-effector meters and radians')
    if payload['rotation_residual_units'] != 'normalized_rotation_command':
        raise ValueError('residuals and rotation commands must share coordinates and bounds')
    candidates = tuple(ActivationConfiguration(c['b'], c['E_d']['T'], c['E_d']['R'], c['L_ms']) for c in payload['candidate_configurations'])
    config = DyQVLAConfig(configurations=candidates, reference_b=payload['reference_b'], fallback_b=payload['fallback_b'], h=payload['h'], eta=payload['eta'], theta_T=payload['response_sensitivity']['theta_T'], theta_R=payload['response_sensitivity']['theta_R'], rotation_residual_scale=payload['residual_scale_map']['rotation_norm_to_radian'], initial_sensitivity=tuple(payload['initial_sensitivity']), calibration_id=payload['calibration_id'], rotation_tail_length=payload.get('rotation_tail_length'))
    if payload['tau_d'] != dict(zip(('T', 'R'), config.tau_d)):
        raise ValueError('error thresholds must equal the frozen reference configuration')
    return config
