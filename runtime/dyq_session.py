from __future__ import annotations
import numpy as np
from dyq_method import DyQVLAController

class DyQVLASession:
    def __init__(self, client, config, runtime_id, projection_sha256):
        metadata = client.metadata
        if metadata.get('weight_bits') != 4:
            raise ValueError('DyQ-VLA requires resident W4 target weights')
        if metadata.get('rotation_projection_sha256') != projection_sha256:
            raise ValueError('runtime residual projection does not match the frozen calibration')
        if metadata.get('precision_selection') != 'dynamic_activation_precision' or sorted(metadata.get('candidate_activation_bits', [])) != [2, 4, 8, 16]:
            raise ValueError('runtime must expose four dynamically selected activation paths')
        if metadata.get('runtime_id') != runtime_id:
            raise ValueError('runtime artifacts do not match the frozen calibration')
        self.client = client
        self.controller = DyQVLAController(config)

    def infer(self, observation, flow_noise, position):
        bit, selection = self.controller.select_activation_precision(position)
        response = self.client.infer(observation, flow_noise, variants=('runtime',), monitor_qre=False, prefix_bits=bit, flow_bits=bit)
        scopes = response['activation_scopes']['runtime']
        if (scopes['weight_bits'], scopes['prefix_bits'], scopes['flow_bits']) != (4, bit, bit):
            raise RuntimeError('executed activation precision differs from the selected configuration')
        if not response['residual_monitor_active']:
            raise RuntimeError('the selected inference path did not record signed activation residuals')
        actions = np.asarray(response['actions']['runtime'], dtype=float)
        if actions.ndim != 2 or actions.shape[1] < 6 or not np.isfinite(actions).all():
            raise ValueError('policy returned invalid action commands')
        canonical = np.clip(actions, -1., 1.)
        corrected, compensation = self.controller.compensate_rotation_error(bit, canonical, response['action_residual_chunk'])
        return corrected, {'selection': selection, 'compensation': compensation, 'action_plan': canonical, 'response': response}

    def record_execution(self, position_after, applied_actions, *, terminated=False):
        return self.controller.record_execution(position_after, applied_actions, terminated=terminated)

    def reset(self):
        self.controller.reset()
