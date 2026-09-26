from __future__ import annotations
import numpy as np
from .controller import response_sensitivity
from .measurements import validate_execution_trace

def calibrate_response(traces, *, h, tail_length, quantile):
    if not 0.5 < quantile < 1.:
        raise ValueError('a high response calibration quantile is required')
    scores = []
    for trace in traces:
        arrays = validate_execution_trace(trace, h=h, tail_length=tail_length)
        maximum = 0.
        for i, m in enumerate(arrays['m_t']):
            if m != h:
                continue
            score, maximum = response_sensitivity(arrays['position_before'][i], arrays['position_after'][i], arrays['applied_actions'][i], arrays['action_plan'][i], maximum, h=h, tail_length=tail_length, theta_T=1., theta_R=1.)
            scores.append(score)
    if not scores:
        raise ValueError('no complete execution intervals for response calibration')
    theta = np.quantile(np.asarray(scores), quantile, axis=0)
    if not np.isfinite(theta).all() or np.any(theta <= 0):
        raise ValueError('calibration does not identify positive response thresholds')
    return {'theta_T': float(theta[0]), 'theta_R': float(theta[1]), 'quantile': quantile, 'complete_intervals': len(scores)}
