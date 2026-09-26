from __future__ import annotations
import numpy as np

def quaternion_distance(left, right):
    left, right = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    if left.shape != right.shape or left.shape[-1] != 4 or not np.isfinite([left, right]).all():
        raise ValueError('quaternions must have matching finite [...,4] shapes')
    ln, rn = np.linalg.norm(left, axis=-1), np.linalg.norm(right, axis=-1)
    if np.any(ln <= 0) or np.any(rn <= 0):
        raise ValueError('zero quaternion')
    dot = np.abs(np.sum(left * right, axis=-1) / (ln * rn))
    return 2. * np.arccos(np.clip(dot, 0., 1.))

def pose_error(position, quaternion, reference_position, reference_quaternion):
    p, reference = np.asarray(position, dtype=float), np.asarray(reference_position, dtype=float)
    if p.shape != reference.shape or p.shape[-1] != 3 or not np.isfinite([p, reference]).all():
        raise ValueError('positions must have matching finite [...,3] shapes in meters')
    return np.stack((np.linalg.norm(p - reference, axis=-1), quaternion_distance(quaternion, reference_quaternion)), axis=-1)

def measured_response_sensitivity(actions, reference_actions, action_scales, pose_errors, pose_scales):
    actions, reference = np.asarray(actions, dtype=float), np.asarray(reference_actions, dtype=float)
    scales, errors, normalizers = map(lambda x: np.asarray(x, dtype=float), (action_scales, pose_errors, pose_scales))
    if actions.shape != reference.shape or actions.ndim < 2 or actions.shape[-1] < 6:
        raise ValueError('matched subsequent action chunks are required')
    if scales.shape != (6,) or normalizers.shape != (2,) or np.any(scales <= 0) or np.any(normalizers <= 0):
        raise ValueError('six positive action scales and two positive pose scales are required')
    if errors.shape != actions.shape[:-2] + (2,) or np.any(errors <= 0):
        raise ValueError('measured sensitivities require positive component errors')
    if not all(np.isfinite(x).all() for x in (actions, reference, scales, errors, normalizers)):
        raise ValueError('sensitivity measurements must be finite')
    response = np.sqrt(np.mean(np.sum(((actions[..., :6] - reference[..., :6]) / scales) ** 2, axis=-1), axis=-1))
    return response[..., None] / (errors / normalizers)

def validate_execution_trace(trace, *, h, tail_length):
    required = ('query_index', 'control_step', 'm_t', 'position_before', 'position_after', 'action_plan', 'applied_actions', 'terminated')
    arrays = {name: np.asarray(trace[name]) for name in required}
    n = len(arrays['query_index'])
    if n == 0 or any(len(x) != n for x in arrays.values()):
        raise ValueError('execution trace fields must share a nonzero query count')
    if not np.array_equal(arrays['query_index'], np.arange(n)):
        raise ValueError('calibration requires consecutive queries starting at zero')
    m = arrays['m_t']
    if np.any(m < 1) or np.any(m > h) or np.any(m != m.astype(int)):
        raise ValueError('invalid executed prefix lengths')
    if np.any(arrays['control_step'][1:] != arrays['control_step'][:-1] + m[:-1]):
        raise ValueError('pose feedback and commands cover different execution intervals')
    if np.any(arrays['terminated'][:-1]) or np.any((m < h) & ~arrays['terminated'].astype(bool)):
        raise ValueError('only terminal queries can execute fewer than h actions')
    if arrays['position_before'].shape != (n, 3) or arrays['position_after'].shape != (n, 3):
        raise ValueError('end-effector position feedback must be [queries,3]')
    if not np.allclose(arrays['position_before'][1:], arrays['position_after'][:-1], rtol=0., atol=1e-7):
        raise ValueError('pose feedback is not continuous across queries')
    plan, applied = arrays['action_plan'], arrays['applied_actions']
    if plan.ndim != 3 or plan.shape[1] < h + tail_length or plan.shape[2] < 6 or applied.shape != (n, h, plan.shape[2]):
        raise ValueError('execution trace lacks the action prefix or independent rotation tail')
    for key in ('position_before', 'position_after', 'action_plan', 'applied_actions'):
        if not np.isfinite(arrays[key]).all():
            raise ValueError(f'nonfinite execution trace: {key}')
    if np.any(np.abs(plan[..., :6]) > 1.) or np.any(np.abs(applied[..., :6]) > 1.):
        raise ValueError('trace commands must use normalized controller bounds')
    if 'timestamp_before' in trace and 'timestamp_after' in trace:
        before, after = np.asarray(trace['timestamp_before']), np.asarray(trace['timestamp_after'])
        if np.any(after <= before) or np.any(before[1:] < after[:-1]):
            raise ValueError('execution timestamps are not ordered')
    return arrays
