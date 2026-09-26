from __future__ import annotations
import numpy as np
from .measurements import pose_error


def aggregate_task_evaluation(episodes):
    grouped = {}
    for episode in episodes:
        grouped.setdefault(episode['suite'], []).append(episode)
    if not grouped:
        raise ValueError('task evaluation requires completed episodes')
    suites, successful_steps = {}, []
    for suite, rows in grouped.items():
        successes = [row for row in rows if row['success']]
        errors, steps = [], []
        for row in successes:
            value = pose_error(row['position_after'], row['quaternion_after'], row['reference_position'], row['reference_quaternion'])
            errors.append(value.mean(axis=0))
            steps.append(int(np.asarray(row['m_t']).sum()))
        mean = np.mean(errors, axis=0) if errors else [np.nan, np.nan]
        suites[suite] = {'episodes': len(rows), 'successful_episodes': len(successes), 'success_rate_percent': 100. * len(successes) / len(rows), 'translation_error_mm': float(mean[0] * 1000.) if errors else None, 'rotation_error_degrees': float(np.rad2deg(mean[1])) if errors else None, 'execution_steps': float(np.mean(steps)) if steps else None}
        successful_steps.extend(steps)
    complete = all(row['successful_episodes'] > 0 for row in suites.values())
    return {'suites': suites, 'success_rate_percent': 100. * sum(row['success'] for row in episodes) / len(episodes), 'translation_error_mm': float(np.mean([row['translation_error_mm'] for row in suites.values()])) if complete else None, 'rotation_error_degrees': float(np.mean([row['rotation_error_degrees'] for row in suites.values()])) if complete else None, 'execution_steps': float(np.mean(successful_steps)) if successful_steps else None}


def inference_speedup(reference_episodes, method_episodes):
    reference = {row['trajectory_id']: np.asarray(row['model_inference_ms'], dtype=float) for row in reference_episodes}
    method = {row['trajectory_id']: np.asarray(row['model_inference_ms'], dtype=float) for row in method_episodes}
    if not reference or reference.keys() != method.keys() or len(reference) != len(reference_episodes) or len(method) != len(method_episodes):
        raise ValueError('speedup requires unique matched evaluation episodes')
    for timing in list(reference.values()) + list(method.values()):
        if timing.ndim != 1 or not len(timing) or np.any(timing <= 0) or not np.isfinite(timing).all():
            raise ValueError('speedup uses positive per-query model inference timings')
    return {'step_speedup': float(np.concatenate(list(reference.values())).mean() / np.concatenate(list(method.values())).mean()), 'rollout_speedup': float(np.mean([x.sum() for x in reference.values()]) / np.mean([x.sum() for x in method.values()])), 'episodes': len(reference)}
