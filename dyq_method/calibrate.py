from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from .calibrate_response import calibrate_response
from .measurements import pose_error, quaternion_distance, validate_execution_trace
from .dyq_vla import load_dyq_vla_config

BITS = (2, 4, 8, 16)

def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1048576), b''):
            value.update(chunk)
    return value.hexdigest()

def load_traces(root, entries, h, tail_length):
    traces, ids, hashes = [], [], {}
    for entry in entries:
        path = root / entry
        with np.load(path, allow_pickle=False) as data:
            trace = dict(data)
        validate_execution_trace(trace, h=h, tail_length=tail_length)
        identity = str(trace['trajectory_id'].item())
        if identity in ids:
            raise ValueError('duplicate calibration trajectory: ' + identity)
        if str(trace['split'].item()) != 'calibration':
            raise ValueError('evaluation trajectories cannot enter calibration')
        traces.append(trace)
        ids.append(identity)
        hashes[str(path)] = digest(path)
    return traces, ids, hashes

def fit(manifest_path, output):
    manifest_path, output = Path(manifest_path), Path(output)
    spec = json.loads(manifest_path.read_text())
    if spec['schema'] != 'dyq-vla-calibration-input-v3':
        raise ValueError('execution trace calibration schema v3 is required')
    h, tail = spec['h'], spec['rotation_tail_length']
    if h < 1 or tail < 2:
        raise ValueError('execution horizon and rotation prediction window must be valid')
    if spec['reference_b'] not in BITS or spec['fallback_b'] not in BITS:
        raise ValueError('reference and fallback are predefined activation configurations')
    q = spec['error_quantile']
    if not 0.5 < q < 1.:
        raise ValueError('a high calibrated error quantile is required')
    root, candidates, all_hashes, identifiers = manifest_path.parent, [], {}, None
    reference_traces = None
    matched_conditions = {}
    for b in BITS:
        traces, ids, hashes = load_traces(root, spec['candidate_trajectories'][str(b)], h, tail)
        if len(ids) != 60:
            raise ValueError('the paper profiling protocol requires 60 distinct calibration trajectories per candidate')
        if identifiers is None:
            identifiers = set(ids)
        if set(ids) != identifiers:
            raise ValueError('candidate configurations must use the same calibration trajectories')
        errors, latency = [], []
        for trace in traces:
            identity = str(trace['trajectory_id'].item())
            condition = (str(trace['initial_state_hash'].item()), int(trace['policy_seed'].item()), str(trace['coordinate_frame'].item()))
            if condition[2] != spec['coordinate_frame'] or (identity in matched_conditions and matched_conditions[identity] != condition):
                raise ValueError('candidate initial states, policy seeds or coordinate frames differ')
            matched_conditions[identity] = condition
            if int(trace['activation_bits'].item()) != b or int(trace['weight_bits'].item()) != 4:
                raise ValueError('candidate trace precision does not match its configuration')
            if str(trace['runtime_id'].item()) != spec['runtime_id']:
                raise ValueError('candidate traces came from different runtime artifacts')
            if str(trace['reference_kind'].item()) != 'aligned_demonstration':
                raise ValueError('profiling requires aligned end-effector demonstration poses')
            if np.any(trace['reference_control_step'] != trace['control_step'] + trace['m_t']):
                raise ValueError('reference poses are not aligned with executed checkpoints')
            errors.append(pose_error(trace['position_after'], trace['quaternion_after'], trace['reference_position'], trace['reference_quaternion']))
            timing = np.asarray(trace['model_inference_ms'], dtype=float)
            if timing.shape != trace['m_t'].shape or not np.isfinite(timing).all() or np.any(timing <= 0):
                raise ValueError('positive per-query model GPU timings are required')
            latency.extend(timing.tolist())
        level = np.quantile(np.concatenate(errors), q, axis=0)
        candidates.append({'b': b, 'E_d': dict(zip(('T', 'R'), map(float, level))), 'L_ms': float(np.mean(latency))})
        all_hashes.update(hashes)
        if b == spec['reference_b']:
            reference_traces = traces
    fp, fp_ids, hashes = load_traces(root, spec['fp_trajectories'], h, tail)
    if len(fp_ids) != 512 or any(int(t['weight_bits'].item()) != 16 or int(t['activation_bits'].item()) != 16 for t in fp):
        raise ValueError('Appendix B.6 requires 512 distinct full-precision calibration rollouts')
    all_hashes.update(hashes)
    translation, rotation, commands, rotation_commands = [], [], [], []
    for trace in fp:
        full = trace['m_t'] == h
        translation.extend(np.linalg.norm(trace['position_after'][full] - trace['position_before'][full], axis=-1))
        rotation.extend(quaternion_distance(trace['quaternion_before'][full], trace['quaternion_after'][full]))
        rotation_commands.extend(np.linalg.norm(trace['applied_actions'][full, :, 3:6].sum(axis=1), axis=-1))
        for i, m in enumerate(trace['m_t']):
            commands.extend(trace['applied_actions'][i, :int(m), :6])
    command_scales = (np.quantile(commands, .99, axis=0) - np.quantile(commands, .01, axis=0)) / 2.
    pose_scales = np.array([np.quantile(translation, .95), np.quantile(rotation, .95)])
    magnitudes, angles = np.asarray(rotation_commands), np.asarray(rotation)
    denominator = float(magnitudes @ magnitudes)
    rho_R = float(magnitudes @ angles / denominator) if denominator > 0 else 0.
    if np.any(command_scales <= 0) or np.any(pose_scales <= 0) or not np.isfinite(rho_R) or rho_R <= 0:
        raise ValueError('full-precision calibration cannot identify positive normalization scales')
    projection = root / spec['rotation_projection_bank']
    with np.load(projection, allow_pickle=False) as data:
        meta = json.loads(str(data['metadata'].item()))
        bank = data['B_R']
    if meta['schema'] != 'dyq-vla-rotation-projection-v3' or meta['units'] != 'normalized_rotation_command' or meta['runtime_id'] != spec['runtime_id'] or meta['coordinate_frame'] != spec['coordinate_frame']:
        raise ValueError('rotation projection does not match this runtime or action coordinates')
    if set(meta['calibration_trajectory_ids']) != identifiers or bank.ndim != 2 or bank.shape[0] != 3 or not np.isfinite(bank).all():
        raise ValueError('projection must average local Jacobians from the 60 calibration trajectories')
    all_hashes[str(projection)] = digest(projection)
    profile = {'schema': 'dyq-vla-paper-v3', 'status': 'frozen', 'method': 'DyQ-VLA', 'backbone': spec['backbone'], 'runtime_id': spec['runtime_id'], 'candidate_configurations': candidates, 'reference_b': spec['reference_b'], 'fallback_b': spec['fallback_b'], 'tau_d': next(row['E_d'] for row in candidates if row['b'] == spec['reference_b']), 'h': h, 'rotation_tail_length': tail, 'eta': spec['eta'], 'initial_sensitivity': spec['initial_sensitivity'], 'response_sensitivity': calibrate_response(reference_traces, h=h, tail_length=tail, quantile=spec['response_quantile']), 'residual_scale_map': {'rotation_norm_to_radian': rho_R}, 'error_units': {'T': 'meter', 'R': 'radian'}, 'rotation_residual_units': 'normalized_rotation_command', 'coordinate_frame': spec['coordinate_frame'], 'rotation_projection_sha256': digest(projection), 'analysis_normalization': {'s_T': float(pose_scales[0]), 's_R': float(pose_scales[1]), 's_A': command_scales.tolist()}, 'calibration_provenance': {'input_manifest_sha256': digest(manifest_path), 'files_sha256': all_hashes, 'candidate_trajectories': 60, 'fp_normalization_trajectories': 512, 'error_quantile': q, 'latency_scope': 'prefix_gpu_ms + flow_gpu_ms'}}
    profile['calibration_id'] = hashlib.sha256(json.dumps(profile, sort_keys=True, allow_nan=False).encode()).hexdigest()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(profile, indent=2, allow_nan=False) + '\n')
    try:
        load_dyq_vla_config(output)
    except Exception:
        output.unlink()
        raise
    return profile

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    profile = fit(args.manifest, args.output)
    print(json.dumps({'profile': str(args.output), 'calibration_id': profile['calibration_id']}))

if __name__ == '__main__':
    main()
