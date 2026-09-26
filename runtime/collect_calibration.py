from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis1.constants import MAX_STEPS, flow_noise
from analysis1.protocol import DeterministicPolicyClient
from libero_execution import execute_chunk, make_environment, policy_observation


def collect_episode(client, spec, entry, root):
    h = spec['h']
    reference = None
    if entry.get('aligned_reference'):
        reference = dict(np.load(root / entry['aligned_reference'], allow_pickle=False))
        if str(reference['trajectory_id'].item()) != entry['trajectory_id']:
            raise ValueError('aligned reference does not match the calibration trajectory')
    env, observation, prompt = make_environment(entry['suite'], entry['task'], entry['initial_index'], seed=entry.get('environment_seed', 7))
    initial_hash = hashlib.sha256(np.asarray(env.sim.get_state().flatten(), dtype=np.float64).tobytes()).hexdigest()
    if reference is not None and str(reference['initial_state_hash'].item()) != initial_hash:
        env.close()
        raise ValueError('reference and policy initial simulator states differ')
    client.register_benchmark_client(egl_ready=True)
    rows, observations, step, query, success = [], [], 0, 0, False
    limit = MAX_STEPS[entry['suite']]
    try:
        while step < limit and not success:
            request = policy_observation(observation, prompt)
            before = np.asarray(observation['robot0_eef_pos']).copy()
            quaternion_before = np.asarray(observation['robot0_eef_quat']).copy()
            noise = flow_noise(entry['suite'], entry['task'], entry['initial_index'], query, entry.get('policy_seed', 0))
            response = client.infer(request, noise, variants=('runtime',), monitor_qre=False, prefix_bits=spec['activation_bits'], flow_bits=spec['activation_bits'])
            scopes = response['activation_scopes']['runtime']
            if (scopes['weight_bits'], scopes['prefix_bits'], scopes['flow_bits']) != (spec['weight_bits'], spec['activation_bits'], spec['activation_bits']):
                raise RuntimeError('calibration request executed a different precision configuration')
            if not response['gpu_audit']['clean']:
                raise RuntimeError('calibration timing was contaminated by another GPU process')
            actions = np.asarray(response['actions']['runtime'], dtype=float)
            if not np.isfinite(actions).all():
                raise ValueError('nonfinite policy actions')
            commands = np.clip(actions, -1., 1.)
            observation, applied, success = execute_chunk(env, observation, commands, remaining_steps=limit-step, h=h)
            m = len(applied)
            padded = np.zeros((h, actions.shape[1]), dtype=float)
            padded[:m] = applied
            timing = response['runtime_timing_ms']
            row = {'query_index': query, 'control_step': step, 'm_t': m, 'position_before': before, 'quaternion_before': quaternion_before, 'position_after': np.asarray(observation['robot0_eef_pos']).copy(), 'quaternion_after': np.asarray(observation['robot0_eef_quat']).copy(), 'action_plan': commands, 'applied_actions': padded, 'terminated': success or step+m>=limit, 'model_inference_ms': timing['prefix_gpu_ms']+timing['flow_gpu_ms']}
            if reference is not None:
                indices = np.flatnonzero(reference['control_step'] == step+m)
                if len(indices) != 1:
                    raise ValueError('reference must provide exactly one aligned pose at each executed checkpoint')
                row.update(reference_control_step=step+m, reference_position=reference['position'][indices[0]], reference_quaternion=reference['quaternion'][indices[0]])
            rows.append(row)
            if spec.get('save_observations', False):
                observations.append({'image': request['observation/image'].copy(), 'wrist_image': request['observation/wrist_image'].copy(), 'state': request['observation/state'].copy(), 'flow_noise': noise.copy()})
            step += m
            query += 1
    finally:
        env.close()
    result = {key: np.asarray([row[key] for row in rows]) for key in rows[0]}
    if observations:
        result.update({key: np.asarray([row[key] for row in observations]) for key in observations[0]})
    result.update(initial_state_hash=initial_hash, policy_seed=entry.get('policy_seed', 0), coordinate_frame=spec['coordinate_frame'], trajectory_id=entry['trajectory_id'], split='calibration', runtime_id=client.metadata['runtime_id'], activation_bits=spec['activation_bits'], weight_bits=spec['weight_bits'], reference_kind='aligned_demonstration' if reference is not None else '', prompt=prompt, success=success, h=h, rotation_tail_length=spec['rotation_tail_length'])
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(args.manifest.read_text())
    if spec['split'] != 'calibration' or spec['activation_bits'] not in (2, 4, 8, 16):
        raise ValueError('this entry point only collects offline calibration trajectories')
    args.output.mkdir(parents=True, exist_ok=False)
    with DeterministicPolicyClient(args.host, args.port, raw_shared_memory_transport=True) as client:
        if client.metadata['weight_bits'] != spec['weight_bits']:
            raise ValueError('runtime weight precision does not match the calibration manifest')
        client.register_benchmark_client()
        for index, entry in enumerate(spec['trajectories']):
            trace = collect_episode(client, spec, entry, args.manifest.parent)
            path = args.output / f'trajectory_{index:03d}.npz'
            np.savez_compressed(path, **trace)
            print(json.dumps({'trajectory_id': entry['trajectory_id'], 'success': bool(trace['success']), 'queries': len(trace['query_index']), 'output': str(path)}), flush=True)

if __name__ == '__main__':
    main()
