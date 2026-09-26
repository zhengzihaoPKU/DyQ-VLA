from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis1.constants import MAX_STEPS, flow_noise
from analysis1.protocol import DeterministicPolicyClient
from dyq_method import load_dyq_vla_config
from dyq_session import DyQVLASession
from libero_execution import execute_chunk, make_environment, policy_observation


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--profile', type=Path, required=True)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8125)
    parser.add_argument('--suite', choices=tuple(MAX_STEPS), required=True)
    parser.add_argument('--task', type=int, required=True)
    parser.add_argument('--initial-index', type=int, required=True)
    parser.add_argument('--policy-seed', type=int, default=0)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    config = load_dyq_vla_config(args.profile)
    payload = json.loads(args.profile.read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    environment, observation, prompt = make_environment(args.suite, args.task, args.initial_index)
    rows, step, query, success = [], 0, 0, False
    try:
        with DeterministicPolicyClient(args.host, args.port, raw_shared_memory_transport=True) as client:
            client.register_benchmark_client(egl_ready=True)
            session = DyQVLASession(client, config, payload['runtime_id'], payload['rotation_projection_sha256'])
            while step < MAX_STEPS[args.suite] and not success:
                request = policy_observation(observation, prompt)
                before = np.asarray(observation['robot0_eef_pos']).copy()
                noise = flow_noise(args.suite, args.task, args.initial_index, query, args.policy_seed)
                start = time.perf_counter_ns()
                commands, info = session.infer(request, noise, before)
                action_ready_ms = (time.perf_counter_ns() - start) / 1e6
                observation, applied, success = execute_chunk(environment, observation, commands, remaining_steps=MAX_STEPS[args.suite] - step, h=config.h)
                terminal = success or step + len(applied) >= MAX_STEPS[args.suite]
                feedback = session.record_execution(observation['robot0_eef_pos'], applied, terminated=terminal)
                timing = info['response']['runtime_timing_ms']
                rows.append({'query_index': query, 'control_step': step, 'm_t': len(applied), 'b_t': info['selection']['b_t'], 'action_plan': info['action_plan'].tolist(), 'applied_actions': applied.tolist(), 'H_t': feedback['H_t'].tolist(), 's_hat_t_d': info['selection']['s_hat_t_d'].tolist(), 'r_previous_d': info['selection']['r_previous_d'].tolist(), 'alpha_t': info['compensation']['alpha_t'], 'position_before': before.tolist(), 'position_after': np.asarray(observation['robot0_eef_pos']).tolist(), 'model_inference_ms': timing['prefix_gpu_ms'] + timing['flow_gpu_ms'], 'action_ready_ms': action_ready_ms, 'terminated': terminal})
                step += len(applied)
                query += 1
                print(json.dumps({'query': query, 'b_t': info['selection']['b_t'], 'm_t': len(applied), 'success': success}), flush=True)
    finally:
        environment.close()
        (args.output / 'execution.json').write_text(json.dumps({'calibration_id': config.calibration_id, 'queries': rows, 'success': success, 'rollout_model_inference_ms': sum(r['model_inference_ms'] for r in rows)}, indent=2, allow_nan=False) + '\n')

if __name__ == '__main__':
    main()
