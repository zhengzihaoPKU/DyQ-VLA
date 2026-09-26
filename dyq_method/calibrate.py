from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from urllib.request import urlopen
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'runtime'))
from serve_dyq_vla import environment, server_command
BITS = (2, 4, 8, 16)
INPUTS = ROOT.parent / 'experiment/work/dyq_same_input_bf16_reference_20260910_v2'
REFERENCE = ROOT.parent / 'DyQ_VLA_baseline_audit_20260926/full_m968_actions.npz'

def write(out, name, value):
    (out / name).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')

def collect(args):
    from analysis1.protocol import DeterministicPolicyClient
    data = np.load(INPUTS / 'inputs.npz')
    units = json.loads((INPUTS / 'manifest.json').read_text())['units']
    actions, chunks, timing = ([], [], [])
    with DeterministicPolicyClient('127.0.0.1', args.port, raw_shared_memory_transport=True) as client:
        client.register_benchmark_client()
        write(args.output, 'runtime_metadata.json', dict(client.metadata))
        for i in range(24):
            bit = BITS[i % 4]
            obs = {'observation/image': data['image'][i].copy(), 'observation/wrist_image': data['wrist'][i].copy(), 'observation/state': data['state'][i].copy(), 'prompt': units[i]['prompt']}
            client.infer(obs, data['noise'][i].copy(), variants=('runtime',), monitor_qre=False, prefix_bits=bit, flow_bits=bit)
        for i, unit in enumerate(units):
            obs = {'observation/image': data['image'][i].copy(), 'observation/wrist_image': data['wrist'][i].copy(), 'observation/state': data['state'][i].copy(), 'prompt': unit['prompt']}
            aa, cc, tt = ([], [], [])
            for bit in BITS:
                times = []
                for repeat in range(4):
                    start = time.perf_counter_ns()
                    response = client.infer(obs, data['noise'][i].copy(), variants=('runtime',), monitor_qre=False, prefix_bits=bit, flow_bits=bit)
                    elapsed = (time.perf_counter_ns() - start) / 1000000.0
                    assert response['gpu_audit']['clean'], response['gpu_audit']
                    assert response['residual_monitor_active'], bit
                    action = np.asarray(response['actions']['runtime'], dtype=np.float32).copy()
                    chunk = np.asarray(response['action_residual_chunk'], dtype=np.float32).copy()
                    assert action.shape == (10, 7) and chunk.shape == (5, 3)
                    assert np.isfinite(action).all() and np.isfinite(chunk).all()
                    if repeat:
                        np.testing.assert_array_equal(action, previous_action)
                        np.testing.assert_array_equal(chunk, previous_chunk)
                        times.append(elapsed)
                    previous_action, previous_chunk = (action, chunk)
                if bit == 16:
                    np.testing.assert_array_equal(chunk, np.zeros_like(chunk))
                aa.append(action)
                cc.append(chunk)
                tt.append(times)
            actions.append(aa)
            chunks.append(cc)
            timing.append(tt)
            if i % 20 == 0:
                print(f'calibration: {i + 1}/{len(units)}', flush=True)
    np.savez(args.output / 'measurements.npz', activation_bits=BITS, actions=actions, chunks=chunks, timing_ms=timing)

def fit(out):
    from analysis1.constants import ACTION_SCALES
    from dyq_method.calibrate_response import calibrate_response
    measured = np.load(out / 'measurements.npz')
    reference = np.load(REFERENCE)['actions']
    units = json.loads((INPUTS / 'manifest.json').read_text())['units']
    development = np.array([u['task'] <= 4 for u in units])
    error = (measured['actions'][:, :, :5, :6].astype(float) - reference[:, None, :5, :6]) / ACTION_SCALES[:6]
    rms = np.stack([np.sqrt(np.mean(error[:, :, :, :3] ** 2, axis=(2, 3))), np.sqrt(np.mean(error[:, :, :, 3:] ** 2, axis=(2, 3)))], axis=-1)
    E = np.quantile(rms[development], 0.9, axis=0)
    L = np.median(measured['timing_ms'], axis=2)[development].mean(axis=0)
    q = measured['chunks'][development].astype(float)
    target = error[development, :, :, 3:]
    scalar = float(np.sum(q * target) / max(float(np.sum(q * q)), 1e-12))
    reference_b = 4
    candidates = [{'b': bit, 'E_d': {'T': float(E[j, 0]), 'R': float(E[j, 1])}, 'L_ms': float(L[j])} for j, bit in enumerate(BITS)]
    profile = {'schema': 'dyq-vla-calibration-v2', 'method': 'DyQ-VLA', 'dynamic_quantization_strategy': {'name': 'Dynamic Quantization Strategy for Translation Error Control', 'selection': 'dynamic_activation_precision', 'reference_b': reference_b, 'fallback_b': reference_b, 'tau_d': next((row['E_d'] for row in candidates if row['b'] == reference_b)), 'candidate_configurations': candidates, 'response_sensitivity': {}}, 'residual_compensation_strategy': {'name': 'Residual Compensation Strategy for Rotation Error Control', 'h': 5, 'eta': 0.5, 'rho': 0.967, 'C_R': (scalar * np.eye(3)).tolist(), 'action_scales_R': ACTION_SCALES[3:6].astype(float).tolist()}, 'runtime_optimization': {'name': 'Runtime Optimization for DyQ-VLA Framework', 'weight_bits': 4, 'candidate_activation_bits': list(BITS), 'runtime_extra_forward': False, 'selection_before_each_inference': True}, 'calibration_provenance': {'measurements': str(out / 'measurements.npz'), 'inputs': str(INPUTS / 'inputs.npz'), 'reference_actions': str(REFERENCE), 'reference_sha256': hashlib.sha256(REFERENCE.read_bytes()).hexdigest(), 'reference': 'Original W16A16 full-prefix runtime, matched observations and noise', 'development_samples': int(development.sum()), 'held_out_samples': int((~development).sum()), 'error_units': 'q90 of checkpoint-normalized first-h-action T/R RMS', 'scope': 'Local activation QDQ residual proxy; A16 has zero additional activation QDQ residual', 'latency_scope': 'development-input mean of three measured request medians; all four candidates', 'script': str(Path(__file__).resolve())}}
    profile, response_audit = calibrate_response(profile, measured, np.load(INPUTS / 'inputs.npz')['state'], units)
    profile['calibration_provenance']['response_calibration'] = str(out / 'response_calibration.json')
    write(out, 'response_calibration.json', response_audit)
    write(out, 'profile.json', profile)
    write(out, 'held_out.json', {'E_d_q90_by_activation_bits': {str(b): np.quantile(rms[~development, j], 0.9, axis=0).tolist() for j, b in enumerate(BITS)}, 'C_R_scalar': scalar, 'all_four_precisions_replayed': True, 'repeat_actions_and_residuals_exact': True, 'a16_does_not_reuse_stale_residual': True})
    print(json.dumps(profile, indent=2), flush=True)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--port', type=int, default=8128)
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--fit-only', action='store_true')
    args = parser.parse_args()
    if args.worker:
        collect(args)
        return
    if args.fit_only:
        fit(args.output)
        return
    args.output.mkdir(parents=True, exist_ok=False)
    active = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits'], text=True)
    if active.strip():
        raise RuntimeError('GPU is occupied: ' + active)
    cmd = server_command(args.port)
    write(args.output, 'server_command.json', {'command': cmd})
    env = environment()
    with (args.output / 'server.log').open('w') as log:
        server = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            deadline = time.monotonic() + 900
            while True:
                if server.poll() is not None:
                    raise RuntimeError(f'server exited {server.returncode}; see server.log')
                try:
                    with urlopen(f'http://127.0.0.1:{args.port}/healthz', timeout=1) as response:
                        if response.status == 200:
                            break
                except Exception:
                    pass
                if time.monotonic() > deadline:
                    raise TimeoutError('runtime startup')
                time.sleep(1)
            subprocess.run([sys.executable, '-B', '-u', str(Path(__file__).resolve()), '--output', str(args.output), '--port', str(args.port), '--worker'], cwd=ROOT, env=env, check=True)
        finally:
            if server.poll() is None:
                os.killpg(server.pid, signal.SIGTERM)
                try:
                    server.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(server.pid, signal.SIGKILL)
                    server.wait()
    fit(args.output)
if __name__ == '__main__':
    main()
