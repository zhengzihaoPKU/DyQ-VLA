from __future__ import annotations
import argparse
import copy
import hashlib
import json
from pathlib import Path
import numpy as np

def calibrate_response(profile, measurements, states, units, *, quantile=0.9):
    if not 0 < quantile < 1:
        raise ValueError('response quantile must be strictly between zero and one')
    result = copy.deepcopy(profile)
    quant = result['dynamic_quantization_strategy']
    bits = measurements['activation_bits'].tolist()
    reference_column = bits.index(quant['reference_b'])
    h = result['residual_compensation_strategy']['h']
    responses, source, previous, maximum_gain = ([], None, None, 0.0)
    indices = []
    for i, unit in enumerate(units):
        if unit['task'] > 4:
            continue
        indices.append(i)
        if source != unit['source']:
            source, previous, maximum_gain = (unit['source'], None, 0.0)
        if previous is not None:
            actions = measurements['actions'][previous, reference_column].astype(float)
            command = actions[:h, :3].sum(axis=0)
            realized = states[i, :3].astype(float) - states[previous, :3].astype(float)
            gain = float(np.dot(realized, command) / (np.dot(command, command) + 1e-12))
            maximum_gain = max(maximum_gain, gain, 1e-12)
            deficit = max(0.0, 1.0 - gain / (maximum_gain + 1e-12))
            change = float(np.linalg.norm(np.diff(actions[h:2 * h, 3:6], axis=0), axis=1).mean())
            responses.append([deficit, change])
        previous = i
    raw = np.asarray(responses, dtype=float)
    if raw.ndim != 2 or raw.shape[1] != 2 or (not np.isfinite(raw).all()):
        raise ValueError('finite development response observations are required')
    scales = np.quantile(raw, quantile, axis=0)
    if np.any(scales <= 0):
        raise ValueError('development responses must define positive normalization scales')
    quant['response_sensitivity'] = {'translation_deficit_threshold': float(scales[0]), 'rotation_change_threshold': float(scales[1])}
    admissible = [row for row in quant['candidate_configurations'] if all((row['E_d'][d] <= quant['tau_d'][d] for d in ('T', 'R')))]
    if not admissible:
        raise ValueError('reference envelope has no admissible fallback')
    fallback = min(admissible, key=lambda row: row['L_ms'])
    quant['fallback_b'] = fallback['b']
    audit = {'method': 'DyQ-VLA', 'fit_split': 'task <= 4 in each suite', 'development_inputs': len(indices), 'response_pairs': len(raw), 'response_quantile': quantile, 'reference_b': quant['reference_b'], 'response_sensitivity': quant['response_sensitivity'], 'fallback_rule': 'min L(b) among E_T(b) <= tau_T and E_R(b) <= tau_R', 'fallback_b': fallback['b'], 'development_indices': indices, 'candidate_error_latency_and_compensation_unchanged': True, 'activation_16_remains_eligible': True, 'scope': 'Offline normalization; no online clipping, exclusion or A16 blacklist'}
    return (result, audit)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--profile', type=Path, required=True)
    parser.add_argument('--measurements', type=Path, required=True)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    profile = json.loads(args.profile.read_text())
    units = json.loads((args.inputs.parent / 'manifest.json').read_text())['units']
    result, audit = calibrate_response(profile, np.load(args.measurements), np.load(args.inputs)['state'], units)
    audit.update(source_profile=str(args.profile), measurements=str(args.measurements), inputs=str(args.inputs), source_profile_sha256=hashlib.sha256(args.profile.read_bytes()).hexdigest(), measurements_sha256=hashlib.sha256(args.measurements.read_bytes()).hexdigest())
    result['calibration_provenance']['response_calibration'] = str(args.output / 'audit.json')
    for name, value in [('profile.json', result), ('audit.json', audit)]:
        (args.output / name).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    print(json.dumps(audit, indent=2))
if __name__ == '__main__':
    main()
