from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np

def project_residual(activation, qdq_activation, B_R, signed_flow_steps):
    activation, qdq = np.asarray(activation, dtype=float), np.asarray(qdq_activation, dtype=float)
    bank, steps = np.asarray(B_R, dtype=float), np.asarray(signed_flow_steps, dtype=float)
    if activation.shape != qdq.shape or activation.ndim != 3:
        raise ValueError('activations must share [flow_steps,tokens,features]')
    if bank.shape != (3, activation.shape[2]) or steps.shape != (activation.shape[0],):
        raise ValueError('projection and signed sampler coefficients do not match the residual')
    if not all(np.isfinite(x).all() for x in (activation, qdq, bank, steps)):
        raise ValueError('projection inputs must be finite')
    return np.einsum('n,nti,ri->tr', steps, qdq - activation, bank)

def freeze_projection(paths, output, *, runtime_id, coordinate_frame, rotation_command_scale):
    scale = np.asarray(rotation_command_scale, dtype=float)
    if scale.shape != (3,) or np.any(scale <= 0) or not np.isfinite(scale).all():
        raise ValueError('three positive checkpoint-to-controller rotation scales are required')
    total, count, ids = None, 0, set()
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            if str(data['runtime_id'].item()) != runtime_id or str(data['split'].item()) != 'calibration':
                raise ValueError('Jacobian data must belong to this calibration runtime')
            identity = str(data['trajectory_id'].item())
            if identity in ids:
                raise ValueError('duplicate Jacobian calibration trajectory')
            ids.add(identity)
            if 'local_jacobian_sum' in data:
                current = np.asarray(data['local_jacobian_sum'], dtype=float)
                samples = int(data['local_jacobian_count'].item())
            else:
                jacobians = np.asarray(data['local_jacobians'], dtype=float)
                if jacobians.ndim != 5 or jacobians.shape[-2] != 3:
                    raise ValueError('local Jacobians must be [queries,flow_steps,tokens,3,features]')
                current = jacobians.sum(axis=(0, 1))
                samples = jacobians.shape[0] * jacobians.shape[1]
            if current.ndim != 3 or current.shape[1] != 3 or samples < 1 or not np.isfinite(current).all():
                raise ValueError('invalid local Jacobian sum or sample count')
            if total is not None and total.shape != current.shape:
                raise ValueError('calibration Jacobian shapes differ')
            total = current if total is None else total + current
            count += samples
    if len(ids) != 60 or count == 0:
        raise ValueError('projection calibration requires 60 distinct trajectories')
    bank = total.mean(axis=0) / count * scale[:, None]
    metadata = {'schema': 'dyq-vla-rotation-projection-v3', 'runtime_id': runtime_id, 'coordinate_frame': coordinate_frame, 'units': 'normalized_rotation_command', 'calibration_trajectory_ids': sorted(ids), 'local_jacobian_count': count, 'rotation_command_scale': scale.tolist()}
    with Path(output).open('xb') as stream:
        np.savez(stream, B_R=bank.astype(np.float32), metadata=json.dumps(metadata))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(args.manifest.read_text())
    freeze_projection([args.manifest.parent / p for p in spec['local_jacobian_files']], args.output, runtime_id=spec['runtime_id'], coordinate_frame=spec['coordinate_frame'], rotation_command_scale=spec['rotation_command_scale'])

if __name__ == '__main__':
    main()
