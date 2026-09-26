from __future__ import annotations
import argparse
import dataclasses
import json
from pathlib import Path
import numpy as np
import torch
from .projection import freeze_projection

class LocalRotationJacobianCollector:
    def __init__(self, model):
        from dyq_runtime.quantization import unpack_int4
        self.expert = model.paligemma_with_expert.gemma_expert.model
        self.norm = self.expert.norm
        self.down = self.expert.layers[-1].mlp.down_proj
        self.weight = unpack_int4(self.down.packed_weight, self.down.logical_k).float() * self.down.weight_scale[:, None]
        self.action_weight = model.action_out_proj.weight.detach()[3:6].float()
        self.gate = self.modulation = None
        self.values = []
        self.handles = [self.expert.layers[-1].post_attention_layernorm.register_forward_hook(self.capture_gate), self.norm.register_forward_hook(self.capture_norm)]
        if self.norm.dense is not None:
            self.handles.append(self.norm.dense.register_forward_hook(self.capture_modulation))

    def capture_gate(self, module, inputs, output):
        self.gate = output[1]

    def capture_modulation(self, module, inputs, output):
        self.modulation = output.detach()

    def capture_norm(self, module, inputs, output):
        hidden = inputs[0].detach().float()
        if hidden.shape[0] != 1 or hidden.shape[1] < 10:
            raise ValueError('projection calibration expects one ten-action sample')
        if self.modulation is None:
            scale = 1. + module.weight.detach().float()
            scaled_weight = self.action_weight[None, None] * scale
        else:
            scale = self.modulation.float().chunk(3, dim=-1)[0]
            if scale.ndim == 2:
                scale = scale[:, None]
            scaled_weight = self.action_weight[None, None] * (1. + scale[:, :, None])
        inverse_rms = torch.rsqrt(hidden.square().mean(dim=-1, keepdim=True) + module.eps)
        dot = (scaled_weight * hidden[:, :, None]).sum(dim=-1, keepdim=True)
        pullback = scaled_weight * inverse_rms[:, :, None] - hidden[:, :, None] * dot * inverse_rms[:, :, None].pow(3) / hidden.shape[-1]
        if self.gate is not None:
            gate = self.gate.detach().float()
            if gate.ndim == 2:
                gate = gate[:, None]
            pullback = pullback * gate[:, :, None]
        self.values.append(torch.einsum('btrk,ki->btri', pullback[:, -10:], self.weight)[0].cpu().numpy())
        self.modulation = None

    def finish_query(self):
        if len(self.values) != 10:
            raise ValueError('projection calibration must record all ten flow steps')
        result = np.asarray(self.values, dtype=np.float64)
        self.values.clear()
        return result

    def close(self):
        for handle in self.handles:
            handle.remove()


def main():
    from openpi.policies import policy_config
    from openpi.training import config as training_config
    from dyq_runtime.archive import load_archive
    from dyq_runtime.manifest import RuntimeManifest
    from dyq_runtime.quantvla_quant_only import load_quant_only_transform_sidecar
    from dyq_runtime.torch_adapter import install_packed_linears, set_a16_independent_qdq, set_quantvla_fake_qdq_compatible, set_quantvla_power_of_two_scales
    from dyq_runtime.types import PrecisionPlan
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(args.manifest.read_text())
    if len(spec['observation_trajectories']) != 60:
        raise ValueError('60 calibration observation trajectories are required')
    config = training_config.get_config('pi05_libero')
    config = dataclasses.replace(config, model=dataclasses.replace(config.model, pytorch_compile_mode=None))
    policy = policy_config.create_trained_policy(config, str(args.checkpoint), pytorch_device='cuda')
    manifest = RuntimeManifest.load(args.archive / 'runtime_manifest.json')
    archive = load_archive(args.archive, device='cuda')
    transforms = load_quant_only_transform_sidecar(args.archive)[0] if manifest.metadata.get('quantization_policy') == 'quantvla_quant_only' else {}
    bit = spec['reference_b']
    install_packed_linears(policy._model, manifest, archive, PrecisionPlan(bit, bit), fuse_norms=False, fuse_residuals=False, quantvla_transforms=transforms)
    set_a16_independent_qdq(policy._model, True)
    set_quantvla_fake_qdq_compatible(policy._model, False)
    set_quantvla_power_of_two_scales(policy._model, manifest.metadata.get('activation_scale_constraint') == 'nearest_power_of_two')
    collector = LocalRotationJacobianCollector(policy._model)
    args.output.mkdir(parents=True, exist_ok=False)
    paths = []
    try:
        for index, entry in enumerate(spec['observation_trajectories']):
            with np.load(args.manifest.parent / entry, allow_pickle=False) as trace:
                if str(trace['split'].item()) != 'calibration':
                    raise ValueError('evaluation observations cannot calibrate the projection')
                total, count = None, 0
                for i in range(len(trace['image'])):
                    observation = {'observation/image': trace['image'][i], 'observation/wrist_image': trace['wrist_image'][i], 'observation/state': trace['state'][i], 'prompt': str(trace['prompt'].item())}
                    policy.infer(observation, noise=trace['flow_noise'][i])
                    values = collector.finish_query()
                    value = values.sum(axis=0)
                    total = value if total is None else total + value
                    count += len(values)
                path = args.output / f'local_jacobians_{index:03d}.npz'
                np.savez(path, local_jacobian_sum=total, local_jacobian_count=count, trajectory_id=trace['trajectory_id'], split='calibration', runtime_id=spec['runtime_id'])
                paths.append(path)
                print(json.dumps({'trajectory': index + 1, 'local_jacobians': count}), flush=True)
    finally:
        collector.close()
    freeze_projection(paths, args.output / 'rotation_projection_bank.npz', runtime_id=spec['runtime_id'], coordinate_frame=spec['coordinate_frame'], rotation_command_scale=spec['rotation_command_scale'])

if __name__ == '__main__':
    main()
