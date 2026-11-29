from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import torch
from openpi.policies import policy_config
from openpi.training import config as training_config
from safetensors.torch import save_file

from dyq_runtime.execution_plan import build_packed_linear_groups
from dyq_runtime.gpu_guard import assert_gpu_idle
from dyq_runtime.quantvla_quant_only import (
    QuantVLAQuantOnlyConfig,
    audit_quant_only_manifest,
    fit_duquant_input_transform,
    select_quant_only_transform,
)
from dyq_runtime.scope import QuantizationPolicy, build_runtime_manifest, checkpoint_sha256


def _sha256(path: Path, chunk_bytes: int = 32 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_bytes):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass
class _Accumulator:
    features: int
    row_capacity: int
    rows_per_call: int
    peak: torch.Tensor | None = None
    rows: torch.Tensor | None = None
    calls: int = 0
    observed_rows: int = 0

    def observe(self, value: torch.Tensor) -> None:
        matrix = value.detach().reshape(-1, self.features).float()
        self.calls += 1
        self.observed_rows += int(matrix.shape[0])
        peak = matrix.abs().amax(dim=0).cpu()
        self.peak = peak if self.peak is None else torch.maximum(self.peak, peak)
        take = min(self.rows_per_call, int(matrix.shape[0]))
        if take == matrix.shape[0]:
            selected = matrix
        else:
            top_count = take // 2
            top = matrix.abs().amax(dim=1).topk(top_count, sorted=True).indices
            uniform = torch.linspace(
                0, matrix.shape[0] - 1, take - top_count, device=matrix.device
            ).round().long()
            indices = torch.unique(torch.cat((top, uniform)), sorted=True)
            selected = matrix.index_select(0, indices)
        selected = selected.cpu()
        self.rows = selected if self.rows is None else torch.cat((self.rows, selected), dim=0)
        if self.rows.shape[0] > 2 * self.row_capacity:
            score = self.rows.abs().amax(dim=1)
            top_count = self.row_capacity // 2
            top = score.topk(top_count, sorted=True).indices
            remaining = torch.ones(self.rows.shape[0], dtype=torch.bool)
            remaining[top] = False
            pool = torch.nonzero(remaining, as_tuple=False).flatten()
            uniform_positions = torch.linspace(
                0, pool.numel() - 1, self.row_capacity - top_count
            ).round().long()
            keep = torch.cat((top, pool.index_select(0, uniform_positions)))
            self.rows = self.rows.index_select(0, keep)

    def finalize(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.rows is None or self.peak is None:
            raise RuntimeError("calibration accumulator did not observe any activation")
        if self.rows.shape[0] > self.row_capacity:
            score = self.rows.abs().amax(dim=1)
            keep = score.topk(self.row_capacity, sorted=True).indices
            self.rows = self.rows.index_select(0, keep)
        return self.rows, self.peak


def _frozen_samples(roots: tuple[Path, ...], count: int):
    """Build an outcome-blind sample balanced across suite and task.

    A transform selected on only one LIBERO suite can reduce its local Linear
    error while increasing the action error on another suite.  Treating
    ``(suite, task)`` as the calibration stratum prevents that silent
    calibration overfit without consulting policy outputs or task outcomes.
    """

    if not roots:
        raise ValueError("at least one calibration reference root is required")
    resolved = tuple(root.resolve() for root in roots)
    if len(resolved) != len(set(resolved)):
        raise ValueError("calibration reference roots must be unique")

    paths_by_task: dict[tuple[str, str], list[Path]] = {}
    root_by_suite: dict[str, Path] = {}
    for root in resolved:
        suite = root.name
        if suite in root_by_suite:
            raise ValueError(f"duplicate calibration suite name: {suite}")
        root_by_suite[suite] = root
        for path in sorted(root.rglob("*.h5")):
            task = path.relative_to(root).parts[0]
            paths_by_task.setdefault((suite, task), []).append(path)
    if not paths_by_task:
        raise FileNotFoundError(
            "no calibration references below "
            + ", ".join(str(root) for root in resolved)
        )
    strata = sorted(paths_by_task)
    if count < len(strata):
        raise ValueError(
            f"request count {count} cannot cover all {len(strata)} "
            "suite/task calibration strata"
        )
    # Freeze an explicitly task-stratified sample.  Each task receives either
    # floor(count / T) or ceil(count / T) requests; within a task the requests
    # rotate across both initial states and rollout progress.  This prevents a
    # lexicographically sorted file list from silently calibrating on only the
    # first one or two tasks.
    quota = {
        stratum: count // len(strata) + (rank < count % len(strata))
        for rank, stratum in enumerate(strata)
    }
    progress_cycle = (0.15, 0.50, 0.85, 1.00)
    samples = []
    for suite, task in strata:
        paths = paths_by_task[(suite, task)]
        root = root_by_suite[suite]
        for ordinal in range(quota[(suite, task)]):
            path = paths[ordinal % len(paths)]
            progress = progress_cycle[ordinal % len(progress_cycle)]
            with h5py.File(path, "r") as handle:
                prompt = str(handle.attrs["prompt"])
                length = int(handle["policy/image"].shape[0])
                index = int(round(progress * (length - 1)))
                sample_id = f"{suite}/{path.relative_to(root)}:{index}"
                samples.append(
                    (
                        sample_id,
                        {
                            "observation/image": np.asarray(handle["policy/image"][index]),
                            "observation/wrist_image": np.asarray(
                                handle["policy/wrist_image"][index]
                            ),
                            "observation/state": np.asarray(handle["policy/state"][index]),
                            "prompt": prompt,
                        },
                        np.asarray(handle["flow_noise"][index], dtype=np.float32),
                    )
                )
    if len(samples) != count:
        raise RuntimeError(f"requested {count} samples but constructed {len(samples)}")
    return samples


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--references", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--requests", type=int, default=32)
    parser.add_argument("--row-capacity", type=int, default=2048)
    parser.add_argument("--rows-per-call", type=int, default=64)
    parser.add_argument("--block-size", type=int, choices=(16, 32, 64, 128), default=64)
    parser.add_argument("--max-rotation-steps", type=int, default=256)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    idle = assert_gpu_idle()
    model_file = args.checkpoint / "model.safetensors"
    checkpoint_digest = checkpoint_sha256(model_file)
    train_config = training_config.get_config("pi05_libero")
    train_config = dataclasses.replace(
        train_config,
        model=dataclasses.replace(train_config.model, pytorch_compile_mode=None),
    )
    policy = policy_config.create_trained_policy(
        train_config, str(args.checkpoint), pytorch_device="cuda"
    )
    model = policy._model  # noqa: SLF001
    quant_config = QuantVLAQuantOnlyConfig(
        block_size=args.block_size,
        max_rotation_steps=args.max_rotation_steps,
    )
    quant_metadata = quant_config.manifest_payload()
    audit_quant_only_manifest(quant_metadata)
    manifest = build_runtime_manifest(
        model,
        checkpoint_digest,
        QuantizationPolicy.QUANTVLA_QUANT_ONLY,
        metadata=quant_metadata,
    )
    groups = build_packed_linear_groups(manifest)
    modules = dict(model.named_modules())
    accumulators: dict[str, _Accumulator] = {}
    hooks = []
    for group in groups:
        primary = modules[group.members[0]]
        accumulator = _Accumulator(group.in_features, args.row_capacity, args.rows_per_call)
        accumulators[group.name] = accumulator

        def capture(_module, inputs, *, target=accumulator):
            target.observe(inputs[0])

        hooks.append(primary.register_forward_pre_hook(capture))

    reference_roots = tuple(args.references)
    samples = _frozen_samples(reference_roots, args.requests)
    try:
        with torch.inference_mode():
            for ordinal, (sample_id, observation, noise) in enumerate(samples, start=1):
                policy.infer(observation, noise=noise)
                print(f"calibration request {ordinal}/{len(samples)}: {sample_id}", flush=True)
    finally:
        for hook in hooks:
            hook.remove()

    tensors: dict[str, torch.Tensor] = {}
    transform_manifest: dict[str, object] = {
        "schema_version": "dyq-quantvla-quant-only-transform-v1",
        "checkpoint_sha256": checkpoint_digest,
        "quantvla_reference_commit": "9e435e56aac4e743526557e5d9ba6e4fddd6ccca",
        "duquant_reference_commit": "d56cfc6fe97c34c0eb100fec82fe439865905679",
        "config": quant_metadata,
        "calibration": {
            "reference_roots": [str(root.resolve()) for root in reference_roots],
            "request_ids": [sample[0] for sample in samples],
            "request_count": len(samples),
            "selection_strategy": "suite_task_stratified_init_and_progress_v2",
            "stratum_request_counts": {
                stratum: sum(sample[0].startswith(f"{stratum}/") for sample in samples)
                for stratum in sorted(
                    {"/".join(sample[0].split("/", 2)[:2]) for sample in samples}
                )
            },
            "outcome_fields_accessed": False,
            "rows_per_call": args.rows_per_call,
            "row_capacity": args.row_capacity,
        },
        "gpu_idle_preflight": [sample.payload() for sample in idle],
        "groups": {},
    }
    for ordinal, group in enumerate(groups, start=1):
        rows, peak = accumulators[group.name].finalize()
        member_weights = [modules[name].weight.detach().float() for name in group.members]
        weight = torch.cat(member_weights, dim=0)
        transform = fit_duquant_input_transform(
            rows.cuda(), weight, quant_config, activation_peak=peak.cuda()
        )
        transform, selection = select_quant_only_transform(
            rows.cuda(),
            weight,
            transform,
            activation_bits=(16, 8, 4),
            max_rows=64,
            execution_semantics="native_integer",
        )
        prefix = f"transform_{ordinal:03d}"
        tensors[f"{prefix}.smooth"] = transform.smooth.float().contiguous()
        tensors[f"{prefix}.rotation_1"] = transform.rotation_1.float().contiguous()
        tensors[f"{prefix}.permutation"] = transform.permutation.long().contiguous()
        tensors[f"{prefix}.rotation_2"] = transform.rotation_2.float().contiguous()
        transform_manifest["groups"][group.name] = {
            "tensor_prefix": prefix,
            "members": list(group.members),
            "stage": group.stage,
            "kind": group.kind,
            "input_features": group.in_features,
            "block_size": transform.block_size,
            "transform_sha256": transform.sha256(),
            "selection": selection,
            "observed_calls": accumulators[group.name].calls,
            "observed_rows": accumulators[group.name].observed_rows,
            "retained_rows": int(rows.shape[0]),
        }
        print(f"fit transform {ordinal}/{len(groups)}: {group.name}", flush=True)

    selection_counts: dict[str, int] = {}
    for group in transform_manifest["groups"].values():
        selected = str(group["selection"]["selected"])
        selection_counts[selected] = selection_counts.get(selected, 0) + 1
    transform_manifest["selection_summary"] = {
        "counts": dict(sorted(selection_counts.items())),
        "group_count": len(groups),
        "selection_target": "local_quantized_linear_output_error_only",
        "forbidden_targets": [
            "policy_action",
            "task_outcome",
            "residual_error",
        ],
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{args.output.name}.partial.", dir=args.output.parent))
    try:
        tensor_path = staging / "quantvla_quant_only.transforms.safetensors"
        save_file(tensors, tensor_path)
        transform_manifest["tensor_file"] = tensor_path.name
        transform_manifest["tensor_file_sha256"] = _sha256(tensor_path)
        (staging / "transform_manifest.json").write_text(
            json.dumps(transform_manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.rename(staging, args.output)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    print(json.dumps({"output": str(args.output), "groups": len(groups)}, indent=2))


if __name__ == "__main__":
    main()
