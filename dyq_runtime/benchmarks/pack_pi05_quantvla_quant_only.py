from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import re
import tempfile
from pathlib import Path

import torch
from openpi.policies import policy_config
from openpi.training import config as training_config
from safetensors.torch import load_file

from dyq_runtime.checkpoint import (
    PI05_FINGERPRINT_SCHEMA,
    PI05_UNUSED_EXPERT_HEAD,
    pi05_checkpoint_fingerprint,
)
from dyq_runtime.gpu_guard import assert_gpu_idle
from dyq_runtime.packer import pack_model_linears
from dyq_runtime.quantvla_quant_only import (
    DuQuantInputTransform,
    audit_quant_only_manifest,
    materialize_transform_kind,
    transform_weight,
)
from dyq_runtime.scope import QuantizationPolicy, checkpoint_sha256


def _sha256(path: Path, chunk_bytes: int = 32 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_bytes):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--power-of-two-scales", action="store_true")
    parser.add_argument(
        "--quantized-stage",
        choices=("both", "prefix", "flow"),
        default="both",
        help="diagnostic/production scope; attention remains BF16 in every stage",
    )
    parser.add_argument(
        "--flow-bf16-layers",
        default="",
        help="comma-separated action-expert layer indices kept in BF16",
    )
    args = parser.parse_args()
    flow_bf16_layers = {
        int(value)
        for value in args.flow_bf16_layers.split(",")
        if value.strip()
    }
    if any(layer < 0 or layer >= 18 for layer in flow_bf16_layers):
        raise ValueError("flow BF16 layer indices must be in [0,17]")

    def selected_group(group: dict[str, object]) -> bool:
        if args.quantized_stage != "both" and group["stage"] != args.quantized_stage:
            return False
        if group["stage"] != "flow" or not flow_bf16_layers:
            return True
        match = re.search(r"\.layers\.(\d+)\.", str(group["members"][0]))
        if match is None:
            raise ValueError(f"cannot parse flow layer from {group['members'][0]}")
        return int(match.group(1)) not in flow_bf16_layers
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    idle = assert_gpu_idle()
    model_file = args.checkpoint / "model.safetensors"
    checkpoint_digest = checkpoint_sha256(model_file)
    source_transform_manifest_path = args.calibration / "transform_manifest.json"
    transform_manifest = json.loads(
        source_transform_manifest_path.read_text(encoding="utf-8")
    )
    checkpoint_rebound = transform_manifest["checkpoint_sha256"] != checkpoint_digest
    if checkpoint_rebound:
        fingerprint = transform_manifest.get("checkpoint_fingerprint", {})
        if (
            not isinstance(fingerprint, dict)
            or fingerprint.get("schema") != PI05_FINGERPRINT_SCHEMA
            or fingerprint.get("excluded_value_tensors") != [PI05_UNUSED_EXPERT_HEAD]
            or not fingerprint.get("sha256")
        ):
            raise RuntimeError(
                "calibration and checkpoint SHA-256 differ; "
                "no verified tensor fingerprint is available"
            )
        if pi05_checkpoint_fingerprint(model_file) != fingerprint["sha256"]:
            raise RuntimeError("calibration and checkpoint inference tensors differ")
        # The upstream converter randomly initializes the unused expert LM
        # head. Bind the output archive to this exact converted file only
        # after every inference tensor has passed the canonical byte check.
        transform_manifest["source_checkpoint_sha256"] = transform_manifest[
            "checkpoint_sha256"
        ]
        transform_manifest["checkpoint_sha256"] = checkpoint_digest
    audit_quant_only_manifest(transform_manifest["config"])
    transform_file = args.calibration / transform_manifest["tensor_file"]
    if _sha256(transform_file) != transform_manifest["tensor_file_sha256"]:
        raise RuntimeError("transform sidecar SHA-256 mismatch")
    tensors = load_file(str(transform_file), device="cpu")
    transform_manifest_path = source_transform_manifest_path
    temporary_manifest_path = None
    if args.quantized_stage != "both" or flow_bf16_layers or checkpoint_rebound:
        transform_manifest = json.loads(json.dumps(transform_manifest))
        transform_manifest["groups"] = {
            name: group
            for name, group in transform_manifest["groups"].items()
            if selected_group(group)
        }
        selection_counts: dict[str, int] = {}
        for group in transform_manifest["groups"].values():
            selected = str(group["selection"]["selected"])
            selection_counts[selected] = selection_counts.get(selected, 0) + 1
        transform_manifest["selection_summary"]["counts"] = dict(
            sorted(selection_counts.items())
        )
        transform_manifest["selection_summary"]["group_count"] = len(
            transform_manifest["groups"]
        )
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f"quantvla_{args.quantized_stage}_transform_manifest_",
            suffix=".json",
        )
        Path(temporary_name).write_text(
            json.dumps(transform_manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        # ``mkstemp`` returns an open descriptor; close it after the atomic
        # content replacement above so the packer can copy the sidecar.
        import os

        os.close(descriptor)
        transform_manifest_path = Path(temporary_name)
        temporary_manifest_path = transform_manifest_path

    config = training_config.get_config("pi05_libero")
    config = dataclasses.replace(
        config,
        model=dataclasses.replace(config.model, pytorch_compile_mode=None),
    )
    policy = policy_config.create_trained_policy(
        config, str(args.checkpoint), pytorch_device="cuda"
    )
    model = policy._model  # noqa: SLF001
    modules = dict(model.named_modules())
    overrides: dict[str, torch.Tensor] = {}
    quantized_names: set[str] = set()
    for group_name, group in transform_manifest["groups"].items():
        if not selected_group(group):
            continue
        prefix = group["tensor_prefix"]
        transform = DuQuantInputTransform(
            smooth=tensors[f"{prefix}.smooth"],
            rotation_1=tensors[f"{prefix}.rotation_1"],
            permutation=tensors[f"{prefix}.permutation"],
            rotation_2=tensors[f"{prefix}.rotation_2"],
            block_size=int(group["block_size"]),
        )
        if transform.sha256() != group["transform_sha256"]:
            raise RuntimeError(f"transform hash mismatch: {group_name}")
        selected_transform = materialize_transform_kind(
            transform,
            str(group.get("selection", {}).get("selected", "smooth_full")),
        )
        for name in group["members"]:
            module = modules[name]
            if not isinstance(module, torch.nn.Linear):
                raise TypeError(f"transform target is not Linear: {name}")
            overrides[name] = transform_weight(
                module.weight.detach().float(), selected_transform
            )
            quantized_names.add(name)

    expected = sum(
        len(group["members"])
        for group in transform_manifest["groups"].values()
        if selected_group(group)
    )
    if len(overrides) != expected or (
        args.quantized_stage == "both"
        and not flow_bf16_layers
        and len(overrides) != 108
    ):
        raise RuntimeError(f"unexpected transformed module count: {len(overrides)}")
    metadata = {
        **transform_manifest["config"],
        "checkpoint_file": str(model_file.resolve()),
        "checkpoint_file_sha256": checkpoint_digest,
        "quantization_math": (
            "locally_selected_identity_or_DuQuant_smooth_R1_zigzag_R2_then_"
            "symmetric_per_output_W4_MSE_and_dynamic_per_token_Ax"
        ),
        "quantization_execution_device": "cuda",
        "gpu_idle_preflight": [sample.payload() for sample in idle],
        "purpose": "pi05_quantvla_quant_only_dynamic_activation_v1",
        "transform_manifest_file": "transform_manifest.json",
        "transform_manifest_sha256": _sha256(transform_manifest_path),
        "transform_tensor_file": transform_file.name,
        "transform_tensor_sha256": _sha256(transform_file),
        "runtime_dense_transform": True,
        "runtime_dense_transform_fusion_required": True,
        "quantized_stage": args.quantized_stage,
        "flow_bf16_layers": sorted(flow_bf16_layers),
        "weight_scale_constraint": (
            "power_of_two" if args.power_of_two_scales else "none"
        ),
        "activation_scale_constraint": (
            "nearest_power_of_two" if args.power_of_two_scales else "none"
        ),
    }
    report = pack_model_linears(
        model,
        checkpoint_digest,
        args.output,
        policy=QuantizationPolicy.QUANTVLA_QUANT_ONLY,
        weight_overrides=overrides,
        metadata=metadata,
        sidecar_files={
            "transform_manifest.json": transform_manifest_path,
            transform_file.name: transform_file,
        },
        quantized_module_names=quantized_names,
    )
    if temporary_manifest_path is not None:
        temporary_manifest_path.unlink(missing_ok=True)
    print(json.dumps(report.payload(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
