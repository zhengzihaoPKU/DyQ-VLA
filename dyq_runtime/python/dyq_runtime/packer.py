from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Collection, Mapping

import torch

from .archive import PackedArchiveWriter, validate_archive
from .execution_plan import PackedLinearGroup, build_packed_linear_groups
from .manifest import RuntimeManifest
from .quantization import (
    PackedW4,
    quantize_weight_w4,
    quantize_weight_w4_mse,
    quantize_weight_w4_mse_power_of_two,
)
from .scope import QuantizationPolicy, build_runtime_manifest


def _tensor_sha256(tensor: torch.Tensor) -> str:
    value = tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(value).hexdigest()


@dataclass(frozen=True, slots=True)
class PackReport:
    manifest_sha256: str
    quantized_module_count: int
    packed_matrix_count: int
    bypass_module_count: int
    logical_weight_values: int
    packed_weight_bytes: int
    weight_copy_count: int
    module_weight_sha256: Mapping[str, str]

    def payload(self) -> dict[str, object]:
        return {
            "manifest_sha256": self.manifest_sha256,
            "quantized_module_count": self.quantized_module_count,
            "packed_matrix_count": self.packed_matrix_count,
            "bypass_module_count": self.bypass_module_count,
            "logical_weight_values": self.logical_weight_values,
            "packed_weight_bytes": self.packed_weight_bytes,
            "weight_copy_count": self.weight_copy_count,
            "module_weight_sha256": dict(self.module_weight_sha256),
        }


def _materialize_quantized_weights(
    model: torch.nn.Module,
    manifest: RuntimeManifest,
    groups: tuple[PackedLinearGroup, ...],
    weight_overrides: Mapping[str, torch.Tensor] | None,
) -> tuple[dict[str, PackedW4], dict[str, str]]:
    modules = dict(model.named_modules())
    overrides = dict(weight_overrides or {})
    expected = {module.name for module in manifest.modules if module.quantized}
    extra = set(overrides) - expected
    if extra:
        raise ValueError(f"weight overrides contain non-quantized modules: {sorted(extra)}")
    packed: dict[str, PackedW4] = {}
    digests: dict[str, str] = {}
    specs = {spec.name: spec for spec in manifest.modules}
    for group in groups:
        members = []
        for name in group.members:
            spec = specs[name]
            module = modules.get(name)
            if not isinstance(module, torch.nn.Linear):
                raise ValueError(f"manifest target is not a Linear module: {name}")
            weight = overrides.get(name, module.weight.detach())
            if tuple(weight.shape) != (spec.out_features, spec.in_features):
                raise ValueError(
                    f"weight shape mismatch for {name}: {tuple(weight.shape)} != "
                    f"{(spec.out_features, spec.in_features)}"
                )
            # Overrides are the integration point for SmoothQuant/QuantVLA.
            # They must already be materialized offline.
            # Quantize on the model's execution device.  CPU and CUDA can
            # resolve the extremely rare exact half-integer RTN boundary to
            # adjacent codes; Analysis fake-QDQ runs on CUDA, so a production
            # CUDA model must freeze the same codes into the archive.
            weight = weight.to(
                device=module.weight.device, dtype=torch.float32
            ).contiguous()
            digests[name] = _tensor_sha256(weight)
            members.append(weight)
        if group.channel_layout == "gate_up_interleaved_v1":
            if len(members) != 2 or members[0].shape != members[1].shape:
                raise ValueError(
                    f"interleaved GateUp requires two equal weights: {group.name}"
                )
            # Keep each gate row adjacent to its corresponding up row in the
            # immutable archive.  This is an offline permutation: it adds no
            # runtime transform or second copy of the W4 bitstream.
            fused_weight = torch.stack(members, dim=1).reshape(
                2 * members[0].shape[0], members[0].shape[1]
            )
        elif group.channel_layout == "concatenated":
            fused_weight = torch.cat(members, dim=0) if len(members) > 1 else members[0]
        else:
            raise ValueError(
                f"unsupported packed channel layout {group.channel_layout!r}: {group.name}"
            )
        # Match the independent fake-QDQ definition.  FP16 scale metadata is
        # only a few MiB smaller, but introduces a second, unintended scale
        # quantization whose error compounds through the closed-loop model.
        if manifest.metadata.get("quantization_policy") == "quantvla_quant_only":
            quantized = (
                quantize_weight_w4_mse_power_of_two(
                    fused_weight, scale_dtype=torch.float32
                )
                if manifest.metadata.get("weight_scale_constraint") == "power_of_two"
                else quantize_weight_w4_mse(
                    fused_weight, scale_dtype=torch.float32
                )
            )
        else:
            quantized = quantize_weight_w4(
                fused_weight, scale_dtype=torch.float32
            )
        packed[group.name] = PackedW4(
            data=quantized.data.cpu(),
            scale=quantized.scale.cpu(),
            logical_k=quantized.logical_k,
            logical_n=quantized.logical_n,
        )
    return packed, digests


def pack_model_linears(
    model: torch.nn.Module,
    checkpoint_digest: str,
    destination: str | Path,
    *,
    policy: QuantizationPolicy = QuantizationPolicy.RTN_ALL,
    weight_overrides: Mapping[str, torch.Tensor] | None = None,
    metadata: Mapping[str, object] | None = None,
    sidecar_files: Mapping[str, str | Path] | None = None,
    quantized_module_names: Collection[str] | None = None,
) -> PackReport:
    """Freeze the quantized π0.5 linears into one immutable W4 archive.

    BF16 bypass tensors remain owned by the OpenPI model in this integration
    stage.  `weight_overrides` accepts already-folded SmoothQuant/QuantVLA
    weights and never executes a transform at inference time.
    """

    target = Path(destination)
    if target.exists():
        raise FileExistsError(f"refusing to overwrite packed model directory: {target}")
    pack_metadata = dict(metadata or {})
    pack_metadata.setdefault("runtime_dense_transform", False)
    manifest = build_runtime_manifest(
        model,
        checkpoint_digest,
        policy,
        metadata={
            **pack_metadata,
            "packer": "dyq_runtime.pack_model_linears.v2_gate_up_interleaved",
            "bypass_storage": "openpi_bf16_model",
        },
    )
    if quantized_module_names is not None:
        requested = {str(name) for name in quantized_module_names}
        known = {module.name for module in manifest.modules}
        unknown = requested - known
        if unknown:
            raise ValueError(
                "custom quantization scope contains unknown modules: "
                + ", ".join(sorted(unknown))
            )
        manifest = replace(
            manifest,
            modules=tuple(
                replace(module, quantized=module.name in requested)
                for module in manifest.modules
            ),
            metadata={
                **manifest.metadata,
                "custom_quantized_module_scope": True,
                "custom_quantized_module_count": len(requested),
            },
        )
    groups = build_packed_linear_groups(manifest)
    manifest = replace(
        manifest,
        metadata={
            **manifest.metadata,
            "packed_linear_groups": [group.payload() for group in groups],
            "fused_qkv": True,
            "fused_gate_up": True,
        },
    )
    weights, digests = _materialize_quantized_weights(model, manifest, groups, weight_overrides)
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.partial.", dir=target.parent))
    try:
        manifest.freeze(staging / "runtime_manifest.json")
        PackedArchiveWriter(manifest).write(staging, weights)
        archive = validate_archive(staging)
        for name, source_value in dict(sidecar_files or {}).items():
            source = Path(source_value)
            if Path(name).name != name or name in {
                "runtime_manifest.json",
                "model.w4pack",
                "model.w4pack.json",
                "pack_report.json",
            }:
                raise ValueError(f"invalid packed-model sidecar name: {name!r}")
            if not source.is_file():
                raise FileNotFoundError(source)
            shutil.copy2(source, staging / name)
        report = PackReport(
            manifest_sha256=manifest.sha256,
            quantized_module_count=sum(module.quantized for module in manifest.modules),
            packed_matrix_count=len(weights),
            bypass_module_count=sum(not module.quantized for module in manifest.modules),
            logical_weight_values=sum(weight.logical_n * weight.logical_k for weight in weights.values()),
            packed_weight_bytes=sum(weight.data.numel() * weight.data.element_size() for weight in weights.values()),
            weight_copy_count=int(archive["weight_copy_count"]),
            module_weight_sha256=digests,
        )
        report_path = staging / "pack_report.json"
        report_path.write_text(
            json.dumps({"immutable": True, **report.payload()}, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        # rename(2) publishes the complete directory atomically on one filesystem.
        os.rename(staging, target)
        return report
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
