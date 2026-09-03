from __future__ import annotations

import hashlib
import re
from enum import Enum
from pathlib import Path

import torch

from .manifest import ModuleSpec, RuntimeManifest


LINEAR_SUFFIX = re.compile(r"(?:q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$")
ATTENTION_SUFFIX = re.compile(r"(?:q_proj|k_proj|v_proj|o_proj)$")


class QuantizationPolicy(str, Enum):
    RTN_ALL = "rtn_all"
    QUANTVLA_COMPAT = "quantvla_compat"
    QUANTVLA_PREFIX_HYBRID = "quantvla_prefix_hybrid"
    QUANTVLA_QUANT_ONLY = "quantvla_quant_only"


def checkpoint_sha256(path: str | Path, chunk_bytes: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_bytes):
            digest.update(chunk)
    return digest.hexdigest()


def classify_linear(name: str) -> str:
    if ".vision_tower." in name or name.startswith("vision_tower."):
        return "vision"
    if ".paligemma.model.language_model." in name or name.startswith("paligemma.model.language_model."):
        return "prefix"
    if ".gemma_expert.model." in name or name.startswith("gemma_expert.model."):
        return "flow"
    return "other"


def should_quantize(name: str, group: str, policy: QuantizationPolicy) -> bool:
    if group not in {"prefix", "flow"} or not LINEAR_SUFFIX.search(name):
        return False
    if policy in {
        QuantizationPolicy.QUANTVLA_COMPAT,
        QuantizationPolicy.QUANTVLA_QUANT_ONLY,
    }:
        # QuantVLA's selective layout keeps every attention projection in
        # floating point in both the language backbone and the DiT action
        # head.  Earlier DyQ manifests only bypassed expert attention, which
        # was not the layout described or implemented by QuantVLA.  The
        # correction is safe for existing archives because the frozen
        # manifest, rather than this function, controls their runtime scope.
        return ATTENTION_SUFFIX.search(name) is None
    if policy is QuantizationPolicy.QUANTVLA_PREFIX_HYBRID and group == "prefix":
        # Real π0.5-LIBERO edge cutting showed that expert W4A4 attention is
        # both accurate and substantially faster, while prefix A4 is the
        # accuracy bottleneck.  Preserve QuantVLA's selective attention
        # layout only in the prefix and quantize every flow projection.
        return ATTENTION_SUFFIX.search(name) is None
    return True


def build_runtime_manifest(
    model: torch.nn.Module,
    checkpoint_digest: str,
    policy: QuantizationPolicy = QuantizationPolicy.RTN_ALL,
    metadata: dict[str, object] | None = None,
) -> RuntimeManifest:
    modules = []
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        group = classify_linear(name)
        modules.append(
            ModuleSpec(
                name=name,
                in_features=module.in_features,
                out_features=module.out_features,
                quantized=should_quantize(name, group, policy),
                group=group,
            )
        )
    combined_metadata = dict(metadata or {})
    combined_metadata.update(
        {
            "quantization_policy": policy.value,
            "quantization_scope_semantics": (
                "mlp_w4_attention_bf16_both_prefix_and_flow"
                if policy
                in {
                    QuantizationPolicy.QUANTVLA_COMPAT,
                    QuantizationPolicy.QUANTVLA_QUANT_ONLY,
                }
                else (
                    "prefix_mlp_w4_prefix_attention_bf16_flow_all_w4"
                    if policy is QuantizationPolicy.QUANTVLA_PREFIX_HYBRID
                    else "all_attention_and_mlp_linears_w4"
                )
            ),
            "vision_dtype": "bfloat16",
            "layout_version": "shared_w4_column_major_v2_signed",
            "weight_layout": "shared_w4_column_major_v2_signed",
            "activation_granularity": "dynamic_per_token_symmetric",
            "scale_schema": "fp32_per_token_x_fp32_per_output_channel",
            "graph_version": "prefix3_flow3_v1",
            "kernel_variants": {
                "w4a8_variant2": "flow GateUp (M,N,K)==(10,8192,1024)",
                "w4a8_variant3": "other frozen flow shapes with M=10",
                "w4a8_variant1": "prefix GateUp (M,N,K)==(968,32768,2048)",
                "w4a8_variant0": "all other frozen prefix shapes",
            },
        }
    )
    return RuntimeManifest(
        checkpoint_sha256=checkpoint_digest,
        modules=tuple(modules),
        metadata=combined_metadata,
    )
