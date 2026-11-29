from __future__ import annotations

from typing import Any

import torch
from torch import nn


_original_eager_attention_forward: Any | None = None
_original_gemma_attention_forward: Any | None = None
_broadcast_gqa = False
_fuse_scale_mask = False
_fuse_softmax_cast = False
_fuse_cache_repeat = False
_direct_av_layout = False
_direct_qk_output = False
_cutlass_flow_qk_variant = -1
_parallel_flow_rope_cache = False
_cutlass_flow_av_variant = -1
_cutlass_flow_o_variant = -1
_cutlass_flow_q_variant = -1
_flow_q_splitk_workspace: torch.Tensor | None = None
_defer_flow_o_gated_residual = False
_fuse_flow_o_gated_residual_epilogue = False
_fuse_scale_mask_softmax = False
_direct_mask_strides = True
_parallel_softmax = False
_prefix_softmax_threads = 128
_flow_softmax_threads = 512
_flow_softmax_vec2 = False
_compact_flow_emulated978_softmax = False
_compact_flow_aligned562_softmax = False
_compact_flow_tiled626_softmax = False
_prefix_softmax_vec2 = False
_fuse_rope_static_cache = False
_fuse_flow_softmax_av = False
_compact_flow_av_active_tiles = False
_fuse_flow_tiled626_softmax_value_pack = False
_skip_static_masked_flow_softmax_scores = False
_flow_attention_diagnostic_tag: str | None = None
_flow_attention_diagnostic_layer: int | None = None
_flow_attention_diagnostic_records: dict[str, dict[str, torch.Tensor]] = {}


class _FlowQKVProjection(nn.Module):
    """One-storage BF16 QKV projection for the fixed pi0.5 action expert."""

    def __init__(self, weight: torch.Tensor) -> None:
        super().__init__()
        self.weight = nn.Parameter(weight, requires_grad=False)
        self.direct_variant = -1
        self.splitk_count = 0
        self.splitk_variant = 0
        self.register_buffer(
            "splitk_workspace",
            torch.empty(0, device=weight.device, dtype=torch.uint8),
            persistent=False,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if (
            self.direct_variant >= 0
            and hidden_states.shape[-2:] == (10, 1024)
            and self.weight.shape == (512, 1024)
        ):
            from . import _C

            matrix = hidden_states.reshape(10, 1024).contiguous()
            output = torch.empty(
                (10, 512), device=matrix.device, dtype=matrix.dtype
            )
            _C.cutlass_flow_kv_bf16_variant_out(
                matrix, self.weight, output, self.direct_variant
            )
            return output.reshape(*hidden_states.shape[:-1], 512)
        if (
            self.splitk_count
            and hidden_states.shape[-2:] == (10, 1024)
            and self.weight.shape == (512, 1024)
        ):
            from . import _C

            matrix = hidden_states.reshape(10, 1024).contiguous()
            output = torch.empty(
                (10, 512), device=matrix.device, dtype=matrix.dtype
            )
            _C.cutlass_flow_projection_bf16_splitk_variant_out(
                matrix,
                self.weight,
                self.splitk_workspace,
                output,
                self.splitk_count,
                self.splitk_variant,
            )
            return output.reshape(*hidden_states.shape[:-1], 512)
        return nn.functional.linear(hidden_states, self.weight)


def install_fused_prefix_bf16_qkv(model: nn.Module) -> tuple[int, int]:
    """Replace three QuantVLA BF16 Prefix Q/K/V allocations by one.

    QuantVLA deliberately leaves attention projections in BF16.  The π0.5
    Prefix nevertheless applies Q, K and V to the same [M, 2048] activation.
    Coalescing their storage permits one large GEMM and split views without a
    second weight copy.  The original Parameters are rebound to views of the
    fused allocation so all non-specialized code still observes identical
    values.
    """

    changed = 0
    storage_bytes = 0
    for module in tuple(model.modules()):
        if hasattr(module, "_dyq_prefix_bf16_qkv"):
            continue
        q_proj = getattr(module, "q_proj", None)
        k_proj = getattr(module, "k_proj", None)
        v_proj = getattr(module, "v_proj", None)
        if not all(isinstance(value, nn.Linear) for value in (q_proj, k_proj, v_proj)):
            continue
        if (
            q_proj.in_features != 2048
            or q_proj.out_features != 2048
            or k_proj.in_features != 2048
            or k_proj.out_features != 256
            or v_proj.in_features != 2048
            or v_proj.out_features != 256
            or any(value.bias is not None for value in (q_proj, k_proj, v_proj))
            or any(value.weight.dtype != torch.bfloat16 for value in (q_proj, k_proj, v_proj))
        ):
            continue
        combined = torch.cat(
            (q_proj.weight.detach(), k_proj.weight.detach(), v_proj.weight.detach()),
            dim=0,
        ).contiguous()
        fused = _FlowQKVProjection(combined)
        q_end = q_proj.out_features
        k_end = q_end + k_proj.out_features
        q_proj.weight = nn.Parameter(fused.weight[:q_end], requires_grad=False)
        k_proj.weight = nn.Parameter(fused.weight[q_end:k_end], requires_grad=False)
        v_proj.weight = nn.Parameter(fused.weight[k_end:], requires_grad=False)
        module.add_module("_dyq_prefix_bf16_qkv", fused)
        storage_bytes += combined.numel() * combined.element_size()
        changed += 1
    return changed, storage_bytes


def install_parallel_prefix_qkv(
    model: nn.Module,
    key_stream: torch.cuda.Stream,
    value_stream: torch.cuda.Stream,
) -> int:
    """Run the three original QuantVLA Prefix projections concurrently.

    This deliberately keeps Q, K, and V as independent ``nn.Linear`` calls.
    Their weights, cuBLAS algorithms, accumulation order, BF16 outputs, and
    model-visible rounding points are unchanged; only their CUDA submission
    order differs.
    """

    changed = 0
    for module in tuple(model.modules()):
        q_proj = getattr(module, "q_proj", None)
        k_proj = getattr(module, "k_proj", None)
        v_proj = getattr(module, "v_proj", None)
        if not all(isinstance(value, nn.Linear) for value in (q_proj, k_proj, v_proj)):
            continue
        if (
            q_proj.in_features != 2048
            or q_proj.out_features != 2048
            or k_proj.in_features != 2048
            or k_proj.out_features != 256
            or v_proj.in_features != 2048
            or v_proj.out_features != 256
            or any(value.bias is not None for value in (q_proj, k_proj, v_proj))
        ):
            continue
        object.__setattr__(module, "_dyq_parallel_prefix_key_stream", key_stream)
        object.__setattr__(module, "_dyq_parallel_prefix_value_stream", value_stream)
        changed += 1
    return changed


def _project_parallel_prefix_qkv(
    module: nn.Module, hidden_states: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Submit Q first, then overlap the original K and V GEMMs."""

    key_stream = getattr(module, "_dyq_parallel_prefix_key_stream", None)
    value_stream = getattr(module, "_dyq_parallel_prefix_value_stream", None)
    if key_stream is None or value_stream is None:
        return (
            module.q_proj(hidden_states),
            module.k_proj(hidden_states),
            module.v_proj(hidden_states),
        )
    origin = torch.cuda.current_stream(hidden_states.device)
    key_stream.wait_stream(origin)
    value_stream.wait_stream(origin)
    query_states = module.q_proj(hidden_states)
    with torch.cuda.stream(key_stream):
        key_states = module.k_proj(hidden_states)
    with torch.cuda.stream(value_stream):
        value_states = module.v_proj(hidden_states)
    origin.wait_stream(key_stream)
    origin.wait_stream(value_stream)
    key_states.record_stream(origin)
    value_states.record_stream(origin)
    return query_states, key_states, value_states


def install_coalesced_flow_o_weights(
    model: nn.Module,
) -> tuple[int, int, torch.Tensor | None]:
    """Coalesce the 18 QuantVLA BF16 expert-O weights without duplication.

    A100 can reserve 30 MiB of L2, but the original Parameters are unrelated
    allocations and cannot share one access-policy window.  Rebinding them to
    views of a layer-ordered allocation makes a targeted persistent window
    possible while retaining every BF16 value and the same GEMM interface.
    """

    expert = getattr(
        getattr(model, "paligemma_with_expert", None), "gemma_expert", None
    )
    layers = getattr(getattr(expert, "model", None), "layers", None)
    if layers is None:
        return 0, 0, None
    projections: list[nn.Linear] = []
    for layer in layers:
        projection = getattr(getattr(layer, "self_attn", None), "o_proj", None)
        if not isinstance(projection, nn.Linear):
            return 0, 0, None
        if (
            projection.in_features != 2048
            or projection.out_features != 1024
            or projection.bias is not None
            or projection.weight.dtype != torch.bfloat16
        ):
            return 0, 0, None
        projections.append(projection)
    if len(projections) != 18:
        return 0, 0, None
    combined = torch.stack(
        tuple(projection.weight.detach() for projection in projections), dim=0
    ).contiguous()
    for index, projection in enumerate(projections):
        projection.weight = nn.Parameter(combined[index], requires_grad=False)
    object.__setattr__(model, "_dyq_coalesced_flow_o_storage", combined)
    return len(projections), combined.numel() * combined.element_size(), combined


class _DeferredFlowOResidual:
    """Resolve the exact Flow attention gate and residual in one launch."""

    def __init__(
        self,
        projected: torch.Tensor | None = None,
        *,
        matrix_input: torch.Tensor | None = None,
        weight: torch.Tensor | None = None,
        logical_shape: torch.Size | None = None,
    ) -> None:
        if projected is None and (matrix_input is None or weight is None):
            raise ValueError("deferred Flow O requires a projection or GEMM inputs")
        self.projected = projected
        self.matrix_input = matrix_input
        self.weight = weight
        self.logical_shape = logical_shape

    def resolve_residual(
        self, residual: torch.Tensor, gate: torch.Tensor | None
    ) -> torch.Tensor:
        from . import _C

        matrix_residual = residual.reshape(-1, residual.shape[-1]).contiguous()
        output = torch.empty_like(matrix_residual)
        if self.projected is None:
            if self.matrix_input is None or self.weight is None:
                raise RuntimeError("deferred Flow O GEMM inputs were not retained")
            if gate is not None:
                _C.cutlass_flow_o_bf16_gated_residual_out(
                    self.matrix_input,
                    self.weight,
                    gate.reshape(-1).contiguous(),
                    matrix_residual,
                    output,
                    _cutlass_flow_o_variant,
                )
                return output.reshape_as(residual)
            projected = torch.empty_like(matrix_residual)
            _C.cutlass_flow_o_bf16_variant_out(
                self.matrix_input, self.weight, projected, 5
            )
        else:
            projected = self.projected.reshape(-1, self.projected.shape[-1])
        if projected.shape != matrix_residual.shape:
            raise ValueError("Flow O projection and residual shapes must match")
        if gate is None:
            _C.bf16_residual_out(projected, matrix_residual, output)
        else:
            _C.bf16_gated_residual_out(
                projected,
                matrix_residual,
                gate.reshape(-1).contiguous(),
                output,
            )
        return output.reshape_as(residual)


def install_fused_flow_qkv(model: nn.Module) -> tuple[int, int]:
    """Coalesce expert Q/K/V storage and expose one fixed-shape Flow GEMM.

    The original projection Parameters become contiguous views into the
    coalesced tensor, so Prefix execution still observes the same BF16 values
    without retaining a second copy of the weights.
    """

    changed = 0
    storage_bytes = 0
    for module in tuple(model.modules()):
        if hasattr(module, "_dyq_flow_qkv"):
            continue
        q_proj = getattr(module, "q_proj", None)
        k_proj = getattr(module, "k_proj", None)
        v_proj = getattr(module, "v_proj", None)
        if not all(isinstance(value, nn.Linear) for value in (q_proj, k_proj, v_proj)):
            continue
        if (
            q_proj.in_features != 1024
            or q_proj.out_features != 2048
            or k_proj.in_features != 1024
            or k_proj.out_features != 256
            or v_proj.in_features != 1024
            or v_proj.out_features != 256
            or any(value.bias is not None for value in (q_proj, k_proj, v_proj))
        ):
            continue
        combined = torch.cat(
            (q_proj.weight.detach(), k_proj.weight.detach(), v_proj.weight.detach()),
            dim=0,
        ).contiguous()
        fused = _FlowQKVProjection(combined)
        q_end = q_proj.out_features
        k_end = q_end + k_proj.out_features
        q_proj.weight = nn.Parameter(fused.weight[:q_end], requires_grad=False)
        k_proj.weight = nn.Parameter(
            fused.weight[q_end:k_end], requires_grad=False
        )
        v_proj.weight = nn.Parameter(fused.weight[k_end:], requires_grad=False)
        module.add_module("_dyq_flow_qkv", fused)
        storage_bytes += combined.numel() * combined.element_size()
        changed += 1
    return changed, storage_bytes


def install_fused_flow_kv(model: nn.Module) -> tuple[int, int]:
    """Coalesce only equal-shaped K/V projections into one BF16 GEMM."""

    changed = 0
    storage_bytes = 0
    for module in tuple(model.modules()):
        if hasattr(module, "_dyq_flow_kv") or hasattr(module, "_dyq_flow_qkv"):
            continue
        q_proj = getattr(module, "q_proj", None)
        k_proj = getattr(module, "k_proj", None)
        v_proj = getattr(module, "v_proj", None)
        if not all(isinstance(value, nn.Linear) for value in (q_proj, k_proj, v_proj)):
            continue
        if (
            q_proj.in_features != 1024
            or q_proj.out_features != 2048
            or k_proj.in_features != 1024
            or k_proj.out_features != 256
            or v_proj.in_features != 1024
            or v_proj.out_features != 256
            or k_proj.bias is not None
            or v_proj.bias is not None
        ):
            continue
        combined = torch.cat(
            (k_proj.weight.detach(), v_proj.weight.detach()), dim=0
        ).contiguous()
        fused = _FlowQKVProjection(combined)
        split = k_proj.out_features
        k_proj.weight = nn.Parameter(fused.weight[:split], requires_grad=False)
        v_proj.weight = nn.Parameter(fused.weight[split:], requires_grad=False)
        module.add_module("_dyq_flow_kv", fused)
        storage_bytes += combined.numel() * combined.element_size()
        changed += 1
    return changed, storage_bytes


def set_fused_flow_kv_splitk(
    model: nn.Module,
    enabled: bool,
    *,
    split_count: int = 4,
    variant: int = 0,
) -> int:
    """Select the exact static-workspace split-K kernel for fused Flow KV."""

    if split_count not in (2, 4):
        raise ValueError("fused Flow KV split-K count must be 2 or 4")
    if variant not in range(7):
        raise ValueError("fused Flow KV split-K variant must be in [0,6]")
    changed = 0
    for module in model.modules():
        fused = getattr(module, "_dyq_flow_kv", None)
        if not isinstance(fused, _FlowQKVProjection):
            continue
        fused.splitk_count = split_count if enabled else 0
        fused.splitk_variant = variant
        required = 128 * 1024 if enabled else 0
        if fused.splitk_workspace.numel() != required:
            fused.splitk_workspace = torch.empty(
                required, device=fused.weight.device, dtype=torch.uint8
            )
        changed += 1
    return changed


def set_fused_flow_kv_variant(model: nn.Module, variant: int) -> int:
    """Select a fixed-shape, non-split Flow KV Tensor Core kernel."""

    if variant not in range(-1, 6):
        raise ValueError("fused Flow KV variant must be in [-1,5]")
    changed = 0
    for module in model.modules():
        fused = getattr(module, "_dyq_flow_kv", None)
        if not isinstance(fused, _FlowQKVProjection):
            continue
        fused.direct_variant = variant
        changed += 1
    return changed


def install_parallel_flow_q_kv(
    model: nn.Module, stream: torch.cuda.Stream
) -> int:
    """Overlap the exact Q projection with the exact fused-KV projection.

    This is deliberately a scheduling-only optimization: both projections
    retain their original weights, kernels, accumulation order, and BF16
    outputs.  The side stream is forked after the attention input is ready and
    joined before either result is consumed, which is safe for CUDA Graph
    capture and leaves the model-visible arithmetic unchanged.
    """

    changed = 0
    for module in tuple(model.modules()):
        if not hasattr(module, "_dyq_flow_kv"):
            continue
        object.__setattr__(module, "_dyq_parallel_flow_kv_stream", stream)
        changed += 1
    return changed


def _project_flow_q_and_kv(
    module: nn.Module,
    hidden_states: torch.Tensor,
    fused_kv: nn.Module,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch Q and fused-KV concurrently without changing either result."""

    side_stream = getattr(module, "_dyq_parallel_flow_kv_stream", None)
    if side_stream is None:
        return _flow_q_projection(module, hidden_states), fused_kv(hidden_states)
    origin = torch.cuda.current_stream(hidden_states.device)
    # Establish the dependency before either projection is submitted.  Submit
    # the wider Q projection first on the origin stream, then submit the
    # smaller fused-KV projection on the side stream.  Both GEMMs are still
    # independent and overlap, but the latency-dominant Q kernel reaches the
    # device scheduler first instead of waiting behind the short KV kernel.
    # No arithmetic, tensor, or stream dependency is changed.
    side_stream.wait_stream(origin)
    query_states = _flow_q_projection(module, hidden_states)
    with torch.cuda.stream(side_stream):
        projected_kv = fused_kv(hidden_states)
    origin.wait_stream(side_stream)
    projected_kv.record_stream(origin)
    return query_states, projected_kv


def _flow_q_projection(
    module: nn.Module, hidden_states: torch.Tensor
) -> torch.Tensor:
    """Dispatch the fixed M10 expert Q projection without repacking weight."""

    if (
        _cutlass_flow_q_variant < 0
        or hidden_states.shape[-2:] != (10, 1024)
        or module.q_proj.in_features != 1024
        or module.q_proj.out_features != 2048
        or module.q_proj.bias is not None
    ):
        return module.q_proj(hidden_states)
    from . import _C

    matrix = hidden_states.reshape(10, 1024).contiguous()
    output = torch.empty((10, 2048), device=matrix.device, dtype=matrix.dtype)
    if _cutlass_flow_q_variant >= 9:
        # Startup-owned workspace for the diagnostic sliced-K Q projection.
        # Expert layers and denoising steps consume it serially; the only
        # concurrent projection is KV, which never touches this allocation.
        global _flow_q_splitk_workspace
        if (
            _flow_q_splitk_workspace is None
            or _flow_q_splitk_workspace.device != matrix.device
        ):
            _flow_q_splitk_workspace = torch.empty(
                16 * 1024 * 1024, device=matrix.device, dtype=torch.uint8
            )
        _C.cutlass_flow_projection_bf16_splitk_variant_out(
            matrix,
            module.q_proj.weight,
            _flow_q_splitk_workspace,
            output,
            2 if _cutlass_flow_q_variant == 9 else 4,
            1,
        )
    else:
        _C.cutlass_flow_q_bf16_variant_out(
            matrix, module.q_proj.weight, output, _cutlass_flow_q_variant
        )
    return output.reshape(*hidden_states.shape[:-1], 2048)


def _flow_o_projection(
    module: nn.Module, attention_output: torch.Tensor
) -> torch.Tensor | _DeferredFlowOResidual:
    """Dispatch the fixed M10 expert O projection without changing its weight."""

    if (
        _cutlass_flow_o_variant < 0
        or attention_output.shape[-2:] != (10, 2048)
        or module.o_proj.in_features != 2048
        or module.o_proj.out_features != 1024
        or module.o_proj.bias is not None
    ):
        return module.o_proj(attention_output)
    from . import _C

    matrix = attention_output.reshape(10, 2048).contiguous()
    if (
        _defer_flow_o_gated_residual
        and _fuse_flow_o_gated_residual_epilogue
        and _cutlass_flow_o_variant in (
            5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,
            18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28,
            29, 30, 31, 32, 33, 34, 35, 36
        )
    ):
        return _DeferredFlowOResidual(
            matrix_input=matrix,
            weight=module.o_proj.weight,
            logical_shape=torch.Size((*attention_output.shape[:-1], 1024)),
        )
    output = torch.empty(
        (10, 1024), device=matrix.device, dtype=matrix.dtype
    )
    _C.cutlass_flow_o_bf16_variant_out(
        matrix, module.o_proj.weight, output, _cutlass_flow_o_variant
    )
    projected = output.reshape(*attention_output.shape[:-1], 1024)
    if _defer_flow_o_gated_residual:
        return _DeferredFlowOResidual(projected)
    return projected


def _concat_repeat_kv(
    prefix: torch.Tensor, suffix: torch.Tensor, groups: int
) -> torch.Tensor:
    """Bit-exact torch.cat(dim=2)+Gemma repeat_kv without an intermediate."""

    from . import _C

    if _C is None:
        raise RuntimeError("the DyQ native extension is not installed")
    output = torch.empty(
        (
            prefix.shape[0],
            prefix.shape[1] * groups,
            prefix.shape[2] + suffix.shape[2],
            prefix.shape[3],
        ),
        device=prefix.device,
        dtype=prefix.dtype,
    )
    _C.concat_repeat_kv_bf16_out(prefix, suffix, output, groups)
    return output


def fused_cache_repeat_gemma_attention_forward(
    module: nn.Module,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor | None,
    past_key_value: Any | None = None,
    cache_position: torch.Tensor | None = None,
    use_cache: bool = False,
    **kwargs: Any,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Exact Gemma flow attention with fused dynamic-cache materialization."""

    if _original_gemma_attention_forward is None:
        raise RuntimeError("Gemma attention patch was not initialized")
    # Prefix capture and non-eager backends retain the upstream implementation.
    parallel_prefix = hasattr(module, "_dyq_parallel_prefix_key_stream")
    if (
        past_key_value is None
        or use_cache
        or module.config._attn_implementation != "eager"
    ):
        return _original_gemma_attention_forward(
            module,
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            past_key_value=past_key_value,
            cache_position=cache_position,
            use_cache=use_cache,
            **kwargs,
        )

    from transformers.models.gemma import modeling_gemma

    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, module.head_dim)
    fused_qkv = getattr(module, "_dyq_flow_qkv", None)
    fused_kv = getattr(module, "_dyq_flow_kv", None)
    if fused_qkv is None:
        if fused_kv is None:
            query_states = _flow_q_projection(module, hidden_states)
            key_states = module.k_proj(hidden_states)
            value_states = module.v_proj(hidden_states)
        else:
            query_states, projected_kv = _project_flow_q_and_kv(
                module, hidden_states, fused_kv
            )
            key_states, value_states = projected_kv.split(
                (module.k_proj.out_features, module.v_proj.out_features), dim=-1
            )
    else:
        projected = fused_qkv(hidden_states)
        query_states, key_states, value_states = projected.split(
            (module.q_proj.out_features, module.k_proj.out_features, module.v_proj.out_features),
            dim=-1,
        )
    query_states = query_states.view(hidden_shape).transpose(1, 2)
    key_states = key_states.view(hidden_shape).transpose(1, 2)
    value_states = value_states.view(hidden_shape).transpose(1, 2)
    cosine, sine = position_embeddings
    query_states, key_states = modeling_gemma.apply_rotary_pos_emb(
        query_states, key_states, cosine, sine
    )

    prefix_key, prefix_value = past_key_value[module.layer_idx]
    key_states = _concat_repeat_kv(
        prefix_key, key_states, module.num_key_value_groups
    )
    value_states = _concat_repeat_kv(
        prefix_value, value_states, module.num_key_value_groups
    )
    attention_output, attention_weights = modeling_gemma.eager_attention_forward(
        module,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=0.0 if not module.training else module.attention_dropout,
        scaling=module.scaling,
        **kwargs,
    )
    attention_output = attention_output.reshape(*input_shape, -1).contiguous()
    attention_output = _flow_o_projection(module, attention_output)
    return attention_output, attention_weights


def fused_rope_static_cache_gemma_attention_forward(
    module: nn.Module,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor | None,
    past_key_value: Any | None = None,
    cache_position: torch.Tensor | None = None,
    use_cache: bool = False,
    **kwargs: Any,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Exact short-flow Q/K RoPE with direct K/V static-cache stores."""

    if _original_gemma_attention_forward is None:
        raise RuntimeError("Gemma attention patch was not initialized")
    prefix_qkv = getattr(module, "_dyq_prefix_bf16_qkv", None)
    parallel_prefix = hasattr(module, "_dyq_parallel_prefix_key_stream")
    if (
        past_key_value is None
        or not use_cache
        or not hasattr(past_key_value, "_dyq_prefix_length")
        or module.config._attn_implementation != "eager"
        or (
            hidden_states.shape[-2] > 64
            and prefix_qkv is None
            and not parallel_prefix
        )
    ):
        return _original_gemma_attention_forward(
            module,
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            past_key_value=past_key_value,
            cache_position=cache_position,
            use_cache=use_cache,
            **kwargs,
        )

    from . import _C
    from transformers.models.gemma import modeling_gemma

    # Large-M Prefix path: one BF16 GEMM replaces three projections while the
    # remainder is kept byte-for-byte structurally identical to upstream
    # GemmaAttention.forward.  Correctness is still checked on the complete
    # action because cuBLAS may select a different reduction schedule for the
    # wider N dimension.
    if (prefix_qkv is not None or parallel_prefix) and hidden_states.shape[-2] > 64:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, module.head_dim)
        if prefix_qkv is not None:
            projected = prefix_qkv(hidden_states)
            query_states, key_states, value_states = projected.split(
                (
                    module.q_proj.out_features,
                    module.k_proj.out_features,
                    module.v_proj.out_features,
                ),
                dim=-1,
            )
        else:
            query_states, key_states, value_states = (
                _project_parallel_prefix_qkv(module, hidden_states)
            )
        query_states = query_states.view(hidden_shape).transpose(1, 2)
        key_states = key_states.view(hidden_shape).transpose(1, 2)
        value_states = value_states.view(hidden_shape).transpose(1, 2)
        cosine, sine = position_embeddings
        query_states, key_states = modeling_gemma.apply_rotary_pos_emb(
            query_states, key_states, cosine, sine
        )
        cache_kwargs = {
            "sin": sine,
            "cos": cosine,
            "cache_position": cache_position,
        }
        key_states, value_states = past_key_value.update(
            key_states, value_states, module.layer_idx, cache_kwargs
        )
        attention_output, attention_weights = modeling_gemma.eager_attention_forward(
            module,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not module.training else module.attention_dropout,
            scaling=module.scaling,
            **kwargs,
        )
        attention_output = attention_output.reshape(*input_shape, -1).contiguous()
        return module.o_proj(attention_output), attention_weights

    if _C is None:
        raise RuntimeError("fused RoPE/static-cache update requires native CUDA")
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, module.head_dim)
    fused_qkv = getattr(module, "_dyq_flow_qkv", None)
    fused_kv = getattr(module, "_dyq_flow_kv", None)
    cosine, sine = position_embeddings
    parallel_rope_scheduled = False
    if fused_qkv is None:
        if fused_kv is None:
            query_states = _flow_q_projection(module, hidden_states)
            key_states = module.k_proj(hidden_states)
            value_states = module.v_proj(hidden_states)
        else:
            side_stream = getattr(module, "_dyq_parallel_flow_kv_stream", None)
            if _parallel_flow_rope_cache and side_stream is not None:
                origin = torch.cuda.current_stream(hidden_states.device)
                side_stream.wait_stream(origin)
                query_states = _flow_q_projection(module, hidden_states)
                query_states = query_states.view(hidden_shape).transpose(1, 2)
                query_output = torch.empty(
                    query_states.shape,
                    device=query_states.device,
                    dtype=query_states.dtype,
                )
                _C.rope_bf16_exact_out(
                    query_states, cosine.contiguous(), sine.contiguous(), query_output
                )
                key_cache = past_key_value.key_cache[module.layer_idx]
                value_cache = past_key_value.value_cache[module.layer_idx]
                with torch.cuda.stream(side_stream):
                    projected_kv = fused_kv(hidden_states)
                    key_states, value_states = projected_kv.split(
                        (module.k_proj.out_features, module.v_proj.out_features),
                        dim=-1,
                    )
                    key_states = key_states.view(hidden_shape).transpose(1, 2)
                    value_states = value_states.view(hidden_shape).transpose(1, 2)
                    _C.rope_static_cache_kv_update_bf16_exact_out(
                        key_states,
                        value_states,
                        cosine.contiguous(),
                        sine.contiguous(),
                        key_cache,
                        value_cache,
                        int(past_key_value._dyq_prefix_length),  # noqa: SLF001
                    )
                origin.wait_stream(side_stream)
                projected_kv.record_stream(origin)
                parallel_rope_scheduled = True
            else:
                query_states, projected_kv = _project_flow_q_and_kv(
                    module, hidden_states, fused_kv
                )
                key_states, value_states = projected_kv.split(
                    (module.k_proj.out_features, module.v_proj.out_features), dim=-1
                )
    else:
        projected = fused_qkv(hidden_states)
        query_states, key_states, value_states = projected.split(
            (
                module.q_proj.out_features,
                module.k_proj.out_features,
                module.v_proj.out_features,
            ),
            dim=-1,
        )
    if not parallel_rope_scheduled:
        query_states = query_states.view(hidden_shape).transpose(1, 2)
        key_states = key_states.view(hidden_shape).transpose(1, 2)
        value_states = value_states.view(hidden_shape).transpose(1, 2)
        query_output = torch.empty(
            query_states.shape, device=query_states.device, dtype=query_states.dtype
        )
        key_cache = past_key_value.key_cache[module.layer_idx]
        value_cache = past_key_value.value_cache[module.layer_idx]
        _C.rope_static_cache_update_bf16_exact_out(
            query_states,
            key_states,
            value_states,
            cosine.contiguous(),
            sine.contiguous(),
            query_output,
            key_cache,
            value_cache,
            int(past_key_value._dyq_prefix_length),  # noqa: SLF001
        )
    attention_output, attention_weights = modeling_gemma.eager_attention_forward(
        module,
        query_output,
        key_cache,
        value_cache,
        attention_mask,
        dropout=0.0 if not module.training else module.attention_dropout,
        scaling=module.scaling,
        **kwargs,
    )
    attention_output = attention_output.reshape(*input_shape, -1).contiguous()
    attention_output = _flow_o_projection(module, attention_output)
    return attention_output, attention_weights


def broadcast_gqa_eager_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    **kwargs: Any,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gemma eager attention without materializing identical KV heads."""

    del kwargs
    if key.shape[1] == query.shape[1]:
        key_states = key
        value_states = value
    elif (
        _broadcast_gqa
        and key.shape[1] == 1
        and query.shape[1] == 8
        and query.shape[2] == 10
        and key.shape[2] in (554, 562, 978)
    ):
        # Preserve the logical eight-head interface expected by the fixed
        # kernels while keeping a zero-stride view of the one physical KV
        # head.  Prefix attention must still use Transformers' repeat_kv:
        # its non-flow fallback BMM does not consume a broadcast head.
        key_states = key.expand(-1, query.shape[1], -1, -1)
        value_states = value.expand(-1, query.shape[1], -1, -1)
    else:
        from transformers.models.gemma.modeling_gemma import repeat_kv

        key_states = repeat_kv(key, module.num_key_value_groups)
        value_states = repeat_kv(value, module.num_key_value_groups)
    if (
        _cutlass_flow_qk_variant >= 0
        and query.ndim == 4
        and tuple(query.shape) == (1, 8, 10, 256)
        and key_states.ndim == 4
        and key_states.shape[0] == 1
        and key_states.shape[1] == 8
        and key_states.shape[2] in (554, 562, 978)
        and key_states.shape[3] == 256
    ):
        from . import _C

        if _C is None:
            raise RuntimeError("CUTLASS flow QK requires the native extension")
        flow_key_tokens = key_states.shape[2]
        attention_weights = torch.empty(
            (1, 8, 10, flow_key_tokens), device=query.device, dtype=query.dtype
        )
        _C.cutlass_flow_qk_bf16_variant_out(
            query, key_states, attention_weights, _cutlass_flow_qk_variant
        )
    elif (
        _direct_qk_output
        and query.ndim == 4
        and query.shape[0] == 1
        and key_states.shape[0] == 1
    ):
        attention_weights = torch.bmm(
            query[0],
            key_states[0].transpose(1, 2),
        ).unsqueeze(0)
    else:
        attention_weights = torch.matmul(query, key_states.transpose(2, 3))
    diagnostic_record = None
    if (
        _flow_attention_diagnostic_tag is not None
        and _flow_attention_diagnostic_tag not in _flow_attention_diagnostic_records
        and tuple(attention_weights.shape[:3]) == (1, 8, 10)
        and (
            _flow_attention_diagnostic_layer is None
            or int(module.layer_idx) == _flow_attention_diagnostic_layer
        )
    ):
        diagnostic_record = {
            "query": query.detach().clone(),
            "key": key_states.detach().clone(),
            "value": value_states.detach().clone(),
            "scores": attention_weights.detach().clone(),
        }
        _flow_attention_diagnostic_records[
            _flow_attention_diagnostic_tag
        ] = diagnostic_record
    softmax_done = False
    if attention_mask is not None:
        causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]
        if diagnostic_record is not None:
            diagnostic_record["mask"] = causal_mask.detach().clone()
        if (
            _compact_flow_av_active_tiles
            and _fuse_flow_tiled626_softmax_value_pack
            and _fuse_scale_mask_softmax
            and _parallel_softmax
            and _flow_softmax_vec2
            and diagnostic_record is None
            and dropout == 0.0
            and tuple(attention_weights.shape) == (1, 8, 10, 978)
            and tuple(value_states.shape) == (1, 8, 978, 256)
        ):
            from . import _C

            if _C is None:
                raise RuntimeError(
                    "fused dense-to-K626 softmax/value pack requires CUDA"
                )
            compact_probabilities = torch.empty(
                (1, 8, 10, 626),
                device=attention_weights.device,
                dtype=attention_weights.dtype,
            )
            compact_value = torch.empty(
                (1, 1, 626, 256),
                device=value_states.device,
                dtype=value_states.dtype,
            )
            _C.attention_scale_mask_softmax_exact_flow_tiled626_pack_value_bf16_out(
                attention_weights,
                causal_mask,
                scaling,
                value_states,
                compact_probabilities,
                compact_value,
                512,
                _skip_static_masked_flow_softmax_scores,
            )
            attention_weights = compact_probabilities
            value_states = compact_value.expand(-1, 8, -1, -1)
            softmax_done = True
        if (
            not softmax_done
            and
            _fuse_flow_softmax_av
            and dropout == 0.0
            and tuple(attention_weights.shape) == (1, 8, 10, 978)
            and tuple(value_states.shape) == (1, 8, 978, 256)
        ):
            from . import _C

            if _C is None:
                raise RuntimeError(
                    "fused flow softmax/AV requires the native extension"
                )
            probabilities = torch.empty_like(attention_weights)
            attention_output = torch.empty(
                (1, 10, 8, 256),
                device=attention_weights.device,
                dtype=attention_weights.dtype,
            )
            _C.attention_scale_mask_softmax_av_exact_flow_bf16_out(
                attention_weights,
                causal_mask,
                scaling,
                value_states,
                probabilities,
                attention_output,
            )
            return attention_output, probabilities
        if softmax_done:
            pass
        elif _fuse_scale_mask_softmax:
            from . import _C

            if _C is None:
                raise RuntimeError("the DyQ native extension is not installed")
            softmax_output = torch.empty(
                attention_weights.shape,
                device=attention_weights.device,
                dtype=query.dtype,
            )
            use_flow_vec2 = (
                _parallel_softmax
                and _flow_softmax_vec2
                and attention_weights.ndim == 4
                and tuple(attention_weights.shape[:3]) == (1, 8, 10)
                and attention_weights.shape[3] in (554, 562, 626, 978)
            )
            use_compact_emulated978 = (
                _parallel_softmax
                and _compact_flow_emulated978_softmax
                and tuple(attention_weights.shape) == (1, 8, 10, 554)
            )
            use_compact_aligned562 = (
                _parallel_softmax
                and _compact_flow_aligned562_softmax
                and tuple(attention_weights.shape) == (1, 8, 10, 562)
            )
            use_compact_tiled626 = (
                _parallel_softmax
                and _compact_flow_tiled626_softmax
                and tuple(attention_weights.shape) == (1, 8, 10, 626)
            )
            use_prefix_vec2 = (
                _parallel_softmax
                and _prefix_softmax_vec2
                and tuple(attention_weights.shape) == (1, 8, 968, 968)
            )
            softmax_operator = (
                _C.attention_scale_mask_softmax_exact_compact_emulated978_bf16_out
                if use_compact_emulated978
                else _C.attention_scale_mask_softmax_exact_compact_aligned562_emulated978_bf16_out
                if use_compact_aligned562
                else _C.attention_scale_mask_softmax_exact_compact_tiled626_emulated978_bf16_out
                if use_compact_tiled626
                else _C.attention_scale_mask_softmax_exact_flow_vec2_bf16_out
                if use_flow_vec2
                else _C.attention_scale_mask_softmax_exact_prefix_vec2_bf16_out
                if use_prefix_vec2
                else _C.attention_scale_mask_softmax_exact_block_bf16_out
                if _parallel_softmax
                else _C.attention_scale_mask_softmax_bf16_out
            )
            softmax_arguments = (
                attention_weights,
                causal_mask if _direct_mask_strides else causal_mask.contiguous(),
                scaling,
                softmax_output,
            )
            if (
                _parallel_softmax
                and not use_compact_emulated978
                and not use_compact_aligned562
                and not use_compact_tiled626
                and not use_flow_vec2
                and not use_prefix_vec2
            ):
                softmax_operator(
                    *softmax_arguments,
                    (
                        _flow_softmax_threads
                        if attention_weights.shape[-2] <= 16
                        else _prefix_softmax_threads
                    ),
                )
            else:
                softmax_operator(*softmax_arguments)
            attention_weights = softmax_output
            softmax_done = True
        elif _fuse_scale_mask:
            from . import _C

            if _C is None:
                raise RuntimeError("the DyQ native extension is not installed")
            fused_weights = torch.empty(
                attention_weights.shape,
                device=attention_weights.device,
                dtype=torch.float32,
            )
            _C.attention_scale_mask_bf16_fp32_out(
                attention_weights,
                causal_mask.contiguous(),
                scaling,
                fused_weights,
            )
            attention_weights = fused_weights
        else:
            attention_weights = attention_weights * scaling
            attention_weights = attention_weights + causal_mask
    else:
        attention_weights = attention_weights * scaling
    if softmax_done:
        pass
    elif _fuse_softmax_cast and attention_weights.dtype == torch.float32:
        from . import _C

        if _C is None:
            raise RuntimeError("the DyQ native extension is not installed")
        softmax_output = torch.empty(
            attention_weights.shape,
            device=attention_weights.device,
            dtype=query.dtype,
        )
        _C.softmax_fp32_to_bf16_out(
            attention_weights.contiguous(), softmax_output
        )
        attention_weights = softmax_output
    else:
        attention_weights = nn.functional.softmax(
            attention_weights, dim=-1, dtype=torch.float32
        ).to(query.dtype)
    if diagnostic_record is not None:
        diagnostic_record["probabilities"] = attention_weights.detach().clone()
    attention_weights = nn.functional.dropout(
        attention_weights, p=dropout, training=module.training
    )
    if (
        _compact_flow_av_active_tiles
        and _cutlass_flow_av_variant >= 0
        and attention_weights.ndim == 4
        and tuple(attention_weights.shape) == (1, 8, 10, 978)
        and value_states.ndim == 4
        and tuple(value_states.shape) == (1, 8, 978, 256)
    ):
        from . import _C

        if _C is None:
            raise RuntimeError(
                "compact active-tile flow AV requires the native extension"
            )
        compact_probabilities = torch.empty(
            (1, 8, 10, 626),
            device=attention_weights.device,
            dtype=attention_weights.dtype,
        )
        compact_value = torch.empty(
            (1, 1, 626, 256),
            device=value_states.device,
            dtype=value_states.dtype,
        )
        attention_output = torch.empty(
            (1, 10, 8, 256),
            device=attention_weights.device,
            dtype=attention_weights.dtype,
        )
        _C.flow_av_compact_tiled626_bf16_out(
            attention_weights,
            value_states,
            compact_probabilities,
            compact_value,
            attention_output,
        )
    elif (
        _cutlass_flow_av_variant >= 0
        and attention_weights.ndim == 4
        and tuple(attention_weights.shape[:3]) == (1, 8, 10)
        and attention_weights.shape[3] in (554, 562, 626, 978)
        and value_states.ndim == 4
        and tuple(value_states.shape[:2]) == (1, 8)
        and value_states.shape[2] == attention_weights.shape[3]
        and value_states.shape[3] == 256
    ):
        from . import _C

        if _C is None:
            raise RuntimeError("CUTLASS flow AV requires the native extension")
        attention_output = torch.empty(
            (1, 10, 8, 256),
            device=attention_weights.device,
            dtype=attention_weights.dtype,
        )
        _C.cutlass_flow_av_bf16_variant_out(
            attention_weights,
            value_states,
            attention_output,
            _cutlass_flow_av_variant,
        )
    elif (
        _direct_av_layout
        and attention_weights.ndim == 4
        and attention_weights.shape[0] == 1
    ):
        # pi0.5-LIBERO is batch=1.  Write the batched AV GEMM directly into
        # the [batch, query, head, dim] storage consumed by O projection.
        # The transposed output view is non-overlapping for batch=1 and lets
        # cuBLAS preserve the exact BF16 reduction while eliminating the
        # following transpose().contiguous() materialization.
        attention_output = torch.empty(
            (
                1,
                attention_weights.shape[-2],
                attention_weights.shape[1],
                value_states.shape[-1],
            ),
            device=attention_weights.device,
            dtype=attention_weights.dtype,
        )
        torch.bmm(
            attention_weights[0], value_states[0],
            out=attention_output[0].transpose(0, 1),
        )
    else:
        attention_output = torch.matmul(attention_weights, value_states)
        attention_output = attention_output.transpose(1, 2).contiguous()
    if diagnostic_record is not None:
        diagnostic_record["output"] = attention_output.detach().clone()
    return attention_output, attention_weights


def set_flow_attention_diagnostic(tag: str | None, layer: int | None = None) -> None:
    """Capture the first fixed-Flow attention call under a diagnostic tag."""

    global _flow_attention_diagnostic_tag, _flow_attention_diagnostic_layer
    _flow_attention_diagnostic_tag = tag
    _flow_attention_diagnostic_layer = layer
    if tag is not None:
        _flow_attention_diagnostic_records.pop(tag, None)


def take_flow_attention_diagnostic(tag: str) -> dict[str, torch.Tensor]:
    """Remove and return one diagnostic capture without affecting production."""

    return _flow_attention_diagnostic_records.pop(tag)


def set_broadcast_gqa_attention(enabled: bool) -> None:
    """Select exact eager GQA broadcasting without modifying Transformers."""

    global _broadcast_gqa, _original_eager_attention_forward
    from transformers.models.gemma import modeling_gemma

    if _original_eager_attention_forward is None:
        _original_eager_attention_forward = modeling_gemma.eager_attention_forward
    _broadcast_gqa = bool(enabled)
    _refresh_attention_patch(modeling_gemma)


def set_fused_attention_scale_mask(enabled: bool) -> None:
    """Fuse the exact BF16 scale and FP32 mask stages inside DyQ GQA."""

    global _fuse_scale_mask, _original_eager_attention_forward
    from transformers.models.gemma import modeling_gemma

    if _original_eager_attention_forward is None:
        _original_eager_attention_forward = modeling_gemma.eager_attention_forward
    _fuse_scale_mask = bool(enabled)
    _refresh_attention_patch(modeling_gemma)


def set_fused_attention_softmax_cast(enabled: bool) -> None:
    """Fuse PyTorch's FP32 persistent softmax with its final BF16 cast."""

    global _fuse_softmax_cast, _original_eager_attention_forward
    from transformers.models.gemma import modeling_gemma

    if _original_eager_attention_forward is None:
        _original_eager_attention_forward = modeling_gemma.eager_attention_forward
    _fuse_softmax_cast = bool(enabled)
    _refresh_attention_patch(modeling_gemma)


def set_fused_attention_cache_repeat(enabled: bool) -> None:
    """Fuse exact flow KV concatenation with GQA head replication."""

    global _fuse_cache_repeat, _original_gemma_attention_forward
    from transformers.models.gemma import modeling_gemma

    if _original_gemma_attention_forward is None:
        _original_gemma_attention_forward = modeling_gemma.GemmaAttention.forward
    _fuse_cache_repeat = bool(enabled)
    _refresh_gemma_attention_patch(modeling_gemma)


def set_fused_rope_static_cache_update(enabled: bool) -> None:
    """Fuse short-flow Q/K RoPE with direct static-cache K/V writes."""

    global _fuse_rope_static_cache, _original_gemma_attention_forward
    from transformers.models.gemma import modeling_gemma

    if _original_gemma_attention_forward is None:
        _original_gemma_attention_forward = modeling_gemma.GemmaAttention.forward
    _fuse_rope_static_cache = bool(enabled)
    _refresh_gemma_attention_patch(modeling_gemma)


def set_parallel_flow_rope_cache(enabled: bool) -> None:
    """Overlap exact Q RoPE with exact K-RoPE/V-cache on the KV stream."""

    global _parallel_flow_rope_cache
    _parallel_flow_rope_cache = bool(enabled)


def set_direct_attention_output_layout(enabled: bool) -> None:
    """Write batch-1 AV GEMM directly in token-major O-projection layout."""

    global _direct_av_layout, _original_eager_attention_forward
    from transformers.models.gemma import modeling_gemma

    if _original_eager_attention_forward is None:
        _original_eager_attention_forward = modeling_gemma.eager_attention_forward
    _direct_av_layout = bool(enabled)
    _refresh_attention_patch(modeling_gemma)


def set_direct_qk_attention_output(enabled: bool) -> None:
    """Use exact batch-1 BMM directly into the contiguous QK score layout."""

    global _direct_qk_output, _original_eager_attention_forward
    from transformers.models.gemma import modeling_gemma

    if _original_eager_attention_forward is None:
        _original_eager_attention_forward = modeling_gemma.eager_attention_forward
    _direct_qk_output = bool(enabled)
    _refresh_attention_patch(modeling_gemma)


def set_cutlass_flow_qk_variant(variant: int) -> None:
    """Select a fixed-shape exact SM80 flow QK kernel, or -1 for PyTorch."""

    if variant not in (-1, 0, 1, 2, 5, 8, 9, 10, 11):
        raise ValueError("flow QK variant must be -1/0/1/2/5/8/9/10/11")
    global _cutlass_flow_qk_variant, _original_eager_attention_forward
    from transformers.models.gemma import modeling_gemma

    if _original_eager_attention_forward is None:
        _original_eager_attention_forward = modeling_gemma.eager_attention_forward
    _cutlass_flow_qk_variant = int(variant)
    _refresh_attention_patch(modeling_gemma)


def set_cutlass_flow_o_variant(variant: int) -> None:
    """Select an exact fixed-shape SM80 expert O kernel, or -1 for PyTorch."""

    if variant not in tuple(range(-1, 37)):
        raise ValueError("flow O variant must be -1 or 0..36")
    global _cutlass_flow_o_variant, _original_gemma_attention_forward
    from transformers.models.gemma import modeling_gemma

    if _original_gemma_attention_forward is None:
        _original_gemma_attention_forward = modeling_gemma.GemmaAttention.forward
    _cutlass_flow_o_variant = int(variant)
    _refresh_gemma_attention_patch(modeling_gemma)


def set_cutlass_flow_q_variant(variant: int) -> None:
    """Select an exact fixed-shape SM80 expert Q kernel, or -1 for PyTorch."""

    if variant not in tuple(range(-1, 11)):
        raise ValueError("flow Q variant must be -1 or 0..10")
    global _cutlass_flow_q_variant, _original_gemma_attention_forward
    from transformers.models.gemma import modeling_gemma

    if _original_gemma_attention_forward is None:
        _original_gemma_attention_forward = modeling_gemma.GemmaAttention.forward
    _cutlass_flow_q_variant = int(variant)
    _refresh_gemma_attention_patch(modeling_gemma)


def set_deferred_flow_o_gated_residual(enabled: bool) -> None:
    """Fuse the exact BF16 Flow O gate and residual elementwise boundary."""

    global _defer_flow_o_gated_residual
    _defer_flow_o_gated_residual = bool(enabled)


def set_fused_flow_o_gated_residual_epilogue(enabled: bool) -> None:
    """Fuse the exact Flow O GEMM, BF16 gate, and residual into one kernel."""

    global _fuse_flow_o_gated_residual_epilogue
    _fuse_flow_o_gated_residual_epilogue = bool(enabled)


def set_cutlass_flow_av_variant(variant: int) -> None:
    """Select a fixed-shape SM80 flow AV kernel, or -1 for PyTorch."""

    if variant not in (-1, 0, 1, 5):
        raise ValueError("flow AV variant must be -1/0/1/5")
    global _cutlass_flow_av_variant, _original_eager_attention_forward
    from transformers.models.gemma import modeling_gemma

    if _original_eager_attention_forward is None:
        _original_eager_attention_forward = modeling_gemma.eager_attention_forward
    _cutlass_flow_av_variant = int(variant)
    _refresh_attention_patch(modeling_gemma)


def set_compact_flow_av_active_tiles(enabled: bool) -> None:
    """Select the fixed K626 active-tile AV diagnostic path."""

    global _compact_flow_av_active_tiles, _original_eager_attention_forward
    from transformers.models.gemma import modeling_gemma

    if _original_eager_attention_forward is None:
        _original_eager_attention_forward = modeling_gemma.eager_attention_forward
    _compact_flow_av_active_tiles = bool(enabled)
    _refresh_attention_patch(modeling_gemma)


def set_fused_flow_tiled626_softmax_value_pack(enabled: bool) -> None:
    """Fuse exact dense softmax with the K626 probability/value pack."""

    global _fuse_flow_tiled626_softmax_value_pack
    global _original_eager_attention_forward
    from transformers.models.gemma import modeling_gemma

    if _original_eager_attention_forward is None:
        _original_eager_attention_forward = modeling_gemma.eager_attention_forward
    _fuse_flow_tiled626_softmax_value_pack = bool(enabled)
    _refresh_attention_patch(modeling_gemma)


def set_skip_static_masked_flow_softmax_scores(enabled: bool) -> None:
    """Skip immutable all-masked Flow score loads in the exact K626 pack."""

    global _skip_static_masked_flow_softmax_scores
    _skip_static_masked_flow_softmax_scores = bool(enabled)


def set_fused_flow_softmax_av(enabled: bool) -> None:
    """Fuse exact fixed-flow softmax with the following AV candidate."""

    global _fuse_flow_softmax_av, _original_eager_attention_forward
    from transformers.models.gemma import modeling_gemma

    if _original_eager_attention_forward is None:
        _original_eager_attention_forward = modeling_gemma.eager_attention_forward
    _fuse_flow_softmax_av = bool(enabled)
    _refresh_attention_patch(modeling_gemma)


def set_fused_attention_scale_mask_softmax(enabled: bool) -> None:
    """Fuse exact scale, FP32 mask, persistent softmax and BF16 store."""

    global _fuse_scale_mask_softmax, _original_eager_attention_forward
    from transformers.models.gemma import modeling_gemma

    if _original_eager_attention_forward is None:
        _original_eager_attention_forward = modeling_gemma.eager_attention_forward
    _fuse_scale_mask_softmax = bool(enabled)
    _refresh_attention_patch(modeling_gemma)


def set_direct_attention_mask_strides(enabled: bool) -> None:
    """Let the fused softmax consume a sliced/expanded mask without copying."""

    global _direct_mask_strides
    _direct_mask_strides = bool(enabled)


def set_parallel_attention_softmax(enabled: bool) -> None:
    """Select ATen-order softmax with parallel element transforms."""

    global _parallel_softmax
    _parallel_softmax = bool(enabled)


def set_exact_softmax_threads(prefix_threads: int, flow_threads: int) -> None:
    """Freeze exact-softmax block sizes for the two pi0.5 attention shapes."""

    valid = (128, 256, 512, 1024)
    if prefix_threads not in valid or flow_threads not in valid:
        raise ValueError("exact softmax threads must be 128/256/512/1024")
    global _prefix_softmax_threads, _flow_softmax_threads
    _prefix_softmax_threads = prefix_threads
    _flow_softmax_threads = flow_threads


def set_flow_softmax_vec2(enabled: bool) -> None:
    """Use the bit-exact fixed-shape paired-I/O flow softmax candidate."""

    global _flow_softmax_vec2
    _flow_softmax_vec2 = bool(enabled)


def set_compact_flow_emulated978_softmax(enabled: bool) -> None:
    """Use K554 storage while reproducing the dense K978 softmax tree."""

    global _compact_flow_emulated978_softmax
    _compact_flow_emulated978_softmax = bool(enabled)


def set_compact_flow_aligned562_softmax(enabled: bool) -> None:
    """Use K562 storage while preserving dense-K978 suffix MMA alignment."""

    global _compact_flow_aligned562_softmax
    _compact_flow_aligned562_softmax = bool(enabled)


def set_compact_flow_tiled626_softmax(enabled: bool) -> None:
    """Use K626 storage while preserving every dense nonzero K32 MMA tile."""

    global _compact_flow_tiled626_softmax
    _compact_flow_tiled626_softmax = bool(enabled)


def set_prefix_softmax_vec2(enabled: bool) -> None:
    """Use the bit-exact fixed-shape paired-I/O prefix softmax."""

    global _prefix_softmax_vec2
    _prefix_softmax_vec2 = bool(enabled)


def _refresh_attention_patch(modeling_gemma: Any) -> None:
    modeling_gemma.eager_attention_forward = (
        broadcast_gqa_eager_attention_forward
        if (_broadcast_gqa or _fuse_scale_mask or _fuse_softmax_cast
            or _direct_av_layout or _direct_qk_output
            or _cutlass_flow_qk_variant >= 0
            or _cutlass_flow_av_variant >= 0
            or _compact_flow_av_active_tiles
            or _fuse_scale_mask_softmax)
        else _original_eager_attention_forward
    )


def _refresh_gemma_attention_patch(modeling_gemma: Any) -> None:
    if _fuse_rope_static_cache:
        modeling_gemma.GemmaAttention.forward = (
            fused_rope_static_cache_gemma_attention_forward
        )
    elif _fuse_cache_repeat:
        modeling_gemma.GemmaAttention.forward = (
            fused_cache_repeat_gemma_attention_forward
        )
    else:
        modeling_gemma.GemmaAttention.forward = _original_gemma_attention_forward
