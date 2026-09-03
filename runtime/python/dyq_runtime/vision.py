from __future__ import annotations

import types
from typing import Any

import torch
from torch import nn


_original_siglip_eager_attention_forward: Any | None = None
_original_siglip_sdpa_attention_forward: Any | None = None


def _run_exact_camera_pair(
    first_call: Any,
    second_call: Any,
    secondary_stream: torch.cuda.Stream | None,
) -> tuple[Any, Any]:
    """Launch independent camera work concurrently without changing kernels."""

    if secondary_stream is None:
        return first_call(), second_call()
    current_stream = torch.cuda.current_stream()
    secondary_stream.wait_stream(current_stream)
    with torch.cuda.stream(secondary_stream):
        second = second_call()
    first = first_call()
    current_stream.wait_stream(secondary_stream)
    return first, second


class _ExactPairedSiglipPatchEmbedding(nn.Module):
    """Keep the batch-1 convolution algorithm for a two-camera input."""

    def __init__(
        self,
        source: nn.Conv2d,
        secondary_stream: torch.cuda.Stream | None,
    ) -> None:
        super().__init__()
        self.source = source
        self.secondary_stream = secondary_stream

    @property
    def weight(self) -> torch.Tensor:
        return self.source.weight

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if input.shape[0] != 2:
            return self.source(input)
        first, second = _run_exact_camera_pair(
            lambda: self.source(input[0:1]),
            lambda: self.source(input[1:2]),
            self.secondary_stream,
        )
        return torch.cat((first, second), dim=0)


class _ExactPairedSiglipAttention(nn.Module):
    """Run both cameras in one tower while preserving batch-1 attention."""

    def __init__(
        self,
        source: nn.Module,
        secondary_stream: torch.cuda.Stream | None,
    ) -> None:
        super().__init__()
        self.source = source
        self.secondary_stream = secondary_stream

    @property
    def q_proj(self) -> nn.Module:
        # Transformers probes this weight before entering the encoder.
        return self.source.q_proj

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        output_attentions: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if hidden_states.shape[0] != 2:
            return self.source(
                hidden_states, attention_mask, output_attentions
            )
        first, second = _run_exact_camera_pair(
            lambda: self.source(
                hidden_states[0:1],
                None if attention_mask is None else attention_mask[0:1],
                output_attentions,
            ),
            lambda: self.source(
                hidden_states[1:2],
                None if attention_mask is None else attention_mask[1:2],
                output_attentions,
            ),
            self.secondary_stream,
        )
        weights = (
            torch.cat((first[1], second[1]), dim=0)
            if output_attentions
            else None
        )
        return torch.cat((first[0], second[0]), dim=0), weights


class _ExactPairedSiglipMLP(nn.Module):
    """Batch only the bit-exact, weight-dominant SigLIP FC1 projection."""

    def __init__(
        self,
        source: nn.Module,
        secondary_stream: torch.cuda.Stream | None,
    ) -> None:
        super().__init__()
        self.source = source
        self.secondary_stream = secondary_stream

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if hidden_states.shape[0] != 2:
            return self.source(hidden_states)
        weight = self.source.fc1.weight.transpose(0, 1).expand(
            2, -1, -1
        )
        if self.source.fc1.bias is None:
            projected = torch.bmm(hidden_states, weight)
        else:
            bias = self.source.fc1.bias.reshape(1, 1, -1).expand(
                2, hidden_states.shape[1], -1
            )
            # baddbmm keeps the Linear bias in the GEMM epilogue. A separate
            # BF16 add introduces a second rounding and is not bit-exact.
            projected = torch.baddbmm(bias, hidden_states, weight)
        activated = self.source.activation_fn(projected)
        first, second = _run_exact_camera_pair(
            lambda: nn.functional.linear(
                    activated[0],
                    self.source.fc2.weight,
                    self.source.fc2.bias,
                ),
            lambda: nn.functional.linear(
                    activated[1],
                    self.source.fc2.weight,
                    self.source.fc2.bias,
                ),
            self.secondary_stream,
        )
        return torch.stack((first, second), dim=0)


class _ExactPairedLinear(nn.Module):
    """Preserve two independent M-row Linear reductions in one tower."""

    def __init__(
        self,
        source: nn.Linear,
        secondary_stream: torch.cuda.Stream | None,
    ) -> None:
        super().__init__()
        self.source = source
        self.secondary_stream = secondary_stream

    @property
    def weight(self) -> torch.Tensor:
        return self.source.weight

    @property
    def bias(self) -> torch.Tensor | None:
        return self.source.bias

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if input.ndim < 3 or input.shape[0] != 2:
            return self.source(input)
        first, second = _run_exact_camera_pair(
            lambda: nn.functional.linear(
                    input[0], self.source.weight, self.source.bias
                ),
            lambda: nn.functional.linear(
                    input[1], self.source.weight, self.source.bias
                ),
            self.secondary_stream,
        )
        return torch.stack((first, second), dim=0)


def install_exact_paired_siglip_vision(model: nn.Module) -> dict[str, int]:
    """Enable exact two-camera execution with a batched FC1 fast path.

    The two cameras remain independent at every reduction whose batch-2
    backend changes the batch-1 result. Only SigLIP FC1 uses one BMM because
    its frozen M256/K1152/N4304 algorithm is bit-exact when expressed as
    BADD-BMM, including the bias epilogue.
    """

    from transformers.models.siglip.modeling_siglip import (
        SiglipVisionTransformer,
    )

    vision_models = 0
    attention_modules = 0
    mlp_modules = 0
    projector_linears = 0
    secondary_stream = torch.cuda.Stream()
    for vision_model in (
        module for module in model.modules()
        if isinstance(module, SiglipVisionTransformer)
    ):
        patch = vision_model.embeddings.patch_embedding
        if isinstance(patch, _ExactPairedSiglipPatchEmbedding):
            continue
        if not isinstance(patch, nn.Conv2d):
            raise TypeError("paired SigLIP requires the original patch Conv2d")
        vision_model.embeddings.patch_embedding = (
            _ExactPairedSiglipPatchEmbedding(patch, secondary_stream)
        )
        for layer in vision_model.encoder.layers:
            if not isinstance(layer.self_attn, _ExactPairedSiglipAttention):
                layer.self_attn = _ExactPairedSiglipAttention(
                    layer.self_attn, secondary_stream
                )
                attention_modules += 1
            if not isinstance(layer.mlp, _ExactPairedSiglipMLP):
                layer.mlp = _ExactPairedSiglipMLP(
                    layer.mlp, secondary_stream
                )
                mlp_modules += 1
        vision_models += 1

    # PaliGemma applies one final projector after the SigLIP tower. Its
    # batch-2 Linear selects a different cuBLAS reduction, so preserve the
    # two M256 calls until a matching grouped kernel is available.
    for projector in (
        module for module in model.modules()
        if module.__class__.__name__ == "PaliGemmaMultiModalProjector"
    ):
        for name, child in list(projector.named_children()):
            if isinstance(child, _ExactPairedLinear):
                continue
            if isinstance(child, nn.Linear):
                setattr(
                    projector,
                    name,
                    _ExactPairedLinear(child, secondary_stream),
                )
                projector_linears += 1
    if vision_models != 1:
        raise RuntimeError(
            f"paired SigLIP expected one vision model, found {vision_models}"
        )
    return {
        "vision_models": vision_models,
        "attention_modules": attention_modules,
        "mlp_modules": mlp_modules,
        "projector_linears": projector_linears,
    }


def fused_residual_layernorm_siglip_encoder_forward(
    module: nn.Module,
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
    output_attentions: bool = False,
) -> tuple[torch.Tensor, ...]:
    """SigLIP encoder with exact attention-residual → LayerNorm2 fusion."""

    from . import _C

    if _C is None:
        raise RuntimeError("the DyQ native extension is not installed")
    residual = hidden_states
    hidden_states = module.layer_norm1(hidden_states)
    attention_output, attention_weights = module.self_attn(
        hidden_states=hidden_states,
        attention_mask=attention_mask,
        output_attentions=output_attentions,
    )
    if (
        residual.dtype != torch.bfloat16
        or attention_output.dtype != torch.bfloat16
        or not residual.is_contiguous()
        or not attention_output.is_contiguous()
        or residual.shape[-1] != 1152
    ):
        raise TypeError(
            "fused SigLIP residual LayerNorm requires contiguous BF16 H=1152"
        )
    outputs = torch.empty(
        (2, *residual.shape),
        device=residual.device,
        dtype=residual.dtype,
    )
    residual_sum = outputs[0]
    normalized = outputs[1]
    _C.siglip_residual_layernorm_bf16_out(
        attention_output,
        residual,
        module.layer_norm2.weight,
        module.layer_norm2.bias,
        float(module.layer_norm2.eps),
        residual_sum,
        normalized,
    )
    hidden_states = module.mlp(normalized)
    hidden_states = residual_sum + hidden_states
    result = (hidden_states,)
    if output_attentions:
        result += (attention_weights,)
    return result


def fused_layernorm_chain_siglip_encoder_forward(
    module: nn.Module,
    inputs_embeds: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    output_attentions: bool | None = None,
    output_hidden_states: bool | None = None,
) -> Any:
    """Inference-only SigLIP encoder with all internal residual/LN boundaries fused."""

    from transformers.modeling_outputs import BaseModelOutput
    from . import _C

    if _C is None:
        raise RuntimeError("the DyQ native extension is not installed")
    if module.training:
        raise RuntimeError("fused SigLIP LayerNorm chain is inference-only")
    output_attentions = (
        output_attentions
        if output_attentions is not None
        else module.config.output_attentions
    )
    output_hidden_states = (
        output_hidden_states
        if output_hidden_states is not None
        else module.config.output_hidden_states
    )
    encoder_states = () if output_hidden_states else None
    all_attentions = () if output_attentions else None
    hidden_states = inputs_embeds
    normalized_for_attention: torch.Tensor | None = None

    for layer_index, encoder_layer in enumerate(module.layers):
        if output_hidden_states:
            encoder_states = encoder_states + (hidden_states,)
        residual = hidden_states
        if normalized_for_attention is None:
            attention_input = encoder_layer.layer_norm1(hidden_states)
        else:
            attention_input = normalized_for_attention
        attention_output, attention_weights = encoder_layer.self_attn(
            hidden_states=attention_input,
            attention_mask=attention_mask,
            output_attentions=output_attentions,
        )
        attention_buffers = torch.empty(
            (2, *residual.shape),
            device=residual.device,
            dtype=residual.dtype,
        )
        attention_residual = attention_buffers[0]
        mlp_input = attention_buffers[1]
        _C.siglip_residual_layernorm_bf16_out(
            attention_output,
            residual,
            encoder_layer.layer_norm2.weight,
            encoder_layer.layer_norm2.bias,
            float(encoder_layer.layer_norm2.eps),
            attention_residual,
            mlp_input,
        )
        mlp_output = encoder_layer.mlp(mlp_input)

        if layer_index + 1 < len(module.layers):
            next_layer = module.layers[layer_index + 1]
            next_buffers = torch.empty(
                (2, *attention_residual.shape),
                device=attention_residual.device,
                dtype=attention_residual.dtype,
            )
            hidden_states = next_buffers[0]
            normalized_for_attention = next_buffers[1]
            _C.siglip_residual_layernorm_bf16_out(
                mlp_output,
                attention_residual,
                next_layer.layer_norm1.weight,
                next_layer.layer_norm1.bias,
                float(next_layer.layer_norm1.eps),
                hidden_states,
                normalized_for_attention,
            )
        else:
            hidden_states = attention_residual + mlp_output
            normalized_for_attention = None

        if output_attentions:
            all_attentions = all_attentions + (attention_weights,)

    if output_hidden_states:
        encoder_states = encoder_states + (hidden_states,)
    return BaseModelOutput(
        last_hidden_state=hidden_states,
        hidden_states=encoder_states,
        attentions=all_attentions,
    )


def install_fused_siglip_residual_layernorm(model: nn.Module) -> int:
    """Install the exact fixed-H1152 fusion across the vision encoder chain."""

    from transformers.models.siglip.modeling_siglip import SiglipEncoder

    installed = 0
    for module in model.modules():
        if not isinstance(module, SiglipEncoder):
            continue
        if not module.layers or module.layers[0].embed_dim != 1152:
            continue
        for layer in module.layers:
            for layer_norm in (layer.layer_norm1, layer.layer_norm2):
                if layer_norm.weight.dtype != torch.bfloat16:
                    raise TypeError("SigLIP LayerNorm must use BF16 weights")
                if layer_norm.bias is None:
                    raise ValueError("SigLIP LayerNorm fusion requires a bias")
        module.forward = types.MethodType(
            fused_layernorm_chain_siglip_encoder_forward, module
        )
        installed += 2 * len(module.layers) - 1
    return installed


def inplace_siglip_mlp_forward(
    module: nn.Module, hidden_states: torch.Tensor
) -> torch.Tensor:
    """SigLIP MLP with exact BF16 tanh-GELU materialized in place."""

    from . import _C

    if _C is None:
        raise RuntimeError("the DyQ native extension is not installed")
    hidden_states = module.fc1(hidden_states)
    if hidden_states.dtype != torch.bfloat16 or not hidden_states.is_contiguous():
        raise TypeError("fused SigLIP GELU requires contiguous BF16 fc1 output")
    _C.gelu_tanh_bf16_inplace_out(hidden_states, hidden_states, 2)
    return module.fc2(hidden_states)


def install_inplace_siglip_gelu(model: nn.Module) -> int:
    """Install the exact allocation-free tanh-GELU on every SigLIP MLP."""

    from transformers.models.siglip.modeling_siglip import SiglipMLP

    installed = 0
    for module in model.modules():
        if not isinstance(module, SiglipMLP):
            continue
        if getattr(module.config, "hidden_act", None) != "gelu_pytorch_tanh":
            raise ValueError("in-place SigLIP GELU only supports gelu_pytorch_tanh")
        module.forward = types.MethodType(inplace_siglip_mlp_forward, module)
        installed += 1
    return installed


def fused_transpose_siglip_attention_forward(
    module: nn.Module,
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    output_attentions: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """SigLIP attention with three exact GEMMs and one fused QKV transpose."""

    from transformers.models.siglip import modeling_siglip
    from . import _C

    if _C is None:
        raise RuntimeError("the DyQ native extension is not installed")
    batch_size, sequence_length, embed_dim = hidden_states.shape
    query = module.q_proj(hidden_states).view(
        batch_size, sequence_length, module.num_heads, module.head_dim
    )
    key = module.k_proj(hidden_states).view(
        batch_size, sequence_length, module.num_heads, module.head_dim
    )
    value = module.v_proj(hidden_states).view(
        batch_size, sequence_length, module.num_heads, module.head_dim
    )
    output_shape = (
        batch_size, module.num_heads, sequence_length, module.head_dim
    )
    queries = torch.empty(output_shape, device=query.device, dtype=query.dtype)
    keys = torch.empty_like(queries)
    values = torch.empty_like(queries)
    _C.siglip_qkv_transpose_bf16_out(
        query, key, value, queries, keys, values
    )

    attention_interface = modeling_siglip.eager_attention_forward
    if module.config._attn_implementation != "eager":
        if not (
            module.config._attn_implementation == "sdpa" and output_attentions
        ):
            attention_interface = modeling_siglip.ALL_ATTENTION_FUNCTIONS[
                module.config._attn_implementation
            ]
    attention_output, attention_weights = attention_interface(
        module,
        queries,
        keys,
        values,
        attention_mask,
        is_causal=module.is_causal,
        scaling=module.scale,
        dropout=0.0 if not module.training else module.dropout,
    )
    attention_output = attention_output.reshape(
        batch_size, sequence_length, embed_dim
    ).contiguous()
    attention_output = module.out_proj(attention_output)
    if not output_attentions:
        attention_weights = None
    return attention_output, attention_weights


def parallel_qkv_siglip_attention_forward(
    module: nn.Module,
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    output_attentions: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run the three original SigLIP Q/K/V GEMMs concurrently.

    No weights are concatenated and each projection still executes its
    original cuBLAS kernel and BF16 epilogue.  The fixed M256 projections
    launch only 72 CTAs each on A100; independent streams let K/V occupy SMs
    left idle by Q without changing any model-visible reduction.
    """

    from transformers.models.siglip import modeling_siglip
    from . import _C

    if _C is None:
        raise RuntimeError("the DyQ native extension is not installed")
    current = torch.cuda.current_stream(hidden_states.device)
    parent_key = int(current.cuda_stream)
    stream_map = module._dyq_parallel_qkv_stream_map
    streams = stream_map.get(parent_key)
    if streams is None:
        next_pair = len(stream_map)
        pool = module._dyq_parallel_qkv_stream_pool
        if 2 * next_pair + 1 >= len(pool):
            raise RuntimeError("SigLIP parallel-QKV stream pool exhausted")
        streams = (pool[2 * next_pair], pool[2 * next_pair + 1])
        stream_map[parent_key] = streams
    key_stream, value_stream = streams
    key_stream.wait_stream(current)
    value_stream.wait_stream(current)
    with torch.cuda.stream(key_stream):
        key = module.k_proj(hidden_states)
    with torch.cuda.stream(value_stream):
        value = module.v_proj(hidden_states)
    query = module.q_proj(hidden_states)
    current.wait_stream(key_stream)
    current.wait_stream(value_stream)
    # The caching allocator otherwise sees these side-stream outputs only as
    # Python temporaries and may recycle their storage while the captured
    # main stream is still consuming QKV.  Extending ownership to the join
    # stream is required for both replay correctness and bitwise stability.
    key.record_stream(current)
    value.record_stream(current)

    batch_size, sequence_length, embed_dim = hidden_states.shape
    query = query.view(
        batch_size, sequence_length, module.num_heads, module.head_dim
    )
    key = key.view(
        batch_size, sequence_length, module.num_heads, module.head_dim
    )
    value = value.view(
        batch_size, sequence_length, module.num_heads, module.head_dim
    )
    output_shape = (
        batch_size, module.num_heads, sequence_length, module.head_dim
    )
    queries = torch.empty(output_shape, device=query.device, dtype=query.dtype)
    keys = torch.empty_like(queries)
    values = torch.empty_like(queries)
    _C.siglip_qkv_transpose_bf16_out(query, key, value, queries, keys, values)

    attention_interface = modeling_siglip.eager_attention_forward
    if module.config._attn_implementation != "eager":
        if not (
            module.config._attn_implementation == "sdpa" and output_attentions
        ):
            attention_interface = modeling_siglip.ALL_ATTENTION_FUNCTIONS[
                module.config._attn_implementation
            ]
    attention_output, attention_weights = attention_interface(
        module,
        queries,
        keys,
        values,
        attention_mask,
        is_causal=module.is_causal,
        scaling=module.scale,
        dropout=0.0 if not module.training else module.dropout,
    )
    attention_output = attention_output.reshape(
        batch_size, sequence_length, embed_dim
    ).contiguous()
    attention_output = module.out_proj(attention_output)
    if not output_attentions:
        attention_weights = None
    return attention_output, attention_weights


def install_parallel_siglip_qkv(model: nn.Module) -> int:
    """Install exact stream-parallel Q/K/V on fixed SigLIP attention."""

    from transformers.models.siglip.modeling_siglip import SiglipAttention

    installed = 0
    for module in model.modules():
        if not isinstance(module, SiglipAttention):
            continue
        if not all(
            isinstance(value, nn.Linear)
            for value in (module.q_proj, module.k_proj, module.v_proj)
        ):
            raise TypeError(
                "parallel SigLIP QKV requires the original projections"
            )
        # Warmup and capture use distinct parent streams, and two cameras may
        # execute concurrently.  Four preallocated pairs cover both phases;
        # captured replay itself performs no allocation or Python dispatch.
        module._dyq_parallel_qkv_stream_pool = tuple(
            torch.cuda.Stream(device=module.q_proj.weight.device)
            for _ in range(8)
        )
        module._dyq_parallel_qkv_stream_map = {}
        module.forward = types.MethodType(
            parallel_qkv_siglip_attention_forward, module
        )
        installed += 1
    return installed


def install_fused_siglip_qkv_transpose(model: nn.Module) -> int:
    """Install the bit-exact, no-extra-weight SigLIP QKV layout fusion."""

    from transformers.models.siglip.modeling_siglip import SiglipAttention

    installed = 0
    for module in model.modules():
        if not isinstance(module, SiglipAttention):
            continue
        if not all(
            isinstance(value, nn.Linear)
            for value in (module.q_proj, module.k_proj, module.v_proj)
        ):
            raise TypeError(
                "QKV transpose fusion requires the original SigLIP projections"
            )
        module.forward = types.MethodType(
            fused_transpose_siglip_attention_forward, module
        )
        installed += 1
    return installed


def direct_layout_siglip_eager_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    **kwargs: Any,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact SigLIP eager attention with AV written in O-proj layout."""

    del kwargs
    attention_weights = torch.matmul(query, key.transpose(-1, -2)) * scaling
    if attention_mask is not None:
        attention_weights = attention_weights + attention_mask
    attention_weights = nn.functional.softmax(
        attention_weights, dim=-1, dtype=torch.float32
    ).to(query.dtype)
    attention_weights = nn.functional.dropout(
        attention_weights, p=dropout, training=module.training
    )
    if attention_weights.shape[0] == 1:
        output = torch.empty(
            (
                1,
                attention_weights.shape[-2],
                attention_weights.shape[1],
                value.shape[-1],
            ),
            device=attention_weights.device,
            dtype=attention_weights.dtype,
        )
        torch.bmm(
            attention_weights[0], value[0], out=output[0].transpose(0, 1)
        )
        return output, attention_weights
    attention_output = torch.matmul(attention_weights, value)
    return attention_output.transpose(1, 2).contiguous(), attention_weights


def set_direct_siglip_attention_output_layout(enabled: bool) -> None:
    """Remove the batch-1 SigLIP AV transpose materialization exactly."""

    global _original_siglip_eager_attention_forward
    from transformers.models.siglip import modeling_siglip

    if _original_siglip_eager_attention_forward is None:
        _original_siglip_eager_attention_forward = (
            modeling_siglip.eager_attention_forward
        )
    modeling_siglip.eager_attention_forward = (
        direct_layout_siglip_eager_attention_forward
        if enabled
        else _original_siglip_eager_attention_forward
    )


def siglip_flash_kvcache_split1_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    is_causal: bool | None = None,
    **kwargs: Any,
) -> tuple[torch.Tensor, None]:
    """Fixed-shape SigLIP attention without PyTorch's split-KV combine.

    The SO400M tower is encoder-only and always supplies an unmasked 256-token
    self-attention problem.  FlashAttention's KV-cache entry point exposes the
    split count that PyTorch SDPA keeps internal, letting the A100 path force a
    single split and avoid a separate combine kernel.
    """

    del module, kwargs
    if attention_mask is not None:
        raise ValueError("fixed SigLIP split1 attention requires no mask")
    if dropout != 0.0:
        raise ValueError("fixed SigLIP split1 attention is inference-only")
    if is_causal:
        raise ValueError("SigLIP vision attention must be non-causal")
    if query.shape != key.shape or query.shape != value.shape:
        raise ValueError("SigLIP split1 attention requires self-attention shapes")
    if query.ndim != 4 or query.shape[-2:] != (256, 72):
        raise ValueError(
            "SigLIP split1 attention is frozen to head-major [B,H,256,72]"
        )
    from flash_attn import flash_attn_with_kvcache

    output = flash_attn_with_kvcache(
        query.transpose(1, 2),
        key.transpose(1, 2),
        value.transpose(1, 2),
        cache_seqlens=256,
        softmax_scale=scaling,
        causal=False,
        num_splits=1,
    )
    return output, None


def set_siglip_flash_kvcache_split1(enabled: bool) -> None:
    """Select the fixed single-split FlashAttention SigLIP Oracle."""

    global _original_siglip_sdpa_attention_forward
    from transformers.models.siglip import modeling_siglip

    if _original_siglip_sdpa_attention_forward is None:
        _original_siglip_sdpa_attention_forward = (
            modeling_siglip.ALL_ATTENTION_FUNCTIONS["sdpa"]
        )
    modeling_siglip.ALL_ATTENTION_FUNCTIONS["sdpa"] = (
        siglip_flash_kvcache_split1_attention_forward
        if enabled
        else _original_siglip_sdpa_attention_forward
    )


class _ProjectionDTypeSentinel(nn.Module):
    """Zero-byte-compatible q_proj.weight dtype probe used by OpenPI."""

    def __init__(self, *, device: torch.device, dtype: torch.dtype) -> None:
        super().__init__()
        self.register_buffer(
            "weight", torch.empty(0, device=device, dtype=dtype), persistent=False
        )

    def forward(self, _: torch.Tensor) -> torch.Tensor:
        raise RuntimeError("the fused SigLIP path must not execute q_proj sentinel")


def fused_siglip_attention_forward(
    module: nn.Module,
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    output_attentions: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """SigLIP attention with one concatenated BF16 QKV projection."""

    from transformers.models.siglip import modeling_siglip

    batch_size, sequence_length, embed_dim = hidden_states.shape
    projected = module.qkv_proj(hidden_states)
    queries, keys, values = projected.split(embed_dim, dim=-1)
    queries = queries.view(
        batch_size, sequence_length, module.num_heads, module.head_dim
    ).transpose(1, 2)
    keys = keys.view(
        batch_size, sequence_length, module.num_heads, module.head_dim
    ).transpose(1, 2)
    values = values.view(
        batch_size, sequence_length, module.num_heads, module.head_dim
    ).transpose(1, 2)

    attention_interface = modeling_siglip.eager_attention_forward
    if module.config._attn_implementation != "eager":
        if module.config._attn_implementation == "sdpa" and output_attentions:
            # Match upstream's exact fallback without emitting a second warning.
            attention_interface = modeling_siglip.eager_attention_forward
        else:
            attention_interface = modeling_siglip.ALL_ATTENTION_FUNCTIONS[
                module.config._attn_implementation
            ]
    attention_output, attention_weights = attention_interface(
        module,
        queries,
        keys,
        values,
        attention_mask,
        is_causal=module.is_causal,
        scaling=module.scale,
        dropout=0.0 if not module.training else module.dropout,
    )
    attention_output = attention_output.reshape(
        batch_size, sequence_length, embed_dim
    ).contiguous()
    attention_output = module.out_proj(attention_output)
    if not output_attentions:
        attention_weights = None
    return attention_output, attention_weights


@torch.no_grad()
def install_fused_siglip_qkv(model: nn.Module) -> tuple[int, int]:
    """Replace each SigLIP Q/K/V triplet by one inference-only projection."""

    from transformers.models.siglip.modeling_siglip import SiglipAttention

    installed = 0
    storage_bytes = 0
    # Snapshot first because installation adds qkv_proj to each module.
    for module in list(model.modules()):
        if not isinstance(module, SiglipAttention):
            continue
        if getattr(module, "qkv_proj", None) is not None:
            installed += 1
            qkv = module.qkv_proj
            storage_bytes += qkv.weight.numel() * qkv.weight.element_size()
            if qkv.bias is not None:
                storage_bytes += qkv.bias.numel() * qkv.bias.element_size()
            continue
        q_proj = module.q_proj
        k_proj = module.k_proj
        v_proj = module.v_proj
        if not all(isinstance(value, nn.Linear) for value in (q_proj, k_proj, v_proj)):
            raise TypeError("SigLIP Q/K/V projections must be torch Linear modules")
        has_bias = q_proj.bias is not None
        if (k_proj.bias is not None) != has_bias or (v_proj.bias is not None) != has_bias:
            raise ValueError("SigLIP Q/K/V bias configuration changed")
        qkv = nn.Linear(
            q_proj.in_features,
            q_proj.out_features + k_proj.out_features + v_proj.out_features,
            bias=has_bias,
            device=q_proj.weight.device,
            dtype=q_proj.weight.dtype,
        )
        qkv.weight.copy_(torch.cat((q_proj.weight, k_proj.weight, v_proj.weight), dim=0))
        if has_bias:
            qkv.bias.copy_(torch.cat((q_proj.bias, k_proj.bias, v_proj.bias), dim=0))
        qkv.requires_grad_(False)
        module.qkv_proj = qkv
        # Release the three original parameter registrations. The fused path is
        # inference-only and is installed after the unfused correctness oracle.
        module.q_proj = _ProjectionDTypeSentinel(
            device=qkv.weight.device, dtype=qkv.weight.dtype
        )
        module.k_proj = None
        module.v_proj = None
        module.forward = types.MethodType(fused_siglip_attention_forward, module)
        installed += 1
        storage_bytes += qkv.weight.numel() * qkv.weight.element_size()
        if qkv.bias is not None:
            storage_bytes += qkv.bias.numel() * qkv.bias.element_size()
    return installed, storage_bytes
