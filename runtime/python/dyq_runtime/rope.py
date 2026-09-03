from __future__ import annotations

from typing import Any

import torch


_original_apply_rotary_pos_emb: Any | None = None
_dual_fused_rope = True


def _native() -> Any:
    from . import _C

    if _C is None:
        raise RuntimeError("the DyQ native extension is not installed")
    return _C


def exact_fused_apply_rotary_pos_emb(
    query: torch.Tensor,
    key: torch.Tensor,
    cosine: torch.Tensor,
    sine: torch.Tensor,
    position_ids: torch.Tensor | None = None,
    unsqueeze_dim: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Allocation-minimal, bit-exact BF16 Gemma RoPE for [B,H,L,D]."""

    del position_ids
    if unsqueeze_dim != 1:
        raise ValueError("DyQ's fused Gemma RoPE requires head-major [B,H,L,D]")
    if query.dtype != torch.bfloat16 or key.dtype != torch.bfloat16:
        raise TypeError("DyQ's fused Gemma RoPE requires BF16 Q/K")
    query_output = torch.empty(query.shape, dtype=query.dtype, device=query.device)
    key_output = torch.empty(key.shape, dtype=key.dtype, device=key.device)
    native = _native()
    cosine = cosine.contiguous()
    sine = sine.contiguous()
    # Combining Q/K is launch-bound and strongly beneficial for the 10-token
    # flow expert.  Prefix RoPE is bandwidth-bound; the more general dual
    # kernel is slower there, so retain the specialized single-tensor kernels.
    if _dual_fused_rope and query.shape[2] <= 64:
        native.dual_rope_bf16_exact_out(
            query, key, cosine, sine, query_output, key_output
        )
    else:
        native.rope_bf16_exact_out(query, cosine, sine, query_output)
        native.rope_bf16_exact_out(key, cosine, sine, key_output)
    return query_output, key_output


def set_dual_fused_gemma_rope(enabled: bool) -> None:
    """Fuse exact Q/K RoPE for short flow sequences; keep prefix specialized."""

    global _dual_fused_rope
    _dual_fused_rope = bool(enabled)


def set_fused_gemma_rope(enabled: bool) -> None:
    """Select the exact fused flow-expert RoPE without patching model files."""

    global _original_apply_rotary_pos_emb
    from transformers.models.gemma import modeling_gemma

    if _original_apply_rotary_pos_emb is None:
        _original_apply_rotary_pos_emb = modeling_gemma.apply_rotary_pos_emb
    modeling_gemma.apply_rotary_pos_emb = (
        exact_fused_apply_rotary_pos_emb
        if enabled
        else _original_apply_rotary_pos_emb
    )
