from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _flow_gqa_splitkv_partial_kernel(
    query,
    key,
    value,
    mask,
    partial_output,
    partial_max,
    partial_sum,
    query_stride_head: tl.constexpr,
    query_stride_token: tl.constexpr,
    key_stride_token: tl.constexpr,
    value_stride_token: tl.constexpr,
    mask_stride_head: tl.constexpr,
    mask_stride_token: tl.constexpr,
    scaling: tl.constexpr,
    SPLITS: tl.constexpr,
    BLOCK_KEYS: tl.constexpr,
):
    """First half of fixed-shape split-KV Flow GQA attention.

    One CTA owns one query head and one disjoint KV interval.  Unlike the
    older output-column split oracle, the CTA computes QK exactly once and
    produces all 256 output channels.  The partial output is intentionally
    left unnormalized so that a second kernel can combine independent online
    softmax states with the log-sum-exp identity.
    """

    head = tl.program_id(0)
    split = tl.program_id(1)
    query_rows = tl.arange(0, 16)
    feature = tl.arange(0, 256)
    keys_per_split: tl.constexpr = (978 + SPLITS - 1) // SPLITS
    split_start = split * keys_per_split
    split_end = tl.minimum(split_start + keys_per_split, 978)

    query_block = tl.load(
        query
        + head * query_stride_head
        + query_rows[:, None] * query_stride_token
        + feature[None, :],
        mask=query_rows[:, None] < 10,
        other=0.0,
    )
    accumulator = tl.zeros((16, 256), dtype=tl.float32)
    row_max = tl.full((16,), -float("inf"), dtype=tl.float32)
    row_sum = tl.zeros((16,), dtype=tl.float32)

    for key_offset in range(0, keys_per_split, BLOCK_KEYS):
        key_columns = split_start + key_offset + tl.arange(0, BLOCK_KEYS)
        valid_keys = key_columns < split_end
        key_block = tl.load(
            key
            + key_columns[None, :] * key_stride_token
            + feature[:, None],
            mask=valid_keys[None, :],
            other=0.0,
        )
        scores = tl.dot(query_block, key_block)
        # Keep both model-visible BF16 boundaries used by the accepted path:
        # BF16 QK output followed by BF16 scale rounding.
        scores = scores.to(tl.bfloat16).to(tl.float32)
        scores = (scores * scaling).to(tl.bfloat16).to(tl.float32)
        additive_mask = tl.load(
            mask
            + head * mask_stride_head
            + query_rows[:, None] * mask_stride_token
            + key_columns[None, :],
            mask=(query_rows[:, None] < 10) & valid_keys[None, :],
            other=-float("inf"),
        )
        scores += additive_mask

        tile_max = tl.maximum(row_max, tl.max(scores, axis=1))
        correction = tl.exp(row_max - tile_max)
        probabilities = tl.exp(scores - tile_max[:, None])
        probabilities = tl.where(valid_keys[None, :], probabilities, 0.0)
        tile_sum = tl.sum(probabilities, axis=1)
        accumulator *= correction[:, None]
        value_block = tl.load(
            value
            + key_columns[:, None] * value_stride_token
            + feature[None, :],
            mask=valid_keys[:, None],
            other=0.0,
        )
        accumulator += tl.dot(
            probabilities.to(tl.bfloat16), value_block
        )
        row_sum = row_sum * correction + tile_sum
        row_max = tile_max

    partial_base = ((split * 8 + head) * 16 + query_rows)
    tl.store(
        partial_output
        + partial_base[:, None] * 256
        + feature[None, :],
        accumulator,
        mask=query_rows[:, None] < 10,
    )
    tl.store(
        partial_max + partial_base,
        row_max,
        mask=query_rows < 10,
    )
    tl.store(
        partial_sum + partial_base,
        row_sum,
        mask=query_rows < 10,
    )


@triton.jit
def _flow_gqa_splitkv_combine_kernel(
    partial_output,
    partial_max,
    partial_sum,
    output,
    SPLITS: tl.constexpr,
    BLOCK_OUTPUT: tl.constexpr,
):
    """Combine split online-softmax states without rereading Q/K/V."""

    head = tl.program_id(0)
    output_group = tl.program_id(1)
    query_rows = tl.arange(0, 16)
    output_columns = (
        output_group * BLOCK_OUTPUT + tl.arange(0, BLOCK_OUTPUT)
    )

    global_max = tl.full((16,), -float("inf"), dtype=tl.float32)
    for split in range(0, SPLITS):
        state_base = (split * 8 + head) * 16 + query_rows
        split_max = tl.load(
            partial_max + state_base,
            mask=query_rows < 10,
            other=-float("inf"),
        )
        global_max = tl.maximum(global_max, split_max)

    combined_sum = tl.zeros((16,), dtype=tl.float32)
    combined_output = tl.zeros((16, BLOCK_OUTPUT), dtype=tl.float32)
    for split in range(0, SPLITS):
        state_base = (split * 8 + head) * 16 + query_rows
        split_max = tl.load(
            partial_max + state_base,
            mask=query_rows < 10,
            other=-float("inf"),
        )
        split_sum = tl.load(
            partial_sum + state_base,
            mask=query_rows < 10,
            other=0.0,
        )
        correction = tl.exp(split_max - global_max)
        combined_sum += split_sum * correction
        split_output = tl.load(
            partial_output
            + state_base[:, None] * 256
            + output_columns[None, :],
            mask=(
                (query_rows[:, None] < 10)
                & (output_columns[None, :] < 256)
            ),
            other=0.0,
        )
        combined_output += split_output * correction[:, None]

    combined_output /= combined_sum[:, None]
    tl.store(
        output
        + query_rows[:, None] * (8 * 256)
        + head * 256
        + output_columns[None, :],
        combined_output.to(tl.bfloat16),
        mask=(
            (query_rows[:, None] < 10)
            & (output_columns[None, :] < 256)
        ),
    )


def triton_flow_gqa_splitkv_out(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor,
    partial_output: torch.Tensor,
    partial_max: torch.Tensor,
    partial_sum: torch.Tensor,
    output: torch.Tensor,
    scaling: float,
    *,
    splits: int,
    block_keys: int = 32,
) -> None:
    """Run the allocation-free fixed-shape split-KV performance candidate."""

    if splits not in (4, 8, 16):
        raise ValueError("split-KV Flow attention supports 4, 8, or 16 splits")
    if block_keys not in (16, 32, 64):
        raise ValueError("split-KV Flow attention block_keys must be 16/32/64")
    if tuple(query.shape) != (1, 8, 10, 256):
        raise ValueError("split-KV query must be [1,8,10,256]")
    if key.ndim != 4 or tuple(key.shape[-2:]) != (978, 256):
        raise ValueError("split-KV key must end in [978,256]")
    if value.shape != key.shape:
        raise ValueError("split-KV key/value shapes must match")
    if key.shape[1] not in (1, 8):
        raise ValueError("split-KV requires one KV head or an expanded view")
    if key.shape[1] == 8 and key.stride(1) != 0:
        raise ValueError("split-KV does not accept eight physical KV copies")
    if attention_mask.ndim != 4 or tuple(attention_mask.shape[-2:]) != (
        10,
        978,
    ):
        raise ValueError("split-KV mask must end in [10,978]")
    if attention_mask.shape[1] not in (1, 8):
        raise ValueError("split-KV mask head count must be one or eight")
    if partial_output.shape != (splits, 8, 16, 256):
        raise ValueError("split-KV partial output shape changed")
    if partial_max.shape != (splits, 8, 16):
        raise ValueError("split-KV partial max shape changed")
    if partial_sum.shape != partial_max.shape:
        raise ValueError("split-KV partial sum shape changed")
    if tuple(output.shape) != (1, 10, 8, 256):
        raise ValueError("split-KV output must be [1,10,8,256]")

    physical_key = key[:, :1]
    physical_value = value[:, :1]
    _flow_gqa_splitkv_partial_kernel[(8, splits)](
        query,
        physical_key,
        physical_value,
        attention_mask,
        partial_output,
        partial_max,
        partial_sum,
        query.stride(1),
        query.stride(2),
        physical_key.stride(2),
        physical_value.stride(2),
        0 if attention_mask.shape[1] == 1 else attention_mask.stride(1),
        attention_mask.stride(2),
        float(scaling),
        SPLITS=splits,
        BLOCK_KEYS=block_keys,
        num_warps=8,
        num_stages=3,
    )
    _flow_gqa_splitkv_combine_kernel[(8, 4)](
        partial_output,
        partial_max,
        partial_sum,
        output,
        SPLITS=splits,
        BLOCK_OUTPUT=64,
        num_warps=4,
        num_stages=2,
    )


@triton.jit
def _flow_gqa_attention_kernel(
    query,
    key,
    value,
    mask,
    output,
    query_stride_head: tl.constexpr,
    query_stride_token: tl.constexpr,
    key_stride_head: tl.constexpr,
    key_stride_token: tl.constexpr,
    value_stride_head: tl.constexpr,
    value_stride_token: tl.constexpr,
    mask_stride_head: tl.constexpr,
    mask_stride_token: tl.constexpr,
    output_stride_token: tl.constexpr,
    output_stride_head: tl.constexpr,
    scaling: tl.constexpr,
    KEY_TOKENS: tl.constexpr,
    BLOCK_KEYS: tl.constexpr,
    BLOCK_OUTPUT: tl.constexpr,
):
    """Fixed pi0.5 Flow GQA performance oracle.

    Each CTA owns one query head and 64 output channels.  It keeps all ten
    query rows live and performs online softmax, so QK scores and probabilities
    never reach global memory.  Four output-channel CTAs intentionally
    recompute QK to expose 32 CTAs instead of the under-filled 8-CTA design.
    """

    head = tl.program_id(0)
    output_group = tl.program_id(1)
    query_rows = tl.arange(0, 16)
    feature = tl.arange(0, 256)
    output_columns = (
        output_group * BLOCK_OUTPUT + tl.arange(0, BLOCK_OUTPUT)
    )
    query_block = tl.load(
        query
        + head * query_stride_head
        + query_rows[:, None] * query_stride_token
        + feature[None, :],
        mask=query_rows[:, None] < 10,
        other=0.0,
    )
    accumulator = tl.zeros((16, BLOCK_OUTPUT), dtype=tl.float32)
    row_max = tl.full((16,), -float("inf"), dtype=tl.float32)
    row_sum = tl.zeros((16,), dtype=tl.float32)

    for key_start in range(0, KEY_TOKENS, BLOCK_KEYS):
        key_columns = key_start + tl.arange(0, BLOCK_KEYS)
        key_block = tl.load(
            key
            + head * key_stride_head
            + key_columns[None, :] * key_stride_token
            + feature[:, None],
            mask=key_columns[None, :] < KEY_TOKENS,
            other=0.0,
        )
        scores = tl.dot(query_block, key_block)
        # Reproduce the two model-visible BF16 boundaries around scaling.
        scores = scores.to(tl.bfloat16).to(tl.float32)
        scores = (scores * scaling).to(tl.bfloat16).to(tl.float32)
        additive_mask = tl.load(
            mask
            + head * mask_stride_head
            + query_rows[:, None] * mask_stride_token
            + key_columns[None, :],
            mask=(
                (query_rows[:, None] < 10)
                & (key_columns[None, :] < KEY_TOKENS)
            ),
            other=-float("inf"),
        )
        scores += additive_mask

        tile_max = tl.maximum(row_max, tl.max(scores, axis=1))
        correction = tl.exp(row_max - tile_max)
        probabilities = tl.exp(scores - tile_max[:, None])
        tile_sum = tl.sum(probabilities, axis=1)
        accumulator *= correction[:, None]
        value_block = tl.load(
            value
            + head * value_stride_head
            + key_columns[:, None] * value_stride_token
            + output_columns[None, :],
            mask=key_columns[:, None] < KEY_TOKENS,
            other=0.0,
        )
        accumulator += tl.dot(
            probabilities.to(tl.bfloat16), value_block
        )
        row_sum = row_sum * correction + tile_sum
        row_max = tile_max

    accumulator /= row_sum[:, None]
    tl.store(
        output
        + query_rows[:, None] * output_stride_token
        + head * output_stride_head
        + output_columns[None, :],
        accumulator.to(tl.bfloat16),
        mask=query_rows[:, None] < 10,
    )


def triton_flow_gqa_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor,
    scaling: float,
) -> torch.Tensor:
    """Run the fixed-shape fused Flow attention performance oracle."""

    if tuple(query.shape) != (1, 8, 10, 256):
        raise ValueError("Triton Flow attention requires query [1,8,10,256]")
    if key.ndim != 4 or tuple(key.shape[:2]) != (1, 8):
        raise ValueError("Triton Flow attention requires expanded GQA key")
    if value.shape != key.shape or key.shape[-1] != 256:
        raise ValueError("Triton Flow attention requires matching K/V D256")
    if key.shape[2] not in (554, 978):
        raise ValueError("Triton Flow attention supports K=554/978")
    if attention_mask.shape[-2:] != (10, key.shape[2]):
        raise ValueError("Triton Flow attention mask shape mismatch")
    output = torch.empty(
        (1, 10, 8, 256), device=query.device, dtype=torch.bfloat16
    )
    _flow_gqa_attention_kernel[(8, 4)](
        query,
        key,
        value,
        attention_mask,
        output,
        query.stride(1),
        query.stride(2),
        key.stride(1),
        key.stride(2),
        value.stride(1),
        value.stride(2),
        0 if attention_mask.shape[1] == 1 else attention_mask.stride(1),
        attention_mask.stride(2),
        output.stride(1),
        output.stride(2),
        float(scaling),
        KEY_TOKENS=key.shape[2],
        BLOCK_KEYS=32,
        BLOCK_OUTPUT=64,
        num_warps=8,
        num_stages=3,
    )
    return output
