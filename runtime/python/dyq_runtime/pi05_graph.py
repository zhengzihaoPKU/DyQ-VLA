from __future__ import annotations

import dataclasses
import importlib
import math
from collections.abc import Mapping
from typing import Any

import torch


class _TableFlowRotaryEmbedding(torch.nn.Module):
    """Look up exact Flow RoPE tensors for request-dependent positions.

    The Flow suffix has a fixed shape, but its absolute position is the number
    of valid prefix tokens and therefore changes with the prompt.  Caching the
    capture request's ten rows is only valid for one prompt.  This table keeps
    the expensive FP32 frequency/trigonometric work out of the replay while
    preserving the live ``position_ids`` produced by the prefix graph.
    """

    def __init__(self, cosine_table: torch.Tensor, sine_table: torch.Tensor) -> None:
        super().__init__()
        if cosine_table.ndim != 2 or cosine_table.shape != sine_table.shape:
            raise ValueError("Flow RoPE tables must have equal [positions, dim] shape")
        self.register_buffer("cosine_table", cosine_table.clone(), persistent=False)
        self.register_buffer("sine_table", sine_table.clone(), persistent=False)

    def forward(
        self, value: torch.Tensor, position_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if value.dtype != self.cosine_table.dtype:
            raise TypeError(
                "cached Flow RoPE dtype changed: "
                f"{value.dtype} != {self.cosine_table.dtype}"
            )
        flat_positions = position_ids.reshape(-1)
        output_shape = (*position_ids.shape, self.cosine_table.shape[-1])
        cosine = torch.index_select(self.cosine_table, 0, flat_positions).view(
            output_shape
        )
        sine = torch.index_select(self.sine_table, 0, flat_positions).view(
            output_shape
        )
        return cosine, sine


def _flow_timestep_values(num_steps: int) -> tuple[float, ...]:
    """Reproduce OpenPI's repeated FP32 ``time += dt`` exactly on CPU."""

    time = torch.tensor(1.0, dtype=torch.float32)
    dt = torch.tensor(-1.0 / num_steps, dtype=torch.float32)
    values: list[float] = []
    for _ in range(num_steps):
        values.append(float(time))
        time = time + dt
    return tuple(values)


@torch.no_grad()
def sample_actions_unrolled(
    model: Any,
    device: torch.device | str,
    observation: Any,
    noise: torch.Tensor,
    *,
    num_steps: int = 10,
    dt: torch.Tensor | None = None,
    timesteps: tuple[torch.Tensor, ...] | None = None,
) -> torch.Tensor:
    """Graph-safe pi0.5 inference with a statically unrolled flow solve.

    OpenPI's reference PyTorch implementation uses a CUDA tensor in a Python
    ``while`` condition.  That causes a device-to-host synchronization and is
    illegal during CUDA Graph capture.  The deployed solver has a fixed step
    count, so unrolling it is mathematically identical and removes the host
    dependency without changing any model operation.
    """

    if num_steps <= 0:
        raise ValueError("num_steps must be positive")
    if noise.ndim != 3:
        raise ValueError(f"noise must be [B,H,D], got {tuple(noise.shape)}")

    state, prefix_pad_masks, past_key_values = prepare_prefix(model, observation)

    if dt is None:
        dt = torch.tensor(-1.0 / num_steps, dtype=torch.float32, device=device)
    if timesteps is None:
        timesteps = tuple(
            torch.full(
                (noise.shape[0],),
                value,
                dtype=torch.float32,
                device=device,
            )
            for value in _flow_timestep_values(num_steps)
        )
    if len(timesteps) != num_steps:
        raise ValueError("timestep tensor count must match num_steps")
    x_t = noise
    for timestep in timesteps:
        x_t = flow_step(
            model,
            state,
            prefix_pad_masks,
            past_key_values,
            x_t,
            timestep,
            dt,
        )
    return x_t


def _embed_prefix_parallel_vision(
    model: Any,
    images: list[torch.Tensor],
    image_masks: list[torch.Tensor],
    language_tokens: torch.Tensor,
    language_masks: torch.Tensor,
    streams: tuple[torch.cuda.Stream, ...],
    image_embedding_overrides: tuple[torch.Tensor | None, ...] | None = None,
    batch_active_images: bool = False,
    compact_overridden_images: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the original batch-1 camera forwards concurrently on side streams."""

    if not images or len(images) != len(image_masks) or not streams:
        raise ValueError("parallel vision requires paired images and dedicated streams")
    origin = torch.cuda.current_stream(images[0].device)
    if image_embedding_overrides is None:
        image_embedding_overrides = (None,) * len(images)
    if len(image_embedding_overrides) != len(images):
        raise ValueError("vision override count must match image count")
    selected_streams = tuple(streams[index % len(streams)] for index in range(len(images)))
    for stream in streams:
        stream.wait_stream(origin)
    image_embeddings: list[torch.Tensor | None] = [None] * len(images)
    embedding_streams: list[torch.cuda.Stream | None] = [None] * len(images)
    active_indices: list[int] = []
    for index, (image, override) in enumerate(
        zip(images, image_embedding_overrides, strict=True)
    ):
        if override is None:
            active_indices.append(index)
            continue
        if override.shape[0] != image.shape[0] or override.device != image.device:
            raise ValueError("masked vision placeholder changed batch or device")
        image_embeddings[index] = override

    if batch_active_images and active_indices:
        first = images[active_indices[0]]
        if any(
            images[index].shape[1:] != first.shape[1:]
            or images[index].dtype != first.dtype
            or images[index].device != first.device
            for index in active_indices[1:]
        ):
            raise ValueError("batched vision requires identical active camera tensors")
        batch_sizes = [int(images[index].shape[0]) for index in active_indices]
        stream = streams[0]
        with torch.cuda.stream(stream):
            batched = torch.cat([images[index] for index in active_indices], dim=0)
            embedded = model._apply_checkpoint(  # noqa: SLF001
                model.paligemma_with_expert.embed_image, batched
            )
            split_embeddings = embedded.split(batch_sizes, dim=0)
        for index, embedding in zip(active_indices, split_embeddings, strict=True):
            image_embeddings[index] = embedding
            embedding_streams[index] = stream
    else:
        for index in active_indices:
            stream = selected_streams[index]
            with torch.cuda.stream(stream):
                embedding = model._apply_checkpoint(  # noqa: SLF001
                    model.paligemma_with_expert.embed_image, images[index]
                )
            image_embeddings[index] = embedding
            embedding_streams[index] = stream
    language_embedding = model._apply_checkpoint(  # noqa: SLF001
        model.paligemma_with_expert.embed_language_tokens, language_tokens
    )
    language_embedding = language_embedding * math.sqrt(language_embedding.shape[-1])
    for embedding, stream in zip(image_embeddings, embedding_streams, strict=True):
        if embedding is None:
            raise RuntimeError("vision embedding was not populated")
        if stream is None:
            continue
        origin.wait_stream(stream)
        embedding.record_stream(origin)

    embeddings: list[torch.Tensor] = []
    pad_masks: list[torch.Tensor] = []
    for image_embedding, image_mask, override in zip(
        image_embeddings, image_masks, image_embedding_overrides, strict=True
    ):
        if compact_overridden_images and override is not None:
            continue
        if image_embedding is None:
            raise RuntimeError("vision embedding was not populated")
        batch_size, token_count = image_embedding.shape[:2]
        embeddings.append(image_embedding)
        pad_masks.append(image_mask[:, None].expand(batch_size, token_count))
    embeddings.append(language_embedding)
    pad_masks.append(language_masks)
    combined_embeddings = torch.cat(embeddings, dim=1)
    combined_pad_masks = torch.cat(pad_masks, dim=1)
    attention_masks = torch.zeros(
        combined_pad_masks.shape,
        dtype=torch.bool,
        device=combined_pad_masks.device,
    )
    return combined_embeddings, combined_pad_masks, attention_masks


def _compact_masked_image_cache(
    cache: Any,
    prefix_pad_masks: torch.Tensor,
    image_embedding_overrides: tuple[torch.Tensor | None, ...],
) -> tuple[torch.Tensor, Any]:
    """Drop only statically masked image-token spans from a prefix KV cache."""

    token_counts = [
        int(value.shape[1]) for value in image_embedding_overrides if value is not None
    ]
    if not token_counts:
        return prefix_pad_masks, cache
    if len(set(token_counts)) != 1:
        raise ValueError("masked camera placeholders changed token count")
    image_token_count = token_counts[0]
    image_count = len(image_embedding_overrides)
    image_length = image_count * image_token_count
    prefix_length = int(prefix_pad_masks.shape[1])
    if image_length > prefix_length:
        raise ValueError("image token spans exceed the prefix cache")
    kept_ranges: list[torch.Tensor] = []
    device = prefix_pad_masks.device
    for index, override in enumerate(image_embedding_overrides):
        if override is None:
            begin = index * image_token_count
            kept_ranges.append(
                torch.arange(begin, begin + image_token_count, device=device)
            )
    kept_ranges.append(torch.arange(image_length, prefix_length, device=device))
    keep = torch.cat(kept_ranges).to(dtype=torch.long)
    compact_masks = prefix_pad_masks.index_select(1, keep)
    cache.key_cache = [value.index_select(-2, keep) for value in cache.key_cache]
    cache.value_cache = [value.index_select(-2, keep) for value in cache.value_cache]
    if hasattr(cache, "_seen_tokens"):
        cache._seen_tokens = int(keep.numel())  # noqa: SLF001
    return compact_masks, cache


def _restore_masked_image_cache_padding(
    cache: Any,
    compact_pad_masks: torch.Tensor,
    image_embedding_overrides: tuple[torch.Tensor | None, ...],
    full_language_length: int | None = None,
) -> tuple[torch.Tensor, Any]:
    """Restore original prefix length while keeping masked camera KV at zero."""

    token_counts = [
        int(value.shape[1]) for value in image_embedding_overrides if value is not None
    ]
    if not token_counts:
        return compact_pad_masks, cache
    if len(set(token_counts)) != 1:
        raise ValueError("masked camera placeholders changed token count")
    image_token_count = token_counts[0]
    image_count = len(image_embedding_overrides)
    dropped = sum(value is not None for value in image_embedding_overrides)
    compact_length = int(compact_pad_masks.shape[1])
    compact_image_length = (image_count - dropped) * image_token_count
    language_length = compact_length - compact_image_length
    if language_length < 0:
        raise ValueError("compacted prefix is shorter than its active image spans")
    if full_language_length is None:
        full_language_length = language_length
    if full_language_length < language_length:
        raise ValueError("restored language length is shorter than compacted tokens")
    full_length = image_count * image_token_count + int(full_language_length)

    device = compact_pad_masks.device
    kept_ranges: list[torch.Tensor] = []
    for index, override in enumerate(image_embedding_overrides):
        if override is None:
            begin = index * image_token_count
            kept_ranges.append(
                torch.arange(begin, begin + image_token_count, device=device)
            )
    image_length = image_count * image_token_count
    kept_ranges.append(
        torch.arange(image_length, image_length + language_length, device=device)
    )
    keep = torch.cat(kept_ranges).to(dtype=torch.long)
    full_masks = torch.zeros(
        (compact_pad_masks.shape[0], full_length),
        dtype=compact_pad_masks.dtype,
        device=device,
    )
    full_masks.index_copy_(1, keep, compact_pad_masks)

    def restore(value: torch.Tensor) -> torch.Tensor:
        shape = list(value.shape)
        shape[-2] = full_length
        expanded = torch.zeros(shape, dtype=value.dtype, device=value.device)
        expanded.index_copy_(-2, keep, value)
        return expanded

    cache.key_cache = [restore(value) for value in cache.key_cache]
    cache.value_cache = [restore(value) for value in cache.value_cache]
    if hasattr(cache, "_seen_tokens"):
        cache._seen_tokens = full_length  # noqa: SLF001
    return full_masks, cache


@torch.no_grad()
def prepare_prefix(
    model: Any,
    observation: Any,
    *,
    parallel_vision_streams: tuple[torch.cuda.Stream, ...] | None = None,
    image_embedding_overrides: tuple[torch.Tensor | None, ...] | None = None,
    batch_active_vision: bool = False,
    compact_masked_vision: bool = False,
    compact_masked_flow_cache: bool = False,
    restore_masked_flow_padding: bool = False,
    compact_language_tokens: int = 0,
) -> tuple[Any, torch.Tensor, Any]:
    """Build prefix embeddings and the fixed-address KV cache."""

    images, img_masks, lang_tokens, lang_masks, state = model._preprocess_observation(  # noqa: SLF001
        observation, train=False
    )
    full_language_length = int(lang_masks.shape[1])
    if compact_language_tokens:
        if compact_language_tokens <= 0 or compact_language_tokens > full_language_length:
            raise ValueError("language compaction limit is outside the tokenized prompt")
        lang_tokens = lang_tokens[:, :compact_language_tokens]
        lang_masks = lang_masks[:, :compact_language_tokens]
    if parallel_vision_streams is not None:
        prefix_embs, prefix_pad_masks, prefix_att_masks = (
            _embed_prefix_parallel_vision(
                model,
                images,
                img_masks,
                lang_tokens,
                lang_masks,
                parallel_vision_streams,
                image_embedding_overrides,
                batch_active_vision,
                compact_masked_vision,
            )
        )
    else:
        prefix_embs, prefix_pad_masks, prefix_att_masks = model.embed_prefix(
            images, img_masks, lang_tokens, lang_masks
        )
    prefix_att_2d_masks = model._prepare_attention_masks_4d(  # noqa: SLF001
        _make_attention_masks(prefix_pad_masks, prefix_att_masks)
    )
    prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1

    # OpenPI's reference ``sample_actions`` forces the native prefix Gemma to
    # eager attention immediately before this forward.  Reproduce that state
    # transition explicitly so graph correctness does not depend on whether a
    # reference forward happened to run before capture.  The separate
    # ``paligemma.config.text_config`` remains available to select the custom
    # joint VLM/expert attention used by the flow decoder.
    joint_model = model.paligemma_with_expert
    prefix_model = getattr(getattr(joint_model, "paligemma", None), "language_model", None)
    if prefix_model is not None and hasattr(prefix_model, "config"):
        prefix_model.config._attn_implementation = "eager"  # noqa: SLF001

    _, past_key_values = joint_model.forward(
        attention_mask=prefix_att_2d_masks,
        position_ids=prefix_position_ids,
        past_key_values=None,
        inputs_embeds=[prefix_embs, None],
        use_cache=True,
    )
    if restore_masked_flow_padding:
        if not compact_masked_vision:
            raise ValueError("flow padding restoration requires compacted prefix vision")
        if image_embedding_overrides is None:
            raise ValueError("flow padding restoration requires masked image placeholders")
        prefix_pad_masks, past_key_values = _restore_masked_image_cache_padding(
            past_key_values,
            prefix_pad_masks,
            image_embedding_overrides,
            full_language_length,
        )
    elif compact_masked_flow_cache and not compact_masked_vision:
        if image_embedding_overrides is None:
            raise ValueError("flow cache compaction requires masked image placeholders")
        prefix_pad_masks, past_key_values = _compact_masked_image_cache(
            past_key_values, prefix_pad_masks, image_embedding_overrides
        )
    # A compacted-prefix cache is already the desired compact flow cache.
    # Keeping it compact is mathematically equivalent to restoring zero,
    # attention-masked rows and then carrying those rows through every flow
    # layer; valid tokens retain their original RoPE position ids.
    return state, prefix_pad_masks, past_key_values


@torch.no_grad()
def flow_step(
    model: Any,
    state: torch.Tensor,
    prefix_pad_masks: torch.Tensor,
    past_key_values: Any,
    x_t: torch.Tensor,
    timestep: torch.Tensor,
    dt: torch.Tensor,
) -> torch.Tensor:
    velocity = model.denoise_step(
        state, prefix_pad_masks, past_key_values, x_t, timestep
    )
    return x_t + dt * velocity


def _allocate_static_flow_cache(
    model: Any,
    prefix_cache: Any,
    suffix_length: int,
    suffix_alignment_padding: int = 0,
    prefix_keep_indices: torch.Tensor | None = None,
) -> Any:
    """Allocate one prefix+suffix KV buffer per expert layer.

    The reference HF attention concatenates the immutable 968-token prefix to
    the 10-token suffix in every layer and every flow step.  A StaticCache
    stores the same tensors in their final 978-token layout: prefix graph
    writes the prefix once, then each flow step only overwrites the suffix
    slots.  No value or attention arithmetic is changed.
    """

    from transformers.cache_utils import StaticCache

    class _FusedSuffixStaticCache(StaticCache):
        def update(
            self,
            key_states: torch.Tensor,
            value_states: torch.Tensor,
            layer_idx: int,
            cache_kwargs: dict[str, Any] | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            if cache_kwargs is None or cache_kwargs.get("cache_position") is None:
                return super().update(
                    key_states, value_states, layer_idx, cache_kwargs
                )
            from . import _C

            if _C is None:
                raise RuntimeError("fused static cache requires native CUDA")
            key_cache = self.key_cache[layer_idx]
            value_cache = self.value_cache[layer_idx]
            _C.dual_suffix_cache_update_bf16_out(
                key_cache, value_cache, key_states, value_states,
                int(self._dyq_prefix_length),
            )
            return key_cache, value_cache

    if not prefix_cache.key_cache or suffix_length <= 0:
        raise ValueError("static flow cache requires a nonempty prefix and suffix")
    first = prefix_cache.key_cache[0]
    full_source_prefix_length = int(first.shape[-2])
    if prefix_keep_indices is not None:
        if prefix_keep_indices.ndim != 1 or prefix_keep_indices.dtype != torch.long:
            raise ValueError("flow prefix keep indices must be a 1D int64 tensor")
        if prefix_keep_indices.device != first.device:
            raise ValueError("flow prefix keep indices must share the cache device")
        if int(prefix_keep_indices.numel()) <= 0:
            raise ValueError("flow prefix keep indices must be nonempty")
        if int(prefix_keep_indices.min()) < 0 or int(prefix_keep_indices.max()) >= full_source_prefix_length:
            raise ValueError("flow prefix keep indices exceed the source cache")
        source_prefix_length = int(prefix_keep_indices.numel())
    else:
        source_prefix_length = full_source_prefix_length
    if suffix_alignment_padding < 0:
        raise ValueError("flow suffix alignment padding must be nonnegative")
    prefix_length = source_prefix_length + int(suffix_alignment_padding)
    expert = model.paligemma_with_expert.gemma_expert.model
    cache = _FusedSuffixStaticCache(
        config=expert.config,
        max_batch_size=int(first.shape[0]),
        max_cache_len=prefix_length + suffix_length,
        device=first.device,
        dtype=first.dtype,
    )
    cache._dyq_prefix_length = prefix_length  # noqa: SLF001
    cache._dyq_source_prefix_length = source_prefix_length  # noqa: SLF001
    cache._dyq_full_source_prefix_length = full_source_prefix_length  # noqa: SLF001
    cache._dyq_prefix_keep_indices = prefix_keep_indices  # noqa: SLF001
    cache._dyq_suffix_alignment_padding = int(  # noqa: SLF001
        suffix_alignment_padding
    )
    cache._dyq_suffix_length = suffix_length  # noqa: SLF001
    return cache


def _copy_prefix_to_static_cache(destination: Any, source: Any) -> None:
    prefix_length = int(  # noqa: SLF001
        getattr(
            destination,
            "_dyq_source_prefix_length",
            destination._dyq_prefix_length,  # noqa: SLF001
        )
    )
    if len(destination.key_cache) != len(source.key_cache):
        raise ValueError("static/prefix cache layer count changed")
    keep = getattr(destination, "_dyq_prefix_keep_indices", None)
    for index, (target, value) in enumerate(
        zip(destination.key_cache, source.key_cache, strict=True)
    ):
        copied = value if keep is None else value.index_select(-2, keep)
        _copy_tensor(target[..., :prefix_length, :], copied, f"static key_cache[{index}]")
    for index, (target, value) in enumerate(
        zip(destination.value_cache, source.value_cache, strict=True)
    ):
        copied = value if keep is None else value.index_select(-2, keep)
        _copy_tensor(target[..., :prefix_length, :], copied, f"static value_cache[{index}]")


def _consolidate_a16_workspaces(model: Any) -> dict[str, torch.Tensor]:
    """Pack Marlin lock buffers so each graph can reset them in one memset."""

    from .torch_adapter import PackedW4Linear

    by_stage: dict[str, list[PackedW4Linear]] = {"prefix": [], "flow": []}
    seen: set[int] = set()
    for module in model.modules():
        if not isinstance(module, PackedW4Linear) or id(module) in seen:
            continue
        seen.add(id(module))
        by_stage[module.stage].append(module)
    arenas: dict[str, torch.Tensor] = {}
    for stage, modules in by_stage.items():
        total = sum(int(module.a16_workspace.numel()) for module in modules)
        if not modules or total == 0:
            continue
        device = modules[0].a16_workspace.device
        arena = torch.zeros(total, dtype=torch.int32, device=device)
        offset = 0
        for module in modules:
            size = int(module.a16_workspace.numel())
            module.a16_workspace = arena[offset : offset + size]
            offset += size
        arenas[stage] = arena
    return arenas


@torch.no_grad()
def _flow_step_expert_cache(
    model: Any,
    state: torch.Tensor,
    prefix_pad_masks: torch.Tensor,
    cache: Any,
    cache_position: torch.Tensor | None,
    x_t: torch.Tensor,
    timestep: torch.Tensor,
    dt: torch.Tensor,
    attention_implementation: str,
) -> torch.Tensor:
    """Flow step with an explicitly selected HF attention/cache backend."""

    suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = model.embed_suffix(
        state, x_t, timestep
    )
    suffix_len = suffix_pad_masks.shape[1]
    batch_size = prefix_pad_masks.shape[0]
    prefix_len = prefix_pad_masks.shape[1]
    if cache_position is not None and suffix_len != int(cache._dyq_suffix_length):  # noqa: SLF001
        raise ValueError("flow suffix length changed after static-cache allocation")
    prefix_pad_2d_masks = prefix_pad_masks[:, None, :].expand(
        batch_size, suffix_len, prefix_len
    )
    suffix_att_2d_masks = _make_attention_masks(suffix_pad_masks, suffix_att_masks)
    full_att_2d_masks = torch.cat(
        [prefix_pad_2d_masks, suffix_att_2d_masks], dim=2
    )
    prefix_offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]
    position_ids = prefix_offsets + torch.cumsum(suffix_pad_masks, dim=1) - 1
    full_att_2d_masks_4d = model._prepare_attention_masks_4d(  # noqa: SLF001
        full_att_2d_masks
    )
    # PyTorch SDPA requires an additive bias with the same dtype as Q/K/V.
    # Eager intentionally keeps the FP32 mask used by the reference path.
    if attention_implementation == "sdpa":
        full_att_2d_masks_4d = full_att_2d_masks_4d.to(torch.bfloat16)
    expert = model.paligemma_with_expert.gemma_expert.model
    expert.config._attn_implementation = attention_implementation  # noqa: SLF001
    output = expert.forward(
        inputs_embeds=suffix_embs,
        attention_mask=full_att_2d_masks_4d,
        position_ids=position_ids,
        past_key_values=cache,
        use_cache=cache_position is not None,
        cache_position=cache_position,
        adarms_cond=adarms_cond,
    ).last_hidden_state
    suffix_out = output[:, -model.config.action_horizon :].to(dtype=torch.float32)
    velocity = model.action_out_proj(suffix_out)
    return x_t + dt * velocity


def flow_step_static_cache(
    model: Any,
    state: torch.Tensor,
    prefix_pad_masks: torch.Tensor,
    static_cache: Any,
    cache_position: torch.Tensor,
    x_t: torch.Tensor,
    timestep: torch.Tensor,
    dt: torch.Tensor,
    attention_implementation: str = "eager",
) -> torch.Tensor:
    """Flow step using in-place suffix KV updates instead of KV cat."""

    return _flow_step_expert_cache(
        model, state, prefix_pad_masks, static_cache, cache_position,
        x_t, timestep, dt, attention_implementation,
    )


def flow_step_attention(
    model: Any,
    state: torch.Tensor,
    prefix_pad_masks: torch.Tensor,
    past_key_values: Any,
    x_t: torch.Tensor,
    timestep: torch.Tensor,
    dt: torch.Tensor,
    attention_implementation: str,
) -> torch.Tensor:
    """Reference dynamic-cache flow with an explicit attention backend."""

    return _flow_step_expert_cache(
        model, state, prefix_pad_masks, past_key_values, None,
        x_t, timestep, dt, attention_implementation,
    )


def _prepare_flow_structure(
    model: Any, prefix_pad_masks: torch.Tensor, suffix_length: int, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build the step-invariant pi0.5 flow attention mask and positions."""

    batch_size = prefix_pad_masks.shape[0]
    prefix_length = prefix_pad_masks.shape[1]
    suffix_pad_masks = torch.ones(
        batch_size, suffix_length, dtype=torch.bool, device=prefix_pad_masks.device
    )
    suffix_att_masks = torch.zeros(
        batch_size, suffix_length, dtype=dtype, device=prefix_pad_masks.device
    )
    suffix_att_masks[:, :1] = 1
    prefix_pad_2d_masks = prefix_pad_masks[:, None, :].expand(
        batch_size, suffix_length, prefix_length
    )
    suffix_att_2d_masks = _make_attention_masks(suffix_pad_masks, suffix_att_masks)
    full_att_2d_masks = torch.cat(
        [prefix_pad_2d_masks, suffix_att_2d_masks], dim=2
    )
    prefix_offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]
    position_ids = prefix_offsets + torch.cumsum(suffix_pad_masks, dim=1) - 1
    attention_mask = model._prepare_attention_masks_4d(full_att_2d_masks)  # noqa: SLF001
    return attention_mask, position_ids


def _precompute_adarms_conditions(
    model: Any,
    state: torch.Tensor,
    noise: torch.Tensor,
    timesteps: tuple[torch.Tensor, ...],
) -> tuple[torch.Tensor, ...]:
    """Evaluate pi0.5's request-independent time MLP exactly once per step."""

    conditions: list[torch.Tensor] = []
    for timestep in timesteps:
        _, _, _, condition = model.embed_suffix(state, noise, timestep)
        if condition is None:
            raise RuntimeError("pi0.5 full-flow graph requires AdaRMS conditions")
        conditions.append(condition.clone())
    return tuple(conditions)


@torch.no_grad()
def flow_step_precomputed(
    model: Any,
    past_key_values: Any,
    x_t: torch.Tensor,
    adarms_cond: torch.Tensor,
    attention_mask: torch.Tensor,
    position_ids: torch.Tensor,
    dt: torch.Tensor,
    cache_position: torch.Tensor | None = None,
    fused_euler: bool = False,
    euler_output: torch.Tensor | None = None,
    fused_action_projection_euler: bool = False,
) -> torch.Tensor:
    """Exact pi0.5 flow step after hoisting step-invariant preparation."""

    # pi0.5 embed_suffix returns action_in_proj(x_t) unchanged as suffix_embs;
    # its only other model-dependent result is the precomputed time condition.
    suffix_embs = model.action_in_proj(x_t)
    expert = model.paligemma_with_expert.gemma_expert.model
    expert.config._attn_implementation = "eager"  # noqa: SLF001
    suffix_out = expert.forward(
        inputs_embeds=suffix_embs,
        attention_mask=attention_mask,
        position_ids=position_ids,
        past_key_values=past_key_values,
        use_cache=cache_position is not None,
        cache_position=cache_position,
        adarms_cond=adarms_cond,
    ).last_hidden_state
    suffix_out_bf16 = suffix_out[:, -model.config.action_horizon :]
    if fused_action_projection_euler:
        from . import _C

        if _C is None:
            raise RuntimeError("fused action projection/Euler requires native CUDA")
        if not fused_euler:
            raise ValueError("fused action projection/Euler requires fused Euler mode")
        if euler_output is None:
            euler_output = torch.empty_like(x_t)
        if model.action_out_proj.bias is None:
            raise RuntimeError("fixed action projection/Euler requires a bias")
        _C.action_projection_euler_bf16_fp32_out(
            suffix_out_bf16.reshape(-1, suffix_out_bf16.shape[-1]).contiguous(),
            model.action_out_proj.weight,
            model.action_out_proj.bias,
            x_t,
            dt,
            euler_output,
        )
        return euler_output
    suffix_out = suffix_out_bf16.to(dtype=torch.float32)
    velocity = model.action_out_proj(suffix_out)
    if fused_euler:
        from . import _C

        if _C is None:
            raise RuntimeError("fused Euler update requires native CUDA")
        if euler_output is None:
            euler_output = torch.empty_like(x_t)
        _C.euler_update_fp32_out(x_t, velocity, dt, euler_output)
        return euler_output
    return x_t + dt * velocity


def _make_attention_masks(pad_masks: torch.Tensor, att_masks: torch.Tensor) -> torch.Tensor:
    """Local copy of OpenPI's pure tensor mask construction."""

    cumsum = torch.cumsum(att_masks, dim=1)
    dependency = cumsum[:, None, :] <= cumsum[:, :, None]
    valid = pad_masks[:, None, :] * pad_masks[:, :, None]
    return dependency & valid


def _clone_tensor_mapping(values: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {name: value.clone() for name, value in values.items()}


def _static_observation(observation: Any) -> Any:
    replacements: dict[str, Any] = {
        "images": _clone_tensor_mapping(observation.images),
        "image_masks": _clone_tensor_mapping(observation.image_masks),
        "state": observation.state.clone(),
    }
    for name in (
        "tokenized_prompt",
        "tokenized_prompt_mask",
        "token_ar_mask",
        "token_loss_mask",
    ):
        value = getattr(observation, name, None)
        replacements[name] = None if value is None else value.clone()
    return dataclasses.replace(observation, **replacements)


def _copy_tensor(destination: torch.Tensor, source: torch.Tensor, name: str) -> None:
    if destination.shape != source.shape:
        raise ValueError(f"{name} shape changed: {tuple(source.shape)} != {tuple(destination.shape)}")
    if destination.dtype != source.dtype:
        raise ValueError(f"{name} dtype changed: {source.dtype} != {destination.dtype}")
    if destination.device != source.device:
        raise ValueError(f"{name} device changed: {source.device} != {destination.device}")
    # Captured graphs may deliberately borrow a long-lived request buffer.
    # In that case the producer has already updated the exact address read by
    # the graph, so issuing a device-to-device copy from the tensor to itself
    # is both redundant and measurable at batch=1.
    if destination.data_ptr() == source.data_ptr():
        return
    destination.copy_(source)


def _copy_observation(destination: Any, source: Any) -> None:
    if tuple(destination.images) != tuple(source.images):
        raise ValueError("observation image keys changed")
    if tuple(destination.image_masks) != tuple(source.image_masks):
        raise ValueError("observation image-mask keys changed")
    for name in destination.images:
        _copy_tensor(destination.images[name], source.images[name], f"images[{name}]")
    for name in destination.image_masks:
        _copy_tensor(
            destination.image_masks[name], source.image_masks[name], f"image_masks[{name}]"
        )
    _copy_tensor(destination.state, source.state, "state")
    for name in (
        "tokenized_prompt",
        "tokenized_prompt_mask",
        "token_ar_mask",
        "token_loss_mask",
    ):
        target = getattr(destination, name, None)
        value = getattr(source, name, None)
        if target is None or value is None:
            if target is not value:
                raise ValueError(f"{name} optional structure changed")
            continue
        _copy_tensor(target, value, name)


def _clone_cache(cache: Any) -> Any:
    if not hasattr(cache, "key_cache") or not hasattr(cache, "value_cache"):
        raise TypeError(f"unsupported prefix cache type: {type(cache)!r}")
    cloned = type(cache)()
    cloned.key_cache = [value.clone() for value in cache.key_cache]
    cloned.value_cache = [value.clone() for value in cache.value_cache]
    if hasattr(cache, "_seen_tokens"):
        cloned._seen_tokens = cache._seen_tokens  # noqa: SLF001
    return cloned


def _copy_cache(destination: Any, source: Any) -> None:
    if len(destination.key_cache) != len(source.key_cache):
        raise ValueError("prefix cache layer count changed")
    for index, (target, value) in enumerate(
        zip(destination.key_cache, source.key_cache, strict=True)
    ):
        _copy_tensor(target, value, f"key_cache[{index}]")
    for index, (target, value) in enumerate(
        zip(destination.value_cache, source.value_cache, strict=True)
    ):
        _copy_tensor(target, value, f"value_cache[{index}]")


class CapturedPi05Inference:
    """One fixed-shape, allocation-free CUDA Graph for complete pi0.5 inference."""

    def __init__(
        self,
        model: Any,
        observation: Any,
        noise: torch.Tensor,
        *,
        num_steps: int = 10,
        warmup: int = 3,
    ) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError("CapturedPi05Inference requires CUDA")
        if warmup < 1:
            raise ValueError("capture warmup must be positive")
        self.model = model
        self.num_steps = num_steps
        self.observation = _static_observation(observation)
        self.noise = noise.clone()
        self.dt = torch.tensor(
            -1.0 / num_steps, dtype=torch.float32, device=self.noise.device
        )
        self.timesteps = tuple(
            torch.full(
                (self.noise.shape[0],),
                value,
                dtype=torch.float32,
                device=self.noise.device,
            )
            for value in _flow_timestep_values(num_steps)
        )
        self.graph = torch.cuda.CUDAGraph()
        self.pool = torch.cuda.graph_pool_handle()

        capture_stream = torch.cuda.Stream(device=self.noise.device)
        capture_stream.wait_stream(torch.cuda.current_stream(self.noise.device))
        with torch.cuda.stream(capture_stream):
            for _ in range(warmup):
                sample_actions_unrolled(
                    self.model,
                    self.noise.device,
                    self.observation,
                    self.noise,
                    num_steps=self.num_steps,
                    dt=self.dt,
                    timesteps=self.timesteps,
                )
        torch.cuda.current_stream(self.noise.device).wait_stream(capture_stream)
        torch.cuda.synchronize(self.noise.device)

        with torch.cuda.graph(self.graph, pool=self.pool):
            self.output = sample_actions_unrolled(
                self.model,
                self.noise.device,
                self.observation,
                self.noise,
                num_steps=self.num_steps,
                dt=self.dt,
                timesteps=self.timesteps,
            )
        self.output_address = self.output.data_ptr()

    def replay(self, observation: Any | None = None, noise: torch.Tensor | None = None) -> torch.Tensor:
        if observation is not None:
            _copy_observation(self.observation, observation)
        if noise is not None:
            _copy_tensor(self.noise, noise, "noise")
        self.graph.replay()
        if self.output.data_ptr() != self.output_address:
            raise RuntimeError("captured output address changed")
        return self.output


class CapturedPi05SplitInference:
    """Prefix graph plus one recurrent flow-step graph replayed ten times.

    This preserves static addresses and removes per-layer launches while
    avoiding ten separately retained copies of the flow intermediates.
    """

    def __init__(
        self,
        model: Any,
        observation: Any,
        noise: torch.Tensor,
        *,
        num_steps: int = 10,
        warmup: int = 3,
        use_native_recurrent: bool | None = False,
    ) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError("CapturedPi05SplitInference requires CUDA")
        if warmup < 1:
            raise ValueError("capture warmup must be positive")
        self.model = model
        self.num_steps = num_steps
        self.observation = _static_observation(observation)
        self.noise = noise.clone()
        self.x_t = noise.clone()
        self.dt = torch.tensor(
            -1.0 / num_steps, dtype=torch.float32, device=self.noise.device
        )
        self.timesteps = tuple(
            torch.full(
                (self.noise.shape[0],),
                value,
                dtype=torch.float32,
                device=self.noise.device,
            )
            for value in _flow_timestep_values(num_steps)
        )
        self.timestep = self.timesteps[0].clone()
        self.pool = torch.cuda.graph_pool_handle()
        self.prefix_graph = torch.cuda.CUDAGraph()
        try:
            native = importlib.import_module("dyq_runtime._C")
        except ImportError:
            native = None
        native_available = native is not None and hasattr(
            native, "RecurrentCUDAGraph"
        )
        if use_native_recurrent and not native_available:
            raise RuntimeError("native recurrent CUDA Graph dispatcher is unavailable")
        self.native_recurrent = (
            native_available
            if use_native_recurrent is None
            else use_native_recurrent
        )
        self.flow_graph = (
            native.RecurrentCUDAGraph()
            if self.native_recurrent
            else torch.cuda.CUDAGraph()
        )

        capture_stream = torch.cuda.Stream(device=self.noise.device)
        capture_stream.wait_stream(torch.cuda.current_stream(self.noise.device))
        with torch.cuda.stream(capture_stream):
            for _ in range(warmup):
                state, masks, cache = prepare_prefix(self.model, self.observation)
                flow_step(
                    self.model,
                    state,
                    masks,
                    cache,
                    self.x_t,
                    self.timestep,
                    self.dt,
                )
        torch.cuda.current_stream(self.noise.device).wait_stream(capture_stream)
        torch.cuda.synchronize(self.noise.device)

        with torch.cuda.graph(self.prefix_graph, pool=self.pool):
            self.state, self.prefix_pad_masks, self.past_key_values = prepare_prefix(
                self.model, self.observation
            )
        self.prefix_graph.replay()
        torch.cuda.synchronize(self.noise.device)

        if self.native_recurrent:
            with torch.cuda.stream(capture_stream):
                self.flow_graph.capture_begin_shared(*self.pool)
                next_x = flow_step(
                    self.model,
                    self.state,
                    self.prefix_pad_masks,
                    self.past_key_values,
                    self.x_t,
                    self.timestep,
                    self.dt,
                )
                self.x_t.copy_(next_x)
                if not self.use_full_flow_graph:
                    self.timestep.add_(self.dt)
                self.flow_graph.capture_end()
            torch.cuda.current_stream(self.noise.device).wait_stream(capture_stream)
            torch.cuda.synchronize(self.noise.device)
        else:
            with torch.cuda.graph(self.flow_graph, pool=self.pool):
                next_x = flow_step(
                    self.model,
                    self.state,
                    self.prefix_pad_masks,
                    self.past_key_values,
                    self.x_t,
                    self.timestep,
                    self.dt,
                )
                self.x_t.copy_(next_x)
                self.timestep.add_(self.dt)
        self.x_t.copy_(self.noise)
        self.timestep.copy_(self.timesteps[0])
        self.output_address = self.x_t.data_ptr()

    def replay_prefix(self, observation: Any | None = None) -> None:
        if observation is not None:
            _copy_observation(self.observation, observation)
        self.prefix_graph.replay()

    def replay_flow(self, noise: torch.Tensor | None = None) -> torch.Tensor:
        if noise is not None:
            _copy_tensor(self.noise, noise, "noise")
        self.x_t.copy_(self.noise)
        self.timestep.copy_(self.timesteps[0])
        if self.native_recurrent:
            self.flow_graph.replay_n(self.num_steps)
        else:
            for _ in range(self.num_steps):
                self.flow_graph.replay()
        if self.x_t.data_ptr() != self.output_address:
            raise RuntimeError("captured split output address changed")
        return self.x_t

    def replay(self, observation: Any | None = None, noise: torch.Tensor | None = None) -> torch.Tensor:
        self.replay_prefix(observation)
        return self.replay_flow(noise)


class CapturedPi05DynamicInference:
    """Eight-graph A2/A4/A8/A16 runtime over one model and one W4 bitstream.

    Prefix variants copy their state/masks/KV into one canonical fixed-address
    handoff.  Every flow variant consumes that handoff and updates the same
    recurrent x/timestep buffers.  Therefore any prefix/flow precision pair is
    selected without recapture, allocation, weight repacking or model switch.
    """

    def __init__(
        self,
        model: Any,
        observation: Any,
        noise: torch.Tensor,
        *,
        num_steps: int = 10,
        warmup: int = 1,
        activation_bits: tuple[int, ...] = (2, 4, 8, 16),
        precision_plans: tuple[Any, ...] | None = None,
        use_static_flow_cache: bool = True,
        flow_attention_implementation: str = "eager",
        use_full_flow_graph: bool = True,
        precompute_adarms_modulation: bool = True,
        use_fused_flow_rope: bool = True,
        use_broadcast_gqa_attention: bool = False,
        use_fused_attention_scale_mask: bool = True,
        use_fused_attention_softmax_cast: bool = True,
        use_fused_attention_scale_mask_softmax: bool = True,
        use_direct_attention_mask_strides: bool = True,
        use_parallel_attention_softmax: bool = True,
        use_fused_attention_cache_repeat: bool = False,
        use_direct_attention_output_layout: bool = True,
        use_direct_qk_attention_output: bool = False,
        flow_qk_variant: int = -1,
        flow_q_variant: int = -1,
        flow_o_variant: int = -1,
        use_deferred_flow_o_gated_residual: bool = False,
        use_fused_flow_o_gated_residual_epilogue: bool = False,
        flow_av_variant: int = 0,
        use_compact_flow_av_active_tiles: bool = False,
        use_fused_flow_tiled626_softmax_value_pack: bool = False,
        use_fused_flow_softmax_av: bool = False,
        use_flow_softmax_vec2: bool = True,
        use_compact_flow_emulated978_softmax: bool = False,
        use_compact_flow_aligned562_softmax: bool = False,
        use_compact_flow_tiled626_softmax: bool = False,
        use_prefix_softmax_vec2: bool = True,
        use_flow_cooperative_mlp: bool = False,
        use_a4_flow_splitk_fused_down: bool = False,
        a4_flow_splitk_fused_down_splits: int = 8,
        a4_flow_splitk_fused_down_variant: int = 0,
        use_a8_prefix_gate_up_ilp: bool = False,
        use_a16_padded_small_m: bool = False,
        use_a16_narrow_n8: bool = True,
        use_a16_direct_tail_output: bool = True,
        use_a16_split_k: bool = False,
        use_direct_siglip_attention_output_layout: bool = False,
        use_siglip_flash_kvcache_split1: bool = False,
        use_fused_siglip_qkv_transpose: bool = True,
        use_parallel_siglip_qkv: bool = False,
        use_fused_siglip_qkv: bool = False,
        use_fused_siglip_residual_layernorm: bool = False,
        use_inplace_siglip_gelu: bool = False,
        use_fused_euler_update: bool = True,
        use_fused_action_projection_euler: bool = False,
        use_cached_flow_rotary_embeddings: bool = False,
        use_fused_rope_static_cache_update: bool = True,
        use_fused_flow_qkv: bool = False,
        use_fused_flow_kv: bool = False,
        flow_kv_variant: int = -1,
        use_fused_flow_kv_splitk: bool = False,
        fused_flow_kv_splitk_count: int = 4,
        fused_flow_kv_splitk_variant: int = 0,
        use_parallel_flow_q_kv: bool = False,
        use_parallel_flow_rope_cache: bool = False,
        use_parallel_prefix_qkv: bool = False,
        use_fused_bf16_flow_adarms: bool = False,
        use_fused_flow_down_next_adarms: bool = False,
        fused_flow_down_next_adarms_threads: int = 1024,
        use_parallel_vision_prefix: bool = True,
        parallel_vision_stream_count: int = 3,
        skip_masked_vision: bool = False,
        batch_active_vision: bool = False,
        compact_masked_vision: bool = False,
        compact_masked_flow_cache: bool = False,
        restore_masked_flow_padding: bool = False,
        compact_language_tokens: int = 0,
        preserve_a16_full_prefix: bool = True,
        a16_compact_language_tokens: int = 0,
        borrow_input_buffers: bool = False,
        flow_a2_iterations: tuple[int, ...] | None = None,
        flow_a8_iterations: tuple[int, ...] | None = None,
    ) -> None:
        from .torch_adapter import (
            precompute_adarms_modulations,
            set_flow_cooperative_mlp,
            set_a4_flow_splitk_fused_down,
            set_a8_prefix_gate_up_ilp,
            set_a16_padded_small_m,
            set_a16_narrow_variant,
            set_a16_direct_tail_output,
            set_a16_split_k,
            set_precision_plan,
        )
        from .types import ActBits, PrecisionPlan

        if not torch.cuda.is_available():
            raise RuntimeError("CapturedPi05DynamicInference requires CUDA")
        if warmup < 1:
            raise ValueError("capture warmup must be positive")
        parsed_bits = tuple(ActBits.parse(bits) for bits in activation_bits)
        if not parsed_bits or len(set(parsed_bits)) != len(parsed_bits):
            raise ValueError("dynamic graph precisions must be unique and nonempty")
        if precision_plans is None:
            parsed_plans = tuple(
                PrecisionPlan(prefix_bits, flow_bits)
                for prefix_bits in parsed_bits
                for flow_bits in parsed_bits
            )
        else:
            parsed_plans = tuple(
                plan
                if isinstance(plan, PrecisionPlan)
                else PrecisionPlan(plan[0], plan[1])
                for plan in precision_plans
            )
            if not parsed_plans or len(set(parsed_plans)) != len(parsed_plans):
                raise ValueError("precision plans must be unique and nonempty")
        prefix_bits = tuple(dict.fromkeys(plan.prefix_bits for plan in parsed_plans))
        flow_bits = tuple(dict.fromkeys(plan.flow_bits for plan in parsed_plans))
        self.model = model
        self.use_a8_prefix_gate_up_ilp = bool(use_a8_prefix_gate_up_ilp)
        self.use_flow_cooperative_mlp = bool(use_flow_cooperative_mlp)
        self.flow_cooperative_mlp_modules = set_flow_cooperative_mlp(
            model, self.use_flow_cooperative_mlp
        )
        self.use_a4_flow_splitk_fused_down = bool(
            use_a4_flow_splitk_fused_down
        )
        self.a4_flow_splitk_fused_down_modules = (
            set_a4_flow_splitk_fused_down(
                model,
                self.use_a4_flow_splitk_fused_down,
                split_count=a4_flow_splitk_fused_down_splits,
                kernel_variant=a4_flow_splitk_fused_down_variant,
            )
        )
        self.a4_flow_splitk_fused_down_splits = int(
            a4_flow_splitk_fused_down_splits
        )
        self.a4_flow_splitk_fused_down_variant = int(
            a4_flow_splitk_fused_down_variant
        )
        self.a8_prefix_gate_up_ilp_modules = set_a8_prefix_gate_up_ilp(
            model, 4 if self.use_a8_prefix_gate_up_ilp else 0
        )
        self.use_a16_padded_small_m = bool(use_a16_padded_small_m)
        self.use_a16_narrow_n8 = bool(use_a16_narrow_n8)
        self.a16_narrow_n8_modules = set_a16_narrow_variant(
            model, 1 if self.use_a16_narrow_n8 else 0
        )
        self.use_a16_direct_tail_output = bool(use_a16_direct_tail_output)
        self.a16_direct_tail_output_modules = set_a16_direct_tail_output(
            model, self.use_a16_direct_tail_output
        )
        self.a16_padded_small_m_modules = set_a16_padded_small_m(
            model, self.use_a16_padded_small_m
        )
        self.use_a16_split_k = bool(use_a16_split_k)
        self.a16_split_k_modules = set_a16_split_k(
            model, self.use_a16_split_k
        )
        self.num_steps = num_steps
        self.flow_a2_iterations = tuple(
            range(num_steps)
            if flow_a2_iterations is None
            else sorted({int(value) for value in flow_a2_iterations})
        )
        if any(
            value < 0 or value >= num_steps for value in self.flow_a2_iterations
        ):
            raise ValueError(
                f"Flow A2 iteration indices must be in [0, {num_steps - 1}]"
            )
        if not use_full_flow_graph and self.flow_a2_iterations != tuple(
            range(num_steps)
        ):
            raise ValueError(
                "mixed Flow A2 iteration scopes require the full-flow graph"
            )
        self.flow_a8_iterations = tuple(
            range(num_steps)
            if flow_a8_iterations is None
            else sorted({int(value) for value in flow_a8_iterations})
        )
        if any(
            value < 0 or value >= num_steps for value in self.flow_a8_iterations
        ):
            raise ValueError(
                f"Flow A8 iteration indices must be in [0, {num_steps - 1}]"
            )
        if not use_full_flow_graph and self.flow_a8_iterations != tuple(
            range(num_steps)
        ):
            raise ValueError(
                "mixed Flow A8 iteration scopes require the full-flow graph"
            )
        self.activation_bits = tuple(dict.fromkeys((*prefix_bits, *flow_bits)))
        self.precision_plans = parsed_plans
        self.borrow_input_buffers = bool(borrow_input_buffers)
        self.observation = (
            observation
            if self.borrow_input_buffers
            else _static_observation(observation)
        )
        self.noise = noise if self.borrow_input_buffers else noise.clone()
        self.x_t = noise.clone()
        self.dt = torch.tensor(
            -1.0 / num_steps, dtype=torch.float32, device=self.noise.device
        )
        self.timestep = torch.full(
            (self.noise.shape[0],),
            _flow_timestep_values(num_steps)[0],
            dtype=torch.float32,
            device=self.noise.device,
        )
        self.prefix_graphs: dict[ActBits, torch.cuda.CUDAGraph] = {}
        self.flow_graphs: dict[ActBits, torch.cuda.CUDAGraph] = {}
        self.graph_pools: list[tuple[int, int]] = []
        self._prefix_outputs: dict[ActBits, tuple[Any, torch.Tensor, Any]] = {}
        self.static_flow_cache_requested = bool(use_static_flow_cache)
        expert_backend = getattr(
            getattr(model, "paligemma_with_expert", None), "gemma_expert", None
        )
        self.static_flow_cache_supported = getattr(expert_backend, "model", None) is not None
        self.use_static_flow_cache = bool(
            self.static_flow_cache_requested and self.static_flow_cache_supported
        )
        if flow_attention_implementation not in ("eager", "sdpa"):
            raise ValueError("flow attention implementation must be eager or sdpa")
        self.flow_attention_implementation = flow_attention_implementation
        if use_full_flow_graph and flow_attention_implementation != "eager":
            raise ValueError("full-flow graph currently preserves the eager reference path")
        self.use_full_flow_graph = use_full_flow_graph
        self.use_fused_euler_update = bool(use_fused_euler_update)
        self.use_fused_action_projection_euler = bool(
            use_fused_action_projection_euler
        )
        self.use_cached_flow_rotary_embeddings = bool(
            use_cached_flow_rotary_embeddings
        )
        if (
            self.use_fused_action_projection_euler
            and not self.use_fused_euler_update
        ):
            raise ValueError(
                "fused action projection/Euler requires fused Euler update"
            )
        self.use_fused_rope_static_cache_update = bool(
            use_fused_rope_static_cache_update
        )
        self.use_fused_flow_qkv = bool(use_fused_flow_qkv)
        self.fused_flow_qkv_modules = 0
        self.fused_flow_qkv_bytes = 0
        if self.use_fused_flow_qkv:
            from .attention import install_fused_flow_qkv

            (
                self.fused_flow_qkv_modules,
                self.fused_flow_qkv_bytes,
            ) = install_fused_flow_qkv(self.model)
        self.use_fused_flow_kv = bool(use_fused_flow_kv)
        self.fused_flow_kv_modules = 0
        self.fused_flow_kv_bytes = 0
        if self.use_fused_flow_kv:
            if self.use_fused_flow_qkv:
                raise ValueError("Flow QKV and KV fusion are mutually exclusive")
            from .attention import install_fused_flow_kv

            (
                self.fused_flow_kv_modules,
                self.fused_flow_kv_bytes,
            ) = install_fused_flow_kv(self.model)
        self.flow_kv_variant = int(flow_kv_variant)
        self.flow_kv_variant_modules = 0
        if self.flow_kv_variant >= 0:
            if not self.use_fused_flow_kv or self.use_fused_flow_qkv:
                raise ValueError(
                    "direct Flow KV variant requires fused Flow KV and forbids fused QKV"
                )
            from .attention import set_fused_flow_kv_variant

            self.flow_kv_variant_modules = set_fused_flow_kv_variant(
                self.model, self.flow_kv_variant
            )
        self.use_fused_flow_kv_splitk = bool(use_fused_flow_kv_splitk)
        self.fused_flow_kv_splitk_modules = 0
        if self.use_fused_flow_kv_splitk:
            if self.flow_kv_variant >= 0:
                raise ValueError("direct Flow KV and split-K are mutually exclusive")
            if not self.use_fused_flow_kv or self.use_fused_flow_qkv:
                raise ValueError(
                    "Flow KV split-K requires fused Flow KV and forbids fused QKV"
                )
            from .attention import set_fused_flow_kv_splitk

            self.fused_flow_kv_splitk_modules = set_fused_flow_kv_splitk(
                self.model,
                True,
                split_count=fused_flow_kv_splitk_count,
                variant=fused_flow_kv_splitk_variant,
            )
        self.fused_flow_kv_splitk_count = int(fused_flow_kv_splitk_count)
        self.fused_flow_kv_splitk_variant = int(fused_flow_kv_splitk_variant)
        self.use_parallel_flow_q_kv = bool(use_parallel_flow_q_kv)
        self.use_parallel_flow_rope_cache = bool(use_parallel_flow_rope_cache)
        if self.use_parallel_flow_rope_cache and not self.use_parallel_flow_q_kv:
            raise ValueError("parallel Flow RoPE/cache requires parallel Q/KV")
        self.parallel_flow_q_kv_modules = 0
        self.flow_kv_stream: torch.cuda.Stream | None = None
        if self.use_parallel_flow_q_kv:
            if not self.use_fused_flow_kv or self.use_fused_flow_qkv:
                raise ValueError(
                    "parallel Flow Q/KV requires fused Flow KV and forbids fused QKV"
                )
            from .attention import install_parallel_flow_q_kv

            self.flow_kv_stream = torch.cuda.Stream(device=self.noise.device)
            self.parallel_flow_q_kv_modules = install_parallel_flow_q_kv(
                self.model, self.flow_kv_stream
            )
        self.use_parallel_prefix_qkv = bool(use_parallel_prefix_qkv)
        self.parallel_prefix_qkv_modules = 0
        self.prefix_qkv_streams: tuple[torch.cuda.Stream, ...] = ()
        if self.use_parallel_prefix_qkv:
            if not self.use_fused_rope_static_cache_update:
                raise ValueError(
                    "parallel Prefix QKV requires the static-cache attention path"
                )
            from .attention import install_parallel_prefix_qkv

            self.prefix_qkv_streams = (
                torch.cuda.Stream(device=self.noise.device),
                torch.cuda.Stream(device=self.noise.device),
            )
            self.parallel_prefix_qkv_modules = install_parallel_prefix_qkv(
                self.model, *self.prefix_qkv_streams
            )
        self.use_fused_bf16_flow_adarms = bool(use_fused_bf16_flow_adarms)
        self.fused_bf16_flow_adarms_modules = 0
        if self.use_fused_bf16_flow_adarms:
            from .torch_adapter import install_fused_bf16_flow_adarms

            self.fused_bf16_flow_adarms_modules = install_fused_bf16_flow_adarms(
                self.model
            )
        self.use_fused_flow_down_next_adarms = bool(
            use_fused_flow_down_next_adarms
        )
        self.fused_flow_down_next_adarms_threads = int(
            fused_flow_down_next_adarms_threads
        )
        self.fused_flow_down_next_adarms_modules = 0
        if self.use_fused_flow_down_next_adarms:
            if not self.use_fused_bf16_flow_adarms:
                raise ValueError(
                    "Flow Down/next-AdaRMS fusion requires fused BF16 AdaRMS"
                )
            from .torch_adapter import install_fused_flow_down_next_adarms

            self.fused_flow_down_next_adarms_modules = (
                install_fused_flow_down_next_adarms(
                    self.model,
                    threads=self.fused_flow_down_next_adarms_threads,
                )
            )
        self.parallel_vision_prefix_requested = bool(use_parallel_vision_prefix)
        vision_backend = getattr(model, "paligemma_with_expert", None)
        self.parallel_vision_prefix_supported = bool(
            callable(getattr(model, "_apply_checkpoint", None))
            and callable(getattr(vision_backend, "embed_image", None))
            and callable(getattr(vision_backend, "embed_language_tokens", None))
        )
        self.use_parallel_vision_prefix = bool(
            self.parallel_vision_prefix_requested
            and self.parallel_vision_prefix_supported
        )
        if parallel_vision_stream_count <= 0:
            raise ValueError("parallel vision stream count must be positive")
        self.parallel_vision_stream_count = int(parallel_vision_stream_count)
        self.vision_streams: tuple[torch.cuda.Stream, ...] = ()
        if self.use_parallel_vision_prefix:
            image_count = len(self.observation.images)
            self.vision_streams = tuple(
                torch.cuda.Stream(device=self.noise.device)
                for _ in range(min(image_count, self.parallel_vision_stream_count))
            )
        self.skip_masked_vision = bool(skip_masked_vision)
        self.batch_active_vision = bool(batch_active_vision)
        self.compact_masked_vision = bool(compact_masked_vision)
        self.compact_masked_flow_cache = bool(compact_masked_flow_cache)
        self.restore_masked_flow_padding = bool(restore_masked_flow_padding)
        self.compact_language_tokens = int(compact_language_tokens)
        self.preserve_a16_full_prefix = bool(preserve_a16_full_prefix)
        self.a16_compact_language_tokens = int(a16_compact_language_tokens)
        if self.skip_masked_vision and not self.use_parallel_vision_prefix:
            raise ValueError("masked vision skipping requires parallel vision prefix")
        if self.batch_active_vision and not self.use_parallel_vision_prefix:
            raise ValueError("batched active vision requires parallel vision prefix")
        if self.compact_masked_vision and not self.skip_masked_vision:
            raise ValueError("masked vision compaction requires masked vision skipping")
        if self.compact_masked_flow_cache and not self.skip_masked_vision:
            raise ValueError("masked flow-cache compaction requires masked vision skipping")
        if self.restore_masked_flow_padding and not self.compact_masked_vision:
            raise ValueError("flow padding restoration requires compacted masked vision")
        if self.compact_language_tokens:
            language_masks = self.observation.tokenized_prompt_mask
            if language_masks is None:
                raise ValueError("language compaction requires tokenized prompt masks")
            if not (
                self.restore_masked_flow_padding
                or (
                    self.compact_masked_vision
                    and self.compact_masked_flow_cache
                )
            ):
                raise ValueError(
                    "language compaction requires restored padding or a compact flow cache"
                )
            if self.compact_language_tokens <= 0 or self.compact_language_tokens > int(
                language_masks.shape[1]
            ):
                raise ValueError("language compaction limit is outside the prompt mask")
            if bool(torch.any(language_masks[:, self.compact_language_tokens :]).item()):
                raise ValueError("capture prompt exceeds the language compaction limit")
        if self.a16_compact_language_tokens:
            if self.preserve_a16_full_prefix:
                raise ValueError("A16 language compaction requires a compact A16 prefix")
            language_masks = self.observation.tokenized_prompt_mask
            if language_masks is None:
                raise ValueError("A16 language compaction requires prompt masks")
            if not (
                self.restore_masked_flow_padding
                or (self.compact_masked_vision and self.compact_masked_flow_cache)
            ):
                raise ValueError(
                    "A16 language compaction requires restored padding or a compact flow cache"
                )
            if not 0 < self.a16_compact_language_tokens <= int(language_masks.shape[1]):
                raise ValueError("A16 language compaction limit is outside the prompt mask")
            if bool(torch.any(language_masks[:, self.a16_compact_language_tokens :]).item()):
                raise ValueError("capture prompt exceeds the A16 compaction limit")
        self.masked_vision_placeholders: tuple[torch.Tensor | None, ...] = (
            (None,) * len(self.observation.images)
        )
        if self.skip_masked_vision:
            paligemma = self.model.paligemma_with_expert.paligemma
            vision_config = paligemma.config.vision_config
            image_size = int(vision_config.image_size)
            patch_size = int(vision_config.patch_size)
            token_count = (image_size // patch_size) ** 2
            projection_dim = int(vision_config.projection_dim)
            projection_dtype = next(
                paligemma.multi_modal_projector.parameters()
            ).dtype
            placeholders: list[torch.Tensor | None] = []
            skipped_names: list[str] = []
            for name, image, mask in zip(
                self.observation.images,
                self.observation.images.values(),
                self.observation.image_masks.values(),
                strict=True,
            ):
                masked = not bool(torch.any(mask).item())
                if masked:
                    skipped_names.append(name)
                placeholders.append(
                    None
                    if not masked
                    else torch.zeros(
                        (image.shape[0], token_count, projection_dim),
                        device=image.device,
                        dtype=projection_dtype,
                    )
                )
            self.masked_vision_placeholders = tuple(placeholders)
            self.masked_vision_skipped_camera_names = tuple(skipped_names)
        else:
            self.masked_vision_skipped_camera_names = ()
        self.masked_vision_skipped_cameras = sum(
            value is not None for value in self.masked_vision_placeholders
        )

        def prefix_options(bits: Any) -> dict[str, Any]:
            preserve_full = (
                self.preserve_a16_full_prefix and int(bits) == 16
            )
            return {
                "image_embedding_overrides": (
                    None if preserve_full else self.masked_vision_placeholders
                ),
                "batch_active_vision": (
                    False if preserve_full else self.batch_active_vision
                ),
                "compact_masked_vision": (
                    False if preserve_full else self.compact_masked_vision
                ),
                "compact_masked_flow_cache": (
                    False if preserve_full else self.compact_masked_flow_cache
                ),
                "restore_masked_flow_padding": (
                    False if preserve_full else self.restore_masked_flow_padding
                ),
                "compact_language_tokens": (
                    0
                    if preserve_full
                    else (
                        self.a16_compact_language_tokens
                        if int(bits) == 16 and self.a16_compact_language_tokens
                        else self.compact_language_tokens
                    )
                ),
            }
        vision_model = getattr(
            getattr(self.model, "paligemma_with_expert", None), "paligemma", None
        )
        vision_config = getattr(getattr(vision_model, "config", None), "vision_config", None)
        image_tokens = None
        if vision_config is not None:
            image_tokens = (
                int(vision_config.image_size) // int(vision_config.patch_size)
            ) ** 2
        full_language_tokens = int(self.observation.tokenized_prompt_mask.shape[1])
        self.flow_prefix_keep_indices: torch.Tensor | None = None
        if self.compact_masked_flow_cache and self.restore_masked_flow_padding:
            if image_tokens is None:
                raise ValueError("flow-cache gather requires a known image token count")
            if any(int(bits) == 16 for bits in prefix_bits):
                raise ValueError(
                    "flow-cache gather after restored padding does not support an A16 prefix"
                )
            if bool(use_compact_flow_tiled626_softmax):
                full_prefix_length = (
                    len(self.observation.images) * image_tokens
                    + full_language_tokens
                )
                if (
                    image_tokens != 256
                    or len(self.observation.images) != 3
                    or full_prefix_length != 968
                    or (self.compact_language_tokens or full_language_tokens) != 32
                ):
                    raise ValueError(
                        "tiled-K626 is specialized for pi0.5's 3x256 image "
                        "tokens, 200 prompt slots, and 32-token compact prompt"
                    )
                # CUTLASS K=978 visits residue [0,18) then K32 tiles.  These
                # prefix ranges retain every tile that is mixed/nonzero; the
                # 10-token suffix is appended after index 616, yielding K626.
                kept_ranges = [
                    torch.arange(0, 530, dtype=torch.long, device=self.noise.device),
                    torch.arange(754, 818, dtype=torch.long, device=self.noise.device),
                    torch.arange(946, 968, dtype=torch.long, device=self.noise.device),
                ]
            else:
                kept_ranges = []
                for index, override in enumerate(self.masked_vision_placeholders):
                    if override is None:
                        begin = index * image_tokens
                        kept_ranges.append(
                            torch.arange(
                                begin,
                                begin + image_tokens,
                                dtype=torch.long,
                                device=self.noise.device,
                            )
                        )
                language_count = self.compact_language_tokens or full_language_tokens
                language_begin = len(self.observation.images) * image_tokens
                kept_ranges.append(
                    torch.arange(
                        language_begin,
                        language_begin + language_count,
                        dtype=torch.long,
                        device=self.noise.device,
                    )
                )
            self.flow_prefix_keep_indices = torch.cat(kept_ranges)

        def select_flow_prefix_masks(masks: torch.Tensor) -> torch.Tensor:
            if self.flow_prefix_keep_indices is None:
                return masks
            return masks.index_select(1, self.flow_prefix_keep_indices)

        self.prefix_compute_rows_by_bits = {}
        for bits in prefix_bits:
            options = prefix_options(bits)
            image_count = len(self.observation.images)
            if bool(options["compact_masked_vision"]):
                image_count -= self.masked_vision_skipped_cameras
            language_count = int(options["compact_language_tokens"])
            if not language_count:
                language_count = full_language_tokens
            self.prefix_compute_rows_by_bits[int(bits)] = (
                None
                if image_tokens is None
                else image_count * image_tokens + language_count
            )
        self.precompute_adarms_modulation = bool(precompute_adarms_modulation)
        self.use_fused_flow_rope = bool(use_fused_flow_rope)
        from .rope import set_fused_gemma_rope

        set_fused_gemma_rope(self.use_fused_flow_rope)
        self.use_broadcast_gqa_attention = bool(use_broadcast_gqa_attention)
        from .attention import set_broadcast_gqa_attention

        set_broadcast_gqa_attention(self.use_broadcast_gqa_attention)
        self.use_fused_attention_scale_mask = bool(use_fused_attention_scale_mask)
        from .attention import set_fused_attention_scale_mask

        set_fused_attention_scale_mask(self.use_fused_attention_scale_mask)
        self.use_fused_attention_softmax_cast = bool(
            use_fused_attention_softmax_cast
        )
        from .attention import set_fused_attention_softmax_cast

        set_fused_attention_softmax_cast(self.use_fused_attention_softmax_cast)
        self.use_fused_attention_scale_mask_softmax = bool(
            use_fused_attention_scale_mask_softmax
        )
        from .attention import set_fused_attention_scale_mask_softmax

        set_fused_attention_scale_mask_softmax(
            self.use_fused_attention_scale_mask_softmax
        )
        self.use_direct_attention_mask_strides = bool(
            use_direct_attention_mask_strides
        )
        from .attention import set_direct_attention_mask_strides

        set_direct_attention_mask_strides(self.use_direct_attention_mask_strides)
        self.use_parallel_attention_softmax = bool(
            use_parallel_attention_softmax
        )
        from .attention import set_parallel_attention_softmax

        set_parallel_attention_softmax(self.use_parallel_attention_softmax)
        self.use_fused_attention_cache_repeat = bool(
            use_fused_attention_cache_repeat
        )
        from .attention import set_fused_attention_cache_repeat

        set_fused_attention_cache_repeat(self.use_fused_attention_cache_repeat)
        from .attention import set_fused_rope_static_cache_update

        set_fused_rope_static_cache_update(
            self.use_fused_rope_static_cache_update
        )
        from .attention import set_parallel_flow_rope_cache

        set_parallel_flow_rope_cache(self.use_parallel_flow_rope_cache)
        self.use_direct_attention_output_layout = bool(
            use_direct_attention_output_layout
        )
        from .attention import set_direct_attention_output_layout

        set_direct_attention_output_layout(self.use_direct_attention_output_layout)
        self.use_direct_qk_attention_output = bool(
            use_direct_qk_attention_output
        )
        from .attention import set_direct_qk_attention_output

        set_direct_qk_attention_output(self.use_direct_qk_attention_output)
        self.flow_qk_variant = int(flow_qk_variant)
        from .attention import set_cutlass_flow_qk_variant

        set_cutlass_flow_qk_variant(self.flow_qk_variant)
        self.flow_q_variant = int(flow_q_variant)
        from .attention import set_cutlass_flow_q_variant

        set_cutlass_flow_q_variant(self.flow_q_variant)
        self.flow_o_variant = int(flow_o_variant)
        from .attention import (
            set_cutlass_flow_o_variant,
            set_deferred_flow_o_gated_residual,
            set_fused_flow_o_gated_residual_epilogue,
        )

        set_cutlass_flow_o_variant(self.flow_o_variant)
        self.use_deferred_flow_o_gated_residual = bool(
            use_deferred_flow_o_gated_residual
        )
        set_deferred_flow_o_gated_residual(
            self.use_deferred_flow_o_gated_residual
        )
        self.use_fused_flow_o_gated_residual_epilogue = bool(
            use_fused_flow_o_gated_residual_epilogue
        )
        if self.use_fused_flow_o_gated_residual_epilogue and (
            not self.use_deferred_flow_o_gated_residual
            or self.flow_o_variant not in (
                5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,
                18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28,
                29, 30, 31, 32, 33, 34, 35, 36
            )
        ):
            raise ValueError(
                "fused Flow O epilogue requires deferred residual and a fused Flow O variant"
            )
        set_fused_flow_o_gated_residual_epilogue(
            self.use_fused_flow_o_gated_residual_epilogue
        )
        self.use_flow_softmax_vec2 = bool(use_flow_softmax_vec2)
        from .attention import set_flow_softmax_vec2

        set_flow_softmax_vec2(self.use_flow_softmax_vec2)
        self.use_compact_flow_emulated978_softmax = bool(
            use_compact_flow_emulated978_softmax
        )
        self.use_compact_flow_aligned562_softmax = bool(
            use_compact_flow_aligned562_softmax
        )
        self.use_compact_flow_tiled626_softmax = bool(
            use_compact_flow_tiled626_softmax
        )
        compact_softmax_count = sum(
            (
                self.use_compact_flow_emulated978_softmax,
                self.use_compact_flow_aligned562_softmax,
                self.use_compact_flow_tiled626_softmax,
            )
        )
        if compact_softmax_count > 1:
            raise ValueError(
                "K554, aligned-K562, and tiled-K626 softmax are mutually exclusive"
            )
        if (
            (
                self.use_compact_flow_emulated978_softmax
                or self.use_compact_flow_aligned562_softmax
                or self.use_compact_flow_tiled626_softmax
            )
            and not self.compact_masked_flow_cache
        ):
            raise ValueError(
                "emulated-K978 compact softmax requires compact flow cache"
            )
        from .attention import (
            set_compact_flow_aligned562_softmax,
            set_compact_flow_emulated978_softmax,
            set_compact_flow_tiled626_softmax,
        )

        set_compact_flow_emulated978_softmax(
            self.use_compact_flow_emulated978_softmax
        )
        set_compact_flow_aligned562_softmax(
            self.use_compact_flow_aligned562_softmax
        )
        set_compact_flow_tiled626_softmax(
            self.use_compact_flow_tiled626_softmax
        )
        self.use_prefix_softmax_vec2 = bool(use_prefix_softmax_vec2)
        from .attention import set_prefix_softmax_vec2

        set_prefix_softmax_vec2(self.use_prefix_softmax_vec2)
        self.flow_av_variant = int(flow_av_variant)
        from .attention import set_cutlass_flow_av_variant

        set_cutlass_flow_av_variant(self.flow_av_variant)
        self.use_compact_flow_av_active_tiles = bool(
            use_compact_flow_av_active_tiles
        )
        from .attention import set_compact_flow_av_active_tiles

        set_compact_flow_av_active_tiles(
            self.use_compact_flow_av_active_tiles
        )
        self.use_fused_flow_tiled626_softmax_value_pack = bool(
            use_fused_flow_tiled626_softmax_value_pack
        )
        from .attention import set_fused_flow_tiled626_softmax_value_pack

        set_fused_flow_tiled626_softmax_value_pack(
            self.use_fused_flow_tiled626_softmax_value_pack
        )
        self.use_fused_flow_softmax_av = bool(use_fused_flow_softmax_av)
        from .attention import set_fused_flow_softmax_av

        set_fused_flow_softmax_av(self.use_fused_flow_softmax_av)
        self.flow_av_a16_exact_fallback = self.flow_av_variant >= 0
        self.use_direct_siglip_attention_output_layout = bool(
            use_direct_siglip_attention_output_layout
        )
        from .vision import set_direct_siglip_attention_output_layout

        set_direct_siglip_attention_output_layout(
            self.use_direct_siglip_attention_output_layout
        )
        self.use_siglip_flash_kvcache_split1 = bool(
            use_siglip_flash_kvcache_split1
        )
        from .vision import set_siglip_flash_kvcache_split1

        set_siglip_flash_kvcache_split1(
            self.use_siglip_flash_kvcache_split1
        )
        self.use_fused_siglip_qkv_transpose = bool(
            use_fused_siglip_qkv_transpose
        )
        self.fused_siglip_qkv_transpose_modules = 0
        if self.use_fused_siglip_qkv_transpose:
            from .vision import install_fused_siglip_qkv_transpose

            self.fused_siglip_qkv_transpose_modules = (
                install_fused_siglip_qkv_transpose(self.model)
            )
        self.use_parallel_siglip_qkv = bool(use_parallel_siglip_qkv)
        self.parallel_siglip_qkv_modules = 0
        if self.use_parallel_siglip_qkv:
            if use_fused_siglip_qkv:
                raise ValueError(
                    "parallel and concatenated SigLIP QKV are mutually exclusive"
                )
            from .vision import install_parallel_siglip_qkv

            self.parallel_siglip_qkv_modules = install_parallel_siglip_qkv(
                self.model
            )
        self.use_fused_siglip_qkv = bool(use_fused_siglip_qkv)
        self.fused_siglip_qkv_modules = 0
        self.fused_siglip_qkv_bytes = 0
        if self.use_fused_siglip_qkv:
            from .vision import install_fused_siglip_qkv

            (
                self.fused_siglip_qkv_modules,
                self.fused_siglip_qkv_bytes,
            ) = install_fused_siglip_qkv(self.model)
        self.use_fused_siglip_residual_layernorm = bool(
            use_fused_siglip_residual_layernorm
        )
        self.fused_siglip_residual_layernorm_modules = 0
        if self.use_fused_siglip_residual_layernorm:
            from .vision import install_fused_siglip_residual_layernorm

            self.fused_siglip_residual_layernorm_modules = (
                install_fused_siglip_residual_layernorm(self.model)
            )
        self.use_inplace_siglip_gelu = bool(use_inplace_siglip_gelu)
        self.inplace_siglip_gelu_modules = 0
        if self.use_inplace_siglip_gelu:
            from .vision import install_inplace_siglip_gelu

            self.inplace_siglip_gelu_modules = install_inplace_siglip_gelu(
                self.model
            )
        self.adarms_modulation_cache_modules = 0
        self.adarms_modulation_cache_bytes = 0

        # Marlin uses its INT32 workspace as cross-CTA locks and requires zero
        # state at call entry.  Consolidating hundreds of tiny buffers lets the
        # P16/F16 graphs establish that invariant with one captured memset.
        self.a16_workspace_arenas = _consolidate_a16_workspaces(self.model)
        self.a16_workspace_arena_bytes = sum(
            int(value.numel() * value.element_size())
            for value in self.a16_workspace_arenas.values()
        )

        first_prefix_bits = prefix_bits[0]
        first_flow_bits = flow_bits[0]
        set_precision_plan(model, PrecisionPlan(first_prefix_bits, first_flow_bits))
        canonical_state, canonical_masks, canonical_cache = prepare_prefix(
            self.model,
            self.observation,
            parallel_vision_streams=(
                self.vision_streams if self.use_parallel_vision_prefix else None
            ),
            **prefix_options(first_prefix_bits),
        )
        self.state = canonical_state.clone()
        self.prefix_pad_masks = canonical_masks.clone()
        self.past_key_values = _clone_cache(canonical_cache)
        self.flow_attention_mask = None
        self.flow_position_ids = None
        self.flow_suffix_alignment_padding = (
            8 if self.use_compact_flow_aligned562_softmax else 0
        )
        self.flow_timesteps: tuple[torch.Tensor, ...] = ()
        self.adarms_conditions: tuple[torch.Tensor, ...] = ()
        if self.use_full_flow_graph:
            suffix_length = int(self.noise.shape[1])
            flow_prefix_masks = select_flow_prefix_masks(canonical_masks)
            if self.flow_suffix_alignment_padding:
                flow_prefix_masks = torch.cat(
                    (
                        flow_prefix_masks,
                        torch.zeros(
                            flow_prefix_masks.shape[0],
                            self.flow_suffix_alignment_padding,
                            dtype=flow_prefix_masks.dtype,
                            device=flow_prefix_masks.device,
                        ),
                    ),
                    dim=1,
                )
            flow_mask, flow_positions = _prepare_flow_structure(
                self.model, flow_prefix_masks, suffix_length, self.noise.dtype
            )
            self.flow_attention_mask = flow_mask.clone()
            self.flow_position_ids = flow_positions.clone()
            if self.use_cached_flow_rotary_embeddings:
                expert_model = (
                    self.model.paligemma_with_expert.gemma_expert.model
                )
                # Position ids are prompt-dependent even though the suffix
                # shape is fixed.  Precompute every reachable row and gather
                # the live ids inside the captured graph instead of freezing
                # the capture prompt's offset.
                table_length = int(self.flow_attention_mask.shape[-1])
                dummy_hidden = torch.empty(
                    self.noise.shape[0],
                    1,
                    int(expert_model.config.hidden_size),
                    device=self.noise.device,
                    dtype=torch.bfloat16,
                )
                table_positions = torch.arange(
                    table_length,
                    dtype=self.flow_position_ids.dtype,
                    device=self.flow_position_ids.device,
                ).unsqueeze(0)
                cosine_table, sine_table = expert_model.rotary_emb(
                    dummy_hidden, table_positions
                )
                expert_model.rotary_emb = _TableFlowRotaryEmbedding(
                    cosine_table.squeeze(0), sine_table.squeeze(0)
                )
            self.flow_timesteps = tuple(
                torch.full(
                    (self.noise.shape[0],),
                    value,
                    dtype=torch.float32,
                    device=self.noise.device,
                )
                for value in _flow_timestep_values(num_steps)
            )
            self.adarms_conditions = _precompute_adarms_conditions(
                self.model, self.state, self.noise, self.flow_timesteps
            )
            if self.precompute_adarms_modulation:
                (
                    self.adarms_modulation_cache_modules,
                    self.adarms_modulation_cache_bytes,
                ) = precompute_adarms_modulations(
                    self.model, self.adarms_conditions
                )
        self.static_flow_cache = None
        self.flow_cache_position = None
        if self.use_static_flow_cache:
            suffix_length = int(self.noise.shape[1])
            self.static_flow_cache = _allocate_static_flow_cache(
                self.model,
                canonical_cache,
                suffix_length,
                self.flow_suffix_alignment_padding,
                self.flow_prefix_keep_indices,
            )
            prefix_length = int(self.static_flow_cache._dyq_prefix_length)  # noqa: SLF001
            self.flow_cache_position = torch.arange(
                prefix_length,
                prefix_length + suffix_length,
                dtype=torch.long,
                device=self.noise.device,
            )

        capture_stream = torch.cuda.Stream(device=self.noise.device)
        capture_stream.wait_stream(torch.cuda.current_stream(self.noise.device))
        for bits in prefix_bits:
            set_precision_plan(model, PrecisionPlan(bits, first_flow_bits))
            with torch.cuda.stream(capture_stream):
                for _ in range(warmup):
                    if int(bits) == 16 and "prefix" in self.a16_workspace_arenas:
                        self.a16_workspace_arenas["prefix"].zero_()
                    state, masks, cache = prepare_prefix(
                        model,
                        self.observation,
                        parallel_vision_streams=(
                            self.vision_streams
                            if self.use_parallel_vision_prefix
                            else None
                        ),
                        **prefix_options(bits),
                    )
                    self.state.copy_(state)
                    self.prefix_pad_masks.copy_(masks)
                    if self.use_static_flow_cache:
                        _copy_prefix_to_static_cache(self.static_flow_cache, cache)
                    else:
                        _copy_cache(self.past_key_values, cache)
                    if self.use_full_flow_graph:
                        flow_prefix_masks = select_flow_prefix_masks(masks)
                        if self.flow_suffix_alignment_padding:
                            flow_prefix_masks = torch.cat(
                                (
                                    flow_prefix_masks,
                                    torch.zeros(
                                        flow_prefix_masks.shape[0],
                                        self.flow_suffix_alignment_padding,
                                        dtype=flow_prefix_masks.dtype,
                                        device=flow_prefix_masks.device,
                                    ),
                                ),
                                dim=1,
                            )
                        flow_mask, flow_positions = _prepare_flow_structure(
                            self.model,
                            flow_prefix_masks,
                            int(self.noise.shape[1]),
                            self.noise.dtype,
                        )
                        self.flow_attention_mask.copy_(flow_mask)
                        self.flow_position_ids.copy_(flow_positions)
            torch.cuda.current_stream(self.noise.device).wait_stream(capture_stream)
            torch.cuda.synchronize(self.noise.device)
            pool = torch.cuda.graph_pool_handle()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=pool):
                if int(bits) == 16 and "prefix" in self.a16_workspace_arenas:
                    self.a16_workspace_arenas["prefix"].zero_()
                state, masks, cache = prepare_prefix(
                    model,
                    self.observation,
                    parallel_vision_streams=(
                        self.vision_streams
                        if self.use_parallel_vision_prefix
                        else None
                    ),
                    **prefix_options(bits),
                )
                self.state.copy_(state)
                self.prefix_pad_masks.copy_(masks)
                if self.use_static_flow_cache:
                    _copy_prefix_to_static_cache(self.static_flow_cache, cache)
                else:
                    _copy_cache(self.past_key_values, cache)
                if self.use_full_flow_graph:
                    flow_prefix_masks = select_flow_prefix_masks(masks)
                    if self.flow_suffix_alignment_padding:
                        flow_prefix_masks = torch.cat(
                            (
                                flow_prefix_masks,
                                torch.zeros(
                                    flow_prefix_masks.shape[0],
                                    self.flow_suffix_alignment_padding,
                                    dtype=flow_prefix_masks.dtype,
                                    device=flow_prefix_masks.device,
                                ),
                            ),
                            dim=1,
                        )
                    flow_mask, flow_positions = _prepare_flow_structure(
                        self.model,
                        flow_prefix_masks,
                        int(self.noise.shape[1]),
                        self.noise.dtype,
                    )
                    self.flow_attention_mask.copy_(flow_mask)
                    self.flow_position_ids.copy_(flow_positions)
            self.prefix_graphs[bits] = graph
            self.graph_pools.append(pool)
            self._prefix_outputs[bits] = (state, masks, cache)

        # Populate the canonical handoff before flow warmup/capture.
        self.prefix_graphs[first_prefix_bits].replay()
        torch.cuda.synchronize(self.noise.device)
        for bits in flow_bits:
            set_precision_plan(model, PrecisionPlan(first_prefix_bits, bits))
            # The fixed AV kernel is action-exact for A4/A8, while A16's
            # lower quantization noise exposes its tiny K-tail reduction-order
            # difference after ten Euler steps.  Capture F16 with PyTorch's
            # exact BMM; this selection is frozen into each graph and adds no
            # runtime branch or dispatch overhead.
            set_cutlass_flow_av_variant(
                -1 if int(bits) == 16 and self.flow_av_variant >= 0
                else self.flow_av_variant
            )
            with torch.cuda.stream(capture_stream):
                for _ in range(warmup):
                    if int(bits) == 16 and "flow" in self.a16_workspace_arenas:
                        self.a16_workspace_arenas["flow"].zero_()
                    if self.use_full_flow_graph:
                        warmup_x = self.noise
                        for condition_index, condition in enumerate(
                            self.adarms_conditions
                        ):
                            effective_bits = bits
                            if (
                                bits == ActBits.A2
                                and condition_index not in self.flow_a2_iterations
                            ) or (
                                bits == ActBits.A8
                                and condition_index not in self.flow_a8_iterations
                            ):
                                effective_bits = ActBits.A4
                            set_precision_plan(
                                model,
                                PrecisionPlan(first_prefix_bits, effective_bits),
                            )
                            warmup_x = flow_step_precomputed(
                                model,
                                (self.static_flow_cache if self.use_static_flow_cache
                                 else self.past_key_values),
                                warmup_x, condition,
                                self.flow_attention_mask, self.flow_position_ids,
                                self.dt,
                                self.flow_cache_position,
                                self.use_fused_euler_update,
                                None,
                                self.use_fused_action_projection_euler,
                            )
                    elif self.use_static_flow_cache:
                        flow_step_static_cache(
                            model, self.state, self.prefix_pad_masks,
                            self.static_flow_cache, self.flow_cache_position,
                            self.x_t, self.timestep, self.dt,
                            self.flow_attention_implementation,
                        )
                    elif self.flow_attention_implementation != "eager":
                        flow_step_attention(
                            model, self.state, self.prefix_pad_masks,
                            self.past_key_values, self.x_t, self.timestep, self.dt,
                            self.flow_attention_implementation,
                        )
                    else:
                        flow_step(
                            model, self.state, self.prefix_pad_masks,
                            self.past_key_values, self.x_t, self.timestep, self.dt,
                        )
            torch.cuda.current_stream(self.noise.device).wait_stream(capture_stream)
            torch.cuda.synchronize(self.noise.device)
            pool = torch.cuda.graph_pool_handle()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=pool):
                if int(bits) == 16 and "flow" in self.a16_workspace_arenas:
                    self.a16_workspace_arenas["flow"].zero_()
                if self.use_full_flow_graph:
                    next_x = self.noise
                    for condition_index, condition in enumerate(self.adarms_conditions):
                        effective_bits = bits
                        if (
                            bits == ActBits.A2
                            and condition_index not in self.flow_a2_iterations
                        ) or (
                            bits == ActBits.A8
                            and condition_index not in self.flow_a8_iterations
                        ):
                            effective_bits = ActBits.A4
                        set_precision_plan(
                            model,
                            PrecisionPlan(first_prefix_bits, effective_bits),
                        )
                        next_x = flow_step_precomputed(
                            model,
                            (self.static_flow_cache if self.use_static_flow_cache
                             else self.past_key_values),
                            next_x, condition,
                            self.flow_attention_mask, self.flow_position_ids,
                            self.dt,
                            self.flow_cache_position,
                            self.use_fused_euler_update,
                            (
                                self.x_t
                                if self.use_fused_euler_update
                                and condition_index + 1 == len(self.adarms_conditions)
                                else None
                            ),
                            self.use_fused_action_projection_euler,
                        )
                elif self.use_static_flow_cache:
                    next_x = flow_step_static_cache(
                        model, self.state, self.prefix_pad_masks,
                        self.static_flow_cache, self.flow_cache_position,
                        self.x_t, self.timestep, self.dt,
                        self.flow_attention_implementation,
                    )
                elif self.flow_attention_implementation != "eager":
                    next_x = flow_step_attention(
                        model, self.state, self.prefix_pad_masks,
                        self.past_key_values, self.x_t, self.timestep, self.dt,
                        self.flow_attention_implementation,
                    )
                else:
                    next_x = flow_step(
                        model, self.state, self.prefix_pad_masks,
                        self.past_key_values, self.x_t, self.timestep, self.dt,
                    )
                if not self.use_full_flow_graph or not self.use_fused_euler_update:
                    self.x_t.copy_(next_x)
                self.timestep.add_(self.dt)
            self.flow_graphs[bits] = graph
            self.graph_pools.append(pool)
        set_cutlass_flow_av_variant(self.flow_av_variant)
        self.x_t.copy_(self.noise)
        self.timestep.fill_(_flow_timestep_values(num_steps)[0])
        self.output_address = self.x_t.data_ptr()

    def replay(
        self,
        plan: Any,
        observation: Any | None = None,
        noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        self.replay_prefix(plan.prefix_bits, observation)
        return self.replay_flow(plan.flow_bits, noise)

    def replay_prefix(self, bits: Any, observation: Any | None = None) -> None:
        from .types import ActBits

        parsed = ActBits.parse(bits)
        if parsed not in self.prefix_graphs:
            raise ValueError("prefix precision was not captured by this runtime")
        if observation is not None:
            _copy_observation(self.observation, observation)
        self.prefix_graphs[parsed].replay()

    def replay_flow(
        self, bits: Any, noise: torch.Tensor | None = None
    ) -> torch.Tensor:
        from .types import ActBits

        parsed = ActBits.parse(bits)
        if parsed not in self.flow_graphs:
            raise ValueError("flow precision was not captured by this runtime")
        if noise is not None:
            _copy_tensor(self.noise, noise, "noise")
        if self.use_full_flow_graph:
            self.flow_graphs[parsed].replay()
        else:
            self.x_t.copy_(self.noise)
            self.timestep.fill_(_flow_timestep_values(self.num_steps)[0])
            for _ in range(self.num_steps):
                self.flow_graphs[parsed].replay()
        if self.x_t.data_ptr() != self.output_address:
            raise RuntimeError("dynamic graph output address changed")
        return self.x_t


class CapturedPi05TwoGraphInference:
    """One prefix graph followed by one statically unrolled ten-step flow graph.

    Both graphs use the same private pool and are always replayed in capture
    order.  Prefix KV tensors remain at fixed addresses while the flow graph
    captures all Euler steps, reducing production submission to two launches.
    """

    def __init__(
        self,
        model: Any,
        observation: Any,
        noise: torch.Tensor,
        *,
        num_steps: int = 10,
        warmup: int = 3,
    ) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError("CapturedPi05TwoGraphInference requires CUDA")
        if warmup < 1:
            raise ValueError("capture warmup must be positive")
        self.model = model
        self.num_steps = num_steps
        self.observation = _static_observation(observation)
        self.noise = noise.clone()
        self.dt = torch.tensor(
            -1.0 / num_steps, dtype=torch.float32, device=self.noise.device
        )
        self.timesteps = tuple(
            torch.full(
                (self.noise.shape[0],),
                value,
                dtype=torch.float32,
                device=self.noise.device,
            )
            for value in _flow_timestep_values(num_steps)
        )
        self.pool = torch.cuda.graph_pool_handle()
        self.prefix_graph = torch.cuda.CUDAGraph()
        self.flow_graph = torch.cuda.CUDAGraph()

        capture_stream = torch.cuda.Stream(device=self.noise.device)
        capture_stream.wait_stream(torch.cuda.current_stream(self.noise.device))
        with torch.cuda.stream(capture_stream):
            for _ in range(warmup):
                prepare_prefix(self.model, self.observation)
        torch.cuda.current_stream(self.noise.device).wait_stream(capture_stream)
        torch.cuda.synchronize(self.noise.device)

        with torch.cuda.graph(self.prefix_graph, pool=self.pool):
            self.state, self.prefix_pad_masks, self.past_key_values = prepare_prefix(
                self.model, self.observation
            )
        self.prefix_graph.replay()
        torch.cuda.synchronize(self.noise.device)

        capture_stream = torch.cuda.Stream(device=self.noise.device)
        capture_stream.wait_stream(torch.cuda.current_stream(self.noise.device))
        with torch.cuda.stream(capture_stream):
            for _ in range(warmup):
                x_t = self.noise
                for timestep in self.timesteps:
                    x_t = flow_step(
                        self.model,
                        self.state,
                        self.prefix_pad_masks,
                        self.past_key_values,
                        x_t,
                        timestep,
                        self.dt,
                    )
        torch.cuda.current_stream(self.noise.device).wait_stream(capture_stream)
        torch.cuda.synchronize(self.noise.device)

        with torch.cuda.graph(self.flow_graph, pool=self.pool):
            x_t = self.noise
            for timestep in self.timesteps:
                x_t = flow_step(
                    self.model,
                    self.state,
                    self.prefix_pad_masks,
                    self.past_key_values,
                    x_t,
                    timestep,
                    self.dt,
                )
            self.output = x_t
        self.output_address = self.output.data_ptr()

    def replay(self, observation: Any | None = None, noise: torch.Tensor | None = None) -> torch.Tensor:
        if observation is not None:
            _copy_observation(self.observation, observation)
        if noise is not None:
            _copy_tensor(self.noise, noise, "noise")
        self.prefix_graph.replay()
        self.flow_graph.replay()
        if self.output.data_ptr() != self.output_address:
            raise RuntimeError("captured two-graph output address changed")
        return self.output


class CapturedPi05FlowInference:
    """Eager prefix plus one recurrent captured flow step.

    Prefix KV tensors are copied into a fixed-address cache consumed by the
    flow graph.  This keeps the dominant ten-step launch reduction while
    avoiding retention of the large SigLIP/VLM prefix graph pool.
    """

    def __init__(
        self,
        model: Any,
        observation: Any,
        noise: torch.Tensor,
        *,
        num_steps: int = 10,
        warmup: int = 3,
    ) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError("CapturedPi05FlowInference requires CUDA")
        if warmup < 1:
            raise ValueError("capture warmup must be positive")
        self.model = model
        self.num_steps = num_steps
        self.observation = _static_observation(observation)
        self.noise = noise.clone()
        self.x_t = noise.clone()
        self.dt = torch.tensor(
            -1.0 / num_steps, dtype=torch.float32, device=self.noise.device
        )
        self.timesteps = tuple(
            torch.full(
                (self.noise.shape[0],),
                value,
                dtype=torch.float32,
                device=self.noise.device,
            )
            for value in _flow_timestep_values(num_steps)
        )
        self.timestep = self.timesteps[0].clone()

        state, masks, cache = prepare_prefix(self.model, self.observation)
        self.state = state.clone()
        self.prefix_pad_masks = masks.clone()
        self.past_key_values = _clone_cache(cache)
        self.flow_graph = torch.cuda.CUDAGraph()
        self.pool = torch.cuda.graph_pool_handle()

        capture_stream = torch.cuda.Stream(device=self.noise.device)
        capture_stream.wait_stream(torch.cuda.current_stream(self.noise.device))
        with torch.cuda.stream(capture_stream):
            for _ in range(warmup):
                flow_step(
                    self.model,
                    self.state,
                    self.prefix_pad_masks,
                    self.past_key_values,
                    self.x_t,
                    self.timestep,
                    self.dt,
                )
        torch.cuda.current_stream(self.noise.device).wait_stream(capture_stream)
        torch.cuda.synchronize(self.noise.device)

        with torch.cuda.graph(self.flow_graph, pool=self.pool):
            next_x = flow_step(
                self.model,
                self.state,
                self.prefix_pad_masks,
                self.past_key_values,
                self.x_t,
                self.timestep,
                self.dt,
            )
            self.x_t.copy_(next_x)
        self.x_t.copy_(self.noise)
        self.output_address = self.x_t.data_ptr()

    def replay(self, observation: Any | None = None, noise: torch.Tensor | None = None) -> torch.Tensor:
        if observation is not None:
            _copy_observation(self.observation, observation)
        if noise is not None:
            _copy_tensor(self.noise, noise, "noise")
        state, masks, cache = prepare_prefix(self.model, self.observation)
        _copy_tensor(self.state, state, "prefix state")
        _copy_tensor(self.prefix_pad_masks, masks, "prefix pad masks")
        _copy_cache(self.past_key_values, cache)
        self.x_t.copy_(self.noise)
        for timestep in self.timesteps:
            self.timestep.copy_(timestep)
            self.flow_graph.replay()
        if self.x_t.data_ptr() != self.output_address:
            raise RuntimeError("captured flow output address changed")
        return self.x_t
