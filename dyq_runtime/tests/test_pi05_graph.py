from __future__ import annotations

import dataclasses

import pytest
import torch

from dyq_runtime.pi05_graph import (
    CapturedPi05DynamicInference,
    CapturedPi05Inference,
    CapturedPi05FlowInference,
    CapturedPi05SplitInference,
    CapturedPi05TwoGraphInference,
    _TableFlowRotaryEmbedding,
    _compact_masked_image_cache,
    _embed_prefix_parallel_vision,
    _restore_masked_image_cache_padding,
    sample_actions_unrolled,
)
from dyq_runtime.types import PrecisionPlan


@dataclasses.dataclass(frozen=True)
class FakeObservation:
    images: dict[str, torch.Tensor]
    image_masks: dict[str, torch.Tensor]
    state: torch.Tensor
    tokenized_prompt: torch.Tensor | None = None
    tokenized_prompt_mask: torch.Tensor | None = None
    token_ar_mask: torch.Tensor | None = None
    token_loss_mask: torch.Tensor | None = None


class FakeCache:
    def __init__(self) -> None:
        self.key_cache: list[torch.Tensor] = []
        self.value_cache: list[torch.Tensor] = []
        self._seen_tokens = 0


class FakeJointModel:
    def forward(self, **_: object) -> tuple[None, FakeCache]:
        cache = FakeCache()
        cache.key_cache = [torch.ones(1, 1, 2, 2, device="cuda")]
        cache.value_cache = [torch.ones(1, 1, 2, 2, device="cuda") * 2]
        cache._seen_tokens = 2
        return None, cache


class FakePi05(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.paligemma_with_expert = FakeJointModel()

    def _preprocess_observation(self, observation: FakeObservation, *, train: bool):
        assert not train
        return (
            list(observation.images.values()),
            list(observation.image_masks.values()),
            observation.tokenized_prompt,
            observation.tokenized_prompt_mask,
            observation.state,
        )

    def embed_prefix(self, images, image_masks, tokens, token_masks):
        del images, tokens, token_masks
        batch = image_masks[0].shape[0]
        embeddings = torch.ones(batch, 2, 4, device="cuda")
        pad = torch.ones(batch, 2, device="cuda", dtype=torch.bool)
        attention = torch.zeros(batch, 2, device="cuda", dtype=torch.bool)
        return embeddings, pad, attention

    @staticmethod
    def _prepare_attention_masks_4d(mask: torch.Tensor) -> torch.Tensor:
        return torch.where(mask[:, None], 0.0, -1e4)

    @staticmethod
    def denoise_step(state, prefix_pad_masks, past_key_values, x_t, timestep):
        del prefix_pad_masks, past_key_values
        return 0.25 * x_t + state[:, None, : x_t.shape[-1]] + timestep[:, None, None]


def test_flow_rotary_table_uses_live_prompt_dependent_positions() -> None:
    cosine = torch.arange(48, dtype=torch.bfloat16).reshape(12, 4)
    sine = cosine + 100
    module = _TableFlowRotaryEmbedding(cosine, sine)
    value = torch.empty(1, 3, 4, dtype=torch.bfloat16)

    first_cosine, first_sine = module(value, torch.tensor([[2, 3, 4]]))
    second_cosine, second_sine = module(value, torch.tensor([[7, 8, 9]]))

    assert torch.equal(first_cosine, cosine[torch.tensor([[2, 3, 4]])])
    assert torch.equal(first_sine, sine[torch.tensor([[2, 3, 4]])])
    assert torch.equal(second_cosine, cosine[torch.tensor([[7, 8, 9]])])
    assert torch.equal(second_sine, sine[torch.tensor([[7, 8, 9]])])
    assert not torch.equal(first_cosine, second_cosine)


def _observation(state_value: float = 0.25) -> FakeObservation:
    return FakeObservation(
        images={"base": torch.zeros(1, 2, 2, 3, device="cuda")},
        image_masks={"base": torch.ones(1, device="cuda", dtype=torch.bool)},
        state=torch.full((1, 4), state_value, device="cuda"),
        tokenized_prompt=torch.ones(1, 3, device="cuda", dtype=torch.int64),
        tokenized_prompt_mask=torch.ones(1, 3, device="cuda", dtype=torch.bool),
    )


def test_flow_only_masked_image_cache_compaction_preserves_valid_order() -> None:
    cache = FakeCache()
    values = torch.arange(8, dtype=torch.float32).reshape(1, 1, 8, 1)
    cache.key_cache = [values.clone()]
    cache.value_cache = [(values + 10).clone()]
    cache._seen_tokens = 8
    masks = torch.tensor([[True, True, True, True, False, False, True, True]])
    placeholders = (None, None, torch.zeros((1, 2, 4)))

    compact_masks, compact = _compact_masked_image_cache(
        cache, masks, placeholders
    )

    assert torch.equal(compact_masks, torch.ones((1, 6), dtype=torch.bool))
    assert torch.equal(
        compact.key_cache[0].flatten(), torch.tensor([0, 1, 2, 3, 6, 7], dtype=torch.float32)
    )
    assert torch.equal(
        compact.value_cache[0].flatten(),
        torch.tensor([10, 11, 12, 13, 16, 17], dtype=torch.float32),
    )
    assert compact._seen_tokens == 6

    restored_masks, restored = _restore_masked_image_cache_padding(
        compact, compact_masks, placeholders
    )
    assert torch.equal(
        restored_masks,
        torch.tensor([[True, True, True, True, False, False, True, True]]),
    )
    assert torch.equal(
        restored.key_cache[0].flatten(),
        torch.tensor([0, 1, 2, 3, 0, 0, 6, 7], dtype=torch.float32),
    )
    assert torch.equal(
        restored.value_cache[0].flatten(),
        torch.tensor([10, 11, 12, 13, 0, 0, 16, 17], dtype=torch.float32),
    )
    assert restored._seen_tokens == 8

    compact_with_short_language = FakeCache()
    compact_with_short_language.key_cache = [
        torch.tensor([0, 1, 2, 3, 6, 7], dtype=torch.float32).reshape(1, 1, 6, 1)
    ]
    compact_with_short_language.value_cache = [
        torch.tensor([10, 11, 12, 13, 16, 17], dtype=torch.float32).reshape(1, 1, 6, 1)
    ]
    compact_with_short_language._seen_tokens = 6
    longer_masks, longer = _restore_masked_image_cache_padding(
        compact_with_short_language,
        torch.ones((1, 6), dtype=torch.bool),
        placeholders,
        full_language_length=4,
    )
    assert torch.equal(
        longer_masks,
        torch.tensor([[True, True, True, True, False, False, True, True, False, False]]),
    )
    assert torch.equal(
        longer.key_cache[0].flatten(),
        torch.tensor([0, 1, 2, 3, 0, 0, 6, 7, 0, 0], dtype=torch.float32),
    )
    assert longer._seen_tokens == 10


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_batched_active_vision_preserves_camera_order_and_skips_override() -> None:
    class VisionBackend:
        def __init__(self) -> None:
            self.image_batches: list[int] = []

        def embed_image(self, images: torch.Tensor) -> torch.Tensor:
            self.image_batches.append(int(images.shape[0]))
            values = images.mean(dim=(1, 2, 3))
            return values[:, None, None].expand(-1, 2, 4).contiguous()

        @staticmethod
        def embed_language_tokens(tokens: torch.Tensor) -> torch.Tensor:
            return tokens.to(torch.float32)[..., None].expand(-1, -1, 4)

    class ParallelVisionModel:
        def __init__(self) -> None:
            self.paligemma_with_expert = VisionBackend()

        @staticmethod
        def _apply_checkpoint(function, *args):
            return function(*args)

    model = ParallelVisionModel()
    images = [
        torch.full((1, 3, 2, 2), value, device="cuda")
        for value in (1.0, 2.0, 3.0)
    ]
    masks = [
        torch.tensor([value], dtype=torch.bool, device="cuda")
        for value in (True, True, False)
    ]
    tokens = torch.tensor([[3, 4]], device="cuda")
    token_masks = torch.ones_like(tokens, dtype=torch.bool)
    placeholder = torch.zeros((1, 2, 4), device="cuda")
    streams = (torch.cuda.Stream(), torch.cuda.Stream())

    embeddings, pad_masks, attention_masks = _embed_prefix_parallel_vision(
        model,
        images,
        masks,
        tokens,
        token_masks,
        streams,
        (None, None, placeholder),
        batch_active_images=True,
    )
    torch.cuda.synchronize()

    assert model.paligemma_with_expert.image_batches == [2]
    torch.testing.assert_close(embeddings[:, 0:2], torch.ones((1, 2, 4), device="cuda"))
    torch.testing.assert_close(
        embeddings[:, 2:4], torch.full((1, 2, 4), 2.0, device="cuda")
    )
    torch.testing.assert_close(embeddings[:, 4:6], placeholder)
    assert torch.equal(
        pad_masks,
        torch.tensor([[True, True, True, True, False, False, True, True]], device="cuda"),
    )
    assert not bool(torch.any(attention_masks).item())

    compact, compact_masks, _ = _embed_prefix_parallel_vision(
        model,
        images,
        masks,
        tokens,
        token_masks,
        streams,
        (None, None, placeholder),
        batch_active_images=True,
        compact_overridden_images=True,
    )
    torch.cuda.synchronize()
    assert model.paligemma_with_expert.image_batches == [2, 2]
    assert tuple(compact.shape) == (1, 6, 4)
    assert torch.equal(compact_masks, torch.ones((1, 6), dtype=torch.bool, device="cuda"))
    torch.testing.assert_close(compact[:, :4], embeddings[:, :4])
    torch.testing.assert_close(compact[:, 4:], embeddings[:, 6:])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_unrolled_pi05_flow_matches_manual_euler() -> None:
    model = FakePi05()
    observation = _observation()
    noise = torch.full((1, 2, 4), 0.5, device="cuda")
    actual = sample_actions_unrolled(model, "cuda", observation, noise, num_steps=4)
    expected = noise
    for step in range(4):
        time = 1.0 - step / 4
        expected = expected - 0.25 * (0.25 * expected + 0.25 + time)
    torch.testing.assert_close(actual, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_captured_pi05_replay_updates_static_inputs_without_address_change() -> None:
    model = FakePi05()
    first_observation = _observation(0.25)
    first_noise = torch.full((1, 2, 4), 0.5, device="cuda")
    captured = CapturedPi05Inference(
        model, first_observation, first_noise, num_steps=4, warmup=1
    )
    first = captured.replay().clone()
    second_observation = _observation(0.75)
    second_noise = torch.full((1, 2, 4), -0.5, device="cuda")
    expected = sample_actions_unrolled(
        model, "cuda", second_observation, second_noise, num_steps=4
    )
    address = captured.output.data_ptr()
    second = captured.replay(second_observation, second_noise)
    torch.cuda.synchronize()
    assert second.data_ptr() == address
    assert not torch.equal(first, second)
    torch.testing.assert_close(second, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_split_capture_reuses_one_flow_graph_and_matches_eager() -> None:
    model = FakePi05()
    observation = _observation(0.5)
    noise = torch.full((1, 2, 4), 0.125, device="cuda")
    expected = sample_actions_unrolled(model, "cuda", observation, noise, num_steps=4)
    captured = CapturedPi05SplitInference(
        model, observation, noise, num_steps=4, warmup=1
    )
    actual = captured.replay()
    torch.cuda.synchronize()
    assert actual.data_ptr() == captured.output_address
    torch.testing.assert_close(actual, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_split_python_dispatch_fallback_matches_eager() -> None:
    model = FakePi05()
    observation = _observation(0.5)
    noise = torch.full((1, 2, 4), 0.125, device="cuda")
    expected = sample_actions_unrolled(model, "cuda", observation, noise, num_steps=4)
    captured = CapturedPi05SplitInference(
        model,
        observation,
        noise,
        num_steps=4,
        warmup=1,
        use_native_recurrent=False,
    )
    actual = captured.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(actual, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_dynamic_capture_dispatches_all_mixed_plans_with_static_output() -> None:
    model = FakePi05()
    observation = _observation(0.5)
    noise = torch.full((1, 2, 4), 0.125, device="cuda")
    expected = sample_actions_unrolled(model, "cuda", observation, noise, num_steps=4)
    captured = CapturedPi05DynamicInference(
        model,
        observation,
        noise,
        num_steps=4,
        warmup=1,
        activation_bits=(2, 4, 8),
        use_full_flow_graph=False,
    )
    address = captured.output_address
    for prefix_bits in (2, 4, 8):
        for flow_bits in (2, 4, 8):
            actual = captured.replay(PrecisionPlan(prefix_bits, flow_bits))
            torch.cuda.synchronize()
            assert actual.data_ptr() == address
            torch.testing.assert_close(actual, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_dynamic_capture_can_borrow_stable_input_buffers() -> None:
    model = FakePi05()
    observation = _observation(0.5)
    noise = torch.full((1, 2, 4), 0.125, device="cuda")
    captured = CapturedPi05DynamicInference(
        model,
        observation,
        noise,
        num_steps=4,
        warmup=1,
        activation_bits=(4, 8),
        use_full_flow_graph=False,
        borrow_input_buffers=True,
    )
    assert captured.borrow_input_buffers
    assert captured.observation is observation
    assert captured.noise.data_ptr() == noise.data_ptr()

    first = captured.replay(
        PrecisionPlan(4, 4), observation=observation, noise=noise
    ).clone()
    observation.state.add_(0.25)
    noise.add_(0.125)
    second = captured.replay(
        PrecisionPlan(4, 4), observation=observation, noise=noise
    ).clone()
    torch.cuda.synchronize()
    assert not torch.equal(first, second)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_flow_only_capture_copies_prefix_cache_and_matches_eager() -> None:
    model = FakePi05()
    observation = _observation(0.5)
    noise = torch.full((1, 2, 4), 0.125, device="cuda")
    expected = sample_actions_unrolled(model, "cuda", observation, noise, num_steps=4)
    captured = CapturedPi05FlowInference(
        model, observation, noise, num_steps=4, warmup=1
    )
    actual = captured.replay()
    torch.cuda.synchronize()
    assert actual.data_ptr() == captured.output_address
    torch.testing.assert_close(actual, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_two_graph_capture_uses_two_replays_and_matches_eager() -> None:
    model = FakePi05()
    observation = _observation(0.75)
    noise = torch.full((1, 2, 4), -0.125, device="cuda")
    expected = sample_actions_unrolled(model, "cuda", observation, noise, num_steps=4)
    captured = CapturedPi05TwoGraphInference(
        model, observation, noise, num_steps=4, warmup=1
    )
    actual = captured.replay()
    torch.cuda.synchronize()
    assert actual.data_ptr() == captured.output_address
    torch.testing.assert_close(actual, expected)
