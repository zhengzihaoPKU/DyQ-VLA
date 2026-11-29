import numpy as np
import pytest
import torch

from dyq_runtime.libero_policy import (
    _FastLiberoOutputTransform,
    LiberoRuntimeTiming,
    _FastLiberoInputTransform,
    _assert_transform_equal,
)


def test_libero_runtime_timing_payload_is_explicit() -> None:
    payload = LiberoRuntimeTiming(3, 1, 2, 4, 5, 6, 10).payload()
    assert payload == {
        "input_transform_ms": 3.0,
        "input_transform_host_ms": 1.0,
        "input_tensor_upload_ms": 2.0,
        "prefix_gpu_ms": 4.0,
        "flow_gpu_ms": 5.0,
        "output_transform_ms": 6.0,
        "policy_total_ms": 10.0,
    }


def test_fast_libero_input_skips_identity_resize_and_caches_prompt() -> None:
    from openpi import transforms
    from openpi.models import model
    from openpi.policies.libero_policy import LiberoInputs

    class Tokenizer:
        calls = 0

        def tokenize(self, prompt, state):
            del state
            self.calls += 1
            return (
                np.asarray([len(prompt), 7], dtype=np.int32),
                np.asarray([True, True]),
            )

    tokenizer = Tokenizer()
    original = transforms.CompositeTransform(
        (
            LiberoInputs(model.ModelType.PI05),
            transforms.ResizeImages(224, 224),
            transforms.TokenizePrompt(tokenizer),
            transforms.PadStatesAndActions(32),
        )
    )
    fast = _FastLiberoInputTransform(original)
    observation = {
        "observation/image": np.arange(224 * 224 * 3, dtype=np.uint8).reshape(
            224, 224, 3
        ),
        "observation/wrist_image": np.zeros((224, 224, 3), dtype=np.uint8),
        "observation/state": np.arange(8, dtype=np.float32),
        "prompt": "pick object",
    }
    expected = original({key: value for key, value in observation.items()})
    first = fast(observation)
    second = fast(observation)
    _assert_transform_equal(expected, first)
    _assert_transform_equal(expected, second)
    assert fast.identity_resize_count == 2
    assert fast.token_cache_hits == 1
    assert fast.specialized_hits == 1
    # One generic reference call plus one cache fill; the second fast call is free.
    assert tokenizer.calls == 2


def test_fast_libero_specialization_matches_normalized_changing_state() -> None:
    from openpi import transforms
    from openpi.models import model
    from openpi.policies.libero_policy import LiberoInputs
    from openpi.shared.normalize import NormStats

    class Tokenizer:
        def tokenize(self, prompt, state):
            del prompt, state
            return np.asarray([1, 2], dtype=np.int32), np.asarray([True, True])

    stats = NormStats(
        mean=np.zeros(8, dtype=np.float32),
        std=np.ones(8, dtype=np.float32),
        q01=np.arange(8, dtype=np.float32) - 3.0,
        q99=np.arange(8, dtype=np.float32) + 5.0,
    )
    original = transforms.CompositeTransform(
        (
            LiberoInputs(model.ModelType.PI05),
            transforms.Normalize({"state": stats}, use_quantiles=True),
            transforms.ResizeImages(224, 224),
            transforms.TokenizePrompt(Tokenizer()),
            transforms.PadStatesAndActions(32),
        )
    )
    fast = _FastLiberoInputTransform(original)
    base = {
        "observation/image": np.full((224, 224, 3), 17, dtype=np.uint8),
        "observation/wrist_image": np.full((224, 224, 3), 29, dtype=np.uint8),
        "prompt": "move",
    }
    first = {
        **base,
        "observation/state": np.linspace(-2, 2, 8, dtype=np.float32),
    }
    second = {
        **base,
        "observation/state": np.linspace(3, -1, 8, dtype=np.float32),
    }
    _assert_transform_equal(original(dict(first)), fast(first))
    expected = original(dict(second))
    actual = fast(second)
    _assert_transform_equal(expected, actual)
    assert fast.specialized_hits == 1


@pytest.mark.parametrize("use_quantiles", [False, True])
def test_fast_libero_output_matches_generic_transform(
    use_quantiles: bool,
) -> None:
    from openpi import transforms
    from openpi.policies.libero_policy import LiberoOutputs
    from openpi.shared.normalize import NormStats

    stats = NormStats(
        mean=np.linspace(-0.5, 0.5, 32, dtype=np.float32),
        std=np.linspace(0.25, 1.25, 32, dtype=np.float32),
        q01=np.linspace(-2.0, -0.25, 32, dtype=np.float32),
        q99=np.linspace(0.5, 3.0, 32, dtype=np.float32),
    )
    original = transforms.CompositeTransform(
        (
            transforms.Unnormalize(
                {"actions": stats}, use_quantiles=use_quantiles
            ),
            LiberoOutputs(),
        )
    )
    fast = _FastLiberoOutputTransform(original)
    rng = np.random.default_rng(20260807)
    normalized = rng.standard_normal((10, 32)).astype(np.float32)
    expected = original(
        {
            "state": np.zeros(32, dtype=np.float32),
            "actions": normalized.copy(),
        }
    )
    actual = fast(normalized)
    _assert_transform_equal(np.asarray(expected["actions"]), actual)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("channels_last", [False, True])
def test_fused_libero_image_preprocess_is_bitwise_eager_equivalent(
    channels_last: bool,
) -> None:
    from dyq_runtime import _C

    source = torch.randint(
        0, 256, (3, 224, 224, 3), dtype=torch.uint8, device="cuda"
    )
    lut = torch.arange(256, dtype=torch.float32, device="cuda") / 255.0 * 2.0 - 1.0
    if channels_last:
        actual = torch.empty(
            (3, 224, 224, 3), dtype=torch.float32, device="cuda"
        ).permute(0, 3, 1, 2)
    else:
        actual = torch.empty(
            (3, 3, 224, 224), dtype=torch.float32, device="cuda"
        )
    _C.libero_images_u8_hwc_to_f32_chw_out(source, lut, actual)
    expected = source.to(torch.float32).permute(0, 3, 1, 2) / 255.0 * 2.0 - 1.0
    torch.cuda.synchronize()
    assert torch.equal(actual, expected)
    assert actual.stride() == (
        expected.stride()
        if channels_last
        else (3 * 224 * 224, 224 * 224, 224, 1)
    )
