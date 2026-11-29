from __future__ import annotations

import numpy as np
import pytest
import torch
from openpi_client import image_tools

from analysis1.libero_image_preprocess import resize_flipped_libero_camera


def _reference(image: np.ndarray) -> np.ndarray:
    flipped = np.ascontiguousarray(image[::-1, ::-1])
    return image_tools.convert_to_uint8(
        image_tools.resize_with_pad(flipped, 224, 224)
    )


def test_libero_camera_preprocess_is_elementwise_exact() -> None:
    rng = np.random.default_rng(20260805)
    for _ in range(32):
        image = rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)
        assert np.array_equal(resize_flipped_libero_camera(image), _reference(image))


def test_libero_camera_preprocess_rejects_wrong_contract() -> None:
    image = np.zeros((224, 224, 3), dtype=np.uint8)
    try:
        resize_flipped_libero_camera(image)
    except ValueError as error:
        assert "Expected uint8 LIBERO camera frame" in str(error)
    else:
        raise AssertionError("invalid fixed-shape camera input was accepted")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_raw_cuda_preprocess_is_bitwise_pillow_equivalent() -> None:
    from dyq_runtime import _C

    rng = np.random.default_rng(20260806)
    lut = torch.arange(256, dtype=torch.float32, device="cuda") / 255.0 * 2.0 - 1.0
    for _ in range(8):
        raw = rng.integers(0, 256, (2, 256, 256, 3), dtype=np.uint8)
        source = torch.from_numpy(raw).to("cuda")
        actual = torch.empty(
            (2, 224, 224, 3), dtype=torch.float32, device="cuda"
        ).permute(0, 3, 1, 2)
        _C.libero_raw_images_pillow_exact_to_f32_chw_out(
            source, lut, actual
        )
        expected_u8 = np.stack(
            [resize_flipped_libero_camera(image) for image in raw]
        )
        expected = (
            torch.from_numpy(expected_u8).to("cuda", dtype=torch.float32)
            .permute(0, 3, 1, 2)
            / 255.0 * 2.0 - 1.0
        )
        torch.cuda.synchronize()
        assert torch.equal(actual, expected)
