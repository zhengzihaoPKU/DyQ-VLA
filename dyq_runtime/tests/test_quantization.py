import pytest
import torch

from dyq_runtime import (
    pack_int2,
    pack_int4,
    quantize_weight_w4,
    quantize_weight_w4_mse,
    quantize_weight_w4_mse_power_of_two,
    unpack_int2,
    unpack_int4,
    w4ax_linear,
)
from dyq_runtime.quantization import quantize_activation_per_token


@pytest.mark.parametrize("logical_k", [1, 2, 31, 32, 33])
def test_int4_round_trip(logical_k: int) -> None:
    generator = torch.Generator().manual_seed(17 + logical_k)
    values = torch.randint(-8, 8, (7, logical_k), dtype=torch.int8, generator=generator)
    assert torch.equal(unpack_int4(pack_int4(values), logical_k), values)


@pytest.mark.parametrize("logical_k", [1, 2, 3, 4, 31, 32, 33])
def test_int2_round_trip(logical_k: int) -> None:
    generator = torch.Generator().manual_seed(170 + logical_k)
    values = torch.randint(-1, 2, (7, logical_k), dtype=torch.int8, generator=generator)
    packed = pack_int2(values)
    assert packed.shape == (7, (logical_k + 3) // 4)
    assert torch.equal(unpack_int2(packed, logical_k), values)


def test_int2_encoding_is_frozen_low_field_first() -> None:
    values = torch.tensor([[-1, 0, 1, -1]], dtype=torch.int8)
    assert pack_int2(values).item() == 0b11010011
    assert torch.equal(unpack_int2(pack_int2(values), 4), values)


def test_int2_rejects_nonternary_values() -> None:
    with pytest.raises(ValueError, match="A2 values"):
        pack_int2(torch.tensor([[2]], dtype=torch.int8))


def test_w4_storage_is_single_packed_copy() -> None:
    weight = torch.randn(23, 31, generator=torch.Generator().manual_seed(4))
    packed = quantize_weight_w4(weight)
    assert packed.data.shape == (23, 16)
    assert packed.data.dtype == torch.uint8
    assert packed.storage_bytes == 23 * 16 + 23 * 2


def test_w4_mse_scale_search_never_increases_weight_error() -> None:
    generator = torch.Generator().manual_seed(404)
    weight = torch.randn(37, 129, generator=generator)
    weight[:, 17] *= 9.0
    rtn = quantize_weight_w4(weight, scale_dtype=torch.float32)
    searched = quantize_weight_w4_mse(weight, scale_dtype=torch.float32)
    rtn_error = torch.mean(torch.square(rtn.dequantized() - weight), dim=1)
    searched_error = torch.mean(torch.square(searched.dequantized() - weight), dim=1)
    assert torch.all(searched_error <= rtn_error + 1e-12)


def test_w4_power_of_two_scales_are_exactly_linear_in_bf16() -> None:
    generator = torch.Generator().manual_seed(405)
    weight = torch.randn(37, 129, generator=generator)
    packed = quantize_weight_w4_mse_power_of_two(
        weight, scale_dtype=torch.float32
    )
    exponent = torch.log2(packed.scale)
    assert torch.equal(exponent, torch.round(exponent))
    codes = packed.integer_weight()
    bf16_values = (codes.float() * packed.scale[:, None]).bfloat16()
    # W4 codes are exactly representable integers and powers of two only move
    # their exponent, so BF16 materialization introduces no operand error.
    torch.testing.assert_close(
        bf16_values.float(),
        codes.float() * packed.scale[:, None],
        atol=0,
        rtol=0,
    )


@pytest.mark.parametrize("bits", [2, 4, 8])
def test_integer_reference_matches_explicit_accumulator(bits: int) -> None:
    generator = torch.Generator().manual_seed(99 + bits)
    x = torch.randn(5, 17, generator=generator)
    weight = torch.randn(11, 17, generator=generator)
    packed = quantize_weight_w4(weight, scale_dtype=torch.float32)
    actual = w4ax_linear(x, packed, bits, output_dtype=torch.float32)
    qx, xscale = quantize_activation_per_token(x, bits)
    accumulator = qx.int() @ packed.integer_weight().int().t()
    expected = accumulator.float() * xscale[:, None] * packed.scale[None, :]
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_a16_matches_dequantized_weight() -> None:
    generator = torch.Generator().manual_seed(7)
    x = torch.randn(3, 15, generator=generator)
    weight = quantize_weight_w4(torch.randn(9, 15, generator=generator), scale_dtype=torch.float32)
    actual = w4ax_linear(x, weight, 16, output_dtype=torch.float32)
    expected = x @ weight.dequantized().t()
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)


def test_zero_rows_use_finite_scale() -> None:
    for bits in (2, 4, 8):
        qx, scale = quantize_activation_per_token(torch.zeros(2, 8), bits)
        assert torch.count_nonzero(qx) == 0
        assert torch.isfinite(scale).all()
        assert (scale > 0).all()
