import os

import pytest
import torch

import dyq_runtime
from dyq_runtime.gpu_guard import snapshot_gpu
from dyq_runtime.quantization import (
    nearest_power_of_two_scale,
    quantize_activation_per_token,
)


pytestmark = pytest.mark.skipif(
    dyq_runtime._C is None or not torch.cuda.is_available(),
    reason="native SM80 extension is not installed",
)


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize(
    "shape", [(10, 1024), (10, 4096), (544, 2048), (968, 16384)]
)
def test_fused_power_of_two_quantization_matches_tensor_reference(
    bits: int, shape: tuple[int, int]
) -> None:
    generator = torch.Generator(device="cuda").manual_seed(
        20260811 + bits * 100_000 + shape[0] + shape[1]
    )
    source = (
        torch.randn(shape, device="cuda", generator=generator) / 5
    ).bfloat16()
    qmax = (1 << (bits - 1)) - 1
    expected_scale = nearest_power_of_two_scale(
        source.float().abs().amax(dim=-1).clamp_min(1e-8) / qmax
    )
    expected_codes = (
        torch.round(source.float() / expected_scale[:, None])
        .clamp(-qmax, qmax)
        .to(torch.int8)
    )
    if bits == 4:
        output = torch.empty(
            shape[0], shape[1] // 2, device="cuda", dtype=torch.uint8
        )
    else:
        output = torch.empty(shape, device="cuda", dtype=torch.int8)
    actual_scale = torch.empty(shape[0], device="cuda", dtype=torch.float32)

    dyq_runtime._C.quantize_pow2_signed_warp_out(
        source, output, actual_scale, bits, 256
    )
    actual_codes = (
        dyq_runtime._C.unpack_int4(output, shape[1]) if bits == 4 else output
    )
    torch.cuda.synchronize()

    assert torch.equal(actual_scale, expected_scale)
    assert torch.equal(actual_codes, expected_codes)


@pytest.mark.parametrize(
    "shape", [(10, 1024), (10, 4096), (968, 2048), (968, 16384)]
)
def test_native_quantvla_pointwise_transforms_are_exact(
    shape: tuple[int, int]
) -> None:
    generator = torch.Generator(device="cuda").manual_seed(
        20260812 + shape[0] + shape[1]
    )
    source = (
        torch.randn(shape, device="cuda", generator=generator) / 7
    ).bfloat16()
    smooth = (
        torch.rand(shape[1], device="cuda", generator=generator) + 0.5
    ).bfloat16()
    permutation = torch.randperm(
        shape[1], device="cuda", generator=generator, dtype=torch.int64
    )

    divided = torch.empty_like(source)
    permuted = torch.empty_like(source)
    dyq_runtime._C.smooth_divide_bf16_out(source, smooth, divided)
    dyq_runtime._C.permute_bf16_i32_out(
        source, permutation.int(), permuted
    )
    torch.cuda.synchronize()

    assert torch.equal(divided, source / smooth)
    assert torch.equal(permuted, source.index_select(-1, permutation))


@pytest.mark.parametrize("shape", [(10, 1024), (544, 2048), (544, 16384)])
def test_fused_quantvla_permute_rotate32_matches_bf16_reference(
    shape: tuple[int, int]
) -> None:
    generator = torch.Generator(device="cuda").manual_seed(
        20260813 + shape[0] + shape[1]
    )
    source = torch.randn(
        shape, device="cuda", generator=generator, dtype=torch.bfloat16
    )
    permutation = torch.randperm(
        shape[1], device="cuda", generator=generator, dtype=torch.int64
    )
    rotation, _ = torch.linalg.qr(
        torch.randn(
            32, 32, device="cuda", generator=generator, dtype=torch.float32
        )
    )
    rotation = rotation.to(torch.bfloat16).contiguous()
    expected = (
        source.index_select(-1, permutation)
        .reshape(-1, 32)
        .matmul(rotation)
        .reshape(shape)
    )
    actual = torch.empty_like(source)
    dyq_runtime._C.permute_rotate32_bf16_out(
        source, permutation.to(torch.int32), rotation, actual
    )
    torch.cuda.synchronize()
    torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)

    expected_r1 = source.reshape(-1, 32).matmul(rotation).reshape(shape)
    dyq_runtime._C.rotate32_bf16_out(source, rotation, actual)
    torch.cuda.synchronize()
    assert torch.equal(actual, expected_r1)


@pytest.mark.parametrize("rows,columns", [(10, 4096), (968, 16384)])
def test_fused_gate_up_product_smoothing_is_exact(
    rows: int, columns: int
) -> None:
    generator = torch.Generator(device="cuda").manual_seed(
        20260813 + rows + columns
    )
    gate_up = (
        torch.randn(
            rows, 2 * columns, device="cuda", generator=generator
        )
        / 8
    ).bfloat16()
    smooth = (
        torch.rand(columns, device="cuda", generator=generator) + 0.5
    ).bfloat16()
    product = torch.empty(
        rows, columns, device="cuda", dtype=torch.bfloat16
    )
    expected_product = torch.empty_like(product)
    actual = torch.empty_like(product)
    dyq_runtime._C.gate_up_product_bf16_out(
        gate_up, expected_product, True
    )
    dyq_runtime._C.gate_up_product_smooth_bf16_out(
        gate_up, smooth, actual, True
    )
    torch.cuda.synchronize()

    assert torch.equal(actual, expected_product / smooth)


@pytest.mark.parametrize("rows,columns", [(10, 4096), (544, 4096)])
def test_separate_gate_up_product_matches_existing_exact_boundary(
    rows: int, columns: int
) -> None:
    generator = torch.Generator(device="cuda").manual_seed(
        20260814 + rows + columns
    )
    gate = (
        torch.randn(rows, columns, device="cuda", generator=generator) / 8
    ).bfloat16()
    up = (
        torch.randn(rows, columns, device="cuda", generator=generator) / 8
    ).bfloat16()
    gate_up = torch.cat((gate, up), dim=-1)
    expected = torch.empty_like(gate)
    actual = torch.empty_like(gate)
    dyq_runtime._C.gate_up_product_bf16_out(gate_up, expected, False)
    dyq_runtime._C.gate_up_product_separate_bf16_out(gate, up, actual)
    torch.cuda.synchronize()

    assert torch.equal(actual, expected)


def test_separate_gate_up_product_accepts_zero_copy_flow_view() -> None:
    generator = torch.Generator(device="cuda").manual_seed(20260814)
    gate = (
        torch.randn(1, 10, 4096, device="cuda", generator=generator) / 8
    ).bfloat16()
    up = (
        torch.randn(1, 10, 4096, device="cuda", generator=generator) / 8
    ).bfloat16()
    product = torch.empty_like(gate)
    expected = torch.empty_like(gate)
    gate_up = torch.cat((gate, up), dim=-1).reshape(10, 8192)
    dyq_runtime._C.gate_up_product_bf16_out(
        gate_up, expected.reshape(10, 4096), False
    )
    dyq_runtime._C.gate_up_product_separate_bf16_out(
        gate.reshape(10, 4096),
        up.reshape(10, 4096),
        product.reshape(10, 4096),
    )
    torch.cuda.synchronize()

    assert torch.equal(product, expected)


def test_bf16_gated_residual_preserves_two_visible_rounding_boundaries() -> None:
    generator = torch.Generator(device="cuda").manual_seed(20260814)
    projected = torch.randn(
        10, 1024, device="cuda", dtype=torch.bfloat16, generator=generator
    )
    residual = torch.randn(
        10, 1024, device="cuda", dtype=torch.bfloat16, generator=generator
    )
    gate = torch.randn(
        1024, device="cuda", dtype=torch.bfloat16, generator=generator
    )
    expected = residual + projected * gate
    actual = torch.empty_like(projected)
    dyq_runtime._C.bf16_gated_residual_out(
        projected, residual, gate, actual
    )
    torch.cuda.synchronize()

    assert torch.equal(actual, expected)


@pytest.mark.parametrize("columns", [1024, 4096])
def test_fused_flow_gate_up_product_smooth_r1_is_exact(columns: int) -> None:
    generator = torch.Generator(device="cuda").manual_seed(
        20260814 + columns
    )
    gate_up = (
        torch.randn(
            10, 2 * columns, device="cuda", generator=generator
        )
        / 8
    ).bfloat16()
    smooth = (
        torch.rand(columns, device="cuda", generator=generator) + 0.5
    ).bfloat16()
    rotation, _ = torch.linalg.qr(
        torch.randn(
            32, 32, device="cuda", generator=generator, dtype=torch.float32
        )
    )
    rotation = rotation.to(torch.bfloat16).contiguous()
    product = torch.empty(
        10, columns, device="cuda", dtype=torch.bfloat16
    )
    smoothed = torch.empty_like(product)
    expected = torch.empty_like(product)
    actual = torch.empty_like(product)
    actual_permuted = torch.empty_like(product)
    permutation = torch.randperm(
        columns, device="cuda", generator=generator, dtype=torch.int32
    )
    inverse = torch.empty_like(permutation)
    inverse[permutation.long()] = torch.arange(
        columns, device="cuda", dtype=torch.int32
    )
    dyq_runtime._C.gate_up_product_bf16_out(gate_up, product, True)
    dyq_runtime._C.smooth_divide_bf16_out(product, smooth, smoothed)
    torch.mm(
        smoothed.reshape(-1, 32),
        rotation,
        out=expected.reshape(-1, 32),
    )
    dyq_runtime._C.gate_up_product_smooth_rotate32_bf16_out(
        gate_up, smooth, rotation, actual
    )
    dyq_runtime._C.gate_up_product_smooth_rotate32_permute_bf16_out(
        gate_up, smooth, rotation, inverse, actual_permuted
    )
    torch.cuda.synchronize()

    assert torch.equal(actual, expected)
    assert torch.equal(actual_permuted, expected[:, permutation.long()])


@pytest.mark.parametrize("columns", [1024, 4096])
def test_fused_flow_permute_r2_pow2_a4_is_bit_exact(columns: int) -> None:
    generator = torch.Generator(device="cuda").manual_seed(
        20260815 + columns
    )
    source = torch.randn(
        10, columns, device="cuda", generator=generator,
        dtype=torch.bfloat16,
    )
    permutation = torch.randperm(
        columns, device="cuda", generator=generator, dtype=torch.int32
    )
    rotation, _ = torch.linalg.qr(
        torch.randn(
            32, 32, device="cuda", generator=generator,
            dtype=torch.float32,
        )
    )
    rotation = rotation.to(torch.bfloat16).contiguous()
    transformed = torch.empty_like(source)
    expected = torch.empty(
        10, columns // 2, device="cuda", dtype=torch.uint8
    )
    expected_scale = torch.empty(10, device="cuda", dtype=torch.float32)
    actual = torch.empty_like(expected)
    actual_scale = torch.empty_like(expected_scale)
    dyq_runtime._C.permute_rotate32_bf16_out(
        source, permutation, rotation, transformed
    )
    dyq_runtime._C.quantize_pow2_signed_warp_out(
        transformed, expected, expected_scale, 4, 256
    )
    dyq_runtime._C.permute_rotate32_quantize_pow2_int4_out(
        source, permutation, rotation, actual, actual_scale
    )
    torch.cuda.synchronize()

    assert torch.equal(actual, expected)
    assert torch.equal(actual_scale, expected_scale)


@pytest.mark.parametrize("columns", [1024, 2048])
def test_fused_prefix_permute_r2_sparse_a2_is_bit_exact(columns: int) -> None:
    rows = 32
    generator = torch.Generator(device="cuda").manual_seed(
        20260819 + columns
    )
    source = torch.randn(
        rows, columns, device="cuda", generator=generator,
        dtype=torch.bfloat16,
    )
    permutation = torch.randperm(
        columns, device="cuda", generator=generator, dtype=torch.int32
    )
    rotation, _ = torch.linalg.qr(torch.randn(
        32, 32, device="cuda", generator=generator, dtype=torch.float32,
    ))
    rotation = rotation.to(torch.bfloat16).contiguous()
    transformed = torch.empty_like(source)
    expected = torch.empty(
        rows, columns // 4, device="cuda", dtype=torch.uint8
    )
    expected_scale = torch.empty(rows, device="cuda", dtype=torch.float32)
    expected_metadata = torch.empty(
        rows * (columns // 64), device="cuda", dtype=torch.int32
    )
    actual = torch.empty_like(expected)
    actual_scale = torch.empty_like(expected_scale)
    actual_metadata = torch.empty_like(expected_metadata)

    dyq_runtime._C.permute_rotate32_bf16_out(
        source, permutation, rotation, transformed
    )
    dyq_runtime._C.quantize_pack_sparse_int2_out(
        transformed, expected, expected_scale, expected_metadata
    )
    dyq_runtime._C.permute_rotate32_quantize_sparse_int2_out(
        source, permutation, rotation,
        actual, actual_scale, actual_metadata,
    )
    torch.cuda.synchronize()

    assert torch.equal(actual, expected)
    assert torch.equal(actual_scale, expected_scale)
    assert torch.equal(actual_metadata, expected_metadata)


@pytest.mark.parametrize("axes", [3, 6])
def test_fused_flow_r2_pow2_a4_rotation_projection_is_exact(axes: int) -> None:
    generator = torch.Generator(device="cuda").manual_seed(20260831)
    source = torch.randn(
        10, 4096, device="cuda", generator=generator,
        dtype=torch.bfloat16,
    )
    rotation, _ = torch.linalg.qr(torch.randn(
        32, 32, device="cuda", generator=generator, dtype=torch.float32,
    ))
    rotation = rotation.to(torch.bfloat16).contiguous()
    projection = (
        0.01 * torch.randn(
            10, axes, 4096, device="cuda", generator=generator,
            dtype=torch.float32,
        )
    ).contiguous()

    expected_values = torch.empty(
        10, 2048, device="cuda", dtype=torch.uint8
    )
    expected_scale = torch.empty(10, device="cuda", dtype=torch.float32)
    actual_values = torch.empty_like(expected_values)
    actual_scale = torch.empty_like(expected_scale)
    actual_projection = torch.empty(
        5, axes, device="cuda", dtype=torch.float32
    )

    dyq_runtime._C.rotate32_quantize_pow2_int4_out(
        source, rotation, expected_values, expected_scale
    )
    dyq_runtime._C.rotate32_quantize_pow2_int4_project_out(
        source, rotation, actual_values, actual_scale,
        projection, actual_projection,
    )

    transformed = torch.empty_like(source)
    expanded = torch.empty_like(source, dtype=torch.int8)
    dyq_runtime._C.rotate32_bf16_out(source, rotation, transformed)
    dyq_runtime._C.unpack_int4_signed_out(expected_values, expanded)
    expected_projection = torch.einsum(
        "ti,toi->to",
        expanded[:5].float() * expected_scale[:5, None]
        - transformed[:5].float(),
        projection[:5],
    )
    torch.cuda.synchronize()

    assert torch.equal(actual_values, expected_values)
    assert torch.equal(actual_scale, expected_scale)
    torch.testing.assert_close(
        actual_projection, expected_projection, atol=1e-6, rtol=1e-5
    )


@pytest.mark.parametrize("columns", [1024, 2048])
def test_fused_prefix_permute_r2_pow2_a8_is_bit_exact(columns: int) -> None:
    generator = torch.Generator(device="cuda").manual_seed(
        20260817 + columns
    )
    source = torch.randn(
        10, columns, device="cuda", generator=generator,
        dtype=torch.bfloat16,
    )
    permutation = torch.randperm(
        columns, device="cuda", generator=generator, dtype=torch.int32
    )
    rotation, _ = torch.linalg.qr(torch.randn(
        32, 32, device="cuda", generator=generator, dtype=torch.float32,
    ))
    rotation = rotation.to(torch.bfloat16).contiguous()
    transformed = torch.empty_like(source)
    expected = torch.empty_like(source, dtype=torch.int8)
    expected_scale = torch.empty(10, device="cuda", dtype=torch.float32)
    actual = torch.empty_like(expected)
    actual_scale = torch.empty_like(expected_scale)
    dyq_runtime._C.permute_rotate32_bf16_out(
        source, permutation, rotation, transformed
    )
    dyq_runtime._C.quantize_pow2_signed_warp_out(
        transformed, expected, expected_scale, 8, 256
    )
    dyq_runtime._C.permute_rotate32_quantize_pow2_int8_out(
        source, permutation, rotation, actual, actual_scale
    )
    torch.cuda.synchronize()

    assert torch.equal(actual, expected)
    assert torch.equal(actual_scale, expected_scale)


def test_fused_prefix_down_r2_pow2_dual_a8_is_bit_exact() -> None:
    rows, columns = 4, 16384
    generator = torch.Generator(device="cuda").manual_seed(20260818)
    source = torch.randn(
        rows, columns, device="cuda", generator=generator,
        dtype=torch.bfloat16,
    )
    permutation = torch.randperm(
        columns, device="cuda", generator=generator, dtype=torch.int32
    )
    rotation, _ = torch.linalg.qr(torch.randn(
        32, 32, device="cuda", generator=generator, dtype=torch.float32,
    ))
    rotation = rotation.to(torch.bfloat16).contiguous()
    transformed = torch.empty_like(source)
    expected_low = torch.empty(
        rows, columns // 2, device="cuda", dtype=torch.uint8
    )
    expected_high = torch.empty_like(expected_low)
    expected_scale = torch.empty(rows, device="cuda", dtype=torch.float32)
    actual_low = torch.empty_like(expected_low)
    actual_high = torch.empty_like(expected_high)
    actual_scale = torch.empty_like(expected_scale)
    dyq_runtime._C.permute_rotate32_bf16_out(
        source, permutation, rotation, transformed
    )
    dyq_runtime._C.quantize_pow2_int8_dual_int4_out(
        transformed, expected_low, expected_high, expected_scale
    )
    dyq_runtime._C.permute_rotate32_quantize_pow2_dual_int4_out(
        source, permutation, rotation,
        actual_low, actual_high, actual_scale,
    )
    torch.cuda.synchronize()

    assert torch.equal(actual_low, expected_low)
    assert torch.equal(actual_high, expected_high)
    assert torch.equal(actual_scale, expected_scale)


@pytest.mark.parametrize("columns", [1024, 2048])
def test_fused_flow_adarms_smooth_r1_is_bit_exact(columns: int) -> None:
    generator = torch.Generator(device="cuda").manual_seed(
        20260816 + columns
    )
    source = torch.randn(
        10, columns, device="cuda", generator=generator,
        dtype=torch.bfloat16,
    )
    modulation_scale = torch.randn(
        columns, device="cuda", generator=generator, dtype=torch.float32
    ) / 20
    modulation_shift = torch.randn(
        columns, device="cuda", generator=generator, dtype=torch.float32
    ) / 20
    smooth = (
        torch.rand(columns, device="cuda", generator=generator) + 0.5
    ).bfloat16()
    rotation, _ = torch.linalg.qr(
        torch.randn(
            32, 32, device="cuda", generator=generator,
            dtype=torch.float32,
        )
    )
    rotation = rotation.to(torch.bfloat16).contiguous()
    smoothed = torch.empty_like(source)
    expected = torch.empty_like(source)
    expected_inverse = torch.empty(10, device="cuda", dtype=torch.float32)
    actual = torch.empty_like(source)
    actual_inverse = torch.empty_like(expected_inverse)
    actual_permuted = torch.empty_like(source)
    permuted_inverse = torch.empty_like(expected_inverse)
    permutation = torch.randperm(
        columns, device="cuda", generator=generator, dtype=torch.int32
    )
    inverse_permutation = torch.empty_like(permutation)
    inverse_permutation[permutation.long()] = torch.arange(
        columns, device="cuda", dtype=torch.int32
    )
    dyq_runtime._C.adarms_smooth_bf16_out(
        source, modulation_scale, modulation_shift, smooth, 1e-6,
        expected_inverse, smoothed,
    )
    torch.mm(
        smoothed.reshape(-1, 32), rotation,
        out=expected.reshape(-1, 32),
    )
    dyq_runtime._C.adarms_smooth_rotate32_bf16_out(
        source, modulation_scale, modulation_shift, smooth, rotation, 1e-6,
        actual_inverse, actual,
    )
    dyq_runtime._C.adarms_smooth_rotate32_permute_bf16_out(
        source, modulation_scale, modulation_shift, smooth, rotation,
        inverse_permutation, 1e-6, permuted_inverse, actual_permuted,
    )
    torch.cuda.synchronize()

    assert torch.equal(actual_inverse, expected_inverse)
    assert torch.equal(actual, expected)
    assert torch.equal(permuted_inverse, expected_inverse)
    assert torch.equal(actual_permuted, expected[:, permutation.long()])


@pytest.mark.parametrize("rows,columns", [(10, 1024), (968, 2048)])
def test_fused_rmsnorm_smoothing_is_exact(
    rows: int, columns: int
) -> None:
    generator = torch.Generator(device="cuda").manual_seed(
        20260814 + rows + columns
    )
    source = (
        torch.randn(rows, columns, device="cuda", generator=generator) / 8
    ).bfloat16()
    weight = (
        torch.randn(columns, device="cuda", generator=generator) / 32
    ).bfloat16()
    smooth = (
        torch.rand(columns, device="cuda", generator=generator) + 0.5
    ).bfloat16()
    inverse = torch.empty(rows, device="cuda", dtype=torch.float32)
    reference_inverse = torch.empty_like(inverse)
    normalized = torch.empty_like(source)
    actual = torch.empty_like(source)
    dyq_runtime._C.rmsnorm_bf16_out(
        source, weight, 1e-6, reference_inverse, normalized
    )
    dyq_runtime._C.rmsnorm_smooth_bf16_out(
        source, weight, smooth, 1e-6, inverse, actual
    )
    torch.cuda.synchronize()

    assert torch.equal(inverse, reference_inverse)
    assert torch.equal(actual, normalized / smooth)


@pytest.mark.parametrize("logical_k", [1, 2, 3, 4, 31, 32, 33, 1024])
def test_native_int2_pack_roundtrip(logical_k: int) -> None:
    generator = torch.Generator(device="cuda").manual_seed(200 + logical_k)
    values = torch.randint(
        -1,
        2,
        (3, logical_k),
        device="cuda",
        dtype=torch.int8,
        generator=generator,
    )
    packed = dyq_runtime._C.pack_int2(values)
    restored = dyq_runtime._C.unpack_int2(packed, logical_k)
    assert packed.shape == (3, (logical_k + 3) // 4)
    assert torch.equal(restored, values)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("shape", [(10, 1024), (17, 2048)])
def test_native_int2_quantization_matches_reference(
    dtype: torch.dtype, shape: tuple[int, int]
) -> None:
    generator = torch.Generator(device="cuda").manual_seed(2000 + shape[0])
    input = torch.randn(
        shape, device="cuda", dtype=dtype, generator=generator
    )
    expected_values, expected_scale = quantize_activation_per_token(input, 2)
    packed, scale = dyq_runtime._C.quantize_pack_int2(input)
    actual = dyq_runtime._C.unpack_int2(packed, shape[1])
    assert torch.equal(actual, expected_values)
    assert torch.equal(scale, expected_scale.reshape(-1))


@pytest.mark.parametrize("logical_k", [64, 1024, 2048, 4096])
def test_native_int2_expansion_matches_canonical_int4(logical_k: int) -> None:
    generator = torch.Generator(device="cuda").manual_seed(4000 + logical_k)
    values = torch.randint(
        -1,
        2,
        (10, logical_k),
        device="cuda",
        dtype=torch.int8,
        generator=generator,
    )
    packed2 = dyq_runtime._C.pack_int2(values)
    actual = torch.empty(
        10, logical_k // 2, device="cuda", dtype=torch.uint8
    )
    dyq_runtime._C.expand_int2_to_int4_out(packed2, actual, logical_k)
    expected = dyq_runtime._C.pack_int4(values)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("m,k", [(10, 1024), (968, 1024)])
def test_sparse_int2_quantization_obeys_ampere_4_of_8(
    m: int, k: int
) -> None:
    generator = torch.Generator(device="cuda").manual_seed(5100 + m)
    source = torch.randn(
        m, k, device="cuda", dtype=torch.bfloat16, generator=generator
    )
    dense_values, dense_scale = quantize_activation_per_token(source, 2)
    packed, scale, metadata = dyq_runtime._C.quantize_pack_sparse_int2(source)
    restored = dyq_runtime._C.unpack_sparse_int2(packed, metadata, m, k)
    padded_m = (m + 31) // 32 * 32

    assert packed.shape == (padded_m, k // 4)
    assert scale.shape == (padded_m,)
    assert metadata.numel() == padded_m * (k // 64)
    assert torch.equal(scale[:m], dense_scale.reshape(-1))
    assert restored.min().item() >= -1 and restored.max().item() <= 1

    dense_groups = dense_values.reshape(m, k // 8, 4, 2)
    sparse_groups = restored.reshape(m, k // 8, 4, 2)
    dense_active_pairs = dense_groups.ne(0).any(dim=-1).sum(dim=-1)
    sparse_active_pairs = sparse_groups.ne(0).any(dim=-1).sum(dim=-1)
    assert sparse_active_pairs.max().item() <= 2
    exactly_representable = dense_active_pairs <= 2
    assert torch.equal(
        sparse_groups[exactly_representable],
        dense_groups[exactly_representable],
    )


def test_sparse_w4a2_matches_decompressed_integer_reference() -> None:
    m, n, k = 10, 128, 1024
    generator = torch.Generator(device="cuda").manual_seed(6200)
    source = torch.randn(
        m, k, device="cuda", dtype=torch.bfloat16, generator=generator
    )
    qweight = torch.randint(
        -7, 8, (n, k), device="cuda", dtype=torch.int8, generator=generator
    )
    packed, input_scale, metadata = (
        dyq_runtime._C.quantize_pack_sparse_int2(source)
    )
    restored = dyq_runtime._C.unpack_sparse_int2(packed, metadata, m, k)
    packed_weight = dyq_runtime._C.pack_int4(qweight)
    weight_scale = torch.rand(
        n, device="cuda", dtype=torch.float32, generator=generator
    )
    output = torch.empty(
        packed.size(0), n, device="cuda", dtype=torch.bfloat16
    )
    dyq_runtime._C.cutlass_sparse_w4a2_scaled_out(
        packed,
        input_scale,
        metadata,
        packed_weight,
        weight_scale,
        output,
        k,
    )
    expected = (
        (restored.cpu().int() @ qweight.cpu().int().t()).float()
        * input_scale[:m].cpu()[:, None]
        * weight_scale.cpu()[None, :]
    ).bfloat16()
    assert torch.equal(output[:m].cpu(), expected)
    assert torch.count_nonzero(output[m:]).item() == 0


def test_warp_sparse_w4a2_m16_is_bit_exact_to_m32_reference() -> None:
    m, n, k = 10, 1024, 2048
    generator = torch.Generator(device="cuda").manual_seed(20260814)
    source = torch.randn(
        m, k, device="cuda", dtype=torch.bfloat16, generator=generator
    )
    qweight = torch.randint(
        -7, 8, (n, k), device="cuda", dtype=torch.int8, generator=generator
    )
    packed_weight = dyq_runtime._C.pack_int4(qweight)
    weight_scale = torch.rand(
        n, device="cuda", dtype=torch.float32, generator=generator
    )

    packed_m32, scale_m32, metadata_m32 = (
        dyq_runtime._C.quantize_pack_sparse_int2(source)
    )
    expected = torch.empty(32, n, device="cuda", dtype=torch.bfloat16)
    dyq_runtime._C.cutlass_sparse_w4a2_scaled_out(
        packed_m32, scale_m32, metadata_m32,
        packed_weight, weight_scale, expected, k,
    )

    packed_m16 = torch.empty(16, k // 4, device="cuda", dtype=torch.uint8)
    scale_m16 = torch.empty(16, device="cuda", dtype=torch.float32)
    metadata_m16 = torch.empty(
        16 * (k // 64), device="cuda", dtype=torch.int32
    )
    dyq_runtime._C.quantize_pack_sparse_int2_m16_out(
        source, packed_m16, scale_m16, metadata_m16
    )
    actual = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
    dyq_runtime._C.warp_w4a2_m16_scaled_out(
        packed_m16, scale_m16, metadata_m16,
        packed_weight, weight_scale, actual, m, k,
    )
    torch.cuda.synchronize()

    assert torch.equal(scale_m16[:m], scale_m32[:m])
    assert torch.equal(actual, expected[:m])


@pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("rows", [10, 544])
def test_fused_rmsnorm_sparse_a2_matches_materialized_reference(
    rows: int, weight_dtype: torch.dtype
) -> None:
    torch.manual_seed(20260811 + rows)
    columns = 2048
    epsilon = 1e-6
    value = (torch.randn(rows, columns, device="cuda") / 8).bfloat16()
    weight = (torch.randn(columns, device="cuda") / 32).to(weight_dtype)
    padded_rows = (rows + 31) // 32 * 32
    metadata_rows = padded_rows
    inverse = torch.empty(rows, device="cuda", dtype=torch.float32)
    packed = torch.empty(
        padded_rows, columns // 4, device="cuda", dtype=torch.uint8
    )
    scale = torch.empty(padded_rows, device="cuda", dtype=torch.float32)
    metadata = torch.empty(
        metadata_rows * (columns // 64), device="cuda", dtype=torch.int32
    )

    dyq_runtime._C.rmsnorm_quantize_pack_sparse_int2_out(
        value, weight, epsilon, inverse, packed, scale, metadata
    )
    normalized = (
        value
        * torch.rsqrt(
            torch.mean(torch.square(value.float()), dim=-1, keepdim=True)
            + epsilon
        )
        * (1.0 + weight.float())
    ).bfloat16()
    expected_packed, expected_scale, expected_metadata = (
        dyq_runtime._C.quantize_pack_sparse_int2(normalized)
    )
    expected_inverse = torch.rsqrt(
        torch.mean(torch.square(value.float()), dim=-1) + epsilon
    )
    torch.cuda.synchronize()

    # The fused kernel is required to reproduce the model-visible packed A2
    # operand exactly. Its diagnostic FP32 inverse uses a different reduction
    # tree and may differ below one FP32 ulp.
    torch.testing.assert_close(
        inverse, expected_inverse, atol=1e-6, rtol=1e-6
    )
    assert torch.equal(packed, expected_packed)
    assert torch.equal(scale, expected_scale)
    # Metadata rows beyond the physical M16 carrier are intentionally unused.
    # Compare the decoded logical operand instead of uninitialized padding
    # bytes outside the logical rows in the interleaved metadata allocation.
    actual_decoded = dyq_runtime._C.unpack_sparse_int2(
        packed, metadata, rows, columns
    )
    expected_decoded = dyq_runtime._C.unpack_sparse_int2(
        expected_packed, expected_metadata, rows, columns
    )
    assert torch.equal(actual_decoded, expected_decoded)


@pytest.mark.parametrize("m,k", [(10, 1024), (968, 2048)])
@pytest.mark.parametrize("seed", [0, 1, 7])
def test_native_rms_inverse_matches_aten_bit_exact(
    m: int, k: int, seed: int
) -> None:
    generator = torch.Generator(device="cuda").manual_seed(seed * 10000 + m + k)
    x = torch.randn(
        m, k, device="cuda", dtype=torch.bfloat16, generator=generator
    )
    actual = torch.empty(m, device="cuda", dtype=torch.float32)
    dyq_runtime._C.rms_inverse_out(x, 1e-6, actual)
    expected = torch.rsqrt(torch.mean(torch.square(x.float()), dim=-1) + 1e-6)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("heads", [1, 8])
@pytest.mark.parametrize("seed", [0, 7])
def test_native_rope_matches_transformers_bf16_expression_bit_exact(
    heads: int, seed: int
) -> None:
    generator = torch.Generator(device="cuda").manual_seed(1000 + 10 * heads + seed)
    # Gemma obtains [B,H,L,D] by transposing a contiguous [B,L,H,D]
    # projection, so Q is normally non-contiguous while its final dimension is
    # contiguous. Exercise that exact stride contract.
    projected = torch.randn(
        1, 10, heads, 256,
        device="cuda", dtype=torch.bfloat16, generator=generator,
    )
    value = projected.transpose(1, 2)
    cosine = torch.randn(
        1, 10, 256,
        device="cuda", dtype=torch.bfloat16, generator=generator,
    )
    sine = torch.randn(
        1, 10, 256,
        device="cuda", dtype=torch.bfloat16, generator=generator,
    )
    first, second = value.chunk(2, dim=-1)
    rotated = torch.cat((-second, first), dim=-1)
    expected = (value * cosine.unsqueeze(1)) + (rotated * sine.unsqueeze(1))
    actual = torch.empty(value.shape, device="cuda", dtype=torch.bfloat16)
    dyq_runtime._C.rope_bf16_exact_out(value, cosine, sine, actual)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("length", [10, 968])
@pytest.mark.parametrize("seed", [0, 7])
def test_native_dual_rope_matches_two_single_launches_bit_exact(
    length: int, seed: int
) -> None:
    generator = torch.Generator(device="cuda").manual_seed(1700 + length + seed)
    query_projected = torch.randn(
        1, length, 8, 256,
        device="cuda", dtype=torch.bfloat16, generator=generator,
    )
    key_projected = torch.randn(
        1, length, 1, 256,
        device="cuda", dtype=torch.bfloat16, generator=generator,
    )
    query = query_projected.transpose(1, 2)
    key = key_projected.transpose(1, 2)
    cosine = torch.randn(
        1, length, 256,
        device="cuda", dtype=torch.bfloat16, generator=generator,
    )
    sine = torch.randn(
        1, length, 256,
        device="cuda", dtype=torch.bfloat16, generator=generator,
    )
    expected_query = torch.empty_like(query, memory_format=torch.contiguous_format)
    expected_key = torch.empty_like(key, memory_format=torch.contiguous_format)
    actual_query = torch.empty_like(expected_query)
    actual_key = torch.empty_like(expected_key)
    dyq_runtime._C.rope_bf16_exact_out(query, cosine, sine, expected_query)
    dyq_runtime._C.rope_bf16_exact_out(key, cosine, sine, expected_key)
    dyq_runtime._C.dual_rope_bf16_exact_out(
        query, key, cosine, sine, actual_query, actual_key
    )
    assert torch.equal(actual_query, expected_query)
    assert torch.equal(actual_key, expected_key)


@pytest.mark.parametrize("seed", [0, 1, 7, 19])
def test_native_euler_update_matches_eager_fp32_bit_exact(seed: int) -> None:
    generator = torch.Generator(device="cuda").manual_seed(1900 + seed)
    state = torch.randn(
        1, 10, 32, device="cuda", dtype=torch.float32, generator=generator
    )
    velocity = torch.randn(
        state.shape, device="cuda", dtype=torch.float32, generator=generator
    )
    dt = torch.tensor(-0.1, device="cuda", dtype=torch.float32)
    expected = state + dt * velocity
    actual = torch.empty_like(state)
    dyq_runtime._C.euler_update_fp32_out(state, velocity, dt, actual)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("seed", [0, 7])
def test_fused_rope_static_cache_matches_separate_kernels_bit_exact(seed: int) -> None:
    generator = torch.Generator(device="cuda").manual_seed(2100 + seed)
    length, prefix, width = 10, 968, 256
    query_projection = torch.randn(
        1, length, 8, width,
        device="cuda", dtype=torch.bfloat16, generator=generator,
    )
    key_projection = torch.randn(
        1, length, 1, width,
        device="cuda", dtype=torch.bfloat16, generator=generator,
    )
    value_projection = torch.randn(
        1, length, 1, width,
        device="cuda", dtype=torch.bfloat16, generator=generator,
    )
    query = query_projection.transpose(1, 2)
    key = key_projection.transpose(1, 2)
    value = value_projection.transpose(1, 2)
    cosine = torch.randn(
        1, length, width,
        device="cuda", dtype=torch.bfloat16, generator=generator,
    )
    sine = torch.randn(
        1, length, width,
        device="cuda", dtype=torch.bfloat16, generator=generator,
    )
    expected_query = torch.empty(
        query.shape, device="cuda", dtype=torch.bfloat16
    )
    expected_key = torch.empty(
        key.shape, device="cuda", dtype=torch.bfloat16
    )
    expected_key_cache = torch.randn(
        1, 1, prefix + length, width,
        device="cuda", dtype=torch.bfloat16, generator=generator,
    )
    expected_value_cache = torch.randn(
        expected_key_cache.shape,
        device="cuda", dtype=torch.bfloat16, generator=generator,
    )
    actual_query = torch.empty_like(expected_query)
    actual_key_cache = expected_key_cache.clone()
    actual_value_cache = expected_value_cache.clone()
    dyq_runtime._C.dual_rope_bf16_exact_out(
        query, key, cosine, sine, expected_query, expected_key
    )
    dyq_runtime._C.dual_suffix_cache_update_bf16_out(
        expected_key_cache, expected_value_cache, expected_key, value, prefix
    )
    dyq_runtime._C.rope_static_cache_update_bf16_exact_out(
        query, key, value, cosine, sine, actual_query,
        actual_key_cache, actual_value_cache, prefix,
    )
    assert torch.equal(actual_query, expected_query)
    assert torch.equal(actual_key_cache, expected_key_cache)
    assert torch.equal(actual_value_cache, expected_value_cache)


@pytest.mark.parametrize("seed", [0, 1, 7, 19])
def test_broadcast_gqa_matches_materialized_kv_bit_exact(seed: int) -> None:
    from transformers.models.gemma import modeling_gemma

    class Attention:
        num_key_value_groups = 8
        training = False

    generator = torch.Generator(device="cuda").manual_seed(2000 + seed)
    query = torch.randn(
        1, 8, 10, 256,
        device="cuda", dtype=torch.bfloat16, generator=generator,
    )
    key = torch.randn(
        1, 1, 978, 256,
        device="cuda", dtype=torch.bfloat16, generator=generator,
    )
    value = torch.randn(
        1, 1, 978, 256,
        device="cuda", dtype=torch.bfloat16, generator=generator,
    )
    mask = torch.zeros(1, 1, 10, 978, device="cuda", dtype=torch.float32)
    mask[..., : seed % 11] = -torch.inf
    dyq_runtime.set_broadcast_gqa_attention(False)
    expected, expected_weights = modeling_gemma.eager_attention_forward(
        Attention(), query, key, value, mask, 256**-0.5
    )
    try:
        dyq_runtime.set_broadcast_gqa_attention(True)
        actual, actual_weights = modeling_gemma.eager_attention_forward(
            Attention(), query, key, value, mask, 256**-0.5
        )
    finally:
        dyq_runtime.set_broadcast_gqa_attention(False)
    assert torch.equal(actual, expected)
    assert torch.equal(actual_weights, expected_weights)


@pytest.mark.parametrize("seed", [0, 7])
def test_flat_gqa_flow_qk_variant8_matches_torch_bit_exact(seed: int) -> None:
    generator = torch.Generator(device="cuda").manual_seed(2500 + seed)
    query = torch.randn(
        1, 8, 10, 256,
        device="cuda", dtype=torch.bfloat16, generator=generator,
    )
    one_key = torch.randn(
        1, 1, 978, 256,
        device="cuda", dtype=torch.bfloat16, generator=generator,
    )
    key = one_key.expand(1, 8, 978, 256)
    expected = torch.matmul(query, key.transpose(2, 3))
    actual = torch.empty_like(expected)
    dyq_runtime._C.cutlass_flow_qk_bf16_variant_out(
        query, key, actual, 8
    )
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("seed", [0, 1, 7, 19])
def test_fused_attention_scale_mask_matches_bf16_then_fp32_bit_exact(
    seed: int,
) -> None:
    generator = torch.Generator(device="cuda").manual_seed(3000 + seed)
    scores = torch.randn(
        1, 8, 10, 978,
        device="cuda", dtype=torch.bfloat16, generator=generator,
    )
    mask = torch.randn(
        1, 1, 10, 978,
        device="cuda", dtype=torch.float32, generator=generator,
    )
    mask[..., : seed % 11] = -torch.inf
    expected = (scores * (256**-0.5)) + mask
    actual = torch.empty(scores.shape, device="cuda", dtype=torch.float32)
    dyq_runtime._C.attention_scale_mask_bf16_fp32_out(
        scores, mask, 256**-0.5, actual
    )
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("width", [968, 978])
@pytest.mark.parametrize("seed", [0, 7])
def test_fused_softmax_bf16_store_matches_pytorch_bit_exact(
    width: int, seed: int
) -> None:
    generator = torch.Generator(device="cuda").manual_seed(4000 + width + seed)
    value = torch.randn(
        80, width, device="cuda", dtype=torch.float32, generator=generator
    )
    value[:, : seed + 1] = -torch.inf
    expected = torch.nn.functional.softmax(
        value, dim=-1, dtype=torch.float32
    ).to(torch.bfloat16)
    actual = torch.empty(value.shape, device="cuda", dtype=torch.bfloat16)
    dyq_runtime._C.softmax_fp32_to_bf16_out(value, actual)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("threads", [256, 512])
@pytest.mark.parametrize("seed", [0, 7])
def test_flow_vec2_softmax_matches_exact_block_bit_exact(
    threads: int, seed: int
) -> None:
    generator = torch.Generator(device="cuda").manual_seed(4500 + seed)
    scores = torch.randn(
        1, 8, 10, 978,
        device="cuda", dtype=torch.bfloat16, generator=generator,
    )
    mask = torch.zeros(1, 1, 10, 978, device="cuda", dtype=torch.float32)
    mask[..., : seed + 1] = -torch.inf
    expected = torch.empty_like(scores)
    actual = torch.empty_like(scores)
    dyq_runtime._C.attention_scale_mask_softmax_exact_block_bf16_out(
        scores, mask, 0.0625, expected, 512
    )
    dyq_runtime._C.attention_scale_mask_softmax_exact_flow_vec2_bf16_out(
        scores, mask, 0.0625, actual, False, threads
    )
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("seed", [0, 7])
def test_compact_flow_softmax_emulates_dense978_bit_exact(seed: int) -> None:
    generator = torch.Generator(device="cuda").manual_seed(4550 + seed)
    scores = torch.randn(
        1, 8, 10, 978,
        device="cuda", dtype=torch.bfloat16, generator=generator,
    )
    mask = torch.full(
        (1, 1, 10, 978),
        torch.finfo(torch.float32).min,
        device="cuda",
        dtype=torch.float32,
    )
    mask[..., :512] = 0.0
    mask[..., 768 : 786 + seed] = 0.0
    mask[..., 968:978] = 0.0
    keep = torch.tensor(
        list(range(512)) + list(range(768, 800)) + list(range(968, 978)),
        device="cuda",
        dtype=torch.long,
    )
    expected = torch.empty_like(scores)
    actual = torch.empty(
        1, 8, 10, 554, device="cuda", dtype=torch.bfloat16
    )
    dyq_runtime._C.attention_scale_mask_softmax_exact_flow_vec2_bf16_out(
        scores, mask, 0.0625, expected, False, 512, True
    )
    dyq_runtime._C.attention_scale_mask_softmax_exact_compact_emulated978_bf16_out(
        scores.index_select(3, keep),
        mask.index_select(3, keep),
        0.0625,
        actual,
    )
    assert torch.equal(actual, expected.index_select(3, keep))


@pytest.mark.parametrize("seed", [0, 7, 19])
def test_aligned_compact_flow_attention_preserves_dense978_tiles(seed: int) -> None:
    generator = torch.Generator(device="cuda").manual_seed(4570 + seed)
    scores = torch.randn(
        1, 8, 10, 978,
        device="cuda", dtype=torch.bfloat16, generator=generator,
    )
    mask = torch.full(
        (1, 1, 10, 978),
        torch.finfo(torch.float32).min,
        device="cuda",
        dtype=torch.float32,
    )
    mask[..., :512] = 0.0
    mask[..., 768 : 786 + seed % 8] = 0.0
    mask[..., 968:978] = 0.0
    dense_probabilities = torch.empty_like(scores)
    dyq_runtime._C.attention_scale_mask_softmax_exact_flow_vec2_bf16_out(
        scores, mask, 0.0625, dense_probabilities, False, 512, True
    )

    # K562 keeps the compact language block at [512,544), inserts eight
    # masked slots at [544,552), then puts the suffix at [552,562).  The
    # suffix therefore retains its original K978 offset of eight within a
    # K32 Tensor Core tile.
    compact_scores = torch.cat(
        (
            scores[..., :512],
            scores[..., 768:800],
            torch.zeros(
                1, 8, 10, 8, device="cuda", dtype=torch.bfloat16
            ),
            scores[..., 968:978],
        ),
        dim=3,
    )
    compact_mask = torch.cat(
        (
            mask[..., :512],
            mask[..., 768:800],
            torch.full(
                (1, 1, 10, 8),
                torch.finfo(torch.float32).min,
                device="cuda",
                dtype=torch.float32,
            ),
            mask[..., 968:978],
        ),
        dim=3,
    )
    compact_probabilities = torch.empty_like(compact_scores)
    dyq_runtime._C.attention_scale_mask_softmax_exact_compact_aligned562_emulated978_bf16_out(
        compact_scores, compact_mask, 0.0625, compact_probabilities
    )
    expected_probabilities = torch.cat(
        (
            dense_probabilities[..., :512],
            dense_probabilities[..., 768:800],
            dense_probabilities[..., 960:968],
            dense_probabilities[..., 968:978],
        ),
        dim=3,
    )
    assert torch.equal(compact_probabilities, expected_probabilities)

    one_value = torch.randn(
        1, 1, 978, 256,
        device="cuda", dtype=torch.bfloat16, generator=generator,
    )
    dense_value = one_value.expand(1, 8, 978, 256)
    compact_one_value = torch.cat(
        (
            one_value[:, :, :512],
            one_value[:, :, 768:800],
            torch.zeros(
                1, 1, 8, 256, device="cuda", dtype=torch.bfloat16
            ),
            one_value[:, :, 968:978],
        ),
        dim=2,
    )
    compact_value = compact_one_value.expand(1, 8, 562, 256)
    dense_output = torch.empty(
        1, 10, 8, 256, device="cuda", dtype=torch.bfloat16
    )
    compact_output = torch.empty_like(dense_output)
    dyq_runtime._C.cutlass_flow_av_bf16_variant_out(
        dense_probabilities, dense_value, dense_output, 0
    )
    dyq_runtime._C.cutlass_flow_av_bf16_variant_out(
        compact_probabilities, compact_value, compact_output, 0
    )
    assert torch.equal(compact_output, dense_output)

@pytest.mark.parametrize("seed", [0, 7, 19])
def test_tiled_compact_flow_attention_preserves_dense978_mma_groups(seed: int) -> None:
    generator = torch.Generator(device="cuda").manual_seed(4770 + seed)
    query = torch.randn(
        1, 8, 10, 256, device="cuda", dtype=torch.bfloat16,
        generator=generator,
    )
    key = torch.randn(
        1, 1, 978, 256, device="cuda", dtype=torch.bfloat16,
        generator=generator,
    ).expand(1, 8, 978, 256)
    value = torch.randn(
        1, 1, 978, 256, device="cuda", dtype=torch.bfloat16,
        generator=generator,
    ).expand(1, 8, 978, 256)
    mask = torch.full(
        (1, 1, 10, 978), torch.finfo(torch.float32).min,
        device="cuda", dtype=torch.float32,
    )
    mask[..., :512] = 0.0
    mask[..., 768 : 786 + seed % 8] = 0.0
    mask[..., 968:978] = 0.0
    dense_scores = torch.empty(
        1, 8, 10, 978, device="cuda", dtype=torch.bfloat16
    )
    dense_probabilities = torch.empty_like(dense_scores)
    dense_output = torch.empty(
        1, 10, 8, 256, device="cuda", dtype=torch.bfloat16
    )
    dyq_runtime._C.cutlass_flow_qk_bf16_variant_out(query, key, dense_scores, 0)
    dyq_runtime._C.attention_scale_mask_softmax_exact_flow_vec2_bf16_out(
        dense_scores, mask, 0.0625, dense_probabilities, False, 512, True
    )
    dyq_runtime._C.cutlass_flow_av_bf16_variant_out(
        dense_probabilities, value, dense_output, 0
    )

    keep = torch.tensor(
        list(range(530)) + list(range(754, 818)) + list(range(946, 978)),
        device="cuda", dtype=torch.long,
    )
    compact_key = key.index_select(2, keep)
    compact_value = value.index_select(2, keep)
    compact_mask = mask.index_select(3, keep)
    compact_scores = torch.empty(
        1, 8, 10, 626, device="cuda", dtype=torch.bfloat16
    )
    compact_probabilities = torch.empty_like(compact_scores)
    compact_output = torch.empty_like(dense_output)
    dyq_runtime._C.cutlass_flow_qk_bf16_variant_out(
        query, compact_key, compact_scores, 0
    )
    dyq_runtime._C.attention_scale_mask_softmax_exact_compact_tiled626_emulated978_bf16_out(
        compact_scores, compact_mask, 0.0625, compact_probabilities
    )
    dyq_runtime._C.cutlass_flow_av_bf16_variant_out(
        compact_probabilities, compact_value, compact_output, 0
    )
    assert torch.equal(compact_scores, dense_scores.index_select(3, keep))
    assert torch.equal(
        compact_probabilities, dense_probabilities.index_select(3, keep)
    )
    assert torch.equal(compact_output, dense_output)

    materialized_probabilities = torch.empty_like(compact_probabilities)
    materialized_value = torch.empty(
        1, 1, 626, 256, device="cuda", dtype=torch.bfloat16
    )
    materialized_output = torch.empty_like(dense_output)
    dyq_runtime._C.flow_av_compact_tiled626_bf16_out(
        dense_probabilities,
        value,
        materialized_probabilities,
        materialized_value,
        materialized_output,
        0,
    )
    assert torch.equal(materialized_probabilities, compact_probabilities)
    assert torch.equal(materialized_value, value[:, :1].index_select(2, keep))
    assert torch.equal(materialized_output, dense_output)

    fused_probabilities = torch.empty_like(compact_probabilities)
    fused_value = torch.empty_like(materialized_value)
    fused_output = torch.empty_like(dense_output)
    dyq_runtime._C.attention_scale_mask_softmax_exact_flow_tiled626_pack_value_bf16_out(
        dense_scores,
        mask,
        0.0625,
        value,
        fused_probabilities,
        fused_value,
    )
    dyq_runtime._C.flow_av_compact_active_tiles_prepacked_bf16_out(
        fused_probabilities, fused_value, fused_output, 0
    )
    assert torch.equal(fused_probabilities, compact_probabilities)
    assert torch.equal(fused_value, materialized_value)
    assert torch.equal(fused_output, dense_output)


@pytest.mark.parametrize("threads", [128, 256])
def test_prefix_vec2_softmax_matches_exact_block_bit_exact(threads: int) -> None:
    generator = torch.Generator(device="cuda").manual_seed(4600 + threads)
    scores = torch.randn(
        1, 8, 968, 968,
        device="cuda", dtype=torch.bfloat16, generator=generator,
    )
    mask = torch.zeros(1, 1, 968, 968, device="cuda", dtype=torch.float32)
    expected = torch.empty_like(scores)
    actual = torch.empty_like(scores)
    dyq_runtime._C.attention_scale_mask_softmax_exact_block_bf16_out(
        scores, mask, 0.0625, expected, 128
    )
    dyq_runtime._C.attention_scale_mask_softmax_exact_prefix_vec2_bf16_out(
        scores, mask, 0.0625, actual, threads
    )
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("seed", [0, 7])
def test_cutlass_flow_av_broadcast_kv_meets_operator_error_gate(seed: int) -> None:
    generator = torch.Generator(device="cuda").manual_seed(4700 + seed)
    probabilities = torch.randn(
        1, 8, 10, 978,
        device="cuda", dtype=torch.bfloat16, generator=generator,
    )
    one_value = torch.randn(
        1, 1, 978, 256,
        device="cuda", dtype=torch.bfloat16, generator=generator,
    )
    value = one_value.expand(1, 8, 978, 256)
    expected = torch.empty(1, 10, 8, 256, device="cuda", dtype=torch.bfloat16)
    actual = torch.empty_like(expected)
    torch.bmm(
        probabilities[0], value[0], out=expected[0].transpose(0, 1)
    )
    dyq_runtime._C.cutlass_flow_av_bf16_variant_out(
        probabilities, value, actual, 0
    )
    error = (actual.float() - expected.float()).square().mean().sqrt()
    scale = expected.float().square().mean().sqrt()
    assert float(error / (scale + 1e-12)) < 1e-6


@pytest.mark.parametrize("groups", [1, 2, 8])
@pytest.mark.parametrize("seed", [0, 7])
def test_fused_concat_repeat_kv_matches_gemma_bit_exact(
    groups: int, seed: int
) -> None:
    from transformers.models.gemma.modeling_gemma import repeat_kv

    generator = torch.Generator(device="cuda").manual_seed(
        5000 + 10 * groups + seed
    )
    # Match Gemma's transposed suffix projection and exercise non-contiguous
    # source strides. Prefix cache is contiguous in production.
    prefix = torch.randn(
        1, 2, 13, 32,
        device="cuda", dtype=torch.bfloat16, generator=generator,
    )
    suffix_projected = torch.randn(
        1, 5, 2, 32,
        device="cuda", dtype=torch.bfloat16, generator=generator,
    )
    suffix = suffix_projected.transpose(1, 2)
    expected = repeat_kv(torch.cat((prefix, suffix), dim=2), groups)
    actual = torch.empty(expected.shape, device="cuda", dtype=torch.bfloat16)
    dyq_runtime._C.concat_repeat_kv_bf16_out(
        prefix, suffix, actual, groups
    )
    assert torch.equal(actual, expected)


@pytest.fixture(scope="module", autouse=True)
def require_uncontended_gpu() -> None:
    # pytest has already imported torch and may have created this process's
    # CUDA context before a module fixture can run. Treat only *other* PIDs as
    # foreign here; the test launcher performs the strict pre-context five
    # sample idle audit.
    current = snapshot_gpu()
    foreign = tuple(
        process for process in current.compute_processes
        if process[0] != os.getpid()
    )
    if foreign:
        pytest.skip(
            "native CUDA tests require an uncontended GPU; "
            f"foreign processes: {foreign}"
        )


@pytest.mark.parametrize("logical_k", [31, 32, 33])
def test_native_pack_round_trip(logical_k: int) -> None:
    values = torch.randint(-8, 8, (5, logical_k), device="cuda", dtype=torch.int8)
    packed = dyq_runtime._C.pack_int4(values)
    restored = dyq_runtime._C.unpack_int4(packed, logical_k)
    assert torch.equal(restored, values)


@pytest.mark.parametrize("m,k", [(1, 31), (10, 1024), (128, 2048)])
def test_fused_quantize_pack_matches_reference(m: int, k: int) -> None:
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    packed, scale = dyq_runtime._C.quantize_pack_int4(x)
    qx, expected_scale = quantize_activation_per_token(x, 4)
    expected_packed = dyq_runtime._C.pack_int4(qx)
    assert torch.equal(packed, expected_packed)
    torch.testing.assert_close(scale, expected_scale, atol=1e-7, rtol=1e-6)


@pytest.mark.parametrize("bits", [4, 8])
def test_native_integer_linear(bits: int) -> None:
    generator = torch.Generator(device="cuda").manual_seed(123 + bits)
    x = torch.randn(4, 33, device="cuda", dtype=torch.bfloat16, generator=generator)
    weight = torch.randn(7, 33, device="cuda", dtype=torch.float32, generator=generator)
    packed = dyq_runtime.quantize_weight_w4(weight, scale_dtype=torch.float32)
    qx_ref, scale_ref = quantize_activation_per_token(x, bits)
    qx, scale = dyq_runtime._C.quantize_activation(x.contiguous(), bits)
    assert torch.equal(qx, qx_ref)
    torch.testing.assert_close(scale, scale_ref)
    actual = dyq_runtime._C.w4a_int_linear(
        qx, scale, packed.data, packed.scale, packed.logical_k, torch.bfloat16
    )
    expected = dyq_runtime.w4ax_linear(x, packed, bits, output_dtype=torch.bfloat16)
    torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("m,n,k", [(10, 128, 1024), (128, 256, 1024)])
def test_cutlass_w4a4_matches_exact_integer_accumulator(m: int, n: int, k: int) -> None:
    qx = torch.randint(-7, 8, (m, k), device="cuda", dtype=torch.int8)
    qw = torch.randint(-7, 8, (n, k), device="cuda", dtype=torch.int8)
    packed_x = dyq_runtime._C.pack_int4(qx)
    packed_w = dyq_runtime._C.pack_int4(qw)
    actual = dyq_runtime._C.cutlass_w4a4_gemm(packed_x, packed_w, k)
    expected = qx.cpu().int() @ qw.cpu().int().t()
    assert torch.equal(actual.cpu(), expected)


def test_cutlass_w4a4_scaled_output() -> None:
    m, n, k = 10, 64, 1024
    qx = torch.randint(-7, 8, (m, k), device="cuda", dtype=torch.int8)
    qw = torch.randint(-7, 8, (n, k), device="cuda", dtype=torch.int8)
    xscale = torch.rand(m, device="cuda", dtype=torch.float32)
    wscale = torch.rand(n, device="cuda", dtype=torch.float32)
    accumulator = dyq_runtime._C.cutlass_w4a4_gemm(
        dyq_runtime._C.pack_int4(qx), dyq_runtime._C.pack_int4(qw), k
    )
    actual = dyq_runtime._C.dequantize_int32(accumulator, xscale, wscale, torch.bfloat16)
    expected = ((qx.cpu().int() @ qw.cpu().int().t()).float() * xscale.cpu()[:, None] * wscale.cpu()[None, :]).bfloat16()
    torch.testing.assert_close(actual.cpu(), expected, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("m,n,k", [(10, 128, 1024), (128, 256, 1024)])
def test_cutlass_fused_scale_matches_separate_epilogue(m: int, n: int, k: int) -> None:
    qx = torch.randint(-7, 8, (m, k), device="cuda", dtype=torch.int8)
    qw = torch.randint(-7, 8, (n, k), device="cuda", dtype=torch.int8)
    xscale = torch.rand(m, device="cuda", dtype=torch.float32)
    wscale = torch.rand(n, device="cuda", dtype=torch.float32)
    packed_x = dyq_runtime._C.pack_int4(qx)
    packed_w = dyq_runtime._C.pack_int4(qw)
    actual = dyq_runtime._C.cutlass_w4a4_scaled(packed_x, xscale, packed_w, wscale, k)
    accumulator = dyq_runtime._C.cutlass_w4a4_gemm(packed_x, packed_w, k)
    expected = dyq_runtime._C.dequantize_int32(accumulator, xscale, wscale, torch.bfloat16)
    torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("m,n,k", [(10, 128, 1024), (128, 256, 1024)])
def test_cutlass_signed_w4a8_uses_canonical_weight(
    m: int, n: int, k: int
) -> None:
    qx = torch.randint(-127, 128, (m, k), device="cuda", dtype=torch.int8)
    qw = torch.randint(-7, 8, (n, k), device="cuda", dtype=torch.int8)
    xscale = torch.rand(m, device="cuda", dtype=torch.float32) / 127
    wscale = torch.rand(n, device="cuda", dtype=torch.float32) / 7
    packed_w = dyq_runtime._C.pack_int4(qw)
    output = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
    weight_pointer = packed_w.data_ptr()

    dyq_runtime._C.cutlass_w4a8_signed_scaled_out(
        qx, xscale, packed_w, wscale, output, k
    )

    expected_accumulator = qx.cpu().int() @ qw.cpu().int().t()
    expected = (
        expected_accumulator.float()
        * xscale.cpu()[:, None]
        * wscale.cpu()[None, :]
    ).bfloat16()
    assert packed_w.data_ptr() == weight_pointer
    torch.testing.assert_close(output.cpu(), expected, atol=2e-2, rtol=2e-2)

    alternate = torch.empty_like(output)
    dyq_runtime._C.cutlass_w4a8_signed_scaled_variant_out(
        qx, xscale, packed_w, wscale, alternate, k, 1
    )
    torch.testing.assert_close(alternate.cpu(), expected, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("m,k", [(10, 1024), (128, 2048), (10, 4096), (2, 16384)])
def test_single_read_signed_a8_quantization(m: int, k: int) -> None:
    torch.manual_seed(m + k)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    qinput = torch.empty(m, k, device="cuda", dtype=torch.int8)
    scale = torch.empty(m, device="cuda", dtype=torch.float32)
    dyq_runtime._C.quantize_int8_signed_out(x, qinput, scale)
    expected_qinput, expected_scale = dyq_runtime._C.quantize_activation(x, 8)
    assert torch.equal(qinput, expected_qinput)
    torch.testing.assert_close(scale, expected_scale, atol=0, rtol=0)


def test_dual_int4_w4a8_residual_matches_signed_path_bitwise() -> None:
    torch.manual_seed(20260808)
    m, n, k = 64, 128, 1024
    source = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    signed = torch.empty(m, k, device="cuda", dtype=torch.int8)
    signed_scale = torch.empty(m, device="cuda", dtype=torch.float32)
    low = torch.empty(m, k // 2, device="cuda", dtype=torch.uint8)
    high = torch.empty_like(low)
    dual_scale = torch.empty_like(signed_scale)
    dyq_runtime._C.quantize_int8_signed_out(source, signed, signed_scale)
    dyq_runtime._C.quantize_int8_dual_int4_out(
        source, low, high, dual_scale
    )
    qweight = torch.randint(-7, 8, (n, k), device="cuda", dtype=torch.int8)
    packed_weight = dyq_runtime._C.pack_int4(qweight)
    weight_scale = torch.rand(n, device="cuda", dtype=torch.float32)
    residual = torch.randn(m, n, device="cuda", dtype=torch.bfloat16)
    expected = torch.empty_like(residual)
    actual = torch.empty_like(residual)
    dyq_runtime._C.cutlass_w4a8_signed_scaled_residual_variant_out(
        signed,
        signed_scale,
        packed_weight,
        weight_scale,
        residual,
        expected,
        k,
        5,
    )
    dyq_runtime._C.cutlass_w4a8_dual_int4_scaled_residual_out(
        low,
        high,
        dual_scale,
        packed_weight,
        weight_scale,
        residual,
        actual,
        k,
        3,
    )
    assert torch.equal(dual_scale, signed_scale)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("m,hidden", [(10, 4096), (128, 16384)])
def test_gate_up_quantization_matches_model_visible_bf16(bits: int, m: int, hidden: int) -> None:
    torch.manual_seed(bits + m + hidden)
    gate_up = torch.randn(m, 2 * hidden, device="cuda", dtype=torch.bfloat16)
    gate, up = gate_up.split(hidden, dim=1)
    product = torch.nn.functional.gelu(gate, approximate="tanh") * up
    expected, expected_scale = quantize_activation_per_token(product, bits)
    scale = torch.empty(m, device="cuda", dtype=torch.float32)
    if bits == 4:
        output = torch.empty(m, hidden // 2, device="cuda", dtype=torch.uint8)
        dyq_runtime._C.gate_up_quantize_out(gate_up, output, scale, bits)
        actual = dyq_runtime._C.unpack_int4(output, hidden)
    else:
        output = torch.empty(m, hidden, device="cuda", dtype=torch.int8)
        dyq_runtime._C.gate_up_quantize_out(gate_up, output, scale, bits)
        actual = output
    assert torch.equal(actual, expected)
    torch.testing.assert_close(scale, expected_scale, atol=0, rtol=0)


@pytest.mark.parametrize("threads,unroll", [(512, 4), (1024, 2), (1024, 4), (1024, 8)])
def test_flow_gate_up_a4_ilp_matches_production_bitwise(
    threads: int, unroll: int
) -> None:
    torch.manual_seed(20260807 + threads + unroll)
    gate_up = torch.randn(
        10, 8192, device="cuda", dtype=torch.bfloat16
    )
    gate, up = gate_up.chunk(2, dim=1)
    interleaved = torch.stack((gate, up), dim=2).reshape(10, 8192).contiguous()
    expected = torch.empty(10, 2048, device="cuda", dtype=torch.uint8)
    expected_scale = torch.empty(10, device="cuda", dtype=torch.float32)
    actual = torch.empty_like(expected)
    actual_scale = torch.empty_like(expected_scale)
    dyq_runtime._C.gate_up_quantize_out(
        interleaved, expected, expected_scale, 4, True, threads
    )
    dyq_runtime._C.gate_up_quantize_interleaved_a4_flow_ilp_out(
        interleaved, actual, actual_scale, threads, unroll
    )
    assert torch.equal(actual, expected)
    torch.testing.assert_close(actual_scale, expected_scale, atol=0, rtol=0)


def test_flow_gate_up_integrated_down_prefetch_is_side_effect_free() -> None:
    """Cache hints must not change the exact register A4 producer."""

    torch.manual_seed(20260809)
    gate_up = torch.randn(10, 8192, device="cuda", dtype=torch.bfloat16)
    down_weight = torch.randint(
        0, 256, (1024, 2048), device="cuda", dtype=torch.uint8
    )
    expected = torch.empty(10, 2048, device="cuda", dtype=torch.uint8)
    expected_scale = torch.empty(10, device="cuda", dtype=torch.float32)
    actual = torch.empty_like(expected)
    actual_scale = torch.empty_like(expected_scale)
    dyq_runtime._C.gate_up_quantize_interleaved_a4_flow_ilp_out(
        gate_up, expected, expected_scale, 1024, 16
    )
    dyq_runtime._C.gate_up_quantize_interleaved_a4_flow_register_prefetch_out(
        gate_up, actual, actual_scale, down_weight
    )
    assert torch.equal(actual, expected)
    torch.testing.assert_close(actual_scale, expected_scale, atol=0, rtol=0)


@pytest.mark.parametrize(
    "implementation", ["cooperative", "producer_consumer"]
)
def test_flow_cooperative_mlp_matches_three_exact_kernels_bitwise(
    implementation: str,
) -> None:
    torch.manual_seed(20260806)
    source = (
        torch.randn(10, 1024, device="cuda", dtype=torch.bfloat16) / 8
    ).contiguous()
    packed_input, input_scale = dyq_runtime._C.quantize_pack_int4(source)
    gate_up_values = torch.randint(
        -7, 8, (8192, 1024), device="cuda", dtype=torch.int8
    )
    down_values = torch.randint(
        -7, 8, (1024, 4096), device="cuda", dtype=torch.int8
    )
    gate_up_weight = dyq_runtime._C.pack_int4(gate_up_values)
    down_weight = dyq_runtime._C.pack_int4(down_values)
    gate_up_scale = torch.rand(
        8192, device="cuda", dtype=torch.float32
    ) / 64
    down_scale = torch.rand(
        1024, device="cuda", dtype=torch.float32
    ) / 64
    gate = torch.randn(1024, device="cuda", dtype=torch.bfloat16)
    residual = torch.randn(
        10, 1024, device="cuda", dtype=torch.bfloat16
    )

    full = torch.empty(10, 8192, device="cuda", dtype=torch.bfloat16)
    expected_packed = torch.empty(
        10, 2048, device="cuda", dtype=torch.uint8
    )
    expected_scale = torch.empty(10, device="cuda", dtype=torch.float32)
    expected_output = torch.empty(
        10, 1024, device="cuda", dtype=torch.bfloat16
    )
    dyq_runtime._C.cutlass_w4a4_scaled_variant_out(
        packed_input,
        input_scale,
        gate_up_weight,
        gate_up_scale,
        full,
        1024,
        1,
    )
    dyq_runtime._C.gate_up_quantize_out(
        full, expected_packed, expected_scale, 4, True, 512
    )
    dyq_runtime._C.cutlass_w4a4_scaled_gated_residual_variant_out(
        expected_packed,
        expected_scale,
        down_weight,
        down_scale,
        gate,
        residual,
        expected_output,
        4096,
        1,
    )

    product = torch.empty(
        10, 4096, device="cuda", dtype=torch.bfloat16
    )
    actual_packed = torch.empty_like(expected_packed)
    actual_scale = torch.empty_like(expected_scale)
    actual_output = torch.empty_like(expected_output)
    counters = torch.zeros(3, device="cuda", dtype=torch.int32)
    arguments = (
        packed_input,
        input_scale,
        gate_up_weight,
        gate_up_scale,
        down_weight,
        down_scale,
        gate,
        residual,
        product,
        actual_packed,
        actual_scale,
    )
    if implementation == "cooperative":
        dyq_runtime._C.cutlass_w4a4_flow_mlp_cooperative_out(
            *arguments, actual_output
        )
    else:
        # Call twice to audit that the device-side counters are reset for
        # ordinary launches and CUDA Graph replay.
        dyq_runtime._C.cutlass_w4a4_flow_mlp_producer_consumer_out(
            *arguments, counters, actual_output
        )
        dyq_runtime._C.cutlass_w4a4_flow_mlp_producer_consumer_out(
            *arguments, counters, actual_output
        )
    torch.cuda.synchronize()
    assert torch.equal(counters, torch.zeros_like(counters))
    assert torch.equal(actual_packed, expected_packed)
    assert torch.equal(actual_scale, expected_scale)
    assert torch.equal(actual_output, expected_output)


@pytest.mark.parametrize("logical_k,group_size", [(2048, 256), (2048, 512), (4096, 256), (4096, 512)])
def test_flow_blockscale_w4a4_matches_group_qdq_reference(
    logical_k: int, group_size: int,
) -> None:
    torch.manual_seed(20260809 + logical_k + group_size)
    rows, columns = 10, 1024
    source = (torch.randn(rows, logical_k, device="cuda") / 8).bfloat16()
    groups = logical_k // group_size
    grouped = source.float().reshape(rows, groups, group_size)
    input_scale = grouped.abs().amax(dim=2).clamp_min(1.0e-8) / 7.0
    integer_input = (
        (source.float() / input_scale.repeat_interleave(group_size, dim=1))
        .round().clamp(-7, 7).to(torch.int8)
    )
    integer_weight = torch.randint(
        -7, 8, (columns, logical_k), device="cuda", dtype=torch.int8
    )
    packed_input = dyq_runtime._C.pack_int4(integer_input)
    packed_weight = dyq_runtime._C.pack_int4(integer_weight)
    weight_scale = torch.rand(columns, device="cuda", dtype=torch.float32) / 64
    gate = (torch.randn(columns, device="cuda") / 8).bfloat16()
    residual = (torch.randn(rows, columns, device="cuda") / 8).bfloat16()
    workspace = torch.empty(
        groups * rows * columns, device="cuda", dtype=torch.int32
    )
    actual = torch.empty_like(residual)
    dyq_runtime._C.cutlass_w4a4_blockscale_gated_residual_out(
        packed_input, input_scale, packed_weight, weight_scale,
        gate, residual, workspace, actual, logical_k, group_size, 0,
    )

    accumulated = torch.zeros(
        rows, columns, device="cuda", dtype=torch.float32
    )
    for group in range(groups):
        begin = group * group_size
        end = begin + group_size
        partial = (
            integer_input[:, begin:end].float()
            @ integer_weight[:, begin:end].float().t()
        )
        accumulated = torch.add(
            accumulated, partial * input_scale[:, group, None]
        )
    projected = (accumulated * weight_scale[None, :]).bfloat16()
    expected = ((projected * gate[None, :]).bfloat16() + residual).bfloat16()
    difference = (actual.float() - expected.float()).square().mean().sqrt()
    denominator = expected.float().square().mean().sqrt().clamp_min(1.0e-12)
    assert float(difference / denominator) <= 1.0e-3


@pytest.mark.parametrize("columns", [2560, 8192])
@pytest.mark.parametrize("group_size", [256, 512])
def test_flow_blockscale_k1024_w4a4_matches_group_qdq_reference(
    columns: int, group_size: int,
) -> None:
    logical_k, rows = 1024, 10
    torch.manual_seed(20260809 + columns + group_size)
    source = (torch.randn(rows, logical_k, device="cuda") / 8).bfloat16()
    groups = logical_k // group_size
    grouped = source.float().reshape(rows, groups, group_size)
    input_scale = grouped.abs().amax(dim=2).clamp_min(1.0e-8) / 7.0
    integer_input = (
        (source.float() / input_scale.repeat_interleave(group_size, dim=1))
        .round().clamp(-7, 7).to(torch.int8)
    )
    integer_weight = torch.randint(
        -7, 8, (columns, logical_k), device="cuda", dtype=torch.int8
    )
    packed_input = dyq_runtime._C.pack_int4(integer_input)
    packed_weight = dyq_runtime._C.pack_int4(integer_weight)
    weight_scale = torch.rand(columns, device="cuda", dtype=torch.float32) / 64
    workspace = torch.empty(
        groups * rows * columns, device="cuda", dtype=torch.int32
    )
    actual = torch.empty(
        rows, columns, device="cuda", dtype=torch.bfloat16
    )
    dyq_runtime._C.cutlass_w4a4_blockscale_scaled_out(
        packed_input, input_scale, packed_weight, weight_scale,
        workspace, actual, logical_k, group_size, 0,
    )

    accumulated = torch.zeros(
        rows, columns, device="cuda", dtype=torch.float32
    )
    for group in range(groups):
        begin = group * group_size
        end = begin + group_size
        partial = (
            integer_input[:, begin:end].float()
            @ integer_weight[:, begin:end].float().t()
        )
        accumulated = torch.add(
            accumulated, partial * input_scale[:, group, None]
        )
    expected = (accumulated * weight_scale[None, :]).bfloat16()
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("m,n,k", [(10, 128, 1024), (128, 256, 1024)])
def test_cutlass_canonical_w4a16_matches_weight_only_oracle(
    m: int, n: int, k: int
) -> None:
    torch.manual_seed(m + n + k)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) / 8
    qw = torch.randint(-7, 8, (n, k), device="cuda", dtype=torch.int8)
    packed_w = dyq_runtime._C.pack_int4(qw)
    weight_scale = torch.rand(n, device="cuda", dtype=torch.float32) / 64
    output = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
    pointer = packed_w.data_ptr()
    dyq_runtime._C.cutlass_w4a16_scaled_out(
        x, packed_w, weight_scale, output, k
    )
    expected = (
        (x.float() @ qw.float().t()) * weight_scale[None, :]
    ).bfloat16()
    assert packed_w.data_ptr() == pointer
    torch.testing.assert_close(output, expected, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("m,n,k", [(10, 1024, 1024), (128, 1024, 1024)])
def test_canonical_w4a16_independent_qdq_matches_dequantized_bf16_weight(
    m: int, n: int, k: int
) -> None:
    torch.manual_seed(17 + m)
    x = (torch.randn(m, k, device="cuda", dtype=torch.bfloat16) / 8).contiguous()
    source = (torch.randn(n, k, dtype=torch.float32) / 32).bfloat16()
    packed = dyq_runtime.quantize_weight_w4(source.float())
    packed_weight = packed.data.cuda()
    weight_scale = packed.scale.cuda().float()
    output = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
    dyq_runtime._C.canonical_w4bf16_qdq_out(
        x, packed_weight, weight_scale, output, k
    )
    original_scale = source.float().abs().amax(dim=1).clamp_min(1e-8) / 7.0
    qweight = torch.round(source.float() / original_scale[:, None]).clamp(-7, 7)
    dequantized = (qweight * original_scale[:, None]).bfloat16().cuda()
    expected = torch.nn.functional.linear(x, dequantized)
    relative = (
        (output.float() - expected.float()).square().mean().sqrt()
        / expected.float().square().mean().sqrt().clamp_min(1e-12)
    )
    assert float(relative) <= 5e-4


@pytest.mark.parametrize("m,n,k", [(128, 1024, 1024), (968, 256, 2048)])
def test_canonical_w4a16_pc_qdq_matches_dequantized_bf16_weight(
    m: int, n: int, k: int
) -> None:
    torch.manual_seed(47 + m + n)
    x = (torch.randn(m, k, device="cuda", dtype=torch.bfloat16) / 8).contiguous()
    source = (torch.randn(n, k, device="cuda", dtype=torch.bfloat16) / 32)
    packed = dyq_runtime.quantize_weight_w4(source.float())
    output = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
    dyq_runtime._C.canonical_w4a16_pc_qdq_out(
        x, packed.data, packed.scale.float(), output, k
    )
    # The independent-QDQ contract multiplies the integer code by the stored
    # scale in FP32 and only then rounds the materialized weight to BF16.
    # PackedW4.dequantized(dtype=BF16) intentionally casts both operands to
    # BF16 first, so it is a different numerical expression and is not the
    # oracle for this kernel.
    dequantized = (
        packed.integer_weight().float()
        * packed.scale.float().unsqueeze(1)
    ).bfloat16()
    expected = torch.nn.functional.linear(x, dequantized)
    relative = (
        (output.float() - expected.float()).square().mean().sqrt()
        / expected.float().square().mean().sqrt().clamp_min(1e-12)
    )
    assert float(relative) <= 5e-4


@pytest.mark.parametrize("m,n,k", [(10, 1024, 1024), (128, 1024, 1024)])
def test_canonical_marlin_qdq_matches_compact_exact_path(
    m: int, n: int, k: int
) -> None:
    torch.manual_seed(71 + m)
    x = (torch.randn(m, k, device="cuda", dtype=torch.bfloat16) / 8).contiguous()
    source = (torch.randn(n, k, device="cuda", dtype=torch.bfloat16) / 32)
    packed = dyq_runtime.quantize_weight_w4(source.float())
    scale_order = torch.tensor(
        [index + 8 * group for index in range(8) for group in range(8)],
        device="cuda",
    )
    packed_scale = (
        packed.scale.reshape(-1, 64)[:, scale_order]
        .reshape(1, n)
        .contiguous()
        .float()
    )
    workspace = torch.zeros(n // 128 * 16, device="cuda", dtype=torch.int32)
    expected = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
    actual = torch.empty_like(expected)
    dyq_runtime._C.canonical_w4bf16_qdq_out(
        x, packed.data, packed.scale.float(), expected, k
    )
    dyq_runtime._C.marlin_canonical_w4bf16_qdq_out(
        x, packed.data, packed_scale, workspace, actual,
        -1, -1, 16, 8,
    )
    relative = (
        (actual.float() - expected.float()).square().mean().sqrt()
        / expected.float().square().mean().sqrt().clamp_min(1e-12)
    )
    assert float(relative) <= 5e-4


def test_canonical_qdq_small_m_n_tiles_are_bitwise_equal() -> None:
    torch.manual_seed(20260805)
    m, n, k = 8, 256, 2048
    x = (torch.randn(m, k, device="cuda") / 8).bfloat16()
    source = (torch.randn(n, k) / 32).bfloat16()
    packed = dyq_runtime.quantize_weight_w4(source.float())
    packed_weight = packed.data.cuda()
    weight_scale = packed.scale.cuda().float()
    expected = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
    dyq_runtime._C.canonical_w4bf16_qdq_out(
        x, packed_weight, weight_scale, expected, k, 1
    )
    for variant in range(4):
        actual = torch.empty_like(expected)
        dyq_runtime._C.canonical_w4bf16_qdq_small_m_variant_out(
            x, packed_weight, weight_scale, actual, k, variant
        )
        assert torch.equal(actual, expected)


@pytest.mark.parametrize("m,n,k", [(10, 128, 1024), (128, 256, 1024)])
def test_fragment_w4a16_matches_weight_only_oracle(m: int, n: int, k: int) -> None:
    torch.manual_seed(2 * m + n + k)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) / 8
    qw = torch.randint(-7, 8, (n, k), device="cuda", dtype=torch.int8)
    packed_w = dyq_runtime.pack_fragment_n64_k64(qw)
    weight_scale = torch.rand(n, device="cuda", dtype=torch.float32) / 64
    output = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
    dyq_runtime._C.fragment_w4a16_scaled_out(
        x, packed_w, weight_scale, output, n, k
    )
    expected = ((x.float() @ qw.float().t()) * weight_scale[None, :]).bfloat16()
    torch.testing.assert_close(output, expected, atol=2e-2, rtol=2e-2)


def test_a4_static_workspace_is_graph_capturable() -> None:
    m, n, k = 10, 128, 1024
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    qw = torch.randint(-7, 8, (n, k), device="cuda", dtype=torch.int8)
    packed_weight = dyq_runtime._C.pack_int4(qw)
    weight_scale = torch.rand(n, device="cuda", dtype=torch.float32)
    packed = torch.empty(m, k // 2, device="cuda", dtype=torch.uint8)
    scale = torch.empty(m, device="cuda", dtype=torch.float32)
    output = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
    pointers = (packed.data_ptr(), scale.data_ptr(), output.data_ptr())

    dyq_runtime._C.quantize_pack_int4_out(x, packed, scale)
    dyq_runtime._C.cutlass_w4a4_scaled_out(
        packed, scale, packed_weight, weight_scale, output, k
    )
    expected = output.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        dyq_runtime._C.quantize_pack_int4_out(x, packed, scale)
        dyq_runtime._C.cutlass_w4a4_scaled_out(
            packed, scale, packed_weight, weight_scale, output, k
        )
    output.zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert pointers == (packed.data_ptr(), scale.data_ptr(), output.data_ptr())
    torch.testing.assert_close(output, expected, atol=2e-2, rtol=2e-2)


def test_sparse_a2_static_workspace_is_graph_capturable() -> None:
    m, n, k = 10, 128, 1024
    padded_m = 32
    metadata_m = 32
    source = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    qweight = torch.randint(-7, 8, (n, k), device="cuda", dtype=torch.int8)
    packed_weight = dyq_runtime._C.pack_int4(qweight)
    weight_scale = torch.rand(n, device="cuda", dtype=torch.float32)
    packed = torch.empty(padded_m, k // 4, device="cuda", dtype=torch.uint8)
    scale = torch.empty(padded_m, device="cuda", dtype=torch.float32)
    metadata = torch.empty(
        metadata_m * (k // 64), device="cuda", dtype=torch.int32
    )
    output = torch.empty(padded_m, n, device="cuda", dtype=torch.bfloat16)
    pointers = tuple(
        tensor.data_ptr() for tensor in (packed, scale, metadata, output)
    )

    dyq_runtime._C.quantize_pack_sparse_int2_out(
        source, packed, scale, metadata
    )
    dyq_runtime._C.cutlass_sparse_w4a2_scaled_out(
        packed,
        scale,
        metadata,
        packed_weight,
        weight_scale,
        output,
        k,
    )
    expected = output.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        dyq_runtime._C.quantize_pack_sparse_int2_out(
            source, packed, scale, metadata
        )
        dyq_runtime._C.cutlass_sparse_w4a2_scaled_out(
            packed,
            scale,
            metadata,
            packed_weight,
            weight_scale,
            output,
            k,
        )
    output.zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert pointers == tuple(
        tensor.data_ptr() for tensor in (packed, scale, metadata, output)
    )
    assert torch.equal(output, expected)


@pytest.mark.parametrize("m,n,k", [(10, 1024, 2048), (128, 2048, 2048)])
def test_cutlass_fused_residual_matches_separate_add(m: int, n: int, k: int) -> None:
    qx = torch.randint(-7, 8, (m, k), device="cuda", dtype=torch.int8)
    qw = torch.randint(-7, 8, (n, k), device="cuda", dtype=torch.int8)
    xscale = torch.rand(m, device="cuda", dtype=torch.float32) / 16
    wscale = torch.rand(n, device="cuda", dtype=torch.float32) / 16
    residual = torch.randn(m, n, device="cuda", dtype=torch.bfloat16)
    output = torch.empty_like(residual)
    packed_x = dyq_runtime._C.pack_int4(qx)
    packed_w = dyq_runtime._C.pack_int4(qw)
    projected = dyq_runtime._C.cutlass_w4a4_scaled(
        packed_x, xscale, packed_w, wscale, k
    )
    expected = (projected.float() + residual.float()).bfloat16()
    dyq_runtime._C.cutlass_w4a4_scaled_residual_out(
        packed_x, xscale, packed_w, wscale, residual, output, k
    )
    torch.testing.assert_close(output, expected, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("n,k", [(1024, 2048), (1024, 4096)])
def test_cutlass_fused_gated_residual_matches_pi05_order(n: int, k: int) -> None:
    m = 10
    qx = torch.randint(-7, 8, (m, k), device="cuda", dtype=torch.int8)
    qw = torch.randint(-7, 8, (n, k), device="cuda", dtype=torch.int8)
    xscale = torch.rand(m, device="cuda", dtype=torch.float32) / 16
    wscale = torch.rand(n, device="cuda", dtype=torch.float32) / 16
    gate = (torch.randn(n, device="cuda", dtype=torch.bfloat16) / 8).contiguous()
    residual = torch.randn(m, n, device="cuda", dtype=torch.bfloat16)
    output = torch.empty_like(residual)
    packed_x = dyq_runtime._C.pack_int4(qx)
    packed_w = dyq_runtime._C.pack_int4(qw)
    projected = dyq_runtime._C.cutlass_w4a4_scaled(
        packed_x, xscale, packed_w, wscale, k
    )
    # Match modeling_gemma._gated_residual: the BF16 Linear output is
    # multiplied by a BF16 gate, materialized, and then added to BF16 x.
    expected = residual + projected * gate
    dyq_runtime._C.cutlass_w4a4_scaled_gated_residual_out(
        packed_x, xscale, packed_w, wscale, gate, residual, output, k
    )
    assert torch.equal(output, expected)


@pytest.mark.parametrize("m,n,k", [(10, 1024, 2048), (128, 2048, 2048)])
def test_cutlass_signed_w4a8_fused_residual_exact(m: int, n: int, k: int) -> None:
    qx = torch.randint(-127, 128, (m, k), device="cuda", dtype=torch.int8)
    qw = torch.randint(-7, 8, (n, k), device="cuda", dtype=torch.int8)
    xscale = torch.rand(m, device="cuda", dtype=torch.float32) / 256
    wscale = torch.rand(n, device="cuda", dtype=torch.float32) / 16
    packed_w = dyq_runtime._C.pack_int4(qw)
    residual = torch.randn(m, n, device="cuda", dtype=torch.bfloat16)
    projected = torch.empty_like(residual)
    output = torch.empty_like(residual)
    dyq_runtime._C.cutlass_w4a8_signed_scaled_out(
        qx, xscale, packed_w, wscale, projected, k
    )
    expected = (projected.float() + residual.float()).bfloat16()
    dyq_runtime._C.cutlass_w4a8_signed_scaled_residual_out(
        qx, xscale, packed_w, wscale, residual, output, k
    )
    assert torch.equal(output, expected)


@pytest.mark.parametrize("n,k", [(1024, 2048), (1024, 4096)])
def test_cutlass_signed_w4a8_fused_gated_residual_exact(n: int, k: int) -> None:
    m = 10
    qx = torch.randint(-127, 128, (m, k), device="cuda", dtype=torch.int8)
    qw = torch.randint(-7, 8, (n, k), device="cuda", dtype=torch.int8)
    xscale = torch.rand(m, device="cuda", dtype=torch.float32) / 256
    wscale = torch.rand(n, device="cuda", dtype=torch.float32) / 16
    packed_w = dyq_runtime._C.pack_int4(qw)
    gate = (torch.randn(n, device="cuda", dtype=torch.bfloat16) / 8).contiguous()
    residual = torch.randn(m, n, device="cuda", dtype=torch.bfloat16)
    projected = torch.empty_like(residual)
    output = torch.empty_like(residual)
    dyq_runtime._C.cutlass_w4a8_signed_scaled_out(
        qx, xscale, packed_w, wscale, projected, k
    )
    expected = residual + projected * gate
    dyq_runtime._C.cutlass_w4a8_signed_scaled_gated_residual_out(
        qx, xscale, packed_w, wscale, gate, residual, output, k
    )
    assert torch.equal(output, expected)


def test_qserve_w4a8_oracle_matches_symmetric_reference() -> None:
    m, n, k = 32, 128, 1024
    x = torch.randn(m, k, device="cuda", dtype=torch.float16)
    qweight = torch.randint(-7, 8, (n, k), device="cuda", dtype=torch.int8)
    packed = dyq_runtime.pack_qserve_oracle(qweight)
    qx, input_scale_float = dyq_runtime._C.quantize_activation(x, 8)
    weight_scale = (torch.rand(n, device="cuda", dtype=torch.float16) / 64).contiguous()
    input_scale = input_scale_float.half().contiguous()
    # QServe stores unsigned q_w=q_w_signed+8 and subtracts 8*s_w*sum(x_q*s_x).
    input_sum = (qx.float().sum(dim=1) * input_scale.float()).half().contiguous()
    scaled_weight_zero = (weight_scale * 8).contiguous()
    output = torch.empty(m, n, device="cuda", dtype=torch.float16)
    dyq_runtime._C.qserve_w4a8_oracle(
        qx, packed, weight_scale, input_scale, scaled_weight_zero, input_sum, output
    )
    expected = (
        (qx.cpu().int() @ qweight.cpu().int().t()).float()
        * input_scale.cpu().float()[:, None]
        * weight_scale.cpu().float()[None, :]
    ).half()
    torch.testing.assert_close(output.cpu(), expected, atol=3e-1, rtol=2e-2)


def test_qserve_a8_static_quantization_matches_unfused() -> None:
    m, k = 10, 1024
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    qinput = torch.empty(m, k, device="cuda", dtype=torch.int8)
    float_scale = torch.empty(m, device="cuda", dtype=torch.float32)
    half_scale = torch.empty(m, device="cuda", dtype=torch.float16)
    scaled_sum = torch.empty(m, device="cuda", dtype=torch.float16)
    dyq_runtime._C.quantize_int8_qserve_out(
        x, qinput, float_scale, half_scale, scaled_sum
    )
    expected_qinput, expected_float_scale = dyq_runtime._C.quantize_activation(x, 8)
    expected_half_scale = expected_float_scale.half()
    expected_sum = (
        expected_qinput.float().sum(dim=1) * expected_float_scale
    ).half()
    assert torch.equal(qinput, expected_qinput)
    torch.testing.assert_close(float_scale, expected_float_scale)
    torch.testing.assert_close(half_scale, expected_half_scale)
    torch.testing.assert_close(scaled_sum, expected_sum)


def test_marlin_w4a16_oracle_matches_dequantized_weight() -> None:
    m, n, k = 10, 256, 1024
    x = torch.randn(m, k, device="cuda", dtype=torch.float16)
    qweight = torch.randint(-7, 8, (n, k), device="cuda", dtype=torch.int8)
    scale = (torch.rand(n, device="cuda", dtype=torch.float16) / 64).contiguous()
    packed, packed_scale = dyq_runtime.pack_marlin_oracle(qweight, scale)
    workspace = torch.zeros(n // 128 * 16, device="cuda", dtype=torch.int32)
    output = dyq_runtime._C.marlin_w4a16_oracle(x, packed, packed_scale, workspace)
    expected = x.cpu() @ (qweight.cpu().half() * scale.cpu()[:, None]).t()
    torch.testing.assert_close(output.cpu(), expected, atol=2e-2, rtol=2e-2)


def test_marlin_w4a16_static_output_matches_allocating_wrapper() -> None:
    m, n, k = 10, 256, 1024
    x = torch.randn(m, k, device="cuda", dtype=torch.float16)
    qweight = torch.randint(-7, 8, (n, k), device="cuda", dtype=torch.int8)
    scale = (torch.rand(n, device="cuda", dtype=torch.float16) / 64).contiguous()
    packed, packed_scale = dyq_runtime.pack_marlin_oracle(qweight, scale)
    workspace = torch.zeros(n // 128 * 16, device="cuda", dtype=torch.int32)
    expected = dyq_runtime._C.marlin_w4a16_oracle(
        x, packed, packed_scale, workspace
    )
    output = torch.empty_like(expected)
    pointer = output.data_ptr()
    dyq_runtime._C.marlin_w4a16_oracle_out(
        x, packed, packed_scale, workspace, output
    )
    assert output.data_ptr() == pointer
    torch.testing.assert_close(output, expected, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("m,n,k", [(10, 1024, 1024), (128, 2048, 2048)])
def test_marlin_w4bf16_matches_weight_only_oracle(m: int, n: int, k: int) -> None:
    torch.manual_seed(3 * m + n + k)
    x = (torch.randn(m, k, device="cuda", dtype=torch.bfloat16) / 8).contiguous()
    qweight = torch.randint(-7, 8, (n, k), device="cuda", dtype=torch.int8)
    scale = (torch.rand(n, device="cuda", dtype=torch.float32) / 64).contiguous()
    packed, packed_scale = dyq_runtime.pack_marlin_oracle(qweight, scale)
    workspace = torch.zeros(n // 128 * 16, device="cuda", dtype=torch.int32)
    output = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
    dyq_runtime._C.marlin_w4bf16_out(
        x, packed, packed_scale, workspace, output
    )
    expected = ((x.float() @ qweight.float().t()) * scale[None, :]).bfloat16()
    torch.testing.assert_close(output, expected, atol=2e-2, rtol=2e-2)


def test_marlin_resident_w4_feeds_exact_signed_a8_tensor_core_tile() -> None:
    """One Marlin W4 bitstream must serve A8 without a converted weight copy."""

    torch.manual_seed(20260803)
    qinput = torch.randint(-127, 128, (16, 128), device="cuda", dtype=torch.int8)
    qweight = torch.randint(-7, 8, (256, 128), device="cuda", dtype=torch.int8)
    packed, _ = dyq_runtime.pack_marlin_oracle(
        qweight, torch.ones(256, device="cuda", dtype=torch.float16)
    )
    output = torch.empty(16, 256, device="cuda", dtype=torch.int32)
    dyq_runtime._C.marlin_w4a8_tile_int32_out(qinput, packed, output)
    expected = qinput.cpu().int() @ qweight.cpu().int().t()
    assert torch.equal(output.cpu(), expected)


def test_canonical_resident_w4_feeds_marlin_bf16_compute() -> None:
    """Canonical W4 must feed the native BF16 path without a weight copy."""

    m, n, k = 10, 256, 1024
    torch.manual_seed(20260805)
    x = (torch.randn(m, k, device="cuda", dtype=torch.bfloat16) / 8).contiguous()
    qweight = torch.randint(-7, 8, (n, k), device="cuda", dtype=torch.int8)
    scale = (torch.rand(n, device="cuda", dtype=torch.float32) / 64).contiguous()
    packed_weight = dyq_runtime._C.pack_int4(qweight)
    # Marlin's epilogue consumes scales in its fragment-column order.  This is
    # small metadata, not a second weight representation.
    _, packed_scale = dyq_runtime.pack_marlin_oracle(qweight, scale.half())
    workspace = torch.zeros(n // 128 * 16, device="cuda", dtype=torch.int32)
    output = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
    dyq_runtime._C.marlin_canonical_w4bf16_out(
        x, packed_weight, packed_scale, workspace, output
    )
    expected = ((x.float() @ qweight.float().t()) * scale[None, :]).bfloat16()
    torch.testing.assert_close(output, expected, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("k", [2048, 4096])
def test_canonical_w4a16_n8_matches_exact_n16_path(k: int) -> None:
    """The production N8 tile changes scheduling, not A16 arithmetic."""

    m, n = 10, 1024
    torch.manual_seed(31 + k)
    x = (torch.randn(m, k, device="cuda", dtype=torch.bfloat16) / 8).contiguous()
    qweight = torch.randint(-7, 8, (n, k), device="cuda", dtype=torch.int8)
    scale = (torch.rand(n, device="cuda", dtype=torch.float32) / 64).contiguous()
    packed_weight = dyq_runtime._C.pack_int4(qweight)
    expected = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
    actual = torch.empty_like(expected)

    dyq_runtime._C.canonical_w4bf16_compact_narrow_variant_out(
        x, packed_weight, scale, expected, k, 0
    )
    dyq_runtime._C.canonical_w4bf16_compact_narrow_variant_out(
        x, packed_weight, scale, actual, k, 1
    )

    assert torch.equal(actual, expected)


@pytest.mark.parametrize("m,n,k", [(128, 256, 1024), (129, 256, 2048)])
def test_canonical_w4a16_producer_consumer_matches_weight_only_oracle(
    m: int, n: int, k: int
) -> None:
    """One decoded W4 tile is shared by all large-M consumer warps."""

    torch.manual_seed(17 * m + n + k)
    x = (torch.randn(m, k, device="cuda", dtype=torch.bfloat16) / 8).contiguous()
    qweight = torch.randint(-7, 8, (n, k), device="cuda", dtype=torch.int8)
    scale = (torch.rand(n, device="cuda", dtype=torch.float32) / 64).contiguous()
    packed_weight = dyq_runtime._C.pack_int4(qweight)
    output = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
    pointer = output.data_ptr()

    dyq_runtime._C.canonical_w4a16_pc_scaled_out(
        x, packed_weight, scale, output, k
    )

    expected = ((x.float() @ qweight.float().t()) * scale[None, :]).bfloat16()
    assert output.data_ptr() == pointer
    torch.testing.assert_close(output, expected, atol=2e-2, rtol=2e-2)


def test_marlin_resident_w4_feeds_exact_a4_tensor_core_tile() -> None:
    """The same Marlin bitstream must feed native S4xS4 without conversion."""

    torch.manual_seed(20260804)
    qinput = torch.randint(-7, 8, (16, 128), device="cuda", dtype=torch.int8)
    qweight = torch.randint(-7, 8, (256, 128), device="cuda", dtype=torch.int8)
    packed_input = dyq_runtime._C.pack_int4(qinput)
    packed_weight, _ = dyq_runtime.pack_marlin_oracle(
        qweight, torch.ones(256, device="cuda", dtype=torch.float16)
    )
    output = torch.empty(16, 256, device="cuda", dtype=torch.int32)
    dyq_runtime._C.marlin_w4a4_tile_int32_out(
        packed_input, packed_weight, output
    )
    expected = qinput.cpu().int() @ qweight.cpu().int().t()
    assert torch.equal(output.cpu(), expected)


@pytest.mark.parametrize("n,k", [(8, 64), (256, 1024), (512, 2048)])
def test_mma_native_w4_feeds_exact_a4_and_a8(n: int, k: int) -> None:
    """One non-duplicated W4 fragment stream must feed both integer MMAs."""

    torch.manual_seed(20260806 + n + k)
    qweight = torch.randint(-7, 8, (n, k), device="cuda", dtype=torch.int8)
    packed_weight = dyq_runtime.pack_mma_s4_fragment(qweight)

    qinput4 = torch.randint(-7, 8, (16, k), device="cuda", dtype=torch.int8)
    packed_input4 = dyq_runtime._C.pack_int4(qinput4)
    output4 = torch.empty(16, n, device="cuda", dtype=torch.int32)
    dyq_runtime._C.mma_native_w4a4_m16_int32_out(
        packed_input4, packed_weight, output4, k
    )

    qinput8 = torch.randint(-127, 128, (16, k), device="cuda", dtype=torch.int8)
    output8 = torch.empty(16, n, device="cuda", dtype=torch.int32)
    dyq_runtime._C.mma_native_w4a8_m16_int32_out(
        qinput8, packed_weight, output8, k
    )

    expected4 = qinput4.cpu().int() @ qweight.cpu().int().t()
    expected8 = qinput8.cpu().int() @ qweight.cpu().int().t()
    assert packed_weight.numel() * packed_weight.element_size() == qweight.numel() // 2
    assert torch.equal(output4.cpu(), expected4)
    assert torch.equal(output8.cpu(), expected8)


@pytest.mark.parametrize("n,k", [(8, 64), (256, 1024), (512, 2048)])
def test_mma_native_w4_feeds_bf16_without_weight_expansion(n: int, k: int) -> None:
    torch.manual_seed(20260807 + n + k)
    qweight = torch.randint(-7, 8, (n, k), device="cuda", dtype=torch.int8)
    packed_weight = dyq_runtime.pack_mma_s4_fragment(qweight)
    input_bf16 = (torch.randn(16, k, device="cuda") / 8).bfloat16()
    output = torch.empty(16, n, device="cuda", dtype=torch.float32)

    dyq_runtime._C.mma_native_w4bf16_m16_float_out(
        input_bf16, packed_weight, output, k
    )

    expected = input_bf16.float().cpu() @ qweight.float().cpu().t()
    assert packed_weight.numel() * packed_weight.element_size() == qweight.numel() // 2
    torch.testing.assert_close(output.cpu(), expected, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("m,n,k", [(10, 256, 1024), (129, 512, 2048)])
def test_mma_native_scaled_a4_a8_match_canonical_qdq(
    m: int, n: int, k: int
) -> None:
    torch.manual_seed(20260808 + m + n + k)
    qweight = torch.randint(-7, 8, (n, k), device="cuda", dtype=torch.int8)
    native_weight = dyq_runtime.pack_mma_s4_fragment(qweight)
    canonical_weight = dyq_runtime._C.pack_int4(qweight)
    weight_scale = torch.rand(n, device="cuda", dtype=torch.float32) / 64

    qinput4 = torch.randint(-7, 8, (m, k), device="cuda", dtype=torch.int8)
    packed_input4 = dyq_runtime._C.pack_int4(qinput4)
    input_scale4 = torch.rand(m, device="cuda", dtype=torch.float32) / 7
    native4 = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
    canonical4 = torch.empty_like(native4)
    dyq_runtime._C.mma_native_w4a4_scaled_out(
        packed_input4, input_scale4, native_weight, weight_scale, native4, k
    )
    dyq_runtime._C.cutlass_w4a4_scaled_out(
        packed_input4, input_scale4, canonical_weight, weight_scale, canonical4, k
    )

    qinput8 = torch.randint(-127, 128, (m, k), device="cuda", dtype=torch.int8)
    input_scale8 = torch.rand(m, device="cuda", dtype=torch.float32) / 127
    native8 = torch.empty_like(native4)
    canonical8 = torch.empty_like(native4)
    dyq_runtime._C.mma_native_w4a8_scaled_out(
        qinput8, input_scale8, native_weight, weight_scale, native8, k
    )
    dyq_runtime._C.cutlass_w4a8_signed_scaled_out(
        qinput8, input_scale8, canonical_weight, weight_scale, canonical8, k
    )

    assert torch.equal(native4, canonical4)
    assert torch.equal(native8, canonical8)


@pytest.mark.parametrize("m,n,k", [(10, 256, 1024), (129, 512, 2048)])
def test_compact_canonical_w4bf16_matches_weight_only_oracle(
    m: int, n: int, k: int
) -> None:
    torch.manual_seed(20260809 + m + n + k)
    input_bf16 = (torch.randn(m, k, device="cuda") / 8).bfloat16()
    qweight = torch.randint(-7, 8, (n, k), device="cuda", dtype=torch.int8)
    packed_weight = dyq_runtime._C.pack_int4(qweight)
    weight_scale = torch.rand(n, device="cuda", dtype=torch.float32) / 64
    output = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)

    dyq_runtime._C.canonical_w4bf16_compact_scaled_out(
        input_bf16, packed_weight, weight_scale, output, k
    )

    expected = (
        (input_bf16.float() @ qweight.float().t()) * weight_scale[None, :]
    ).bfloat16()
    torch.testing.assert_close(output, expected, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize(
    "m,n,k", [(10, 256, 1024), (17, 256, 2048), (128, 512, 1024)]
)
def test_marlin_resident_w4a4_matches_canonical_scaled_path(
    m: int, n: int, k: int
) -> None:
    torch.manual_seed(2 * m + 5 * n + k)
    qinput = torch.randint(-7, 8, (m, k), device="cuda", dtype=torch.int8)
    qweight = torch.randint(-7, 8, (n, k), device="cuda", dtype=torch.int8)
    input_scale = torch.rand(m, device="cuda", dtype=torch.float32) / 7
    weight_scale = torch.rand(n, device="cuda", dtype=torch.float32) / 7
    packed_input = dyq_runtime._C.pack_int4(qinput)
    marlin_weight, _ = dyq_runtime.pack_marlin_oracle(
        qweight, weight_scale.half()
    )
    actual = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
    dyq_runtime._C.marlin_w4a4_scaled_out(
        packed_input, input_scale, marlin_weight, weight_scale, actual, k
    )
    canonical = torch.empty_like(actual)
    dyq_runtime._C.cutlass_w4a4_scaled_out(
        packed_input,
        input_scale,
        dyq_runtime._C.pack_int4(qweight),
        weight_scale,
        canonical,
        k,
    )
    assert torch.equal(actual, canonical)


@pytest.mark.parametrize(
    "m,n,k", [(10, 256, 1024), (17, 256, 2048), (128, 512, 1024)]
)
def test_marlin_resident_w4a8_matches_canonical_scaled_path(
    m: int, n: int, k: int
) -> None:
    torch.manual_seed(m + 3 * n + k)
    qinput = torch.randint(-127, 128, (m, k), device="cuda", dtype=torch.int8)
    qweight = torch.randint(-7, 8, (n, k), device="cuda", dtype=torch.int8)
    input_scale = torch.rand(m, device="cuda", dtype=torch.float32) / 127
    weight_scale = torch.rand(n, device="cuda", dtype=torch.float32) / 7
    marlin_weight, _ = dyq_runtime.pack_marlin_oracle(
        qweight, weight_scale.half()
    )
    actual = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
    dyq_runtime._C.marlin_w4a8_scaled_out(
        qinput, input_scale, marlin_weight, weight_scale, actual
    )
    canonical = torch.empty_like(actual)
    dyq_runtime._C.cutlass_w4a8_signed_scaled_out(
        qinput,
        input_scale,
        dyq_runtime._C.pack_int4(qweight),
        weight_scale,
        canonical,
        k,
    )
    assert torch.equal(actual, canonical)


@pytest.mark.parametrize("variant", [0, 1, 2, 3])
@pytest.mark.parametrize("m,n,k", [(10, 256, 1024), (129, 256, 1024)])
def test_marlin_w4a8_precompiled_variants_are_exact(
    variant: int, m: int, n: int, k: int
) -> None:
    torch.manual_seed(10000 * variant + m + n + k)
    qinput = torch.randint(-127, 128, (m, k), device="cuda", dtype=torch.int8)
    qweight = torch.randint(-7, 8, (n, k), device="cuda", dtype=torch.int8)
    input_scale = torch.rand(m, device="cuda", dtype=torch.float32) / 127
    weight_scale = torch.rand(n, device="cuda", dtype=torch.float32) / 7
    marlin_weight, _ = dyq_runtime.pack_marlin_oracle(
        qweight, weight_scale.half()
    )
    actual = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
    dyq_runtime._C.marlin_w4a8_scaled_variant_out(
        qinput, input_scale, marlin_weight, weight_scale, actual, variant
    )
    canonical = torch.empty_like(actual)
    dyq_runtime._C.cutlass_w4a8_signed_scaled_out(
        qinput,
        input_scale,
        dyq_runtime._C.pack_int4(qweight),
        weight_scale,
        canonical,
        k,
    )
    assert torch.equal(actual, canonical)


@pytest.mark.parametrize("variant", [0, 1, 2])
@pytest.mark.parametrize("m,n,k", [(10, 256, 1024), (129, 256, 1024)])
def test_marlin_w4a4_precompiled_variants_are_exact(
    variant: int, m: int, n: int, k: int
) -> None:
    torch.manual_seed(20000 * variant + m + n + k)
    qinput = torch.randint(-7, 8, (m, k), device="cuda", dtype=torch.int8)
    qweight = torch.randint(-7, 8, (n, k), device="cuda", dtype=torch.int8)
    input_scale = torch.rand(m, device="cuda", dtype=torch.float32) / 7
    weight_scale = torch.rand(n, device="cuda", dtype=torch.float32) / 7
    packed_input = dyq_runtime._C.pack_int4(qinput)
    marlin_weight, _ = dyq_runtime.pack_marlin_oracle(
        qweight, weight_scale.half()
    )
    actual = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
    dyq_runtime._C.marlin_w4a4_scaled_variant_out(
        packed_input,
        input_scale,
        marlin_weight,
        weight_scale,
        actual,
        k,
        variant,
    )
    canonical = torch.empty_like(actual)
    dyq_runtime._C.cutlass_w4a4_scaled_out(
        packed_input,
        input_scale,
        dyq_runtime._C.pack_int4(qweight),
        weight_scale,
        canonical,
        k,
    )
    assert torch.equal(actual, canonical)


@pytest.mark.parametrize("m,k", [(10, 1024), (128, 2048)])
@pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float32])
def test_fused_rmsnorm_paths_match_openpi_definition(
    m: int, k: int, weight_dtype: torch.dtype
) -> None:
    epsilon = 1e-6
    torch.manual_seed(1000 + m + k)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    weight = (
        torch.randn(k, device="cuda", dtype=torch.bfloat16) / 32
    ).to(weight_dtype).contiguous()
    normalized = (
        x.float()
        * torch.rsqrt(torch.mean(torch.square(x.float()), dim=-1, keepdim=True) + epsilon)
        * (1.0 + weight.float())
    ).bfloat16()
    expected_inverse = torch.rsqrt(
        torch.mean(torch.square(x.float()), dim=-1) + epsilon
    )
    inverse = torch.empty(m, device="cuda", dtype=torch.float32)

    packed = torch.empty(m, k // 2, device="cuda", dtype=torch.uint8)
    scale4 = torch.empty(m, device="cuda", dtype=torch.float32)
    dyq_runtime._C.rmsnorm_quantize_pack_int4_out(
        x, weight, epsilon, inverse, scale4, packed
    )
    expected_packed, expected_scale4 = dyq_runtime._C.quantize_pack_int4(normalized)
    assert torch.equal(packed, expected_packed)
    assert torch.equal(scale4, expected_scale4)
    assert torch.equal(inverse, expected_inverse)
    qinput8 = torch.empty(m, k, device="cuda", dtype=torch.int8)
    scale8 = torch.empty(m, device="cuda", dtype=torch.float32)
    half_scale8 = torch.empty(m, device="cuda", dtype=torch.float16)
    sum8 = torch.empty(m, device="cuda", dtype=torch.float16)
    dyq_runtime._C.rmsnorm_quantize_int8_qserve_out(
        x, weight, epsilon, inverse, scale8, qinput8, half_scale8, sum8
    )
    expected_qinput8, expected_scale8 = dyq_runtime._C.quantize_activation(normalized, 8)
    assert torch.equal(qinput8, expected_qinput8)
    assert torch.equal(scale8, expected_scale8)
    torch.testing.assert_close(half_scale8, expected_scale8.half())
    torch.testing.assert_close(
        sum8, (qinput8.float().sum(dim=1) * scale8).half()
    )
    signed_qinput8 = torch.empty_like(qinput8)
    signed_scale8 = torch.empty_like(scale8)
    signed_inverse = torch.empty_like(inverse)
    dyq_runtime._C.rmsnorm_quantize_int8_signed_out(
        x, weight, epsilon, signed_inverse, signed_scale8, signed_qinput8
    )
    assert torch.equal(signed_qinput8, qinput8)
    assert torch.equal(signed_scale8, scale8)
    assert torch.equal(signed_inverse, inverse)
    output16 = torch.empty_like(x)
    dyq_runtime._C.rmsnorm_bf16_out(x, weight, epsilon, inverse, output16)
    assert torch.equal(output16, normalized)
    assert torch.equal(inverse, expected_inverse)


def test_prefix_rmsnorm_dual_int4_register_matches_generic_bitwise() -> None:
    m, k = 544, 2048
    epsilon = 1e-6
    torch.manual_seed(20260809)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    weight = (
        torch.randn(k, device="cuda", dtype=torch.bfloat16) / 32
    ).contiguous()
    generic_inverse = torch.empty(m, device="cuda", dtype=torch.float32)
    register_inverse = torch.empty_like(generic_inverse)
    generic_scale = torch.empty_like(generic_inverse)
    register_scale = torch.empty_like(generic_inverse)
    generic_low = torch.empty(m, k // 2, device="cuda", dtype=torch.uint8)
    generic_high = torch.empty_like(generic_low)
    register_low = torch.empty_like(generic_low)
    register_high = torch.empty_like(generic_low)

    dyq_runtime._C.rmsnorm_quantize_dual_int4_out(
        x, weight, epsilon, generic_inverse, generic_scale,
        generic_low, generic_high, 256,
    )
    dyq_runtime._C.rmsnorm_quantize_dual_int4_register_out(
        x, weight, epsilon, register_inverse, register_scale,
        register_low, register_high,
    )

    assert torch.equal(register_inverse, generic_inverse)
    assert torch.equal(register_scale, generic_scale)
    assert torch.equal(register_low, generic_low)
    assert torch.equal(register_high, generic_high)


def test_prefix_rmsnorm_signed_a8_register_matches_generic_bitwise() -> None:
    m, k = 544, 2048
    epsilon = 1e-6
    torch.manual_seed(20260810)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    weight = (
        torch.randn(k, device="cuda", dtype=torch.bfloat16) / 32
    ).contiguous()
    generic_inverse = torch.empty(m, device="cuda", dtype=torch.float32)
    register_inverse = torch.empty_like(generic_inverse)
    generic_scale = torch.empty_like(generic_inverse)
    register_scale = torch.empty_like(generic_inverse)
    generic_q = torch.empty(m, k, device="cuda", dtype=torch.int8)
    register_q = torch.empty_like(generic_q)

    dyq_runtime._C.rmsnorm_quantize_int8_signed_out(
        x, weight, epsilon, generic_inverse, generic_scale, generic_q, 256,
    )
    for _ in range(20):
        dyq_runtime._C.rmsnorm_quantize_int8_signed_register_out(
            x, weight, epsilon, register_inverse, register_scale, register_q,
        )
        assert torch.equal(register_inverse, generic_inverse)
        assert torch.equal(register_scale, generic_scale)
        assert torch.equal(register_q, generic_q)


@pytest.mark.parametrize("parameter_dtype", [torch.bfloat16, torch.float32])
def test_fused_adarms_paths_match_pi05_definition(
    parameter_dtype: torch.dtype,
) -> None:
    m, k = 10, 1024
    epsilon = 1e-6
    torch.manual_seed(20260803)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    modulation_scale = (
        torch.randn(k, device="cuda", dtype=torch.bfloat16) / 16
    ).to(parameter_dtype).contiguous()
    modulation_shift = (
        torch.randn(k, device="cuda", dtype=torch.bfloat16) / 16
    ).to(parameter_dtype).contiguous()
    normalized = (
        x.float()
        * torch.rsqrt(torch.mean(torch.square(x.float()), dim=-1, keepdim=True) + epsilon)
        * (1.0 + modulation_scale.float())
        + modulation_shift.float()
    ).bfloat16()
    expected_inverse = torch.rsqrt(
        torch.mean(torch.square(x.float()), dim=-1) + epsilon
    )
    inverse = torch.empty(m, device="cuda", dtype=torch.float32)

    packed = torch.empty(m, k // 2, device="cuda", dtype=torch.uint8)
    scale4 = torch.empty(m, device="cuda", dtype=torch.float32)
    expected_packed, expected_scale4 = dyq_runtime._C.quantize_pack_int4(normalized)
    # The fixed M10/K1024 production path caches normalized values in
    # registers.  Repeat the launch so this test also catches inter-warp
    # shared-memory lifetime races, which a single invocation can miss.
    for _ in range(20):
        dyq_runtime._C.adarms_quantize_pack_int4_out(
            x,
            modulation_scale,
            modulation_shift,
            epsilon,
            inverse,
            scale4,
            packed,
        )
        assert torch.equal(packed, expected_packed)
        assert torch.equal(scale4, expected_scale4)
        assert torch.equal(inverse, expected_inverse)

    # The production Flow MLP variant additionally prefetches the following
    # GateUp W4 matrix.  Prefetching is advisory and must not alter any QDQ
    # output, scale, or RMS statistic.
    gate_up_weight = torch.randint(
        0, 256, (8192, k // 2), device="cuda", dtype=torch.uint8
    )
    prefetch_inverse = torch.empty_like(inverse)
    prefetch_scale4 = torch.empty_like(scale4)
    prefetch_packed = torch.empty_like(packed)
    for _ in range(20):
        dyq_runtime._C.adarms_quantize_pack_int4_flow_prefetch_out(
            x,
            modulation_scale,
            modulation_shift,
            epsilon,
            prefetch_inverse,
            prefetch_scale4,
            prefetch_packed,
            gate_up_weight,
        )
        assert torch.equal(prefetch_packed, expected_packed)
        assert torch.equal(prefetch_scale4, expected_scale4)
        assert torch.equal(prefetch_inverse, expected_inverse)

    qinput8 = torch.empty(m, k, device="cuda", dtype=torch.int8)
    scale8 = torch.empty(m, device="cuda", dtype=torch.float32)
    half_scale8 = torch.empty(m, device="cuda", dtype=torch.float16)
    sum8 = torch.empty(m, device="cuda", dtype=torch.float16)
    dyq_runtime._C.adarms_quantize_int8_qserve_out(
        x,
        modulation_scale,
        modulation_shift,
        epsilon,
        inverse,
        scale8,
        qinput8,
        half_scale8,
        sum8,
    )
    expected_qinput8, expected_scale8 = dyq_runtime._C.quantize_activation(normalized, 8)
    assert torch.equal(qinput8, expected_qinput8)
    assert torch.equal(scale8, expected_scale8)
    torch.testing.assert_close(half_scale8, expected_scale8.half())
    torch.testing.assert_close(sum8, (qinput8.float().sum(dim=1) * scale8).half())
    signed_qinput8 = torch.empty_like(qinput8)
    signed_scale8 = torch.empty_like(scale8)
    signed_inverse = torch.empty_like(inverse)
    dyq_runtime._C.adarms_quantize_int8_signed_out(
        x,
        modulation_scale,
        modulation_shift,
        epsilon,
        signed_inverse,
        signed_scale8,
        signed_qinput8,
    )
    assert torch.equal(signed_qinput8, qinput8)
    assert torch.equal(signed_scale8, scale8)
    assert torch.equal(signed_inverse, inverse)

    output16 = torch.empty_like(x)
    dyq_runtime._C.adarms_bf16_out(
        x, modulation_scale, modulation_shift, epsilon, inverse, output16
    )
    assert torch.equal(output16, normalized)
    assert torch.equal(inverse, expected_inverse)


def test_native_gpu_keepalive_is_async_and_preserves_anchor() -> None:
    anchor = torch.tensor([37], dtype=torch.uint8, device="cuda")
    stream = torch.cuda.Stream()
    finished = torch.cuda.Event(enable_timing=False)
    with torch.cuda.stream(stream):
        dyq_runtime._C.gpu_keepalive_cycles(anchor, 1_000_000)
        finished.record(stream)
    finished.synchronize()
    assert int(anchor.item()) == 37


def test_native_l2_prefetch_is_side_effect_free() -> None:
    torch.manual_seed(20260811)
    allocation = torch.randint(
        0, 256, (4 * 1024 * 1024,), device="cuda", dtype=torch.uint8
    )
    expected = allocation.clone()
    dyq_runtime._C.prefetch_l2_cache_lines(
        allocation, 128, allocation.numel() - 128
    )
    torch.cuda.synchronize()
    assert torch.equal(allocation, expected)


def test_native_gpu_keepalive_can_be_interrupted() -> None:
    stop_flag = torch.zeros(1, dtype=torch.int32, device="cuda")
    keepalive_stream = torch.cuda.Stream()
    control_stream = torch.cuda.Stream(priority=-1)
    finished = torch.cuda.Event(enable_timing=False)
    with torch.cuda.stream(keepalive_stream):
        dyq_runtime._C.gpu_keepalive_until_stopped(
            stop_flag, 10_000_000_000
        )
        finished.record(keepalive_stream)
    with torch.cuda.stream(control_stream):
        stop_flag.fill_(1)
    control_stream.synchronize()
    finished.synchronize()
    assert int(stop_flag.item()) == 1


def test_native_gpu_keepalive_mapped_host_flag_can_be_interrupted() -> None:
    anchor = torch.empty(1, dtype=torch.uint8, device="cuda")
    stop_flag = dyq_runtime._C.make_mapped_keepalive_flag(anchor)
    assert stop_flag.device.type == "cpu"
    assert stop_flag.dtype == torch.int32
    keepalive_stream = torch.cuda.Stream()
    finished = torch.cuda.Event(enable_timing=False)
    stop_flag[0] = 0
    with torch.cuda.stream(keepalive_stream):
        dyq_runtime._C.gpu_keepalive_until_host_stopped(
            anchor, stop_flag, 10_000_000_000
        )
        finished.record(keepalive_stream)
    stop_flag[0] = 1
    finished.synchronize()
    assert int(stop_flag.item()) == 1


@pytest.mark.parametrize("prefix_bits", [2, 4, 8, 16])
@pytest.mark.parametrize("flow_bits", [2, 4, 8, 16])
def test_graph_dispatcher_selects_all_precision_plans(
    prefix_bits: int, flow_bits: int
) -> None:
    selected = dyq_runtime._C.graph_dispatcher_self_test(prefix_bits, flow_bits)
    assert selected == [prefix_bits, flow_bits]


def test_graph_dispatcher_survives_1000_random_precision_switches() -> None:
    generator = torch.Generator().manual_seed(20260803)
    choices = torch.tensor([2, 4, 8, 16], dtype=torch.int64)
    prefix = choices[torch.randint(0, 4, (1000,), generator=generator)].tolist()
    flow = choices[torch.randint(0, 4, (1000,), generator=generator)].tolist()
    observed = dyq_runtime._C.graph_dispatcher_sequence_test(prefix, flow)
    expected = [value for pair in zip(prefix, flow, strict=True) for value in pair]
    assert observed == expected
