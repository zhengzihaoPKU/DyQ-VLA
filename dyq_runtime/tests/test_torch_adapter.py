from __future__ import annotations

import pytest
import torch

import dyq_runtime
from dyq_runtime.torch_adapter import _resolve_flow_bf16_layer_scopes


def test_flow_bf16_component_scopes_preserve_legacy_default() -> None:
    gate_up, down = _resolve_flow_bf16_layer_scopes((0, 3, 7), None, None)
    assert gate_up == {0, 3, 7}
    assert down == {0, 3, 7}


def test_flow_bf16_component_scopes_can_be_refined_independently() -> None:
    gate_up, down = _resolve_flow_bf16_layer_scopes(
        (0, 3, 7), (0, 7), (3,)
    )
    assert gate_up == {0, 7}
    assert down == {3}


def test_flow_bf16_component_scopes_reject_invalid_layers() -> None:
    with pytest.raises(ValueError, match=r"\[0, 17\]"):
        _resolve_flow_bf16_layer_scopes((), (18,), ())


class _TestRMSNorm(torch.nn.Module):
    def __init__(
        self,
        dim: int,
        *,
        adaptive: bool = False,
        parameter_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.eps = 1e-6
        self.dim = dim
        self.cond_dim = dim if adaptive else None
        if adaptive:
            self.dense = torch.nn.Linear(
                dim, 3 * dim, bias=True, device="cuda", dtype=parameter_dtype
            )
            self.weight = None
        else:
            self.weight = torch.nn.Parameter(
                torch.randn(dim, device="cuda", dtype=torch.bfloat16) / 32
            )
            self.dense = None

    def forward(
        self, value: torch.Tensor, cond: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        normalized = value * torch.rsqrt(
            torch.mean(torch.square(value.float()), dim=-1, keepdim=True) + self.eps
        )
        if self.dense is None:
            return (normalized * (1 + self.weight.float())).bfloat16(), None
        modulation = self.dense(cond).unsqueeze(1)
        scale, shift, gate = torch.chunk(modulation, 3, dim=-1)
        return (
            (normalized * (1 + scale.float()) + shift.float()).bfloat16(),
            gate.bfloat16(),
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("bits", [2, 4, 8, 16])
def test_packed_w4_linear_matches_exact_native_definition(bits: int) -> None:
    torch.manual_seed(20260804 + bits)
    linear = torch.nn.Linear(1024, 256, bias=False, device="cuda", dtype=torch.bfloat16)
    module = dyq_runtime.PackedW4Linear.from_linear(
        linear, activation_bits=bits, stage="flow"
    )
    value = (torch.randn(2, 5, 1024, device="cuda") / 8).bfloat16()
    actual = module(value)

    matrix = value.reshape(-1, 1024)
    output = torch.empty(10, 256, device="cuda", dtype=torch.bfloat16)
    if bits == 2:
        packed2, scale = dyq_runtime._C.quantize_pack_int2(matrix)
        quantized = torch.empty(
            matrix.shape[0], 512, device="cuda", dtype=torch.uint8
        )
        dyq_runtime._C.expand_int2_to_int4_out(packed2, quantized, 1024)
        dyq_runtime._C.cutlass_w4a4_scaled_out(
            quantized, scale, module.packed_weight, module.weight_scale, output, 1024
        )
    elif bits == 4:
        quantized, scale = dyq_runtime._C.quantize_pack_int4(matrix)
        dyq_runtime._C.cutlass_w4a4_scaled_out(
            quantized, scale, module.packed_weight, module.weight_scale, output, 1024
        )
    elif bits == 8:
        quantized, scale = dyq_runtime._C.quantize_activation(matrix, 8)
        dyq_runtime._C.cutlass_w4a8_signed_scaled_out(
            quantized, scale, module.packed_weight, module.weight_scale, output, 1024
        )
    else:
        dyq_runtime._C.marlin_canonical_w4bf16_out(
            matrix,
            module.packed_weight,
            module.weight_scale_fp16,
            module.a16_workspace,
            output,
        )
    torch.cuda.synchronize()
    if bits == 16:
        slow_oracle = torch.empty_like(output)
        dyq_runtime._C.cutlass_w4a16_scaled_out(
            matrix,
            module.packed_weight,
            module.weight_scale,
            slow_oracle,
            1024,
        )
        torch.cuda.synchronize()
        torch.testing.assert_close(
            actual, slow_oracle.reshape_as(actual), atol=2e-2, rtol=2e-2
        )
    else:
        assert torch.equal(actual, output.reshape_as(actual))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_a16_direct_tail_output_eliminates_copy_without_changing_values() -> None:
    torch.manual_seed(20261001)
    linear = torch.nn.Linear(
        1024, 256, bias=False, device="cuda", dtype=torch.bfloat16
    )
    module = dyq_runtime.PackedW4Linear.from_linear(
        linear, activation_bits=16, stage="prefix"
    )
    value = (torch.randn(18, 1024, device="cuda") / 8).bfloat16()
    module.a16_direct_tail_output = False
    expected = module(value)
    module.a16_direct_tail_output = True
    actual = module(value)
    torch.cuda.synchronize()
    assert torch.equal(actual, expected)


def test_set_precision_plan_changes_only_packed_modules() -> None:
    packed = torch.zeros(64, 32, dtype=torch.uint8)
    scale = torch.ones(64)
    model = torch.nn.Sequential(
        dyq_runtime.PackedW4Linear(
            packed, scale, logical_k=64, activation_bits=4, stage="prefix"
        ),
        dyq_runtime.PackedW4Linear(
            packed, scale, logical_k=64, activation_bits=4, stage="flow"
        ),
    )
    dyq_runtime.set_precision_plan(model, dyq_runtime.PrecisionPlan(8, 16))
    assert model[0].activation_bits == 8
    assert model[1].activation_bits == 16


def test_a2_plan_keeps_ineligible_runtime_modules_on_a4() -> None:
    packed = torch.zeros(64, 32, dtype=torch.uint8)
    scale = torch.ones(64)
    gate_up = dyq_runtime.PackedW4Linear(
        packed, scale, logical_k=64, activation_bits=4, stage="prefix"
    )
    qkv = dyq_runtime.PackedW4Linear(
        packed, scale, logical_k=64, activation_bits=4, stage="prefix"
    )
    flow = dyq_runtime.PackedW4Linear(
        packed, scale, logical_k=64, activation_bits=4, stage="flow"
    )
    gate_up.a2_runtime_eligible = True
    qkv.a2_runtime_eligible = False
    flow.a2_runtime_eligible = False
    model = torch.nn.Sequential(gate_up, qkv, flow)

    dyq_runtime.set_precision_plan(model, dyq_runtime.PrecisionPlan(2, 2))

    assert gate_up.activation_bits == 2
    assert qkv.activation_bits == 4
    assert flow.activation_bits == 4


def test_a8_plan_keeps_component_ineligible_flow_module_on_a4() -> None:
    packed = torch.zeros(64, 32, dtype=torch.uint8)
    scale = torch.ones(64)
    gate_up = dyq_runtime.PackedW4Linear(
        packed, scale, logical_k=64, activation_bits=4, stage="flow"
    )
    down = dyq_runtime.PackedW4Linear(
        packed, scale, logical_k=64, activation_bits=4, stage="flow"
    )
    prefix = dyq_runtime.PackedW4Linear(
        packed, scale, logical_k=64, activation_bits=4, stage="prefix"
    )
    gate_up.a8_runtime_eligible = True
    down.a8_runtime_eligible = False
    prefix.a8_runtime_eligible = False
    model = torch.nn.Sequential(gate_up, down, prefix)

    dyq_runtime.set_precision_plan(model, dyq_runtime.PrecisionPlan(8, 8))

    assert gate_up.activation_bits == 8
    assert down.activation_bits == 4
    # Flow scoping must never leak into Prefix selection.
    assert prefix.activation_bits == 8


def test_a4_plan_keeps_component_ineligible_prefix_module_on_a8() -> None:
    packed = torch.zeros(64, 32, dtype=torch.uint8)
    scale = torch.ones(64)
    gate_up = dyq_runtime.PackedW4Linear(
        packed, scale, logical_k=64, activation_bits=8, stage="prefix"
    )
    down = dyq_runtime.PackedW4Linear(
        packed, scale, logical_k=64, activation_bits=8, stage="prefix"
    )
    flow = dyq_runtime.PackedW4Linear(
        packed, scale, logical_k=64, activation_bits=8, stage="flow"
    )
    gate_up.a4_runtime_eligible = True
    down.a4_runtime_eligible = False
    flow.a4_runtime_eligible = False
    model = torch.nn.Sequential(gate_up, down, flow)

    dyq_runtime.set_precision_plan(model, dyq_runtime.PrecisionPlan(4, 4))

    assert gate_up.activation_bits == 4
    assert down.activation_bits == 8
    # Prefix scoping must never leak into Flow selection.
    assert flow.activation_bits == 4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_sparse_a2_prefix_carrier_preserves_logical_shape() -> None:
    torch.manual_seed(20260811)
    source = _TestRMSNorm(1024)
    norm = dyq_runtime.PackedQuantizedRMSNorm(
        source, activation_bits=2, stage="prefix"
    )
    norm.a2_runtime_eligible = True
    linear = torch.nn.Linear(
        1024, 256, bias=False, device="cuda", dtype=torch.bfloat16
    )
    packed = dyq_runtime.PackedW4Linear.from_linear(
        linear, activation_bits=2, stage="prefix"
    )
    value = (torch.randn(2, 5, 1024, device="cuda") / 8).bfloat16()

    carrier, gate = norm(value)
    assert gate is None
    assert carrier.sparse_metadata is not None
    assert carrier.values.shape == (32, 256)
    assert carrier.scale.shape == (32,)
    assert carrier.logical_shape == value.shape

    actual = packed(carrier)
    physical = torch.empty(32, 256, device="cuda", dtype=torch.bfloat16)
    dyq_runtime._C.cutlass_sparse_w4a2_scaled_out(
        carrier.values,
        carrier.scale,
        carrier.sparse_metadata,
        packed.packed_weight,
        packed.weight_scale,
        physical,
        1024,
    )
    torch.cuda.synchronize()
    assert actual.shape == (2, 5, 256)
    assert torch.equal(actual, physical[:10].reshape_as(actual))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_precision_locked_final_norm_remains_a16() -> None:
    source = _TestRMSNorm(1024, adaptive=True, parameter_dtype=torch.float32)
    locked = dyq_runtime.PackedQuantizedRMSNorm(
        source,
        activation_bits=16,
        stage="flow",
        precision_locked=True,
    )
    model = torch.nn.Sequential(locked)
    dyq_runtime.set_precision_plan(model, dyq_runtime.PrecisionPlan(8, 4))
    assert locked.activation_bits == 16


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_fused_projection_group_executes_one_qkv_gemm() -> None:
    torch.manual_seed(20260814)
    linears = [
        torch.nn.Linear(1024, width, bias=False, device="cuda", dtype=torch.bfloat16)
        for width in (256, 128, 128)
    ]
    fused_weight = torch.cat([linear.weight.detach() for linear in linears])
    packed = dyq_runtime.quantize_weight_w4(fused_weight.float().cpu())
    group = dyq_runtime.PackedProjectionGroup(
        packed.data.cuda(),
        packed.scale.cuda(),
        logical_k=1024,
        output_splits=(256, 128, 128),
        activation_bits=8,
        stage="flow",
    )
    members = [dyq_runtime.PackedProjectionMember(group, index) for index in range(3)]
    value = (torch.randn(1, 10, 1024, device="cuda") / 8).bfloat16()
    actual = [member(value) for member in members]
    fused = torch.cat(actual, dim=-1)

    matrix = value.reshape(-1, 1024)
    qinput, scale = dyq_runtime._C.quantize_activation(matrix, 8)
    expected = torch.empty(10, 512, device="cuda", dtype=torch.bfloat16)
    dyq_runtime._C.cutlass_w4a8_signed_scaled_out(
        qinput,
        scale,
        group.linear.packed_weight,
        group.linear.weight_scale,
        expected,
        1024,
    )
    torch.cuda.synchronize()
    assert group.execution_count == 1
    assert torch.equal(fused, expected.reshape_as(fused))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("bits", [2, 4, 8, 16])
def test_packed_mlp_fuses_product_quantization_exactly(bits: int) -> None:
    torch.manual_seed(20260820 + bits)
    gate_up_linear = torch.nn.Linear(
        1024, 512, bias=False, device="cuda", dtype=torch.bfloat16
    )
    down_linear = torch.nn.Linear(
        256, 1024, bias=False, device="cuda", dtype=torch.bfloat16
    )
    gate_up_packed = dyq_runtime.quantize_weight_w4(
        gate_up_linear.weight.detach().float().cpu()
    )
    gate_up = dyq_runtime.PackedProjectionGroup(
        gate_up_packed.data.cuda(),
        gate_up_packed.scale.cuda(),
        logical_k=1024,
        output_splits=(256, 256),
        activation_bits=bits,
        stage="flow",
    )
    down = dyq_runtime.PackedW4Linear.from_linear(
        down_linear, activation_bits=bits, stage="flow"
    )
    module = dyq_runtime.PackedW4MLP(gate_up, down)
    value = (torch.randn(1, 10, 1024, device="cuda") / 8).bfloat16()

    projected = gate_up.linear(value)
    gate, up = projected.split(256, dim=-1)
    product = torch.nn.functional.gelu(gate, approximate="tanh") * up
    expected = down(product)
    actual = module(value)
    torch.cuda.synchronize()
    assert torch.equal(actual, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("bits", [2, 4, 8, 16])
def test_interleaved_gate_up_layout_is_exact(bits: int) -> None:
    torch.manual_seed(20261010 + bits)
    gate = torch.nn.Linear(
        1024, 256, bias=False, device="cuda", dtype=torch.bfloat16
    )
    up = torch.nn.Linear(
        1024, 256, bias=False, device="cuda", dtype=torch.bfloat16
    )
    down_linear = torch.nn.Linear(
        256, 1024, bias=False, device="cuda", dtype=torch.bfloat16
    )
    interleaved_weight = torch.stack(
        (gate.weight.detach(), up.weight.detach()), dim=1
    ).reshape(512, 1024)
    packed = dyq_runtime.quantize_weight_w4(interleaved_weight.float().cpu())
    gate_up = dyq_runtime.PackedProjectionGroup(
        packed.data.cuda(),
        packed.scale.cuda(),
        logical_k=1024,
        output_splits=(256, 256),
        activation_bits=bits,
        stage="flow",
        channel_layout="gate_up_interleaved_v1",
    )
    down = dyq_runtime.PackedW4Linear.from_linear(
        down_linear, activation_bits=bits, stage="flow"
    )
    module = dyq_runtime.PackedW4MLP(gate_up, down)
    value = (torch.randn(1, 10, 1024, device="cuda") / 8).bfloat16()

    projected = gate_up.linear(value)
    product = (
        torch.nn.functional.gelu(projected[..., 0::2], approximate="tanh")
        * projected[..., 1::2]
    )
    expected = down(product)
    actual = module(value)
    torch.cuda.synchronize()
    assert torch.equal(actual, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_independent_qdq_qkv_uses_zero_copy_member_slices_exactly() -> None:
    torch.manual_seed(20261101)
    widths = (1024, 128, 128)
    logical_k = 1024
    source = (torch.randn(sum(widths), logical_k) / 32).bfloat16()
    packed = dyq_runtime.quantize_weight_w4(source.float())
    group = dyq_runtime.PackedProjectionGroup(
        packed.data.cuda(),
        packed.scale.cuda(),
        logical_k=logical_k,
        output_splits=widths,
        activation_bits=16,
        stage="flow",
    )
    group.linear.a16_independent_qdq = True
    members = [dyq_runtime.PackedProjectionMember(group, index) for index in range(3)]
    value = (torch.randn(1, 10, logical_k, device="cuda") / 8).bfloat16()
    previous = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    try:
        actual = [member(value) for member in members]
        integer = packed.integer_weight().cuda().float()
        scale = packed.scale.cuda().float()
        dequantized = (integer * scale[:, None]).bfloat16()
        expected = [
            torch.nn.functional.linear(value, weight)
            for weight in dequantized.split(widths, dim=0)
        ]
        torch.cuda.synchronize()
    finally:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = previous
    assert group.execution_count == 3
    for result, reference in zip(actual, expected, strict=True):
        assert torch.equal(result, reference)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("bits", [2, 4, 8])
def test_packed_mlp_deferred_down_preserves_batch_shape(bits: int) -> None:
    torch.manual_seed(20260870 + bits)
    gate_up_linear = torch.nn.Linear(
        1024, 512, bias=False, device="cuda", dtype=torch.bfloat16
    )
    down_linear = torch.nn.Linear(
        256, 1024, bias=False, device="cuda", dtype=torch.bfloat16
    )
    gate_up_packed = dyq_runtime.quantize_weight_w4(
        gate_up_linear.weight.detach().float().cpu()
    )
    gate_up = dyq_runtime.PackedProjectionGroup(
        gate_up_packed.data.cuda(),
        gate_up_packed.scale.cuda(),
        logical_k=1024,
        output_splits=(256, 256),
        activation_bits=bits,
        stage="flow",
    )
    down = dyq_runtime.PackedW4Linear.from_linear(
        down_linear, activation_bits=bits, stage="flow"
    )
    module = dyq_runtime.PackedW4MLP(gate_up, down)
    value = (torch.randn(1, 10, 1024, device="cuda") / 8).bfloat16()
    residual = (torch.randn_like(value) / 8).bfloat16()
    projected = module(value)
    expected = residual + projected
    down.defer_residual = True
    deferred = module(value)
    assert isinstance(deferred, dyq_runtime.DeferredPackedResidual)
    actual = deferred.resolve_residual(residual, None)
    torch.cuda.synchronize()
    assert actual.shape == value.shape
    assert torch.equal(actual, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize(
    "adaptive,rows,hidden,parameter_dtype",
    [
        (False, 10, 1024, torch.bfloat16),
        (False, 968, 2048, torch.bfloat16),
        (True, 10, 1024, torch.bfloat16),
        (True, 10, 1024, torch.float32),
    ],
)
def test_packed_norm_a16_preserves_exact_bf16_boundary(
    adaptive: bool,
    rows: int,
    hidden: int,
    parameter_dtype: torch.dtype,
) -> None:
    torch.manual_seed(20260920 + int(adaptive))
    source = _TestRMSNorm(
        hidden, adaptive=adaptive, parameter_dtype=parameter_dtype
    )
    value = (torch.randn(1, rows, hidden, device="cuda") / 8).bfloat16()
    cond = (
        (torch.randn(1, hidden, device="cuda") / 8).to(parameter_dtype)
        if adaptive
        else None
    )
    expected, expected_gate = source(value, cond)
    packed_norm = dyq_runtime.PackedQuantizedRMSNorm(
        source,
        activation_bits=16,
        stage="flow" if adaptive else "prefix",
        audit_exact_qdq=True,
    )
    actual, actual_gate = packed_norm(value, cond)
    torch.cuda.synchronize()
    assert torch.equal(actual, expected)
    if adaptive:
        assert torch.equal(actual_gate, expected_gate)
    else:
        assert actual_gate is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("bits", [2, 4, 8, 16])
@pytest.mark.parametrize("parameter_dtype", [torch.bfloat16, torch.float32])
def test_adarms_modulation_cache_is_exact_and_skips_dense(
    bits: int, parameter_dtype: torch.dtype
) -> None:
    torch.manual_seed(20260930 + bits)
    source = _TestRMSNorm(
        1024, adaptive=True, parameter_dtype=parameter_dtype
    )
    module = dyq_runtime.PackedQuantizedRMSNorm(
        source, activation_bits=bits, stage="flow"
    )
    value = (torch.randn(1, 10, 1024, device="cuda") / 8).bfloat16()
    cond = (torch.randn(1, 1024, device="cuda") / 8).to(parameter_dtype)
    dense_calls = 0

    def count_dense_calls(*_: object) -> None:
        nonlocal dense_calls
        dense_calls += 1

    handle = module.dense.register_forward_hook(count_dense_calls)
    uncached, uncached_gate = module(value, cond)
    cache_bytes = module.precompute_modulation(cond)
    cached, cached_gate = module(value, cond)
    handle.remove()
    torch.cuda.synchronize()

    assert cache_bytes > 0
    assert dense_calls == 2  # uncached forward + one-time cache construction
    if isinstance(uncached, dyq_runtime.PackedActivation):
        assert isinstance(cached, dyq_runtime.PackedActivation)
        assert torch.equal(cached.values, uncached.values)
        assert torch.equal(cached.scale, uncached.scale)
    else:
        assert torch.equal(cached, uncached)
    assert torch.equal(cached_gate, uncached_gate)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("bits", [2, 4, 8])
@pytest.mark.parametrize(
    "adaptive,rows,hidden,parameter_dtype",
    [
        (False, 10, 1024, torch.bfloat16),
        (False, 968, 2048, torch.bfloat16),
        (True, 10, 1024, torch.bfloat16),
        (True, 10, 1024, torch.float32),
    ],
)
def test_packed_norm_feeds_prequantized_linear(
    bits: int,
    adaptive: bool,
    rows: int,
    hidden: int,
    parameter_dtype: torch.dtype,
) -> None:
    torch.manual_seed(20260830 + bits + int(adaptive))
    source = _TestRMSNorm(
        hidden, adaptive=adaptive, parameter_dtype=parameter_dtype
    )
    value = (torch.randn(1, rows, hidden, device="cuda") / 8).bfloat16()
    cond = (
        (torch.randn(1, hidden, device="cuda") / 8).to(parameter_dtype)
        if adaptive
        else None
    )
    expected_norm, expected_gate = source(value, cond)
    linear = dyq_runtime.PackedW4Linear.from_linear(
        torch.nn.Linear(
            hidden, 64, bias=False, device="cuda", dtype=torch.bfloat16
        ),
        activation_bits=bits,
        stage="flow" if adaptive else "prefix",
    )
    expected = linear(expected_norm)

    packed_norm = dyq_runtime.PackedQuantizedRMSNorm(
        source,
        activation_bits=bits,
        stage="flow" if adaptive else "prefix",
    )
    carrier, actual_gate = packed_norm(value, cond)
    assert isinstance(carrier, dyq_runtime.PackedActivation)
    if bits == 2:
        expected_values, expected_scale = dyq_runtime._C.quantize_pack_int2(
            expected_norm.reshape(-1, hidden)
        )
    elif bits == 4:
        expected_values, expected_scale = dyq_runtime._C.quantize_pack_int4(
            expected_norm.reshape(-1, hidden)
        )
    else:
        expected_values, expected_scale = dyq_runtime._C.quantize_activation(
            expected_norm.reshape(-1, hidden), 8
        )
    assert torch.equal(carrier.values, expected_values)
    assert torch.equal(carrier.scale, expected_scale)
    actual = linear(carrier)
    torch.cuda.synchronize()
    assert torch.equal(actual, expected)
    if adaptive:
        assert torch.equal(actual_gate, expected_gate)
    else:
        assert actual_gate is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("bits", [2, 4, 8])
@pytest.mark.parametrize("gated", [False, True])
def test_deferred_projection_fuses_residual_exactly(bits: int, gated: bool) -> None:
    torch.manual_seed(20260850 + bits + int(gated))
    module = dyq_runtime.PackedW4Linear.from_linear(
        torch.nn.Linear(
            1024, 256, bias=False, device="cuda", dtype=torch.bfloat16
        ),
        activation_bits=bits,
        stage="flow" if gated else "prefix",
    )
    value = (torch.randn(1, 10, 1024, device="cuda") / 8).bfloat16()
    residual = (torch.randn(1, 10, 256, device="cuda") / 8).bfloat16()
    gate = (
        (torch.randn(1, 1, 256, device="cuda") / 8).bfloat16()
        if gated
        else None
    )
    projected = module(value)
    expected = residual + projected if gate is None else residual + projected * gate
    module.defer_residual = True
    deferred = module(value)
    assert isinstance(deferred, dyq_runtime.DeferredPackedResidual)
    actual = deferred.resolve_residual(residual, gate)
    torch.cuda.synchronize()
    assert torch.equal(actual, expected)
