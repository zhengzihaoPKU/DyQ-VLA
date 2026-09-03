"""Scheduling-only optimizations for the fixed-shape pi0.5 MLP path."""

from __future__ import annotations

import re

import torch
import torch.nn.functional as F
from torch import nn


_FLOW_MLP = re.compile(
    r"paligemma_with_expert\.gemma_expert\.model\.layers\.(\d+)\.mlp$"
)


class _ParallelBF16GateUpMLP(nn.Module):
    """Run the original BF16 Gate and Up projections on two CUDA streams.

    This wrapper changes scheduling only.  It retains the original Linear
    modules, activation function, BF16 product boundary, and Down projection.
    The side stream is joined before either projection output is consumed, so
    the wrapper is safe to capture in the fixed CUDA graph.
    """

    def __init__(
        self,
        source: nn.Module,
        side_stream: torch.cuda.Stream,
        *,
        fuse_product: bool = False,
        defer_residual: bool = False,
    ) -> None:
        super().__init__()
        if not all(
            isinstance(getattr(source, name, None), nn.Linear)
            for name in ("gate_proj", "up_proj", "down_proj")
        ):
            raise TypeError("parallel BF16 Gate/Up requires three original Linear modules")
        self.gate_proj = source.gate_proj
        self.up_proj = source.up_proj
        self.down_proj = source.down_proj
        self.act_fn = source.act_fn
        self._side_stream = side_stream
        self.fuse_product = bool(fuse_product)
        self.defer_residual = bool(defer_residual)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        origin = torch.cuda.current_stream(inputs.device)
        self._side_stream.wait_stream(origin)
        gate = self.gate_proj(inputs)
        with torch.cuda.stream(self._side_stream):
            up = self.up_proj(inputs)
        origin.wait_stream(self._side_stream)
        up.record_stream(origin)
        if self.fuse_product:
            # Import lazily because dyq_runtime.__init__ loads this module
            # before it exposes the native extension.
            from . import _C

            if _C is None:
                raise RuntimeError("fused Gate/Up product requires dyq_runtime._C")
            product = torch.empty_like(gate)
            columns = gate.shape[-1]
            _C.gate_up_product_separate_bf16_out(
                gate.reshape(-1, columns),
                up.reshape(-1, columns),
                product.reshape(-1, columns),
            )
        else:
            product = self.act_fn(gate) * up
        projected = self.down_proj(product)
        if self.defer_residual:
            return _DeferredBF16MLPResidual(projected)
        return projected


class _BatchedBF16GateUpMLP(nn.Module):
    """Issue the two original BF16 Gate/Up projections as one batch GEMM.

    The leading batch dimension selects Gate or Up.  Each output column still
    uses the same BF16 inputs, weights, accumulation, and rounding as the two
    independent ``Linear`` calls.  The stacked parameter replaces, rather
    than duplicates, the two original weight tensors.
    """

    def __init__(
        self,
        source: nn.Module,
        *,
        fuse_product: bool = False,
        defer_residual: bool = False,
    ) -> None:
        super().__init__()
        if not all(
            isinstance(getattr(source, name, None), nn.Linear)
            for name in ("gate_proj", "up_proj", "down_proj")
        ):
            raise TypeError("batched BF16 Gate/Up requires three original Linear modules")
        if source.gate_proj.bias is not None or source.up_proj.bias is not None:
            raise ValueError("batched BF16 Gate/Up requires bias-free projections")
        stacked = torch.stack(
            (source.gate_proj.weight.detach(), source.up_proj.weight.detach()),
            dim=0,
        ).contiguous()
        self.gate_up_weight = nn.Parameter(stacked, requires_grad=False)
        self.down_proj = source.down_proj
        self.act_fn = source.act_fn
        self.fuse_product = bool(fuse_product)
        self.defer_residual = bool(defer_residual)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        columns = inputs.shape[-1]
        matrix = inputs.reshape(-1, columns)
        shared = matrix.unsqueeze(0).expand(2, -1, -1)
        gate_up = torch.bmm(shared, self.gate_up_weight.transpose(1, 2))
        output_shape = (*inputs.shape[:-1], self.gate_up_weight.shape[1])
        gate = gate_up[0].reshape(output_shape)
        up = gate_up[1].reshape(output_shape)
        if self.fuse_product:
            from . import _C

            if _C is None:
                raise RuntimeError("fused Gate/Up product requires dyq_runtime._C")
            product = torch.empty_like(gate)
            _C.gate_up_product_separate_bf16_out(
                gate.reshape(-1, gate.shape[-1]),
                up.reshape(-1, up.shape[-1]),
                product.reshape(-1, product.shape[-1]),
            )
        else:
            product = self.act_fn(gate) * up
        projected = self.down_proj(product)
        if self.defer_residual:
            return _DeferredBF16MLPResidual(projected)
        return projected


class _MergedBF16GateUpMLP(nn.Module):
    """Run the two BF16 Gate/Up projections as one wider GEMM.

    Gate columns precede Up columns in the merged weight.  The parameter has
    exactly the same number of elements as the two source weights and replaces
    them, so this removes a launch and a repeated activation read without
    retaining a second weight copy or changing the model-visible BF16 product
    boundary.
    """

    def __init__(
        self,
        source: nn.Module,
        *,
        fuse_product: bool = False,
        defer_residual: bool = False,
    ) -> None:
        super().__init__()
        if not all(
            isinstance(getattr(source, name, None), nn.Linear)
            for name in ("gate_proj", "up_proj", "down_proj")
        ):
            raise TypeError("merged BF16 Gate/Up requires three original Linear modules")
        if source.gate_proj.bias is not None or source.up_proj.bias is not None:
            raise ValueError("merged BF16 Gate/Up requires bias-free projections")
        merged = torch.cat(
            (source.gate_proj.weight.detach(), source.up_proj.weight.detach()),
            dim=0,
        ).contiguous()
        self.gate_up_weight = nn.Parameter(merged, requires_grad=False)
        self._projection_size = int(source.gate_proj.out_features)
        self.down_proj = source.down_proj
        self.act_fn = source.act_fn
        self.fuse_product = bool(fuse_product)
        self.defer_residual = bool(defer_residual)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        gate_up = F.linear(inputs, self.gate_up_weight)
        if self.fuse_product:
            from . import _C

            if _C is None:
                raise RuntimeError("fused Gate/Up product requires dyq_runtime._C")
            product = torch.empty(
                (*inputs.shape[:-1], self._projection_size),
                dtype=gate_up.dtype,
                device=gate_up.device,
            )
            _C.gate_up_product_bf16_out(
                gate_up.reshape(-1, 2 * self._projection_size),
                product.reshape(-1, self._projection_size),
                False,
            )
        else:
            gate, up = gate_up.split(self._projection_size, dim=-1)
            product = self.act_fn(gate) * up
        projected = self.down_proj(product)
        if self.defer_residual:
            return _DeferredBF16MLPResidual(projected)
        return projected


class _DeferredBF16MLPResidual:
    """Resolve the original BF16 Down gated residual in one exact launch."""

    def __init__(self, projected: torch.Tensor) -> None:
        self.projected = projected

    def resolve_residual(
        self, residual: torch.Tensor, gate: torch.Tensor | None
    ) -> torch.Tensor:
        from . import _C

        if _C is None:
            raise RuntimeError("deferred BF16 MLP residual requires dyq_runtime._C")
        columns = self.projected.shape[-1]
        projected = self.projected.reshape(-1, columns).contiguous()
        matrix_residual = residual.reshape(-1, columns).contiguous()
        if projected.shape != matrix_residual.shape:
            raise ValueError("BF16 MLP projection and residual shapes differ")
        output = torch.empty_like(projected)
        if gate is None:
            _C.bf16_residual_out(projected, matrix_residual, output)
        else:
            _C.bf16_gated_residual_out(
                projected,
                matrix_residual,
                gate.reshape(-1).contiguous(),
                output,
            )
        return output.reshape_as(residual)


def install_parallel_bf16_flow_gate_up(
    model: nn.Module,
    side_stream: torch.cuda.Stream,
    layers: tuple[int, ...],
    *,
    fuse_product: bool = False,
    defer_residual: bool = False,
) -> int:
    """Wrap selected original Flow BF16 MLPs with parallel Gate/Up launch."""

    selected = {int(layer) for layer in layers}
    if any(layer < 0 or layer >= 18 for layer in selected):
        raise ValueError("Flow layer indices must be in [0, 17]")
    modules = dict(model.named_modules())
    replacements: list[tuple[str, nn.Module]] = []
    for name, module in tuple(modules.items()):
        match = _FLOW_MLP.fullmatch(name)
        if match is None or int(match.group(1)) not in selected:
            continue
        if isinstance(
            module,
            (_ParallelBF16GateUpMLP, _BatchedBF16GateUpMLP, _MergedBF16GateUpMLP),
        ):
            continue
        replacements.append(
            (
                name,
                _ParallelBF16GateUpMLP(
                    module,
                    side_stream,
                    fuse_product=fuse_product,
                    defer_residual=defer_residual,
                ),
            )
        )
    for name, replacement in replacements:
        parent_name, _, child_name = name.rpartition(".")
        parent = modules[parent_name] if parent_name else model
        setattr(parent, child_name, replacement)
    return len(replacements)


def install_batched_bf16_flow_gate_up(
    model: nn.Module,
    layers: tuple[int, ...],
    *,
    fuse_product: bool = False,
    defer_residual: bool = False,
) -> int:
    """Replace selected BF16 Flow Gate/Up pairs by one batch=2 GEMM."""

    selected = {int(layer) for layer in layers}
    if any(layer < 0 or layer >= 18 for layer in selected):
        raise ValueError("Flow layer indices must be in [0, 17]")
    modules = dict(model.named_modules())
    replacements: list[tuple[str, nn.Module]] = []
    for name, module in tuple(modules.items()):
        match = _FLOW_MLP.fullmatch(name)
        if match is None or int(match.group(1)) not in selected:
            continue
        if isinstance(module, _BatchedBF16GateUpMLP):
            continue
        replacements.append(
            (
                name,
                _BatchedBF16GateUpMLP(
                    module,
                    fuse_product=fuse_product,
                    defer_residual=defer_residual,
                ),
            )
        )
    for name, replacement in replacements:
        parent_name, _, child_name = name.rpartition(".")
        parent = modules[parent_name] if parent_name else model
        setattr(parent, child_name, replacement)
    return len(replacements)


def install_merged_bf16_flow_gate_up(
    model: nn.Module,
    layers: tuple[int, ...],
    *,
    fuse_product: bool = False,
    defer_residual: bool = False,
) -> int:
    """Replace selected BF16 Flow Gate/Up pairs by one N=8192 GEMM."""

    selected = {int(layer) for layer in layers}
    if any(layer < 0 or layer >= 18 for layer in selected):
        raise ValueError("Flow layer indices must be in [0, 17]")
    modules = dict(model.named_modules())
    replacements: list[tuple[str, nn.Module]] = []
    for name, module in tuple(modules.items()):
        match = _FLOW_MLP.fullmatch(name)
        if match is None or int(match.group(1)) not in selected:
            continue
        if isinstance(module, _MergedBF16GateUpMLP):
            continue
        replacements.append(
            (
                name,
                _MergedBF16GateUpMLP(
                    module,
                    fuse_product=fuse_product,
                    defer_residual=defer_residual,
                ),
            )
        )
    for name, replacement in replacements:
        parent_name, _, child_name = name.rpartition(".")
        parent = modules[parent_name] if parent_name else model
        setattr(parent, child_name, replacement)
    return len(replacements)


def set_parallel_bf16_flow_gate_up_fused_product(
    model: nn.Module, enabled: bool
) -> int:
    """Toggle the exact fused product on already-installed wrappers."""

    count = 0
    for module in model.modules():
        if isinstance(
            module,
            (_ParallelBF16GateUpMLP, _BatchedBF16GateUpMLP, _MergedBF16GateUpMLP),
        ):
            module.fuse_product = bool(enabled)
            count += 1
    return count


def set_parallel_bf16_flow_mlp_deferred_residual(
    model: nn.Module, enabled: bool
) -> int:
    """Toggle exact fused gated residual on installed BF16 Flow MLP wrappers."""

    count = 0
    for module in model.modules():
        if isinstance(
            module,
            (_ParallelBF16GateUpMLP, _BatchedBF16GateUpMLP, _MergedBF16GateUpMLP),
        ):
            module.defer_residual = bool(enabled)
            count += 1
    return count
