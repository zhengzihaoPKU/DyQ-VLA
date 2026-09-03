from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any, Collection, Mapping

import torch
import types

from .archive import LoadedPackedArchive, PackedModuleView
from .manifest import RuntimeManifest
from .quantization import (
    nearest_power_of_two_scale,
    quantize_weight_w4,
    unpack_int4,
)
from .quantvla_quant_only import (
    DuQuantInputTransform,
    factor_spreading_rotation32,
    factor_spreading_rotation64,
)
from .types import ActBits, PrecisionPlan


def _native() -> Any:
    try:
        return importlib.import_module("dyq_runtime._C")
    except ImportError as exc:
        raise RuntimeError("PackedW4Linear requires the DyQ SM80 extension") from exc


def _pack_marlin_per_channel_scale(scale: torch.Tensor) -> torch.Tensor:
    if scale.ndim != 1 or scale.numel() % 32:
        raise ValueError("canonical Marlin scale requires N divisible by 32")
    permutation: list[int] = []
    for index in range(4):
        permutation.extend(
            2 * index + offset for offset in (0, 1, 8, 9, 16, 17, 24, 25)
        )
    order = torch.tensor(permutation, device=scale.device, dtype=torch.long)
    return (
        scale.reshape(-1, 32)[:, order]
        .reshape(1, scale.numel())
        .contiguous()
        .to(torch.float16)
    )


def _pack_marlin_qdq_scale(scale: torch.Tensor) -> torch.Tensor:
    """Pack per-channel scales for Marlin's pre-MMA fragment mapping."""

    if scale.ndim != 1 or scale.numel() % 64:
        raise ValueError("exact canonical Marlin scale requires N divisible by 64")
    permutation = [index + 8 * group for index in range(8) for group in range(8)]
    order = torch.tensor(permutation, device=scale.device, dtype=torch.long)
    return (
        scale.reshape(-1, 64)[:, order]
        .reshape(1, scale.numel())
        .contiguous()
        .to(torch.float32)
    )


@dataclass(slots=True)
class PackedActivation:
    """Capture-time carrier for a normalized, already quantized activation."""

    values: torch.Tensor
    scale: torch.Tensor
    logical_shape: torch.Size
    activation_bits: int
    secondary_values: torch.Tensor | None = None
    sparse_metadata: torch.Tensor | None = None

    @property
    def shape(self) -> torch.Size:
        return self.logical_shape

    @property
    def dtype(self) -> torch.dtype:
        # OpenPI only uses this to preserve the model-visible BF16 boundary.
        return torch.bfloat16

    def to(self, *args: object, **kwargs: object) -> "PackedActivation":
        requested_dtype = kwargs.get("dtype")
        requested_device = kwargs.get("device")
        for argument in args:
            if isinstance(argument, torch.dtype):
                requested_dtype = argument
            elif isinstance(argument, (torch.device, str)):
                requested_device = torch.device(argument)
        if requested_dtype not in (None, torch.bfloat16):
            raise TypeError("packed activation cannot be converted away from BF16 semantics")
        if requested_device is not None and torch.device(requested_device) != self.values.device:
            raise TypeError("packed activation cannot move devices")
        if (
            self.secondary_values is not None
            and self.secondary_values.device != self.values.device
        ):
            raise TypeError("dual-plane activation planes must share one device")
        if (
            self.sparse_metadata is not None
            and self.sparse_metadata.device != self.values.device
        ):
            raise TypeError("sparse activation metadata must share one device")
        return self


class _FlowWeightPrefetchTicket:
    """One layer's capture-safe GateUp/Down prefetch dependency chain."""

    def __init__(
        self,
        stream: torch.cuda.Stream,
        gate_up_weight: torch.Tensor,
        down_weight: torch.Tensor,
        order: str,
        scope: str,
    ) -> None:
        if gate_up_weight.device != down_weight.device:
            raise ValueError("prefetch weights must share one CUDA device")
        self.stream = stream
        self.gate_up_weight = gate_up_weight
        self.down_weight = down_weight
        if order not in {"gate_down", "down_gate", "staged_gate_down"}:
            raise ValueError(
                "prefetch order must be gate_down, down_gate or staged_gate_down"
            )
        if scope not in {"gate", "down", "both"}:
            raise ValueError("prefetch scope must be gate, down or both")
        self.order = order
        self.scope = scope
        self.start = torch.cuda.Event(enable_timing=False)
        self.down_start = torch.cuda.Event(enable_timing=False)
        self.gate_up_ready = torch.cuda.Event(enable_timing=False)
        self.down_ready = torch.cuda.Event(enable_timing=False)

    @staticmethod
    def _bytes(tensor: torch.Tensor) -> int:
        return int(tensor.numel() * tensor.element_size())

    def launch_after_qkv(self) -> None:
        origin = torch.cuda.current_stream(self.gate_up_weight.device)
        self.start.record(origin)
        self.stream.wait_event(self.start)
        with torch.cuda.stream(self.stream):
            if self.scope == "gate":
                _native().prefetch_l2_cache_lines(
                    self.gate_up_weight, 0, self._bytes(self.gate_up_weight)
                )
                self.gate_up_ready.record(self.stream)
            elif self.scope == "down":
                _native().prefetch_l2_cache_lines(
                    self.down_weight, 0, self._bytes(self.down_weight)
                )
                self.down_ready.record(self.stream)
            elif self.order in {"gate_down", "staged_gate_down"}:
                _native().prefetch_l2_cache_lines(
                    self.gate_up_weight, 0, self._bytes(self.gate_up_weight)
                )
                self.gate_up_ready.record(self.stream)
                if self.order == "gate_down":
                    _native().prefetch_l2_cache_lines(
                        self.down_weight, 0, self._bytes(self.down_weight)
                    )
                    self.down_ready.record(self.stream)
            else:
                _native().prefetch_l2_cache_lines(
                    self.down_weight, 0, self._bytes(self.down_weight)
                )
                self.down_ready.record(self.stream)
                _native().prefetch_l2_cache_lines(
                    self.gate_up_weight, 0, self._bytes(self.gate_up_weight)
                )
                self.gate_up_ready.record(self.stream)

    def wait_gate_up(self) -> None:
        origin = torch.cuda.current_stream(self.gate_up_weight.device)
        origin.wait_event(self.gate_up_ready)
        if self.scope == "both" and self.order == "staged_gate_down":
            # GateUp is the largest Flow MLP weight stream.  Prefetching Down
            # before GateUp lets those cache lines be displaced by GateUp's
            # own mainloop.  Instead, trigger Down only after the GateUp-ready
            # dependency has joined the model stream.  The side-stream read
            # then overlaps GateUp MMA and product quantization, immediately
            # before Down consumes the same lines.  These are cache hints;
            # there is no second weight view or model-visible write.
            self.down_start.record(origin)
            self.stream.wait_event(self.down_start)
            with torch.cuda.stream(self.stream):
                _native().prefetch_l2_cache_lines(
                    self.down_weight, 0, self._bytes(self.down_weight)
                )
                self.down_ready.record(self.stream)

    def wait_down(self) -> None:
        torch.cuda.current_stream(self.down_weight.device).wait_event(
            self.down_ready
        )


class _PrefixDownWeightPrefetchTicket:
    """JIT-prefetch one Prefix Down W4 tensor during product quantization."""

    def __init__(
        self,
        stream: torch.cuda.Stream,
        down_weight: torch.Tensor,
        byte_fraction: float,
    ) -> None:
        self.stream = stream
        self.down_weight = down_weight
        total_bytes = int(down_weight.numel() * down_weight.element_size())
        requested = int(total_bytes * byte_fraction)
        self.prefetch_bytes = max(128, min(total_bytes, requested)) // 128 * 128
        self.start = torch.cuda.Event(enable_timing=False)
        self.down_ready = torch.cuda.Event(enable_timing=False)

    def launch_after_gate_up(self) -> None:
        origin = torch.cuda.current_stream(self.down_weight.device)
        self.start.record(origin)
        self.stream.wait_event(self.start)
        with torch.cuda.stream(self.stream):
            _native().prefetch_l2_cache_lines(
                self.down_weight,
                0,
                self.prefetch_bytes,
            )
            self.down_ready.record(self.stream)

    def wait_down(self) -> None:
        torch.cuda.current_stream(self.down_weight.device).wait_event(
            self.down_ready
        )


class _PrefixGateUpRollingExpansionTicket:
    """Expand one Prefix GateUp W4 view into a shared rolling W8 buffer."""

    def __init__(
        self,
        stream: torch.cuda.Stream,
        packed_weight: torch.Tensor,
        expanded_weight: torch.Tensor,
    ) -> None:
        self.stream = stream
        self.packed_weight = packed_weight
        self.expanded_weight = expanded_weight
        self.start = torch.cuda.Event(enable_timing=False)
        self.ready = torch.cuda.Event(enable_timing=False)

    def launch_after_qkv(self) -> None:
        origin = torch.cuda.current_stream(self.packed_weight.device)
        # The event also proves that the preceding layer has finished reading
        # the shared rolling buffer before this layer overwrites it.
        self.start.record(origin)
        self.stream.wait_event(self.start)
        with torch.cuda.stream(self.stream):
            _native().unpack_int4_signed_out(
                self.packed_weight, self.expanded_weight
            )
            self.ready.record(self.stream)

    def wait_gate_up(self) -> None:
        torch.cuda.current_stream(self.packed_weight.device).wait_event(
            self.ready
        )


class PackedQuantizedRMSNorm(torch.nn.Module):
    """Gemma RMS/AdaRMS that writes packed integer activations."""

    def __init__(
        self,
        source: torch.nn.Module,
        *,
        activation_bits: int | ActBits,
        stage: str,
        audit_exact_qdq: bool = False,
        fuse_statistics: bool = False,
        precision_locked: bool = False,
    ) -> None:
        super().__init__()
        if stage not in {"prefix", "flow"}:
            raise ValueError("packed normalization must belong to prefix or flow")
        self.eps = float(source.eps)
        self.dim = int(source.dim)
        self.cond_dim = getattr(source, "cond_dim", None)
        self.stage = stage
        self.activation_bits = int(ActBits.parse(activation_bits))
        # The PI0.5 installer enables this only at prefix GateUp sites where
        # structured A2 is faster than A4. Standalone normalization modules
        # keep the frozen dense-A2 reference definition.
        self.a2_runtime_eligible = False
        # Capture-time-only eligibility for a mixed Prefix-A4 plan.  The
        # default preserves the original uniform-A4 behavior.  A frozen
        # QuantVLA scope may keep sensitive Prefix consumers at A8 while a
        # selected MLP component executes A4.
        self.a4_runtime_eligible = True
        # Capture-time-only eligibility for a component-refined Flow-A8
        # fallback.  Production defaults to True for every module.  A frozen
        # QuantVLA scope may keep only GateUp or only Down at A8 while the
        # other packed MLP component executes A4; no replay-time branch is
        # introduced because one CUDA Graph is captured per plan.
        self.a8_runtime_eligible = True
        self._audit_exact_qdq = bool(audit_exact_qdq)
        self.fuse_statistics = bool(fuse_statistics)
        self.precision_locked = bool(precision_locked)
        self.single_read_statistics = True
        # Exact prefix-only A8=U4+16*S4 representation. It keeps the same
        # number of activation bytes as INT8 and allows the two native INT4
        # Tensor Core streams to avoid expanding every W4 fragment to W8.
        self.a8_dual_plane = False
        self.a8_dual_plane_register_quant = False
        # Fixed M544/K2048 Prefix RMSNorm specialization.  It preserves the
        # signed-A8 carrier used by the production QKV/GateUp path while
        # keeping the normalized BF16 values in registers across absmax and
        # quantization.  It is opt-in because the kernel is shape-specific.
        self.a8_signed_register_quant = False
        self.rmsnorm_quant_threads = 256
        self.adarms_quant_threads = 512
        # Optional fixed-Flow cache hint target. Only post-attention AdaRMS
        # modules receive a GateUp W4 view through the explicit setter below.
        self._flow_gate_up_prefetch_weight: torch.Tensor | None = None
        # Capture-time-only handoff used by the exact Flow Down -> next
        # attention AdaRMS fusion.  It never enters the model payload or the
        # replay hot path; CUDA Graph records the resolved static pointers.
        self._dyq_condition_sink: PackedW4Linear | None = None
        self.register_buffer(
            "_inverse_workspace",
            torch.empty(0, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "quantvla_smooth",
            torch.empty(0, dtype=torch.bfloat16),
            persistent=False,
        )
        self.register_buffer(
            "quantvla_rotation_1",
            torch.empty(0, dtype=torch.bfloat16),
            persistent=False,
        )
        self.register_buffer(
            "quantvla_permutation",
            torch.empty(0, dtype=torch.int32),
            persistent=False,
        )
        self.register_buffer(
            "quantvla_inverse_permutation",
            torch.empty(0, dtype=torch.int32),
            persistent=False,
        )
        self.register_buffer(
            "quantvla_rotation_2",
            torch.empty(0, dtype=torch.bfloat16),
            persistent=False,
        )
        self.register_buffer(
            "quantvla_spreading_base",
            torch.empty(0, dtype=torch.bfloat16),
            persistent=False,
        )
        self.register_buffer(
            "quantvla_rotation_2_sequence",
            torch.empty(0, dtype=torch.int32),
            persistent=False,
        )
        self.quantvla_transform_kind = "identity"
        self.quantvla_block_size = 0
        self.quantvla_structured_r2 = False
        self.quantvla_fused_permute_r2 = False
        self.quantvla_fused_flow_r2_quant = False
        self.quantvla_fused_prefix_r2_quant = False
        self.quantvla_structured_prefix_r2_quant = False
        self.quantvla_fused_flow_norm_r1 = False
        self.quantvla_fused_prefix_norm_r1 = False
        self.quantvla_fused_flow_r1_permute = False
        self.quantvla_fused_flow_norm_r1_r2_quant = False
        self.quantvla_fast_r1 = False
        self._modulation_cache: dict[
            int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        ] = {}
        if self.fuse_statistics and self._audit_exact_qdq:
            raise ValueError("native norm statistics cannot request bit-exact QDQ audit")
        dense = getattr(source, "dense", None)
        if dense is None:
            self.register_parameter("weight", source.weight)
            self.dense = None
        else:
            self.weight = None
            self.dense = dense

    def set_activation_bits(self, bits: int | ActBits) -> None:
        self.activation_bits = int(ActBits.parse(bits))

    def set_quantvla_output_transform(
        self, transform: DuQuantInputTransform, kind: str
    ) -> None:
        if transform.input_features != self.dim:
            raise ValueError("QuantVLA norm transform width does not match")
        if kind not in {
            "identity",
            "smooth_only",
            "smooth_rotation1",
            "smooth_rotation1_permutation",
            "smooth_full",
        }:
            raise ValueError(f"unsupported QuantVLA norm transform: {kind}")
        self.quantvla_transform_kind = kind
        self.quantvla_block_size = int(transform.block_size)
        if kind == "identity":
            return
        device = self.weight.device if self.weight is not None else next(
            self.dense.parameters()
        ).device
        self.quantvla_smooth = transform.smooth.to(
            device=device, dtype=torch.bfloat16
        ).contiguous()
        if kind in {
            "smooth_rotation1", "smooth_rotation1_permutation", "smooth_full"
        }:
            self.quantvla_rotation_1 = transform.rotation_1.to(
                device=device, dtype=torch.bfloat16
            ).contiguous()
        if kind in {"smooth_rotation1_permutation", "smooth_full"}:
            self.quantvla_permutation = transform.permutation.to(
                device=device, dtype=torch.int32
            ).contiguous()
            inverse = torch.empty_like(self.quantvla_permutation)
            inverse[self.quantvla_permutation.long()] = torch.arange(
                self.dim, device=device, dtype=torch.int32
            )
            self.quantvla_inverse_permutation = inverse.contiguous()
        if kind == "smooth_full":
            self.quantvla_rotation_2 = transform.rotation_2.to(
                device=device, dtype=torch.bfloat16
            ).contiguous()
            if transform.block_size == 64:
                base, sequence = factor_spreading_rotation64(transform.rotation_2)
                self.quantvla_spreading_base = base.to(
                    device=device, dtype=torch.bfloat16
                ).contiguous()
                self.quantvla_rotation_2_sequence = torch.tensor(
                    sequence, device=device, dtype=torch.int32
                )

    def _forward_quantvla(
        self, input: torch.Tensor, cond: torch.Tensor | None
    ) -> tuple[PackedActivation, torch.Tensor | None]:
        if self.activation_bits not in (2, 4, 8):
            raise RuntimeError("fused QuantVLA norm supports A2/A4/A8")
        matrix = input.reshape(-1, self.dim).contiguous()
        if cond is not None and self._dyq_condition_sink is not None:
            self._dyq_condition_sink._dyq_current_condition_key = int(
                cond.data_ptr()
            )
        rows = matrix.shape[0]
        if (
            self._inverse_workspace.numel() != rows
            or self._inverse_workspace.device != matrix.device
        ):
            self._inverse_workspace = torch.empty(
                rows, device=matrix.device, dtype=torch.float32
            )
        smoothed = torch.empty_like(matrix)
        native = _native()
        gate = None
        pre_rotated_r1 = False
        pre_permuted = False
        if cond is None or self.dense is None:
            if (
                self.quantvla_fused_prefix_norm_r1
                and self.stage == "prefix"
                and self.activation_bits == 8
                and self.dim == 2048
                and self.quantvla_block_size == 32
                and self.quantvla_transform_kind
                in {
                    "smooth_rotation1",
                    "smooth_rotation1_permutation",
                    "smooth_full",
                }
            ):
                native.rmsnorm_smooth_rotate32_bf16_out(
                    matrix,
                    self.weight,
                    self.quantvla_smooth,
                    self.quantvla_rotation_1,
                    self.eps,
                    self._inverse_workspace,
                    smoothed,
                )
                pre_rotated_r1 = True
            else:
                native.rmsnorm_smooth_bf16_out(
                    matrix, self.weight, self.quantvla_smooth, self.eps,
                    self._inverse_workspace, smoothed,
                )
        else:
            modulation_scale, modulation_shift, gate = (
                self._modulation_parameters(input, cond)
            )
            if (
                self.quantvla_fused_flow_norm_r1_r2_quant
                and self.quantvla_fused_flow_norm_r1
                and self.quantvla_fused_flow_r1_permute
                and self.quantvla_fused_flow_r2_quant
                and self.stage == "flow"
                and self.activation_bits == 4
                and self.dim == 1024
                and self.quantvla_block_size == 32
                and self.quantvla_transform_kind == "smooth_full"
            ):
                quantized = torch.empty(
                    rows,
                    self.dim // 2,
                    device=matrix.device,
                    dtype=torch.uint8,
                )
                quant_scale = torch.empty(
                    rows, device=matrix.device, dtype=torch.float32
                )
                native.adarms_smooth_r1_permute_r2_quantize_int4_k1024_out(
                    matrix,
                    modulation_scale,
                    modulation_shift,
                    self.quantvla_smooth,
                    self.quantvla_rotation_1,
                    self.quantvla_inverse_permutation,
                    self.quantvla_rotation_2,
                    self.eps,
                    self._inverse_workspace,
                    quantized,
                    quant_scale,
                    self.adarms_quant_threads,
                )
                return (
                    PackedActivation(
                        quantized,
                        quant_scale,
                        input.shape,
                        self.activation_bits,
                    ),
                    gate,
                )
            if (
                self.quantvla_fused_flow_norm_r1
                and self.stage == "flow"
                and self.quantvla_block_size == 32
                and self.quantvla_transform_kind
                in {
                    "smooth_rotation1",
                    "smooth_rotation1_permutation",
                    "smooth_full",
                }
            ):
                if (
                    self.quantvla_fused_flow_r1_permute
                    and self.quantvla_transform_kind
                    in {"smooth_rotation1_permutation", "smooth_full"}
                ):
                    native.adarms_smooth_rotate32_permute_bf16_out(
                        matrix,
                        modulation_scale,
                        modulation_shift,
                        self.quantvla_smooth,
                        self.quantvla_rotation_1,
                        self.quantvla_inverse_permutation,
                        self.eps,
                        self._inverse_workspace,
                        smoothed,
                    )
                    pre_permuted = True
                else:
                    native.adarms_smooth_rotate32_bf16_out(
                        matrix,
                        modulation_scale,
                        modulation_shift,
                        self.quantvla_smooth,
                        self.quantvla_rotation_1,
                        self.eps,
                        self._inverse_workspace,
                        smoothed,
                    )
                pre_rotated_r1 = True
            else:
                native.adarms_smooth_bf16_out(
                    matrix, modulation_scale, modulation_shift,
                    self.quantvla_smooth, self.eps,
                    self._inverse_workspace, smoothed,
                )
        transformed = smoothed
        if not pre_rotated_r1 and self.quantvla_transform_kind in {
            "smooth_rotation1", "smooth_rotation1_permutation", "smooth_full"
        }:
            shape = transformed.shape
            if self.quantvla_fast_r1 and self.quantvla_block_size == 32:
                rotated = torch.empty_like(transformed)
                native.rotate32_bf16_out(
                    transformed, self.quantvla_rotation_1, rotated
                )
                transformed = rotated
            else:
                transformed = (
                    transformed.reshape(-1, self.quantvla_block_size)
                    @ self.quantvla_rotation_1
                ).reshape(shape)
        if (
            self.quantvla_fused_prefix_r2_quant
            and self.stage == "prefix"
            and self.activation_bits == 8
            and self.quantvla_transform_kind == "smooth_full"
            and self.quantvla_block_size == 32
            and self.dim <= 2048
        ):
            quantized = torch.empty_like(matrix, dtype=torch.int8)
            quant_scale = torch.empty(
                rows, device=matrix.device, dtype=torch.float32
            )
            native.permute_rotate32_quantize_pow2_int8_out(
                transformed.contiguous(),
                self.quantvla_permutation,
                self.quantvla_rotation_2,
                quantized,
                quant_scale,
            )
            return (
                PackedActivation(
                    quantized, quant_scale, input.shape, self.activation_bits
                ),
                gate,
            )
        if (
            self.quantvla_fused_flow_r2_quant
            and self.stage == "flow"
            and self.activation_bits == 4
            and self.quantvla_transform_kind == "smooth_full"
            and self.quantvla_block_size == 32
            and self.dim <= 4096
        ):
            quantized = torch.empty(
                rows, self.dim // 2, device=matrix.device, dtype=torch.uint8
            )
            quant_scale = torch.empty(
                rows, device=matrix.device, dtype=torch.float32
            )
            if pre_permuted:
                native.rotate32_quantize_pow2_int4_out(
                    transformed.contiguous(),
                    self.quantvla_rotation_2,
                    quantized,
                    quant_scale,
                )
            else:
                native.permute_rotate32_quantize_pow2_int4_out(
                    transformed.contiguous(),
                    self.quantvla_permutation,
                    self.quantvla_rotation_2,
                    quantized,
                    quant_scale,
                )
            return (
                PackedActivation(
                    quantized, quant_scale, input.shape, self.activation_bits
                ),
                gate,
            )
        permuted = transformed
        if self.quantvla_transform_kind in {
            "smooth_rotation1_permutation", "smooth_full"
        } and not pre_permuted and not (
            self.quantvla_transform_kind == "smooth_full"
            and self.quantvla_fused_permute_r2
            and self.quantvla_block_size == 32
        ):
            permuted = torch.empty_like(transformed)
            native.permute_bf16_i32_out(
                transformed, self.quantvla_permutation, permuted
            )
            transformed = permuted
        if (
            self.activation_bits == 2
            and self.stage == "prefix"
            and self.a2_runtime_eligible
            and self.quantvla_transform_kind == "smooth_full"
            and self.quantvla_block_size == 32
            and self.dim <= 2048
        ):
            if pre_permuted:
                raise RuntimeError("structured Prefix A2 expects unpermuted R1")
            padded_rows = (rows + 31) // 32 * 32
            if padded_rows != rows:
                raise RuntimeError(
                    "fused QuantVLA sparse A2 requires rows divisible by 32"
                )
            quantized = torch.empty(
                rows, self.dim // 4, device=matrix.device, dtype=torch.uint8
            )
            quant_scale = torch.empty(
                rows, device=matrix.device, dtype=torch.float32
            )
            sparse_metadata = torch.empty(
                rows * (self.dim // 64),
                device=matrix.device,
                dtype=torch.int32,
            )
            native.permute_rotate32_quantize_sparse_int2_out(
                transformed.contiguous(),
                self.quantvla_permutation,
                self.quantvla_rotation_2,
                quantized,
                quant_scale,
                sparse_metadata,
            )
            return (
                PackedActivation(
                    quantized,
                    quant_scale,
                    input.shape,
                    self.activation_bits,
                    sparse_metadata=sparse_metadata,
                ),
                gate,
            )
        if self.quantvla_transform_kind == "smooth_full":
            if self.quantvla_fused_permute_r2 and self.quantvla_block_size == 32:
                rotated = torch.empty_like(transformed)
                native.permute_rotate32_bf16_out(
                    transformed,
                    self.quantvla_permutation,
                    self.quantvla_rotation_2,
                    rotated,
                )
                transformed = rotated
            elif self.quantvla_structured_r2:
                transformed = torch.empty_like(transformed)
                native.structured_spreading_rotation64_bf16_out(
                    permuted,
                    self.quantvla_spreading_base,
                    self.quantvla_rotation_2_sequence,
                    transformed,
                )
            else:
                shape = permuted.shape
                transformed = (
                    permuted.reshape(-1, self.quantvla_block_size)
                    @ self.quantvla_rotation_2
                ).reshape(shape)
        if self.activation_bits == 2:
            # A100 has no dense INT2 Tensor Core path. Use the same 4:8
            # structured ternary carrier for each explicitly eligible GateUp.
            # QuantVLA transforms must still precede packing.
            if not self.a2_runtime_eligible:
                raise RuntimeError(
                    "QuantVLA A2 is restricted to an eligible structured GateUp"
                )
            padded_rows = (rows + 31) // 32 * 32
            metadata_rows = padded_rows
            quantized = torch.empty(
                padded_rows,
                self.dim // 4,
                device=matrix.device,
                dtype=torch.uint8,
            )
            quant_scale = torch.empty(
                padded_rows, device=matrix.device, dtype=torch.float32
            )
            sparse_metadata = torch.empty(
                metadata_rows * (self.dim // 64),
                device=matrix.device,
                dtype=torch.int32,
            )
            native.quantize_pack_sparse_int2_out(
                transformed.contiguous(),
                quantized,
                quant_scale,
                sparse_metadata,
            )
            return (
                PackedActivation(
                    quantized,
                    quant_scale,
                    input.shape,
                    self.activation_bits,
                    sparse_metadata=sparse_metadata,
                ),
                gate,
            )
        if self.activation_bits == 4:
            quantized = torch.empty(
                rows, self.dim // 2, device=matrix.device, dtype=torch.uint8
            )
        else:
            quantized = torch.empty_like(matrix, dtype=torch.int8)
        quant_scale = torch.empty(
            rows, device=matrix.device, dtype=torch.float32
        )
        native.quantize_pow2_signed_warp_out(
            transformed.contiguous(), quantized, quant_scale,
            self.activation_bits,
            self.rmsnorm_quant_threads if self.stage == "prefix"
            else self.adarms_quant_threads,
        )
        return (
            PackedActivation(
                quantized, quant_scale, input.shape, self.activation_bits
            ),
            gate,
        )

    def set_fuse_statistics(self, enabled: bool) -> None:
        if enabled and self._audit_exact_qdq:
            raise ValueError("native norm statistics cannot request bit-exact QDQ audit")
        self.fuse_statistics = bool(enabled)

    def set_single_read_statistics(self, enabled: bool) -> None:
        """Select the exact one-launch native statistics implementation."""

        self.single_read_statistics = bool(enabled)

    @torch.no_grad()
    def precompute_modulation(self, cond: torch.Tensor) -> int:
        """Cache this norm's request-independent AdaRMS projection."""

        if self.dense is None:
            return 0
        if cond.shape[-1] != self.cond_dim:
            raise ValueError(
                f"expected AdaRMS condition width {self.cond_dim}, got {cond.shape[-1]}"
            )
        key = cond.data_ptr()
        if key not in self._modulation_cache:
            modulation = self.dense(cond)
            scale, shift, gate = torch.chunk(modulation, 3, dim=-1)
            cached = (
                scale.reshape(-1).contiguous(),
                shift.reshape(-1).contiguous(),
                gate.to(torch.bfloat16).contiguous(),
            )
            if cached[0].numel() != self.dim:
                raise ValueError("packed AdaRMS cache requires batch=1 conditioning")
            self._modulation_cache[key] = cached
        return sum(value.numel() * value.element_size() for value in self._modulation_cache[key])

    def _modulation_parameters(
        self, input: torch.Tensor, cond: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cached = self._modulation_cache.get(cond.data_ptr())
        if cached is not None:
            scale, shift, base_gate = cached
            gate = base_gate.unsqueeze(1) if input.ndim == 3 else base_gate
            return scale, shift, gate
        modulation = self.dense(cond)
        if input.ndim == 3:
            modulation = modulation.unsqueeze(1)
        scale, shift, gate = torch.chunk(modulation, 3, dim=-1)
        scale = scale.reshape(-1).contiguous()
        shift = shift.reshape(-1).contiguous()
        gate = gate.to(input.dtype)
        if scale.numel() != self.dim:
            raise ValueError("v1 packed AdaRMS requires batch=1 conditioning")
        return scale, shift, gate

    def _bf16_forward(
        self, input: torch.Tensor, cond: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        dtype = input.dtype
        normalized = input * torch.rsqrt(
            torch.mean(torch.square(input.float()), dim=-1, keepdim=True) + self.eps
        )
        if cond is None or self.dense is None:
            return (normalized * (1.0 + self.weight.float())).to(dtype), None
        scale, shift, gate = self._modulation_parameters(input, cond)
        normalized = normalized * (1.0 + scale.float()) + shift.float()
        return normalized.to(dtype), gate.to(dtype)

    def forward(
        self, input: torch.Tensor, cond: torch.Tensor | None = None
    ) -> tuple[PackedActivation | torch.Tensor, torch.Tensor | None]:
        if not input.is_cuda or input.dtype != torch.bfloat16:
            raise TypeError("packed normalization requires CUDA BF16 input")
        if self.quantvla_transform_kind != "identity":
            return self._forward_quantvla(input, cond)
        matrix = input.reshape(-1, self.dim).contiguous()
        rows = matrix.shape[0]
        if (
            self.activation_bits == 2
            and self.a2_runtime_eligible
        ):
            if cond is not None or self.dense is not None or self.weight is None:
                raise RuntimeError(
                    "structured A2 fast path supports non-adaptive prefix RMSNorm only"
                )
            if self.weight.dtype not in (torch.bfloat16, torch.float32):
                raise TypeError(
                    "structured A2 prefix RMSNorm requires BF16/FP32 weight"
                )
            if (
                self._inverse_workspace.numel() != rows
                or self._inverse_workspace.device != matrix.device
            ):
                self._inverse_workspace = torch.empty(
                    rows, device=matrix.device, dtype=torch.float32
                )
            padded_rows = (rows + 31) // 32 * 32
            metadata_rows = padded_rows
            quantized = torch.empty(
                padded_rows,
                self.dim // 4,
                device=matrix.device,
                dtype=torch.uint8,
            )
            quant_scale = torch.empty(
                padded_rows, device=matrix.device, dtype=torch.float32
            )
            sparse_metadata = torch.empty(
                metadata_rows * (self.dim // 64),
                device=matrix.device,
                dtype=torch.int32,
            )
            native = _native()
            native.rmsnorm_quantize_pack_sparse_int2_out(
                matrix,
                self.weight,
                self.eps,
                self._inverse_workspace,
                quantized,
                quant_scale,
                sparse_metadata,
            )
            carrier = PackedActivation(
                quantized,
                quant_scale,
                input.shape,
                self.activation_bits,
                sparse_metadata=sparse_metadata,
            )
            if self._audit_exact_qdq:
                normalized, _ = self._bf16_forward(input, None)
                expected_scale = (
                    normalized.reshape(rows, self.dim)
                    .float()
                    .abs()
                    .amax(dim=1)
                    .clamp_min(1e-8)
                )
                restored = native.unpack_sparse_int2(
                    quantized, sparse_metadata, rows, self.dim
                )
                structured = (
                    restored.reshape(rows, self.dim // 8, 4, 2)
                    .ne(0)
                    .any(dim=-1)
                    .sum(dim=-1)
                    .max()
                    .item()
                    <= 2
                )
                if not structured or not torch.equal(
                    quant_scale[:rows], expected_scale
                ):
                    raise RuntimeError(
                        "exact fused sparse-A2 RMSNorm audit failed"
                    )
                self._audit_exact_qdq = False
            return carrier, None
        # The native reduction reproduces ATen's two frozen PI0.5 launch trees:
        # 32x16 for the 968x2048 prefix and 64x8 for the 10x1024 flow expert.
        # It is bit-exact at all activation precisions, including A8/A16 where
        # a one-ulp inverse difference can remain model-visible.
        use_native_statistics = self.fuse_statistics
        use_single_read_statistics = (
            use_native_statistics and self.single_read_statistics
        )
        if use_native_statistics:
            if (
                self._inverse_workspace.numel() != rows
                or self._inverse_workspace.device != matrix.device
            ):
                self._inverse_workspace = torch.empty(
                    rows, device=matrix.device, dtype=torch.float32
                )
            inverse = self._inverse_workspace
            if not use_single_read_statistics:
                _native().rms_inverse_out(matrix, self.eps, inverse)
        else:
            # Strict reference path retained for correctness comparisons.
            inverse = torch.rsqrt(
                torch.mean(torch.square(matrix.float()), dim=-1) + self.eps
            ).contiguous()
        native = _native()
        if self.activation_bits == 2:
            normalized, gate = self._bf16_forward(input, cond)
            normalized_matrix = normalized.reshape(-1, self.dim).contiguous()
            quantized = torch.empty(
                rows,
                (self.dim + 3) // 4,
                device=matrix.device,
                dtype=torch.uint8,
            )
            quant_scale = torch.empty(
                rows, device=matrix.device, dtype=torch.float32
            )
            sparse_metadata = None
            native.quantize_pack_int2_out(
                normalized_matrix,
                quantized,
                quant_scale,
            )
            carrier = PackedActivation(
                quantized,
                quant_scale,
                input.shape,
                self.activation_bits,
                sparse_metadata=sparse_metadata,
            )
            if self._audit_exact_qdq:
                if sparse_metadata is not None:
                    restored = native.unpack_sparse_int2(
                        quantized, sparse_metadata, rows, self.dim
                    )
                    valid = (
                        restored.reshape(rows, self.dim // 8, 4, 2)
                        .ne(0)
                        .any(dim=-1)
                        .sum(dim=-1)
                        .max()
                        .item()
                        <= 2
                    )
                    expected_scale = normalized_matrix.float().abs().amax(dim=1)
                    valid = valid and torch.equal(
                        quant_scale[:rows], expected_scale.clamp_min(1e-8)
                    )
                else:
                    expected_values, expected_scale = native.quantize_pack_int2(
                        normalized_matrix
                    )
                    valid = torch.equal(
                        quantized, expected_values
                    ) and torch.equal(quant_scale, expected_scale)
                if not valid:
                    raise RuntimeError(
                        "exact A2 norm-QDQ audit failed: "
                        f"stage={self.stage}, K={self.dim}"
                    )
                self._audit_exact_qdq = False
            return carrier, gate
        if self.activation_bits == 16:
            output = torch.empty_like(matrix)
            gate = None
            if cond is None or self.dense is None:
                if use_single_read_statistics:
                    native.rmsnorm_bf16_out(
                        matrix, self.weight, self.eps, inverse, output
                    )
                else:
                    native.rmsnorm_given_inverse_bf16_out(
                        matrix, self.weight, inverse, output
                    )
            else:
                modulation_scale, modulation_shift, gate = (
                    self._modulation_parameters(input, cond)
                )
                if use_single_read_statistics:
                    native.adarms_bf16_out(
                        matrix, modulation_scale, modulation_shift,
                        self.eps, inverse, output,
                    )
                else:
                    native.adarms_given_inverse_bf16_out(
                        matrix, modulation_scale, modulation_shift,
                        inverse, output,
                    )
            result = output.reshape(input.shape)
            if self._audit_exact_qdq:
                expected, expected_gate = self._bf16_forward(input, cond)
                gate_matches = gate is None or torch.equal(gate, expected_gate)
                if not torch.equal(result, expected) or not gate_matches:
                    changed = int((result != expected).sum().item())
                    delta = float(
                        (result.float() - expected.float()).abs().max().item()
                    )
                    raise RuntimeError(
                        "exact BF16 norm audit failed: "
                        f"stage={self.stage}, K={self.dim}, changed={changed}, "
                        f"max_delta={delta}"
                    )
                self._audit_exact_qdq = False
            return result, gate
        if self.activation_bits == 8 and self.stage == "prefix" and self.a8_dual_plane:
            if cond is not None or self.dense is not None:
                raise RuntimeError(
                    "dual-plane A8 currently supports prefix RMSNorm only"
                )
            gate = None
            low = torch.empty(
                rows, self.dim // 2, device=matrix.device, dtype=torch.uint8
            )
            high = torch.empty_like(low)
            quant_scale = torch.empty(
                rows, device=matrix.device, dtype=torch.float32
            )
            if self.a8_dual_plane_register_quant:
                native.rmsnorm_quantize_dual_int4_register_out(
                    matrix,
                    self.weight,
                    self.eps,
                    inverse,
                    quant_scale,
                    low,
                    high,
                )
            else:
                native.rmsnorm_quantize_dual_int4_out(
                    matrix,
                    self.weight,
                    self.eps,
                    inverse,
                    quant_scale,
                    low,
                    high,
                    self.rmsnorm_quant_threads,
                )
            carrier = PackedActivation(
                low,
                quant_scale,
                input.shape,
                self.activation_bits,
                high,
            )
            if self._audit_exact_qdq:
                expected_norm, _ = self._bf16_forward(input, cond)
                expected_low = torch.empty_like(low)
                expected_high = torch.empty_like(high)
                expected_scale = torch.empty_like(quant_scale)
                native.quantize_int8_dual_int4_out(
                    expected_norm.reshape(-1, self.dim).contiguous(),
                    expected_low,
                    expected_high,
                    expected_scale,
                )
                if (
                    not torch.equal(low, expected_low)
                    or not torch.equal(high, expected_high)
                    or not torch.equal(quant_scale, expected_scale)
                ):
                    raise RuntimeError(
                        "exact dual-plane norm-QDQ audit failed: "
                        f"stage={self.stage}, K={self.dim}"
                    )
                self._audit_exact_qdq = False
            return carrier, gate
        quant_scale = torch.empty(rows, device=matrix.device, dtype=torch.float32)
        if self.activation_bits == 4:
            quantized = torch.empty(
                rows, self.dim // 2, device=matrix.device, dtype=torch.uint8
            )
        elif self.activation_bits == 8:
            quantized = torch.empty(
                rows, self.dim, device=matrix.device, dtype=torch.int8
            )
        else:
            raise RuntimeError(f"unsupported packed norm A{self.activation_bits}")

        gate = None
        if cond is None or self.dense is None:
            if use_single_read_statistics and self.activation_bits == 4:
                native.rmsnorm_quantize_pack_int4_out(
                    matrix, self.weight, self.eps, inverse,
                    quant_scale, quantized, self.rmsnorm_quant_threads,
                )
            elif use_single_read_statistics:
                if (
                    self.stage == "prefix"
                    and self.a8_signed_register_quant
                    and matrix.shape == (544, 2048)
                ):
                    native.rmsnorm_quantize_int8_signed_register_out(
                        matrix, self.weight, self.eps, inverse,
                        quant_scale, quantized,
                    )
                else:
                    native.rmsnorm_quantize_int8_signed_out(
                        matrix, self.weight, self.eps, inverse,
                        quant_scale, quantized, self.rmsnorm_quant_threads,
                    )
            else:
                native.rmsnorm_given_inverse_quantize_out(
                    matrix, self.weight, inverse, quant_scale, quantized,
                    self.activation_bits,
                )
        else:
            modulation_scale, modulation_shift, gate = (
                self._modulation_parameters(input, cond)
            )
            if use_single_read_statistics and self.activation_bits == 4:
                if self._flow_gate_up_prefetch_weight is not None:
                    native.adarms_quantize_pack_int4_flow_prefetch_out(
                        matrix,
                        modulation_scale,
                        modulation_shift,
                        self.eps,
                        inverse,
                        quant_scale,
                        quantized,
                        self._flow_gate_up_prefetch_weight,
                    )
                else:
                    native.adarms_quantize_pack_int4_out(
                        matrix, modulation_scale, modulation_shift, self.eps,
                        inverse, quant_scale, quantized, self.adarms_quant_threads,
                    )
            elif use_single_read_statistics:
                native.adarms_quantize_int8_signed_out(
                    matrix, modulation_scale, modulation_shift, self.eps,
                    inverse, quant_scale, quantized, self.adarms_quant_threads,
                )
            else:
                native.adarms_given_inverse_quantize_out(
                    matrix, modulation_scale, modulation_shift, inverse,
                    quant_scale, quantized, self.activation_bits,
                )
        carrier = PackedActivation(
            quantized,
            quant_scale,
            input.shape,
            self.activation_bits,
        )
        if self._audit_exact_qdq:
            expected_norm, _ = self._bf16_forward(input, cond)
            if self.activation_bits == 4:
                expected_values, expected_scale = native.quantize_pack_int4(
                    expected_norm.reshape(-1, self.dim).contiguous()
                )
            else:
                expected_values, expected_scale = native.quantize_activation(
                    expected_norm.reshape(-1, self.dim).contiguous(), 8
                )
            values_equal = torch.equal(carrier.values, expected_values)
            scales_equal = torch.equal(carrier.scale, expected_scale)
            if not values_equal or not scales_equal:
                changed = int((carrier.values != expected_values).sum().item())
                scale_delta = float(
                    (carrier.scale - expected_scale).abs().max().item()
                )
                raise RuntimeError(
                    "exact norm-QDQ audit failed: "
                    f"stage={self.stage}, K={self.dim}, A={self.activation_bits}, "
                    f"changed_codes={changed}, max_scale_delta={scale_delta}"
                )
            self._audit_exact_qdq = False
        return carrier, gate


class PackedW4Linear(torch.nn.Module):
    """Graph-capturable exact-QDQ Linear backed by one canonical W4 view.

    The activation precision is a capture-time property.  Production builds
    one graph per precision and never branches or repacks weights during graph
    replay.  Temporary activation/output tensors are allocated while the graph
    is captured and become fixed-address graph-pool storage thereafter.
    """

    def __init__(
        self,
        packed_weight: torch.Tensor,
        weight_scale: torch.Tensor,
        *,
        logical_k: int,
        activation_bits: int | ActBits,
        stage: str,
        bias: torch.Tensor | None = None,
        defer_residual: bool = False,
    ) -> None:
        super().__init__()
        if packed_weight.dtype != torch.uint8 or packed_weight.ndim != 2:
            raise TypeError("packed_weight must be a rank-2 uint8 tensor")
        if logical_k <= 0 or logical_k % 64 or packed_weight.shape[1] * 2 != logical_k:
            raise ValueError("logical K must be a positive multiple of 64 matching W4 storage")
        if weight_scale.ndim != 1 or weight_scale.numel() != packed_weight.shape[0]:
            raise ValueError("weight scale must contain one value per output channel")
        if stage not in {"prefix", "flow"}:
            raise ValueError("packed runtime linears must belong to prefix or flow")
        parsed = ActBits.parse(activation_bits)
        self.logical_k = int(logical_k)
        self.out_features = int(packed_weight.shape[0])
        self.in_features = int(logical_k)
        self.activation_bits = int(parsed)
        self.stage = stage
        # Updated by the PI0.5 installer and read only while graphs are built.
        self.a2_runtime_eligible = True
        self.a4_runtime_eligible = True
        self.a8_runtime_eligible = True
        # Negative delegates to the frozen C++ shape table.  Diagnostics can
        # pin one exact tile without changing weights or quantization.
        self.a8_linear_variant = -1
        self.a4_linear_variant = -1
        # Exact fixed-M544 GateUp scheduling candidate.  The accepted M512
        # main tile remains on the caller stream while the independent M32
        # tail is submitted to this side stream.  It changes scheduling only;
        # both row partitions use the same kernels and canonical W4 storage.
        self._a8_parallel_tail_stream: torch.cuda.Stream | None = None
        # Exact lossless A8=U4+16*S4 diagnostics can trade asynchronous
        # pipeline depth against shared-memory residency.  Production leaves
        # the dual-plane path disabled; four stages preserve its original
        # standalone default.
        self.a8_dual_plane_stages = 4
        # Exact fixed-shape Prefix Down Split-K scheduling.  All sequential
        # layers share one capture-stable INT32 arena; no weight copy or
        # runtime allocation is introduced.
        self.a8_dual_plane_splitk = 0
        self.a8_dual_plane_splitk_workspace: torch.Tensor | None = None
        # Opt-in fixed-shape candidate for the frozen M544 prefix.  It splits
        # the accepted main tile at M512 and handles the final M32 explicitly.
        self.a8_m544_fixed_tail = False
        # Negative means shape-tuned automatic dispatch.  Explicit diagnostic
        # benchmarks may still freeze a concrete variant through the setter.
        self.a8_residual_variant = -1
        self.defer_residual = bool(defer_residual)
        # Large aligned prefix rows use canonical Marlin.  Flow M<=16 and the
        # final non-aligned prefix rows use the deterministic compact kernel;
        # both consume the same canonical W4 storage without repacking.
        self.a16_output_chunks = 1
        self.a16_sms = -1
        self.a16_stable_small_m = True
        self.a16_padded_small_m = False
        self.a16_split_k = False
        # Exact fixed M10/K4096 Flow Down diagnostic.  Eight split-K
        # partitions write INT32 partials and a fused reduction applies the
        # original QDQ/gate/residual rounding sequence.  Production remains
        # disabled until complete-graph and real-LIBERO promotion.
        self.a4_flow_splitk_fused = 0
        self.a4_flow_splitk_variant = 0
        self.a16_narrow_variant = 0
        self.a16_direct_tail_output = False
        # Independent fake-QDQ ultimately executes cuBLAS BF16 Linear.  Its
        # frozen small-M reduction tree is projection-shape dependent.  The
        # compact kernel exposes the number of 64-wide accumulator groups so
        # the flow path can reproduce that tree without a dense weight copy.
        # Prefix rows keep the original single accumulator.
        self.a16_accumulator_groups = (
            8
            if stage == "flow" and logical_k == 4096 and self.out_features == 1024
            else 1
        )
        # The legacy weight-only kernels move the per-channel scale after the
        # MMA.  Independent PyTorch QDQ first rounds q*scale to BF16 weights.
        # Production LIBERO enables this mode so those semantics match.
        self.a16_independent_qdq = False
        # Use the existing canonical-W4 Marlin operator for the long-K A16
        # Prefix Down projection.  Weight dequantization is still rounded to
        # BF16 before HMMA; only the FP32 accumulation partition changes.
        self.a16_parallel_prefix_down = False
        # Diagnostic/production candidate for the final M<16 rows of an
        # otherwise M64-aligned prefix.  Flow already uses this exact-QDQ
        # Marlin path at M=10; keeping it explicit lets the full-model action
        # gate decide whether the same reduction is valid for the prefix tail.
        self.a16_marlin_exact_tail = False
        self.a16_tuned_exact_tail = False
        self.a4_quant_threads = 1024 if stage == "flow" else 512
        self.a8_quant_threads = 512
        # Optional Flow-only cross-stream JIT prefetch.  This is a cache hint
        # into the same W4 allocation, not another weight representation.
        self._weight_prefetch_ticket: _FlowWeightPrefetchTicket | None = None
        # Explicit maximum-throughput Oracle.  Production leaves this empty
        # and continues to own only the canonical W4 bitstream.  A benchmark
        # may materialize W8 only for the fixed Prefix GateUp matrices to
        # measure the latency/memory frontier after canonical-W4 expansion
        # itself became the largest remaining cost.
        self.a8_use_expanded_gate_up_oracle = False
        self.a8_expanded_gate_up_oracle_variant = 7
        # Production candidate: a single 64-MiB rolling workspace shared by
        # all Prefix GateUp layers.  Unlike the Oracle this is not a resident
        # weight representation; it is overwritten once per transformer layer.
        self._a8_rolling_expanded_gate_up: torch.Tensor | None = None
        if self.defer_residual and bias is not None:
            raise ValueError("deferred residual epilogue does not support bias")
        self.register_buffer("packed_weight", packed_weight)
        self.register_buffer(
            "a8_expanded_gate_up_oracle",
            torch.empty(0, device=packed_weight.device, dtype=torch.int8),
            persistent=False,
        )
        self.register_buffer(
            "_weight_dtype_anchor",
            torch.empty(0, device=packed_weight.device, dtype=torch.bfloat16),
            persistent=False,
        )
        # Optional QuantVLA/DuQuant input-basis metadata.  Identity groups keep
        # empty buffers and execute the original hot path with zero branching
        # inside captured graphs.  The first integration uses these tensors as
        # an exact correctness path; accepted transforms are subsequently
        # fused into the Norm/product quantizers.
        self.register_buffer(
            "quantvla_smooth",
            torch.empty(0, device=packed_weight.device, dtype=torch.bfloat16),
            persistent=False,
        )
        self.register_buffer(
            "quantvla_rotation_1",
            torch.empty(0, device=packed_weight.device, dtype=torch.bfloat16),
            persistent=False,
        )
        self.register_buffer(
            "quantvla_permutation",
            torch.empty(0, device=packed_weight.device, dtype=torch.int32),
            persistent=False,
        )
        self.register_buffer(
            "quantvla_inverse_permutation",
            torch.empty(0, device=packed_weight.device, dtype=torch.int32),
            persistent=False,
        )
        self.register_buffer(
            "quantvla_rotation_2",
            torch.empty(0, device=packed_weight.device, dtype=torch.bfloat16),
            persistent=False,
        )
        self.register_buffer(
            "quantvla_spreading_base",
            torch.empty(0, device=packed_weight.device, dtype=torch.bfloat16),
            persistent=False,
        )
        self.register_buffer(
            "quantvla_rotation_2_sequence",
            torch.empty(0, device=packed_weight.device, dtype=torch.int32),
            persistent=False,
        )
        self.quantvla_transform_kind = "identity"
        self.quantvla_block_size = 0
        self.quantvla_structured_r2 = False
        self.quantvla_fused_permute_r2 = False
        self.quantvla_fused_flow_r2_quant = False
        self.quantvla_fused_prefix_r2_quant = False
        self.quantvla_structured_prefix_r2_quant = False
        # Fixed-shape K=16384 Prefix Down R2/A8 launch geometry.  Keep this
        # explicit so graph manifests record the selected production schedule
        # instead of silently baking a launch choice into the CUDA wrapper.
        # Fixed M544/K16384 QuantVLA Prefix R2: 1024 threads stage the full
        # input row once in shared memory before the permutation gather.  The
        # exact 50x500 full-graph promotion reduced Prefix by 0.1075 ms while
        # preserving the frozen action SHA bit-for-bit.
        self.quantvla_prefix_r2_dual_threads = 1024
        self.quantvla_fast_r1 = False
        # QuantVLA's public fake-QDQ definition rounds both transformed
        # activations and dequantized W4 values to BF16 before the Linear.
        # The ordinary INT32 post-scale path is faster, but its different
        # reduction/rounding tree is strongly amplified by this reparameterized
        # π0.5 model.  Start from the exact W4-BF16 compatibility path; a later
        # kernel may fuse these same rounding points without changing math.
        self.quantvla_fake_qdq_compatible = False
        self.quantvla_power_of_two_scales = False
        # Diagnostic-only dense reconstruction of the same W4 codes.  This
        # separates integration/rounding-boundary errors from native GEMM
        # reduction-tree errors.  Production never enables it because it
        # duplicates the quantized weight as BF16.
        self.quantvla_dense_qdq_oracle = False
        self.register_buffer(
            "_quantvla_dense_qdq_weight",
            torch.empty(0, device=packed_weight.device, dtype=torch.bfloat16),
            persistent=False,
        )
        self.register_buffer(
            "a4_flow_splitk_workspace",
            torch.empty(
                0, device=packed_weight.device, dtype=torch.int32
            ),
            persistent=False,
        )
        # Current SM80 epilogues consume FP32 scales.  Converting FP16 archive
        # metadata is a small O(N) allocation and never duplicates W4 values.
        self.register_buffer("weight_scale", weight_scale.float().contiguous())
        self.register_buffer(
            "weight_scale_fp16",
            _pack_marlin_per_channel_scale(weight_scale),
        )
        self.register_buffer(
            "weight_scale_qdq_fp32",
            _pack_marlin_qdq_scale(weight_scale),
        )
        self.register_buffer(
            "a16_workspace",
            torch.zeros(
                max(1, self.out_features // 128 * 16),
                device=packed_weight.device,
                dtype=torch.int32,
            ),
            persistent=False,
        )
        # The padded-M16 path is diagnostic and is disabled in production.
        # Keep an empty buffer here so the rejected experiment has zero
        # per-module residency cost unless explicitly enabled before capture.
        self.register_buffer(
            "a16_zero_rows",
            torch.zeros(
                (0, self.logical_k),
                device=packed_weight.device,
                dtype=torch.bfloat16,
            ),
            persistent=False,
        )
        # Optional Analysis-1 monitor compressed to three rotation rows.  The
        # bank is attached only to the final quantized Flow MLP Down input.
        # It consumes the activation residual already produced by A4 QDQ and
        # writes ten three-value graph slots; it never evaluates another model
        # or materializes an action-space Jacobian online.
        self.register_buffer(
            "rotation_residual_projection",
            torch.empty(0, device=packed_weight.device, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "rotation_residual_slots",
            torch.empty(0, device=packed_weight.device, dtype=torch.float32),
            persistent=False,
        )
        self._rotation_projection_capture_index = 0
        if bias is not None:
            if bias.shape != (self.out_features,):
                raise ValueError("bias shape must equal out_features")
            self.register_buffer("bias", bias.detach().clone())
        else:
            self.bias = None

    @property
    def weight(self) -> torch.Tensor:
        """BF16 dtype anchor for OpenPI code that inspects ``proj.weight.dtype``.

        It contains no weight values.  Matrix storage remains exclusively in
        ``packed_weight`` and code attempting to use the dense tensor shape is
        intentionally unsupported.
        """

        return self._weight_dtype_anchor

    @classmethod
    def from_linear(
        cls,
        linear: torch.nn.Linear,
        *,
        activation_bits: int | ActBits,
        stage: str,
    ) -> "PackedW4Linear":
        packed = quantize_weight_w4(linear.weight.detach().float().cpu())
        return cls(
            packed.data.to(linear.weight.device),
            packed.scale.to(linear.weight.device),
            logical_k=packed.logical_k,
            activation_bits=activation_bits,
            stage=stage,
            bias=linear.bias,
        )

    def set_activation_bits(self, bits: int | ActBits) -> None:
        self.activation_bits = int(ActBits.parse(bits))

    def set_rotation_residual_projection(self, projection: torch.Tensor) -> None:
        """Attach one flow-averaged [token, rotation, K] frozen bank."""

        value = torch.as_tensor(
            projection, device=self.packed_weight.device, dtype=torch.float32
        ).contiguous()
        if (
            value.ndim != 3
            or value.shape[0] != 10
            or value.shape[1] not in (3, 6)
        ):
            raise ValueError(
                "action residual projection must have shape [10,D,K] "
                "with D in {3,6}, "
                f"got {tuple(value.shape)}"
            )
        if value.shape[2] != self.logical_k:
            raise ValueError("rotation projection K does not match Linear input")
        if self.stage != "flow" or self.logical_k != 4096:
            raise ValueError("rotation projection is restricted to Flow MLP Down")
        self.rotation_residual_projection = value
        self.rotation_residual_slots = torch.zeros(
            10, 5, value.shape[1], device=value.device, dtype=torch.float32
        )
        self._rotation_projection_capture_index = 0

    def rotation_residual_step(self) -> torch.Tensor:
        if self.rotation_residual_slots.numel() == 0:
            return torch.zeros(3, device=self.packed_weight.device)
        return self.action_residual_chunk().sum(dim=0)

    def action_residual_chunk(self) -> torch.Tensor:
        """Return the five executed-token residual directions separately."""

        if self.rotation_residual_slots.numel() == 0:
            return torch.zeros(5, 3, device=self.packed_weight.device)
        return -self.rotation_residual_slots.sum(dim=0) / 10.0

    def _record_rotation_residual(
        self, matrix: torch.Tensor, carrier: PackedActivation
    ) -> None:
        if (
            self.rotation_residual_projection.numel() == 0
            or carrier.activation_bits != 4
        ):
            return
        if tuple(matrix.shape) != (10, self.logical_k):
            raise ValueError(
                "rotation residual monitor requires the fixed [10,K] Flow input"
            )
        if carrier.values.dtype != torch.uint8:
            raise TypeError("rotation residual monitor requires packed signed INT4")
        expanded = torch.empty_like(matrix, dtype=torch.int8)
        _native().unpack_int4_signed_out(carrier.values, expanded)
        residual = (
            expanded[:5].float() * carrier.scale[:5, None] - matrix[:5].float()
        )
        contribution = torch.einsum(
            "ti,toi->o", residual, self.rotation_residual_projection[:5]
        )
        slot = self._rotation_projection_capture_index % 10
        self.rotation_residual_slots[slot].copy_(contribution)
        self._rotation_projection_capture_index += 1

    def set_quantvla_input_transform(
        self, transform: DuQuantInputTransform, kind: str
    ) -> None:
        if transform.input_features != self.logical_k:
            raise ValueError(
                f"QuantVLA transform K={transform.input_features} does not match "
                f"Linear K={self.logical_k}"
            )
        if kind not in {
            "identity",
            "smooth_only",
            "smooth_rotation1",
            "smooth_rotation1_permutation",
            "smooth_full",
        }:
            raise ValueError(f"unsupported QuantVLA transform kind: {kind}")
        self.quantvla_transform_kind = kind
        self.quantvla_block_size = int(transform.block_size)
        self.quantvla_fake_qdq_compatible = True
        if kind == "identity":
            return
        self.quantvla_smooth = transform.smooth.to(
            device=self.packed_weight.device, dtype=torch.bfloat16
        ).contiguous()
        if kind in {
            "smooth_rotation1", "smooth_rotation1_permutation", "smooth_full"
        }:
            self.quantvla_rotation_1 = transform.rotation_1.to(
                device=self.packed_weight.device, dtype=torch.bfloat16
            ).contiguous()
        if kind in {"smooth_rotation1_permutation", "smooth_full"}:
            self.quantvla_permutation = transform.permutation.to(
                device=self.packed_weight.device, dtype=torch.int32
            ).contiguous()
            inverse = torch.empty_like(self.quantvla_permutation)
            inverse[self.quantvla_permutation.long()] = torch.arange(
                self.logical_k,
                device=self.packed_weight.device,
                dtype=torch.int32,
            )
            self.quantvla_inverse_permutation = inverse.contiguous()
        if kind == "smooth_full":
            self.quantvla_rotation_2 = transform.rotation_2.to(
                device=self.packed_weight.device, dtype=torch.bfloat16
            ).contiguous()
            if transform.block_size == 32:
                base, sequence = factor_spreading_rotation32(transform.rotation_2)
                self.quantvla_spreading_base = base.to(
                    device=self.packed_weight.device, dtype=torch.bfloat16
                ).contiguous()
                self.quantvla_rotation_2_sequence = torch.tensor(
                    sequence,
                    device=self.packed_weight.device,
                    dtype=torch.int32,
                )
            elif transform.block_size == 64:
                base, sequence = factor_spreading_rotation64(transform.rotation_2)
                self.quantvla_spreading_base = base.to(
                    device=self.packed_weight.device, dtype=torch.bfloat16
                ).contiguous()
                self.quantvla_rotation_2_sequence = torch.tensor(
                    sequence,
                    device=self.packed_weight.device,
                    dtype=torch.int32,
                )

    def _apply_quantvla_input_transform(
        self,
        matrix: torch.Tensor,
        *,
        input_is_smoothed: bool = False,
        input_is_rotated1: bool = False,
        input_is_permuted: bool = False,
    ) -> torch.Tensor:
        kind = self.quantvla_transform_kind
        if kind == "identity":
            return matrix
        if (input_is_rotated1 or input_is_permuted) and kind not in {
            "smooth_rotation1",
            "smooth_rotation1_permutation",
            "smooth_full",
        }:
            raise RuntimeError("pre-rotated QuantVLA input requires R1")
        native = _native()
        if input_is_smoothed or input_is_rotated1 or input_is_permuted:
            result = matrix
        else:
            result = torch.empty_like(matrix)
            native.smooth_divide_bf16_out(
                matrix, self.quantvla_smooth, result
            )
        if not (input_is_rotated1 or input_is_permuted) and kind in {
            "smooth_rotation1", "smooth_rotation1_permutation", "smooth_full"
        }:
            shape = result.shape
            if self.quantvla_fast_r1 and self.quantvla_block_size == 32:
                rotated = torch.empty_like(result)
                native.rotate32_bf16_out(
                    result, self.quantvla_rotation_1, rotated
                )
                result = rotated
            else:
                result = (
                    result.reshape(-1, self.quantvla_block_size)
                    @ self.quantvla_rotation_1
                ).reshape(shape)
        permuted = result
        if kind in {"smooth_rotation1_permutation", "smooth_full"} and not input_is_permuted and not (
            kind == "smooth_full"
            and self.quantvla_fused_permute_r2
            and self.quantvla_block_size == 32
        ):
            permuted = torch.empty_like(result)
            native.permute_bf16_i32_out(
                result, self.quantvla_permutation, permuted
            )
            result = permuted
        if kind == "smooth_full":
            if self.quantvla_fused_permute_r2 and self.quantvla_block_size == 32:
                rotated = torch.empty_like(result)
                native.permute_rotate32_bf16_out(
                    result,
                    self.quantvla_permutation,
                    self.quantvla_rotation_2,
                    rotated,
                )
                result = rotated
            elif self.quantvla_structured_r2:
                result = torch.empty_like(result)
                native.structured_spreading_rotation64_bf16_out(
                    permuted,
                    self.quantvla_spreading_base,
                    self.quantvla_rotation_2_sequence,
                    result,
                )
            else:
                shape = permuted.shape
                result = (
                    permuted.reshape(-1, self.quantvla_block_size)
                    @ self.quantvla_rotation_2
                ).reshape(shape)
        return result.contiguous()

    def forward_quantvla_smoothed(self, input: torch.Tensor) -> torch.Tensor:
        """Consume an input whose exact BF16 smoothing was fused upstream."""

        carrier = self.quantize_quantvla_smoothed(input)
        return self.forward_quantized(carrier)

    def quantize_quantvla_smoothed(
        self, input: torch.Tensor, *, dual_plane_a8: bool = False
    ) -> PackedActivation:
        """Return the exact QuantVLA carrier after upstream BF16 smoothing.

        ``dual_plane_a8`` changes only the lossless storage of each signed
        INT8 code: q = low_u4 + 16 * high_s4.  The DuQuant transform,
        power-of-two row scale, rounding, and resident W4 bitstream are
        unchanged.
        """

        if not self.quantvla_power_of_two_scales:
            raise RuntimeError(
                "pre-smoothed QuantVLA input requires power-of-two runtime semantics"
            )
        if self.quantvla_transform_kind == "identity":
            raise RuntimeError("identity QuantVLA groups have no smoothing to fuse")
        if not input.is_cuda or input.dtype != torch.bfloat16:
            raise TypeError("pre-smoothed QuantVLA input must be CUDA BF16")
        if input.shape[-1] != self.logical_k:
            raise ValueError("pre-smoothed QuantVLA input K does not match Linear")
        matrix = input.reshape(-1, self.logical_k).contiguous()
        if dual_plane_a8:
            if (
                self.activation_bits != 8
                or self.stage != "prefix"
                or matrix.shape != (544, 16384)
                or self.logical_k != 16384
                or self.out_features != 2048
                or not self.defer_residual
            ):
                raise RuntimeError(
                    "QuantVLA dual-plane carrier is restricted to fixed Prefix Down; "
                    f"got shape={tuple(matrix.shape)}, bits={self.activation_bits}, "
                    f"stage={self.stage}, K={self.logical_k}, "
                    f"N={self.out_features}, defer_residual={self.defer_residual}"
                )
            low = torch.empty(
                matrix.shape[0], self.logical_k // 2,
                device=matrix.device, dtype=torch.uint8,
            )
            high = torch.empty_like(low)
            scale = torch.empty(
                matrix.shape[0], device=matrix.device, dtype=torch.float32
            )
            if (
                self.quantvla_fused_prefix_r2_quant
                and self.quantvla_transform_kind == "smooth_full"
                and self.quantvla_block_size == 32
            ):
                # Input is already smoothed by the fused GateUp producer.
                # Preserve the exact R1 BF16 boundary, then fuse zigzag, R2,
                # Pow2 scale reduction, and lossless U4/S4 carrier emission.
                if self.quantvla_fast_r1:
                    rotated1 = torch.empty_like(matrix)
                    _native().rotate32_bf16_out(
                        matrix, self.quantvla_rotation_1, rotated1
                    )
                else:
                    rotated1 = (
                        matrix.reshape(-1, self.quantvla_block_size)
                        @ self.quantvla_rotation_1
                    ).reshape(matrix.shape)
                if self.quantvla_structured_prefix_r2_quant:
                    _native().permute_structured_spreading32_quantize_pow2_dual_int4_out(
                        rotated1.contiguous(),
                        self.quantvla_permutation,
                        self.quantvla_spreading_base,
                        self.quantvla_rotation_2_sequence,
                        low,
                        high,
                        scale,
                    )
                else:
                    _native().permute_rotate32_quantize_pow2_dual_int4_variant_out(
                        rotated1.contiguous(),
                        self.quantvla_permutation,
                        self.quantvla_rotation_2,
                        low,
                        high,
                        scale,
                        self.quantvla_prefix_r2_dual_threads,
                    )
            else:
                matrix = self._apply_quantvla_input_transform(
                    matrix, input_is_smoothed=True
                )
                _native().quantize_pow2_int8_dual_int4_out(
                    matrix, low, high, scale
                )
            return PackedActivation(
                values=low,
                scale=scale,
                logical_shape=torch.Size(input.shape),
                activation_bits=8,
                secondary_values=high,
            )
        matrix = self._apply_quantvla_input_transform(
            matrix, input_is_smoothed=True
        )
        carrier = self._quantvla_power_of_two_activation(
            matrix, torch.Size(input.shape)
        )
        return carrier

    def forward_quantvla_rotated1(self, input: torch.Tensor) -> torch.Tensor:
        """Consume an input after exact BF16 smoothing and DuQuant R1."""

        carrier = self.quantize_quantvla_rotated1(input)
        return self.forward_quantized(carrier)

    def quantize_quantvla_rotated1(
        self, input: torch.Tensor, *, dual_plane_a8: bool = False
    ) -> PackedActivation:
        """Return the exact packed carrier after upstream smoothing and R1."""

        if not self.quantvla_power_of_two_scales:
            raise RuntimeError(
                "pre-rotated QuantVLA input requires power-of-two runtime semantics"
            )
        if not input.is_cuda or input.dtype != torch.bfloat16:
            raise TypeError("pre-rotated QuantVLA input must be CUDA BF16")
        if input.shape[-1] != self.logical_k:
            raise ValueError("pre-rotated QuantVLA input K does not match Linear")
        matrix = input.reshape(-1, self.logical_k).contiguous()
        if dual_plane_a8:
            if (
                not self.quantvla_fused_prefix_r2_quant
                or self.stage != "prefix"
                or self.activation_bits != 8
                or self.quantvla_transform_kind != "smooth_full"
                or self.quantvla_block_size != 32
                or matrix.shape != (544, 16384)
                or self.out_features != 2048
                or not self.defer_residual
            ):
                raise RuntimeError(
                    "pre-R1 QuantVLA dual-plane carrier requires fixed Prefix Down"
                )
            low = torch.empty(
                matrix.shape[0], self.logical_k // 2,
                device=matrix.device, dtype=torch.uint8,
            )
            high = torch.empty_like(low)
            scale = torch.empty(
                matrix.shape[0], device=matrix.device, dtype=torch.float32
            )
            _native().permute_rotate32_quantize_pow2_dual_int4_variant_out(
                matrix,
                self.quantvla_permutation,
                self.quantvla_rotation_2,
                low,
                high,
                scale,
                self.quantvla_prefix_r2_dual_threads,
            )
            return PackedActivation(
                values=low,
                scale=scale,
                logical_shape=torch.Size(input.shape),
                activation_bits=8,
                secondary_values=high,
            )
        if (
            self.quantvla_fused_prefix_r2_quant
            and self.stage == "prefix"
            and self.activation_bits == 8
            and self.quantvla_transform_kind == "smooth_full"
            and self.quantvla_block_size == 32
            and self.logical_k <= 2048
        ):
            values = torch.empty_like(matrix, dtype=torch.int8)
            scale = torch.empty(
                matrix.shape[0], device=matrix.device, dtype=torch.float32
            )
            _native().permute_rotate32_quantize_pow2_int8_out(
                matrix,
                self.quantvla_permutation,
                self.quantvla_rotation_2,
                values,
                scale,
            )
            return PackedActivation(
                values=values,
                scale=scale,
                logical_shape=torch.Size(input.shape),
                activation_bits=8,
            )
        if (
            self.quantvla_fused_flow_r2_quant
            and self.stage == "flow"
            and self.activation_bits == 4
            and self.quantvla_transform_kind == "smooth_full"
            and self.quantvla_block_size == 32
            and self.logical_k <= 4096
        ):
            values = torch.empty(
                matrix.shape[0], self.logical_k // 2,
                device=matrix.device, dtype=torch.uint8,
            )
            scale = torch.empty(
                matrix.shape[0], device=matrix.device, dtype=torch.float32
            )
            _native().permute_rotate32_quantize_pow2_int4_out(
                matrix,
                self.quantvla_permutation,
                self.quantvla_rotation_2,
                values,
                scale,
            )
            carrier = PackedActivation(
                values=values,
                scale=scale,
                logical_shape=torch.Size(input.shape),
                activation_bits=4,
            )
            return carrier
        matrix = self._apply_quantvla_input_transform(
            matrix, input_is_smoothed=True, input_is_rotated1=True
        )
        carrier = self._quantvla_power_of_two_activation(
            matrix, torch.Size(input.shape)
        )
        return carrier

    def forward_quantvla_permuted(self, input: torch.Tensor) -> torch.Tensor:
        """Consume input after exact smoothing, R1, and zigzag permutation."""

        carrier = self.quantize_quantvla_permuted(input)
        return self.forward_quantized(carrier)

    def quantize_quantvla_permuted(self, input: torch.Tensor) -> PackedActivation:
        """Return the exact packed carrier after upstream permutation."""

        if not self.quantvla_power_of_two_scales:
            raise RuntimeError(
                "pre-permuted QuantVLA input requires power-of-two semantics"
            )
        if self.quantvla_transform_kind not in {
            "smooth_rotation1_permutation", "smooth_full"
        }:
            raise RuntimeError("pre-permuted input requires a permutation")
        if not input.is_cuda or input.dtype != torch.bfloat16:
            raise TypeError("pre-permuted QuantVLA input must be CUDA BF16")
        if input.shape[-1] != self.logical_k:
            raise ValueError("pre-permuted QuantVLA input K does not match")
        matrix = input.reshape(-1, self.logical_k).contiguous()
        if (
            self.quantvla_fused_flow_r2_quant
            and self.stage == "flow"
            and self.activation_bits == 4
            and self.quantvla_transform_kind == "smooth_full"
            and self.quantvla_block_size == 32
            and self.logical_k == 4096
        ):
            values = torch.empty(
                matrix.shape[0], self.logical_k // 2,
                device=matrix.device, dtype=torch.uint8,
            )
            scale = torch.empty(
                matrix.shape[0], device=matrix.device, dtype=torch.float32
            )
            if self.rotation_residual_projection.numel() == 0:
                _native().rotate32_quantize_pow2_int4_out(
                    matrix, self.quantvla_rotation_2, values, scale
                )
            else:
                slot = self._rotation_projection_capture_index % 10
                _native().rotate32_quantize_pow2_int4_project_out(
                    matrix,
                    self.quantvla_rotation_2,
                    values,
                    scale,
                    self.rotation_residual_projection,
                    self.rotation_residual_slots[slot],
                )
                self._rotation_projection_capture_index += 1
            return PackedActivation(
                values=values,
                scale=scale,
                logical_shape=torch.Size(input.shape),
                activation_bits=4,
            )
        matrix = self._apply_quantvla_input_transform(
            matrix,
            input_is_smoothed=True,
            input_is_rotated1=True,
            input_is_permuted=True,
        )
        carrier = self._quantvla_power_of_two_activation(
            matrix, torch.Size(input.shape)
        )
        return carrier

    def _quantvla_activation_qdq(self, matrix: torch.Tensor) -> torch.Tensor:
        if self.activation_bits not in (2, 4, 8):
            return matrix
        qmax = float((1 << (self.activation_bits - 1)) - 1)
        work = matrix.float()
        scale = work.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / qmax
        return (
            torch.round(work / scale).clamp(-qmax, qmax) * scale
        ).to(matrix.dtype)

    def _quantvla_power_of_two_activation(
        self, matrix: torch.Tensor, logical_shape: torch.Size
    ) -> PackedActivation:
        if (
            self.activation_bits == 2
            and self.a2_runtime_eligible
        ):
            # Apply one structured ternary definition to every eligible GateUp.
            native = _native()
            rows, columns = matrix.shape
            padded_rows = (rows + 31) // 32 * 32
            metadata_rows = padded_rows
            values = torch.empty(
                padded_rows,
                columns // 4,
                device=matrix.device,
                dtype=torch.uint8,
            )
            scale = torch.empty(
                padded_rows, device=matrix.device, dtype=torch.float32
            )
            metadata = torch.empty(
                metadata_rows * (columns // 64),
                device=matrix.device,
                dtype=torch.int32,
            )
            native.quantize_pack_sparse_int2_out(
                matrix.contiguous(), values, scale, metadata
            )
            return PackedActivation(
                values=values,
                scale=scale,
                logical_shape=logical_shape,
                activation_bits=2,
                sparse_metadata=metadata,
            )
        if self.activation_bits in (4, 8):
            native = _native()
            rows, columns = matrix.shape
            if self.activation_bits == 4:
                values = torch.empty(
                    rows,
                    (columns + 1) // 2,
                    device=matrix.device,
                    dtype=torch.uint8,
                )
                threads = self.a4_quant_threads
            else:
                values = torch.empty_like(matrix, dtype=torch.int8)
                threads = self.a8_quant_threads
            scale = torch.empty(
                rows, device=matrix.device, dtype=torch.float32
            )
            native.quantize_pow2_signed_warp_out(
                matrix, values, scale, self.activation_bits, threads
            )
            carrier = PackedActivation(
                values=values,
                scale=scale,
                logical_shape=logical_shape,
                activation_bits=self.activation_bits,
            )
            self._record_rotation_residual(matrix, carrier)
            return carrier

        # A2 remains a correctness-first prototype. Its sparse 2:4 packing
        # has a different representation and is fused separately.
        qmax = float((1 << (self.activation_bits - 1)) - 1)
        work = matrix.float()
        scale = nearest_power_of_two_scale(
            work.abs().amax(dim=-1).clamp_min(1e-8) / qmax
        )
        codes = torch.round(work / scale[:, None]).clamp(-qmax, qmax).to(torch.int8)
        if self.activation_bits == 2:
            encoded = codes.to(torch.int16).bitwise_and(0x3).to(torch.uint8)
            values = (
                encoded[..., 0::4]
                | (encoded[..., 1::4] << 2)
                | (encoded[..., 2::4] << 4)
                | (encoded[..., 3::4] << 6)
            ).contiguous()
        else:
            raise ValueError("power-of-two activation path requires A2/A4/A8")
        return PackedActivation(
            values=values,
            scale=scale.contiguous(),
            logical_shape=logical_shape,
            activation_bits=self.activation_bits,
        )

    def enable_quantvla_dense_qdq_oracle(self) -> None:
        """Materialize a diagnostic BF16 view of the resident W4 bitstream."""

        integer = unpack_int4(self.packed_weight, self.logical_k)
        self._quantvla_dense_qdq_weight = (
            integer.float() * self.weight_scale[:, None]
        ).bfloat16()
        self.quantvla_dense_qdq_oracle = True

    def forward_quantized(self, input: PackedActivation) -> torch.Tensor:
        if self._weight_prefetch_ticket is not None:
            self._weight_prefetch_ticket.wait_down()
        if input.activation_bits != self.activation_bits:
            raise ValueError("packed activation and Linear precision differ")
        if input.logical_shape[-1] != self.logical_k:
            raise ValueError("packed activation K does not match Linear")
        rows = input.values.shape[0]
        logical_rows = 1
        for extent in input.logical_shape[:-1]:
            logical_rows *= int(extent)
        output = torch.empty(
            rows,
            self.out_features,
            device=input.values.device,
            dtype=torch.bfloat16,
        )
        native = _native()
        if self.activation_bits == 2:
            if input.sparse_metadata is not None:
                native.cutlass_sparse_w4a2_scaled_out(
                    input.values,
                    input.scale,
                    input.sparse_metadata,
                    self.packed_weight,
                    self.weight_scale,
                    output,
                    self.logical_k,
                )
            else:
                native.cutlass_w4a2_scaled_out(
                    input.values,
                    input.scale,
                    self.packed_weight,
                    self.weight_scale,
                    output,
                    self.logical_k,
                )
        elif self.activation_bits == 4:
            if self.a4_linear_variant >= 0:
                native.cutlass_w4a4_scaled_variant_out(
                    input.values,
                    input.scale,
                    self.packed_weight,
                    self.weight_scale,
                    output,
                    self.logical_k,
                    self.a4_linear_variant,
                )
            else:
                native.cutlass_w4a4_scaled_out(
                    input.values,
                    input.scale,
                    self.packed_weight,
                    self.weight_scale,
                    output,
                    self.logical_k,
                )
        elif self.activation_bits == 8:
            if input.secondary_values is not None:
                if (
                    self.stage != "prefix"
                    or rows != 544
                    or self.logical_k != 2048
                    or self.out_features not in (2560, 32768)
                    or self.defer_residual
                    or self.bias is not None
                ):
                    raise RuntimeError(
                        "dual-plane A8 carrier reached an unsupported Linear: "
                        f"stage={self.stage}, M={rows}, N={self.out_features}, "
                        f"K={self.logical_k}"
                    )
                native.cutlass_w4a8_dual_int4_scaled_out(
                    input.values,
                    input.secondary_values,
                    input.scale,
                    self.packed_weight,
                    self.weight_scale,
                    output,
                    self.logical_k,
                    False,
                    False,
                    self.a8_dual_plane_stages,
                )
            elif self.a8_use_expanded_gate_up_oracle:
                if (
                    self.stage != "prefix"
                    or rows != 544
                    or self.logical_k != 2048
                    or self.out_features != 32768
                    or self.defer_residual
                    or self.bias is not None
                    or self.a8_expanded_gate_up_oracle.shape
                    != (self.out_features, self.logical_k)
                ):
                    raise RuntimeError(
                        "expanded GateUp Oracle reached an unsupported Linear: "
                        f"stage={self.stage}, M={rows}, N={self.out_features}, "
                        f"K={self.logical_k}, expanded="
                        f"{tuple(self.a8_expanded_gate_up_oracle.shape)}"
                    )
                native.cutlass_w8a8_signed_scaled_oracle_out(
                    input.values,
                    input.scale,
                    self.a8_expanded_gate_up_oracle,
                    self.weight_scale,
                    output,
                    self.a8_expanded_gate_up_oracle_variant,
                )
            elif self._a8_rolling_expanded_gate_up is not None:
                if (
                    self.stage != "prefix"
                    or rows != 544
                    or self.logical_k != 2048
                    or self.out_features != 32768
                    or self.defer_residual
                    or self.bias is not None
                ):
                    raise RuntimeError(
                        "rolling GateUp W8 buffer reached an unsupported Linear"
                    )
                native.cutlass_w8a8_signed_scaled_oracle_out(
                    input.values,
                    input.scale,
                    self._a8_rolling_expanded_gate_up,
                    self.weight_scale,
                    output,
                    7,
                )
            elif self.a8_linear_variant >= 0:
                if self._a8_parallel_tail_stream is not None:
                    if not (
                        self.a8_linear_variant == 45
                        and rows == 544
                        and self.logical_k == 2048
                        and self.out_features == 32768
                        and not self.defer_residual
                    ):
                        raise RuntimeError(
                            "parallel Prefix GateUp tail reached an unsupported Linear"
                        )
                    origin = torch.cuda.current_stream(input.values.device)
                    tail_stream = self._a8_parallel_tail_stream
                    tail_stream.wait_stream(origin)
                    native.cutlass_w4a8_signed_scaled_variant_out(
                        input.values[:512],
                        input.scale[:512],
                        self.packed_weight,
                        self.weight_scale,
                        output[:512],
                        self.logical_k,
                        45,
                    )
                    with torch.cuda.stream(tail_stream):
                        native.cutlass_w4a8_signed_scaled_variant_out(
                            input.values[512:],
                            input.scale[512:],
                            self.packed_weight,
                            self.weight_scale,
                            output[512:],
                            self.logical_k,
                            1,
                        )
                    origin.wait_stream(tail_stream)
                else:
                    native.cutlass_w4a8_signed_scaled_variant_out(
                        input.values,
                        input.scale,
                        self.packed_weight,
                        self.weight_scale,
                        output,
                        self.logical_k,
                        self.a8_linear_variant,
                    )
            elif self.a8_m544_fixed_tail and rows == 544 and (
                (self.out_features == 32768 and self.logical_k == 2048)
                or (self.out_features == 2560 and self.logical_k == 2048)
            ):
                native.cutlass_w4a8_signed_scaled_variant_out(
                    input.values,
                    input.scale,
                    self.packed_weight,
                    self.weight_scale,
                    output,
                    self.logical_k,
                    19 if self.out_features == 32768 else 20,
                )
            else:
                native.cutlass_w4a8_signed_scaled_out(
                    input.values,
                    input.scale,
                    self.packed_weight,
                    self.weight_scale,
                    output,
                    self.logical_k,
                )
        else:
            raise ValueError("only A2/A4/A8 activations can be prequantized")
        if self.bias is not None:
            output = output + self.bias.to(output.dtype)
        return output[:logical_rows].reshape(
            *input.logical_shape[:-1], self.out_features
        )

    def _a16_pad_to_m16(self, matrix: torch.Tensor) -> torch.Tensor:
        rows = int(matrix.shape[0])
        if not 0 < rows < 16 or self.stage != "flow":
            raise ValueError("A16 M16 padding is restricted to fixed small-M flow")
        return torch.cat((matrix, self.a16_zero_rows[: 16 - rows]), dim=0)

    def _a16_independent_qdq_forward(
        self,
        matrix: torch.Tensor,
        *,
        packed_weight: torch.Tensor | None = None,
        weight_scale: torch.Tensor | None = None,
        weight_scale_qdq: torch.Tensor | None = None,
        out_features: int | None = None,
    ) -> torch.Tensor:
        """Fast canonical-W4 path matching the frozen independent QDQ tree.

        Marlin's default 108-CTA stripe grid splits narrow output slices along
        K and stores BF16 partial sums.  Here one CTA owns each complete
        (M64,N256) or (M16,N128) slice.  The 968-row prefix tail remains on the
        deterministic compact kernel, so no partial output is ever rounded
        before the final BF16 epilogue.
        """

        native = _native()
        packed = self.packed_weight if packed_weight is None else packed_weight
        scale = self.weight_scale if weight_scale is None else weight_scale
        qdq_scale = (
            self.weight_scale_qdq_fp32
            if weight_scale_qdq is None
            else weight_scale_qdq
        )
        width = self.out_features if out_features is None else int(out_features)
        rows = int(matrix.shape[0])
        output = torch.empty(
            rows, width, device=matrix.device, dtype=torch.bfloat16
        )

        # Prefix Down is the sole very-long-K QuantVLA hot shape
        # (M968,N2048,K16384).  Marlin splits that K reduction across stripes
        # and rounds partials, yielding 1e-3--3e-3 local error versus the
        # independent BF16-QDQ definition.  Let one canonical CTA own the full
        # K reduction for this shape.  It still consumes the same resident W4
        # bitstream and scale; no dense weight or repack is introduced.
        if (
            self.stage == "prefix"
            and self.logical_k == 16384
            and width == 2048
            and packed_weight is None
            and not self.a16_parallel_prefix_down
        ):
            native.canonical_w4bf16_qdq_out(
                matrix,
                packed,
                scale,
                output,
                self.logical_k,
                1,
            )
            return output

        def launch_marlin(part: torch.Tensor, destination: torch.Tensor) -> None:
            part_rows = int(part.shape[0])
            if part_rows <= 16:
                blocks = width // 128
            else:
                if part_rows % 64:
                    raise RuntimeError("exact Marlin main rows must be M64 aligned")
                blocks = (part_rows // 64) * (width // 256)
            native.marlin_canonical_w4bf16_qdq_out(
                part,
                packed,
                qdq_scale,
                self.a16_workspace,
                destination,
                -1,
                -1,
                16,
                blocks,
            )

        if rows > 16 and rows % 64:
            main_rows = rows // 64 * 64
            if main_rows:
                launch_marlin(matrix[:main_rows], output[:main_rows])
            tail = matrix[main_rows:]
            if self.a16_tuned_exact_tail and int(tail.shape[0]) <= 16:
                variant = (
                    1
                    if self.logical_k == 2048 and width == 32768
                    else 3
                )
                native.canonical_w4bf16_qdq_small_m_variant_out(
                    tail,
                    packed,
                    scale,
                    output[main_rows:],
                    self.logical_k,
                    variant,
                )
            elif self.a16_marlin_exact_tail and int(tail.shape[0]) <= 16:
                launch_marlin(tail, output[main_rows:])
            else:
                native.canonical_w4bf16_qdq_out(
                    tail,
                    packed,
                    scale,
                    output[main_rows:],
                    self.logical_k,
                    1,
                )
        else:
            launch_marlin(matrix, output)
        return output

    def forward(self, input: PackedActivation | torch.Tensor) -> torch.Tensor:
        if isinstance(input, PackedActivation):
            return self.forward_quantized(input)
        if self._weight_prefetch_ticket is not None:
            self._weight_prefetch_ticket.wait_down()
        if not input.is_cuda or input.dtype != torch.bfloat16:
            raise TypeError("PackedW4Linear requires CUDA BF16 input")
        if input.shape[-1] != self.logical_k:
            raise ValueError(
                f"input K changed: {input.shape[-1]} != {self.logical_k}"
            )
        native = _native()
        matrix = input.reshape(-1, self.logical_k).contiguous()
        matrix = self._apply_quantvla_input_transform(matrix)
        if (
            self.quantvla_power_of_two_scales
            and self.activation_bits in (2, 4, 8)
        ):
            carrier = self._quantvla_power_of_two_activation(
                matrix, torch.Size(input.shape)
            )
            return self.forward_quantized(carrier)
        if self.quantvla_fake_qdq_compatible and self.activation_bits in (2, 4, 8):
            matrix = self._quantvla_activation_qdq(matrix)
            if self.quantvla_dense_qdq_oracle:
                output = torch.nn.functional.linear(
                    matrix, self._quantvla_dense_qdq_weight
                )
            else:
                output = self._a16_independent_qdq_forward(matrix)
            if self.bias is not None:
                output = output + self.bias.to(output.dtype)
            return output.reshape(*input.shape[:-1], self.out_features)
        rows = matrix.shape[0]
        if self.activation_bits == 2:
            packed_int2 = torch.empty(
                rows,
                self.logical_k // 4,
                device=matrix.device,
                dtype=torch.uint8,
            )
            input_scale = torch.empty(
                rows, device=matrix.device, dtype=torch.float32
            )
            native.quantize_pack_int2_out(matrix, packed_int2, input_scale)
            if self.defer_residual:
                return DeferredPackedResidual(
                    self,
                    packed_int2,
                    input_scale,
                    torch.Size((*input.shape[:-1], self.out_features)),
                )
            output = torch.empty(
                rows, self.out_features, device=matrix.device, dtype=torch.bfloat16
            )
            native.cutlass_w4a2_scaled_out(
                packed_int2,
                input_scale,
                self.packed_weight,
                self.weight_scale,
                output,
                self.logical_k,
            )
        elif self.activation_bits == 4:
            packed_input = torch.empty(
                rows,
                self.logical_k // 2,
                device=matrix.device,
                dtype=torch.uint8,
            )
            input_scale = torch.empty(rows, device=matrix.device, dtype=torch.float32)
            native.quantize_signed_warp_out(
                matrix, packed_input, input_scale, 4, self.a4_quant_threads
            )
            if self.defer_residual:
                return DeferredPackedResidual(
                    self,
                    packed_input,
                    input_scale,
                    torch.Size((*input.shape[:-1], self.out_features)),
                )
            output = torch.empty(
                rows, self.out_features, device=matrix.device, dtype=torch.bfloat16
            )
            if self.a4_linear_variant >= 0:
                native.cutlass_w4a4_scaled_variant_out(
                    packed_input,
                    input_scale,
                    self.packed_weight,
                    self.weight_scale,
                    output,
                    self.logical_k,
                    self.a4_linear_variant,
                )
            else:
                native.cutlass_w4a4_scaled_out(
                    packed_input,
                    input_scale,
                    self.packed_weight,
                    self.weight_scale,
                    output,
                    self.logical_k,
                )
        elif self.activation_bits == 8:
            quantized_input = torch.empty_like(matrix, dtype=torch.int8)
            input_scale = torch.empty(rows, device=matrix.device, dtype=torch.float32)
            native.quantize_signed_warp_out(
                matrix, quantized_input, input_scale, 8, self.a8_quant_threads
            )
            if self.defer_residual:
                return DeferredPackedResidual(
                    self,
                    quantized_input,
                    input_scale,
                    torch.Size((*input.shape[:-1], self.out_features)),
                )
            output = torch.empty(
                rows, self.out_features, device=matrix.device, dtype=torch.bfloat16
            )
            if self.a8_linear_variant >= 0:
                native.cutlass_w4a8_signed_scaled_variant_out(
                    quantized_input,
                    input_scale,
                    self.packed_weight,
                    self.weight_scale,
                    output,
                    self.logical_k,
                    self.a8_linear_variant,
                )
            elif self.a8_m544_fixed_tail and rows == 544 and (
                (self.out_features == 32768 and self.logical_k == 2048)
                or (self.out_features == 2560 and self.logical_k == 2048)
            ):
                native.cutlass_w4a8_signed_scaled_variant_out(
                    quantized_input,
                    input_scale,
                    self.packed_weight,
                    self.weight_scale,
                    output,
                    self.logical_k,
                    19 if self.out_features == 32768 else 20,
                )
            else:
                native.cutlass_w4a8_signed_scaled_out(
                    quantized_input,
                    input_scale,
                    self.packed_weight,
                    self.weight_scale,
                    output,
                    self.logical_k,
                )
        elif self.activation_bits == 16 and self.a16_independent_qdq:
            output = self._a16_independent_qdq_forward(matrix)
        elif self.activation_bits == 16:
            chunks = int(self.a16_output_chunks)
            if self.a16_stable_small_m and rows <= 16:
                used_padding = self.a16_padded_small_m and rows < 16
                if used_padding:
                    padded_input = self._a16_pad_to_m16(matrix)
                    padded_output = torch.empty(
                        16, self.out_features,
                        device=matrix.device, dtype=torch.bfloat16,
                    )
                    native.marlin_canonical_w4bf16_out(
                        padded_input,
                        self.packed_weight,
                        self.weight_scale_fp16,
                        self.a16_workspace,
                        padded_output,
                        -1,
                        -1,
                        16,
                        self.a16_sms,
                    )
                    output = padded_output[:rows]
                else:
                    output = torch.empty(
                        rows, self.out_features,
                        device=matrix.device, dtype=torch.bfloat16,
                    )
                if (not used_padding and
                    self.a16_split_k
                    and self.stage == "flow"
                    and self.logical_k >= 4096
                    and self.out_features <= 1024
                ):
                    # Restrict production reassociation to the long-K Down
                    # projection; all other split variants are performance
                    # oracles until they pass the end-to-end action gate.
                    split_count = 2
                    while split_count > 1 and (
                        self.logical_k // 64
                    ) % split_count:
                        split_count //= 2
                    if split_count > 1:
                        workspace = torch.empty(
                            split_count * rows * self.out_features,
                            device=matrix.device,
                            dtype=torch.float32,
                        )
                        native.canonical_w4bf16_compact_splitk_scaled_out(
                            matrix,
                            self.packed_weight,
                            self.weight_scale,
                            workspace,
                            output,
                            self.logical_k,
                            split_count,
                        )
                    else:
                        native.canonical_w4bf16_compact_scaled_out(
                            matrix,
                            self.packed_weight,
                            self.weight_scale,
                            output,
                            self.logical_k,
                        )
                elif not used_padding:
                    if self.out_features == 1024:
                        native.canonical_w4bf16_compact_narrow_variant_out(
                            matrix,
                            self.packed_weight,
                            self.weight_scale,
                            output,
                            self.logical_k,
                            self.a16_narrow_variant,
                        )
                    else:
                        native.canonical_w4bf16_compact_scaled_out(
                            matrix,
                            self.packed_weight,
                            self.weight_scale,
                            output,
                            self.logical_k,
                        )
            elif self.a16_stable_small_m and rows % 16:
                main_rows = rows // 16 * 16
                if self.a16_direct_tail_output:
                    output = torch.empty(
                        rows, self.out_features,
                        device=matrix.device, dtype=torch.bfloat16,
                    )
                    main_output = output[:main_rows]
                else:
                    main_output = torch.empty(
                        main_rows,
                        self.out_features,
                        device=matrix.device,
                        dtype=torch.bfloat16,
                    )
                native.marlin_canonical_w4bf16_out(
                    matrix[:main_rows],
                    self.packed_weight,
                    self.weight_scale_fp16,
                    self.a16_workspace,
                    main_output,
                    -1,
                    -1,
                    16,
                    self.a16_sms,
                )
                tail_output = (
                    output[main_rows:]
                    if self.a16_direct_tail_output
                    else torch.empty(
                        rows - main_rows,
                        self.out_features,
                        device=matrix.device,
                        dtype=torch.bfloat16,
                    )
                )
                native.canonical_w4bf16_compact_scaled_out(
                    matrix[main_rows:],
                    self.packed_weight,
                    self.weight_scale,
                    tail_output,
                    self.logical_k,
                )
                if not self.a16_direct_tail_output:
                    output = torch.cat((main_output, tail_output), dim=0)
            elif chunks == 1:
                output = torch.empty(
                    rows, self.out_features, device=matrix.device, dtype=torch.bfloat16
                )
                native.marlin_canonical_w4bf16_out(
                    matrix,
                    self.packed_weight,
                    self.weight_scale_fp16,
                    self.a16_workspace,
                    output,
                    -1,
                    -1,
                    16,
                    self.a16_sms,
                )
            else:
                if self.out_features % chunks:
                    raise RuntimeError("A16 output chunks must divide N")
                width = self.out_features // chunks
                workspace_width = self.a16_workspace.numel() // chunks
                partial_outputs = []
                for index in range(chunks):
                    begin = index * width
                    end = begin + width
                    workspace_begin = index * workspace_width
                    workspace_end = workspace_begin + workspace_width
                    partial = torch.empty(
                        rows, width, device=matrix.device, dtype=torch.bfloat16
                    )
                    native.marlin_canonical_w4bf16_out(
                        matrix,
                        self.packed_weight[begin:end],
                        self.weight_scale_fp16[:, begin:end],
                        self.a16_workspace[workspace_begin:workspace_end],
                        partial,
                    )
                    partial_outputs.append(partial)
                output = torch.cat(partial_outputs, dim=1)
        else:
            raise RuntimeError(f"unsupported captured activation precision A{self.activation_bits}")
        if self.bias is not None:
            output = output + self.bias.to(output.dtype)
        return output.reshape(*input.shape[:-1], self.out_features)

    def forward_interleaved_gate_up_product(
        self, input: torch.Tensor
    ) -> torch.Tensor:
        """Run the frozen A16 prefix GateUp directly into half-width BF16."""

        if self.activation_bits != 16 or self.stage != "prefix":
            raise RuntimeError("native interleaved GateUp is an A16 prefix path")
        if self.bias is not None or self.out_features % 2:
            raise RuntimeError("native interleaved GateUp requires even bias-free output")
        if not input.is_cuda or input.dtype != torch.bfloat16:
            raise TypeError("native interleaved GateUp requires CUDA BF16 input")
        matrix = input.reshape(-1, self.logical_k).contiguous()
        rows = matrix.shape[0]
        native = _native()
        if self.a16_independent_qdq:
            projected = self._a16_independent_qdq_forward(matrix)
            output = torch.empty(
                rows,
                self.out_features // 2,
                device=matrix.device,
                dtype=torch.bfloat16,
            )
            native.gate_up_product_bf16_out(projected, output, True)
        elif self.a16_stable_small_m and rows <= 16:
            if self.a16_padded_small_m and rows < 16:
                padded_input = self._a16_pad_to_m16(matrix)
                padded_projected = torch.empty(
                    16, self.out_features,
                    device=matrix.device, dtype=torch.bfloat16,
                )
                native.marlin_canonical_w4bf16_out(
                    padded_input,
                    self.packed_weight,
                    self.weight_scale_fp16,
                    self.a16_workspace,
                    padded_projected,
                    -1,
                    -1,
                    16,
                    self.a16_sms,
                )
                projected = padded_projected[:rows]
            else:
                projected = torch.empty(
                    rows, self.out_features,
                    device=matrix.device, dtype=torch.bfloat16,
                )
                native.canonical_w4bf16_compact_scaled_out(
                    matrix,
                    self.packed_weight,
                    self.weight_scale,
                    projected,
                    self.logical_k,
                )
            output = torch.empty(
                rows,
                self.out_features // 2,
                device=matrix.device,
                dtype=torch.bfloat16,
            )
            native.gate_up_product_bf16_out(projected, output, True)
        elif self.a16_stable_small_m and rows % 16:
            main_rows = rows // 16 * 16
            main_scratch = torch.empty(
                main_rows,
                self.out_features,
                device=matrix.device,
                dtype=torch.bfloat16,
            )
            if self.a16_direct_tail_output:
                output = torch.empty(
                    rows, self.out_features // 2,
                    device=matrix.device, dtype=torch.bfloat16,
                )
                main_output = output[:main_rows]
            else:
                main_output = torch.empty(
                    main_rows,
                    self.out_features // 2,
                    device=matrix.device,
                    dtype=torch.bfloat16,
                )
            native.marlin_canonical_w4bf16_gate_up_out(
                matrix[:main_rows],
                self.packed_weight,
                self.weight_scale_fp16,
                self.a16_workspace,
                main_scratch,
                main_output,
            )
            tail_rows = rows - main_rows
            tail_projected = torch.empty(
                tail_rows,
                self.out_features,
                device=matrix.device,
                dtype=torch.bfloat16,
            )
            native.canonical_w4bf16_compact_scaled_out(
                matrix[main_rows:],
                self.packed_weight,
                self.weight_scale,
                tail_projected,
                self.logical_k,
            )
            tail_output = (
                output[main_rows:]
                if self.a16_direct_tail_output
                else torch.empty(
                    tail_rows,
                    self.out_features // 2,
                    device=matrix.device,
                    dtype=torch.bfloat16,
                )
            )
            native.gate_up_product_bf16_out(tail_projected, tail_output, True)
            if not self.a16_direct_tail_output:
                output = torch.cat((main_output, tail_output), dim=0)
        else:
            output = torch.empty(
                rows,
                self.out_features // 2,
                device=matrix.device,
                dtype=torch.bfloat16,
            )
            scratch = torch.empty(
                rows,
                self.out_features,
                device=matrix.device,
                dtype=torch.bfloat16,
            )
            native.marlin_canonical_w4bf16_gate_up_out(
                matrix,
                self.packed_weight,
                self.weight_scale_fp16,
                self.a16_workspace,
                scratch,
                output,
            )
        return output.reshape(*input.shape[:-1], self.out_features // 2)


class DeferredPackedResidual:
    """Delay an O/Down GEMM until its residual/gate epilogue is available."""

    def __init__(
        self,
        linear: PackedW4Linear,
        quantized_input: torch.Tensor,
        input_scale: torch.Tensor,
        logical_shape: torch.Size,
        secondary_quantized_input: torch.Tensor | None = None,
    ) -> None:
        self.linear = linear
        self.quantized_input = quantized_input
        self.input_scale = input_scale
        self.logical_shape = logical_shape
        self.secondary_quantized_input = secondary_quantized_input

    def resolve_residual(
        self, residual: torch.Tensor, gate: torch.Tensor | None
    ) -> torch.Tensor:
        if self.linear._weight_prefetch_ticket is not None:
            self.linear._weight_prefetch_ticket.wait_down()
        matrix_residual = residual.reshape(
            -1, self.linear.out_features
        ).contiguous()
        output = torch.empty_like(matrix_residual)
        native = _native()
        arguments = (
            self.quantized_input,
            self.input_scale,
            self.linear.packed_weight,
            self.linear.weight_scale,
        )
        if self.linear.activation_bits == 2:
            if gate is None:
                native.cutlass_w4a2_scaled_residual_out(
                    *arguments, matrix_residual, output, self.linear.logical_k
                )
            else:
                native.cutlass_w4a2_scaled_gated_residual_out(
                    *arguments,
                    gate.reshape(-1).contiguous(),
                    matrix_residual,
                    output,
                    self.linear.logical_k,
                )
        elif self.linear.activation_bits == 4:
            if gate is None:
                native.cutlass_w4a4_scaled_residual_out(
                    *arguments, matrix_residual, output, self.linear.logical_k
                )
            elif (
                self.linear.activation_bits == 4
                and self.linear.a4_flow_splitk_fused
            ):
                next_norm = getattr(
                    self.linear, "_dyq_next_bf16_adarms", None
                )
                condition_key = getattr(
                    self.linear, "_dyq_current_condition_key", None
                )
                next_cached = (
                    next_norm._dyq_bf16_adarms_cache.get(condition_key)
                    if next_norm is not None and condition_key is not None
                    else None
                )
                if next_cached is not None:
                    next_scale, next_shift, _ = next_cached
                    next_normalized = torch.empty_like(matrix_residual)
                    native.cutlass_w4a4_splitk_gated_residual_next_adarms_variant_out(
                        *arguments,
                        gate.reshape(-1).contiguous(),
                        matrix_residual,
                        self.linear.a4_flow_splitk_workspace,
                        next_scale,
                        next_shift,
                        output,
                        next_normalized,
                        next_norm.eps,
                        self.linear.logical_k,
                        self.linear.a4_flow_splitk_fused,
                        self.linear.a4_flow_splitk_variant,
                        int(getattr(self.linear, "_dyq_next_adarms_threads", 1024)),
                    )
                    next_norm._dyq_prefetched_adarms[int(output.data_ptr())] = (
                        condition_key,
                        next_normalized.reshape(self.logical_shape),
                    )
                else:
                    native.cutlass_w4a4_splitk_fused_gated_residual_variant_out(
                        *arguments,
                        gate.reshape(-1).contiguous(),
                        matrix_residual,
                        self.linear.a4_flow_splitk_workspace,
                        output,
                        self.linear.logical_k,
                        self.linear.a4_flow_splitk_fused,
                        self.linear.a4_flow_splitk_variant,
                    )
            else:
                native.cutlass_w4a4_scaled_gated_residual_out(
                    *arguments,
                    gate.reshape(-1).contiguous(),
                    matrix_residual,
                    output,
                    self.linear.logical_k,
                )
        elif self.linear.activation_bits == 8:
            if gate is None:
                if self.secondary_quantized_input is not None:
                    if (
                        self.linear.stage != "prefix"
                        or int(self.quantized_input.shape[0]) != 544
                        or self.linear.logical_k != 16384
                        or self.linear.out_features != 2048
                    ):
                        raise RuntimeError(
                            "dual-plane deferred residual reached an unsupported "
                            "W4A8 Down shape"
                        )
                    if self.linear.a8_dual_plane_splitk:
                        if self.linear.a8_dual_plane_splitk_workspace is None:
                            raise RuntimeError(
                                "Prefix Down Split-K workspace is not initialized"
                            )
                        native.cutlass_w4a8_dual_int4_splitk_residual_out(
                            self.quantized_input,
                            self.secondary_quantized_input,
                            self.input_scale,
                            self.linear.packed_weight,
                            self.linear.weight_scale,
                            matrix_residual,
                            self.linear.a8_dual_plane_splitk_workspace,
                            output,
                            self.linear.logical_k,
                            self.linear.a8_dual_plane_splitk,
                        )
                    else:
                        native.cutlass_w4a8_dual_int4_scaled_residual_out(
                            self.quantized_input,
                            self.secondary_quantized_input,
                            self.input_scale,
                            self.linear.packed_weight,
                            self.linear.weight_scale,
                            matrix_residual,
                            output,
                            self.linear.logical_k,
                            self.linear.a8_dual_plane_stages,
                        )
                    return output.reshape(self.logical_shape)
                rows = int(self.quantized_input.shape[0])
                variant = (
                    0
                    if rows <= 32
                    else (
                        self.linear.a8_residual_variant
                        if self.linear.a8_residual_variant >= 0
                        else (
                            12
                            if rows == 544 and self.linear.a8_m544_fixed_tail
                            # Keep deferred residual dispatch consistent with
                            # the C++ automatic path.  The clean 50x500
                            # full-P8F4 promotion measured K128 variant 5
                            # 0.238 ms faster than the stale variant-10
                            # override while preserving every action bit.
                            else (5 if rows == 544 else 2)
                        )
                    )
                )
                native.cutlass_w4a8_signed_scaled_residual_variant_out(
                    *arguments,
                    matrix_residual,
                    output,
                    self.linear.logical_k,
                    variant,
                )
            else:
                native.cutlass_w4a8_signed_scaled_gated_residual_out(
                    *arguments,
                    gate.reshape(-1).contiguous(),
                    matrix_residual,
                    output,
                    self.linear.logical_k,
                )
        elif self.linear.activation_bits == 16:
            rows = int(self.quantized_input.shape[0])
            if self.linear.a16_padded_small_m and rows < 16:
                padded_input = self.linear._a16_pad_to_m16(self.quantized_input)
                padded_projected = torch.empty(
                    16, self.linear.out_features,
                    device=matrix_residual.device, dtype=torch.bfloat16,
                )
                native.marlin_canonical_w4bf16_out(
                    padded_input,
                    self.linear.packed_weight,
                    self.linear.weight_scale_fp16,
                    self.linear.a16_workspace,
                    padded_projected,
                )
                projected = padded_projected[:rows]
            else:
                projected = torch.empty_like(matrix_residual)
                native.marlin_canonical_w4bf16_out(
                    self.quantized_input,
                    self.linear.packed_weight,
                    self.linear.weight_scale_fp16,
                    self.linear.a16_workspace,
                    projected,
                )
            if gate is None:
                native.bf16_residual_out(projected, matrix_residual, output)
            else:
                native.bf16_gated_residual_out(
                    projected, matrix_residual,
                    gate.reshape(-1).contiguous(), output,
                )
        else:
            raise RuntimeError("unsupported deferred residual precision")
        return output.reshape(self.logical_shape)


class DeferredCooperativeW4A4MLP:
    """Resolve the fixed M10 Flow MLP with one exact cooperative launch."""

    def __init__(
        self,
        module: "PackedW4MLP",
        input: PackedActivation,
    ) -> None:
        rows = int(input.values.shape[0])
        intermediate = module.down_proj.in_features
        self.module = module
        self.packed_input = input.values
        self.input_scale = input.scale
        self.logical_shape = torch.Size(
            (*input.logical_shape[:-1], module.down_proj.out_features)
        )
        self.product = torch.empty(
            rows,
            intermediate,
            device=input.values.device,
            dtype=torch.bfloat16,
        )
        self.packed_product = torch.empty(
            rows,
            intermediate // 2,
            device=input.values.device,
            dtype=torch.uint8,
        )
        self.product_scale = torch.empty(
            rows, device=input.values.device, dtype=torch.float32
        )

    def resolve_residual(
        self, residual: torch.Tensor, gate: torch.Tensor | None
    ) -> torch.Tensor:
        if gate is None:
            raise ValueError("cooperative Flow MLP requires the AdaRMS gate")
        module = self.module
        matrix_residual = residual.reshape(
            -1, module.down_proj.out_features
        ).contiguous()
        output = torch.empty_like(matrix_residual)
        _native().cutlass_w4a4_flow_mlp_cooperative_out(
            self.packed_input,
            self.input_scale,
            module.gate_up.linear.packed_weight,
            module.gate_up.linear.weight_scale,
            module.down_proj.packed_weight,
            module.down_proj.weight_scale,
            gate.reshape(-1).contiguous(),
            matrix_residual,
            self.product,
            self.packed_product,
            self.product_scale,
            output,
        )
        return output.reshape(self.logical_shape)


class PackedProjectionGroup(torch.nn.Module):
    """Execute one packed projection and serve deterministic logical members."""

    def __init__(
        self,
        packed_weight: torch.Tensor,
        weight_scale: torch.Tensor,
        *,
        logical_k: int,
        output_splits: tuple[int, ...],
        activation_bits: int | ActBits,
        stage: str,
        channel_layout: str = "concatenated",
    ) -> None:
        super().__init__()
        if len(output_splits) < 2 or any(width <= 0 for width in output_splits):
            raise ValueError("fused projection group requires at least two positive splits")
        if sum(output_splits) != packed_weight.shape[0]:
            raise ValueError("projection splits do not cover packed output rows")
        if channel_layout not in {"concatenated", "gate_up_interleaved_v1"}:
            raise ValueError(f"unsupported projection channel layout: {channel_layout}")
        if channel_layout == "gate_up_interleaved_v1" and (
            len(output_splits) != 2 or output_splits[0] != output_splits[1]
        ):
            raise ValueError("interleaved GateUp requires two equal output splits")
        self.linear = PackedW4Linear(
            packed_weight,
            weight_scale,
            logical_k=logical_k,
            activation_bits=activation_bits,
            stage=stage,
        )
        self.output_splits = output_splits
        self.channel_layout = channel_layout
        offsets = [0]
        for width in output_splits:
            offsets.append(offsets[-1] + width)
        self.output_offsets = tuple(offsets)
        self._next_member = 0
        self._input_address: int | None = None
        self._cached_output: torch.Tensor | None = None
        self.execution_count = 0
        # Flow weight-prefetch hooks are installed only after the packed graph
        # has been assembled.  QKV launches a branch; GateUp joins its first
        # event.  The ordinary disabled path remains one predictable branch.
        self._weight_prefetch_launch: _FlowWeightPrefetchTicket | None = None
        self._weight_prefetch_gate_wait: _FlowWeightPrefetchTicket | None = None
        # Diagnostic only: persistent dequantized K/V members isolate whether
        # cuBLAS reduction order is the remaining exact-QDQ gap.  Production
        # code must not enable this because it is a second weight view.
        self._dense_qkv_oracle: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        self._dense_gateup_oracle: tuple[torch.Tensor, torch.Tensor] | None = None

    def enable_dense_kv_oracle(self) -> None:
        if self.channel_layout != "concatenated" or len(self.output_splits) != 3:
            return
        weights = []
        for member in (0, 1, 2):
            begin = self.output_offsets[member]
            end = self.output_offsets[member + 1]
            integer = unpack_int4(
                self.linear.packed_weight[begin:end], self.linear.logical_k
            )
            weights.append(
                (
                    integer.float()
                    * self.linear.weight_scale[begin:end, None]
                ).bfloat16()
            )
        self._dense_qkv_oracle = (weights[0], weights[1], weights[2])

    def enable_dense_gateup_oracle(self) -> None:
        if self.channel_layout != "gate_up_interleaved_v1":
            return
        integer = unpack_int4(
            self.linear.packed_weight, self.linear.logical_k
        )
        dense = (
            integer.float() * self.linear.weight_scale[:, None]
        ).bfloat16()
        self._dense_gateup_oracle = (
            dense[0::2].contiguous(), dense[1::2].contiguous()
        )

    def project(
        self, member: int, input: PackedActivation | torch.Tensor
    ) -> torch.Tensor:
        if member != self._next_member:
            raise RuntimeError(
                f"fused projection call order changed: expected member {self._next_member}, "
                f"received {member}"
            )
        # Independent QDQ executes Q/K/V as three Linear calls.  A fused-N
        # Tensor Core launch can choose a different reduction schedule for the
        # narrow K/V projections and make tiny differences model-visible after
        # 18 layers.  The concatenated archive rows are already contiguous, so
        # issue three zero-copy slices in A16 without creating another W4 copy.
        independent_qkv = (
            isinstance(input, torch.Tensor)
            and self.linear.activation_bits == 16
            and self.linear.a16_independent_qdq
            and self.channel_layout == "concatenated"
        )
        if independent_qkv:
            address = input.data_ptr()
            if member == 0:
                self._input_address = address
            elif self._input_address != address:
                raise RuntimeError(
                    "independent-QDQ projection members received different inputs"
                )
            begin = self.output_offsets[member]
            end = self.output_offsets[member + 1]
            matrix = input.reshape(-1, self.linear.logical_k).contiguous()
            if self._dense_qkv_oracle is not None:
                output = torch.nn.functional.linear(
                    matrix, self._dense_qkv_oracle[member]
                )
            else:
                output = self.linear._a16_independent_qdq_forward(
                    matrix,
                    packed_weight=self.linear.packed_weight[begin:end],
                    weight_scale=self.linear.weight_scale[begin:end],
                    weight_scale_qdq=self.linear.weight_scale_qdq_fp32[
                        :, begin:end
                    ],
                    out_features=end - begin,
                )
            self.execution_count += 1
            self._next_member += 1
            if self._next_member == len(self.output_splits):
                self._next_member = 0
                self._input_address = None
            return output.reshape(*input.shape[:-1], end - begin)
        if member == 0:
            if self._weight_prefetch_gate_wait is not None:
                self._weight_prefetch_gate_wait.wait_gate_up()
            self._cached_output = self.linear(input)
            if self._weight_prefetch_launch is not None:
                self._weight_prefetch_launch.launch_after_qkv()
            self._input_address = (
                id(input) if isinstance(input, PackedActivation) else input.data_ptr()
            )
            self.execution_count += 1
        elif self._cached_output is None or self._input_address != (
            id(input) if isinstance(input, PackedActivation) else input.data_ptr()
        ):
            raise RuntimeError("fused projection members did not receive the same input tensor")
        if self.channel_layout == "gate_up_interleaved_v1":
            result = self._cached_output[..., member::2].contiguous()
        else:
            begin = self.output_offsets[member]
            end = self.output_offsets[member + 1]
            result = self._cached_output[..., begin:end]
        self._next_member += 1
        if self._next_member == len(self.output_splits):
            self._next_member = 0
            self._input_address = None
            self._cached_output = None
        return result


class PackedProjectionMember(torch.nn.Module):
    """OpenPI-compatible q/k/v or gate/up view into a fused projection."""

    def __init__(self, group: PackedProjectionGroup, member: int) -> None:
        super().__init__()
        if member < 0 or member >= len(group.output_splits):
            raise ValueError("projection member index is out of range")
        self.group = group
        self.member = member
        self.in_features = group.linear.in_features
        self.out_features = group.output_splits[member]
        self.bias = None

    @property
    def weight(self) -> torch.Tensor:
        return self.group.linear.weight

    def forward(self, input: PackedActivation | torch.Tensor) -> torch.Tensor:
        return self.group.project(self.member, input)


class PackedW4MLP(torch.nn.Module):
    """Fused GateUp -> GELU*Up quantization -> Down projection."""

    def __init__(
        self,
        gate_up: PackedProjectionGroup,
        down_proj: PackedW4Linear,
    ) -> None:
        super().__init__()
        if len(gate_up.output_splits) != 2:
            raise ValueError("packed MLP GateUp must have exactly two outputs")
        if gate_up.output_splits[0] != gate_up.output_splits[1]:
            raise ValueError("packed MLP gate and up widths must match")
        if down_proj.in_features != gate_up.output_splits[0]:
            raise ValueError("packed MLP GateUp and Down dimensions do not match")
        if down_proj.stage != gate_up.linear.stage:
            raise ValueError("packed MLP cannot cross runtime stages")
        self.gate_up = gate_up
        self.gate_proj = PackedProjectionMember(gate_up, 0)
        self.up_proj = PackedProjectionMember(gate_up, 1)
        self.down_proj = down_proj
        # Frozen pi0.5 shape policy: the 968-row prefix prefers 512 threads,
        # while the ten-row flow path gains occupancy from a 1024-thread row
        # reduction.  Both preserve the exact per-token QDQ definition.
        self.gate_up_quant_threads = 1024 if down_proj.stage == "flow" else 512
        # Diagnostic exact-ILP specialization.  Production keeps zero until a
        # full captured-model comparison accepts a fixed unroll.
        self.a8_gate_up_ilp_unroll = 0
        # Exact Prefix candidate: materialize only GELU(Gate)*Up in the GateUp
        # epilogue, then run the ordinary per-token A8 quantizer.  This removes
        # the full 2x-wide BF16 Gate/Up tensor without changing QDQ semantics.
        self.a8_compact_gate_up_product = False
        self.a8_compact_gate_up_product_variant = 15
        # Opt-in fixed-shape Prefix path: consume the lossless U4/S4 A8 norm
        # carrier directly in a shared-weight dual-INT4 GateUp mainloop and
        # emit only compact GELU*Up plus tile maxima.  The approximate GELU
        # switch is a separate performance Oracle and remains false unless a
        # full-model action gate explicitly enables it before graph capture.
        self.a8_compact_dual_gate_up = False
        self.a8_compact_dual_gate_up_approx = False
        self.a8_compact_dual_gate_up_stages = 3
        # Exact fixed-shape Prefix candidate. GateUp writes lossless U4/S4
        # planes directly and Down consumes them with two native INT4 MMA
        # streams sharing the single resident W4 bitstream.
        self.a8_down_dual_plane = False
        # Exact fixed M544/H16384 register-only producer for the same U4/S4
        # carrier.  Kept capture-time selectable until the complete Prefix
        # graph promotion gate is passed.
        self.a8_down_dual_plane_register_quant = False
        # Explicit SM80 performance Oracle.  This may use tanh.approx while
        # retaining the same BF16 product/scale/INT8 QDQ boundary.  It remains
        # disabled unless diverse-request action validation promotes it.
        self.a8_down_dual_plane_approximate_gelu = False
        # Exact fixed M10/H4096 Flow producer. It retains GELU*Up values in
        # registers until the row scale is known instead of round-tripping a
        # 4096-element BF16 row through shared memory.
        self.a4_flow_gate_up_register_quant = False
        # QuantVLA-only Flow candidate: fuse the exact interleaved GateUp
        # product, Down smooth division, and first 32x32 DuQuant rotation.
        self.quantvla_fused_flow_product_r1 = False
        # Prefix counterpart for the fixed M544/K16384 Down boundary.  It
        # preserves the product, smoothing, and R1 BF16 rounding points while
        # avoiding a full intermediate activation round trip.
        self.quantvla_fused_prefix_product_r1 = False
        self.quantvla_fused_flow_r1_permute = False
        self.quantvla_fused_flow_gate_up_r1_epilogue = False
        self.quantvla_flow_gate_up_r1_variant = 0
        # Reuse the existing exact deferred Down epilogue after QuantVLA has
        # produced its transformed A4 carrier.  This is a runtime fusion only:
        # the DuQuant transform, quantization scale, and W4 codes are unchanged.
        self.quantvla_deferred_flow_down = False
        # Opt-in exact cooperative fusion for the fixed Flow MLP QuantVLA
        # boundary.  It preserves the visible BF16 R1/R2 tensors and only
        # removes the launch boundary between R1 and R2/A4 packing.
        self.quantvla_cooperative_flow_mlp_boundary = False
        # Exact fixed M10 diagnostic: issue Down W4 L2 hints inside the
        # register GateUp producer, eliminating a separate prefetch launch.
        # Production stays disabled until complete-graph and LIBERO gates pass.
        self.a4_flow_gate_up_prefetch_down = False
        # Prefix-only cache pipeline: after GateUp completes, fetch the
        # existing Down W4 tensor while exact product quantization runs.
        self._prefix_down_weight_prefetch: (
            _PrefixDownWeightPrefetchTicket | None
        ) = None
        # Opt-in exact fixed-shape candidate. Production remains disabled
        # until full-graph and real-LIBERO promotion gates pass.
        self.flow_cooperative_mlp = False
        # Diagnostic only.  This dense BF16 view proves whether the remaining
        # end-to-end QDQ mismatch is caused by the flow Down reduction tree.
        # Production must never enable it because it duplicates weights.
        self._dense_down_oracle: torch.Tensor | None = None

    def enable_dense_down_oracle(self) -> None:
        if self.down_proj.stage != "flow":
            return
        integer = unpack_int4(
            self.down_proj.packed_weight, self.down_proj.logical_k
        )
        self._dense_down_oracle = (
            integer.float() * self.down_proj.weight_scale[:, None]
        ).bfloat16()

    def forward(
        self, input: PackedActivation | torch.Tensor
    ) -> DeferredPackedResidual | torch.Tensor:
        # PackedW4MLP calls the fused GateUp Linear directly (rather than its
        # logical projection members), so join the JIT-prefetch branch here.
        if self.gate_up._weight_prefetch_gate_wait is not None:
            self.gate_up._weight_prefetch_gate_wait.wait_gate_up()
        if (
            isinstance(input, (torch.Tensor, PackedActivation))
            and (
                self.gate_up.linear.quantvla_fake_qdq_compatible
                or self.gate_up.linear.quantvla_power_of_two_scales
            )
        ):
            if (
                self.quantvla_fused_flow_gate_up_r1_epilogue
                and isinstance(input, PackedActivation)
                and input.activation_bits == 4
            ):
                if not isinstance(input, PackedActivation):
                    raise TypeError(
                        "fused QuantVLA Flow GateUp/R1 requires a packed activation"
                    )
                product = torch.empty(
                    10, 4096, device=input.values.device, dtype=torch.bfloat16
                )
                # QuantVLA's signed A4 carrier is typed int8 even though each
                # byte contains two packed nibbles.  The W4A4 iterator consumes
                # the raw byte pattern, so this is a zero-copy dtype view.
                fused_input = (
                    input.values.view(torch.uint8)
                    if input.values.dtype == torch.int8
                    else input.values
                )
                fused_operands = {
                    "input": fused_input,
                    "input_scale": input.scale,
                    "weight": self.gate_up.linear.packed_weight,
                    "weight_scale": self.gate_up.linear.weight_scale,
                    "smooth": self.down_proj.quantvla_smooth,
                    "rotation": self.down_proj.quantvla_rotation_1,
                    "inverse_permutation": self.down_proj.quantvla_inverse_permutation,
                    "output": product,
                }
                expected_dtypes = {
                    "input": torch.uint8,
                    "input_scale": torch.float32,
                    "weight": torch.uint8,
                    "weight_scale": torch.float32,
                    "smooth": torch.bfloat16,
                    "rotation": torch.bfloat16,
                    "inverse_permutation": torch.int32,
                    "output": torch.bfloat16,
                }
                mismatched = {
                    name: (tensor.dtype, expected_dtypes[name])
                    for name, tensor in fused_operands.items()
                    if tensor.dtype != expected_dtypes[name]
                }
                if mismatched:
                    raise RuntimeError(
                        f"fused QuantVLA Flow GateUp/R1 dtype mismatch: {mismatched}"
                    )
                _native().cutlass_w4a4_quantvla_flow_gate_up_smooth_r1_out(
                    fused_input,
                    input.scale,
                    self.gate_up.linear.packed_weight,
                    self.gate_up.linear.weight_scale,
                    self.down_proj.quantvla_smooth,
                    self.down_proj.quantvla_rotation_1,
                    self.down_proj.quantvla_inverse_permutation,
                    product,
                    self.quantvla_flow_gate_up_r1_variant != 16,
                    self.quantvla_flow_gate_up_r1_variant,
                )
                carrier = (
                    self.down_proj.quantize_quantvla_rotated1(product)
                    if self.quantvla_flow_gate_up_r1_variant == 16
                    else self.down_proj.quantize_quantvla_permuted(product)
                )
                return DeferredPackedResidual(
                    self.down_proj,
                    carrier.values,
                    carrier.scale,
                    torch.Size(
                        (*input.logical_shape[:-1], self.down_proj.out_features)
                    ),
                )
            compact_quantvla_prefix = bool(
                self.a8_compact_gate_up_product
                and isinstance(input, PackedActivation)
                and input.activation_bits == 8
                and input.secondary_values is None
                and self.down_proj.stage == "prefix"
                and self.down_proj.activation_bits == 8
                and self.down_proj.defer_residual
                and self.down_proj.quantvla_power_of_two_scales
                and self.down_proj.quantvla_transform_kind == "smooth_full"
                and self.down_proj.quantvla_block_size == 32
                and input.values.shape == (544, 2048)
                and self.gate_up.linear.logical_k == 2048
                and self.gate_up.linear.out_features == 32768
                and self.down_proj.logical_k == 16384
                and self.down_proj.out_features == 2048
                and self.gate_up.channel_layout == "gate_up_interleaved_v1"
            )
            if compact_quantvla_prefix:
                # Preserve the exact visible sequence
                #   BF16 Gate/Up -> BF16 GELU*Up -> BF16 / smooth.
                # The first boundary is produced in the W4A8 GEMM epilogue;
                # the second remains a separate exact elementwise kernel.
                # This removes the 544x32768 BF16 Gate/Up round trip without
                # changing QuantVLA's transform or the resident W4 bitstream.
                product = torch.empty(
                    544, 16384,
                    device=input.values.device,
                    dtype=torch.bfloat16,
                )
                _native().cutlass_w4a8_signed_gate_up_product_only_variant_out(
                    input.values,
                    input.scale,
                    self.gate_up.linear.packed_weight,
                    self.gate_up.linear.weight_scale,
                    product,
                    self.gate_up.linear.logical_k,
                    self.a8_compact_gate_up_product_variant,
                )
                smoothed = torch.empty_like(product)
                _native().smooth_divide_bf16_out(
                    product, self.down_proj.quantvla_smooth, smoothed
                )
                carrier = self.down_proj.quantize_quantvla_smoothed(
                    smoothed, dual_plane_a8=True
                )
                return DeferredPackedResidual(
                    self.down_proj,
                    carrier.values,
                    carrier.scale,
                    torch.Size(
                        (*input.logical_shape[:-1], self.down_proj.out_features)
                    ),
                    carrier.secondary_values,
                )
            gate_up = self.gate_up.linear(input)
            matrix = gate_up.reshape(-1, gate_up.shape[-1]).contiguous()
            if (
                self.a8_down_dual_plane
                and self.down_proj.activation_bits == 8
                and self.down_proj.stage == "prefix"
                and self.down_proj.defer_residual
                and self.down_proj.quantvla_power_of_two_scales
                and self.down_proj.quantvla_transform_kind == "identity"
                and matrix.shape == (544, 32768)
                and self.gate_up.channel_layout == "gate_up_interleaved_v1"
            ):
                low = torch.empty(
                    544, 8192, device=matrix.device, dtype=torch.uint8
                )
                high = torch.empty_like(low)
                scale = torch.empty(
                    544, device=matrix.device, dtype=torch.float32
                )
                if self.a8_down_dual_plane_register_quant:
                    _native().gate_up_quantize_pow2_dual_int4_register_out(
                        matrix, low, high, scale, self.gate_up_quant_threads
                    )
                else:
                    _native().gate_up_quantize_pow2_dual_int4_out(
                        matrix, low, high, scale, self.gate_up_quant_threads
                    )
                return DeferredPackedResidual(
                    self.down_proj,
                    low,
                    scale,
                    torch.Size((*input.shape[:-1], self.down_proj.out_features)),
                    high,
                )
            product = torch.empty(
                matrix.shape[0],
                self.down_proj.in_features,
                device=matrix.device,
                dtype=torch.bfloat16,
            )
            if (
                self.quantvla_fused_flow_product_r1
                and self.down_proj.stage == "flow"
                and self.down_proj.quantvla_power_of_two_scales
                and self.down_proj.quantvla_block_size == 32
                and self.down_proj.quantvla_transform_kind
                in {
                    "smooth_rotation1",
                    "smooth_rotation1_permutation",
                    "smooth_full",
                }
                and self.gate_up.channel_layout == "gate_up_interleaved_v1"
            ):
                if (
                    self.quantvla_cooperative_flow_mlp_boundary
                    and self.quantvla_fused_flow_r1_permute
                    and self.quantvla_deferred_flow_down
                    and self.down_proj.activation_bits == 4
                    and self.down_proj.quantvla_transform_kind == "smooth_full"
                    and matrix.shape == (10, 8192)
                    and self.down_proj.logical_k == 4096
                ):
                    packed = torch.empty(
                        10, 2048, device=matrix.device, dtype=torch.uint8
                    )
                    scale = torch.empty(
                        10, device=matrix.device, dtype=torch.float32
                    )
                    _native().gate_up_product_smooth_r1_permute_r2_quantize_pow2_int4_out(
                        matrix,
                        self.down_proj.quantvla_smooth,
                        self.down_proj.quantvla_rotation_1,
                        self.down_proj.quantvla_inverse_permutation,
                        self.down_proj.quantvla_rotation_2,
                        product,
                        packed,
                        scale,
                    )
                    return DeferredPackedResidual(
                        self.down_proj,
                        packed,
                        scale,
                        torch.Size(
                            (*input.shape[:-1], self.down_proj.out_features)
                        ),
                    )
                if (
                    self.quantvla_fused_flow_r1_permute
                    and self.down_proj.quantvla_transform_kind
                    in {"smooth_rotation1_permutation", "smooth_full"}
                ):
                    _native().gate_up_product_smooth_rotate32_permute_bf16_out(
                        matrix,
                        self.down_proj.quantvla_smooth,
                        self.down_proj.quantvla_rotation_1,
                        self.down_proj.quantvla_inverse_permutation,
                        product,
                    )
                    if (
                        self.quantvla_deferred_flow_down
                        and self.down_proj.defer_residual
                        and self.down_proj.activation_bits == 4
                    ):
                        carrier = self.down_proj.quantize_quantvla_permuted(product)
                        return DeferredPackedResidual(
                            self.down_proj,
                            carrier.values,
                            carrier.scale,
                            torch.Size(
                                (*input.shape[:-1], self.down_proj.out_features)
                            ),
                        )
                    output = self.down_proj.forward_quantvla_permuted(product)
                else:
                    _native().gate_up_product_smooth_rotate32_bf16_out(
                        matrix,
                        self.down_proj.quantvla_smooth,
                        self.down_proj.quantvla_rotation_1,
                        product,
                    )
                    if (
                        self.quantvla_deferred_flow_down
                        and self.down_proj.defer_residual
                        and self.down_proj.activation_bits == 4
                    ):
                        carrier = self.down_proj.quantize_quantvla_rotated1(product)
                        return DeferredPackedResidual(
                            self.down_proj,
                            carrier.values,
                            carrier.scale,
                            torch.Size(
                                (*input.shape[:-1], self.down_proj.out_features)
                            ),
                        )
                    output = self.down_proj.forward_quantvla_rotated1(product)
            elif (
                self.down_proj.quantvla_power_of_two_scales
                and self.down_proj.quantvla_transform_kind != "identity"
                and self.down_proj.stage == "prefix"
            ):
                fused_prefix_product_r1 = bool(
                    self.quantvla_fused_prefix_product_r1
                    and self.a8_down_dual_plane
                    and self.down_proj.activation_bits == 8
                    and self.down_proj.defer_residual
                    and self.down_proj.quantvla_transform_kind == "smooth_full"
                    and self.down_proj.quantvla_block_size == 32
                    and matrix.shape == (544, 32768)
                    and self.down_proj.logical_k == 16384
                    and self.gate_up.channel_layout == "gate_up_interleaved_v1"
                )
                if fused_prefix_product_r1:
                    _native().gate_up_product_smooth_rotate32_bf16_out(
                        matrix,
                        self.down_proj.quantvla_smooth,
                        self.down_proj.quantvla_rotation_1,
                        product,
                    )
                    carrier = self.down_proj.quantize_quantvla_rotated1(
                        product, dual_plane_a8=True
                    )
                    return DeferredPackedResidual(
                        self.down_proj,
                        carrier.values,
                        carrier.scale,
                        torch.Size(
                            (*input.shape[:-1], self.down_proj.out_features)
                        ),
                        carrier.secondary_values,
                    )
                _native().gate_up_product_smooth_bf16_out(
                    matrix,
                    self.down_proj.quantvla_smooth,
                    product,
                    self.gate_up.channel_layout == "gate_up_interleaved_v1",
                )
                if (
                    self.a8_down_dual_plane
                    and self.down_proj.activation_bits == 8
                    and self.down_proj.defer_residual
                ):
                    carrier = self.down_proj.quantize_quantvla_smoothed(
                        product, dual_plane_a8=True
                    )
                    return DeferredPackedResidual(
                        self.down_proj,
                        carrier.values,
                        carrier.scale,
                        torch.Size(
                            (*input.shape[:-1], self.down_proj.out_features)
                        ),
                        carrier.secondary_values,
                    )
                output = self.down_proj.forward_quantvla_smoothed(product)
            else:
                _native().gate_up_product_bf16_out(
                    matrix,
                    product,
                    self.gate_up.channel_layout == "gate_up_interleaved_v1",
                )
                output = self.down_proj(product)
            return output.reshape(*input.shape[:-1], self.down_proj.out_features)
        if (
            self.flow_cooperative_mlp
            and self.down_proj.activation_bits == 4
            and self.down_proj.stage == "flow"
            and self.down_proj.defer_residual
            and isinstance(input, PackedActivation)
            and input.activation_bits == 4
            and input.values.shape == (10, 512)
            and self.gate_up.channel_layout == "gate_up_interleaved_v1"
        ):
            return DeferredCooperativeW4A4MLP(self, input)
        native = _native()
        compact_dual_a8_prefix = (
            self.a8_compact_dual_gate_up
            and self.a8_down_dual_plane
            and self.down_proj.activation_bits == 8
            and self.down_proj.stage == "prefix"
            and self.down_proj.defer_residual
            and self.gate_up.channel_layout == "gate_up_interleaved_v1"
            and isinstance(input, PackedActivation)
            and input.activation_bits == 8
            and input.secondary_values is not None
            and input.values.shape == (544, 1024)
            and self.down_proj.in_features == 16384
        )
        if compact_dual_a8_prefix:
            product = torch.empty(
                544, 16384, device=input.values.device, dtype=torch.bfloat16
            )
            tile_max = torch.empty(
                544, 256, device=input.values.device, dtype=torch.float32
            )
            native.cutlass_w4a8_dual_int4_gate_up_product_out(
                input.values,
                input.secondary_values,
                input.scale,
                self.gate_up.linear.packed_weight,
                self.gate_up.linear.weight_scale,
                product,
                tile_max,
                self.gate_up.linear.logical_k,
                self.a8_compact_dual_gate_up_stages,
                self.a8_compact_dual_gate_up_approx,
            )
            low = torch.empty(
                544, 8192, device=input.values.device, dtype=torch.uint8
            )
            high = torch.empty_like(low)
            scale = torch.empty(544, device=input.values.device, dtype=torch.float32)
            native.gate_up_product_tile_max_quantize_dual_int4_out(
                product, tile_max, low, high, scale
            )
            return DeferredPackedResidual(
                self.down_proj,
                low,
                scale,
                torch.Size((*input.shape[:-1], self.down_proj.out_features)),
                high,
            )
        compact_a8_prefix = (
            self.a8_compact_gate_up_product
            and self.down_proj.activation_bits == 8
            and self.down_proj.stage == "prefix"
            and self.gate_up.channel_layout == "gate_up_interleaved_v1"
            and isinstance(input, PackedActivation)
            and input.activation_bits == 8
            and input.values.shape == (544, 2048)
        )
        fused_a16_prefix = (
            self.down_proj.activation_bits == 16
            and self.down_proj.stage == "prefix"
            and self.gate_up.channel_layout == "gate_up_interleaved_v1"
            and isinstance(input, torch.Tensor)
        )
        if compact_a8_prefix:
            gate_up = torch.empty(
                544,
                self.down_proj.in_features,
                device=input.values.device,
                dtype=torch.bfloat16,
            )
            native.cutlass_w4a8_signed_gate_up_product_only_variant_out(
                input.values,
                input.scale,
                self.gate_up.linear.packed_weight,
                self.gate_up.linear.weight_scale,
                gate_up,
                self.gate_up.linear.logical_k,
                7,
            )
        elif fused_a16_prefix:
            gate_up = self.gate_up.linear.forward_interleaved_gate_up_product(input)
        elif (
            self.down_proj.activation_bits == 16
            and isinstance(input, torch.Tensor)
            and self.gate_up._dense_gateup_oracle is not None
        ):
            gate = torch.nn.functional.linear(
                input, self.gate_up._dense_gateup_oracle[0]
            )
            up = torch.nn.functional.linear(
                input, self.gate_up._dense_gateup_oracle[1]
            )
            gate_up = torch.stack((gate, up), dim=-1).flatten(-2)
        else:
            gate_up = self.gate_up.linear(input)
        matrix = gate_up.reshape(-1, gate_up.shape[-1]).contiguous()
        if self._prefix_down_weight_prefetch is not None:
            self._prefix_down_weight_prefetch.launch_after_gate_up()
        rows = matrix.shape[0]
        intermediate = self.down_proj.in_features
        if self.down_proj.activation_bits == 2:
            # Preserve the independent fake-QDQ boundary: GateUp projection,
            # BF16 GELU/product, then symmetric per-token A2 quantization.
            product = torch.empty(
                rows, intermediate, device=matrix.device, dtype=torch.bfloat16
            )
            native.gate_up_product_bf16_out(
                matrix,
                product,
                self.gate_up.channel_layout == "gate_up_interleaved_v1",
            )
            packed_int2 = torch.empty(
                rows,
                intermediate // 4,
                device=matrix.device,
                dtype=torch.uint8,
            )
            scale = torch.empty(rows, device=matrix.device, dtype=torch.float32)
            native.quantize_pack_int2_out(product, packed_int2, scale)
            if self.down_proj.defer_residual:
                return DeferredPackedResidual(
                    self.down_proj,
                    packed_int2,
                    scale,
                    torch.Size((*input.shape[:-1], self.down_proj.out_features)),
                )
            output = torch.empty(
                rows,
                self.down_proj.out_features,
                device=matrix.device,
                dtype=torch.bfloat16,
            )
            native.cutlass_w4a2_scaled_out(
                packed_int2,
                scale,
                self.down_proj.packed_weight,
                self.down_proj.weight_scale,
                output,
                intermediate,
            )
        elif self.down_proj.activation_bits == 4:
            quantized = torch.empty(
                rows,
                intermediate // 2,
                device=matrix.device,
                dtype=torch.uint8,
            )
            scale = torch.empty(rows, device=matrix.device, dtype=torch.float32)
            use_flow_register_quant = bool(
                self.a4_flow_gate_up_register_quant
                and self.down_proj.stage == "flow"
                and rows == 10
                and intermediate == 4096
                and self.gate_up.channel_layout == "gate_up_interleaved_v1"
            )
            if use_flow_register_quant:
                if self.a4_flow_gate_up_prefetch_down:
                    native.gate_up_quantize_interleaved_a4_flow_register_prefetch_out(
                        matrix,
                        quantized,
                        scale,
                        self.down_proj.packed_weight,
                    )
                else:
                    native.gate_up_quantize_interleaved_a4_flow_ilp_out(
                        matrix, quantized, scale, 1024, 16
                    )
            else:
                native.gate_up_quantize_out(
                    matrix,
                    quantized,
                    scale,
                    4,
                    self.gate_up.channel_layout == "gate_up_interleaved_v1",
                    self.gate_up_quant_threads,
                )
            if self.down_proj.defer_residual:
                return DeferredPackedResidual(
                    self.down_proj,
                    quantized,
                    scale,
                    torch.Size((*input.shape[:-1], self.down_proj.out_features)),
                )
            output = torch.empty(
                rows,
                self.down_proj.out_features,
                device=matrix.device,
                dtype=torch.bfloat16,
            )
            native.cutlass_w4a4_scaled_out(
                quantized,
                scale,
                self.down_proj.packed_weight,
                self.down_proj.weight_scale,
                output,
                intermediate,
            )
        elif self.down_proj.activation_bits == 8:
            use_dual_down = bool(
                self.a8_down_dual_plane
                and self.down_proj.stage == "prefix"
                and self.down_proj.defer_residual
                and self.gate_up.channel_layout == "gate_up_interleaved_v1"
                and rows == 544
                and intermediate == 16384
            )
            scale = torch.empty(rows, device=matrix.device, dtype=torch.float32)
            secondary_quantized = None
            if use_dual_down:
                quantized = torch.empty(
                    rows,
                    intermediate // 2,
                    device=matrix.device,
                    dtype=torch.uint8,
                )
                secondary_quantized = torch.empty_like(quantized)
                if self.a8_down_dual_plane_register_quant:
                    native.gate_up_quantize_dual_int4_register_out(
                        matrix,
                        quantized,
                        secondary_quantized,
                        scale,
                        self.gate_up_quant_threads,
                        self.a8_down_dual_plane_approximate_gelu,
                    )
                else:
                    native.gate_up_quantize_dual_int4_out(
                        matrix,
                        quantized,
                        secondary_quantized,
                        scale,
                        True,
                        self.gate_up_quant_threads,
                    )
            else:
                quantized = torch.empty(
                    rows,
                    intermediate,
                    device=matrix.device,
                    dtype=torch.int8,
                )
            if use_dual_down:
                pass
            elif compact_a8_prefix:
                native.quantize_signed_warp_out(
                    matrix,
                    quantized,
                    scale,
                    8,
                    self.gate_up_quant_threads,
                )
            elif (
                self.a8_gate_up_ilp_unroll > 0
                and self.down_proj.stage == "prefix"
                and self.gate_up.channel_layout == "gate_up_interleaved_v1"
            ):
                native.gate_up_quantize_interleaved_a8_unroll_out(
                    matrix,
                    quantized,
                    scale,
                    self.gate_up_quant_threads,
                    self.a8_gate_up_ilp_unroll,
                )
            else:
                native.gate_up_quantize_out(
                    matrix,
                    quantized,
                    scale,
                    8,
                    self.gate_up.channel_layout == "gate_up_interleaved_v1",
                    self.gate_up_quant_threads,
                )
            if self.down_proj.defer_residual:
                return DeferredPackedResidual(
                    self.down_proj,
                    quantized,
                    scale,
                    torch.Size((*input.shape[:-1], self.down_proj.out_features)),
                    secondary_quantized,
                )
            output = torch.empty(
                rows,
                self.down_proj.out_features,
                device=matrix.device,
                dtype=torch.bfloat16,
            )
            native.cutlass_w4a8_signed_scaled_out(
                quantized,
                scale,
                self.down_proj.packed_weight,
                self.down_proj.weight_scale,
                output,
                intermediate,
            )
        else:
            if fused_a16_prefix:
                product = matrix
            else:
                product = torch.empty(
                    rows, intermediate, device=matrix.device, dtype=torch.bfloat16
                )
                native.gate_up_product_bf16_out(
                    matrix,
                    product,
                    self.gate_up.channel_layout == "gate_up_interleaved_v1",
                )
            if self._dense_down_oracle is not None:
                output = torch.nn.functional.linear(product, self._dense_down_oracle)
            else:
                output = self.down_proj(product)
        if isinstance(output, DeferredPackedResidual):
            output.logical_shape = torch.Size(
                (*input.shape[:-1], self.down_proj.out_features)
            )
            return output
        return output.reshape(*input.shape[:-1], self.down_proj.out_features)


@dataclass(frozen=True, slots=True)
class AdapterInstallReport:
    replaced_modules: int
    prefix_modules: int
    flow_modules: int
    w4_storage_address: int
    w4_storage_bytes: int
    fp32_scale_bytes: int
    a16_workspace_bytes: int
    fused_norm_modules: int
    fused_final_flow_norm_modules: int
    fused_residual_modules: int
    quantvla_transform_groups: int
    quantvla_nonidentity_groups: int


def _replace_module(root: torch.nn.Module, name: str, replacement: torch.nn.Module) -> None:
    parent_name, separator, child_name = name.rpartition(".")
    if not separator:
        parent = root
        child_name = name
    else:
        parent = root.get_submodule(parent_name)
    setattr(parent, child_name, replacement)


def _packed_groups(
    manifest: RuntimeManifest,
    archive: LoadedPackedArchive,
) -> tuple[tuple[dict[str, object], PackedModuleView], ...]:
    groups = manifest.metadata.get("packed_linear_groups")
    if not isinstance(groups, list):
        raise ValueError("runtime manifest does not contain packed_linear_groups")
    result: list[tuple[dict[str, object], PackedModuleView]] = []
    for group in groups:
        if not isinstance(group, dict):
            raise TypeError("packed linear group record must be a mapping")
        view = archive.modules[str(group["name"])]
        members = tuple(str(value) for value in group["members"])
        splits = tuple(int(value) for value in group["output_splits"])
        if len(members) != len(splits) or sum(splits) != view.logical_n:
            raise ValueError(f"invalid packed group splits: {group['name']}")
        result.append((group, view))
    return tuple(result)


def _layer_index(module_name: str, *, stage: str) -> int:
    """Return the frozen transformer-layer index encoded in a module name."""

    parts = module_name.split(".")
    try:
        index = int(parts[parts.index("layers") + 1])
    except (ValueError, IndexError) as exc:
        raise ValueError(
            f"cannot parse {stage} layer index from {module_name}"
        ) from exc
    if index < 0 or index >= 18:
        raise ValueError(f"{stage} layer index must be in [0, 17], got {index}")
    return index


def parse_prefix_a2_layers(value: str) -> tuple[int, ...] | None:
    """Parse a frozen Prefix A2 scope; ``None`` means all 18 layers."""

    normalized = value.strip().lower()
    if normalized == "all":
        return None
    if normalized in ("", "none"):
        return ()
    result = tuple(
        sorted({int(item.strip()) for item in value.split(",") if item.strip()})
    )
    if any(index < 0 or index >= 18 for index in result):
        raise ValueError("Prefix A2 layer indices must be in [0, 17]")
    return result


def parse_prefix_a4_layers(value: str) -> tuple[int, ...] | None:
    """Parse a frozen Prefix A4 scope; ``None`` means all 18 layers."""

    normalized = value.strip().lower()
    if normalized == "all":
        return None
    if normalized in ("", "none"):
        return ()
    result = tuple(
        sorted({int(item.strip()) for item in value.split(",") if item.strip()})
    )
    if any(index < 0 or index >= 18 for index in result):
        raise ValueError("Prefix A4 layer indices must be in [0, 17]")
    return result


def parse_flow_a2_layers(value: str) -> tuple[int, ...] | None:
    """Parse the Flow GateUp layers eligible for the A2 feasibility path."""

    normalized = value.strip().lower()
    if normalized == "all":
        return None
    if normalized in ("", "none"):
        return ()
    result = tuple(
        sorted({int(item.strip()) for item in value.split(",") if item.strip()})
    )
    if any(index < 0 or index >= 18 for index in result):
        raise ValueError("Flow A2 layer indices must be in [0, 17]")
    return result


def _a2_runtime_eligible(
    stage: str,
    kind: str,
    member_name: str,
    enabled_prefix_layers: set[int] | None,
    enabled_flow_layers: set[int] | None,
) -> bool:
    if kind != "gate_up_proj" or stage not in {"prefix", "flow"}:
        return False
    enabled_layers = (
        enabled_prefix_layers if stage == "prefix" else enabled_flow_layers
    )
    if enabled_layers is None:
        return True
    return _layer_index(member_name, stage=stage.capitalize()) in enabled_layers


def _resolve_flow_bf16_layer_scopes(
    flow_bf16_layers: Collection[int],
    flow_bf16_gate_up_layers: Collection[int] | None,
    flow_bf16_down_layers: Collection[int] | None,
) -> tuple[set[int], set[int]]:
    """Resolve optional per-MLP-component Flow BF16 bypass scopes.

    The original production interface supplies one layer set and therefore
    keeps both Gate/Up and Down in BF16.  Explicit component scopes are an
    experimental strict refinement; omitting them is exactly backward
    compatible with the frozen production path.
    """

    base = {int(value) for value in flow_bf16_layers}
    gate_up = (
        set(base)
        if flow_bf16_gate_up_layers is None
        else {int(value) for value in flow_bf16_gate_up_layers}
    )
    down = (
        set(base)
        if flow_bf16_down_layers is None
        else {int(value) for value in flow_bf16_down_layers}
    )
    if any(value < 0 or value >= 18 for value in base | gate_up | down):
        raise ValueError("Flow BF16 layer indices must be in [0, 17]")
    return gate_up, down


def install_packed_linears(
    model: torch.nn.Module,
    manifest: RuntimeManifest,
    archive: LoadedPackedArchive,
    plan: PrecisionPlan,
    *,
    fuse_norms: bool = True,
    audit_norm_qdq: bool = False,
    fuse_norm_statistics: bool = True,
    fuse_residuals: bool = True,
    fuse_final_flow_norm: bool = False,
    quantvla_transforms: Mapping[
        str, tuple[DuQuantInputTransform, str]
    ] | None = None,
    flow_bf16_layers: Collection[int] = (),
    flow_bf16_gate_up_layers: Collection[int] | None = None,
    flow_bf16_down_layers: Collection[int] | None = None,
    prefix_a2_layers: Collection[int] | None = None,
    prefix_a4_module_scope: str = "all",
    prefix_a4_layers: Collection[int] | None = None,
    flow_a2_layers: Collection[int] | None = (),
    flow_a8_module_scope: str = "all",
    flow_a8_down_layers: Collection[int] | None = None,
) -> AdapterInstallReport:
    """Replace manifest-selected OpenPI linears with zero-copy W4 views."""

    if archive.runtime_manifest_sha256 != manifest.sha256:
        raise ValueError("archive and runtime manifest SHA-256 do not match")
    source_modules = dict(model.named_modules())
    specs = {spec.name: spec for spec in manifest.modules}
    prefix = 0
    flow = 0
    scale_bytes = 0
    workspace_bytes = 0
    mlp_parts: dict[str, dict[str, torch.nn.Module]] = {}
    norm_targets: dict[str, tuple[ActBits, str, bool, bool, str, str]] = {}
    bypass_flow_gate_up_layers, bypass_flow_down_layers = (
        _resolve_flow_bf16_layer_scopes(
            flow_bf16_layers,
            flow_bf16_gate_up_layers,
            flow_bf16_down_layers,
        )
    )
    enabled_prefix_a2_layers = (
        None
        if prefix_a2_layers is None
        else {int(value) for value in prefix_a2_layers}
    )
    if enabled_prefix_a2_layers is not None and any(
        value < 0 or value >= 18 for value in enabled_prefix_a2_layers
    ):
        raise ValueError("Prefix A2 layer indices must be in [0, 17]")
    if prefix_a4_module_scope not in {"all", "gate_up", "down"}:
        raise ValueError(
            "Prefix A4 module scope must be one of: all, gate_up, down"
        )
    enabled_prefix_a4_layers = (
        None
        if prefix_a4_layers is None
        else {int(value) for value in prefix_a4_layers}
    )
    if enabled_prefix_a4_layers is not None and any(
        value < 0 or value >= 18 for value in enabled_prefix_a4_layers
    ):
        raise ValueError("Prefix A4 layer indices must be in [0, 17]")
    enabled_flow_a2_layers = (
        None if flow_a2_layers is None else {int(value) for value in flow_a2_layers}
    )
    if enabled_flow_a2_layers is not None and any(
        value < 0 or value >= 18 for value in enabled_flow_a2_layers
    ):
        raise ValueError("Flow A2 layer indices must be in [0, 17]")
    if flow_a8_module_scope not in {"all", "gate_up", "down"}:
        raise ValueError(
            "Flow A8 module scope must be one of: all, gate_up, down"
        )
    enabled_flow_a8_down_layers = (
        None
        if flow_a8_down_layers is None
        else {int(value) for value in flow_a8_down_layers}
    )
    if enabled_flow_a8_down_layers is not None and any(
        value < 0 or value >= 18 for value in enabled_flow_a8_down_layers
    ):
        raise ValueError("Flow A8 Down layer indices must be in [0, 17]")
    if (
        flow_a8_module_scope != "down"
        and enabled_flow_a8_down_layers is not None
    ):
        raise ValueError(
            "a restricted Flow A8 Down layer scope requires "
            "flow_a8_module_scope='down'"
        )

    def flow_a8_eligible(stage: str, role: str, module_name: str) -> bool:
        if stage != "flow" or flow_a8_module_scope == "all":
            return True
        # QuantVLA currently packs only the two MLP components.  Preserve A8
        # for any future non-MLP group rather than silently changing it.
        if role not in {"gate_up", "down"}:
            return True
        if role != flow_a8_module_scope:
            return False
        if role != "down" or enabled_flow_a8_down_layers is None:
            return True
        return _layer_index(module_name, stage="Flow") in enabled_flow_a8_down_layers

    def prefix_a4_eligible(stage: str, role: str, module_name: str) -> bool:
        if stage != "prefix":
            return True
        if prefix_a4_module_scope != "all" and role != prefix_a4_module_scope:
            return False
        if enabled_prefix_a4_layers is None:
            return True
        return _layer_index(module_name, stage="Prefix") in enabled_prefix_a4_layers

    def is_bypassed_flow_group(group: Mapping[str, object]) -> bool:
        if not bypass_flow_gate_up_layers and not bypass_flow_down_layers:
            return False
        members = tuple(str(value) for value in group["members"])
        spec = specs[members[0]]
        if spec.group != "flow":
            return False
        layer_index = _layer_index(members[0], stage="Flow")
        kind = str(group["kind"])
        if kind == "gate_up_proj":
            return layer_index in bypass_flow_gate_up_layers
        if kind == "linear":
            return layer_index in bypass_flow_down_layers
        raise ValueError(f"unsupported Flow packed group kind: {kind}")

    packed_groups = tuple(
        item
        for item in _packed_groups(manifest, archive)
        if not is_bypassed_flow_group(item[0])
    )
    transforms = dict(quantvla_transforms or {})
    packed_group_names = {str(group["name"]) for group, _ in packed_groups}
    if transforms and (bypass_flow_gate_up_layers or bypass_flow_down_layers):
        transforms = {
            name: transform
            for name, transform in transforms.items()
            if name in packed_group_names
        }
    if transforms and set(transforms) != packed_group_names:
        raise ValueError(
            "QuantVLA transform/packed-group mismatch: "
            f"missing={sorted(packed_group_names - set(transforms))}, "
            f"extra={sorted(set(transforms) - packed_group_names)}"
        )
    nonidentity_transforms = sum(kind != "identity" for _, kind in transforms.values())
    for group_record, view in packed_groups:
        members = tuple(str(value) for value in group_record["members"])
        splits = tuple(int(value) for value in group_record["output_splits"])
        concrete_specs = tuple(specs[name] for name in members)
        stage = concrete_specs[0].group
        if any(spec.group != stage or not spec.quantized for spec in concrete_specs):
            raise ValueError(f"invalid quantized group membership: {group_record['name']}")
        sources = tuple(source_modules.get(name) for name in members)
        if any(not isinstance(source, torch.nn.Linear) for source in sources):
            raise ValueError(f"packed group target is not an installed Linear: {members}")
        requested_bits = plan.prefix_bits if stage == "prefix" else plan.flow_bits
        kind = str(group_record["kind"])
        role = (
            "gate_up"
            if kind == "gate_up_proj"
            else "down"
            if len(members) == 1 and members[0].endswith(".down_proj")
            else "other"
        )
        # Structured A2 remains restricted to GateUp. Prefix eligibility is
        # production-supported; Flow eligibility is opt-in for the prospective
        # mixed-iteration feasibility screen because its M=10 carrier currently
        # pads to M=32. All other A2-requested modules execute A4.
        a2_runtime_eligible = _a2_runtime_eligible(
            stage,
            kind,
            members[0],
            enabled_prefix_a2_layers,
            enabled_flow_a2_layers,
        )
        if requested_bits == ActBits.A2:
            bits = (
                ActBits.A2
                if a2_runtime_eligible
                else ActBits.A4
                if prefix_a4_eligible(stage, role, members[0])
                else ActBits.A8
            )
        elif requested_bits == ActBits.A4 and not prefix_a4_eligible(
            stage, role, members[0]
        ):
            bits = ActBits.A8
        else:
            bits = requested_bits
        if len(members) > 1:
            if any(source.bias is not None for source in sources if source is not None):
                raise ValueError("v1 fused projection adapter requires bias-free members")
            fused = PackedProjectionGroup(
                view.weight,
                view.scale,
                logical_k=view.logical_k,
                output_splits=splits,
                activation_bits=bits,
                stage=stage,
                channel_layout=str(group_record.get("channel_layout", "concatenated")),
            )
            fused.linear.a2_runtime_eligible = a2_runtime_eligible
            fused.linear.a4_runtime_eligible = prefix_a4_eligible(
                stage, role, members[0]
            )
            fused.linear.a8_runtime_eligible = flow_a8_eligible(
                stage,
                "gate_up" if kind == "gate_up_proj" else "other",
                members[0],
            )
            if transforms:
                fused.linear.set_quantvla_input_transform(
                    *transforms[str(group_record["name"])]
                )
            for index, name in enumerate(members):
                _replace_module(model, name, PackedProjectionMember(fused, index))
            if kind == "gate_up_proj":
                mlp_parts.setdefault(members[0].rsplit(".", 1)[0], {})[
                    "gate_up"
                ] = fused
                layer_name = members[0].rsplit(".", 2)[0]
                norm_targets[f"{layer_name}.post_attention_layernorm"] = (
                    bits,
                    stage,
                    a2_runtime_eligible,
                    fused.linear.a4_runtime_eligible,
                    str(group_record["name"]),
                    kind,
                )
            elif kind == "qkv_proj":
                layer_name = members[0].rsplit(".", 2)[0]
                norm_targets[f"{layer_name}.input_layernorm"] = (
                    bits,
                    stage,
                    a2_runtime_eligible,
                    fused.linear.a4_runtime_eligible,
                    str(group_record["name"]),
                    kind,
                )
            scale_bytes += fused.linear.weight_scale.numel() * fused.linear.weight_scale.element_size()
            workspace_bytes += fused.linear.a16_workspace.numel() * fused.linear.a16_workspace.element_size()
        else:
            source = sources[0]
            replacement = PackedW4Linear(
                view.weight,
                view.scale,
                logical_k=view.logical_k,
                activation_bits=bits,
                stage=stage,
                bias=source.bias,
                defer_residual=fuse_residuals and (
                    members[0].endswith(".o_proj")
                    or members[0].endswith(".down_proj")
                ),
            )
            replacement.a2_runtime_eligible = a2_runtime_eligible
            replacement.a4_runtime_eligible = prefix_a4_eligible(
                stage, role, members[0]
            )
            replacement.a8_runtime_eligible = flow_a8_eligible(
                stage,
                "down" if members[0].endswith(".down_proj") else "other",
                members[0],
            )
            if transforms:
                replacement.set_quantvla_input_transform(
                    *transforms[str(group_record["name"])]
                )
            _replace_module(model, members[0], replacement)
            if members[0].endswith(".down_proj"):
                mlp_parts.setdefault(members[0].rsplit(".", 1)[0], {})[
                    "down"
                ] = replacement
            scale_bytes += replacement.weight_scale.numel() * replacement.weight_scale.element_size()
            workspace_bytes += replacement.a16_workspace.numel() * replacement.a16_workspace.element_size()
        prefix += len(members) * int(stage == "prefix")
        flow += len(members) * int(stage == "flow")
    for mlp_name, parts in mlp_parts.items():
        # A component-refined BF16 scope intentionally leaves one side of an
        # MLP on the checkpoint module.  The already replaced child module is
        # still valid through the original OpenPI MLP container; only the
        # fully packed pair is promoted to the fused PackedW4MLP wrapper.
        if set(parts) == {"gate_up", "down"}:
            _replace_module(
                model,
                mlp_name,
                PackedW4MLP(parts["gate_up"], parts["down"]),
            )
            continue
        # A GateUp-only component refinement intentionally stays in the
        # original OpenPI MLP container.  A compact W4-GateUp/BF16-Down
        # wrapper was tested separately and changed model-visible rounding;
        # it is not enabled implicitly by the component scope.
    fused_norm_count = 0
    if fuse_norms:
        for norm_name, (
            bits,
            stage,
            a2_runtime_eligible,
            a4_runtime_eligible,
            transform_group,
            group_kind,
        ) in norm_targets.items():
            transform_record = transforms.get(transform_group)
            # QuantVLA keeps attention projections in BF16, so the profitable
            # producer/consumer boundary in this selective-W4 archive is the
            # MLP post-attention Norm -> GateUp path.  Fuse only non-identity
            # GateUp transforms.  PackedW4MLP preserves the independent BF16
            # GELU*Up boundary and subsequently applies Down's own transform,
            # so this does not silently bypass the second quantization site.
            if transforms and (
                group_kind != "gate_up_proj"
                or transform_record is None
                or transform_record[1] == "identity"
            ):
                continue
            source = source_modules.get(norm_name)
            if source is None:
                raise ValueError(f"packed normalization target is missing: {norm_name}")
            replacement = PackedQuantizedRMSNorm(
                source,
                activation_bits=bits,
                stage=stage,
                audit_exact_qdq=audit_norm_qdq,
                fuse_statistics=fuse_norm_statistics,
            )
            replacement.a2_runtime_eligible = a2_runtime_eligible
            replacement.a4_runtime_eligible = a4_runtime_eligible
            replacement.a8_runtime_eligible = flow_a8_eligible(
                stage, "gate_up", norm_name
            )
            if transform_record is not None:
                replacement.set_quantvla_output_transform(*transform_record)
            _replace_module(model, norm_name, replacement)
            fused_norm_count += 1
    # The action expert's final AdaRMSNorm is not followed by a quantized
    # projection, so it is intentionally absent from ``norm_targets``.  It is
    # nevertheless evaluated once per denoising step.  Wrapping it in the
    # same A16 native norm used elsewhere lets ``precompute_adarms_modulations``
    # cache its request-independent condition projection and replaces the
    # eager pow/mean/rsqrt/affine chain with one exact CUDA kernel.  Keep this
    # independently selectable until the complete-Flow promotion gate passes.
    final_flow_norm_modules = 0
    if fuse_norms and fuse_final_flow_norm:
        final_flow_norm_name = (
            "paligemma_with_expert.gemma_expert.model.norm"
        )
        source = source_modules.get(final_flow_norm_name)
        if source is None:
            raise ValueError(
                "action-expert final normalization target is missing: "
                f"{final_flow_norm_name}"
            )
        _replace_module(
            model,
            final_flow_norm_name,
            PackedQuantizedRMSNorm(
                source,
                activation_bits=ActBits.A16,
                stage="flow",
                audit_exact_qdq=audit_norm_qdq,
                fuse_statistics=fuse_norm_statistics,
                precision_locked=True,
            ),
        )
        final_flow_norm_modules = 1
    installed_names = {
        str(member)
        for group, _ in packed_groups
        for member in group["members"]
    }
    return AdapterInstallReport(
        replaced_modules=prefix + flow,
        prefix_modules=prefix,
        flow_modules=flow,
        w4_storage_address=archive.storage.data_ptr(),
        w4_storage_bytes=archive.storage.numel() * archive.storage.element_size(),
        fp32_scale_bytes=scale_bytes,
        a16_workspace_bytes=workspace_bytes,
        fused_norm_modules=fused_norm_count,
        fused_final_flow_norm_modules=final_flow_norm_modules,
        fused_residual_modules=(
            sum(
                1
                for spec in manifest.modules
                if spec.name in installed_names
                and (
                    spec.name.endswith(".o_proj")
                    or spec.name.endswith(".down_proj")
                )
            )
            if fuse_residuals
            else 0
        ),
        quantvla_transform_groups=len(transforms),
        quantvla_nonidentity_groups=nonidentity_transforms,
    )


def set_precision_plan(model: torch.nn.Module, plan: PrecisionPlan) -> None:
    for module in model.modules():
        if not isinstance(module, (PackedW4Linear, PackedQuantizedRMSNorm)):
            continue
        if (
            isinstance(module, PackedQuantizedRMSNorm)
            and module.precision_locked
        ):
            continue
        requested_bits = (
            plan.prefix_bits if module.stage == "prefix" else plan.flow_bits
        )
        effective_bits = requested_bits
        if requested_bits == ActBits.A2 and not module.a2_runtime_eligible:
            effective_bits = (
                ActBits.A4
                if module.stage != "prefix" or module.a4_runtime_eligible
                else ActBits.A8
            )
        elif (
            requested_bits == ActBits.A4
            and module.stage == "prefix"
            and not module.a4_runtime_eligible
        ):
            effective_bits = ActBits.A8
        elif (
            requested_bits == ActBits.A8
            and module.stage == "flow"
            and not module.a8_runtime_eligible
        ):
            effective_bits = ActBits.A4
        module.set_activation_bits(effective_bits)


def set_flow_weight_prefetch(
    model: torch.nn.Module,
    enabled: bool,
    *,
    order: str = "gate_down",
    scope: str = "both",
) -> int:
    """Overlap fixed Flow GateUp/Down W4 prefetch with QKV/attention.

    The side stream reads the existing packed tensor views and records two
    events.  It creates no weight copy and is safe for CUDA Graph capture.
    QKV/O are deliberately excluded because the cold-cache screen found no
    consumer speedup for those shapes.
    """

    previous = getattr(model, "_dyq_flow_weight_prefetch", None)
    if previous is not None and len(previous) >= 3:
        for handle in previous[2]:
            handle.remove()
    # Clear stale hooks first so disabling is deterministic and repeated
    # capture experiments cannot retain tickets from an older coordinator.
    for module in model.modules():
        if isinstance(module, PackedProjectionGroup):
            module._weight_prefetch_launch = None
            module._weight_prefetch_gate_wait = None
        elif isinstance(module, PackedW4Linear):
            module._weight_prefetch_ticket = None
    if not enabled:
        setattr(model, "_dyq_flow_weight_prefetch", None)
        return 0

    expert = model.paligemma_with_expert.gemma_expert.model
    layers = expert.layers
    if not layers:
        raise ValueError("action expert has no layers")
    device = next(model.parameters()).device
    stream = torch.cuda.Stream(device=device)
    tickets: list[_FlowWeightPrefetchTicket] = []
    handles: list[torch.utils.hooks.RemovableHandle] = []
    for layer in layers:
        attention = layer.self_attn
        q_projection = layer.self_attn.q_proj
        mlp = layer.mlp
        if not isinstance(mlp, PackedW4MLP):
            raise TypeError("Flow MLP is not packed")
        ticket = _FlowWeightPrefetchTicket(
            stream,
            mlp.gate_up.linear.packed_weight,
            mlp.down_proj.packed_weight,
            order,
            scope,
        )
        if isinstance(q_projection, PackedProjectionMember):
            q_projection.group._weight_prefetch_launch = ticket
        else:
            # QuantVLA deliberately keeps the expert Q/K/V projections in
            # BF16.  Start the cache-only branch at the real attention
            # boundary so it overlaps Q/KV, RoPE and attention just as the
            # packed-Q launch did.  The hook is executed only while capturing
            # the graph; replay contains the native prefetch node directly.
            def launch_before_attention(
                _module: torch.nn.Module,
                _inputs: tuple[object, ...],
                *,
                current: _FlowWeightPrefetchTicket = ticket,
            ) -> None:
                current.launch_after_qkv()

            handles.append(
                attention.register_forward_pre_hook(launch_before_attention)
            )
        if scope in {"gate", "both"}:
            mlp.gate_up._weight_prefetch_gate_wait = ticket
        if scope in {"down", "both"}:
            mlp.down_proj._weight_prefetch_ticket = ticket
        tickets.append(ticket)
    # Keep the stream/events alive for the lifetime of every captured graph.
    setattr(model, "_dyq_flow_weight_prefetch", (stream, tickets, handles))
    return len(tickets)


def set_prefix_down_weight_prefetch(
    model: torch.nn.Module, enabled: bool, *, byte_fraction: float = 1.0
) -> int:
    """Hide Prefix Down W4 reads behind exact GateUp product quantization."""

    if not 0.0 < byte_fraction <= 1.0:
        raise ValueError("Prefix Down prefetch byte_fraction must be in (0, 1]")

    for module in model.modules():
        if isinstance(module, PackedW4MLP) and module.down_proj.stage == "prefix":
            module._prefix_down_weight_prefetch = None
            module.down_proj._weight_prefetch_ticket = None
    if not enabled:
        setattr(model, "_dyq_prefix_down_weight_prefetch", None)
        return 0

    device = next(model.parameters()).device
    stream = torch.cuda.Stream(device=device)
    tickets: list[_PrefixDownWeightPrefetchTicket] = []
    for module in model.modules():
        if not isinstance(module, PackedW4MLP) or module.down_proj.stage != "prefix":
            continue
        ticket = _PrefixDownWeightPrefetchTicket(
            stream, module.down_proj.packed_weight, byte_fraction
        )
        module._prefix_down_weight_prefetch = ticket
        module.down_proj._weight_prefetch_ticket = ticket
        tickets.append(ticket)
    setattr(model, "_dyq_prefix_down_weight_prefetch", (stream, tickets))
    return len(tickets)


def set_fused_norm_statistics(model: torch.nn.Module, enabled: bool) -> None:
    """Select the bit-exact native ATen-topology reduction for packed norms."""

    for module in model.modules():
        if isinstance(module, PackedQuantizedRMSNorm):
            module.set_fuse_statistics(enabled)


def set_single_read_norm_statistics(
    model: torch.nn.Module, enabled: bool
) -> int:
    """Select exact single-read Norm fusion and report affected modules."""

    changed = 0
    for module in model.modules():
        if isinstance(module, PackedQuantizedRMSNorm):
            module.set_single_read_statistics(enabled)
            changed += 1
    return changed


def set_a8_prefix_dual_plane(
    model: torch.nn.Module, enabled: bool, *, scope: str = "all",
    pipeline_stages: int = 4, register_quant: bool = False,
) -> int:
    """Use the exact two-INT4-plane A8 carrier for selected prefix inputs."""

    if scope not in ("all", "qkv", "gate_up"):
        raise ValueError("dual-plane prefix scope must be all/qkv/gate_up")
    if pipeline_stages not in (3, 4):
        raise ValueError("dual-plane pipeline stages must be 3 or 4")
    for module in model.modules():
        if (
            isinstance(module, PackedW4Linear)
            and module.stage == "prefix"
            and (
                (scope in ("all", "qkv") and module.out_features == 2560)
                or (
                    scope in ("all", "gate_up")
                    and module.out_features == 32768
                )
            )
        ):
            module.a8_dual_plane_stages = int(pipeline_stages)
    changed = 0
    for name, module in model.named_modules():
        if (
            isinstance(module, PackedQuantizedRMSNorm)
            and module.stage == "prefix"
            and (
                scope == "all"
                or (scope == "qkv" and name.endswith("input_layernorm"))
                or (
                    scope == "gate_up"
                    and name.endswith("post_attention_layernorm")
                )
            )
        ):
            module.a8_dual_plane = bool(enabled)
            module.a8_dual_plane_register_quant = bool(
                enabled and register_quant
            )
            changed += 1
    return changed


def set_a8_prefix_signed_register_quant(
    model: torch.nn.Module, enabled: bool
) -> int:
    """Use the exact fixed M544/K2048 register-resident signed-A8 producer.

    The switch deliberately affects only ordinary signed-A8 Prefix RMSNorms.
    Dual-plane carriers have their own independently audited register path.
    """

    changed = 0
    for module in model.modules():
        if (
            isinstance(module, PackedQuantizedRMSNorm)
            and module.stage == "prefix"
            and module.dim == 2048
            and not module.a8_dual_plane
        ):
            module.a8_signed_register_quant = bool(enabled)
            changed += 1
    return changed


def set_a8_prefix_down_dual_plane(
    model: torch.nn.Module,
    enabled: bool,
    *,
    pipeline_stages: int = 3,
    register_quant: bool = False,
    approximate_gelu: bool = False,
) -> int:
    """Use an exact prepacked U4/S4 carrier only for Prefix MLP Down.

    Unlike ``set_a8_prefix_dual_plane``, this leaves RMSNorm, QKV, and GateUp
    on the accepted signed-A8 path.  Only the existing GateUp product
    quantization output is recoded, so the resident W4 weights are shared and
    activation storage does not increase.
    """

    if pipeline_stages not in (3, 4):
        raise ValueError("dual-plane Down pipeline stages must be 3 or 4")
    changed = 0
    for module in model.modules():
        if isinstance(module, PackedW4MLP) and module.down_proj.stage == "prefix":
            supported = bool(
                module.down_proj.in_features == 16384
                and module.down_proj.out_features == 2048
                and module.down_proj.defer_residual
            )
            if enabled and not supported:
                raise RuntimeError("unsupported Prefix MLP shape for dual-plane Down")
            module.a8_down_dual_plane = bool(enabled and supported)
            module.a8_down_dual_plane_register_quant = bool(
                enabled and supported and register_quant
            )
            if approximate_gelu and not register_quant:
                raise ValueError(
                    "approximate Prefix GateUp requires register quantization"
                )
            module.a8_down_dual_plane_approximate_gelu = bool(
                enabled and supported and register_quant and approximate_gelu
            )
            module.down_proj.a8_dual_plane_stages = int(pipeline_stages)
            changed += int(supported)
    return changed


def set_a8_prefix_down_splitk(
    model: torch.nn.Module,
    splits: int,
) -> int:
    """Enable the exact fixed-M544 Prefix Down Split-K kernel.

    The 18 Prefix MLP layers execute sequentially, so one INT32 workspace is
    sufficient for the entire graph.  Keeping it on ``model`` fixes its
    address across CUDA Graph capture/replay while avoiding 18 redundant
    arenas.  ``splits=0`` restores the ordinary dual-plane kernel.
    """

    if splits not in (0, 2):
        raise ValueError("Prefix Down Split-K must be disabled or use two splits")
    supported: list[PackedW4Linear] = []
    for module in model.modules():
        if isinstance(module, PackedW4MLP) and module.down_proj.stage == "prefix":
            down = module.down_proj
            shape_supported = bool(
                down.in_features == 16384
                and down.out_features == 2048
                and down.defer_residual
            )
            if splits and not shape_supported:
                raise RuntimeError("unsupported Prefix MLP shape for Down Split-K")
            if splits and shape_supported and not module.a8_down_dual_plane:
                raise ValueError(
                    "Prefix Down Split-K requires dual-plane activation output"
                )
            if shape_supported:
                supported.append(down)

    workspace: torch.Tensor | None = None
    if splits:
        if not supported:
            raise RuntimeError("no supported Prefix Down module for Split-K")
        device = supported[0].packed_weight.device
        if any(down.packed_weight.device != device for down in supported):
            raise RuntimeError("Prefix Down Split-K requires one shared CUDA device")
        workspace = torch.empty(
            (splits, 544, 2048), device=device, dtype=torch.int32
        )

    object.__setattr__(model, "_dyq_a8_prefix_down_splitk_workspace", workspace)
    for down in supported:
        down.a8_dual_plane_splitk = int(splits)
        object.__setattr__(down, "a8_dual_plane_splitk_workspace", workspace)
    return len(supported)


def set_a8_prefix_compact_dual_gate_up(
    model: torch.nn.Module,
    enabled: bool,
    *,
    approximate_gelu: bool = False,
    pipeline_stages: int = 3,
) -> int:
    """Fuse the fixed Prefix dual-plane GateUp into compact GELU*Up.

    This capture-time diagnostic retains one W4 bitstream and the exact A8
    per-token scale.  ``approximate_gelu`` is deliberately explicit so the
    SM80 hardware tanh approximation cannot enter the production graph
    without passing the frozen action and LIBERO gates.
    """

    if pipeline_stages not in (3, 4):
        raise ValueError("compact dual GateUp stages must be 3 or 4")
    set_a8_prefix_dual_plane(
        model, enabled, scope="gate_up", pipeline_stages=pipeline_stages
    )
    set_a8_prefix_down_dual_plane(
        model, enabled, pipeline_stages=pipeline_stages
    )
    changed = 0
    for module in model.modules():
        if isinstance(module, PackedW4MLP) and module.down_proj.stage == "prefix":
            supported = bool(
                module.gate_up.linear.logical_k == 2048
                and module.gate_up.linear.out_features == 32768
                and module.down_proj.in_features == 16384
                and module.down_proj.out_features == 2048
                and module.down_proj.defer_residual
            )
            if enabled and not supported:
                raise RuntimeError(
                    "unsupported Prefix MLP shape for compact dual GateUp"
                )
            module.a8_compact_dual_gate_up = bool(enabled and supported)
            module.a8_compact_dual_gate_up_approx = bool(
                enabled and approximate_gelu
            )
            module.a8_compact_dual_gate_up_stages = int(pipeline_stages)
            changed += int(supported)
    return changed


def set_gate_up_quant_threads(
    model: torch.nn.Module, *, stage: str, threads: int
) -> int:
    """Freeze the exact GateUp post-quantization launch shape by runtime stage."""

    if stage not in ("prefix", "flow"):
        raise ValueError("GateUp quantization stage must be prefix or flow")
    if threads not in (128, 256, 512, 1024):
        raise ValueError("GateUp quantization threads must be 128/256/512/1024")
    changed = 0
    for module in model.modules():
        if isinstance(module, PackedW4MLP) and module.down_proj.stage == stage:
            module.gate_up_quant_threads = threads
            changed += 1
    return changed


def set_a4_flow_gate_up_variant(model: torch.nn.Module, variant: int) -> int:
    """Freeze one exact small-M W4A4 GateUp tile for full-graph selection."""

    if variant not in range(-1, 8):
        raise ValueError("Flow W4A4 GateUp variant must be -1 or 0..7")
    changed = 0
    for module in model.modules():
        if not isinstance(module, PackedW4Linear):
            continue
        selected = bool(
            module.stage == "flow"
            and module.activation_bits == 4
            and module.logical_k == 1024
            and module.out_features == 8192
        )
        if selected:
            module.a4_linear_variant = int(variant)
            changed += 1
    return changed


def set_flow_cooperative_mlp(model: torch.nn.Module, enabled: bool) -> int:
    """Enable the exact fixed M10 W4A4 GateUp→quant→Down launch."""

    changed = 0
    for module in model.modules():
        if isinstance(module, PackedW4MLP) and module.down_proj.stage == "flow":
            module.flow_cooperative_mlp = bool(enabled)
            changed += 1
    return changed


def set_a8_prefix_gate_up_ilp(model: torch.nn.Module, unroll: int) -> int:
    """Freeze the exact prefix A8 GateUp GELU/quant ILP before capture."""

    if unroll not in (0, 1, 2, 4, 16):
        raise ValueError(
            "prefix A8 GateUp ILP unroll must be 0/1/2/4 or register mode 16"
        )
    changed = 0
    for module in model.modules():
        if not isinstance(module, PackedW4MLP):
            continue
        if module.down_proj.stage != "prefix":
            continue
        module.a8_gate_up_ilp_unroll = int(unroll)
        changed += 1
    return changed


def set_generic_quant_threads(
    model: torch.nn.Module, *, stage: str, bits: int, threads: int
) -> int:
    """Freeze non-Norm activation quantization block size by stage and bitwidth."""

    if stage not in ("prefix", "flow"):
        raise ValueError("generic quantization stage must be prefix or flow")
    if bits not in (4, 8):
        raise ValueError("generic quantization bitwidth must be A4 or A8")
    if threads not in (128, 256, 512, 1024):
        raise ValueError("generic quantization threads must be 128/256/512/1024")
    changed = 0
    attribute = "a4_quant_threads" if bits == 4 else "a8_quant_threads"
    for module in model.modules():
        if isinstance(module, PackedW4Linear) and module.stage == stage:
            setattr(module, attribute, threads)
            changed += 1
    return changed


def set_adarms_quant_threads(
    model: torch.nn.Module, threads: int, *, dimension: int | None = None
) -> int:
    """Freeze exact single-read AdaRMS affine/quantization block size."""

    if threads not in (128, 256, 512, 1024):
        raise ValueError(
            "AdaRMS quantization threads must be 128/256/512/1024; "
            "128 selects the cached-RMS performance Oracle"
        )
    changed = 0
    for module in model.modules():
        if (
            isinstance(module, PackedQuantizedRMSNorm)
            and module.dense is not None
            and (dimension is None or module.dim == dimension)
        ):
            module.adarms_quant_threads = threads
            changed += 1
    return changed


def set_a4_flow_gate_up_register_quant(
    model: torch.nn.Module, enabled: bool
) -> int:
    """Select the exact fixed M10/H4096 register GateUp A4 producer."""

    changed = 0
    for module in model.modules():
        if not isinstance(module, PackedW4MLP):
            continue
        if module.down_proj.stage != "flow":
            continue
        module.a4_flow_gate_up_register_quant = bool(enabled)
        changed += 1
    return changed


def set_a4_flow_gate_up_integrated_down_prefetch(
    model: torch.nn.Module, enabled: bool
) -> int:
    """Prefetch each Flow Down W4 inside the exact register GateUp producer."""

    changed = 0
    for module in model.modules():
        if not isinstance(module, PackedW4MLP):
            continue
        if module.down_proj.stage != "flow":
            continue
        if enabled and not module.a4_flow_gate_up_register_quant:
            raise RuntimeError(
                "integrated Down prefetch requires Flow register GateUp quantization"
            )
        module.a4_flow_gate_up_prefetch_down = bool(enabled)
        changed += 1
    return changed


def set_a4_flow_adarms_integrated_gate_up_prefetch(
    model: torch.nn.Module, enabled: bool
) -> int:
    """Prefetch Flow GateUp W4 inside its immediately preceding MLP AdaRMS."""

    changed = 0
    for layer in model.modules():
        norm = getattr(layer, "post_attention_layernorm", None)
        mlp = getattr(layer, "mlp", None)
        if not isinstance(norm, PackedQuantizedRMSNorm):
            continue
        if not isinstance(mlp, PackedW4MLP) or norm.stage != "flow":
            continue
        gate_up_weight = mlp.gate_up.linear.packed_weight
        supported = bool(
            norm.dim == 1024
            and mlp.gate_up.linear.logical_k == 1024
            and tuple(gate_up_weight.shape) == (8192, 512)
        )
        if enabled and not supported:
            raise RuntimeError(
                "unsupported Flow MLP AdaRMS/GateUp prefetch shape: "
                f"current_bits={int(norm.activation_bits)}, dim={norm.dim}, "
                f"logical_k={mlp.gate_up.linear.logical_k}, "
                f"packed={tuple(gate_up_weight.shape)}"
            )
        norm._flow_gate_up_prefetch_weight = (
            gate_up_weight if enabled else None
        )
        changed += 1
    return changed


def set_rmsnorm_quant_threads(
    model: torch.nn.Module,
    threads: int,
    *,
    stage: str | None = None,
    dimension: int | None = None,
) -> int:
    """Freeze exact single-read unconditioned RMSNorm quantization block size."""

    if threads not in (256, 512, 1024):
        raise ValueError("RMSNorm quantization threads must be 256/512/1024")
    if stage not in (None, "prefix", "flow"):
        raise ValueError("RMSNorm quantization stage must be prefix or flow")
    changed = 0
    for module in model.modules():
        if (
            isinstance(module, PackedQuantizedRMSNorm)
            and module.dense is None
            and (stage is None or module.stage == stage)
            and (dimension is None or module.dim == dimension)
        ):
            module.rmsnorm_quant_threads = threads
            changed += 1
    return changed


def set_a8_residual_variant(
    model: torch.nn.Module, variant: int, *, stage: str = "prefix"
) -> int:
    """Freeze the exact fused W4A8 residual epilogue tile for one stage."""

    if variant not in (-1, 0, 1, 2, 3, 4, 5, 7, 9, 10, 11):
        raise ValueError("unsupported W4A8 residual variant")
    if stage not in ("prefix", "flow"):
        raise ValueError("W4A8 residual stage must be prefix or flow")
    changed = 0
    for module in model.modules():
        if (
            isinstance(module, PackedW4Linear)
            and module.stage == stage
            and module.defer_residual
        ):
            module.a8_residual_variant = variant
            changed += 1
    return changed


def set_a8_linear_variant(
    model: torch.nn.Module, variant: int, *, stage: str = "prefix"
) -> int:
    """Freeze a plain W4A8 tile, or use -1 for production shape dispatch."""

    if variant not in (
        -1, 0, 1, 2, 3, 4, 5, 7, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18,
        19, 20,
    ):
        raise ValueError("unsupported W4A8 Linear variant")
    if stage not in ("prefix", "flow"):
        raise ValueError("W4A8 Linear stage must be prefix or flow")
    changed = 0
    for module in model.modules():
        if isinstance(module, PackedW4Linear) and module.stage == stage:
            module.a8_linear_variant = variant
            changed += 1
    return changed


def set_a8_m544_fixed_tail(model: torch.nn.Module, enabled: bool) -> int:
    """Enable the exact M512+M32 prefix candidate without changing W4."""

    changed = 0
    for module in model.modules():
        if isinstance(module, PackedW4Linear) and module.stage == "prefix":
            module.a8_m544_fixed_tail = bool(enabled)
            changed += 1
    return changed


def set_a8_prefix_gate_up_variant(
    model: torch.nn.Module, variant: int
) -> int:
    """Freeze a fixed Prefix GateUp W4A8 mainloop without touching QKV/O."""

    if variant not in (
        -1, 13, 27, 28, 31, 32, 33, 34, 36, 37, 39,
        40, 42, 43, 44, 45, 46, 47, 48, 49, 50, 52, 54,
    ):
        raise ValueError("unsupported Prefix GateUp W4A8 variant")
    changed = 0
    for module in model.modules():
        if (
            isinstance(module, PackedW4Linear)
            and module.stage == "prefix"
            and module.logical_k == 2048
            and module.out_features == 32768
            and not module.defer_residual
        ):
            module.a8_linear_variant = variant
            changed += 1
    if variant >= 0 and changed == 0:
        raise RuntimeError("no fixed Prefix GateUp W4A8 modules found")
    return changed


def set_a8_prefix_gate_up_parallel_tail(
    model: torch.nn.Module, enabled: bool
) -> int:
    """Schedule the exact M32 GateUp tail beside the accepted M512 main tile."""

    stream = torch.cuda.Stream() if enabled else None
    changed = 0
    for module in model.modules():
        if (
            isinstance(module, PackedW4Linear)
            and module.stage == "prefix"
            and module.logical_k == 2048
            and module.out_features == 32768
            and not module.defer_residual
        ):
            module.a8_linear_variant = 45 if enabled else 34
            module._a8_parallel_tail_stream = stream
            changed += 1
    if enabled and changed == 0:
        raise RuntimeError("no fixed Prefix GateUp modules support parallel tail")
    setattr(model, "_dyq_a8_prefix_gate_up_tail_stream", stream)
    return changed


def set_a8_prefix_gate_up_expanded_oracle(
    model: torch.nn.Module, enabled: bool, *, variant: int = 7
) -> tuple[int, int]:
    """Materialize an opt-in W8 layout for fixed M544 Prefix GateUp only.

    This deliberately violates the one-W4-layout production constraint and
    is therefore an Oracle, not an implicit selector fallback.  It returns
    ``(changed_modules, added_bytes)`` so every benchmark records the exact
    memory price of the speedup.
    """

    if variant not in range(17):
        raise ValueError("expanded GateUp W8 variant must be in [0,17)")
    changed = 0
    added_bytes = 0
    for module in model.modules():
        if not (
            isinstance(module, PackedW4Linear)
            and module.stage == "prefix"
            and module.logical_k == 2048
            and module.out_features == 32768
            and not module.defer_residual
        ):
            continue
        if enabled and module.a8_expanded_gate_up_oracle.numel() == 0:
            expanded = unpack_int4(
                module.packed_weight, module.logical_k
            ).contiguous()
            module.a8_expanded_gate_up_oracle = expanded
        module.a8_use_expanded_gate_up_oracle = bool(enabled)
        module.a8_expanded_gate_up_oracle_variant = int(variant)
        if enabled:
            added_bytes += int(
                module.a8_expanded_gate_up_oracle.numel()
                * module.a8_expanded_gate_up_oracle.element_size()
            )
        changed += 1
    return changed, added_bytes


def set_a8_prefix_gate_up_rolling_expansion(
    model: torch.nn.Module, enabled: bool
) -> tuple[int, int]:
    """Overlap W4->W8 expansion one layer ahead with two rolling workspaces.

    The canonical W4 archive remains the only resident weight representation.
    Even and odd Prefix layers overwrite separate temporary W8 buffers.  At
    layer ``i`` input-norm, the side stream prepares layer ``i+1`` while the
    main stream executes the complete layer ``i``.  This makes the 64-MiB
    expansion a look-ahead operation rather than placing it immediately in
    front of the GateUp consumer.  Returns ``(layers, workspace_bytes)``.
    """

    previous = getattr(model, "_dyq_prefix_gate_up_rolling_expansion", None)
    if previous is not None:
        for handle in previous[3]:
            handle.remove()
    for module in model.modules():
        if isinstance(module, PackedProjectionGroup) and module.linear.stage == "prefix":
            module._weight_prefetch_gate_wait = None
        elif isinstance(module, PackedW4Linear) and module.stage == "prefix":
            module._a8_rolling_expanded_gate_up = None
    if not enabled:
        setattr(model, "_dyq_prefix_gate_up_rolling_expansion", None)
        return 0, 0

    layers = model.paligemma_with_expert.paligemma.model.language_model.layers
    if not layers:
        raise ValueError("Prefix language backbone has no layers")
    device = next(model.parameters()).device
    stream = torch.cuda.Stream(device=device)
    expanded = (
        torch.empty((32768, 2048), device=device, dtype=torch.int8),
        torch.empty((32768, 2048), device=device, dtype=torch.int8),
    )
    tickets: list[_PrefixGateUpRollingExpansionTicket] = []
    handles: list[torch.utils.hooks.RemovableHandle] = []
    for layer_index, layer in enumerate(layers):
        mlp = layer.mlp
        if not isinstance(mlp, PackedW4MLP):
            raise TypeError("Prefix MLP is not packed")
        gate_linear = mlp.gate_up.linear
        if (
            gate_linear.logical_k != 2048
            or gate_linear.out_features != 32768
            or gate_linear.activation_bits != 8
        ):
            raise ValueError("rolling expansion requires fixed Prefix W4A8 GateUp")
        ticket = _PrefixGateUpRollingExpansionTicket(
            stream, gate_linear.packed_weight, expanded[layer_index & 1]
        )
        gate_linear._a8_rolling_expanded_gate_up = expanded[layer_index & 1]
        mlp.gate_up._weight_prefetch_gate_wait = ticket
        tickets.append(ticket)

    for layer_index, layer in enumerate(layers):
        # Bootstrap layers 0 and 1 together.  Afterwards, layer i prepares
        # i+1 into the opposite parity buffer.  By the time this hook runs,
        # the previous layer has completed its GateUp read, so overwriting the
        # same-parity workspace is race-free.  One side stream deliberately
        # serializes the two bootstrap expansions and avoids doubling DRAM
        # pressure against the first attention block.
        launch_indices = (
            (0, 1)
            if layer_index == 0 and len(tickets) > 1
            else ((layer_index + 1,) if layer_index + 1 < len(tickets) else ())
        )

        def launch_after_input_norm(
            _module: torch.nn.Module,
            _inputs: tuple[object, ...],
            _output: object,
            *,
            current_indices: tuple[int, ...] = launch_indices,
        ) -> None:
            for current_index in current_indices:
                tickets[current_index].launch_after_qkv()

        handles.append(
            layer.input_layernorm.register_forward_hook(
                launch_after_input_norm
            )
        )

    # CUDA Graph capture requires every forked stream to join the capture
    # stream explicitly.  GateUp waits already establish the data dependency;
    # this final hook makes the whole side-stream lifetime visible to capture
    # as well, without adding a wait before any useful main-stream work.
    def join_expansion_stream(
        _module: torch.nn.Module,
        _inputs: tuple[object, ...],
        _output: object,
    ) -> None:
        torch.cuda.current_stream(device).wait_stream(stream)

    handles.append(layers[-1].register_forward_hook(join_expansion_stream))
    setattr(
        model,
        "_dyq_prefix_gate_up_rolling_expansion",
        (stream, expanded, tickets, handles),
    )
    workspace_bytes = sum(
        int(buffer.numel() * buffer.element_size()) for buffer in expanded
    )
    return len(tickets), workspace_bytes


def set_a16_prefix_gate_up_chunks(model: torch.nn.Module, chunks: int) -> int:
    """Select a replay-stable A16 prefix GateUp partition without copying W4.

    Only the frozen pi0.5-LIBERO ultra-wide GateUp shape is affected.  The
    returned count makes accidental application to unrelated matrices visible
    in benchmark artifacts and tests.
    """

    if chunks not in (1, 4):
        raise ValueError("A16 prefix GateUp supports either one or four N chunks")
    changed = 0
    for module in model.modules():
        if (
            isinstance(module, PackedW4Linear)
            and module.stage == "prefix"
            and module.logical_k == 2048
            and module.out_features == 32768
        ):
            module.a16_output_chunks = chunks
            changed += 1
    return changed


def set_a16_prefix_gate_up_sms(model: torch.nn.Module, sms: int) -> int:
    """Freeze the Marlin launch grid for the ultra-wide A16 prefix GateUp."""

    if sms not in (-1, 96):
        raise ValueError("A16 prefix GateUp supports default or audited 96-block grid")
    changed = 0
    for module in model.modules():
        if (
            isinstance(module, PackedW4Linear)
            and module.stage == "prefix"
            and module.logical_k == 2048
            and module.out_features == 32768
        ):
            module.a16_sms = sms
            changed += 1
    return changed


def set_a16_stable_small_m(model: torch.nn.Module, enabled: bool) -> int:
    """Use deterministic canonical-W4 WMMA for Marlin's partial/small M tiles."""

    changed = 0
    for module in model.modules():
        if isinstance(module, PackedW4Linear):
            module.a16_stable_small_m = bool(enabled)
            changed += 1
    return changed


def set_a16_independent_qdq(model: torch.nn.Module, enabled: bool) -> int:
    """Match Analysis QDQ by rounding dequantized W4 weights before MMA."""

    changed = 0
    for module in model.modules():
        if isinstance(module, PackedW4Linear):
            module.a16_independent_qdq = bool(enabled)
            changed += 1
    return changed


def set_a16_parallel_prefix_down(model: torch.nn.Module, enabled: bool) -> int:
    """Use parallel exact-dequant Marlin for the long-K A16 Prefix Down."""

    changed = 0
    for module in model.modules():
        if (
            isinstance(module, PackedW4Linear)
            and module.stage == "prefix"
            and module.logical_k == 16384
            and module.out_features == 2048
        ):
            module.a16_parallel_prefix_down = bool(enabled)
            changed += 1
    return changed


def set_a16_marlin_exact_tail(model: torch.nn.Module, enabled: bool) -> int:
    """Use the exact-QDQ Marlin small-M kernel for a prefix M64 tail."""

    changed = 0
    for module in model.modules():
        if isinstance(module, PackedW4Linear):
            module.a16_marlin_exact_tail = bool(enabled)
            changed += 1
    return changed


def set_a16_tuned_exact_tail(model: torch.nn.Module, enabled: bool) -> int:
    """Select bitwise-verified N tiles for the full-prefix exact-QDQ tail."""

    changed = 0
    for module in model.modules():
        if isinstance(module, PackedW4Linear):
            module.a16_tuned_exact_tail = bool(enabled)
            changed += 1
    return changed


def enable_quantvla_dense_qdq_oracle(model: torch.nn.Module) -> int:
    """Enable the diagnostic dense execution of QuantVLA W4 codes."""

    changed = 0
    for module in model.modules():
        if isinstance(module, PackedW4Linear) and module.quantvla_fake_qdq_compatible:
            module.enable_quantvla_dense_qdq_oracle()
            changed += 1
    return changed


def set_quantvla_fake_qdq_compatible(
    model: torch.nn.Module, enabled: bool
) -> int:
    """Choose diagnostic BF16-QDQ or production integer W4Ax execution.

    Both modes use exactly the same transformed W4 codes, activation
    transform and per-token quantizer.  The production mode performs the dot
    product on integer Tensor Cores and applies scales in its epilogue.
    """

    changed = 0
    for module in model.modules():
        if isinstance(module, PackedW4Linear) and module.quantvla_block_size:
            module.quantvla_fake_qdq_compatible = bool(enabled)
            changed += 1
    return changed


def set_quantvla_power_of_two_scales(
    model: torch.nn.Module, enabled: bool
) -> int:
    """Enable the exact-linear power-of-two activation-scale prototype."""

    changed = 0
    for module in model.modules():
        if isinstance(module, PackedW4Linear) and module.quantvla_block_size:
            module.quantvla_power_of_two_scales = bool(enabled)
            if enabled:
                module.quantvla_fake_qdq_compatible = False
            changed += 1
    return changed


def set_quantvla_structured_r2(model: torch.nn.Module, enabled: bool) -> int:
    """Use compact fitted DuQuant R2 only on the latency-positive Flow path."""

    changed = 0
    for module in model.modules():
        if isinstance(module, (PackedW4Linear, PackedQuantizedRMSNorm)) and (
            module.quantvla_transform_kind == "smooth_full"
            and module.stage == "flow"
        ):
            if module.quantvla_rotation_2_sequence.numel() not in (1, 2):
                raise RuntimeError("QuantVLA R2 has no audited structured sequence")
            module.quantvla_structured_r2 = bool(enabled)
            changed += 1
    return changed


def set_quantvla_fused_permute_r2(
    model: torch.nn.Module, enabled: bool, *, scope: str = "all"
) -> int:
    """Fuse the frozen zigzag gather into the block32 R2 Tensor Core load."""

    if scope not in {"all", "prefix", "flow"}:
        raise ValueError(f"invalid QuantVLA fused permutation scope: {scope}")
    changed = 0
    for module in model.modules():
        if isinstance(module, (PackedW4Linear, PackedQuantizedRMSNorm)) and (
            module.quantvla_transform_kind == "smooth_full"
            and module.quantvla_block_size == 32
            and (scope == "all" or module.stage == scope)
        ):
            module.quantvla_fused_permute_r2 = bool(enabled)
            changed += 1
    return changed


def set_quantvla_fast_r1(
    model: torch.nn.Module, enabled: bool, *, scope: str = "flow"
) -> int:
    """Use the exact fixed-block Tensor Core R1 where it is latency-positive."""

    if scope not in {"all", "prefix", "flow"}:
        raise ValueError(f"invalid QuantVLA fast R1 scope: {scope}")
    changed = 0
    for module in model.modules():
        if isinstance(module, (PackedW4Linear, PackedQuantizedRMSNorm)) and (
            module.quantvla_transform_kind
            in {"smooth_rotation1", "smooth_rotation1_permutation", "smooth_full"}
            and module.quantvla_block_size == 32
            and (scope == "all" or module.stage == scope)
        ):
            module.quantvla_fast_r1 = bool(enabled)
            changed += 1
    return changed


def set_quantvla_fused_flow_product_r1(
    model: torch.nn.Module, enabled: bool
) -> int:
    """Fuse the exact Flow GateUp product, Down smoothing, and DuQuant R1."""

    changed = 0
    for module in model.modules():
        if isinstance(module, PackedW4MLP) and module.down_proj.stage == "flow":
            supported = bool(
                module.gate_up.channel_layout == "gate_up_interleaved_v1"
                and module.down_proj.quantvla_block_size == 32
                and module.down_proj.quantvla_transform_kind
                in {
                    "smooth_rotation1",
                    "smooth_rotation1_permutation",
                    "smooth_full",
                }
            )
            if enabled and not supported:
                raise RuntimeError(
                    "unsupported Flow MLP for fused QuantVLA product/R1"
                )
            module.quantvla_fused_flow_product_r1 = bool(enabled and supported)
            changed += int(supported)
    return changed


def set_quantvla_fused_prefix_product_r1(
    model: torch.nn.Module, enabled: bool
) -> int:
    """Fuse exact Prefix GateUp product, Down smoothing, and DuQuant R1."""

    changed = 0
    for module in model.modules():
        if isinstance(module, PackedW4MLP) and module.down_proj.stage == "prefix":
            supported = bool(
                module.gate_up.channel_layout == "gate_up_interleaved_v1"
                and module.gate_up.linear.activation_bits == 8
                and module.down_proj.activation_bits == 8
                and module.down_proj.logical_k == 16384
                and module.down_proj.out_features == 2048
                and module.down_proj.quantvla_power_of_two_scales
                and module.down_proj.quantvla_block_size == 32
                and module.down_proj.quantvla_transform_kind == "smooth_full"
            )
            if enabled and not supported:
                continue
            module.quantvla_fused_prefix_product_r1 = bool(enabled and supported)
            changed += int(supported)
    return changed


def set_quantvla_compact_prefix_gate_up_product(
    model: torch.nn.Module, enabled: bool, *, variant: int = 15
) -> int:
    """Emit exact Prefix GELU(Gate)*Up directly from the W4A8 epilogue.

    This is specialized for the fixed pi0.5 M544/K2048/N32768 GateUp and
    keeps the ordinary QuantVLA Down transform and W4 storage unchanged.
    """

    if variant not in range(16):
        raise ValueError("compact QuantVLA Prefix GateUp variant must be in [0, 16)")
    changed = 0
    for module in model.modules():
        if not isinstance(module, PackedW4MLP) or module.down_proj.stage != "prefix":
            continue
        supported = bool(
            module.gate_up.channel_layout == "gate_up_interleaved_v1"
            and module.gate_up.linear.activation_bits == 8
            and module.gate_up.linear.logical_k == 2048
            and module.gate_up.linear.out_features == 32768
            and module.down_proj.activation_bits == 8
            and module.down_proj.logical_k == 16384
            and module.down_proj.out_features == 2048
            and module.down_proj.defer_residual
            and module.down_proj.quantvla_power_of_two_scales
            and module.down_proj.quantvla_block_size == 32
            and module.down_proj.quantvla_transform_kind == "smooth_full"
        )
        if enabled and not supported:
            continue
        module.a8_compact_gate_up_product = bool(enabled and supported)
        module.a8_compact_gate_up_product_variant = int(variant)
        changed += int(supported)
    return changed


def set_quantvla_fused_flow_gate_up_r1_epilogue(
    model: torch.nn.Module, enabled: bool, *, variant: int = 0
) -> int:
    """Fuse exact Flow W4A4 GateUp, product, smoothing, R1, and permutation."""

    if variant not in (0, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,
                       ):
        raise ValueError(
            "production QuantVLA Flow GateUp/R1 variant must be "
            "0 or 6..17"
        )

    changed = 0
    for module in model.modules():
        if not isinstance(module, PackedW4MLP) or module.down_proj.stage != "flow":
            continue
        supported = bool(
            module.quantvla_fused_flow_product_r1
            and module.quantvla_fused_flow_r1_permute
            and module.quantvla_deferred_flow_down
            and module.gate_up.channel_layout == "gate_up_interleaved_v1"
            and module.gate_up.linear.activation_bits == 4
            and module.gate_up.linear.logical_k == 1024
            and module.gate_up.linear.out_features == 8192
            and module.down_proj.activation_bits == 4
            and module.down_proj.logical_k == 4096
            and module.down_proj.quantvla_power_of_two_scales
            and module.down_proj.quantvla_block_size == 32
            and module.down_proj.quantvla_transform_kind == "smooth_full"
        )
        if enabled and not supported:
            raise RuntimeError(
                "fused QuantVLA Flow GateUp/R1 epilogue requires the accepted "
                "A4 product/R1/permutation and deferred Down path"
            )
        module.quantvla_fused_flow_gate_up_r1_epilogue = bool(
            enabled and supported
        )
        module.quantvla_flow_gate_up_r1_variant = int(variant)
        changed += int(supported)
    if enabled and changed == 0:
        raise RuntimeError("no supported QuantVLA Flow GateUp/R1 epilogue")
    return changed


def set_quantvla_fused_flow_r2_quant(
    model: torch.nn.Module, enabled: bool, *, scope: str = "all"
) -> int:
    """Fuse exact Flow zigzag/R2/Pow2-A4 without changing QDQ math."""

    if scope not in {"all", "norm", "linear"}:
        raise ValueError(f"invalid fused Flow R2/quant scope: {scope}")
    changed = 0
    for module in model.modules():
        if isinstance(module, (PackedW4Linear, PackedQuantizedRMSNorm)):
            if scope == "norm" and not isinstance(module, PackedQuantizedRMSNorm):
                continue
            if scope == "linear" and not isinstance(module, PackedW4Linear):
                continue
            supported = bool(
                module.stage == "flow"
                and module.activation_bits == 4
                and module.quantvla_transform_kind == "smooth_full"
                and module.quantvla_block_size == 32
                and (
                    getattr(module, "logical_k", 0) <= 4096
                    if isinstance(module, PackedW4Linear)
                    else module.dim <= 4096
                )
            )
            if enabled and module.stage == "flow" and (
                module.quantvla_transform_kind == "smooth_full"
            ) and not supported:
                raise RuntimeError(
                    "unsupported Flow transform for fused QuantVLA R2/A4"
                )
            module.quantvla_fused_flow_r2_quant = bool(enabled and supported)
            changed += int(supported)
    return changed


def set_quantvla_fused_prefix_r2_quant(
    model: torch.nn.Module, enabled: bool
) -> int:
    """Fuse exact Prefix zigzag/R2/Pow2-A8 for fixed K<=2048 groups."""

    changed = 0
    for module in model.modules():
        if isinstance(module, (PackedW4Linear, PackedQuantizedRMSNorm)):
            supported = bool(
                module.stage == "prefix"
                and module.activation_bits == 8
                and module.quantvla_transform_kind == "smooth_full"
                and module.quantvla_block_size == 32
                and (
                    (
                        module.logical_k <= 2048
                        or (
                            module.logical_k == 16384
                            and module.out_features == 2048
                            and module.defer_residual
                        )
                    ) if isinstance(module, PackedW4Linear)
                    else module.dim <= 2048
                )
            )
            module.quantvla_fused_prefix_r2_quant = bool(
                enabled and supported
            )
            changed += int(supported)
    if enabled and changed == 0:
        raise RuntimeError("no supported Prefix QuantVLA R2/A8 groups")
    return changed


def set_quantvla_prefix_r2_dual_threads(
    model: torch.nn.Module, threads: int
) -> int:
    """Freeze the fixed K16384 Prefix Down R2/A8 launch shape."""

    if threads not in (256, 512, 1024):
        raise ValueError("Prefix R2 dual-plane threads must be 256, 512, or 1024")
    changed = 0
    for module in model.modules():
        if (
            isinstance(module, PackedW4Linear)
            and module.stage == "prefix"
            and module.activation_bits == 8
            and module.logical_k == 16384
            and module.out_features == 2048
            and module.defer_residual
        ):
            module.quantvla_prefix_r2_dual_threads = int(threads)
            changed += 1
    return changed


def set_quantvla_structured_prefix_r2_quant(
    model: torch.nn.Module, enabled: bool
) -> int:
    """Use the compact fitted block-32 R2 in Prefix Down quantization."""

    changed = 0
    for module in model.modules():
        supported = bool(
            isinstance(module, PackedW4Linear)
            and module.stage == "prefix"
            and module.activation_bits == 8
            and module.logical_k == 16384
            and module.out_features == 2048
            and module.defer_residual
            and module.quantvla_transform_kind == "smooth_full"
            and module.quantvla_block_size == 32
            and module.quantvla_rotation_2_sequence.numel() in (1, 2)
        )
        if isinstance(module, PackedW4Linear):
            module.quantvla_structured_prefix_r2_quant = bool(
                enabled and supported
            )
        changed += int(supported)
    if enabled and changed == 0:
        raise RuntimeError("no structured block-32 Prefix Down R2 groups")
    return changed


def set_quantvla_fused_flow_norm_r1(
    model: torch.nn.Module, enabled: bool
) -> int:
    """Fuse exact Flow AdaRMS, QuantVLA smoothing, and first rotation."""

    changed = 0
    for module in model.modules():
        if isinstance(module, PackedQuantizedRMSNorm):
            supported = bool(
                module.stage == "flow"
                and module.quantvla_block_size == 32
                and module.dim in (1024, 2048)
                and module.quantvla_transform_kind
                in {
                    "smooth_rotation1",
                    "smooth_rotation1_permutation",
                    "smooth_full",
                }
            )
            if enabled and module.stage == "flow" and (
                module.quantvla_transform_kind != "identity"
            ) and not supported:
                raise RuntimeError(
                    "unsupported Flow norm for fused QuantVLA AdaRMS/R1"
                )
            module.quantvla_fused_flow_norm_r1 = bool(enabled and supported)
            changed += int(supported)
    return changed


def set_quantvla_fused_prefix_norm_r1(
    model: torch.nn.Module, enabled: bool
) -> int:
    """Fuse exact Prefix RMSNorm/smoothing with the first DuQuant rotation."""

    changed = 0
    for module in model.modules():
        if not isinstance(module, PackedQuantizedRMSNorm):
            continue
        supported = bool(
            module.stage == "prefix"
            and module.activation_bits == 8
            and module.dim == 2048
            and module.quantvla_block_size == 32
            and module.quantvla_transform_kind
            in {
                "smooth_rotation1",
                "smooth_rotation1_permutation",
                "smooth_full",
            }
        )
        module.quantvla_fused_prefix_norm_r1 = bool(enabled and supported)
        changed += int(supported)
    if enabled and changed == 0:
        raise RuntimeError("no supported Prefix QuantVLA RMSNorm/R1 groups")
    return changed


def set_quantvla_fused_flow_r1_permute(
    model: torch.nn.Module, enabled: bool, *, scope: str = "all"
) -> int:
    """Scatter fused Flow R1 outputs directly into frozen zigzag order."""

    if scope not in {"all", "norm", "mlp"}:
        raise ValueError(f"invalid fused Flow R1 permutation scope: {scope}")
    changed = 0
    for module in model.modules():
        if isinstance(module, PackedQuantizedRMSNorm):
            if scope == "mlp":
                continue
            supported = bool(
                module.stage == "flow"
                and module.quantvla_fused_flow_norm_r1
                and module.quantvla_block_size == 32
                and module.quantvla_transform_kind
                in {"smooth_rotation1_permutation", "smooth_full"}
            )
            module.quantvla_fused_flow_r1_permute = bool(
                enabled and supported
            )
            changed += int(supported)
        elif isinstance(module, PackedW4MLP) and module.down_proj.stage == "flow":
            if scope == "norm":
                continue
            supported = bool(
                module.quantvla_fused_flow_product_r1
                and module.down_proj.quantvla_block_size == 32
                and module.down_proj.quantvla_transform_kind
                in {"smooth_rotation1_permutation", "smooth_full"}
            )
            module.quantvla_fused_flow_r1_permute = bool(
                enabled and supported
            )
            changed += int(supported)
    if enabled and changed == 0:
        raise RuntimeError(
            "fused Flow R1 permutation requires enabled norm/product R1 fusion"
        )
    return changed


def set_quantvla_fused_flow_norm_r1_r2_quant(
    model: torch.nn.Module, enabled: bool
) -> int:
    """Fuse the exact M10/K1024 QuantVLA Flow norm-to-A4 chain."""

    changed = 0
    for module in model.modules():
        if not isinstance(module, PackedQuantizedRMSNorm):
            continue
        supported = bool(
            module.stage == "flow"
            and module.activation_bits == 4
            and module.dim == 1024
            and module.quantvla_block_size == 32
            and module.quantvla_transform_kind == "smooth_full"
            and module.quantvla_fused_flow_norm_r1
            and module.quantvla_fused_flow_r1_permute
            and module.quantvla_fused_flow_r2_quant
        )
        module.quantvla_fused_flow_norm_r1_r2_quant = bool(
            enabled and supported
        )
        changed += int(supported)
    if enabled and changed == 0:
        raise RuntimeError(
            "fused Flow norm/R1/permutation/R2/A4 requires the exact "
            "M10/K1024 QuantVLA norm fusion chain"
        )
    return changed


def set_quantvla_deferred_flow_down(
    model: torch.nn.Module, enabled: bool
) -> int:
    """Route QuantVLA Flow Down through the exact deferred residual epilogue."""

    changed = 0
    for module in model.modules():
        if not isinstance(module, PackedW4MLP) or module.down_proj.stage != "flow":
            continue
        supported = bool(
            module.quantvla_fused_flow_product_r1
            and module.down_proj.activation_bits == 4
            and module.down_proj.defer_residual
            and module.down_proj.quantvla_power_of_two_scales
            and module.down_proj.quantvla_block_size == 32
            and module.down_proj.quantvla_transform_kind
            in {
                "smooth_rotation1",
                "smooth_rotation1_permutation",
                "smooth_full",
            }
        )
        if enabled and not supported:
            raise RuntimeError(
                "QuantVLA deferred Flow Down requires fused product/R1, "
                "A4, and the existing deferred residual wrapper"
            )
        module.quantvla_deferred_flow_down = bool(enabled and supported)
        changed += int(supported)
    return changed


def set_quantvla_cooperative_flow_mlp_boundary(
    model: torch.nn.Module, enabled: bool
) -> int:
    """Fuse the fixed exact Flow GateUp/R1/R2/Pow2-A4 launch boundary."""

    changed = 0
    for module in model.modules():
        if not isinstance(module, PackedW4MLP) or module.down_proj.stage != "flow":
            continue
        supported = bool(
            module.quantvla_fused_flow_product_r1
            and module.quantvla_fused_flow_r1_permute
            and module.quantvla_deferred_flow_down
            and module.down_proj.activation_bits == 4
            and module.down_proj.quantvla_transform_kind == "smooth_full"
            and module.down_proj.logical_k == 4096
            and module.gate_up.channel_layout == "gate_up_interleaved_v1"
        )
        if enabled and module.down_proj.quantvla_transform_kind == "smooth_full" and not supported:
            raise RuntimeError(
                "cooperative Flow MLP boundary requires the accepted fused "
                "product/R1/permutation and deferred A4 Down path"
            )
        module.quantvla_cooperative_flow_mlp_boundary = bool(
            enabled and supported
        )
        changed += int(supported)
    if enabled and changed == 0:
        raise RuntimeError("no supported cooperative QuantVLA Flow MLP boundary")
    return changed


def enable_a16_dense_kv_oracle(model: torch.nn.Module) -> int:
    """Diagnostic cuBLAS K/V oracle; deliberately duplicates only K/V weights."""

    changed = 0
    for module in model.modules():
        if (
            isinstance(module, PackedProjectionGroup)
            and module.channel_layout == "concatenated"
            and len(module.output_splits) == 3
        ):
            module.enable_dense_kv_oracle()
            changed += 1
    return changed


def enable_a16_dense_gateup_oracle(model: torch.nn.Module) -> int:
    """Diagnostic cuBLAS Gate/Up oracle; duplicates Flow MLP input weights."""

    changed = 0
    for module in model.modules():
        if (
            isinstance(module, PackedProjectionGroup)
            and module.linear.stage == "flow"
            and module.channel_layout == "gate_up_interleaved_v1"
        ):
            module.enable_dense_gateup_oracle()
            changed += 1
    return changed


def enable_a16_dense_down_oracle(model: torch.nn.Module) -> int:
    """Diagnostic cuBLAS Down oracle; duplicates Flow MLP output weights."""

    changed = 0
    for module in model.modules():
        if isinstance(module, PackedW4MLP) and module.down_proj.stage == "flow":
            module.enable_dense_down_oracle()
            changed += 1
    return changed


def set_a16_padded_small_m(model: torch.nn.Module, enabled: bool) -> int:
    """Use zero-padded M16 canonical Marlin for fixed M<16 flow linears."""

    changed = 0
    for module in model.modules():
        if isinstance(module, PackedW4Linear):
            module.a16_padded_small_m = bool(enabled)
            if module.stage == "flow":
                required_rows = 15 if enabled else 0
                if module.a16_zero_rows.shape[0] != required_rows:
                    module.a16_zero_rows = torch.zeros(
                        (required_rows, module.logical_k),
                        device=module.packed_weight.device,
                        dtype=torch.bfloat16,
                    )
            changed += 1
    return changed


def set_a16_split_k(model: torch.nn.Module, enabled: bool) -> int:
    """Enable deterministic split-K for the fixed small-M A16 flow shapes."""

    changed = 0
    for module in model.modules():
        if isinstance(module, PackedW4Linear):
            module.a16_split_k = bool(enabled)
            changed += 1
    return changed


def set_a4_flow_splitk_fused_down(
    model: torch.nn.Module,
    enabled: bool,
    *,
    split_count: int = 4,
    kernel_variant: int = 2,
) -> int:
    """Enable exact fused split-K only for fixed M10/K4096 Flow Down."""

    if split_count not in (4, 8):
        raise ValueError("A4 Flow fused split-K count must be 4 or 8")
    if kernel_variant not in (0, 1, 2, 3, 4):
        raise ValueError("A4 Flow fused split-K variant must be in [0,4]")
    if kernel_variant == 4 and split_count != 4:
        raise ValueError("last-CTA fused split-K requires four partitions")
    changed = 0
    for module in model.modules():
        if not isinstance(module, PackedW4Linear):
            continue
        selected = bool(
            enabled
            and module.stage == "flow"
            and module.defer_residual
            and module.logical_k == 4096
            and module.out_features == 1024
        )
        module.a4_flow_splitk_fused = split_count if selected else 0
        module.a4_flow_splitk_variant = kernel_variant if selected else 0
        # Reserve the maximum frozen workspace. Re-selecting split counts
        # before capture never invalidates a previously captured graph pointer.
        required = 8 * 10 * 1024 + 16 if selected else 0
        if module.a4_flow_splitk_workspace.numel() != required:
            module.a4_flow_splitk_workspace = torch.zeros(
                required,
                device=module.packed_weight.device,
                dtype=torch.int32,
            )
        if selected:
            changed += 1
    return changed


def set_a16_narrow_variant(model: torch.nn.Module, variant: int) -> int:
    """Select exact N16(0)/N8(1) compact flow tiles before graph capture."""

    if variant not in (0, 1):
        raise ValueError("A16 narrow variant must be N16(0) or N8(1)")
    changed = 0
    for module in model.modules():
        if not isinstance(module, PackedW4Linear):
            continue
        if module.stage == "flow" and module.out_features == 1024:
            module.a16_narrow_variant = int(variant)
            changed += 1
    return changed


def set_a16_direct_tail_output(model: torch.nn.Module, enabled: bool) -> int:
    """Write aligned A16 main rows and the exact tail into one output tensor."""

    changed = 0
    for module in model.modules():
        if isinstance(module, PackedW4Linear):
            module.a16_direct_tail_output = bool(enabled)
            changed += 1
    return changed


@torch.no_grad()
def precompute_adarms_modulations(
    model: torch.nn.Module, conditions: tuple[torch.Tensor, ...]
) -> tuple[int, int]:
    """Materialize every layer-specific AdaRMS projection for fixed timesteps."""

    module_count = 0
    storage_bytes = 0
    for module in model.modules():
        if isinstance(module, PackedQuantizedRMSNorm) and module.dense is not None:
            module_count += 1
            for condition in conditions:
                storage_bytes += module.precompute_modulation(condition)
            continue
        if not getattr(module, "_dyq_fused_bf16_flow_adarms", False):
            continue
        module_count += 1
        cache = module._dyq_bf16_adarms_cache
        for condition in conditions:
            key = int(condition.data_ptr())
            if key in cache:
                continue
            modulation = module.dense(condition)
            scale, shift, gate = torch.chunk(modulation, 3, dim=-1)
            # The reference AdaRMS returns the residual gate in the input
            # dtype.  Flow always consumes BF16 hidden states, so materialize
            # that exact, model-visible cast once while building the fixed
            # timestep cache.  Leaving ``gate`` in FP32 here caused the CUDA
            # graph to capture 18 tiny FP32->BF16 copy kernels per denoising
            # step (180 launches for the full flow) even though the value is
            # request invariant.
            cached = (
                scale.reshape(-1).contiguous(),
                shift.reshape(-1).contiguous(),
                gate.to(torch.bfloat16).reshape(-1).contiguous(),
            )
            cache[key] = cached
            storage_bytes += sum(
                value.numel() * value.element_size() for value in cached
            )
    return module_count, storage_bytes


def _fused_bf16_flow_adarms_forward(
    module: torch.nn.Module,
    input: torch.Tensor,
    cond: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Exact cached-modulation BF16 AdaRMS for selective attention."""

    original = module._dyq_original_forward
    if (
        cond is None
        or module.dense is None
        or input.dtype != torch.bfloat16
        or input.shape[-1] not in (1024, 2048)
    ):
        return original(input, cond)
    cached = module._dyq_bf16_adarms_cache.get(int(cond.data_ptr()))
    if cached is None:
        # Warmup/capture should only see the ten precomputed conditions.  Keep
        # the fallback correct for diagnostics with a new condition tensor.
        return original(input, cond)
    scale, shift, gate = cached
    prefetched = module._dyq_prefetched_adarms.pop(
        int(input.data_ptr()), None
    )
    if prefetched is not None and prefetched[0] == int(cond.data_ptr()):
        result = prefetched[1]
        result_gate = gate.to(input.dtype).reshape(cond.shape[0], -1)
        if input.ndim == 3:
            result_gate = result_gate.unsqueeze(1)
        return result, result_gate
    matrix = input.reshape(-1, input.shape[-1]).contiguous()
    inverse = torch.empty(matrix.shape[0], device=input.device, dtype=torch.float32)
    output = torch.empty_like(matrix)
    _native().adarms_bf16_out(
        matrix, scale, shift, module.eps, inverse, output
    )
    result = output.reshape(input.shape)
    result_gate = gate.to(input.dtype).reshape(cond.shape[0], -1)
    if input.ndim == 3:
        result_gate = result_gate.unsqueeze(1)
    return result, result_gate


def install_fused_bf16_flow_adarms(model: torch.nn.Module) -> int:
    """Patch only the unquantized action-expert AdaRMS modules.

    QuantVLA intentionally leaves the attention path in BF16.  Those modules
    retain the original weights and dense projection; this patch only hoists
    their timestep-only modulation and dispatches an exact fused CUDA norm.
    """

    changed = 0
    expert = getattr(
        getattr(model, "paligemma_with_expert", None), "gemma_expert", None
    )
    expert_model = getattr(expert, "model", None)
    if expert_model is None:
        return 0
    for module in expert_model.modules():
        if getattr(module, "_dyq_fused_bf16_flow_adarms", False):
            continue
        if (
            module.__class__.__name__ != "GemmaRMSNorm"
            or getattr(module, "dense", None) is None
            or int(getattr(module, "dim", 0)) not in (1024, 2048)
        ):
            continue
        object.__setattr__(module, "_dyq_original_forward", module.forward)
        object.__setattr__(module, "_dyq_bf16_adarms_cache", {})
        object.__setattr__(module, "_dyq_prefetched_adarms", {})
        object.__setattr__(module, "_dyq_fused_bf16_flow_adarms", True)
        module.forward = types.MethodType(_fused_bf16_flow_adarms_forward, module)
        changed += 1
    return changed


def install_fused_flow_down_next_adarms(
    model: torch.nn.Module, *, threads: int = 1024
) -> int:
    """Link each exact A4 Flow Down to the immediately following BF16 AdaRMS.

    The links are consumed only while eager warmup/CUDA-Graph capture resolves
    the deferred residual.  Replays contain one fused native launch and no
    Python dispatch or extra model forward.
    """

    if threads not in (256, 512, 1024):
        raise ValueError("Flow Down/next-AdaRMS threads must be 256/512/1024")
    expert = getattr(
        getattr(model, "paligemma_with_expert", None), "gemma_expert", None
    )
    expert_model = getattr(expert, "model", None)
    layers = getattr(expert_model, "layers", None)
    if layers is None:
        return 0
    changed = 0
    layer_count = len(layers)
    for index, layer in enumerate(layers):
        post_norm = getattr(layer, "post_attention_layernorm", None)
        mlp = getattr(layer, "mlp", None)
        down = getattr(mlp, "down_proj", None)
        next_norm = (
            getattr(layers[index + 1], "input_layernorm", None)
            if index + 1 < layer_count
            else getattr(expert_model, "norm", None)
        )
        supported = bool(
            isinstance(post_norm, PackedQuantizedRMSNorm)
            and isinstance(down, PackedW4Linear)
            and down.stage == "flow"
            and down.activation_bits == 4
            and down.logical_k == 4096
            and down.out_features == 1024
            and down.a4_flow_splitk_fused
            and getattr(next_norm, "_dyq_fused_bf16_flow_adarms", False)
        )
        if not supported:
            continue
        post_norm._dyq_condition_sink = down
        object.__setattr__(down, "_dyq_next_bf16_adarms", next_norm)
        object.__setattr__(down, "_dyq_current_condition_key", None)
        object.__setattr__(down, "_dyq_next_adarms_threads", int(threads))
        changed += 1
    if changed == 0:
        raise RuntimeError(
            "Flow Down/next-AdaRMS fusion found no supported exact boundary"
        )
    return changed
