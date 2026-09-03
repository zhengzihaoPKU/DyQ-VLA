from __future__ import annotations

from dataclasses import dataclass

import torch


W4_QMIN = -7
W4_QMAX = 7


def _require_matrix(tensor: torch.Tensor, name: str) -> None:
    if tensor.ndim != 2:
        raise ValueError(f"{name} must be a rank-2 matrix, got shape={tuple(tensor.shape)}")


def pack_int4(values: torch.Tensor) -> torch.Tensor:
    """Pack signed int4 values along the last dimension, low nibble first.

    Values use two's-complement nibble encoding.  An odd final dimension is
    padded with zero; callers retain the logical K separately.
    """

    if values.dtype != torch.int8:
        raise TypeError(f"values must be torch.int8, got {values.dtype}")
    if values.numel() and (int(values.min()) < -8 or int(values.max()) > 7):
        raise ValueError("int4 values must lie in [-8, 7]")
    logical_k = values.shape[-1]
    if logical_k % 2:
        values = torch.nn.functional.pad(values, (0, 1))
    encoded = values.to(torch.int16).bitwise_and(0xF).to(torch.uint8)
    low = encoded[..., 0::2]
    high = encoded[..., 1::2] << 4
    return (low | high).contiguous()


def unpack_int4(packed: torch.Tensor, logical_k: int) -> torch.Tensor:
    """Unpack low-nibble-first two's-complement int4 values to int8."""

    if packed.dtype != torch.uint8:
        raise TypeError(f"packed must be torch.uint8, got {packed.dtype}")
    if logical_k < 0 or logical_k > packed.shape[-1] * 2:
        raise ValueError(f"invalid logical_k={logical_k} for packed shape={tuple(packed.shape)}")
    low = packed & 0xF
    high = (packed >> 4) & 0xF
    interleaved = torch.stack((low, high), dim=-1).reshape(*packed.shape[:-1], -1)
    signed = interleaved.to(torch.int8)
    signed = torch.where(signed >= 8, signed - 16, signed)
    return signed[..., :logical_k].contiguous()


def pack_int2(values: torch.Tensor) -> torch.Tensor:
    """Pack signed symmetric A2 codes four per byte, low field first.

    The frozen DyQ A2 definition is ternary ``{-1, 0, 1}``.  Two-bit
    two's-complement encoding is used (``-1 -> 0b11``); ``0b10`` is rejected
    by :func:`unpack_int2` when produced by the public packer.
    """

    if values.dtype != torch.int8:
        raise TypeError(f"values must be torch.int8, got {values.dtype}")
    if values.numel() and (int(values.min()) < -1 or int(values.max()) > 1):
        raise ValueError("A2 values must lie in [-1, 1]")
    logical_k = values.shape[-1]
    padding = (-logical_k) % 4
    if padding:
        values = torch.nn.functional.pad(values, (0, padding))
    encoded = values.to(torch.int16).bitwise_and(0x3).to(torch.uint8)
    return (
        encoded[..., 0::4]
        | (encoded[..., 1::4] << 2)
        | (encoded[..., 2::4] << 4)
        | (encoded[..., 3::4] << 6)
    ).contiguous()


def unpack_int2(packed: torch.Tensor, logical_k: int) -> torch.Tensor:
    """Unpack low-field-first two-bit two's-complement A2 codes."""

    if packed.dtype != torch.uint8:
        raise TypeError(f"packed must be torch.uint8, got {packed.dtype}")
    if logical_k < 0 or logical_k > packed.shape[-1] * 4:
        raise ValueError(f"invalid logical_k={logical_k} for packed shape={tuple(packed.shape)}")
    fields = torch.stack(tuple((packed >> shift) & 0x3 for shift in (0, 2, 4, 6)), dim=-1)
    interleaved = fields.reshape(*packed.shape[:-1], -1).to(torch.int8)
    signed = torch.where(interleaved >= 2, interleaved - 4, interleaved)
    return signed[..., :logical_k].contiguous()


@dataclass(frozen=True, slots=True)
class PackedW4:
    data: torch.Tensor
    scale: torch.Tensor
    logical_k: int
    logical_n: int

    def __post_init__(self) -> None:
        if self.data.dtype != torch.uint8 or self.data.ndim != 2:
            raise TypeError("PackedW4.data must be a rank-2 uint8 tensor")
        if self.scale.ndim != 1 or self.scale.shape[0] != self.logical_n:
            raise ValueError("PackedW4.scale must contain one value per output channel")
        if self.data.shape != (self.logical_n, (self.logical_k + 1) // 2):
            raise ValueError("packed storage shape does not match logical dimensions")

    @property
    def storage_bytes(self) -> int:
        return self.data.numel() * self.data.element_size() + self.scale.numel() * self.scale.element_size()

    def integer_weight(self) -> torch.Tensor:
        return unpack_int4(self.data, self.logical_k)

    def dequantized(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return self.integer_weight().to(dtype) * self.scale.to(dtype).unsqueeze(1)


def quantize_weight_w4(weight: torch.Tensor, scale_dtype: torch.dtype = torch.float16) -> PackedW4:
    """Symmetric per-output-channel W4 RTN using the exact Analysis QDQ rule."""

    _require_matrix(weight, "weight")
    work = weight.float()
    scale = work.abs().amax(dim=1).clamp_min(1e-8) / float(W4_QMAX)
    qweight = torch.round(work / scale[:, None]).clamp(W4_QMIN, W4_QMAX).to(torch.int8)
    return PackedW4(
        data=pack_int4(qweight),
        scale=scale.to(scale_dtype),
        logical_k=weight.shape[1],
        logical_n=weight.shape[0],
    )


def quantize_weight_w4_mse(
    weight: torch.Tensor,
    scale_dtype: torch.dtype = torch.float16,
    scale_multipliers: tuple[float, ...] = (2.0, 4.0 / 3.0, 1.0, 0.8, 2.0 / 3.0),
) -> PackedW4:
    """QuantVLA-style per-output W4 scale search with no runtime overhead.

    The candidate grid matches the public QuantVLA implementation's tiny MSE
    search, adapted to this runtime's symmetric ``[-7, 7]`` codebook.  Search
    is row-local and observes only the weight being quantized.
    """

    _require_matrix(weight, "weight")
    if not scale_multipliers or any(value <= 0 for value in scale_multipliers):
        raise ValueError("W4 MSE scale multipliers must be positive")
    work = weight.float()
    base = work.abs().amax(dim=1).clamp_min(1e-8) / float(W4_QMAX)
    best_scale = base
    best_codes = torch.round(work / base[:, None]).clamp(W4_QMIN, W4_QMAX)
    best_mse = torch.mean(torch.square(best_codes * base[:, None] - work), dim=1)
    for multiplier in scale_multipliers:
        scale = base * float(multiplier)
        codes = torch.round(work / scale[:, None]).clamp(W4_QMIN, W4_QMAX)
        mse = torch.mean(torch.square(codes * scale[:, None] - work), dim=1)
        improved = mse < best_mse
        best_mse = torch.where(improved, mse, best_mse)
        best_scale = torch.where(improved, scale, best_scale)
        best_codes = torch.where(improved[:, None], codes, best_codes)
    return PackedW4(
        data=pack_int4(best_codes.to(torch.int8)),
        scale=best_scale.to(scale_dtype),
        logical_k=weight.shape[1],
        logical_n=weight.shape[0],
    )


def nearest_power_of_two_scale(scale: torch.Tensor) -> torch.Tensor:
    """Round a positive FP32 scale to the nearest exact power of two."""

    work = scale.float().clamp_min(torch.finfo(torch.float32).tiny)
    return torch.pow(2.0, torch.round(torch.log2(work)))


def quantize_weight_w4_mse_power_of_two(
    weight: torch.Tensor,
    scale_dtype: torch.dtype = torch.float16,
    exponent_offsets: tuple[int, ...] = (-1, 0, 1, 2),
) -> PackedW4:
    """Per-channel W4 MSE search restricted to exact power-of-two scales.

    This hardware-aligned variant makes ``BF16(code * scale)`` exactly
    linear in every signed W4 code.  It therefore permits an integer dot
    product followed by one scale epilogue without changing the represented
    quantized operands.
    """

    _require_matrix(weight, "weight")
    if not exponent_offsets:
        raise ValueError("power-of-two W4 search requires exponent offsets")
    work = weight.float()
    base = work.abs().amax(dim=1).clamp_min(1e-8) / float(W4_QMAX)
    base_exponent = torch.floor(torch.log2(base))
    best_scale = None
    best_codes = None
    best_mse = None
    for offset in exponent_offsets:
        scale = torch.pow(2.0, base_exponent + int(offset))
        codes = torch.round(work / scale[:, None]).clamp(W4_QMIN, W4_QMAX)
        mse = torch.mean(torch.square(codes * scale[:, None] - work), dim=1)
        if best_mse is None:
            best_scale, best_codes, best_mse = scale, codes, mse
            continue
        improved = mse < best_mse
        best_mse = torch.where(improved, mse, best_mse)
        best_scale = torch.where(improved, scale, best_scale)
        best_codes = torch.where(improved[:, None], codes, best_codes)
    assert best_scale is not None and best_codes is not None
    return PackedW4(
        data=pack_int4(best_codes.to(torch.int8)),
        scale=best_scale.to(scale_dtype),
        logical_k=weight.shape[1],
        logical_n=weight.shape[0],
    )


def quantize_activation_per_token(x: torch.Tensor, bits: int) -> tuple[torch.Tensor, torch.Tensor]:
    _require_matrix(x, "x")
    if bits not in (2, 4, 8):
        raise ValueError(f"integer activation path supports A2/A4/A8, got A{bits}")
    qmax = (1 << (bits - 1)) - 1
    work = x.float()
    scale = work.abs().amax(dim=1).clamp_min(1e-8) / float(qmax)
    qx = torch.round(work / scale[:, None]).clamp(-qmax, qmax).to(torch.int8)
    return qx, scale


def w4ax_linear(
    x: torch.Tensor,
    weight: PackedW4,
    activation_bits: int,
    bias: torch.Tensor | None = None,
    output_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Auditable reference for the three production numerical paths.

    A4/A8 perform integer activation and weight multiplication before applying
    per-token and per-output scales.  A16 is the W4/BF16 weight-only path.
    This function is a numerical oracle, not the performance implementation.
    """

    _require_matrix(x, "x")
    if x.shape[1] != weight.logical_k:
        raise ValueError(f"K mismatch: x={x.shape[1]}, weight={weight.logical_k}")
    if activation_bits not in (2, 4, 8, 16):
        raise ValueError(
            f"activation_bits must be 2, 4, 8, or 16; got {activation_bits}"
        )
    out_dtype = output_dtype or x.dtype
    qweight = weight.integer_weight()
    if activation_bits == 16:
        output = x.float() @ qweight.float().t()
        output = output * weight.scale.float().unsqueeze(0)
    else:
        qx, xscale = quantize_activation_per_token(x, activation_bits)
        if x.device.type == "cpu":
            accumulator = qx.to(torch.int32) @ qweight.to(torch.int32).t()
            output = accumulator.float()
        else:
            # CUDA int32 matmul is not a portable PyTorch reference operation.
            output = qx.float() @ qweight.float().t()
        output = output * xscale.float().unsqueeze(1) * weight.scale.float().unsqueeze(0)
    if bias is not None:
        if bias.shape != (weight.logical_n,):
            raise ValueError("bias shape must equal the output dimension")
        output = output + bias.float().unsqueeze(0)
    return output.to(out_dtype)
