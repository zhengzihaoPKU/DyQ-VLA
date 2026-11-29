from __future__ import annotations

import torch

from .quantization import pack_int4, unpack_int4

# The QServe and Marlin oracle permutations below are adapted from their
# Apache-2.0 implementations pinned in THIRD_PARTY_NOTICES.md.  They are kept
# out of the production archive format and exist only for fair static-oracle
# comparisons.


def pack_cutlass_column_major(qweight: torch.Tensor) -> torch.Tensor:
    """Canonical shared layout: N rows, packed contiguous K per output channel."""

    if qweight.dtype != torch.int8 or qweight.ndim != 2:
        raise TypeError("qweight must be a rank-2 int8 tensor")
    return pack_int4(qweight)


def unpack_cutlass_column_major(packed: torch.Tensor, logical_k: int) -> torch.Tensor:
    return unpack_int4(packed, logical_k)


def pack_fragment_n64_k64(qweight: torch.Tensor) -> torch.Tensor:
    """Pack W4 as contiguous N64xK64 tiles for cooperative SM80 loads."""

    if qweight.dtype != torch.int8 or qweight.ndim != 2:
        raise TypeError("qweight must be a rank-2 int8 tensor")
    n, k = qweight.shape
    if n % 64 or k % 64:
        raise ValueError("N64xK64 layout requires N and K divisible by 64")
    if qweight.numel() and (int(qweight.min()) < -7 or int(qweight.max()) > 7):
        raise ValueError("symmetric production W4 values must lie in [-7, 7]")
    tiled = (
        qweight.reshape(n // 64, 64, k // 64, 64)
        .permute(0, 2, 1, 3)
        .contiguous()
    )
    return pack_int4(tiled).contiguous()


def unpack_fragment_n64_k64(
    packed: torch.Tensor, logical_n: int, logical_k: int
) -> torch.Tensor:
    expected = (logical_n // 64, logical_k // 64, 64, 32)
    if packed.dtype != torch.uint8 or tuple(packed.shape) != expected:
        raise ValueError(f"invalid N64xK64 packed shape: expected {expected}")
    tiled = unpack_int4(packed, 64)
    return (
        tiled.permute(0, 2, 1, 3)
        .contiguous()
        .reshape(logical_n, logical_k)
    )


def pack_mma_s4_fragment(qweight: torch.Tensor) -> torch.Tensor:
    """Pack W4 in the exact SM80 ``m16n8k64`` B-register order.

    The returned bitstream has shape ``[K/64, N/8, 32, 2]``.  Its last two
    uint32 words are precisely the two B operands consumed by one lane of a
    signed S4 Tensor Core instruction.  Every logical weight occurs once: the
    layout is therefore also a valid one-copy source for register-only S8 and
    BF16 expansion, rather than an A4-only duplicated cache.
    """

    if qweight.dtype != torch.int8 or qweight.ndim != 2:
        raise TypeError("qweight must be a rank-2 int8 tensor")
    n, k = qweight.shape
    if n % 8 or k % 64:
        raise ValueError("MMA-native W4 requires N divisible by 8 and K divisible by 64")
    if qweight.numel() and (int(qweight.min()) < -7 or int(qweight.max()) > 7):
        raise ValueError("symmetric production W4 values must lie in [-7, 7]")

    # Logical B is KxN.  For m16n8k64.row.col.s4, lane = 4*column +
    # k_group and each of its two registers owns eight consecutive K nibbles:
    #   reg0: 8*k_group + [0, 7]
    #   reg1: 8*k_group + 32 + [0, 7].
    tiles = (
        qweight.reshape(n // 8, 8, k // 64, 64)
        .permute(2, 0, 1, 3)
        .contiguous()
    )
    lane = torch.arange(32, device=qweight.device, dtype=torch.long)
    column = lane.div(4, rounding_mode="floor")
    k_group = lane.remainder(4)
    element = torch.arange(8, device=qweight.device, dtype=torch.long)
    k_coord = (
        8 * k_group[:, None, None]
        + 32 * torch.arange(2, device=qweight.device, dtype=torch.long)[None, :, None]
        + element[None, None, :]
    )
    values = tiles[:, :, column[:, None, None], k_coord].to(torch.int64)
    encoded = torch.bitwise_and(values, 0xF)
    shifts = 4 * element
    packed = torch.sum(encoded << shifts[None, None, None, None, :], dim=-1)
    return packed.to(torch.int32).contiguous()


def unpack_mma_s4_fragment(
    packed: torch.Tensor, logical_n: int, logical_k: int
) -> torch.Tensor:
    """Inverse of :func:`pack_mma_s4_fragment` for archive auditing."""

    expected = (logical_k // 64, logical_n // 8, 32, 2)
    if packed.dtype != torch.int32 or tuple(packed.shape) != expected:
        raise ValueError(f"invalid MMA-native W4 shape: expected {expected}")
    if logical_n % 8 or logical_k % 64:
        raise ValueError("MMA-native W4 requires N divisible by 8 and K divisible by 64")

    words = packed.to(torch.int64).unsqueeze(-1)
    shifts = 4 * torch.arange(8, device=packed.device, dtype=torch.int64)
    nibbles = torch.bitwise_and(words >> shifts, 0xF).to(torch.int8)
    signed = torch.where(nibbles >= 8, nibbles - 16, nibbles)

    tiles = torch.empty(
        (logical_k // 64, logical_n // 8, 8, 64),
        device=packed.device,
        dtype=torch.int8,
    )
    lane = torch.arange(32, device=packed.device, dtype=torch.long)
    column = lane.div(4, rounding_mode="floor")
    k_group = lane.remainder(4)
    element = torch.arange(8, device=packed.device, dtype=torch.long)
    k_coord = (
        8 * k_group[:, None, None]
        + 32 * torch.arange(2, device=packed.device, dtype=torch.long)[None, :, None]
        + element[None, None, :]
    )
    tiles[:, :, column[:, None, None], k_coord] = signed
    return (
        tiles.permute(1, 2, 0, 3)
        .contiguous()
        .reshape(logical_n, logical_k)
    )


def pack_cutlass_congruous_w4(
    qweight: torch.Tensor, crosswise: int = 64
) -> torch.Tensor:
    """Pack W4 with CUTLASS's 128-bit TensorOp congruous swizzle.

    This is a one-copy layout tournament candidate.  It is not selected by the
    production manifest until A4/A8/A16 all pass correctness and the frozen
    minimax benchmark.
    """

    if qweight.dtype != torch.int8 or qweight.ndim != 2:
        raise TypeError("qweight must be a rank-2 int8 tensor")
    n, k = qweight.shape
    if crosswise not in (32, 64, 128):
        raise ValueError("crosswise must be 32, 64, or 128")
    if k % 256 or n % 4:
        raise ValueError("congruous W4 requires K divisible by 256 and N divisible by 4")
    if qweight.numel() and (int(qweight.min()) < -7 or int(qweight.max()) > 7):
        raise ValueError("symmetric production W4 values must lie in [-7, 7]")

    elements_per_access = 32
    tile_contiguous = 8
    factor = tile_contiguous * elements_per_access // crosswise
    tile_stride = max(tile_contiguous // factor, 32 // tile_contiguous)
    k_coord = torch.arange(k, device=qweight.device, dtype=torch.int64)[:, None]
    n_coord = torch.arange(n, device=qweight.device, dtype=torch.int64)[None, :]
    vector_contiguous = k_coord // elements_per_access
    vector_strided = n_coord // factor
    tile_contiguous_index = vector_contiguous // (tile_contiguous // factor)
    tile_contiguous_residual = (
        vector_contiguous % (tile_contiguous // factor)
        + (n_coord % factor) * (tile_contiguous // factor)
    )
    tile_strided_residual = vector_strided % tile_stride
    partition_contiguous = tile_contiguous_residual // 4
    partition_strided = tile_strided_residual // 4
    partition_contiguous_residual = tile_contiguous_residual % 4
    partition_strided_residual = tile_strided_residual % 4
    permuted_vector = partition_contiguous_residual ^ (partition_strided_residual % 4)
    permuted_partition = partition_contiguous ^ (partition_strided % 2)
    element_contiguous = (
        tile_contiguous_index * tile_contiguous
        + permuted_partition * 4
        + permuted_vector
    ) * elements_per_access + (k_coord % elements_per_access)
    element_strided = vector_strided
    offsets = element_contiguous + element_strided * k * factor
    storage = torch.empty(n * k, device=qweight.device, dtype=torch.int8)
    storage[offsets.reshape(-1)] = qweight.t().reshape(-1)
    return pack_int4(storage.reshape(n, k)).contiguous()


def unpack_cutlass_congruous_w4(
    packed: torch.Tensor, logical_n: int, logical_k: int, crosswise: int = 64
) -> torch.Tensor:
    if packed.dtype != torch.uint8 or packed.numel() * 2 != logical_n * logical_k:
        raise ValueError("invalid congruous W4 storage")
    # Build the same logical-to-storage map and gather rather than maintaining
    # a separately optimized inverse implementation.
    elements_per_access = 32
    tile_contiguous = 8
    factor = tile_contiguous * elements_per_access // crosswise
    tile_stride = max(tile_contiguous // factor, 32 // tile_contiguous)
    k_coord = torch.arange(logical_k, device=packed.device, dtype=torch.int64)[:, None]
    n_coord = torch.arange(logical_n, device=packed.device, dtype=torch.int64)[None, :]
    vc = k_coord // elements_per_access
    vs = n_coord // factor
    tc = vc // (tile_contiguous // factor)
    tr = vc % (tile_contiguous // factor) + (n_coord % factor) * (tile_contiguous // factor)
    ts = vs % tile_stride
    pc = tr // 4
    ps = ts // 4
    ec = (
        tc * tile_contiguous
        + (pc ^ (ps % 2)) * 4
        + ((tr % 4) ^ (ts % 4))
    ) * elements_per_access + k_coord % elements_per_access
    offsets = ec + vs * logical_k * factor
    storage = unpack_int4(packed.reshape(logical_n, logical_k // 2), logical_k).reshape(-1)
    return storage[offsets.t()].contiguous()


def pack_qserve_oracle(qweight: torch.Tensor) -> torch.Tensor:
    """Pack signed W4 into QServe's tensor-core reordered per-channel layout.

    This layout is an offline A8 oracle only.  It is deliberately kept
    separate from the canonical production pack so its performance can measure
    the cost of the one-copy constraint.
    """

    if qweight.dtype != torch.int8 or qweight.ndim != 2:
        raise TypeError("qweight must be a rank-2 int8 tensor")
    n, k = qweight.shape
    if n % 32 or k % 32:
        raise ValueError("QServe oracle layout requires N and K divisible by 32")
    if qweight.numel() and (int(qweight.min()) < -7 or int(qweight.max()) > 7):
        raise ValueError("symmetric production W4 values must lie in [-7, 7]")
    unsigned = qweight.to(torch.int16).add(8).to(torch.uint8)
    reordered = (
        unsigned.reshape(n // 32, 2, 2, 8, k // 32, 2, 4, 4)
        .permute(0, 4, 3, 6, 1, 5, 2, 7)
        .contiguous()
        .permute(0, 1, 2, 3, 5, 6, 7, 4)
        .contiguous()
    )
    packed = (reordered[..., 1] << 4) | reordered[..., 0]
    return packed.reshape(n, k // 2).contiguous().view(torch.int8)


def unpack_qserve_oracle(packed: torch.Tensor, logical_k: int) -> torch.Tensor:
    if packed.dtype not in (torch.int8, torch.uint8) or packed.ndim != 2:
        raise TypeError("packed must be a rank-2 int8/uint8 tensor")
    n = packed.shape[0]
    if n % 32 or logical_k % 32 or packed.shape[1] * 2 != logical_k:
        raise ValueError("invalid QServe oracle dimensions")
    encoded = packed.view(torch.uint8).reshape(n // 32, logical_k // 32, 8, 4, 2, 2, 4)
    nibbles = torch.stack((encoded & 0xF, encoded >> 4), dim=-1)
    after_first_permute = nibbles.permute(0, 1, 2, 3, 7, 4, 5, 6).contiguous()
    original_axes = after_first_permute.permute(0, 4, 6, 2, 1, 5, 3, 7).contiguous()
    unsigned = original_axes.reshape(n, logical_k).to(torch.int8)
    return unsigned - 8


def _marlin_permutations(device: torch.device | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    permutation: list[int] = []
    for index in range(32):
        local = []
        column = index // 4
        for block in (0, 1):
            for row in (
                2 * (index % 4),
                2 * (index % 4) + 1,
                2 * (index % 4 + 4),
                2 * (index % 4 + 4) + 1,
            ):
                local.append(16 * row + column + 8 * block)
        for offset in range(4):
            permutation.extend(value + 256 * offset for value in local)
    interleave = (0, 2, 4, 6, 1, 3, 5, 7)
    reordered = []
    for start in range(0, len(permutation), 8):
        reordered.extend(permutation[start + offset] for offset in interleave)
    scale_permutation = []
    for index in range(4):
        scale_permutation.extend(2 * index + offset for offset in (0, 1, 8, 9, 16, 17, 24, 25))
    return (
        torch.tensor(reordered, dtype=torch.long, device=device),
        torch.tensor(scale_permutation, dtype=torch.long, device=device),
    )


def pack_marlin_oracle(
    qweight: torch.Tensor, scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack signed per-channel W4 into Marlin's A16 oracle layout."""

    if qweight.dtype != torch.int8 or qweight.ndim != 2:
        raise TypeError("qweight must be a rank-2 int8 tensor")
    n, k = qweight.shape
    if k % 128 or n % 256:
        raise ValueError("Marlin oracle requires K divisible by 128 and N divisible by 256")
    if scale.shape != (n,):
        raise ValueError("Marlin scale must contain one value per output channel")
    if qweight.numel() and (int(qweight.min()) < -7 or int(qweight.max()) > 7):
        raise ValueError("symmetric production W4 values must lie in [-7, 7]")
    permutation, scale_permutation = _marlin_permutations(qweight.device)
    unsigned = qweight.t().int().add(8)
    tiled = (
        unsigned.reshape(k // 16, 16, n // 16, 16)
        .permute(0, 2, 1, 3)
        .contiguous()
        .reshape(k // 16, n * 16)
    )
    tiled = tiled.reshape(-1, permutation.numel())[:, permutation].reshape(tiled.shape)
    packed = torch.zeros((tiled.shape[0], tiled.shape[1] // 8), dtype=torch.int32, device=qweight.device)
    for nibble in range(8):
        packed |= tiled[:, nibble::8] << (4 * nibble)
    packed_scale = (
        scale.reshape(-1, scale_permutation.numel())[:, scale_permutation]
        .reshape(1, n)
        .contiguous()
        .to(torch.float16)
    )
    return packed.contiguous(), packed_scale


def unpack_marlin_oracle(
    packed: torch.Tensor, packed_scale: torch.Tensor, logical_k: int, logical_n: int
) -> tuple[torch.Tensor, torch.Tensor]:
    if packed.dtype != torch.int32 or packed.ndim != 2:
        raise TypeError("Marlin packed weight must be rank-2 int32")
    if logical_k % 128 or logical_n % 256:
        raise ValueError("invalid Marlin logical dimensions")
    if packed.shape != (logical_k // 16, logical_n * 2):
        raise ValueError("Marlin packed storage shape mismatch")
    permutation, scale_permutation = _marlin_permutations(packed.device)
    tiled = torch.empty((packed.shape[0], packed.shape[1] * 8), dtype=torch.int32, device=packed.device)
    for nibble in range(8):
        tiled[:, nibble::8] = torch.bitwise_and(torch.bitwise_right_shift(packed, 4 * nibble), 0xF)
    inverse = torch.empty_like(permutation)
    inverse[permutation] = torch.arange(permutation.numel(), device=packed.device)
    tiled = tiled.reshape(-1, permutation.numel())[:, inverse].reshape(tiled.shape)
    unsigned = (
        tiled.reshape(logical_k // 16, logical_n // 16, 16, 16)
        .permute(0, 2, 1, 3)
        .contiguous()
        .reshape(logical_k, logical_n)
    )
    inverse_scale = torch.empty_like(scale_permutation)
    inverse_scale[scale_permutation] = torch.arange(scale_permutation.numel(), device=packed.device)
    scale = (
        packed_scale.reshape(-1, scale_permutation.numel())[:, inverse_scale]
        .reshape(logical_n)
        .contiguous()
    )
    return (unsigned - 8).to(torch.int8).t().contiguous(), scale
