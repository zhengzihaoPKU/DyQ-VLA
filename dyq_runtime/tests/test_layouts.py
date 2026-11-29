import pytest
import torch

from dyq_runtime import (
    pack_cutlass_column_major,
    pack_fragment_n64_k64,
    pack_marlin_oracle,
    pack_mma_s4_fragment,
    pack_qserve_oracle,
    unpack_marlin_oracle,
    unpack_mma_s4_fragment,
    unpack_fragment_n64_k64,
    unpack_qserve_oracle,
)
from dyq_runtime.quantization import unpack_int4


def test_canonical_layout_is_plain_column_major_b() -> None:
    qweight = torch.randint(-7, 8, (64, 96), dtype=torch.int8)
    packed = pack_cutlass_column_major(qweight)
    assert packed.shape == (64, 48)
    assert torch.equal(unpack_int4(packed, 96), qweight)


def test_fragment_n64_k64_round_trip() -> None:
    weight = torch.randint(-7, 8, (128, 256), dtype=torch.int8)
    packed = pack_fragment_n64_k64(weight)
    restored = unpack_fragment_n64_k64(packed, 128, 256)
    assert packed.shape == (2, 4, 64, 32)
    assert torch.equal(restored, weight)


@pytest.mark.parametrize("n,k", [(8, 64), (256, 1024), (512, 2048)])
def test_mma_s4_fragment_round_trip(n: int, k: int) -> None:
    generator = torch.Generator().manual_seed(31 * n + k)
    weight = torch.randint(-7, 8, (n, k), dtype=torch.int8, generator=generator)
    packed = pack_mma_s4_fragment(weight)
    restored = unpack_mma_s4_fragment(packed, n, k)
    assert packed.shape == (k // 64, n // 8, 32, 2)
    assert packed.numel() * packed.element_size() == weight.numel() // 2
    assert torch.equal(restored, weight)


@pytest.mark.parametrize("n,k", [(32, 32), (64, 96), (128, 1024)])
def test_qserve_oracle_layout_round_trip(n: int, k: int) -> None:
    generator = torch.Generator().manual_seed(n * 1000 + k)
    qweight = torch.randint(-7, 8, (n, k), dtype=torch.int8, generator=generator)
    packed = pack_qserve_oracle(qweight)
    assert packed.shape == (n, k // 2)
    assert torch.equal(unpack_qserve_oracle(packed, k), qweight)


def test_qserve_layout_rejects_unaligned_shape() -> None:
    with pytest.raises(ValueError, match="divisible by 32"):
        pack_qserve_oracle(torch.zeros(31, 32, dtype=torch.int8))


@pytest.mark.parametrize("n,k", [(256, 128), (512, 1024), (2048, 2048)])
def test_marlin_oracle_layout_round_trip(n: int, k: int) -> None:
    generator = torch.Generator().manual_seed(n + k)
    qweight = torch.randint(-7, 8, (n, k), dtype=torch.int8, generator=generator)
    scale = torch.rand(n, dtype=torch.float16, generator=generator)
    packed, packed_scale = pack_marlin_oracle(qweight, scale)
    restored_weight, restored_scale = unpack_marlin_oracle(packed, packed_scale, k, n)
    assert torch.equal(restored_weight, qweight)
    assert torch.equal(restored_scale, scale)

def _s8_a_coordinate(lane: int, element: int, k_offset: int = 0) -> tuple[int, int]:
    group = lane >> 2
    thread = lane & 3
    row = group if element < 4 or 8 <= element < 12 else group + 8
    column = thread * 4 + (element & 3) + (16 if element >= 8 else 0)
    return row, column + k_offset


def _s4_a_coordinate(lane: int, element: int) -> tuple[int, int]:
    group = lane >> 2
    thread = lane & 3
    row = group if element < 8 or 16 <= element < 24 else group + 8
    column = thread * 8 + (element & 7) + (32 if element >= 16 else 0)
    return row, column


def _s8_b_coordinate(lane: int, element: int, k_offset: int = 0) -> tuple[int, int]:
    group = lane >> 2
    thread = lane & 3
    row = thread * 4 + (element & 3) + (16 if element >= 4 else 0)
    return row + k_offset, group


def _s4_b_coordinate(lane: int, element: int) -> tuple[int, int]:
    group = lane >> 2
    thread = lane & 3
    row = thread * 8 + (element & 7) + (32 if element >= 8 else 0)
    return row, group


def test_s8_fragment_compaction_matches_sm80_s4_ptx_mapping() -> None:
    """Audit the register-shuffle map used by the resident-Marlin A4 kernel."""

    for lane in range(32):
        thread = lane & 3
        source0 = (lane & ~3) + 2 * (thread & 1)
        source1 = source0 + 1

        actual_a: list[tuple[int, int]] = []
        for k_offset in (0, 32):
            register_base = 2 * (thread // 2)
            for row_half in range(2):
                register = register_base + row_half
                actual_a.extend(
                    _s8_a_coordinate(source, 4 * register + byte, k_offset)
                    for source in (source0, source1)
                    for byte in range(4)
                )
        # The kernel stores register order row0/row8 for K0, then row0/row8
        # for K32. Each register contributes eight low-to-high nibbles.
        expected_a = [_s4_a_coordinate(lane, element) for element in range(32)]
        assert actual_a == expected_a

        actual_b: list[tuple[int, int]] = []
        source_register = thread // 2
        for k_offset in (0, 32):
            actual_b.extend(
                _s8_b_coordinate(source, 4 * source_register + byte, k_offset)
                for source in (source0, source1)
                for byte in range(4)
            )
        expected_b = [_s4_b_coordinate(lane, element) for element in range(16)]
        assert actual_b == expected_b
