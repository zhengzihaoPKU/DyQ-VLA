#include "cutlass/cutlass.h"
#include "cutlass/gemm/device/gemm_sparse_with_visitor.h"
#include "cutlass/epilogue/threadblock/fusion/visitors.hpp"

// Keep CUTLASS's legacy fusion templates ahead of PyTorch headers to avoid
// unqualified-symbol collisions during two-phase lookup.
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <cuda_bf16.h>

#include <cstdint>
#include <vector>

namespace dyq_w4a2_sparse_internal {

using namespace cute;
using Element = cutlass::int4b_t;
using ElementOutput = cutlass::bfloat16_t;
using ElementAccumulator = std::int32_t;
using ElementCompute = float;
using ThreadblockShape = cutlass::gemm::GemmShape<32, 128, 256>;
using WarpShape = cutlass::gemm::GemmShape<32, 64, 256>;
using InstructionShape = cutlass::gemm::GemmShape<16, 8, 128>;
constexpr int kAlignment = 32;
constexpr int kOutputAlignment = 8;
constexpr int kStages = 3;
constexpr int kEpilogueStages = 1;

using OutputTileThreadMap =
    cutlass::epilogue::threadblock::OutputTileThreadLayout<
        ThreadblockShape, WarpShape, ElementOutput, kOutputAlignment,
        kEpilogueStages>;
using Accum = cutlass::epilogue::threadblock::VisitorAccFetch;
using WeightScale = cutlass::epilogue::threadblock::VisitorRowBroadcast<
    OutputTileThreadMap, float,
    cute::Stride<cute::_0, cute::_1, std::int64_t>>;
using InputScale = cutlass::epilogue::threadblock::VisitorColBroadcast<
    OutputTileThreadMap, float,
    cute::Stride<cute::_1, cute::_0, std::int64_t>>;
using Multiply = cutlass::epilogue::threadblock::VisitorCompute<
    cutlass::multiplies, ElementCompute, ElementCompute,
    cutlass::FloatRoundStyle::round_to_nearest>;
using MultiplyWeight = cutlass::epilogue::threadblock::Sm80EVT<
    Multiply, Accum, WeightScale>;
using MultiplyInput = cutlass::epilogue::threadblock::Sm80EVT<
    Multiply, MultiplyWeight, InputScale>;
using Store = cutlass::epilogue::threadblock::VisitorAuxStore<
    OutputTileThreadMap, ElementOutput,
    cutlass::FloatRoundStyle::round_to_nearest,
    cute::Stride<std::int64_t, cute::_1, std::int64_t>>;
using EVT = cutlass::epilogue::threadblock::Sm80EVT<Store, MultiplyInput>;
using SparseDevice = cutlass::gemm::device::SparseGemmWithVisitor<
    Element, cutlass::layout::RowMajor,
    Element, cutlass::layout::ColumnMajor,
    ElementOutput, cutlass::layout::RowMajor,
    ElementAccumulator, cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm80, ThreadblockShape, WarpShape, InstructionShape,
    EVT, cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
    kStages, kAlignment, kAlignment,
    cutlass::arch::OpMultiplyAddSaturate, kEpilogueStages>;
using ElementE = typename SparseDevice::ElementE;
using LayoutE = typename SparseDevice::LayoutE;

template <typename ThreadblockShape_, typename WarpShape_, int Stages_>
struct SparseScaledKernel {
  using ThreadblockShape = ThreadblockShape_;
  using WarpShape = WarpShape_;
  static constexpr int kStages = Stages_;
  using OutputTileThreadMap =
      cutlass::epilogue::threadblock::OutputTileThreadLayout<
          ThreadblockShape, WarpShape, ElementOutput, kOutputAlignment,
          kEpilogueStages>;
  using Accum = cutlass::epilogue::threadblock::VisitorAccFetch;
  using WeightScale = cutlass::epilogue::threadblock::VisitorRowBroadcast<
      OutputTileThreadMap, float,
      cute::Stride<cute::_0, cute::_1, std::int64_t>>;
  using InputScale = cutlass::epilogue::threadblock::VisitorColBroadcast<
      OutputTileThreadMap, float,
      cute::Stride<cute::_1, cute::_0, std::int64_t>>;
  using Multiply = cutlass::epilogue::threadblock::VisitorCompute<
      cutlass::multiplies, ElementCompute, ElementCompute,
      cutlass::FloatRoundStyle::round_to_nearest>;
  using MultiplyWeight = cutlass::epilogue::threadblock::Sm80EVT<
      Multiply, Accum, WeightScale>;
  using MultiplyInput = cutlass::epilogue::threadblock::Sm80EVT<
      Multiply, MultiplyWeight, InputScale>;
  using Store = cutlass::epilogue::threadblock::VisitorAuxStore<
      OutputTileThreadMap, ElementOutput,
      cutlass::FloatRoundStyle::round_to_nearest,
      cute::Stride<std::int64_t, cute::_1, std::int64_t>>;
  using EVT =
      cutlass::epilogue::threadblock::Sm80EVT<Store, MultiplyInput>;
  using Device = cutlass::gemm::device::SparseGemmWithVisitor<
      Element, cutlass::layout::RowMajor,
      Element, cutlass::layout::ColumnMajor,
      ElementOutput, cutlass::layout::RowMajor,
      ElementAccumulator, cutlass::arch::OpClassTensorOp,
      cutlass::arch::Sm80, ThreadblockShape, WarpShape, InstructionShape,
      EVT, cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
      kStages, kAlignment, kAlignment,
      cutlass::arch::OpMultiplyAddSaturate, kEpilogueStages>;
};

using FlowN64S3 = SparseScaledKernel<
    cutlass::gemm::GemmShape<32, 64, 256>,
    cutlass::gemm::GemmShape<32, 64, 256>, 3>;
using FlowN128S2 = SparseScaledKernel<
    cutlass::gemm::GemmShape<32, 128, 256>,
    cutlass::gemm::GemmShape<32, 64, 256>, 2>;
using FlowN128S4 = SparseScaledKernel<
    cutlass::gemm::GemmShape<32, 128, 256>,
    cutlass::gemm::GemmShape<32, 64, 256>, 4>;
using FlowN256S3 = SparseScaledKernel<
    cutlass::gemm::GemmShape<32, 256, 256>,
    cutlass::gemm::GemmShape<32, 64, 256>, 3>;

using LargeThreadblockShape = cutlass::gemm::GemmShape<128, 128, 256>;
using LargeWarpShape = cutlass::gemm::GemmShape<64, 64, 256>;
using LargeOutputTileThreadMap =
    cutlass::epilogue::threadblock::OutputTileThreadLayout<
        LargeThreadblockShape, LargeWarpShape, ElementOutput,
        kOutputAlignment, kEpilogueStages>;
using LargeAccum = cutlass::epilogue::threadblock::VisitorAccFetch;
using LargeWeightScale = cutlass::epilogue::threadblock::VisitorRowBroadcast<
    LargeOutputTileThreadMap, float,
    cute::Stride<cute::_0, cute::_1, std::int64_t>>;
using LargeInputScale = cutlass::epilogue::threadblock::VisitorColBroadcast<
    LargeOutputTileThreadMap, float,
    cute::Stride<cute::_1, cute::_0, std::int64_t>>;
using LargeMultiply = cutlass::epilogue::threadblock::VisitorCompute<
    cutlass::multiplies, ElementCompute, ElementCompute,
    cutlass::FloatRoundStyle::round_to_nearest>;
using LargeMultiplyWeight = cutlass::epilogue::threadblock::Sm80EVT<
    LargeMultiply, LargeAccum, LargeWeightScale>;
using LargeMultiplyInput = cutlass::epilogue::threadblock::Sm80EVT<
    LargeMultiply, LargeMultiplyWeight, LargeInputScale>;
using LargeStore = cutlass::epilogue::threadblock::VisitorAuxStore<
    LargeOutputTileThreadMap, ElementOutput,
    cutlass::FloatRoundStyle::round_to_nearest,
    cute::Stride<std::int64_t, cute::_1, std::int64_t>>;
using LargeEVT =
    cutlass::epilogue::threadblock::Sm80EVT<LargeStore, LargeMultiplyInput>;
using LargeSparseDevice = cutlass::gemm::device::SparseGemmWithVisitor<
    Element, cutlass::layout::RowMajor,
    Element, cutlass::layout::ColumnMajor,
    ElementOutput, cutlass::layout::RowMajor,
    ElementAccumulator, cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm80, LargeThreadblockShape, LargeWarpShape,
    InstructionShape, LargeEVT,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
    kStages, kAlignment, kAlignment,
    cutlass::arch::OpMultiplyAddSaturate, kEpilogueStages>;

static_assert(sizeof(ElementE) == 4, "SM80 INT4 sparse metadata must be 32-bit");
static_assert(LayoutE::kInterleave == 2,
              "SM80 INT4 metadata expects ColumnMajorInterleaved<2>");
static_assert(SparseDevice::kSparse == 2, "SM80 sparse ratio changed");
static_assert(SparseDevice::kMetaSizeInBits == 2,
              "SM80 INT4 sparse selector must use two bits");

constexpr int kThreads = 256;
constexpr int kMaxColumns = 2048;

__device__ __forceinline__ float exact_rms_inverse_from_cached(
    const __nv_bfloat16* cached, float* reductions,
    int columns, float epsilon) {
  const int reduction_threads = columns == 1024 ? 64 : 32;
  float values[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  if (threadIdx.x < reduction_threads) {
    for (int vector_index = threadIdx.x;
         vector_index * 4 + 3 < columns;
         vector_index += reduction_threads) {
      const int base = vector_index * 4;
#pragma unroll
      for (int index = 0; index < 4; ++index) {
        const float value = __bfloat162float(cached[base + index]);
        values[index] = __fadd_rn(values[index], value * value);
      }
    }
  }
  float sum = values[0];
#pragma unroll
  for (int index = 1; index < 4; ++index) {
    sum = __fadd_rn(sum, values[index]);
  }
  if (threadIdx.x < reduction_threads) {
    reductions[threadIdx.x] = sum;
  }
  __syncthreads();
  if (reduction_threads == 64 && threadIdx.x < 32) {
    sum = __fadd_rn(sum, reductions[threadIdx.x + 32]);
  }
  if (threadIdx.x < 32) {
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
      sum = __fadd_rn(
          sum, __shfl_down_sync(0xffffffffu, sum, offset));
    }
    if (threadIdx.x == 0) {
      const float mean = __fmul_rn(sum, 1.0f / float(columns));
      reductions[0] = rsqrtf(__fadd_rn(mean, epsilon));
    }
  }
  __syncthreads();
  return reductions[0];
}

// One CTA owns one token row.  It reads the BF16 activation once and fuses
// the exact PI0.5 RMS reduction, model-visible BF16 affine boundary, ternary
// quantization, 4:8 selection and CUTLASS metadata reorder.  Padded rows are
// initialized in the same launch so graph capture needs no memset node.
template <typename WeightT>
__device__ __forceinline__ float load_rms_weight(
    const WeightT* weight, int column) {
  return float(weight[column]);
}

template <>
__device__ __forceinline__ float load_rms_weight<__nv_bfloat16>(
    const __nv_bfloat16* weight, int column) {
  return __bfloat162float(weight[column]);
}

template <typename WeightT>
__global__ void rmsnorm_sparse_a2_pack_kernel(
    const __nv_bfloat16* input, const WeightT* weight,
    float epsilon, float* inverse_rms, float* scale,
    std::uint8_t* packed, ElementE* metadata,
    int rows, int columns, int padded_rows, int metadata_rows) {
  const int row = blockIdx.x;
  if (row >= padded_rows) {
    return;
  }
  const bool active_row = row < rows;
  __shared__ __nv_bfloat16 cached[kMaxColumns];
  __shared__ float reductions[kThreads];
  __shared__ std::uint8_t selectors[kMaxColumns / 8];

  for (int column = threadIdx.x; column < columns; column += blockDim.x) {
    cached[column] = active_row
                         ? input[std::int64_t(row) * columns + column]
                         : __float2bfloat16_rn(0.0f);
  }
  __syncthreads();

  float inverse = 0.0f;
  if (active_row) {
    inverse = exact_rms_inverse_from_cached(
        cached, reductions, columns, epsilon);
    if (threadIdx.x == 0) {
      inverse_rms[row] = inverse;
    }
  }

  float local_max = 0.0f;
  for (int column = threadIdx.x; column < columns; column += blockDim.x) {
    if (active_row) {
      const float value = __bfloat162float(cached[column]);
      const float gain = __fadd_rn(
          1.0f, load_rms_weight(weight, column));
      cached[column] = __float2bfloat16_rn(
          __fmul_rn(__fmul_rn(value, inverse), gain));
      local_max = fmaxf(
          local_max, fabsf(__bfloat162float(cached[column])));
    }
  }
  reductions[threadIdx.x] = local_max;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      reductions[threadIdx.x] = fmaxf(
          reductions[threadIdx.x], reductions[threadIdx.x + stride]);
    }
    __syncthreads();
  }
  const float row_scale = active_row
                              ? fmaxf(reductions[0], 1.0e-8f)
                              : 1.0f;
  if (threadIdx.x == 0) {
    scale[row] = row_scale;
  }
  __syncthreads();

  const int groups_per_row = columns / 8;
  for (int group8 = threadIdx.x; group8 < groups_per_row;
       group8 += blockDim.x) {
    int q[8] = {};
    float magnitude[8] = {};
#pragma unroll
    for (int index = 0; index < 8; ++index) {
      if (active_row) {
        const float value = __bfloat162float(cached[group8 * 8 + index]);
        magnitude[index] = fabsf(value);
        q[index] = magnitude[index] > 0.5f * row_scale
                       ? (value < 0.0f ? -1 : 1)
                       : 0;
      }
    }
    float score[4];
#pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
      const int nonzero =
          (q[2 * pair] != 0) + (q[2 * pair + 1] != 0);
      score[pair] = float(nonzero) * 16.0f + magnitude[2 * pair] +
                    magnitude[2 * pair + 1] - float(pair) * 1.0e-7f;
    }
    int first = score[1] > score[0] ? 1 : 0;
    int second = 1 - first;
#pragma unroll
    for (int pair = 2; pair < 4; ++pair) {
      if (score[pair] > score[first]) {
        second = first;
        first = pair;
      } else if (score[pair] > score[second]) {
        second = pair;
      }
    }
    const int low = min(first, second);
    const int high = max(first, second);
    selectors[group8] = std::uint8_t(low | (high << 2));
    const std::uint16_t compressed =
        std::uint16_t(q[2 * low] & 0xf) |
        (std::uint16_t(q[2 * low + 1] & 0xf) << 4) |
        (std::uint16_t(q[2 * high] & 0xf) << 8) |
        (std::uint16_t(q[2 * high + 1] & 0xf) << 12);
    *reinterpret_cast<std::uint16_t*>(
        packed + std::int64_t(row) * (columns / 4) + group8 * 2) =
        compressed;
  }
  __syncthreads();

  const int metadata_columns = columns / 64;
  for (int block64 = threadIdx.x; block64 < metadata_columns;
       block64 += blockDim.x) {
    std::uint32_t word = 0;
#pragma unroll
    for (int group = 0; group < 8; ++group) {
      word |= std::uint32_t(selectors[block64 * 8 + group]) << (4 * group);
    }
    int destination_row =
        row / 16 * 16 + (row % 8) * 2 + (row % 16) / 8;
    int destination_column = block64;
    if (((destination_row & 1) == 0) &&
        ((destination_column & 1) == 1)) {
      ++destination_row;
      --destination_column;
    } else if (((destination_row & 1) == 1) &&
               ((destination_column & 1) == 0)) {
      --destination_row;
      ++destination_column;
    }
    const std::int64_t stride = std::int64_t(metadata_rows) * 2;
    const std::int64_t offset =
        std::int64_t(destination_column / 2) * stride +
        std::int64_t(destination_row) * 2 + destination_column % 2;
    metadata[offset] = ElementE(word);
  }
}

__global__ void row_absmax_kernel(
    const __nv_bfloat16* input, float* scale, int rows, int columns) {
  const int row = blockIdx.x;
  if (row >= rows) {
    return;
  }
  float maximum = 0.0f;
  for (int column = threadIdx.x; column < columns; column += blockDim.x) {
    maximum = fmaxf(
        maximum,
        fabsf(__bfloat162float(input[std::int64_t(row) * columns + column])));
  }
  extern __shared__ float scratch[];
  scratch[threadIdx.x] = maximum;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      scratch[threadIdx.x] =
          fmaxf(scratch[threadIdx.x], scratch[threadIdx.x + stride]);
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    scale[row] = fmaxf(scratch[0], 1.0e-8f);
  }
}

CUTLASS_DEVICE int quantize_ternary(float value, float scale) {
  return max(-1, min(1, __float2int_rn(value / scale)));
}

// One warp processes 64 contiguous activations.  Lanes 0..7 each compress
// one group of eight values into four signed INT4 values.  The selected pair
// indices form one metadata nibble; lane 0 writes all eight nibbles in the
// exact ColumnMajorInterleaved layout consumed by mma.sp.
__global__ void sparse_a2_pack_kernel(
    const __nv_bfloat16* input, float* scale,
    std::uint8_t* packed, ElementE* metadata,
    int rows, int columns, int padded_rows, int metadata_rows) {
  const int lane = threadIdx.x & 31;
  const int warp_in_block = threadIdx.x >> 5;
  const int global_warp = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
  const int blocks_per_row = columns / 64;
  const int row = global_warp / blocks_per_row;
  const int block64 = global_warp - row * blocks_per_row;
  if (row >= padded_rows) {
    return;
  }

  unsigned metadata_nibble = 0;
  if (lane < 16) {
    constexpr unsigned kHalfWarpMask = 0x0000ffffu;
    const int group_in_warp = lane >> 1;
    const int half = lane & 1;
    const int group8 = block64 * 8 + group_in_warp;
    const int base = row * columns + group8 * 8;
    int local_q[4] = {};
    float local_magnitude[4] = {};
    const float threshold = row < rows ? 0.5f * scale[row] : 0.0f;
    CUTLASS_PRAGMA_UNROLL
    for (int index = 0; index < 4; ++index) {
      if (row < rows) {
        const float value =
            __bfloat162float(input[base + 4 * half + index]);
        local_magnitude[index] = fabsf(value);
        local_q[index] = local_magnitude[index] > threshold
                             ? (value < 0.0f ? -1 : 1)
                             : 0;
      }
    }

    float local_score[2];
    CUTLASS_PRAGMA_UNROLL
    for (int pair = 0; pair < 2; ++pair) {
      const int active =
          (local_q[2 * pair] != 0) + (local_q[2 * pair + 1] != 0);
      const int global_pair = 2 * half + pair;
      local_score[pair] =
          float(active) * 16.0f + local_magnitude[2 * pair] +
          local_magnitude[2 * pair + 1] - float(global_pair) * 1.0e-7f;
    }
    const float partner_score0 =
        __shfl_xor_sync(kHalfWarpMask, local_score[0], 1);
    const float partner_score1 =
        __shfl_xor_sync(kHalfWarpMask, local_score[1], 1);
    float score[4];
    score[0] = half == 0 ? local_score[0] : partner_score0;
    score[1] = half == 0 ? local_score[1] : partner_score1;
    score[2] = half == 0 ? partner_score0 : local_score[0];
    score[3] = half == 0 ? partner_score1 : local_score[1];
    int first = score[1] > score[0] ? 1 : 0;
    int second = 1 - first;
    CUTLASS_PRAGMA_UNROLL
    for (int pair = 2; pair < 4; ++pair) {
      if (score[pair] > score[first]) {
        second = first;
        first = pair;
      } else if (score[pair] > score[second]) {
        second = pair;
      }
    }
    const int low = min(first, second);
    const int high = max(first, second);
    int q[8];
    CUTLASS_PRAGMA_UNROLL
    for (int index = 0; index < 4; ++index) {
      const int partner_q =
          __shfl_xor_sync(kHalfWarpMask, local_q[index], 1);
      q[index] = half == 0 ? local_q[index] : partner_q;
      q[index + 4] = half == 0 ? partner_q : local_q[index];
    }
    if (half == 0) {
      metadata_nibble = unsigned(low | (high << 2));
      const std::uint16_t compressed =
          std::uint16_t(q[2 * low] & 0xf) |
          (std::uint16_t(q[2 * low + 1] & 0xf) << 4) |
          (std::uint16_t(q[2 * high] & 0xf) << 8) |
          (std::uint16_t(q[2 * high + 1] & 0xf) << 12);
      *reinterpret_cast<std::uint16_t*>(
          packed + std::int64_t(row) * (columns / 4) + group8 * 2) =
          compressed;
    }
  }

  // Every lane participates in each shuffle named by the full warp mask;
  // lane zero alone commits the gathered selector word.
  std::uint32_t metadata_word = 0;
  CUTLASS_PRAGMA_UNROLL
  for (int group = 0; group < 8; ++group) {
    metadata_word |=
        (__shfl_sync(0xffffffffu, metadata_nibble, 2 * group) & 0xfu)
        << (4 * group);
  }

  if (lane == 0) {
    if (row >= rows && block64 == 0) {
      scale[row] = 1.0f;
    }

    int destination_row =
        row / 16 * 16 + (row % 8) * 2 + (row % 16) / 8;
    int destination_column = block64;
    if (((destination_row & 1) == 0) &&
        ((destination_column & 1) == 1)) {
      ++destination_row;
      --destination_column;
    } else if (((destination_row & 1) == 1) &&
               ((destination_column & 1) == 0)) {
      --destination_row;
      ++destination_column;
    }
    const std::int64_t stride = std::int64_t(metadata_rows) * 2;
    const std::int64_t offset =
        std::int64_t(destination_column / 2) * stride +
        std::int64_t(destination_row) * 2 + destination_column % 2;
    metadata[offset] = ElementE(metadata_word);
  }
}

__global__ void sparse_a2_unpack_kernel(
    const std::uint8_t* packed, const ElementE* metadata,
    std::int8_t* output, int rows, int columns, int metadata_rows) {
  const int group8 = blockIdx.x * blockDim.x + threadIdx.x;
  const int groups_per_row = columns / 8;
  const int row = group8 / groups_per_row;
  if (row >= rows) {
    return;
  }
  const int group_in_row = group8 - row * groups_per_row;
  int metadata_column = group_in_row / 8;
  int destination_row =
      row / 16 * 16 + (row % 8) * 2 + (row % 16) / 8;
  int destination_column = metadata_column;
  if (((destination_row & 1) == 0) && ((destination_column & 1) == 1)) {
    ++destination_row;
    --destination_column;
  } else if (((destination_row & 1) == 1) &&
             ((destination_column & 1) == 0)) {
    --destination_row;
    ++destination_column;
  }
  const std::int64_t stride = std::int64_t(metadata_rows) * 2;
  const std::int64_t offset =
      std::int64_t(destination_column / 2) * stride +
      std::int64_t(destination_row) * 2 + destination_column % 2;
  const std::uint32_t metadata_word =
      static_cast<std::uint32_t>(metadata[offset]);
  const int selector =
      (metadata_word >> (4 * (group_in_row & 7))) & 0xf;
  const int low = selector & 3;
  const int high = selector >> 2;
  const std::uint16_t compressed = *reinterpret_cast<const std::uint16_t*>(
      packed + std::int64_t(row) * (columns / 4) + group_in_row * 2);
  const int output_base = row * columns + group_in_row * 8;
  CUTLASS_PRAGMA_UNROLL
  for (int index = 0; index < 8; ++index) {
    output[output_base + index] = 0;
  }
  auto decode = [](int nibble) {
    return std::int8_t((nibble & 8) ? nibble - 16 : nibble);
  };
  output[output_base + 2 * low] = decode(compressed & 0xf);
  output[output_base + 2 * low + 1] = decode((compressed >> 4) & 0xf);
  output[output_base + 2 * high] = decode((compressed >> 8) & 0xf);
  output[output_base + 2 * high + 1] = decode((compressed >> 12) & 0xf);
}

void validate_quantization_tensors(
    const torch::Tensor& input, const torch::Tensor& packed,
    const torch::Tensor& scale, const torch::Tensor& metadata) {
  TORCH_CHECK(
      input.is_cuda() && input.is_contiguous() &&
          input.scalar_type() == torch::kBFloat16 && input.dim() == 2,
      "sparse A2 input must be contiguous CUDA BF16 [M,K]");
  const auto rows = input.size(0);
  const auto columns = input.size(1);
  const auto padded_rows = (rows + 31) / 32 * 32;
  const auto metadata_rows = padded_rows;
  TORCH_CHECK(columns > 0 && columns % 64 == 0,
              "sparse A2 K must be a positive multiple of 64");
  TORCH_CHECK(
      packed.is_cuda() && packed.is_contiguous() &&
          packed.scalar_type() == torch::kUInt8 &&
          packed.sizes() ==
              torch::IntArrayRef({padded_rows, columns / 4}),
      "invalid sparse A2 packed output");
  TORCH_CHECK(
      scale.is_cuda() && scale.is_contiguous() &&
          scale.scalar_type() == torch::kFloat32 &&
          scale.numel() == padded_rows,
      "invalid sparse A2 scale output");
  TORCH_CHECK(
      metadata.is_cuda() && metadata.is_contiguous() &&
          metadata.scalar_type() == torch::kInt32 &&
          metadata.numel() == metadata_rows * (columns / 64),
      "invalid sparse A2 metadata output");
  TORCH_CHECK(
      input.device() == packed.device() && input.device() == scale.device() &&
          input.device() == metadata.device(),
      "sparse A2 tensors must share one device");
}

template <typename Device, typename Callback>
void launch_sparse_gemm(
    int rows, int columns, int reduction,
    const Element* activation, const Element* weight, ElementE* metadata,
    const float* input_scale, const float* weight_scale,
    ElementOutput* result, int metadata_rows, cudaStream_t stream) {
  typename Callback::Arguments callbacks{
      {
          {
              {},
              {weight_scale, 0.0f,
               {_0{}, _1{}, std::int64_t(columns)}},
              {},
          },
          {input_scale, 0.0f, {_1{}, _0{}, std::int64_t(rows)}},
          {},
      },
      {result,
       {std::int64_t(columns), _1{}, std::int64_t(rows) * columns}},
  };
  const cutlass::layout::RowMajor layout_a(reduction / 2);
  const cutlass::layout::ColumnMajor layout_b(reduction);
  const LayoutE layout_e(
      std::int64_t(metadata_rows) * LayoutE::kInterleave);
  typename Device::Arguments arguments(
      {rows, columns, reduction},
      {activation, layout_a},
      {weight, layout_b},
      {metadata, layout_e},
      callbacks);
  Device operation;
  const auto implementable = operation.can_implement(arguments);
  TORCH_CHECK(
      implementable == cutlass::Status::kSuccess,
      "sparse W4A2 cannot implement M=", rows, " N=", columns,
      " K=", reduction, ": ", cutlassGetStatusString(implementable));
  TORCH_CHECK(operation.get_workspace_size(arguments) == 0,
              "sparse W4A2 unexpectedly requires workspace");
  const auto initialized = operation.initialize(arguments, nullptr, stream);
  TORCH_CHECK(
      initialized == cutlass::Status::kSuccess,
      "sparse W4A2 initialization failed: ",
      cutlassGetStatusString(initialized));
  const auto launched = operation(stream);
  TORCH_CHECK(
      launched == cutlass::Status::kSuccess,
      "sparse W4A2 launch failed: ", cutlassGetStatusString(launched));
}

}  // namespace dyq_w4a2_sparse_internal

using namespace dyq_w4a2_sparse_internal;

void quantize_pack_sparse_int2_out_cuda(
    torch::Tensor input, torch::Tensor packed_input,
    torch::Tensor input_scale, torch::Tensor reordered_metadata) {
  validate_quantization_tensors(
      input, packed_input, input_scale, reordered_metadata);
  const int rows = int(input.size(0));
  const int columns = int(input.size(1));
  const int padded_rows = (rows + 31) / 32 * 32;
  const int metadata_rows = padded_rows;
  c10::cuda::CUDAGuard guard(input.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  row_absmax_kernel<<<rows, kThreads, kThreads * sizeof(float), stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(
          input.data_ptr<at::BFloat16>()),
      input_scale.data_ptr<float>(), rows, columns);
  const int warps = padded_rows * (columns / 64);
  const int threadblocks = (warps * 32 + kThreads - 1) / kThreads;
  sparse_a2_pack_kernel<<<threadblocks, kThreads, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(
          input.data_ptr<at::BFloat16>()),
      input_scale.data_ptr<float>(), packed_input.data_ptr<std::uint8_t>(),
      reinterpret_cast<ElementE*>(reordered_metadata.data_ptr<std::int32_t>()),
      rows, columns, padded_rows, metadata_rows);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void quantize_pack_sparse_int2_m16_out_cuda(
    torch::Tensor input, torch::Tensor packed_input,
    torch::Tensor input_scale, torch::Tensor reordered_metadata) {
  TORCH_CHECK(
      input.is_cuda() && input.is_contiguous() &&
          input.scalar_type() == torch::kBFloat16 && input.dim() == 2 &&
          input.size(0) > 0 && input.size(0) <= 16 &&
          input.size(1) > 0 && input.size(1) % 64 == 0,
      "M16 sparse A2 input must be contiguous CUDA BF16 [1..16,K64]");
  const int rows = int(input.size(0));
  const int columns = int(input.size(1));
  constexpr int padded_rows = 16;
  constexpr int metadata_rows = 16;
  TORCH_CHECK(
      packed_input.is_cuda() && packed_input.is_contiguous() &&
          packed_input.scalar_type() == torch::kUInt8 &&
          packed_input.sizes() ==
              torch::IntArrayRef({padded_rows, columns / 4}),
      "M16 sparse A2 packed output must be UINT8 [16,K/4]");
  TORCH_CHECK(
      input_scale.is_cuda() && input_scale.is_contiguous() &&
          input_scale.scalar_type() == torch::kFloat32 &&
          input_scale.numel() == padded_rows,
      "M16 sparse A2 scale output must be FP32 [16]");
  TORCH_CHECK(
      reordered_metadata.is_cuda() && reordered_metadata.is_contiguous() &&
          reordered_metadata.scalar_type() == torch::kInt32 &&
          reordered_metadata.numel() == metadata_rows * (columns / 64),
      "M16 sparse A2 metadata output must be INT32 [16*K/64]");
  TORCH_CHECK(
      input.device() == packed_input.device() &&
          input.device() == input_scale.device() &&
          input.device() == reordered_metadata.device(),
      "M16 sparse A2 tensors must share one device");
  c10::cuda::CUDAGuard guard(input.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  row_absmax_kernel<<<rows, kThreads, kThreads * sizeof(float), stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(
          input.data_ptr<at::BFloat16>()),
      input_scale.data_ptr<float>(), rows, columns);
  const int warps = padded_rows * (columns / 64);
  const int threadblocks =
      (warps + (kThreads / 32) - 1) / (kThreads / 32);
  sparse_a2_pack_kernel<<<threadblocks, kThreads, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(
          input.data_ptr<at::BFloat16>()),
      input_scale.data_ptr<float>(), packed_input.data_ptr<std::uint8_t>(),
      reinterpret_cast<ElementE*>(
          reordered_metadata.data_ptr<std::int32_t>()),
      rows, columns, padded_rows, metadata_rows);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void rmsnorm_quantize_pack_sparse_int2_out_cuda(
    torch::Tensor input, torch::Tensor weight, double epsilon,
    torch::Tensor inverse_rms, torch::Tensor packed_input,
    torch::Tensor input_scale, torch::Tensor reordered_metadata) {
  validate_quantization_tensors(
      input, packed_input, input_scale, reordered_metadata);
  const int rows = int(input.size(0));
  const int columns = int(input.size(1));
  const int padded_rows = (rows + 31) / 32 * 32;
  const int metadata_rows = padded_rows;
  TORCH_CHECK(
      columns == 1024 || columns == 2048,
      "fused sparse A2 RMSNorm supports PI0.5 K=1024/2048 only");
  TORCH_CHECK(
      weight.is_cuda() && weight.is_contiguous() &&
          (weight.scalar_type() == torch::kBFloat16 ||
           weight.scalar_type() == torch::kFloat32) && weight.dim() == 1 &&
          weight.numel() == columns && weight.device() == input.device(),
      "fused sparse A2 RMSNorm requires one contiguous BF16/FP32 weight per K");
  TORCH_CHECK(
      inverse_rms.is_cuda() && inverse_rms.is_contiguous() &&
          inverse_rms.scalar_type() == torch::kFloat32 &&
          inverse_rms.numel() == rows && inverse_rms.device() == input.device(),
      "fused sparse A2 RMS inverse output must be FP32 [M]");
  TORCH_CHECK(epsilon >= 0.0, "RMSNorm epsilon must be non-negative");
  c10::cuda::CUDAGuard guard(input.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  const auto* input_pointer = reinterpret_cast<const __nv_bfloat16*>(
      input.data_ptr<at::BFloat16>());
  auto* metadata_pointer = reinterpret_cast<ElementE*>(
      reordered_metadata.data_ptr<std::int32_t>());
  if (weight.scalar_type() == torch::kBFloat16) {
    rmsnorm_sparse_a2_pack_kernel<<<padded_rows, kThreads, 0, stream>>>(
        input_pointer,
        reinterpret_cast<const __nv_bfloat16*>(
            weight.data_ptr<at::BFloat16>()),
        static_cast<float>(epsilon), inverse_rms.data_ptr<float>(),
        input_scale.data_ptr<float>(), packed_input.data_ptr<std::uint8_t>(),
        metadata_pointer, rows, columns, padded_rows, metadata_rows);
  } else {
    rmsnorm_sparse_a2_pack_kernel<<<padded_rows, kThreads, 0, stream>>>(
        input_pointer, weight.data_ptr<float>(), static_cast<float>(epsilon),
        inverse_rms.data_ptr<float>(), input_scale.data_ptr<float>(),
        packed_input.data_ptr<std::uint8_t>(), metadata_pointer,
        rows, columns, padded_rows, metadata_rows);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::vector<torch::Tensor> quantize_pack_sparse_int2_cuda(
    torch::Tensor input) {
  TORCH_CHECK(input.dim() == 2, "sparse A2 input must be [M,K]");
  const auto rows = input.size(0);
  const auto columns = input.size(1);
  const auto padded_rows = (rows + 31) / 32 * 32;
  const auto metadata_rows = padded_rows;
  auto packed = torch::empty(
      {padded_rows, columns / 4}, input.options().dtype(torch::kUInt8));
  auto scale = torch::empty(
      {padded_rows}, input.options().dtype(torch::kFloat32));
  auto metadata = torch::empty(
      {metadata_rows * (columns / 64)}, input.options().dtype(torch::kInt32));
  quantize_pack_sparse_int2_out_cuda(input, packed, scale, metadata);
  return {packed, scale, metadata};
}

torch::Tensor unpack_sparse_int2_cuda(
    torch::Tensor packed_input, torch::Tensor reordered_metadata,
    std::int64_t logical_m, std::int64_t logical_k) {
  TORCH_CHECK(
      packed_input.is_cuda() && packed_input.is_contiguous() &&
          packed_input.scalar_type() == torch::kUInt8 &&
          reordered_metadata.is_cuda() && reordered_metadata.is_contiguous() &&
          reordered_metadata.scalar_type() == torch::kInt32,
      "invalid sparse A2 packed tensors");
  TORCH_CHECK(
      logical_m > 0 && logical_k > 0 && logical_k % 64 == 0 &&
          packed_input.sizes() == torch::IntArrayRef(
              {(logical_m + 31) / 32 * 32, logical_k / 4}),
      "invalid sparse A2 logical shape");
  const int metadata_rows = int((logical_m + 31) / 32 * 32);
  TORCH_CHECK(
      reordered_metadata.numel() == metadata_rows * (logical_k / 64),
      "invalid sparse A2 metadata size");
  auto output = torch::empty(
      {logical_m, logical_k}, packed_input.options().dtype(torch::kInt8));
  c10::cuda::CUDAGuard guard(packed_input.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  const int groups = int(logical_m * (logical_k / 8));
  sparse_a2_unpack_kernel<<<(groups + kThreads - 1) / kThreads,
                            kThreads, 0, stream>>>(
      packed_input.data_ptr<std::uint8_t>(),
      reinterpret_cast<const ElementE*>(
          reordered_metadata.data_ptr<std::int32_t>()),
      output.data_ptr<std::int8_t>(), int(logical_m), int(logical_k),
      metadata_rows);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}

torch::Tensor unpack_sparse_int2_m16_cuda(
    torch::Tensor packed_input, torch::Tensor reordered_metadata,
    std::int64_t logical_m, std::int64_t logical_k) {
  TORCH_CHECK(
      logical_m > 0 && logical_m <= 16 && logical_k > 0 && logical_k % 64 == 0,
      "M16 sparse A2 logical shape must be [1..16,K64]");
  TORCH_CHECK(
      packed_input.is_cuda() && packed_input.is_contiguous() &&
          packed_input.scalar_type() == torch::kUInt8 &&
          packed_input.sizes() == torch::IntArrayRef({16, logical_k / 4}),
      "invalid M16 sparse A2 packed carrier");
  TORCH_CHECK(
      reordered_metadata.is_cuda() && reordered_metadata.is_contiguous() &&
          reordered_metadata.scalar_type() == torch::kInt32 &&
          reordered_metadata.numel() == 16 * (logical_k / 64),
      "invalid M16 sparse A2 metadata carrier");
  TORCH_CHECK(
      packed_input.device() == reordered_metadata.device(),
      "M16 sparse A2 carriers must share one device");
  auto output = torch::empty(
      {logical_m, logical_k}, packed_input.options().dtype(torch::kInt8));
  c10::cuda::CUDAGuard guard(packed_input.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  const int groups = int(logical_m * (logical_k / 8));
  sparse_a2_unpack_kernel<<<
      (groups + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
      packed_input.data_ptr<std::uint8_t>(),
      reinterpret_cast<const ElementE*>(
          reordered_metadata.data_ptr<std::int32_t>()),
      output.data_ptr<std::int8_t>(), int(logical_m), int(logical_k), 16);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}

void cutlass_sparse_w4a2_scaled_out_cuda(
    torch::Tensor packed_input, torch::Tensor input_scale,
    torch::Tensor reordered_metadata, torch::Tensor packed_weight,
    torch::Tensor weight_scale, torch::Tensor output,
    std::int64_t logical_k) {
  TORCH_CHECK(
      packed_input.is_cuda() && packed_input.is_contiguous() &&
          packed_input.scalar_type() == torch::kUInt8 &&
          input_scale.is_cuda() && input_scale.is_contiguous() &&
          input_scale.scalar_type() == torch::kFloat32 &&
          reordered_metadata.is_cuda() && reordered_metadata.is_contiguous() &&
          reordered_metadata.scalar_type() == torch::kInt32 &&
          packed_weight.is_cuda() && packed_weight.is_contiguous() &&
          packed_weight.scalar_type() == torch::kUInt8 &&
          weight_scale.is_cuda() && weight_scale.is_contiguous() &&
          weight_scale.scalar_type() == torch::kFloat32 &&
          output.is_cuda() && output.is_contiguous() &&
          output.scalar_type() == torch::kBFloat16,
      "invalid sparse W4A2 tensors");
  const int rows = int(packed_input.size(0));
  const int columns = int(packed_weight.size(0));
  const int reduction = int(logical_k);
  const int padded_rows = (rows + 31) / 32 * 32;
  const int metadata_rows =
      int(reordered_metadata.numel() / (reduction / 64));
  TORCH_CHECK(
      reduction > 0 && reduction % 64 == 0 &&
          packed_input.sizes() ==
              torch::IntArrayRef({rows, reduction / 4}) &&
          packed_weight.size(1) * 2 == reduction &&
          input_scale.numel() == rows && weight_scale.numel() == columns &&
          metadata_rows == padded_rows && metadata_rows % 32 == 0 &&
          reordered_metadata.numel() == metadata_rows * (reduction / 64) &&
          output.sizes() == torch::IntArrayRef({rows, columns}),
      "sparse W4A2 shape mismatch");
  TORCH_CHECK(
      packed_input.device() == input_scale.device() &&
          packed_input.device() == reordered_metadata.device() &&
          packed_input.device() == packed_weight.device() &&
          packed_input.device() == weight_scale.device() &&
          packed_input.device() == output.device(),
      "sparse W4A2 tensors must share one device");

  const auto* activation = reinterpret_cast<const Element*>(
      packed_input.data_ptr<std::uint8_t>());
  const auto* weight = reinterpret_cast<const Element*>(
      packed_weight.data_ptr<std::uint8_t>());
  auto* metadata = reinterpret_cast<ElementE*>(
      reordered_metadata.data_ptr<std::int32_t>());
  auto* result = reinterpret_cast<ElementOutput*>(
      output.data_ptr<at::BFloat16>());
  c10::cuda::CUDAGuard guard(packed_input.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  if (rows >= 128) {
    launch_sparse_gemm<LargeSparseDevice, LargeEVT>(
        rows, columns, reduction, activation, weight, metadata,
        input_scale.data_ptr<float>(), weight_scale.data_ptr<float>(), result,
        metadata_rows, stream);
  } else {
    launch_sparse_gemm<SparseDevice, EVT>(
        rows, columns, reduction, activation, weight, metadata,
        input_scale.data_ptr<float>(), weight_scale.data_ptr<float>(), result,
        metadata_rows, stream);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void cutlass_sparse_w4a2_scaled_variant_out_cuda(
    torch::Tensor packed_input, torch::Tensor input_scale,
    torch::Tensor reordered_metadata, torch::Tensor packed_weight,
    torch::Tensor weight_scale, torch::Tensor output,
    std::int64_t logical_k, std::int64_t variant) {
  TORCH_CHECK(
      variant >= 0 && variant <= 4,
      "sparse W4A2 variant must be in [0,4]");
  TORCH_CHECK(
      packed_input.is_cuda() && packed_input.is_contiguous() &&
          packed_input.scalar_type() == torch::kUInt8 &&
          packed_input.dim() == 2 &&
          input_scale.is_cuda() && input_scale.is_contiguous() &&
          input_scale.scalar_type() == torch::kFloat32 &&
          reordered_metadata.is_cuda() && reordered_metadata.is_contiguous() &&
          reordered_metadata.scalar_type() == torch::kInt32 &&
          packed_weight.is_cuda() && packed_weight.is_contiguous() &&
          packed_weight.scalar_type() == torch::kUInt8 &&
          packed_weight.dim() == 2 &&
          weight_scale.is_cuda() && weight_scale.is_contiguous() &&
          weight_scale.scalar_type() == torch::kFloat32 &&
          output.is_cuda() && output.is_contiguous() &&
          output.scalar_type() == torch::kBFloat16 && output.dim() == 2,
      "invalid sparse W4A2 variant tensors");
  const int rows = int(packed_input.size(0));
  const int columns = int(packed_weight.size(0));
  const int reduction = int(logical_k);
  const int metadata_rows =
      int(reordered_metadata.numel() / (reduction / 64));
  TORCH_CHECK(
      rows % 32 == 0 && reduction > 0 && reduction % 256 == 0 &&
          packed_input.size(1) * 4 == reduction &&
          packed_weight.size(1) * 2 == reduction &&
          input_scale.numel() == rows && weight_scale.numel() == columns &&
          metadata_rows == rows &&
          output.sizes() == torch::IntArrayRef({rows, columns}),
      "sparse W4A2 variant shape mismatch");
  TORCH_CHECK(
      packed_input.device() == input_scale.device() &&
          packed_input.device() == reordered_metadata.device() &&
          packed_input.device() == packed_weight.device() &&
          packed_input.device() == weight_scale.device() &&
          packed_input.device() == output.device(),
      "sparse W4A2 variant tensors must share one device");
  c10::cuda::CUDAGuard guard(packed_input.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  const auto* activation = reinterpret_cast<const Element*>(
      packed_input.data_ptr<std::uint8_t>());
  const auto* weight = reinterpret_cast<const Element*>(
      packed_weight.data_ptr<std::uint8_t>());
  auto* metadata = reinterpret_cast<ElementE*>(
      reordered_metadata.data_ptr<std::int32_t>());
  auto* result = reinterpret_cast<ElementOutput*>(
      output.data_ptr<at::BFloat16>());
  switch (int(variant)) {
    case 0:
      launch_sparse_gemm<SparseDevice, EVT>(
          rows, columns, reduction, activation, weight, metadata,
          input_scale.data_ptr<float>(), weight_scale.data_ptr<float>(), result,
          metadata_rows, stream);
      break;
    case 1:
      launch_sparse_gemm<typename FlowN64S3::Device, typename FlowN64S3::EVT>(
          rows, columns, reduction, activation, weight, metadata,
          input_scale.data_ptr<float>(), weight_scale.data_ptr<float>(), result,
          metadata_rows, stream);
      break;
    case 2:
      launch_sparse_gemm<
          typename FlowN128S2::Device, typename FlowN128S2::EVT>(
          rows, columns, reduction, activation, weight, metadata,
          input_scale.data_ptr<float>(), weight_scale.data_ptr<float>(), result,
          metadata_rows, stream);
      break;
    case 3:
      launch_sparse_gemm<
          typename FlowN128S4::Device, typename FlowN128S4::EVT>(
          rows, columns, reduction, activation, weight, metadata,
          input_scale.data_ptr<float>(), weight_scale.data_ptr<float>(), result,
          metadata_rows, stream);
      break;
    case 4:
      launch_sparse_gemm<
          typename FlowN256S3::Device, typename FlowN256S3::EVT>(
          rows, columns, reduction, activation, weight, metadata,
          input_scale.data_ptr<float>(), weight_scale.data_ptr<float>(), result,
          metadata_rows, stream);
      break;
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
