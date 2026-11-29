#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include "cutlass/cutlass.h"
#include "cutlass/device_kernel.h"
#include "cutlass/epilogue/thread/linear_combination_clamp.h"
#include "cutlass/gemm/device/gemm.h"
#include "cutlass/gemm/device/gemm_splitk_parallel.h"

#include <cuda_bf16.h>

#include <cstdint>
#include <type_traits>

namespace {

using Element = cutlass::int4b_t;
using Accumulator = std::int32_t;
using InstructionShape = cutlass::gemm::GemmShape<16, 8, 64>;
using Epilogue = cutlass::epilogue::thread::LinearCombinationClamp<
    Accumulator, 128 / cutlass::sizeof_bits<Accumulator>::value,
    Accumulator, Accumulator>;

using LargeGemm = cutlass::gemm::device::Gemm<
    Element, cutlass::layout::RowMajor,
    Element, cutlass::layout::ColumnMajor,
    Accumulator, cutlass::layout::RowMajor,
    Accumulator, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<128, 128, 256>,
    cutlass::gemm::GemmShape<64, 64, 256>, InstructionShape,
    Epilogue, cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>, 3>;

using SmallGemm = cutlass::gemm::device::Gemm<
    Element, cutlass::layout::RowMajor,
    Element, cutlass::layout::ColumnMajor,
    Accumulator, cutlass::layout::RowMajor,
    Accumulator, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<64, 128, 256>,
    cutlass::gemm::GemmShape<32, 64, 256>, InstructionShape,
    Epilogue, cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>, 3>;

// Flow O/Down expose only eight N=128 tiles. This diagnostic kernel splits
// the long K dimension into independent Tensor Core CTAs, reduces the exact
// INT32 partial sums in a fixed order, and applies the model-visible QDQ,
// gate, and residual rounding points in a final vector epilogue. It owns no
// weights and uses caller-provided static workspace so it remains graph-safe.
using FlowSplitKGemm = cutlass::gemm::device::GemmSplitKParallel<
    Element, cutlass::layout::RowMajor,
    Element, cutlass::layout::ColumnMajor,
    Accumulator, cutlass::layout::RowMajor,
    Accumulator, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<16, 128, 256>,
    cutlass::gemm::GemmShape<16, 64, 256>, InstructionShape,
    Epilogue>;

using FlowSplitKGemmN64W64 = cutlass::gemm::device::GemmSplitKParallel<
    Element, cutlass::layout::RowMajor,
    Element, cutlass::layout::ColumnMajor,
    Accumulator, cutlass::layout::RowMajor,
    Accumulator, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<16, 64, 256>,
    cutlass::gemm::GemmShape<16, 64, 256>, InstructionShape,
    Epilogue>;

using FlowSplitKGemmN64W32 = cutlass::gemm::device::GemmSplitKParallel<
    Element, cutlass::layout::RowMajor,
    Element, cutlass::layout::ColumnMajor,
    Accumulator, cutlass::layout::RowMajor,
    Accumulator, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<16, 64, 256>,
    cutlass::gemm::GemmShape<16, 32, 256>, InstructionShape,
    Epilogue>;

using FlowSplitKGemmN32W32 = cutlass::gemm::device::GemmSplitKParallel<
    Element, cutlass::layout::RowMajor,
    Element, cutlass::layout::ColumnMajor,
    Accumulator, cutlass::layout::RowMajor,
    Accumulator, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<16, 32, 256>,
    cutlass::gemm::GemmShape<16, 32, 256>, InstructionShape,
    Epilogue>;

__global__ void flow_splitk_gated_residual_epilogue_kernel(
    const Accumulator* __restrict__ accumulator,
    const float* __restrict__ input_scale,
    const float* __restrict__ weight_scale,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ residual,
    __nv_bfloat16* __restrict__ output,
    int elements, int columns) {
  for (int index = blockIdx.x * blockDim.x + threadIdx.x;
       index < elements; index += blockDim.x * gridDim.x) {
    const int row = index / columns;
    const int column = index - row * columns;
    const float weighted = __fmul_rn(
        static_cast<float>(accumulator[index]), weight_scale[column]);
    const float dequantized = __fmul_rn(weighted, input_scale[row]);
    const __nv_bfloat16 projected = __float2bfloat16_rn(dequantized);
    const __nv_bfloat16 gated = __float2bfloat16_rn(__fmul_rn(
        __bfloat162float(projected), __bfloat162float(gate[column])));
    output[index] = __float2bfloat16_rn(__fadd_rn(
        __bfloat162float(gated), __bfloat162float(residual[index])));
  }
}

// Reduce the exact INT32 split-K workspace and apply all model-visible QDQ,
// gate, residual, and BF16 rounding points in one kernel.  CUTLASS's stock
// split-K path first writes a dense INT32 destination and then needs a third
// epilogue launch.  This fixed M10/N1024 reduction eliminates that extra
// round-trip without changing integer accumulation order or QDQ semantics.
__global__ void flow_splitk_fused_gated_residual_epilogue_kernel(
    const Accumulator* __restrict__ workspace,
    const float* __restrict__ input_scale,
    const float* __restrict__ weight_scale,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ residual,
    __nv_bfloat16* __restrict__ output,
    int elements, int columns, int partitions) {
  constexpr int kElementsPerThread = 4;
  const int first =
      (blockIdx.x * blockDim.x + threadIdx.x) * kElementsPerThread;
  if (first >= elements) {
    return;
  }
  Accumulator sums[kElementsPerThread] = {};
  CUTLASS_PRAGMA_UNROLL
  for (int partition = 0; partition < partitions; ++partition) {
    const auto* partial = workspace +
        static_cast<std::int64_t>(partition) * elements + first;
    const int4 values = *reinterpret_cast<const int4*>(partial);
    sums[0] += values.x;
    sums[1] += values.y;
    sums[2] += values.z;
    sums[3] += values.w;
  }
  const int row = first / columns;
  const float row_scale = input_scale[row];
  CUTLASS_PRAGMA_UNROLL
  for (int offset = 0; offset < kElementsPerThread; ++offset) {
    const int index = first + offset;
    if (index < elements) {
      const int column = index - row * columns;
      const float weighted = __fmul_rn(
          static_cast<float>(sums[offset]), weight_scale[column]);
      const float dequantized = __fmul_rn(weighted, row_scale);
      const __nv_bfloat16 projected = __float2bfloat16_rn(dequantized);
      const __nv_bfloat16 gated = __float2bfloat16_rn(__fmul_rn(
          __bfloat162float(projected), __bfloat162float(gate[column])));
      output[index] = __float2bfloat16_rn(__fadd_rn(
          __bfloat162float(gated), __bfloat162float(residual[index])));
    }
  }
}

// Fixed PI0.5 Flow Down -> next-layer AdaRMS boundary.  Each CTA owns one
// complete M10/N1024 row, so the exact BF16 gated-residual values can remain
// resident in shared memory for the following ATen-compatible RMS reduction.
// This preserves every model-visible BF16 rounding point while eliminating
// the intermediate activation reload and the next AdaRMS kernel launch.
__device__ __forceinline__ float flow_aten_exact_inverse_k1024(
    const __nv_bfloat16* cached, float* reductions, float epsilon) {
  constexpr int kReductionThreads = 64;
  constexpr int kColumns = 1024;
  float values[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float sum = 0.0f;
  if (threadIdx.x < kReductionThreads) {
    for (int vector_index = threadIdx.x;
         vector_index * 4 + 3 < kColumns;
         vector_index += kReductionThreads) {
      const int base = vector_index * 4;
#pragma unroll
      for (int item = 0; item < 4; ++item) {
        const float value = __bfloat162float(cached[base + item]);
        values[item] = __fadd_rn(values[item], value * value);
      }
    }
    sum = values[0];
#pragma unroll
    for (int item = 1; item < 4; ++item) {
      sum = __fadd_rn(sum, values[item]);
    }
    reductions[threadIdx.x] = sum;
  }
  __syncthreads();
  if (threadIdx.x < 32) {
    sum = __fadd_rn(sum, reductions[threadIdx.x + 32]);
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
      sum = __fadd_rn(
          sum, __shfl_down_sync(0xffffffffu, sum, offset));
    }
    if (threadIdx.x == 0) {
      const float mean = __fmul_rn(sum, 1.0f / 1024.0f);
      reductions[0] = rsqrtf(__fadd_rn(mean, epsilon));
    }
  }
  __syncthreads();
  return reductions[0];
}

template <int Threads>
__global__ void
flow_splitk_gated_residual_next_adarms_epilogue_kernel(
    const Accumulator* __restrict__ workspace,
    const float* __restrict__ input_scale,
    const float* __restrict__ weight_scale,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ residual,
    const float* __restrict__ next_modulation_scale,
    const float* __restrict__ next_modulation_shift,
    __nv_bfloat16* __restrict__ output,
    __nv_bfloat16* __restrict__ next_normalized,
    int partitions, float epsilon) {
  constexpr int kColumns = 1024;
  static_assert(
      Threads == 256 || Threads == 512 || Threads == 1024,
      "Flow Down/next-AdaRMS supports 256/512/1024 threads");
  constexpr int kElementsPerThread = kColumns / Threads;
  const int row = blockIdx.x;
  const int first = kElementsPerThread * threadIdx.x;
  const int row_offset = row * kColumns;
  __shared__ __nv_bfloat16 cached[kColumns];
  __shared__ float reductions[64];
  __nv_bfloat16 visible[kElementsPerThread];
  Accumulator sums[kElementsPerThread] = {};

#pragma unroll
  for (int partition = 0; partition < partitions; ++partition) {
    const auto* partial = workspace +
        static_cast<std::int64_t>(partition) * 10 * kColumns +
        row_offset + first;
    if constexpr (Threads == 256) {
      const int4 packed = *reinterpret_cast<const int4*>(partial);
      sums[0] += packed.x;
      sums[1] += packed.y;
      sums[2] += packed.z;
      sums[3] += packed.w;
    } else if constexpr (Threads == 512) {
      const int2 packed = *reinterpret_cast<const int2*>(partial);
      sums[0] += packed.x;
      sums[1] += packed.y;
    } else {
      sums[0] += *partial;
    }
  }
  const float row_scale = input_scale[row];
#pragma unroll
  for (int item = 0; item < kElementsPerThread; ++item) {
    const int column = first + item;
    const int index = row_offset + column;
    const float weighted = __fmul_rn(
        static_cast<float>(sums[item]), weight_scale[column]);
    const float dequantized = __fmul_rn(weighted, row_scale);
    const __nv_bfloat16 projected = __float2bfloat16_rn(dequantized);
    const __nv_bfloat16 gated = __float2bfloat16_rn(__fmul_rn(
        __bfloat162float(projected), __bfloat162float(gate[column])));
    visible[item] = __float2bfloat16_rn(__fadd_rn(
        __bfloat162float(gated), __bfloat162float(residual[index])));
    output[index] = visible[item];
    cached[column] = visible[item];
  }
  __syncthreads();
  const float inverse =
      flow_aten_exact_inverse_k1024(cached, reductions, epsilon);
#pragma unroll
  for (int item = 0; item < kElementsPerThread; ++item) {
    const int column = first + item;
    const int index = row_offset + column;
    const float normed = __fmul_rn(
        __bfloat162float(visible[item]), inverse);
    const float gain = __fadd_rn(1.0f, next_modulation_scale[column]);
    const float affine = __fmul_rn(normed, gain);
    next_normalized[index] = __float2bfloat16_rn(__fadd_rn(
        affine, next_modulation_shift[column]));
  }
}

// Relaxed-QDQ Oracle: every split is exactly one activation-scale group.
// Integer partials cannot be combined before dequantization because each K
// group owns a different scale. Accumulate scaled partials in fixed FP32
// order, then preserve the production projection/gate/residual BF16 points.
__global__ void flow_splitk_blockscale_gated_residual_epilogue_kernel(
    const Accumulator* __restrict__ workspace,
    const float* __restrict__ block_scale,
    const float* __restrict__ weight_scale,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ residual,
    __nv_bfloat16* __restrict__ output,
    int elements, int columns, int partitions) {
  constexpr int kElementsPerThread = 4;
  const int first =
      (blockIdx.x * blockDim.x + threadIdx.x) * kElementsPerThread;
  if (first >= elements) return;
  const int row = first / columns;
  float sums[kElementsPerThread] = {0.0f, 0.0f, 0.0f, 0.0f};
  CUTLASS_PRAGMA_UNROLL
  for (int partition = 0; partition < 16; ++partition) {
    if (partition < partitions) {
      const auto* partial = workspace +
          static_cast<std::int64_t>(partition) * elements + first;
      const int4 values = *reinterpret_cast<const int4*>(partial);
      const float scale = block_scale[row * partitions + partition];
      sums[0] = __fadd_rn(sums[0], __fmul_rn(float(values.x), scale));
      sums[1] = __fadd_rn(sums[1], __fmul_rn(float(values.y), scale));
      sums[2] = __fadd_rn(sums[2], __fmul_rn(float(values.z), scale));
      sums[3] = __fadd_rn(sums[3], __fmul_rn(float(values.w), scale));
    }
  }
  CUTLASS_PRAGMA_UNROLL
  for (int offset = 0; offset < kElementsPerThread; ++offset) {
    const int index = first + offset;
    if (index < elements) {
      const int column = index - row * columns;
      const float dequantized =
          __fmul_rn(sums[offset], weight_scale[column]);
      const __nv_bfloat16 projected = __float2bfloat16_rn(dequantized);
      const __nv_bfloat16 gated = __float2bfloat16_rn(__fmul_rn(
          __bfloat162float(projected), __bfloat162float(gate[column])));
      output[index] = __float2bfloat16_rn(__fadd_rn(
          __bfloat162float(gated), __bfloat162float(residual[index])));
    }
  }
}

__global__ void flow_splitk_blockscale_epilogue_kernel(
    const Accumulator* __restrict__ workspace,
    const float* __restrict__ block_scale,
    const float* __restrict__ weight_scale,
    __nv_bfloat16* __restrict__ output,
    int elements, int columns, int partitions) {
  constexpr int kElementsPerThread = 4;
  const int first =
      (blockIdx.x * blockDim.x + threadIdx.x) * kElementsPerThread;
  if (first >= elements) return;
  const int row = first / columns;
  float sums[kElementsPerThread] = {0.0f, 0.0f, 0.0f, 0.0f};
  CUTLASS_PRAGMA_UNROLL
  for (int partition = 0; partition < 4; ++partition) {
    if (partition < partitions) {
      const auto* partial = workspace +
          static_cast<std::int64_t>(partition) * elements + first;
      const int4 values = *reinterpret_cast<const int4*>(partial);
      const float scale = block_scale[row * partitions + partition];
      sums[0] = __fadd_rn(sums[0], __fmul_rn(float(values.x), scale));
      sums[1] = __fadd_rn(sums[1], __fmul_rn(float(values.y), scale));
      sums[2] = __fadd_rn(sums[2], __fmul_rn(float(values.z), scale));
      sums[3] = __fadd_rn(sums[3], __fmul_rn(float(values.w), scale));
    }
  }
  CUTLASS_PRAGMA_UNROLL
  for (int offset = 0; offset < kElementsPerThread; ++offset) {
    const int index = first + offset;
    if (index < elements) {
      const int column = index - row * columns;
      output[index] = __float2bfloat16_rn(
          __fmul_rn(sums[offset], weight_scale[column]));
    }
  }
}

// One-launch fixed-shape split-K Down. Each CTA writes the same exact INT32
// partial tile as CUTLASS's stock parallel split-K kernel. A per-N-tile
// completion counter elects the last arriving split; only that CTA reduces
// the completed partials and applies the model-visible QDQ/gate/residual
// epilogue. Unlike a cooperative-grid fusion this never spins and does not
// require all CTAs to be resident at once.
template <typename Gemm>
__global__ void flow_splitk_lastcta_gated_residual_kernel(
    typename Gemm::GemmKernel::Params params,
    const Accumulator* __restrict__ workspace,
    const float* __restrict__ input_scale,
    const float* __restrict__ weight_scale,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ residual,
    __nv_bfloat16* __restrict__ output,
    int* __restrict__ tile_counters, int elements, int columns,
    int partitions) {
  using GemmKernel = typename Gemm::GemmKernel;
  extern __shared__ int shared_storage_base[];
  auto& shared_storage =
      *reinterpret_cast<typename GemmKernel::SharedStorage*>(
          shared_storage_base);
  GemmKernel gemm;
  gemm(params, shared_storage);
  __syncthreads();
  __threadfence();

  // Horizontal split-K maps N tiles to blockIdx.x and partitions to
  // blockIdx.z. Reuse the now-dead CUTLASS shared storage for the election.
  int* is_last = shared_storage_base;
  if (threadIdx.x == 0) {
    *is_last =
        atomicAdd(tile_counters + static_cast<int>(blockIdx.x), 1) ==
        partitions - 1;
  }
  __syncthreads();
  if (!*is_last) {
    return;
  }
  __threadfence();

  constexpr int kTileColumns = Gemm::ThreadblockShape::kN;
  const int first_column = static_cast<int>(blockIdx.x) * kTileColumns;
  const int tile_columns = min(kTileColumns, columns - first_column);
  const int tile_elements = 10 * tile_columns;
  for (int local = static_cast<int>(threadIdx.x); local < tile_elements;
       local += static_cast<int>(blockDim.x)) {
    const int row = local / tile_columns;
    const int column = first_column + local - row * tile_columns;
    const int index = row * columns + column;
    Accumulator sum = 0;
    CUTLASS_PRAGMA_UNROLL
    for (int partition = 0; partition < 4; ++partition) {
      if (partition < partitions) {
        sum += workspace[
            static_cast<std::int64_t>(partition) * elements + index];
      }
    }
    const float weighted =
        __fmul_rn(static_cast<float>(sum), weight_scale[column]);
    const float dequantized = __fmul_rn(weighted, input_scale[row]);
    const __nv_bfloat16 projected = __float2bfloat16_rn(dequantized);
    const __nv_bfloat16 gated = __float2bfloat16_rn(__fmul_rn(
        __bfloat162float(projected), __bfloat162float(gate[column])));
    output[index] = __float2bfloat16_rn(__fadd_rn(
        __bfloat162float(gated), __bfloat162float(residual[index])));
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    atomicExch(tile_counters + static_cast<int>(blockIdx.x), 0);
  }
}

// One-launch block-scale counterpart of the exact per-token last-CTA path.
// The final split for each N64 tile owns the fixed-order FP32 application of
// all K-group scales, eliminating the standalone block-scale epilogue launch.
template <typename Gemm>
__global__ void flow_splitk_blockscale_lastcta_gated_residual_kernel(
    typename Gemm::GemmKernel::Params params,
    const Accumulator* __restrict__ workspace,
    const float* __restrict__ block_scale,
    const float* __restrict__ weight_scale,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ residual,
    __nv_bfloat16* __restrict__ output,
    int* __restrict__ tile_counters, int elements, int columns,
    int partitions) {
  using GemmKernel = typename Gemm::GemmKernel;
  extern __shared__ int shared_storage_base[];
  auto& shared_storage =
      *reinterpret_cast<typename GemmKernel::SharedStorage*>(
          shared_storage_base);
  GemmKernel gemm;
  gemm(params, shared_storage);
  __syncthreads();
  __threadfence();

  int* is_last = shared_storage_base;
  if (threadIdx.x == 0) {
    *is_last =
        atomicAdd(tile_counters + static_cast<int>(blockIdx.x), 1) ==
        partitions - 1;
  }
  __syncthreads();
  if (!*is_last) return;
  __threadfence();

  constexpr int kTileColumns = Gemm::ThreadblockShape::kN;
  const int first_column = static_cast<int>(blockIdx.x) * kTileColumns;
  const int tile_columns = min(kTileColumns, columns - first_column);
  const int tile_elements = 10 * tile_columns;
  for (int local = static_cast<int>(threadIdx.x); local < tile_elements;
       local += static_cast<int>(blockDim.x)) {
    const int row = local / tile_columns;
    const int column = first_column + local - row * tile_columns;
    const int index = row * columns + column;
    float sum = 0.0f;
    CUTLASS_PRAGMA_UNROLL
    for (int partition = 0; partition < 16; ++partition) {
      if (partition < partitions) {
        const float partial = static_cast<float>(workspace[
            static_cast<std::int64_t>(partition) * elements + index]);
        sum = __fadd_rn(
            sum,
            __fmul_rn(
                partial, block_scale[row * partitions + partition]));
      }
    }
    const float dequantized = __fmul_rn(sum, weight_scale[column]);
    const __nv_bfloat16 projected = __float2bfloat16_rn(dequantized);
    const __nv_bfloat16 gated = __float2bfloat16_rn(__fmul_rn(
        __bfloat162float(projected), __bfloat162float(gate[column])));
    output[index] = __float2bfloat16_rn(__fadd_rn(
        __bfloat162float(gated), __bfloat162float(residual[index])));
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    atomicExch(tile_counters + static_cast<int>(blockIdx.x), 0);
  }
}

template <typename Gemm>
void launch_flow_splitk_gemm_only_t(
    const Element* input, const Element* weight, Accumulator* workspace,
    int m, int n, int k, int split_count, cudaStream_t stream) {
  using GemmKernel = typename Gemm::GemmKernel;
  using ThreadblockSwizzle = typename Gemm::ThreadblockSwizzle;
  ThreadblockSwizzle threadblock_swizzle;
  const cutlass::gemm::GemmCoord problem_size(m, n, k);
  const cutlass::gemm::GemmCoord grid_tiled_shape =
      threadblock_swizzle.get_tiled_shape(
          problem_size,
          {Gemm::ThreadblockShape::kM,
           Gemm::ThreadblockShape::kN,
           Gemm::ThreadblockShape::kK},
          split_count);
  cutlass::TensorRef<Element, cutlass::layout::RowMajor> ref_input(
      const_cast<Element*>(input), k);
  cutlass::TensorRef<Element, cutlass::layout::ColumnMajor> ref_weight(
      const_cast<Element*>(weight), k);
  cutlass::TensorRef<Accumulator, cutlass::layout::RowMajor> ref_workspace(
      workspace, n);
  const std::int64_t partition_stride =
      static_cast<std::int64_t>(m) * n;
  typename GemmKernel::Params params(
      problem_size, grid_tiled_shape, ref_input, ref_weight, ref_workspace,
      typename FlowSplitKGemm::ConvertScaledOp::Params(),
      partition_stride);
  const dim3 grid =
      threadblock_swizzle.get_grid_shape(grid_tiled_shape);
  const dim3 block(GemmKernel::kThreadCount, 1, 1);
  const int shared_bytes =
      static_cast<int>(sizeof(typename GemmKernel::SharedStorage));
  if (shared_bytes >= (48 << 10)) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        cutlass::Kernel<GemmKernel>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes));
  }
  cutlass::Kernel<GemmKernel>
      <<<grid, block, shared_bytes, stream>>>(params);
}

void launch_flow_splitk_gemm_only(
    const Element* input, const Element* weight, Accumulator* workspace,
    int m, int n, int k, int split_count, int kernel_variant,
    cudaStream_t stream) {
  switch (kernel_variant) {
    case 0:
      launch_flow_splitk_gemm_only_t<FlowSplitKGemm>(
          input, weight, workspace, m, n, k, split_count, stream);
      break;
    case 1:
      launch_flow_splitk_gemm_only_t<FlowSplitKGemmN64W64>(
          input, weight, workspace, m, n, k, split_count, stream);
      break;
    case 2:
      launch_flow_splitk_gemm_only_t<FlowSplitKGemmN64W32>(
          input, weight, workspace, m, n, k, split_count, stream);
      break;
    case 3:
      launch_flow_splitk_gemm_only_t<FlowSplitKGemmN32W32>(
          input, weight, workspace, m, n, k, split_count, stream);
      break;
    default:
      TORCH_CHECK(
          false, "Flow fused split-K kernel variant must be in [0,3]");
  }
}

template <typename Gemm>
void launch_flow_splitk_lastcta_fused(
    const Element* input, const Element* weight, Accumulator* workspace,
    const float* input_scale, const float* weight_scale,
    const __nv_bfloat16* gate, const __nv_bfloat16* residual,
    __nv_bfloat16* output, int* tile_counters, int m, int n, int k,
    int split_count, cudaStream_t stream) {
  using GemmKernel = typename Gemm::GemmKernel;
  using ThreadblockSwizzle = typename Gemm::ThreadblockSwizzle;
  ThreadblockSwizzle threadblock_swizzle;
  const cutlass::gemm::GemmCoord problem_size(m, n, k);
  const cutlass::gemm::GemmCoord grid_tiled_shape =
      threadblock_swizzle.get_tiled_shape(
          problem_size,
          {Gemm::ThreadblockShape::kM,
           Gemm::ThreadblockShape::kN,
           Gemm::ThreadblockShape::kK},
          split_count);
  cutlass::TensorRef<Element, cutlass::layout::RowMajor> ref_input(
      const_cast<Element*>(input), k);
  cutlass::TensorRef<Element, cutlass::layout::ColumnMajor> ref_weight(
      const_cast<Element*>(weight), k);
  cutlass::TensorRef<Accumulator, cutlass::layout::RowMajor> ref_workspace(
      workspace, n);
  const std::int64_t partition_stride = static_cast<std::int64_t>(m) * n;
  typename GemmKernel::Params params(
      problem_size, grid_tiled_shape, ref_input, ref_weight, ref_workspace,
      typename Gemm::ConvertScaledOp::Params(), partition_stride);
  const dim3 grid = threadblock_swizzle.get_grid_shape(grid_tiled_shape);
  const dim3 block(GemmKernel::kThreadCount, 1, 1);
  const int shared_bytes =
      static_cast<int>(sizeof(typename GemmKernel::SharedStorage));
  auto kernel = flow_splitk_lastcta_gated_residual_kernel<Gemm>;
  if (shared_bytes >= (48 << 10)) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes));
  }
  kernel<<<grid, block, shared_bytes, stream>>>(
      params, workspace, input_scale, weight_scale, gate, residual, output,
      tile_counters, m * n, n, split_count);
}

template <typename Gemm>
void launch_flow_splitk_blockscale_lastcta_fused(
    const Element* input, const Element* weight, Accumulator* workspace,
    const float* block_scale, const float* weight_scale,
    const __nv_bfloat16* gate, const __nv_bfloat16* residual,
    __nv_bfloat16* output, int* tile_counters, int m, int n, int k,
    int split_count, cudaStream_t stream) {
  using GemmKernel = typename Gemm::GemmKernel;
  using ThreadblockSwizzle = typename Gemm::ThreadblockSwizzle;
  ThreadblockSwizzle threadblock_swizzle;
  const cutlass::gemm::GemmCoord problem_size(m, n, k);
  const cutlass::gemm::GemmCoord grid_tiled_shape =
      threadblock_swizzle.get_tiled_shape(
          problem_size,
          {Gemm::ThreadblockShape::kM,
           Gemm::ThreadblockShape::kN,
           Gemm::ThreadblockShape::kK},
          split_count);
  cutlass::TensorRef<Element, cutlass::layout::RowMajor> ref_input(
      const_cast<Element*>(input), k);
  cutlass::TensorRef<Element, cutlass::layout::ColumnMajor> ref_weight(
      const_cast<Element*>(weight), k);
  cutlass::TensorRef<Accumulator, cutlass::layout::RowMajor> ref_workspace(
      workspace, n);
  const std::int64_t partition_stride = static_cast<std::int64_t>(m) * n;
  typename GemmKernel::Params params(
      problem_size, grid_tiled_shape, ref_input, ref_weight, ref_workspace,
      typename Gemm::ConvertScaledOp::Params(), partition_stride);
  const dim3 grid = threadblock_swizzle.get_grid_shape(grid_tiled_shape);
  const dim3 block(GemmKernel::kThreadCount, 1, 1);
  const int shared_bytes =
      static_cast<int>(sizeof(typename GemmKernel::SharedStorage));
  auto kernel = flow_splitk_blockscale_lastcta_gated_residual_kernel<Gemm>;
  if (shared_bytes >= (48 << 10)) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes));
  }
  kernel<<<grid, block, shared_bytes, stream>>>(
      params, workspace, block_scale, weight_scale, gate, residual, output,
      tile_counters, m * n, n, split_count);
}

template <typename Gemm>
void launch_gemm(const torch::Tensor& packed_input,
                 const torch::Tensor& packed_weight,
                 torch::Tensor& output,
                 std::int64_t logical_k,
                 cudaStream_t stream) {
  const int m = static_cast<int>(packed_input.size(0));
  const int n = static_cast<int>(packed_weight.size(0));
  const int k = static_cast<int>(logical_k);
  const Element* input = reinterpret_cast<const Element*>(packed_input.data_ptr<std::uint8_t>());
  const Element* weight = reinterpret_cast<const Element*>(packed_weight.data_ptr<std::uint8_t>());
  auto* result = output.data_ptr<Accumulator>();
  typename Gemm::Arguments arguments(
      {m, n, k},
      {input, k},
      {weight, k},
      {result, n},
      {result, n},
      {1, 0});
  Gemm operation;
  const cutlass::Status implementable = operation.can_implement(arguments);
  TORCH_CHECK(implementable == cutlass::Status::kSuccess,
              "CUTLASS W4A4 cannot implement shape M=", m,
              " N=", n, " K=", k, ": ", cutlassGetStatusString(implementable));
  const std::size_t workspace_size = operation.get_workspace_size(arguments);
  TORCH_CHECK(workspace_size == 0,
              "W4A4 kernel unexpectedly requires runtime workspace: ", workspace_size);
  const cutlass::Status initialized = operation.initialize(arguments, nullptr, stream);
  TORCH_CHECK(initialized == cutlass::Status::kSuccess,
              "CUTLASS W4A4 initialize failed: ", cutlassGetStatusString(initialized));
  const cutlass::Status launched = operation(stream);
  TORCH_CHECK(launched == cutlass::Status::kSuccess,
              "CUTLASS W4A4 launch failed: ", cutlassGetStatusString(launched));
}

}  // namespace

torch::Tensor cutlass_w4a4_gemm_cuda(torch::Tensor packed_input,
                                     torch::Tensor packed_weight,
                                     std::int64_t logical_k) {
  TORCH_CHECK(packed_input.is_cuda() && packed_weight.is_cuda(), "packed tensors must be CUDA");
  TORCH_CHECK(packed_input.is_contiguous() && packed_weight.is_contiguous(), "packed tensors must be contiguous");
  TORCH_CHECK(packed_input.scalar_type() == torch::kUInt8 && packed_weight.scalar_type() == torch::kUInt8,
              "packed tensors must be uint8");
  TORCH_CHECK(packed_input.dim() == 2 && packed_weight.dim() == 2, "packed tensors must be rank 2");
  TORCH_CHECK(logical_k > 0 && logical_k % 64 == 0,
              "SM80 int4 Tensor Core K must be a positive multiple of 64");
  TORCH_CHECK(packed_input.size(1) * 2 == logical_k && packed_weight.size(1) * 2 == logical_k,
              "packed K does not match logical K");
  TORCH_CHECK(packed_input.device() == packed_weight.device(), "packed tensors must share a device");
  c10::cuda::CUDAGuard guard(packed_input.device());
  auto output = torch::empty(
      {packed_input.size(0), packed_weight.size(0)},
      packed_input.options().dtype(torch::kInt32));
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  if (packed_input.size(0) <= 64) {
    launch_gemm<SmallGemm>(packed_input, packed_weight, output, logical_k, stream);
  } else {
    launch_gemm<LargeGemm>(packed_input, packed_weight, output, logical_k, stream);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}

void cutlass_w4a4_splitk_gated_residual_out_cuda(
    torch::Tensor packed_input, torch::Tensor input_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor gate, torch::Tensor residual, torch::Tensor workspace,
    torch::Tensor accumulator, torch::Tensor output,
    std::int64_t logical_k, std::int64_t split_count) {
  TORCH_CHECK(
      packed_input.is_cuda() && input_scale.is_cuda() &&
          packed_weight.is_cuda() && weight_scale.is_cuda() &&
          gate.is_cuda() && residual.is_cuda() && workspace.is_cuda() &&
          accumulator.is_cuda() && output.is_cuda(),
      "split-K W4A4 tensors must be CUDA");
  TORCH_CHECK(
      packed_input.is_contiguous() && input_scale.is_contiguous() &&
          packed_weight.is_contiguous() && weight_scale.is_contiguous() &&
          gate.is_contiguous() && residual.is_contiguous() &&
          workspace.is_contiguous() && accumulator.is_contiguous() &&
          output.is_contiguous(),
      "split-K W4A4 tensors must be contiguous");
  TORCH_CHECK(
      packed_input.scalar_type() == torch::kUInt8 &&
          packed_weight.scalar_type() == torch::kUInt8 &&
          input_scale.scalar_type() == torch::kFloat32 &&
          weight_scale.scalar_type() == torch::kFloat32 &&
          gate.scalar_type() == torch::kBFloat16 &&
          residual.scalar_type() == torch::kBFloat16 &&
          workspace.scalar_type() == torch::kInt32 &&
          accumulator.scalar_type() == torch::kInt32 &&
          output.scalar_type() == torch::kBFloat16,
      "invalid split-K W4A4 dtypes");
  const auto rows = packed_input.size(0);
  const auto columns = packed_weight.size(0);
  TORCH_CHECK(
      rows == 10 && columns == 1024 &&
          (logical_k == 2048 || logical_k == 4096) &&
          packed_input.dim() == 2 &&
          packed_input.size(1) * 2 == logical_k &&
          packed_weight.dim() == 2 &&
          packed_weight.size(1) * 2 == logical_k &&
          input_scale.numel() == rows &&
          weight_scale.numel() == columns &&
          gate.numel() == columns &&
          residual.sizes() == torch::IntArrayRef({rows, columns}) &&
          accumulator.sizes() == residual.sizes() &&
          output.sizes() == residual.sizes(),
      "split-K W4A4 supports only Flow M10 N1024 K2048/4096");
  TORCH_CHECK(
      split_count == 2 || split_count == 4 || split_count == 8,
      "split-K W4A4 count must be 2, 4, or 8");
  TORCH_CHECK(
      (logical_k / 256) % split_count == 0,
      "split-K W4A4 count must divide K/256");
  const auto device = packed_input.device();
  TORCH_CHECK(
      input_scale.device() == device && packed_weight.device() == device &&
          weight_scale.device() == device && gate.device() == device &&
          residual.device() == device && workspace.device() == device &&
          accumulator.device() == device && output.device() == device,
      "split-K W4A4 tensors must share one device");
  c10::cuda::CUDAGuard guard(device);
  const int m = static_cast<int>(rows);
  const int n = static_cast<int>(columns);
  const int k = static_cast<int>(logical_k);
  const auto* input = reinterpret_cast<const Element*>(
      packed_input.data_ptr<std::uint8_t>());
  const auto* weight = reinterpret_cast<const Element*>(
      packed_weight.data_ptr<std::uint8_t>());
  auto* integer_output = accumulator.data_ptr<Accumulator>();
  typename FlowSplitKGemm::Arguments arguments(
      {m, n, k},
      {input, k},
      {weight, k},
      {integer_output, n},
      {integer_output, n},
      {1, 0},
      static_cast<int>(split_count));
  const std::size_t required_workspace =
      FlowSplitKGemm::get_workspace_size(arguments);
  TORCH_CHECK(
      workspace.nbytes() >= required_workspace,
      "split-K W4A4 workspace too small: need ", required_workspace,
      " bytes, got ", workspace.nbytes());
  FlowSplitKGemm operation;
  const cutlass::Status implementable = operation.can_implement(arguments);
  TORCH_CHECK(
      implementable == cutlass::Status::kSuccess,
      "split-K W4A4 cannot implement shape M=", m, " N=", n,
      " K=", k, ": ", cutlassGetStatusString(implementable));
  const auto stream = c10::cuda::getCurrentCUDAStream();
  const cutlass::Status initialized = operation.initialize(
      arguments, workspace.data_ptr<Accumulator>());
  TORCH_CHECK(
      initialized == cutlass::Status::kSuccess,
      "split-K W4A4 initialize failed: ",
      cutlassGetStatusString(initialized));
  const cutlass::Status launched = operation(stream);
  TORCH_CHECK(
      launched == cutlass::Status::kSuccess,
      "split-K W4A4 launch failed: ", cutlassGetStatusString(launched));
  const int elements = m * n;
  constexpr int threads = 256;
  const int blocks = (elements + threads - 1) / threads;
  flow_splitk_gated_residual_epilogue_kernel<<<blocks, threads, 0, stream>>>(
      integer_output, input_scale.data_ptr<float>(),
      weight_scale.data_ptr<float>(),
      reinterpret_cast<const __nv_bfloat16*>(
          gate.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(
          residual.data_ptr<at::BFloat16>()),
      reinterpret_cast<__nv_bfloat16*>(output.data_ptr<at::BFloat16>()),
      elements, n);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void cutlass_w4a4_splitk_fused_gated_residual_variant_out_cuda(
    torch::Tensor packed_input, torch::Tensor input_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor gate, torch::Tensor residual, torch::Tensor workspace,
    torch::Tensor output, std::int64_t logical_k,
    std::int64_t split_count, std::int64_t kernel_variant) {
  TORCH_CHECK(
      packed_input.is_cuda() && input_scale.is_cuda() &&
          packed_weight.is_cuda() && weight_scale.is_cuda() &&
          gate.is_cuda() && residual.is_cuda() && workspace.is_cuda() &&
          output.is_cuda(),
      "fused split-K W4A4 tensors must be CUDA");
  TORCH_CHECK(
      packed_input.is_contiguous() && input_scale.is_contiguous() &&
          packed_weight.is_contiguous() && weight_scale.is_contiguous() &&
          gate.is_contiguous() && residual.is_contiguous() &&
          workspace.is_contiguous() && output.is_contiguous(),
      "fused split-K W4A4 tensors must be contiguous");
  TORCH_CHECK(
      packed_input.scalar_type() == torch::kUInt8 &&
          packed_weight.scalar_type() == torch::kUInt8 &&
          input_scale.scalar_type() == torch::kFloat32 &&
          weight_scale.scalar_type() == torch::kFloat32 &&
          gate.scalar_type() == torch::kBFloat16 &&
          residual.scalar_type() == torch::kBFloat16 &&
          workspace.scalar_type() == torch::kInt32 &&
          output.scalar_type() == torch::kBFloat16,
      "invalid fused split-K W4A4 dtypes");
  constexpr int kRows = 10;
  constexpr int kColumns = 1024;
  TORCH_CHECK(
      packed_input.sizes() ==
              torch::IntArrayRef({kRows, logical_k / 2}) &&
          packed_weight.sizes() ==
              torch::IntArrayRef({kColumns, logical_k / 2}) &&
          input_scale.numel() == kRows &&
          weight_scale.numel() == kColumns &&
          gate.numel() == kColumns &&
          residual.sizes() == torch::IntArrayRef({kRows, kColumns}) &&
          output.sizes() == residual.sizes() &&
          (logical_k == 2048 || logical_k == 4096),
      "fused split-K W4A4 supports only Flow M10 N1024 K2048/4096");
  TORCH_CHECK(
      split_count == 2 || split_count == 4 || split_count == 8,
      "fused split-K W4A4 count must be 2, 4, or 8");
  TORCH_CHECK(
      (logical_k / 256) % split_count == 0,
      "fused split-K W4A4 count must divide K/256");
  TORCH_CHECK(
      kernel_variant >= 0 && kernel_variant <= 4,
      "fused split-K W4A4 kernel variant must be in [0,4]");
  constexpr int kElements = kRows * kColumns;
  const std::int64_t required_workspace =
      split_count * kElements + (kernel_variant == 4 ? 16 : 0);
  TORCH_CHECK(
      workspace.numel() >= required_workspace,
      "fused split-K W4A4 workspace is too small");
  const auto device = packed_input.device();
  TORCH_CHECK(
      input_scale.device() == device && packed_weight.device() == device &&
          weight_scale.device() == device && gate.device() == device &&
          residual.device() == device && workspace.device() == device &&
          output.device() == device,
      "fused split-K W4A4 tensors must share one device");
  c10::cuda::CUDAGuard guard(device);
  const auto* input = reinterpret_cast<const Element*>(
      packed_input.data_ptr<std::uint8_t>());
  const auto* weight = reinterpret_cast<const Element*>(
      packed_weight.data_ptr<std::uint8_t>());
  auto* integer_workspace = workspace.data_ptr<Accumulator>();
  const auto stream = c10::cuda::getCurrentCUDAStream();
  if (kernel_variant == 4) {
    TORCH_CHECK(
        split_count == 4,
        "last-CTA fused split-K currently requires four partitions");
    auto* tile_counters = integer_workspace + split_count * kElements;
    launch_flow_splitk_lastcta_fused<FlowSplitKGemmN64W32>(
        input, weight, integer_workspace, input_scale.data_ptr<float>(),
        weight_scale.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16*>(
            gate.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(
            residual.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(output.data_ptr<at::BFloat16>()),
        tile_counters, kRows, kColumns, static_cast<int>(logical_k),
        static_cast<int>(split_count), stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
  launch_flow_splitk_gemm_only(
      input, weight, integer_workspace, kRows, kColumns,
      static_cast<int>(logical_k), static_cast<int>(split_count),
      static_cast<int>(kernel_variant), stream);
  constexpr int kThreads = 256;
  constexpr int kValuesPerThread = 4;
  constexpr int kBlocks =
      (kElements + kThreads * kValuesPerThread - 1) /
      (kThreads * kValuesPerThread);
  flow_splitk_fused_gated_residual_epilogue_kernel
      <<<kBlocks, kThreads, 0, stream>>>(
          integer_workspace, input_scale.data_ptr<float>(),
          weight_scale.data_ptr<float>(),
          reinterpret_cast<const __nv_bfloat16*>(
              gate.data_ptr<at::BFloat16>()),
          reinterpret_cast<const __nv_bfloat16*>(
              residual.data_ptr<at::BFloat16>()),
          reinterpret_cast<__nv_bfloat16*>(
              output.data_ptr<at::BFloat16>()),
          kElements, kColumns, static_cast<int>(split_count));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void cutlass_w4a4_splitk_fused_gated_residual_out_cuda(
    torch::Tensor packed_input, torch::Tensor input_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor gate, torch::Tensor residual, torch::Tensor workspace,
    torch::Tensor output, std::int64_t logical_k,
    std::int64_t split_count) {
  cutlass_w4a4_splitk_fused_gated_residual_variant_out_cuda(
      packed_input, input_scale, packed_weight, weight_scale, gate, residual,
      workspace, output, logical_k, split_count, 0);
}

void cutlass_w4a4_splitk_gated_residual_next_adarms_variant_out_cuda(
    torch::Tensor packed_input, torch::Tensor input_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor gate, torch::Tensor residual, torch::Tensor workspace,
    torch::Tensor next_modulation_scale,
    torch::Tensor next_modulation_shift, torch::Tensor output,
    torch::Tensor next_normalized, double epsilon, std::int64_t logical_k,
    std::int64_t split_count, std::int64_t kernel_variant,
    std::int64_t adarms_threads) {
  TORCH_CHECK(
      packed_input.is_cuda() && input_scale.is_cuda() &&
          packed_weight.is_cuda() && weight_scale.is_cuda() &&
          gate.is_cuda() && residual.is_cuda() && workspace.is_cuda() &&
          next_modulation_scale.is_cuda() &&
          next_modulation_shift.is_cuda() && output.is_cuda() &&
          next_normalized.is_cuda(),
      "fused Flow Down/next-AdaRMS tensors must be CUDA");
  TORCH_CHECK(
      packed_input.is_contiguous() && input_scale.is_contiguous() &&
          packed_weight.is_contiguous() && weight_scale.is_contiguous() &&
          gate.is_contiguous() && residual.is_contiguous() &&
          workspace.is_contiguous() && next_modulation_scale.is_contiguous() &&
          next_modulation_shift.is_contiguous() && output.is_contiguous() &&
          next_normalized.is_contiguous(),
      "fused Flow Down/next-AdaRMS tensors must be contiguous");
  TORCH_CHECK(
      packed_input.scalar_type() == torch::kUInt8 &&
          packed_weight.scalar_type() == torch::kUInt8 &&
          input_scale.scalar_type() == torch::kFloat32 &&
          weight_scale.scalar_type() == torch::kFloat32 &&
          gate.scalar_type() == torch::kBFloat16 &&
          residual.scalar_type() == torch::kBFloat16 &&
          workspace.scalar_type() == torch::kInt32 &&
          next_modulation_scale.scalar_type() == torch::kFloat32 &&
          next_modulation_shift.scalar_type() == torch::kFloat32 &&
          output.scalar_type() == torch::kBFloat16 &&
          next_normalized.scalar_type() == torch::kBFloat16,
      "invalid fused Flow Down/next-AdaRMS dtypes");
  constexpr int kRows = 10;
  constexpr int kColumns = 1024;
  constexpr int kElements = kRows * kColumns;
  TORCH_CHECK(
      packed_input.sizes() ==
              torch::IntArrayRef({kRows, logical_k / 2}) &&
          packed_weight.sizes() ==
              torch::IntArrayRef({kColumns, logical_k / 2}) &&
          input_scale.numel() == kRows && weight_scale.numel() == kColumns &&
          gate.numel() == kColumns &&
          residual.sizes() == torch::IntArrayRef({kRows, kColumns}) &&
          next_modulation_scale.numel() == kColumns &&
          next_modulation_shift.numel() == kColumns &&
          output.sizes() == residual.sizes() &&
          next_normalized.sizes() == residual.sizes() && logical_k == 4096,
      "fused Flow Down/next-AdaRMS requires M10 N1024 K4096");
  TORCH_CHECK(
      split_count == 2 || split_count == 4 || split_count == 8,
      "fused Flow Down/next-AdaRMS split count must be 2, 4, or 8");
  TORCH_CHECK(
      kernel_variant >= 0 && kernel_variant <= 3,
      "fused Flow Down/next-AdaRMS variant must be in [0,3]");
  TORCH_CHECK(
      adarms_threads == 256 || adarms_threads == 512 ||
          adarms_threads == 1024,
      "fused Flow Down/next-AdaRMS threads must be 256/512/1024");
  TORCH_CHECK(
      workspace.numel() >= split_count * kElements,
      "fused Flow Down/next-AdaRMS workspace is too small");
  const auto device = packed_input.device();
  TORCH_CHECK(
      input_scale.device() == device && packed_weight.device() == device &&
          weight_scale.device() == device && gate.device() == device &&
          residual.device() == device && workspace.device() == device &&
          next_modulation_scale.device() == device &&
          next_modulation_shift.device() == device &&
          output.device() == device && next_normalized.device() == device,
      "fused Flow Down/next-AdaRMS tensors must share one device");
  c10::cuda::CUDAGuard guard(device);
  const auto* input = reinterpret_cast<const Element*>(
      packed_input.data_ptr<std::uint8_t>());
  const auto* weight = reinterpret_cast<const Element*>(
      packed_weight.data_ptr<std::uint8_t>());
  auto* integer_workspace = workspace.data_ptr<Accumulator>();
  const auto stream = c10::cuda::getCurrentCUDAStream();
  launch_flow_splitk_gemm_only(
      input, weight, integer_workspace, kRows, kColumns,
      static_cast<int>(logical_k), static_cast<int>(split_count),
      static_cast<int>(kernel_variant), stream);
  auto launch_epilogue = [&](auto thread_tag) {
    constexpr int kThreads = decltype(thread_tag)::value;
    flow_splitk_gated_residual_next_adarms_epilogue_kernel<kThreads>
        <<<kRows, kThreads, 0, stream>>>(
          integer_workspace, input_scale.data_ptr<float>(),
          weight_scale.data_ptr<float>(),
          reinterpret_cast<const __nv_bfloat16*>(
              gate.data_ptr<at::BFloat16>()),
          reinterpret_cast<const __nv_bfloat16*>(
              residual.data_ptr<at::BFloat16>()),
          next_modulation_scale.data_ptr<float>(),
          next_modulation_shift.data_ptr<float>(),
          reinterpret_cast<__nv_bfloat16*>(
              output.data_ptr<at::BFloat16>()),
          reinterpret_cast<__nv_bfloat16*>(
              next_normalized.data_ptr<at::BFloat16>()),
          static_cast<int>(split_count), static_cast<float>(epsilon));
  };
  if (adarms_threads == 256) {
    launch_epilogue(std::integral_constant<int, 256>{});
  } else if (adarms_threads == 512) {
    launch_epilogue(std::integral_constant<int, 512>{});
  } else {
    launch_epilogue(std::integral_constant<int, 1024>{});
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void cutlass_w4a4_blockscale_gated_residual_out_cuda(
    torch::Tensor packed_input, torch::Tensor block_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor gate, torch::Tensor residual, torch::Tensor workspace,
    torch::Tensor output, std::int64_t logical_k,
    std::int64_t group_size, std::int64_t kernel_variant) {
  TORCH_CHECK(
      packed_input.is_cuda() && block_scale.is_cuda() &&
          packed_weight.is_cuda() && weight_scale.is_cuda() &&
          gate.is_cuda() && residual.is_cuda() && workspace.is_cuda() &&
          output.is_cuda(),
      "block-scale W4A4 tensors must be CUDA");
  TORCH_CHECK(
      packed_input.is_contiguous() && block_scale.is_contiguous() &&
          packed_weight.is_contiguous() && weight_scale.is_contiguous() &&
          gate.is_contiguous() && residual.is_contiguous() &&
          workspace.is_contiguous() && output.is_contiguous(),
      "block-scale W4A4 tensors must be contiguous");
  TORCH_CHECK(
      packed_input.scalar_type() == torch::kUInt8 &&
          block_scale.scalar_type() == torch::kFloat32 &&
          packed_weight.scalar_type() == torch::kUInt8 &&
          weight_scale.scalar_type() == torch::kFloat32 &&
          gate.scalar_type() == torch::kBFloat16 &&
          residual.scalar_type() == torch::kBFloat16 &&
          workspace.scalar_type() == torch::kInt32 &&
          output.scalar_type() == torch::kBFloat16,
      "invalid block-scale W4A4 dtypes");
  constexpr int kRows = 10;
  constexpr int kColumns = 1024;
  TORCH_CHECK(
      (logical_k == 2048 || logical_k == 4096) &&
          (group_size == 256 || group_size == 512) &&
          logical_k % group_size == 0,
      "block-scale Flow W4A4 supports K2048/K4096 and G256/G512");
  const int partitions = static_cast<int>(logical_k / group_size);
  TORCH_CHECK(
      packed_input.sizes() ==
              torch::IntArrayRef({kRows, logical_k / 2}) &&
          block_scale.sizes() ==
              torch::IntArrayRef({kRows, partitions}) &&
          packed_weight.sizes() ==
              torch::IntArrayRef({kColumns, logical_k / 2}) &&
          weight_scale.numel() == kColumns && gate.numel() == kColumns &&
          residual.sizes() == torch::IntArrayRef({kRows, kColumns}) &&
          output.sizes() == residual.sizes(),
      "block-scale Flow W4A4 shape mismatch");
  TORCH_CHECK(kernel_variant >= 0 && kernel_variant <= 4,
              "block-scale split-K variant must be in [0,4]");
  constexpr int kElements = kRows * kColumns;
  constexpr int kCounterCount = kColumns / 64;
  TORCH_CHECK(
      workspace.numel() >=
          static_cast<std::int64_t>(partitions) * kElements +
              (kernel_variant == 4 ? kCounterCount : 0),
      "block-scale split-K workspace is too small");
  const auto device = packed_input.device();
  TORCH_CHECK(
      block_scale.device() == device && packed_weight.device() == device &&
          weight_scale.device() == device && gate.device() == device &&
          residual.device() == device && workspace.device() == device &&
          output.device() == device,
      "block-scale W4A4 tensors must share one device");
  c10::cuda::CUDAGuard guard(device);
  const auto stream = c10::cuda::getCurrentCUDAStream();
  const auto* input = reinterpret_cast<const Element*>(
      packed_input.data_ptr<std::uint8_t>());
  const auto* weight = reinterpret_cast<const Element*>(
      packed_weight.data_ptr<std::uint8_t>());
  auto* integer_workspace = workspace.data_ptr<Accumulator>();
  if (kernel_variant == 4) {
    auto* tile_counters = integer_workspace +
        static_cast<std::int64_t>(partitions) * kElements;
    launch_flow_splitk_blockscale_lastcta_fused<FlowSplitKGemmN64W32>(
        input, weight, integer_workspace, block_scale.data_ptr<float>(),
        weight_scale.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16*>(
            gate.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(
            residual.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(
            output.data_ptr<at::BFloat16>()),
        tile_counters, kRows, kColumns, static_cast<int>(logical_k),
        partitions, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
  launch_flow_splitk_gemm_only(
      input, weight, integer_workspace, kRows, kColumns,
      static_cast<int>(logical_k), partitions,
      static_cast<int>(kernel_variant), stream);
  constexpr int kThreads = 256;
  constexpr int kValuesPerThread = 4;
  constexpr int kBlocks =
      (kElements + kThreads * kValuesPerThread - 1) /
      (kThreads * kValuesPerThread);
  flow_splitk_blockscale_gated_residual_epilogue_kernel
      <<<kBlocks, kThreads, 0, stream>>>(
          integer_workspace, block_scale.data_ptr<float>(),
          weight_scale.data_ptr<float>(),
          reinterpret_cast<const __nv_bfloat16*>(
              gate.data_ptr<at::BFloat16>()),
          reinterpret_cast<const __nv_bfloat16*>(
              residual.data_ptr<at::BFloat16>()),
          reinterpret_cast<__nv_bfloat16*>(
              output.data_ptr<at::BFloat16>()),
          kElements, kColumns, partitions);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void cutlass_w4a4_blockscale_scaled_out_cuda(
    torch::Tensor packed_input, torch::Tensor block_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor workspace, torch::Tensor output,
    std::int64_t logical_k, std::int64_t group_size,
    std::int64_t kernel_variant) {
  TORCH_CHECK(
      packed_input.is_cuda() && block_scale.is_cuda() &&
          packed_weight.is_cuda() && weight_scale.is_cuda() &&
          workspace.is_cuda() && output.is_cuda(),
      "plain block-scale W4A4 tensors must be CUDA");
  TORCH_CHECK(
      packed_input.is_contiguous() && block_scale.is_contiguous() &&
          packed_weight.is_contiguous() && weight_scale.is_contiguous() &&
          workspace.is_contiguous() && output.is_contiguous(),
      "plain block-scale W4A4 tensors must be contiguous");
  TORCH_CHECK(
      packed_input.scalar_type() == torch::kUInt8 &&
          block_scale.scalar_type() == torch::kFloat32 &&
          packed_weight.scalar_type() == torch::kUInt8 &&
          weight_scale.scalar_type() == torch::kFloat32 &&
          workspace.scalar_type() == torch::kInt32 &&
          output.scalar_type() == torch::kBFloat16,
      "invalid plain block-scale W4A4 dtypes");
  constexpr int kRows = 10;
  TORCH_CHECK(logical_k == 1024 &&
                  (group_size == 256 || group_size == 512),
              "plain block-scale Flow W4A4 supports K1024 G256/G512");
  const int partitions = static_cast<int>(logical_k / group_size);
  const int columns = static_cast<int>(packed_weight.size(0));
  TORCH_CHECK(columns == 2560 || columns == 8192,
              "plain block-scale Flow W4A4 supports QKV/GateUp N");
  TORCH_CHECK(
      packed_input.sizes() == torch::IntArrayRef({kRows, logical_k / 2}) &&
          block_scale.sizes() == torch::IntArrayRef({kRows, partitions}) &&
          packed_weight.sizes() ==
              torch::IntArrayRef({columns, logical_k / 2}) &&
          weight_scale.numel() == columns &&
          output.sizes() == torch::IntArrayRef({kRows, columns}),
      "plain block-scale Flow W4A4 shape mismatch");
  TORCH_CHECK(kernel_variant >= 0 && kernel_variant <= 3,
              "plain block-scale split-K variant must be in [0,3]");
  const int elements = kRows * columns;
  TORCH_CHECK(
      workspace.numel() >= static_cast<std::int64_t>(partitions) * elements,
      "plain block-scale split-K workspace is too small");
  const auto device = packed_input.device();
  TORCH_CHECK(
      block_scale.device() == device && packed_weight.device() == device &&
          weight_scale.device() == device && workspace.device() == device &&
          output.device() == device,
      "plain block-scale tensors must share one device");
  c10::cuda::CUDAGuard guard(device);
  const auto stream = c10::cuda::getCurrentCUDAStream();
  auto* integer_workspace = workspace.data_ptr<Accumulator>();
  launch_flow_splitk_gemm_only(
      reinterpret_cast<const Element*>(
          packed_input.data_ptr<std::uint8_t>()),
      reinterpret_cast<const Element*>(
          packed_weight.data_ptr<std::uint8_t>()),
      integer_workspace, kRows, columns, static_cast<int>(logical_k),
      partitions, static_cast<int>(kernel_variant), stream);
  constexpr int kThreads = 256;
  constexpr int kValuesPerThread = 4;
  const int blocks =
      (elements + kThreads * kValuesPerThread - 1) /
      (kThreads * kValuesPerThread);
  flow_splitk_blockscale_epilogue_kernel<<<blocks, kThreads, 0, stream>>>(
      integer_workspace, block_scale.data_ptr<float>(),
      weight_scale.data_ptr<float>(),
      reinterpret_cast<__nv_bfloat16*>(output.data_ptr<at::BFloat16>()),
      elements, columns, partitions);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
