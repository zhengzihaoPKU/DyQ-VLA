#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <mma.h>

#include <cstdint>

namespace {

constexpr int kThreads = 256;
constexpr int kSingleReadMaxColumns = 2048;
constexpr int kWarpSize = 32;
constexpr int kWarps = kThreads / kWarpSize;
constexpr int kDuQuantBlock = 32;
constexpr int kDuQuantTile = 16;
constexpr int kDuQuantWarps = 2;
constexpr int kAdaRmsR1BlocksPerCta = 8;
constexpr int kAdaRmsR1Threads = 256;

__global__ void rms_inverse_kernel(
    const __nv_bfloat16* input, float* inverse_rms,
    std::int64_t rows, std::int64_t columns, float epsilon,
    bool output_mean) {
  // Match ATen's contiguous FP32 mean reduction for K>128 exactly.  The
  // reference first materializes BF16->FP32 square, then Reduce.cuh uses
  // input_vec_size=4, one warp per output, four independent accumulators,
  // and ascending shfl-down offsets. BF16 squares are exactly representable
  // in FP32, so computing them at load time preserves the same inputs.
  const std::int64_t row = blockIdx.x * blockDim.y + threadIdx.y;
  const bool active = row < rows;
  const int lane = threadIdx.x;
  __shared__ float partial[512];
  float values[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (std::int64_t vector_index = lane;
       active && vector_index * 4 + 3 < columns;
       vector_index += blockDim.x) {
    const std::int64_t base = row * columns + vector_index * 4;
#pragma unroll
    for (int index = 0; index < 4; ++index) {
      const float value = __bfloat162float(input[base + index]);
      values[index] += value * value;
    }
  }
  float sum = values[0];
#pragma unroll
  for (int index = 1; index < 4; ++index) sum += values[index];
  if (blockDim.x > 32) {
    const int shared_index = threadIdx.y * blockDim.x + threadIdx.x;
    partial[shared_index] = sum;
    __syncthreads();
    if (threadIdx.x < 32) {
      sum += partial[shared_index + 32];
      partial[shared_index] = sum;
    }
    __syncthreads();
  }
#pragma unroll
  for (int offset = 1; offset < 32; offset <<= 1) {
    sum += __shfl_down_sync(0xffffffffu, sum, offset);
  }
  if (active && lane == 0) {
    // ATen materializes mean before the following add+rsqrt pointwise op.
    // Prevent nvcc from contracting across that visible FP32 boundary.
    const float mean = __fmul_rn(
        sum, 1.0f / static_cast<float>(columns));
    if (output_mean) {
      inverse_rms[row] = mean;
    } else {
      const float shifted = __fadd_rn(mean, epsilon);
      inverse_rms[row] = rsqrtf(shifted);
    }
  }
}

__device__ __forceinline__ float block_max_warp_reduce_256(
    float value, float* warp_maxima) {
  for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
    value = fmaxf(value, __shfl_down_sync(0xffffffffu, value, offset));
  }
  const int lane = threadIdx.x & (kWarpSize - 1);
  const int warp = threadIdx.x / kWarpSize;
  if (lane == 0) warp_maxima[warp] = value;
  __syncthreads();
  if (warp == 0) {
    float result = lane < kWarps ? warp_maxima[lane] : 0.0f;
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
      result = fmaxf(
          result, __shfl_down_sync(0xffffffffu, result, offset));
    }
    if (lane == 0) warp_maxima[0] = result;
  }
  __syncthreads();
  return warp_maxima[0];
}

__device__ __forceinline__ float normalized_bf16_value(
    const __nv_bfloat16* input, const __nv_bfloat16* weight,
    std::int64_t index, std::int64_t column, float inverse_rms) {
  const float value = __bfloat162float(input[index]);
  const float gain = 1.0f + __bfloat162float(weight[column]);
  // OpenPI performs RMSNorm in FP32 and converts the normalized activation
  // back to its original BF16 dtype before activation quantization.
  return __bfloat162float(__float2bfloat16_rn(value * inverse_rms * gain));
}

__device__ __forceinline__ float adarms_normalized_bf16_value(
    const __nv_bfloat16* input, const __nv_bfloat16* modulation_scale,
    const __nv_bfloat16* modulation_shift, std::int64_t index,
    std::int64_t column, float inverse_rms) {
  const float value = __bfloat162float(input[index]);
  const float scale = __bfloat162float(modulation_scale[column]);
  const float shift = __bfloat162float(modulation_shift[column]);
  // OpenPI computes normalization and AdaRMS affine modulation in FP32, then
  // converts the result back to the input BF16 dtype before the next Linear.
  return __bfloat162float(__float2bfloat16_rn(
      value * inverse_rms * (1.0f + scale) + shift));
}

template <int QMax>
__global__ void rmsnorm_statistics_kernel(
    const __nv_bfloat16* input, const __nv_bfloat16* weight,
    float* inverse_rms, float* quant_scale,
    std::int64_t rows, std::int64_t columns, float epsilon) {
  const std::int64_t row = blockIdx.x;
  float local_sum = 0.0f;
  for (std::int64_t column = threadIdx.x; column < columns; column += blockDim.x) {
    const float value = __bfloat162float(input[row * columns + column]);
    local_sum += value * value;
  }
  __shared__ float values[kThreads];
  values[threadIdx.x] = local_sum;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) values[threadIdx.x] += values[threadIdx.x + stride];
    __syncthreads();
  }
  const float inverse = rsqrtf(values[0] / static_cast<float>(columns) + epsilon);
  if (threadIdx.x == 0) inverse_rms[row] = inverse;
  __syncthreads();

  float local_max = 0.0f;
  for (std::int64_t column = threadIdx.x; column < columns; column += blockDim.x) {
    const float normalized = normalized_bf16_value(
        input, weight, row * columns + column, column, inverse);
    local_max = fmaxf(local_max, fabsf(normalized));
  }
  values[threadIdx.x] = local_max;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) values[threadIdx.x] = fmaxf(values[threadIdx.x], values[threadIdx.x + stride]);
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    quant_scale[row] = __fdividef(fmaxf(values[0], 1.0e-8f), static_cast<float>(QMax));
  }
}

__global__ void rmsnorm_bf16_row_kernel(
    const __nv_bfloat16* input, const __nv_bfloat16* weight,
    float* inverse_rms, __nv_bfloat16* output,
    std::int64_t rows, std::int64_t columns, float epsilon) {
  const std::int64_t row = blockIdx.x;
  float local_sum = 0.0f;
  for (std::int64_t column = threadIdx.x; column < columns; column += blockDim.x) {
    const float value = __bfloat162float(input[row * columns + column]);
    local_sum += value * value;
  }
  __shared__ float values[kThreads];
  values[threadIdx.x] = local_sum;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) values[threadIdx.x] += values[threadIdx.x + stride];
    __syncthreads();
  }
  const float inverse = rsqrtf(values[0] / static_cast<float>(columns) + epsilon);
  if (threadIdx.x == 0) inverse_rms[row] = inverse;
  __syncthreads();
  for (std::int64_t column = threadIdx.x; column < columns; column += blockDim.x) {
    const std::int64_t index = row * columns + column;
    output[index] = __float2bfloat16_rn(normalized_bf16_value(
        input, weight, index, column, inverse));
  }
}

__global__ void rmsnorm_pack_int4_kernel(
    const __nv_bfloat16* input, const __nv_bfloat16* weight,
    const float* inverse_rms, const float* scale, std::uint8_t* packed,
    std::int64_t columns, std::int64_t packed_columns) {
  const std::int64_t row = blockIdx.x;
  const float inverse = inverse_rms[row];
  const float row_scale = scale[row];
  for (std::int64_t packed_column = threadIdx.x; packed_column < packed_columns; packed_column += blockDim.x) {
    const std::int64_t first = 2 * packed_column;
    const float low_value = normalized_bf16_value(
        input, weight, row * columns + first, first, inverse) / row_scale;
    const int low = max(-7, min(7, __float2int_rn(low_value)));
    int high = 0;
    if (first + 1 < columns) {
      const float high_value = normalized_bf16_value(
          input, weight, row * columns + first + 1, first + 1, inverse) / row_scale;
      high = max(-7, min(7, __float2int_rn(high_value)));
    }
    packed[row * packed_columns + packed_column] =
        (static_cast<std::uint8_t>(low) & 0xF) |
        ((static_cast<std::uint8_t>(high) & 0xF) << 4);
  }
}

__global__ void rmsnorm_quantize_int8_kernel(
    const __nv_bfloat16* input, const __nv_bfloat16* weight,
    const float* inverse_rms, const float* float_scale,
    std::int8_t* output, __half* half_scale, __half* scaled_sum,
    std::int64_t columns) {
  const std::int64_t row = blockIdx.x;
  const float inverse = inverse_rms[row];
  const float scale = float_scale[row];
  int local_sum = 0;
  for (std::int64_t column = threadIdx.x; column < columns; column += blockDim.x) {
    const float value = normalized_bf16_value(
        input, weight, row * columns + column, column, inverse) / scale;
    const int quantized = max(-127, min(127, __float2int_rn(value)));
    output[row * columns + column] = static_cast<std::int8_t>(quantized);
    local_sum += quantized;
  }
  __shared__ int sums[kThreads];
  sums[threadIdx.x] = local_sum;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) sums[threadIdx.x] += sums[threadIdx.x + stride];
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    half_scale[row] = __float2half_rn(scale);
    scaled_sum[row] = __float2half_rn(static_cast<float>(sums[0]) * scale);
  }
}

template <typename ParameterT>
__device__ __forceinline__ float load_norm_parameter(
    const ParameterT* values, std::int64_t column) {
  return static_cast<float>(values[column]);
}

template <>
__device__ __forceinline__ float load_norm_parameter<__nv_bfloat16>(
    const __nv_bfloat16* values, std::int64_t column) {
  return __bfloat162float(values[column]);
}

// The production single-read Norm kernels launch one CTA per token row.  The
// RMS reduction below deliberately reproduces ATen's summation tree, but the
// following absmax has no floating-point accumulation order to preserve.
// Reduce it in two shuffle levels instead of paying log2(Threads) full-CTA
// barriers.  This is especially important for Flow, where the fixed M=10
// shape invokes these kernels 360 times per inference.
template <int Threads>
__device__ __forceinline__ float block_absmax_shuffle(
    float local_max, float* warp_maxima) {
  static_assert(
      Threads == 256 || Threads == 512 || Threads == 1024,
      "single-read Norm launch must use 256/512/1024 threads");
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    local_max = fmaxf(
        local_max,
        __shfl_down_sync(0xffffffffu, local_max, offset));
  }
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (lane == 0) warp_maxima[warp] = local_max;
  __syncthreads();

  if (warp == 0) {
    float block_max = lane < Threads / 32 ? warp_maxima[lane] : 0.0f;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      block_max = fmaxf(
          block_max,
          __shfl_down_sync(0xffffffffu, block_max, offset));
    }
    if (lane == 0) warp_maxima[0] = block_max;
  }
  __syncthreads();
  return warp_maxima[0];
}

__device__ __forceinline__ float aten_exact_inverse_from_cached(
    const __nv_bfloat16* cached, float* reductions,
    std::int64_t columns, float epsilon) {
  // Reproduce the two ATen reduction trees used by frozen PI0.5 shapes while
  // allowing the remaining 192/224 threads to participate in affine+quant.
  const int reduction_threads = columns == 1024 ? 64 : 32;
  float values[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  if (threadIdx.x < reduction_threads) {
    for (std::int64_t vector_index = threadIdx.x;
         vector_index * 4 + 3 < columns;
         vector_index += reduction_threads) {
      const std::int64_t base = vector_index * 4;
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
  if (threadIdx.x < reduction_threads) reductions[threadIdx.x] = sum;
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
      const float mean = __fmul_rn(
          sum, 1.0f / static_cast<float>(columns));
      const float shifted = __fadd_rn(mean, epsilon);
      reductions[0] = rsqrtf(shifted);
    }
  }
  __syncthreads();
  return reductions[0];
}

// pi0.5 uses K=1024/2048. Cache one BF16 row in shared memory so RMS,
// model-visible BF16 normalization, absmax, and quantization share a single
// global activation read and a single kernel launch. The traversal order
// matches rmsnorm_statistics_kernel to preserve the existing QDQ definition.
template <int Threads, int QMax, bool PackInt4, bool EmitQServe, typename WeightT>
__global__ void rmsnorm_quantize_single_read_kernel(
    const __nv_bfloat16* input, const WeightT* weight,
    float* inverse_rms, float* quant_scale, std::uint8_t* packed,
    std::int8_t* qinput, __half* half_scale, __half* scaled_sum,
    std::int64_t columns, std::int64_t packed_columns, float epsilon) {
  const std::int64_t row = blockIdx.x;
  __shared__ __nv_bfloat16 cached[kSingleReadMaxColumns];
  __shared__ float reductions[Threads];
  __shared__ int integer_reductions[Threads];

  for (std::int64_t column = threadIdx.x; column < columns; column += blockDim.x) {
    cached[column] = input[row * columns + column];
  }
  __syncthreads();
  const float inverse = aten_exact_inverse_from_cached(
      cached, reductions, columns, epsilon);
  if (threadIdx.x == 0) inverse_rms[row] = inverse;

  float local_max = 0.0f;
  for (std::int64_t column = threadIdx.x; column < columns; column += blockDim.x) {
    const float value = __bfloat162float(cached[column]);
    const float normed = __fmul_rn(value, inverse);
    const float gain = __fadd_rn(
        1.0f, load_norm_parameter(weight, column));
    const __nv_bfloat16 normalized = __float2bfloat16_rn(
        __fmul_rn(normed, gain));
    cached[column] = normalized;
    local_max = fmaxf(local_max, fabsf(__bfloat162float(normalized)));
  }
  const float block_max =
      block_absmax_shuffle<Threads>(local_max, reductions);
  const float scale = __fdividef(
      fmaxf(block_max, 1.0e-8f), static_cast<float>(QMax));
  if (threadIdx.x == 0) {
    quant_scale[row] = scale;
    if constexpr (!PackInt4 && EmitQServe) half_scale[row] = __float2half_rn(scale);
  }
  __syncthreads();

  if constexpr (PackInt4) {
    for (std::int64_t packed_column = threadIdx.x;
         packed_column < packed_columns; packed_column += blockDim.x) {
      const std::int64_t first = 2 * packed_column;
      const int low = max(-7, min(7, __float2int_rn(
          __bfloat162float(cached[first]) / scale)));
      int high = 0;
      if (first + 1 < columns) {
        high = max(-7, min(7, __float2int_rn(
            __bfloat162float(cached[first + 1]) / scale)));
      }
      packed[row * packed_columns + packed_column] =
          (static_cast<std::uint8_t>(low) & 0xF) |
          ((static_cast<std::uint8_t>(high) & 0xF) << 4);
    }
  } else {
    int local_quantized_sum = 0;
    for (std::int64_t column = threadIdx.x; column < columns; column += blockDim.x) {
      const int quantized = max(-127, min(127, __float2int_rn(
          __bfloat162float(cached[column]) / scale)));
      qinput[row * columns + column] = static_cast<std::int8_t>(quantized);
      if constexpr (EmitQServe) local_quantized_sum += quantized;
    }
    if constexpr (EmitQServe) {
      integer_reductions[threadIdx.x] = local_quantized_sum;
      __syncthreads();
      for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
          integer_reductions[threadIdx.x] += integer_reductions[threadIdx.x + stride];
        }
        __syncthreads();
      }
      if (threadIdx.x == 0) {
        scaled_sum[row] = __float2half_rn(
            static_cast<float>(integer_reductions[0]) * scale);
      }
    }
  }
}

// Losslessly represent the exact signed-A8 code q as two packed INT4 planes:
//
//   q = low_u4(q) + 16 * high_s4(q).
//
// Keep the same single-read RMSNorm, ATen-compatible reduction tree, BF16
// normalization boundary, absmax and round-to-nearest path as the production
// signed-A8 kernel above. Only the final byte layout differs.
template <int Threads, typename WeightT>
__global__ void rmsnorm_quantize_dual_int4_single_read_kernel(
    const __nv_bfloat16* input, const WeightT* weight,
    float* inverse_rms, float* quant_scale, std::uint8_t* low_plane,
    std::uint8_t* high_plane, std::int64_t columns,
    std::int64_t packed_columns, float epsilon) {
  const std::int64_t row = blockIdx.x;
  __shared__ __nv_bfloat16 cached[kSingleReadMaxColumns];
  __shared__ float reductions[Threads];

  for (std::int64_t column = threadIdx.x; column < columns;
       column += blockDim.x) {
    cached[column] = input[row * columns + column];
  }
  __syncthreads();
  const float inverse = aten_exact_inverse_from_cached(
      cached, reductions, columns, epsilon);
  if (threadIdx.x == 0) inverse_rms[row] = inverse;

  float local_max = 0.0f;
  for (std::int64_t column = threadIdx.x; column < columns;
       column += blockDim.x) {
    const float value = __bfloat162float(cached[column]);
    const float normed = __fmul_rn(value, inverse);
    const float gain = __fadd_rn(
        1.0f, load_norm_parameter(weight, column));
    const __nv_bfloat16 normalized = __float2bfloat16_rn(
        __fmul_rn(normed, gain));
    cached[column] = normalized;
    local_max = fmaxf(local_max, fabsf(__bfloat162float(normalized)));
  }
  // Max is order independent. Match the exact production signed-A8 path's
  // two-level warp-shuffle reduction instead of paying log2(Threads) full
  // CTA barriers solely because the output carrier has two INT4 planes.
  const float block_max =
      block_absmax_shuffle<Threads>(local_max, reductions);
  const float scale = __fdividef(
      fmaxf(block_max, 1.0e-8f), 127.0f);
  if (threadIdx.x == 0) quant_scale[row] = scale;
  __syncthreads();

  for (std::int64_t packed_column = threadIdx.x;
       packed_column < packed_columns; packed_column += blockDim.x) {
    const std::int64_t first = 2 * packed_column;
    const int first_quantized = max(
        -127, min(127, __float2int_rn(
                           __bfloat162float(cached[first]) / scale)));
    const std::uint8_t first_bits = static_cast<std::uint8_t>(
        static_cast<std::int8_t>(first_quantized));
    std::uint8_t second_bits = 0;
    if (first + 1 < columns) {
      const int second_quantized = max(
          -127, min(127, __float2int_rn(
                             __bfloat162float(cached[first + 1]) / scale)));
      second_bits = static_cast<std::uint8_t>(
          static_cast<std::int8_t>(second_quantized));
    }
    const std::int64_t output_index =
        row * packed_columns + packed_column;
    low_plane[output_index] =
        (first_bits & 0x0fU) |
        static_cast<std::uint8_t>((second_bits & 0x0fU) << 4);
    high_plane[output_index] =
        ((first_bits >> 4) & 0x0fU) |
        static_cast<std::uint8_t>(
            (((second_bits >> 4) & 0x0fU) << 4));
  }
}

template <int QMax>
__global__ void adarms_statistics_kernel(
    const __nv_bfloat16* input, const __nv_bfloat16* modulation_scale,
    const __nv_bfloat16* modulation_shift, float* inverse_rms,
    float* quant_scale, std::int64_t columns, float epsilon) {
  const std::int64_t row = blockIdx.x;
  float local_sum = 0.0f;
  for (std::int64_t column = threadIdx.x; column < columns; column += blockDim.x) {
    const float value = __bfloat162float(input[row * columns + column]);
    local_sum += value * value;
  }
  __shared__ float values[kThreads];
  values[threadIdx.x] = local_sum;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) values[threadIdx.x] += values[threadIdx.x + stride];
    __syncthreads();
  }
  const float inverse = rsqrtf(values[0] / static_cast<float>(columns) + epsilon);
  if (threadIdx.x == 0) inverse_rms[row] = inverse;
  __syncthreads();

  float local_max = 0.0f;
  for (std::int64_t column = threadIdx.x; column < columns; column += blockDim.x) {
    const float normalized = adarms_normalized_bf16_value(
        input, modulation_scale, modulation_shift,
        row * columns + column, column, inverse);
    local_max = fmaxf(local_max, fabsf(normalized));
  }
  values[threadIdx.x] = local_max;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) values[threadIdx.x] = fmaxf(values[threadIdx.x], values[threadIdx.x + stride]);
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    quant_scale[row] = __fdividef(fmaxf(values[0], 1.0e-8f), static_cast<float>(QMax));
  }
}

__global__ void adarms_pack_int4_kernel(
    const __nv_bfloat16* input, const __nv_bfloat16* modulation_scale,
    const __nv_bfloat16* modulation_shift, const float* inverse_rms,
    const float* scale, std::uint8_t* packed, std::int64_t columns,
    std::int64_t packed_columns) {
  const std::int64_t row = blockIdx.x;
  const float inverse = inverse_rms[row];
  const float row_scale = scale[row];
  for (std::int64_t packed_column = threadIdx.x;
       packed_column < packed_columns; packed_column += blockDim.x) {
    const std::int64_t first = 2 * packed_column;
    const float low_value = adarms_normalized_bf16_value(
        input, modulation_scale, modulation_shift,
        row * columns + first, first, inverse) / row_scale;
    const int low = max(-7, min(7, __float2int_rn(low_value)));
    int high = 0;
    if (first + 1 < columns) {
      const float high_value = adarms_normalized_bf16_value(
          input, modulation_scale, modulation_shift,
          row * columns + first + 1, first + 1, inverse) / row_scale;
      high = max(-7, min(7, __float2int_rn(high_value)));
    }
    packed[row * packed_columns + packed_column] =
        (static_cast<std::uint8_t>(low) & 0xF) |
        ((static_cast<std::uint8_t>(high) & 0xF) << 4);
  }
}

__global__ void adarms_quantize_int8_kernel(
    const __nv_bfloat16* input, const __nv_bfloat16* modulation_scale,
    const __nv_bfloat16* modulation_shift, const float* inverse_rms,
    const float* float_scale, std::int8_t* output, __half* half_scale,
    __half* scaled_sum, std::int64_t columns) {
  const std::int64_t row = blockIdx.x;
  const float inverse = inverse_rms[row];
  const float scale = float_scale[row];
  int local_sum = 0;
  for (std::int64_t column = threadIdx.x; column < columns; column += blockDim.x) {
    const float value = adarms_normalized_bf16_value(
        input, modulation_scale, modulation_shift,
        row * columns + column, column, inverse) / scale;
    const int quantized = max(-127, min(127, __float2int_rn(value)));
    output[row * columns + column] = static_cast<std::int8_t>(quantized);
    local_sum += quantized;
  }
  __shared__ int sums[kThreads];
  sums[threadIdx.x] = local_sum;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) sums[threadIdx.x] += sums[threadIdx.x + stride];
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    half_scale[row] = __float2half_rn(scale);
    scaled_sum[row] = __float2half_rn(static_cast<float>(sums[0]) * scale);
  }
}

template <int Threads, int QMax, bool PackInt4, bool EmitQServe, typename ParamT>
__global__ void adarms_quantize_single_read_kernel(
    const __nv_bfloat16* input, const ParamT* modulation_scale,
    const ParamT* modulation_shift, float* inverse_rms,
    float* quant_scale, std::uint8_t* packed, std::int8_t* qinput,
    __half* half_scale, __half* scaled_sum, std::int64_t columns,
    std::int64_t packed_columns, float epsilon) {
  const std::int64_t row = blockIdx.x;
  __shared__ __nv_bfloat16 cached[kSingleReadMaxColumns];
  __shared__ float reductions[Threads];
  __shared__ int integer_reductions[Threads];

  for (std::int64_t column = threadIdx.x; column < columns; column += blockDim.x) {
    cached[column] = input[row * columns + column];
  }
  __syncthreads();
  const float inverse = aten_exact_inverse_from_cached(
      cached, reductions, columns, epsilon);
  if (threadIdx.x == 0) inverse_rms[row] = inverse;

  float local_max = 0.0f;
  for (std::int64_t column = threadIdx.x; column < columns; column += blockDim.x) {
    const float value = __bfloat162float(cached[column]);
    const float scale_value = load_norm_parameter(modulation_scale, column);
    const float shift = load_norm_parameter(modulation_shift, column);
    const float normed = __fmul_rn(value, inverse);
    const float gain = __fadd_rn(1.0f, scale_value);
    const float affine = __fmul_rn(normed, gain);
    const __nv_bfloat16 normalized = __float2bfloat16_rn(__fadd_rn(
        affine, shift));
    cached[column] = normalized;
    local_max = fmaxf(local_max, fabsf(__bfloat162float(normalized)));
  }
  const float block_max =
      block_absmax_shuffle<Threads>(local_max, reductions);
  const float scale = __fdividef(
      fmaxf(block_max, 1.0e-8f), static_cast<float>(QMax));
  if (threadIdx.x == 0) {
    quant_scale[row] = scale;
    if constexpr (!PackInt4 && EmitQServe) half_scale[row] = __float2half_rn(scale);
  }
  __syncthreads();

  if constexpr (PackInt4) {
    for (std::int64_t packed_column = threadIdx.x;
         packed_column < packed_columns; packed_column += blockDim.x) {
      const std::int64_t first = 2 * packed_column;
      const int low = max(-7, min(7, __float2int_rn(
          __bfloat162float(cached[first]) / scale)));
      int high = 0;
      if (first + 1 < columns) {
        high = max(-7, min(7, __float2int_rn(
            __bfloat162float(cached[first + 1]) / scale)));
      }
      packed[row * packed_columns + packed_column] =
          (static_cast<std::uint8_t>(low) & 0xF) |
          ((static_cast<std::uint8_t>(high) & 0xF) << 4);
    }
  } else {
    int local_quantized_sum = 0;
    for (std::int64_t column = threadIdx.x; column < columns; column += blockDim.x) {
      const int quantized = max(-127, min(127, __float2int_rn(
          __bfloat162float(cached[column]) / scale)));
      qinput[row * columns + column] = static_cast<std::int8_t>(quantized);
      if constexpr (EmitQServe) local_quantized_sum += quantized;
    }
    if constexpr (EmitQServe) {
      integer_reductions[threadIdx.x] = local_quantized_sum;
      __syncthreads();
      for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
          integer_reductions[threadIdx.x] += integer_reductions[threadIdx.x + stride];
        }
        __syncthreads();
      }
      if (threadIdx.x == 0) {
        scaled_sum[row] = __float2half_rn(
            static_cast<float>(integer_reductions[0]) * scale);
      }
    }
  }
}

template <int Threads, typename ParamT, bool PrefetchGateUp = false,
          bool CachedRms = false>
__global__ void adarms_quantize_flow_k1024_a4_register_kernel(
    const __nv_bfloat16* input, const ParamT* modulation_scale,
    const ParamT* modulation_shift, float* inverse_rms,
    float* quant_scale, std::uint8_t* packed, float epsilon,
    const std::uint8_t* gate_up_weight = nullptr,
    std::int64_t gate_up_weight_bytes = 0) {
  // Fixed pi0.5 Flow shape: M=10, K=1024, A4. Each thread owns one or two
  // adjacent BF16 pairs that become packed INT4 bytes. Keeping these pairs in
  // registers removes the shared row store/read and its initial CTA barrier.
  // The 256-thread specialization halves the number of resident warps versus
  // the original 512-thread kernel while preserving the exact row-wide
  // absmax, scale and RN quantization definition.
  // The first 64 threads independently reproduce ATen's exact vec4 RMS tree;
  // those reads are L2-resident and preserve the frozen QDQ definition.
  constexpr int Columns = 1024;
  constexpr int PackedColumns = Columns / 2;
  constexpr int PairsPerThread = PackedColumns / Threads;
  static_assert(Threads == 256 || Threads == 512,
                "fixed Flow register quantizer supports 256/512 threads");
  static_assert(PackedColumns % Threads == 0,
                "packed columns must divide the CTA");
  const std::int64_t row = blockIdx.x;
  const std::int64_t row_offset = row * Columns;
  __shared__ float reductions[Threads];
  __shared__ float inverse_shared;

  __nv_bfloat16 input_low[PairsPerThread];
  __nv_bfloat16 input_high[PairsPerThread];
#pragma unroll
  for (int pair = 0; pair < PairsPerThread; ++pair) {
    const int packed_column = pair * Threads + threadIdx.x;
    const int first = 2 * packed_column;
    input_low[pair] = input[row_offset + first];
    input_high[pair] = input[row_offset + first + 1];
  }

  float sum = 0.0f;
  if constexpr (CachedRms) {
    // Performance Oracle: every input element is already resident in one
    // thread's register pair.  Reduce those cached values instead of issuing
    // the second full-row read required by the exact ATen vec4 tree.  The RMS
    // formula, FP32 operations, affine BF16 boundary, absmax and INT4 RN
    // quantization remain unchanged; only the associative sum tree differs.
#pragma unroll
    for (int pair = 0; pair < PairsPerThread; ++pair) {
      const float low = __bfloat162float(input_low[pair]);
      const float high = __bfloat162float(input_high[pair]);
      sum = __fadd_rn(sum, low * low);
      sum = __fadd_rn(sum, high * high);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      sum = __fadd_rn(
          sum, __shfl_down_sync(0xffffffffu, sum, offset));
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) reductions[warp] = sum;
    __syncthreads();
    if (warp == 0) {
      sum = lane < Threads / 32 ? reductions[lane] : 0.0f;
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        sum = __fadd_rn(
            sum, __shfl_down_sync(0xffffffffu, sum, offset));
      }
      if (lane == 0) {
        const float mean = __fmul_rn(sum, 1.0f / Columns);
        const float shifted = __fadd_rn(mean, epsilon);
        const float inverse = rsqrtf(shifted);
        inverse_shared = inverse;
        inverse_rms[row] = inverse;
      }
    }
  } else {
    float values[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (threadIdx.x < 64) {
      for (int vector_index = threadIdx.x; vector_index < Columns / 4;
           vector_index += 64) {
        const int base = vector_index * 4;
#pragma unroll
        for (int index = 0; index < 4; ++index) {
          const float value =
              __bfloat162float(input[row_offset + base + index]);
          values[index] = __fadd_rn(values[index], value * value);
        }
      }
    }
    sum = values[0];
#pragma unroll
    for (int index = 1; index < 4; ++index) {
      sum = __fadd_rn(sum, values[index]);
    }
    if (threadIdx.x < 64) reductions[threadIdx.x] = sum;
    __syncthreads();
    if (threadIdx.x < 32) {
      sum = __fadd_rn(sum, reductions[threadIdx.x + 32]);
#pragma unroll
      for (int offset = 1; offset < 32; offset <<= 1) {
        sum = __fadd_rn(
            sum, __shfl_down_sync(0xffffffffu, sum, offset));
      }
      if (threadIdx.x == 0) {
        const float mean = __fmul_rn(sum, 1.0f / Columns);
        const float shifted = __fadd_rn(mean, epsilon);
        const float inverse = rsqrtf(shifted);
        inverse_shared = inverse;
        inverse_rms[row] = inverse;
      }
    }
  }
  __syncthreads();
  const float inverse = inverse_shared;

  float low_value[PairsPerThread];
  float high_value[PairsPerThread];
  float local_max = 0.0f;
#pragma unroll
  for (int pair = 0; pair < PairsPerThread; ++pair) {
    const int packed_column = pair * Threads + threadIdx.x;
    const int first = 2 * packed_column;
    const float low_normed = __fmul_rn(
        __bfloat162float(input_low[pair]), inverse);
    const float low_gain = __fadd_rn(
        1.0f, load_norm_parameter(modulation_scale, first));
    const float low_affine = __fmul_rn(low_normed, low_gain);
    const __nv_bfloat16 normalized_low = __float2bfloat16_rn(__fadd_rn(
        low_affine, load_norm_parameter(modulation_shift, first)));

    const float high_normed = __fmul_rn(
        __bfloat162float(input_high[pair]), inverse);
    const float high_gain = __fadd_rn(
        1.0f, load_norm_parameter(modulation_scale, first + 1));
    const float high_affine = __fmul_rn(high_normed, high_gain);
    const __nv_bfloat16 normalized_high = __float2bfloat16_rn(__fadd_rn(
        high_affine, load_norm_parameter(modulation_shift, first + 1)));

    low_value[pair] = __bfloat162float(normalized_low);
    high_value[pair] = __bfloat162float(normalized_high);
    local_max = fmaxf(
        local_max,
        fmaxf(fabsf(low_value[pair]), fabsf(high_value[pair])));
  }
  if constexpr (PrefetchGateUp) {
    constexpr std::int64_t CacheLineBytes = 128;
    const std::int64_t cache_lines =
        (gate_up_weight_bytes + CacheLineBytes - 1) / CacheLineBytes;
    const std::int64_t global_thread =
        static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t global_stride =
        static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t line = global_thread; line < cache_lines;
         line += global_stride) {
      const void* address = gate_up_weight + line * CacheLineBytes;
      asm volatile("prefetch.global.L2 [%0];" : : "l"(address));
    }
  }
  const float block_max =
      block_absmax_shuffle<Threads>(local_max, reductions);
  const float scale = __fdividef(fmaxf(block_max, 1.0e-8f), 7.0f);
  if (threadIdx.x == 0) quant_scale[row] = scale;
  __syncthreads();

#pragma unroll
  for (int pair = 0; pair < PairsPerThread; ++pair) {
    const int low = max(
        -7, min(7, __float2int_rn(low_value[pair] / scale)));
    const int high = max(
        -7, min(7, __float2int_rn(high_value[pair] / scale)));
    const int packed_column = pair * Threads + threadIdx.x;
    packed[row * PackedColumns + packed_column] =
        (static_cast<std::uint8_t>(low) & 0xF) |
        ((static_cast<std::uint8_t>(high) & 0xF) << 4);
  }
}

// Exact fixed Prefix RMSNorm-A8 specialization.  M=544/K=2048 assigns four
// adjacent model-visible BF16 values to each of 512 threads.  They remain in
// registers across the exact ATen RMS reduction and the absmax reduction, so
// the kernel avoids materializing and rereading a 4 KiB shared row.  The
// first warp intentionally rereads the L2-resident input to reproduce ATen's
// frozen 32-lane vec4 summation tree without changing the QDQ definition.
template <typename WeightT>
__global__ void rmsnorm_quantize_prefix_k2048_a8_register_kernel(
    const __nv_bfloat16* input, const WeightT* weight,
    float* inverse_rms, float* quant_scale, std::int8_t* qinput,
    float epsilon) {
  constexpr int Threads = 512;
  constexpr int Columns = 2048;
  constexpr int ValuesPerThread = 4;
  const int row = blockIdx.x;
  const int first = ValuesPerThread * threadIdx.x;
  const std::int64_t row_offset =
      static_cast<std::int64_t>(row) * Columns;
  __nv_bfloat16 input_values[ValuesPerThread];
#pragma unroll
  for (int item = 0; item < ValuesPerThread; ++item) {
    input_values[item] = input[row_offset + first + item];
  }
  __shared__ float reductions[Threads];
  // Do not alias the inverse with reductions[0].  Warp 0 may reach the
  // subsequent absmax reduction and overwrite reductions[0] before a
  // lagging warp has loaded the inverse, which makes graph replay rarely
  // nondeterministic even though one-shot operator comparisons pass.
  __shared__ float inverse_shared;

  float values[ValuesPerThread] = {0.0f, 0.0f, 0.0f, 0.0f};
  if (threadIdx.x < 32) {
    for (int vector_index = threadIdx.x; vector_index < Columns / 4;
         vector_index += 32) {
      const int base = ValuesPerThread * vector_index;
#pragma unroll
      for (int item = 0; item < ValuesPerThread; ++item) {
        const float value =
            __bfloat162float(input[row_offset + base + item]);
        values[item] = __fadd_rn(values[item], value * value);
      }
    }
  }
  float sum = values[0];
#pragma unroll
  for (int item = 1; item < ValuesPerThread; ++item) {
    sum = __fadd_rn(sum, values[item]);
  }
  if (threadIdx.x < 32) {
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
      sum = __fadd_rn(
          sum, __shfl_down_sync(0xffffffffu, sum, offset));
    }
    if (threadIdx.x == 0) {
      const float mean = __fmul_rn(sum, 1.0f / Columns);
      const float shifted = __fadd_rn(mean, epsilon);
      const float inverse = rsqrtf(shifted);
      inverse_shared = inverse;
      inverse_rms[row] = inverse;
    }
  }
  __syncthreads();
  const float inverse = inverse_shared;

  __nv_bfloat16 normalized[ValuesPerThread];
  float local_max = 0.0f;
#pragma unroll
  for (int item = 0; item < ValuesPerThread; ++item) {
    const int column = first + item;
    const float normed = __fmul_rn(
        __bfloat162float(input_values[item]), inverse);
    const float gain = __fadd_rn(
        1.0f, load_norm_parameter(weight, column));
    normalized[item] = __float2bfloat16_rn(__fmul_rn(normed, gain));
    local_max = fmaxf(
        local_max, fabsf(__bfloat162float(normalized[item])));
  }
  const float block_max =
      block_absmax_shuffle<Threads>(local_max, reductions);
  const float scale = __fdividef(fmaxf(block_max, 1.0e-8f), 127.0f);
  if (threadIdx.x == 0) quant_scale[row] = scale;
  __syncthreads();

  std::uint32_t output_bits = 0;
#pragma unroll
  for (int item = 0; item < ValuesPerThread; ++item) {
    const int quantized = max(-127, min(127, __float2int_rn(
        __bfloat162float(normalized[item]) / scale)));
    output_bits |= static_cast<std::uint32_t>(
                       static_cast<std::uint8_t>(
                           static_cast<std::int8_t>(quantized)))
                   << (8 * item);
  }
  reinterpret_cast<std::uint32_t*>(
      qinput + row_offset)[threadIdx.x] = output_bits;
}

// Exact fixed Prefix RMSNorm dual-INT4 specialization.  This is the same
// M544/K2048 register-resident computation as the signed-A8 kernel above;
// only the final lossless carrier changes from one signed byte per value to
//
//   q = low_u4(q) + 16 * high_s4(q).
//
// Four adjacent normalized BF16 values stay in registers.  Each thread packs
// them into two adjacent bytes in each plane, avoiding the 4 KiB shared row
// and its extra readback in the generic dual-plane producer.
template <typename WeightT>
__global__ void rmsnorm_quantize_prefix_k2048_dual_int4_register_kernel(
    const __nv_bfloat16* input, const WeightT* weight,
    float* inverse_rms, float* quant_scale, std::uint8_t* low_plane,
    std::uint8_t* high_plane, float epsilon) {
  constexpr int Threads = 512;
  constexpr int Columns = 2048;
  constexpr int ValuesPerThread = 4;
  constexpr int PackedColumns = Columns / 2;
  const int row = blockIdx.x;
  const int first = ValuesPerThread * threadIdx.x;
  const std::int64_t row_offset =
      static_cast<std::int64_t>(row) * Columns;
  __nv_bfloat16 input_values[ValuesPerThread];
#pragma unroll
  for (int item = 0; item < ValuesPerThread; ++item) {
    input_values[item] = input[row_offset + first + item];
  }
  __shared__ float reductions[Threads];
  __shared__ float inverse_shared;

  float values[ValuesPerThread] = {0.0f, 0.0f, 0.0f, 0.0f};
  if (threadIdx.x < 32) {
    for (int vector_index = threadIdx.x; vector_index < Columns / 4;
         vector_index += 32) {
      const int base = ValuesPerThread * vector_index;
#pragma unroll
      for (int item = 0; item < ValuesPerThread; ++item) {
        const float value =
            __bfloat162float(input[row_offset + base + item]);
        values[item] = __fadd_rn(values[item], value * value);
      }
    }
  }
  float sum = values[0];
#pragma unroll
  for (int item = 1; item < ValuesPerThread; ++item) {
    sum = __fadd_rn(sum, values[item]);
  }
  if (threadIdx.x < 32) {
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
      sum = __fadd_rn(
          sum, __shfl_down_sync(0xffffffffu, sum, offset));
    }
    if (threadIdx.x == 0) {
      const float mean = __fmul_rn(sum, 1.0f / Columns);
      const float shifted = __fadd_rn(mean, epsilon);
      const float inverse = rsqrtf(shifted);
      inverse_shared = inverse;
      inverse_rms[row] = inverse;
    }
  }
  __syncthreads();
  const float inverse = inverse_shared;

  __nv_bfloat16 normalized[ValuesPerThread];
  float local_max = 0.0f;
#pragma unroll
  for (int item = 0; item < ValuesPerThread; ++item) {
    const int column = first + item;
    const float normed = __fmul_rn(
        __bfloat162float(input_values[item]), inverse);
    const float gain = __fadd_rn(
        1.0f, load_norm_parameter(weight, column));
    normalized[item] = __float2bfloat16_rn(__fmul_rn(normed, gain));
    local_max = fmaxf(
        local_max, fabsf(__bfloat162float(normalized[item])));
  }
  const float block_max =
      block_absmax_shuffle<Threads>(local_max, reductions);
  const float scale = __fdividef(fmaxf(block_max, 1.0e-8f), 127.0f);
  if (threadIdx.x == 0) quant_scale[row] = scale;
  __syncthreads();

  std::uint16_t low_bits = 0;
  std::uint16_t high_bits = 0;
#pragma unroll
  for (int item = 0; item < ValuesPerThread; ++item) {
    const int quantized = max(-127, min(127, __float2int_rn(
        __bfloat162float(normalized[item]) / scale)));
    const std::uint8_t bits = static_cast<std::uint8_t>(
        static_cast<std::int8_t>(quantized));
    low_bits |= static_cast<std::uint16_t>(bits & 0x0fU) << (4 * item);
    high_bits |= static_cast<std::uint16_t>((bits >> 4) & 0x0fU)
                 << (4 * item);
  }
  const std::int64_t packed_row_offset =
      static_cast<std::int64_t>(row) * PackedColumns;
  reinterpret_cast<std::uint16_t*>(
      low_plane + packed_row_offset)[threadIdx.x] = low_bits;
  reinterpret_cast<std::uint16_t*>(
      high_plane + packed_row_offset)[threadIdx.x] = high_bits;
}

__global__ void adarms_bf16_row_kernel(
    const __nv_bfloat16* input, const __nv_bfloat16* modulation_scale,
    const __nv_bfloat16* modulation_shift, float* inverse_rms,
    __nv_bfloat16* output, std::int64_t columns, float epsilon) {
  const std::int64_t row = blockIdx.x;
  float local_sum = 0.0f;
  for (std::int64_t column = threadIdx.x; column < columns; column += blockDim.x) {
    const float value = __bfloat162float(input[row * columns + column]);
    local_sum += value * value;
  }
  __shared__ float values[kThreads];
  values[threadIdx.x] = local_sum;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) values[threadIdx.x] += values[threadIdx.x + stride];
    __syncthreads();
  }
  const float inverse = rsqrtf(values[0] / static_cast<float>(columns) + epsilon);
  if (threadIdx.x == 0) inverse_rms[row] = inverse;
  __syncthreads();
  for (std::int64_t column = threadIdx.x; column < columns; column += blockDim.x) {
    const std::int64_t index = row * columns + column;
    output[index] = __float2bfloat16_rn(adarms_normalized_bf16_value(
        input, modulation_scale, modulation_shift, index, column, inverse));
  }
}

template <typename WeightT>
__global__ void rmsnorm_bf16_single_read_exact_kernel(
    const __nv_bfloat16* input, const WeightT* weight,
    float* inverse_rms, __nv_bfloat16* output,
    std::int64_t columns, float epsilon) {
  const std::int64_t row = blockIdx.x;
  __shared__ __nv_bfloat16 cached[kSingleReadMaxColumns];
  __shared__ float reductions[kThreads];
  for (std::int64_t column = threadIdx.x; column < columns;
       column += blockDim.x) {
    cached[column] = input[row * columns + column];
  }
  __syncthreads();
  const float inverse = aten_exact_inverse_from_cached(
      cached, reductions, columns, epsilon);
  if (threadIdx.x == 0) inverse_rms[row] = inverse;
  for (std::int64_t column = threadIdx.x; column < columns;
       column += blockDim.x) {
    const float value = __bfloat162float(cached[column]);
    const float normed = __fmul_rn(value, inverse);
    const float gain = __fadd_rn(
        1.0f, load_norm_parameter(weight, column));
    output[row * columns + column] = __float2bfloat16_rn(
        __fmul_rn(normed, gain));
  }
}

template <typename ParamT, int Threads = kThreads>
__global__ void adarms_bf16_single_read_exact_kernel(
    const __nv_bfloat16* input, const ParamT* modulation_scale,
    const ParamT* modulation_shift, float* inverse_rms,
    __nv_bfloat16* output, std::int64_t columns, float epsilon) {
  const std::int64_t row = blockIdx.x;
  __shared__ __nv_bfloat16 cached[kSingleReadMaxColumns];
  __shared__ float reductions[Threads];
  for (std::int64_t column = threadIdx.x; column < columns;
       column += blockDim.x) {
    cached[column] = input[row * columns + column];
  }
  __syncthreads();
  const float inverse = aten_exact_inverse_from_cached(
      cached, reductions, columns, epsilon);
  if (threadIdx.x == 0) inverse_rms[row] = inverse;
  for (std::int64_t column = threadIdx.x; column < columns;
       column += blockDim.x) {
    const float value = __bfloat162float(cached[column]);
    const float normed = __fmul_rn(value, inverse);
    const float gain = __fadd_rn(
        1.0f, load_norm_parameter(modulation_scale, column));
    const float affine = __fmul_rn(normed, gain);
    output[row * columns + column] = __float2bfloat16_rn(__fadd_rn(
        affine, load_norm_parameter(modulation_shift, column)));
  }
}

template <typename WeightT>
__global__ void rmsnorm_smooth_bf16_single_read_exact_kernel(
    const __nv_bfloat16* input, const WeightT* weight,
    const __nv_bfloat16* smooth, float* inverse_rms,
    __nv_bfloat16* output, std::int64_t columns, float epsilon) {
  const std::int64_t row = blockIdx.x;
  __shared__ __nv_bfloat16 cached[kSingleReadMaxColumns];
  __shared__ float reductions[kThreads];
  for (std::int64_t column = threadIdx.x; column < columns;
       column += blockDim.x) {
    cached[column] = input[row * columns + column];
  }
  __syncthreads();
  const float inverse = aten_exact_inverse_from_cached(
      cached, reductions, columns, epsilon);
  if (threadIdx.x == 0) inverse_rms[row] = inverse;
  for (std::int64_t column = threadIdx.x; column < columns;
       column += blockDim.x) {
    const float value = __bfloat162float(cached[column]);
    const float normed = __fmul_rn(value, inverse);
    const float gain = __fadd_rn(
        1.0f, load_norm_parameter(weight, column));
    const __nv_bfloat16 visible = __float2bfloat16_rn(
        __fmul_rn(normed, gain));
    output[row * columns + column] = __float2bfloat16_rn(
        __bfloat162float(visible) / __bfloat162float(smooth[column]));
  }
}

template <typename ParamT>
__global__ void adarms_smooth_bf16_single_read_exact_kernel(
    const __nv_bfloat16* input, const ParamT* modulation_scale,
    const ParamT* modulation_shift, const __nv_bfloat16* smooth,
    float* inverse_rms, __nv_bfloat16* output,
    std::int64_t columns, float epsilon) {
  const std::int64_t row = blockIdx.x;
  __shared__ __nv_bfloat16 cached[kSingleReadMaxColumns];
  __shared__ float reductions[kThreads];
  for (std::int64_t column = threadIdx.x; column < columns;
       column += blockDim.x) {
    cached[column] = input[row * columns + column];
  }
  __syncthreads();
  const float inverse = aten_exact_inverse_from_cached(
      cached, reductions, columns, epsilon);
  if (threadIdx.x == 0) inverse_rms[row] = inverse;
  for (std::int64_t column = threadIdx.x; column < columns;
       column += blockDim.x) {
    const float value = __bfloat162float(cached[column]);
    const float normed = __fmul_rn(value, inverse);
    const float gain = __fadd_rn(
        1.0f, load_norm_parameter(modulation_scale, column));
    const float affine = __fmul_rn(normed, gain);
    const __nv_bfloat16 visible = __float2bfloat16_rn(__fadd_rn(
        affine, load_norm_parameter(modulation_shift, column)));
    output[row * columns + column] = __float2bfloat16_rn(
        __bfloat162float(visible) / __bfloat162float(smooth[column]));
  }
}

// Exact fixed-M10 Flow producer. It preserves the AdaRMS BF16 affine and
// smoothing boundaries, then consumes the smoothed values immediately as the
// A operand of QuantVLA's first 32x32 rotation. A row is split into independent
// 16-block R1 groups so the tiny M=10 launch can occupy 20/40 SMs instead of
// only ten. Each group CTA deliberately recomputes the same ATen-exact RMS
// tree; the extra L2-resident reads are cheaper than serializing two/four R1
// groups in one CTA, and no model-visible reduction or BF16 boundary changes.
template <typename ParamT, bool PermuteOutput,
          int BlocksPerCta = kAdaRmsR1BlocksPerCta,
          int Threads = kAdaRmsR1Threads>
__global__ void adarms_smooth_rotate32_bf16_single_read_exact_kernel(
    const __nv_bfloat16* input, const ParamT* modulation_scale,
    const ParamT* modulation_shift, const __nv_bfloat16* smooth,
    const __nv_bfloat16* rotation, const std::int32_t* inverse_permutation,
    float* inverse_rms,
    __nv_bfloat16* output, std::int64_t columns, float epsilon) {
#if __CUDA_ARCH__ >= 800
  using namespace nvcuda;
  const int blocks_per_row = static_cast<int>(columns / kDuQuantBlock);
  const int groups_per_row =
      (blocks_per_row + BlocksPerCta - 1) / BlocksPerCta;
  const std::int64_t row = blockIdx.x / groups_per_row;
  const int feature_group =
      (blockIdx.x - row * groups_per_row) * BlocksPerCta;
  const int warp = threadIdx.x >> 5;
  __shared__ __nv_bfloat16 cached[kSingleReadMaxColumns];
  __shared__ float reductions[Threads];
  __shared__ __nv_bfloat16 a_tile[kDuQuantTile * kDuQuantTile];
  __shared__ float c_tile[kDuQuantWarps][kDuQuantTile * kDuQuantTile];
  for (std::int64_t column = threadIdx.x; column < columns;
       column += blockDim.x) {
    cached[column] = input[row * columns + column];
  }
  __syncthreads();
  const float inverse = aten_exact_inverse_from_cached(
      cached, reductions, columns, epsilon);
  if (threadIdx.x == 0 && feature_group == 0) inverse_rms[row] = inverse;
  __syncthreads();

  wmma::fragment<wmma::accumulator, kDuQuantTile, kDuQuantTile,
                 kDuQuantTile, float>
      accumulator;
  if (warp < kDuQuantWarps) {
    wmma::fill_fragment(accumulator, 0.0f);
  }
  for (int k_start = 0; k_start < kDuQuantBlock;
       k_start += kDuQuantTile) {
      for (int index = threadIdx.x;
           index < kDuQuantTile * kDuQuantTile; index += blockDim.x) {
        const int local_row = index / kDuQuantTile;
        const int local_k = index - local_row * kDuQuantTile;
        const int feature_block = feature_group + local_row;
        __nv_bfloat16 value = __float2bfloat16(0.0f);
        if (local_row < BlocksPerCta &&
            feature_block < blocks_per_row) {
          const int feature =
              feature_block * kDuQuantBlock + k_start + local_k;
          const float normed = __fmul_rn(
              __bfloat162float(cached[feature]), inverse);
          const float gain = __fadd_rn(
              1.0f, load_norm_parameter(modulation_scale, feature));
          const float affine = __fmul_rn(normed, gain);
          const __nv_bfloat16 visible = __float2bfloat16_rn(__fadd_rn(
              affine, load_norm_parameter(modulation_shift, feature)));
          value = __float2bfloat16_rn(
              __bfloat162float(visible) /
              __bfloat162float(smooth[feature]));
        }
        a_tile[index] = value;
      }
      __syncthreads();
    if (warp < kDuQuantWarps) {
        wmma::fragment<wmma::matrix_a, kDuQuantTile, kDuQuantTile,
                       kDuQuantTile, __nv_bfloat16, wmma::row_major>
            a_fragment;
        wmma::fragment<wmma::matrix_b, kDuQuantTile, kDuQuantTile,
                       kDuQuantTile, __nv_bfloat16, wmma::row_major>
            b_fragment;
        wmma::load_matrix_sync(a_fragment, a_tile, kDuQuantTile);
        wmma::load_matrix_sync(
            b_fragment,
            rotation + k_start * kDuQuantBlock + warp * kDuQuantTile,
            kDuQuantBlock);
        wmma::mma_sync(accumulator, a_fragment, b_fragment, accumulator);
    }
    __syncthreads();
  }
  if (warp < kDuQuantWarps) {
    wmma::store_matrix_sync(
        c_tile[warp], accumulator, kDuQuantTile, wmma::mem_row_major);
  }
  __syncthreads();
  for (int index = threadIdx.x;
       index < kDuQuantTile * kDuQuantBlock; index += blockDim.x) {
      const int local_row = index / kDuQuantBlock;
      const int column = index - local_row * kDuQuantBlock;
      const int feature_block = feature_group + local_row;
      if (local_row < BlocksPerCta &&
          feature_block < blocks_per_row) {
        const int source_warp = column / kDuQuantTile;
        const int source_column = column % kDuQuantTile;
        const int source_feature =
            feature_block * kDuQuantBlock + column;
        const int destination_feature =
            PermuteOutput ? inverse_permutation[source_feature]
                          : source_feature;
        output[row * columns + destination_feature] =
            __float2bfloat16_rn(
                c_tile[source_warp]
                      [local_row * kDuQuantTile + source_column]);
      }
  }
  __syncthreads();
#endif
}

// Exact fixed-M10/K1024 QuantVLA producer.  One CTA owns a token for both
// 32x32 rotations, retaining the permuted BF16 R1 boundary in shared memory
// and the BF16 R2 boundary until the row scale is known.  This is deliberately
// specialized: it removes one global intermediate and one graph node while
// preserving AdaRMS, R1, R2, power-of-two scale, and signed-A4 rounding.
template <typename ParamT, int ThreadsFused, int R1GroupsFused,
          bool WarpPrivateTiles>
__global__ void adarms_smooth_r1_permute_r2_quantize_int4_k1024_kernel(
    const __nv_bfloat16* input, const ParamT* modulation_scale,
    const ParamT* modulation_shift, const __nv_bfloat16* smooth,
    const __nv_bfloat16* rotation_1,
    const std::int32_t* inverse_permutation,
    const __nv_bfloat16* rotation_2, float* inverse_rms,
    std::uint8_t* packed, float* scales, float epsilon) {
#if __CUDA_ARCH__ >= 800
  using namespace nvcuda;
  constexpr int kColumns = 1024;
  static_assert(ThreadsFused == 256 || ThreadsFused == 512);
  static_assert(R1GroupsFused == 4 || R1GroupsFused == 8);
  static_assert(ThreadsFused >= R1GroupsFused * kDuQuantWarps * kWarpSize);
  constexpr int kWarpsFused = ThreadsFused / kWarpSize;
  constexpr int kR1Groups = R1GroupsFused;
  constexpr int kR1BlocksPerGroup = 32 / kR1Groups;
  constexpr int kR2Groups = 2;
  constexpr int kMaxGroups = kR1Groups;
  const int row = blockIdx.x;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int warp_group = warp / kDuQuantWarps;
  const int warp_in_group = warp - warp_group * kDuQuantWarps;
  const int group_thread = threadIdx.x - warp_group * 64;

  __shared__ __nv_bfloat16 raw[kColumns];
  __shared__ __nv_bfloat16 r1_permuted[kColumns];
  __shared__ __nv_bfloat16 r2_visible[kColumns];
  constexpr int kATiles =
      WarpPrivateTiles ? kR1Groups * kDuQuantWarps : kMaxGroups;
  __shared__ __nv_bfloat16 a_tile[kATiles][kDuQuantTile * kDuQuantTile];
  __shared__ float c_tile[kMaxGroups * kDuQuantWarps]
                               [kDuQuantTile * kDuQuantTile];
  __shared__ float reductions[ThreadsFused];
  __shared__ float warp_maxima[kWarpsFused];
  __shared__ float shared_scale;

  for (int column = threadIdx.x; column < kColumns;
       column += blockDim.x) {
    raw[column] = input[row * kColumns + column];
  }
  __syncthreads();
  const float inverse = aten_exact_inverse_from_cached(
      raw, reductions, kColumns, epsilon);
  if (threadIdx.x == 0) inverse_rms[row] = inverse;
  __syncthreads();

  // R1: four independent warp groups each cover eight 32-wide feature
  // blocks.  The inactive WMMA rows are explicit zeros, matching the exact
  // BlocksPerCta=8 producer while exposing all eight Tensor Core warps.
  if (warp_group < kR1Groups) {
    const int feature_group = warp_group * kR1BlocksPerGroup;
    const int barrier = warp_group + 1;
    wmma::fragment<wmma::accumulator, kDuQuantTile, kDuQuantTile,
                   kDuQuantTile, float> accumulator;
    wmma::fill_fragment(accumulator, 0.0f);
    for (int k_start = 0; k_start < kDuQuantBlock;
         k_start += kDuQuantTile) {
      const int loader = WarpPrivateTiles ? lane : group_thread;
      const int loader_stride = WarpPrivateTiles ? 32 : 64;
      for (int index = loader;
           index < kDuQuantTile * kDuQuantTile; index += loader_stride) {
        const int local_row = index / kDuQuantTile;
        const int local_k = index - local_row * kDuQuantTile;
        __nv_bfloat16 value = __float2bfloat16(0.0f);
        if (local_row < kR1BlocksPerGroup) {
          const int feature =
              (feature_group + local_row) * kDuQuantBlock + k_start + local_k;
          const float normed = __fmul_rn(
              __bfloat162float(raw[feature]), inverse);
          const float gain = __fadd_rn(
              1.0f, load_norm_parameter(modulation_scale, feature));
          const float affine = __fmul_rn(normed, gain);
          const __nv_bfloat16 visible = __float2bfloat16_rn(__fadd_rn(
              affine, load_norm_parameter(modulation_shift, feature)));
          value = __float2bfloat16_rn(
              __bfloat162float(visible) / __bfloat162float(smooth[feature]));
        }
        a_tile[WarpPrivateTiles ? warp : warp_group][index] = value;
      }
      if constexpr (WarpPrivateTiles) {
        __syncwarp();
      } else {
        asm volatile("bar.sync %0, 64;" : : "r"(barrier) : "memory");
      }
      wmma::fragment<wmma::matrix_a, kDuQuantTile, kDuQuantTile,
                     kDuQuantTile, __nv_bfloat16, wmma::row_major> a_fragment;
      wmma::fragment<wmma::matrix_b, kDuQuantTile, kDuQuantTile,
                     kDuQuantTile, __nv_bfloat16, wmma::row_major> b_fragment;
      wmma::load_matrix_sync(
          a_fragment, a_tile[WarpPrivateTiles ? warp : warp_group],
          kDuQuantTile);
      wmma::load_matrix_sync(
          b_fragment,
          rotation_1 + k_start * kDuQuantBlock + warp_in_group * kDuQuantTile,
          kDuQuantBlock);
      wmma::mma_sync(accumulator, a_fragment, b_fragment, accumulator);
      if constexpr (!WarpPrivateTiles) {
        asm volatile("bar.sync %0, 64;" : : "r"(barrier) : "memory");
      }
    }
    wmma::store_matrix_sync(
        c_tile[warp_group * kDuQuantWarps + warp_in_group], accumulator,
        kDuQuantTile, wmma::mem_row_major);
    if constexpr (!WarpPrivateTiles) {
      asm volatile("bar.sync %0, 64;" : : "r"(barrier) : "memory");
    }
    const int writer = WarpPrivateTiles ? lane : group_thread;
    const int writer_stride = WarpPrivateTiles ? 32 : 64;
    const int writer_columns =
        WarpPrivateTiles ? kDuQuantTile : kDuQuantBlock;
    for (int index = writer;
         index < kR1BlocksPerGroup * writer_columns;
         index += writer_stride) {
      const int local_row = index / writer_columns;
      const int local_column = index - local_row * writer_columns;
      const int column = WarpPrivateTiles
          ? warp_in_group * kDuQuantTile + local_column
          : local_column;
      const int source_feature =
          (feature_group + local_row) * kDuQuantBlock + column;
      const int destination_feature = inverse_permutation[source_feature];
      const int source_warp =
          warp_group * kDuQuantWarps + column / kDuQuantTile;
      r1_permuted[destination_feature] = __float2bfloat16_rn(
          c_tile[source_warp]
                [local_row * kDuQuantTile + column % kDuQuantTile]);
    }
  }
  __syncthreads();

  float local_max = 0.0f;
  // R2 consumes the explicitly rounded, permuted R1 values above.
  if (warp_group < kR2Groups) {
    const int feature_group = warp_group * kDuQuantTile;
    const int barrier = warp_group + 1;
    wmma::fragment<wmma::accumulator, kDuQuantTile, kDuQuantTile,
                   kDuQuantTile, float> accumulator;
    wmma::fill_fragment(accumulator, 0.0f);
    for (int k_start = 0; k_start < kDuQuantBlock;
         k_start += kDuQuantTile) {
      const int loader = WarpPrivateTiles ? lane : group_thread;
      const int loader_stride = WarpPrivateTiles ? 32 : 64;
      for (int index = loader;
           index < kDuQuantTile * kDuQuantTile; index += loader_stride) {
        const int local_row = index / kDuQuantTile;
        const int local_k = index - local_row * kDuQuantTile;
        const int feature =
            (feature_group + local_row) * kDuQuantBlock + k_start + local_k;
        a_tile[WarpPrivateTiles ? warp : warp_group][index] =
            r1_permuted[feature];
      }
      if constexpr (WarpPrivateTiles) {
        __syncwarp();
      } else {
        asm volatile("bar.sync %0, 64;" : : "r"(barrier) : "memory");
      }
      wmma::fragment<wmma::matrix_a, kDuQuantTile, kDuQuantTile,
                     kDuQuantTile, __nv_bfloat16, wmma::row_major> a_fragment;
      wmma::fragment<wmma::matrix_b, kDuQuantTile, kDuQuantTile,
                     kDuQuantTile, __nv_bfloat16, wmma::row_major> b_fragment;
      wmma::load_matrix_sync(
          a_fragment, a_tile[WarpPrivateTiles ? warp : warp_group],
          kDuQuantTile);
      wmma::load_matrix_sync(
          b_fragment,
          rotation_2 + k_start * kDuQuantBlock + warp_in_group * kDuQuantTile,
          kDuQuantBlock);
      wmma::mma_sync(accumulator, a_fragment, b_fragment, accumulator);
      if constexpr (!WarpPrivateTiles) {
        asm volatile("bar.sync %0, 64;" : : "r"(barrier) : "memory");
      }
    }
    wmma::store_matrix_sync(
        c_tile[warp_group * kDuQuantWarps + warp_in_group], accumulator,
        kDuQuantTile, wmma::mem_row_major);
    if constexpr (!WarpPrivateTiles) {
      asm volatile("bar.sync %0, 64;" : : "r"(barrier) : "memory");
    }
    const int writer = WarpPrivateTiles ? lane : group_thread;
    const int writer_stride = WarpPrivateTiles ? 32 : 64;
    const int writer_columns =
        WarpPrivateTiles ? kDuQuantTile : kDuQuantBlock;
    for (int index = writer;
         index < kDuQuantTile * writer_columns; index += writer_stride) {
      const int local_row = index / writer_columns;
      const int local_column = index - local_row * writer_columns;
      const int column = WarpPrivateTiles
          ? warp_in_group * kDuQuantTile + local_column
          : local_column;
      const int feature =
          (feature_group + local_row) * kDuQuantBlock + column;
      const int source_warp =
          warp_group * kDuQuantWarps + column / kDuQuantTile;
      const __nv_bfloat16 value = __float2bfloat16_rn(
          c_tile[source_warp]
                [local_row * kDuQuantTile + column % kDuQuantTile]);
      r2_visible[feature] = value;
      local_max = fmaxf(local_max, fabsf(__bfloat162float(value)));
    }
  }

  for (int offset = 16; offset > 0; offset >>= 1) {
    local_max = fmaxf(
        local_max, __shfl_down_sync(0xffffffffu, local_max, offset));
  }
  if (lane == 0) warp_maxima[warp] = local_max;
  __syncthreads();
  if (warp == 0) {
    float block_max = lane < kWarpsFused ? warp_maxima[lane] : 0.0f;
    for (int offset = 16; offset > 0; offset >>= 1) {
      block_max = fmaxf(
          block_max, __shfl_down_sync(0xffffffffu, block_max, offset));
    }
    if (lane == 0) {
      const float raw_scale = __fdividef(fmaxf(block_max, 1.0e-8f), 7.0f);
      shared_scale = exp2f(nearbyintf(log2f(raw_scale)));
      scales[row] = shared_scale;
    }
  }
  __syncthreads();
  const float scale = shared_scale;
  for (int packed_column = threadIdx.x;
       packed_column < kColumns / 2; packed_column += blockDim.x) {
    const int first = 2 * packed_column;
    const int low = max(
        -7, min(7, __float2int_rn(
                        __bfloat162float(r2_visible[first]) / scale)));
    const int high = max(
        -7, min(7, __float2int_rn(
                        __bfloat162float(r2_visible[first + 1]) / scale)));
    packed[row * (kColumns / 2) + packed_column] =
        (static_cast<std::uint8_t>(low) & 0x0fU) |
        ((static_cast<std::uint8_t>(high) & 0x0fU) << 4);
  }
#endif
}

// Prefix counterpart of the exact AdaRMS/R1 producer above. Prefix already
// exposes hundreds of token rows, so one CTA owns a row, computes ATen's RMS
// tree once, and walks the four 16-block R1 groups in sequence. This avoids
// the Flow-specialized strategy of redundantly recomputing RMS per group.
template <typename WeightT, int BlocksPerCta = 16, int Threads = 64>
__global__ void rmsnorm_smooth_rotate32_bf16_single_read_exact_kernel(
    const __nv_bfloat16* input, const WeightT* weight,
    const __nv_bfloat16* smooth, const __nv_bfloat16* rotation,
    float* inverse_rms, __nv_bfloat16* output,
    std::int64_t columns, float epsilon) {
#if __CUDA_ARCH__ >= 800
  using namespace nvcuda;
  const int blocks_per_row = static_cast<int>(columns / kDuQuantBlock);
  const std::int64_t row = blockIdx.x;
  const int warp = threadIdx.x >> 5;
  __shared__ __nv_bfloat16 cached[kSingleReadMaxColumns];
  __shared__ float reductions[Threads];
  __shared__ __nv_bfloat16 a_tile[kDuQuantTile * kDuQuantTile];
  __shared__ float c_tile[kDuQuantWarps][kDuQuantTile * kDuQuantTile];
  for (std::int64_t column = threadIdx.x; column < columns;
       column += blockDim.x) {
    cached[column] = input[row * columns + column];
  }
  __syncthreads();
  const float inverse = aten_exact_inverse_from_cached(
      cached, reductions, columns, epsilon);
  if (threadIdx.x == 0) inverse_rms[row] = inverse;
  __syncthreads();

  for (int feature_group = 0; feature_group < blocks_per_row;
       feature_group += BlocksPerCta) {
    wmma::fragment<wmma::accumulator, kDuQuantTile, kDuQuantTile,
                   kDuQuantTile, float>
        accumulator;
    if (warp < kDuQuantWarps) wmma::fill_fragment(accumulator, 0.0f);
    for (int k_start = 0; k_start < kDuQuantBlock;
         k_start += kDuQuantTile) {
      for (int index = threadIdx.x; index < kDuQuantTile * kDuQuantTile;
           index += blockDim.x) {
        const int local_row = index / kDuQuantTile;
        const int local_k = index - local_row * kDuQuantTile;
        const int feature_block = feature_group + local_row;
        __nv_bfloat16 value = __float2bfloat16(0.0f);
        if (local_row < BlocksPerCta && feature_block < blocks_per_row) {
          const int feature =
              feature_block * kDuQuantBlock + k_start + local_k;
          const float normed = __fmul_rn(
              __bfloat162float(cached[feature]), inverse);
          const float gain = __fadd_rn(
              1.0f, load_norm_parameter(weight, feature));
          const __nv_bfloat16 visible = __float2bfloat16_rn(
              __fmul_rn(normed, gain));
          value = __float2bfloat16_rn(
              __bfloat162float(visible) /
              __bfloat162float(smooth[feature]));
        }
        a_tile[index] = value;
      }
      __syncthreads();
      if (warp < kDuQuantWarps) {
        wmma::fragment<wmma::matrix_a, kDuQuantTile, kDuQuantTile,
                       kDuQuantTile, __nv_bfloat16, wmma::row_major>
            a_fragment;
        wmma::fragment<wmma::matrix_b, kDuQuantTile, kDuQuantTile,
                       kDuQuantTile, __nv_bfloat16, wmma::row_major>
            b_fragment;
        wmma::load_matrix_sync(a_fragment, a_tile, kDuQuantTile);
        wmma::load_matrix_sync(
            b_fragment,
            rotation + k_start * kDuQuantBlock + warp * kDuQuantTile,
            kDuQuantBlock);
        wmma::mma_sync(accumulator, a_fragment, b_fragment, accumulator);
      }
      __syncthreads();
    }
    if (warp < kDuQuantWarps) {
      wmma::store_matrix_sync(
          c_tile[warp], accumulator, kDuQuantTile, wmma::mem_row_major);
    }
    __syncthreads();
    for (int index = threadIdx.x;
         index < kDuQuantTile * kDuQuantBlock; index += blockDim.x) {
      const int local_row = index / kDuQuantBlock;
      const int column = index - local_row * kDuQuantBlock;
      const int feature_block = feature_group + local_row;
      if (local_row < BlocksPerCta && feature_block < blocks_per_row) {
        const int source_warp = column / kDuQuantTile;
        const int source_column = column % kDuQuantTile;
        const int feature = feature_block * kDuQuantBlock + column;
        output[row * columns + feature] = __float2bfloat16_rn(
            c_tile[source_warp]
                  [local_row * kDuQuantTile + source_column]);
      }
    }
    __syncthreads();
  }
#endif
}

template <int QMax, bool PackInt4, typename WeightT, bool WarpReduce>
__global__ void rmsnorm_given_inverse_quantize_kernel(
    const __nv_bfloat16* input, const WeightT* weight,
    const float* inverse_rms, float* scales, std::uint8_t* packed,
    std::int8_t* qinput, std::int64_t columns,
    std::int64_t packed_columns) {
  const std::int64_t row = blockIdx.x;
  const float inverse = inverse_rms[row];
  __shared__ __nv_bfloat16 normalized[kSingleReadMaxColumns];
  __shared__ float reductions[kThreads];
  float local_max = 0.0f;
  for (std::int64_t column = threadIdx.x; column < columns;
       column += blockDim.x) {
    const float value = __bfloat162float(input[row * columns + column]);
    const float normed = __fmul_rn(value, inverse);
    const float gain = __fadd_rn(1.0f, load_norm_parameter(weight, column));
    const __nv_bfloat16 rounded = __float2bfloat16_rn(
        __fmul_rn(normed, gain));
    normalized[column] = rounded;
    local_max = fmaxf(local_max, fabsf(__bfloat162float(rounded)));
  }
  float maximum;
  if constexpr (WarpReduce) {
    maximum = block_max_warp_reduce_256(local_max, reductions);
  } else {
    reductions[threadIdx.x] = local_max;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
      if (threadIdx.x < stride) {
        reductions[threadIdx.x] = fmaxf(
            reductions[threadIdx.x], reductions[threadIdx.x + stride]);
      }
      __syncthreads();
    }
    maximum = reductions[0];
  }
  const float scale = __fdividef(
      fmaxf(maximum, 1.0e-8f), static_cast<float>(QMax));
  if (threadIdx.x == 0) scales[row] = scale;
  __syncthreads();
  if constexpr (PackInt4) {
    for (std::int64_t packed_column = threadIdx.x;
         packed_column < packed_columns; packed_column += blockDim.x) {
      const std::int64_t first = 2 * packed_column;
      const int low = max(-7, min(7, __float2int_rn(
          __bfloat162float(normalized[first]) / scale)));
      int high = 0;
      if (first + 1 < columns) {
        high = max(-7, min(7, __float2int_rn(
            __bfloat162float(normalized[first + 1]) / scale)));
      }
      packed[row * packed_columns + packed_column] =
          (static_cast<std::uint8_t>(low) & 0xF) |
          ((static_cast<std::uint8_t>(high) & 0xF) << 4);
    }
  } else {
    for (std::int64_t column = threadIdx.x; column < columns;
         column += blockDim.x) {
      qinput[row * columns + column] = static_cast<std::int8_t>(
          max(-127, min(127, __float2int_rn(
              __bfloat162float(normalized[column]) / scale))));
    }
  }
}

template <int QMax, bool PackInt4, typename ParamT, bool WarpReduce>
__global__ void adarms_given_inverse_quantize_kernel(
    const __nv_bfloat16* input, const ParamT* modulation_scale,
    const ParamT* modulation_shift, const float* inverse_rms,
    float* scales, std::uint8_t* packed, std::int8_t* qinput,
    std::int64_t columns, std::int64_t packed_columns) {
  const std::int64_t row = blockIdx.x;
  const float inverse = inverse_rms[row];
  __shared__ __nv_bfloat16 normalized[kSingleReadMaxColumns];
  __shared__ float reductions[kThreads];
  float local_max = 0.0f;
  for (std::int64_t column = threadIdx.x; column < columns;
       column += blockDim.x) {
    const float value = __bfloat162float(input[row * columns + column]);
    const float normed = __fmul_rn(value, inverse);
    const float gain = __fadd_rn(
        1.0f, load_norm_parameter(modulation_scale, column));
    const float affine = __fmul_rn(normed, gain);
    const __nv_bfloat16 rounded = __float2bfloat16_rn(__fadd_rn(
        affine, load_norm_parameter(modulation_shift, column)));
    normalized[column] = rounded;
    local_max = fmaxf(local_max, fabsf(__bfloat162float(rounded)));
  }
  float maximum;
  if constexpr (WarpReduce) {
    maximum = block_max_warp_reduce_256(local_max, reductions);
  } else {
    reductions[threadIdx.x] = local_max;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
      if (threadIdx.x < stride) {
        reductions[threadIdx.x] = fmaxf(
            reductions[threadIdx.x], reductions[threadIdx.x + stride]);
      }
      __syncthreads();
    }
    maximum = reductions[0];
  }
  const float scale = __fdividef(
      fmaxf(maximum, 1.0e-8f), static_cast<float>(QMax));
  if (threadIdx.x == 0) scales[row] = scale;
  __syncthreads();
  if constexpr (PackInt4) {
    for (std::int64_t packed_column = threadIdx.x;
         packed_column < packed_columns; packed_column += blockDim.x) {
      const std::int64_t first = 2 * packed_column;
      const int low = max(-7, min(7, __float2int_rn(
          __bfloat162float(normalized[first]) / scale)));
      int high = 0;
      if (first + 1 < columns) {
        high = max(-7, min(7, __float2int_rn(
            __bfloat162float(normalized[first + 1]) / scale)));
      }
      packed[row * packed_columns + packed_column] =
          (static_cast<std::uint8_t>(low) & 0xF) |
          ((static_cast<std::uint8_t>(high) & 0xF) << 4);
    }
  } else {
    for (std::int64_t column = threadIdx.x; column < columns;
         column += blockDim.x) {
      qinput[row * columns + column] = static_cast<std::int8_t>(
          max(-127, min(127, __float2int_rn(
              __bfloat162float(normalized[column]) / scale))));
    }
  }
}

template <typename WeightT>
__global__ void rmsnorm_given_inverse_bf16_kernel(
    const __nv_bfloat16* input, const WeightT* weight,
    const float* inverse_rms, __nv_bfloat16* output,
    std::int64_t columns) {
  const std::int64_t row = blockIdx.x;
  const float inverse = inverse_rms[row];
  for (std::int64_t column = threadIdx.x; column < columns;
       column += blockDim.x) {
    const std::int64_t index = row * columns + column;
    const float value = __bfloat162float(input[index]);
    const float normed = __fmul_rn(value, inverse);
    const float gain = __fadd_rn(1.0f, load_norm_parameter(weight, column));
    output[index] = __float2bfloat16_rn(__fmul_rn(normed, gain));
  }
}

template <typename ParamT>
__global__ void adarms_given_inverse_bf16_kernel(
    const __nv_bfloat16* input, const ParamT* modulation_scale,
    const ParamT* modulation_shift, const float* inverse_rms,
    __nv_bfloat16* output, std::int64_t columns) {
  const std::int64_t row = blockIdx.x;
  const float inverse = inverse_rms[row];
  for (std::int64_t column = threadIdx.x; column < columns;
       column += blockDim.x) {
    const std::int64_t index = row * columns + column;
    const float value = __bfloat162float(input[index]);
    const float normed = __fmul_rn(value, inverse);
    const float gain = __fadd_rn(
        1.0f, load_norm_parameter(modulation_scale, column));
    const float affine = __fmul_rn(normed, gain);
    output[index] = __float2bfloat16_rn(__fadd_rn(
        affine, load_norm_parameter(modulation_shift, column)));
  }
}

void check_common(const torch::Tensor& input,
                  const torch::Tensor& weight,
                  const torch::Tensor& inverse_rms,
                  double epsilon) {
  TORCH_CHECK(input.is_cuda() && weight.is_cuda() && inverse_rms.is_cuda(), "RMSNorm tensors must be CUDA");
  TORCH_CHECK(input.is_contiguous() && weight.is_contiguous() && inverse_rms.is_contiguous(),
              "RMSNorm tensors must be contiguous");
  TORCH_CHECK(input.dim() == 2 && weight.dim() == 1 && inverse_rms.dim() == 1,
              "RMSNorm expects input [M,K], weight [K], inverse_rms [M]");
  TORCH_CHECK(input.scalar_type() == torch::kBFloat16 &&
                  (weight.scalar_type() == torch::kBFloat16 ||
                   weight.scalar_type() == torch::kFloat32) &&
                  inverse_rms.scalar_type() == torch::kFloat32,
              "production RMSNorm fusion requires BF16 input, BF16/FP32 weight, and FP32 workspace");
  TORCH_CHECK(weight.numel() == input.size(1) && inverse_rms.numel() == input.size(0),
              "RMSNorm dimensions do not match");
  TORCH_CHECK(input.device() == weight.device() && input.device() == inverse_rms.device(),
              "RMSNorm tensors must be on the same device");
  TORCH_CHECK(epsilon > 0.0, "RMSNorm epsilon must be positive");
}

void check_adarms_common(const torch::Tensor& input,
                         const torch::Tensor& modulation_scale,
                         const torch::Tensor& modulation_shift,
                         const torch::Tensor& inverse_rms,
                         double epsilon) {
  TORCH_CHECK(input.is_cuda() && modulation_scale.is_cuda() &&
                  modulation_shift.is_cuda() && inverse_rms.is_cuda(),
              "AdaRMS tensors must be CUDA");
  TORCH_CHECK(input.is_contiguous() && modulation_scale.is_contiguous() &&
                  modulation_shift.is_contiguous() && inverse_rms.is_contiguous(),
              "AdaRMS tensors must be contiguous");
  TORCH_CHECK(input.dim() == 2 && modulation_scale.dim() == 1 &&
                  modulation_shift.dim() == 1 && inverse_rms.dim() == 1,
              "AdaRMS expects input [M,K], scale/shift [K], inverse_rms [M]");
  TORCH_CHECK(input.scalar_type() == torch::kBFloat16 &&
                  modulation_scale.scalar_type() == modulation_shift.scalar_type() &&
                  (modulation_scale.scalar_type() == torch::kBFloat16 ||
                   modulation_scale.scalar_type() == torch::kFloat32) &&
                  inverse_rms.scalar_type() == torch::kFloat32,
              "production AdaRMS fusion requires BF16 input, matching BF16/FP32 parameters, and FP32 workspace");
  TORCH_CHECK(modulation_scale.numel() == input.size(1) &&
                  modulation_shift.numel() == input.size(1) &&
                  inverse_rms.numel() == input.size(0),
              "AdaRMS dimensions do not match");
  TORCH_CHECK(input.device() == modulation_scale.device() &&
                  input.device() == modulation_shift.device() &&
                  input.device() == inverse_rms.device(),
              "AdaRMS tensors must be on the same device");
  TORCH_CHECK(epsilon > 0.0, "AdaRMS epsilon must be positive");
}

}  // namespace

void rms_inverse_out_cuda(
    torch::Tensor input, double epsilon, torch::Tensor inverse_rms) {
  TORCH_CHECK(input.is_cuda() && inverse_rms.is_cuda(),
              "RMS inverse tensors must be CUDA");
  TORCH_CHECK(input.is_contiguous() && inverse_rms.is_contiguous() &&
                  input.dim() == 2 && inverse_rms.dim() == 1 &&
                  input.scalar_type() == torch::kBFloat16 &&
                  inverse_rms.scalar_type() == torch::kFloat32 &&
                  inverse_rms.numel() == input.size(0) &&
                  input.device() == inverse_rms.device() && epsilon > 0.0 &&
                  input.size(1) % 4 == 0,
              "invalid RMS inverse shape, dtype, device, or epsilon");
  c10::cuda::CUDAGuard guard(input.device());
  // The exact ATen launch topology is 64x8 for the 10x1024 flow shape and
  // 32x16 for the 968x2048 prefix shape. The former performs an inter-warp
  // shared-memory combine before the final warp shuffle reduction.
  const int outputs_per_block = input.size(1) == 1024 ? 8 : 16;
  const int reduction_threads = input.size(1) == 1024 ? 64 : 32;
  const int blocks =
      (input.size(0) + outputs_per_block - 1) / outputs_per_block;
  rms_inverse_kernel<<<
      blocks, dim3(reduction_threads, outputs_per_block), 0,
      c10::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(
          input.data_ptr<at::BFloat16>()),
      inverse_rms.data_ptr<float>(), input.size(0), input.size(1),
      static_cast<float>(epsilon), false);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void rms_mean_out_cuda(torch::Tensor input, torch::Tensor mean) {
  TORCH_CHECK(input.is_cuda() && mean.is_cuda() && input.is_contiguous() &&
                  mean.is_contiguous() && input.dim() == 2 && mean.dim() == 1 &&
                  input.scalar_type() == torch::kBFloat16 &&
                  mean.scalar_type() == torch::kFloat32 &&
                  mean.numel() == input.size(0) && input.device() == mean.device() &&
                  input.size(1) % 4 == 0,
              "invalid RMS mean shape, dtype, or device");
  c10::cuda::CUDAGuard guard(input.device());
  const int outputs_per_block = input.size(1) == 1024 ? 8 : 16;
  const int reduction_threads = input.size(1) == 1024 ? 64 : 32;
  const int blocks =
      (input.size(0) + outputs_per_block - 1) / outputs_per_block;
  rms_inverse_kernel<<<
      blocks, dim3(reduction_threads, outputs_per_block), 0,
      c10::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(input.data_ptr<at::BFloat16>()),
      mean.data_ptr<float>(), input.size(0), input.size(1), 0.0f, true);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void rmsnorm_given_inverse_bf16_out_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor inverse_rms,
    torch::Tensor output) {
  TORCH_CHECK(input.is_cuda() && weight.is_cuda() && inverse_rms.is_cuda() &&
                  output.is_cuda(),
              "exact BF16 RMSNorm tensors must be CUDA");
  TORCH_CHECK(input.is_contiguous() && weight.is_contiguous() &&
                  inverse_rms.is_contiguous() && output.is_contiguous(),
              "exact BF16 RMSNorm tensors must be contiguous");
  TORCH_CHECK(input.dim() == 2 && input.scalar_type() == torch::kBFloat16 &&
                  weight.dim() == 1 &&
                  (weight.scalar_type() == torch::kBFloat16 ||
                   weight.scalar_type() == torch::kFloat32) &&
                  inverse_rms.dim() == 1 &&
                  inverse_rms.scalar_type() == torch::kFloat32 &&
                  output.sizes() == input.sizes() &&
                  output.scalar_type() == torch::kBFloat16,
              "invalid exact BF16 RMSNorm dtypes or ranks");
  const auto rows = input.size(0);
  const auto columns = input.size(1);
  TORCH_CHECK(columns <= kSingleReadMaxColumns && weight.numel() == columns &&
                  inverse_rms.numel() == rows,
              "exact BF16 RMSNorm shape mismatch");
  TORCH_CHECK(input.device() == weight.device() &&
                  input.device() == inverse_rms.device() &&
                  input.device() == output.device(),
              "exact BF16 RMSNorm device mismatch");
  c10::cuda::CUDAGuard guard(input.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
#define DYQ_LAUNCH_BF16_RMS(WeightType, WeightPointer)                         \
  rmsnorm_given_inverse_bf16_kernel<WeightType>                               \
      <<<rows, kThreads, 0, stream>>>(                                        \
          reinterpret_cast<const __nv_bfloat16*>(                             \
              input.data_ptr<at::BFloat16>()),                                \
          WeightPointer, inverse_rms.data_ptr<float>(),                       \
          reinterpret_cast<__nv_bfloat16*>(output.data_ptr<at::BFloat16>()),  \
          columns)
  if (weight.scalar_type() == torch::kBFloat16) {
    DYQ_LAUNCH_BF16_RMS(
        __nv_bfloat16,
        reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr<at::BFloat16>()));
  } else {
    DYQ_LAUNCH_BF16_RMS(float, weight.data_ptr<float>());
  }
#undef DYQ_LAUNCH_BF16_RMS
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void adarms_given_inverse_bf16_out_cuda(
    torch::Tensor input, torch::Tensor modulation_scale,
    torch::Tensor modulation_shift, torch::Tensor inverse_rms,
    torch::Tensor output) {
  TORCH_CHECK(input.is_cuda() && modulation_scale.is_cuda() &&
                  modulation_shift.is_cuda() && inverse_rms.is_cuda() &&
                  output.is_cuda(),
              "exact BF16 AdaRMS tensors must be CUDA");
  TORCH_CHECK(input.is_contiguous() && modulation_scale.is_contiguous() &&
                  modulation_shift.is_contiguous() && inverse_rms.is_contiguous() &&
                  output.is_contiguous(),
              "exact BF16 AdaRMS tensors must be contiguous");
  TORCH_CHECK(input.dim() == 2 && input.scalar_type() == torch::kBFloat16 &&
                  modulation_scale.dim() == 1 && modulation_shift.dim() == 1 &&
                  modulation_scale.scalar_type() == modulation_shift.scalar_type() &&
                  (modulation_scale.scalar_type() == torch::kBFloat16 ||
                   modulation_scale.scalar_type() == torch::kFloat32) &&
                  inverse_rms.dim() == 1 &&
                  inverse_rms.scalar_type() == torch::kFloat32 &&
                  output.sizes() == input.sizes() &&
                  output.scalar_type() == torch::kBFloat16,
              "invalid exact BF16 AdaRMS dtypes or ranks");
  const auto rows = input.size(0);
  const auto columns = input.size(1);
  TORCH_CHECK(columns <= kSingleReadMaxColumns &&
                  modulation_scale.numel() == columns &&
                  modulation_shift.numel() == columns &&
                  inverse_rms.numel() == rows,
              "exact BF16 AdaRMS shape mismatch");
  TORCH_CHECK(input.device() == modulation_scale.device() &&
                  input.device() == modulation_shift.device() &&
                  input.device() == inverse_rms.device() &&
                  input.device() == output.device(),
              "exact BF16 AdaRMS device mismatch");
  c10::cuda::CUDAGuard guard(input.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
#define DYQ_LAUNCH_BF16_ADARMS(ParamType, ScalePointer, ShiftPointer)           \
  adarms_given_inverse_bf16_kernel<ParamType>                                 \
      <<<rows, kThreads, 0, stream>>>(                                        \
          reinterpret_cast<const __nv_bfloat16*>(                             \
              input.data_ptr<at::BFloat16>()),                                \
          ScalePointer, ShiftPointer, inverse_rms.data_ptr<float>(),           \
          reinterpret_cast<__nv_bfloat16*>(output.data_ptr<at::BFloat16>()),  \
          columns)
  if (modulation_scale.scalar_type() == torch::kBFloat16) {
    DYQ_LAUNCH_BF16_ADARMS(
        __nv_bfloat16,
        reinterpret_cast<const __nv_bfloat16*>(
            modulation_scale.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(
            modulation_shift.data_ptr<at::BFloat16>()));
  } else {
    DYQ_LAUNCH_BF16_ADARMS(
        float, modulation_scale.data_ptr<float>(),
        modulation_shift.data_ptr<float>());
  }
#undef DYQ_LAUNCH_BF16_ADARMS
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void rmsnorm_given_inverse_quantize_out_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor inverse_rms,
    torch::Tensor scale, torch::Tensor output, std::int64_t bits) {
  TORCH_CHECK(input.is_cuda() && weight.is_cuda() && inverse_rms.is_cuda() &&
                  scale.is_cuda() && output.is_cuda(),
              "exact RMSNorm quantization tensors must be CUDA");
  TORCH_CHECK(input.is_contiguous() && weight.is_contiguous() &&
                  inverse_rms.is_contiguous() && scale.is_contiguous() &&
                  output.is_contiguous(),
              "exact RMSNorm quantization tensors must be contiguous");
  TORCH_CHECK(input.dim() == 2 && input.scalar_type() == torch::kBFloat16 &&
                  weight.dim() == 1 &&
                  (weight.scalar_type() == torch::kBFloat16 ||
                   weight.scalar_type() == torch::kFloat32) &&
                  inverse_rms.dim() == 1 &&
                  inverse_rms.scalar_type() == torch::kFloat32 &&
                  scale.dim() == 1 && scale.scalar_type() == torch::kFloat32,
              "invalid exact RMSNorm quantization dtypes or ranks");
  const auto rows = input.size(0);
  const auto columns = input.size(1);
  TORCH_CHECK(columns <= kSingleReadMaxColumns && weight.numel() == columns &&
                  inverse_rms.numel() == rows && scale.numel() == rows,
              "exact RMSNorm quantization shape mismatch");
  TORCH_CHECK(input.device() == weight.device() &&
                  input.device() == inverse_rms.device() &&
                  input.device() == scale.device() &&
                  input.device() == output.device(),
              "exact RMSNorm quantization device mismatch");
  const bool pack_int4 = bits == 4;
  TORCH_CHECK(pack_int4 || bits == 8, "exact RMSNorm supports A4/A8");
  TORCH_CHECK(
      pack_int4
          ? (output.scalar_type() == torch::kUInt8 && output.dim() == 2 &&
             output.size(0) == rows && output.size(1) == (columns + 1) / 2)
          : (output.scalar_type() == torch::kInt8 && output.sizes() == input.sizes()),
      "exact RMSNorm quantization output shape/dtype mismatch");
  c10::cuda::CUDAGuard guard(input.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
#define DYQ_LAUNCH_EXACT_RMS(WeightType, WeightPointer)                         \
  if (pack_int4) {                                                              \
    rmsnorm_given_inverse_quantize_kernel<7, true, WeightType, true>            \
        <<<rows, kThreads, 0, stream>>>(                                        \
            reinterpret_cast<const __nv_bfloat16*>(                             \
                input.data_ptr<at::BFloat16>()),                                \
            WeightPointer, inverse_rms.data_ptr<float>(),                       \
            scale.data_ptr<float>(), output.data_ptr<std::uint8_t>(), nullptr,  \
            columns, output.size(1));                                           \
  } else {                                                                      \
    rmsnorm_given_inverse_quantize_kernel<127, false, WeightType, true>         \
        <<<rows, kThreads, 0, stream>>>(                                        \
            reinterpret_cast<const __nv_bfloat16*>(                             \
                input.data_ptr<at::BFloat16>()),                                \
            WeightPointer, inverse_rms.data_ptr<float>(),                       \
            scale.data_ptr<float>(), nullptr, output.data_ptr<std::int8_t>(),   \
            columns, 0);                                                        \
  }
  if (weight.scalar_type() == torch::kBFloat16) {
    DYQ_LAUNCH_EXACT_RMS(
        __nv_bfloat16,
        reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr<at::BFloat16>()));
  } else {
    DYQ_LAUNCH_EXACT_RMS(float, weight.data_ptr<float>());
  }
#undef DYQ_LAUNCH_EXACT_RMS
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void adarms_given_inverse_quantize_out_cuda(
    torch::Tensor input, torch::Tensor modulation_scale,
    torch::Tensor modulation_shift, torch::Tensor inverse_rms,
    torch::Tensor scale, torch::Tensor output, std::int64_t bits) {
  TORCH_CHECK(input.is_cuda() && modulation_scale.is_cuda() &&
                  modulation_shift.is_cuda() && inverse_rms.is_cuda() &&
                  scale.is_cuda() && output.is_cuda(),
              "exact AdaRMS quantization tensors must be CUDA");
  TORCH_CHECK(input.is_contiguous() && modulation_scale.is_contiguous() &&
                  modulation_shift.is_contiguous() && inverse_rms.is_contiguous() &&
                  scale.is_contiguous() && output.is_contiguous(),
              "exact AdaRMS quantization tensors must be contiguous");
  TORCH_CHECK(input.dim() == 2 && input.scalar_type() == torch::kBFloat16 &&
                  modulation_scale.dim() == 1 && modulation_shift.dim() == 1 &&
                  modulation_scale.scalar_type() == modulation_shift.scalar_type() &&
                  (modulation_scale.scalar_type() == torch::kBFloat16 ||
                   modulation_scale.scalar_type() == torch::kFloat32) &&
                  inverse_rms.dim() == 1 &&
                  inverse_rms.scalar_type() == torch::kFloat32,
              "invalid exact AdaRMS quantization dtypes or ranks");
  TORCH_CHECK(scale.is_contiguous() &&
                  output.is_contiguous() && scale.scalar_type() == torch::kFloat32 &&
                  scale.numel() == input.size(0),
              "invalid exact AdaRMS quantization outputs");
  const auto rows = input.size(0);
  const auto columns = input.size(1);
  TORCH_CHECK(columns <= kSingleReadMaxColumns,
              "exact AdaRMS quantization supports K<=2048");
  TORCH_CHECK(modulation_scale.numel() == columns &&
                  modulation_shift.numel() == columns &&
                  inverse_rms.numel() == rows &&
                  input.device() == modulation_scale.device() &&
                  input.device() == modulation_shift.device() &&
                  input.device() == inverse_rms.device() &&
                  input.device() == scale.device() && input.device() == output.device(),
              "exact AdaRMS quantization shape/device mismatch");
  const bool pack_int4 = bits == 4;
  TORCH_CHECK(pack_int4 || bits == 8, "exact AdaRMS supports A4/A8");
  TORCH_CHECK(
      pack_int4
          ? (output.scalar_type() == torch::kUInt8 && output.dim() == 2 &&
             output.size(0) == rows && output.size(1) == (columns + 1) / 2)
          : (output.scalar_type() == torch::kInt8 && output.sizes() == input.sizes()),
      "exact AdaRMS quantization output shape/dtype mismatch");
  c10::cuda::CUDAGuard guard(input.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  const auto* input_pointer = reinterpret_cast<const __nv_bfloat16*>(
      input.data_ptr<at::BFloat16>());
#define DYQ_LAUNCH_EXACT_ADARMS(ParamType, ScalePointer, ShiftPointer)          \
  if (pack_int4) {                                                              \
    adarms_given_inverse_quantize_kernel<7, true, ParamType, true>              \
        <<<rows, kThreads, 0, stream>>>(                                        \
            input_pointer, ScalePointer, ShiftPointer,                          \
            inverse_rms.data_ptr<float>(), scale.data_ptr<float>(),             \
            output.data_ptr<std::uint8_t>(), nullptr, columns, output.size(1));  \
  } else {                                                                      \
    adarms_given_inverse_quantize_kernel<127, false, ParamType, true>           \
        <<<rows, kThreads, 0, stream>>>(                                        \
            input_pointer, ScalePointer, ShiftPointer,                          \
            inverse_rms.data_ptr<float>(), scale.data_ptr<float>(), nullptr,    \
            output.data_ptr<std::int8_t>(), columns, 0);                        \
  }
  if (modulation_scale.scalar_type() == torch::kBFloat16) {
    DYQ_LAUNCH_EXACT_ADARMS(
        __nv_bfloat16,
        reinterpret_cast<const __nv_bfloat16*>(
            modulation_scale.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(
            modulation_shift.data_ptr<at::BFloat16>()));
  } else {
    DYQ_LAUNCH_EXACT_ADARMS(
        float, modulation_scale.data_ptr<float>(),
        modulation_shift.data_ptr<float>());
  }
#undef DYQ_LAUNCH_EXACT_ADARMS
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void rmsnorm_quantize_pack_int4_out_cuda(
    torch::Tensor input, torch::Tensor weight, double epsilon,
    torch::Tensor inverse_rms, torch::Tensor scale, torch::Tensor packed,
    std::int64_t threads) {
  check_common(input, weight, inverse_rms, epsilon);
  TORCH_CHECK(scale.is_cuda() && packed.is_cuda() && scale.is_contiguous() && packed.is_contiguous(),
              "A4 outputs must be contiguous CUDA tensors");
  TORCH_CHECK(scale.scalar_type() == torch::kFloat32 && packed.scalar_type() == torch::kUInt8,
              "A4 scale must be FP32 and packed output uint8");
  TORCH_CHECK(scale.numel() == input.size(0) && packed.dim() == 2 &&
                  packed.size(0) == input.size(0) && packed.size(1) == (input.size(1) + 1) / 2,
              "A4 RMSNorm output dimensions do not match");
  c10::cuda::CUDAGuard guard(input.device());
  const auto rows = input.size(0);
  const auto columns = input.size(1);
  TORCH_CHECK(threads == 256 || threads == 512 || threads == 1024,
              "single-read RMSNorm threads must be 256, 512 or 1024");
  if (columns == 1024 || columns == 2048) {
#define DYQ_LAUNCH_RMS_A4(Threads, WeightType, WeightPointer)                \
    rmsnorm_quantize_single_read_kernel<                                    \
        Threads, 7, true, false, WeightType><<<                              \
        rows, Threads, 0, c10::cuda::getCurrentCUDAStream()>>>(              \
        reinterpret_cast<const __nv_bfloat16*>(                              \
            input.data_ptr<at::BFloat16>()),                                 \
        WeightPointer, inverse_rms.data_ptr<float>(), scale.data_ptr<float>(),\
        packed.data_ptr<std::uint8_t>(), nullptr, nullptr, nullptr, columns,  \
        packed.size(1), static_cast<float>(epsilon))
    if (weight.scalar_type() == torch::kBFloat16) {
      const auto* weight_pointer = reinterpret_cast<const __nv_bfloat16*>(
          weight.data_ptr<at::BFloat16>());
      if (threads == 256) {
        DYQ_LAUNCH_RMS_A4(256, __nv_bfloat16, weight_pointer);
      } else if (threads == 512) {
        DYQ_LAUNCH_RMS_A4(512, __nv_bfloat16, weight_pointer);
      } else {
        DYQ_LAUNCH_RMS_A4(1024, __nv_bfloat16, weight_pointer);
      }
    } else {
      const auto* weight_pointer = weight.data_ptr<float>();
      if (threads == 256) {
        DYQ_LAUNCH_RMS_A4(256, float, weight_pointer);
      } else if (threads == 512) {
        DYQ_LAUNCH_RMS_A4(512, float, weight_pointer);
      } else {
        DYQ_LAUNCH_RMS_A4(1024, float, weight_pointer);
      }
    }
#undef DYQ_LAUNCH_RMS_A4
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
  rmsnorm_statistics_kernel<7><<<rows, kThreads, 0, c10::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(input.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr<at::BFloat16>()),
      inverse_rms.data_ptr<float>(), scale.data_ptr<float>(), rows, columns, static_cast<float>(epsilon));
  rmsnorm_pack_int4_kernel<<<rows, kThreads, 0, c10::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(input.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr<at::BFloat16>()),
      inverse_rms.data_ptr<float>(), scale.data_ptr<float>(), packed.data_ptr<std::uint8_t>(),
      columns, packed.size(1));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void rmsnorm_quantize_int8_qserve_out_cuda(
    torch::Tensor input, torch::Tensor weight, double epsilon,
    torch::Tensor inverse_rms, torch::Tensor float_scale,
    torch::Tensor qinput, torch::Tensor half_scale, torch::Tensor scaled_sum) {
  check_common(input, weight, inverse_rms, epsilon);
  TORCH_CHECK(float_scale.is_cuda() && qinput.is_cuda() && half_scale.is_cuda() && scaled_sum.is_cuda(),
              "A8 outputs must be CUDA");
  TORCH_CHECK(float_scale.is_contiguous() && qinput.is_contiguous() && half_scale.is_contiguous() && scaled_sum.is_contiguous(),
              "A8 outputs must be contiguous");
  TORCH_CHECK(float_scale.scalar_type() == torch::kFloat32 && qinput.scalar_type() == torch::kInt8 &&
                  half_scale.scalar_type() == torch::kFloat16 && scaled_sum.scalar_type() == torch::kFloat16,
              "invalid A8 RMSNorm output dtypes");
  TORCH_CHECK(float_scale.numel() == input.size(0) && half_scale.numel() == input.size(0) &&
                  scaled_sum.numel() == input.size(0) && qinput.sizes() == input.sizes(),
              "A8 RMSNorm output dimensions do not match");
  c10::cuda::CUDAGuard guard(input.device());
  const auto rows = input.size(0);
  const auto columns = input.size(1);
  if (columns == 1024 || columns == 2048) {
    if (weight.scalar_type() == torch::kBFloat16) {
      rmsnorm_quantize_single_read_kernel<
          kThreads, 127, false, true, __nv_bfloat16><<<
          rows, kThreads, 0, c10::cuda::getCurrentCUDAStream()>>>(
          reinterpret_cast<const __nv_bfloat16*>(
              input.data_ptr<at::BFloat16>()),
          reinterpret_cast<const __nv_bfloat16*>(
              weight.data_ptr<at::BFloat16>()),
          inverse_rms.data_ptr<float>(), float_scale.data_ptr<float>(), nullptr,
          qinput.data_ptr<std::int8_t>(),
          reinterpret_cast<__half*>(half_scale.data_ptr<at::Half>()),
          reinterpret_cast<__half*>(scaled_sum.data_ptr<at::Half>()),
          columns, 0, static_cast<float>(epsilon));
    } else {
      rmsnorm_quantize_single_read_kernel<kThreads, 127, false, true, float><<<
          rows, kThreads, 0, c10::cuda::getCurrentCUDAStream()>>>(
          reinterpret_cast<const __nv_bfloat16*>(
              input.data_ptr<at::BFloat16>()),
          weight.data_ptr<float>(), inverse_rms.data_ptr<float>(),
          float_scale.data_ptr<float>(), nullptr, qinput.data_ptr<std::int8_t>(),
          reinterpret_cast<__half*>(half_scale.data_ptr<at::Half>()),
          reinterpret_cast<__half*>(scaled_sum.data_ptr<at::Half>()),
          columns, 0, static_cast<float>(epsilon));
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
  rmsnorm_statistics_kernel<127><<<rows, kThreads, 0, c10::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(input.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr<at::BFloat16>()),
      inverse_rms.data_ptr<float>(), float_scale.data_ptr<float>(), rows, columns, static_cast<float>(epsilon));
  rmsnorm_quantize_int8_kernel<<<rows, kThreads, 0, c10::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(input.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr<at::BFloat16>()),
      inverse_rms.data_ptr<float>(), float_scale.data_ptr<float>(), qinput.data_ptr<std::int8_t>(),
      reinterpret_cast<__half*>(half_scale.data_ptr<at::Half>()),
      reinterpret_cast<__half*>(scaled_sum.data_ptr<at::Half>()), columns);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void rmsnorm_quantize_int8_signed_out_cuda(
    torch::Tensor input, torch::Tensor weight, double epsilon,
    torch::Tensor inverse_rms, torch::Tensor scale, torch::Tensor qinput,
    std::int64_t threads) {
  check_common(input, weight, inverse_rms, epsilon);
  TORCH_CHECK(scale.is_cuda() && qinput.is_cuda() &&
                  scale.is_contiguous() && qinput.is_contiguous(),
              "signed RMSNorm A8 outputs must be contiguous CUDA tensors");
  TORCH_CHECK(scale.scalar_type() == torch::kFloat32 &&
                  qinput.scalar_type() == torch::kInt8,
              "signed RMSNorm A8 requires FP32 scale and INT8 output");
  TORCH_CHECK(scale.numel() == input.size(0) && qinput.sizes() == input.sizes(),
              "signed RMSNorm A8 output dimensions do not match");
  const auto rows = input.size(0);
  const auto columns = input.size(1);
  TORCH_CHECK(columns == 1024 || columns == 2048,
              "signed RMSNorm A8 production path requires K=1024/2048");
  TORCH_CHECK(threads == 256 || threads == 512 || threads == 1024,
              "single-read RMSNorm threads must be 256, 512 or 1024");
  c10::cuda::CUDAGuard guard(input.device());
#define DYQ_LAUNCH_RMS_A8(Threads, WeightType, WeightPointer)                \
  rmsnorm_quantize_single_read_kernel<                                       \
      Threads, 127, false, false, WeightType><<<                             \
      rows, Threads, 0, c10::cuda::getCurrentCUDAStream()>>>(                \
      reinterpret_cast<const __nv_bfloat16*>(                                \
          input.data_ptr<at::BFloat16>()),                                   \
      WeightPointer, inverse_rms.data_ptr<float>(), scale.data_ptr<float>(),  \
      nullptr, qinput.data_ptr<std::int8_t>(), nullptr, nullptr, columns, 0,  \
      static_cast<float>(epsilon))
  if (weight.scalar_type() == torch::kBFloat16) {
    const auto* weight_pointer = reinterpret_cast<const __nv_bfloat16*>(
        weight.data_ptr<at::BFloat16>());
    if (threads == 256) {
      DYQ_LAUNCH_RMS_A8(256, __nv_bfloat16, weight_pointer);
    } else if (threads == 512) {
      DYQ_LAUNCH_RMS_A8(512, __nv_bfloat16, weight_pointer);
    } else {
      DYQ_LAUNCH_RMS_A8(1024, __nv_bfloat16, weight_pointer);
    }
  } else {
    const auto* weight_pointer = weight.data_ptr<float>();
    if (threads == 256) {
      DYQ_LAUNCH_RMS_A8(256, float, weight_pointer);
    } else if (threads == 512) {
      DYQ_LAUNCH_RMS_A8(512, float, weight_pointer);
    } else {
      DYQ_LAUNCH_RMS_A8(1024, float, weight_pointer);
    }
  }
#undef DYQ_LAUNCH_RMS_A8
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void rmsnorm_quantize_int8_signed_register_out_cuda(
    torch::Tensor input, torch::Tensor weight, double epsilon,
    torch::Tensor inverse_rms, torch::Tensor scale, torch::Tensor qinput) {
  check_common(input, weight, inverse_rms, epsilon);
  TORCH_CHECK(
      input.sizes() == torch::IntArrayRef({544, 2048}) &&
          qinput.sizes() == input.sizes() && scale.numel() == 544,
      "register Prefix RMSNorm-A8 supports only M544/K2048");
  TORCH_CHECK(
      scale.is_cuda() && qinput.is_cuda() && scale.is_contiguous() &&
          qinput.is_contiguous() && scale.scalar_type() == torch::kFloat32 &&
          qinput.scalar_type() == torch::kInt8 &&
          scale.device() == input.device() && qinput.device() == input.device(),
      "invalid register Prefix RMSNorm-A8 outputs");
  c10::cuda::CUDAGuard guard(input.device());
#define DYQ_LAUNCH_PREFIX_RMS_A8_REGISTER(WeightType, WeightPointer)         \
  rmsnorm_quantize_prefix_k2048_a8_register_kernel<WeightType>              \
      <<<544, 512, 0, c10::cuda::getCurrentCUDAStream()>>>(                 \
          reinterpret_cast<const __nv_bfloat16*>(                           \
              input.data_ptr<at::BFloat16>()),                              \
          WeightPointer, inverse_rms.data_ptr<float>(),                     \
          scale.data_ptr<float>(), qinput.data_ptr<std::int8_t>(),          \
          static_cast<float>(epsilon))
  if (weight.scalar_type() == torch::kBFloat16) {
    DYQ_LAUNCH_PREFIX_RMS_A8_REGISTER(
        __nv_bfloat16,
        reinterpret_cast<const __nv_bfloat16*>(
            weight.data_ptr<at::BFloat16>()));
  } else {
    DYQ_LAUNCH_PREFIX_RMS_A8_REGISTER(float, weight.data_ptr<float>());
  }
#undef DYQ_LAUNCH_PREFIX_RMS_A8_REGISTER
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void rmsnorm_quantize_dual_int4_register_out_cuda(
    torch::Tensor input, torch::Tensor weight, double epsilon,
    torch::Tensor inverse_rms, torch::Tensor scale,
    torch::Tensor low_plane, torch::Tensor high_plane) {
  check_common(input, weight, inverse_rms, epsilon);
  TORCH_CHECK(
      input.sizes() == torch::IntArrayRef({544, 2048}) &&
          scale.numel() == 544 &&
          low_plane.sizes() == torch::IntArrayRef({544, 1024}) &&
          high_plane.sizes() == low_plane.sizes(),
      "register Prefix RMSNorm dual-INT4 supports only M544/K2048");
  TORCH_CHECK(
      scale.is_cuda() && low_plane.is_cuda() && high_plane.is_cuda() &&
          scale.is_contiguous() && low_plane.is_contiguous() &&
          high_plane.is_contiguous() &&
          scale.scalar_type() == torch::kFloat32 &&
          low_plane.scalar_type() == torch::kUInt8 &&
          high_plane.scalar_type() == torch::kUInt8 &&
          scale.device() == input.device() &&
          low_plane.device() == input.device() &&
          high_plane.device() == input.device(),
      "invalid register Prefix RMSNorm dual-INT4 outputs");
  c10::cuda::CUDAGuard guard(input.device());
#define DYQ_LAUNCH_PREFIX_RMS_DUAL_REGISTER(WeightType, WeightPointer)       \
  rmsnorm_quantize_prefix_k2048_dual_int4_register_kernel<WeightType>       \
      <<<544, 512, 0, c10::cuda::getCurrentCUDAStream()>>>(                 \
          reinterpret_cast<const __nv_bfloat16*>(                           \
              input.data_ptr<at::BFloat16>()),                              \
          WeightPointer, inverse_rms.data_ptr<float>(),                     \
          scale.data_ptr<float>(), low_plane.data_ptr<std::uint8_t>(),      \
          high_plane.data_ptr<std::uint8_t>(), static_cast<float>(epsilon))
  if (weight.scalar_type() == torch::kBFloat16) {
    DYQ_LAUNCH_PREFIX_RMS_DUAL_REGISTER(
        __nv_bfloat16,
        reinterpret_cast<const __nv_bfloat16*>(
            weight.data_ptr<at::BFloat16>()));
  } else {
    DYQ_LAUNCH_PREFIX_RMS_DUAL_REGISTER(float, weight.data_ptr<float>());
  }
#undef DYQ_LAUNCH_PREFIX_RMS_DUAL_REGISTER
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void rmsnorm_quantize_dual_int4_out_cuda(
    torch::Tensor input, torch::Tensor weight, double epsilon,
    torch::Tensor inverse_rms, torch::Tensor scale,
    torch::Tensor low_plane, torch::Tensor high_plane,
    std::int64_t threads) {
  check_common(input, weight, inverse_rms, epsilon);
  TORCH_CHECK(
      scale.is_cuda() && low_plane.is_cuda() && high_plane.is_cuda() &&
          scale.is_contiguous() && low_plane.is_contiguous() &&
          high_plane.is_contiguous(),
      "dual-INT4 RMSNorm outputs must be contiguous CUDA tensors");
  TORCH_CHECK(
      scale.scalar_type() == torch::kFloat32 &&
          low_plane.scalar_type() == torch::kUInt8 &&
          high_plane.scalar_type() == torch::kUInt8,
      "dual-INT4 RMSNorm requires FP32 scale and UINT8 planes");
  const auto rows = input.size(0);
  const auto columns = input.size(1);
  const auto packed_columns = (columns + 1) / 2;
  TORCH_CHECK(
      scale.numel() == rows && low_plane.dim() == 2 &&
          low_plane.size(0) == rows &&
          low_plane.size(1) == packed_columns &&
          high_plane.sizes() == low_plane.sizes(),
      "dual-INT4 RMSNorm output dimensions do not match");
  TORCH_CHECK(
      columns == 2048,
      "dual-INT4 RMSNorm production path currently requires prefix K=2048");
  TORCH_CHECK(
      threads == 256 || threads == 512 || threads == 1024,
      "single-read dual-INT4 RMSNorm threads must be 256, 512 or 1024");
  TORCH_CHECK(
      scale.device() == input.device() &&
          low_plane.device() == input.device() &&
          high_plane.device() == input.device(),
      "dual-INT4 RMSNorm tensors must share one device");
  c10::cuda::CUDAGuard guard(input.device());
#define DYQ_LAUNCH_RMS_DUAL_A8(Threads, WeightType, WeightPointer)           \
  rmsnorm_quantize_dual_int4_single_read_kernel<                            \
      Threads, WeightType><<<                                               \
      rows, Threads, 0, c10::cuda::getCurrentCUDAStream()>>>(               \
      reinterpret_cast<const __nv_bfloat16*>(                               \
          input.data_ptr<at::BFloat16>()),                                  \
      WeightPointer, inverse_rms.data_ptr<float>(), scale.data_ptr<float>(), \
      low_plane.data_ptr<std::uint8_t>(),                                   \
      high_plane.data_ptr<std::uint8_t>(), columns, packed_columns,          \
      static_cast<float>(epsilon))
  if (weight.scalar_type() == torch::kBFloat16) {
    const auto* weight_pointer = reinterpret_cast<const __nv_bfloat16*>(
        weight.data_ptr<at::BFloat16>());
    if (threads == 256) {
      DYQ_LAUNCH_RMS_DUAL_A8(256, __nv_bfloat16, weight_pointer);
    } else if (threads == 512) {
      DYQ_LAUNCH_RMS_DUAL_A8(512, __nv_bfloat16, weight_pointer);
    } else {
      DYQ_LAUNCH_RMS_DUAL_A8(1024, __nv_bfloat16, weight_pointer);
    }
  } else {
    const auto* weight_pointer = weight.data_ptr<float>();
    if (threads == 256) {
      DYQ_LAUNCH_RMS_DUAL_A8(256, float, weight_pointer);
    } else if (threads == 512) {
      DYQ_LAUNCH_RMS_DUAL_A8(512, float, weight_pointer);
    } else {
      DYQ_LAUNCH_RMS_DUAL_A8(1024, float, weight_pointer);
    }
  }
#undef DYQ_LAUNCH_RMS_DUAL_A8
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void rmsnorm_bf16_out_cuda(
    torch::Tensor input, torch::Tensor weight, double epsilon,
    torch::Tensor inverse_rms, torch::Tensor output) {
  check_common(input, weight, inverse_rms, epsilon);
  TORCH_CHECK(output.is_cuda() && output.is_contiguous() && output.scalar_type() == torch::kBFloat16 &&
                  output.sizes() == input.sizes() && output.device() == input.device(),
              "RMSNorm A16 output must be contiguous BF16 with the input shape/device");
  c10::cuda::CUDAGuard guard(input.device());
  const auto rows = input.size(0);
  const auto columns = input.size(1);
  TORCH_CHECK(columns == 1024 || columns == 2048,
              "RMSNorm A16 production path requires K=1024/2048");
  if (weight.scalar_type() == torch::kBFloat16) {
    rmsnorm_bf16_single_read_exact_kernel<__nv_bfloat16><<<
        rows, kThreads, 0, c10::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(
            input.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(
            weight.data_ptr<at::BFloat16>()),
        inverse_rms.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(output.data_ptr<at::BFloat16>()),
        columns, static_cast<float>(epsilon));
  } else {
    rmsnorm_bf16_single_read_exact_kernel<float><<<
        rows, kThreads, 0, c10::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(
            input.data_ptr<at::BFloat16>()),
        weight.data_ptr<float>(), inverse_rms.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(output.data_ptr<at::BFloat16>()),
        columns, static_cast<float>(epsilon));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void rmsnorm_smooth_bf16_out_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor smooth,
    double epsilon, torch::Tensor inverse_rms, torch::Tensor output) {
  check_common(input, weight, inverse_rms, epsilon);
  TORCH_CHECK(smooth.is_cuda() && smooth.is_contiguous() &&
                  smooth.dim() == 1 &&
                  smooth.scalar_type() == torch::kBFloat16 &&
                  smooth.numel() == input.size(1) &&
                  smooth.device() == input.device(),
              "RMSNorm smoothing requires a matching BF16 [K] scale");
  TORCH_CHECK(output.is_cuda() && output.is_contiguous() &&
                  output.scalar_type() == torch::kBFloat16 &&
                  output.sizes() == input.sizes() &&
                  output.device() == input.device(),
              "smoothed RMSNorm output must match the BF16 input");
  c10::cuda::CUDAGuard guard(input.device());
  const auto rows = input.size(0);
  const auto columns = input.size(1);
  TORCH_CHECK(columns == 1024 || columns == 2048,
              "smoothed RMSNorm requires K=1024/2048");
  const auto* smooth_pointer = reinterpret_cast<const __nv_bfloat16*>(
      smooth.data_ptr<at::BFloat16>());
  auto* output_pointer = reinterpret_cast<__nv_bfloat16*>(
      output.data_ptr<at::BFloat16>());
  const auto* input_pointer = reinterpret_cast<const __nv_bfloat16*>(
      input.data_ptr<at::BFloat16>());
  if (weight.scalar_type() == torch::kBFloat16) {
    rmsnorm_smooth_bf16_single_read_exact_kernel<__nv_bfloat16><<<
        rows, kThreads, 0, c10::cuda::getCurrentCUDAStream()>>>(
        input_pointer,
        reinterpret_cast<const __nv_bfloat16*>(
            weight.data_ptr<at::BFloat16>()),
        smooth_pointer, inverse_rms.data_ptr<float>(), output_pointer,
        columns, static_cast<float>(epsilon));
  } else {
    rmsnorm_smooth_bf16_single_read_exact_kernel<float><<<
        rows, kThreads, 0, c10::cuda::getCurrentCUDAStream()>>>(
        input_pointer, weight.data_ptr<float>(), smooth_pointer,
        inverse_rms.data_ptr<float>(), output_pointer, columns,
        static_cast<float>(epsilon));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void rmsnorm_smooth_rotate32_bf16_out_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor smooth,
    torch::Tensor rotation, double epsilon, torch::Tensor inverse_rms,
    torch::Tensor output) {
  check_common(input, weight, inverse_rms, epsilon);
  TORCH_CHECK(
      smooth.is_cuda() && smooth.is_contiguous() &&
          smooth.scalar_type() == torch::kBFloat16 &&
          smooth.numel() == input.size(1) &&
          rotation.is_cuda() && rotation.is_contiguous() &&
          rotation.scalar_type() == torch::kBFloat16 &&
          rotation.sizes() == torch::IntArrayRef({32, 32}) &&
          output.is_cuda() && output.is_contiguous() &&
          output.scalar_type() == torch::kBFloat16 &&
          output.sizes() == input.sizes(),
      "fused Prefix RMSNorm/R1 requires BF16 smooth[K], rotation[32,32], "
      "and output[M,K]");
  TORCH_CHECK(
      input.size(1) == 2048,
      "fused Prefix RMSNorm/R1 is specialized for K2048");
  TORCH_CHECK(
      input.device() == smooth.device() &&
          input.device() == rotation.device() &&
          input.device() == output.device(),
      "fused Prefix RMSNorm/R1 tensors must share one device");
  c10::cuda::CUDAGuard guard(input.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  constexpr int kBlocksPerCta = 16;
  // Two warps are sufficient for each 16x32 R1 tile and ATen's K2048 RMS
  // tree uses only one warp. More threads remain idle across four WMMA
  // groups and make every exact CTA barrier more expensive.
  constexpr int kLaunchThreads = 64;
  const int grid = static_cast<int>(input.size(0));
  const auto* input_pointer = reinterpret_cast<const __nv_bfloat16*>(
      input.data_ptr<at::BFloat16>());
  const auto* smooth_pointer = reinterpret_cast<const __nv_bfloat16*>(
      smooth.data_ptr<at::BFloat16>());
  const auto* rotation_pointer = reinterpret_cast<const __nv_bfloat16*>(
      rotation.data_ptr<at::BFloat16>());
  auto* output_pointer = reinterpret_cast<__nv_bfloat16*>(
      output.data_ptr<at::BFloat16>());
  if (weight.scalar_type() == torch::kBFloat16) {
    rmsnorm_smooth_rotate32_bf16_single_read_exact_kernel<
        __nv_bfloat16, kBlocksPerCta, kLaunchThreads><<<
        grid, kLaunchThreads, 0, stream>>>(
        input_pointer,
        reinterpret_cast<const __nv_bfloat16*>(
            weight.data_ptr<at::BFloat16>()),
        smooth_pointer, rotation_pointer, inverse_rms.data_ptr<float>(),
        output_pointer, input.size(1), static_cast<float>(epsilon));
  } else {
    rmsnorm_smooth_rotate32_bf16_single_read_exact_kernel<
        float, kBlocksPerCta, kLaunchThreads><<<
        grid, kLaunchThreads, 0, stream>>>(
        input_pointer, weight.data_ptr<float>(), smooth_pointer,
        rotation_pointer, inverse_rms.data_ptr<float>(), output_pointer,
        input.size(1), static_cast<float>(epsilon));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void adarms_quantize_pack_int4_out_cuda(
    torch::Tensor input, torch::Tensor modulation_scale,
    torch::Tensor modulation_shift, double epsilon,
    torch::Tensor inverse_rms, torch::Tensor scale, torch::Tensor packed,
    std::int64_t threads) {
  check_adarms_common(input, modulation_scale, modulation_shift, inverse_rms, epsilon);
  TORCH_CHECK(scale.is_cuda() && packed.is_cuda() && scale.is_contiguous() && packed.is_contiguous(),
              "AdaRMS A4 outputs must be contiguous CUDA tensors");
  TORCH_CHECK(scale.scalar_type() == torch::kFloat32 && packed.scalar_type() == torch::kUInt8,
              "AdaRMS A4 scale must be FP32 and packed output uint8");
  TORCH_CHECK(scale.numel() == input.size(0) && packed.dim() == 2 &&
                  packed.size(0) == input.size(0) && packed.size(1) == (input.size(1) + 1) / 2,
              "AdaRMS A4 output dimensions do not match");
  c10::cuda::CUDAGuard guard(input.device());
  const auto rows = input.size(0);
  const auto columns = input.size(1);
  TORCH_CHECK(threads == 128 || threads == 256 || threads == 512 ||
                  threads == 1024,
              "single-read AdaRMS threads must be 128/256/512/1024; 128 "
              "selects the fixed 256-thread cached-RMS performance Oracle");
  if (columns == 1024 || columns == 2048) {
    if (columns == 1024 &&
        (threads == 128 || threads == 256 || threads == 512)) {
      if (modulation_scale.scalar_type() == torch::kBFloat16) {
        if (threads == 128) {
          adarms_quantize_flow_k1024_a4_register_kernel<
              256, __nv_bfloat16, false, true><<<rows, 256, 0,
              c10::cuda::getCurrentCUDAStream()>>>(
              reinterpret_cast<const __nv_bfloat16*>(
                  input.data_ptr<at::BFloat16>()),
              reinterpret_cast<const __nv_bfloat16*>(
                  modulation_scale.data_ptr<at::BFloat16>()),
              reinterpret_cast<const __nv_bfloat16*>(
                  modulation_shift.data_ptr<at::BFloat16>()),
              inverse_rms.data_ptr<float>(), scale.data_ptr<float>(),
              packed.data_ptr<std::uint8_t>(), static_cast<float>(epsilon));
        } else if (threads == 256) {
          adarms_quantize_flow_k1024_a4_register_kernel<
              256, __nv_bfloat16><<<rows, 256, 0,
              c10::cuda::getCurrentCUDAStream()>>>(
              reinterpret_cast<const __nv_bfloat16*>(
                  input.data_ptr<at::BFloat16>()),
              reinterpret_cast<const __nv_bfloat16*>(
                  modulation_scale.data_ptr<at::BFloat16>()),
              reinterpret_cast<const __nv_bfloat16*>(
                  modulation_shift.data_ptr<at::BFloat16>()),
              inverse_rms.data_ptr<float>(), scale.data_ptr<float>(),
              packed.data_ptr<std::uint8_t>(), static_cast<float>(epsilon));
        } else {
          adarms_quantize_flow_k1024_a4_register_kernel<
              512, __nv_bfloat16><<<rows, 512, 0,
              c10::cuda::getCurrentCUDAStream()>>>(
              reinterpret_cast<const __nv_bfloat16*>(
                  input.data_ptr<at::BFloat16>()),
              reinterpret_cast<const __nv_bfloat16*>(
                  modulation_scale.data_ptr<at::BFloat16>()),
              reinterpret_cast<const __nv_bfloat16*>(
                  modulation_shift.data_ptr<at::BFloat16>()),
              inverse_rms.data_ptr<float>(), scale.data_ptr<float>(),
              packed.data_ptr<std::uint8_t>(), static_cast<float>(epsilon));
        }
      } else {
        if (threads == 128) {
          adarms_quantize_flow_k1024_a4_register_kernel<
              256, float, false, true><<<rows, 256, 0,
              c10::cuda::getCurrentCUDAStream()>>>(
              reinterpret_cast<const __nv_bfloat16*>(
                  input.data_ptr<at::BFloat16>()),
              modulation_scale.data_ptr<float>(),
              modulation_shift.data_ptr<float>(),
              inverse_rms.data_ptr<float>(), scale.data_ptr<float>(),
              packed.data_ptr<std::uint8_t>(), static_cast<float>(epsilon));
        } else if (threads == 256) {
          adarms_quantize_flow_k1024_a4_register_kernel<
              256, float><<<rows, 256, 0,
              c10::cuda::getCurrentCUDAStream()>>>(
              reinterpret_cast<const __nv_bfloat16*>(
                  input.data_ptr<at::BFloat16>()),
              modulation_scale.data_ptr<float>(),
              modulation_shift.data_ptr<float>(),
              inverse_rms.data_ptr<float>(), scale.data_ptr<float>(),
              packed.data_ptr<std::uint8_t>(), static_cast<float>(epsilon));
        } else {
          adarms_quantize_flow_k1024_a4_register_kernel<
              512, float><<<rows, 512, 0,
              c10::cuda::getCurrentCUDAStream()>>>(
              reinterpret_cast<const __nv_bfloat16*>(
                  input.data_ptr<at::BFloat16>()),
              modulation_scale.data_ptr<float>(),
              modulation_shift.data_ptr<float>(),
              inverse_rms.data_ptr<float>(), scale.data_ptr<float>(),
              packed.data_ptr<std::uint8_t>(), static_cast<float>(epsilon));
        }
      }
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      return;
    }
#define DYQ_LAUNCH_ADARMS_A4(Threads, ParamType, ScalePointer, ShiftPointer)  \
    adarms_quantize_single_read_kernel<                                     \
        Threads, 7, true, false, ParamType><<<                              \
        rows, Threads, 0, c10::cuda::getCurrentCUDAStream()>>>(             \
        reinterpret_cast<const __nv_bfloat16*>(                             \
            input.data_ptr<at::BFloat16>()),                                \
        ScalePointer, ShiftPointer, inverse_rms.data_ptr<float>(),           \
        scale.data_ptr<float>(), packed.data_ptr<std::uint8_t>(), nullptr,   \
        nullptr, nullptr, columns, packed.size(1),                           \
        static_cast<float>(epsilon))
    if (modulation_scale.scalar_type() == torch::kBFloat16) {
      const auto* scale_pointer = reinterpret_cast<const __nv_bfloat16*>(
          modulation_scale.data_ptr<at::BFloat16>());
      const auto* shift_pointer = reinterpret_cast<const __nv_bfloat16*>(
          modulation_shift.data_ptr<at::BFloat16>());
      if (threads == 256) {
        DYQ_LAUNCH_ADARMS_A4(256, __nv_bfloat16, scale_pointer, shift_pointer);
      } else if (threads == 512) {
        DYQ_LAUNCH_ADARMS_A4(512, __nv_bfloat16, scale_pointer, shift_pointer);
      } else {
        DYQ_LAUNCH_ADARMS_A4(1024, __nv_bfloat16, scale_pointer, shift_pointer);
      }
    } else {
      const auto* scale_pointer = modulation_scale.data_ptr<float>();
      const auto* shift_pointer = modulation_shift.data_ptr<float>();
      if (threads == 256) {
        DYQ_LAUNCH_ADARMS_A4(256, float, scale_pointer, shift_pointer);
      } else if (threads == 512) {
        DYQ_LAUNCH_ADARMS_A4(512, float, scale_pointer, shift_pointer);
      } else {
        DYQ_LAUNCH_ADARMS_A4(1024, float, scale_pointer, shift_pointer);
      }
    }
#undef DYQ_LAUNCH_ADARMS_A4
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
  adarms_statistics_kernel<7><<<rows, kThreads, 0, c10::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(input.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(modulation_scale.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(modulation_shift.data_ptr<at::BFloat16>()),
      inverse_rms.data_ptr<float>(), scale.data_ptr<float>(), columns, static_cast<float>(epsilon));
  adarms_pack_int4_kernel<<<rows, kThreads, 0, c10::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(input.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(modulation_scale.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(modulation_shift.data_ptr<at::BFloat16>()),
      inverse_rms.data_ptr<float>(), scale.data_ptr<float>(), packed.data_ptr<std::uint8_t>(),
      columns, packed.size(1));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void adarms_quantize_pack_int4_flow_prefetch_out_cuda(
    torch::Tensor input, torch::Tensor modulation_scale,
    torch::Tensor modulation_shift, double epsilon,
    torch::Tensor inverse_rms, torch::Tensor scale, torch::Tensor packed,
    torch::Tensor gate_up_weight) {
  check_adarms_common(
      input, modulation_scale, modulation_shift, inverse_rms, epsilon);
  TORCH_CHECK(
      scale.is_cuda() && packed.is_cuda() && gate_up_weight.is_cuda() &&
          scale.is_contiguous() && packed.is_contiguous() &&
          gate_up_weight.is_contiguous(),
      "Flow AdaRMS prefetch outputs/weight must be contiguous CUDA tensors");
  TORCH_CHECK(
      scale.scalar_type() == torch::kFloat32 &&
          packed.scalar_type() == torch::kUInt8 &&
          gate_up_weight.scalar_type() == torch::kUInt8,
      "invalid Flow AdaRMS prefetch dtypes");
  TORCH_CHECK(
      input.sizes() == torch::IntArrayRef({10, 1024}) &&
          scale.numel() == 10 &&
          packed.sizes() == torch::IntArrayRef({10, 512}) &&
          gate_up_weight.sizes() == torch::IntArrayRef({8192, 512}),
      "Flow AdaRMS prefetch supports only M10/K1024 and GateUp N8192/K1024");
  TORCH_CHECK(
      input.device() == scale.device() && input.device() == packed.device() &&
          input.device() == gate_up_weight.device(),
      "Flow AdaRMS prefetch tensors must share one device");
  c10::cuda::CUDAGuard guard(input.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
#define DYQ_LAUNCH_ADARMS_GATE_PREFETCH(ParamType, ScalePointer, ShiftPointer) \
  adarms_quantize_flow_k1024_a4_register_kernel<                            \
      256, ParamType, true><<<10, 256, 0, stream>>>(                        \
      reinterpret_cast<const __nv_bfloat16*>(                              \
          input.data_ptr<at::BFloat16>()),                                  \
      ScalePointer, ShiftPointer, inverse_rms.data_ptr<float>(),            \
      scale.data_ptr<float>(), packed.data_ptr<std::uint8_t>(),             \
      static_cast<float>(epsilon), gate_up_weight.data_ptr<std::uint8_t>(),  \
      static_cast<std::int64_t>(gate_up_weight.numel()))
  if (modulation_scale.scalar_type() == torch::kBFloat16) {
    DYQ_LAUNCH_ADARMS_GATE_PREFETCH(
        __nv_bfloat16,
        reinterpret_cast<const __nv_bfloat16*>(
            modulation_scale.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(
            modulation_shift.data_ptr<at::BFloat16>()));
  } else {
    DYQ_LAUNCH_ADARMS_GATE_PREFETCH(
        float, modulation_scale.data_ptr<float>(),
        modulation_shift.data_ptr<float>());
  }
#undef DYQ_LAUNCH_ADARMS_GATE_PREFETCH
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void adarms_quantize_int8_qserve_out_cuda(
    torch::Tensor input, torch::Tensor modulation_scale,
    torch::Tensor modulation_shift, double epsilon,
    torch::Tensor inverse_rms, torch::Tensor float_scale,
    torch::Tensor qinput, torch::Tensor half_scale, torch::Tensor scaled_sum) {
  check_adarms_common(input, modulation_scale, modulation_shift, inverse_rms, epsilon);
  TORCH_CHECK(float_scale.is_cuda() && qinput.is_cuda() && half_scale.is_cuda() && scaled_sum.is_cuda(),
              "AdaRMS A8 outputs must be CUDA");
  TORCH_CHECK(float_scale.is_contiguous() && qinput.is_contiguous() &&
                  half_scale.is_contiguous() && scaled_sum.is_contiguous(),
              "AdaRMS A8 outputs must be contiguous");
  TORCH_CHECK(float_scale.scalar_type() == torch::kFloat32 && qinput.scalar_type() == torch::kInt8 &&
                  half_scale.scalar_type() == torch::kFloat16 && scaled_sum.scalar_type() == torch::kFloat16,
              "invalid AdaRMS A8 output dtypes");
  TORCH_CHECK(float_scale.numel() == input.size(0) && half_scale.numel() == input.size(0) &&
                  scaled_sum.numel() == input.size(0) && qinput.sizes() == input.sizes(),
              "AdaRMS A8 output dimensions do not match");
  c10::cuda::CUDAGuard guard(input.device());
  const auto rows = input.size(0);
  const auto columns = input.size(1);
  if (columns == 1024 || columns == 2048) {
    if (modulation_scale.scalar_type() == torch::kBFloat16) {
      adarms_quantize_single_read_kernel<
          kThreads, 127, false, true, __nv_bfloat16><<<
          rows, kThreads, 0, c10::cuda::getCurrentCUDAStream()>>>(
          reinterpret_cast<const __nv_bfloat16*>(
              input.data_ptr<at::BFloat16>()),
          reinterpret_cast<const __nv_bfloat16*>(
              modulation_scale.data_ptr<at::BFloat16>()),
          reinterpret_cast<const __nv_bfloat16*>(
              modulation_shift.data_ptr<at::BFloat16>()),
          inverse_rms.data_ptr<float>(), float_scale.data_ptr<float>(), nullptr,
          qinput.data_ptr<std::int8_t>(),
          reinterpret_cast<__half*>(half_scale.data_ptr<at::Half>()),
          reinterpret_cast<__half*>(scaled_sum.data_ptr<at::Half>()),
          columns, 0, static_cast<float>(epsilon));
    } else {
      adarms_quantize_single_read_kernel<kThreads, 127, false, true, float><<<
          rows, kThreads, 0, c10::cuda::getCurrentCUDAStream()>>>(
          reinterpret_cast<const __nv_bfloat16*>(
              input.data_ptr<at::BFloat16>()),
          modulation_scale.data_ptr<float>(), modulation_shift.data_ptr<float>(),
          inverse_rms.data_ptr<float>(), float_scale.data_ptr<float>(), nullptr,
          qinput.data_ptr<std::int8_t>(),
          reinterpret_cast<__half*>(half_scale.data_ptr<at::Half>()),
          reinterpret_cast<__half*>(scaled_sum.data_ptr<at::Half>()),
          columns, 0, static_cast<float>(epsilon));
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
  adarms_statistics_kernel<127><<<rows, kThreads, 0, c10::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(input.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(modulation_scale.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(modulation_shift.data_ptr<at::BFloat16>()),
      inverse_rms.data_ptr<float>(), float_scale.data_ptr<float>(), columns, static_cast<float>(epsilon));
  adarms_quantize_int8_kernel<<<rows, kThreads, 0, c10::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(input.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(modulation_scale.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(modulation_shift.data_ptr<at::BFloat16>()),
      inverse_rms.data_ptr<float>(), float_scale.data_ptr<float>(), qinput.data_ptr<std::int8_t>(),
      reinterpret_cast<__half*>(half_scale.data_ptr<at::Half>()),
      reinterpret_cast<__half*>(scaled_sum.data_ptr<at::Half>()), columns);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void adarms_quantize_int8_signed_out_cuda(
    torch::Tensor input, torch::Tensor modulation_scale,
    torch::Tensor modulation_shift, double epsilon,
    torch::Tensor inverse_rms, torch::Tensor scale, torch::Tensor qinput,
    std::int64_t threads) {
  check_adarms_common(input, modulation_scale, modulation_shift, inverse_rms, epsilon);
  TORCH_CHECK(scale.is_cuda() && qinput.is_cuda() &&
                  scale.is_contiguous() && qinput.is_contiguous(),
              "signed AdaRMS A8 outputs must be contiguous CUDA tensors");
  TORCH_CHECK(scale.scalar_type() == torch::kFloat32 &&
                  qinput.scalar_type() == torch::kInt8,
              "signed AdaRMS A8 requires FP32 scale and INT8 output");
  TORCH_CHECK(scale.numel() == input.size(0) && qinput.sizes() == input.sizes(),
              "signed AdaRMS A8 output dimensions do not match");
  const auto rows = input.size(0);
  const auto columns = input.size(1);
  TORCH_CHECK(columns == 1024 || columns == 2048,
              "signed AdaRMS A8 production path requires K=1024/2048");
  TORCH_CHECK(threads == 256 || threads == 512 || threads == 1024,
              "single-read AdaRMS threads must be 256, 512 or 1024");
  c10::cuda::CUDAGuard guard(input.device());
#define DYQ_LAUNCH_ADARMS_A8(Threads, ParamType, ScalePointer, ShiftPointer)  \
  adarms_quantize_single_read_kernel<                                       \
      Threads, 127, false, false, ParamType><<<                             \
      rows, Threads, 0, c10::cuda::getCurrentCUDAStream()>>>(               \
      reinterpret_cast<const __nv_bfloat16*>(                               \
          input.data_ptr<at::BFloat16>()),                                  \
      ScalePointer, ShiftPointer, inverse_rms.data_ptr<float>(),             \
      scale.data_ptr<float>(), nullptr, qinput.data_ptr<std::int8_t>(),      \
      nullptr, nullptr, columns, 0, static_cast<float>(epsilon))
  if (modulation_scale.scalar_type() == torch::kBFloat16) {
    const auto* scale_pointer = reinterpret_cast<const __nv_bfloat16*>(
        modulation_scale.data_ptr<at::BFloat16>());
    const auto* shift_pointer = reinterpret_cast<const __nv_bfloat16*>(
        modulation_shift.data_ptr<at::BFloat16>());
    if (threads == 256) {
      DYQ_LAUNCH_ADARMS_A8(256, __nv_bfloat16, scale_pointer, shift_pointer);
    } else if (threads == 512) {
      DYQ_LAUNCH_ADARMS_A8(512, __nv_bfloat16, scale_pointer, shift_pointer);
    } else {
      DYQ_LAUNCH_ADARMS_A8(1024, __nv_bfloat16, scale_pointer, shift_pointer);
    }
  } else {
    const auto* scale_pointer = modulation_scale.data_ptr<float>();
    const auto* shift_pointer = modulation_shift.data_ptr<float>();
    if (threads == 256) {
      DYQ_LAUNCH_ADARMS_A8(256, float, scale_pointer, shift_pointer);
    } else if (threads == 512) {
      DYQ_LAUNCH_ADARMS_A8(512, float, scale_pointer, shift_pointer);
    } else {
      DYQ_LAUNCH_ADARMS_A8(1024, float, scale_pointer, shift_pointer);
    }
  }
#undef DYQ_LAUNCH_ADARMS_A8
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void adarms_bf16_out_cuda(
    torch::Tensor input, torch::Tensor modulation_scale,
    torch::Tensor modulation_shift, double epsilon,
    torch::Tensor inverse_rms, torch::Tensor output) {
  check_adarms_common(input, modulation_scale, modulation_shift, inverse_rms, epsilon);
  TORCH_CHECK(output.is_cuda() && output.is_contiguous() && output.scalar_type() == torch::kBFloat16 &&
                  output.sizes() == input.sizes() && output.device() == input.device(),
              "AdaRMS A16 output must be contiguous BF16 with the input shape/device");
  c10::cuda::CUDAGuard guard(input.device());
  TORCH_CHECK(input.size(1) == 1024 || input.size(1) == 2048,
              "AdaRMS A16 production path requires K=1024/2048");
  if (modulation_scale.scalar_type() == torch::kBFloat16) {
    adarms_bf16_single_read_exact_kernel<__nv_bfloat16><<<
        input.size(0), kThreads, 0, c10::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(
            input.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(
            modulation_scale.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(
            modulation_shift.data_ptr<at::BFloat16>()),
        inverse_rms.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(output.data_ptr<at::BFloat16>()),
        input.size(1), static_cast<float>(epsilon));
  } else {
    // Cached pi0.5 Flow modulation is FP32.  The frozen K1024/K2048 shapes
    // are affine-throughput limited after the ATen-exact 64/32-thread RMS
    // tree.  All 1024 threads share that unchanged reduction, then shorten
    // the remaining load/affine/store tail while preserving every BF16
    // rounding operation.
    adarms_bf16_single_read_exact_kernel<float, 1024><<<
        input.size(0), 1024, 0, c10::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(
            input.data_ptr<at::BFloat16>()),
        modulation_scale.data_ptr<float>(), modulation_shift.data_ptr<float>(),
        inverse_rms.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(output.data_ptr<at::BFloat16>()),
        input.size(1), static_cast<float>(epsilon));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void adarms_bf16_variant_out_cuda(
    torch::Tensor input, torch::Tensor modulation_scale,
    torch::Tensor modulation_shift, double epsilon,
    torch::Tensor inverse_rms, torch::Tensor output,
    std::int64_t threads) {
  check_adarms_common(
      input, modulation_scale, modulation_shift, inverse_rms, epsilon);
  TORCH_CHECK(
      output.is_cuda() && output.is_contiguous() &&
          output.scalar_type() == torch::kBFloat16 &&
          output.sizes() == input.sizes() && output.device() == input.device(),
      "AdaRMS BF16 variant output must match input");
  TORCH_CHECK(
      input.size(0) == 10 &&
          (input.size(1) == 1024 || input.size(1) == 2048) &&
          modulation_scale.scalar_type() == torch::kFloat32 &&
          modulation_shift.scalar_type() == torch::kFloat32,
      "AdaRMS BF16 variant requires fixed Flow shapes and FP32 modulation");
  TORCH_CHECK(
      threads == 128 || threads == 256 || threads == 512 || threads == 1024,
      "AdaRMS BF16 threads must be 128, 256, 512, or 1024");
  c10::cuda::CUDAGuard guard(input.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
#define DYQ_LAUNCH_ADARMS_BF16(THREADS)                                   \
  adarms_bf16_single_read_exact_kernel<float, THREADS><<<                 \
      input.size(0), THREADS, 0, stream>>>(                               \
      reinterpret_cast<const __nv_bfloat16*>(                             \
          input.data_ptr<at::BFloat16>()),                                \
      modulation_scale.data_ptr<float>(), modulation_shift.data_ptr<float>(), \
      inverse_rms.data_ptr<float>(),                                      \
      reinterpret_cast<__nv_bfloat16*>(output.data_ptr<at::BFloat16>()),  \
      input.size(1), static_cast<float>(epsilon))
  if (threads == 128) {
    DYQ_LAUNCH_ADARMS_BF16(128);
  } else if (threads == 256) {
    DYQ_LAUNCH_ADARMS_BF16(256);
  } else if (threads == 512) {
    DYQ_LAUNCH_ADARMS_BF16(512);
  } else {
    DYQ_LAUNCH_ADARMS_BF16(1024);
  }
#undef DYQ_LAUNCH_ADARMS_BF16
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void adarms_smooth_bf16_out_cuda(
    torch::Tensor input, torch::Tensor modulation_scale,
    torch::Tensor modulation_shift, torch::Tensor smooth, double epsilon,
    torch::Tensor inverse_rms, torch::Tensor output) {
  check_adarms_common(
      input, modulation_scale, modulation_shift, inverse_rms, epsilon);
  TORCH_CHECK(smooth.is_cuda() && smooth.is_contiguous() &&
                  smooth.dim() == 1 &&
                  smooth.scalar_type() == torch::kBFloat16 &&
                  smooth.numel() == input.size(1) &&
                  smooth.device() == input.device(),
              "AdaRMS smoothing requires a matching BF16 [K] scale");
  TORCH_CHECK(output.is_cuda() && output.is_contiguous() &&
                  output.scalar_type() == torch::kBFloat16 &&
                  output.sizes() == input.sizes() &&
                  output.device() == input.device(),
              "smoothed AdaRMS output must match the BF16 input");
  c10::cuda::CUDAGuard guard(input.device());
  TORCH_CHECK(input.size(1) == 1024 || input.size(1) == 2048,
              "smoothed AdaRMS requires K=1024/2048");
  const auto* input_pointer = reinterpret_cast<const __nv_bfloat16*>(
      input.data_ptr<at::BFloat16>());
  const auto* smooth_pointer = reinterpret_cast<const __nv_bfloat16*>(
      smooth.data_ptr<at::BFloat16>());
  auto* output_pointer = reinterpret_cast<__nv_bfloat16*>(
      output.data_ptr<at::BFloat16>());
  if (modulation_scale.scalar_type() == torch::kBFloat16) {
    adarms_smooth_bf16_single_read_exact_kernel<__nv_bfloat16><<<
        input.size(0), kThreads, 0, c10::cuda::getCurrentCUDAStream()>>>(
        input_pointer,
        reinterpret_cast<const __nv_bfloat16*>(
            modulation_scale.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(
            modulation_shift.data_ptr<at::BFloat16>()),
        smooth_pointer, inverse_rms.data_ptr<float>(), output_pointer,
        input.size(1), static_cast<float>(epsilon));
  } else {
    adarms_smooth_bf16_single_read_exact_kernel<float><<<
        input.size(0), kThreads, 0, c10::cuda::getCurrentCUDAStream()>>>(
        input_pointer, modulation_scale.data_ptr<float>(),
        modulation_shift.data_ptr<float>(), smooth_pointer,
        inverse_rms.data_ptr<float>(), output_pointer, input.size(1),
        static_cast<float>(epsilon));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void adarms_smooth_rotate32_bf16_out_cuda(
    torch::Tensor input, torch::Tensor modulation_scale,
    torch::Tensor modulation_shift, torch::Tensor smooth,
    torch::Tensor rotation, double epsilon, torch::Tensor inverse_rms,
    torch::Tensor output) {
  check_adarms_common(
      input, modulation_scale, modulation_shift, inverse_rms, epsilon);
  TORCH_CHECK(smooth.is_cuda() && smooth.is_contiguous() &&
                  smooth.dim() == 1 &&
                  smooth.scalar_type() == torch::kBFloat16 &&
                  smooth.numel() == input.size(1) &&
                  rotation.is_cuda() && rotation.is_contiguous() &&
                  rotation.dim() == 2 &&
                  rotation.scalar_type() == torch::kBFloat16 &&
                  rotation.size(0) == kDuQuantBlock &&
                  rotation.size(1) == kDuQuantBlock &&
                  output.is_cuda() && output.is_contiguous() &&
                  output.scalar_type() == torch::kBFloat16 &&
                  output.sizes() == input.sizes(),
              "fused AdaRMS/R1 requires BF16 smooth[K], rotation[32,32], "
              "and output[M,K]");
  TORCH_CHECK(input.size(1) == 1024 || input.size(1) == 2048,
              "fused AdaRMS/R1 requires K=1024/2048");
  TORCH_CHECK(input.device() == smooth.device() &&
                  input.device() == rotation.device() &&
                  input.device() == output.device(),
              "fused AdaRMS/R1 tensors must share one device");
  c10::cuda::CUDAGuard guard(input.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  const int selected_blocks_per_cta = input.size(1) == 2048 ? 16 : 8;
  const int groups_per_row = static_cast<int>(
      (input.size(1) / kDuQuantBlock + selected_blocks_per_cta - 1) /
      selected_blocks_per_cta);
  const int grid = static_cast<int>(input.size(0)) * groups_per_row;
  const auto* input_pointer = reinterpret_cast<const __nv_bfloat16*>(
      input.data_ptr<at::BFloat16>());
  const auto* smooth_pointer = reinterpret_cast<const __nv_bfloat16*>(
      smooth.data_ptr<at::BFloat16>());
  const auto* rotation_pointer = reinterpret_cast<const __nv_bfloat16*>(
      rotation.data_ptr<at::BFloat16>());
  auto* output_pointer = reinterpret_cast<__nv_bfloat16*>(
      output.data_ptr<at::BFloat16>());
  if (modulation_scale.scalar_type() == torch::kBFloat16) {
    if (input.size(1) == 2048) {
      adarms_smooth_rotate32_bf16_single_read_exact_kernel<
          __nv_bfloat16, false, 16, 512><<<grid, 512, 0, stream>>>(
        input_pointer,
        reinterpret_cast<const __nv_bfloat16*>(
            modulation_scale.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(
            modulation_shift.data_ptr<at::BFloat16>()),
        smooth_pointer, rotation_pointer, nullptr,
        inverse_rms.data_ptr<float>(),
        output_pointer, input.size(1), static_cast<float>(epsilon));
    } else {
      adarms_smooth_rotate32_bf16_single_read_exact_kernel<
          __nv_bfloat16, false, 8, 512><<<grid, 512, 0, stream>>>(
          input_pointer,
          reinterpret_cast<const __nv_bfloat16*>(
              modulation_scale.data_ptr<at::BFloat16>()),
          reinterpret_cast<const __nv_bfloat16*>(
              modulation_shift.data_ptr<at::BFloat16>()),
          smooth_pointer, rotation_pointer, nullptr,
          inverse_rms.data_ptr<float>(), output_pointer, input.size(1),
          static_cast<float>(epsilon));
    }
  } else {
    if (input.size(1) == 2048) {
      adarms_smooth_rotate32_bf16_single_read_exact_kernel<
          float, false, 16, 512><<<grid, 512, 0, stream>>>(
          input_pointer, modulation_scale.data_ptr<float>(),
          modulation_shift.data_ptr<float>(), smooth_pointer,
          rotation_pointer, nullptr, inverse_rms.data_ptr<float>(),
          output_pointer, input.size(1), static_cast<float>(epsilon));
    } else {
      adarms_smooth_rotate32_bf16_single_read_exact_kernel<
          float, false, 8, 512><<<grid, 512, 0, stream>>>(
          input_pointer, modulation_scale.data_ptr<float>(),
          modulation_shift.data_ptr<float>(), smooth_pointer,
          rotation_pointer, nullptr, inverse_rms.data_ptr<float>(),
          output_pointer, input.size(1), static_cast<float>(epsilon));
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void adarms_smooth_rotate32_permute_bf16_out_cuda(
    torch::Tensor input, torch::Tensor modulation_scale,
    torch::Tensor modulation_shift, torch::Tensor smooth,
    torch::Tensor rotation, torch::Tensor inverse_permutation,
    double epsilon, torch::Tensor inverse_rms, torch::Tensor output) {
  check_adarms_common(
      input, modulation_scale, modulation_shift, inverse_rms, epsilon);
  TORCH_CHECK(smooth.is_cuda() && smooth.is_contiguous() &&
                  smooth.dim() == 1 &&
                  smooth.scalar_type() == torch::kBFloat16 &&
                  smooth.numel() == input.size(1) &&
                  rotation.is_cuda() && rotation.is_contiguous() &&
                  rotation.dim() == 2 &&
                  rotation.scalar_type() == torch::kBFloat16 &&
                  rotation.size(0) == kDuQuantBlock &&
                  rotation.size(1) == kDuQuantBlock &&
                  inverse_permutation.is_cuda() &&
                  inverse_permutation.is_contiguous() &&
                  inverse_permutation.dim() == 1 &&
                  inverse_permutation.scalar_type() == torch::kInt32 &&
                  inverse_permutation.numel() == input.size(1) &&
                  output.is_cuda() && output.is_contiguous() &&
                  output.scalar_type() == torch::kBFloat16 &&
                  output.sizes() == input.sizes(),
              "fused AdaRMS/permuted-R1 shape or dtype mismatch");
  TORCH_CHECK(input.size(1) == 1024 || input.size(1) == 2048,
              "fused AdaRMS/permuted-R1 requires K=1024/2048");
  TORCH_CHECK(input.device() == smooth.device() &&
                  input.device() == rotation.device() &&
                  input.device() == inverse_permutation.device() &&
                  input.device() == output.device(),
              "fused AdaRMS/permuted-R1 tensors must share one device");
  c10::cuda::CUDAGuard guard(input.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  const int selected_blocks_per_cta = input.size(1) == 2048 ? 16 : 8;
  const int groups_per_row = static_cast<int>(
      (input.size(1) / kDuQuantBlock + selected_blocks_per_cta - 1) /
      selected_blocks_per_cta);
  const int grid = static_cast<int>(input.size(0)) * groups_per_row;
  const auto* input_pointer = reinterpret_cast<const __nv_bfloat16*>(
      input.data_ptr<at::BFloat16>());
  const auto* smooth_pointer = reinterpret_cast<const __nv_bfloat16*>(
      smooth.data_ptr<at::BFloat16>());
  const auto* rotation_pointer = reinterpret_cast<const __nv_bfloat16*>(
      rotation.data_ptr<at::BFloat16>());
  auto* output_pointer = reinterpret_cast<__nv_bfloat16*>(
      output.data_ptr<at::BFloat16>());
  const auto* inverse_pointer =
      inverse_permutation.data_ptr<std::int32_t>();
  if (modulation_scale.scalar_type() == torch::kBFloat16) {
    if (input.size(1) == 2048) {
      adarms_smooth_rotate32_bf16_single_read_exact_kernel<
          __nv_bfloat16, true, 16, 512><<<grid, 512, 0, stream>>>(
          input_pointer,
          reinterpret_cast<const __nv_bfloat16*>(
              modulation_scale.data_ptr<at::BFloat16>()),
          reinterpret_cast<const __nv_bfloat16*>(
              modulation_shift.data_ptr<at::BFloat16>()),
          smooth_pointer, rotation_pointer, inverse_pointer,
          inverse_rms.data_ptr<float>(), output_pointer, input.size(1),
          static_cast<float>(epsilon));
    } else {
      adarms_smooth_rotate32_bf16_single_read_exact_kernel<
          __nv_bfloat16, true, 8, 512><<<grid, 512, 0, stream>>>(
          input_pointer,
          reinterpret_cast<const __nv_bfloat16*>(
              modulation_scale.data_ptr<at::BFloat16>()),
          reinterpret_cast<const __nv_bfloat16*>(
              modulation_shift.data_ptr<at::BFloat16>()),
          smooth_pointer, rotation_pointer, inverse_pointer,
          inverse_rms.data_ptr<float>(), output_pointer, input.size(1),
          static_cast<float>(epsilon));
    }
  } else {
    if (input.size(1) == 2048) {
      adarms_smooth_rotate32_bf16_single_read_exact_kernel<
          float, true, 16, 512><<<grid, 512, 0, stream>>>(
          input_pointer, modulation_scale.data_ptr<float>(),
          modulation_shift.data_ptr<float>(), smooth_pointer,
          rotation_pointer, inverse_pointer, inverse_rms.data_ptr<float>(),
          output_pointer, input.size(1), static_cast<float>(epsilon));
    } else {
      adarms_smooth_rotate32_bf16_single_read_exact_kernel<
          float, true, 8, 512><<<grid, 512, 0, stream>>>(
          input_pointer, modulation_scale.data_ptr<float>(),
          modulation_shift.data_ptr<float>(), smooth_pointer,
          rotation_pointer, inverse_pointer, inverse_rms.data_ptr<float>(),
          output_pointer, input.size(1), static_cast<float>(epsilon));
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void adarms_smooth_r1_permute_r2_quantize_int4_k1024_out_cuda(
    torch::Tensor input, torch::Tensor modulation_scale,
    torch::Tensor modulation_shift, torch::Tensor smooth,
    torch::Tensor rotation_1, torch::Tensor inverse_permutation,
    torch::Tensor rotation_2, double epsilon, torch::Tensor inverse_rms,
    torch::Tensor packed, torch::Tensor scale, std::int64_t threads,
    std::int64_t r1_groups, bool warp_private_tiles) {
  check_adarms_common(
      input, modulation_scale, modulation_shift, inverse_rms, epsilon);
  TORCH_CHECK(
      input.sizes() == torch::IntArrayRef({10, 1024}) &&
          modulation_scale.scalar_type() == torch::kFloat32 &&
          modulation_shift.scalar_type() == torch::kFloat32 &&
          smooth.is_cuda() && smooth.is_contiguous() &&
          smooth.scalar_type() == torch::kBFloat16 && smooth.numel() == 1024 &&
          rotation_1.is_cuda() && rotation_1.is_contiguous() &&
          rotation_1.scalar_type() == torch::kBFloat16 &&
          rotation_1.sizes() == torch::IntArrayRef({32, 32}) &&
          inverse_permutation.is_cuda() &&
          inverse_permutation.is_contiguous() &&
          inverse_permutation.scalar_type() == torch::kInt32 &&
          inverse_permutation.numel() == 1024 &&
          rotation_2.is_cuda() && rotation_2.is_contiguous() &&
          rotation_2.scalar_type() == torch::kBFloat16 &&
          rotation_2.sizes() == torch::IntArrayRef({32, 32}) &&
          packed.is_cuda() && packed.is_contiguous() &&
          packed.scalar_type() == torch::kUInt8 &&
          packed.sizes() == torch::IntArrayRef({10, 512}) &&
          scale.is_cuda() && scale.is_contiguous() &&
          scale.scalar_type() == torch::kFloat32 && scale.numel() == 10,
      "fused QuantVLA AdaRMS/R1/R2/A4 requires fixed M10/K1024 tensors");
  const auto device = input.device();
  TORCH_CHECK(
      modulation_scale.device() == device &&
          modulation_shift.device() == device && smooth.device() == device &&
          rotation_1.device() == device &&
          inverse_permutation.device() == device &&
          rotation_2.device() == device && inverse_rms.device() == device &&
          packed.device() == device && scale.device() == device,
      "fused QuantVLA AdaRMS/R1/R2/A4 tensors must share one device");
  TORCH_CHECK(
      threads == 256 || threads == 512,
      "fused QuantVLA AdaRMS/R1/R2/A4 threads must be 256 or 512");
  TORCH_CHECK(
      r1_groups == 4 || (r1_groups == 8 && threads == 512),
      "fused QuantVLA R1 groups must be 4, or 8 with 512 threads");
  c10::cuda::CUDAGuard guard(device);
  const auto stream = c10::cuda::getCurrentCUDAStream();
  const auto* input_pointer = reinterpret_cast<const __nv_bfloat16*>(
      input.data_ptr<at::BFloat16>());
  const auto* smooth_pointer = reinterpret_cast<const __nv_bfloat16*>(
      smooth.data_ptr<at::BFloat16>());
  const auto* rotation_1_pointer = reinterpret_cast<const __nv_bfloat16*>(
      rotation_1.data_ptr<at::BFloat16>());
  const auto* rotation_2_pointer = reinterpret_cast<const __nv_bfloat16*>(
      rotation_2.data_ptr<at::BFloat16>());
#define LAUNCH_FUSED_FLOW_NORM_R1_R2(THREADS, R1_GROUPS, WARP_PRIVATE)  \
  adarms_smooth_r1_permute_r2_quantize_int4_k1024_kernel<              \
      float, THREADS, R1_GROUPS, WARP_PRIVATE>                          \
      <<<10, THREADS, 0, stream>>>(                                    \
      input_pointer, modulation_scale.data_ptr<float>(),               \
      modulation_shift.data_ptr<float>(), smooth_pointer,              \
      rotation_1_pointer, inverse_permutation.data_ptr<std::int32_t>(), \
      rotation_2_pointer, inverse_rms.data_ptr<float>(),                \
      packed.data_ptr<std::uint8_t>(), scale.data_ptr<float>(),         \
      static_cast<float>(epsilon))
  if (threads == 256) {
    if (warp_private_tiles) {
      LAUNCH_FUSED_FLOW_NORM_R1_R2(256, 4, true);
    } else {
      LAUNCH_FUSED_FLOW_NORM_R1_R2(256, 4, false);
    }
  } else if (r1_groups == 8) {
    if (warp_private_tiles) {
      LAUNCH_FUSED_FLOW_NORM_R1_R2(512, 8, true);
    } else {
      LAUNCH_FUSED_FLOW_NORM_R1_R2(512, 8, false);
    }
  } else {
    if (warp_private_tiles) {
      LAUNCH_FUSED_FLOW_NORM_R1_R2(512, 4, true);
    } else {
      LAUNCH_FUSED_FLOW_NORM_R1_R2(512, 4, false);
    }
  }
#undef LAUNCH_FUSED_FLOW_NORM_R1_R2
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void adarms_smooth_rotate32_permute_bf16_variant_out_cuda(
    torch::Tensor input, torch::Tensor modulation_scale,
    torch::Tensor modulation_shift, torch::Tensor smooth,
    torch::Tensor rotation, torch::Tensor inverse_permutation,
    double epsilon, torch::Tensor inverse_rms, torch::Tensor output,
    std::int64_t blocks_per_cta, std::int64_t threads) {
  check_adarms_common(
      input, modulation_scale, modulation_shift, inverse_rms, epsilon);
  TORCH_CHECK(
      input.size(0) == 10 &&
          (input.size(1) == 1024 || input.size(1) == 2048) &&
          modulation_scale.scalar_type() == torch::kFloat32 &&
          modulation_shift.scalar_type() == torch::kFloat32 &&
          smooth.is_cuda() && smooth.is_contiguous() &&
          smooth.scalar_type() == torch::kBFloat16 &&
          smooth.numel() == input.size(1) &&
          rotation.is_cuda() && rotation.is_contiguous() &&
          rotation.scalar_type() == torch::kBFloat16 &&
          rotation.sizes() == torch::IntArrayRef({32, 32}) &&
          inverse_permutation.is_cuda() &&
          inverse_permutation.is_contiguous() &&
          inverse_permutation.scalar_type() == torch::kInt32 &&
          inverse_permutation.numel() == input.size(1) &&
          output.is_cuda() && output.is_contiguous() &&
          output.scalar_type() == torch::kBFloat16 &&
          output.sizes() == input.sizes(),
      "AdaRMS/R1 variant requires fixed Flow shapes and FP32 modulation");
  TORCH_CHECK(
      input.device() == smooth.device() && input.device() == rotation.device() &&
          input.device() == inverse_permutation.device() &&
          input.device() == output.device(),
      "AdaRMS/R1 variant tensors must share one device");
  TORCH_CHECK(
      blocks_per_cta == 4 || blocks_per_cta == 8 || blocks_per_cta == 16,
      "AdaRMS/R1 blocks_per_cta must be 4, 8, or 16");
  TORCH_CHECK(
      threads == 128 || threads == 256 || threads == 512 || threads == 1024,
      "AdaRMS/R1 threads must be 128, 256, 512, or 1024");
  c10::cuda::CUDAGuard guard(input.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  const int blocks_per_row = static_cast<int>(input.size(1) / kDuQuantBlock);
  const int groups_per_row = static_cast<int>(
      (blocks_per_row + blocks_per_cta - 1) / blocks_per_cta);
  const int grid = static_cast<int>(input.size(0)) * groups_per_row;
  const auto* input_pointer = reinterpret_cast<const __nv_bfloat16*>(
      input.data_ptr<at::BFloat16>());
  const auto* smooth_pointer = reinterpret_cast<const __nv_bfloat16*>(
      smooth.data_ptr<at::BFloat16>());
  const auto* rotation_pointer = reinterpret_cast<const __nv_bfloat16*>(
      rotation.data_ptr<at::BFloat16>());
  auto* output_pointer = reinterpret_cast<__nv_bfloat16*>(
      output.data_ptr<at::BFloat16>());
  const auto* inverse_pointer = inverse_permutation.data_ptr<std::int32_t>();
#define DYQ_LAUNCH_ADARMS_R1(BLOCKS, THREADS)                             \
  adarms_smooth_rotate32_bf16_single_read_exact_kernel<                   \
      float, true, BLOCKS, THREADS><<<grid, THREADS, 0, stream>>>(         \
      input_pointer, modulation_scale.data_ptr<float>(),                  \
      modulation_shift.data_ptr<float>(), smooth_pointer,                 \
      rotation_pointer, inverse_pointer, inverse_rms.data_ptr<float>(),   \
      output_pointer, input.size(1), static_cast<float>(epsilon))
  if (blocks_per_cta == 4) {
    if (threads == 128) {
      DYQ_LAUNCH_ADARMS_R1(4, 128);
    } else if (threads == 256) {
      DYQ_LAUNCH_ADARMS_R1(4, 256);
    } else if (threads == 512) {
      DYQ_LAUNCH_ADARMS_R1(4, 512);
    } else {
      DYQ_LAUNCH_ADARMS_R1(4, 1024);
    }
  } else if (blocks_per_cta == 8) {
    if (threads == 128) {
      DYQ_LAUNCH_ADARMS_R1(8, 128);
    } else if (threads == 256) {
      DYQ_LAUNCH_ADARMS_R1(8, 256);
    } else if (threads == 512) {
      DYQ_LAUNCH_ADARMS_R1(8, 512);
    } else {
      DYQ_LAUNCH_ADARMS_R1(8, 1024);
    }
  } else {
    if (threads == 128) {
      DYQ_LAUNCH_ADARMS_R1(16, 128);
    } else if (threads == 256) {
      DYQ_LAUNCH_ADARMS_R1(16, 256);
    } else if (threads == 512) {
      DYQ_LAUNCH_ADARMS_R1(16, 512);
    } else {
      DYQ_LAUNCH_ADARMS_R1(16, 1024);
    }
  }
#undef DYQ_LAUNCH_ADARMS_R1
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
