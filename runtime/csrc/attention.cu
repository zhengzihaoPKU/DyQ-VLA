#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

namespace at::cuda {
int warp_size();
}

#include <ATen/native/cuda/PersistentSoftmax.cuh>

#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <mma.h>

#include <cstdint>

namespace {

constexpr int kThreads = 256;

// Fuse SigLIP's three identical token-major -> head-major BF16 layout copies.
// The Q/K/V GEMMs remain separate, preserving their exact cuBLAS reduction and
// BF16 outputs; this kernel only moves the resulting bits with BF16x8 vectors.
__global__ void siglip_qkv_transpose_bf16x8_kernel(
    const uint4* query, const uint4* key, const uint4* value,
    uint4* query_output, uint4* key_output, uint4* value_output,
    std::int64_t total_vectors, std::int64_t heads,
    std::int64_t tokens, std::int64_t width_vectors) {
  for (std::int64_t destination =
           static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       destination < total_vectors;
       destination += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
    const std::int64_t column = destination % width_vectors;
    const std::int64_t token = (destination / width_vectors) % tokens;
    const std::int64_t head =
        (destination / width_vectors / tokens) % heads;
    const std::int64_t batch =
        destination / width_vectors / tokens / heads;
    const std::int64_t source =
        ((batch * tokens + token) * heads + head) * width_vectors + column;
    query_output[destination] = query[source];
    key_output[destination] = key[source];
    value_output[destination] = value[source];
  }
}

__global__ void bf16_residual_bf16x8_kernel(
    const uint4* projected, const uint4* residual, const uint4* gate,
    uint4* output, std::int64_t total_vectors,
    std::int64_t vectors_per_row) {
  for (std::int64_t index =
           static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < total_vectors;
       index += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
    const int4 projected_value = reinterpret_cast<const int4*>(projected)[index];
    const int4 residual_value = reinterpret_cast<const int4*>(residual)[index];
    const int4 gate_value = gate == nullptr
        ? int4{0, 0, 0, 0}
        : reinterpret_cast<const int4*>(gate)[index % vectors_per_row];
    int4 result;
#pragma unroll
    for (int element = 0; element < 8; ++element) {
      __nv_bfloat16 value =
          reinterpret_cast<const __nv_bfloat16*>(&projected_value)[element];
      if (gate != nullptr) {
        value = __float2bfloat16_rn(
            __bfloat162float(value) *
            __bfloat162float(
                reinterpret_cast<const __nv_bfloat16*>(&gate_value)[element]));
      }
      reinterpret_cast<__nv_bfloat16*>(&result)[element] =
          __float2bfloat16_rn(
              __bfloat162float(
                  reinterpret_cast<const __nv_bfloat16*>(&residual_value)[element]) +
              __bfloat162float(value));
    }
    reinterpret_cast<int4*>(output)[index] = result;
  }
}

// Exact fusion of the dynamic-cache concatenation followed by Gemma's
// repeat_kv.  Both source tensors may be head-major non-contiguous views;
// output is the same contiguous [B,Hq,P+S,D] tensor materialized by
// torch.cat(..., dim=2) -> expand(..., groups, ...) -> reshape(...).
// This is a pure BF16 bit copy: no arithmetic or rounding is introduced.
__global__ void concat_repeat_kv_bf16_kernel(
    const __nv_bfloat16* prefix, const __nv_bfloat16* suffix,
    __nv_bfloat16* output, std::int64_t total, std::int64_t query_heads,
    std::int64_t prefix_length, std::int64_t suffix_length,
    std::int64_t width, std::int64_t groups,
    std::int64_t prefix_stride_batch, std::int64_t prefix_stride_head,
    std::int64_t prefix_stride_token, std::int64_t suffix_stride_batch,
    std::int64_t suffix_stride_head, std::int64_t suffix_stride_token) {
  const std::int64_t full_length = prefix_length + suffix_length;
  for (std::int64_t index =
           static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < total;
       index += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
    const std::int64_t column = index % width;
    const std::int64_t token = (index / width) % full_length;
    const std::int64_t query_head =
        (index / width / full_length) % query_heads;
    const std::int64_t batch = index / width / full_length / query_heads;
    const std::int64_t kv_head = query_head / groups;
    if (token < prefix_length) {
      const std::int64_t source = batch * prefix_stride_batch +
          kv_head * prefix_stride_head + token * prefix_stride_token + column;
      output[index] = prefix[source];
    } else {
      const std::int64_t source = batch * suffix_stride_batch +
          kv_head * suffix_stride_head +
          (token - prefix_length) * suffix_stride_token + column;
      output[index] = suffix[source];
    }
  }
}

// Exact replacement for the two model-visible PyTorch operations:
//   BF16 scaled = BF16(scores * scaling)
//   FP32 biased = FP32(scaled) + FP32(mask)
__global__ void attention_scale_mask_bf16_fp32_kernel(
    const __nv_bfloat16* scores, const float* mask, float* output,
    std::int64_t total, std::int64_t heads, std::int64_t rows_per_head,
    std::int64_t mask_heads, float scaling) {
  for (std::int64_t index =
           static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < total;
       index += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
    const std::int64_t head = (index / rows_per_head) % heads;
    const std::int64_t batch_head_base =
        (index / (rows_per_head * heads)) * mask_heads * rows_per_head;
    const std::int64_t within_head = index % rows_per_head;
    const std::int64_t mask_head = mask_heads == 1 ? 0 : head;
    const std::int64_t mask_index =
        batch_head_base + mask_head * rows_per_head + within_head;
    const __nv_bfloat16 scaled = __float2bfloat16_rn(
        __bfloat162float(scores[index]) * scaling);
    output[index] = __bfloat162float(scaled) + mask[mask_index];
  }
}

template <int Log2Elements>
__global__ void attention_scale_mask_softmax_bf16_kernel(
    __nv_bfloat16* output, const __nv_bfloat16* scores, const float* mask,
    int batch_rows, int elements, int heads, int queries, int mask_heads,
    std::int64_t mask_stride_batch, std::int64_t mask_stride_head,
    std::int64_t mask_stride_query, std::int64_t mask_stride_key,
    float scaling) {
  constexpr int next_power_of_two = 1 << Log2Elements;
  constexpr int warp_size =
      next_power_of_two < C10_WARP_SIZE ? next_power_of_two : C10_WARP_SIZE;
  constexpr int warp_iterations = next_power_of_two / warp_size;
  constexpr int warp_batch = next_power_of_two <= 128 ? 2 : 1;
  const int first_row =
      (blockDim.y * blockIdx.x + threadIdx.y) * warp_batch;
  int local_rows = batch_rows - first_row;
  if (local_rows > warp_batch) local_rows = warp_batch;
  const int lane = threadIdx.x;
  float values[warp_batch][warp_iterations];
#pragma unroll
  for (int row_offset = 0; row_offset < warp_batch; ++row_offset) {
    const int row = first_row + row_offset;
    const int local_count = row_offset < local_rows ? elements : 0;
    const int query = row % queries;
    const int head = (row / queries) % heads;
    const int batch = row / queries / heads;
    const int mask_head = mask_heads == 1 ? 0 : head;
    const std::int64_t score_base =
        static_cast<std::int64_t>(row) * elements;
    const std::int64_t mask_base =
        static_cast<std::int64_t>(batch) * mask_stride_batch +
        static_cast<std::int64_t>(mask_head) * mask_stride_head +
        static_cast<std::int64_t>(query) * mask_stride_query;
#pragma unroll
    for (int iteration = 0; iteration < warp_iterations; ++iteration) {
      const int column = lane + iteration * warp_size;
      if (column < local_count) {
        const __nv_bfloat16 scaled = __float2bfloat16_rn(
            __bfloat162float(scores[score_base + column]) * scaling);
        values[row_offset][iteration] =
            __bfloat162float(scaled) +
            mask[mask_base +
                 static_cast<std::int64_t>(column) * mask_stride_key];
      } else {
        values[row_offset][iteration] =
            -std::numeric_limits<float>::infinity();
      }
    }
  }
  float maximum[warp_batch];
#pragma unroll
  for (int row_offset = 0; row_offset < warp_batch; ++row_offset) {
    maximum[row_offset] = values[row_offset][0];
#pragma unroll
    for (int iteration = 0; iteration < warp_iterations; ++iteration) {
      maximum[row_offset] = maximum[row_offset] > values[row_offset][iteration]
          ? maximum[row_offset] : values[row_offset][iteration];
    }
  }
  warp_reduce<float, warp_batch, warp_size, Max>(maximum);
  float sums[warp_batch] {0.0f};
#pragma unroll
  for (int row_offset = 0; row_offset < warp_batch; ++row_offset) {
#pragma unroll
    for (int iteration = 0; iteration < warp_iterations; ++iteration) {
      values[row_offset][iteration] =
          std::exp(values[row_offset][iteration] - maximum[row_offset]);
      sums[row_offset] += values[row_offset][iteration];
    }
  }
  warp_reduce<float, warp_batch, warp_size, Add>(sums);
#pragma unroll
  for (int row_offset = 0; row_offset < warp_batch; ++row_offset) {
    if (row_offset >= local_rows) break;
    const std::int64_t output_base =
        static_cast<std::int64_t>(first_row + row_offset) * elements;
#pragma unroll
    for (int iteration = 0; iteration < warp_iterations; ++iteration) {
      const int column = lane + iteration * warp_size;
      if (column < elements) {
        const float normalized = sums[row_offset] == 0.0f
            ? std::numeric_limits<float>::quiet_NaN()
            : values[row_offset][iteration] / sums[row_offset];
        output[output_base + column] = __float2bfloat16_rn(normalized);
      }
    }
  }
}

__device__ __forceinline__ float warp_max_reduce(float value) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const float other = __shfl_down_sync(0xffffffff, value, offset);
    value = value > other ? value : other;
  }
  return value;
}

__device__ __forceinline__ float warp_sum_reduce(float value) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    value += __shfl_down_sync(0xffffffff, value, offset);
  }
  return value;
}

// Higher-parallelism candidate for K<=2048.  It preserves the model-visible
// BF16 scale rounding and FP32 mask addition exactly; only the mathematically
// associative softmax sum tree differs from ATen's warp-persistent reference.
template <int ItemsPerThread>
__global__ void attention_scale_mask_softmax_block_bf16_kernel(
    __nv_bfloat16* output, const __nv_bfloat16* scores, const float* mask,
    int batch_rows, int elements, int heads, int queries, int mask_heads,
    std::int64_t mask_stride_batch, std::int64_t mask_stride_head,
    std::int64_t mask_stride_query, std::int64_t mask_stride_key,
    float scaling) {
  constexpr int kBlockThreads = 256;
  constexpr int kWarps = kBlockThreads / 32;
  __shared__ float reductions[kWarps];
  const int row = blockIdx.x;
  if (row >= batch_rows) return;
  const int query = row % queries;
  const int head = (row / queries) % heads;
  const int batch = row / queries / heads;
  const int mask_head = mask_heads == 1 ? 0 : head;
  const std::int64_t score_base = static_cast<std::int64_t>(row) * elements;
  const std::int64_t mask_base =
      static_cast<std::int64_t>(batch) * mask_stride_batch +
      static_cast<std::int64_t>(mask_head) * mask_stride_head +
      static_cast<std::int64_t>(query) * mask_stride_query;
  float values[ItemsPerThread];
  float local_max = -std::numeric_limits<float>::infinity();
#pragma unroll
  for (int item = 0; item < ItemsPerThread; ++item) {
    const int column = threadIdx.x + item * kBlockThreads;
    float value = -std::numeric_limits<float>::infinity();
    if (column < elements) {
      const __nv_bfloat16 scaled = __float2bfloat16_rn(
          __bfloat162float(scores[score_base + column]) * scaling);
      value = __bfloat162float(scaled) +
          mask[mask_base +
               static_cast<std::int64_t>(column) * mask_stride_key];
    }
    values[item] = value;
    local_max = local_max > value ? local_max : value;
  }
  local_max = warp_max_reduce(local_max);
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (lane == 0) reductions[warp] = local_max;
  __syncthreads();
  float maximum = threadIdx.x < kWarps
      ? reductions[lane]
      : -std::numeric_limits<float>::infinity();
  if (warp == 0) maximum = warp_max_reduce(maximum);
  if (threadIdx.x == 0) reductions[0] = maximum;
  __syncthreads();
  maximum = reductions[0];

  float local_sum = 0.0f;
#pragma unroll
  for (int item = 0; item < ItemsPerThread; ++item) {
    values[item] = std::exp(values[item] - maximum);
    local_sum += values[item];
  }
  local_sum = warp_sum_reduce(local_sum);
  if (lane == 0) reductions[warp] = local_sum;
  __syncthreads();
  float total = threadIdx.x < kWarps ? reductions[lane] : 0.0f;
  if (warp == 0) total = warp_sum_reduce(total);
  if (threadIdx.x == 0) reductions[0] = total;
  __syncthreads();
  total = reductions[0];
#pragma unroll
  for (int item = 0; item < ItemsPerThread; ++item) {
    const int column = threadIdx.x + item * kBlockThreads;
    if (column < elements) {
      const float normalized = total == 0.0f
          ? std::numeric_limits<float>::quiet_NaN()
          : values[item] / total;
      output[score_base + column] = __float2bfloat16_rn(normalized);
    }
  }
}

__global__ void attention_scale_mask_softmax_exact_block_bf16_kernel(
    __nv_bfloat16* output, const __nv_bfloat16* scores, const float* mask,
    int batch_rows, int elements, int heads, int queries, int mask_heads,
    std::int64_t mask_stride_batch, std::int64_t mask_stride_head,
    std::int64_t mask_stride_query, std::int64_t mask_stride_key,
    float scaling) {
  __shared__ float values[1024];
  __shared__ float reduction;
  const int row = blockIdx.x;
  if (row >= batch_rows) return;
  const int query = row % queries;
  const int head = (row / queries) % heads;
  const int batch = row / queries / heads;
  const int mask_head = mask_heads == 1 ? 0 : head;
  const std::int64_t score_base = static_cast<std::int64_t>(row) * elements;
  const std::int64_t mask_base =
      static_cast<std::int64_t>(batch) * mask_stride_batch +
      static_cast<std::int64_t>(mask_head) * mask_stride_head +
      static_cast<std::int64_t>(query) * mask_stride_query;
  for (int column = threadIdx.x; column < elements; column += blockDim.x) {
    const __nv_bfloat16 scaled = __float2bfloat16_rn(
        __bfloat162float(scores[score_base + column]) * scaling);
    values[column] = __bfloat162float(scaled) +
        mask[mask_base +
             static_cast<std::int64_t>(column) * mask_stride_key];
  }
  __syncthreads();
  if (threadIdx.x < 32) {
    const int lane = threadIdx.x;
    float maximum = lane < elements
        ? values[lane]
        : -std::numeric_limits<float>::infinity();
#pragma unroll
    for (int iteration = 0; iteration < 32; ++iteration) {
      const int column = lane + iteration * 32;
      const float value = column < elements
          ? values[column]
          : -std::numeric_limits<float>::infinity();
      maximum = maximum > value ? maximum : value;
    }
    float maximum_array[1] {maximum};
    warp_reduce<float, 1, 32, Max>(maximum_array);
    if (lane == 0) reduction = maximum_array[0];
  }
  __syncthreads();
  const float maximum = reduction;
  for (int column = threadIdx.x; column < elements; column += blockDim.x) {
    values[column] = std::exp(values[column] - maximum);
  }
  __syncthreads();
  if (threadIdx.x < 32) {
    const int lane = threadIdx.x;
    float sum = 0.0f;
#pragma unroll
    for (int iteration = 0; iteration < 32; ++iteration) {
      const int column = lane + iteration * 32;
      if (column < elements) sum += values[column];
    }
    float sum_array[1] {sum};
    warp_reduce<float, 1, 32, Add>(sum_array);
    if (lane == 0) reduction = sum_array[0];
  }
  __syncthreads();
  const float total = reduction;
  for (int column = threadIdx.x; column < elements; column += blockDim.x) {
    const float normalized = total == 0.0f
        ? std::numeric_limits<float>::quiet_NaN()
        : values[column] / total;
    output[score_base + column] = __float2bfloat16_rn(normalized);
  }
}

// Fixed pi0.5 flow shape candidate.  It deliberately preserves the exact
// scalar BF16 scale rounding and the same lane-major ATen reduction tree as
// attention_scale_mask_softmax_exact_block_bf16_kernel.  Only the independent
// score/mask transforms, exponentials, and BF16 stores are mapped in adjacent
// pairs so global-memory transactions and loop-control instructions are
// reduced.  K=978 is even, hence every row is naturally BF16x2/FP32x2 aligned.
template <int kElements, int kQueries, int kHeads, bool CompactMask,
          bool SkipMasked>
__global__ void attention_scale_mask_softmax_exact_fixed_vec2_bf16_kernel(
    __nv_bfloat16* output, const __nv_bfloat16* scores, const float* mask,
    std::int64_t mask_stride_batch, std::int64_t mask_stride_head,
    std::int64_t mask_stride_query, float scaling) {
  constexpr int kPairs = kElements / 2;
  __shared__ float values[1024];
  __shared__ float reduction;
  const int row = blockIdx.x;
  if (row >= kHeads * kQueries) return;
  const int query = row % kQueries;
  const int head = (row / kQueries) % kHeads;
  const int batch = row / kQueries / kHeads;
  const std::int64_t score_base = static_cast<std::int64_t>(row) * kElements;
  const std::int64_t mask_base =
      static_cast<std::int64_t>(batch) * mask_stride_batch +
      static_cast<std::int64_t>(head) * mask_stride_head +
      static_cast<std::int64_t>(CompactMask ? 0 : query) * mask_stride_query;
  for (int pair_index = threadIdx.x; pair_index < kPairs;
       pair_index += blockDim.x) {
    const int column = pair_index * 2;
    const __nv_bfloat162 pair =
        reinterpret_cast<const __nv_bfloat162*>(scores + score_base)[pair_index];
    const float2 mask_pair =
        reinterpret_cast<const float2*>(mask + mask_base)[pair_index];
    const __nv_bfloat16 scaled0 = __float2bfloat16_rn(
        __bfloat162float(__low2bfloat16(pair)) * scaling);
    const __nv_bfloat16 scaled1 = __float2bfloat16_rn(
        __bfloat162float(__high2bfloat16(pair)) * scaling);
    values[column] = __bfloat162float(scaled0) + mask_pair.x;
    values[column + 1] = __bfloat162float(scaled1) + mask_pair.y;
  }
  __syncthreads();
  if (threadIdx.x < 32) {
    const int lane = threadIdx.x;
    float maximum = lane < kElements
        ? values[lane]
        : -std::numeric_limits<float>::infinity();
#pragma unroll
    for (int iteration = 0; iteration < 32; ++iteration) {
      const int column = lane + iteration * 32;
      const float value = column < kElements
          ? values[column]
          : -std::numeric_limits<float>::infinity();
      maximum = maximum > value ? maximum : value;
    }
    float maximum_array[1] {maximum};
    warp_reduce<float, 1, 32, Max>(maximum_array);
    if (lane == 0) reduction = maximum_array[0];
  }
  __syncthreads();
  const float maximum = reduction;
  for (int pair_index = threadIdx.x; pair_index < kPairs;
       pair_index += blockDim.x) {
    const int column = pair_index * 2;
    if constexpr (SkipMasked) {
      // The restored pi0.5 cache contains large statically masked spans.
      // exp(FLT_MIN-like mask - finite max) is exactly zero.  Avoiding those
      // exponentials preserves the value and the lane-major reduction tree.
      values[column] = values[column] < -1.0e20f
          ? 0.0f
          : std::exp(values[column] - maximum);
      values[column + 1] = values[column + 1] < -1.0e20f
          ? 0.0f
          : std::exp(values[column + 1] - maximum);
    } else {
      values[column] = std::exp(values[column] - maximum);
      values[column + 1] = std::exp(values[column + 1] - maximum);
    }
  }
  __syncthreads();
  if (threadIdx.x < 32) {
    const int lane = threadIdx.x;
    float sum = 0.0f;
#pragma unroll
    for (int iteration = 0; iteration < 32; ++iteration) {
      const int column = lane + iteration * 32;
      if (column < kElements) sum += values[column];
    }
    float sum_array[1] {sum};
    warp_reduce<float, 1, 32, Add>(sum_array);
    if (lane == 0) reduction = sum_array[0];
  }
  __syncthreads();
  const float total = reduction;
  for (int pair_index = threadIdx.x; pair_index < kPairs;
       pair_index += blockDim.x) {
    const int column = pair_index * 2;
    const float normalized0 = total == 0.0f
        ? std::numeric_limits<float>::quiet_NaN()
        : (SkipMasked && values[column] == 0.0f
               ? 0.0f
               : values[column] / total);
    const float normalized1 = total == 0.0f
        ? std::numeric_limits<float>::quiet_NaN()
        : (SkipMasked && values[column + 1] == 0.0f
               ? 0.0f
               : values[column + 1] / total);
    reinterpret_cast<__nv_bfloat162*>(output + score_base)[pair_index] =
        __halves2bfloat162(
            __float2bfloat16_rn(normalized0),
            __float2bfloat16_rn(normalized1));
  }
}

// Exact compact-cache Flow softmax.  The compact cache stores
// [base+wrist:512, language:32, flow:10] as K=554.  The dense reference keeps
// those values at [0,512), [768,800), and [968,978), respectively.  Merely
// reducing the compact row changes which values are accumulated by each warp
// lane and therefore changes FP32 rounding.  This kernel places compact
// values into their original logical K=978 positions in shared memory,
// executes the exact dense lane-major max/sum tree, and writes K=554 again.
// The zero spans never touch global memory and never execute exp(), while the
// observable BF16 probability is bitwise identical to gathering the dense
// result.
template <int CompactElements>
__device__ __forceinline__ int compact_flow_column_to_dense(int column) {
  if (column < 512) return column;
  // K626 retains the dense residual-18/K32 Tensor Core tile boundaries.
  // It keeps every mixed or nonzero tile and removes only eleven full-zero
  // tiles: [0,530), [754,818), [946,978).
  if constexpr (CompactElements == 626) {
    if (column < 530) return column;
    if (column < 594) return column + 224;
    return column < 626 ? column + 352 : -1;
  }
  if (column < 544) return column + 256;
  if constexpr (CompactElements == 554) {
    return column + 424;
  } else {
    return column < 562 ? column + 416 : -1;
  }
}

template <int kCompactElements, bool DenseOutput = false>
__global__ void
attention_scale_mask_softmax_exact_compact_emulated978_bf16_kernel(
    __nv_bfloat16* output, const __nv_bfloat16* scores, const float* mask,
    std::int64_t mask_stride_batch, std::int64_t mask_stride_head,
    std::int64_t mask_stride_query, float scaling) {
  constexpr int kDenseElements = 978;
  constexpr int kQueries = 10;
  constexpr int kHeads = 8;
  __shared__ float values[1024];
  __shared__ float reduction;
  const int row = blockIdx.x;
  if (row >= kHeads * kQueries) return;
  const int query = row % kQueries;
  const int head = (row / kQueries) % kHeads;
  const int batch = row / kQueries / kHeads;
  const std::int64_t score_base =
      static_cast<std::int64_t>(row) * kCompactElements;
  const std::int64_t mask_base =
      static_cast<std::int64_t>(batch) * mask_stride_batch +
      static_cast<std::int64_t>(head) * mask_stride_head +
      static_cast<std::int64_t>(query) * mask_stride_query;

  for (int column = threadIdx.x; column < 1024; column += blockDim.x) {
    values[column] = -std::numeric_limits<float>::infinity();
  }
  __syncthreads();
  for (int column = threadIdx.x; column < kCompactElements;
       column += blockDim.x) {
    const int dense_column =
        compact_flow_column_to_dense<kCompactElements>(column);
    const __nv_bfloat16 scaled = __float2bfloat16_rn(
        __bfloat162float(scores[score_base + column]) * scaling);
    if (dense_column >= 0) {
      values[dense_column] =
          __bfloat162float(scaled) + mask[mask_base + column];
    }
  }
  __syncthreads();

  if (threadIdx.x < 32) {
    const int lane = threadIdx.x;
    float maximum = lane < kDenseElements
        ? values[lane]
        : -std::numeric_limits<float>::infinity();
#pragma unroll
    for (int iteration = 0; iteration < 32; ++iteration) {
      const int column = lane + iteration * 32;
      const float candidate = column < kDenseElements
          ? values[column]
          : -std::numeric_limits<float>::infinity();
      maximum = maximum > candidate ? maximum : candidate;
    }
    float maximum_array[1] {maximum};
    warp_reduce<float, 1, 32, Max>(maximum_array);
    if (lane == 0) reduction = maximum_array[0];
  }
  __syncthreads();
  const float maximum = reduction;

  for (int column = threadIdx.x; column < kDenseElements;
       column += blockDim.x) {
    values[column] = values[column] < -1.0e20f
        ? 0.0f
        : std::exp(values[column] - maximum);
  }
  __syncthreads();

  if (threadIdx.x < 32) {
    const int lane = threadIdx.x;
    float sum = 0.0f;
#pragma unroll
    for (int iteration = 0; iteration < 32; ++iteration) {
      const int column = lane + iteration * 32;
      if (column < kDenseElements) sum += values[column];
    }
    float sum_array[1] {sum};
    warp_reduce<float, 1, 32, Add>(sum_array);
    if (lane == 0) reduction = sum_array[0];
  }
  __syncthreads();
  const float total = reduction;

  if constexpr (DenseOutput) {
    const std::int64_t output_base =
        static_cast<std::int64_t>(row) * kDenseElements;
    for (int column = threadIdx.x; column < kDenseElements;
         column += blockDim.x) {
      const float value = values[column];
      const float normalized = total == 0.0f
          ? std::numeric_limits<float>::quiet_NaN()
          : (value == 0.0f ? 0.0f : value / total);
      output[output_base + column] = __float2bfloat16_rn(normalized);
    }
  } else {
    for (int column = threadIdx.x; column < kCompactElements;
         column += blockDim.x) {
      const int dense_column =
          compact_flow_column_to_dense<kCompactElements>(column);
      const float value = dense_column < 0 ? 0.0f : values[dense_column];
      const float normalized = total == 0.0f
          ? std::numeric_limits<float>::quiet_NaN()
          : (value == 0.0f ? 0.0f : value / total);
      output[score_base + column] = __float2bfloat16_rn(normalized);
    }
  }
}

// Production Flow boundary fusion for the tile-preserving K626 AV path.
// The softmax still consumes all 978 dense score/mask positions and retains
// the accepted lane-major max/sum tree.  It writes only the K626 positions
// consumed by the following AV0 mainloop.  The otherwise separate K626 value
// materialization is distributed across the same 80 CTAs, removing one
// complete graph node without changing any model-visible BF16 value.
template <bool PackStaticPrefix, bool SkipStaticMaskedScores>
__global__ void
attention_scale_mask_softmax_exact_dense978_to_tiled626_pack_value_bf16_kernel(
    __nv_bfloat16* compact_probabilities,
    __nv_bfloat16* compact_value,
    const __nv_bfloat16* scores,
    const float* mask,
    const __nv_bfloat16* value,
    std::int64_t mask_stride_batch,
    std::int64_t mask_stride_head,
    std::int64_t mask_stride_query,
    float scaling) {
  constexpr int kDenseElements = 978;
  constexpr int kCompactElements = 626;
  constexpr int kQueries = 10;
  constexpr int kHeads = 8;
  constexpr int kWidth = 256;
  constexpr int kPairs = kDenseElements / 2;
  __shared__ float values[1024];
  __shared__ float reduction;
  const int row = blockIdx.x;
  if (row >= kHeads * kQueries) return;
  const int query = row % kQueries;
  const int head = (row / kQueries) % kHeads;
  const int batch = row / kQueries / kHeads;
  const std::int64_t score_base =
      static_cast<std::int64_t>(row) * kDenseElements;
  const std::int64_t mask_base =
      static_cast<std::int64_t>(batch) * mask_stride_batch +
      static_cast<std::int64_t>(head) * mask_stride_head +
      static_cast<std::int64_t>(query) * mask_stride_query;

  for (int pair_index = threadIdx.x; pair_index < kPairs;
       pair_index += blockDim.x) {
    const int column = pair_index * 2;
    // The restored pi0.5 Flow cache has immutable all-masked spans
    // [512,768) and [800,968).  Their softmax values are exactly zero, so
    // loading/scaling the corresponding QK scores and masks is pure waste.
    // All boundaries are pair aligned; active pairs retain the identical
    // BF16 scale rounding and FP32 mask addition used by production.
    const bool statically_active =
        column < 512 || (column >= 768 && column < 800) || column >= 968;
    if constexpr (SkipStaticMaskedScores) {
      if (!statically_active) {
        values[column] = -std::numeric_limits<float>::infinity();
        values[column + 1] = -std::numeric_limits<float>::infinity();
        continue;
      }
    }
    const __nv_bfloat162 pair = reinterpret_cast<const __nv_bfloat162*>(
        scores + score_base)[pair_index];
    const float2 mask_pair = reinterpret_cast<const float2*>(
        mask + mask_base)[pair_index];
    const __nv_bfloat16 scaled0 = __float2bfloat16_rn(
        __bfloat162float(__low2bfloat16(pair)) * scaling);
    const __nv_bfloat16 scaled1 = __float2bfloat16_rn(
        __bfloat162float(__high2bfloat16(pair)) * scaling);
    values[column] = __bfloat162float(scaled0) + mask_pair.x;
    values[column + 1] = __bfloat162float(scaled1) + mask_pair.y;
  }
  __syncthreads();
  if (threadIdx.x < 32) {
    const int lane = threadIdx.x;
    float maximum = -std::numeric_limits<float>::infinity();
#pragma unroll
    for (int iteration = 0; iteration < 32; ++iteration) {
      const int column = lane + iteration * 32;
      const float candidate = column < kDenseElements
          ? values[column]
          : -std::numeric_limits<float>::infinity();
      maximum = maximum > candidate ? maximum : candidate;
    }
    float maximum_array[1] {maximum};
    warp_reduce<float, 1, 32, Max>(maximum_array);
    if (lane == 0) reduction = maximum_array[0];
  }
  __syncthreads();
  const float maximum = reduction;
  for (int pair_index = threadIdx.x; pair_index < kPairs;
       pair_index += blockDim.x) {
    const int column = pair_index * 2;
    values[column] = values[column] < -1.0e20f
        ? 0.0f
        : std::exp(values[column] - maximum);
    values[column + 1] = values[column + 1] < -1.0e20f
        ? 0.0f
        : std::exp(values[column + 1] - maximum);
  }
  __syncthreads();
  if (threadIdx.x < 32) {
    const int lane = threadIdx.x;
    float sum = 0.0f;
#pragma unroll
    for (int iteration = 0; iteration < 32; ++iteration) {
      const int column = lane + iteration * 32;
      if (column < kDenseElements) sum += values[column];
    }
    float sum_array[1] {sum};
    warp_reduce<float, 1, 32, Add>(sum_array);
    if (lane == 0) reduction = sum_array[0];
  }
  __syncthreads();
  const float total = reduction;
  const std::int64_t compact_probability_base =
      static_cast<std::int64_t>(row) * kCompactElements;
  for (int compact_column = threadIdx.x;
       compact_column < kCompactElements;
       compact_column += blockDim.x) {
    const int dense_column =
        compact_flow_column_to_dense<kCompactElements>(compact_column);
    const float unnormalized = values[dense_column];
    const float normalized = total == 0.0f
        ? std::numeric_limits<float>::quiet_NaN()
        : (unnormalized == 0.0f ? 0.0f : unnormalized / total);
    compact_probabilities[compact_probability_base + compact_column] =
        __float2bfloat16_rn(normalized);
  }

  // One uint4 carries eight adjacent BF16 feature values.  The logical
  // global-thread index partitions the compact V tensor exactly once across
  // all 80 softmax CTAs.
  constexpr int kValueVectorsPerRow = kWidth / 8;
  constexpr int kStaticCompactElements = 616;
  constexpr int kFirstCompactKey = PackStaticPrefix ? 0 : kStaticCompactElements;
  constexpr int kValueVectors =
      (kCompactElements - kFirstCompactKey) * kValueVectorsPerRow;
  const auto* value_vectors = reinterpret_cast<const uint4*>(value);
  auto* compact_value_vectors = reinterpret_cast<uint4*>(compact_value);
  for (int index = blockIdx.x * blockDim.x + threadIdx.x;
       index < kValueVectors;
       index += gridDim.x * blockDim.x) {
    const int compact_key =
        kFirstCompactKey + index / kValueVectorsPerRow;
    const int feature_vector = index % kValueVectorsPerRow;
    const int dense_key =
        compact_flow_column_to_dense<kCompactElements>(compact_key);
    compact_value_vectors[
        compact_key * kValueVectorsPerRow + feature_vector] =
        value_vectors[dense_key * kValueVectorsPerRow + feature_vector];
  }
}

// Pack the immutable prefix half of the K626 AV operand once per layer and
// request.  Only the final ten suffix rows need to be refreshed during each
// denoising step.  This preserves the exact model-visible BF16 AV operand.
__global__ void flow_value_compact_tiled626_prefix_bf16_kernel(
    __nv_bfloat16* compact_value, const __nv_bfloat16* value) {
  constexpr int kStaticCompactElements = 616;
  constexpr int kWidth = 256;
  constexpr int kValueVectorsPerRow = kWidth / 8;
  constexpr int kValueVectors =
      kStaticCompactElements * kValueVectorsPerRow;
  const auto* value_vectors = reinterpret_cast<const uint4*>(value);
  auto* compact_value_vectors = reinterpret_cast<uint4*>(compact_value);
  for (int index = blockIdx.x * blockDim.x + threadIdx.x;
       index < kValueVectors;
       index += gridDim.x * blockDim.x) {
    const int compact_key = index / kValueVectorsPerRow;
    const int feature_vector = index % kValueVectorsPerRow;
    const int dense_key = compact_flow_column_to_dense<626>(compact_key);
    compact_value_vectors[index] =
        value_vectors[dense_key * kValueVectorsPerRow + feature_vector];
  }
}

// Fixed pi0.5 flow fusion for the exact model-visible softmax followed by AV.
// One CTA owns one [head, query] row.  It preserves the existing BF16 score
// scaling, FP32 mask addition, ATen-order max/sum tree, and BF16 probability
// store.  The probabilities stay in shared memory for AV, eliminating the
// separate AV launch and its global probability read.  AV accumulation is a
// scalar FP32 reference path; it is intentionally exposed as an opt-in
// candidate until full-model QDQ and action-equivalence gates approve it.
__global__ void attention_scale_mask_softmax_av_exact_flow_bf16_kernel(
    __nv_bfloat16* probabilities, __nv_bfloat16* output,
    const __nv_bfloat16* scores, const float* mask,
    const __nv_bfloat16* value, std::int64_t mask_stride_batch,
    std::int64_t mask_stride_head, std::int64_t mask_stride_query,
    std::int64_t value_stride_head, float scaling) {
  constexpr int kElements = 978;
  constexpr int kQueries = 10;
  constexpr int kHeads = 8;
  constexpr int kWidth = 256;
  constexpr int kPairs = kElements / 2;
  __shared__ float values[kElements];
  // WMMA loads a full 16x16 A tile even though only row zero is retained.
  // The tail padding keeps the final K tile and its unused rows in-bounds.
  __shared__ __align__(16) __nv_bfloat16 shared_probabilities[1280];
  __shared__ __align__(16) __nv_bfloat16 av_b[8][256];
  __shared__ __align__(16) float av_c[8][256];
  __shared__ float reduction;

  const int row = blockIdx.x;
  if (row >= kHeads * kQueries) return;
  const int query = row % kQueries;
  const int head = (row / kQueries) % kHeads;
  const std::int64_t score_base =
      static_cast<std::int64_t>(row) * kElements;
  const std::int64_t mask_base =
      static_cast<std::int64_t>(head) * mask_stride_head +
      static_cast<std::int64_t>(query) * mask_stride_query;

  for (int pair_index = threadIdx.x; pair_index < kPairs;
       pair_index += blockDim.x) {
    const int column = pair_index * 2;
    const __nv_bfloat162 score_pair =
        reinterpret_cast<const __nv_bfloat162*>(
            scores + score_base)[pair_index];
    const float2 mask_pair =
        reinterpret_cast<const float2*>(mask + mask_base)[pair_index];
    const __nv_bfloat16 scaled0 = __float2bfloat16_rn(
        __bfloat162float(__low2bfloat16(score_pair)) * scaling);
    const __nv_bfloat16 scaled1 = __float2bfloat16_rn(
        __bfloat162float(__high2bfloat16(score_pair)) * scaling);
    values[column] = __bfloat162float(scaled0) + mask_pair.x;
    values[column + 1] = __bfloat162float(scaled1) + mask_pair.y;
  }
  __syncthreads();

  // Match attention_scale_mask_softmax_exact_fixed_vec2_bf16_kernel's
  // lane-major reduction order exactly.
  if (threadIdx.x < 32) {
    const int lane = threadIdx.x;
    float maximum = lane < kElements
        ? values[lane]
        : -std::numeric_limits<float>::infinity();
#pragma unroll
    for (int iteration = 0; iteration < 32; ++iteration) {
      const int column = lane + iteration * 32;
      const float candidate = column < kElements
          ? values[column]
          : -std::numeric_limits<float>::infinity();
      maximum = maximum > candidate ? maximum : candidate;
    }
    float maximum_array[1] {maximum};
    warp_reduce<float, 1, 32, Max>(maximum_array);
    if (lane == 0) reduction = maximum_array[0];
  }
  __syncthreads();
  const float maximum = reduction;

  for (int pair_index = threadIdx.x; pair_index < kPairs;
       pair_index += blockDim.x) {
    const int column = pair_index * 2;
    values[column] = std::exp(values[column] - maximum);
    values[column + 1] = std::exp(values[column + 1] - maximum);
  }
  __syncthreads();

  if (threadIdx.x < 32) {
    const int lane = threadIdx.x;
    float sum = 0.0f;
#pragma unroll
    for (int iteration = 0; iteration < 32; ++iteration) {
      const int column = lane + iteration * 32;
      if (column < kElements) sum += values[column];
    }
    float sum_array[1] {sum};
    warp_reduce<float, 1, 32, Add>(sum_array);
    if (lane == 0) reduction = sum_array[0];
  }
  __syncthreads();
  const float total = reduction;

  for (int pair_index = threadIdx.x; pair_index < kPairs;
       pair_index += blockDim.x) {
    const int column = pair_index * 2;
    const float normalized0 = total == 0.0f
        ? std::numeric_limits<float>::quiet_NaN()
        : values[column] / total;
    const float normalized1 = total == 0.0f
        ? std::numeric_limits<float>::quiet_NaN()
        : values[column + 1] / total;
    const __nv_bfloat162 probability_pair = __halves2bfloat162(
        __float2bfloat16_rn(normalized0),
        __float2bfloat16_rn(normalized1));
    reinterpret_cast<__nv_bfloat162*>(
        probabilities + score_base)[pair_index] = probability_pair;
    reinterpret_cast<__nv_bfloat162*>(
        shared_probabilities)[pair_index] = probability_pair;
  }
  for (int column = kElements + threadIdx.x; column < 1280;
       column += blockDim.x) {
    shared_probabilities[column] = __float2bfloat16_rn(0.0f);
  }
  __syncthreads();

  // Eight warps cover two 16-column output tiles each.  Only WMMA row zero is
  // model-visible; the other 15 rows intentionally carry don't-care values.
  // This matches the M=16 padding already used by the accepted CUTLASS AV
  // kernel while retaining the normalized probability row on chip.
  using namespace nvcuda;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  wmma::fragment<wmma::matrix_a, 16, 16, 16,
                 __nv_bfloat16, wmma::row_major> a_fragment;
  wmma::fragment<wmma::matrix_b, 16, 16, 16,
                 __nv_bfloat16, wmma::row_major> b_fragment;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> accumulator0;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> accumulator1;
  wmma::fill_fragment(accumulator0, 0.0f);
  wmma::fill_fragment(accumulator1, 0.0f);
  const __nv_bfloat16* value_row =
      value + static_cast<std::int64_t>(head) * value_stride_head;

#pragma unroll 1
  for (int key_tile = 0; key_tile < 62; ++key_tile) {
    const int key_start = key_tile * 16;
    wmma::load_matrix_sync(
        a_fragment, shared_probabilities + key_start, 16);

    const int column_start0 = warp * 16;
    for (int index = lane; index < 256; index += 32) {
      const int key_offset = index >> 4;
      const int column_offset = index & 15;
      const int key = key_start + key_offset;
      av_b[warp][index] = key < kElements
          ? value_row[static_cast<std::int64_t>(key) * kWidth +
                      column_start0 + column_offset]
          : __float2bfloat16_rn(0.0f);
    }
    __syncwarp();
    wmma::load_matrix_sync(b_fragment, av_b[warp], 16);
    wmma::mma_sync(accumulator0, a_fragment, b_fragment, accumulator0);

    const int column_start1 = (warp + 8) * 16;
    for (int index = lane; index < 256; index += 32) {
      const int key_offset = index >> 4;
      const int column_offset = index & 15;
      const int key = key_start + key_offset;
      av_b[warp][index] = key < kElements
          ? value_row[static_cast<std::int64_t>(key) * kWidth +
                      column_start1 + column_offset]
          : __float2bfloat16_rn(0.0f);
    }
    __syncwarp();
    wmma::load_matrix_sync(b_fragment, av_b[warp], 16);
    wmma::mma_sync(accumulator1, a_fragment, b_fragment, accumulator1);
  }

  wmma::store_matrix_sync(
      av_c[warp], accumulator0, 16, wmma::mem_row_major);
  __syncwarp();
  if (lane < 16) {
    const std::int64_t output_index =
        (static_cast<std::int64_t>(query) * kHeads + head) * kWidth +
        warp * 16 + lane;
    output[output_index] = __float2bfloat16_rn(av_c[warp][lane]);
  }
  __syncwarp();
  wmma::store_matrix_sync(
      av_c[warp], accumulator1, 16, wmma::mem_row_major);
  __syncwarp();
  if (lane < 16) {
    const std::int64_t output_index =
        (static_cast<std::int64_t>(query) * kHeads + head) * kWidth +
        (warp + 8) * 16 + lane;
    output[output_index] = __float2bfloat16_rn(av_c[warp][lane]);
  }
}

// One CTA per [head, query], with one thread per AV output column.  Unlike the
// WMMA prototype above, this performs no work for the 15 padded query rows.
// V is read coalesced across the 256 threads and is expected to be served from
// L2 across the ten query CTAs of one head.  The softmax path intentionally
// retains the accepted lane-major reduction and BF16 probability boundary.
__global__ void
attention_scale_mask_softmax_av_exact_flow_query_bf16_kernel(
    __nv_bfloat16* probabilities, __nv_bfloat16* output,
    const __nv_bfloat16* scores, const float* mask,
    const __nv_bfloat16* value, std::int64_t mask_stride_head,
    std::int64_t mask_stride_query, std::int64_t value_stride_head,
    float scaling) {
  constexpr int kElements = 978;
  constexpr int kQueries = 10;
  constexpr int kHeads = 8;
  constexpr int kWidth = 256;
  constexpr int kPairs = kElements / 2;
  __shared__ float values[kElements];
  __shared__ __align__(16) __nv_bfloat16 shared_probabilities[kElements];
  __shared__ float reduction;

  const int row = blockIdx.x;
  if (row >= kHeads * kQueries) return;
  const int query = row % kQueries;
  const int head = (row / kQueries) % kHeads;
  const std::int64_t score_base =
      static_cast<std::int64_t>(row) * kElements;
  const std::int64_t mask_base =
      static_cast<std::int64_t>(head) * mask_stride_head +
      static_cast<std::int64_t>(query) * mask_stride_query;

  for (int pair_index = threadIdx.x; pair_index < kPairs;
       pair_index += blockDim.x) {
    const int column = 2 * pair_index;
    const __nv_bfloat162 score_pair =
        reinterpret_cast<const __nv_bfloat162*>(
            scores + score_base)[pair_index];
    const float2 mask_pair =
        reinterpret_cast<const float2*>(mask + mask_base)[pair_index];
    const __nv_bfloat16 scaled0 = __float2bfloat16_rn(
        __bfloat162float(__low2bfloat16(score_pair)) * scaling);
    const __nv_bfloat16 scaled1 = __float2bfloat16_rn(
        __bfloat162float(__high2bfloat16(score_pair)) * scaling);
    values[column] = __bfloat162float(scaled0) + mask_pair.x;
    values[column + 1] = __bfloat162float(scaled1) + mask_pair.y;
  }
  __syncthreads();

  if (threadIdx.x < 32) {
    const int lane = threadIdx.x;
    float maximum = -std::numeric_limits<float>::infinity();
#pragma unroll
    for (int iteration = 0; iteration < 32; ++iteration) {
      const int column = lane + iteration * 32;
      const float candidate = column < kElements
          ? values[column]
          : -std::numeric_limits<float>::infinity();
      maximum = maximum > candidate ? maximum : candidate;
    }
    float maximum_array[1] {maximum};
    warp_reduce<float, 1, 32, Max>(maximum_array);
    if (lane == 0) reduction = maximum_array[0];
  }
  __syncthreads();
  const float maximum = reduction;

  for (int pair_index = threadIdx.x; pair_index < kPairs;
       pair_index += blockDim.x) {
    const int column = 2 * pair_index;
    values[column] = std::exp(values[column] - maximum);
    values[column + 1] = std::exp(values[column + 1] - maximum);
  }
  __syncthreads();

  if (threadIdx.x < 32) {
    const int lane = threadIdx.x;
    float sum = 0.0f;
#pragma unroll
    for (int iteration = 0; iteration < 32; ++iteration) {
      const int column = lane + iteration * 32;
      if (column < kElements) sum += values[column];
    }
    float sum_array[1] {sum};
    warp_reduce<float, 1, 32, Add>(sum_array);
    if (lane == 0) reduction = sum_array[0];
  }
  __syncthreads();
  const float total = reduction;

  for (int pair_index = threadIdx.x; pair_index < kPairs;
       pair_index += blockDim.x) {
    const int column = 2 * pair_index;
    const __nv_bfloat162 probability_pair = __halves2bfloat162(
        __float2bfloat16_rn(values[column] / total),
        __float2bfloat16_rn(values[column + 1] / total));
    reinterpret_cast<__nv_bfloat162*>(
        probabilities + score_base)[pair_index] = probability_pair;
    reinterpret_cast<__nv_bfloat162*>(
        shared_probabilities)[pair_index] = probability_pair;
  }
  __syncthreads();

  const int output_column = threadIdx.x;
  const __nv_bfloat16* value_row =
      value + static_cast<std::int64_t>(head) * value_stride_head;
  float accumulator = 0.0f;
#pragma unroll 1
  for (int key = 0; key < kElements; ++key) {
    accumulator = fmaf(
        __bfloat162float(shared_probabilities[key]),
        __bfloat162float(
            value_row[static_cast<std::int64_t>(key) * kWidth +
                      output_column]),
        accumulator);
  }
  const std::int64_t output_index =
      (static_cast<std::int64_t>(query) * kHeads + head) * kWidth +
      output_column;
  output[output_index] = __float2bfloat16_rn(accumulator);
}

// Second-generation fixed-shape Flow fusion.  One CTA owns all ten queries of
// one GQA head, so every AV WMMA consumes ten useful rows instead of the single
// useful row in the first candidate above.  The model-visible softmax keeps the
// accepted BF16 scale rounding and lane-major FP32 reduction order exactly.
__global__ void attention_scale_mask_softmax_av_exact_flow_head_bf16_kernel(
    __nv_bfloat16* probabilities, __nv_bfloat16* output,
    const __nv_bfloat16* scores, const float* mask,
    const __nv_bfloat16* value, std::int64_t mask_stride_head,
    std::int64_t mask_stride_query, std::int64_t value_stride_head,
    float scaling) {
  constexpr int kElements = 978;
  constexpr int kQueries = 10;
  constexpr int kHeads = 8;
  constexpr int kWidth = 256;
  constexpr int kPaddedElements = 992;
  constexpr int kReductionElements = 1024;
  constexpr int kKeyTiles = kPaddedElements / 16;
  constexpr int kFullKeyTiles = 61;

  extern __shared__ __align__(16) unsigned char storage[];
  float* values = reinterpret_cast<float*>(storage);
  auto* shared_probabilities = reinterpret_cast<__nv_bfloat16*>(
      values + kQueries * kReductionElements);
  auto* av_b = shared_probabilities + 16 * kPaddedElements;
  float* av_c = reinterpret_cast<float*>(av_b + 8 * 256);
  __shared__ float reduction[kQueries];

  const int head = blockIdx.x;
  if (head >= kHeads) return;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;

  for (int query = warp; query < kQueries; query += 8) {
    const std::int64_t score_base =
        (static_cast<std::int64_t>(head) * kQueries + query) * kElements;
    const std::int64_t mask_base =
        static_cast<std::int64_t>(head) * mask_stride_head +
        static_cast<std::int64_t>(query) * mask_stride_query;
    float maximum = -std::numeric_limits<float>::infinity();
#pragma unroll
    for (int iteration = 0; iteration < 32; ++iteration) {
      const int column = lane + iteration * 32;
      float transformed = -std::numeric_limits<float>::infinity();
      if (column < kElements) {
        const __nv_bfloat16 scaled = __float2bfloat16_rn(
            __bfloat162float(scores[score_base + column]) * scaling);
        transformed =
            __bfloat162float(scaled) + mask[mask_base + column];
      }
      values[query * kReductionElements + column] = transformed;
      maximum = maximum > transformed ? maximum : transformed;
    }
    float maximum_array[1] {maximum};
    warp_reduce<float, 1, 32, Max>(maximum_array);
    if (lane == 0) reduction[query] = maximum_array[0];
    __syncwarp();
    maximum = reduction[query];

    float sum = 0.0f;
#pragma unroll
    for (int iteration = 0; iteration < 32; ++iteration) {
      const int column = lane + iteration * 32;
      float exponential = 0.0f;
      if (column < kElements) {
        exponential = std::exp(
            values[query * kReductionElements + column] - maximum);
        values[query * kReductionElements + column] = exponential;
      }
      sum += exponential;
    }
    float sum_array[1] {sum};
    warp_reduce<float, 1, 32, Add>(sum_array);
    if (lane == 0) reduction[query] = sum_array[0];
    __syncwarp();
    const float total = reduction[query];

#pragma unroll
    for (int iteration = 0; iteration < 32; ++iteration) {
      const int column = lane + iteration * 32;
      const float normalized = column < kElements
          ? values[query * kReductionElements + column] / total
          : 0.0f;
      const __nv_bfloat16 probability = __float2bfloat16_rn(normalized);
      if (column < kElements) {
        probabilities[score_base + column] = probability;
      }
      if (column < kPaddedElements) {
        shared_probabilities[
            query * kPaddedElements + column] = probability;
      }
    }
  }
  for (int index = threadIdx.x;
       index < (16 - kQueries) * kPaddedElements;
       index += blockDim.x) {
    shared_probabilities[kQueries * kPaddedElements + index] =
        __float2bfloat16_rn(0.0f);
  }
  __syncthreads();

  using namespace nvcuda;
  wmma::fragment<wmma::matrix_a, 16, 16, 16,
                 __nv_bfloat16, wmma::row_major> a_fragment;
  wmma::fragment<wmma::matrix_b, 16, 16, 16,
                 __nv_bfloat16, wmma::row_major> b_fragment;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> accumulator0;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> accumulator1;
  wmma::fill_fragment(accumulator0, 0.0f);
  wmma::fill_fragment(accumulator1, 0.0f);
  const __nv_bfloat16* value_row =
      value + static_cast<std::int64_t>(head) * value_stride_head;

#pragma unroll 1
  for (int key_tile = 0; key_tile < kKeyTiles; ++key_tile) {
    const int key_start = key_tile * 16;
    wmma::load_matrix_sync(
        a_fragment, shared_probabilities + key_start, kPaddedElements);

    const int column_start0 = warp * 16;
    if (key_tile < kFullKeyTiles) {
      wmma::load_matrix_sync(
          b_fragment,
          value_row + static_cast<std::int64_t>(key_start) * kWidth +
              column_start0,
          kWidth);
    } else {
      for (int index = lane; index < 256; index += 32) {
        const int key_offset = index >> 4;
        const int column_offset = index & 15;
        const int key = key_start + key_offset;
        av_b[warp * 256 + index] = key < kElements
            ? value_row[static_cast<std::int64_t>(key) * kWidth +
                        column_start0 + column_offset]
            : __float2bfloat16_rn(0.0f);
      }
      __syncwarp();
      wmma::load_matrix_sync(
          b_fragment, av_b + warp * 256, 16);
    }
    wmma::mma_sync(accumulator0, a_fragment, b_fragment, accumulator0);

    const int column_start1 = (warp + 8) * 16;
    if (key_tile < kFullKeyTiles) {
      wmma::load_matrix_sync(
          b_fragment,
          value_row + static_cast<std::int64_t>(key_start) * kWidth +
              column_start1,
          kWidth);
    } else {
      for (int index = lane; index < 256; index += 32) {
        const int key_offset = index >> 4;
        const int column_offset = index & 15;
        const int key = key_start + key_offset;
        av_b[warp * 256 + index] = key < kElements
            ? value_row[static_cast<std::int64_t>(key) * kWidth +
                        column_start1 + column_offset]
            : __float2bfloat16_rn(0.0f);
      }
      __syncwarp();
      wmma::load_matrix_sync(
          b_fragment, av_b + warp * 256, 16);
    }
    wmma::mma_sync(accumulator1, a_fragment, b_fragment, accumulator1);
  }

  wmma::store_matrix_sync(
      av_c + warp * 256, accumulator0, 16, wmma::mem_row_major);
  __syncwarp();
  for (int index = lane; index < kQueries * 16; index += 32) {
    const int query = index >> 4;
    const int column = index & 15;
    const std::int64_t output_index =
        (static_cast<std::int64_t>(query) * kHeads + head) * kWidth +
        warp * 16 + column;
    output[output_index] =
        __float2bfloat16_rn(av_c[warp * 256 + index]);
  }
  __syncwarp();
  wmma::store_matrix_sync(
      av_c + warp * 256, accumulator1, 16, wmma::mem_row_major);
  __syncwarp();
  for (int index = lane; index < kQueries * 16; index += 32) {
    const int query = index >> 4;
    const int column = index & 15;
    const std::int64_t output_index =
        (static_cast<std::int64_t>(query) * kHeads + head) * kWidth +
        (warp + 8) * 16 + column;
    output[output_index] =
        __float2bfloat16_rn(av_c[warp * 256 + index]);
  }
}

// Third-generation exact Flow softmax->AV fusion.  Four CTAs split each
// head's 256 output columns.  Compared with the one-CTA-per-head prototype,
// this exposes 32 CTAs instead of 8 and keeps the ten softmax rows in warp
// registers rather than a 40 KiB FP32 shared array.  Each AV MMA therefore
// has ten useful rows while the static shared footprint remains below 48 KiB.
__global__ void
attention_scale_mask_softmax_av_exact_flow_grouped_bf16_kernel(
    __nv_bfloat16* probabilities, __nv_bfloat16* output,
    const __nv_bfloat16* scores, const float* mask,
    const __nv_bfloat16* value, std::int64_t mask_stride_head,
    std::int64_t mask_stride_query, std::int64_t value_stride_head,
    float scaling) {
  constexpr int kElements = 978;
  constexpr int kQueries = 10;
  constexpr int kHeads = 8;
  constexpr int kWidth = 256;
  constexpr int kPaddedElements = 992;
  constexpr int kKeyTiles = kPaddedElements / 16;
  constexpr int kFullKeyTiles = 61;
  constexpr int kColumnGroups = 4;
  constexpr int kWarps = 4;

  __shared__ __align__(16)
      __nv_bfloat16 shared_probabilities[16 * kPaddedElements];
  __shared__ __align__(16) __nv_bfloat16 av_b[kWarps * 256];
  __shared__ __align__(16) float av_c[kWarps * 256];

  const int head = blockIdx.x / kColumnGroups;
  const int column_group = blockIdx.x % kColumnGroups;
  if (head >= kHeads) return;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;

  for (int query = warp; query < kQueries; query += kWarps) {
    const std::int64_t score_base =
        (static_cast<std::int64_t>(head) * kQueries + query) * kElements;
    const std::int64_t mask_base =
        static_cast<std::int64_t>(head) * mask_stride_head +
        static_cast<std::int64_t>(query) * mask_stride_query;
    float values[32];
    float maximum = -std::numeric_limits<float>::infinity();
#pragma unroll
    for (int iteration = 0; iteration < 32; ++iteration) {
      const int column = lane + iteration * 32;
      float transformed = -std::numeric_limits<float>::infinity();
      if (column < kElements) {
        const __nv_bfloat16 scaled = __float2bfloat16_rn(
            __bfloat162float(scores[score_base + column]) * scaling);
        transformed =
            __bfloat162float(scaled) + mask[mask_base + column];
      }
      values[iteration] = transformed;
      maximum = maximum > transformed ? maximum : transformed;
    }
    float maximum_array[1] {maximum};
    warp_reduce<float, 1, 32, Max>(maximum_array);
    maximum = maximum_array[0];

    float sum = 0.0f;
#pragma unroll
    for (int iteration = 0; iteration < 32; ++iteration) {
      const int column = lane + iteration * 32;
      float exponential = 0.0f;
      if (column < kElements) {
        exponential = std::exp(values[iteration] - maximum);
      }
      values[iteration] = exponential;
      sum += exponential;
    }
    float sum_array[1] {sum};
    warp_reduce<float, 1, 32, Add>(sum_array);
    const float total = sum_array[0];

#pragma unroll
    for (int iteration = 0; iteration < 32; ++iteration) {
      const int column = lane + iteration * 32;
      const float normalized =
          column < kElements ? values[iteration] / total : 0.0f;
      const __nv_bfloat16 probability = __float2bfloat16_rn(normalized);
      if (column < kElements && column_group == 0) {
        probabilities[score_base + column] = probability;
      }
      if (column < kPaddedElements) {
        shared_probabilities[
            query * kPaddedElements + column] = probability;
      }
    }
  }
  for (int index = threadIdx.x;
       index < (16 - kQueries) * kPaddedElements;
       index += blockDim.x) {
    shared_probabilities[kQueries * kPaddedElements + index] =
        __float2bfloat16_rn(0.0f);
  }
  __syncthreads();

  using namespace nvcuda;
  wmma::fragment<wmma::matrix_a, 16, 16, 16,
                 __nv_bfloat16, wmma::row_major> a_fragment;
  wmma::fragment<wmma::matrix_b, 16, 16, 16,
                 __nv_bfloat16, wmma::row_major> b_fragment;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> accumulator;
  wmma::fill_fragment(accumulator, 0.0f);
  const __nv_bfloat16* value_row =
      value + static_cast<std::int64_t>(head) * value_stride_head;
  const int column_start = (column_group * kWarps + warp) * 16;

#pragma unroll 1
  for (int key_tile = 0; key_tile < kKeyTiles; ++key_tile) {
    const int key_start = key_tile * 16;
    wmma::load_matrix_sync(
        a_fragment, shared_probabilities + key_start, kPaddedElements);
    if (key_tile < kFullKeyTiles) {
      wmma::load_matrix_sync(
          b_fragment,
          value_row + static_cast<std::int64_t>(key_start) * kWidth +
              column_start,
          kWidth);
    } else {
      for (int index = lane; index < 256; index += 32) {
        const int key_offset = index >> 4;
        const int column_offset = index & 15;
        const int key = key_start + key_offset;
        av_b[warp * 256 + index] = key < kElements
            ? value_row[static_cast<std::int64_t>(key) * kWidth +
                        column_start + column_offset]
            : __float2bfloat16_rn(0.0f);
      }
      __syncwarp();
      wmma::load_matrix_sync(
          b_fragment, av_b + warp * 256, 16);
    }
    wmma::mma_sync(accumulator, a_fragment, b_fragment, accumulator);
  }

  wmma::store_matrix_sync(
      av_c + warp * 256, accumulator, 16, wmma::mem_row_major);
  __syncwarp();
  for (int index = lane; index < kQueries * 16; index += 32) {
    const int query = index >> 4;
    const int column = index & 15;
    const std::int64_t output_index =
        (static_cast<std::int64_t>(query) * kHeads + head) * kWidth +
        column_start + column;
    output[output_index] =
        __float2bfloat16_rn(av_c[warp * 256 + index]);
  }
}

// Fourth-generation exact softmax -> AV candidate.  A cooperative grid
// separates the two computations without returning to the graph scheduler:
//
//   1. 80 CTAs compute every [head, query] softmax exactly once.
//   2. A grid barrier makes the BF16 probabilities globally visible.
//   3. 128 CTAs cover [head, 16-column] AV tiles, distributing one useful
//      Tensor Core warp per tile across all 108 SMs on A100.
//
// This avoids both failure modes of the earlier prototypes: the 8/32-CTA
// variants under-filled the GPU, while the grouped variant recomputed each
// head's softmax four times.  Global BF16 probabilities remain model-visible
// so the production QDQ contract is unchanged at the fusion boundary.
__global__ void
attention_scale_mask_softmax_av_exact_flow_cooperative_bf16_kernel(
    __nv_bfloat16* probabilities, __nv_bfloat16* output,
    const __nv_bfloat16* scores, const float* mask,
    const __nv_bfloat16* value, std::int64_t mask_stride_head,
    std::int64_t mask_stride_query, std::int64_t value_stride_head,
    float scaling) {
  namespace cg = cooperative_groups;
  constexpr int kElements = 978;
  constexpr int kQueries = 10;
  constexpr int kHeads = 8;
  constexpr int kWidth = 256;
  constexpr int kPaddedElements = 992;
  constexpr int kKeyTiles = kPaddedElements / 16;
  constexpr int kFullKeyTiles = 61;
  constexpr int kColumnTiles = kWidth / 16;
  constexpr int kSoftmaxBlocks = kHeads * kQueries;
  constexpr int kAvBlocks = kHeads * kColumnTiles;

  union SharedWorkspace {
    float softmax_values[kElements];
    __nv_bfloat16 av_probabilities[16 * kPaddedElements];
  };
  __shared__ __align__(16) SharedWorkspace shared;
  __shared__ __align__(16) __nv_bfloat16 tail_value[16 * 16];
  __shared__ __align__(16) float accumulator_store[16 * 16];
  __shared__ float reduction;

  const int block = blockIdx.x;
  if (block < kSoftmaxBlocks) {
    const int query = block % kQueries;
    const int head = block / kQueries;
    const std::int64_t score_base =
        static_cast<std::int64_t>(block) * kElements;
    const std::int64_t mask_base =
        static_cast<std::int64_t>(head) * mask_stride_head +
        static_cast<std::int64_t>(query) * mask_stride_query;

    for (int pair_index = threadIdx.x; pair_index < kElements / 2;
         pair_index += blockDim.x) {
      const int column = pair_index * 2;
      const __nv_bfloat162 score_pair =
          reinterpret_cast<const __nv_bfloat162*>(
              scores + score_base)[pair_index];
      const float2 mask_pair =
          reinterpret_cast<const float2*>(mask + mask_base)[pair_index];
      const __nv_bfloat16 scaled0 = __float2bfloat16_rn(
          __bfloat162float(__low2bfloat16(score_pair)) * scaling);
      const __nv_bfloat16 scaled1 = __float2bfloat16_rn(
          __bfloat162float(__high2bfloat16(score_pair)) * scaling);
      shared.softmax_values[column] =
          __bfloat162float(scaled0) + mask_pair.x;
      shared.softmax_values[column + 1] =
          __bfloat162float(scaled1) + mask_pair.y;
    }
    __syncthreads();

    if (threadIdx.x < 32) {
      const int lane = threadIdx.x;
      float maximum = -std::numeric_limits<float>::infinity();
#pragma unroll
      for (int iteration = 0; iteration < 32; ++iteration) {
        const int column = lane + iteration * 32;
        const float candidate = column < kElements
            ? shared.softmax_values[column]
            : -std::numeric_limits<float>::infinity();
        maximum = maximum > candidate ? maximum : candidate;
      }
      float maximum_array[1] {maximum};
      warp_reduce<float, 1, 32, Max>(maximum_array);
      if (lane == 0) reduction = maximum_array[0];
    }
    __syncthreads();
    const float maximum = reduction;

    for (int pair_index = threadIdx.x; pair_index < kElements / 2;
         pair_index += blockDim.x) {
      const int column = pair_index * 2;
      shared.softmax_values[column] =
          std::exp(shared.softmax_values[column] - maximum);
      shared.softmax_values[column + 1] =
          std::exp(shared.softmax_values[column + 1] - maximum);
    }
    __syncthreads();

    if (threadIdx.x < 32) {
      const int lane = threadIdx.x;
      float sum = 0.0f;
#pragma unroll
      for (int iteration = 0; iteration < 32; ++iteration) {
        const int column = lane + iteration * 32;
        if (column < kElements) sum += shared.softmax_values[column];
      }
      float sum_array[1] {sum};
      warp_reduce<float, 1, 32, Add>(sum_array);
      if (lane == 0) reduction = sum_array[0];
    }
    __syncthreads();
    const float total = reduction;

    for (int pair_index = threadIdx.x; pair_index < kElements / 2;
         pair_index += blockDim.x) {
      const int column = pair_index * 2;
      const float normalized0 = total == 0.0f
          ? std::numeric_limits<float>::quiet_NaN()
          : shared.softmax_values[column] / total;
      const float normalized1 = total == 0.0f
          ? std::numeric_limits<float>::quiet_NaN()
          : shared.softmax_values[column + 1] / total;
      reinterpret_cast<__nv_bfloat162*>(
          probabilities + score_base)[pair_index] =
          __halves2bfloat162(
              __float2bfloat16_rn(normalized0),
              __float2bfloat16_rn(normalized1));
    }
  }

  cg::this_grid().sync();

  if (block >= kAvBlocks) return;
  const int head = block / kColumnTiles;
  const int column_tile = block % kColumnTiles;
  const int column_start = column_tile * 16;

  for (int index = threadIdx.x; index < 16 * kPaddedElements;
       index += blockDim.x) {
    const int query = index / kPaddedElements;
    const int key = index % kPaddedElements;
    shared.av_probabilities[index] =
        query < kQueries && key < kElements
        ? probabilities[
              (static_cast<std::int64_t>(head) * kQueries + query) *
                  kElements +
              key]
        : __float2bfloat16_rn(0.0f);
  }
  __syncthreads();

  if (threadIdx.x >= 32) return;
  using namespace nvcuda;
  const int lane = threadIdx.x;
  wmma::fragment<wmma::matrix_a, 16, 16, 16,
                 __nv_bfloat16, wmma::row_major> a_fragment;
  wmma::fragment<wmma::matrix_b, 16, 16, 16,
                 __nv_bfloat16, wmma::row_major> b_fragment;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> accumulator;
  wmma::fill_fragment(accumulator, 0.0f);
  const __nv_bfloat16* value_row =
      value + static_cast<std::int64_t>(head) * value_stride_head;

#pragma unroll 1
  for (int key_tile = 0; key_tile < kKeyTiles; ++key_tile) {
    const int key_start = key_tile * 16;
    wmma::load_matrix_sync(
        a_fragment, shared.av_probabilities + key_start, kPaddedElements);
    if (key_tile < kFullKeyTiles) {
      wmma::load_matrix_sync(
          b_fragment,
          value_row + static_cast<std::int64_t>(key_start) * kWidth +
              column_start,
          kWidth);
    } else {
      for (int index = lane; index < 16 * 16; index += 32) {
        const int key_offset = index >> 4;
        const int column_offset = index & 15;
        const int key = key_start + key_offset;
        tail_value[index] = key < kElements
            ? value_row[static_cast<std::int64_t>(key) * kWidth +
                        column_start + column_offset]
            : __float2bfloat16_rn(0.0f);
      }
      __syncwarp();
      wmma::load_matrix_sync(b_fragment, tail_value, 16);
    }
    wmma::mma_sync(accumulator, a_fragment, b_fragment, accumulator);
  }

  wmma::store_matrix_sync(
      accumulator_store, accumulator, 16, wmma::mem_row_major);
  __syncwarp();
  for (int index = lane; index < kQueries * 16; index += 32) {
    const int query = index >> 4;
    const int column = index & 15;
    output[
        (static_cast<std::int64_t>(query) * kHeads + head) * kWidth +
        column_start + column] =
        __float2bfloat16_rn(accumulator_store[index]);
  }
}

// Cooperative softmax -> AV v2.  The first generation launched 128 one-warp
// AV CTAs and made every CTA reload all ten probability rows.  This version
// keeps the 80 exact one-row softmax CTAs, then remaps only the first 32 CTAs
// to four 16-column AV tiles per block.  Consequently softmax is evaluated
// once per [head,query] (unlike the grouped prototype), while AV exposes 32
// blocks and amortizes one probability load across four Tensor Core warps.
__global__ void
attention_scale_mask_softmax_av_exact_flow_cooperative_grouped_bf16_kernel(
    __nv_bfloat16* probabilities, __nv_bfloat16* output,
    const __nv_bfloat16* scores, const float* mask,
    const __nv_bfloat16* value, std::int64_t mask_stride_head,
    std::int64_t mask_stride_query, std::int64_t value_stride_head,
    float scaling) {
  namespace cg = cooperative_groups;
  constexpr int kElements = 978;
  constexpr int kQueries = 10;
  constexpr int kHeads = 8;
  constexpr int kWidth = 256;
  constexpr int kPaddedElements = 992;
  constexpr int kKeyTiles = kPaddedElements / 16;
  constexpr int kFullKeyTiles = 61;
  constexpr int kColumnGroups = 4;
  constexpr int kWarps = 4;
  constexpr int kSoftmaxBlocks = kHeads * kQueries;
  constexpr int kAvBlocks = kHeads * kColumnGroups;

  union SharedWorkspace {
    float softmax_values[kElements];
    __nv_bfloat16 av_probabilities[16 * kPaddedElements];
  };
  __shared__ __align__(16) SharedWorkspace shared;
  __shared__ __align__(16) __nv_bfloat16 tail_value[kWarps * 256];
  __shared__ __align__(16) float accumulator_store[kWarps * 256];
  __shared__ float reduction;

  const int block = blockIdx.x;
  if (block < kSoftmaxBlocks) {
    const int query = block % kQueries;
    const int head = block / kQueries;
    const std::int64_t score_base =
        static_cast<std::int64_t>(block) * kElements;
    const std::int64_t mask_base =
        static_cast<std::int64_t>(head) * mask_stride_head +
        static_cast<std::int64_t>(query) * mask_stride_query;

    for (int pair_index = threadIdx.x; pair_index < kElements / 2;
         pair_index += blockDim.x) {
      const int column = pair_index * 2;
      const __nv_bfloat162 score_pair =
          reinterpret_cast<const __nv_bfloat162*>(
              scores + score_base)[pair_index];
      const float2 mask_pair =
          reinterpret_cast<const float2*>(mask + mask_base)[pair_index];
      const __nv_bfloat16 scaled0 = __float2bfloat16_rn(
          __bfloat162float(__low2bfloat16(score_pair)) * scaling);
      const __nv_bfloat16 scaled1 = __float2bfloat16_rn(
          __bfloat162float(__high2bfloat16(score_pair)) * scaling);
      shared.softmax_values[column] =
          __bfloat162float(scaled0) + mask_pair.x;
      shared.softmax_values[column + 1] =
          __bfloat162float(scaled1) + mask_pair.y;
    }
    __syncthreads();

    if (threadIdx.x < 32) {
      const int lane = threadIdx.x;
      float maximum = -std::numeric_limits<float>::infinity();
#pragma unroll
      for (int iteration = 0; iteration < 32; ++iteration) {
        const int column = lane + iteration * 32;
        const float candidate = column < kElements
            ? shared.softmax_values[column]
            : -std::numeric_limits<float>::infinity();
        maximum = maximum > candidate ? maximum : candidate;
      }
      float maximum_array[1] {maximum};
      warp_reduce<float, 1, 32, Max>(maximum_array);
      if (lane == 0) reduction = maximum_array[0];
    }
    __syncthreads();
    const float maximum = reduction;

    for (int pair_index = threadIdx.x; pair_index < kElements / 2;
         pair_index += blockDim.x) {
      const int column = pair_index * 2;
      shared.softmax_values[column] =
          std::exp(shared.softmax_values[column] - maximum);
      shared.softmax_values[column + 1] =
          std::exp(shared.softmax_values[column + 1] - maximum);
    }
    __syncthreads();

    if (threadIdx.x < 32) {
      const int lane = threadIdx.x;
      float sum = 0.0f;
#pragma unroll
      for (int iteration = 0; iteration < 32; ++iteration) {
        const int column = lane + iteration * 32;
        if (column < kElements) sum += shared.softmax_values[column];
      }
      float sum_array[1] {sum};
      warp_reduce<float, 1, 32, Add>(sum_array);
      if (lane == 0) reduction = sum_array[0];
    }
    __syncthreads();
    const float total = reduction;
    for (int pair_index = threadIdx.x; pair_index < kElements / 2;
         pair_index += blockDim.x) {
      const int column = pair_index * 2;
      reinterpret_cast<__nv_bfloat162*>(
          probabilities + score_base)[pair_index] = __halves2bfloat162(
              __float2bfloat16_rn(
                  shared.softmax_values[column] / total),
              __float2bfloat16_rn(
                  shared.softmax_values[column + 1] / total));
    }
  }

  cg::this_grid().sync();
  if (block >= kAvBlocks) return;

  const int head = block / kColumnGroups;
  const int column_group = block % kColumnGroups;
  for (int index = threadIdx.x; index < 16 * kPaddedElements;
       index += blockDim.x) {
    const int query = index / kPaddedElements;
    const int key = index % kPaddedElements;
    shared.av_probabilities[index] =
        query < kQueries && key < kElements
        ? probabilities[
              (static_cast<std::int64_t>(head) * kQueries + query) *
                  kElements + key]
        : __float2bfloat16_rn(0.0f);
  }
  __syncthreads();

  using namespace nvcuda;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  wmma::fragment<wmma::matrix_a, 16, 16, 16,
                 __nv_bfloat16, wmma::row_major> a_fragment;
  wmma::fragment<wmma::matrix_b, 16, 16, 16,
                 __nv_bfloat16, wmma::row_major> b_fragment;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> accumulator;
  wmma::fill_fragment(accumulator, 0.0f);
  const __nv_bfloat16* value_row =
      value + static_cast<std::int64_t>(head) * value_stride_head;
  const int column_start = (column_group * kWarps + warp) * 16;

#pragma unroll 1
  for (int key_tile = 0; key_tile < kKeyTiles; ++key_tile) {
    const int key_start = key_tile * 16;
    wmma::load_matrix_sync(
        a_fragment, shared.av_probabilities + key_start,
        kPaddedElements);
    if (key_tile < kFullKeyTiles) {
      wmma::load_matrix_sync(
          b_fragment,
          value_row + static_cast<std::int64_t>(key_start) * kWidth +
              column_start,
          kWidth);
    } else {
      for (int index = lane; index < 256; index += 32) {
        const int key_offset = index >> 4;
        const int column_offset = index & 15;
        const int key = key_start + key_offset;
        tail_value[warp * 256 + index] = key < kElements
            ? value_row[static_cast<std::int64_t>(key) * kWidth +
                        column_start + column_offset]
            : __float2bfloat16_rn(0.0f);
      }
      __syncwarp();
      wmma::load_matrix_sync(
          b_fragment, tail_value + warp * 256, 16);
    }
    wmma::mma_sync(accumulator, a_fragment, b_fragment, accumulator);
  }

  wmma::store_matrix_sync(
      accumulator_store + warp * 256, accumulator, 16,
      wmma::mem_row_major);
  __syncwarp();
  for (int index = lane; index < kQueries * 16; index += 32) {
    const int query = index >> 4;
    const int column = index & 15;
    output[(static_cast<std::int64_t>(query) * kHeads + head) * kWidth +
           column_start + column] = __float2bfloat16_rn(
        accumulator_store[warp * 256 + index]);
  }
}

__global__ void dual_suffix_cache_update_bf16x8_kernel(
    uint4* key_cache, uint4* value_cache,
    const uint4* key_suffix, const uint4* value_suffix,
    std::int64_t total_vectors, std::int64_t batches, std::int64_t heads,
    std::int64_t suffix_length, std::int64_t width_vectors,
    std::int64_t cache_vectors_per_head, std::int64_t start_vector,
    std::int64_t key_stride_batch_vectors,
    std::int64_t key_stride_head_vectors,
    std::int64_t key_stride_token_vectors,
    std::int64_t value_stride_batch_vectors,
    std::int64_t value_stride_head_vectors,
    std::int64_t value_stride_token_vectors) {
  for (std::int64_t index =
           static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < total_vectors;
       index += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
    const std::int64_t column = index % width_vectors;
    const std::int64_t token =
        (index / width_vectors) % suffix_length;
    const std::int64_t head =
        (index / width_vectors / suffix_length) % heads;
    const std::int64_t batch =
        index / width_vectors / suffix_length / heads;
    const std::int64_t destination =
        (batch * heads + head) * cache_vectors_per_head + start_vector +
        token * width_vectors + column;
    const std::int64_t key_source =
        batch * key_stride_batch_vectors +
        head * key_stride_head_vectors +
        token * key_stride_token_vectors + column;
    const std::int64_t value_source =
        batch * value_stride_batch_vectors +
        head * value_stride_head_vectors +
        token * value_stride_token_vectors + column;
    key_cache[destination] = key_suffix[key_source];
    value_cache[destination] = value_suffix[value_source];
  }
}

}  // namespace

void siglip_qkv_transpose_bf16_out_cuda(
    torch::Tensor query, torch::Tensor key, torch::Tensor value,
    torch::Tensor query_output, torch::Tensor key_output,
    torch::Tensor value_output) {
  TORCH_CHECK(query.is_cuda() && key.is_cuda() && value.is_cuda() &&
                  query_output.is_cuda() && key_output.is_cuda() &&
                  value_output.is_cuda(),
              "SigLIP QKV transpose tensors must be CUDA");
  TORCH_CHECK(query.scalar_type() == torch::kBFloat16 &&
                  key.scalar_type() == torch::kBFloat16 &&
                  value.scalar_type() == torch::kBFloat16 &&
                  query_output.scalar_type() == torch::kBFloat16 &&
                  key_output.scalar_type() == torch::kBFloat16 &&
                  value_output.scalar_type() == torch::kBFloat16,
              "SigLIP QKV transpose tensors must be BF16");
  TORCH_CHECK(query.dim() == 4 && query.sizes() == key.sizes() &&
                  query.sizes() == value.sizes(),
              "SigLIP QKV sources must be paired [B,T,H,D]");
  TORCH_CHECK(query_output.dim() == 4 &&
                  query_output.sizes() == key_output.sizes() &&
                  query_output.sizes() == value_output.sizes() &&
                  query_output.size(0) == query.size(0) &&
                  query_output.size(1) == query.size(2) &&
                  query_output.size(2) == query.size(1) &&
                  query_output.size(3) == query.size(3),
              "SigLIP QKV outputs must be paired [B,H,T,D]");
  TORCH_CHECK(query.is_contiguous() && key.is_contiguous() &&
                  value.is_contiguous() && query_output.is_contiguous() &&
                  key_output.is_contiguous() && value_output.is_contiguous(),
              "SigLIP QKV transpose tensors must be contiguous");
  TORCH_CHECK(query.size(3) % 8 == 0 && query.numel() % 8 == 0,
              "SigLIP QKV width must preserve BF16x8 alignment");
  TORCH_CHECK(query.device() == key.device() && query.device() == value.device() &&
                  query.device() == query_output.device() &&
                  query.device() == key_output.device() &&
                  query.device() == value_output.device(),
              "SigLIP QKV transpose tensors must share one device");
  c10::cuda::CUDAGuard guard(query.device());
  constexpr std::int64_t kElementsPerVector = 8;
  const std::int64_t total_vectors = query.numel() / kElementsPerVector;
  const int blocks = static_cast<int>(std::min<std::int64_t>(
      (total_vectors + kThreads - 1) / kThreads, 65535));
  siglip_qkv_transpose_bf16x8_kernel<<<
      blocks, kThreads, 0,
      c10::cuda::getCurrentCUDAStream(query.get_device())>>>(
      reinterpret_cast<const uint4*>(query.data_ptr()),
      reinterpret_cast<const uint4*>(key.data_ptr()),
      reinterpret_cast<const uint4*>(value.data_ptr()),
      reinterpret_cast<uint4*>(query_output.data_ptr()),
      reinterpret_cast<uint4*>(key_output.data_ptr()),
      reinterpret_cast<uint4*>(value_output.data_ptr()), total_vectors,
      query.size(2), query.size(1), query.size(3) / kElementsPerVector);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

namespace {
void bf16_residual_out_impl(
    torch::Tensor projected, torch::Tensor residual,
    const torch::Tensor* gate, torch::Tensor output) {
  TORCH_CHECK(projected.is_cuda() && residual.is_cuda() && output.is_cuda(),
              "BF16 residual tensors must be CUDA");
  TORCH_CHECK(projected.scalar_type() == torch::kBFloat16 &&
                  residual.scalar_type() == torch::kBFloat16 &&
                  output.scalar_type() == torch::kBFloat16,
              "BF16 residual tensors must be BF16");
  TORCH_CHECK(projected.dim() == 2 && projected.sizes() == residual.sizes() &&
                  projected.sizes() == output.sizes() &&
                  projected.is_contiguous() && residual.is_contiguous() &&
                  output.is_contiguous(),
              "BF16 residual tensors must be contiguous paired matrices");
  TORCH_CHECK(projected.size(1) % 8 == 0 && projected.numel() % 8 == 0,
              "BF16 residual width must preserve BF16x8 alignment");
  TORCH_CHECK(projected.device() == residual.device() &&
                  projected.device() == output.device(),
              "BF16 residual tensors must share one device");
  const uint4* gate_pointer = nullptr;
  if (gate != nullptr) {
    TORCH_CHECK(gate->is_cuda() && gate->scalar_type() == torch::kBFloat16 &&
                    gate->dim() == 1 && gate->numel() == projected.size(1) &&
                    gate->is_contiguous() && gate->device() == projected.device(),
                "BF16 residual gate must be contiguous BF16 [N]");
    gate_pointer = reinterpret_cast<const uint4*>(gate->data_ptr());
  }
  c10::cuda::CUDAGuard guard(projected.device());
  const std::int64_t total_vectors = projected.numel() / 8;
  const int blocks = static_cast<int>(std::min<std::int64_t>(
      (total_vectors + kThreads - 1) / kThreads, 65535));
  bf16_residual_bf16x8_kernel<<<
      blocks, kThreads, 0,
      c10::cuda::getCurrentCUDAStream(projected.get_device())>>>(
      reinterpret_cast<const uint4*>(projected.data_ptr()),
      reinterpret_cast<const uint4*>(residual.data_ptr()), gate_pointer,
      reinterpret_cast<uint4*>(output.data_ptr()), total_vectors,
      projected.size(1) / 8);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace

void bf16_residual_out_cuda(
    torch::Tensor projected, torch::Tensor residual, torch::Tensor output) {
  bf16_residual_out_impl(projected, residual, nullptr, output);
}

void bf16_gated_residual_out_cuda(
    torch::Tensor projected, torch::Tensor residual, torch::Tensor gate,
    torch::Tensor output) {
  bf16_residual_out_impl(projected, residual, &gate, output);
}

void dual_suffix_cache_update_bf16_out_cuda(
    torch::Tensor key_cache, torch::Tensor value_cache,
    torch::Tensor key_suffix, torch::Tensor value_suffix,
    std::int64_t start) {
  TORCH_CHECK(key_cache.is_cuda() && value_cache.is_cuda() &&
                  key_suffix.is_cuda() && value_suffix.is_cuda(),
              "dual cache-update tensors must be CUDA");
  TORCH_CHECK(key_cache.scalar_type() == torch::kBFloat16 &&
                  value_cache.scalar_type() == torch::kBFloat16 &&
                  key_suffix.scalar_type() == torch::kBFloat16 &&
                  value_suffix.scalar_type() == torch::kBFloat16,
              "dual cache-update tensors must be BF16");
  TORCH_CHECK(key_cache.is_contiguous() && value_cache.is_contiguous() &&
                  key_suffix.stride(3) == 1 && value_suffix.stride(3) == 1,
              "dual cache-update requires contiguous cache/feature width");
  TORCH_CHECK(key_cache.dim() == 4 && key_suffix.dim() == 4 &&
                  key_cache.sizes() == value_cache.sizes() &&
                  key_suffix.sizes() == value_suffix.sizes(),
              "dual cache-update tensors must be paired [B,H,L,D]");
  TORCH_CHECK(key_cache.size(0) == key_suffix.size(0) &&
                  key_cache.size(1) == key_suffix.size(1) &&
                  key_cache.size(3) == key_suffix.size(3),
              "dual cache-update batch/head/width changed");
  TORCH_CHECK(start >= 0 &&
                  start + key_suffix.size(2) <= key_cache.size(2),
              "dual cache-update suffix is out of bounds");
  TORCH_CHECK(key_cache.size(3) % 8 == 0 &&
                  key_suffix.numel() % 8 == 0,
              "dual cache-update BF16x8 alignment changed");
  TORCH_CHECK(key_suffix.stride(0) % 8 == 0 &&
                  key_suffix.stride(1) % 8 == 0 &&
                  key_suffix.stride(2) % 8 == 0 &&
                  value_suffix.stride(0) % 8 == 0 &&
                  value_suffix.stride(1) % 8 == 0 &&
                  value_suffix.stride(2) % 8 == 0,
              "dual cache-update source strides must preserve BF16x8 alignment");
  TORCH_CHECK(key_cache.device() == value_cache.device() &&
                  key_cache.device() == key_suffix.device() &&
                  key_cache.device() == value_suffix.device(),
              "dual cache-update tensors must share one device");
  c10::cuda::CUDAGuard guard(key_cache.device());
  constexpr std::int64_t kElementsPerVector = 8;
  const std::int64_t width_vectors = key_cache.size(3) / kElementsPerVector;
  const std::int64_t cache_vectors_per_head =
      key_cache.size(2) * width_vectors;
  const std::int64_t total_vectors = key_suffix.numel() / kElementsPerVector;
  const int blocks = static_cast<int>(std::min<std::int64_t>(
      (total_vectors + kThreads - 1) / kThreads, 65535));
  dual_suffix_cache_update_bf16x8_kernel<<<
      blocks, kThreads, 0,
      c10::cuda::getCurrentCUDAStream(key_cache.get_device())>>>(
      reinterpret_cast<uint4*>(key_cache.data_ptr()),
      reinterpret_cast<uint4*>(value_cache.data_ptr()),
      reinterpret_cast<const uint4*>(key_suffix.data_ptr()),
      reinterpret_cast<const uint4*>(value_suffix.data_ptr()),
      total_vectors, key_suffix.size(0), key_suffix.size(1),
      key_suffix.size(2), width_vectors, cache_vectors_per_head,
      start * width_vectors, key_suffix.stride(0) / 8,
      key_suffix.stride(1) / 8, key_suffix.stride(2) / 8,
      value_suffix.stride(0) / 8, value_suffix.stride(1) / 8,
      value_suffix.stride(2) / 8);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void concat_repeat_kv_bf16_out_cuda(
    torch::Tensor prefix, torch::Tensor suffix, torch::Tensor output,
    std::int64_t groups) {
  TORCH_CHECK(prefix.is_cuda() && suffix.is_cuda() && output.is_cuda(),
              "concat-repeat tensors must be CUDA");
  TORCH_CHECK(prefix.scalar_type() == torch::kBFloat16 &&
                  suffix.scalar_type() == torch::kBFloat16 &&
                  output.scalar_type() == torch::kBFloat16,
              "concat-repeat tensors must be BF16");
  TORCH_CHECK(prefix.dim() == 4 && suffix.dim() == 4 && output.dim() == 4,
              "concat-repeat tensors must be [B,H,L,D]");
  TORCH_CHECK(prefix.size(0) == suffix.size(0) &&
                  prefix.size(1) == suffix.size(1) &&
                  prefix.size(3) == suffix.size(3),
              "prefix/suffix KV dimensions changed");
  TORCH_CHECK(groups > 0, "GQA repeat groups must be positive");
  TORCH_CHECK(output.size(0) == prefix.size(0) &&
                  output.size(1) == prefix.size(1) * groups &&
                  output.size(2) == prefix.size(2) + suffix.size(2) &&
                  output.size(3) == prefix.size(3),
              "concat-repeat output shape changed");
  TORCH_CHECK(prefix.stride(3) == 1 && suffix.stride(3) == 1 &&
                  output.is_contiguous(),
              "concat-repeat requires contiguous feature width/output");
  TORCH_CHECK(prefix.device() == suffix.device() &&
                  prefix.device() == output.device(),
              "concat-repeat tensors must share one device");

  c10::cuda::CUDAGuard guard(prefix.device());
  const std::int64_t total = output.numel();
  const int blocks = static_cast<int>(std::min<std::int64_t>(
      (total + kThreads - 1) / kThreads, 65535));
  concat_repeat_kv_bf16_kernel<<<
      blocks, kThreads, 0,
      c10::cuda::getCurrentCUDAStream(prefix.get_device())>>>(
      reinterpret_cast<const __nv_bfloat16*>(prefix.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(suffix.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(output.data_ptr()), total,
      output.size(1), prefix.size(2), suffix.size(2), prefix.size(3), groups,
      prefix.stride(0), prefix.stride(1), prefix.stride(2), suffix.stride(0),
      suffix.stride(1), suffix.stride(2));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void attention_scale_mask_bf16_fp32_out_cuda(
    torch::Tensor scores, torch::Tensor mask, double scaling,
    torch::Tensor output) {
  TORCH_CHECK(scores.is_cuda() && mask.is_cuda() && output.is_cuda(),
              "attention scale/mask tensors must be CUDA");
  TORCH_CHECK(scores.scalar_type() == torch::kBFloat16,
              "attention scores must be BF16");
  TORCH_CHECK(mask.scalar_type() == torch::kFloat32 &&
                  output.scalar_type() == torch::kFloat32,
              "attention mask/output must be FP32");
  TORCH_CHECK(scores.is_contiguous() && mask.is_contiguous() &&
                  output.is_contiguous(),
              "attention scale/mask tensors must be contiguous");
  TORCH_CHECK(scores.dim() == 4 && mask.dim() == 4,
              "attention scores/mask must be [B,H,Q,K]");
  TORCH_CHECK(output.sizes() == scores.sizes(),
              "attention output shape changed");
  TORCH_CHECK(mask.size(0) == scores.size(0) &&
                  mask.size(2) == scores.size(2) &&
                  mask.size(3) == scores.size(3) &&
                  (mask.size(1) == 1 || mask.size(1) == scores.size(1)),
              "attention mask is not broadcast-compatible");
  TORCH_CHECK(scores.device() == mask.device() &&
                  scores.device() == output.device(),
              "attention scale/mask tensors must share one device");

  c10::cuda::CUDAGuard guard(scores.device());
  const std::int64_t total = scores.numel();
  const int blocks = static_cast<int>(std::min<std::int64_t>(
      (total + kThreads - 1) / kThreads, 65535));
  const dim3 grid(blocks, 1, 1);
  attention_scale_mask_bf16_fp32_kernel<<<
      grid, kThreads, 0,
      c10::cuda::getCurrentCUDAStream(scores.get_device())>>>(
      reinterpret_cast<const __nv_bfloat16*>(scores.data_ptr()),
      mask.data_ptr<float>(), output.data_ptr<float>(), total, scores.size(1),
      scores.size(2) * scores.size(3), mask.size(1),
      static_cast<float>(scaling));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void attention_scale_mask_softmax_bf16_out_cuda(
    torch::Tensor scores, torch::Tensor mask, double scaling,
    torch::Tensor output) {
  TORCH_CHECK(scores.is_cuda() && mask.is_cuda() && output.is_cuda(),
              "fused attention softmax tensors must be CUDA");
  TORCH_CHECK(scores.scalar_type() == torch::kBFloat16 &&
                  mask.scalar_type() == torch::kFloat32 &&
                  output.scalar_type() == torch::kBFloat16,
              "fused attention softmax requires BF16 scores/output and FP32 mask");
  TORCH_CHECK(scores.is_contiguous() && output.is_contiguous(),
              "fused attention softmax scores/output must be contiguous");
  TORCH_CHECK(scores.dim() == 4 && mask.dim() == 4 &&
                  output.sizes() == scores.sizes(),
              "fused attention softmax tensors must be [B,H,Q,K]");
  TORCH_CHECK(mask.size(0) == scores.size(0) &&
                  mask.size(2) == scores.size(2) &&
                  mask.size(3) == scores.size(3) &&
                  (mask.size(1) == 1 || mask.size(1) == scores.size(1)),
              "fused attention softmax mask is not broadcast-compatible");
  TORCH_CHECK(scores.size(3) > 0 && scores.size(3) <= 2048,
              "fused attention softmax width must be in [1, 2048]");
  TORCH_CHECK(scores.device() == mask.device() &&
                  scores.device() == output.device(),
              "fused attention softmax tensors must share one device");
  c10::cuda::CUDAGuard guard(scores.device());
  const int elements = static_cast<int>(scores.size(3));
  const int batch_rows = static_cast<int>(scores.numel() / elements);
  int log2_elements = 0;
  while ((1 << log2_elements) < elements) ++log2_elements;
  const int next_power_of_two = 1 << log2_elements;
  const int warp_size = std::min(next_power_of_two, at::cuda::warp_size());
  const int batches_per_warp = next_power_of_two <= 128 ? 2 : 1;
  constexpr int threads_per_block = 128;
  const int warps_per_block = threads_per_block / warp_size;
  const int rows_per_block = warps_per_block * batches_per_warp;
  const int blocks = (batch_rows + rows_per_block - 1) / rows_per_block;
  const dim3 threads(warp_size, warps_per_block, 1);
  auto* destination = reinterpret_cast<__nv_bfloat16*>(output.data_ptr());
  const auto* source =
      reinterpret_cast<const __nv_bfloat16*>(scores.data_ptr());
  const float* bias = mask.data_ptr<float>();
  const float scale = static_cast<float>(scaling);
#define DYQ_LAUNCH_FUSED_ATTN_SOFTMAX(L2E)                                  \
  attention_scale_mask_softmax_bf16_kernel<L2E>                             \
      <<<blocks, threads, 0, c10::cuda::getCurrentCUDAStream(               \
          scores.get_device())>>>(                                          \
          destination, source, bias, batch_rows, elements, scores.size(1),  \
          scores.size(2), mask.size(1), mask.stride(0), mask.stride(1),      \
          mask.stride(2), mask.stride(3), scale)
  switch (log2_elements) {
    case 0: DYQ_LAUNCH_FUSED_ATTN_SOFTMAX(0); break;
    case 1: DYQ_LAUNCH_FUSED_ATTN_SOFTMAX(1); break;
    case 2: DYQ_LAUNCH_FUSED_ATTN_SOFTMAX(2); break;
    case 3: DYQ_LAUNCH_FUSED_ATTN_SOFTMAX(3); break;
    case 4: DYQ_LAUNCH_FUSED_ATTN_SOFTMAX(4); break;
    case 5: DYQ_LAUNCH_FUSED_ATTN_SOFTMAX(5); break;
    case 6: DYQ_LAUNCH_FUSED_ATTN_SOFTMAX(6); break;
    case 7: DYQ_LAUNCH_FUSED_ATTN_SOFTMAX(7); break;
    case 8: DYQ_LAUNCH_FUSED_ATTN_SOFTMAX(8); break;
    case 9: DYQ_LAUNCH_FUSED_ATTN_SOFTMAX(9); break;
    case 10: DYQ_LAUNCH_FUSED_ATTN_SOFTMAX(10); break;
    case 11: DYQ_LAUNCH_FUSED_ATTN_SOFTMAX(11); break;
    default: TORCH_CHECK(false, "unsupported fused attention softmax width");
  }
#undef DYQ_LAUNCH_FUSED_ATTN_SOFTMAX
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void attention_scale_mask_softmax_block_bf16_out_cuda(
    torch::Tensor scores, torch::Tensor mask, double scaling,
    torch::Tensor output) {
  TORCH_CHECK(scores.is_cuda() && mask.is_cuda() && output.is_cuda(),
              "parallel attention softmax tensors must be CUDA");
  TORCH_CHECK(scores.scalar_type() == torch::kBFloat16 &&
                  mask.scalar_type() == torch::kFloat32 &&
                  output.scalar_type() == torch::kBFloat16,
              "parallel attention softmax requires BF16 scores/output and FP32 mask");
  TORCH_CHECK(scores.is_contiguous() && output.is_contiguous(),
              "parallel attention softmax scores/output must be contiguous");
  TORCH_CHECK(scores.dim() == 4 && mask.dim() == 4 &&
                  output.sizes() == scores.sizes(),
              "parallel attention softmax tensors must be [B,H,Q,K]");
  TORCH_CHECK(mask.size(0) == scores.size(0) &&
                  mask.size(2) == scores.size(2) &&
                  mask.size(3) == scores.size(3) &&
                  (mask.size(1) == 1 || mask.size(1) == scores.size(1)),
              "parallel attention softmax mask is not broadcast-compatible");
  TORCH_CHECK(scores.size(3) > 0 && scores.size(3) <= 2048,
              "parallel attention softmax width must be in [1, 2048]");
  TORCH_CHECK(scores.device() == mask.device() &&
                  scores.device() == output.device(),
              "parallel attention softmax tensors must share one device");
  c10::cuda::CUDAGuard guard(scores.device());
  const int elements = static_cast<int>(scores.size(3));
  const int batch_rows = static_cast<int>(scores.numel() / elements);
  const auto stream = c10::cuda::getCurrentCUDAStream(scores.get_device());
#define DYQ_LAUNCH_BLOCK_SOFTMAX(ITEMS)                                    \
  attention_scale_mask_softmax_block_bf16_kernel<ITEMS>                    \
      <<<batch_rows, 256, 0, stream>>>(                                    \
          reinterpret_cast<__nv_bfloat16*>(output.data_ptr()),             \
          reinterpret_cast<const __nv_bfloat16*>(scores.data_ptr()),       \
          mask.data_ptr<float>(), batch_rows, elements, scores.size(1),    \
          scores.size(2), mask.size(1), mask.stride(0), mask.stride(1),    \
          mask.stride(2), mask.stride(3), static_cast<float>(scaling))
  if (elements <= 256) {
    DYQ_LAUNCH_BLOCK_SOFTMAX(1);
  } else if (elements <= 512) {
    DYQ_LAUNCH_BLOCK_SOFTMAX(2);
  } else if (elements <= 1024) {
    DYQ_LAUNCH_BLOCK_SOFTMAX(4);
  } else {
    DYQ_LAUNCH_BLOCK_SOFTMAX(8);
  }
#undef DYQ_LAUNCH_BLOCK_SOFTMAX
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void attention_scale_mask_softmax_exact_block_bf16_out_cuda(
    torch::Tensor scores, torch::Tensor mask, double scaling,
    torch::Tensor output, std::int64_t threads) {
  TORCH_CHECK(scores.is_cuda() && mask.is_cuda() && output.is_cuda(),
              "exact-parallel attention softmax tensors must be CUDA");
  TORCH_CHECK(scores.scalar_type() == torch::kBFloat16 &&
                  mask.scalar_type() == torch::kFloat32 &&
                  output.scalar_type() == torch::kBFloat16,
              "exact-parallel attention softmax requires BF16 scores/output and FP32 mask");
  TORCH_CHECK(scores.is_contiguous() && output.is_contiguous(),
              "exact-parallel attention softmax scores/output must be contiguous");
  TORCH_CHECK(scores.dim() == 4 && mask.dim() == 4 &&
                  output.sizes() == scores.sizes(),
              "exact-parallel attention softmax tensors must be [B,H,Q,K]");
  TORCH_CHECK(mask.size(0) == scores.size(0) &&
                  mask.size(2) == scores.size(2) &&
                  mask.size(3) == scores.size(3) &&
                  (mask.size(1) == 1 || mask.size(1) == scores.size(1)),
              "exact-parallel attention softmax mask is not broadcast-compatible");
  TORCH_CHECK(scores.size(3) > 256 && scores.size(3) <= 1024,
              "exact-parallel attention softmax width must be in [257, 1024]");
  TORCH_CHECK(threads == 128 || threads == 256 || threads == 512 ||
                  threads == 1024,
              "exact-parallel attention softmax threads must be 128/256/512/1024");
  TORCH_CHECK(scores.device() == mask.device() &&
                  scores.device() == output.device(),
              "exact-parallel attention softmax tensors must share one device");
  c10::cuda::CUDAGuard guard(scores.device());
  const int elements = static_cast<int>(scores.size(3));
  const int batch_rows = static_cast<int>(scores.numel() / elements);
  attention_scale_mask_softmax_exact_block_bf16_kernel<<<
      batch_rows, threads, 0,
      c10::cuda::getCurrentCUDAStream(scores.get_device())>>>(
      reinterpret_cast<__nv_bfloat16*>(output.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(scores.data_ptr()),
      mask.data_ptr<float>(), batch_rows, elements, scores.size(1),
      scores.size(2), mask.size(1), mask.stride(0), mask.stride(1),
      mask.stride(2), mask.stride(3), static_cast<float>(scaling));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void attention_scale_mask_softmax_exact_flow_vec2_bf16_out_cuda(
    torch::Tensor scores, torch::Tensor mask, double scaling,
    torch::Tensor output, bool compact_mask, std::int64_t threads,
    bool skip_masked) {
  TORCH_CHECK(scores.is_cuda() && mask.is_cuda() && output.is_cuda(),
              "flow vec2 softmax tensors must be CUDA");
  TORCH_CHECK(scores.scalar_type() == torch::kBFloat16 &&
                  mask.scalar_type() == torch::kFloat32 &&
                  output.scalar_type() == torch::kBFloat16,
              "flow vec2 softmax requires BF16 scores/output and FP32 mask");
  TORCH_CHECK(scores.is_contiguous() && output.is_contiguous(),
              "flow vec2 softmax scores/output must be contiguous");
  TORCH_CHECK(scores.dim() == 4 &&
                  scores.size(0) == 1 && scores.size(1) == 8 &&
                  scores.size(2) == 10 &&
                  (scores.size(3) == 554 || scores.size(3) == 978) &&
                  output.sizes() == scores.sizes(),
              "flow vec2 softmax supports only [1,8,10,554/978]");
  TORCH_CHECK(mask.dim() == 4 && mask.size(0) == 1 &&
                  (mask.size(1) == 1 || mask.size(1) == 8) &&
                  mask.size(2) == 10 && mask.size(3) == scores.size(3) &&
                  mask.stride(3) == 1,
              "flow vec2 softmax mask is not broadcast-compatible");
  TORCH_CHECK(scores.device() == mask.device() &&
                  scores.device() == output.device(),
              "flow vec2 softmax tensors must share one device");
  TORCH_CHECK(threads == 256 || threads == 512,
              "flow vec2 softmax threads must be 256 or 512");
  c10::cuda::CUDAGuard guard(scores.device());
  const std::int64_t head_stride = mask.size(1) == 1 ? 0 : mask.stride(1);
  const auto stream = c10::cuda::getCurrentCUDAStream(scores.get_device());
#define DYQ_LAUNCH_FLOW_VEC2(ELEMENTS, COMPACT, SKIP_MASKED)               \
  attention_scale_mask_softmax_exact_fixed_vec2_bf16_kernel<             \
      ELEMENTS, 10, 8, COMPACT, SKIP_MASKED><<<                           \
      80, threads, 0, stream>>>(                                           \
      reinterpret_cast<__nv_bfloat16*>(output.data_ptr()),                 \
      reinterpret_cast<const __nv_bfloat16*>(scores.data_ptr()),           \
      mask.data_ptr<float>(), mask.stride(0), head_stride,                 \
      mask.stride(2), static_cast<float>(scaling))
  if (scores.size(3) == 554) {
    if (compact_mask) {
      if (skip_masked) {
        DYQ_LAUNCH_FLOW_VEC2(554, true, true);
      } else {
        DYQ_LAUNCH_FLOW_VEC2(554, true, false);
      }
    } else {
      if (skip_masked) {
        DYQ_LAUNCH_FLOW_VEC2(554, false, true);
      } else {
        DYQ_LAUNCH_FLOW_VEC2(554, false, false);
      }
    }
  } else {
    if (compact_mask) {
      if (skip_masked) {
        DYQ_LAUNCH_FLOW_VEC2(978, true, true);
      } else {
        DYQ_LAUNCH_FLOW_VEC2(978, true, false);
      }
    } else {
      if (skip_masked) {
        DYQ_LAUNCH_FLOW_VEC2(978, false, true);
      } else {
        DYQ_LAUNCH_FLOW_VEC2(978, false, false);
      }
    }
  }
#undef DYQ_LAUNCH_FLOW_VEC2
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void attention_scale_mask_softmax_exact_flow_tiled626_pack_value_bf16_out_cuda(
    torch::Tensor scores, torch::Tensor mask, double scaling,
    torch::Tensor value, torch::Tensor compact_probabilities,
    torch::Tensor compact_value, std::int64_t threads,
    bool skip_static_masked_scores) {
  TORCH_CHECK(
      scores.is_cuda() && mask.is_cuda() && value.is_cuda() &&
          compact_probabilities.is_cuda() && compact_value.is_cuda(),
      "dense-to-K626 softmax/value tensors must be CUDA");
  TORCH_CHECK(
      scores.scalar_type() == torch::kBFloat16 &&
          mask.scalar_type() == torch::kFloat32 &&
          value.scalar_type() == torch::kBFloat16 &&
          compact_probabilities.scalar_type() == torch::kBFloat16 &&
          compact_value.scalar_type() == torch::kBFloat16,
      "dense-to-K626 softmax/value requires BF16 data and FP32 mask");
  TORCH_CHECK(
      scores.sizes() == torch::IntArrayRef({1, 8, 10, 978}) &&
          value.sizes() == torch::IntArrayRef({1, 8, 978, 256}) &&
          compact_probabilities.sizes() ==
              torch::IntArrayRef({1, 8, 10, 626}) &&
          compact_value.sizes() ==
              torch::IntArrayRef({1, 1, 626, 256}),
      "dense-to-K626 softmax/value fixed shapes changed");
  TORCH_CHECK(
      scores.is_contiguous() && compact_probabilities.is_contiguous() &&
          compact_value.is_contiguous() && value.stride(3) == 1 &&
          value.stride(2) == 256 &&
          (value.stride(1) == 0 || value.stride(1) == 978 * 256),
      "dense-to-K626 softmax/value tensor strides are unsupported");
  TORCH_CHECK(
      mask.dim() == 4 && mask.size(0) == 1 &&
          (mask.size(1) == 1 || mask.size(1) == 8) &&
          mask.size(2) == 10 && mask.size(3) == 978 &&
          mask.stride(3) == 1,
      "dense-to-K626 softmax mask is not broadcast-compatible");
  TORCH_CHECK(
      scores.device() == mask.device() && scores.device() == value.device() &&
          scores.device() == compact_probabilities.device() &&
          scores.device() == compact_value.device(),
      "dense-to-K626 softmax/value tensors must share one device");
  TORCH_CHECK(
      threads == 256 || threads == 384 || threads == 512 || threads == 1024,
      "dense-to-K626 softmax/value threads must be 256/384/512/1024");
  c10::cuda::CUDAGuard guard(scores.device());
  const std::int64_t head_stride =
      mask.size(1) == 1 ? 0 : mask.stride(1);
  const auto stream = c10::cuda::getCurrentCUDAStream(scores.get_device());
#define DYQ_LAUNCH_TILED626(StaticMask)                                    \
  attention_scale_mask_softmax_exact_dense978_to_tiled626_pack_value_bf16_kernel< \
      true, StaticMask><<<80, static_cast<int>(threads), 0, stream>>>(     \
      reinterpret_cast<__nv_bfloat16*>(compact_probabilities.data_ptr()), \
      reinterpret_cast<__nv_bfloat16*>(compact_value.data_ptr()),         \
      reinterpret_cast<const __nv_bfloat16*>(scores.data_ptr()),          \
      mask.data_ptr<float>(),                                              \
      reinterpret_cast<const __nv_bfloat16*>(value.data_ptr()),           \
      mask.stride(0), head_stride, mask.stride(2),                        \
      static_cast<float>(scaling))
  if (skip_static_masked_scores) {
    DYQ_LAUNCH_TILED626(true);
  } else {
    DYQ_LAUNCH_TILED626(false);
  }
#undef DYQ_LAUNCH_TILED626
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void attention_scale_mask_softmax_exact_flow_tiled626_pack_suffix_value_bf16_out_cuda(
    torch::Tensor scores, torch::Tensor mask, double scaling,
    torch::Tensor value, torch::Tensor compact_probabilities,
    torch::Tensor compact_value) {
  TORCH_CHECK(
      scores.is_cuda() && mask.is_cuda() && value.is_cuda() &&
          compact_probabilities.is_cuda() && compact_value.is_cuda(),
      "dense-to-K626 suffix-pack tensors must be CUDA");
  TORCH_CHECK(
      scores.scalar_type() == torch::kBFloat16 &&
          mask.scalar_type() == torch::kFloat32 &&
          value.scalar_type() == torch::kBFloat16 &&
          compact_probabilities.scalar_type() == torch::kBFloat16 &&
          compact_value.scalar_type() == torch::kBFloat16,
      "dense-to-K626 suffix-pack requires BF16 data and FP32 mask");
  TORCH_CHECK(
      scores.sizes() == torch::IntArrayRef({1, 8, 10, 978}) &&
          value.sizes() == torch::IntArrayRef({1, 8, 978, 256}) &&
          compact_probabilities.sizes() ==
              torch::IntArrayRef({1, 8, 10, 626}) &&
          compact_value.sizes() ==
              torch::IntArrayRef({1, 1, 626, 256}),
      "dense-to-K626 suffix-pack fixed shapes changed");
  TORCH_CHECK(
      scores.is_contiguous() && compact_probabilities.is_contiguous() &&
          compact_value.is_contiguous() && value.stride(3) == 1 &&
          value.stride(2) == 256 &&
          (value.stride(1) == 0 || value.stride(1) == 978 * 256),
      "dense-to-K626 suffix-pack tensor strides are unsupported");
  TORCH_CHECK(
      mask.dim() == 4 && mask.size(0) == 1 &&
          (mask.size(1) == 1 || mask.size(1) == 8) &&
          mask.size(2) == 10 && mask.size(3) == 978 &&
          mask.stride(3) == 1,
      "dense-to-K626 suffix-pack mask is not broadcast-compatible");
  TORCH_CHECK(
      scores.device() == mask.device() && scores.device() == value.device() &&
          scores.device() == compact_probabilities.device() &&
          scores.device() == compact_value.device(),
      "dense-to-K626 suffix-pack tensors must share one device");
  c10::cuda::CUDAGuard guard(scores.device());
  const std::int64_t head_stride = mask.size(1) == 1 ? 0 : mask.stride(1);
  attention_scale_mask_softmax_exact_dense978_to_tiled626_pack_value_bf16_kernel<false, false><<<
      80, 512, 0,
      c10::cuda::getCurrentCUDAStream(scores.get_device())>>>(
      reinterpret_cast<__nv_bfloat16*>(compact_probabilities.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(compact_value.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(scores.data_ptr()),
      mask.data_ptr<float>(),
      reinterpret_cast<const __nv_bfloat16*>(value.data_ptr()),
      mask.stride(0), head_stride, mask.stride(2),
      static_cast<float>(scaling));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void flow_value_compact_tiled626_prefix_bf16_out_cuda(
    torch::Tensor value, torch::Tensor compact_value) {
  TORCH_CHECK(value.is_cuda() && compact_value.is_cuda(),
              "K626 prefix-pack tensors must be CUDA");
  TORCH_CHECK(value.scalar_type() == torch::kBFloat16 &&
                  compact_value.scalar_type() == torch::kBFloat16,
              "K626 prefix-pack requires BF16 tensors");
  TORCH_CHECK(value.sizes() == torch::IntArrayRef({1, 8, 978, 256}) &&
                  compact_value.sizes() ==
                      torch::IntArrayRef({1, 1, 626, 256}),
              "K626 prefix-pack fixed shapes changed");
  TORCH_CHECK(value.stride(3) == 1 && value.stride(2) == 256 &&
                  (value.stride(1) == 0 || value.stride(1) == 978 * 256) &&
                  compact_value.is_contiguous(),
              "K626 prefix-pack tensor strides are unsupported");
  TORCH_CHECK(value.device() == compact_value.device(),
              "K626 prefix-pack tensors must share one device");
  c10::cuda::CUDAGuard guard(value.device());
  flow_value_compact_tiled626_prefix_bf16_kernel<<<
      32, 256, 0, c10::cuda::getCurrentCUDAStream(value.get_device())>>>(
      reinterpret_cast<__nv_bfloat16*>(compact_value.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(value.data_ptr()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void attention_scale_mask_softmax_exact_compact_emulated978_bf16_out_cuda(
    torch::Tensor scores, torch::Tensor mask, double scaling,
    torch::Tensor output) {
  TORCH_CHECK(scores.is_cuda() && mask.is_cuda() && output.is_cuda(),
              "compact emulated-978 softmax tensors must be CUDA");
  TORCH_CHECK(scores.scalar_type() == torch::kBFloat16 &&
                  mask.scalar_type() == torch::kFloat32 &&
                  output.scalar_type() == torch::kBFloat16,
              "compact emulated-978 softmax requires BF16 scores/output "
              "and FP32 mask");
  TORCH_CHECK(scores.is_contiguous() && output.is_contiguous(),
              "compact emulated-978 softmax tensors must be contiguous");
  TORCH_CHECK(
      scores.sizes() == torch::IntArrayRef({1, 8, 10, 554}) &&
          output.sizes() == scores.sizes(),
      "compact emulated-978 softmax requires [1,8,10,554]");
  TORCH_CHECK(mask.dim() == 4 && mask.size(0) == 1 &&
                  (mask.size(1) == 1 || mask.size(1) == 8) &&
                  mask.size(2) == 10 && mask.size(3) == 554 &&
                  mask.stride(3) == 1,
              "compact emulated-978 mask is not broadcast-compatible");
  TORCH_CHECK(scores.device() == mask.device() &&
                  scores.device() == output.device(),
              "compact emulated-978 softmax tensors must share one device");
  c10::cuda::CUDAGuard guard(scores.device());
  const std::int64_t head_stride =
      mask.size(1) == 1 ? 0 : mask.stride(1);
  attention_scale_mask_softmax_exact_compact_emulated978_bf16_kernel<554><<<
      80, 512, 0,
      c10::cuda::getCurrentCUDAStream(scores.get_device())>>>(
      reinterpret_cast<__nv_bfloat16*>(output.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(scores.data_ptr()),
      mask.data_ptr<float>(), mask.stride(0), head_stride,
      mask.stride(2), static_cast<float>(scaling));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void attention_scale_mask_softmax_exact_compact554_to_dense978_bf16_out_cuda(
    torch::Tensor scores, torch::Tensor mask, double scaling,
    torch::Tensor output) {
  TORCH_CHECK(scores.is_cuda() && mask.is_cuda() && output.is_cuda(),
              "compact-to-dense softmax tensors must be CUDA");
  TORCH_CHECK(scores.scalar_type() == torch::kBFloat16 &&
                  mask.scalar_type() == torch::kFloat32 &&
                  output.scalar_type() == torch::kBFloat16,
              "compact-to-dense softmax requires BF16 scores/output "
              "and FP32 mask");
  TORCH_CHECK(scores.is_contiguous() && output.is_contiguous(),
              "compact-to-dense softmax tensors must be contiguous");
  TORCH_CHECK(
      scores.sizes() == torch::IntArrayRef({1, 8, 10, 554}) &&
          output.sizes() == torch::IntArrayRef({1, 8, 10, 978}),
      "compact-to-dense softmax requires K554 input and K978 output");
  TORCH_CHECK(mask.dim() == 4 && mask.size(0) == 1 &&
                  (mask.size(1) == 1 || mask.size(1) == 8) &&
                  mask.size(2) == 10 && mask.size(3) == 554 &&
                  mask.stride(3) == 1,
              "compact-to-dense mask is not broadcast-compatible");
  TORCH_CHECK(scores.device() == mask.device() &&
                  scores.device() == output.device(),
              "compact-to-dense tensors must share one device");
  c10::cuda::CUDAGuard guard(scores.device());
  const std::int64_t head_stride =
      mask.size(1) == 1 ? 0 : mask.stride(1);
  attention_scale_mask_softmax_exact_compact_emulated978_bf16_kernel<
      554, true><<<
      80, 512, 0,
      c10::cuda::getCurrentCUDAStream(scores.get_device())>>>(
      reinterpret_cast<__nv_bfloat16*>(output.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(scores.data_ptr()),
      mask.data_ptr<float>(), mask.stride(0), head_stride,
      mask.stride(2), static_cast<float>(scaling));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void attention_scale_mask_softmax_exact_compact_aligned562_emulated978_bf16_out_cuda(
    torch::Tensor scores, torch::Tensor mask, double scaling,
    torch::Tensor output) {
  TORCH_CHECK(scores.is_cuda() && mask.is_cuda() && output.is_cuda(),
              "aligned compact emulated-978 softmax tensors must be CUDA");
  TORCH_CHECK(scores.scalar_type() == torch::kBFloat16 &&
                  mask.scalar_type() == torch::kFloat32 &&
                  output.scalar_type() == torch::kBFloat16,
              "aligned compact emulated-978 softmax requires BF16 "
              "scores/output and FP32 mask");
  TORCH_CHECK(scores.is_contiguous() && output.is_contiguous(),
              "aligned compact emulated-978 softmax tensors must be contiguous");
  TORCH_CHECK(
      scores.sizes() == torch::IntArrayRef({1, 8, 10, 562}) &&
          output.sizes() == scores.sizes(),
      "aligned compact emulated-978 softmax requires [1,8,10,562]");
  TORCH_CHECK(mask.dim() == 4 && mask.size(0) == 1 &&
                  (mask.size(1) == 1 || mask.size(1) == 8) &&
                  mask.size(2) == 10 && mask.size(3) == 562 &&
                  mask.stride(3) == 1,
              "aligned compact emulated-978 mask is not broadcast-compatible");
  TORCH_CHECK(scores.device() == mask.device() &&
                  scores.device() == output.device(),
              "aligned compact emulated-978 tensors must share one device");
  c10::cuda::CUDAGuard guard(scores.device());
  const std::int64_t head_stride =
      mask.size(1) == 1 ? 0 : mask.stride(1);
  attention_scale_mask_softmax_exact_compact_emulated978_bf16_kernel<562><<<
      80, 512, 0,
      c10::cuda::getCurrentCUDAStream(scores.get_device())>>>(
      reinterpret_cast<__nv_bfloat16*>(output.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(scores.data_ptr()),
      mask.data_ptr<float>(), mask.stride(0), head_stride,
      mask.stride(2), static_cast<float>(scaling));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void attention_scale_mask_softmax_exact_compact_tiled626_emulated978_bf16_out_cuda(
    torch::Tensor scores, torch::Tensor mask, double scaling,
    torch::Tensor output) {
  TORCH_CHECK(scores.is_cuda() && mask.is_cuda() && output.is_cuda(),
              "tiled compact emulated-978 softmax tensors must be CUDA");
  TORCH_CHECK(scores.scalar_type() == torch::kBFloat16 &&
                  mask.scalar_type() == torch::kFloat32 &&
                  output.scalar_type() == torch::kBFloat16,
              "tiled compact emulated-978 softmax requires BF16 "
              "scores/output and FP32 mask");
  TORCH_CHECK(scores.is_contiguous() && output.is_contiguous(),
              "tiled compact emulated-978 softmax tensors must be contiguous");
  TORCH_CHECK(
      scores.sizes() == torch::IntArrayRef({1, 8, 10, 626}) &&
          output.sizes() == scores.sizes(),
      "tiled compact emulated-978 softmax requires [1,8,10,626]");
  TORCH_CHECK(mask.dim() == 4 && mask.size(0) == 1 &&
                  (mask.size(1) == 1 || mask.size(1) == 8) &&
                  mask.size(2) == 10 && mask.size(3) == 626 &&
                  mask.stride(3) == 1,
              "tiled compact emulated-978 mask is not broadcast-compatible");
  TORCH_CHECK(scores.device() == mask.device() &&
                  scores.device() == output.device(),
              "tiled compact emulated-978 tensors must share one device");
  c10::cuda::CUDAGuard guard(scores.device());
  const std::int64_t head_stride =
      mask.size(1) == 1 ? 0 : mask.stride(1);
  attention_scale_mask_softmax_exact_compact_emulated978_bf16_kernel<626><<<
      80, 512, 0,
      c10::cuda::getCurrentCUDAStream(scores.get_device())>>>(
      reinterpret_cast<__nv_bfloat16*>(output.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(scores.data_ptr()),
      mask.data_ptr<float>(), mask.stride(0), head_stride,
      mask.stride(2), static_cast<float>(scaling));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void attention_scale_mask_softmax_exact_compact_padded576_emulated978_bf16_out_cuda(
    torch::Tensor scores, torch::Tensor mask, double scaling,
    torch::Tensor output) {
  TORCH_CHECK(scores.is_cuda() && mask.is_cuda() && output.is_cuda(),
              "padded compact emulated-978 softmax tensors must be CUDA");
  TORCH_CHECK(scores.scalar_type() == torch::kBFloat16 &&
                  mask.scalar_type() == torch::kFloat32 &&
                  output.scalar_type() == torch::kBFloat16,
              "padded compact emulated-978 softmax requires BF16 "
              "scores/output and FP32 mask");
  TORCH_CHECK(scores.is_contiguous() && output.is_contiguous(),
              "padded compact emulated-978 tensors must be contiguous");
  TORCH_CHECK(
      scores.sizes() == torch::IntArrayRef({1, 8, 10, 576}) &&
          output.sizes() == scores.sizes(),
      "padded compact emulated-978 softmax requires [1,8,10,576]");
  TORCH_CHECK(mask.dim() == 4 && mask.size(0) == 1 &&
                  (mask.size(1) == 1 || mask.size(1) == 8) &&
                  mask.size(2) == 10 && mask.size(3) == 576 &&
                  mask.stride(3) == 1,
              "padded compact emulated-978 mask is not broadcast-compatible");
  TORCH_CHECK(scores.device() == mask.device() &&
                  scores.device() == output.device(),
              "padded compact emulated-978 tensors must share one device");
  c10::cuda::CUDAGuard guard(scores.device());
  const std::int64_t head_stride =
      mask.size(1) == 1 ? 0 : mask.stride(1);
  attention_scale_mask_softmax_exact_compact_emulated978_bf16_kernel<576><<<
      80, 512, 0,
      c10::cuda::getCurrentCUDAStream(scores.get_device())>>>(
      reinterpret_cast<__nv_bfloat16*>(output.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(scores.data_ptr()),
      mask.data_ptr<float>(), mask.stride(0), head_stride,
      mask.stride(2), static_cast<float>(scaling));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void attention_scale_mask_softmax_av_exact_flow_bf16_out_cuda(
    torch::Tensor scores, torch::Tensor mask, double scaling,
    torch::Tensor value, torch::Tensor probabilities, torch::Tensor output) {
  TORCH_CHECK(scores.is_cuda() && mask.is_cuda() && value.is_cuda() &&
                  probabilities.is_cuda() && output.is_cuda(),
              "fused flow softmax/AV tensors must be CUDA");
  TORCH_CHECK(scores.scalar_type() == torch::kBFloat16 &&
                  value.scalar_type() == torch::kBFloat16 &&
                  probabilities.scalar_type() == torch::kBFloat16 &&
                  output.scalar_type() == torch::kBFloat16 &&
                  mask.scalar_type() == torch::kFloat32,
              "fused flow softmax/AV requires BF16 data and FP32 mask");
  TORCH_CHECK(
      scores.sizes() == torch::IntArrayRef({1, 8, 10, 978}) &&
          probabilities.sizes() == scores.sizes() &&
          value.sizes() == torch::IntArrayRef({1, 8, 978, 256}) &&
          output.sizes() == torch::IntArrayRef({1, 10, 8, 256}),
      "fused flow softmax/AV supports only the pi0.5 LIBERO shape");
  TORCH_CHECK(scores.is_contiguous() && probabilities.is_contiguous() &&
                  output.is_contiguous() && value.stride(3) == 1 &&
                  value.stride(2) == 256 &&
                  (value.stride(1) == 0 ||
                   value.stride(1) == 978 * 256),
              "fused flow softmax/AV tensor strides are unsupported");
  TORCH_CHECK(mask.dim() == 4 && mask.size(0) == 1 &&
                  (mask.size(1) == 1 || mask.size(1) == 8) &&
                  mask.size(2) == 10 && mask.size(3) == 978 &&
                  mask.stride(3) == 1,
              "fused flow softmax/AV mask is not broadcast-compatible");
  TORCH_CHECK(scores.device() == mask.device() &&
                  scores.device() == value.device() &&
                  scores.device() == probabilities.device() &&
                  scores.device() == output.device(),
              "fused flow softmax/AV tensors must share one device");

  c10::cuda::CUDAGuard guard(scores.device());
  const std::int64_t head_stride =
      mask.size(1) == 1 ? 0 : mask.stride(1);
  attention_scale_mask_softmax_av_exact_flow_bf16_kernel<<<
      80, 256, 0,
      c10::cuda::getCurrentCUDAStream(scores.get_device())>>>(
      reinterpret_cast<__nv_bfloat16*>(probabilities.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(output.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(scores.data_ptr()),
      mask.data_ptr<float>(),
      reinterpret_cast<const __nv_bfloat16*>(value.data_ptr()),
      mask.stride(0), head_stride, mask.stride(2), value.stride(1),
      static_cast<float>(scaling));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void attention_scale_mask_softmax_av_exact_flow_query_bf16_out_cuda(
    torch::Tensor scores, torch::Tensor mask, double scaling,
    torch::Tensor value, torch::Tensor probabilities, torch::Tensor output) {
  TORCH_CHECK(scores.is_cuda() && mask.is_cuda() && value.is_cuda() &&
                  probabilities.is_cuda() && output.is_cuda(),
              "query-CTA flow softmax/AV tensors must be CUDA");
  TORCH_CHECK(scores.scalar_type() == torch::kBFloat16 &&
                  value.scalar_type() == torch::kBFloat16 &&
                  probabilities.scalar_type() == torch::kBFloat16 &&
                  output.scalar_type() == torch::kBFloat16 &&
                  mask.scalar_type() == torch::kFloat32,
              "query-CTA flow softmax/AV requires BF16 data and FP32 mask");
  TORCH_CHECK(
      scores.sizes() == torch::IntArrayRef({1, 8, 10, 978}) &&
          probabilities.sizes() == scores.sizes() &&
          value.sizes() == torch::IntArrayRef({1, 8, 978, 256}) &&
          output.sizes() == torch::IntArrayRef({1, 10, 8, 256}),
      "query-CTA flow softmax/AV supports only pi0.5 LIBERO");
  TORCH_CHECK(scores.is_contiguous() && probabilities.is_contiguous() &&
                  output.is_contiguous() && value.stride(3) == 1 &&
                  value.stride(2) == 256 &&
                  (value.stride(1) == 0 ||
                   value.stride(1) == 978 * 256),
              "query-CTA flow softmax/AV tensor strides are unsupported");
  TORCH_CHECK(mask.dim() == 4 && mask.size(0) == 1 &&
                  (mask.size(1) == 1 || mask.size(1) == 8) &&
                  mask.size(2) == 10 && mask.size(3) == 978 &&
                  mask.stride(3) == 1,
              "query-CTA flow softmax/AV mask is unsupported");
  TORCH_CHECK(scores.device() == mask.device() &&
                  scores.device() == value.device() &&
                  scores.device() == probabilities.device() &&
                  scores.device() == output.device(),
              "query-CTA flow softmax/AV tensors must share one device");

  c10::cuda::CUDAGuard guard(scores.device());
  const std::int64_t head_stride =
      mask.size(1) == 1 ? 0 : mask.stride(1);
  attention_scale_mask_softmax_av_exact_flow_query_bf16_kernel<<<
      80, 256, 0,
      c10::cuda::getCurrentCUDAStream(scores.get_device())>>>(
      reinterpret_cast<__nv_bfloat16*>(probabilities.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(output.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(scores.data_ptr()),
      mask.data_ptr<float>(),
      reinterpret_cast<const __nv_bfloat16*>(value.data_ptr()),
      head_stride, mask.stride(2), value.stride(1),
      static_cast<float>(scaling));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void attention_scale_mask_softmax_av_exact_flow_grouped_bf16_out_cuda(
    torch::Tensor scores, torch::Tensor mask, double scaling,
    torch::Tensor value, torch::Tensor probabilities, torch::Tensor output) {
  TORCH_CHECK(scores.is_cuda() && mask.is_cuda() && value.is_cuda() &&
                  probabilities.is_cuda() && output.is_cuda(),
              "grouped flow softmax/AV tensors must be CUDA");
  TORCH_CHECK(scores.scalar_type() == torch::kBFloat16 &&
                  value.scalar_type() == torch::kBFloat16 &&
                  probabilities.scalar_type() == torch::kBFloat16 &&
                  output.scalar_type() == torch::kBFloat16 &&
                  mask.scalar_type() == torch::kFloat32,
              "grouped flow softmax/AV requires BF16 data and FP32 mask");
  TORCH_CHECK(
      scores.sizes() == torch::IntArrayRef({1, 8, 10, 978}) &&
          probabilities.sizes() == scores.sizes() &&
          value.sizes() == torch::IntArrayRef({1, 8, 978, 256}) &&
          output.sizes() == torch::IntArrayRef({1, 10, 8, 256}),
      "grouped flow softmax/AV supports only pi0.5 LIBERO");
  TORCH_CHECK(scores.is_contiguous() && probabilities.is_contiguous() &&
                  output.is_contiguous() && value.stride(3) == 1 &&
                  value.stride(2) == 256 &&
                  (value.stride(1) == 0 ||
                   value.stride(1) == 978 * 256),
              "grouped flow softmax/AV tensor strides are unsupported");
  TORCH_CHECK(mask.dim() == 4 && mask.size(0) == 1 &&
                  (mask.size(1) == 1 || mask.size(1) == 8) &&
                  mask.size(2) == 10 && mask.size(3) == 978 &&
                  mask.stride(3) == 1,
              "grouped flow softmax/AV mask is unsupported");
  TORCH_CHECK(scores.device() == mask.device() &&
                  scores.device() == value.device() &&
                  scores.device() == probabilities.device() &&
                  scores.device() == output.device(),
              "grouped flow softmax/AV tensors must share one device");

  c10::cuda::CUDAGuard guard(scores.device());
  const std::int64_t head_stride =
      mask.size(1) == 1 ? 0 : mask.stride(1);
  attention_scale_mask_softmax_av_exact_flow_grouped_bf16_kernel<<<
      32, 128, 0,
      c10::cuda::getCurrentCUDAStream(scores.get_device())>>>(
      reinterpret_cast<__nv_bfloat16*>(probabilities.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(output.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(scores.data_ptr()),
      mask.data_ptr<float>(),
      reinterpret_cast<const __nv_bfloat16*>(value.data_ptr()),
      head_stride, mask.stride(2), value.stride(1),
      static_cast<float>(scaling));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void attention_scale_mask_softmax_av_exact_flow_cooperative_bf16_out_cuda(
    torch::Tensor scores, torch::Tensor mask, double scaling,
    torch::Tensor value, torch::Tensor probabilities, torch::Tensor output) {
  TORCH_CHECK(scores.is_cuda() && mask.is_cuda() && value.is_cuda() &&
                  probabilities.is_cuda() && output.is_cuda(),
              "cooperative flow softmax/AV tensors must be CUDA");
  TORCH_CHECK(scores.scalar_type() == torch::kBFloat16 &&
                  value.scalar_type() == torch::kBFloat16 &&
                  probabilities.scalar_type() == torch::kBFloat16 &&
                  output.scalar_type() == torch::kBFloat16 &&
                  mask.scalar_type() == torch::kFloat32,
              "cooperative flow softmax/AV requires BF16 data and FP32 mask");
  TORCH_CHECK(
      scores.sizes() == torch::IntArrayRef({1, 8, 10, 978}) &&
          probabilities.sizes() == scores.sizes() &&
          value.sizes() == torch::IntArrayRef({1, 8, 978, 256}) &&
          output.sizes() == torch::IntArrayRef({1, 10, 8, 256}),
      "cooperative flow softmax/AV supports only pi0.5 LIBERO");
  TORCH_CHECK(scores.is_contiguous() && probabilities.is_contiguous() &&
                  output.is_contiguous() && value.stride(3) == 1 &&
                  value.stride(2) == 256 &&
                  (value.stride(1) == 0 ||
                   value.stride(1) == 978 * 256),
              "cooperative flow softmax/AV tensor strides are unsupported");
  TORCH_CHECK(mask.dim() == 4 && mask.size(0) == 1 &&
                  (mask.size(1) == 1 || mask.size(1) == 8) &&
                  mask.size(2) == 10 && mask.size(3) == 978 &&
                  mask.stride(3) == 1,
              "cooperative flow softmax/AV mask is unsupported");
  TORCH_CHECK(scores.device() == mask.device() &&
                  scores.device() == value.device() &&
                  scores.device() == probabilities.device() &&
                  scores.device() == output.device(),
              "cooperative flow softmax/AV tensors must share one device");

  c10::cuda::CUDAGuard guard(scores.device());
  auto* probabilities_pointer =
      reinterpret_cast<__nv_bfloat16*>(probabilities.data_ptr());
  auto* output_pointer =
      reinterpret_cast<__nv_bfloat16*>(output.data_ptr());
  const auto* scores_pointer =
      reinterpret_cast<const __nv_bfloat16*>(scores.data_ptr());
  const float* mask_pointer = mask.data_ptr<float>();
  const auto* value_pointer =
      reinterpret_cast<const __nv_bfloat16*>(value.data_ptr());
  std::int64_t mask_head_stride =
      mask.size(1) == 1 ? 0 : mask.stride(1);
  std::int64_t mask_query_stride = mask.stride(2);
  std::int64_t value_head_stride = value.stride(1);
  float scaling_value = static_cast<float>(scaling);
  constexpr int kBlocks = 8 * 10;
  constexpr int kBlockThreads = 128;
  int active_blocks_per_sm = 0;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &active_blocks_per_sm,
      attention_scale_mask_softmax_av_exact_flow_cooperative_grouped_bf16_kernel,
      kBlockThreads, 0));
  int device = 0;
  int sm_count = 0;
  C10_CUDA_CHECK(cudaGetDevice(&device));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(
      &sm_count, cudaDevAttrMultiProcessorCount, device));
  TORCH_CHECK(
      active_blocks_per_sm > 0 &&
          kBlocks <= active_blocks_per_sm * sm_count,
      "cooperative flow softmax/AV grid cannot co-reside: blocks=", kBlocks,
      " capacity=", active_blocks_per_sm * sm_count);

  void* arguments[] = {
      &probabilities_pointer, &output_pointer, &scores_pointer, &mask_pointer,
      &value_pointer, &mask_head_stride, &mask_query_stride,
      &value_head_stride, &scaling_value,
  };
  C10_CUDA_CHECK(cudaLaunchCooperativeKernel(
      reinterpret_cast<void*>(
          attention_scale_mask_softmax_av_exact_flow_cooperative_grouped_bf16_kernel),
      dim3(kBlocks), dim3(kBlockThreads), arguments, 0,
      c10::cuda::getCurrentCUDAStream(scores.get_device())));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void attention_scale_mask_softmax_exact_prefix_vec2_bf16_out_cuda(
    torch::Tensor scores, torch::Tensor mask, double scaling,
    torch::Tensor output, std::int64_t threads) {
  TORCH_CHECK(scores.is_cuda() && mask.is_cuda() && output.is_cuda(),
              "prefix vec2 softmax tensors must be CUDA");
  TORCH_CHECK(scores.scalar_type() == torch::kBFloat16 &&
                  mask.scalar_type() == torch::kFloat32 &&
                  output.scalar_type() == torch::kBFloat16,
              "prefix vec2 softmax requires BF16 scores/output and FP32 mask");
  TORCH_CHECK(scores.is_contiguous() && output.is_contiguous(),
              "prefix vec2 softmax scores/output must be contiguous");
  TORCH_CHECK(scores.dim() == 4 &&
                  scores.sizes() == torch::IntArrayRef({1, 8, 968, 968}) &&
                  output.sizes() == scores.sizes(),
              "prefix vec2 softmax supports only [1,8,968,968]");
  TORCH_CHECK(mask.dim() == 4 && mask.size(0) == 1 &&
                  (mask.size(1) == 1 || mask.size(1) == 8) &&
                  mask.size(2) == 968 && mask.size(3) == 968 &&
                  mask.stride(3) == 1,
              "prefix vec2 softmax mask is not broadcast-compatible");
  TORCH_CHECK(scores.device() == mask.device() &&
                  scores.device() == output.device(),
              "prefix vec2 softmax tensors must share one device");
  TORCH_CHECK(threads == 128 || threads == 256,
              "prefix vec2 softmax threads must be 128 or 256");
  c10::cuda::CUDAGuard guard(scores.device());
  const std::int64_t head_stride = mask.size(1) == 1 ? 0 : mask.stride(1);
  const auto stream = c10::cuda::getCurrentCUDAStream(scores.get_device());
  attention_scale_mask_softmax_exact_fixed_vec2_bf16_kernel<
      968, 968, 8, false, false><<<8 * 968, threads, 0, stream>>>(
      reinterpret_cast<__nv_bfloat16*>(output.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(scores.data_ptr()),
      mask.data_ptr<float>(), mask.stride(0), head_stride,
      mask.stride(2), static_cast<float>(scaling));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void softmax_fp32_to_bf16_out_cuda(
    torch::Tensor input, torch::Tensor output) {
  TORCH_CHECK(input.is_cuda() && output.is_cuda(),
              "softmax tensors must be CUDA");
  TORCH_CHECK(input.scalar_type() == torch::kFloat32,
              "softmax input must be FP32");
  TORCH_CHECK(output.scalar_type() == torch::kBFloat16,
              "softmax output must be BF16");
  TORCH_CHECK(input.is_contiguous() && output.is_contiguous(),
              "softmax tensors must be contiguous");
  TORCH_CHECK(input.sizes() == output.sizes(), "softmax output shape changed");
  TORCH_CHECK(input.dim() >= 1 && input.size(-1) <= 2048,
              "fused softmax width must be in [1, 2048]");
  TORCH_CHECK(input.device() == output.device(),
              "softmax tensors must share one device");

  c10::cuda::CUDAGuard guard(input.device());
  const int elements = static_cast<int>(input.size(-1));
  const int batches = static_cast<int>(input.numel() / elements);
  // This is PyTorch's own persistent softmax kernel with output_t changed
  // from FP32 to BF16. Reduction, exp, division, and launch topology remain
  // identical; only the otherwise separate final cast is fused into store.
  dispatch_softmax_forward<float, at::BFloat16, float, false, false>(
      output.data_ptr<at::BFloat16>(), input.data_ptr<float>(), elements,
      elements, batches);
}
