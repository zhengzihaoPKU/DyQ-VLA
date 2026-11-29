#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cooperative_groups.h>
#include <mma.h>
#include <torch/extension.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace {

namespace cg = cooperative_groups;
namespace wmma = nvcuda::wmma;

constexpr int kHeads = 8;
constexpr int kSplits = 8;
constexpr int kQueries = 10;
constexpr int kKeys = 978;
constexpr int kWidth = 256;
constexpr int kTile = 16;
constexpr int kKeyTiles = (kKeys + kTile - 1) / kTile;
constexpr int kTilesPerSplit = 8;
constexpr int kPaddedQueries = 16;
constexpr int kPaddedSplitKeys = kTilesPerSplit * kTile;
constexpr int kThreads = 320;

// One block is one [query-head, KV-split].  QK and AV use the same staged KV
// allocation at different grid-wide phases.  Keeping the complete QK score
// matrix in the caller-provided probability tensor lets the split-0 block
// reproduce the accepted lane-major softmax reduction exactly; no split-local
// online-softmax approximation is used.
struct __align__(16) SplitKvSharedStorage {
  __nv_bfloat16 query[kPaddedQueries * kWidth];
  __nv_bfloat16 kv[kPaddedSplitKeys * kWidth];
  float score_accumulator[kTilesPerSplit * kPaddedQueries * kTile];
  __nv_bfloat16 probabilities[kPaddedQueries * kPaddedSplitKeys];
};

__device__ __forceinline__ float warp_xor_max(float value) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const float other = __shfl_xor_sync(0xffffffffu, value, offset, 32);
    value = value > other ? value : other;
  }
  return value;
}

__device__ __forceinline__ float warp_xor_sum(float value) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    value += __shfl_xor_sync(0xffffffffu, value, offset, 32);
  }
  return value;
}

__global__ void flow_attention_splitkv_cooperative_kernel(
    const __nv_bfloat16* query,
    const __nv_bfloat16* key,
    const __nv_bfloat16* value,
    const float* mask,
    __nv_bfloat16* probabilities,
    float* partial_output,
    __nv_bfloat16* output,
    std::int64_t mask_stride_head,
    std::int64_t mask_stride_query,
    float scaling) {
  extern __shared__ __align__(16) unsigned char shared_bytes[];
  auto& shared =
      *reinterpret_cast<SplitKvSharedStorage*>(shared_bytes);
  const int head = static_cast<int>(blockIdx.x) / kSplits;
  const int split = static_cast<int>(blockIdx.x) % kSplits;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int first_tile = split * kTilesPerSplit;
  const int valid_tiles = max(0, min(kTilesPerSplit, kKeyTiles - first_tile));
  const int first_key = first_tile * kTile;

  // Stage a padded 16x256 Q tile.  The six inactive rows are required by
  // m16n16k16 but never become model-visible.
  for (int index = threadIdx.x;
       index < kPaddedQueries * kWidth;
       index += blockDim.x) {
    const int row = index / kWidth;
    const int column = index % kWidth;
    shared.query[index] = row < kQueries
        ? query[(head * kQueries + row) * kWidth + column]
        : __float2bfloat16_rn(0.0f);
  }

  // Stage exactly one disjoint KV slice per block.  Across the eight splits
  // every physical key is loaded once per query head; the final padded keys
  // are explicitly zero.
  for (int index = threadIdx.x;
       index < kPaddedSplitKeys * kWidth;
       index += blockDim.x) {
    const int local_key = index / kWidth;
    const int column = index % kWidth;
    const int global_key = first_key + local_key;
    shared.kv[index] = global_key < kKeys
        ? key[static_cast<std::int64_t>(global_key) * kWidth + column]
        : __float2bfloat16_rn(0.0f);
  }
  __syncthreads();

  // QK: one warp owns one 16-key tile.  No output-column split repeats QK.
  if (warp < valid_tiles) {
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16,
                   wmma::row_major> q_fragment;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16,
                   wmma::col_major> k_fragment;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float>
        accumulator;
    wmma::fill_fragment(accumulator, 0.0f);
#pragma unroll
    for (int column = 0; column < kWidth; column += kTile) {
      wmma::load_matrix_sync(
          q_fragment, shared.query + column, kWidth);
      wmma::load_matrix_sync(
          k_fragment,
          shared.kv + warp * kTile * kWidth + column,
          kWidth);
      wmma::mma_sync(
          accumulator, q_fragment, k_fragment, accumulator);
    }
    wmma::store_matrix_sync(
        shared.score_accumulator + warp * kPaddedQueries * kTile,
        accumulator, kTile, wmma::mem_row_major);
  }
  __syncthreads();

  // Materialize the accepted QK BF16 epilogue before scaling.  This temporary
  // raw-score use of the probability buffer is overwritten by exact softmax
  // after the first grid barrier.
  const int valid_keys = min(kPaddedSplitKeys, kKeys - first_key);
  for (int index = threadIdx.x;
       index < kQueries * valid_keys;
       index += blockDim.x) {
    const int row = index / valid_keys;
    const int local_key = index % valid_keys;
    const int tile = local_key / kTile;
    const int within = local_key % kTile;
    const float score = shared.score_accumulator[
        (tile * kPaddedQueries + row) * kTile + within];
    probabilities[
        (static_cast<std::int64_t>(head) * kQueries + row) * kKeys +
        first_key + local_key] = __float2bfloat16_rn(score);
  }

  cg::this_grid().sync();

  // One CTA per head performs all ten independent softmax rows.  A warp owns
  // one row, and lane l visits l, l+32, ... exactly like the accepted
  // fixed-vec2 kernel.  XOR reduction and BF16 scale rounding are preserved.
  if (split == 0 && warp < kQueries) {
    float* softmax_values = reinterpret_cast<float*>(shared.kv);
    const int row = warp;
    float maximum = -std::numeric_limits<float>::infinity();
    for (int column = lane; column < kKeys; column += 32) {
      const auto raw = probabilities[
          (static_cast<std::int64_t>(head) * kQueries + row) * kKeys +
          column];
      const __nv_bfloat16 scaled = __float2bfloat16_rn(
          __bfloat162float(raw) * scaling);
      const float transformed = __bfloat162float(scaled) + mask[
          static_cast<std::int64_t>(head) * mask_stride_head +
          static_cast<std::int64_t>(row) * mask_stride_query + column];
      softmax_values[row * kKeys + column] = transformed;
      maximum = maximum > transformed ? maximum : transformed;
    }
    maximum = warp_xor_max(maximum);
    float sum = 0.0f;
    for (int column = lane; column < kKeys; column += 32) {
      const float exponential = expf(
          softmax_values[row * kKeys + column] - maximum);
      softmax_values[row * kKeys + column] = exponential;
      sum += exponential;
    }
    sum = warp_xor_sum(sum);
    for (int column = lane; column < kKeys; column += 32) {
      const float normalized = sum == 0.0f
          ? std::numeric_limits<float>::quiet_NaN()
          : softmax_values[row * kKeys + column] / sum;
      probabilities[
          (static_cast<std::int64_t>(head) * kQueries + row) * kKeys +
          column] = __float2bfloat16_rn(normalized);
    }
  }

  cg::this_grid().sync();

  // Reuse the KV staging allocation for V and stage the now-global exact
  // probabilities into a regular 16x128 tile.
  for (int index = threadIdx.x;
       index < kPaddedSplitKeys * kWidth;
       index += blockDim.x) {
    const int local_key = index / kWidth;
    const int column = index % kWidth;
    const int global_key = first_key + local_key;
    shared.kv[index] = global_key < kKeys
        ? value[static_cast<std::int64_t>(global_key) * kWidth + column]
        : __float2bfloat16_rn(0.0f);
  }
  for (int index = threadIdx.x;
       index < kPaddedQueries * kPaddedSplitKeys;
       index += blockDim.x) {
    const int row = index / kPaddedSplitKeys;
    const int local_key = index % kPaddedSplitKeys;
    const int global_key = first_key + local_key;
    shared.probabilities[index] = row < kQueries && global_key < kKeys
        ? probabilities[
              (static_cast<std::int64_t>(head) * kQueries + row) * kKeys +
              global_key]
        : __float2bfloat16_rn(0.0f);
  }
  __syncthreads();

  // All eight warps each own two 16-column output tiles.  K is traversed in
  // physical ascending order inside the split; the final grid phase combines
  // split FP32 accumulators in the same ascending order.
  if (warp < 8) {
#pragma unroll
    for (int group = 0; group < 2; ++group) {
      const int first_column = (warp + group * 8) * kTile;
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16,
                     wmma::row_major> p_fragment;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16,
                     wmma::row_major> v_fragment;
      wmma::fragment<wmma::accumulator, 16, 16, 16, float>
          accumulator;
      wmma::fill_fragment(accumulator, 0.0f);
#pragma unroll
      for (int tile = 0; tile < kTilesPerSplit; ++tile) {
        wmma::load_matrix_sync(
            p_fragment,
            shared.probabilities + tile * kTile,
            kPaddedSplitKeys);
        wmma::load_matrix_sync(
            v_fragment,
            shared.kv + tile * kTile * kWidth + first_column,
            kWidth);
        wmma::mma_sync(
            accumulator, p_fragment, v_fragment, accumulator);
      }
      float* destination = partial_output +
          ((static_cast<std::int64_t>(head) * kSplits + split) *
               kPaddedQueries * kWidth +
           first_column);
      wmma::store_matrix_sync(
          destination, accumulator, kWidth, wmma::mem_row_major);
    }
  }

  cg::this_grid().sync();

  if (split == 0) {
    for (int index = threadIdx.x;
         index < kQueries * kWidth;
         index += blockDim.x) {
      const int row = index / kWidth;
      const int column = index % kWidth;
      float total = 0.0f;
#pragma unroll
      for (int source_split = 0; source_split < kSplits; ++source_split) {
        total += partial_output[
            ((static_cast<std::int64_t>(head) * kSplits + source_split) *
                 kPaddedQueries +
             row) * kWidth + column];
      }
      output[
          (static_cast<std::int64_t>(row) * kHeads + head) * kWidth +
          column] = __float2bfloat16_rn(total);
    }
  }
}

}  // namespace

void flow_attention_splitkv_cooperative_bf16_out_cuda(
    torch::Tensor query,
    torch::Tensor key,
    torch::Tensor value,
    torch::Tensor mask,
    double scaling,
    torch::Tensor probabilities,
    torch::Tensor partial_output,
    torch::Tensor output) {
  TORCH_CHECK(
      query.is_cuda() && key.is_cuda() && value.is_cuda() && mask.is_cuda() &&
          probabilities.is_cuda() && partial_output.is_cuda() &&
          output.is_cuda(),
      "split-KV attention tensors must be CUDA");
  TORCH_CHECK(
      query.scalar_type() == torch::kBFloat16 &&
          key.scalar_type() == torch::kBFloat16 &&
          value.scalar_type() == torch::kBFloat16 &&
          mask.scalar_type() == torch::kFloat32 &&
          probabilities.scalar_type() == torch::kBFloat16 &&
          partial_output.scalar_type() == torch::kFloat32 &&
          output.scalar_type() == torch::kBFloat16,
      "split-KV attention dtype mismatch");
  TORCH_CHECK(
      query.sizes() == torch::IntArrayRef({1, kHeads, kQueries, kWidth}) &&
          key.sizes() == torch::IntArrayRef({1, kHeads, kKeys, kWidth}) &&
          value.sizes() == key.sizes() &&
          probabilities.sizes() ==
              torch::IntArrayRef({1, kHeads, kQueries, kKeys}) &&
          partial_output.sizes() == torch::IntArrayRef(
              {kHeads, kSplits, kPaddedQueries, kWidth}) &&
          output.sizes() ==
              torch::IntArrayRef({1, kQueries, kHeads, kWidth}),
      "split-KV attention supports only pi0.5 Flow Q10/K978/H8/D256");
  TORCH_CHECK(
      query.is_contiguous() && probabilities.is_contiguous() &&
          partial_output.is_contiguous() && output.is_contiguous() &&
          key.stride(3) == 1 && key.stride(2) == kWidth &&
          key.stride(1) == 0 && value.stride(3) == 1 &&
          value.stride(2) == kWidth && value.stride(1) == 0,
      "split-KV attention requires contiguous Q/output and broadcast KV heads");
  TORCH_CHECK(
      mask.dim() == 4 && mask.size(0) == 1 &&
          (mask.size(1) == 1 || mask.size(1) == kHeads) &&
          mask.size(2) == kQueries && mask.size(3) == kKeys &&
          mask.stride(3) == 1,
      "split-KV attention mask shape/stride mismatch");
  TORCH_CHECK(
      query.device() == key.device() && query.device() == value.device() &&
          query.device() == mask.device() &&
          query.device() == probabilities.device() &&
          query.device() == partial_output.device() &&
          query.device() == output.device(),
      "split-KV attention tensors must share one device");

  c10::cuda::CUDAGuard guard(query.device());
  const auto stream = c10::cuda::getCurrentCUDAStream(query.get_device());
  auto kernel = flow_attention_splitkv_cooperative_kernel;
  constexpr int shared_bytes = sizeof(SplitKvSharedStorage);
  cudaError_t status = cudaFuncSetAttribute(
      kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes);
  TORCH_CHECK(
      status == cudaSuccess,
      "split-KV attention shared-memory attribute failed: ",
      cudaGetErrorString(status));
  int active_blocks_per_sm = 0;
  status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &active_blocks_per_sm, kernel, kThreads, shared_bytes);
  TORCH_CHECK(
      status == cudaSuccess,
      "split-KV attention occupancy query failed: ",
      cudaGetErrorString(status));
  cudaDeviceProp properties{};
  status = cudaGetDeviceProperties(&properties, query.get_device());
  TORCH_CHECK(
      status == cudaSuccess,
      "split-KV attention device query failed: ",
      cudaGetErrorString(status));
  TORCH_CHECK(
      active_blocks_per_sm * properties.multiProcessorCount >=
          kHeads * kSplits,
      "split-KV cooperative grid cannot be resident: capacity=",
      active_blocks_per_sm * properties.multiProcessorCount,
      ", required=", kHeads * kSplits);

  const auto* query_pointer =
      reinterpret_cast<const __nv_bfloat16*>(query.data_ptr());
  const auto* key_pointer =
      reinterpret_cast<const __nv_bfloat16*>(key.data_ptr());
  const auto* value_pointer =
      reinterpret_cast<const __nv_bfloat16*>(value.data_ptr());
  const auto* mask_pointer = mask.data_ptr<float>();
  auto* probability_pointer =
      reinterpret_cast<__nv_bfloat16*>(probabilities.data_ptr());
  auto* partial_pointer = partial_output.data_ptr<float>();
  auto* output_pointer =
      reinterpret_cast<__nv_bfloat16*>(output.data_ptr());
  const std::int64_t mask_stride_head =
      mask.size(1) == 1 ? 0 : mask.stride(1);
  const std::int64_t mask_stride_query = mask.stride(2);
  const float scale = static_cast<float>(scaling);
  void* arguments[] = {
      &query_pointer, &key_pointer, &value_pointer, &mask_pointer,
      &probability_pointer, &partial_pointer, &output_pointer,
      const_cast<std::int64_t*>(&mask_stride_head),
      const_cast<std::int64_t*>(&mask_stride_query),
      const_cast<float*>(&scale)};
  status = cudaLaunchCooperativeKernel(
      reinterpret_cast<const void*>(kernel),
      dim3(kHeads * kSplits), dim3(kThreads), arguments,
      shared_bytes, stream);
  TORCH_CHECK(
      status == cudaSuccess,
      "split-KV attention launch failed: ", cudaGetErrorString(status));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
