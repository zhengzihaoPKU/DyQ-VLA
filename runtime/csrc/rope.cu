#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <cuda_bf16.h>

#include <cstdint>

namespace {

constexpr int kThreads = 256;

// Reproduce transformers' BF16 expression exactly:
//   (x * cos) + (rotate_half(x) * sin)
// Both multiplications are materialized as BF16 tensors before the BF16 add,
// so each arithmetic boundary is rounded explicitly rather than contracted
// into an FP32 FMA.
__global__ void rope_bf16_exact_kernel(
    const __nv_bfloat16* input, const __nv_bfloat16* cosine,
    const __nv_bfloat16* sine, __nv_bfloat16* output,
    std::int64_t heads, std::int64_t length, std::int64_t width,
    std::int64_t stride_batch, std::int64_t stride_head,
    std::int64_t stride_token) {
  const std::int64_t batch = blockIdx.y;
  const std::int64_t batch_stride = heads * length * width;
  for (std::int64_t local =
           static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       local < heads * length * width;
       local += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
    const std::int64_t column = local % width;
    const std::int64_t token = (local / width) % length;
    const std::int64_t head = (local / width / length) % heads;
    const std::int64_t partner =
        column < width / 2 ? column + width / 2 : column - width / 2;
    const std::int64_t input_base =
        batch * stride_batch + head * stride_head + token * stride_token;
    const std::int64_t output_base =
        batch * batch_stride + (head * length + token) * width;
    const std::int64_t trig_index =
        (batch * length + token) * width + column;

    const float value = __bfloat162float(input[input_base + column]);
    float rotated = __bfloat162float(input[input_base + partner]);
    if (column < width / 2) rotated = -rotated;
    const float cos_value = __bfloat162float(cosine[trig_index]);
    const float sin_value = __bfloat162float(sine[trig_index]);
    const __nv_bfloat16 first = __float2bfloat16_rn(value * cos_value);
    const __nv_bfloat16 second = __float2bfloat16_rn(rotated * sin_value);
    output[output_base + column] = __float2bfloat16_rn(
        __bfloat162float(first) + __bfloat162float(second));
  }
}

// Process Gemma's Q and K RoPE tensors in one launch.  Q and K may have
// different head counts (GQA), but share batch, token and head-width axes.
// The elementwise arithmetic is intentionally identical to the single-tensor
// kernel above; this fusion removes only one launch per attention layer.
__global__ void dual_rope_bf16_exact_kernel(
    const __nv_bfloat16* query, const __nv_bfloat16* key,
    const __nv_bfloat16* cosine, const __nv_bfloat16* sine,
    __nv_bfloat16* query_output, __nv_bfloat16* key_output,
    std::int64_t query_heads, std::int64_t key_heads,
    std::int64_t length, std::int64_t width,
    std::int64_t query_stride_batch, std::int64_t query_stride_head,
    std::int64_t query_stride_token, std::int64_t key_stride_batch,
    std::int64_t key_stride_head, std::int64_t key_stride_token) {
  const std::int64_t batch = blockIdx.y;
  const std::int64_t query_elements = query_heads * length * width;
  const std::int64_t key_elements = key_heads * length * width;
  const std::int64_t query_blocks =
      (query_elements + blockDim.x - 1) / blockDim.x;
  // Q and K occupy disjoint block ranges.  The branch is therefore uniform
  // for the entire CTA instead of being evaluated for every tensor element.
  const bool is_key = static_cast<std::int64_t>(blockIdx.x) >= query_blocks;
  const std::int64_t local_block = is_key
      ? static_cast<std::int64_t>(blockIdx.x) - query_blocks
      : static_cast<std::int64_t>(blockIdx.x);
  const std::int64_t local = local_block * blockDim.x + threadIdx.x;
  const std::int64_t elements = is_key ? key_elements : query_elements;
  if (local >= elements) return;

  const std::int64_t heads = is_key ? key_heads : query_heads;
  const std::int64_t column = local % width;
  const std::int64_t token = (local / width) % length;
  const std::int64_t head = (local / width / length) % heads;
  const std::int64_t partner =
      column < width / 2 ? column + width / 2 : column - width / 2;
  const __nv_bfloat16* input = is_key ? key : query;
  __nv_bfloat16* output = is_key ? key_output : query_output;
  const std::int64_t stride_batch =
      is_key ? key_stride_batch : query_stride_batch;
  const std::int64_t stride_head =
      is_key ? key_stride_head : query_stride_head;
  const std::int64_t stride_token =
      is_key ? key_stride_token : query_stride_token;
  const std::int64_t input_base =
      batch * stride_batch + head * stride_head + token * stride_token;
  const std::int64_t output_base =
      batch * heads * length * width + (head * length + token) * width;
  const std::int64_t trig_index =
      (batch * length + token) * width + column;

  const float value = __bfloat162float(input[input_base + column]);
  float rotated = __bfloat162float(input[input_base + partner]);
  if (column < width / 2) rotated = -rotated;
  const float cos_value = __bfloat162float(cosine[trig_index]);
  const float sin_value = __bfloat162float(sine[trig_index]);
  const __nv_bfloat16 first = __float2bfloat16_rn(value * cos_value);
  const __nv_bfloat16 second = __float2bfloat16_rn(rotated * sin_value);
  output[output_base + column] = __float2bfloat16_rn(
      __bfloat162float(first) + __bfloat162float(second));
}

// Flow-only chain fusion: rotate Q, rotate K directly into the suffix region
// of the static cache, and copy V into its paired cache in one launch.
__global__ void rope_static_cache_update_bf16_exact_kernel(
    const __nv_bfloat16* query, const __nv_bfloat16* key,
    const __nv_bfloat16* value, const __nv_bfloat16* cosine,
    const __nv_bfloat16* sine, __nv_bfloat16* query_output,
    __nv_bfloat16* key_cache, __nv_bfloat16* value_cache,
    std::int64_t query_heads, std::int64_t key_heads,
    std::int64_t length, std::int64_t width, std::int64_t cache_length,
    std::int64_t cache_start, std::int64_t query_stride_batch,
    std::int64_t query_stride_head, std::int64_t query_stride_token,
    std::int64_t key_stride_batch, std::int64_t key_stride_head,
    std::int64_t key_stride_token, std::int64_t value_stride_batch,
    std::int64_t value_stride_head, std::int64_t value_stride_token) {
  const std::int64_t batch = blockIdx.y;
  const std::int64_t query_elements = query_heads * length * width;
  const std::int64_t key_elements = key_heads * length * width;
  const std::int64_t query_blocks =
      (query_elements + blockDim.x - 1) / blockDim.x;
  const std::int64_t key_blocks =
      (key_elements + blockDim.x - 1) / blockDim.x;
  const std::int64_t block = blockIdx.x;
  const bool is_key = block >= query_blocks &&
      block < query_blocks + key_blocks;
  const bool is_value = block >= query_blocks + key_blocks;
  const std::int64_t local_block = is_value
      ? block - query_blocks - key_blocks
      : (is_key ? block - query_blocks : block);
  const std::int64_t local = local_block * blockDim.x + threadIdx.x;
  const std::int64_t elements = is_key || is_value
      ? key_elements : query_elements;
  if (local >= elements) return;

  const std::int64_t heads = is_key || is_value ? key_heads : query_heads;
  const std::int64_t column = local % width;
  const std::int64_t token = (local / width) % length;
  const std::int64_t head = (local / width / length) % heads;
  if (is_value) {
    const std::int64_t source =
        batch * value_stride_batch + head * value_stride_head +
        token * value_stride_token + column;
    const std::int64_t destination =
        ((batch * key_heads + head) * cache_length + cache_start + token) *
        width + column;
    value_cache[destination] = value[source];
    return;
  }

  const __nv_bfloat16* input = is_key ? key : query;
  const std::int64_t stride_batch =
      is_key ? key_stride_batch : query_stride_batch;
  const std::int64_t stride_head =
      is_key ? key_stride_head : query_stride_head;
  const std::int64_t stride_token =
      is_key ? key_stride_token : query_stride_token;
  const std::int64_t input_base =
      batch * stride_batch + head * stride_head + token * stride_token;
  const std::int64_t partner =
      column < width / 2 ? column + width / 2 : column - width / 2;
  const std::int64_t trig_index =
      (batch * length + token) * width + column;
  const float source = __bfloat162float(input[input_base + column]);
  float rotated = __bfloat162float(input[input_base + partner]);
  if (column < width / 2) rotated = -rotated;
  const __nv_bfloat16 first = __float2bfloat16_rn(
      source * __bfloat162float(cosine[trig_index]));
  const __nv_bfloat16 second = __float2bfloat16_rn(
      rotated * __bfloat162float(sine[trig_index]));
  const __nv_bfloat16 result = __float2bfloat16_rn(
      __bfloat162float(first) + __bfloat162float(second));
  if (is_key) {
    const std::int64_t destination =
        ((batch * key_heads + head) * cache_length + cache_start + token) *
        width + column;
    key_cache[destination] = result;
  } else {
    const std::int64_t destination =
        batch * query_heads * length * width +
        (head * length + token) * width + column;
    query_output[destination] = result;
  }
}

// Flow-only K/V half of rope_static_cache_update_bf16_exact_kernel.  This
// deliberately preserves the exact scalar BF16 rounding sequence above, but
// allows it to run on the existing fused-KV side stream while Q RoPE runs on
// the origin stream.  No model-visible tensor or reduction order changes.
__global__ void rope_static_cache_kv_update_bf16_exact_kernel(
    const __nv_bfloat16* key, const __nv_bfloat16* value,
    const __nv_bfloat16* cosine, const __nv_bfloat16* sine,
    __nv_bfloat16* key_cache, __nv_bfloat16* value_cache,
    std::int64_t key_heads, std::int64_t length, std::int64_t width,
    std::int64_t cache_length, std::int64_t cache_start,
    std::int64_t key_stride_batch, std::int64_t key_stride_head,
    std::int64_t key_stride_token, std::int64_t value_stride_batch,
    std::int64_t value_stride_head, std::int64_t value_stride_token) {
  const std::int64_t batch = blockIdx.y;
  const std::int64_t elements = key_heads * length * width;
  const std::int64_t blocks_per_tensor =
      (elements + blockDim.x - 1) / blockDim.x;
  const bool is_value = blockIdx.x >= blocks_per_tensor;
  const std::int64_t local_block = is_value
      ? blockIdx.x - blocks_per_tensor : blockIdx.x;
  const std::int64_t local = local_block * blockDim.x + threadIdx.x;
  if (local >= elements) return;

  const std::int64_t column = local % width;
  const std::int64_t token = (local / width) % length;
  const std::int64_t head = (local / width / length) % key_heads;
  const std::int64_t destination =
      ((batch * key_heads + head) * cache_length + cache_start + token) *
      width + column;
  if (is_value) {
    const std::int64_t source =
        batch * value_stride_batch + head * value_stride_head +
        token * value_stride_token + column;
    value_cache[destination] = value[source];
    return;
  }

  const std::int64_t input_base =
      batch * key_stride_batch + head * key_stride_head +
      token * key_stride_token;
  const std::int64_t partner =
      column < width / 2 ? column + width / 2 : column - width / 2;
  const std::int64_t trig_index =
      (batch * length + token) * width + column;
  const float source = __bfloat162float(key[input_base + column]);
  float rotated = __bfloat162float(key[input_base + partner]);
  if (column < width / 2) rotated = -rotated;
  const __nv_bfloat16 first = __float2bfloat16_rn(
      source * __bfloat162float(cosine[trig_index]));
  const __nv_bfloat16 second = __float2bfloat16_rn(
      rotated * __bfloat162float(sine[trig_index]));
  key_cache[destination] = __float2bfloat16_rn(
      __bfloat162float(first) + __bfloat162float(second));
}

void check_rope_tensor(const torch::Tensor& value, const char* name,
                       bool require_contiguous = true) {
  TORCH_CHECK(value.is_cuda(), name, " must be CUDA");
  TORCH_CHECK(value.scalar_type() == torch::kBFloat16,
              name, " must be BF16");
  TORCH_CHECK(!require_contiguous || value.is_contiguous(),
              name, " must be contiguous");
}

}  // namespace

void rope_bf16_exact_out_cuda(
    torch::Tensor input, torch::Tensor cosine, torch::Tensor sine,
    torch::Tensor output) {
  check_rope_tensor(input, "input", false);
  check_rope_tensor(cosine, "cosine");
  check_rope_tensor(sine, "sine");
  check_rope_tensor(output, "output");
  TORCH_CHECK(input.dim() == 4, "input must be [B,H,L,D]");
  TORCH_CHECK(cosine.dim() == 3 && sine.dim() == 3,
              "cosine/sine must be [B,L,D]");
  TORCH_CHECK(output.sizes() == input.sizes(), "output shape changed");
  TORCH_CHECK(cosine.sizes() == sine.sizes(), "cosine/sine shape changed");
  TORCH_CHECK(cosine.size(0) == input.size(0) &&
                  cosine.size(1) == input.size(2) &&
                  cosine.size(2) == input.size(3),
              "trigonometric tensor shape does not match input");
  TORCH_CHECK(input.size(3) % 2 == 0, "RoPE width must be even");
  TORCH_CHECK(input.stride(3) == 1,
              "RoPE input's final dimension must be contiguous");
  TORCH_CHECK(input.device() == cosine.device() &&
                  input.device() == sine.device() &&
                  input.device() == output.device(),
              "all RoPE tensors must share one device");

  c10::cuda::CUDAGuard guard(input.device());
  const std::int64_t per_batch = input.size(1) * input.size(2) * input.size(3);
  const int blocks = static_cast<int>((per_batch + kThreads - 1) / kThreads);
  const dim3 grid(blocks, static_cast<unsigned int>(input.size(0)), 1);
  rope_bf16_exact_kernel<<<grid, kThreads, 0,
      c10::cuda::getCurrentCUDAStream(input.get_device())>>>(
      reinterpret_cast<const __nv_bfloat16*>(input.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(cosine.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(sine.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(output.data_ptr()),
      input.size(1), input.size(2), input.size(3), input.stride(0),
      input.stride(1), input.stride(2));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void dual_rope_bf16_exact_out_cuda(
    torch::Tensor query, torch::Tensor key,
    torch::Tensor cosine, torch::Tensor sine,
    torch::Tensor query_output, torch::Tensor key_output) {
  check_rope_tensor(query, "query", false);
  check_rope_tensor(key, "key", false);
  check_rope_tensor(cosine, "cosine");
  check_rope_tensor(sine, "sine");
  check_rope_tensor(query_output, "query_output");
  check_rope_tensor(key_output, "key_output");
  TORCH_CHECK(query.dim() == 4 && key.dim() == 4,
              "query/key must be [B,H,L,D]");
  TORCH_CHECK(query.size(0) == key.size(0) &&
                  query.size(2) == key.size(2) &&
                  query.size(3) == key.size(3),
              "query/key batch, token and width dimensions changed");
  TORCH_CHECK(query_output.sizes() == query.sizes() &&
                  key_output.sizes() == key.sizes(),
              "dual RoPE output shapes changed");
  TORCH_CHECK(cosine.dim() == 3 && sine.dim() == 3 &&
                  cosine.sizes() == sine.sizes() &&
                  cosine.size(0) == query.size(0) &&
                  cosine.size(1) == query.size(2) &&
                  cosine.size(2) == query.size(3),
              "dual RoPE trigonometric shape mismatch");
  TORCH_CHECK(query.size(3) % 2 == 0 &&
                  query.stride(3) == 1 && key.stride(3) == 1,
              "dual RoPE requires even contiguous feature width");
  TORCH_CHECK(query.device() == key.device() &&
                  query.device() == cosine.device() &&
                  query.device() == sine.device() &&
                  query.device() == query_output.device() &&
                  query.device() == key_output.device(),
              "dual RoPE tensors must share one device");

  c10::cuda::CUDAGuard guard(query.device());
  const std::int64_t query_elements =
      query.size(1) * query.size(2) * query.size(3);
  const std::int64_t key_elements =
      key.size(1) * key.size(2) * key.size(3);
  const int blocks = static_cast<int>(
      (query_elements + kThreads - 1) / kThreads +
      (key_elements + kThreads - 1) / kThreads);
  const dim3 grid(blocks, static_cast<unsigned int>(query.size(0)), 1);
  dual_rope_bf16_exact_kernel<<<
      grid, kThreads, 0,
      c10::cuda::getCurrentCUDAStream(query.get_device())>>>(
      reinterpret_cast<const __nv_bfloat16*>(query.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(key.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(cosine.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(sine.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(query_output.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(key_output.data_ptr()),
      query.size(1), key.size(1), query.size(2), query.size(3),
      query.stride(0), query.stride(1), query.stride(2),
      key.stride(0), key.stride(1), key.stride(2));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void rope_static_cache_update_bf16_exact_out_cuda(
    torch::Tensor query, torch::Tensor key, torch::Tensor value,
    torch::Tensor cosine, torch::Tensor sine, torch::Tensor query_output,
    torch::Tensor key_cache, torch::Tensor value_cache, std::int64_t start) {
  check_rope_tensor(query, "query", false);
  check_rope_tensor(key, "key", false);
  check_rope_tensor(value, "value", false);
  check_rope_tensor(cosine, "cosine");
  check_rope_tensor(sine, "sine");
  check_rope_tensor(query_output, "query_output");
  check_rope_tensor(key_cache, "key_cache");
  check_rope_tensor(value_cache, "value_cache");
  TORCH_CHECK(query.dim() == 4 && key.dim() == 4 && value.dim() == 4 &&
                  key.sizes() == value.sizes(),
              "fused RoPE/cache inputs must be paired [B,H,L,D]");
  TORCH_CHECK(query.size(0) == key.size(0) &&
                  query.size(2) == key.size(2) &&
                  query.size(3) == key.size(3),
              "fused RoPE/cache Q/K dimensions changed");
  TORCH_CHECK(query_output.sizes() == query.sizes() &&
                  key_cache.dim() == 4 &&
                  key_cache.sizes() == value_cache.sizes() &&
                  key_cache.size(0) == key.size(0) &&
                  key_cache.size(1) == key.size(1) &&
                  key_cache.size(3) == key.size(3),
              "fused RoPE/cache output dimensions changed");
  TORCH_CHECK(start >= 0 && start + key.size(2) <= key_cache.size(2),
              "fused RoPE/cache suffix is out of bounds");
  TORCH_CHECK(cosine.dim() == 3 && sine.dim() == 3 &&
                  cosine.sizes() == sine.sizes() &&
                  cosine.size(0) == query.size(0) &&
                  cosine.size(1) == query.size(2) &&
                  cosine.size(2) == query.size(3),
              "fused RoPE/cache trigonometric dimensions changed");
  TORCH_CHECK(query.size(3) % 2 == 0 && query.stride(3) == 1 &&
                  key.stride(3) == 1 && value.stride(3) == 1,
              "fused RoPE/cache requires even contiguous feature width");
  TORCH_CHECK(query.device() == key.device() &&
                  query.device() == value.device() &&
                  query.device() == cosine.device() &&
                  query.device() == sine.device() &&
                  query.device() == query_output.device() &&
                  query.device() == key_cache.device() &&
                  query.device() == value_cache.device(),
              "fused RoPE/cache tensors must share one device");
  c10::cuda::CUDAGuard guard(query.device());
  const std::int64_t query_elements =
      query.size(1) * query.size(2) * query.size(3);
  const std::int64_t key_elements =
      key.size(1) * key.size(2) * key.size(3);
  const int blocks = static_cast<int>(
      (query_elements + kThreads - 1) / kThreads +
      2 * ((key_elements + kThreads - 1) / kThreads));
  const dim3 grid(blocks, static_cast<unsigned int>(query.size(0)), 1);
  rope_static_cache_update_bf16_exact_kernel<<<
      grid, kThreads, 0,
      c10::cuda::getCurrentCUDAStream(query.get_device())>>>(
      reinterpret_cast<const __nv_bfloat16*>(query.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(key.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(value.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(cosine.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(sine.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(query_output.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(key_cache.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(value_cache.data_ptr()),
      query.size(1), key.size(1), query.size(2), query.size(3),
      key_cache.size(2), start, query.stride(0), query.stride(1),
      query.stride(2), key.stride(0), key.stride(1), key.stride(2),
      value.stride(0), value.stride(1), value.stride(2));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void rope_static_cache_kv_update_bf16_exact_out_cuda(
    torch::Tensor key, torch::Tensor value, torch::Tensor cosine,
    torch::Tensor sine, torch::Tensor key_cache, torch::Tensor value_cache,
    std::int64_t start) {
  check_rope_tensor(key, "key", false);
  check_rope_tensor(value, "value", false);
  check_rope_tensor(cosine, "cosine");
  check_rope_tensor(sine, "sine");
  check_rope_tensor(key_cache, "key_cache");
  check_rope_tensor(value_cache, "value_cache");
  TORCH_CHECK(key.dim() == 4 && value.sizes() == key.sizes(),
              "parallel K/V cache inputs must be paired [B,H,L,D]");
  TORCH_CHECK(key_cache.dim() == 4 && key_cache.sizes() == value_cache.sizes() &&
                  key_cache.size(0) == key.size(0) &&
                  key_cache.size(1) == key.size(1) &&
                  key_cache.size(3) == key.size(3),
              "parallel K/V cache output dimensions changed");
  TORCH_CHECK(start >= 0 && start + key.size(2) <= key_cache.size(2),
              "parallel K/V cache suffix is out of bounds");
  TORCH_CHECK(cosine.dim() == 3 && sine.sizes() == cosine.sizes() &&
                  cosine.size(0) == key.size(0) &&
                  cosine.size(1) == key.size(2) &&
                  cosine.size(2) == key.size(3),
              "parallel K/V trigonometric dimensions changed");
  TORCH_CHECK(key.size(3) % 2 == 0 && key.stride(3) == 1 &&
                  value.stride(3) == 1,
              "parallel K/V cache requires even contiguous feature width");
  TORCH_CHECK(key.device() == value.device() &&
                  key.device() == cosine.device() &&
                  key.device() == sine.device() &&
                  key.device() == key_cache.device() &&
                  key.device() == value_cache.device(),
              "parallel K/V cache tensors must share one device");
  c10::cuda::CUDAGuard guard(key.device());
  const std::int64_t elements = key.size(1) * key.size(2) * key.size(3);
  const int blocks_per_tensor =
      static_cast<int>((elements + kThreads - 1) / kThreads);
  const dim3 grid(2 * blocks_per_tensor,
                  static_cast<unsigned int>(key.size(0)), 1);
  rope_static_cache_kv_update_bf16_exact_kernel<<<
      grid, kThreads, 0,
      c10::cuda::getCurrentCUDAStream(key.get_device())>>>(
      reinterpret_cast<const __nv_bfloat16*>(key.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(value.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(cosine.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(sine.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(key_cache.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(value_cache.data_ptr()),
      key.size(1), key.size(2), key.size(3), key_cache.size(2), start,
      key.stride(0), key.stride(1), key.stride(2), value.stride(0),
      value.stride(1), value.stride(2));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
