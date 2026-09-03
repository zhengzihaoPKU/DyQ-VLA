#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <cuda_bf16.h>

#include <cstdint>

namespace {

// SigLIP SO400M uses H=1152. PyTorch 2.7.1 dispatches this aligned BF16
// LayerNorm to vectorized_layer_norm_kernel with dim3(32, 4). Keep the same
// vector width, thread mapping, online Welford order, and inter-warp merge
// topology. The only change is that the BF16 residual sum is produced in
// registers instead of being written and then read by a second kernel.
constexpr int kColumns = 1152;
constexpr int kVectorWidth = 4;
constexpr int kVectors = kColumns / kVectorWidth;
constexpr int kWarpSize = 32;
constexpr int kWarps = 4;
constexpr int kThreads = kWarpSize * kWarps;
constexpr int kVectorsPerThread = 3;

template <typename T, int Width>
struct alignas(sizeof(T) * Width) AlignedVector {
  T values[Width];
};

struct WelfordData {
  float mean;
  float sigma2;
  float count;

  __device__ WelfordData() : mean(0.0f), sigma2(0.0f), count(0.0f) {}
  __device__ WelfordData(float mean_value, float sigma2_value,
                         float count_value)
      : mean(mean_value), sigma2(sigma2_value), count(count_value) {}
};

__device__ __forceinline__ WelfordData welford_online(
    float value, const WelfordData& current) {
  const float delta = value - current.mean;
  const float new_count = current.count + 1.0f;
  const float new_mean = current.mean + delta * (1.0f / new_count);
  return WelfordData(
      new_mean,
      current.sigma2 + delta * (value - new_mean),
      new_count);
}

__device__ __forceinline__ WelfordData welford_combine(
    const WelfordData data_b, const WelfordData data_a) {
  const float delta = data_b.mean - data_a.mean;
  const float count = data_a.count + data_b.count;
  float mean = 0.0f;
  float sigma2 = 0.0f;
  if (count > 0.0f) {
    const float coefficient = 1.0f / count;
    const float n_a = data_a.count * coefficient;
    const float n_b = data_b.count * coefficient;
    mean = n_a * data_a.mean + n_b * data_b.mean;
    sigma2 = data_a.sigma2 + data_b.sigma2 +
             delta * delta * data_a.count * n_b;
  }
  return WelfordData(mean, sigma2, count);
}

__device__ __forceinline__ __nv_bfloat16 bf16_add(
    __nv_bfloat16 lhs, __nv_bfloat16 rhs) {
  return __float2bfloat16_rn(
      __bfloat162float(lhs) + __bfloat162float(rhs));
}

template <bool FastExactMerge>
__global__ void siglip_residual_layernorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ input,
    const __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ bias,
    float epsilon,
    __nv_bfloat16* __restrict__ residual_output,
    __nv_bfloat16* __restrict__ normalized_output) {
  using Vector = AlignedVector<__nv_bfloat16, kVectorWidth>;

  const int row = blockIdx.x;
  const int linear_thread = threadIdx.x + threadIdx.y * blockDim.x;
  const int row_offset = row * kColumns;
  const auto* input_vectors =
      reinterpret_cast<const Vector*>(input + row_offset);
  const auto* residual_vectors =
      reinterpret_cast<const Vector*>(residual + row_offset);
  auto* sum_vectors =
      reinterpret_cast<Vector*>(residual_output + row_offset);
  auto* output_vectors =
      reinterpret_cast<Vector*>(normalized_output + row_offset);
  const auto* weight_vectors = reinterpret_cast<const Vector*>(weight);
  const auto* bias_vectors = reinterpret_cast<const Vector*>(bias);

  Vector local_sums[kVectorsPerThread];
  int local_count = 0;
  WelfordData moments;

  for (int vector_index = linear_thread; vector_index < kVectors;
       vector_index += kThreads) {
    const Vector input_value = input_vectors[vector_index];
    const Vector residual_value = residual_vectors[vector_index];
    Vector sum_value;
#pragma unroll
    for (int element = 0; element < kVectorWidth; ++element) {
      sum_value.values[element] =
          bf16_add(input_value.values[element], residual_value.values[element]);
      moments = welford_online(
          __bfloat162float(sum_value.values[element]), moments);
    }
    local_sums[local_count++] = sum_value;
  }

#pragma unroll
  for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
    WelfordData shuffled(
        __shfl_down_sync(0xffffffffu, moments.mean, offset),
        __shfl_down_sync(0xffffffffu, moments.sigma2, offset),
        __shfl_down_sync(0xffffffffu, moments.count, offset));
    moments = welford_combine(moments, shuffled);
  }

  extern __shared__ float shared[];
  float* mean_sigma = shared;
  float* counts =
      shared + (FastExactMerge ? 2 * blockDim.y : blockDim.y);

  if constexpr (FastExactMerge) {
    // Preserve the exact merge tree while replacing four CTA barriers with
    // one publish barrier: combine(combine(w0,w2), combine(w1,w3)).
    if (threadIdx.x == 0) {
      mean_sigma[2 * threadIdx.y] = moments.mean;
      mean_sigma[2 * threadIdx.y + 1] = moments.sigma2;
      counts[threadIdx.y] = moments.count;
    }
    __syncthreads();
    if (linear_thread == 0) {
      const WelfordData warp0(mean_sigma[0], mean_sigma[1], counts[0]);
      const WelfordData warp1(mean_sigma[2], mean_sigma[3], counts[1]);
      const WelfordData warp2(mean_sigma[4], mean_sigma[5], counts[2]);
      const WelfordData warp3(mean_sigma[6], mean_sigma[7], counts[3]);
      const WelfordData left = welford_combine(warp0, warp2);
      const WelfordData right = welford_combine(warp1, warp3);
      const WelfordData merged = welford_combine(left, right);
      mean_sigma[0] = merged.mean;
      mean_sigma[1] =
          merged.sigma2 / static_cast<float>(kColumns);
    }
    __syncthreads();
  } else {
    for (int offset = blockDim.y / 2; offset > 0; offset /= 2) {
      if (threadIdx.x == 0 && threadIdx.y >= offset &&
          threadIdx.y < 2 * offset) {
        const int target = threadIdx.y - offset;
        mean_sigma[2 * target] = moments.mean;
        mean_sigma[2 * target + 1] = moments.sigma2;
        counts[target] = moments.count;
      }
      __syncthreads();
      if (threadIdx.x == 0 && threadIdx.y < offset) {
        const WelfordData other(
            mean_sigma[2 * threadIdx.y],
            mean_sigma[2 * threadIdx.y + 1],
            counts[threadIdx.y]);
        moments = welford_combine(moments, other);
      }
      __syncthreads();
    }
    if (threadIdx.x == 0 && threadIdx.y == 0) {
      mean_sigma[0] = moments.mean;
      mean_sigma[1] = moments.sigma2 / static_cast<float>(kColumns);
    }
    __syncthreads();
  }

  const float mean = mean_sigma[0];
  const float inverse_std = rsqrtf(mean_sigma[1] + epsilon);

  int slot = 0;
  for (int vector_index = linear_thread; vector_index < kVectors;
       vector_index += kThreads) {
    const Vector sum_value = local_sums[slot++];
    const Vector gamma_value = weight_vectors[vector_index];
    const Vector beta_value = bias_vectors[vector_index];
    Vector output_value;
#pragma unroll
    for (int element = 0; element < kVectorWidth; ++element) {
      const float x = __bfloat162float(sum_value.values[element]);
      const float gamma = __bfloat162float(gamma_value.values[element]);
      const float beta = __bfloat162float(beta_value.values[element]);
      output_value.values[element] = __float2bfloat16_rn(
          gamma * (inverse_std * (x - mean)) + beta);
    }
    sum_vectors[vector_index] = sum_value;
    output_vectors[vector_index] = output_value;
  }
}

void check_bf16_cuda_contiguous(const torch::Tensor& tensor,
                                const char* name) {
  TORCH_CHECK(tensor.is_cuda(), name, " must be CUDA");
  TORCH_CHECK(tensor.scalar_type() == torch::kBFloat16,
              name, " must be BF16");
  TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
}

}  // namespace

void siglip_residual_layernorm_bf16_out_cuda(
    torch::Tensor input, torch::Tensor residual, torch::Tensor weight,
    torch::Tensor bias, double epsilon, torch::Tensor residual_output,
    torch::Tensor normalized_output) {
  check_bf16_cuda_contiguous(input, "input");
  check_bf16_cuda_contiguous(residual, "residual");
  check_bf16_cuda_contiguous(weight, "weight");
  check_bf16_cuda_contiguous(bias, "bias");
  check_bf16_cuda_contiguous(residual_output, "residual_output");
  check_bf16_cuda_contiguous(normalized_output, "normalized_output");
  TORCH_CHECK(input.sizes() == residual.sizes(),
              "input and residual shapes must match");
  TORCH_CHECK(input.sizes() == residual_output.sizes() &&
                  input.sizes() == normalized_output.sizes(),
              "output shapes must match input");
  TORCH_CHECK(input.numel() % kColumns == 0,
              "input must contain complete H=1152 rows");
  TORCH_CHECK(weight.numel() == kColumns && bias.numel() == kColumns,
              "weight and bias must have H=1152 elements");
  TORCH_CHECK(input.data_ptr() != residual_output.data_ptr() &&
                  residual.data_ptr() != residual_output.data_ptr() &&
                  input.data_ptr() != normalized_output.data_ptr() &&
                  residual.data_ptr() != normalized_output.data_ptr(),
              "outputs must not alias inputs");

  const c10::cuda::CUDAGuard device_guard(input.device());
  const auto stream = c10::cuda::getCurrentCUDAStream(input.device().index());
  const int rows = input.numel() / kColumns;
  const dim3 threads(kWarpSize, kWarps, 1);
  const std::size_t shared_bytes =
      kWarps * 3 / 2 * sizeof(float);
  siglip_residual_layernorm_bf16_kernel<false><<<
      rows, threads, shared_bytes, stream.stream()>>>(
          reinterpret_cast<const __nv_bfloat16*>(
              input.data_ptr<at::BFloat16>()),
          reinterpret_cast<const __nv_bfloat16*>(
              residual.data_ptr<at::BFloat16>()),
          reinterpret_cast<const __nv_bfloat16*>(
              weight.data_ptr<at::BFloat16>()),
          reinterpret_cast<const __nv_bfloat16*>(
              bias.data_ptr<at::BFloat16>()),
          static_cast<float>(epsilon),
          reinterpret_cast<__nv_bfloat16*>(
              residual_output.data_ptr<at::BFloat16>()),
          reinterpret_cast<__nv_bfloat16*>(
              normalized_output.data_ptr<at::BFloat16>()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void siglip_residual_layernorm_bf16_fast_merge_out_cuda(
    torch::Tensor input, torch::Tensor residual, torch::Tensor weight,
    torch::Tensor bias, double epsilon, torch::Tensor residual_output,
    torch::Tensor normalized_output) {
  check_bf16_cuda_contiguous(input, "input");
  check_bf16_cuda_contiguous(residual, "residual");
  check_bf16_cuda_contiguous(weight, "weight");
  check_bf16_cuda_contiguous(bias, "bias");
  check_bf16_cuda_contiguous(residual_output, "residual_output");
  check_bf16_cuda_contiguous(normalized_output, "normalized_output");
  TORCH_CHECK(input.sizes() == residual.sizes() &&
                  input.sizes() == residual_output.sizes() &&
                  input.sizes() == normalized_output.sizes(),
              "fast SigLIP LayerNorm shapes must match");
  TORCH_CHECK(input.numel() % kColumns == 0 &&
                  weight.numel() == kColumns && bias.numel() == kColumns,
              "fast SigLIP LayerNorm requires H=1152");
  TORCH_CHECK(input.data_ptr() != residual_output.data_ptr() &&
                  residual.data_ptr() != residual_output.data_ptr() &&
                  input.data_ptr() != normalized_output.data_ptr() &&
                  residual.data_ptr() != normalized_output.data_ptr(),
              "fast SigLIP LayerNorm outputs must not alias inputs");

  const c10::cuda::CUDAGuard device_guard(input.device());
  const auto stream = c10::cuda::getCurrentCUDAStream(input.device().index());
  const int rows = input.numel() / kColumns;
  const dim3 threads(kWarpSize, kWarps, 1);
  const std::size_t shared_bytes = kWarps * 3 * sizeof(float);
  siglip_residual_layernorm_bf16_kernel<true><<<
      rows, threads, shared_bytes, stream.stream()>>>(
          reinterpret_cast<const __nv_bfloat16*>(
              input.data_ptr<at::BFloat16>()),
          reinterpret_cast<const __nv_bfloat16*>(
              residual.data_ptr<at::BFloat16>()),
          reinterpret_cast<const __nv_bfloat16*>(
              weight.data_ptr<at::BFloat16>()),
          reinterpret_cast<const __nv_bfloat16*>(
              bias.data_ptr<at::BFloat16>()),
          static_cast<float>(epsilon),
          reinterpret_cast<__nv_bfloat16*>(
              residual_output.data_ptr<at::BFloat16>()),
          reinterpret_cast<__nv_bfloat16*>(
              normalized_output.data_ptr<at::BFloat16>()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
