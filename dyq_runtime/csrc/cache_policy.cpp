#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <algorithm>
#include <cstdint>
#include <vector>

std::vector<std::int64_t> l2_persisting_capabilities_cuda(
    torch::Tensor device_anchor) {
  TORCH_CHECK(device_anchor.is_cuda(), "device anchor must be CUDA");
  c10::cuda::CUDAGuard guard(device_anchor.device());
  int device = -1;
  C10_CUDA_CHECK(cudaGetDevice(&device));
  int maximum_bytes = 0;
  int maximum_window_bytes = 0;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(
      &maximum_bytes, cudaDevAttrMaxPersistingL2CacheSize, device));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(
      &maximum_window_bytes, cudaDevAttrMaxAccessPolicyWindowSize, device));
  std::size_t current_bytes = 0;
  C10_CUDA_CHECK(
      cudaDeviceGetLimit(&current_bytes, cudaLimitPersistingL2CacheSize));
  return {
      static_cast<std::int64_t>(maximum_bytes),
      static_cast<std::int64_t>(maximum_window_bytes),
      static_cast<std::int64_t>(current_bytes),
  };
}

void set_l2_persisting_limit_cuda(
    torch::Tensor device_anchor, std::int64_t bytes) {
  TORCH_CHECK(device_anchor.is_cuda(), "device anchor must be CUDA");
  TORCH_CHECK(bytes >= 0, "persisting L2 limit must be non-negative");
  c10::cuda::CUDAGuard guard(device_anchor.device());
  int device = -1;
  C10_CUDA_CHECK(cudaGetDevice(&device));
  int maximum_bytes = 0;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(
      &maximum_bytes, cudaDevAttrMaxPersistingL2CacheSize, device));
  TORCH_CHECK(bytes <= maximum_bytes,
              "persisting L2 limit exceeds device maximum: ",
              bytes, " > ", maximum_bytes);
  C10_CUDA_CHECK(cudaDeviceSetLimit(
      cudaLimitPersistingL2CacheSize, static_cast<std::size_t>(bytes)));
}

void set_current_stream_l2_access_policy_cuda(
    torch::Tensor allocation, std::int64_t bytes, double hit_ratio) {
  TORCH_CHECK(allocation.is_cuda(), "access-policy allocation must be CUDA");
  TORCH_CHECK(allocation.is_contiguous(),
              "access-policy allocation must be contiguous");
  TORCH_CHECK(bytes > 0, "access-policy window must be positive");
  TORCH_CHECK(bytes <= static_cast<std::int64_t>(
                           allocation.numel() * allocation.element_size()),
              "access-policy window exceeds allocation");
  TORCH_CHECK(hit_ratio >= 0.0 && hit_ratio <= 1.0,
              "access-policy hit ratio must lie in [0,1]");
  c10::cuda::CUDAGuard guard(allocation.device());
  int device = -1;
  C10_CUDA_CHECK(cudaGetDevice(&device));
  int maximum_window_bytes = 0;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(
      &maximum_window_bytes, cudaDevAttrMaxAccessPolicyWindowSize, device));
  TORCH_CHECK(bytes <= maximum_window_bytes,
              "access-policy window exceeds device maximum: ",
              bytes, " > ", maximum_window_bytes);

  cudaStreamAttrValue attribute{};
  attribute.accessPolicyWindow.base_ptr = allocation.data_ptr();
  attribute.accessPolicyWindow.num_bytes = static_cast<std::size_t>(bytes);
  attribute.accessPolicyWindow.hitRatio = static_cast<float>(hit_ratio);
  attribute.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
  attribute.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  C10_CUDA_CHECK(cudaStreamSetAttribute(
      stream, cudaStreamAttributeAccessPolicyWindow, &attribute));
}

void clear_current_stream_l2_access_policy_cuda(torch::Tensor device_anchor) {
  TORCH_CHECK(device_anchor.is_cuda(), "device anchor must be CUDA");
  c10::cuda::CUDAGuard guard(device_anchor.device());
  cudaStreamAttrValue attribute{};
  attribute.accessPolicyWindow.base_ptr = nullptr;
  attribute.accessPolicyWindow.num_bytes = 0;
  attribute.accessPolicyWindow.hitRatio = 0.0f;
  attribute.accessPolicyWindow.hitProp = cudaAccessPropertyNormal;
  attribute.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  C10_CUDA_CHECK(cudaStreamSetAttribute(
      stream, cudaStreamAttributeAccessPolicyWindow, &attribute));
}

void reset_l2_persisting_cache_cuda(torch::Tensor device_anchor) {
  TORCH_CHECK(device_anchor.is_cuda(), "device anchor must be CUDA");
  c10::cuda::CUDAGuard guard(device_anchor.device());
  C10_CUDA_CHECK(cudaCtxResetPersistingL2Cache());
}
