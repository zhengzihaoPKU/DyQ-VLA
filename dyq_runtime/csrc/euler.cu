#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>
#include <cuda_bf16.h>

#include <cstdint>

namespace {

__global__ void euler_update_fp32_kernel(
    const float* state, const float* velocity, const float* dt,
    float* output, std::int64_t elements) {
  const float step = dt[0];
  for (std::int64_t index = blockIdx.x * blockDim.x + threadIdx.x;
       index < elements; index += blockDim.x * gridDim.x) {
    // Match eager `state + dt * velocity`: the FP32 multiply is materialized
    // before the FP32 add, so contraction into FMA is forbidden.
    const float delta = __fmul_rn(step, velocity[index]);
    output[index] = __fadd_rn(state[index], delta);
  }
}

__global__ void action_projection_euler_bf16_fp32_kernel(
    const __nv_bfloat16* hidden, const float* weight, const float* bias,
    const float* state, const float* dt, float* output) {
  // Fixed pi0.5-LIBERO tail: [M=10,K=1024] @ [N=32,K=1024]^T,
  // followed immediately by the FP32 Euler update. One CTA owns one visible
  // [row, action] output, so the conversion, projection result and velocity
  // tensor never touch global memory.
  constexpr int kRows = 10;
  constexpr int kReduction = 1024;
  constexpr int kActions = 32;
  constexpr int kThreads = 256;
  const int linear_output = static_cast<int>(blockIdx.x);
  const int row = linear_output / kActions;
  const int action = linear_output - row * kActions;
  if (row >= kRows) return;

  float partial = 0.0f;
  const std::int64_t hidden_offset =
      static_cast<std::int64_t>(row) * kReduction;
  const std::int64_t weight_offset =
      static_cast<std::int64_t>(action) * kReduction;
#pragma unroll
  for (int column = threadIdx.x; column < kReduction; column += kThreads) {
    const float activation = __bfloat162float(hidden[hidden_offset + column]);
    const float coefficient = weight[weight_offset + column];
    partial = __fadd_rn(partial, __fmul_rn(activation, coefficient));
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    partial = __fadd_rn(
        partial, __shfl_down_sync(0xffffffffu, partial, offset));
  }
  __shared__ float warp_sums[kThreads / 32];
  if ((threadIdx.x & 31) == 0) {
    warp_sums[threadIdx.x >> 5] = partial;
  }
  __syncthreads();
  if (threadIdx.x < 32) {
    partial = threadIdx.x < kThreads / 32 ? warp_sums[threadIdx.x] : 0.0f;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      partial = __fadd_rn(
          partial, __shfl_down_sync(0xffffffffu, partial, offset));
    }
    if (threadIdx.x == 0) {
      const float velocity = __fadd_rn(partial, bias[action]);
      const float delta = __fmul_rn(dt[0], velocity);
      output[linear_output] = __fadd_rn(state[linear_output], delta);
    }
  }
}

__global__ void gpu_keepalive_cycles_kernel(std::uint64_t cycles) {
  const std::uint64_t start = clock64();
  // One resident warp is sufficient to keep the SM clock out of its
  // inter-replan idle state while consuming less than one percent of A100's
  // execution resources. The empty volatile assembly prevents nvcc from
  // deleting the intentional clock loop.
  while (clock64() - start < cycles) {
    asm volatile("");
  }
}

__global__ void gpu_keepalive_until_stopped_kernel(
    const volatile int* stop_flag, std::uint64_t max_cycles) {
  __shared__ int should_stop;
  if (threadIdx.x == 0) {
    should_stop = 0;
  }
  __syncwarp();
  const std::uint64_t start = clock64();
  std::uint64_t iteration = 0;
  while (clock64() - start < max_cycles) {
    // Poll only once per 1024 loop iterations. This keeps the steady-state
    // clock-residency traffic negligible while bounding request-time exit to
    // well below one microsecond at normal SM clocks.
    if ((iteration++ & 1023ULL) == 0) {
      if (threadIdx.x == 0) {
        should_stop = *stop_flag;
      }
      __syncwarp();
      if (should_stop != 0) {
        return;
      }
    }
    asm volatile("");
  }
}

}  // namespace

void euler_update_fp32_out_cuda(
    torch::Tensor state, torch::Tensor velocity, torch::Tensor dt,
    torch::Tensor output) {
  TORCH_CHECK(state.is_cuda() && velocity.is_cuda() && dt.is_cuda() &&
                  output.is_cuda(),
              "Euler tensors must be CUDA");
  TORCH_CHECK(state.scalar_type() == torch::kFloat32 &&
                  velocity.scalar_type() == torch::kFloat32 &&
                  dt.scalar_type() == torch::kFloat32 &&
                  output.scalar_type() == torch::kFloat32,
              "Euler tensors must be FP32");
  TORCH_CHECK(state.is_contiguous() && velocity.is_contiguous() &&
                  dt.is_contiguous() && output.is_contiguous(),
              "Euler tensors must be contiguous");
  TORCH_CHECK(state.sizes() == velocity.sizes() &&
                  state.sizes() == output.sizes() && dt.numel() == 1,
              "Euler shape changed");
  TORCH_CHECK(state.device() == velocity.device() &&
                  state.device() == dt.device() &&
                  state.device() == output.device(),
              "Euler tensors must share one device");
  c10::cuda::CUDAGuard guard(state.device());
  constexpr int kThreads = 256;
  const int blocks = static_cast<int>(
      std::min<std::int64_t>((state.numel() + kThreads - 1) / kThreads, 1024));
  euler_update_fp32_kernel<<<
      blocks, kThreads, 0,
      c10::cuda::getCurrentCUDAStream(state.get_device())>>>(
      state.data_ptr<float>(), velocity.data_ptr<float>(), dt.data_ptr<float>(),
      output.data_ptr<float>(), state.numel());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void action_projection_euler_bf16_fp32_out_cuda(
    torch::Tensor hidden, torch::Tensor weight, torch::Tensor bias,
    torch::Tensor state, torch::Tensor dt, torch::Tensor output) {
  TORCH_CHECK(
      hidden.is_cuda() && weight.is_cuda() && bias.is_cuda() &&
          state.is_cuda() && dt.is_cuda() && output.is_cuda(),
      "action projection/Euler tensors must be CUDA");
  TORCH_CHECK(
      hidden.scalar_type() == torch::kBFloat16 &&
          weight.scalar_type() == torch::kFloat32 &&
          bias.scalar_type() == torch::kFloat32 &&
          state.scalar_type() == torch::kFloat32 &&
          dt.scalar_type() == torch::kFloat32 &&
          output.scalar_type() == torch::kFloat32,
      "action projection/Euler dtypes changed");
  TORCH_CHECK(
      hidden.is_contiguous() && weight.is_contiguous() &&
          bias.is_contiguous() && state.is_contiguous() &&
          dt.is_contiguous() && output.is_contiguous(),
      "action projection/Euler tensors must be contiguous");
  TORCH_CHECK(
      hidden.sizes() == torch::IntArrayRef({10, 1024}) &&
          weight.sizes() == torch::IntArrayRef({32, 1024}) &&
          bias.numel() == 32 &&
          state.sizes() == torch::IntArrayRef({1, 10, 32}) &&
          output.sizes() == state.sizes() && dt.numel() == 1,
      "action projection/Euler supports only pi0.5-LIBERO M10 K1024 N32");
  const auto device = hidden.device();
  for (const auto& tensor : {weight, bias, state, dt, output}) {
    TORCH_CHECK(tensor.device() == device,
                "action projection/Euler tensors must share one device");
  }
  TORCH_CHECK(output.data_ptr() != state.data_ptr(),
              "action projection/Euler output must not alias state");
  c10::cuda::CUDAGuard guard(device);
  action_projection_euler_bf16_fp32_kernel<<<
      10 * 32, 256, 0,
      c10::cuda::getCurrentCUDAStream(device.index())>>>(
      reinterpret_cast<const __nv_bfloat16*>(
          hidden.data_ptr<at::BFloat16>()),
      weight.data_ptr<float>(), bias.data_ptr<float>(),
      state.data_ptr<float>(), dt.data_ptr<float>(), output.data_ptr<float>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void gpu_keepalive_cycles_cuda(torch::Tensor device_anchor,
                               std::int64_t cycles) {
  TORCH_CHECK(device_anchor.is_cuda(), "keepalive anchor must be CUDA");
  TORCH_CHECK(cycles > 0, "keepalive cycles must be positive");
  c10::cuda::CUDAGuard guard(device_anchor.device());
  gpu_keepalive_cycles_kernel<<<
      1, 32, 0,
      c10::cuda::getCurrentCUDAStream(device_anchor.get_device())>>>(
      static_cast<std::uint64_t>(cycles));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void gpu_keepalive_until_stopped_cuda(torch::Tensor stop_flag,
                                      std::int64_t max_cycles) {
  TORCH_CHECK(stop_flag.is_cuda(), "keepalive stop flag must be CUDA");
  TORCH_CHECK(stop_flag.scalar_type() == torch::kInt32,
              "keepalive stop flag must be INT32");
  TORCH_CHECK(stop_flag.is_contiguous() && stop_flag.numel() == 1,
              "keepalive stop flag must be one contiguous element");
  TORCH_CHECK(max_cycles > 0, "keepalive max cycles must be positive");
  c10::cuda::CUDAGuard guard(stop_flag.device());
  gpu_keepalive_until_stopped_kernel<<<
      1, 32, 0,
      c10::cuda::getCurrentCUDAStream(stop_flag.get_device())>>>(
      stop_flag.data_ptr<int>(), static_cast<std::uint64_t>(max_cycles));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor make_mapped_keepalive_flag_cuda(torch::Tensor device_anchor) {
  TORCH_CHECK(device_anchor.is_cuda(),
              "mapped keepalive anchor must be CUDA");
  c10::cuda::CUDAGuard guard(device_anchor.device());
  int* host_flag = nullptr;
  C10_CUDA_CHECK(cudaHostAlloc(
      reinterpret_cast<void**>(&host_flag), sizeof(int),
      cudaHostAllocMapped | cudaHostAllocPortable));
  *host_flag = 0;
  auto options = torch::TensorOptions()
                     .dtype(torch::kInt32)
                     .device(torch::kCPU);
  return torch::from_blob(
      host_flag, {1},
      [](void* pointer) {
        // The tensor owns this tiny mapped allocation. Ignore teardown errors
        // after CUDA context destruction; normal runtime destruction frees it
        // while the context is alive.
        (void)cudaFreeHost(pointer);
      },
      options);
}

void gpu_keepalive_until_host_stopped_cuda(
    torch::Tensor device_anchor, torch::Tensor host_stop_flag,
    std::int64_t max_cycles) {
  TORCH_CHECK(device_anchor.is_cuda(),
              "mapped keepalive anchor must be CUDA");
  TORCH_CHECK(!host_stop_flag.is_cuda(),
              "mapped keepalive stop flag must be on CPU");
  TORCH_CHECK(host_stop_flag.scalar_type() == torch::kInt32,
              "mapped keepalive stop flag must be INT32");
  TORCH_CHECK(host_stop_flag.is_contiguous() &&
                  host_stop_flag.numel() == 1,
              "mapped keepalive stop flag must be one contiguous element");
  TORCH_CHECK(max_cycles > 0,
              "mapped keepalive max cycles must be positive");
  c10::cuda::CUDAGuard guard(device_anchor.device());
  int* device_flag = nullptr;
  C10_CUDA_CHECK(cudaHostGetDevicePointer(
      reinterpret_cast<void**>(&device_flag),
      host_stop_flag.data_ptr<int>(), 0));
  gpu_keepalive_until_stopped_kernel<<<
      1, 32, 0,
      c10::cuda::getCurrentCUDAStream(device_anchor.get_device())>>>(
      device_flag, static_cast<std::uint64_t>(max_cycles));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
