#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <cuda_bf16.h>

#include <algorithm>
#include <cstdint>

namespace {

constexpr int kThreads = 256;
constexpr int kWarpSize = 32;
constexpr int kMaxWarps = 32;

__global__ void smooth_divide_bf16_kernel(
    const __nv_bfloat16* input, const __nv_bfloat16* smooth,
    __nv_bfloat16* output, std::int64_t elements, std::int64_t columns) {
  for (std::int64_t index =
           static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < elements;
       index += static_cast<std::int64_t>(blockDim.x) * gridDim.x) {
    const std::int64_t column = index % columns;
    output[index] = __float2bfloat16_rn(
        __bfloat162float(input[index]) / __bfloat162float(smooth[column]));
  }
}

__global__ void permute_bf16_i32_kernel(
    const __nv_bfloat16* input, const std::int32_t* permutation,
    __nv_bfloat16* output, std::int64_t elements, std::int64_t columns) {
  for (std::int64_t index =
           static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < elements;
       index += static_cast<std::int64_t>(blockDim.x) * gridDim.x) {
    const std::int64_t row = index / columns;
    const std::int64_t column = index - row * columns;
    output[index] = input[
        row * columns + static_cast<std::int64_t>(permutation[column])];
  }
}

template <int MaxColumns, int QMax, bool PackInt4, bool PowerOfTwoScale = false>
__global__ void quantize_signed_warp_single_read_kernel(
    const __nv_bfloat16* input, std::uint8_t* packed,
    std::int8_t* qinput, float* scales, std::int64_t columns,
    std::int64_t packed_columns) {
  const std::int64_t row = blockIdx.x;
  __shared__ __nv_bfloat16 cached[MaxColumns];
  __shared__ float warp_maxima[kMaxWarps];
  __shared__ float shared_scale;

  float local_max = 0.0f;
  for (std::int64_t column = threadIdx.x; column < columns;
       column += blockDim.x) {
    const __nv_bfloat16 value = input[row * columns + column];
    cached[column] = value;
    local_max = fmaxf(local_max, fabsf(__bfloat162float(value)));
  }
  for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
    local_max = fmaxf(
        local_max, __shfl_down_sync(0xffffffffu, local_max, offset));
  }
  const int lane = threadIdx.x & (kWarpSize - 1);
  const int warp = threadIdx.x / kWarpSize;
  if (lane == 0) warp_maxima[warp] = local_max;
  __syncthreads();
  if (warp == 0) {
    float block_max =
        lane < blockDim.x / kWarpSize ? warp_maxima[lane] : 0.0f;
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
      block_max = fmaxf(
          block_max, __shfl_down_sync(0xffffffffu, block_max, offset));
    }
    if (lane == 0) {
      const float raw_scale = __fdividef(
          fmaxf(block_max, 1.0e-8f), static_cast<float>(QMax));
      if constexpr (PowerOfTwoScale) {
        shared_scale = exp2f(nearbyintf(log2f(raw_scale)));
      } else {
        shared_scale = raw_scale;
      }
      scales[row] = shared_scale;
    }
  }
  __syncthreads();
  const float scale = shared_scale;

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
    for (std::int64_t column = threadIdx.x; column < columns;
         column += blockDim.x) {
      const int quantized = max(-127, min(127, __float2int_rn(
          __bfloat162float(cached[column]) / scale)));
      qinput[row * columns + column] = static_cast<std::int8_t>(quantized);
    }
  }
}

template <int MaxColumns>
__global__ void quantize_int8_signed_single_read_kernel(
    const __nv_bfloat16* input, std::int8_t* output, float* scales,
    std::int64_t columns) {
  const std::int64_t row = blockIdx.x;
  __shared__ __nv_bfloat16 cached[MaxColumns];
  __shared__ float reductions[kThreads];

  float local_max = 0.0f;
  for (std::int64_t column = threadIdx.x; column < columns; column += blockDim.x) {
    const __nv_bfloat16 value = input[row * columns + column];
    cached[column] = value;
    local_max = fmaxf(local_max, fabsf(__bfloat162float(value)));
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
  const float scale = __fdividef(fmaxf(reductions[0], 1.0e-8f), 127.0f);
  if (threadIdx.x == 0) scales[row] = scale;
  __syncthreads();

  for (std::int64_t column = threadIdx.x; column < columns; column += blockDim.x) {
    const float scaled = __bfloat162float(cached[column]) / scale;
    output[row * columns + column] = static_cast<std::int8_t>(
        max(-127, min(127, __float2int_rn(scaled))));
  }
}

// Losslessly recode each signed INT8 activation q into one unsigned-INT4 low
// plane and one signed-INT4 high plane
// planes without increasing the activation footprint:
//
//   q = low_u4 + 16 * high_s4,
//   low_u4  = q & 0xf,
//   high_s4 = q >> 4.
//
// Both planes use ordinary nibble packing.  This diagnostic kernel
// deliberately shares the exact absmax reduction and rounding path of the
// production signed-A8 quantizer so that only the output representation
// changes.
template <int MaxColumns, bool PowerOfTwoScale = false>
__global__ void quantize_int8_dual_int4_single_read_kernel(
    const __nv_bfloat16* input, std::uint8_t* low_plane,
    std::uint8_t* high_plane, float* scales, std::int64_t columns,
    std::int64_t packed_columns) {
  const std::int64_t row = blockIdx.x;
  __shared__ __nv_bfloat16 cached[MaxColumns];
  __shared__ float warp_maxima[kMaxWarps];
  __shared__ float shared_scale;

  float local_max = 0.0f;
  for (std::int64_t column = threadIdx.x; column < columns;
       column += blockDim.x) {
    const __nv_bfloat16 value = input[row * columns + column];
    cached[column] = value;
    local_max = fmaxf(local_max, fabsf(__bfloat162float(value)));
  }
  for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
    local_max = fmaxf(
        local_max, __shfl_down_sync(0xffffffffu, local_max, offset));
  }
  const int lane = threadIdx.x & (kWarpSize - 1);
  const int warp = threadIdx.x / kWarpSize;
  if (lane == 0) warp_maxima[warp] = local_max;
  __syncthreads();
  if (warp == 0) {
    float block_max =
        lane < blockDim.x / kWarpSize ? warp_maxima[lane] : 0.0f;
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
      block_max = fmaxf(
          block_max, __shfl_down_sync(0xffffffffu, block_max, offset));
    }
    if (lane == 0) {
      const float raw_scale =
          __fdividef(fmaxf(block_max, 1.0e-8f), 127.0f);
      shared_scale = PowerOfTwoScale
          ? exp2f(nearbyintf(log2f(raw_scale)))
          : raw_scale;
      scales[row] = shared_scale;
    }
  }
  __syncthreads();
  const float scale = shared_scale;

  for (std::int64_t packed_column = threadIdx.x;
       packed_column < packed_columns; packed_column += blockDim.x) {
    const std::int64_t first = 2 * packed_column;
    const int first_quantized = max(
        -127, min(127, __float2int_rn(
                           __bfloat162float(cached[first]) / scale)));
    const std::uint8_t first_bits =
        static_cast<std::uint8_t>(static_cast<std::int8_t>(first_quantized));
    std::uint8_t second_bits = 0;
    if (first + 1 < columns) {
      const int second_quantized = max(
          -127, min(127, __float2int_rn(
                             __bfloat162float(cached[first + 1]) / scale)));
      second_bits = static_cast<std::uint8_t>(
          static_cast<std::int8_t>(second_quantized));
    }

    const std::uint8_t low_first = first_bits & 0x0fU;
    const std::uint8_t low_second = second_bits & 0x0fU;
    const std::uint8_t high_first = (first_bits >> 4) & 0x0fU;
    const std::uint8_t high_second = (second_bits >> 4) & 0x0fU;
    const std::int64_t output_index =
        row * packed_columns + packed_column;
    low_plane[output_index] =
        low_first | static_cast<std::uint8_t>(low_second << 4);
    high_plane[output_index] =
        high_first | static_cast<std::uint8_t>(high_second << 4);
  }
}

}  // namespace

void smooth_divide_bf16_out_cuda(
    torch::Tensor input, torch::Tensor smooth, torch::Tensor output) {
  TORCH_CHECK(input.is_cuda() && smooth.is_cuda() && output.is_cuda(),
              "smooth division tensors must be CUDA");
  TORCH_CHECK(input.is_contiguous() && smooth.is_contiguous() &&
                  output.is_contiguous(),
              "smooth division tensors must be contiguous");
  TORCH_CHECK(input.dim() == 2 && smooth.dim() == 1 && output.dim() == 2 &&
                  input.scalar_type() == torch::kBFloat16 &&
                  smooth.scalar_type() == torch::kBFloat16 &&
                  output.scalar_type() == torch::kBFloat16,
              "smooth division requires BF16 [M,K], [K], [M,K]");
  TORCH_CHECK(input.sizes() == output.sizes() &&
                  smooth.numel() == input.size(1),
              "smooth division dimensions do not match");
  TORCH_CHECK(input.device() == smooth.device() &&
                  input.device() == output.device(),
              "smooth division tensors must share one device");
  c10::cuda::CUDAGuard guard(input.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  const auto elements = input.numel();
  const int blocks = static_cast<int>(std::min<std::int64_t>(
      65535, (elements + kThreads - 1) / kThreads));
  smooth_divide_bf16_kernel<<<blocks, kThreads, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(
          input.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(
          smooth.data_ptr<at::BFloat16>()),
      reinterpret_cast<__nv_bfloat16*>(output.data_ptr<at::BFloat16>()),
      elements, input.size(1));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void permute_bf16_i32_out_cuda(
    torch::Tensor input, torch::Tensor permutation, torch::Tensor output) {
  TORCH_CHECK(input.is_cuda() && permutation.is_cuda() && output.is_cuda(),
              "permutation tensors must be CUDA");
  TORCH_CHECK(input.is_contiguous() && permutation.is_contiguous() &&
                  output.is_contiguous(),
              "permutation tensors must be contiguous");
  TORCH_CHECK(input.dim() == 2 && permutation.dim() == 1 && output.dim() == 2 &&
                  input.scalar_type() == torch::kBFloat16 &&
                  permutation.scalar_type() == torch::kInt32 &&
                  output.scalar_type() == torch::kBFloat16,
              "permutation requires BF16 [M,K], INT32 [K], BF16 [M,K]");
  TORCH_CHECK(input.sizes() == output.sizes() &&
                  permutation.numel() == input.size(1),
              "permutation dimensions do not match");
  TORCH_CHECK(input.device() == permutation.device() &&
                  input.device() == output.device(),
              "permutation tensors must share one device");
  c10::cuda::CUDAGuard guard(input.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  const auto elements = input.numel();
  const int blocks = static_cast<int>(std::min<std::int64_t>(
      65535, (elements + kThreads - 1) / kThreads));
  permute_bf16_i32_kernel<<<blocks, kThreads, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(
          input.data_ptr<at::BFloat16>()),
      permutation.data_ptr<std::int32_t>(),
      reinterpret_cast<__nv_bfloat16*>(output.data_ptr<at::BFloat16>()),
      elements, input.size(1));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void quantize_signed_warp_out_cuda(
    torch::Tensor input, torch::Tensor output, torch::Tensor scale,
    std::int64_t bits, std::int64_t threads) {
  TORCH_CHECK(input.is_cuda() && output.is_cuda() && scale.is_cuda(),
              "single-read quantization tensors must be CUDA");
  TORCH_CHECK(input.is_contiguous() && output.is_contiguous() &&
                  scale.is_contiguous(),
              "single-read quantization tensors must be contiguous");
  TORCH_CHECK(input.dim() == 2 && output.dim() == 2 && scale.dim() == 1 &&
                  input.scalar_type() == torch::kBFloat16 &&
                  scale.scalar_type() == torch::kFloat32,
              "single-read quantization requires BF16 [M,K] and FP32 scale");
  const auto rows = input.size(0);
  const auto columns = input.size(1);
  const auto packed_columns = (columns + 1) / 2;
  TORCH_CHECK(columns > 0 && columns <= 16384 && scale.numel() == rows,
              "single-read quantization shape is unsupported");
  TORCH_CHECK(threads == 128 || threads == 256 || threads == 512 ||
                  threads == 1024,
              "single-read quantization threads must be 128, 256, 512 or 1024");
  TORCH_CHECK(input.device() == output.device() &&
                  input.device() == scale.device(),
              "single-read quantization tensors must share one device");
  if (bits == 4) {
    TORCH_CHECK(output.scalar_type() == torch::kUInt8 &&
                    output.size(0) == rows &&
                    output.size(1) == packed_columns,
                "A4 single-read output must be packed uint8");
  } else if (bits == 8) {
    TORCH_CHECK(output.scalar_type() == torch::kInt8 &&
                    output.sizes() == input.sizes(),
                "A8 single-read output must be int8 [M,K]");
  } else {
    TORCH_CHECK(false, "single-read quantization only supports A4/A8");
  }
  c10::cuda::CUDAGuard guard(input.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  const auto* source = reinterpret_cast<const __nv_bfloat16*>(
      input.data_ptr<at::BFloat16>());
#define DYQ_LAUNCH_SIGNED_WARP(MaxColumns, QMax, PackInt4, Packed, QInput) \
  quantize_signed_warp_single_read_kernel<MaxColumns, QMax, PackInt4>      \
      <<<rows, static_cast<int>(threads), 0, stream>>>(                    \
          source, Packed, QInput, scale.data_ptr<float>(), columns,        \
          packed_columns)
  if (bits == 4) {
    if (columns <= 2048) {
      DYQ_LAUNCH_SIGNED_WARP(
          2048, 7, true, output.data_ptr<std::uint8_t>(), nullptr);
    } else if (columns <= 4096) {
      DYQ_LAUNCH_SIGNED_WARP(
          4096, 7, true, output.data_ptr<std::uint8_t>(), nullptr);
    } else {
      DYQ_LAUNCH_SIGNED_WARP(
          16384, 7, true, output.data_ptr<std::uint8_t>(), nullptr);
    }
  } else {
    if (columns <= 2048) {
      DYQ_LAUNCH_SIGNED_WARP(
          2048, 127, false, nullptr, output.data_ptr<std::int8_t>());
    } else if (columns <= 4096) {
      DYQ_LAUNCH_SIGNED_WARP(
          4096, 127, false, nullptr, output.data_ptr<std::int8_t>());
    } else {
      DYQ_LAUNCH_SIGNED_WARP(
          16384, 127, false, nullptr, output.data_ptr<std::int8_t>());
    }
  }
#undef DYQ_LAUNCH_SIGNED_WARP
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void quantize_pow2_signed_warp_out_cuda(
    torch::Tensor input, torch::Tensor output, torch::Tensor scale,
    std::int64_t bits, std::int64_t threads) {
  TORCH_CHECK(input.is_cuda() && output.is_cuda() && scale.is_cuda(),
              "power-of-two quantization tensors must be CUDA");
  TORCH_CHECK(input.is_contiguous() && output.is_contiguous() &&
                  scale.is_contiguous(),
              "power-of-two quantization tensors must be contiguous");
  TORCH_CHECK(input.dim() == 2 && output.dim() == 2 && scale.dim() == 1 &&
                  input.scalar_type() == torch::kBFloat16 &&
                  scale.scalar_type() == torch::kFloat32,
              "power-of-two quantization requires BF16 [M,K] and FP32 scale");
  const auto rows = input.size(0);
  const auto columns = input.size(1);
  const auto packed_columns = (columns + 1) / 2;
  TORCH_CHECK(columns > 0 && columns <= 16384 && scale.numel() == rows,
              "power-of-two quantization shape is unsupported");
  TORCH_CHECK(threads == 128 || threads == 256 || threads == 512 ||
                  threads == 1024,
              "power-of-two quantization threads must be 128/256/512/1024");
  TORCH_CHECK(input.device() == output.device() &&
                  input.device() == scale.device(),
              "power-of-two quantization tensors must share one device");
  if (bits == 4) {
    TORCH_CHECK(output.scalar_type() == torch::kUInt8 &&
                    output.size(0) == rows &&
                    output.size(1) == packed_columns,
                "power-of-two A4 output must be packed uint8");
  } else if (bits == 8) {
    TORCH_CHECK(output.scalar_type() == torch::kInt8 &&
                    output.sizes() == input.sizes(),
                "power-of-two A8 output must be int8 [M,K]");
  } else {
    TORCH_CHECK(false, "power-of-two fused quantization supports A4/A8");
  }
  c10::cuda::CUDAGuard guard(input.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  const auto* source = reinterpret_cast<const __nv_bfloat16*>(
      input.data_ptr<at::BFloat16>());
#define DYQ_LAUNCH_POW2(MaxColumns, QMax, PackInt4, Packed, QInput)       \
  quantize_signed_warp_single_read_kernel<                                \
      MaxColumns, QMax, PackInt4, true>                                   \
      <<<rows, static_cast<int>(threads), 0, stream>>>(                    \
          source, Packed, QInput, scale.data_ptr<float>(), columns,        \
          packed_columns)
  if (bits == 4) {
    if (columns <= 2048) {
      DYQ_LAUNCH_POW2(2048, 7, true, output.data_ptr<std::uint8_t>(), nullptr);
    } else if (columns <= 4096) {
      DYQ_LAUNCH_POW2(4096, 7, true, output.data_ptr<std::uint8_t>(), nullptr);
    } else {
      DYQ_LAUNCH_POW2(16384, 7, true, output.data_ptr<std::uint8_t>(), nullptr);
    }
  } else {
    if (columns <= 2048) {
      DYQ_LAUNCH_POW2(2048, 127, false, nullptr, output.data_ptr<std::int8_t>());
    } else if (columns <= 4096) {
      DYQ_LAUNCH_POW2(4096, 127, false, nullptr, output.data_ptr<std::int8_t>());
    } else {
      DYQ_LAUNCH_POW2(16384, 127, false, nullptr, output.data_ptr<std::int8_t>());
    }
  }
#undef DYQ_LAUNCH_POW2
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void quantize_int8_signed_out_cuda(
    torch::Tensor input, torch::Tensor qinput, torch::Tensor scale) {
  TORCH_CHECK(input.is_cuda() && qinput.is_cuda() && scale.is_cuda(),
              "signed A8 quantization tensors must be CUDA");
  TORCH_CHECK(input.is_contiguous() && qinput.is_contiguous() && scale.is_contiguous(),
              "signed A8 quantization tensors must be contiguous");
  TORCH_CHECK(input.dim() == 2 && qinput.dim() == 2 && scale.dim() == 1,
              "signed A8 quantization expects input/output [M,K] and scale [M]");
  TORCH_CHECK(input.scalar_type() == torch::kBFloat16 &&
                  qinput.scalar_type() == torch::kInt8 &&
                  scale.scalar_type() == torch::kFloat32,
              "signed A8 production quantization requires BF16 input, int8 output, and FP32 scale");
  TORCH_CHECK(qinput.sizes() == input.sizes() && scale.numel() == input.size(0),
              "signed A8 quantization output dimensions do not match");
  TORCH_CHECK(input.device() == qinput.device() && input.device() == scale.device(),
              "signed A8 quantization tensors must share one device");
  const auto rows = input.size(0);
  const auto columns = input.size(1);
  TORCH_CHECK(columns > 0 && columns <= 16384,
              "signed A8 production quantization supports 1 <= K <= 16384");
  c10::cuda::CUDAGuard guard(input.device());
  const auto* input_pointer = reinterpret_cast<const __nv_bfloat16*>(
      input.data_ptr<at::BFloat16>());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  if (columns <= 2048) {
    quantize_int8_signed_single_read_kernel<2048><<<rows, kThreads, 0, stream>>>(
        input_pointer, qinput.data_ptr<std::int8_t>(), scale.data_ptr<float>(), columns);
  } else if (columns <= 4096) {
    quantize_int8_signed_single_read_kernel<4096><<<rows, kThreads, 0, stream>>>(
        input_pointer, qinput.data_ptr<std::int8_t>(), scale.data_ptr<float>(), columns);
  } else {
    quantize_int8_signed_single_read_kernel<16384><<<rows, kThreads, 0, stream>>>(
        input_pointer, qinput.data_ptr<std::int8_t>(), scale.data_ptr<float>(), columns);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void quantize_int8_dual_int4_out_cuda(
    torch::Tensor input, torch::Tensor low_plane, torch::Tensor high_plane,
    torch::Tensor scale) {
  TORCH_CHECK(
      input.is_cuda() && low_plane.is_cuda() && high_plane.is_cuda() &&
          scale.is_cuda(),
      "dual-plane A8 quantization tensors must be CUDA");
  TORCH_CHECK(
      input.is_contiguous() && low_plane.is_contiguous() &&
          high_plane.is_contiguous() && scale.is_contiguous(),
      "dual-plane A8 quantization tensors must be contiguous");
  TORCH_CHECK(
      input.dim() == 2 && low_plane.dim() == 2 && high_plane.dim() == 2 &&
          scale.dim() == 1,
      "dual-plane A8 quantization expects input [M,K], planes [M,ceil(K/2)], "
      "and scale [M]");
  TORCH_CHECK(
      input.scalar_type() == torch::kBFloat16 &&
          low_plane.scalar_type() == torch::kUInt8 &&
          high_plane.scalar_type() == torch::kUInt8 &&
          scale.scalar_type() == torch::kFloat32,
      "dual-plane A8 quantization requires BF16 input, uint8 planes, and "
      "FP32 scale");
  const auto rows = input.size(0);
  const auto columns = input.size(1);
  const auto packed_columns = (columns + 1) / 2;
  TORCH_CHECK(
      low_plane.size(0) == rows && low_plane.size(1) == packed_columns &&
          high_plane.sizes() == low_plane.sizes() &&
          scale.numel() == rows,
      "dual-plane A8 quantization output dimensions do not match");
  TORCH_CHECK(
      input.device() == low_plane.device() &&
          input.device() == high_plane.device() &&
          input.device() == scale.device(),
      "dual-plane A8 quantization tensors must share one device");
  TORCH_CHECK(
      columns > 0 && columns <= 16384,
      "dual-plane A8 quantization supports 1 <= K <= 16384");

  c10::cuda::CUDAGuard guard(input.device());
  const auto* input_pointer = reinterpret_cast<const __nv_bfloat16*>(
      input.data_ptr<at::BFloat16>());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
#define DYQ_LAUNCH_DUAL_INT4(MaxColumns)                                  \
  quantize_int8_dual_int4_single_read_kernel<MaxColumns>                  \
      <<<rows, kThreads, 0, stream>>>(                                    \
          input_pointer, low_plane.data_ptr<std::uint8_t>(),              \
          high_plane.data_ptr<std::uint8_t>(), scale.data_ptr<float>(),   \
          columns, packed_columns)
  if (columns <= 2048) {
    DYQ_LAUNCH_DUAL_INT4(2048);
  } else if (columns <= 4096) {
    DYQ_LAUNCH_DUAL_INT4(4096);
  } else {
    DYQ_LAUNCH_DUAL_INT4(16384);
  }
#undef DYQ_LAUNCH_DUAL_INT4
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void quantize_pow2_int8_dual_int4_out_cuda(
    torch::Tensor input, torch::Tensor low_plane, torch::Tensor high_plane,
    torch::Tensor scale) {
  TORCH_CHECK(
      input.is_cuda() && low_plane.is_cuda() && high_plane.is_cuda() &&
          scale.is_cuda(),
      "power-of-two dual-plane A8 quantization tensors must be CUDA");
  TORCH_CHECK(
      input.is_contiguous() && low_plane.is_contiguous() &&
          high_plane.is_contiguous() && scale.is_contiguous(),
      "power-of-two dual-plane A8 tensors must be contiguous");
  TORCH_CHECK(
      input.dim() == 2 && low_plane.dim() == 2 && high_plane.dim() == 2 &&
          scale.dim() == 1 && input.scalar_type() == torch::kBFloat16 &&
          low_plane.scalar_type() == torch::kUInt8 &&
          high_plane.scalar_type() == torch::kUInt8 &&
          scale.scalar_type() == torch::kFloat32,
      "power-of-two dual-plane A8 expects BF16 [M,K], uint8 planes, and FP32 scale");
  const auto rows = input.size(0);
  const auto columns = input.size(1);
  const auto packed_columns = (columns + 1) / 2;
  TORCH_CHECK(
      low_plane.size(0) == rows && low_plane.size(1) == packed_columns &&
          high_plane.sizes() == low_plane.sizes() && scale.numel() == rows,
      "power-of-two dual-plane A8 output dimensions do not match");
  TORCH_CHECK(
      input.device() == low_plane.device() &&
          input.device() == high_plane.device() &&
          input.device() == scale.device(),
      "power-of-two dual-plane A8 tensors must share one device");
  TORCH_CHECK(columns > 0 && columns <= 16384,
              "power-of-two dual-plane A8 supports 1 <= K <= 16384");

  c10::cuda::CUDAGuard guard(input.device());
  const auto* input_pointer = reinterpret_cast<const __nv_bfloat16*>(
      input.data_ptr<at::BFloat16>());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
#define DYQ_LAUNCH_POW2_DUAL_INT4(MaxColumns)                            \
  quantize_int8_dual_int4_single_read_kernel<MaxColumns, true>           \
      <<<rows, kThreads, 0, stream>>>(                                   \
          input_pointer, low_plane.data_ptr<std::uint8_t>(),             \
          high_plane.data_ptr<std::uint8_t>(), scale.data_ptr<float>(),  \
          columns, packed_columns)
  if (columns <= 2048) {
    DYQ_LAUNCH_POW2_DUAL_INT4(2048);
  } else if (columns <= 4096) {
    DYQ_LAUNCH_POW2_DUAL_INT4(4096);
  } else {
    DYQ_LAUNCH_POW2_DUAL_INT4(16384);
  }
#undef DYQ_LAUNCH_POW2_DUAL_INT4
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
