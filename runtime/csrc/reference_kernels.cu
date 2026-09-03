#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <tuple>

namespace {

constexpr int kThreads = 256;

__device__ __forceinline__ std::int8_t decode_nibble(std::uint8_t value) {
  value &= 0xF;
  return static_cast<std::int8_t>(value >= 8 ? value - 16 : value);
}

__device__ __forceinline__ std::int8_t decode_two_bits(std::uint8_t value) {
  value &= 0x3;
  return static_cast<std::int8_t>(value >= 2 ? value - 4 : value);
}

__global__ void pack_int2_kernel(const std::int8_t* input, std::uint8_t* output,
                                 std::int64_t rows, std::int64_t logical_k,
                                 std::int64_t packed_k) {
  const std::int64_t index = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::int64_t count = rows * packed_k;
  if (index >= count) return;
  const std::int64_t row = index / packed_k;
  const std::int64_t packed_column = index % packed_k;
  const std::int64_t first = 4 * packed_column;
  std::uint8_t encoded = 0;
#pragma unroll
  for (int lane = 0; lane < 4; ++lane) {
    const std::int64_t column = first + lane;
    const std::int8_t value = column < logical_k ? input[row * logical_k + column] : 0;
    encoded |= (static_cast<std::uint8_t>(value) & 0x3) << (2 * lane);
  }
  output[index] = encoded;
}

__global__ void unpack_int2_kernel(const std::uint8_t* input, std::int8_t* output,
                                   std::int64_t rows, std::int64_t logical_k,
                                   std::int64_t packed_k) {
  const std::int64_t index = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::int64_t count = rows * logical_k;
  if (index >= count) return;
  const std::int64_t row = index / logical_k;
  const std::int64_t column = index % logical_k;
  const std::uint8_t byte = input[row * packed_k + column / 4];
  output[index] = decode_two_bits(byte >> (2 * (column % 4)));
}

__global__ void expand_int2_to_int4_kernel(
    const std::uint8_t* input, std::uint8_t* output,
    std::int64_t rows, std::int64_t logical_k,
    std::int64_t packed2_k, std::int64_t packed4_k) {
  const std::int64_t index = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::int64_t count = rows * packed4_k;
  if (index >= count) return;
  const std::int64_t row = index / packed4_k;
  const std::int64_t pair = index % packed4_k;
  const std::int64_t first = 2 * pair;
  const std::uint8_t source = input[row * packed2_k + first / 4];
  const std::uint8_t low2 = (source >> (2 * (first % 4))) & 0x3;
  std::uint8_t high2 = 0;
  if (first + 1 < logical_k) {
    high2 = (source >> (2 * ((first + 1) % 4))) & 0x3;
  }
  const std::uint8_t low4 = low2 | ((low2 & 0x2) ? 0xC : 0);
  const std::uint8_t high4 = high2 | ((high2 & 0x2) ? 0xC : 0);
  output[index] = low4 | (high4 << 4);
}

__global__ void pack_int4_kernel(const std::int8_t* input, std::uint8_t* output,
                                 std::int64_t rows, std::int64_t logical_k,
                                 std::int64_t packed_k) {
  const std::int64_t index = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::int64_t count = rows * packed_k;
  if (index >= count) return;
  const std::int64_t row = index / packed_k;
  const std::int64_t column = index % packed_k;
  const std::int64_t first = 2 * column;
  const std::int8_t low = input[row * logical_k + first];
  const std::int8_t high = first + 1 < logical_k ? input[row * logical_k + first + 1] : 0;
  output[index] = (static_cast<std::uint8_t>(low) & 0xF) |
                  ((static_cast<std::uint8_t>(high) & 0xF) << 4);
}

__global__ void unpack_int4_kernel(const std::uint8_t* input, std::int8_t* output,
                                   std::int64_t rows, std::int64_t logical_k,
                                   std::int64_t packed_k) {
  const std::int64_t index = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::int64_t count = rows * logical_k;
  if (index >= count) return;
  const std::int64_t row = index / logical_k;
  const std::int64_t column = index % logical_k;
  const std::uint8_t byte = input[row * packed_k + column / 2];
  output[index] = decode_nibble(column % 2 == 0 ? byte : byte >> 4);
}

template <typename scalar_t>
__global__ void row_absmax_kernel(const scalar_t* input, float* scales,
                                  std::int64_t rows, std::int64_t columns,
                                  float qmax) {
  const std::int64_t row = blockIdx.x;
  float local = 0.0f;
  for (std::int64_t column = threadIdx.x; column < columns; column += blockDim.x) {
    local = fmaxf(local, fabsf(static_cast<float>(input[row * columns + column])));
  }
  __shared__ float values[kThreads];
  values[threadIdx.x] = local;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) values[threadIdx.x] = fmaxf(values[threadIdx.x], values[threadIdx.x + stride]);
    __syncthreads();
  }
  // PyTorch's CUDA tensor/scalar division uses the fast scalar reciprocal for
  // this scale expression. Match that one-ULP behavior here, while keeping the
  // subsequent tensor/tensor division precise. Using --use_fast_math globally
  // would also approximate the second division and change rare rounding ties.
  if (threadIdx.x == 0) scales[row] = __fdividef(fmaxf(values[0], 1.0e-8f), qmax);
}

template <typename scalar_t>
__global__ void quantize_rows_kernel(const scalar_t* input, const float* scales,
                                     std::int8_t* output, std::int64_t count,
                                     std::int64_t columns, int qmax) {
  const std::int64_t index = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= count) return;
  const float scaled = static_cast<float>(input[index]) / scales[index / columns];
  output[index] = static_cast<std::int8_t>(max(-qmax, min(qmax, __float2int_rn(scaled))));
}

template <typename scalar_t>
__global__ void quantize_int8_qserve_kernel(
    const scalar_t* input, const float* float_scales,
    std::int8_t* output, __half* half_scales, __half* scaled_sums,
    std::int64_t columns) {
  const std::int64_t row = blockIdx.x;
  const float scale = float_scales[row];
  int local_sum = 0;
  for (std::int64_t column = threadIdx.x; column < columns; column += blockDim.x) {
    const std::int64_t index = row * columns + column;
    const float scaled = static_cast<float>(input[index]) / scale;
    const int quantized = max(-127, min(127, __float2int_rn(scaled)));
    output[index] = static_cast<std::int8_t>(quantized);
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
    half_scales[row] = __float2half_rn(scale);
    scaled_sums[row] = __float2half_rn(static_cast<float>(sums[0]) * scale);
  }
}

template <typename scalar_t>
__global__ void quantize_pack_int4_kernel(
    const scalar_t* input, const float* scales, std::uint8_t* packed,
    std::int64_t columns, std::int64_t packed_columns) {
  const std::int64_t row = blockIdx.x;
  const float scale = scales[row];
  for (std::int64_t packed_column = threadIdx.x; packed_column < packed_columns; packed_column += blockDim.x) {
    const std::int64_t first = 2 * packed_column;
    const float low_value = static_cast<float>(input[row * columns + first]) / scale;
    const int low = max(-7, min(7, __float2int_rn(low_value)));
    int high = 0;
    if (first + 1 < columns) {
      const float high_value = static_cast<float>(input[row * columns + first + 1]) / scale;
      high = max(-7, min(7, __float2int_rn(high_value)));
    }
    packed[row * packed_columns + packed_column] =
        (static_cast<std::uint8_t>(low) & 0xF) |
        ((static_cast<std::uint8_t>(high) & 0xF) << 4);
  }
}

template <typename scalar_t>
__global__ void quantize_pack_int2_kernel(
    const scalar_t* input, const float* scales, std::uint8_t* packed,
    std::int64_t columns, std::int64_t packed_columns) {
  const std::int64_t row = blockIdx.x;
  const float scale = scales[row];
  for (std::int64_t packed_column = threadIdx.x;
       packed_column < packed_columns; packed_column += blockDim.x) {
    const std::int64_t first = 4 * packed_column;
    std::uint8_t encoded = 0;
#pragma unroll
    for (int lane = 0; lane < 4; ++lane) {
      const std::int64_t column = first + lane;
      int quantized = 0;
      if (column < columns) {
        const float value = static_cast<float>(input[row * columns + column]) / scale;
        quantized = max(-1, min(1, __float2int_rn(value)));
      }
      encoded |= (static_cast<std::uint8_t>(quantized) & 0x3) << (2 * lane);
    }
    packed[row * packed_columns + packed_column] = encoded;
  }
}

template <typename output_t>
__global__ void w4a_int_reference_kernel(
    const std::int8_t* input, const float* input_scale,
    const std::uint8_t* weight, const float* weight_scale,
    output_t* output, std::int64_t m, std::int64_t n,
    std::int64_t k, std::int64_t packed_k) {
  const std::int64_t index = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= m * n) return;
  const std::int64_t row = index / n;
  const std::int64_t column = index % n;
  std::int32_t accumulator = 0;
  for (std::int64_t inner = 0; inner < k; ++inner) {
    const std::uint8_t byte = weight[column * packed_k + inner / 2];
    const std::int8_t w = decode_nibble(inner % 2 == 0 ? byte : byte >> 4);
    accumulator += static_cast<std::int32_t>(input[row * k + inner]) * static_cast<std::int32_t>(w);
  }
  output[index] = static_cast<output_t>(static_cast<float>(accumulator) * input_scale[row] * weight_scale[column]);
}

template <typename input_t, typename output_t>
__global__ void w4a16_reference_kernel(
    const input_t* input, const std::uint8_t* weight,
    const float* weight_scale, output_t* output,
    std::int64_t m, std::int64_t n, std::int64_t k,
    std::int64_t packed_k) {
  const std::int64_t index = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= m * n) return;
  const std::int64_t row = index / n;
  const std::int64_t column = index % n;
  float accumulator = 0.0f;
  for (std::int64_t inner = 0; inner < k; ++inner) {
    const std::uint8_t byte = weight[column * packed_k + inner / 2];
    const std::int8_t w = decode_nibble(inner % 2 == 0 ? byte : byte >> 4);
    accumulator += static_cast<float>(input[row * k + inner]) * static_cast<float>(w);
  }
  output[index] = static_cast<output_t>(accumulator * weight_scale[column]);
}

template <typename output_t>
__global__ void dequantize_int32_kernel(
    const std::int32_t* accumulator, const float* input_scale,
    const float* weight_scale, output_t* output,
    std::int64_t m, std::int64_t n) {
  const std::int64_t index = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= m * n) return;
  const std::int64_t row = index / n;
  const std::int64_t column = index % n;
  output[index] = static_cast<output_t>(
      static_cast<float>(accumulator[index]) * input_scale[row] * weight_scale[column]);
}

void check_cuda_matrix(const torch::Tensor& tensor, const char* name) {
  TORCH_CHECK(tensor.is_cuda(), name, " must be CUDA");
  TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
  TORCH_CHECK(tensor.dim() == 2, name, " must be rank 2");
}

}  // namespace

torch::Tensor pack_int4_cuda(torch::Tensor values) {
  check_cuda_matrix(values, "values");
  TORCH_CHECK(values.scalar_type() == torch::kInt8, "values must be int8");
  c10::cuda::CUDAGuard guard(values.device());
  const auto rows = values.size(0);
  const auto logical_k = values.size(1);
  const auto packed_k = (logical_k + 1) / 2;
  auto output = torch::empty({rows, packed_k}, values.options().dtype(torch::kUInt8));
  const auto count = rows * packed_k;
  pack_int4_kernel<<<(count + kThreads - 1) / kThreads, kThreads, 0,
      c10::cuda::getCurrentCUDAStream()>>>(values.data_ptr<std::int8_t>(), output.data_ptr<std::uint8_t>(), rows, logical_k, packed_k);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}

torch::Tensor pack_int2_cuda(torch::Tensor values) {
  check_cuda_matrix(values, "values");
  TORCH_CHECK(values.scalar_type() == torch::kInt8, "values must be int8");
  if (values.numel()) {
    TORCH_CHECK(values.min().item<std::int8_t>() >= -1 &&
                    values.max().item<std::int8_t>() <= 1,
                "A2 values must lie in [-1, 1]");
  }
  c10::cuda::CUDAGuard guard(values.device());
  const auto rows = values.size(0);
  const auto logical_k = values.size(1);
  const auto packed_k = (logical_k + 3) / 4;
  auto output = torch::empty({rows, packed_k}, values.options().dtype(torch::kUInt8));
  const auto count = rows * packed_k;
  pack_int2_kernel<<<(count + kThreads - 1) / kThreads, kThreads, 0,
      c10::cuda::getCurrentCUDAStream()>>>(values.data_ptr<std::int8_t>(),
                                           output.data_ptr<std::uint8_t>(),
                                           rows, logical_k, packed_k);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}

torch::Tensor unpack_int2_cuda(torch::Tensor packed, std::int64_t logical_k) {
  check_cuda_matrix(packed, "packed");
  TORCH_CHECK(packed.scalar_type() == torch::kUInt8, "packed must be uint8");
  TORCH_CHECK(logical_k >= 0 && logical_k <= packed.size(1) * 4, "invalid logical_k");
  c10::cuda::CUDAGuard guard(packed.device());
  const auto rows = packed.size(0);
  auto output = torch::empty({rows, logical_k}, packed.options().dtype(torch::kInt8));
  const auto count = rows * logical_k;
  unpack_int2_kernel<<<(count + kThreads - 1) / kThreads, kThreads, 0,
      c10::cuda::getCurrentCUDAStream()>>>(packed.data_ptr<std::uint8_t>(),
                                           output.data_ptr<std::int8_t>(),
                                           rows, logical_k, packed.size(1));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}

void expand_int2_to_int4_out_cuda(torch::Tensor packed2,
                                  torch::Tensor packed4,
                                  std::int64_t logical_k) {
  check_cuda_matrix(packed2, "packed2");
  check_cuda_matrix(packed4, "packed4");
  TORCH_CHECK(packed2.scalar_type() == torch::kUInt8 &&
                  packed4.scalar_type() == torch::kUInt8,
              "A2/A4 packed tensors must be uint8");
  TORCH_CHECK(packed2.device() == packed4.device(), "A2/A4 tensors must share a device");
  TORCH_CHECK(packed2.size(1) == (logical_k + 3) / 4 &&
                  packed4.size(0) == packed2.size(0) &&
                  packed4.size(1) == (logical_k + 1) / 2,
              "A2 to A4 expansion shape mismatch");
  c10::cuda::CUDAGuard guard(packed2.device());
  const auto count = packed4.numel();
  expand_int2_to_int4_kernel<<<(count + kThreads - 1) / kThreads, kThreads, 0,
      c10::cuda::getCurrentCUDAStream()>>>(
          packed2.data_ptr<std::uint8_t>(), packed4.data_ptr<std::uint8_t>(),
          packed2.size(0), logical_k, packed2.size(1), packed4.size(1));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor unpack_int4_cuda(torch::Tensor packed, std::int64_t logical_k) {
  check_cuda_matrix(packed, "packed");
  TORCH_CHECK(packed.scalar_type() == torch::kUInt8, "packed must be uint8");
  TORCH_CHECK(logical_k >= 0 && logical_k <= packed.size(1) * 2, "invalid logical_k");
  c10::cuda::CUDAGuard guard(packed.device());
  const auto rows = packed.size(0);
  auto output = torch::empty({rows, logical_k}, packed.options().dtype(torch::kInt8));
  const auto count = rows * logical_k;
  unpack_int4_kernel<<<(count + kThreads - 1) / kThreads, kThreads, 0,
      c10::cuda::getCurrentCUDAStream()>>>(packed.data_ptr<std::uint8_t>(), output.data_ptr<std::int8_t>(), rows, logical_k, packed.size(1));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}

std::tuple<torch::Tensor, torch::Tensor> quantize_activation_cuda(torch::Tensor input, std::int64_t bits) {
  check_cuda_matrix(input, "input");
  TORCH_CHECK(bits == 4 || bits == 8, "bits must be 4 or 8");
  TORCH_CHECK(input.scalar_type() == torch::kFloat16 || input.scalar_type() == torch::kBFloat16 || input.scalar_type() == torch::kFloat32,
              "input must be fp16, bf16, or fp32");
  c10::cuda::CUDAGuard guard(input.device());
  const auto rows = input.size(0);
  const auto columns = input.size(1);
  const int qmax = (1 << (bits - 1)) - 1;
  auto scales = torch::empty({rows}, input.options().dtype(torch::kFloat32));
  auto output = torch::empty_like(input, input.options().dtype(torch::kInt8));
  AT_DISPATCH_FLOATING_TYPES_AND2(torch::kHalf, torch::kBFloat16, input.scalar_type(), "dyq_quantize_activation", [&] {
    row_absmax_kernel<scalar_t><<<rows, kThreads, 0, c10::cuda::getCurrentCUDAStream()>>>(input.data_ptr<scalar_t>(), scales.data_ptr<float>(), rows, columns, static_cast<float>(qmax));
    const auto count = rows * columns;
    quantize_rows_kernel<scalar_t><<<(count + kThreads - 1) / kThreads, kThreads, 0, c10::cuda::getCurrentCUDAStream()>>>(input.data_ptr<scalar_t>(), scales.data_ptr<float>(), output.data_ptr<std::int8_t>(), count, columns, qmax);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {output, scales};
}

void quantize_int8_qserve_out_cuda(torch::Tensor input,
                                   torch::Tensor qinput,
                                   torch::Tensor float_scale_workspace,
                                   torch::Tensor half_scale,
                                   torch::Tensor scaled_sum) {
  check_cuda_matrix(input, "input");
  check_cuda_matrix(qinput, "qinput");
  TORCH_CHECK(input.scalar_type() == torch::kFloat16 || input.scalar_type() == torch::kBFloat16 || input.scalar_type() == torch::kFloat32,
              "input must be fp16, bf16, or fp32");
  TORCH_CHECK(qinput.scalar_type() == torch::kInt8 && qinput.sizes() == input.sizes(),
              "qinput must be int8 with the same shape as input");
  TORCH_CHECK(float_scale_workspace.is_cuda() && half_scale.is_cuda() && scaled_sum.is_cuda(),
              "A8 scale buffers must be CUDA");
  TORCH_CHECK(float_scale_workspace.device() == input.device() && half_scale.device() == input.device() &&
                  scaled_sum.device() == input.device() && qinput.device() == input.device(),
              "all A8 tensors must be on the same device");
  TORCH_CHECK(float_scale_workspace.is_contiguous() && half_scale.is_contiguous() && scaled_sum.is_contiguous(),
              "A8 scale buffers must be contiguous");
  TORCH_CHECK(float_scale_workspace.scalar_type() == torch::kFloat32 &&
                  half_scale.scalar_type() == torch::kFloat16 && scaled_sum.scalar_type() == torch::kFloat16,
              "A8 workspace must be float32 and QServe scale/sum must be float16");
  TORCH_CHECK(float_scale_workspace.numel() == input.size(0) && half_scale.numel() == input.size(0) &&
                  scaled_sum.numel() == input.size(0),
              "A8 scale buffer shape mismatch");
  c10::cuda::CUDAGuard guard(input.device());
  const auto rows = input.size(0);
  const auto columns = input.size(1);
  AT_DISPATCH_FLOATING_TYPES_AND2(torch::kHalf, torch::kBFloat16, input.scalar_type(), "dyq_quantize_int8_qserve_out", [&] {
    row_absmax_kernel<scalar_t><<<rows, kThreads, 0, c10::cuda::getCurrentCUDAStream()>>>(
        input.data_ptr<scalar_t>(), float_scale_workspace.data_ptr<float>(), rows, columns, 127.0f);
    quantize_int8_qserve_kernel<scalar_t><<<rows, kThreads, 0, c10::cuda::getCurrentCUDAStream()>>>(
        input.data_ptr<scalar_t>(), float_scale_workspace.data_ptr<float>(), qinput.data_ptr<std::int8_t>(),
        reinterpret_cast<__half*>(half_scale.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(scaled_sum.data_ptr<at::Half>()), columns);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void quantize_pack_int4_out_cuda(torch::Tensor input,
                                 torch::Tensor packed,
                                 torch::Tensor scales) {
  check_cuda_matrix(input, "input");
  TORCH_CHECK(input.scalar_type() == torch::kFloat16 || input.scalar_type() == torch::kBFloat16 || input.scalar_type() == torch::kFloat32,
              "input must be fp16, bf16, or fp32");
  const auto rows = input.size(0);
  const auto columns = input.size(1);
  const auto packed_columns = (columns + 1) / 2;
  TORCH_CHECK(packed.is_cuda() && scales.is_cuda(), "packed output and scales must be CUDA");
  TORCH_CHECK(packed.device() == input.device() && scales.device() == input.device(),
              "all quantization tensors must be on the same device");
  TORCH_CHECK(packed.is_contiguous() && scales.is_contiguous(), "packed output and scales must be contiguous");
  TORCH_CHECK(packed.scalar_type() == torch::kUInt8 && scales.scalar_type() == torch::kFloat32,
              "packed output must be uint8 and scales must be float32");
  TORCH_CHECK(packed.dim() == 2 && packed.size(0) == rows && packed.size(1) == packed_columns,
              "packed output shape mismatch");
  TORCH_CHECK(scales.dim() == 1 && scales.numel() == rows, "scale output shape mismatch");
  c10::cuda::CUDAGuard guard(input.device());
  AT_DISPATCH_FLOATING_TYPES_AND2(torch::kHalf, torch::kBFloat16, input.scalar_type(), "dyq_quantize_pack_int4", [&] {
    row_absmax_kernel<scalar_t><<<rows, kThreads, 0, c10::cuda::getCurrentCUDAStream()>>>(input.data_ptr<scalar_t>(), scales.data_ptr<float>(), rows, columns, 7.0f);
    quantize_pack_int4_kernel<scalar_t><<<rows, kThreads, 0, c10::cuda::getCurrentCUDAStream()>>>(input.data_ptr<scalar_t>(), scales.data_ptr<float>(), packed.data_ptr<std::uint8_t>(), columns, packed_columns);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::tuple<torch::Tensor, torch::Tensor> quantize_pack_int4_cuda(torch::Tensor input) {
  check_cuda_matrix(input, "input");
  const auto rows = input.size(0);
  const auto packed_columns = (input.size(1) + 1) / 2;
  auto scales = torch::empty({rows}, input.options().dtype(torch::kFloat32));
  auto packed = torch::empty({rows, packed_columns}, input.options().dtype(torch::kUInt8));
  quantize_pack_int4_out_cuda(input, packed, scales);
  return {packed, scales};
}

void quantize_pack_int2_out_cuda(torch::Tensor input,
                                 torch::Tensor packed,
                                 torch::Tensor scales) {
  check_cuda_matrix(input, "input");
  TORCH_CHECK(input.scalar_type() == torch::kFloat16 ||
                  input.scalar_type() == torch::kBFloat16 ||
                  input.scalar_type() == torch::kFloat32,
              "input must be fp16, bf16, or fp32");
  const auto rows = input.size(0);
  const auto columns = input.size(1);
  const auto packed_columns = (columns + 3) / 4;
  TORCH_CHECK(packed.is_cuda() && scales.is_cuda(),
              "packed output and scales must be CUDA");
  TORCH_CHECK(packed.device() == input.device() && scales.device() == input.device(),
              "all quantization tensors must be on the same device");
  TORCH_CHECK(packed.is_contiguous() && scales.is_contiguous(),
              "packed output and scales must be contiguous");
  TORCH_CHECK(packed.scalar_type() == torch::kUInt8 &&
                  scales.scalar_type() == torch::kFloat32,
              "packed output must be uint8 and scales must be float32");
  TORCH_CHECK(packed.dim() == 2 && packed.size(0) == rows &&
                  packed.size(1) == packed_columns,
              "packed A2 output shape mismatch");
  TORCH_CHECK(scales.dim() == 1 && scales.numel() == rows,
              "A2 scale output shape mismatch");
  c10::cuda::CUDAGuard guard(input.device());
  AT_DISPATCH_FLOATING_TYPES_AND2(
      torch::kHalf, torch::kBFloat16, input.scalar_type(),
      "dyq_quantize_pack_int2", [&] {
        row_absmax_kernel<scalar_t><<<rows, kThreads, 0,
            c10::cuda::getCurrentCUDAStream()>>>(
                input.data_ptr<scalar_t>(), scales.data_ptr<float>(), rows,
                columns, 1.0f);
        quantize_pack_int2_kernel<scalar_t><<<rows, kThreads, 0,
            c10::cuda::getCurrentCUDAStream()>>>(
                input.data_ptr<scalar_t>(), scales.data_ptr<float>(),
                packed.data_ptr<std::uint8_t>(), columns, packed_columns);
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::tuple<torch::Tensor, torch::Tensor> quantize_pack_int2_cuda(
    torch::Tensor input) {
  check_cuda_matrix(input, "input");
  const auto rows = input.size(0);
  const auto packed_columns = (input.size(1) + 3) / 4;
  auto scales = torch::empty({rows}, input.options().dtype(torch::kFloat32));
  auto packed = torch::empty(
      {rows, packed_columns}, input.options().dtype(torch::kUInt8));
  quantize_pack_int2_out_cuda(input, packed, scales);
  return {packed, scales};
}

torch::Tensor w4a_int_linear_cuda(torch::Tensor qinput, torch::Tensor input_scale,
                                  torch::Tensor packed_weight, torch::Tensor weight_scale,
                                  std::int64_t logical_k, c10::ScalarType output_dtype) {
  check_cuda_matrix(qinput, "qinput");
  check_cuda_matrix(packed_weight, "packed_weight");
  TORCH_CHECK(qinput.scalar_type() == torch::kInt8, "qinput must be int8");
  TORCH_CHECK(packed_weight.scalar_type() == torch::kUInt8, "packed_weight must be uint8");
  TORCH_CHECK(input_scale.scalar_type() == torch::kFloat32 && weight_scale.scalar_type() == torch::kFloat32,
              "scales must be float32");
  TORCH_CHECK(qinput.size(1) == logical_k, "K mismatch");
  TORCH_CHECK(output_dtype == torch::kFloat16 || output_dtype == torch::kBFloat16 || output_dtype == torch::kFloat32,
              "output dtype must be fp16, bf16, or fp32");
  c10::cuda::CUDAGuard guard(qinput.device());
  const auto m = qinput.size(0);
  const auto n = packed_weight.size(0);
  auto output = torch::empty({m, n}, qinput.options().dtype(output_dtype));
  const auto count = m * n;
  AT_DISPATCH_FLOATING_TYPES_AND2(torch::kHalf, torch::kBFloat16, output_dtype, "dyq_w4a_int_reference", [&] {
    w4a_int_reference_kernel<scalar_t><<<(count + kThreads - 1) / kThreads, kThreads, 0,
        c10::cuda::getCurrentCUDAStream()>>>(qinput.data_ptr<std::int8_t>(), input_scale.data_ptr<float>(), packed_weight.data_ptr<std::uint8_t>(), weight_scale.data_ptr<float>(), output.data_ptr<scalar_t>(), m, n, logical_k, packed_weight.size(1));
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}

torch::Tensor w4a16_linear_cuda(torch::Tensor input, torch::Tensor packed_weight,
                                torch::Tensor weight_scale, std::int64_t logical_k) {
  check_cuda_matrix(input, "input");
  check_cuda_matrix(packed_weight, "packed_weight");
  TORCH_CHECK(input.size(1) == logical_k, "K mismatch");
  TORCH_CHECK(weight_scale.scalar_type() == torch::kFloat32, "weight_scale must be float32");
  TORCH_CHECK(input.scalar_type() == torch::kFloat16 || input.scalar_type() == torch::kBFloat16 || input.scalar_type() == torch::kFloat32,
              "input must be fp16, bf16, or fp32");
  c10::cuda::CUDAGuard guard(input.device());
  const auto m = input.size(0);
  const auto n = packed_weight.size(0);
  auto output = torch::empty({m, n}, input.options());
  const auto count = m * n;
  AT_DISPATCH_FLOATING_TYPES_AND2(torch::kHalf, torch::kBFloat16, input.scalar_type(), "dyq_w4a16_reference", [&] {
    w4a16_reference_kernel<scalar_t, scalar_t><<<(count + kThreads - 1) / kThreads, kThreads, 0,
        c10::cuda::getCurrentCUDAStream()>>>(input.data_ptr<scalar_t>(), packed_weight.data_ptr<std::uint8_t>(), weight_scale.data_ptr<float>(), output.data_ptr<scalar_t>(), m, n, logical_k, packed_weight.size(1));
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}

torch::Tensor dequantize_int32_cuda(torch::Tensor accumulator,
                                    torch::Tensor input_scale,
                                    torch::Tensor weight_scale,
                                    c10::ScalarType output_dtype) {
  check_cuda_matrix(accumulator, "accumulator");
  TORCH_CHECK(accumulator.scalar_type() == torch::kInt32, "accumulator must be int32");
  TORCH_CHECK(input_scale.is_cuda() && weight_scale.is_cuda(), "scales must be CUDA");
  TORCH_CHECK(input_scale.is_contiguous() && weight_scale.is_contiguous(), "scales must be contiguous");
  TORCH_CHECK(input_scale.scalar_type() == torch::kFloat32 && weight_scale.scalar_type() == torch::kFloat32,
              "scales must be float32");
  TORCH_CHECK(input_scale.numel() == accumulator.size(0), "input scale size mismatch");
  TORCH_CHECK(weight_scale.numel() == accumulator.size(1), "weight scale size mismatch");
  TORCH_CHECK(output_dtype == torch::kFloat16 || output_dtype == torch::kBFloat16 || output_dtype == torch::kFloat32,
              "output dtype must be fp16, bf16, or fp32");
  c10::cuda::CUDAGuard guard(accumulator.device());
  auto output = torch::empty(accumulator.sizes(), accumulator.options().dtype(output_dtype));
  const auto count = accumulator.numel();
  AT_DISPATCH_FLOATING_TYPES_AND2(torch::kHalf, torch::kBFloat16, output_dtype, "dyq_dequantize_int32", [&] {
    dequantize_int32_kernel<scalar_t><<<(count + kThreads - 1) / kThreads, kThreads, 0,
        c10::cuda::getCurrentCUDAStream()>>>(accumulator.data_ptr<std::int32_t>(), input_scale.data_ptr<float>(), weight_scale.data_ptr<float>(), output.data_ptr<scalar_t>(), accumulator.size(0), accumulator.size(1));
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}
