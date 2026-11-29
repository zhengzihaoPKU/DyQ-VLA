#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <algorithm>
#include <cstdint>

namespace {

__global__ void libero_images_u8_hwc_to_f32_chw_kernel(
    const std::uint8_t* input, const float* normalization_lut, float* output,
    std::int64_t views, std::int64_t height, std::int64_t width,
    std::int64_t output_stride_view, std::int64_t output_stride_channel,
    std::int64_t output_stride_height, std::int64_t output_stride_width) {
  const std::int64_t pixels = views * height * width;
  for (std::int64_t pixel = blockIdx.x * blockDim.x + threadIdx.x;
       pixel < pixels; pixel += blockDim.x * gridDim.x) {
    const std::int64_t view = pixel / (height * width);
    const std::int64_t spatial = pixel - view * height * width;
    const std::int64_t row = spatial / width;
    const std::int64_t column = spatial - row * width;
    const std::int64_t source = pixel * 3;
#pragma unroll
    for (int channel = 0; channel < 3; ++channel) {
      const std::int64_t destination =
          view * output_stride_view +
          channel * output_stride_channel +
          row * output_stride_height +
          column * output_stride_width;
      output[destination] =
          normalization_lut[input[source + channel]];
    }
  }
}

__device__ __forceinline__ void pillow_bilinear_256_to_224_coefficients(
    int output_index, int& source_start, int& count,
    int& coefficient0, int& coefficient1, int& coefficient2) {
  coefficient2 = 0;
  if (output_index == 0) {
    source_start = 0;
    count = 2;
    coefficient0 = 3495253;
    coefficient1 = 699051;
    return;
  }
  if (output_index == 223) {
    source_start = 254;
    count = 2;
    coefficient0 = 699051;
    coefficient1 = 3495253;
    return;
  }
  source_start = (16 * output_index - 1) / 14;
  switch (output_index % 7) {
    case 0:
      count = 3;
      coefficient0 = 220753;
      coefficient1 = 3311293;
      coefficient2 = 662259;
      break;
    case 1:
      count = 2;
      coefficient0 = 3029220;
      coefficient1 = 1165084;
      break;
    case 2:
      count = 2;
      coefficient0 = 2563186;
      coefficient1 = 1631118;
      break;
    case 3:
      count = 2;
      coefficient0 = 2097152;
      coefficient1 = 2097152;
      break;
    case 4:
      count = 2;
      coefficient0 = 1631118;
      coefficient1 = 2563186;
      break;
    case 5:
      count = 2;
      coefficient0 = 1165084;
      coefficient1 = 3029220;
      break;
    default:
      count = 3;
      coefficient0 = 662259;
      coefficient1 = 3311293;
      coefficient2 = 220753;
      break;
  }
}

__device__ __forceinline__ int pillow_u8_round(int accumulator) {
  return max(0, min(255, accumulator >> 22));
}

__global__ void libero_raw_images_pillow_exact_to_f32_chw_kernel(
    const std::uint8_t* input, const float* normalization_lut, float* output,
    std::int64_t output_stride_view, std::int64_t output_stride_channel,
    std::int64_t output_stride_height, std::int64_t output_stride_width) {
  constexpr int kInputSize = 256;
  constexpr int kOutputSize = 224;
  constexpr int kChannels = 3;
  constexpr int kViews = 2;
  constexpr int kRounding = 1 << 21;
  constexpr int kPixels = kViews * kOutputSize * kOutputSize;

  for (int pixel = blockIdx.x * blockDim.x + threadIdx.x;
       pixel < kPixels; pixel += blockDim.x * gridDim.x) {
    const int view = pixel / (kOutputSize * kOutputSize);
    const int spatial = pixel - view * kOutputSize * kOutputSize;
    const int output_y = spatial / kOutputSize;
    const int output_x = spatial - output_y * kOutputSize;

    int x_start, x_count, x_coefficient0, x_coefficient1, x_coefficient2;
    int y_start, y_count, y_coefficient0, y_coefficient1, y_coefficient2;
    pillow_bilinear_256_to_224_coefficients(
        output_x, x_start, x_count,
        x_coefficient0, x_coefficient1, x_coefficient2);
    pillow_bilinear_256_to_224_coefficients(
        output_y, y_start, y_count,
        y_coefficient0, y_coefficient1, y_coefficient2);
    const int x_coefficients[3] = {
        x_coefficient0, x_coefficient1, x_coefficient2};
    const int y_coefficients[3] = {
        y_coefficient0, y_coefficient1, y_coefficient2};

#pragma unroll
    for (int channel = 0; channel < kChannels; ++channel) {
      int vertical_accumulator = kRounding;
#pragma unroll
      for (int y_tap = 0; y_tap < 3; ++y_tap) {
        if (y_tap >= y_count) {
          break;
        }
        const int rotated_y = y_start + y_tap;
        const int source_y = kInputSize - 1 - rotated_y;
        int horizontal_accumulator = kRounding;
#pragma unroll
        for (int x_tap = 0; x_tap < 3; ++x_tap) {
          if (x_tap >= x_count) {
            break;
          }
          const int rotated_x = x_start + x_tap;
          const int source_x = kInputSize - 1 - rotated_x;
          const int source =
              ((view * kInputSize + source_y) * kInputSize + source_x) *
                  kChannels +
              channel;
          horizontal_accumulator +=
              static_cast<int>(input[source]) * x_coefficients[x_tap];
        }
        vertical_accumulator +=
            pillow_u8_round(horizontal_accumulator) * y_coefficients[y_tap];
      }
      const int value = pillow_u8_round(vertical_accumulator);
      const std::int64_t destination =
          view * output_stride_view +
          channel * output_stride_channel +
          output_y * output_stride_height +
          output_x * output_stride_width;
      output[destination] = normalization_lut[value];
    }
  }
}

__global__ void libero_raw_images_pillow_exact_horizontal_kernel(
    const std::uint8_t* input, std::uint8_t* horizontal) {
  constexpr int kInputSize = 256;
  constexpr int kOutputSize = 224;
  constexpr int kChannels = 3;
  constexpr int kViews = 2;
  constexpr int kRounding = 1 << 21;
  constexpr int kPixels = kViews * kInputSize * kOutputSize;

  for (int pixel = blockIdx.x * blockDim.x + threadIdx.x;
       pixel < kPixels; pixel += blockDim.x * gridDim.x) {
    const int view = pixel / (kInputSize * kOutputSize);
    const int spatial = pixel - view * kInputSize * kOutputSize;
    const int rotated_y = spatial / kOutputSize;
    const int output_x = spatial - rotated_y * kOutputSize;
    const int source_y = kInputSize - 1 - rotated_y;
    int x_start, x_count, coefficient0, coefficient1, coefficient2;
    pillow_bilinear_256_to_224_coefficients(
        output_x, x_start, x_count,
        coefficient0, coefficient1, coefficient2);
    const int coefficients[3] = {
        coefficient0, coefficient1, coefficient2};
#pragma unroll
    for (int channel = 0; channel < kChannels; ++channel) {
      int accumulator = kRounding;
#pragma unroll
      for (int tap = 0; tap < 3; ++tap) {
        if (tap >= x_count) {
          break;
        }
        const int source_x = kInputSize - 1 - (x_start + tap);
        const int source =
            ((view * kInputSize + source_y) * kInputSize + source_x) *
                kChannels +
            channel;
        accumulator +=
            static_cast<int>(input[source]) * coefficients[tap];
      }
      const int destination =
          ((view * kInputSize + rotated_y) * kOutputSize + output_x) *
              kChannels +
          channel;
      horizontal[destination] =
          static_cast<std::uint8_t>(pillow_u8_round(accumulator));
    }
  }
}

__global__ void libero_raw_images_pillow_exact_vertical_to_f32_chw_kernel(
    const std::uint8_t* horizontal, const float* normalization_lut,
    float* output, std::int64_t output_stride_view,
    std::int64_t output_stride_channel,
    std::int64_t output_stride_height,
    std::int64_t output_stride_width) {
  constexpr int kInputSize = 256;
  constexpr int kOutputSize = 224;
  constexpr int kChannels = 3;
  constexpr int kViews = 2;
  constexpr int kRounding = 1 << 21;
  constexpr int kPixels = kViews * kOutputSize * kOutputSize;

  for (int pixel = blockIdx.x * blockDim.x + threadIdx.x;
       pixel < kPixels; pixel += blockDim.x * gridDim.x) {
    const int view = pixel / (kOutputSize * kOutputSize);
    const int spatial = pixel - view * kOutputSize * kOutputSize;
    const int output_y = spatial / kOutputSize;
    const int output_x = spatial - output_y * kOutputSize;
    int y_start, y_count, coefficient0, coefficient1, coefficient2;
    pillow_bilinear_256_to_224_coefficients(
        output_y, y_start, y_count,
        coefficient0, coefficient1, coefficient2);
    const int coefficients[3] = {
        coefficient0, coefficient1, coefficient2};
#pragma unroll
    for (int channel = 0; channel < kChannels; ++channel) {
      int accumulator = kRounding;
#pragma unroll
      for (int tap = 0; tap < 3; ++tap) {
        if (tap >= y_count) {
          break;
        }
        const int source =
            ((view * kInputSize + y_start + tap) * kOutputSize + output_x) *
                kChannels +
            channel;
        accumulator +=
            static_cast<int>(horizontal[source]) * coefficients[tap];
      }
      const int value = pillow_u8_round(accumulator);
      const std::int64_t destination =
          view * output_stride_view +
          channel * output_stride_channel +
          output_y * output_stride_height +
          output_x * output_stride_width;
      output[destination] = normalization_lut[value];
    }
  }
}

}  // namespace

void libero_images_u8_hwc_to_f32_chw_out_cuda(
    torch::Tensor input, torch::Tensor normalization_lut, torch::Tensor output) {
  TORCH_CHECK(input.is_cuda() && normalization_lut.is_cuda() && output.is_cuda(),
              "LIBERO preprocessing tensors must be CUDA");
  TORCH_CHECK(input.scalar_type() == torch::kUInt8,
              "LIBERO input images must be uint8");
  TORCH_CHECK(normalization_lut.scalar_type() == torch::kFloat32 &&
                  output.scalar_type() == torch::kFloat32,
              "LIBERO normalized images must be float32");
  TORCH_CHECK(input.is_contiguous() && normalization_lut.is_contiguous(),
              "LIBERO preprocessing input and LUT must be contiguous");
  TORCH_CHECK(
      output.is_contiguous() ||
          output.is_contiguous(torch::MemoryFormat::ChannelsLast),
      "LIBERO preprocessing output must be contiguous NCHW or channels-last");
  TORCH_CHECK(input.dim() == 4 && input.size(3) == 3,
              "LIBERO input must be [views,height,width,3]");
  TORCH_CHECK(output.dim() == 4 &&
                  output.size(0) == input.size(0) &&
                  output.size(1) == 3 &&
                  output.size(2) == input.size(1) &&
                  output.size(3) == input.size(2),
              "LIBERO output must be [views,3,height,width]");
  TORCH_CHECK(normalization_lut.dim() == 1 && normalization_lut.numel() == 256,
              "LIBERO normalization LUT must contain 256 FP32 values");
  TORCH_CHECK(input.device() == normalization_lut.device() &&
                  input.device() == output.device(),
              "LIBERO preprocessing tensors must share one device");

  c10::cuda::CUDAGuard guard(input.device());
  constexpr int kThreads = 256;
  const std::int64_t pixels = input.size(0) * input.size(1) * input.size(2);
  const int blocks = static_cast<int>(
      std::min<std::int64_t>((pixels + kThreads - 1) / kThreads, 1024));
  libero_images_u8_hwc_to_f32_chw_kernel<<<
      blocks, kThreads, 0,
      c10::cuda::getCurrentCUDAStream(input.get_device())>>>(
      input.data_ptr<std::uint8_t>(), normalization_lut.data_ptr<float>(),
      output.data_ptr<float>(),
      input.size(0), input.size(1), input.size(2),
      output.stride(0), output.stride(1), output.stride(2), output.stride(3));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void libero_raw_images_pillow_exact_to_f32_chw_out_cuda(
    torch::Tensor input, torch::Tensor normalization_lut,
    torch::Tensor output) {
  TORCH_CHECK(input.is_cuda() && normalization_lut.is_cuda() && output.is_cuda(),
              "LIBERO raw preprocessing tensors must be CUDA");
  TORCH_CHECK(input.scalar_type() == torch::kUInt8,
              "LIBERO raw input images must be uint8");
  TORCH_CHECK(normalization_lut.scalar_type() == torch::kFloat32 &&
                  output.scalar_type() == torch::kFloat32,
              "LIBERO raw normalized images must be float32");
  TORCH_CHECK(input.is_contiguous() && normalization_lut.is_contiguous(),
              "LIBERO raw preprocessing input and LUT must be contiguous");
  TORCH_CHECK(
      output.is_contiguous() ||
          output.is_contiguous(torch::MemoryFormat::ChannelsLast),
      "LIBERO raw preprocessing output must be contiguous");
  TORCH_CHECK(
      input.dim() == 4 && input.size(0) == 2 && input.size(1) == 256 &&
          input.size(2) == 256 && input.size(3) == 3,
      "LIBERO raw input must be [2,256,256,3]");
  TORCH_CHECK(
      output.dim() == 4 && output.size(0) == 2 && output.size(1) == 3 &&
          output.size(2) == 224 && output.size(3) == 224,
      "LIBERO raw output must be [2,3,224,224]");
  TORCH_CHECK(normalization_lut.dim() == 1 && normalization_lut.numel() == 256,
              "LIBERO normalization LUT must contain 256 FP32 values");
  TORCH_CHECK(input.device() == normalization_lut.device() &&
                  input.device() == output.device(),
              "LIBERO raw preprocessing tensors must share one device");

  c10::cuda::CUDAGuard guard(input.device());
  constexpr int kThreads = 256;
  constexpr int kPixels = 2 * 224 * 224;
  constexpr int kBlocks = (kPixels + kThreads - 1) / kThreads;
  libero_raw_images_pillow_exact_to_f32_chw_kernel<<<
      kBlocks, kThreads, 0,
      c10::cuda::getCurrentCUDAStream(input.get_device())>>>(
      input.data_ptr<std::uint8_t>(), normalization_lut.data_ptr<float>(),
      output.data_ptr<float>(),
      output.stride(0), output.stride(1), output.stride(2), output.stride(3));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void libero_raw_images_pillow_exact_separable_to_f32_chw_out_cuda(
    torch::Tensor input, torch::Tensor normalization_lut,
    torch::Tensor horizontal, torch::Tensor output) {
  TORCH_CHECK(
      input.is_cuda() && normalization_lut.is_cuda() &&
          horizontal.is_cuda() && output.is_cuda(),
      "LIBERO separable raw preprocessing tensors must be CUDA");
  TORCH_CHECK(
      input.scalar_type() == torch::kUInt8 &&
          horizontal.scalar_type() == torch::kUInt8,
      "LIBERO separable raw input/intermediate must be uint8");
  TORCH_CHECK(
      normalization_lut.scalar_type() == torch::kFloat32 &&
          output.scalar_type() == torch::kFloat32,
      "LIBERO separable raw normalized images must be float32");
  TORCH_CHECK(
      input.is_contiguous() && normalization_lut.is_contiguous() &&
          horizontal.is_contiguous(),
      "LIBERO separable raw tensors must be contiguous");
  TORCH_CHECK(
      output.is_contiguous() ||
          output.is_contiguous(torch::MemoryFormat::ChannelsLast),
      "LIBERO separable raw output must be contiguous");
  TORCH_CHECK(
      input.sizes() == torch::IntArrayRef({2, 256, 256, 3}) &&
          horizontal.sizes() == torch::IntArrayRef({2, 256, 224, 3}) &&
          output.sizes() == torch::IntArrayRef({2, 3, 224, 224}) &&
          normalization_lut.numel() == 256,
      "LIBERO separable raw preprocessing has a fixed shape");
  const auto device = input.device();
  TORCH_CHECK(
      normalization_lut.device() == device &&
          horizontal.device() == device && output.device() == device,
      "LIBERO separable raw tensors must share one device");

  c10::cuda::CUDAGuard guard(device);
  constexpr int kThreads = 256;
  constexpr int kHorizontalPixels = 2 * 256 * 224;
  constexpr int kVerticalPixels = 2 * 224 * 224;
  const auto stream = c10::cuda::getCurrentCUDAStream(input.get_device());
  libero_raw_images_pillow_exact_horizontal_kernel<<<
      (kHorizontalPixels + kThreads - 1) / kThreads,
      kThreads, 0, stream>>>(
      input.data_ptr<std::uint8_t>(),
      horizontal.data_ptr<std::uint8_t>());
  libero_raw_images_pillow_exact_vertical_to_f32_chw_kernel<<<
      (kVerticalPixels + kThreads - 1) / kThreads,
      kThreads, 0, stream>>>(
      horizontal.data_ptr<std::uint8_t>(),
      normalization_lut.data_ptr<float>(), output.data_ptr<float>(),
      output.stride(0), output.stride(1), output.stride(2),
      output.stride(3));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
