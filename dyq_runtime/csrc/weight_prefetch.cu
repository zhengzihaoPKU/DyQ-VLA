#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <algorithm>
#include <cstdint>

namespace {

constexpr std::int64_t kCacheLineBytes = 128;
constexpr int kThreads = 256;

__global__ void prefetch_l2_cache_lines_kernel(
    const std::uint8_t* pointer, std::int64_t cache_lines) {
  for (std::int64_t line =
           static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       line < cache_lines;
       line += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
    const void* address = pointer + line * kCacheLineBytes;
    // This is a cache hint only: it has no architecturally visible output and
    // therefore cannot alter the quantized model.  The volatile PTX prevents
    // the compiler from deleting the otherwise side-effect-free request.
    asm volatile("prefetch.global.L2 [%0];" : : "l"(address));
  }
}

// Expand the canonical low-nibble-first signed W4 stream into the temporary
// W8 operand consumed by the faster SM80 S8xS8 GateUp mainloop.  One thread
// moves 16 packed bytes -> 32 signed bytes with two aligned 16-byte stores.
// The destination is a rolling workspace, never a resident weight copy.
__global__ void unpack_int4_signed_vector_kernel(
    const std::uint8_t* packed, std::int8_t* expanded,
    std::int64_t packed_bytes) {
  const std::int64_t chunk =
      static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::int64_t byte_offset = chunk * 16;
  if (byte_offset >= packed_bytes) {
    return;
  }
  if (byte_offset + 16 <= packed_bytes) {
    const uint4 input = *reinterpret_cast<const uint4*>(packed + byte_offset);
    const std::uint32_t words[4] = {input.x, input.y, input.z, input.w};
    std::uint32_t output_words[8];
#pragma unroll
    for (int word = 0; word < 4; ++word) {
      std::uint32_t first = 0;
      std::uint32_t second = 0;
#pragma unroll
      for (int byte = 0; byte < 4; ++byte) {
        const std::uint32_t value = (words[word] >> (8 * byte)) & 0xffu;
        const std::uint32_t low = value & 0x0fu;
        const std::uint32_t high = (value >> 4) & 0x0fu;
        const std::uint32_t signed_low =
            low | ((low & 0x08u) ? 0xfffffff0u : 0u);
        const std::uint32_t signed_high =
            high | ((high & 0x08u) ? 0xfffffff0u : 0u);
        const std::uint32_t pair =
            (signed_low & 0xffu) | ((signed_high & 0xffu) << 8);
        if (byte < 2) {
          first |= pair << (16 * byte);
        } else {
          second |= pair << (16 * (byte - 2));
        }
      }
      output_words[2 * word] = first;
      output_words[2 * word + 1] = second;
    }
    uint4 first_output{
        output_words[0], output_words[1], output_words[2], output_words[3]};
    uint4 second_output{
        output_words[4], output_words[5], output_words[6], output_words[7]};
    auto* destination =
        reinterpret_cast<uint4*>(expanded + 2 * byte_offset);
    destination[0] = first_output;
    destination[1] = second_output;
    return;
  }
  // Generic tail is unreachable for the frozen GateUp shapes, but retaining
  // it makes the public diagnostic safe for any contiguous byte count.
  for (std::int64_t index = byte_offset; index < packed_bytes; ++index) {
    const std::uint8_t value = packed[index];
    const std::uint8_t low = value & 0x0f;
    const std::uint8_t high = (value >> 4) & 0x0f;
    expanded[2 * index] = static_cast<std::int8_t>(
        low >= 8 ? static_cast<int>(low) - 16 : low);
    expanded[2 * index + 1] = static_cast<std::int8_t>(
        high >= 8 ? static_cast<int>(high) - 16 : high);
  }
}

}  // namespace

void prefetch_l2_cache_lines_cuda(
    torch::Tensor allocation, std::int64_t byte_offset,
    std::int64_t bytes) {
  TORCH_CHECK(allocation.is_cuda(), "prefetch allocation must be CUDA");
  TORCH_CHECK(allocation.is_contiguous(),
              "prefetch allocation must be contiguous");
  TORCH_CHECK(byte_offset >= 0 && bytes > 0,
              "prefetch byte range must be positive");
  const std::int64_t allocation_bytes =
      static_cast<std::int64_t>(allocation.numel()) *
      allocation.element_size();
  TORCH_CHECK(byte_offset <= allocation_bytes &&
                  bytes <= allocation_bytes - byte_offset,
              "prefetch byte range exceeds allocation");
  TORCH_CHECK(byte_offset % kCacheLineBytes == 0,
              "prefetch byte offset must be 128-byte aligned");
  c10::cuda::CUDAGuard guard(allocation.device());
  const auto* pointer =
      reinterpret_cast<const std::uint8_t*>(allocation.data_ptr()) +
      byte_offset;
  const std::int64_t cache_lines =
      (bytes + kCacheLineBytes - 1) / kCacheLineBytes;
  const int blocks = std::min<std::int64_t>(
      432, (cache_lines + kThreads - 1) / kThreads);
  prefetch_l2_cache_lines_kernel<<<
      blocks, kThreads, 0, c10::cuda::getCurrentCUDAStream()>>>(
      pointer, cache_lines);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void unpack_int4_signed_out_cuda(
    torch::Tensor packed, torch::Tensor expanded) {
  TORCH_CHECK(
      packed.is_cuda() && expanded.is_cuda(),
      "W4 rolling expansion tensors must be CUDA");
  TORCH_CHECK(
      packed.is_contiguous() && expanded.is_contiguous(),
      "W4 rolling expansion tensors must be contiguous");
  TORCH_CHECK(
      packed.scalar_type() == torch::kUInt8 &&
          expanded.scalar_type() == torch::kInt8,
      "W4 rolling expansion requires uint8 input and int8 output");
  TORCH_CHECK(
      expanded.numel() == 2 * packed.numel(),
      "W4 rolling expansion output must contain two elements per byte");
  TORCH_CHECK(
      packed.device() == expanded.device(),
      "W4 rolling expansion tensors must share one device");
  c10::cuda::CUDAGuard guard(packed.device());
  constexpr int threads = 256;
  const std::int64_t chunks = (packed.numel() + 15) / 16;
  const int blocks = static_cast<int>((chunks + threads - 1) / threads);
  unpack_int4_signed_vector_kernel<<<
      blocks, threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
      packed.data_ptr<std::uint8_t>(), expanded.data_ptr<std::int8_t>(),
      packed.numel());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
