#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <cuda_bf16.h>
#include <mma.h>

#include <cstdint>

namespace {

namespace wmma = nvcuda::wmma;

constexpr int kTileN = 64;
constexpr int kTileK = 64;
constexpr int kWarpsN = kTileN / 16;

__device__ __forceinline__ int unpack_signed_nibble(
    const std::uint8_t* packed_weight, std::int64_t packed_columns,
    int n, int k) {
  const std::uint8_t byte = packed_weight[
      static_cast<std::int64_t>(n) * packed_columns + k / 2];
  int value = (k & 1) ? (byte >> 4) : (byte & 0xF);
  return value >= 8 ? value - 16 : value;
}

__device__ __forceinline__ int unpack_fragment_n64_k64_nibble(
    const std::uint8_t* packed_weight, int logical_k, int n, int k) {
  const int k_tiles = logical_k / kTileK;
  const int tile_n = n / kTileN;
  const int tile_k = k / kTileK;
  const int inner_n = n % kTileN;
  const int inner_k = k % kTileK;
  const std::int64_t offset =
      (((static_cast<std::int64_t>(tile_n) * k_tiles + tile_k) * kTileN +
        inner_n) * (kTileK / 2)) + inner_k / 2;
  const std::uint8_t byte = packed_weight[offset];
  int value = (inner_k & 1) ? (byte >> 4) : (byte & 0xF);
  return value >= 8 ? value - 16 : value;
}

template <int kLut>
__device__ __forceinline__ std::uint32_t pc_lop3(
    std::uint32_t first, std::uint32_t second, std::uint32_t third) {
  std::uint32_t result;
  asm("lop3.b32 %0, %1, %2, %3, %4;"
      : "=r"(result)
      : "r"(first), "r"(second), "r"(third), "n"(kLut));
  return result;
}

struct PcBf16Pairs {
  std::uint32_t even;
  std::uint32_t odd;
};

// Decode nibble lanes 0/4 and 1/5 from one packed word using Marlin's
// two-LOP3 trick. Calling this once more on packed>>8 yields lanes 2/6 and
// 3/7. Canonical two's-complement W4 is first mapped to q+8 by toggling each
// nibble sign bit.
__device__ __forceinline__ PcBf16Pairs pc_dequant_selected_bf16(
    std::uint32_t packed_q_plus_8) {
  constexpr std::uint32_t kBottomMask = 0x000f000fu;
  constexpr std::uint32_t kTopMask = 0x00f000f0u;
  constexpr std::uint32_t kExponent = 0x64006400u;
  const std::uint32_t low =
      pc_lop3<0xea>(packed_q_plus_8, kBottomMask, kExponent);
  const std::uint32_t high =
      pc_lop3<0xea>(packed_q_plus_8, kTopMask, kExponent);
  constexpr std::uint32_t kSubtract = 0x64086408u;
  constexpr std::uint32_t kMultiply = 0x2c002c00u;
  constexpr std::uint32_t kAdd = 0xd480d480u;
  const half2 low_half = __hsub2(
      *reinterpret_cast<const half2*>(&low),
      *reinterpret_cast<const half2*>(&kSubtract));
  const half2 high_half = __hfma2(
      *reinterpret_cast<const half2*>(&high),
      *reinterpret_cast<const half2*>(&kMultiply),
      *reinterpret_cast<const half2*>(&kAdd));
  const __nv_bfloat162 low_bf16 = __floats2bfloat162_rn(
      __half2float(__low2half(low_half)),
      __half2float(__high2half(low_half)));
  const __nv_bfloat162 high_bf16 = __floats2bfloat162_rn(
      __half2float(__low2half(high_half)),
      __half2float(__high2half(high_half)));
  return {
      *reinterpret_cast<const std::uint32_t*>(&low_bf16),
      *reinterpret_cast<const std::uint32_t*>(&high_bf16)};
}

__device__ __forceinline__ void pc_dequant_canonical_word_bf16x8(
    std::uint32_t packed_signed, std::uint32_t* destination) {
  const std::uint32_t q_plus_8 = packed_signed ^ 0x88888888u;
  const PcBf16Pairs first = pc_dequant_selected_bf16(q_plus_8);
  const PcBf16Pairs second = pc_dequant_selected_bf16(q_plus_8 >> 8);
  // Reorder [0,4],[1,5],[2,6],[3,7] into sequential BF16 pairs.
  destination[0] = __byte_perm(first.even, first.odd, 0x5410);
  destination[1] = __byte_perm(second.even, second.odd, 0x5410);
  destination[2] = __byte_perm(first.even, first.odd, 0x7632);
  destination[3] = __byte_perm(second.even, second.odd, 0x7632);
}

// Independent fake-QDQ materializes the dequantized weight in BF16 before
// GEMM.  Scaling the FP32 accumulator after MMA is therefore not equivalent:
// q*s is rounded at a different point.  Only the two producer warps execute
// this conversion, so consumers still reuse one exact BF16 B tile.
__device__ __forceinline__ void pc_dequant_canonical_word_qdq_bf16x8(
    std::uint32_t packed_signed, float scale, std::uint32_t* destination) {
  __nv_bfloat16 values[8];
#pragma unroll
  for (int index = 0; index < 8; ++index) {
    int value = (packed_signed >> (4 * index)) & 0xF;
    value = value >= 8 ? value - 16 : value;
    values[index] = __float2bfloat16_rn(static_cast<float>(value) * scale);
  }
#pragma unroll
  for (int pair = 0; pair < 4; ++pair) {
    destination[pair] =
        *reinterpret_cast<const std::uint32_t*>(&values[2 * pair]);
  }
}

// One block computes a TileMx64 output tile. The M and N warp grid shares one
// BF16 A tile and one unpacked W4 tile; each warp owns a 16x16 output fragment.
// Canonical N-major/K-packed W4 is
// expanded directly into a KxN column-major shared tile. No persistent second
// weight layout or runtime conversion is created.
template <int TileM, bool FragmentMajor>
__global__ void canonical_w4a16_wmma_kernel(
    const __nv_bfloat16* input, const std::uint8_t* packed_weight,
    const float* weight_scale, __nv_bfloat16* output,
    int m, int n, int k, std::int64_t packed_columns) {
  constexpr int kWarpsM = TileM / 16;
  constexpr int kWarps = kWarpsM * kWarpsN;
  constexpr int kThreads = 32 * kWarps;
  __shared__ __align__(16) __nv_bfloat16 shared_a[TileM * kTileK];
  __shared__ __align__(16) __nv_bfloat16 shared_b[kTileN * kTileK];
  __shared__ __align__(16) float shared_acc[kWarps * 16 * 16];

  const int thread = threadIdx.x;
  const int warp = thread / 32;
  const int lane = thread & 31;
  const int warp_m = warp / kWarpsN;
  const int warp_n = warp % kWarpsN;
  const int row_base = blockIdx.y * TileM;
  const int column_base = blockIdx.x * kTileN;

  wmma::fragment<wmma::matrix_a, 16, 16, 16,
                 __nv_bfloat16, wmma::row_major> a_fragment;
  wmma::fragment<wmma::matrix_b, 16, 16, 16,
                 __nv_bfloat16, wmma::col_major> b_fragment;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> accumulator;
  wmma::fill_fragment(accumulator, 0.0f);

  for (int k_base = 0; k_base < k; k_base += kTileK) {
    for (int index = thread; index < TileM * kTileK; index += kThreads) {
      const int local_row = index / kTileK;
      const int local_k = index % kTileK;
      const int global_row = row_base + local_row;
      shared_a[index] = global_row < m
          ? input[static_cast<std::int64_t>(global_row) * k + k_base + local_k]
          : __float2bfloat16_rn(0.0f);
    }
    for (int index = thread; index < kTileN * kTileK; index += kThreads) {
      const int local_column = index / kTileK;
      const int local_k = index % kTileK;
      const int global_column = column_base + local_column;
      int value = 0;
      if (global_column < n) {
        if constexpr (FragmentMajor) {
          value = unpack_fragment_n64_k64_nibble(
              packed_weight, k, global_column, k_base + local_k);
        } else {
          value = unpack_signed_nibble(
              packed_weight, packed_columns, global_column, k_base + local_k);
        }
      }
      // shared_b is column-major [K,N]: each output column owns 16 contiguous K.
      shared_b[index] = __float2bfloat16_rn(static_cast<float>(value));
    }
    __syncthreads();

    #pragma unroll
    for (int inner_k = 0; inner_k < kTileK; inner_k += 16) {
      wmma::load_matrix_sync(
          a_fragment, shared_a + warp_m * 16 * kTileK + inner_k, kTileK);
      wmma::load_matrix_sync(
          b_fragment, shared_b + warp_n * 16 * kTileK + inner_k, kTileK);
      wmma::mma_sync(accumulator, a_fragment, b_fragment, accumulator);
    }
    __syncthreads();
  }

  float* warp_accumulator = shared_acc + warp * 16 * 16;
  wmma::store_matrix_sync(
      warp_accumulator, accumulator, 16, wmma::mem_row_major);
  __syncwarp();
  for (int index = lane; index < 16 * 16; index += 32) {
    const int local_row = index / 16;
    const int local_column = index % 16;
    const int global_row = row_base + warp_m * 16 + local_row;
    const int global_column = column_base + warp_n * 16 + local_column;
    if (global_row < m && global_column < n) {
      output[static_cast<std::int64_t>(global_row) * n + global_column] =
          __float2bfloat16_rn(
              warp_accumulator[index] * weight_scale[global_column]);
    }
  }
}

// Prefix-specialized correctness kernel. Two producer warps expand one
// canonical W4 B tile into a shared BF16 tensor-core tile exactly once. Eight
// consumer warps then reuse it across four M32 warp groups. The first revision
// intentionally uses block barriers between K tiles; the accepted numerical
// mapping is the prerequisite for the split-barrier double-buffered pipeline.
template <bool kIndependentQdq>
__global__ void canonical_w4a16_pc_m128n64k64_kernel(
    const __nv_bfloat16* __restrict__ input,
    const std::uint8_t* __restrict__ packed_weight,
    const float* __restrict__ weight_scale,
    __nv_bfloat16* __restrict__ output,
    int m, int n, int k, std::int64_t packed_columns) {
  constexpr int kProducerWarps = 2;
  constexpr int kConsumerWarps = 8;
  constexpr int kThreads = 32 * (kProducerWarps + kConsumerWarps);
  constexpr int kTileM = 128;
  constexpr int kTileN = 64;
  constexpr int kTileK = 64;
  constexpr int kWarpM = 32;
  constexpr int kWarpN = 32;
  constexpr int kFragmentsM = kWarpM / 16;
  constexpr int kFragmentsN = kWarpN / 16;
  constexpr int kFragmentElements = 16 * 16;

  static_assert(kThreads == 320);
  __shared__ __align__(16) __nv_bfloat16 shared_a[kTileM * kTileK];
  // Column-major [K,N]: each output column owns one contiguous K row here.
  __shared__ __align__(16) __nv_bfloat16 shared_b[kTileN * kTileK];
  // Each warp stores and drains one fragment before reusing its private
  // scratch region, so four simultaneous fragments are unnecessary.
  __shared__ __align__(16) float shared_acc[
      kConsumerWarps * kFragmentElements];

  const int thread = threadIdx.x;
  const int warp = thread / 32;
  const int lane = thread & 31;
  const bool producer = warp < kProducerWarps;
  const int consumer_warp = warp - kProducerWarps;
  const int row_base = blockIdx.y * kTileM;
  const int column_base = blockIdx.x * kTileN;

  wmma::fragment<wmma::accumulator, 16, 16, 16, float>
      accumulator[kFragmentsM][kFragmentsN];
  if (!producer) {
#pragma unroll
    for (int fragment_m = 0; fragment_m < kFragmentsM; ++fragment_m) {
#pragma unroll
      for (int fragment_n = 0; fragment_n < kFragmentsN; ++fragment_n) {
        wmma::fill_fragment(accumulator[fragment_m][fragment_n], 0.0f);
      }
    }
  }

  auto decode_b = [&](int k_base) {
    if (producer) {
      const int local_column = thread;
      const int global_column = column_base + local_column;
      if (global_column < n) {
        const auto* source = reinterpret_cast<const std::uint32_t*>(
            packed_weight +
            static_cast<std::int64_t>(global_column) * packed_columns +
            k_base / 2);
#pragma unroll
        for (int word = 0; word < kTileK / 8; ++word) {
          const std::uint32_t packed = source[word];
          auto* destination = reinterpret_cast<std::uint32_t*>(
              shared_b + local_column * kTileK + word * 8);
          if constexpr (kIndependentQdq) {
            pc_dequant_canonical_word_qdq_bf16x8(
                packed, weight_scale[global_column], destination);
          } else {
            pc_dequant_canonical_word_bf16x8(packed, destination);
          }
        }
      } else {
#pragma unroll
        for (int local_k = 0; local_k < kTileK; ++local_k) {
          shared_b[local_column * kTileK + local_k] =
              __float2bfloat16_rn(0.0f);
        }
      }
    }
  };

  auto load_a = [&](int k_base) {
    if (!producer) {
      const int consumer_thread = thread - 32 * kProducerWarps;
      constexpr int kBf16PerVector = sizeof(uint4) / sizeof(__nv_bfloat16);
      constexpr int kVectorsPerRow = kTileK / kBf16PerVector;
      constexpr int kVectorCount = kTileM * kVectorsPerRow;
      for (int vector = consumer_thread; vector < kVectorCount;
           vector += 32 * kConsumerWarps) {
        const int local_row = vector / kVectorsPerRow;
        const int local_vector = vector % kVectorsPerRow;
        const int global_row = row_base + local_row;
        uint4 value{};
        if (global_row < m) {
          value = *reinterpret_cast<const uint4*>(
              input + static_cast<std::int64_t>(global_row) * k + k_base +
              local_vector * kBf16PerVector);
        }
        reinterpret_cast<uint4*>(shared_a)[vector] = value;
      }
    }
  };

  for (int k_base = 0; k_base < k; k_base += kTileK) {
    decode_b(k_base);
    load_a(k_base);
    __syncthreads();

    if (!producer) {
      const int warp_m = consumer_warp / 2;
      const int warp_n = consumer_warp & 1;
#pragma unroll
      for (int inner_k = 0; inner_k < kTileK; inner_k += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16,
                       __nv_bfloat16, wmma::row_major>
            a_fragment[kFragmentsM];
        wmma::fragment<wmma::matrix_b, 16, 16, 16,
                       __nv_bfloat16, wmma::col_major>
            b_fragment[kFragmentsN];
#pragma unroll
        for (int fragment_m = 0; fragment_m < kFragmentsM; ++fragment_m) {
          wmma::load_matrix_sync(
              a_fragment[fragment_m],
              shared_a +
                  (warp_m * kWarpM + fragment_m * 16) * kTileK + inner_k,
              kTileK);
        }
#pragma unroll
        for (int fragment_n = 0; fragment_n < kFragmentsN; ++fragment_n) {
          wmma::load_matrix_sync(
              b_fragment[fragment_n],
              shared_b +
                  (warp_n * kWarpN + fragment_n * 16) * kTileK + inner_k,
              kTileK);
        }
#pragma unroll
        for (int fragment_m = 0; fragment_m < kFragmentsM; ++fragment_m) {
#pragma unroll
          for (int fragment_n = 0; fragment_n < kFragmentsN; ++fragment_n) {
            wmma::mma_sync(
                accumulator[fragment_m][fragment_n],
                a_fragment[fragment_m], b_fragment[fragment_n],
                accumulator[fragment_m][fragment_n]);
          }
        }
      }
    }
    __syncthreads();
  }

  if (!producer) {
    const int warp_m = consumer_warp / 2;
    const int warp_n = consumer_warp & 1;
#pragma unroll
    for (int fragment_m = 0; fragment_m < kFragmentsM; ++fragment_m) {
#pragma unroll
      for (int fragment_n = 0; fragment_n < kFragmentsN; ++fragment_n) {
        float* scratch =
            shared_acc + consumer_warp * kFragmentElements;
        wmma::store_matrix_sync(
            scratch, accumulator[fragment_m][fragment_n], 16,
            wmma::mem_row_major);
        __syncwarp();
        for (int index = lane; index < kFragmentElements; index += 32) {
          const int local_row = index / 16;
          const int local_column = index % 16;
          const int global_row =
              row_base + warp_m * kWarpM + fragment_m * 16 + local_row;
          const int global_column =
              column_base + warp_n * kWarpN + fragment_n * 16 + local_column;
          if (global_row < m && global_column < n) {
            const float value = kIndependentQdq
                ? scratch[index]
                : scratch[index] * weight_scale[global_column];
            output[static_cast<std::int64_t>(global_row) * n + global_column] =
                __float2bfloat16_rn(value);
          }
        }
      }
    }
  }
}

}  // namespace

void cutlass_w4a16_scaled_out_cuda(
    torch::Tensor input, torch::Tensor packed_weight,
    torch::Tensor weight_scale, torch::Tensor output,
    std::int64_t logical_k) {
  TORCH_CHECK(input.is_cuda() && packed_weight.is_cuda() &&
                  weight_scale.is_cuda() && output.is_cuda(),
              "canonical W4A16 tensors must be CUDA");
  TORCH_CHECK(input.is_contiguous() && packed_weight.is_contiguous() &&
                  weight_scale.is_contiguous() && output.is_contiguous(),
              "canonical W4A16 tensors must be contiguous");
  TORCH_CHECK(input.scalar_type() == torch::kBFloat16 &&
                  packed_weight.scalar_type() == torch::kUInt8 &&
                  weight_scale.scalar_type() == torch::kFloat32 &&
                  output.scalar_type() == torch::kBFloat16,
              "canonical W4A16 requires BF16 input/output, uint8 W4 and FP32 scale");
  TORCH_CHECK(logical_k > 0 && logical_k % kTileK == 0 &&
                  input.size(1) == logical_k &&
                  packed_weight.size(1) * 2 == logical_k,
              "invalid canonical W4A16 K");
  TORCH_CHECK(weight_scale.numel() == packed_weight.size(0) &&
                  output.size(0) == input.size(0) &&
                  output.size(1) == packed_weight.size(0),
              "canonical W4A16 output or scale shape mismatch");
  TORCH_CHECK(input.device() == packed_weight.device() &&
                  input.device() == weight_scale.device() &&
                  input.device() == output.device(),
              "canonical W4A16 tensors must share one device");
  c10::cuda::CUDAGuard guard(input.device());
  const int m = static_cast<int>(input.size(0));
  const int n = static_cast<int>(packed_weight.size(0));
  const int k = static_cast<int>(logical_k);
  if (m <= 32) {
    constexpr int kSmallM = 16;
    constexpr int kSmallThreads = 32 * (kSmallM / 16) * kWarpsN;
    const dim3 grid((n + kTileN - 1) / kTileN, (m + kSmallM - 1) / kSmallM);
    canonical_w4a16_wmma_kernel<kSmallM, false><<<
        grid, kSmallThreads, 0, c10::cuda::getCurrentCUDAStream()>>>(
            reinterpret_cast<const __nv_bfloat16*>(input.data_ptr<at::BFloat16>()),
            packed_weight.data_ptr<std::uint8_t>(), weight_scale.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(output.data_ptr<at::BFloat16>()),
            m, n, k, packed_weight.size(1));
  } else {
    constexpr int kLargeM = 64;
    constexpr int kLargeThreads = 32 * (kLargeM / 16) * kWarpsN;
    const dim3 grid((n + kTileN - 1) / kTileN, (m + kLargeM - 1) / kLargeM);
    canonical_w4a16_wmma_kernel<kLargeM, false><<<
        grid, kLargeThreads, 0, c10::cuda::getCurrentCUDAStream()>>>(
            reinterpret_cast<const __nv_bfloat16*>(input.data_ptr<at::BFloat16>()),
            packed_weight.data_ptr<std::uint8_t>(), weight_scale.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(output.data_ptr<at::BFloat16>()),
            m, n, k, packed_weight.size(1));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void canonical_w4a16_pc_scaled_out_cuda(
    torch::Tensor input, torch::Tensor packed_weight,
    torch::Tensor weight_scale, torch::Tensor output,
    std::int64_t logical_k) {
  TORCH_CHECK(input.is_cuda() && packed_weight.is_cuda() &&
                  weight_scale.is_cuda() && output.is_cuda(),
              "producer/consumer W4A16 tensors must be CUDA");
  TORCH_CHECK(input.is_contiguous() && packed_weight.is_contiguous() &&
                  weight_scale.is_contiguous() && output.is_contiguous(),
              "producer/consumer W4A16 tensors must be contiguous");
  TORCH_CHECK(input.scalar_type() == torch::kBFloat16 &&
                  packed_weight.scalar_type() == torch::kUInt8 &&
                  weight_scale.scalar_type() == torch::kFloat32 &&
                  output.scalar_type() == torch::kBFloat16,
              "producer/consumer W4A16 requires BF16 input/output, uint8 W4 "
              "and FP32 scale");
  TORCH_CHECK(input.dim() == 2 && packed_weight.dim() == 2 &&
                  output.dim() == 2 && logical_k > 0 &&
                  logical_k % 64 == 0 && input.size(1) == logical_k &&
                  packed_weight.size(1) * 2 == logical_k,
              "invalid producer/consumer W4A16 K or tensor rank");
  TORCH_CHECK(packed_weight.size(0) % 64 == 0 &&
                  weight_scale.numel() == packed_weight.size(0) &&
                  output.size(0) == input.size(0) &&
                  output.size(1) == packed_weight.size(0),
              "producer/consumer W4A16 output, N, or scale mismatch");
  TORCH_CHECK(input.device() == packed_weight.device() &&
                  input.device() == weight_scale.device() &&
                  input.device() == output.device(),
              "producer/consumer W4A16 tensors must share one device");

  c10::cuda::CUDAGuard guard(input.device());
  constexpr int kTileM = 128;
  constexpr int kTileN = 64;
  constexpr int kThreads = 320;
  const int m = static_cast<int>(input.size(0));
  const int n = static_cast<int>(packed_weight.size(0));
  const int k = static_cast<int>(logical_k);
  const dim3 grid(n / kTileN, (m + kTileM - 1) / kTileM);
  canonical_w4a16_pc_m128n64k64_kernel<false><<<
      grid, kThreads, 0,
      c10::cuda::getCurrentCUDAStream(input.get_device())>>>(
          reinterpret_cast<const __nv_bfloat16*>(
              input.data_ptr<at::BFloat16>()),
          packed_weight.data_ptr<std::uint8_t>(),
          weight_scale.data_ptr<float>(),
          reinterpret_cast<__nv_bfloat16*>(output.data_ptr<at::BFloat16>()),
          m, n, k, packed_weight.size(1));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void canonical_w4a16_pc_qdq_out_cuda(
    torch::Tensor input, torch::Tensor packed_weight,
    torch::Tensor weight_scale, torch::Tensor output,
    std::int64_t logical_k) {
  TORCH_CHECK(input.is_cuda() && packed_weight.is_cuda() &&
                  weight_scale.is_cuda() && output.is_cuda(),
              "exact producer/consumer W4A16 tensors must be CUDA");
  TORCH_CHECK(input.is_contiguous() && packed_weight.is_contiguous() &&
                  weight_scale.is_contiguous() && output.is_contiguous(),
              "exact producer/consumer W4A16 tensors must be contiguous");
  TORCH_CHECK(input.scalar_type() == torch::kBFloat16 &&
                  packed_weight.scalar_type() == torch::kUInt8 &&
                  weight_scale.scalar_type() == torch::kFloat32 &&
                  output.scalar_type() == torch::kBFloat16,
              "invalid exact producer/consumer W4A16 dtypes");
  TORCH_CHECK(input.dim() == 2 && packed_weight.dim() == 2 &&
                  output.dim() == 2 && logical_k > 0 && logical_k % 64 == 0 &&
                  input.size(1) == logical_k &&
                  packed_weight.size(1) * 2 == logical_k &&
                  packed_weight.size(0) % 64 == 0 &&
                  weight_scale.numel() == packed_weight.size(0) &&
                  output.size(0) == input.size(0) &&
                  output.size(1) == packed_weight.size(0),
              "invalid exact producer/consumer W4A16 shapes");
  TORCH_CHECK(input.device() == packed_weight.device() &&
                  input.device() == weight_scale.device() &&
                  input.device() == output.device(),
              "exact producer/consumer tensors must share one device");
  TORCH_CHECK(input.size(0) > 16,
              "exact producer/consumer path is prefix-only");

  c10::cuda::CUDAGuard guard(input.device());
  constexpr int kThreads = 320;
  const int m = static_cast<int>(input.size(0));
  const int n = static_cast<int>(packed_weight.size(0));
  const int k = static_cast<int>(logical_k);
  const dim3 grid(n / kTileN, (m + 127) / 128);
  canonical_w4a16_pc_m128n64k64_kernel<true><<<
      grid, kThreads, 0,
      c10::cuda::getCurrentCUDAStream(input.get_device())>>>(
          reinterpret_cast<const __nv_bfloat16*>(
              input.data_ptr<at::BFloat16>()),
          packed_weight.data_ptr<std::uint8_t>(),
          weight_scale.data_ptr<float>(),
          reinterpret_cast<__nv_bfloat16*>(output.data_ptr<at::BFloat16>()),
          m, n, k, packed_weight.size(1));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void fragment_w4a16_scaled_out_cuda(
    torch::Tensor input, torch::Tensor packed_weight,
    torch::Tensor weight_scale, torch::Tensor output,
    std::int64_t logical_n, std::int64_t logical_k) {
  TORCH_CHECK(input.is_cuda() && packed_weight.is_cuda() &&
                  weight_scale.is_cuda() && output.is_cuda(),
              "fragment W4A16 tensors must be CUDA");
  TORCH_CHECK(input.is_contiguous() && packed_weight.is_contiguous() &&
                  weight_scale.is_contiguous() && output.is_contiguous(),
              "fragment W4A16 tensors must be contiguous");
  TORCH_CHECK(input.scalar_type() == torch::kBFloat16 &&
                  packed_weight.scalar_type() == torch::kUInt8 &&
                  weight_scale.scalar_type() == torch::kFloat32 &&
                  output.scalar_type() == torch::kBFloat16,
              "fragment W4A16 requires BF16 input/output, uint8 W4 and FP32 scale");
  TORCH_CHECK(logical_n > 0 && logical_n % kTileN == 0 &&
                  logical_k > 0 && logical_k % kTileK == 0 &&
                  input.size(1) == logical_k,
              "invalid fragment W4A16 dimensions");
  TORCH_CHECK(packed_weight.dim() == 4 &&
                  packed_weight.size(0) == logical_n / kTileN &&
                  packed_weight.size(1) == logical_k / kTileK &&
                  packed_weight.size(2) == kTileN &&
                  packed_weight.size(3) == kTileK / 2,
              "fragment W4A16 packed tensor must be [N/64,K/64,64,32]");
  TORCH_CHECK(weight_scale.numel() == logical_n &&
                  output.size(0) == input.size(0) &&
                  output.size(1) == logical_n,
              "fragment W4A16 output or scale shape mismatch");
  TORCH_CHECK(input.device() == packed_weight.device() &&
                  input.device() == weight_scale.device() &&
                  input.device() == output.device(),
              "fragment W4A16 tensors must share one device");
  c10::cuda::CUDAGuard guard(input.device());
  const int m = static_cast<int>(input.size(0));
  const int n = static_cast<int>(logical_n);
  const int k = static_cast<int>(logical_k);
  if (m <= 32) {
    constexpr int kSmallM = 16;
    constexpr int kSmallThreads = 32 * (kSmallM / 16) * kWarpsN;
    const dim3 grid(n / kTileN, (m + kSmallM - 1) / kSmallM);
    canonical_w4a16_wmma_kernel<kSmallM, true><<<
        grid, kSmallThreads, 0, c10::cuda::getCurrentCUDAStream()>>>(
            reinterpret_cast<const __nv_bfloat16*>(input.data_ptr<at::BFloat16>()),
            packed_weight.data_ptr<std::uint8_t>(), weight_scale.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(output.data_ptr<at::BFloat16>()),
            m, n, k, kTileK / 2);
  } else {
    constexpr int kLargeM = 64;
    constexpr int kLargeThreads = 32 * (kLargeM / 16) * kWarpsN;
    const dim3 grid(n / kTileN, (m + kLargeM - 1) / kLargeM);
    canonical_w4a16_wmma_kernel<kLargeM, true><<<
        grid, kLargeThreads, 0, c10::cuda::getCurrentCUDAStream()>>>(
            reinterpret_cast<const __nv_bfloat16*>(input.data_ptr<at::BFloat16>()),
            packed_weight.data_ptr<std::uint8_t>(), weight_scale.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(output.data_ptr<at::BFloat16>()),
            m, n, k, kTileK / 2);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
