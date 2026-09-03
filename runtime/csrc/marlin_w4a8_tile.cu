#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <cuda_bf16.h>
#include <cstdint>

namespace {

constexpr int kTileM = 16;
constexpr int kTileN = 128;
constexpr int kTileK = 128;

__device__ __forceinline__ uint32_t shared_address(const void* pointer) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(pointer));
}

__device__ __forceinline__ void copy_async_16(
    void* shared, const void* global, bool predicate) {
  const uint32_t address = shared_address(shared);
  asm volatile(
      "{\n"
      "  .reg .pred p;\n"
      "  setp.ne.b32 p, %0, 0;\n"
      "  @p cp.async.cg.shared.global [%1], [%2], 16;\n"
      "}\n"
      : : "r"(static_cast<int>(predicate)), "r"(address), "l"(global));
}

__device__ __forceinline__ void commit_async() {
  asm volatile("cp.async.commit_group;\n" : :);
}

__device__ __forceinline__ void wait_async() {
  asm volatile("cp.async.wait_group 0;\n" : :);
}

__device__ __forceinline__ void load_a_fragment(
    uint32_t (&fragment)[4], const std::int8_t* shared_a,
    int row_offset, int k_iter) {
  const int lane = threadIdx.x & 31;
  const int row = lane & 15;
  const int vector_column = 2 * k_iter + lane / 16;
  const int swizzled_column = vector_column ^ ((row / 2) & 3);
  const void* pointer =
      shared_a + (row_offset + row) * kTileK + swizzled_column * 16;
  const uint32_t address = shared_address(pointer);
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 "
      "{%0,%1,%2,%3}, [%4];\n"
      : "=r"(fragment[0]), "=r"(fragment[1]),
        "=r"(fragment[2]), "=r"(fragment[3])
      : "r"(address));
}

__device__ __forceinline__ void mma_m16n8k32(
    int (&accumulator)[4], const uint32_t (&a)[4],
    const uint32_t* b) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
      : "=r"(accumulator[0]), "=r"(accumulator[1]),
        "=r"(accumulator[2]), "=r"(accumulator[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
        "r"(b[0]), "r"(b[1]),
        "r"(accumulator[0]), "r"(accumulator[1]),
        "r"(accumulator[2]), "r"(accumulator[3]));
}

__device__ __forceinline__ void mma_m16n8k64_s4(
    int (&accumulator)[4], const uint32_t (&a)[4],
    const uint32_t (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
      : "=r"(accumulator[0]), "=r"(accumulator[1]),
        "=r"(accumulator[2]), "=r"(accumulator[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
        "r"(b[0]), "r"(b[1]),
        "r"(accumulator[0]), "r"(accumulator[1]),
        "r"(accumulator[2]), "r"(accumulator[3]));
}

__device__ __forceinline__ uint32_t sign_extend_nibbles(uint32_t value) {
  const uint32_t signed_nibbles = value ^ 0x08080808u;
  return signed_nibbles |
      ((signed_nibbles & 0x08080808u) * 0x1fu);
}

template <int kLut>
__device__ __forceinline__ uint32_t lop3(
    uint32_t first, uint32_t second, uint32_t third) {
  uint32_t result;
  asm("lop3.b32 %0, %1, %2, %3, %4;"
      : "=r"(result)
      : "r"(first), "r"(second), "r"(third), "n"(kLut));
  return result;
}

// Select the same lane-dependent nibble from the low and high 16-bit halves
// of two Marlin words.  Aligning each word once avoids four independent BFE
// instructions in the inner K loop.  The LOP3s guarantee that mask-and-merge
// stays a single instruction instead of expanding into separate AND/OR ops.
__device__ __forceinline__ uint32_t extract_marlin_int8x4(
    uint32_t first, uint32_t second, int nibble) {
  const int shift = 4 * nibble;
  const uint32_t aligned_first = first >> shift;
  const uint32_t aligned_second = second >> shift;
  const uint32_t first_pair = lop3<0xea>(
      aligned_first, 0x0000000fu,
      (aligned_first & 0x000f0000u) >> 8);
  const uint32_t second_pair = lop3<0xea>(
      aligned_second << 16, 0x000f0000u,
      (aligned_second & 0x000f0000u) << 8);
  return first_pair | second_pair;
}

template <int kWarpN>
__device__ __forceinline__ void load_b_fragment(
    uint32_t (&fragment)[kWarpN / 4], const std::int32_t* shared_marlin,
    int warp_n, int k_iter) {
  const int lane = threadIdx.x & 31;
  const int warp_n32 = warp_n & ~31;
  const int n16_half = (warp_n >> 4) & 1;
  const int warp_word =
      (warp_n32 / 64) * 128 + ((warp_n32 / 32) & 1) * 2;
  const int lane_word = (lane / 4) * 16 + (lane & 1) * 8;
#pragma unroll
  for (int local_reg = 0; local_reg < kWarpN / 4; ++local_reg) {
    const int reg = local_reg + 4 * n16_half;
    const int k_block = 2 * k_iter + (reg & 1);
    const int word =
        k_block * (kTileN * 2) + warp_word + lane_word + reg / 4;
    const uint32_t first = static_cast<uint32_t>(shared_marlin[word]);
    const uint32_t second = static_cast<uint32_t>(shared_marlin[word + 4]);
    const int nibble = ((lane / 2) & 1) + 2 * ((reg / 2) & 1);
    const uint32_t values =
        extract_marlin_int8x4(first, second, nibble);
    // Marlin stores q+8. Toggling bit three gives signed INT4; the multiply
    // fills the upper four bits independently in all four bytes.
    fragment[local_reg] = sign_extend_nibbles(values);
  }
}

__device__ __forceinline__ uint32_t extract_four_marlin_nibbles(
    uint32_t first, uint32_t second, int nibble) {
  const int shift = 4 * nibble;
  const uint32_t aligned_first = first >> shift;
  const uint32_t aligned_second = second >> shift;
  const uint32_t first_pair = lop3<0xea>(
      aligned_first, 0x0000000fu,
      (aligned_first & 0x000f0000u) >> 12);
  const uint32_t second_pair = lop3<0xea>(
      aligned_second << 8, 0x00000f00u,
      (aligned_second & 0x000f0000u) >> 4);
  return first_pair | second_pair;
}

__device__ __forceinline__ uint32_t extract_marlin_s4_half(
    const std::int32_t* shared_marlin, int warp_n, int k_iter,
    int n8, int half) {
  const int lane = threadIdx.x & 31;
  const int warp_n32 = warp_n & ~31;
  const int source_n8 = n8 + 2 * ((warp_n >> 4) & 1);
  const int thread_in_group = lane & 3;
  const int group = lane >> 2;
  const int reg = 2 * source_n8 + thread_in_group / 2;
  const int k32 = 2 * k_iter + half;
  const int k_block = 2 * k32 + (reg & 1);
  const int warp_word =
      (warp_n32 / 64) * 128 + ((warp_n32 / 32) & 1) * 2;
  const int common =
      k_block * (kTileN * 2) + warp_word + group * 16 + reg / 4;
  const int nibble = (thread_in_group & 1) + 2 * ((reg / 2) & 1);

  const uint32_t source0_first =
      static_cast<uint32_t>(shared_marlin[common]);
  const uint32_t source0_second =
      static_cast<uint32_t>(shared_marlin[common + 4]);
  const uint32_t source1_first =
      static_cast<uint32_t>(shared_marlin[common + 8]);
  const uint32_t source1_second =
      static_cast<uint32_t>(shared_marlin[common + 12]);
  const uint32_t packed = extract_four_marlin_nibbles(
                              source0_first, source0_second, nibble) |
      (extract_four_marlin_nibbles(
           source1_first, source1_second, nibble) << 16);
  // Marlin stores q+8. Flipping the sign bit of every packed nibble restores
  // the signed two's-complement S4 encoding consumed by mma.sync.
  return packed ^ 0x88888888u;
}

__device__ __forceinline__ void load_b_s4_direct_fragment(
    uint32_t (&fragment)[2], const std::int32_t* shared_marlin,
    int warp_n, int k_iter, int n8) {
  fragment[0] = extract_marlin_s4_half(
      shared_marlin, warp_n, k_iter, n8, 0);
  fragment[1] = extract_marlin_s4_half(
      shared_marlin, warp_n, k_iter, n8, 1);
}

__device__ __forceinline__ void load_a_s4_packed_fragment(
    uint32_t (&fragment)[4], const std::uint8_t* shared_a,
    int row_offset, int k_iter) {
  const int lane = threadIdx.x & 31;
  const int group = lane >> 2;
  const int thread_in_group = lane & 3;
  constexpr int kPackedRowBytes = kTileK / 2;
  const int word = k_iter * 8 + thread_in_group;
  const auto* first_row = reinterpret_cast<const uint32_t*>(
      shared_a + (row_offset + group) * kPackedRowBytes);
  const auto* second_row = reinterpret_cast<const uint32_t*>(
      shared_a + (row_offset + group + 8) * kPackedRowBytes);
  fragment[0] = first_row[word];
  fragment[1] = second_row[word];
  fragment[2] = first_row[word + 4];
  fragment[3] = second_row[word + 4];
}

template <bool kScaledOutput, int kCtaM, int kWarpM, int kWarpN>
__global__ void marlin_w4a8_kernel(
    const std::int8_t* __restrict__ input,
    const std::int32_t* __restrict__ packed_weight,
    const float* __restrict__ input_scale,
    const float* __restrict__ weight_scale,
    void* __restrict__ output, int logical_m, int logical_n, int logical_k) {
  static_assert(kCtaM % kWarpM == 0 && kWarpM % 16 == 0);
  static_assert(kTileN % kWarpN == 0 && kWarpN % 16 == 0);
  constexpr int kWarpsM = kCtaM / kWarpM;
  constexpr int kAccumulatorStrideM = (kWarpN / 16) * 8;
  constexpr int kAccumulatorCount =
      (kWarpM / 16) * kAccumulatorStrideM;
  __shared__ alignas(16) std::int8_t shared_a[2][kCtaM * kTileK];
  __shared__ alignas(16) std::int8_t
      shared_marlin[2][kTileN * kTileK / 2];

  const int thread = threadIdx.x;
  const int n_base = blockIdx.x * kTileN;
  const int m_base = blockIdx.y * kCtaM;
  int accumulator[kAccumulatorCount] = {};

  const int warp = thread / 32;
  const int lane = thread & 31;
  const int warp_m = (warp % kWarpsM) * kWarpM;
  const int warp_n = (warp / kWarpsM) * kWarpN;

  for (int vector = thread;
       vector < 2 * kCtaM * kTileK / 16;
       vector += blockDim.x) {
    reinterpret_cast<uint4*>(shared_a)[vector] = uint4{};
  }
  __syncthreads();

  auto issue_tile = [&](int stage, int k_tile) {
    for (int vector = thread;
         vector < static_cast<int>(sizeof(shared_marlin[stage]) / 16);
         vector += blockDim.x) {
      const int local_byte = vector * 16;
      const int k_block = local_byte / (kTileN * 16 / 2);
      const int byte_in_block = local_byte % (kTileN * 16 / 2);
      const int global_byte =
          (k_tile * (kTileK / 16) + k_block) * logical_n * 16 / 2 +
          n_base * 16 / 2 + byte_in_block;
      copy_async_16(
          reinterpret_cast<uint4*>(shared_marlin[stage]) + vector,
          reinterpret_cast<const std::int8_t*>(packed_weight) + global_byte,
          true);
    }
    for (int vector = thread; vector < kCtaM * kTileK / 16;
         vector += blockDim.x) {
      const int row = vector / (kTileK / 16);
      const int column = vector % (kTileK / 16);
      const int swizzled = column ^ ((row / 2) & 3);
      const bool valid = m_base + row < logical_m;
      const auto* source = reinterpret_cast<const uint4*>(input) +
          (valid ? (m_base + row) * (logical_k / 16) +
                       k_tile * (kTileK / 16) + column
                 : 0);
      copy_async_16(
          reinterpret_cast<uint4*>(shared_a[stage]) +
              row * (kTileK / 16) + swizzled,
          source, valid);
    }
    commit_async();
  };

  issue_tile(0, 0);
  wait_async();
  __syncthreads();

  for (int k_tile = 0; k_tile < logical_k / kTileK; ++k_tile) {
    const int stage = k_tile & 1;
    const int next_tile = k_tile + 1;
    if (next_tile < logical_k / kTileK) {
      issue_tile(stage ^ 1, next_tile);
    }

#pragma unroll
    for (int k_iter = 0; k_iter < kTileK / 32; ++k_iter) {
      uint32_t a[4];
      uint32_t b[kWarpN / 4];
      load_b_fragment<kWarpN>(
          b, reinterpret_cast<const std::int32_t*>(shared_marlin[stage]),
          warp_n, k_iter);
#pragma unroll
      for (int m16 = 0; m16 < kWarpM / 16; ++m16) {
        load_a_fragment(
            a, shared_a[stage], warp_m + m16 * 16, k_iter);
#pragma unroll
        for (int n16 = 0; n16 < kWarpN / 16; ++n16) {
          const int base = m16 * kAccumulatorStrideM + n16 * 8;
          mma_m16n8k32(
              *reinterpret_cast<int (*)[4]>(&accumulator[base]),
              a, &b[n16 * 4]);
          mma_m16n8k32(
              *reinterpret_cast<int (*)[4]>(&accumulator[base + 4]),
              a, &b[n16 * 4 + 2]);
        }
      }
    }
    if (next_tile < logical_k / kTileK) {
      wait_async();
      __syncthreads();
    }
  }

  const int row_base = warp_m + lane / 4;
  const int column_base = n_base + warp_n + (lane & 3) * 2;
#pragma unroll
  for (int m16 = 0; m16 < kWarpM / 16; ++m16) {
#pragma unroll
    for (int n16 = 0; n16 < kWarpN / 16; ++n16) {
#pragma unroll
      for (int local = 0; local < 8; local += 2) {
        const int row = row_base + m16 * 16 + ((local & 3) / 2) * 8;
        const int column = column_base + n16 * 16 + (local / 4) * 8;
        const int global_row = m_base + row;
        const int accumulator_base =
            m16 * kAccumulatorStrideM + n16 * 8;
        if (global_row < logical_m) {
          if constexpr (kScaledOutput) {
            const float row_scale = input_scale[global_row];
            const float first =
                (static_cast<float>(accumulator[accumulator_base + local]) *
                 weight_scale[column]) * row_scale;
            const float second =
                (static_cast<float>(
                     accumulator[accumulator_base + local + 1]) *
                 weight_scale[column + 1]) * row_scale;
            reinterpret_cast<__nv_bfloat16*>(output)[
                global_row * logical_n + column] = __float2bfloat16_rn(first);
            reinterpret_cast<__nv_bfloat16*>(output)[
                global_row * logical_n + column + 1] =
                    __float2bfloat16_rn(second);
          } else {
            reinterpret_cast<std::int32_t*>(output)[
                global_row * logical_n + column] =
                    accumulator[accumulator_base + local];
            reinterpret_cast<std::int32_t*>(output)[
                global_row * logical_n + column + 1] =
                    accumulator[accumulator_base + local + 1];
          }
        }
      }
    }
  }
}

template <bool kScaledOutput, int kCtaM, int kWarpM, int kWarpN>
__global__ void marlin_w4a4_kernel(
    const std::uint8_t* __restrict__ packed_input,
    const std::int32_t* __restrict__ packed_weight,
    const float* __restrict__ input_scale,
    const float* __restrict__ weight_scale,
    void* __restrict__ output, int logical_m, int logical_n, int logical_k) {
  static_assert(kCtaM % kWarpM == 0 && kWarpM % 16 == 0);
  static_assert(kTileN % kWarpN == 0 && kWarpN % 16 == 0);
  constexpr int kWarpsM = kCtaM / kWarpM;
  constexpr int kAccumulatorStrideM = (kWarpN / 16) * 8;
  constexpr int kAccumulatorCount =
      (kWarpM / 16) * kAccumulatorStrideM;
  __shared__ alignas(16) std::uint8_t shared_a[2][kCtaM * kTileK / 2];
  __shared__ alignas(16) std::int8_t
      shared_marlin[2][kTileN * kTileK / 2];

  const int thread = threadIdx.x;
  const int n_base = blockIdx.x * kTileN;
  const int m_base = blockIdx.y * kCtaM;
  int accumulator[kAccumulatorCount] = {};

  const int warp = thread / 32;
  const int lane = thread & 31;
  const int warp_m = (warp % kWarpsM) * kWarpM;
  const int warp_n = (warp / kWarpsM) * kWarpN;

  auto issue_tile = [&](int stage, int k_tile) {
    for (int vector = thread;
         vector < static_cast<int>(sizeof(shared_marlin[stage]) / 16);
         vector += blockDim.x) {
      const int local_byte = vector * 16;
      const int k_block = local_byte / (kTileN * 16 / 2);
      const int byte_in_block = local_byte % (kTileN * 16 / 2);
      const int global_byte =
          (k_tile * (kTileK / 16) + k_block) * logical_n * 16 / 2 +
          n_base * 16 / 2 + byte_in_block;
      copy_async_16(
          reinterpret_cast<uint4*>(shared_marlin[stage]) + vector,
          reinterpret_cast<const std::int8_t*>(packed_weight) + global_byte,
          true);
    }
    for (int vector = thread; vector < kCtaM * kTileK / 32;
         vector += blockDim.x) {
      const int row = vector / (kTileK / 32);
      const int column = vector % (kTileK / 32);
      const bool valid = m_base + row < logical_m;
      const auto* source = reinterpret_cast<const uint4*>(packed_input) +
          (valid ? (m_base + row) * (logical_k / 32) +
                       k_tile * (kTileK / 32) + column
                 : 0);
      copy_async_16(
          reinterpret_cast<uint4*>(shared_a[stage]) +
              row * (kTileK / 32) + column,
          source, valid);
    }
    commit_async();
  };

  issue_tile(0, 0);
  wait_async();
  __syncthreads();

  for (int k_tile = 0; k_tile < logical_k / kTileK; ++k_tile) {
    const int stage = k_tile & 1;
    const int next_tile = k_tile + 1;
    if (next_tile < logical_k / kTileK) {
      issue_tile(stage ^ 1, next_tile);
    }

#pragma unroll
    for (int k_iter = 0; k_iter < kTileK / 64; ++k_iter) {
      uint32_t compact_b[kWarpN / 8][2];
#pragma unroll
      for (int n8 = 0; n8 < kWarpN / 8; ++n8) {
        load_b_s4_direct_fragment(
            compact_b[n8],
            reinterpret_cast<const std::int32_t*>(shared_marlin[stage]),
            warp_n, k_iter, n8);
      }
#pragma unroll
      for (int m16 = 0; m16 < kWarpM / 16; ++m16) {
        uint32_t a[4];
        load_a_s4_packed_fragment(
            a, shared_a[stage], warp_m + m16 * 16, k_iter);
#pragma unroll
        for (int n8 = 0; n8 < kWarpN / 8; ++n8) {
          const int base = m16 * kAccumulatorStrideM + n8 * 4;
          mma_m16n8k64_s4(
              *reinterpret_cast<int (*)[4]>(&accumulator[base]), a,
              compact_b[n8]);
        }
      }
    }
    if (next_tile < logical_k / kTileK) {
      wait_async();
      __syncthreads();
    }
  }

  const int row_base = warp_m + lane / 4;
  const int column_base = n_base + warp_n + (lane & 3) * 2;
#pragma unroll
  for (int m16 = 0; m16 < kWarpM / 16; ++m16) {
#pragma unroll
    for (int n16 = 0; n16 < kWarpN / 16; ++n16) {
#pragma unroll
      for (int local = 0; local < 8; local += 2) {
        const int row = row_base + m16 * 16 + ((local & 3) / 2) * 8;
        const int column = column_base + n16 * 16 + (local / 4) * 8;
        const int global_row = m_base + row;
        const int accumulator_base =
            m16 * kAccumulatorStrideM + n16 * 8;
        if (global_row < logical_m) {
          if constexpr (kScaledOutput) {
            const float row_scale = input_scale[global_row];
            const float first =
                (static_cast<float>(accumulator[accumulator_base + local]) *
                 weight_scale[column]) * row_scale;
            const float second =
                (static_cast<float>(
                     accumulator[accumulator_base + local + 1]) *
                 weight_scale[column + 1]) * row_scale;
            reinterpret_cast<__nv_bfloat16*>(output)[
                global_row * logical_n + column] = __float2bfloat16_rn(first);
            reinterpret_cast<__nv_bfloat16*>(output)[
                global_row * logical_n + column + 1] =
                    __float2bfloat16_rn(second);
          } else {
            reinterpret_cast<std::int32_t*>(output)[
                global_row * logical_n + column] =
                    accumulator[accumulator_base + local];
            reinterpret_cast<std::int32_t*>(output)[
                global_row * logical_n + column + 1] =
                    accumulator[accumulator_base + local + 1];
          }
        }
      }
    }
  }
}

}  // namespace

void marlin_w4a8_tile_int32_out_cuda(
    torch::Tensor input, torch::Tensor packed_weight, torch::Tensor output) {
  TORCH_CHECK(input.is_cuda() && packed_weight.is_cuda() && output.is_cuda(),
              "Marlin W4A8 tile tensors must be CUDA");
  TORCH_CHECK(input.scalar_type() == torch::kInt8 &&
                  packed_weight.scalar_type() == torch::kInt32 &&
                  output.scalar_type() == torch::kInt32,
              "Marlin W4A8 tile requires int8 input, int32 W4 storage/output");
  TORCH_CHECK(input.is_contiguous() && packed_weight.is_contiguous() &&
                  output.is_contiguous(),
              "Marlin W4A8 tile tensors must be contiguous");
  TORCH_CHECK(input.dim() == 2 && input.size(0) == kTileM &&
                  input.size(1) == kTileK,
              "Marlin W4A8 correctness tile requires input [16,128]");
  TORCH_CHECK(output.dim() == 2 && output.size(0) == kTileM,
              "Marlin W4A8 output must have shape [16,N]");
  const int logical_n = static_cast<int>(output.size(1));
  TORCH_CHECK(logical_n % 256 == 0,
              "Marlin W4A8 correctness tile requires N divisible by 256");
  TORCH_CHECK(packed_weight.dim() == 2 &&
                  packed_weight.size(0) == kTileK / 16 &&
                  packed_weight.size(1) == logical_n * 2,
              "Marlin W4A8 packed storage must have shape [8,2N]");
  TORCH_CHECK(input.device() == packed_weight.device() &&
                  input.device() == output.device(),
              "Marlin W4A8 tile tensors must share one device");

  c10::cuda::CUDAGuard guard(input.device());
  marlin_w4a8_kernel<false, 16, 16, 32><<<
      dim3(logical_n / kTileN, 1), 128, 0,
      c10::cuda::getCurrentCUDAStream(input.get_device())>>>(
          input.data_ptr<std::int8_t>(),
          packed_weight.data_ptr<std::int32_t>(),
          nullptr, nullptr, output.data_ptr<std::int32_t>(),
          kTileM, logical_n, kTileK);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void marlin_w4a8_scaled_variant_out_cuda(
    torch::Tensor input, torch::Tensor input_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor output, std::int64_t variant) {
  TORCH_CHECK(input.is_cuda() && input_scale.is_cuda() &&
                  packed_weight.is_cuda() && weight_scale.is_cuda() &&
                  output.is_cuda(),
              "Marlin W4A8 tensors must be CUDA");
  TORCH_CHECK(input.scalar_type() == torch::kInt8 &&
                  input_scale.scalar_type() == torch::kFloat32 &&
                  packed_weight.scalar_type() == torch::kInt32 &&
                  weight_scale.scalar_type() == torch::kFloat32 &&
                  output.scalar_type() == torch::kBFloat16,
              "Marlin W4A8 requires A8, FP32 scales, Marlin INT32 W4, BF16 output");
  TORCH_CHECK(input.is_contiguous() && input_scale.is_contiguous() &&
                  packed_weight.is_contiguous() && weight_scale.is_contiguous() &&
                  output.is_contiguous(),
              "Marlin W4A8 tensors must be contiguous");
  TORCH_CHECK(input.dim() == 2 && output.dim() == 2 &&
                  packed_weight.dim() == 2,
              "Marlin W4A8 tensors must be rank 2");
  const int m = static_cast<int>(input.size(0));
  const int k = static_cast<int>(input.size(1));
  const int n = static_cast<int>(output.size(1));
  TORCH_CHECK(k % kTileK == 0 && n % 256 == 0,
              "Marlin W4A8 requires K divisible by 128 and N divisible by 256");
  TORCH_CHECK(output.size(0) == m && input_scale.numel() == m &&
                  weight_scale.numel() == n,
              "Marlin W4A8 scale/output shape mismatch");
  TORCH_CHECK(packed_weight.size(0) == k / 16 &&
                  packed_weight.size(1) == n * 2,
              "Marlin W4A8 packed storage must have shape [K/16,2N]");
  TORCH_CHECK(input.device() == input_scale.device() &&
                  input.device() == packed_weight.device() &&
                  input.device() == weight_scale.device() &&
                  input.device() == output.device(),
              "Marlin W4A8 tensors must share one device");

  c10::cuda::CUDAGuard guard(input.device());
  const cudaStream_t stream =
      c10::cuda::getCurrentCUDAStream(input.get_device());
  if (variant == 0) {
    marlin_w4a8_kernel<true, 16, 16, 32><<<
        dim3(n / kTileN, (m + 15) / 16), 128, 0, stream>>>(
            input.data_ptr<std::int8_t>(),
            packed_weight.data_ptr<std::int32_t>(),
            input_scale.data_ptr<float>(), weight_scale.data_ptr<float>(),
            output.data_ptr<at::BFloat16>(), m, n, k);
  } else if (variant == 1) {
    marlin_w4a8_kernel<true, 64, 32, 32><<<
        dim3(n / kTileN, (m + 63) / 64), 256, 0, stream>>>(
            input.data_ptr<std::int8_t>(),
            packed_weight.data_ptr<std::int32_t>(),
            input_scale.data_ptr<float>(), weight_scale.data_ptr<float>(),
            output.data_ptr<at::BFloat16>(), m, n, k);
  } else if (variant == 2) {
    marlin_w4a8_kernel<true, 128, 64, 32><<<
        dim3(n / kTileN, (m + 127) / 128), 256, 0, stream>>>(
            input.data_ptr<std::int8_t>(),
            packed_weight.data_ptr<std::int32_t>(),
            input_scale.data_ptr<float>(), weight_scale.data_ptr<float>(),
            output.data_ptr<at::BFloat16>(), m, n, k);
  } else if (variant == 3) {
    // The same accumulator footprint as the M64xN32 warp tile, but each
    // warp owns M128xN16. This removes the duplicate Marlin-B decode between
    // the two M warp groups and is intended for long-K Down projections.
    marlin_w4a8_kernel<true, 128, 128, 16><<<
        dim3(n / kTileN, (m + 127) / 128), 256, 0, stream>>>(
            input.data_ptr<std::int8_t>(),
            packed_weight.data_ptr<std::int32_t>(),
            input_scale.data_ptr<float>(), weight_scale.data_ptr<float>(),
            output.data_ptr<at::BFloat16>(), m, n, k);
  } else {
    TORCH_CHECK(false, "unknown Marlin-layout W4A8 variant: ", variant);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void marlin_w4a8_scaled_out_cuda(
    torch::Tensor input, torch::Tensor input_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor output) {
  // M=10 flow favors the latency-oriented M16 tile. Prefix uses the larger
  // M128 tile provisionally; the frozen benchmark compares it against M64 in
  // the same interleaved timing window before this dispatch is finalized.
  const std::int64_t variant = input.size(0) <= 32 ? 0 : 2;
  marlin_w4a8_scaled_variant_out_cuda(
      input, input_scale, packed_weight, weight_scale, output, variant);
}

void marlin_w4a4_tile_int32_out_cuda(
    torch::Tensor packed_input, torch::Tensor packed_weight,
    torch::Tensor output) {
  TORCH_CHECK(
      packed_input.is_cuda() && packed_weight.is_cuda() && output.is_cuda(),
      "Marlin W4A4 tile tensors must be CUDA");
  TORCH_CHECK(
      packed_input.scalar_type() == torch::kUInt8 &&
          packed_weight.scalar_type() == torch::kInt32 &&
          output.scalar_type() == torch::kInt32,
      "Marlin W4A4 tile requires packed uint8 A4, int32 W4 storage/output");
  TORCH_CHECK(
      packed_input.is_contiguous() && packed_weight.is_contiguous() &&
          output.is_contiguous(),
      "Marlin W4A4 tile tensors must be contiguous");
  TORCH_CHECK(
      packed_input.dim() == 2 && packed_input.size(0) == kTileM &&
          packed_input.size(1) == kTileK / 2,
      "Marlin W4A4 correctness tile requires packed input [16,64]");
  TORCH_CHECK(output.dim() == 2 && output.size(0) == kTileM,
              "Marlin W4A4 output must have shape [16,N]");
  const int logical_n = static_cast<int>(output.size(1));
  TORCH_CHECK(logical_n % 256 == 0,
              "Marlin W4A4 correctness tile requires N divisible by 256");
  TORCH_CHECK(
      packed_weight.dim() == 2 && packed_weight.size(0) == kTileK / 16 &&
          packed_weight.size(1) == logical_n * 2,
      "Marlin W4A4 packed storage must have shape [8,2N]");
  TORCH_CHECK(
      packed_input.device() == packed_weight.device() &&
          packed_input.device() == output.device(),
      "Marlin W4A4 tile tensors must share one device");

  c10::cuda::CUDAGuard guard(packed_input.device());
  marlin_w4a4_kernel<false, 16, 16, 32><<<
      dim3(logical_n / kTileN, 1), 128, 0,
      c10::cuda::getCurrentCUDAStream(packed_input.get_device())>>>(
          packed_input.data_ptr<std::uint8_t>(),
          packed_weight.data_ptr<std::int32_t>(), nullptr, nullptr,
          output.data_ptr<std::int32_t>(), kTileM, logical_n, kTileK);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void marlin_w4a4_scaled_variant_out_cuda(
    torch::Tensor packed_input, torch::Tensor input_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor output, std::int64_t logical_k, std::int64_t variant) {
  TORCH_CHECK(
      packed_input.is_cuda() && input_scale.is_cuda() &&
          packed_weight.is_cuda() && weight_scale.is_cuda() && output.is_cuda(),
      "Marlin W4A4 tensors must be CUDA");
  TORCH_CHECK(
      packed_input.scalar_type() == torch::kUInt8 &&
          input_scale.scalar_type() == torch::kFloat32 &&
          packed_weight.scalar_type() == torch::kInt32 &&
          weight_scale.scalar_type() == torch::kFloat32 &&
          output.scalar_type() == torch::kBFloat16,
      "Marlin W4A4 requires packed A4, FP32 scales, Marlin INT32 W4, BF16 output");
  TORCH_CHECK(
      packed_input.is_contiguous() && input_scale.is_contiguous() &&
          packed_weight.is_contiguous() && weight_scale.is_contiguous() &&
          output.is_contiguous(),
      "Marlin W4A4 tensors must be contiguous");
  TORCH_CHECK(
      packed_input.dim() == 2 && output.dim() == 2 &&
          packed_weight.dim() == 2,
      "Marlin W4A4 tensors must be rank 2");
  const int m = static_cast<int>(packed_input.size(0));
  const int k = static_cast<int>(logical_k);
  const int n = static_cast<int>(output.size(1));
  TORCH_CHECK(
      k % kTileK == 0 && n % 256 == 0 && packed_input.size(1) == k / 2,
      "Marlin W4A4 requires packed K divisible by 128 and N divisible by 256");
  TORCH_CHECK(
      output.size(0) == m && input_scale.numel() == m &&
          weight_scale.numel() == n,
      "Marlin W4A4 scale/output shape mismatch");
  TORCH_CHECK(
      packed_weight.size(0) == k / 16 && packed_weight.size(1) == n * 2,
      "Marlin W4A4 packed storage must have shape [K/16,2N]");
  TORCH_CHECK(
      packed_input.device() == input_scale.device() &&
          packed_input.device() == packed_weight.device() &&
          packed_input.device() == weight_scale.device() &&
          packed_input.device() == output.device(),
      "Marlin W4A4 tensors must share one device");

  c10::cuda::CUDAGuard guard(packed_input.device());
  const cudaStream_t stream =
      c10::cuda::getCurrentCUDAStream(packed_input.get_device());
  if (variant == 0) {
    marlin_w4a4_kernel<true, 16, 16, 32><<<
        dim3(n / kTileN, (m + 15) / 16), 128, 0, stream>>>(
            packed_input.data_ptr<std::uint8_t>(),
            packed_weight.data_ptr<std::int32_t>(),
            input_scale.data_ptr<float>(), weight_scale.data_ptr<float>(),
            output.data_ptr<at::BFloat16>(), m, n, k);
  } else if (variant == 1) {
    marlin_w4a4_kernel<true, 128, 64, 32><<<
        dim3(n / kTileN, (m + 127) / 128), 256, 0, stream>>>(
            packed_input.data_ptr<std::uint8_t>(),
            packed_weight.data_ptr<std::int32_t>(),
            input_scale.data_ptr<float>(), weight_scale.data_ptr<float>(),
            output.data_ptr<at::BFloat16>(), m, n, k);
  } else if (variant == 2) {
    marlin_w4a4_kernel<true, 128, 128, 16><<<
        dim3(n / kTileN, (m + 127) / 128), 256, 0, stream>>>(
            packed_input.data_ptr<std::uint8_t>(),
            packed_weight.data_ptr<std::int32_t>(),
            input_scale.data_ptr<float>(), weight_scale.data_ptr<float>(),
            output.data_ptr<at::BFloat16>(), m, n, k);
  } else {
    TORCH_CHECK(false, "unknown Marlin-layout W4A4 variant: ", variant);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void marlin_w4a4_scaled_out_cuda(
    torch::Tensor packed_input, torch::Tensor input_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor output, std::int64_t logical_k) {
  const std::int64_t variant = packed_input.size(0) <= 32 ? 0 : 1;
  marlin_w4a4_scaled_variant_out_cuda(
      packed_input, input_scale, packed_weight, weight_scale, output,
      logical_k, variant);
}
