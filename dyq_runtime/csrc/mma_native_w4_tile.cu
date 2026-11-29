#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <cuda_bf16.h>
#include <cstdint>

namespace {

constexpr int kMmaK = 64;

__device__ __forceinline__ std::uint32_t shared_address(const void* pointer) {
  return static_cast<std::uint32_t>(__cvta_generic_to_shared(pointer));
}

__device__ __forceinline__ void copy_async_16(
    void* shared, const void* global, bool predicate) {
  const std::uint32_t address = shared_address(shared);
  asm volatile(
      "{\n"
      "  .reg .pred p;\n"
      "  setp.ne.b32 p, %0, 0;\n"
      "  @p cp.async.cg.shared.global [%1], [%2], 16;\n"
      "}\n"
      : : "r"(static_cast<int>(predicate)), "r"(address), "l"(global));
}

__device__ __forceinline__ void copy_async_4(
    void* shared, const void* global) {
  const std::uint32_t address = shared_address(shared);
  asm volatile(
      "cp.async.ca.shared.global [%0], [%1], 4;\n"
      : : "r"(address), "l"(global));
}

__device__ __forceinline__ void commit_async() {
  asm volatile("cp.async.commit_group;\n" : :);
}

__device__ __forceinline__ void wait_async() {
  asm volatile("cp.async.wait_group 0;\n" : :);
}

template <int kPending>
__device__ __forceinline__ void wait_async_prior() {
  static_assert(kPending >= 0 && kPending <= 4);
  asm volatile("cp.async.wait_group %0;\n" : : "n"(kPending));
}

__device__ __forceinline__ void mma_s4(
    int (&accumulator)[4], const std::uint32_t (&a)[4],
    const std::uint32_t (&b)[2]) {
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

__device__ __forceinline__ void mma_s8(
    int (&accumulator)[4], const std::uint32_t (&a)[4],
    const std::uint32_t (&b)[2]) {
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

__device__ __forceinline__ void mma_bf16(
    float (&accumulator)[4], const std::uint32_t (&a)[4],
    const std::uint32_t (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
      : "=f"(accumulator[0]), "=f"(accumulator[1]),
        "=f"(accumulator[2]), "=f"(accumulator[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
        "r"(b[0]), "r"(b[1]),
        "f"(accumulator[0]), "f"(accumulator[1]),
        "f"(accumulator[2]), "f"(accumulator[3]));
}

__device__ __forceinline__ std::uint32_t expand_s4x4_to_s8x4(
    std::uint32_t packed) {
  std::uint32_t result = 0;
#pragma unroll
  for (int element = 0; element < 4; ++element) {
    const int nibble = static_cast<int>((packed >> (4 * element)) & 0xfu);
    const std::int8_t value = static_cast<std::int8_t>((nibble ^ 8) - 8);
    result |= static_cast<std::uint32_t>(
                  static_cast<std::uint8_t>(value))
        << (8 * element);
  }
  return result;
}

__device__ __forceinline__ void load_a_s4(
    std::uint32_t (&fragment)[4], const std::uint8_t* packed_input,
    int logical_k, int k_base) {
  const int lane = threadIdx.x & 31;
  const int group = lane >> 2;
  const int thread = lane & 3;
  const int row_bytes = logical_k / 2;
  const int byte = k_base / 2 + thread * 4;
  const auto* row0 = reinterpret_cast<const std::uint32_t*>(
      packed_input + group * row_bytes + byte);
  const auto* row8 = reinterpret_cast<const std::uint32_t*>(
      packed_input + (group + 8) * row_bytes + byte);
  fragment[0] = row0[0];
  fragment[1] = row8[0];
  fragment[2] = row0[4];
  fragment[3] = row8[4];
}

template <int kStageK>
__device__ __forceinline__ void load_a_s4_tile(
    std::uint32_t (&fragment)[4], const std::uint8_t* shared_input,
    int row_offset, int k_base) {
  const int lane = threadIdx.x & 31;
  const int group = lane >> 2;
  const int thread = lane & 3;
  constexpr int kRowBytes = kStageK / 2;
  const int first_row = row_offset + group;
  const int second_row = first_row + 8;
  const int byte = k_base / 2 + thread * 4;
  const auto* row0 = reinterpret_cast<const std::uint32_t*>(
      shared_input + first_row * kRowBytes + byte);
  const auto* row8 = reinterpret_cast<const std::uint32_t*>(
      shared_input + second_row * kRowBytes + byte);
  fragment[0] = row0[0];
  fragment[1] = row8[0];
  fragment[2] = row0[4];
  fragment[3] = row8[4];
}

__device__ __forceinline__ void load_a_s8(
    std::uint32_t (&fragment)[4], const std::int8_t* input,
    int logical_k, int k_base) {
  const int lane = threadIdx.x & 31;
  const int group = lane >> 2;
  const int thread = lane & 3;
  const int column = k_base + thread * 4;
  fragment[0] = *reinterpret_cast<const std::uint32_t*>(
      input + group * logical_k + column);
  fragment[1] = *reinterpret_cast<const std::uint32_t*>(
      input + (group + 8) * logical_k + column);
  fragment[2] = *reinterpret_cast<const std::uint32_t*>(
      input + group * logical_k + column + 16);
  fragment[3] = *reinterpret_cast<const std::uint32_t*>(
      input + (group + 8) * logical_k + column + 16);
}

template <int kStageK>
__device__ __forceinline__ void load_a_s8_tile(
    std::uint32_t (&fragment)[4], const std::int8_t* shared_input,
    int row_offset, int k_base) {
  const int lane = threadIdx.x & 31;
  const int group = lane >> 2;
  const int thread = lane & 3;
  const int first_row = row_offset + group;
  const int second_row = first_row + 8;
  const int column = k_base + thread * 4;
  fragment[0] = *reinterpret_cast<const std::uint32_t*>(
      shared_input + first_row * kStageK + column);
  fragment[1] = *reinterpret_cast<const std::uint32_t*>(
      shared_input + second_row * kStageK + column);
  fragment[2] = *reinterpret_cast<const std::uint32_t*>(
      shared_input + first_row * kStageK + column + 16);
  fragment[3] = *reinterpret_cast<const std::uint32_t*>(
      shared_input + second_row * kStageK + column + 16);
}

__device__ __forceinline__ void expand_b_s8(
    std::uint32_t (&fragment)[2], std::uint32_t compact,
    int half) {
  const int lane = threadIdx.x & 31;
  const int thread = lane & 3;
  const int group_base = lane & ~3;
  const int first_lane = group_base + (thread >> 1);
  const int second_lane = first_lane + 2;
  std::uint32_t first = __shfl_sync(0xffffffffu, compact, first_lane);
  std::uint32_t second = __shfl_sync(0xffffffffu, compact, second_lane);
  const int shift = (thread & 1) * 16;
  first = (first >> shift) & 0xffffu;
  second = (second >> shift) & 0xffffu;
  fragment[0] = expand_s4x4_to_s8x4(first);
  fragment[1] = expand_s4x4_to_s8x4(second);
}

__device__ __forceinline__ std::uint32_t s4_pair_to_bf16x2(
    std::uint32_t packed) {
  const int first_nibble = static_cast<int>(packed & 0xfu);
  const int second_nibble = static_cast<int>((packed >> 4) & 0xfu);
  const float first = static_cast<float>((first_nibble ^ 8) - 8);
  const float second = static_cast<float>((second_nibble ^ 8) - 8);
  union PairBits {
    __nv_bfloat162 values;
    std::uint32_t bits;
  } result;
  result.values = __floats2bfloat162_rn(first, second);
  return result.bits;
}

__device__ __forceinline__ std::uint32_t s4_pair_to_scaled_bf16x2(
    std::uint32_t packed, float scale) {
  const int first_nibble = static_cast<int>(packed & 0xfu);
  const int second_nibble = static_cast<int>((packed >> 4) & 0xfu);
  const float first = static_cast<float>((first_nibble ^ 8) - 8) * scale;
  const float second =
      static_cast<float>((second_nibble ^ 8) - 8) * scale;
  union PairBits {
    __nv_bfloat162 values;
    std::uint32_t bits;
  } result;
  result.values = __floats2bfloat162_rn(first, second);
  return result.bits;
}

__device__ __forceinline__ void load_a_bf16(
    std::uint32_t (&fragment)[4], const __nv_bfloat16* input,
    int logical_k, int k_base) {
  const int lane = threadIdx.x & 31;
  const int group = lane >> 2;
  const int thread = lane & 3;
  const int column = k_base + thread * 2;
  fragment[0] = *reinterpret_cast<const std::uint32_t*>(
      input + group * logical_k + column);
  fragment[1] = *reinterpret_cast<const std::uint32_t*>(
      input + (group + 8) * logical_k + column);
  fragment[2] = *reinterpret_cast<const std::uint32_t*>(
      input + group * logical_k + column + 8);
  fragment[3] = *reinterpret_cast<const std::uint32_t*>(
      input + (group + 8) * logical_k + column + 8);
}

__device__ __forceinline__ void load_a_bf16_tile(
    std::uint32_t (&fragment)[4], const __nv_bfloat16* shared_input,
    int row_offset, int k_base) {
  const int lane = threadIdx.x & 31;
  const int group = lane >> 2;
  const int thread = lane & 3;
  const int column = k_base + thread * 2;
  fragment[0] = *reinterpret_cast<const std::uint32_t*>(
      shared_input + (row_offset + group) * kMmaK + column);
  fragment[1] = *reinterpret_cast<const std::uint32_t*>(
      shared_input + (row_offset + group + 8) * kMmaK + column);
  fragment[2] = *reinterpret_cast<const std::uint32_t*>(
      shared_input + (row_offset + group) * kMmaK + column + 8);
  fragment[3] = *reinterpret_cast<const std::uint32_t*>(
      shared_input + (row_offset + group + 8) * kMmaK + column + 8);
}

__device__ __forceinline__ void expand_b_bf16(
    std::uint32_t (&fragment)[2], std::uint32_t compact, int quarter) {
  const int lane = threadIdx.x & 31;
  const int thread = lane & 3;
  const int group_base = lane & ~3;
  const int pair_base = (quarter & 1) * 2;
  std::uint32_t first = __shfl_sync(
      0xffffffffu, compact, group_base + pair_base);
  std::uint32_t second = __shfl_sync(
      0xffffffffu, compact, group_base + pair_base + 1);
  const int shift = thread * 8;
  fragment[0] = s4_pair_to_bf16x2((first >> shift) & 0xffu);
  fragment[1] = s4_pair_to_bf16x2((second >> shift) & 0xffu);
}

__device__ __forceinline__ void expand_b_qdq_bf16(
    std::uint32_t (&fragment)[2], std::uint32_t compact, int quarter,
    float first_scale, float second_scale) {
  const int lane = threadIdx.x & 31;
  const int thread = lane & 3;
  const int group_base = lane & ~3;
  const int pair_base = (quarter & 1) * 2;
  std::uint32_t first = __shfl_sync(
      0xffffffffu, compact, group_base + pair_base);
  std::uint32_t second = __shfl_sync(
      0xffffffffu, compact, group_base + pair_base + 1);
  const int shift = thread * 8;
  fragment[0] = s4_pair_to_scaled_bf16x2(
      (first >> shift) & 0xffu, first_scale);
  fragment[1] = s4_pair_to_scaled_bf16x2(
      (second >> shift) & 0xffu, second_scale);
}

__device__ __forceinline__ void store_accumulator(
    const int (&accumulator)[4], std::int32_t* output,
    int logical_n, int n_base) {
  const int lane = threadIdx.x & 31;
  const int row_base = lane / 4;
  const int column_base = n_base + (lane & 3) * 2;
#pragma unroll
  for (int local = 0; local < 4; ++local) {
    const int row = row_base + ((local & 2) ? 8 : 0);
    const int column = column_base + ((local & 2) ? 0 : 0);
    // PTX orders the four accumulators as (row, col:col+1), followed by
    // (row+8, col:col+1).
    output[row * logical_n + column + (local & 1)] = accumulator[local];
  }
}

__device__ __forceinline__ void store_accumulator_float(
    const float (&accumulator)[4], float* output,
    int logical_n, int n_base) {
  const int lane = threadIdx.x & 31;
  const int row_base = lane / 4;
  const int column_base = n_base + (lane & 3) * 2;
#pragma unroll
  for (int local = 0; local < 4; ++local) {
    const int row = row_base + ((local & 2) ? 8 : 0);
    output[row * logical_n + column_base + (local & 1)] = accumulator[local];
  }
}

__global__ void mma_native_w4a4_m16_int32_kernel(
    const std::uint8_t* __restrict__ packed_input,
    const std::int32_t* __restrict__ packed_weight,
    std::int32_t* __restrict__ output, int logical_n, int logical_k) {
  const int lane = threadIdx.x & 31;
  const int n8 = blockIdx.x;
  int accumulator[4] = {};
  const int n8_count = logical_n / 8;

  for (int k64 = 0; k64 < logical_k / 64; ++k64) {
    std::uint32_t a[4];
    std::uint32_t b[2];
    load_a_s4(a, packed_input, logical_k, k64 * 64);
    const auto* fragment = reinterpret_cast<const std::uint32_t*>(
        packed_weight + ((k64 * n8_count + n8) * 32 + lane) * 2);
    b[0] = fragment[0];
    b[1] = fragment[1];
    mma_s4(accumulator, a, b);
  }
  store_accumulator(accumulator, output, logical_n, n8 * 8);
}

__global__ void mma_native_w4a8_m16_int32_kernel(
    const std::int8_t* __restrict__ input,
    const std::int32_t* __restrict__ packed_weight,
    std::int32_t* __restrict__ output, int logical_n, int logical_k) {
  const int lane = threadIdx.x & 31;
  const int n8 = blockIdx.x;
  int accumulator[4] = {};
  const int n8_count = logical_n / 8;

  for (int k64 = 0; k64 < logical_k / 64; ++k64) {
    const auto* fragment = reinterpret_cast<const std::uint32_t*>(
        packed_weight + ((k64 * n8_count + n8) * 32 + lane) * 2);
    const std::uint32_t compact[2] = {fragment[0], fragment[1]};
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      std::uint32_t a[4];
      std::uint32_t b[2];
      load_a_s8(a, input, logical_k, k64 * 64 + half * 32);
      expand_b_s8(b, compact[half], half);
      mma_s8(accumulator, a, b);
    }
  }
  store_accumulator(accumulator, output, logical_n, n8 * 8);
}

template <int kCtaM, int kCtaN, int kWarpM, int kWarpN, int kStageK>
__global__ void mma_native_w4a4_scaled_kernel(
    const std::uint8_t* __restrict__ packed_input,
    const float* __restrict__ input_scale,
    const std::int32_t* __restrict__ packed_weight,
    const float* __restrict__ weight_scale,
    __nv_bfloat16* __restrict__ output,
    int logical_m, int logical_n, int logical_k) {
  __shared__ alignas(16) std::uint8_t
      shared_a[2][kCtaM * kStageK / 2];
  __shared__ alignas(16) std::uint8_t
      shared_b[2][kCtaN * kStageK / 2];
  const int thread = threadIdx.x;
  const int lane = thread & 31;
  const int warp = thread >> 5;
  constexpr int kWarpsM = kCtaM / kWarpM;
  constexpr int kMmaM = kWarpM / 16;
  constexpr int kMmaN = kWarpN / 8;
  static_assert(kStageK % kMmaK == 0);
  const int warp_m = (warp % kWarpsM) * kWarpM;
  const int warp_n = (warp / kWarpsM) * kWarpN;
  const int m_base = blockIdx.y * kCtaM;
  const int n_base = blockIdx.x * kCtaN;
  const int n8_count = logical_n / 8;
  int accumulator[kMmaM][kMmaN][4] = {};

  // Predicated cp.async does not write invalid rows.  Zero both reusable A
  // stages once so the final partial-M CTA has exact zero padding.
  for (int byte = thread; byte < 2 * kCtaM * kStageK / 2;
       byte += blockDim.x) {
    reinterpret_cast<std::uint8_t*>(shared_a)[byte] = 0;
  }
  __syncthreads();

  auto issue_tile = [&](int stage, int k64) {
    for (int vector = thread; vector < kCtaM * kStageK / 32;
         vector += blockDim.x) {
      const int row = vector / (kStageK / 32);
      const int column = vector % (kStageK / 32);
      const bool valid = m_base + row < logical_m;
      const auto* source = reinterpret_cast<const uint4*>(packed_input) +
          (valid ? (m_base + row) * (logical_k / 32) +
                       k64 * (kStageK / 32) + column
                 : 0);
      copy_async_16(
          reinterpret_cast<uint4*>(shared_a[stage]) +
              row * (kStageK / 32) + column,
          source, valid);
    }
    for (int vector = thread; vector < kCtaN * kStageK / 32;
         vector += blockDim.x) {
      const int local_byte = vector * 16;
      const int sub_bytes = kCtaN * kMmaK / 2;
      const int sub = local_byte / sub_bytes;
      const int byte_in_sub = local_byte % sub_bytes;
      const int global_byte =
          (((k64 * (kStageK / kMmaK) + sub) * n8_count +
            n_base / 8) * 32 * 2 * 4) + byte_in_sub;
      copy_async_16(
          reinterpret_cast<uint4*>(shared_b[stage]) + vector,
          reinterpret_cast<const std::uint8_t*>(packed_weight) + global_byte,
          true);
    }
    commit_async();
  };

  issue_tile(0, 0);
  wait_async();
  __syncthreads();
  for (int k64 = 0; k64 < logical_k / kStageK; ++k64) {
    const int stage = k64 & 1;
    if (k64 + 1 < logical_k / kStageK) {
      issue_tile(stage ^ 1, k64 + 1);
    }
#pragma unroll
    for (int sub = 0; sub < kStageK / kMmaK; ++sub) {
#pragma unroll
      for (int n8 = 0; n8 < kMmaN; ++n8) {
        std::uint32_t b[2];
        const int local_n8 = warp_n / 8 + n8;
        const auto* fragment = reinterpret_cast<const std::uint32_t*>(
            shared_b[stage] + sub * kCtaN * kMmaK / 2) +
            (local_n8 * 32 + lane) * 2;
        b[0] = fragment[0];
        b[1] = fragment[1];
#pragma unroll
        for (int m16 = 0; m16 < kMmaM; ++m16) {
          std::uint32_t a[4];
          load_a_s4_tile<kStageK>(
              a, shared_a[stage], warp_m + m16 * 16, sub * kMmaK);
          mma_s4(accumulator[m16][n8], a, b);
        }
      }
    }
    if (k64 + 1 < logical_k / kStageK) {
      wait_async();
      __syncthreads();
    }
  }

  const int row_base = m_base + warp_m + lane / 4;
  const int column_base = n_base + warp_n + (lane & 3) * 2;
#pragma unroll
  for (int m16 = 0; m16 < kMmaM; ++m16) {
#pragma unroll
    for (int n8 = 0; n8 < kMmaN; ++n8) {
#pragma unroll
      for (int local = 0; local < 4; ++local) {
        const int row = row_base + m16 * 16 + ((local & 2) ? 8 : 0);
        const int column = column_base + n8 * 8 + (local & 1);
        if (row < logical_m) {
          const float value =
              (static_cast<float>(accumulator[m16][n8][local]) *
               weight_scale[column]) * input_scale[row];
          output[row * logical_n + column] = __float2bfloat16_rn(value);
        }
      }
    }
  }
}

template <
    int kCtaM, int kCtaN, int kWarpM, int kWarpN, int kStageK,
    int kStages = 2>
__global__ void mma_native_w4a8_scaled_kernel(
    const std::int8_t* __restrict__ input,
    const float* __restrict__ input_scale,
    const std::int32_t* __restrict__ packed_weight,
    const float* __restrict__ weight_scale,
    __nv_bfloat16* __restrict__ output,
    int logical_m, int logical_n, int logical_k) {
  static_assert(kStages >= 2 && kStages <= 4);
  __shared__ alignas(16) std::int8_t shared_a[kStages][kCtaM * kStageK];
  __shared__ alignas(16) std::uint8_t
      shared_b[kStages][kCtaN * kStageK / 2];
  const int thread = threadIdx.x;
  const int lane = thread & 31;
  const int warp = thread >> 5;
  constexpr int kWarpsM = kCtaM / kWarpM;
  constexpr int kMmaM = kWarpM / 16;
  constexpr int kMmaN = kWarpN / 8;
  static_assert(kStageK % kMmaK == 0);
  const int warp_m = (warp % kWarpsM) * kWarpM;
  const int warp_n = (warp / kWarpsM) * kWarpN;
  const int m_base = blockIdx.y * kCtaM;
  const int n_base = blockIdx.x * kCtaN;
  const int n8_count = logical_n / 8;
  int accumulator[kMmaM][kMmaN][4] = {};

  for (int byte = thread; byte < kStages * kCtaM * kStageK;
       byte += blockDim.x) {
    reinterpret_cast<std::int8_t*>(shared_a)[byte] = 0;
  }
  __syncthreads();

  auto issue_tile = [&](int stage, int k64) {
    for (int vector = thread; vector < kCtaM * kStageK / 16;
         vector += blockDim.x) {
      const int row = vector / (kStageK / 16);
      const int column = vector % (kStageK / 16);
      const bool valid = m_base + row < logical_m;
      const auto* source = reinterpret_cast<const uint4*>(input) +
          (valid ? (m_base + row) * (logical_k / 16) +
                       k64 * (kStageK / 16) + column
                 : 0);
      copy_async_16(
          reinterpret_cast<uint4*>(shared_a[stage]) +
              row * (kStageK / 16) + column,
          source, valid);
    }
    for (int vector = thread; vector < kCtaN * kStageK / 32;
         vector += blockDim.x) {
      const int local_byte = vector * 16;
      const int sub_bytes = kCtaN * kMmaK / 2;
      const int sub = local_byte / sub_bytes;
      const int byte_in_sub = local_byte % sub_bytes;
      const int global_byte =
          (((k64 * (kStageK / kMmaK) + sub) * n8_count +
            n_base / 8) * 32 * 2 * 4) + byte_in_sub;
      copy_async_16(
          reinterpret_cast<uint4*>(shared_b[stage]) + vector,
          reinterpret_cast<const std::uint8_t*>(packed_weight) + global_byte,
          true);
    }
    commit_async();
  };

  const int tile_count = logical_k / kStageK;
#pragma unroll
  for (int prologue = 0; prologue < kStages - 1; ++prologue) {
    if (prologue < tile_count) {
      issue_tile(prologue, prologue);
    }
  }
  wait_async_prior<kStages - 2>();
  __syncthreads();
  for (int k64 = 0; k64 < tile_count; ++k64) {
    const int stage = k64 % kStages;
    const int future = k64 + kStages - 1;
    if (future < tile_count) {
      issue_tile(future % kStages, future);
    }
#pragma unroll
    for (int sub = 0; sub < kStageK / kMmaK; ++sub) {
#pragma unroll
      for (int n8 = 0; n8 < kMmaN; ++n8) {
        const int local_n8 = warp_n / 8 + n8;
        const auto* fragment = reinterpret_cast<const std::uint32_t*>(
            shared_b[stage] + sub * kCtaN * kMmaK / 2) +
            (local_n8 * 32 + lane) * 2;
        const std::uint32_t compact[2] = {fragment[0], fragment[1]};
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          std::uint32_t b[2];
          expand_b_s8(b, compact[half], half);
#pragma unroll
          for (int m16 = 0; m16 < kMmaM; ++m16) {
            std::uint32_t a[4];
            load_a_s8_tile<kStageK>(
                a, shared_a[stage], warp_m + m16 * 16,
                sub * kMmaK + half * 32);
            mma_s8(accumulator[m16][n8], a, b);
          }
        }
      }
    }
    if (k64 + 1 < tile_count) {
      if (future < tile_count) {
        wait_async_prior<kStages - 2>();
      } else {
        // The final one/two prefetched groups must be fully visible; a fixed
        // wait_group<1> would not wait when only one group remains.
        wait_async_prior<0>();
      }
      __syncthreads();
    }
  }
  wait_async_prior<0>();

  const int row_base = m_base + warp_m + lane / 4;
  const int column_base = n_base + warp_n + (lane & 3) * 2;
#pragma unroll
  for (int m16 = 0; m16 < kMmaM; ++m16) {
#pragma unroll
    for (int n8 = 0; n8 < kMmaN; ++n8) {
#pragma unroll
      for (int local = 0; local < 4; ++local) {
        const int row = row_base + m16 * 16 + ((local & 2) ? 8 : 0);
        const int column = column_base + n8 * 8 + (local & 1);
        if (row < logical_m) {
          const float value =
              (static_cast<float>(accumulator[m16][n8][local]) *
               weight_scale[column]) * input_scale[row];
          output[row * logical_n + column] = __float2bfloat16_rn(value);
        }
      }
    }
  }
}

__global__ void mma_native_w4bf16_m16_float_kernel(
    const __nv_bfloat16* __restrict__ input,
    const std::int32_t* __restrict__ packed_weight,
    float* __restrict__ output, int logical_n, int logical_k) {
  const int lane = threadIdx.x & 31;
  const int n8 = blockIdx.x;
  float accumulator[4] = {};
  const int n8_count = logical_n / 8;

  for (int k64 = 0; k64 < logical_k / 64; ++k64) {
    const auto* fragment = reinterpret_cast<const std::uint32_t*>(
        packed_weight + ((k64 * n8_count + n8) * 32 + lane) * 2);
    const std::uint32_t compact[2] = {fragment[0], fragment[1]};
#pragma unroll
    for (int quarter = 0; quarter < 4; ++quarter) {
      std::uint32_t a[4];
      std::uint32_t b[2];
      load_a_bf16(a, input, logical_k, k64 * 64 + quarter * 16);
      expand_b_bf16(b, compact[quarter >> 1], quarter);
      mma_bf16(accumulator, a, b);
    }
  }
  store_accumulator_float(accumulator, output, logical_n, n8 * 8);
}

template <bool kIndependentQdq, int kAccumulatorGroups = 1>
__global__ void canonical_w4bf16_compact_m128n64k64_kernel(
    const __nv_bfloat16* __restrict__ input,
    const std::uint8_t* __restrict__ packed_weight,
    const float* __restrict__ weight_scale,
    __nv_bfloat16* __restrict__ output,
    int logical_m, int logical_n, int logical_k) {
  constexpr int kTileM = 128;
  constexpr int kTileN = 64;
  constexpr int kWarpTileM = 64;
  constexpr int kWarpTileN = 16;
  constexpr int kWarpsM = kTileM / kWarpTileM;
  __shared__ alignas(16) __nv_bfloat16
      shared_a[2][kTileM * kMmaK];
  __shared__ alignas(16) std::uint32_t
      shared_b[2][kTileN * kMmaK / 8];

  const int thread = threadIdx.x;
  const int lane = thread & 31;
  const int warp = thread >> 5;
  const int warp_m = (warp % kWarpsM) * kWarpTileM;
  const int warp_n = (warp / kWarpsM) * kWarpTileN;
  const int m_base = blockIdx.y * kTileM;
  const int n_base = blockIdx.x * kTileN;
  float accumulator[kAccumulatorGroups][4][2][4] = {};

  for (int element = thread; element < 2 * kTileM * kMmaK;
       element += blockDim.x) {
    reinterpret_cast<__nv_bfloat16*>(shared_a)[element] =
        __float2bfloat16_rn(0.0f);
  }
  __syncthreads();

  auto issue_tile = [&](int stage, int k64) {
    for (int vector = thread; vector < kTileM * kMmaK * 2 / 16;
         vector += blockDim.x) {
      const int row = vector / (kMmaK * 2 / 16);
      const int column = vector % (kMmaK * 2 / 16);
      const bool valid = m_base + row < logical_m;
      const auto* source = reinterpret_cast<const uint4*>(input) +
          (valid ? (m_base + row) * (logical_k * 2 / 16) +
                       k64 * (kMmaK * 2 / 16) + column
                 : 0);
      copy_async_16(
          reinterpret_cast<uint4*>(shared_a[stage]) +
              row * (kMmaK * 2 / 16) + column,
          source, valid);
    }

    // Read canonical rows in contiguous K-word order and scatter only inside
    // shared memory.  The resulting 2 KiB tile is the exact S4 MMA-register
    // layout and is reused by both M64 warp rows.
    for (int source_word = thread; source_word < kTileN * (kMmaK / 8);
         source_word += blockDim.x) {
      const int local_n = source_word / (kMmaK / 8);
      const int k_word = source_word % (kMmaK / 8);
      const int n8 = local_n / 8;
      const int column = local_n % 8;
      const int reg = k_word / 4;
      const int k_group = k_word % 4;
      const int fragment_lane = column * 4 + k_group;
      const int destination = (n8 * 32 + fragment_lane) * 2 + reg;
      const auto* source = reinterpret_cast<const std::uint32_t*>(
          packed_weight) +
          (n_base + local_n) * (logical_k / 8) + k64 * 8 + k_word;
      copy_async_4(&shared_b[stage][destination], source);
    }
    commit_async();
  };

  issue_tile(0, 0);
  wait_async();
  __syncthreads();
  for (int k64 = 0; k64 < logical_k / kMmaK; ++k64) {
    const int stage = k64 & 1;
    if (k64 + 1 < logical_k / kMmaK) {
      issue_tile(stage ^ 1, k64 + 1);
    }
#pragma unroll
    for (int n8 = 0; n8 < 2; ++n8) {
      const int local_n8 = warp_n / 8 + n8;
      const auto* fragment =
          shared_b[stage] + (local_n8 * 32 + lane) * 2;
      const std::uint32_t compact[2] = {fragment[0], fragment[1]};
#pragma unroll
      for (int quarter = 0; quarter < 4; ++quarter) {
        std::uint32_t b[2];
        if constexpr (kIndependentQdq) {
          const int scale_column =
              n_base + warp_n + n8 * 8 + lane / 4;
          expand_b_qdq_bf16(
              b, compact[quarter >> 1], quarter,
              weight_scale[scale_column], weight_scale[scale_column]);
        } else {
          expand_b_bf16(b, compact[quarter >> 1], quarter);
        }
#pragma unroll
        for (int m16 = 0; m16 < 4; ++m16) {
          std::uint32_t a[4];
          load_a_bf16_tile(
              a, shared_a[stage], warp_m + m16 * 16, quarter * 16);
          const int accumulator_group =
              (k64 * 4 + quarter) % kAccumulatorGroups;
          mma_bf16(accumulator[accumulator_group][m16][n8], a, b);
        }
      }
    }
    if (k64 + 1 < logical_k / kMmaK) {
      wait_async();
      __syncthreads();
    }
  }

  const int row_base = m_base + warp_m + lane / 4;
  const int column_base = n_base + warp_n + (lane & 3) * 2;
#pragma unroll
  for (int m16 = 0; m16 < 4; ++m16) {
#pragma unroll
    for (int n8 = 0; n8 < 2; ++n8) {
#pragma unroll
      for (int local = 0; local < 4; ++local) {
        const int row = row_base + m16 * 16 + ((local & 2) ? 8 : 0);
        const int column = column_base + n8 * 8 + (local & 1);
        if (row < logical_m) {
          float sum = 0.0f;
#pragma unroll
          for (int group = 0; group < kAccumulatorGroups; ++group) {
            sum += accumulator[group][m16][n8][local];
          }
          const float value =
              kIndependentQdq ? sum : sum * weight_scale[column];
          output[row * logical_n + column] = __float2bfloat16_rn(value);
        }
      }
    }
  }
}

// Small-M action-expert path.  A full M128 CTA wastes 7/8 of its tensor-core
// work for the fixed LIBERO flow shapes (M=8/10).  Four warps instead share one
// canonical W4 N64 tile and each produce an M16xN16 slice.  This keeps the exact
// per-channel scale/FP32-accumulate/BF16-epilogue contract of the M128 kernel
// while avoiding a second weight layout and any runtime repack.
template <bool kIndependentQdq, int kAccumulatorGroups = 1>
__global__ void canonical_w4bf16_compact_m16n64k64_kernel(
    const __nv_bfloat16* __restrict__ input,
    const std::uint8_t* __restrict__ packed_weight,
    const float* __restrict__ weight_scale,
    __nv_bfloat16* __restrict__ output,
    int logical_m, int logical_n, int logical_k) {
  constexpr int kTileM = 16;
  constexpr int kTileN = 64;
  constexpr int kWarpTileN = 16;
  __shared__ alignas(16) __nv_bfloat16
      shared_a[2][kTileM * kMmaK];
  __shared__ alignas(16) std::uint32_t
      shared_b[2][kTileN * kMmaK / 8];

  const int thread = threadIdx.x;
  const int lane = thread & 31;
  const int warp = thread >> 5;
  const int warp_n = warp * kWarpTileN;
  const int n_base = blockIdx.x * kTileN;
  float accumulator[kAccumulatorGroups][2][4] = {};

  // Predicated cp.async does not touch the destination.  Zero both stages once
  // so rows above logical_m are deterministic when M is 8 or 10.
  for (int element = thread; element < 2 * kTileM * kMmaK;
       element += blockDim.x) {
    reinterpret_cast<__nv_bfloat16*>(shared_a)[element] =
        __float2bfloat16_rn(0.0f);
  }
  __syncthreads();

  auto issue_tile = [&](int stage, int k64) {
    for (int vector = thread; vector < kTileM * kMmaK * 2 / 16;
         vector += blockDim.x) {
      const int row = vector / (kMmaK * 2 / 16);
      const int column = vector % (kMmaK * 2 / 16);
      const bool valid = row < logical_m;
      const auto* source = reinterpret_cast<const uint4*>(input) +
          (valid ? row * (logical_k * 2 / 16) +
                       k64 * (kMmaK * 2 / 16) + column
                 : 0);
      copy_async_16(
          reinterpret_cast<uint4*>(shared_a[stage]) +
              row * (kMmaK * 2 / 16) + column,
          source, valid);
    }

    for (int source_word = thread; source_word < kTileN * (kMmaK / 8);
         source_word += blockDim.x) {
      const int local_n = source_word / (kMmaK / 8);
      const int k_word = source_word % (kMmaK / 8);
      const int n8 = local_n / 8;
      const int column = local_n % 8;
      const int reg = k_word / 4;
      const int k_group = k_word % 4;
      const int fragment_lane = column * 4 + k_group;
      const int destination = (n8 * 32 + fragment_lane) * 2 + reg;
      const auto* source = reinterpret_cast<const std::uint32_t*>(
          packed_weight) +
          (n_base + local_n) * (logical_k / 8) + k64 * 8 + k_word;
      copy_async_4(&shared_b[stage][destination], source);
    }
    commit_async();
  };

  issue_tile(0, 0);
  wait_async();
  __syncthreads();
  for (int k64 = 0; k64 < logical_k / kMmaK; ++k64) {
    const int stage = k64 & 1;
    if (k64 + 1 < logical_k / kMmaK) {
      issue_tile(stage ^ 1, k64 + 1);
    }
#pragma unroll
    for (int n8 = 0; n8 < 2; ++n8) {
      const int local_n8 = warp_n / 8 + n8;
      const auto* fragment =
          shared_b[stage] + (local_n8 * 32 + lane) * 2;
      const std::uint32_t compact[2] = {fragment[0], fragment[1]};
#pragma unroll
      for (int quarter = 0; quarter < 4; ++quarter) {
        std::uint32_t a[4];
        std::uint32_t b[2];
        load_a_bf16_tile(a, shared_a[stage], 0, quarter * 16);
        if constexpr (kIndependentQdq) {
          const int scale_column =
              n_base + warp_n + n8 * 8 + lane / 4;
          expand_b_qdq_bf16(
              b, compact[quarter >> 1], quarter,
              weight_scale[scale_column], weight_scale[scale_column]);
        } else {
          expand_b_bf16(b, compact[quarter >> 1], quarter);
        }
        const int accumulator_group =
            (k64 * 4 + quarter) % kAccumulatorGroups;
        mma_bf16(accumulator[accumulator_group][n8], a, b);
      }
    }
    if (k64 + 1 < logical_k / kMmaK) {
      wait_async();
      __syncthreads();
    }
  }

  const int row_base = lane / 4;
  const int column_base = n_base + warp_n + (lane & 3) * 2;
#pragma unroll
  for (int n8 = 0; n8 < 2; ++n8) {
#pragma unroll
    for (int local = 0; local < 4; ++local) {
      const int row = row_base + ((local & 2) ? 8 : 0);
      const int column = column_base + n8 * 8 + (local & 1);
      if (row < logical_m) {
        float sum = 0.0f;
#pragma unroll
        for (int group = 0; group < kAccumulatorGroups; ++group) {
          sum += accumulator[group][n8][local];
        }
        const float value =
            kIndependentQdq ? sum : sum * weight_scale[column];
        output[row * logical_n + column] = __float2bfloat16_rn(value);
      }
    }
  }
}

// Exact-accumulation narrow-N variants.  One warp owns N8 or N16 while
// preserving the identical K64/quarter MMA order for every output.  N8 raises
// the frozen N=1024 flow grid from 64 to 128 CTAs, enough to cover all 108
// A100 SMs without the rounding changes caused by padding or split-K.
template <int kTileN, bool kIndependentQdq, int kAccumulatorGroups = 1>
__global__ void canonical_w4bf16_compact_m16_narrow_k64_kernel(
    const __nv_bfloat16* __restrict__ input,
    const std::uint8_t* __restrict__ packed_weight,
    const float* __restrict__ weight_scale,
    __nv_bfloat16* __restrict__ output,
    int logical_m, int logical_n, int logical_k) {
  constexpr int kTileM = 16;
  static_assert(
      kTileN == 8 || kTileN == 16 || kTileN == 32,
      "narrow tile must be N8/N16/N32");
  __shared__ alignas(16) __nv_bfloat16
      shared_a[2][kTileM * kMmaK];
  __shared__ alignas(16) std::uint32_t
      shared_b[2][kTileN * kMmaK / 8];

  const int thread = threadIdx.x;
  const int lane = thread & 31;
  const int n_base = blockIdx.x * kTileN;
  float accumulator[kAccumulatorGroups][kTileN / 8][4] = {};

  for (int element = thread; element < 2 * kTileM * kMmaK;
       element += blockDim.x) {
    reinterpret_cast<__nv_bfloat16*>(shared_a)[element] =
        __float2bfloat16_rn(0.0f);
  }
  __syncthreads();

  auto issue_tile = [&](int stage, int k64) {
    for (int vector = thread; vector < kTileM * kMmaK * 2 / 16;
         vector += blockDim.x) {
      const int row = vector / (kMmaK * 2 / 16);
      const int column = vector % (kMmaK * 2 / 16);
      const bool valid = row < logical_m;
      const auto* source = reinterpret_cast<const uint4*>(input) +
          (valid ? row * (logical_k * 2 / 16) +
                       k64 * (kMmaK * 2 / 16) + column
                 : 0);
      copy_async_16(
          reinterpret_cast<uint4*>(shared_a[stage]) +
              row * (kMmaK * 2 / 16) + column,
          source, valid);
    }
    for (int source_word = thread; source_word < kTileN * (kMmaK / 8);
         source_word += blockDim.x) {
      const int local_n = source_word / (kMmaK / 8);
      const int k_word = source_word % (kMmaK / 8);
      const int n8 = local_n / 8;
      const int column = local_n % 8;
      const int reg = k_word / 4;
      const int k_group = k_word % 4;
      const int fragment_lane = column * 4 + k_group;
      const int destination = (n8 * 32 + fragment_lane) * 2 + reg;
      const auto* source = reinterpret_cast<const std::uint32_t*>(
          packed_weight) +
          (n_base + local_n) * (logical_k / 8) + k64 * 8 + k_word;
      copy_async_4(&shared_b[stage][destination], source);
    }
    commit_async();
  };

  issue_tile(0, 0);
  wait_async();
  __syncthreads();
  for (int k64 = 0; k64 < logical_k / kMmaK; ++k64) {
    const int stage = k64 & 1;
    if (k64 + 1 < logical_k / kMmaK) {
      issue_tile(stage ^ 1, k64 + 1);
    }
#pragma unroll
    for (int n8 = 0; n8 < kTileN / 8; ++n8) {
      const auto* fragment = shared_b[stage] + (n8 * 32 + lane) * 2;
      const std::uint32_t compact[2] = {fragment[0], fragment[1]};
#pragma unroll
      for (int quarter = 0; quarter < 4; ++quarter) {
        std::uint32_t a[4];
        std::uint32_t b[2];
        load_a_bf16_tile(a, shared_a[stage], 0, quarter * 16);
        if constexpr (kIndependentQdq) {
          const int scale_column = n_base + n8 * 8 + lane / 4;
          expand_b_qdq_bf16(
              b, compact[quarter >> 1], quarter,
              weight_scale[scale_column], weight_scale[scale_column]);
        } else {
          expand_b_bf16(b, compact[quarter >> 1], quarter);
        }
        const int accumulator_group =
            (k64 * 4 + quarter) % kAccumulatorGroups;
        mma_bf16(accumulator[accumulator_group][n8], a, b);
      }
    }
    if (k64 + 1 < logical_k / kMmaK) {
      wait_async();
      __syncthreads();
    }
  }

  const int row_base = lane / 4;
  const int column_base = n_base + (lane & 3) * 2;
#pragma unroll
  for (int n8 = 0; n8 < kTileN / 8; ++n8) {
#pragma unroll
    for (int local = 0; local < 4; ++local) {
      const int row = row_base + ((local & 2) ? 8 : 0);
      const int column = column_base + n8 * 8 + (local & 1);
      if (row < logical_m) {
        float sum = 0.0f;
#pragma unroll
        for (int group = 0; group < kAccumulatorGroups; ++group) {
          sum += accumulator[group][n8][local];
        }
        const float value =
            kIndependentQdq ? sum : sum * weight_scale[column];
        output[row * logical_n + column] = __float2bfloat16_rn(value);
      }
    }
  }
}

__global__ void canonical_w4bf16_compact_m16n64k64_splitk_kernel(
    const __nv_bfloat16* __restrict__ input,
    const std::uint8_t* __restrict__ packed_weight,
    float* __restrict__ partial,
    int logical_m, int logical_n, int logical_k) {
  constexpr int kTileM = 16;
  constexpr int kTileN = 64;
  constexpr int kWarpTileN = 16;
  __shared__ alignas(16) __nv_bfloat16
      shared_a[2][kTileM * kMmaK];
  __shared__ alignas(16) std::uint32_t
      shared_b[2][kTileN * kMmaK / 8];

  const int thread = threadIdx.x;
  const int lane = thread & 31;
  const int warp = thread >> 5;
  const int warp_n = warp * kWarpTileN;
  const int n_base = blockIdx.x * kTileN;
  const int split = blockIdx.y;
  const int split_count = gridDim.y;
  const int total_k64 = logical_k / kMmaK;
  const int split_k64 = total_k64 / split_count;
  const int first_k64 = split * split_k64;
  float accumulator[2][4] = {};

  for (int element = thread; element < 2 * kTileM * kMmaK;
       element += blockDim.x) {
    reinterpret_cast<__nv_bfloat16*>(shared_a)[element] =
        __float2bfloat16_rn(0.0f);
  }
  __syncthreads();

  auto issue_tile = [&](int stage, int local_k64) {
    const int k64 = first_k64 + local_k64;
    for (int vector = thread; vector < kTileM * kMmaK * 2 / 16;
         vector += blockDim.x) {
      const int row = vector / (kMmaK * 2 / 16);
      const int column = vector % (kMmaK * 2 / 16);
      const bool valid = row < logical_m;
      const auto* source = reinterpret_cast<const uint4*>(input) +
          (valid ? row * (logical_k * 2 / 16) +
                       k64 * (kMmaK * 2 / 16) + column
                 : 0);
      copy_async_16(
          reinterpret_cast<uint4*>(shared_a[stage]) +
              row * (kMmaK * 2 / 16) + column,
          source, valid);
    }
    for (int source_word = thread; source_word < kTileN * (kMmaK / 8);
         source_word += blockDim.x) {
      const int local_n = source_word / (kMmaK / 8);
      const int k_word = source_word % (kMmaK / 8);
      const int n8 = local_n / 8;
      const int column = local_n % 8;
      const int reg = k_word / 4;
      const int k_group = k_word % 4;
      const int fragment_lane = column * 4 + k_group;
      const int destination = (n8 * 32 + fragment_lane) * 2 + reg;
      const auto* source = reinterpret_cast<const std::uint32_t*>(
          packed_weight) +
          (n_base + local_n) * (logical_k / 8) + k64 * 8 + k_word;
      copy_async_4(&shared_b[stage][destination], source);
    }
    commit_async();
  };

  issue_tile(0, 0);
  wait_async();
  __syncthreads();
  for (int local_k64 = 0; local_k64 < split_k64; ++local_k64) {
    const int stage = local_k64 & 1;
    if (local_k64 + 1 < split_k64) {
      issue_tile(stage ^ 1, local_k64 + 1);
    }
#pragma unroll
    for (int n8 = 0; n8 < 2; ++n8) {
      const int local_n8 = warp_n / 8 + n8;
      const auto* fragment =
          shared_b[stage] + (local_n8 * 32 + lane) * 2;
      const std::uint32_t compact[2] = {fragment[0], fragment[1]};
#pragma unroll
      for (int quarter = 0; quarter < 4; ++quarter) {
        std::uint32_t a[4];
        std::uint32_t b[2];
        load_a_bf16_tile(a, shared_a[stage], 0, quarter * 16);
        expand_b_bf16(b, compact[quarter >> 1], quarter);
        mma_bf16(accumulator[n8], a, b);
      }
    }
    if (local_k64 + 1 < split_k64) {
      wait_async();
      __syncthreads();
    }
  }

  const int row_base = lane / 4;
  const int column_base = n_base + warp_n + (lane & 3) * 2;
  const std::int64_t split_offset =
      static_cast<std::int64_t>(split) * logical_m * logical_n;
#pragma unroll
  for (int n8 = 0; n8 < 2; ++n8) {
#pragma unroll
    for (int local = 0; local < 4; ++local) {
      const int row = row_base + ((local & 2) ? 8 : 0);
      const int column = column_base + n8 * 8 + (local & 1);
      if (row < logical_m) {
        partial[split_offset +
                static_cast<std::int64_t>(row) * logical_n + column] =
            accumulator[n8][local];
      }
    }
  }
}

__global__ void reduce_splitk_scale_bf16_kernel(
    const float* __restrict__ partial,
    const float* __restrict__ weight_scale,
    __nv_bfloat16* __restrict__ output,
    int elements, int logical_n, int split_count) {
  for (int index = blockIdx.x * blockDim.x + threadIdx.x;
       index < elements; index += blockDim.x * gridDim.x) {
    float sum = 0.0f;
#pragma unroll
    for (int split = 0; split < 8; ++split) {
      if (split < split_count) {
        sum += partial[static_cast<std::int64_t>(split) * elements + index];
      }
    }
    output[index] = __float2bfloat16_rn(
        sum * weight_scale[index % logical_n]);
  }
}

void check_common(
    const torch::Tensor& packed_weight, const torch::Tensor& output,
    std::int64_t logical_k) {
  TORCH_CHECK(packed_weight.is_cuda() && output.is_cuda(),
              "MMA-native tensors must be CUDA");
  TORCH_CHECK(packed_weight.is_contiguous() && output.is_contiguous(),
              "MMA-native tensors must be contiguous");
  TORCH_CHECK(packed_weight.scalar_type() == torch::kInt32 &&
                  output.scalar_type() == torch::kInt32,
              "MMA-native weight/output must be INT32 storage");
  TORCH_CHECK(packed_weight.dim() == 4 && packed_weight.size(2) == 32 &&
                  packed_weight.size(3) == 2,
              "invalid MMA-native W4 fragment shape");
  TORCH_CHECK(logical_k > 0 && logical_k % 64 == 0 &&
                  packed_weight.size(0) == logical_k / 64,
              "invalid MMA-native logical K");
  const auto logical_n = packed_weight.size(1) * 8;
  TORCH_CHECK(output.dim() == 2 && output.size(0) == 16 &&
                  output.size(1) == logical_n,
              "MMA-native output must have shape [16, N]");
}

void check_weight(
    const torch::Tensor& packed_weight, std::int64_t logical_k) {
  TORCH_CHECK(packed_weight.is_cuda() && packed_weight.is_contiguous() &&
                  packed_weight.scalar_type() == torch::kInt32 &&
                  packed_weight.dim() == 4 && packed_weight.size(2) == 32 &&
                  packed_weight.size(3) == 2,
              "invalid CUDA MMA-native W4 fragment tensor");
  TORCH_CHECK(logical_k > 0 && logical_k % 64 == 0 &&
                  packed_weight.size(0) == logical_k / 64,
              "invalid MMA-native logical K");
}

}  // namespace

void mma_native_w4a4_m16_int32_out_cuda(
    torch::Tensor packed_input, torch::Tensor packed_weight,
    torch::Tensor output, std::int64_t logical_k) {
  check_common(packed_weight, output, logical_k);
  TORCH_CHECK(packed_input.is_cuda() && packed_input.is_contiguous() &&
                  packed_input.scalar_type() == torch::kUInt8 &&
                  packed_input.dim() == 2 && packed_input.size(0) == 16 &&
                  packed_input.size(1) * 2 == logical_k,
              "MMA-native A4 input must be packed uint8 [16, K/2]");
  TORCH_CHECK(packed_input.device() == packed_weight.device() &&
                  output.device() == packed_weight.device(),
              "MMA-native tensors must share a device");
  c10::cuda::CUDAGuard guard(packed_weight.device());
  mma_native_w4a4_m16_int32_kernel<<<
      packed_weight.size(1), 32, 0, c10::cuda::getCurrentCUDAStream()>>>(
      packed_input.data_ptr<std::uint8_t>(),
      packed_weight.data_ptr<std::int32_t>(),
      output.data_ptr<std::int32_t>(),
      static_cast<int>(output.size(1)), static_cast<int>(logical_k));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void mma_native_w4a8_m16_int32_out_cuda(
    torch::Tensor input, torch::Tensor packed_weight,
    torch::Tensor output, std::int64_t logical_k) {
  check_common(packed_weight, output, logical_k);
  TORCH_CHECK(input.is_cuda() && input.is_contiguous() &&
                  input.scalar_type() == torch::kInt8 && input.dim() == 2 &&
                  input.size(0) == 16 && input.size(1) == logical_k,
              "MMA-native A8 input must be int8 [16, K]");
  TORCH_CHECK(input.device() == packed_weight.device() &&
                  output.device() == packed_weight.device(),
              "MMA-native tensors must share a device");
  c10::cuda::CUDAGuard guard(packed_weight.device());
  mma_native_w4a8_m16_int32_kernel<<<
      packed_weight.size(1), 32, 0, c10::cuda::getCurrentCUDAStream()>>>(
      input.data_ptr<std::int8_t>(), packed_weight.data_ptr<std::int32_t>(),
      output.data_ptr<std::int32_t>(), static_cast<int>(output.size(1)),
      static_cast<int>(logical_k));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void mma_native_w4bf16_m16_float_out_cuda(
    torch::Tensor input, torch::Tensor packed_weight,
    torch::Tensor output, std::int64_t logical_k) {
  check_weight(packed_weight, logical_k);
  const auto logical_n = packed_weight.size(1) * 8;
  TORCH_CHECK(input.is_cuda() && input.is_contiguous() &&
                  input.scalar_type() == torch::kBFloat16 && input.dim() == 2 &&
                  input.size(0) == 16 && input.size(1) == logical_k,
              "MMA-native A16 input must be BF16 [16, K]");
  TORCH_CHECK(output.is_cuda() && output.is_contiguous() &&
                  output.scalar_type() == torch::kFloat32 && output.dim() == 2 &&
                  output.size(0) == 16 && output.size(1) == logical_n,
              "MMA-native A16 diagnostic output must be FP32 [16, N]");
  TORCH_CHECK(input.device() == packed_weight.device() &&
                  output.device() == packed_weight.device(),
              "MMA-native tensors must share a device");
  c10::cuda::CUDAGuard guard(packed_weight.device());
  mma_native_w4bf16_m16_float_kernel<<<
      packed_weight.size(1), 32, 0, c10::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(input.data_ptr<at::BFloat16>()),
      packed_weight.data_ptr<std::int32_t>(), output.data_ptr<float>(),
      static_cast<int>(logical_n), static_cast<int>(logical_k));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void mma_native_w4a4_scaled_out_cuda(
    torch::Tensor packed_input, torch::Tensor input_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor output, std::int64_t logical_k) {
  check_weight(packed_weight, logical_k);
  const auto logical_m = packed_input.size(0);
  const auto logical_n = packed_weight.size(1) * 8;
  TORCH_CHECK(logical_n % 32 == 0,
              "MMA-native scaled prototype requires N divisible by 32");
  TORCH_CHECK(packed_input.is_cuda() && packed_input.is_contiguous() &&
                  packed_input.scalar_type() == torch::kUInt8 &&
                  packed_input.dim() == 2 &&
                  packed_input.size(1) * 2 == logical_k,
              "invalid MMA-native packed A4 input");
  TORCH_CHECK(input_scale.is_cuda() && input_scale.is_contiguous() &&
                  input_scale.scalar_type() == torch::kFloat32 &&
                  input_scale.numel() == logical_m &&
                  weight_scale.is_cuda() && weight_scale.is_contiguous() &&
                  weight_scale.scalar_type() == torch::kFloat32 &&
                  weight_scale.numel() == logical_n,
              "invalid MMA-native A4 scales");
  TORCH_CHECK(output.is_cuda() && output.is_contiguous() &&
                  output.scalar_type() == torch::kBFloat16 &&
                  output.dim() == 2 && output.size(0) == logical_m &&
                  output.size(1) == logical_n,
              "invalid MMA-native A4 output");
  TORCH_CHECK(packed_input.device() == packed_weight.device() &&
                  input_scale.device() == packed_weight.device() &&
                  weight_scale.device() == packed_weight.device() &&
                  output.device() == packed_weight.device(),
              "MMA-native tensors must share a device");
  c10::cuda::CUDAGuard guard(packed_weight.device());
  if (logical_m > 64) {
    TORCH_CHECK(logical_n % 128 == 0,
                "large-M MMA-native kernel requires N divisible by 128");
    const dim3 grid(logical_n / 128, (logical_m + 127) / 128);
    mma_native_w4a4_scaled_kernel<128, 128, 64, 64, 128><<<
        grid, 128, 0, c10::cuda::getCurrentCUDAStream()>>>(
        packed_input.data_ptr<std::uint8_t>(), input_scale.data_ptr<float>(),
        packed_weight.data_ptr<std::int32_t>(), weight_scale.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(output.data_ptr<at::BFloat16>()),
        static_cast<int>(logical_m), static_cast<int>(logical_n),
        static_cast<int>(logical_k));
  } else {
    const dim3 grid(logical_n / 32, (logical_m + 63) / 64);
    mma_native_w4a4_scaled_kernel<64, 32, 32, 16, 64><<<
        grid, 128, 0, c10::cuda::getCurrentCUDAStream()>>>(
        packed_input.data_ptr<std::uint8_t>(), input_scale.data_ptr<float>(),
        packed_weight.data_ptr<std::int32_t>(), weight_scale.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(output.data_ptr<at::BFloat16>()),
        static_cast<int>(logical_m), static_cast<int>(logical_n),
        static_cast<int>(logical_k));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void mma_native_w4a8_scaled_out_cuda(
    torch::Tensor input, torch::Tensor input_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor output, std::int64_t logical_k) {
  check_weight(packed_weight, logical_k);
  const auto logical_m = input.size(0);
  const auto logical_n = packed_weight.size(1) * 8;
  TORCH_CHECK(logical_n % 32 == 0,
              "MMA-native scaled prototype requires N divisible by 32");
  TORCH_CHECK(input.is_cuda() && input.is_contiguous() &&
                  input.scalar_type() == torch::kInt8 && input.dim() == 2 &&
                  input.size(1) == logical_k,
              "invalid MMA-native A8 input");
  TORCH_CHECK(input_scale.is_cuda() && input_scale.is_contiguous() &&
                  input_scale.scalar_type() == torch::kFloat32 &&
                  input_scale.numel() == logical_m &&
                  weight_scale.is_cuda() && weight_scale.is_contiguous() &&
                  weight_scale.scalar_type() == torch::kFloat32 &&
                  weight_scale.numel() == logical_n,
              "invalid MMA-native A8 scales");
  TORCH_CHECK(output.is_cuda() && output.is_contiguous() &&
                  output.scalar_type() == torch::kBFloat16 &&
                  output.dim() == 2 && output.size(0) == logical_m &&
                  output.size(1) == logical_n,
              "invalid MMA-native A8 output");
  TORCH_CHECK(input.device() == packed_weight.device() &&
                  input_scale.device() == packed_weight.device() &&
                  weight_scale.device() == packed_weight.device() &&
                  output.device() == packed_weight.device(),
              "MMA-native tensors must share a device");
  c10::cuda::CUDAGuard guard(packed_weight.device());
  if (logical_m > 64) {
    TORCH_CHECK(logical_n % 128 == 0,
                "large-M MMA-native kernel requires N divisible by 128");
    const dim3 grid(logical_n / 128, (logical_m + 127) / 128);
    // A8 K=128 consumes the full 48 KiB static shared-memory budget and was
    // 26% slower on the frozen prefix shapes.  Keep the independently timed
    // K=64 stage while A4 benefits from K=128.
    mma_native_w4a8_scaled_kernel<128, 128, 64, 64, 64><<<
        grid, 128, 0, c10::cuda::getCurrentCUDAStream()>>>(
        input.data_ptr<std::int8_t>(), input_scale.data_ptr<float>(),
        packed_weight.data_ptr<std::int32_t>(), weight_scale.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(output.data_ptr<at::BFloat16>()),
        static_cast<int>(logical_m), static_cast<int>(logical_n),
        static_cast<int>(logical_k));
  } else {
    const dim3 grid(logical_n / 32, (logical_m + 63) / 64);
    mma_native_w4a8_scaled_kernel<64, 32, 32, 16, 64><<<
        grid, 128, 0, c10::cuda::getCurrentCUDAStream()>>>(
        input.data_ptr<std::int8_t>(), input_scale.data_ptr<float>(),
        packed_weight.data_ptr<std::int32_t>(), weight_scale.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(output.data_ptr<at::BFloat16>()),
        static_cast<int>(logical_m), static_cast<int>(logical_n),
        static_cast<int>(logical_k));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void mma_native_w4a8_scaled_variant_out_cuda(
    torch::Tensor input, torch::Tensor input_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor output, std::int64_t logical_k, std::int64_t variant) {
  check_weight(packed_weight, logical_k);
  const auto logical_m = input.size(0);
  const auto logical_n = packed_weight.size(1) * 8;
  TORCH_CHECK(
      logical_m == 544 && logical_n == 32768 && logical_k == 2048,
      "MMA-native W4A8 variants only support GateUp M544 N32768 K2048");
  TORCH_CHECK(
      input.is_cuda() && input.is_contiguous() &&
          input.scalar_type() == torch::kInt8 && input.dim() == 2 &&
          input.size(1) == logical_k &&
          input_scale.is_cuda() && input_scale.is_contiguous() &&
          input_scale.scalar_type() == torch::kFloat32 &&
          input_scale.numel() == logical_m &&
          weight_scale.is_cuda() && weight_scale.is_contiguous() &&
          weight_scale.scalar_type() == torch::kFloat32 &&
          weight_scale.numel() == logical_n &&
          output.is_cuda() && output.is_contiguous() &&
          output.scalar_type() == torch::kBFloat16 &&
          output.sizes() == torch::IntArrayRef({logical_m, logical_n}),
      "invalid MMA-native W4A8 variant tensors");
  TORCH_CHECK(
      input.device() == packed_weight.device() &&
          input_scale.device() == packed_weight.device() &&
          weight_scale.device() == packed_weight.device() &&
          output.device() == packed_weight.device(),
      "MMA-native W4A8 variant tensors must share one device");
  c10::cuda::CUDAGuard guard(packed_weight.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  if (variant == 0) {
    const dim3 grid(logical_n / 128, (logical_m + 127) / 128);
    mma_native_w4a8_scaled_kernel<128, 128, 64, 64, 64><<<
        grid, 128, 0, stream>>>(
        input.data_ptr<std::int8_t>(), input_scale.data_ptr<float>(),
        packed_weight.data_ptr<std::int32_t>(), weight_scale.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(output.data_ptr<at::BFloat16>()),
        static_cast<int>(logical_m), static_cast<int>(logical_n),
        static_cast<int>(logical_k));
  } else if (variant == 1) {
    // Match the production CUTLASS M64xN128 / warp64x64 decomposition while
    // retaining the MMA-native fragment bitstream.  This isolates the cost
    // of the native mainloop from the prior M128 scheduling choice.
    const dim3 grid(logical_n / 128, (logical_m + 63) / 64);
    mma_native_w4a8_scaled_kernel<64, 128, 64, 64, 64><<<
        grid, 64, 0, stream>>>(
        input.data_ptr<std::int8_t>(), input_scale.data_ptr<float>(),
        packed_weight.data_ptr<std::int32_t>(), weight_scale.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(output.data_ptr<at::BFloat16>()),
        static_cast<int>(logical_m), static_cast<int>(logical_n),
        static_cast<int>(logical_k));
  } else if (variant == 2) {
    const dim3 grid(logical_n / 128, (logical_m + 63) / 64);
    mma_native_w4a8_scaled_kernel<64, 128, 64, 64, 64, 3><<<
        grid, 64, 0, stream>>>(
        input.data_ptr<std::int8_t>(), input_scale.data_ptr<float>(),
        packed_weight.data_ptr<std::int32_t>(), weight_scale.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(output.data_ptr<at::BFloat16>()),
        static_cast<int>(logical_m), static_cast<int>(logical_n),
        static_cast<int>(logical_k));
  } else if (variant == 3) {
    const dim3 grid(logical_n / 128, (logical_m + 63) / 64);
    mma_native_w4a8_scaled_kernel<64, 128, 64, 64, 64, 4><<<
        grid, 64, 0, stream>>>(
        input.data_ptr<std::int8_t>(), input_scale.data_ptr<float>(),
        packed_weight.data_ptr<std::int32_t>(), weight_scale.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(output.data_ptr<at::BFloat16>()),
        static_cast<int>(logical_m), static_cast<int>(logical_n),
        static_cast<int>(logical_k));
  } else {
    TORCH_CHECK(false, "unknown MMA-native W4A8 GateUp variant: ", variant);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void canonical_w4bf16_compact_scaled_out_cuda(
    torch::Tensor input, torch::Tensor packed_weight,
    torch::Tensor weight_scale, torch::Tensor output,
    std::int64_t logical_k) {
  TORCH_CHECK(input.is_cuda() && packed_weight.is_cuda() &&
                  weight_scale.is_cuda() && output.is_cuda(),
              "compact canonical W4A16 tensors must be CUDA");
  TORCH_CHECK(input.is_contiguous() && packed_weight.is_contiguous() &&
                  weight_scale.is_contiguous() && output.is_contiguous(),
              "compact canonical W4A16 tensors must be contiguous");
  TORCH_CHECK(input.scalar_type() == torch::kBFloat16 &&
                  packed_weight.scalar_type() == torch::kUInt8 &&
                  weight_scale.scalar_type() == torch::kFloat32 &&
                  output.scalar_type() == torch::kBFloat16,
              "invalid compact canonical W4A16 dtypes");
  const auto logical_m = input.size(0);
  const auto logical_n = packed_weight.size(0);
  TORCH_CHECK(logical_k > 0 && logical_k % 64 == 0 &&
                  input.dim() == 2 && input.size(1) == logical_k &&
                  packed_weight.dim() == 2 &&
                  packed_weight.size(1) * 2 == logical_k &&
                  logical_n % 64 == 0,
              "invalid compact canonical W4A16 dimensions");
  TORCH_CHECK(weight_scale.numel() == logical_n && output.dim() == 2 &&
                  output.size(0) == logical_m && output.size(1) == logical_n,
              "compact canonical W4A16 output/scale mismatch");
  TORCH_CHECK(input.device() == packed_weight.device() &&
                  weight_scale.device() == packed_weight.device() &&
                  output.device() == packed_weight.device(),
              "compact canonical W4A16 tensors must share a device");
  c10::cuda::CUDAGuard guard(input.device());
  if (logical_m <= 16) {
    if (logical_n == 1024) {
      const dim3 grid(logical_n / 16, 1);
      canonical_w4bf16_compact_m16_narrow_k64_kernel<16, false><<<
          grid, 32, 0, c10::cuda::getCurrentCUDAStream()>>>(
          reinterpret_cast<const __nv_bfloat16*>(input.data_ptr<at::BFloat16>()),
          packed_weight.data_ptr<std::uint8_t>(), weight_scale.data_ptr<float>(),
          reinterpret_cast<__nv_bfloat16*>(output.data_ptr<at::BFloat16>()),
          static_cast<int>(logical_m), static_cast<int>(logical_n),
          static_cast<int>(logical_k));
    } else {
      const dim3 grid(logical_n / 64, 1);
      canonical_w4bf16_compact_m16n64k64_kernel<false><<<
          grid, 128, 0, c10::cuda::getCurrentCUDAStream()>>>(
          reinterpret_cast<const __nv_bfloat16*>(input.data_ptr<at::BFloat16>()),
          packed_weight.data_ptr<std::uint8_t>(), weight_scale.data_ptr<float>(),
          reinterpret_cast<__nv_bfloat16*>(output.data_ptr<at::BFloat16>()),
          static_cast<int>(logical_m), static_cast<int>(logical_n),
          static_cast<int>(logical_k));
    }
  } else {
    const dim3 grid(logical_n / 64, (logical_m + 127) / 128);
    canonical_w4bf16_compact_m128n64k64_kernel<false><<<
        grid, 256, 0, c10::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(input.data_ptr<at::BFloat16>()),
        packed_weight.data_ptr<std::uint8_t>(), weight_scale.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(output.data_ptr<at::BFloat16>()),
        static_cast<int>(logical_m), static_cast<int>(logical_n),
        static_cast<int>(logical_k));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void canonical_w4bf16_qdq_out_cuda(
    torch::Tensor input, torch::Tensor packed_weight,
    torch::Tensor weight_scale, torch::Tensor output,
    std::int64_t logical_k, std::int64_t accumulator_groups) {
  TORCH_CHECK(input.is_cuda() && packed_weight.is_cuda() &&
                  weight_scale.is_cuda() && output.is_cuda(),
              "independent-QDQ W4A16 tensors must be CUDA");
  TORCH_CHECK(input.is_contiguous() && packed_weight.is_contiguous() &&
                  weight_scale.is_contiguous() && output.is_contiguous(),
              "independent-QDQ W4A16 tensors must be contiguous");
  TORCH_CHECK(input.scalar_type() == torch::kBFloat16 &&
                  packed_weight.scalar_type() == torch::kUInt8 &&
                  weight_scale.scalar_type() == torch::kFloat32 &&
                  output.scalar_type() == torch::kBFloat16,
              "invalid independent-QDQ W4A16 dtypes");
  const auto logical_m = input.size(0);
  const auto logical_n = packed_weight.size(0);
  TORCH_CHECK(logical_k > 0 && logical_k % 64 == 0 && input.dim() == 2 &&
                  input.size(1) == logical_k && packed_weight.dim() == 2 &&
                  packed_weight.size(1) * 2 == logical_k &&
                  logical_n % 64 == 0,
              "invalid independent-QDQ W4A16 dimensions");
  TORCH_CHECK(weight_scale.numel() == logical_n && output.dim() == 2 &&
                  output.size(0) == logical_m && output.size(1) == logical_n,
              "independent-QDQ W4A16 output/scale mismatch");
  TORCH_CHECK(input.device() == packed_weight.device() &&
                  weight_scale.device() == packed_weight.device() &&
                  output.device() == packed_weight.device(),
              "independent-QDQ W4A16 tensors must share a device");
  TORCH_CHECK(accumulator_groups == 1 || accumulator_groups == 2 ||
                  accumulator_groups == 4 || accumulator_groups == 8,
              "independent-QDQ accumulator groups must be 1, 2, 4, or 8");
  c10::cuda::CUDAGuard guard(input.device());
#define LAUNCH_QDQ_NARROW(GROUPS)                                           \
  canonical_w4bf16_compact_m16_narrow_k64_kernel<8, true, GROUPS><<<       \
      dim3(logical_n / 8, 1), 32, 0,                                      \
      c10::cuda::getCurrentCUDAStream()>>>(                                \
      reinterpret_cast<const __nv_bfloat16*>(                              \
          input.data_ptr<at::BFloat16>()),                                  \
      packed_weight.data_ptr<std::uint8_t>(), weight_scale.data_ptr<float>(),\
      reinterpret_cast<__nv_bfloat16*>(output.data_ptr<at::BFloat16>()),    \
      static_cast<int>(logical_m), static_cast<int>(logical_n),             \
      static_cast<int>(logical_k))
#define LAUNCH_QDQ_M16(GROUPS)                                              \
  canonical_w4bf16_compact_m16n64k64_kernel<true, GROUPS><<<                \
      dim3(logical_n / 64, 1), 128, 0,                                     \
      c10::cuda::getCurrentCUDAStream()>>>(                                 \
      reinterpret_cast<const __nv_bfloat16*>(                               \
          input.data_ptr<at::BFloat16>()),                                  \
      packed_weight.data_ptr<std::uint8_t>(), weight_scale.data_ptr<float>(),\
      reinterpret_cast<__nv_bfloat16*>(output.data_ptr<at::BFloat16>()),    \
      static_cast<int>(logical_m), static_cast<int>(logical_n),             \
      static_cast<int>(logical_k))
#define LAUNCH_QDQ_M128(GROUPS)                                             \
  canonical_w4bf16_compact_m128n64k64_kernel<true, GROUPS><<<               \
      dim3(logical_n / 64, (logical_m + 127) / 128), 256, 0,                \
      c10::cuda::getCurrentCUDAStream()>>>(                                 \
      reinterpret_cast<const __nv_bfloat16*>(                               \
          input.data_ptr<at::BFloat16>()),                                  \
      packed_weight.data_ptr<std::uint8_t>(), weight_scale.data_ptr<float>(),\
      reinterpret_cast<__nv_bfloat16*>(output.data_ptr<at::BFloat16>()),    \
      static_cast<int>(logical_m), static_cast<int>(logical_n),             \
      static_cast<int>(logical_k))
  if (logical_m <= 16) {
    if (logical_n == 1024) {
      if (accumulator_groups == 1) LAUNCH_QDQ_NARROW(1);
      else if (accumulator_groups == 2) LAUNCH_QDQ_NARROW(2);
      else if (accumulator_groups == 4) LAUNCH_QDQ_NARROW(4);
      else LAUNCH_QDQ_NARROW(8);
    } else {
      if (accumulator_groups == 1) LAUNCH_QDQ_M16(1);
      else if (accumulator_groups == 2) LAUNCH_QDQ_M16(2);
      else if (accumulator_groups == 4) LAUNCH_QDQ_M16(4);
      else LAUNCH_QDQ_M16(8);
    }
  } else {
    if (accumulator_groups == 1) LAUNCH_QDQ_M128(1);
    else if (accumulator_groups == 2) LAUNCH_QDQ_M128(2);
    else if (accumulator_groups == 4) LAUNCH_QDQ_M128(4);
    else LAUNCH_QDQ_M128(8);
  }
#undef LAUNCH_QDQ_NARROW
#undef LAUNCH_QDQ_M16
#undef LAUNCH_QDQ_M128
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void canonical_w4bf16_compact_narrow_variant_out_cuda(
    torch::Tensor input, torch::Tensor packed_weight,
    torch::Tensor weight_scale, torch::Tensor output,
    std::int64_t logical_k, std::int64_t variant) {
  TORCH_CHECK(input.is_cuda() && packed_weight.is_cuda() &&
                  weight_scale.is_cuda() && output.is_cuda(),
              "compact narrow W4A16 tensors must be CUDA");
  TORCH_CHECK(input.is_contiguous() && packed_weight.is_contiguous() &&
                  weight_scale.is_contiguous() && output.is_contiguous(),
              "compact narrow W4A16 tensors must be contiguous");
  TORCH_CHECK(input.scalar_type() == torch::kBFloat16 &&
                  packed_weight.scalar_type() == torch::kUInt8 &&
                  weight_scale.scalar_type() == torch::kFloat32 &&
                  output.scalar_type() == torch::kBFloat16,
              "invalid compact narrow W4A16 dtypes");
  const auto logical_m = input.size(0);
  const auto logical_n = packed_weight.size(0);
  TORCH_CHECK(logical_m > 0 && logical_m <= 16 && logical_n == 1024 &&
                  logical_k > 0 && logical_k % 64 == 0 &&
                  input.dim() == 2 && input.size(1) == logical_k &&
                  packed_weight.dim() == 2 &&
                  packed_weight.size(1) * 2 == logical_k &&
                  weight_scale.numel() == logical_n && output.dim() == 2 &&
                  output.size(0) == logical_m && output.size(1) == logical_n,
              "narrow W4A16 variant supports M<=16/N1024/K64-aligned");
  TORCH_CHECK(input.device() == packed_weight.device() &&
                  weight_scale.device() == packed_weight.device() &&
                  output.device() == packed_weight.device(),
              "compact narrow W4A16 tensors must share a device");
  TORCH_CHECK(variant == 0 || variant == 1,
              "narrow W4A16 variant must be N16(0) or N8(1)");
  c10::cuda::CUDAGuard guard(input.device());
  const int tile_n = variant == 0 ? 16 : 8;
  const dim3 grid(logical_n / tile_n, 1);
  if (variant == 0) {
    canonical_w4bf16_compact_m16_narrow_k64_kernel<16, false><<<
        grid, 32, 0, c10::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(input.data_ptr<at::BFloat16>()),
        packed_weight.data_ptr<std::uint8_t>(), weight_scale.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(output.data_ptr<at::BFloat16>()),
        static_cast<int>(logical_m), static_cast<int>(logical_n),
        static_cast<int>(logical_k));
  } else {
    canonical_w4bf16_compact_m16_narrow_k64_kernel<8, false><<<
        grid, 32, 0, c10::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(input.data_ptr<at::BFloat16>()),
        packed_weight.data_ptr<std::uint8_t>(), weight_scale.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(output.data_ptr<at::BFloat16>()),
        static_cast<int>(logical_m), static_cast<int>(logical_n),
        static_cast<int>(logical_k));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void canonical_w4bf16_compact_small_m_variant_out_cuda(
    torch::Tensor input, torch::Tensor packed_weight,
    torch::Tensor weight_scale, torch::Tensor output,
    std::int64_t logical_k, std::int64_t variant) {
  TORCH_CHECK(input.is_cuda() && packed_weight.is_cuda() &&
                  weight_scale.is_cuda() && output.is_cuda(),
              "compact small-M W4A16 tensors must be CUDA");
  TORCH_CHECK(input.is_contiguous() && packed_weight.is_contiguous() &&
                  weight_scale.is_contiguous() && output.is_contiguous(),
              "compact small-M W4A16 tensors must be contiguous");
  TORCH_CHECK(input.scalar_type() == torch::kBFloat16 &&
                  packed_weight.scalar_type() == torch::kUInt8 &&
                  weight_scale.scalar_type() == torch::kFloat32 &&
                  output.scalar_type() == torch::kBFloat16,
              "invalid compact small-M W4A16 dtypes");
  const auto logical_m = input.size(0);
  const auto logical_n = packed_weight.size(0);
  TORCH_CHECK(logical_m > 0 && logical_m <= 16 &&
                  logical_k > 0 && logical_k % 64 == 0 &&
                  input.dim() == 2 && input.size(1) == logical_k &&
                  packed_weight.dim() == 2 &&
                  packed_weight.size(1) * 2 == logical_k &&
                  weight_scale.numel() == logical_n && output.dim() == 2 &&
                  output.size(0) == logical_m && output.size(1) == logical_n,
              "invalid compact small-M W4A16 dimensions");
  TORCH_CHECK(input.device() == packed_weight.device() &&
                  weight_scale.device() == packed_weight.device() &&
                  output.device() == packed_weight.device(),
              "compact small-M W4A16 tensors must share a device");
  TORCH_CHECK(variant >= 0 && variant <= 2,
              "small-M W4A16 variant must be N64(0), N32(1), or N16(2)");
  c10::cuda::CUDAGuard guard(input.device());
  if (variant == 0) {
    TORCH_CHECK(logical_n % 64 == 0, "N64 variant requires N divisible by 64");
    canonical_w4bf16_compact_m16n64k64_kernel<false><<<
        dim3(logical_n / 64, 1), 128, 0,
        c10::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(input.data_ptr<at::BFloat16>()),
        packed_weight.data_ptr<std::uint8_t>(), weight_scale.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(output.data_ptr<at::BFloat16>()),
        static_cast<int>(logical_m), static_cast<int>(logical_n),
        static_cast<int>(logical_k));
  } else if (variant == 1) {
    TORCH_CHECK(logical_n % 32 == 0, "N32 variant requires N divisible by 32");
    canonical_w4bf16_compact_m16_narrow_k64_kernel<32, false><<<
        dim3(logical_n / 32, 1), 32, 0,
        c10::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(input.data_ptr<at::BFloat16>()),
        packed_weight.data_ptr<std::uint8_t>(), weight_scale.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(output.data_ptr<at::BFloat16>()),
        static_cast<int>(logical_m), static_cast<int>(logical_n),
        static_cast<int>(logical_k));
  } else {
    TORCH_CHECK(logical_n % 16 == 0, "N16 variant requires N divisible by 16");
    canonical_w4bf16_compact_m16_narrow_k64_kernel<16, false><<<
        dim3(logical_n / 16, 1), 32, 0,
        c10::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(input.data_ptr<at::BFloat16>()),
        packed_weight.data_ptr<std::uint8_t>(), weight_scale.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(output.data_ptr<at::BFloat16>()),
        static_cast<int>(logical_m), static_cast<int>(logical_n),
        static_cast<int>(logical_k));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void canonical_w4bf16_qdq_small_m_variant_out_cuda(
    torch::Tensor input, torch::Tensor packed_weight,
    torch::Tensor weight_scale, torch::Tensor output,
    std::int64_t logical_k, std::int64_t variant) {
  TORCH_CHECK(input.is_cuda() && packed_weight.is_cuda() &&
                  weight_scale.is_cuda() && output.is_cuda(),
              "exact-QDQ small-M W4A16 tensors must be CUDA");
  TORCH_CHECK(input.is_contiguous() && packed_weight.is_contiguous() &&
                  weight_scale.is_contiguous() && output.is_contiguous(),
              "exact-QDQ small-M W4A16 tensors must be contiguous");
  TORCH_CHECK(input.scalar_type() == torch::kBFloat16 &&
                  packed_weight.scalar_type() == torch::kUInt8 &&
                  weight_scale.scalar_type() == torch::kFloat32 &&
                  output.scalar_type() == torch::kBFloat16,
              "invalid exact-QDQ small-M W4A16 dtypes");
  const auto logical_m = input.size(0);
  const auto logical_n = packed_weight.size(0);
  TORCH_CHECK(logical_m > 0 && logical_m <= 16 &&
                  logical_k > 0 && logical_k % 64 == 0 &&
                  input.dim() == 2 && input.size(1) == logical_k &&
                  packed_weight.dim() == 2 &&
                  packed_weight.size(1) * 2 == logical_k &&
                  weight_scale.numel() == logical_n && output.dim() == 2 &&
                  output.size(0) == logical_m && output.size(1) == logical_n,
              "invalid exact-QDQ small-M W4A16 dimensions");
  TORCH_CHECK(input.device() == packed_weight.device() &&
                  weight_scale.device() == packed_weight.device() &&
                  output.device() == packed_weight.device(),
              "exact-QDQ small-M W4A16 tensors must share a device");
  TORCH_CHECK(variant >= 0 && variant <= 3,
              "exact-QDQ small-M variant must be N64/N32/N16/N8");
  c10::cuda::CUDAGuard guard(input.device());
  if (variant == 0) {
    TORCH_CHECK(logical_n % 64 == 0, "N64 variant requires N divisible by 64");
    canonical_w4bf16_compact_m16n64k64_kernel<true, 1><<<
        dim3(logical_n / 64, 1), 128, 0,
        c10::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(input.data_ptr<at::BFloat16>()),
        packed_weight.data_ptr<std::uint8_t>(), weight_scale.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(output.data_ptr<at::BFloat16>()),
        static_cast<int>(logical_m), static_cast<int>(logical_n),
        static_cast<int>(logical_k));
  } else if (variant == 1) {
    TORCH_CHECK(logical_n % 32 == 0, "N32 variant requires N divisible by 32");
    canonical_w4bf16_compact_m16_narrow_k64_kernel<32, true, 1><<<
        dim3(logical_n / 32, 1), 32, 0,
        c10::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(input.data_ptr<at::BFloat16>()),
        packed_weight.data_ptr<std::uint8_t>(), weight_scale.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(output.data_ptr<at::BFloat16>()),
        static_cast<int>(logical_m), static_cast<int>(logical_n),
        static_cast<int>(logical_k));
  } else if (variant == 2) {
    TORCH_CHECK(logical_n % 16 == 0, "N16 variant requires N divisible by 16");
    canonical_w4bf16_compact_m16_narrow_k64_kernel<16, true, 1><<<
        dim3(logical_n / 16, 1), 32, 0,
        c10::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(input.data_ptr<at::BFloat16>()),
        packed_weight.data_ptr<std::uint8_t>(), weight_scale.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(output.data_ptr<at::BFloat16>()),
        static_cast<int>(logical_m), static_cast<int>(logical_n),
        static_cast<int>(logical_k));
  } else {
    TORCH_CHECK(logical_n % 8 == 0, "N8 variant requires N divisible by 8");
    canonical_w4bf16_compact_m16_narrow_k64_kernel<8, true, 1><<<
        dim3(logical_n / 8, 1), 32, 0,
        c10::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(input.data_ptr<at::BFloat16>()),
        packed_weight.data_ptr<std::uint8_t>(), weight_scale.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(output.data_ptr<at::BFloat16>()),
        static_cast<int>(logical_m), static_cast<int>(logical_n),
        static_cast<int>(logical_k));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void canonical_w4bf16_compact_splitk_scaled_out_cuda(
    torch::Tensor input, torch::Tensor packed_weight,
    torch::Tensor weight_scale, torch::Tensor workspace,
    torch::Tensor output, std::int64_t logical_k,
    std::int64_t split_count) {
  TORCH_CHECK(input.is_cuda() && packed_weight.is_cuda() &&
                  weight_scale.is_cuda() && workspace.is_cuda() &&
                  output.is_cuda(),
              "compact split-K W4A16 tensors must be CUDA");
  TORCH_CHECK(input.is_contiguous() && packed_weight.is_contiguous() &&
                  weight_scale.is_contiguous() && workspace.is_contiguous() &&
                  output.is_contiguous(),
              "compact split-K W4A16 tensors must be contiguous");
  TORCH_CHECK(input.scalar_type() == torch::kBFloat16 &&
                  packed_weight.scalar_type() == torch::kUInt8 &&
                  weight_scale.scalar_type() == torch::kFloat32 &&
                  workspace.scalar_type() == torch::kFloat32 &&
                  output.scalar_type() == torch::kBFloat16,
              "invalid compact split-K W4A16 dtypes");
  const auto logical_m = input.size(0);
  const auto logical_n = packed_weight.size(0);
  TORCH_CHECK(logical_m > 0 && logical_m <= 16 &&
                  logical_k > 0 && logical_k % 64 == 0 &&
                  input.dim() == 2 && input.size(1) == logical_k &&
                  packed_weight.dim() == 2 &&
                  packed_weight.size(1) * 2 == logical_k &&
                  logical_n % 64 == 0,
              "invalid compact split-K W4A16 dimensions");
  TORCH_CHECK(split_count == 2 || split_count == 4 || split_count == 8,
              "compact split-K count must be 2, 4, or 8");
  TORCH_CHECK((logical_k / 64) % split_count == 0,
              "compact split-K count must divide K/64");
  const auto elements = logical_m * logical_n;
  TORCH_CHECK(weight_scale.numel() == logical_n &&
                  workspace.numel() >= split_count * elements &&
                  output.dim() == 2 && output.size(0) == logical_m &&
                  output.size(1) == logical_n,
              "compact split-K W4A16 output/scale/workspace mismatch");
  TORCH_CHECK(input.device() == packed_weight.device() &&
                  input.device() == weight_scale.device() &&
                  input.device() == workspace.device() &&
                  input.device() == output.device(),
              "compact split-K W4A16 tensors must share a device");
  c10::cuda::CUDAGuard guard(input.device());
  const dim3 grid(logical_n / 64, split_count);
  canonical_w4bf16_compact_m16n64k64_splitk_kernel<<<
      grid, 128, 0, c10::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(input.data_ptr<at::BFloat16>()),
      packed_weight.data_ptr<std::uint8_t>(), workspace.data_ptr<float>(),
      static_cast<int>(logical_m), static_cast<int>(logical_n),
      static_cast<int>(logical_k));
  const int threads = 256;
  const int blocks = static_cast<int>((elements + threads - 1) / threads);
  reduce_splitk_scale_bf16_kernel<<<
      blocks, threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
      workspace.data_ptr<float>(), weight_scale.data_ptr<float>(),
      reinterpret_cast<__nv_bfloat16*>(output.data_ptr<at::BFloat16>()),
      static_cast<int>(elements), static_cast<int>(logical_n),
      static_cast<int>(split_count));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
