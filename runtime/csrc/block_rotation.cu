#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <cuda_bf16.h>
#include <cooperative_groups.h>
#include <mma.h>

#include <cstdint>

namespace {

constexpr int kBlock = 64;
constexpr int kTile = 16;
constexpr int kWarps = 4;
constexpr int kThreads = kWarps * 32;

constexpr int kBlock32 = 32;
constexpr int kWarps32 = 2;
constexpr int kThreads32 = kWarps32 * 32;
constexpr int kFlowGateRowsPerCta = 16;
// The fixed M=10 Flow GateUp boundary is dominated by the exact tanh-GELU
// and smooth division that feed the two WMMA consumer warps.  Use two extra
// producer warps to expose that scalar/SFU work without changing the WMMA
// reduction tree or any BF16 rounding point.  One CTA stages the full 16x32
// WMMA A tile; each thread owns two exact GELU/product/divide values while
// only the first two warps retain the reference MMA tree.  This halves the
// CTA count without the occupancy cost of a 512-thread block.
constexpr int kFlowGateThreads = 8 * 32;
// Large Prefix launches enough independent 16x32 blocks to saturate SM80
// without the extra producer warps that hide scalar work at Flow M=10.
// Four warps retain the identical two-warp WMMA tree while doubling CTA
// residency for the fixed M544/K16384 boundary.
constexpr int kPrefixGateThreads = 2 * 32;

__device__ __forceinline__ __nv_bfloat16 exact_gelu_tanh_bf16(
    __nv_bfloat16 input) {
  const float x = __bfloat162float(input);
  const float inner = 0.7978845608028654f * (x + 0.044715f * x * x * x);
  return __float2bfloat16_rn(0.5f * x * (1.0f + tanhf(inner)));
}

template <bool ApplyPermutation>
__global__ void rotate32_bf16_tensorcore_kernel(
    const __nv_bfloat16* input, const std::int32_t* permutation,
    const __nv_bfloat16* rotation, __nv_bfloat16* output,
    std::int64_t logical_columns, std::int64_t flattened_rows) {
#if __CUDA_ARCH__ >= 800
  using namespace nvcuda;
  const int warp = threadIdx.x >> 5;
  const std::int64_t row_start =
      static_cast<std::int64_t>(blockIdx.x) * kTile;
  const std::int64_t blocks_per_row = logical_columns / kBlock32;

  __shared__ __nv_bfloat16 a_tile[kTile * kTile];
  __shared__ float c_tile[kWarps32][kTile * kTile];

  wmma::fragment<wmma::accumulator, kTile, kTile, kTile, float> accumulator;
  wmma::fill_fragment(accumulator, 0.0f);

  // Treat every 32-wide output block as one row of the small GEMM.  The
  // zigzag gather is performed while staging A, so the standalone global
  // permutation and its BF16 materialization disappear.  The MMA reduction
  // remains BF16xBF16->FP32 and the output is rounded once to BF16, matching
  // the model-visible boundary of the original permute + matmul sequence.
  for (int k_start = 0; k_start < kBlock32; k_start += kTile) {
    for (int index = threadIdx.x; index < kTile * kTile;
         index += blockDim.x) {
      const int local_row = index / kTile;
      const int local_k = index - local_row * kTile;
      const std::int64_t flattened_row = row_start + local_row;
      __nv_bfloat16 value = __float2bfloat16(0.0f);
      if (flattened_row < flattened_rows) {
        const std::int64_t token = flattened_row / blocks_per_row;
        const std::int64_t feature_block =
            flattened_row - token * blocks_per_row;
        const int output_feature = static_cast<int>(
            feature_block * kBlock32 + k_start + local_k);
        const int source_feature =
            ApplyPermutation ? permutation[output_feature] : output_feature;
        value = input[token * logical_columns + source_feature];
      }
      a_tile[index] = value;
    }
    __syncthreads();

    wmma::fragment<wmma::matrix_a, kTile, kTile, kTile,
                   __nv_bfloat16, wmma::row_major>
        a_fragment;
    wmma::fragment<wmma::matrix_b, kTile, kTile, kTile,
                   __nv_bfloat16, wmma::row_major>
        b_fragment;
    wmma::load_matrix_sync(a_fragment, a_tile, kTile);
    wmma::load_matrix_sync(
        b_fragment, rotation + k_start * kBlock32 + warp * kTile,
        kBlock32);
    wmma::mma_sync(accumulator, a_fragment, b_fragment, accumulator);
    __syncthreads();
  }

  wmma::store_matrix_sync(
      c_tile[warp], accumulator, kTile, wmma::mem_row_major);
  __syncthreads();
  for (int index = threadIdx.x; index < kTile * kBlock32;
       index += blockDim.x) {
    const int local_row = index / kBlock32;
    const int column = index - local_row * kBlock32;
    const std::int64_t flattened_row = row_start + local_row;
    if (flattened_row < flattened_rows) {
      const int source_warp = column / kTile;
      const int source_column = column % kTile;
      const std::int64_t token = flattened_row / blocks_per_row;
      const std::int64_t feature_block =
          flattened_row - token * blocks_per_row;
      const int output_feature = static_cast<int>(
          feature_block * kBlock32 + column);
      output[token * logical_columns + output_feature] = __float2bfloat16_rn(
          c_tile[source_warp][local_row * kTile + source_column]);
    }
  }
#endif
}

// Fixed Flow MLP boundary: materialize the exact BF16 GELU(Gate)*Up value,
// apply QuantVLA's BF16 smooth division, and immediately consume that value
// as the A operand of the first 32x32 DuQuant rotation.  The visible BF16
// roundings and the WMMA reduction tree match the three-operation reference,
// while two full activation round trips and two launches disappear.
template <bool PermuteOutput>
__global__ void gate_up_product_smooth_rotate32_bf16_tensorcore_kernel(
    const __nv_bfloat16* gate_up, const __nv_bfloat16* smooth,
    const __nv_bfloat16* rotation, const std::int32_t* inverse_permutation,
    __nv_bfloat16* output,
    std::int64_t logical_columns, std::int64_t flattened_rows) {
#if __CUDA_ARCH__ >= 800
  using namespace nvcuda;
  const int warp = threadIdx.x >> 5;
  const std::int64_t row_start =
      static_cast<std::int64_t>(blockIdx.x) * kFlowGateRowsPerCta;
  const std::int64_t blocks_per_row = logical_columns / kBlock32;

  __shared__ __nv_bfloat16 a_tile[kTile * kTile];
  __shared__ float c_tile[kWarps32][kTile * kTile];

  wmma::fragment<wmma::accumulator, kTile, kTile, kTile, float> accumulator;
  if (warp < kWarps32) {
    wmma::fill_fragment(accumulator, 0.0f);
  }
  for (int k_start = 0; k_start < kBlock32; k_start += kTile) {
    for (int index = threadIdx.x; index < kTile * kTile;
         index += blockDim.x) {
      const int local_row = index / kTile;
      const int local_k = index - local_row * kTile;
      const std::int64_t flattened_row = row_start + local_row;
      __nv_bfloat16 value = __float2bfloat16(0.0f);
      if (local_row < kFlowGateRowsPerCta &&
          flattened_row < flattened_rows) {
        const std::int64_t token = flattened_row / blocks_per_row;
        const std::int64_t feature_block =
            flattened_row - token * blocks_per_row;
        const std::int64_t feature =
            feature_block * kBlock32 + k_start + local_k;
        const __nv_bfloat162 pair =
            reinterpret_cast<const __nv_bfloat162*>(
                gate_up + token * (2 * logical_columns))[feature];
        const __nv_bfloat16 activated =
            exact_gelu_tanh_bf16(__low2bfloat16(pair));
        const __nv_bfloat16 visible_product = __float2bfloat16_rn(
            __bfloat162float(activated) *
            __bfloat162float(__high2bfloat16(pair)));
        value = __float2bfloat16_rn(
            __bfloat162float(visible_product) /
            __bfloat162float(smooth[feature]));
      }
      a_tile[index] = value;
    }
    __syncthreads();

    if (warp < kWarps32) {
      wmma::fragment<wmma::matrix_a, kTile, kTile, kTile,
                     __nv_bfloat16, wmma::row_major>
          a_fragment;
      wmma::fragment<wmma::matrix_b, kTile, kTile, kTile,
                     __nv_bfloat16, wmma::row_major>
          b_fragment;
      wmma::load_matrix_sync(a_fragment, a_tile, kTile);
      wmma::load_matrix_sync(
          b_fragment, rotation + k_start * kBlock32 + warp * kTile,
          kBlock32);
      wmma::mma_sync(accumulator, a_fragment, b_fragment, accumulator);
    }
    __syncthreads();
  }

  if (warp < kWarps32) {
    wmma::store_matrix_sync(
        c_tile[warp], accumulator, kTile, wmma::mem_row_major);
  }
  __syncthreads();
  for (int index = threadIdx.x;
       index < kFlowGateRowsPerCta * kBlock32;
       index += blockDim.x) {
    const int local_row = index / kBlock32;
    const int column = index - local_row * kBlock32;
    const std::int64_t flattened_row = row_start + local_row;
    if (flattened_row < flattened_rows) {
      const int source_warp = column / kTile;
      const int source_column = column % kTile;
      const std::int64_t token = flattened_row / blocks_per_row;
      const std::int64_t feature_block =
          flattened_row - token * blocks_per_row;
      const int source_feature =
          static_cast<int>(feature_block * kBlock32 + column);
      const int destination_feature =
          PermuteOutput ? inverse_permutation[source_feature] : source_feature;
      output[token * logical_columns + destination_feature] =
          __float2bfloat16_rn(
              c_tile[source_warp][local_row * kTile + source_column]);
    }
  }
#endif
}

// Fixed Flow QuantVLA consumer.  A single CTA owns one token row so the
// permuted R2 output can stay in shared memory until the exact per-token
// power-of-two scale is known.  This removes the standalone permutation,
// BF16 R2 materialization, and quantization launches while preserving the
// two model-visible boundaries: FP32 WMMA accumulation is rounded to BF16
// before absmax/quantization, and the final signed A4 uses the same qmax=7
// and nearest-power-of-two scale as quantize_pow2_signed_warp_out.
template <int MaxColumns, int QMax, bool PackInt4, bool DualPlane,
          int QuantThreads = 256, bool PermuteInput = true,
          bool ProjectResidual = false, bool SparseA2 = false,
          int ProjectionAxes = 3>
__global__ void permute_rotate32_quantize_pow2_kernel(
    const __nv_bfloat16* input, const std::int32_t* permutation,
    const __nv_bfloat16* rotation, std::uint8_t* packed,
    std::uint8_t* high_plane,
    std::int8_t* qinput, float* scales,
    std::int64_t logical_columns, std::int64_t packed_columns,
    const float* residual_projection = nullptr,
    float* residual_output = nullptr,
    std::int32_t* sparse_metadata = nullptr) {
#if __CUDA_ARCH__ >= 800
  using namespace nvcuda;
  constexpr int kQuantThreads = QuantThreads;
  constexpr int kQuantWarps = kQuantThreads / 32;
  // A 256-thread CTA has eight warps.  The original implementation reused
  // the two-warp 16x32 rotation micro-kernel and left six warps idle during
  // every Tensor Core step.  Process four independent groups of 16 feature
  // blocks at once so all eight warps own one accumulator.  This preserves
  // the exact WMMA reduction and BF16 rounding boundary; it only exposes the
  // block-diagonal R2 parallelism that was previously serialized.
  constexpr int kConcurrentGroups = kQuantWarps / kWarps32;
  static_assert(
      kConcurrentGroups == 4 || kConcurrentGroups == 8 ||
      kConcurrentGroups == 16);
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int warp_group = warp / kWarps32;
  const int warp_in_group = warp - warp_group * kWarps32;
  const int group_thread = threadIdx.x - warp_group * (kWarps32 * 32);
  const std::int64_t token = blockIdx.x;
  const int blocks_per_row = static_cast<int>(logical_columns / kBlock32);

  __shared__ __nv_bfloat16 cached[MaxColumns];
  __shared__ __nv_bfloat16 a_tile[kConcurrentGroups][kTile * kTile];
  __shared__ float c_tile[kQuantWarps][kTile * kTile];
  __shared__ float warp_maxima[kQuantWarps];
  __shared__ float shared_scale;
  __shared__ std::uint8_t sparse_selectors[MaxColumns / 8];

  float local_max = 0.0f;
  constexpr int kBlocksPerIteration = kConcurrentGroups * kTile;
  for (int feature_group_base = 0; feature_group_base < blocks_per_row;
       feature_group_base += kBlocksPerIteration) {
    const int feature_group = feature_group_base + warp_group * kTile;
    wmma::fragment<wmma::accumulator, kTile, kTile, kTile, float>
        accumulator;
    wmma::fill_fragment(accumulator, 0.0f);
    if (feature_group < blocks_per_row) {
      // Every pair of warps owns an independent 16x32 R2 group.  The old
      // kernel populated all groups cooperatively and used a full-CTA barrier
      // before and after each 16-wide WMMA step.  Flow has only 64 feature
      // blocks, so those barriers made the four live groups wait for four
      // inactive groups.  Keep the exact same WMMA/BF16 boundary, but let the
      // 64 threads in each live group populate and consume only their own
      // shared tile.  Named barriers 1..8 are disjoint from __syncthreads'
      // barrier 0 used by the row-wide max reduction below.
      const int group_barrier = warp_group + 1;
      for (int k_start = 0; k_start < kBlock32; k_start += kTile) {
        if constexpr (!PermuteInput && MaxColumns == 4096 &&
                      QuantThreads == 512) {
          // The accepted Flow GateUp epilogue has already applied the frozen
          // permutation, so this fixed K4096 consumer reads contiguous R1
          // values.  Move two adjacent BF16 values per transaction while
          // retaining the identical row-major WMMA tile and reduction tree.
          constexpr int kPairsPerTile = kTile * kTile / 2;
          for (int pair_index = group_thread;
               pair_index < kPairsPerTile;
               pair_index += kWarps32 * 32) {
            const int local_row = pair_index / (kTile / 2);
            const int local_pair = pair_index - local_row * (kTile / 2);
            const int local_k = 2 * local_pair;
            const int feature_block = feature_group + local_row;
            const int output_feature =
                feature_block * kBlock32 + k_start + local_k;
            *reinterpret_cast<__nv_bfloat162*>(
                &a_tile[warp_group][local_row * kTile + local_k]) =
                *reinterpret_cast<const __nv_bfloat162*>(
                    input + token * logical_columns + output_feature);
          }
        } else {
          for (int tile_index = group_thread;
               tile_index < kTile * kTile;
               tile_index += kWarps32 * 32) {
            const int local_row = tile_index / kTile;
            const int local_k = tile_index - local_row * kTile;
            const int feature_block = feature_group + local_row;
            const int output_feature =
                feature_block * kBlock32 + k_start + local_k;
            const std::int64_t input_feature = PermuteInput
                ? static_cast<std::int64_t>(permutation[output_feature])
                : static_cast<std::int64_t>(output_feature);
            a_tile[warp_group][tile_index] =
                input[token * logical_columns + input_feature];
          }
        }
        asm volatile("bar.sync %0, 64;" : : "r"(group_barrier) : "memory");
        wmma::fragment<wmma::matrix_a, kTile, kTile, kTile,
                       __nv_bfloat16, wmma::row_major>
            a_fragment;
        wmma::fragment<wmma::matrix_b, kTile, kTile, kTile,
                       __nv_bfloat16, wmma::row_major>
            b_fragment;
        wmma::load_matrix_sync(
            a_fragment, a_tile[warp_group], kTile);
        wmma::load_matrix_sync(
            b_fragment,
            rotation + k_start * kBlock32 + warp_in_group * kTile,
            kBlock32);
        wmma::mma_sync(accumulator, a_fragment, b_fragment, accumulator);
        asm volatile("bar.sync %0, 64;" : : "r"(group_barrier) : "memory");
      }
      wmma::store_matrix_sync(
          c_tile[warp], accumulator, kTile, wmma::mem_row_major);
      asm volatile("bar.sync %0, 64;" : : "r"(group_barrier) : "memory");

      for (int tile_index = group_thread;
           tile_index < kTile * kBlock32;
           tile_index += kWarps32 * 32) {
        const int local_row = tile_index / kBlock32;
        const int column = tile_index - local_row * kBlock32;
        const int feature_block = feature_group + local_row;
        const int source_warp = warp_group * kWarps32 + column / kTile;
        const int source_column = column % kTile;
        const __nv_bfloat16 value = __float2bfloat16_rn(
            c_tile[source_warp][local_row * kTile + source_column]);
        const int feature = feature_block * kBlock32 + column;
        cached[feature] = value;
        local_max = fmaxf(local_max, fabsf(__bfloat162float(value)));
      }
    }
  }

  for (int offset = 16; offset > 0; offset >>= 1) {
    local_max = fmaxf(
        local_max, __shfl_down_sync(0xffffffffu, local_max, offset));
  }
  if (lane == 0) warp_maxima[warp] = local_max;
  __syncthreads();
  if (warp == 0) {
    float block_max = lane < kQuantWarps ? warp_maxima[lane] : 0.0f;
    for (int offset = 16; offset > 0; offset >>= 1) {
      block_max = fmaxf(
          block_max, __shfl_down_sync(0xffffffffu, block_max, offset));
    }
    if (lane == 0) {
      if constexpr (SparseA2) {
        shared_scale = fmaxf(block_max, 1.0e-8f);
      } else {
        const float raw_scale =
            __fdividef(fmaxf(block_max, 1.0e-8f), static_cast<float>(QMax));
        shared_scale = exp2f(nearbyintf(log2f(raw_scale)));
      }
      scales[token] = shared_scale;
    }
  }
  __syncthreads();
  const float scale = shared_scale;
  if constexpr (SparseA2) {
    // Match sparse_a2_pack_kernel's warp-local compressor directly on the
    // R2 values cached above.  The first implementation assigned one full
    // thread to every group of eight, which materialized q[8], magnitude[8]
    // and score[4] in each lane, then staged selectors through shared memory.
    // That register pressure made the otherwise faster sparse MMA path lose
    // its end-to-end advantage.  Here one warp owns one 64-value metadata
    // block: a pair of lanes owns each group of eight, and shuffles assemble
    // the identical selector and compressed values without another CTA-wide
    // barrier or shared-memory round trip.
    const int metadata_columns = static_cast<int>(logical_columns / 64);
    constexpr unsigned kHalfWarpMask = 0x0000ffffu;
    for (int block64 = warp; block64 < metadata_columns;
         block64 += kQuantWarps) {
      unsigned metadata_nibble = 0;
      if (lane < 16) {
        const int group_in_block = lane >> 1;
        const int half = lane & 1;
        const int group8 = block64 * 8 + group_in_block;
        int local_q[4] = {};
        float local_magnitude[4] = {};
#pragma unroll
        for (int index = 0; index < 4; ++index) {
          const float value = __bfloat162float(
              cached[group8 * 8 + 4 * half + index]);
          local_magnitude[index] = fabsf(value);
          local_q[index] = local_magnitude[index] > 0.5f * scale
                               ? (value < 0.0f ? -1 : 1)
                               : 0;
        }
        float local_score[2];
#pragma unroll
        for (int pair = 0; pair < 2; ++pair) {
          const int active =
              (local_q[2 * pair] != 0) + (local_q[2 * pair + 1] != 0);
          const int global_pair = 2 * half + pair;
          local_score[pair] =
              float(active) * 16.0f + local_magnitude[2 * pair] +
              local_magnitude[2 * pair + 1] -
              float(global_pair) * 1.0e-7f;
        }
        const float partner_score0 =
            __shfl_xor_sync(kHalfWarpMask, local_score[0], 1);
        const float partner_score1 =
            __shfl_xor_sync(kHalfWarpMask, local_score[1], 1);
        float score[4];
        score[0] = half == 0 ? local_score[0] : partner_score0;
        score[1] = half == 0 ? local_score[1] : partner_score1;
        score[2] = half == 0 ? partner_score0 : local_score[0];
        score[3] = half == 0 ? partner_score1 : local_score[1];
        int first = score[1] > score[0] ? 1 : 0;
        int second = 1 - first;
#pragma unroll
        for (int pair = 2; pair < 4; ++pair) {
          if (score[pair] > score[first]) {
            second = first;
            first = pair;
          } else if (score[pair] > score[second]) {
            second = pair;
          }
        }
        const int low = min(first, second);
        const int high = max(first, second);
        int q[8];
#pragma unroll
        for (int index = 0; index < 4; ++index) {
          const int partner_q =
              __shfl_xor_sync(kHalfWarpMask, local_q[index], 1);
          q[index] = half == 0 ? local_q[index] : partner_q;
          q[index + 4] = half == 0 ? partner_q : local_q[index];
        }
        if (half == 0) {
          metadata_nibble = unsigned(low | (high << 2));
          const std::uint16_t compressed =
              std::uint16_t(q[2 * low] & 0xf) |
              (std::uint16_t(q[2 * low + 1] & 0xf) << 4) |
              (std::uint16_t(q[2 * high] & 0xf) << 8) |
              (std::uint16_t(q[2 * high + 1] & 0xf) << 12);
          *reinterpret_cast<std::uint16_t*>(
              packed + token * packed_columns + group8 * 2) = compressed;
        }
      }
      std::uint32_t word = 0;
#pragma unroll
      for (int group = 0; group < 8; ++group) {
        word |= (__shfl_sync(0xffffffffu, metadata_nibble, 2 * group) &
                 0xfu)
                << (4 * group);
      }
      if (lane != 0) continue;
      int destination_row =
          int(token) / 16 * 16 + (int(token) % 8) * 2 +
          (int(token) % 16) / 8;
      int destination_column = block64;
      if (((destination_row & 1) == 0) &&
          ((destination_column & 1) == 1)) {
        ++destination_row;
        --destination_column;
      } else if (((destination_row & 1) == 1) &&
                 ((destination_column & 1) == 0)) {
        --destination_row;
        ++destination_column;
      }
      const std::int64_t stride = gridDim.x * 2LL;
      const std::int64_t offset =
          std::int64_t(destination_column / 2) * stride +
          std::int64_t(destination_row) * 2 + destination_column % 2;
      sparse_metadata[offset] = static_cast<std::int32_t>(word);
    }
  } else if constexpr (PackInt4) {
    for (std::int64_t packed_column = threadIdx.x;
         packed_column < packed_columns; packed_column += blockDim.x) {
      const std::int64_t first = 2 * packed_column;
      const int low = max(
          -QMax, min(QMax, __float2int_rn(
                              __bfloat162float(cached[first]) / scale)));
      int high = 0;
      if (first + 1 < logical_columns) {
        high = max(
            -QMax, min(QMax, __float2int_rn(
                                __bfloat162float(cached[first + 1]) / scale)));
      }
      packed[token * packed_columns + packed_column] =
          (static_cast<std::uint8_t>(low) & 0x0fU) |
          ((static_cast<std::uint8_t>(high) & 0x0fU) << 4);
    }

    // The final Flow Down A4 boundary already owns the exact rounded R2
    // activation, row scale, and signed quantization code.  Project its QDQ
    // residual into the frozen three-dimensional rotation subspace here,
    // while those values are resident, instead of materializing a BF16 R2
    // tensor, unpacking A4, and launching an einsum.  One CTA owns one token;
    // the first five executed action tokens write disjoint [token, axis]
    // outputs, so the reduction is deterministic and needs no atomics.
    if constexpr (ProjectResidual) {
      if (token < 5) {
        float local_projection[ProjectionAxes] = {0.0f};
        for (std::int64_t column = threadIdx.x;
             column < logical_columns; column += blockDim.x) {
          const float value = __bfloat162float(cached[column]);
          const int quantized = max(
              -QMax, min(QMax, __float2int_rn(value / scale)));
          const float residual = static_cast<float>(quantized) * scale - value;
#pragma unroll
          for (int axis = 0; axis < ProjectionAxes; ++axis) {
            const std::int64_t projection_index =
                (token * ProjectionAxes + axis) * logical_columns + column;
            local_projection[axis] = fmaf(
                residual, residual_projection[projection_index],
                local_projection[axis]);
          }
        }

#pragma unroll
        for (int axis = 0; axis < ProjectionAxes; ++axis) {
          float sum = local_projection[axis];
          for (int offset = 16; offset > 0; offset >>= 1) {
            sum += __shfl_down_sync(0xffffffffu, sum, offset);
          }
          if (lane == 0) warp_maxima[warp] = sum;
          __syncthreads();
          if (warp == 0) {
            float block_sum = lane < kQuantWarps ? warp_maxima[lane] : 0.0f;
            for (int offset = 16; offset > 0; offset >>= 1) {
              block_sum +=
                  __shfl_down_sync(0xffffffffu, block_sum, offset);
            }
            if (lane == 0) {
              residual_output[token * ProjectionAxes + axis] = block_sum;
            }
          }
          __syncthreads();
        }
      }
    }
  } else if constexpr (DualPlane) {
    for (std::int64_t packed_column = threadIdx.x;
         packed_column < packed_columns; packed_column += blockDim.x) {
      const std::int64_t first = 2 * packed_column;
      const int first_quantized = max(
          -QMax, min(QMax, __float2int_rn(
                              __bfloat162float(cached[first]) / scale)));
      int second_quantized = 0;
      if (first + 1 < logical_columns) {
        second_quantized = max(
            -QMax, min(QMax, __float2int_rn(
                                __bfloat162float(cached[first + 1]) / scale)));
      }
      const std::uint8_t first_bits = static_cast<std::uint8_t>(
          static_cast<std::int8_t>(first_quantized));
      const std::uint8_t second_bits = static_cast<std::uint8_t>(
          static_cast<std::int8_t>(second_quantized));
      const std::int64_t output_index =
          token * packed_columns + packed_column;
      packed[output_index] =
          (first_bits & 0x0fU) | ((second_bits & 0x0fU) << 4);
      high_plane[output_index] =
          ((first_bits >> 4) & 0x0fU) |
          (((second_bits >> 4) & 0x0fU) << 4);
    }
  } else {
    for (std::int64_t column = threadIdx.x;
         column < logical_columns; column += blockDim.x) {
      const int quantized = max(
          -QMax, min(QMax, __float2int_rn(
                              __bfloat162float(cached[column]) / scale)));
      qinput[token * logical_columns + column] =
          static_cast<std::int8_t>(quantized);
    }
  }
#endif
}

// Exact fixed Flow-Down successor for K=4096.  The generic fused R2/A4
// producer rounds every WMMA result to BF16, writes all 4096 values to a
// shared row cache, reduces absmax, and reads that cache again to pack A4.
// With 512 threads and eight independent R2 groups, K=4096 is exactly one
// R2 iteration and every thread owns eight output scalars.  Keep those eight
// rounded values in registers across the row-scale reduction and exchange
// adjacent columns with a warp shuffle when packing.  This removes the
// 8-KiB shared cache and its write/read round trip without changing any
// model-visible BF16, Pow2-scale, rounding, or signed-nibble boundary.
__global__ void rotate32_quantize_pow2_int4_register_4096_kernel(
    const __nv_bfloat16* input, const __nv_bfloat16* rotation,
    std::uint8_t* packed, float* scales) {
#if __CUDA_ARCH__ >= 800
  using namespace nvcuda;
  constexpr int kColumns = 4096;
  constexpr int kPackedColumns = kColumns / 2;
  constexpr int kThreads = 512;
  constexpr int kWarps = kThreads / 32;
  constexpr int kConcurrentGroups = kWarps / kWarps32;
  constexpr int kBlocksPerGroup = kTile;
  constexpr int kValuesPerThread =
      (kBlocksPerGroup * kBlock32) / (kWarps32 * 32);
  static_assert(kConcurrentGroups == 8);
  static_assert(kConcurrentGroups * kBlocksPerGroup == kColumns / kBlock32);
  static_assert(kValuesPerThread == 8);

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int warp_group = warp / kWarps32;
  const int warp_in_group = warp - warp_group * kWarps32;
  const int group_thread = threadIdx.x - warp_group * (kWarps32 * 32);
  const int feature_group = warp_group * kBlocksPerGroup;
  const std::int64_t token = blockIdx.x;

  __shared__ __nv_bfloat16
      a_tile[kConcurrentGroups][kTile * kTile];
  __shared__ float c_tile[kWarps][kTile * kTile];
  __shared__ float warp_maxima[kWarps];
  __shared__ float shared_scale;

  wmma::fragment<wmma::accumulator, kTile, kTile, kTile, float>
      accumulator;
  wmma::fill_fragment(accumulator, 0.0f);
  const int group_barrier = warp_group + 1;
  for (int k_start = 0; k_start < kBlock32; k_start += kTile) {
    for (int tile_index = group_thread;
         tile_index < kTile * kTile;
         tile_index += kWarps32 * 32) {
      const int local_row = tile_index / kTile;
      const int local_k = tile_index - local_row * kTile;
      const int feature =
          (feature_group + local_row) * kBlock32 + k_start + local_k;
      a_tile[warp_group][tile_index] =
          input[token * kColumns + feature];
    }
    asm volatile("bar.sync %0, 64;" : : "r"(group_barrier) : "memory");
    wmma::fragment<wmma::matrix_a, kTile, kTile, kTile,
                   __nv_bfloat16, wmma::row_major>
        a_fragment;
    wmma::fragment<wmma::matrix_b, kTile, kTile, kTile,
                   __nv_bfloat16, wmma::row_major>
        b_fragment;
    wmma::load_matrix_sync(a_fragment, a_tile[warp_group], kTile);
    wmma::load_matrix_sync(
        b_fragment,
        rotation + k_start * kBlock32 + warp_in_group * kTile,
        kBlock32);
    wmma::mma_sync(accumulator, a_fragment, b_fragment, accumulator);
    asm volatile("bar.sync %0, 64;" : : "r"(group_barrier) : "memory");
  }
  wmma::store_matrix_sync(
      c_tile[warp], accumulator, kTile, wmma::mem_row_major);
  asm volatile("bar.sync %0, 64;" : : "r"(group_barrier) : "memory");

  __nv_bfloat16 rounded[kValuesPerThread];
  float local_max = 0.0f;
#pragma unroll
  for (int item = 0; item < kValuesPerThread; ++item) {
    const int tile_index = group_thread + item * (kWarps32 * 32);
    const int local_row = tile_index / kBlock32;
    const int column = tile_index - local_row * kBlock32;
    const int source_warp = warp_group * kWarps32 + column / kTile;
    const int source_column = column % kTile;
    const __nv_bfloat16 value = __float2bfloat16_rn(
        c_tile[source_warp][local_row * kTile + source_column]);
    rounded[item] = value;
    local_max = fmaxf(local_max, fabsf(__bfloat162float(value)));
  }

  for (int offset = 16; offset > 0; offset >>= 1) {
    local_max = fmaxf(
        local_max, __shfl_down_sync(0xffffffffu, local_max, offset));
  }
  if (lane == 0) warp_maxima[warp] = local_max;
  __syncthreads();
  if (warp == 0) {
    float block_max = lane < kWarps ? warp_maxima[lane] : 0.0f;
    for (int offset = 16; offset > 0; offset >>= 1) {
      block_max = fmaxf(
          block_max, __shfl_down_sync(0xffffffffu, block_max, offset));
    }
    if (lane == 0) {
      const float raw_scale =
          __fdividef(fmaxf(block_max, 1.0e-8f), 7.0f);
      shared_scale = exp2f(nearbyintf(log2f(raw_scale)));
      scales[token] = shared_scale;
    }
  }
  __syncthreads();
  const float scale = shared_scale;

#pragma unroll
  for (int item = 0; item < kValuesPerThread; ++item) {
    const float low_value = __bfloat162float(rounded[item]);
    // Every lane must participate in the full-mask shuffle.  Only even lanes
    // consume the adjacent value and own the resulting packed byte.
    const float high_value =
        __shfl_down_sync(0xffffffffu, low_value, 1);
    if ((lane & 1) == 0) {
      const int low = max(
          -7, min(7, __float2int_rn(low_value / scale)));
      const int high = max(
          -7, min(7, __float2int_rn(high_value / scale)));
      const int tile_index = group_thread + item * (kWarps32 * 32);
      const int local_row = tile_index / kBlock32;
      const int feature =
          (feature_group + local_row) * kBlock32 + lane;
      packed[token * kPackedColumns + feature / 2] =
          (static_cast<std::uint8_t>(low) & 0x0fU) |
          ((static_cast<std::uint8_t>(high) & 0x0fU) << 4);
    }
  }
#endif
}

// Exact fixed Prefix successor to the generic dual-plane path above.  Each
// of the 512 threads owns four adjacent BF16 pairs per R2 iteration and keeps
// all sixteen pairs in registers until the row-wide Pow2 scale is known.
// This removes the 16,384-element shared-memory cache and its write/read
// round trip without changing WMMA accumulation, BF16 rounding, max
// reduction, quantization, or the lossless low-U4/high-S4 representation.
template <int Threads, bool StageInputSlab = false>
__global__ void permute_rotate32_quantize_pow2_dual_register_kernel(
    const __nv_bfloat16* input, const std::int32_t* permutation,
    const __nv_bfloat16* rotation, std::uint8_t* low_plane,
    std::uint8_t* high_plane, float* scales) {
#if __CUDA_ARCH__ >= 800
  using namespace nvcuda;
  constexpr int kColumns = 16384;
  constexpr int kThreads = Threads;
  constexpr int kQuantWarps = kThreads / 32;
  constexpr int kConcurrentGroups = kQuantWarps / kWarps32;
  constexpr int kBlocksPerRow = kColumns / kBlock32;
  constexpr int kBlocksPerIteration = kConcurrentGroups * kTile;
  constexpr int kIterations = kBlocksPerRow / kBlocksPerIteration;
  constexpr int kPairsPerGroup =
      kConcurrentGroups * kTile * kBlock32 / 2;
  constexpr int kPairsPerThreadPerIteration = kPairsPerGroup / kThreads;
  constexpr int kRegisterPairs =
      kIterations * kPairsPerThreadPerIteration;
  static_assert(kThreads == 256 || kThreads == 512 || kThreads == 1024);
  static_assert(
      kConcurrentGroups == 4 || kConcurrentGroups == 8 ||
      kConcurrentGroups == 16);
  static_assert(kPairsPerThreadPerIteration == 4);
  static_assert(kRegisterPairs == kColumns / 2 / kThreads);

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int warp_group = warp / kWarps32;
  const int warp_in_group = warp - warp_group * kWarps32;
  const int token = blockIdx.x;

  __shared__ __nv_bfloat16
      a_tile[kConcurrentGroups][kTile * kTile];
  __shared__ float c_tile[kQuantWarps][kTile * kTile];
  // The QuantVLA permutation turns otherwise contiguous R2 inputs into
  // effectively random global loads.  The opt-in 1024-thread candidate reads
  // the complete 32-KiB row exactly once with coalesced accesses, then serves
  // every permuted WMMA tile from shared memory.  Production schedules that
  // do not request this candidate retain the original direct-global path.
  // The production 1024-thread Prefix path stages a complete row.  Keep the
  // slab 16-byte aligned so each thread can move eight adjacent BF16 values
  // with one 128-bit transaction instead of issuing eight scalar loads and
  // stores.  This changes only the transport into shared memory; the
  // permutation, WMMA order, BF16 rounding and quantization below are
  // unchanged.
  __shared__ __align__(16) __nv_bfloat16
      input_slab[StageInputSlab ? kColumns : 1];
  __shared__ float warp_maxima[kQuantWarps];
  __shared__ float shared_scale;

  if constexpr (StageInputSlab) {
    constexpr int kVectorBf16 = sizeof(uint4) / sizeof(__nv_bfloat16);
    constexpr int kVectorsPerRow = kColumns / kVectorBf16;
    const auto* input_vectors = reinterpret_cast<const uint4*>(
        input + token * kColumns);
    auto* slab_vectors = reinterpret_cast<uint4*>(input_slab);
    for (int vector_index = threadIdx.x; vector_index < kVectorsPerRow;
         vector_index += blockDim.x) {
      slab_vectors[vector_index] = input_vectors[vector_index];
    }
    __syncthreads();
  }

  __nv_bfloat162 register_pairs[kRegisterPairs];
  int register_index = 0;
  float local_max = 0.0f;

  for (int feature_group_base = 0; feature_group_base < kBlocksPerRow;
       feature_group_base += kBlocksPerIteration) {
    wmma::fragment<wmma::accumulator, kTile, kTile, kTile, float>
        accumulator;
    wmma::fill_fragment(accumulator, 0.0f);
#pragma unroll
    for (int k_start = 0; k_start < kBlock32; k_start += kTile) {
      for (int index = threadIdx.x;
           index < kConcurrentGroups * kTile * kTile;
           index += blockDim.x) {
        const int tile_group = index / (kTile * kTile);
        const int tile_index = index - tile_group * kTile * kTile;
        const int local_row = tile_index / kTile;
        const int local_k = tile_index - local_row * kTile;
        const int feature_block =
            feature_group_base + tile_group * kTile + local_row;
        const int output_feature =
            feature_block * kBlock32 + k_start + local_k;
        const int input_feature = permutation[output_feature];
        a_tile[tile_group][tile_index] = StageInputSlab
            ? input_slab[input_feature]
            : input[token * kColumns + input_feature];
      }
      __syncthreads();

      wmma::fragment<wmma::matrix_a, kTile, kTile, kTile,
                     __nv_bfloat16, wmma::row_major>
          a_fragment;
      wmma::fragment<wmma::matrix_b, kTile, kTile, kTile,
                     __nv_bfloat16, wmma::row_major>
          b_fragment;
      wmma::load_matrix_sync(a_fragment, a_tile[warp_group], kTile);
      wmma::load_matrix_sync(
          b_fragment,
          rotation + k_start * kBlock32 + warp_in_group * kTile,
          kBlock32);
      wmma::mma_sync(accumulator, a_fragment, b_fragment, accumulator);
      __syncthreads();
    }
    wmma::store_matrix_sync(
        c_tile[warp], accumulator, kTile, wmma::mem_row_major);
    __syncthreads();

    for (int pair_index = threadIdx.x; pair_index < kPairsPerGroup;
         pair_index += blockDim.x) {
      const int first_index = 2 * pair_index;
      const int tile_group = first_index / (kTile * kBlock32);
      const int tile_index = first_index - tile_group * kTile * kBlock32;
      const int local_row = tile_index / kBlock32;
      const int column = tile_index - local_row * kBlock32;
      const int source_warp = tile_group * kWarps32 + column / kTile;
      const int source_column = column % kTile;
      const __nv_bfloat16 first = __float2bfloat16_rn(
          c_tile[source_warp][local_row * kTile + source_column]);
      const int second_column = column + 1;
      const int second_warp =
          tile_group * kWarps32 + second_column / kTile;
      const __nv_bfloat16 second = __float2bfloat16_rn(
          c_tile[second_warp]
                [local_row * kTile + second_column % kTile]);
      register_pairs[register_index++] = __halves2bfloat162(first, second);
      local_max = fmaxf(local_max, fabsf(__bfloat162float(first)));
      local_max = fmaxf(local_max, fabsf(__bfloat162float(second)));
    }
    __syncthreads();
  }

  for (int offset = 16; offset > 0; offset >>= 1) {
    local_max = fmaxf(
        local_max, __shfl_down_sync(0xffffffffu, local_max, offset));
  }
  if (lane == 0) warp_maxima[warp] = local_max;
  __syncthreads();
  if (warp == 0) {
    float block_max = lane < kQuantWarps ? warp_maxima[lane] : 0.0f;
    for (int offset = 16; offset > 0; offset >>= 1) {
      block_max = fmaxf(
          block_max, __shfl_down_sync(0xffffffffu, block_max, offset));
    }
    if (lane == 0) {
      const float raw_scale =
          __fdividef(fmaxf(block_max, 1.0e-8f), 127.0f);
      shared_scale = exp2f(nearbyintf(log2f(raw_scale)));
      scales[token] = shared_scale;
    }
  }
  __syncthreads();
  const float scale = shared_scale;

  register_index = 0;
  for (int feature_group_base = 0; feature_group_base < kBlocksPerRow;
       feature_group_base += kBlocksPerIteration) {
    for (int pair_index = threadIdx.x; pair_index < kPairsPerGroup;
         pair_index += blockDim.x) {
      const int first_index = 2 * pair_index;
      const int tile_group = first_index / (kTile * kBlock32);
      const int tile_index = first_index - tile_group * kTile * kBlock32;
      const int local_row = tile_index / kBlock32;
      const int column = tile_index - local_row * kBlock32;
      const int feature_block =
          feature_group_base + tile_group * kTile + local_row;
      const int feature = feature_block * kBlock32 + column;
      const __nv_bfloat162 pair = register_pairs[register_index++];
      const int first_quantized = max(
          -127, min(127, __float2int_rn(
                              __bfloat162float(__low2bfloat16(pair)) / scale)));
      const int second_quantized = max(
          -127, min(127, __float2int_rn(
                              __bfloat162float(__high2bfloat16(pair)) / scale)));
      const std::uint8_t first_bits = static_cast<std::uint8_t>(
          static_cast<std::int8_t>(first_quantized));
      const std::uint8_t second_bits = static_cast<std::uint8_t>(
          static_cast<std::int8_t>(second_quantized));
      const int output_index = token * (kColumns / 2) + feature / 2;
      low_plane[output_index] =
          (first_bits & 0x0fU) | ((second_bits & 0x0fU) << 4);
      high_plane[output_index] =
          ((first_bits >> 4) & 0x0fU) |
          (((second_bits >> 4) & 0x0fU) << 4);
    }
  }
#endif
}

// Register-light fixed Prefix R2 tournament.  The accepted single-CTA
// kernel above retains all 16K rounded outputs until the row scale is known.
// That is traffic-free, but it also makes register residency the occupancy
// limiter.  This exact alternative partitions a row across independent CTAs,
// materializes the same BF16 boundary once, and performs the row-wide Pow2
// quantization in a second pass.  Max reduction is order-independent for the
// finite activations admitted by the runtime, so the emitted A8 planes and
// scale remain bit-for-bit identical.
template <int Threads, int Splits>
__global__ void permute_rotate32_dual_tiled_stage1_kernel(
    const __nv_bfloat16* input, const std::int32_t* permutation,
    const __nv_bfloat16* rotation, __nv_bfloat16* rounded_output,
    float* tile_maxima) {
#if __CUDA_ARCH__ >= 800
  using namespace nvcuda;
  constexpr int kColumns = 16384;
  constexpr int kBlocksPerRow = kColumns / kBlock32;
  constexpr int kQuantWarps = Threads / 32;
  constexpr int kConcurrentGroups = kQuantWarps / kWarps32;
  constexpr int kBlocksPerIteration = kConcurrentGroups * kTile;
  constexpr int kBlocksPerSplit = kBlocksPerRow / Splits;
  static_assert(Threads == 256 || Threads == 512);
  static_assert(Splits == 2 || Splits == 4);
  static_assert(kBlocksPerRow % Splits == 0);
  static_assert(kBlocksPerSplit % kBlocksPerIteration == 0);

  const int token = blockIdx.y;
  const int split = blockIdx.x;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int warp_group = warp / kWarps32;
  const int warp_in_group = warp - warp_group * kWarps32;
  const int split_begin = split * kBlocksPerSplit;
  const int split_end = split_begin + kBlocksPerSplit;

  __shared__ __nv_bfloat16
      a_tile[kConcurrentGroups][kTile * kTile];
  __shared__ float c_tile[kQuantWarps][kTile * kTile];
  __shared__ float warp_maxima[kQuantWarps];
  float local_max = 0.0f;

  for (int feature_group_base = split_begin;
       feature_group_base < split_end;
       feature_group_base += kBlocksPerIteration) {
    wmma::fragment<wmma::accumulator, kTile, kTile, kTile, float>
        accumulator;
    wmma::fill_fragment(accumulator, 0.0f);
#pragma unroll
    for (int k_start = 0; k_start < kBlock32; k_start += kTile) {
      for (int index = threadIdx.x;
           index < kConcurrentGroups * kTile * kTile;
           index += blockDim.x) {
        const int tile_group = index / (kTile * kTile);
        const int tile_index = index - tile_group * kTile * kTile;
        const int local_row = tile_index / kTile;
        const int local_k = tile_index - local_row * kTile;
        const int feature_block =
            feature_group_base + tile_group * kTile + local_row;
        const int output_feature =
            feature_block * kBlock32 + k_start + local_k;
        const int input_feature = permutation[output_feature];
        a_tile[tile_group][tile_index] =
            input[token * kColumns + input_feature];
      }
      __syncthreads();
      wmma::fragment<wmma::matrix_a, kTile, kTile, kTile,
                     __nv_bfloat16, wmma::row_major>
          a_fragment;
      wmma::fragment<wmma::matrix_b, kTile, kTile, kTile,
                     __nv_bfloat16, wmma::row_major>
          b_fragment;
      wmma::load_matrix_sync(a_fragment, a_tile[warp_group], kTile);
      wmma::load_matrix_sync(
          b_fragment,
          rotation + k_start * kBlock32 + warp_in_group * kTile,
          kBlock32);
      wmma::mma_sync(accumulator, a_fragment, b_fragment, accumulator);
      __syncthreads();
    }
    wmma::store_matrix_sync(
        c_tile[warp], accumulator, kTile, wmma::mem_row_major);
    __syncthreads();

    constexpr int kValuesPerGroup =
        kConcurrentGroups * kTile * kBlock32;
    for (int index = threadIdx.x; index < kValuesPerGroup;
         index += blockDim.x) {
      const int tile_group = index / (kTile * kBlock32);
      const int tile_index = index - tile_group * kTile * kBlock32;
      const int local_row = tile_index / kBlock32;
      const int column = tile_index - local_row * kBlock32;
      const int source_warp = tile_group * kWarps32 + column / kTile;
      const int source_column = column % kTile;
      const int feature_block =
          feature_group_base + tile_group * kTile + local_row;
      const int feature = feature_block * kBlock32 + column;
      const __nv_bfloat16 rounded = __float2bfloat16_rn(
          c_tile[source_warp][local_row * kTile + source_column]);
      rounded_output[token * kColumns + feature] = rounded;
      local_max = fmaxf(local_max, fabsf(__bfloat162float(rounded)));
    }
    __syncthreads();
  }

  for (int offset = 16; offset > 0; offset >>= 1) {
    local_max = fmaxf(
        local_max, __shfl_down_sync(0xffffffffu, local_max, offset));
  }
  if (lane == 0) warp_maxima[warp] = local_max;
  __syncthreads();
  if (warp == 0) {
    float block_max = lane < kQuantWarps ? warp_maxima[lane] : 0.0f;
    for (int offset = 16; offset > 0; offset >>= 1) {
      block_max = fmaxf(
          block_max, __shfl_down_sync(0xffffffffu, block_max, offset));
    }
    if (lane == 0) tile_maxima[token * Splits + split] = block_max;
  }
#endif
}

template <int Splits>
__global__ void permute_rotate32_dual_tiled_stage2_kernel(
    const __nv_bfloat16* rounded_input, const float* tile_maxima,
    std::uint8_t* low_plane, std::uint8_t* high_plane, float* scales) {
  constexpr int kColumns = 16384;
  constexpr int kPairs = kColumns / 2;
  const int token = blockIdx.x;
  __shared__ float shared_scale;
  if (threadIdx.x == 0) {
    float row_max = 0.0f;
#pragma unroll
    for (int split = 0; split < Splits; ++split) {
      row_max = fmaxf(row_max, tile_maxima[token * Splits + split]);
    }
    const float raw_scale =
        __fdividef(fmaxf(row_max, 1.0e-8f), 127.0f);
    shared_scale = exp2f(nearbyintf(log2f(raw_scale)));
    scales[token] = shared_scale;
  }
  __syncthreads();
  const float scale = shared_scale;
  for (int pair_index = threadIdx.x; pair_index < kPairs;
       pair_index += blockDim.x) {
    const __nv_bfloat162 pair =
        reinterpret_cast<const __nv_bfloat162*>(
            rounded_input + token * kColumns)[pair_index];
    const int first = max(
        -127, min(127, __float2int_rn(
                           __bfloat162float(__low2bfloat16(pair)) / scale)));
    const int second = max(
        -127, min(127, __float2int_rn(
                           __bfloat162float(__high2bfloat16(pair)) / scale)));
    const std::uint8_t first_bits = static_cast<std::uint8_t>(
        static_cast<std::int8_t>(first));
    const std::uint8_t second_bits = static_cast<std::uint8_t>(
        static_cast<std::int8_t>(second));
    const int output_index = token * kPairs + pair_index;
    low_plane[output_index] =
        (first_bits & 0x0fU) | ((second_bits & 0x0fU) << 4);
    high_plane[output_index] =
        ((first_bits >> 4) & 0x0fU) |
        (((second_bits >> 4) & 0x0fU) << 4);
  }
}

// Fixed pi0.5 Flow MLP boundary.  This preserves the exact BF16 R1 and R2
// rounding points while removing the launch boundary between them.  Phase 1
// uses the same 16-row CTA decomposition as the accepted GateUp/R1 kernel;
// after a cooperative grid barrier, one CTA per token performs R2, the Pow2
// scale reduction, and signed-A4 packing.
template <int MaxColumns = 4096, int Threads = 256>
__global__ void
gate_up_product_smooth_r1_permute_r2_quantize_pow2_int4_cooperative_kernel(
    const __nv_bfloat16* gate_up, const __nv_bfloat16* smooth,
    const __nv_bfloat16* rotation1,
    const std::int32_t* inverse_permutation,
    const __nv_bfloat16* rotation2, __nv_bfloat16* r1_workspace,
    std::uint8_t* packed, float* scales, std::int64_t logical_columns,
    std::int64_t token_rows) {
#if __CUDA_ARCH__ >= 800
  using namespace nvcuda;
  constexpr int kQuantWarps = Threads / 32;
  constexpr int kConcurrentGroups = kQuantWarps / kWarps32;
  static_assert(Threads == 256);
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const std::int64_t blocks_per_row = logical_columns / kBlock32;
  const std::int64_t flattened_rows = token_rows * blocks_per_row;

  // Phase 1: GELU(Gate)*Up, smooth, R1, then frozen zigzag scatter.
  const std::int64_t row_start =
      static_cast<std::int64_t>(blockIdx.x) * kFlowGateRowsPerCta;
  __shared__ __nv_bfloat16 phase1_a[kTile * kTile];
  __shared__ float phase1_c[kWarps32][kTile * kTile];
  wmma::fragment<wmma::accumulator, kTile, kTile, kTile, float>
      phase1_accumulator;
  if (warp < kWarps32) wmma::fill_fragment(phase1_accumulator, 0.0f);
  for (int k_start = 0; k_start < kBlock32; k_start += kTile) {
    for (int index = threadIdx.x; index < kTile * kTile;
         index += blockDim.x) {
      const int local_row = index / kTile;
      const int local_k = index - local_row * kTile;
      const std::int64_t flattened_row = row_start + local_row;
      __nv_bfloat16 value = __float2bfloat16(0.0f);
      if (local_row < kFlowGateRowsPerCta &&
          flattened_row < flattened_rows) {
        const std::int64_t token = flattened_row / blocks_per_row;
        const std::int64_t feature_block =
            flattened_row - token * blocks_per_row;
        const std::int64_t feature =
            feature_block * kBlock32 + k_start + local_k;
        const __nv_bfloat162 pair =
            reinterpret_cast<const __nv_bfloat162*>(
                gate_up + token * (2 * logical_columns))[feature];
        const __nv_bfloat16 activated =
            exact_gelu_tanh_bf16(__low2bfloat16(pair));
        const __nv_bfloat16 visible_product = __float2bfloat16_rn(
            __bfloat162float(activated) *
            __bfloat162float(__high2bfloat16(pair)));
        value = __float2bfloat16_rn(
            __bfloat162float(visible_product) /
            __bfloat162float(smooth[feature]));
      }
      phase1_a[index] = value;
    }
    __syncthreads();
    if (warp < kWarps32) {
      wmma::fragment<wmma::matrix_a, kTile, kTile, kTile,
                     __nv_bfloat16, wmma::row_major>
          a_fragment;
      wmma::fragment<wmma::matrix_b, kTile, kTile, kTile,
                     __nv_bfloat16, wmma::row_major>
          b_fragment;
      wmma::load_matrix_sync(a_fragment, phase1_a, kTile);
      wmma::load_matrix_sync(
          b_fragment,
          rotation1 + k_start * kBlock32 + warp * kTile, kBlock32);
      wmma::mma_sync(
          phase1_accumulator, a_fragment, b_fragment, phase1_accumulator);
    }
    __syncthreads();
  }
  if (warp < kWarps32) {
    wmma::store_matrix_sync(
        phase1_c[warp], phase1_accumulator, kTile, wmma::mem_row_major);
  }
  __syncthreads();
  for (int index = threadIdx.x;
       index < kFlowGateRowsPerCta * kBlock32;
       index += blockDim.x) {
    const int local_row = index / kBlock32;
    const int column = index - local_row * kBlock32;
    const std::int64_t flattened_row = row_start + local_row;
    if (flattened_row < flattened_rows) {
      const int source_warp = column / kTile;
      const int source_column = column % kTile;
      const std::int64_t token = flattened_row / blocks_per_row;
      const std::int64_t feature_block =
          flattened_row - token * blocks_per_row;
      const int source_feature =
          static_cast<int>(feature_block * kBlock32 + column);
      const int destination_feature = inverse_permutation[source_feature];
      r1_workspace[token * logical_columns + destination_feature] =
          __float2bfloat16_rn(
              phase1_c[source_warp]
                      [local_row * kTile + source_column]);
    }
  }

  cooperative_groups::this_grid().sync();
  if (blockIdx.x >= token_rows) return;

  // Phase 2: R2, exact BF16 materialization, Pow2 A4 scale and packing.
  const std::int64_t token = blockIdx.x;
  const int warp_group = warp / kWarps32;
  const int warp_in_group = warp - warp_group * kWarps32;
  __shared__ __nv_bfloat16 cached[MaxColumns];
  __shared__ __nv_bfloat16
      phase2_a[kConcurrentGroups][kTile * kTile];
  __shared__ float phase2_c[kQuantWarps][kTile * kTile];
  __shared__ float warp_maxima[kQuantWarps];
  __shared__ float shared_scale;
  float local_max = 0.0f;
  constexpr int kBlocksPerIteration = kConcurrentGroups * kTile;
  for (int feature_group_base = 0; feature_group_base < blocks_per_row;
       feature_group_base += kBlocksPerIteration) {
    const int feature_group = feature_group_base + warp_group * kTile;
    wmma::fragment<wmma::accumulator, kTile, kTile, kTile, float>
        accumulator;
    wmma::fill_fragment(accumulator, 0.0f);
    for (int k_start = 0; k_start < kBlock32; k_start += kTile) {
      for (int index = threadIdx.x;
           index < kConcurrentGroups * kTile * kTile;
           index += blockDim.x) {
        const int tile_group = index / (kTile * kTile);
        const int tile_index = index - tile_group * kTile * kTile;
        const int local_row = tile_index / kTile;
        const int local_k = tile_index - local_row * kTile;
        const int feature_block =
            feature_group_base + tile_group * kTile + local_row;
        __nv_bfloat16 value = __float2bfloat16(0.0f);
        if (feature_block < blocks_per_row) {
          const int feature =
              feature_block * kBlock32 + k_start + local_k;
          value = r1_workspace[token * logical_columns + feature];
        }
        phase2_a[tile_group][tile_index] = value;
      }
      __syncthreads();
      if (feature_group < blocks_per_row) {
        wmma::fragment<wmma::matrix_a, kTile, kTile, kTile,
                       __nv_bfloat16, wmma::row_major>
            a_fragment;
        wmma::fragment<wmma::matrix_b, kTile, kTile, kTile,
                       __nv_bfloat16, wmma::row_major>
            b_fragment;
        wmma::load_matrix_sync(a_fragment, phase2_a[warp_group], kTile);
        wmma::load_matrix_sync(
            b_fragment,
            rotation2 + k_start * kBlock32 + warp_in_group * kTile,
            kBlock32);
        wmma::mma_sync(accumulator, a_fragment, b_fragment, accumulator);
      }
      __syncthreads();
    }
    if (feature_group < blocks_per_row) {
      wmma::store_matrix_sync(
          phase2_c[warp], accumulator, kTile, wmma::mem_row_major);
    }
    __syncthreads();
    for (int index = threadIdx.x;
         index < kConcurrentGroups * kTile * kBlock32;
         index += blockDim.x) {
      const int tile_group = index / (kTile * kBlock32);
      const int tile_index = index - tile_group * kTile * kBlock32;
      const int local_row = tile_index / kBlock32;
      const int column = tile_index - local_row * kBlock32;
      const int feature_block =
          feature_group_base + tile_group * kTile + local_row;
      if (feature_block < blocks_per_row) {
        const int source_warp = tile_group * kWarps32 + column / kTile;
        const int source_column = column % kTile;
        const __nv_bfloat16 value = __float2bfloat16_rn(
            phase2_c[source_warp]
                    [local_row * kTile + source_column]);
        const int feature = feature_block * kBlock32 + column;
        cached[feature] = value;
        local_max = fmaxf(local_max, fabsf(__bfloat162float(value)));
      }
    }
    __syncthreads();
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    local_max = fmaxf(
        local_max, __shfl_down_sync(0xffffffffu, local_max, offset));
  }
  if (lane == 0) warp_maxima[warp] = local_max;
  __syncthreads();
  if (warp == 0) {
    float block_max = lane < kQuantWarps ? warp_maxima[lane] : 0.0f;
    for (int offset = 16; offset > 0; offset >>= 1) {
      block_max = fmaxf(
          block_max, __shfl_down_sync(0xffffffffu, block_max, offset));
    }
    if (lane == 0) {
      const float raw_scale =
          __fdividef(fmaxf(block_max, 1.0e-8f), 7.0f);
      shared_scale = exp2f(nearbyintf(log2f(raw_scale)));
      scales[token] = shared_scale;
    }
  }
  __syncthreads();
  const float scale = shared_scale;
  const std::int64_t packed_columns = logical_columns / 2;
  for (std::int64_t packed_column = threadIdx.x;
       packed_column < packed_columns; packed_column += blockDim.x) {
    const std::int64_t first = 2 * packed_column;
    const int low = max(
        -7, min(7, __float2int_rn(
                       __bfloat162float(cached[first]) / scale)));
    const int high = max(
        -7, min(7, __float2int_rn(
                       __bfloat162float(cached[first + 1]) / scale)));
    packed[token * packed_columns + packed_column] =
        (static_cast<std::uint8_t>(low) & 0x0fU) |
        ((static_cast<std::uint8_t>(high) & 0x0fU) << 4);
  }
#endif
}

__global__ void structured_spreading_rotation64_bf16_kernel(
    const __nv_bfloat16* input, const __nv_bfloat16* spreading_base,
    const std::int32_t* sequence, int sequence_length,
    __nv_bfloat16* output, std::int64_t logical_columns) {
  const std::int64_t blocks_per_row = logical_columns / kBlock;
  const std::int64_t flat_block = blockIdx.x;
  const std::int64_t row = flat_block / blocks_per_row;
  const std::int64_t feature_block = flat_block - row * blocks_per_row;
  const std::int64_t offset = row * logical_columns + feature_block * kBlock;
  const int lane = threadIdx.x;

  __shared__ float values[kBlock];
  __shared__ float permuted[kBlock];
  __shared__ float suffix[kBlock];
  __shared__ float result[kBlock];
  values[lane] = __bfloat162float(input[offset + lane]);
  __syncthreads();

  // Each fitted DuQuant R2 is a product of one or two exchanged spreading
  // bases.  The base has a prefix/suffix structure, so a row-vector multiply
  // needs O(64) arithmetic plus a parallel suffix scan instead of a dense
  // 64x64 GEMM.  Keep FP32 state between factors and round only at the same
  // model-visible BF16 output boundary.
  for (int step = 0; step < sequence_length; ++step) {
    const int channel = sequence[step];
    const int source = lane == 0 ? channel : (lane == channel ? 0 : lane);
    permuted[lane] = values[source];
    suffix[lane] =
        lane >= 1 && lane <= kBlock - 2
            ? permuted[lane] *
                  __bfloat162float(spreading_base[lane * kBlock + 1])
            : 0.0f;
    __syncthreads();
    for (int delta = 1; delta < kBlock; delta <<= 1) {
      const float addend = lane + delta < kBlock ? suffix[lane + delta] : 0.0f;
      __syncthreads();
      if (lane + delta < kBlock) suffix[lane] += addend;
      __syncthreads();
    }

    const float first =
        permuted[0] * __bfloat162float(spreading_base[lane]);
    float value;
    if (lane == 0) {
      value = first +
              permuted[kBlock - 2] *
                  __bfloat162float(
                      spreading_base[(kBlock - 2) * kBlock]);
    } else if (lane == 1) {
      value = first + suffix[1] +
              permuted[kBlock - 1] *
                  __bfloat162float(
                      spreading_base[(kBlock - 1) * kBlock + 1]);
    } else if (lane == kBlock - 1) {
      value = first + suffix[1] +
              permuted[kBlock - 1] *
                  __bfloat162float(
                      spreading_base[(kBlock - 1) * kBlock + kBlock - 1]);
    } else {
      value = first + suffix[lane] +
              permuted[lane - 1] *
                  __bfloat162float(
                      spreading_base[(lane - 1) * kBlock + lane]);
    }
    result[lane] = value;
    __syncthreads();
    const int destination =
        lane == 0 ? channel : (lane == channel ? 0 : lane);
    values[lane] = result[destination];
    __syncthreads();
  }
  output[offset + lane] = __float2bfloat16_rn(values[lane]);
}

// Prefix Down consumes a fitted block-32 R2 that is exactly one exchanged
// DuQuant spreading generator in every selected K=16384 layer of the frozen
// archive.  One warp owns one 32-wide feature block and evaluates that
// generator with shuffle scans.  The row stays resident until its Pow2 scale
// is known, so this replaces the dense WMMA rotation while preserving the
// same single BF16 boundary and lossless U4/S4 A8 carrier.
__global__ void
permute_structured_spreading32_quantize_pow2_dual_int4_kernel(
    const __nv_bfloat16* input, const std::int32_t* permutation,
    const __nv_bfloat16* spreading_base, const std::int32_t* sequence,
    int sequence_length, std::uint8_t* low_plane,
    std::uint8_t* high_plane, float* scales, int logical_columns) {
  constexpr int kStructuredThreads = 512;
  constexpr int kStructuredWarps = kStructuredThreads / 32;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x;
  const int blocks_per_row = logical_columns / kBlock32;

  __shared__ __nv_bfloat16 cached[16384];
  __shared__ float warp_maxima[kStructuredWarps];
  __shared__ float shared_scale;

  float local_max = 0.0f;
  for (int feature_block = warp; feature_block < blocks_per_row;
       feature_block += kStructuredWarps) {
    const int feature = feature_block * kBlock32 + lane;
    float value = __bfloat162float(
        input[static_cast<std::int64_t>(row) * logical_columns +
              permutation[feature]]);

    #pragma unroll
    for (int step = 0; step < 2; ++step) {
      if (step >= sequence_length) break;
      const int channel = sequence[step];
      const int source = lane == 0 ? channel : (lane == channel ? 0 : lane);
      const float permuted = __shfl_sync(0xffffffffu, value, source);
      float suffix =
          lane >= 1 && lane <= kBlock32 - 2
              ? permuted * __bfloat162float(
                               spreading_base[lane * kBlock32 + 1])
              : 0.0f;
      #pragma unroll
      for (int delta = 1; delta < kBlock32; delta <<= 1) {
        const float addend = __shfl_down_sync(
            0xffffffffu, suffix, delta);
        if (lane + delta < kBlock32) suffix += addend;
      }
      const float first =
          __shfl_sync(0xffffffffu, permuted, 0) *
          __bfloat162float(spreading_base[lane]);
      // Every lane must execute every full-mask shuffle.  Materialize the
      // four cross-lane values before the lane-specific formula instead of
      // placing shuffles inside divergent branches.
      const float permuted_prev =
          __shfl_up_sync(0xffffffffu, permuted, 1);
      const float permuted_30 =
          __shfl_sync(0xffffffffu, permuted, kBlock32 - 2);
      const float permuted_31 =
          __shfl_sync(0xffffffffu, permuted, kBlock32 - 1);
      const float suffix_1 = __shfl_sync(0xffffffffu, suffix, 1);
      float result;
      if (lane == 0) {
        result = first + permuted_30 * __bfloat162float(
                                          spreading_base[
                                              (kBlock32 - 2) * kBlock32]);
      } else if (lane == 1) {
        result = first + suffix + permuted_31 * __bfloat162float(
                                                  spreading_base[
                                                      (kBlock32 - 1) *
                                                          kBlock32 +
                                                      1]);
      } else if (lane == kBlock32 - 1) {
        result = first + suffix_1 +
                 permuted * __bfloat162float(
                     spreading_base[(kBlock32 - 1) * kBlock32 +
                                    kBlock32 - 1]);
      } else {
        result = first + suffix + permuted_prev * __bfloat162float(
                                                     spreading_base[
                                                         (lane - 1) *
                                                             kBlock32 +
                                                         lane]);
      }
      const int destination =
          lane == 0 ? channel : (lane == channel ? 0 : lane);
      value = __shfl_sync(0xffffffffu, result, destination);
    }
    const __nv_bfloat16 rounded = __float2bfloat16_rn(value);
    cached[feature] = rounded;
    local_max = fmaxf(local_max, fabsf(__bfloat162float(rounded)));
  }

  for (int offset = 16; offset > 0; offset >>= 1) {
    local_max = fmaxf(
        local_max, __shfl_down_sync(0xffffffffu, local_max, offset));
  }
  if (lane == 0) warp_maxima[warp] = local_max;
  __syncthreads();
  if (warp == 0) {
    float block_max = lane < kStructuredWarps ? warp_maxima[lane] : 0.0f;
    for (int offset = 16; offset > 0; offset >>= 1) {
      block_max = fmaxf(
          block_max, __shfl_down_sync(0xffffffffu, block_max, offset));
    }
    if (lane == 0) {
      const float raw_scale =
          __fdividef(fmaxf(block_max, 1.0e-8f), 127.0f);
      shared_scale = exp2f(nearbyintf(log2f(raw_scale)));
      scales[row] = shared_scale;
    }
  }
  __syncthreads();

  const float scale = shared_scale;
  const int packed_columns = logical_columns / 2;
  for (int packed_column = threadIdx.x; packed_column < packed_columns;
       packed_column += blockDim.x) {
    const int first = 2 * packed_column;
    const int first_quantized = max(
        -127, min(127, __float2int_rn(
                           __bfloat162float(cached[first]) / scale)));
    const int second_quantized = max(
        -127, min(127, __float2int_rn(
                           __bfloat162float(cached[first + 1]) / scale)));
    const std::uint8_t first_bits = static_cast<std::uint8_t>(
        static_cast<std::int8_t>(first_quantized));
    const std::uint8_t second_bits = static_cast<std::uint8_t>(
        static_cast<std::int8_t>(second_quantized));
    const std::int64_t output_index =
        static_cast<std::int64_t>(row) * packed_columns + packed_column;
    low_plane[output_index] =
        (first_bits & 0x0fU) | ((second_bits & 0x0fU) << 4);
    high_plane[output_index] =
        ((first_bits >> 4) & 0x0fU) |
        (((second_bits >> 4) & 0x0fU) << 4);
  }
}

template <bool ApplySmooth>
__global__ void rotate64_bf16_tensorcore_kernel(
    const __nv_bfloat16* input, const __nv_bfloat16* smooth,
    const __nv_bfloat16* rotation, __nv_bfloat16* output,
    std::int64_t logical_columns, std::int64_t flattened_rows) {
#if __CUDA_ARCH__ >= 800
  using namespace nvcuda;
  const int warp = threadIdx.x >> 5;
  const std::int64_t row_start =
      static_cast<std::int64_t>(blockIdx.x) * kTile;
  const std::int64_t blocks_per_row = logical_columns / kBlock;

  __shared__ __nv_bfloat16 a_tile[kTile * kTile];
  __shared__ float c_tile[kWarps][kTile * kTile];

  wmma::fragment<wmma::accumulator, kTile, kTile, kTile, float> accumulator;
  wmma::fill_fragment(accumulator, 0.0f);

  for (int k_start = 0; k_start < kBlock; k_start += kTile) {
    for (int index = threadIdx.x; index < kTile * kTile;
         index += blockDim.x) {
      const int local_row = index / kTile;
      const int local_k = index - local_row * kTile;
      const std::int64_t flattened_row = row_start + local_row;
      __nv_bfloat16 value = __float2bfloat16(0.0f);
      if (flattened_row < flattened_rows) {
        value = input[flattened_row * kBlock + k_start + local_k];
        if constexpr (ApplySmooth) {
          const std::int64_t feature =
              (flattened_row % blocks_per_row) * kBlock +
              k_start + local_k;
          value = __float2bfloat16_rn(
              __bfloat162float(value) /
              __bfloat162float(smooth[feature]));
        }
      }
      a_tile[index] = value;
    }
    __syncthreads();

    wmma::fragment<wmma::matrix_a, kTile, kTile, kTile,
                   __nv_bfloat16, wmma::row_major>
        a_fragment;
    wmma::fragment<wmma::matrix_b, kTile, kTile, kTile,
                   __nv_bfloat16, wmma::row_major>
        b_fragment;
    wmma::load_matrix_sync(a_fragment, a_tile, kTile);
    wmma::load_matrix_sync(
        b_fragment, rotation + k_start * kBlock + warp * kTile,
        kBlock);
    wmma::mma_sync(accumulator, a_fragment, b_fragment, accumulator);
    __syncthreads();
  }

  wmma::store_matrix_sync(
      c_tile[warp], accumulator, kTile, wmma::mem_row_major);
  __syncthreads();
  for (int index = threadIdx.x; index < kTile * kBlock;
       index += blockDim.x) {
    const int local_row = index / kBlock;
    const int column = index - local_row * kBlock;
    const std::int64_t flattened_row = row_start + local_row;
    if (flattened_row < flattened_rows) {
      const int source_warp = column / kTile;
      const int source_column = column % kTile;
      output[flattened_row * kBlock + column] = __float2bfloat16_rn(
          c_tile[source_warp][local_row * kTile + source_column]);
    }
  }
#endif
}

void check_rotation_tensors(
    const torch::Tensor& input, const torch::Tensor& rotation,
    const torch::Tensor& output) {
  TORCH_CHECK(input.is_cuda() && rotation.is_cuda() && output.is_cuda(),
              "rotation tensors must be CUDA");
  TORCH_CHECK(input.is_contiguous() && rotation.is_contiguous() &&
                  output.is_contiguous(),
              "rotation tensors must be contiguous");
  TORCH_CHECK(input.dim() == 2 && output.dim() == 2 &&
                  rotation.dim() == 2 &&
                  input.scalar_type() == torch::kBFloat16 &&
                  rotation.scalar_type() == torch::kBFloat16 &&
                  output.scalar_type() == torch::kBFloat16,
              "rotation requires BF16 [M,K], [64,64], [M,K]");
  TORCH_CHECK(input.sizes() == output.sizes() &&
                  rotation.size(0) == kBlock &&
                  rotation.size(1) == kBlock &&
                  input.size(1) % kBlock == 0,
              "rotation dimensions do not match the fixed block size");
  TORCH_CHECK(input.device() == rotation.device() &&
                  input.device() == output.device(),
              "rotation tensors must share one device");
}

}  // namespace

void rotate64_bf16_out_cuda(
    torch::Tensor input, torch::Tensor rotation, torch::Tensor output) {
  check_rotation_tensors(input, rotation, output);
  c10::cuda::CUDAGuard guard(input.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  const std::int64_t flattened_rows = input.numel() / kBlock;
  const int grid = static_cast<int>((flattened_rows + kTile - 1) / kTile);
  rotate64_bf16_tensorcore_kernel<false><<<grid, kThreads, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(
          input.data_ptr<at::BFloat16>()),
      nullptr,
      reinterpret_cast<const __nv_bfloat16*>(
          rotation.data_ptr<at::BFloat16>()),
      reinterpret_cast<__nv_bfloat16*>(output.data_ptr<at::BFloat16>()),
      input.size(1), flattened_rows);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void smooth_rotate64_bf16_out_cuda(
    torch::Tensor input, torch::Tensor smooth, torch::Tensor rotation,
    torch::Tensor output) {
  check_rotation_tensors(input, rotation, output);
  TORCH_CHECK(smooth.is_cuda() && smooth.is_contiguous() &&
                  smooth.dim() == 1 &&
                  smooth.scalar_type() == torch::kBFloat16 &&
                  smooth.numel() == input.size(1) &&
                  smooth.device() == input.device(),
              "smooth rotation requires a matching BF16 [K] scale");
  c10::cuda::CUDAGuard guard(input.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  const std::int64_t flattened_rows = input.numel() / kBlock;
  const int grid = static_cast<int>((flattened_rows + kTile - 1) / kTile);
  rotate64_bf16_tensorcore_kernel<true><<<grid, kThreads, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(
          input.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(
          smooth.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(
          rotation.data_ptr<at::BFloat16>()),
      reinterpret_cast<__nv_bfloat16*>(output.data_ptr<at::BFloat16>()),
      input.size(1), flattened_rows);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void structured_spreading_rotation64_bf16_out_cuda(
    torch::Tensor input, torch::Tensor spreading_base,
    torch::Tensor sequence, torch::Tensor output) {
  check_rotation_tensors(input, spreading_base, output);
  TORCH_CHECK(sequence.is_cuda() && sequence.is_contiguous() &&
                  sequence.dim() == 1 &&
                  sequence.scalar_type() == torch::kInt32 &&
                  sequence.device() == input.device() &&
                  sequence.numel() >= 1 && sequence.numel() <= 2,
              "structured rotation requires a CUDA INT32 sequence of length 1 or 2");
  c10::cuda::CUDAGuard guard(input.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  const std::int64_t blocks = input.numel() / kBlock;
  structured_spreading_rotation64_bf16_kernel<<<
      static_cast<int>(blocks), kBlock, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(
          input.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(
          spreading_base.data_ptr<at::BFloat16>()),
      sequence.data_ptr<std::int32_t>(), static_cast<int>(sequence.numel()),
      reinterpret_cast<__nv_bfloat16*>(output.data_ptr<at::BFloat16>()),
      input.size(1));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void permute_structured_spreading32_quantize_pow2_dual_int4_out_cuda(
    torch::Tensor input, torch::Tensor permutation,
    torch::Tensor spreading_base, torch::Tensor sequence,
    torch::Tensor low_plane, torch::Tensor high_plane,
    torch::Tensor scale) {
  TORCH_CHECK(
      input.is_cuda() && permutation.is_cuda() && spreading_base.is_cuda() &&
          sequence.is_cuda() && low_plane.is_cuda() && high_plane.is_cuda() &&
          scale.is_cuda(),
      "structured Prefix R2/A8 tensors must be CUDA");
  TORCH_CHECK(
      input.is_contiguous() && permutation.is_contiguous() &&
          spreading_base.is_contiguous() && sequence.is_contiguous() &&
          low_plane.is_contiguous() && high_plane.is_contiguous() &&
          scale.is_contiguous(),
      "structured Prefix R2/A8 tensors must be contiguous");
  TORCH_CHECK(
      input.scalar_type() == torch::kBFloat16 &&
          input.sizes() == torch::IntArrayRef({544, 16384}) &&
          permutation.scalar_type() == torch::kInt32 &&
          permutation.numel() == 16384 &&
          spreading_base.scalar_type() == torch::kBFloat16 &&
          spreading_base.sizes() == torch::IntArrayRef({32, 32}) &&
          sequence.scalar_type() == torch::kInt32 && sequence.dim() == 1 &&
          sequence.numel() >= 1 && sequence.numel() <= 2 &&
          low_plane.scalar_type() == torch::kUInt8 &&
          low_plane.sizes() == torch::IntArrayRef({544, 8192}) &&
          high_plane.scalar_type() == torch::kUInt8 &&
          high_plane.sizes() == low_plane.sizes() &&
          scale.scalar_type() == torch::kFloat32 && scale.numel() == 544,
      "structured Prefix R2/A8 requires fixed M544/K16384 tensors");
  const auto device = input.device();
  TORCH_CHECK(
      permutation.device() == device && spreading_base.device() == device &&
          sequence.device() == device && low_plane.device() == device &&
          high_plane.device() == device && scale.device() == device,
      "structured Prefix R2/A8 tensors must share one device");
  c10::cuda::CUDAGuard guard(device);
  const auto stream = c10::cuda::getCurrentCUDAStream();
  permute_structured_spreading32_quantize_pow2_dual_int4_kernel<<<
      544, 512, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(input.data_ptr<at::BFloat16>()),
      permutation.data_ptr<std::int32_t>(),
      reinterpret_cast<const __nv_bfloat16*>(
          spreading_base.data_ptr<at::BFloat16>()),
      sequence.data_ptr<std::int32_t>(), static_cast<int>(sequence.numel()),
      low_plane.data_ptr<std::uint8_t>(),
      high_plane.data_ptr<std::uint8_t>(), scale.data_ptr<float>(), 16384);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void permute_rotate32_bf16_out_cuda(
    torch::Tensor input, torch::Tensor permutation, torch::Tensor rotation,
    torch::Tensor output) {
  TORCH_CHECK(input.is_cuda() && permutation.is_cuda() &&
                  rotation.is_cuda() && output.is_cuda(),
              "permute-rotate tensors must be CUDA");
  TORCH_CHECK(input.is_contiguous() && permutation.is_contiguous() &&
                  rotation.is_contiguous() && output.is_contiguous(),
              "permute-rotate tensors must be contiguous");
  TORCH_CHECK(input.dim() == 2 && output.dim() == 2 &&
                  input.sizes() == output.sizes() &&
                  input.scalar_type() == torch::kBFloat16 &&
                  output.scalar_type() == torch::kBFloat16,
              "permute-rotate requires matching BF16 [M,K] tensors");
  TORCH_CHECK(permutation.dim() == 1 &&
                  permutation.scalar_type() == torch::kInt32 &&
                  permutation.numel() == input.size(1),
              "permute-rotate requires an INT32 length-K permutation");
  TORCH_CHECK(rotation.dim() == 2 &&
                  rotation.scalar_type() == torch::kBFloat16 &&
                  rotation.size(0) == kBlock32 &&
                  rotation.size(1) == kBlock32 &&
                  input.size(1) % kBlock32 == 0,
              "permute-rotate requires a BF16 32x32 rotation and K divisible by 32");
  TORCH_CHECK(input.device() == permutation.device() &&
                  input.device() == rotation.device() &&
                  input.device() == output.device(),
              "permute-rotate tensors must share one device");
  c10::cuda::CUDAGuard guard(input.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  const std::int64_t flattened_rows = input.numel() / kBlock32;
  const int grid = static_cast<int>((flattened_rows + kTile - 1) / kTile);
  rotate32_bf16_tensorcore_kernel<true><<<
      grid, kThreads32, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(
          input.data_ptr<at::BFloat16>()),
      permutation.data_ptr<std::int32_t>(),
      reinterpret_cast<const __nv_bfloat16*>(
          rotation.data_ptr<at::BFloat16>()),
      reinterpret_cast<__nv_bfloat16*>(output.data_ptr<at::BFloat16>()),
      input.size(1), flattened_rows);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void permute_rotate32_quantize_pow2_int4_out_cuda(
    torch::Tensor input, torch::Tensor permutation, torch::Tensor rotation,
    torch::Tensor packed, torch::Tensor scale) {
  TORCH_CHECK(input.is_cuda() && permutation.is_cuda() &&
                  rotation.is_cuda() && packed.is_cuda() && scale.is_cuda(),
              "fused R2 quantization tensors must be CUDA");
  TORCH_CHECK(input.is_contiguous() && permutation.is_contiguous() &&
                  rotation.is_contiguous() && packed.is_contiguous() &&
                  scale.is_contiguous(),
              "fused R2 quantization tensors must be contiguous");
  TORCH_CHECK(input.dim() == 2 &&
                  input.scalar_type() == torch::kBFloat16 &&
                  permutation.dim() == 1 &&
                  permutation.scalar_type() == torch::kInt32 &&
                  permutation.numel() == input.size(1) &&
                  rotation.dim() == 2 &&
                  rotation.scalar_type() == torch::kBFloat16 &&
                  rotation.size(0) == kBlock32 &&
                  rotation.size(1) == kBlock32 &&
                  packed.dim() == 2 &&
                  packed.scalar_type() == torch::kUInt8 &&
                  packed.size(0) == input.size(0) &&
                  packed.size(1) == (input.size(1) + 1) / 2 &&
                  scale.dim() == 1 &&
                  scale.scalar_type() == torch::kFloat32 &&
                  scale.numel() == input.size(0),
              "fused R2 quantization requires BF16 [M,K], INT32 [K], "
              "BF16 [32,32], UINT8 [M,K/2], FP32 [M]");
  TORCH_CHECK(input.size(1) % kBlock32 == 0 &&
                  input.size(1) <= 4096,
              "fused R2 quantization requires K divisible by 32 and <=4096");
  TORCH_CHECK(input.device() == permutation.device() &&
                  input.device() == rotation.device() &&
                  input.device() == packed.device() &&
                  input.device() == scale.device(),
              "fused R2 quantization tensors must share one device");
  c10::cuda::CUDAGuard guard(input.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  const auto columns = input.size(1);
  const auto packed_columns = packed.size(1);
  if (columns <= 2048) {
    // Flow has only ten token rows, so a 256-thread CTA leaves substantial
    // SM80 warp capacity unused.  Sixteen warps expose eight independent R2
    // feature groups per iteration while retaining one CTA per row (required
    // for the exact row-wise power-of-two scale and A4 packing boundary).
    permute_rotate32_quantize_pow2_kernel<2048, 7, true, false, 512><<<
        input.size(0), 512, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(
            input.data_ptr<at::BFloat16>()),
        permutation.data_ptr<std::int32_t>(),
        reinterpret_cast<const __nv_bfloat16*>(
            rotation.data_ptr<at::BFloat16>()),
        packed.data_ptr<std::uint8_t>(), nullptr, nullptr,
        scale.data_ptr<float>(), columns,
        packed_columns);
  } else {
    permute_rotate32_quantize_pow2_kernel<4096, 7, true, false><<<
        input.size(0), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(
            input.data_ptr<at::BFloat16>()),
        permutation.data_ptr<std::int32_t>(),
        reinterpret_cast<const __nv_bfloat16*>(
            rotation.data_ptr<at::BFloat16>()),
        packed.data_ptr<std::uint8_t>(), nullptr, nullptr,
        scale.data_ptr<float>(), columns,
        packed_columns);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void permute_rotate32_quantize_sparse_int2_out_cuda(
    torch::Tensor input, torch::Tensor permutation, torch::Tensor rotation,
    torch::Tensor packed, torch::Tensor scale, torch::Tensor metadata) {
  TORCH_CHECK(input.is_cuda() && permutation.is_cuda() &&
                  rotation.is_cuda() && packed.is_cuda() && scale.is_cuda() &&
                  metadata.is_cuda(),
              "fused sparse A2 tensors must be CUDA");
  TORCH_CHECK(input.is_contiguous() && permutation.is_contiguous() &&
                  rotation.is_contiguous() && packed.is_contiguous() &&
                  scale.is_contiguous() && metadata.is_contiguous(),
              "fused sparse A2 tensors must be contiguous");
  TORCH_CHECK(input.dim() == 2 && input.scalar_type() == torch::kBFloat16 &&
                  permutation.dim() == 1 &&
                  permutation.scalar_type() == torch::kInt32 &&
                  permutation.numel() == input.size(1) &&
                  rotation.dim() == 2 &&
                  rotation.scalar_type() == torch::kBFloat16 &&
                  rotation.size(0) == kBlock32 &&
                  rotation.size(1) == kBlock32 &&
                  packed.dim() == 2 && packed.scalar_type() == torch::kUInt8 &&
                  packed.size(0) == input.size(0) &&
                  packed.size(1) == input.size(1) / 4 &&
                  scale.dim() == 1 && scale.scalar_type() == torch::kFloat32 &&
                  scale.numel() == input.size(0) &&
                  metadata.dim() == 1 &&
                  metadata.scalar_type() == torch::kInt32 &&
                  metadata.numel() == input.size(0) * (input.size(1) / 64),
              "fused sparse A2 requires BF16 [M,K], INT32 [K], "
              "BF16 [32,32], UINT8 [M,K/4], FP32 [M], INT32 [M*K/64]");
  TORCH_CHECK(input.size(0) % 32 == 0 && input.size(1) % 64 == 0 &&
                  input.size(1) <= 2048,
              "fused sparse A2 requires M divisible by 32 and K <=2048 "
              "divisible by 64");
  TORCH_CHECK(input.device() == permutation.device() &&
                  input.device() == rotation.device() &&
                  input.device() == packed.device() &&
                  input.device() == scale.device() &&
                  input.device() == metadata.device(),
              "fused sparse A2 tensors must share one device");
  c10::cuda::CUDAGuard guard(input.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  permute_rotate32_quantize_pow2_kernel<
      2048, 1, false, false, 512, true, false, true><<<
      input.size(0), 512, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(
          input.data_ptr<at::BFloat16>()),
      permutation.data_ptr<std::int32_t>(),
      reinterpret_cast<const __nv_bfloat16*>(
          rotation.data_ptr<at::BFloat16>()),
      packed.data_ptr<std::uint8_t>(), nullptr, nullptr,
      scale.data_ptr<float>(), input.size(1), packed.size(1),
      nullptr, nullptr, metadata.data_ptr<std::int32_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void rotate32_quantize_pow2_int4_out_cuda(
    torch::Tensor input, torch::Tensor rotation,
    torch::Tensor packed, torch::Tensor scale) {
  TORCH_CHECK(
      input.is_cuda() && rotation.is_cuda() && packed.is_cuda() &&
          scale.is_cuda(),
      "fused R2/Pow2-A4 tensors must be CUDA");
  TORCH_CHECK(
      input.is_contiguous() && rotation.is_contiguous() &&
          packed.is_contiguous() && scale.is_contiguous(),
      "fused R2/Pow2-A4 tensors must be contiguous");
  TORCH_CHECK(
      input.dim() == 2 && input.scalar_type() == torch::kBFloat16 &&
          input.size(1) % kBlock32 == 0 && input.size(1) <= 4096 &&
          rotation.scalar_type() == torch::kBFloat16 &&
          rotation.sizes() == torch::IntArrayRef({32, 32}) &&
          packed.scalar_type() == torch::kUInt8 &&
          packed.sizes() ==
              torch::IntArrayRef({input.size(0), input.size(1) / 2}) &&
          scale.scalar_type() == torch::kFloat32 &&
          scale.numel() == input.size(0),
      "fused R2/Pow2-A4 requires BF16 [M,K] with K<=4096 divisible by "
      "32, BF16 [32,32], UINT8 [M,K/2], and FP32 [M]");
  TORCH_CHECK(
      input.device() == rotation.device() &&
          input.device() == packed.device() &&
          input.device() == scale.device(),
      "fused R2/Pow2-A4 tensors must share one device");
  c10::cuda::CUDAGuard guard(input.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  const auto columns = input.size(1);
  const auto packed_columns = packed.size(1);
  if (columns <= 2048) {
    permute_rotate32_quantize_pow2_kernel<
        2048, 7, true, false, 512, false><<<
        input.size(0), 512, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(
            input.data_ptr<at::BFloat16>()),
        nullptr,
        reinterpret_cast<const __nv_bfloat16*>(
            rotation.data_ptr<at::BFloat16>()),
        packed.data_ptr<std::uint8_t>(), nullptr, nullptr,
        scale.data_ptr<float>(), columns, packed_columns);
  } else {
    permute_rotate32_quantize_pow2_kernel<
        4096, 7, true, false, 512, false><<<
        input.size(0), 512, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(
            input.data_ptr<at::BFloat16>()),
        nullptr,
        reinterpret_cast<const __nv_bfloat16*>(
            rotation.data_ptr<at::BFloat16>()),
        packed.data_ptr<std::uint8_t>(), nullptr, nullptr,
        scale.data_ptr<float>(), columns, packed_columns);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void rotate32_quantize_pow2_int4_project_out_cuda(
    torch::Tensor input, torch::Tensor rotation,
    torch::Tensor packed, torch::Tensor scale,
    torch::Tensor projection, torch::Tensor residual_output) {
  TORCH_CHECK(
      input.is_cuda() && rotation.is_cuda() && packed.is_cuda() &&
          scale.is_cuda() && projection.is_cuda() && residual_output.is_cuda(),
      "projected fused R2/Pow2-A4 tensors must be CUDA");
  TORCH_CHECK(
      input.is_contiguous() && rotation.is_contiguous() &&
          packed.is_contiguous() && scale.is_contiguous() &&
          projection.is_contiguous() && residual_output.is_contiguous(),
      "projected fused R2/Pow2-A4 tensors must be contiguous");
  TORCH_CHECK(
      input.scalar_type() == torch::kBFloat16 &&
          input.sizes() == torch::IntArrayRef({10, 4096}) &&
          rotation.scalar_type() == torch::kBFloat16 &&
          rotation.sizes() == torch::IntArrayRef({32, 32}) &&
          packed.scalar_type() == torch::kUInt8 &&
          packed.sizes() == torch::IntArrayRef({10, 2048}) &&
          scale.scalar_type() == torch::kFloat32 && scale.numel() == 10 &&
          projection.scalar_type() == torch::kFloat32 &&
          projection.dim() == 3 && projection.size(0) == 10 &&
          (projection.size(1) == 3 || projection.size(1) == 6) &&
          projection.size(2) == 4096 &&
          residual_output.scalar_type() == torch::kFloat32 &&
          residual_output.dim() == 2 && residual_output.size(0) == 5 &&
          residual_output.size(1) == projection.size(1),
      "projected fused R2/Pow2-A4 requires BF16 [10,4096], BF16 [32,32], "
      "UINT8 [10,2048], FP32 [10], FP32 [10,D,4096], and FP32 [5,D] "
      "with D in {3,6}");
  TORCH_CHECK(
      input.device() == rotation.device() &&
          input.device() == packed.device() &&
          input.device() == scale.device() &&
          input.device() == projection.device() &&
          input.device() == residual_output.device(),
      "projected fused R2/Pow2-A4 tensors must share one device");
  c10::cuda::CUDAGuard guard(input.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  if (projection.size(1) == 3) {
    permute_rotate32_quantize_pow2_kernel<
        4096, 7, true, false, 512, false, true, false, 3><<<
        10, 512, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(
            input.data_ptr<at::BFloat16>()),
        nullptr,
        reinterpret_cast<const __nv_bfloat16*>(
            rotation.data_ptr<at::BFloat16>()),
        packed.data_ptr<std::uint8_t>(), nullptr, nullptr,
        scale.data_ptr<float>(), 4096, 2048,
        projection.data_ptr<float>(), residual_output.data_ptr<float>());
  } else {
    permute_rotate32_quantize_pow2_kernel<
        4096, 7, true, false, 512, false, true, false, 6><<<
        10, 512, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(
            input.data_ptr<at::BFloat16>()),
        nullptr,
        reinterpret_cast<const __nv_bfloat16*>(
            rotation.data_ptr<at::BFloat16>()),
        packed.data_ptr<std::uint8_t>(), nullptr, nullptr,
        scale.data_ptr<float>(), 4096, 2048,
        projection.data_ptr<float>(), residual_output.data_ptr<float>());
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void rotate32_quantize_pow2_int4_register_out_cuda(
    torch::Tensor input, torch::Tensor rotation,
    torch::Tensor packed, torch::Tensor scale) {
  TORCH_CHECK(
      input.is_cuda() && rotation.is_cuda() && packed.is_cuda() &&
          scale.is_cuda(),
      "register R2/Pow2-A4 tensors must be CUDA");
  TORCH_CHECK(
      input.is_contiguous() && rotation.is_contiguous() &&
          packed.is_contiguous() && scale.is_contiguous(),
      "register R2/Pow2-A4 tensors must be contiguous");
  TORCH_CHECK(
      input.scalar_type() == torch::kBFloat16 &&
          input.sizes() == torch::IntArrayRef({10, 4096}) &&
          rotation.scalar_type() == torch::kBFloat16 &&
          rotation.sizes() == torch::IntArrayRef({32, 32}) &&
          packed.scalar_type() == torch::kUInt8 &&
          packed.sizes() == torch::IntArrayRef({10, 2048}) &&
          scale.scalar_type() == torch::kFloat32 && scale.numel() == 10,
      "register R2/Pow2-A4 requires BF16 [10,4096], BF16 [32,32], "
      "UINT8 [10,2048], and FP32 [10]");
  TORCH_CHECK(
      input.device() == rotation.device() &&
          input.device() == packed.device() &&
          input.device() == scale.device(),
      "register R2/Pow2-A4 tensors must share one device");
  c10::cuda::CUDAGuard guard(input.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  rotate32_quantize_pow2_int4_register_4096_kernel<<<
      input.size(0), 512, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(
          input.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(
          rotation.data_ptr<at::BFloat16>()),
      packed.data_ptr<std::uint8_t>(), scale.data_ptr<float>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void permute_rotate32_quantize_pow2_int8_out_cuda(
    torch::Tensor input, torch::Tensor permutation, torch::Tensor rotation,
    torch::Tensor qinput, torch::Tensor scale) {
  TORCH_CHECK(input.is_cuda() && permutation.is_cuda() &&
                  rotation.is_cuda() && qinput.is_cuda() && scale.is_cuda(),
              "fused R2 A8 tensors must be CUDA");
  TORCH_CHECK(input.is_contiguous() && permutation.is_contiguous() &&
                  rotation.is_contiguous() && qinput.is_contiguous() &&
                  scale.is_contiguous(),
              "fused R2 A8 tensors must be contiguous");
  TORCH_CHECK(input.dim() == 2 && input.scalar_type() == torch::kBFloat16 &&
                  permutation.dim() == 1 &&
                  permutation.scalar_type() == torch::kInt32 &&
                  permutation.numel() == input.size(1) &&
                  rotation.dim() == 2 &&
                  rotation.scalar_type() == torch::kBFloat16 &&
                  rotation.size(0) == kBlock32 &&
                  rotation.size(1) == kBlock32 &&
                  qinput.sizes() == input.sizes() &&
                  qinput.scalar_type() == torch::kInt8 &&
                  scale.dim() == 1 && scale.scalar_type() == torch::kFloat32 &&
                  scale.numel() == input.size(0),
              "fused R2 A8 requires BF16 [M,K], INT32 [K], BF16 [32,32], "
              "INT8 [M,K], FP32 [M]");
  TORCH_CHECK(input.size(1) % kBlock32 == 0 && input.size(1) <= 2048,
              "fused R2 A8 requires K divisible by 32 and <=2048");
  TORCH_CHECK(input.device() == permutation.device() &&
                  input.device() == rotation.device() &&
                  input.device() == qinput.device() &&
                  input.device() == scale.device(),
              "fused R2 A8 tensors must share one device");
  c10::cuda::CUDAGuard guard(input.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  const auto columns = input.size(1);
  permute_rotate32_quantize_pow2_kernel<2048, 127, false, false><<<
      input.size(0), 256, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(
          input.data_ptr<at::BFloat16>()),
      permutation.data_ptr<std::int32_t>(),
      reinterpret_cast<const __nv_bfloat16*>(
          rotation.data_ptr<at::BFloat16>()),
      nullptr, nullptr, qinput.data_ptr<std::int8_t>(), scale.data_ptr<float>(),
      columns, 0);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void permute_rotate32_quantize_pow2_dual_int4_out_cuda(
    torch::Tensor input, torch::Tensor permutation, torch::Tensor rotation,
    torch::Tensor low_plane, torch::Tensor high_plane, torch::Tensor scale) {
  TORCH_CHECK(input.is_cuda() && permutation.is_cuda() && rotation.is_cuda() &&
                  low_plane.is_cuda() && high_plane.is_cuda() && scale.is_cuda(),
              "fused R2 dual-plane A8 tensors must be CUDA");
  TORCH_CHECK(input.is_contiguous() && permutation.is_contiguous() &&
                  rotation.is_contiguous() && low_plane.is_contiguous() &&
                  high_plane.is_contiguous() && scale.is_contiguous(),
              "fused R2 dual-plane A8 tensors must be contiguous");
  const auto packed_columns = (input.size(1) + 1) / 2;
  TORCH_CHECK(input.dim() == 2 && input.scalar_type() == torch::kBFloat16 &&
                  permutation.dim() == 1 &&
                  permutation.scalar_type() == torch::kInt32 &&
                  permutation.numel() == input.size(1) &&
                  rotation.dim() == 2 &&
                  rotation.scalar_type() == torch::kBFloat16 &&
                  rotation.size(0) == kBlock32 && rotation.size(1) == kBlock32 &&
                  low_plane.dim() == 2 && low_plane.scalar_type() == torch::kUInt8 &&
                  low_plane.size(0) == input.size(0) &&
                  low_plane.size(1) == packed_columns &&
                  high_plane.sizes() == low_plane.sizes() &&
                  high_plane.scalar_type() == torch::kUInt8 &&
                  scale.dim() == 1 && scale.scalar_type() == torch::kFloat32 &&
                  scale.numel() == input.size(0),
              "fused R2 dual-plane A8 shape/dtype mismatch");
  TORCH_CHECK(input.size(1) == 16384,
              "fused R2 dual-plane A8 currently requires K=16384");
  TORCH_CHECK(input.device() == permutation.device() &&
                  input.device() == rotation.device() &&
                  input.device() == low_plane.device() &&
                  input.device() == high_plane.device() &&
                  input.device() == scale.device(),
              "fused R2 dual-plane A8 tensors must share one device");
  c10::cuda::CUDAGuard guard(input.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  permute_rotate32_quantize_pow2_dual_register_kernel<512><<<
      input.size(0), 512, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(input.data_ptr<at::BFloat16>()),
      permutation.data_ptr<std::int32_t>(),
      reinterpret_cast<const __nv_bfloat16*>(rotation.data_ptr<at::BFloat16>()),
      low_plane.data_ptr<std::uint8_t>(), high_plane.data_ptr<std::uint8_t>(),
      scale.data_ptr<float>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void permute_rotate32_quantize_pow2_dual_int4_variant_out_cuda(
    torch::Tensor input, torch::Tensor permutation, torch::Tensor rotation,
    torch::Tensor low_plane, torch::Tensor high_plane, torch::Tensor scale,
    std::int64_t threads) {
  TORCH_CHECK(
      threads == 256 || threads == 512 || threads == 1024,
      "dual-plane R2/A8 variant requires 256, 512, or 1024 threads");
  TORCH_CHECK(
      input.is_cuda() && permutation.is_cuda() && rotation.is_cuda() &&
          low_plane.is_cuda() && high_plane.is_cuda() && scale.is_cuda() &&
          input.is_contiguous() && permutation.is_contiguous() &&
          rotation.is_contiguous() && low_plane.is_contiguous() &&
          high_plane.is_contiguous() && scale.is_contiguous() &&
          input.scalar_type() == torch::kBFloat16 &&
          input.sizes() == torch::IntArrayRef({544, 16384}) &&
          permutation.scalar_type() == torch::kInt32 &&
          permutation.numel() == 16384 &&
          rotation.scalar_type() == torch::kBFloat16 &&
          rotation.sizes() == torch::IntArrayRef({32, 32}) &&
          low_plane.scalar_type() == torch::kUInt8 &&
          low_plane.sizes() == torch::IntArrayRef({544, 8192}) &&
          high_plane.scalar_type() == torch::kUInt8 &&
          high_plane.sizes() == low_plane.sizes() &&
          scale.scalar_type() == torch::kFloat32 && scale.numel() == 544,
      "dual-plane R2/A8 variant requires the fixed Prefix Down shape");
  const auto device = input.device();
  TORCH_CHECK(
      permutation.device() == device && rotation.device() == device &&
          low_plane.device() == device && high_plane.device() == device &&
          scale.device() == device,
      "dual-plane R2/A8 variant tensors must share one device");
  c10::cuda::CUDAGuard guard(device);
  const auto stream = c10::cuda::getCurrentCUDAStream();
  if (threads == 1024) {
    // One CTA still owns one complete row, so the Pow2 scale and all model-
    // visible roundings remain identical to the accepted 512-thread path.
    // Thirty-two warps process sixteen R2 groups concurrently: two WMMA
    // rounds instead of four, with only eight BF16 pairs held per thread.
    permute_rotate32_quantize_pow2_dual_register_kernel<1024, true><<<
        544, 1024, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(
            input.data_ptr<at::BFloat16>()),
        permutation.data_ptr<std::int32_t>(),
        reinterpret_cast<const __nv_bfloat16*>(
            rotation.data_ptr<at::BFloat16>()),
        low_plane.data_ptr<std::uint8_t>(),
        high_plane.data_ptr<std::uint8_t>(), scale.data_ptr<float>());
  } else if (threads == 512) {
    permute_rotate32_quantize_pow2_dual_register_kernel<512><<<
        544, 512, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(
            input.data_ptr<at::BFloat16>()),
        permutation.data_ptr<std::int32_t>(),
        reinterpret_cast<const __nv_bfloat16*>(
            rotation.data_ptr<at::BFloat16>()),
        low_plane.data_ptr<std::uint8_t>(),
        high_plane.data_ptr<std::uint8_t>(), scale.data_ptr<float>());
  } else {
    // The fixed Prefix shape can keep every BF16 R2 result in registers at
    // 256 threads as well.  Compared with the generic fallback this removes
    // the 16K-element shared cache and its second pass; compared with the
    // production 512-thread kernel it trades sixteen extra BF16-pair
    // registers per thread for half as many participating warps/barriers.
    // Both schedules execute the identical WMMA operations and preserve the
    // model-visible BF16 and row-wise Pow2 quantization boundaries.
    permute_rotate32_quantize_pow2_dual_register_kernel<256><<<
        544, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(
            input.data_ptr<at::BFloat16>()),
        permutation.data_ptr<std::int32_t>(),
        reinterpret_cast<const __nv_bfloat16*>(
            rotation.data_ptr<at::BFloat16>()),
        low_plane.data_ptr<std::uint8_t>(),
        high_plane.data_ptr<std::uint8_t>(), scale.data_ptr<float>());
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void permute_rotate32_quantize_pow2_dual_int4_tiled_out_cuda(
    torch::Tensor input, torch::Tensor permutation, torch::Tensor rotation,
    torch::Tensor workspace, torch::Tensor tile_maxima,
    torch::Tensor low_plane, torch::Tensor high_plane, torch::Tensor scale,
    std::int64_t splits, std::int64_t threads) {
  TORCH_CHECK(
      (splits == 2 || splits == 4) &&
          (threads == 256 || threads == 512),
      "tiled Prefix R2 requires splits in {2,4} and threads in {256,512}");
  TORCH_CHECK(
      input.is_cuda() && permutation.is_cuda() && rotation.is_cuda() &&
          workspace.is_cuda() && tile_maxima.is_cuda() &&
          low_plane.is_cuda() && high_plane.is_cuda() && scale.is_cuda() &&
          input.is_contiguous() && permutation.is_contiguous() &&
          rotation.is_contiguous() && workspace.is_contiguous() &&
          tile_maxima.is_contiguous() && low_plane.is_contiguous() &&
          high_plane.is_contiguous() && scale.is_contiguous() &&
          input.scalar_type() == torch::kBFloat16 &&
          input.sizes() == torch::IntArrayRef({544, 16384}) &&
          permutation.scalar_type() == torch::kInt32 &&
          permutation.numel() == 16384 &&
          rotation.scalar_type() == torch::kBFloat16 &&
          rotation.sizes() == torch::IntArrayRef({32, 32}) &&
          workspace.scalar_type() == torch::kBFloat16 &&
          workspace.sizes() == input.sizes() &&
          tile_maxima.scalar_type() == torch::kFloat32 &&
          tile_maxima.size(0) == 544 && tile_maxima.size(1) == splits &&
          low_plane.scalar_type() == torch::kUInt8 &&
          low_plane.sizes() == torch::IntArrayRef({544, 8192}) &&
          high_plane.scalar_type() == torch::kUInt8 &&
          high_plane.sizes() == low_plane.sizes() &&
          scale.scalar_type() == torch::kFloat32 && scale.numel() == 544,
      "tiled Prefix R2 requires fixed M544/K16384 tensors");
  const auto device = input.device();
  for (const auto& tensor : {permutation, rotation, workspace, tile_maxima,
                             low_plane, high_plane, scale}) {
    TORCH_CHECK(tensor.device() == device,
                "tiled Prefix R2 tensors must share one device");
  }
  c10::cuda::CUDAGuard guard(device);
  const auto stream = c10::cuda::getCurrentCUDAStream();
  const dim3 grid(static_cast<unsigned>(splits), 544U);
  const auto* input_ptr = reinterpret_cast<const __nv_bfloat16*>(
      input.data_ptr<at::BFloat16>());
  const auto* rotation_ptr = reinterpret_cast<const __nv_bfloat16*>(
      rotation.data_ptr<at::BFloat16>());
  auto* workspace_ptr = reinterpret_cast<__nv_bfloat16*>(
      workspace.data_ptr<at::BFloat16>());
  if (splits == 2 && threads == 512) {
    permute_rotate32_dual_tiled_stage1_kernel<512, 2><<<grid, 512, 0, stream>>>(
        input_ptr, permutation.data_ptr<std::int32_t>(), rotation_ptr,
        workspace_ptr, tile_maxima.data_ptr<float>());
    permute_rotate32_dual_tiled_stage2_kernel<2><<<544, 512, 0, stream>>>(
        workspace_ptr, tile_maxima.data_ptr<float>(),
        low_plane.data_ptr<std::uint8_t>(), high_plane.data_ptr<std::uint8_t>(),
        scale.data_ptr<float>());
  } else if (splits == 2) {
    permute_rotate32_dual_tiled_stage1_kernel<256, 2><<<grid, 256, 0, stream>>>(
        input_ptr, permutation.data_ptr<std::int32_t>(), rotation_ptr,
        workspace_ptr, tile_maxima.data_ptr<float>());
    permute_rotate32_dual_tiled_stage2_kernel<2><<<544, 512, 0, stream>>>(
        workspace_ptr, tile_maxima.data_ptr<float>(),
        low_plane.data_ptr<std::uint8_t>(), high_plane.data_ptr<std::uint8_t>(),
        scale.data_ptr<float>());
  } else if (threads == 512) {
    permute_rotate32_dual_tiled_stage1_kernel<512, 4><<<grid, 512, 0, stream>>>(
        input_ptr, permutation.data_ptr<std::int32_t>(), rotation_ptr,
        workspace_ptr, tile_maxima.data_ptr<float>());
    permute_rotate32_dual_tiled_stage2_kernel<4><<<544, 512, 0, stream>>>(
        workspace_ptr, tile_maxima.data_ptr<float>(),
        low_plane.data_ptr<std::uint8_t>(), high_plane.data_ptr<std::uint8_t>(),
        scale.data_ptr<float>());
  } else {
    permute_rotate32_dual_tiled_stage1_kernel<256, 4><<<grid, 256, 0, stream>>>(
        input_ptr, permutation.data_ptr<std::int32_t>(), rotation_ptr,
        workspace_ptr, tile_maxima.data_ptr<float>());
    permute_rotate32_dual_tiled_stage2_kernel<4><<<544, 512, 0, stream>>>(
        workspace_ptr, tile_maxima.data_ptr<float>(),
        low_plane.data_ptr<std::uint8_t>(), high_plane.data_ptr<std::uint8_t>(),
        scale.data_ptr<float>());
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void gate_up_product_smooth_r1_permute_r2_quantize_pow2_int4_out_cuda(
    torch::Tensor gate_up, torch::Tensor smooth, torch::Tensor rotation1,
    torch::Tensor inverse_permutation, torch::Tensor rotation2,
    torch::Tensor workspace, torch::Tensor packed, torch::Tensor scale) {
  TORCH_CHECK(
      gate_up.is_cuda() && smooth.is_cuda() && rotation1.is_cuda() &&
          inverse_permutation.is_cuda() && rotation2.is_cuda() &&
          workspace.is_cuda() && packed.is_cuda() && scale.is_cuda(),
      "cooperative Flow MLP boundary tensors must be CUDA");
  TORCH_CHECK(
      gate_up.is_contiguous() && smooth.is_contiguous() &&
          rotation1.is_contiguous() && inverse_permutation.is_contiguous() &&
          rotation2.is_contiguous() && workspace.is_contiguous() &&
          packed.is_contiguous() && scale.is_contiguous(),
      "cooperative Flow MLP boundary tensors must be contiguous");
  TORCH_CHECK(
      gate_up.dim() == 2 && gate_up.scalar_type() == torch::kBFloat16 &&
          gate_up.sizes() == torch::IntArrayRef({10, 8192}) &&
          smooth.scalar_type() == torch::kBFloat16 && smooth.numel() == 4096 &&
          rotation1.scalar_type() == torch::kBFloat16 &&
          rotation1.sizes() == torch::IntArrayRef({32, 32}) &&
          rotation2.scalar_type() == torch::kBFloat16 &&
          rotation2.sizes() == torch::IntArrayRef({32, 32}) &&
          inverse_permutation.scalar_type() == torch::kInt32 &&
          inverse_permutation.numel() == 4096 &&
          workspace.scalar_type() == torch::kBFloat16 &&
          workspace.sizes() == torch::IntArrayRef({10, 4096}) &&
          packed.scalar_type() == torch::kUInt8 &&
          packed.sizes() == torch::IntArrayRef({10, 2048}) &&
          scale.scalar_type() == torch::kFloat32 && scale.numel() == 10,
      "cooperative Flow MLP boundary requires fixed pi0.5 shapes");
  const auto device = gate_up.device();
  TORCH_CHECK(
      smooth.device() == device && rotation1.device() == device &&
          inverse_permutation.device() == device &&
          rotation2.device() == device && workspace.device() == device &&
          packed.device() == device && scale.device() == device,
      "cooperative Flow MLP boundary tensors must share one device");
  c10::cuda::CUDAGuard guard(device);
  const auto stream = c10::cuda::getCurrentCUDAStream();
  constexpr std::int64_t kRows = 10;
  constexpr std::int64_t kColumns = 4096;
  constexpr int kGrid = static_cast<int>(
      (kRows * (kColumns / kBlock32) + kFlowGateRowsPerCta - 1) /
      kFlowGateRowsPerCta);
  const auto* gate_up_ptr = reinterpret_cast<const __nv_bfloat16*>(
      gate_up.data_ptr<at::BFloat16>());
  const auto* smooth_ptr = reinterpret_cast<const __nv_bfloat16*>(
      smooth.data_ptr<at::BFloat16>());
  const auto* rotation1_ptr = reinterpret_cast<const __nv_bfloat16*>(
      rotation1.data_ptr<at::BFloat16>());
  const auto* inverse_ptr = inverse_permutation.data_ptr<std::int32_t>();
  const auto* rotation2_ptr = reinterpret_cast<const __nv_bfloat16*>(
      rotation2.data_ptr<at::BFloat16>());
  auto* workspace_ptr = reinterpret_cast<__nv_bfloat16*>(
      workspace.data_ptr<at::BFloat16>());
  auto* packed_ptr = packed.data_ptr<std::uint8_t>();
  auto* scale_ptr = scale.data_ptr<float>();
  std::int64_t columns = kColumns;
  std::int64_t rows = kRows;
  void* kernel_arguments[] = {
      &gate_up_ptr, &smooth_ptr, &rotation1_ptr, &inverse_ptr,
      &rotation2_ptr, &workspace_ptr, &packed_ptr, &scale_ptr,
      &columns, &rows};
  C10_CUDA_CHECK(cudaLaunchCooperativeKernel(
      reinterpret_cast<void*>(
          gate_up_product_smooth_r1_permute_r2_quantize_pow2_int4_cooperative_kernel<
              kColumns, 256>),
      dim3(kGrid), dim3(256), kernel_arguments, 0, stream));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void rotate32_bf16_out_cuda(
    torch::Tensor input, torch::Tensor rotation, torch::Tensor output) {
  TORCH_CHECK(input.is_cuda() && rotation.is_cuda() && output.is_cuda(),
              "rotation tensors must be CUDA");
  TORCH_CHECK(input.is_contiguous() && rotation.is_contiguous() &&
                  output.is_contiguous(),
              "rotation tensors must be contiguous");
  TORCH_CHECK(input.dim() == 2 && output.dim() == 2 &&
                  input.sizes() == output.sizes() &&
                  input.scalar_type() == torch::kBFloat16 &&
                  output.scalar_type() == torch::kBFloat16 &&
                  rotation.dim() == 2 &&
                  rotation.scalar_type() == torch::kBFloat16 &&
                  rotation.size(0) == kBlock32 &&
                  rotation.size(1) == kBlock32 &&
                  input.size(1) % kBlock32 == 0,
              "rotation requires BF16 [M,K], [32,32], [M,K]");
  TORCH_CHECK(input.device() == rotation.device() &&
                  input.device() == output.device(),
              "rotation tensors must share one device");
  c10::cuda::CUDAGuard guard(input.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  const std::int64_t flattened_rows = input.numel() / kBlock32;
  const int grid = static_cast<int>((flattened_rows + kTile - 1) / kTile);
  rotate32_bf16_tensorcore_kernel<false><<<
      grid, kThreads32, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(
          input.data_ptr<at::BFloat16>()),
      nullptr,
      reinterpret_cast<const __nv_bfloat16*>(
          rotation.data_ptr<at::BFloat16>()),
      reinterpret_cast<__nv_bfloat16*>(output.data_ptr<at::BFloat16>()),
      input.size(1), flattened_rows);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void gate_up_product_smooth_rotate32_bf16_out_cuda(
    torch::Tensor gate_up, torch::Tensor smooth, torch::Tensor rotation,
    torch::Tensor output) {
  TORCH_CHECK(gate_up.is_cuda() && smooth.is_cuda() && rotation.is_cuda() &&
                  output.is_cuda(),
              "fused GateUp rotation tensors must be CUDA");
  TORCH_CHECK(gate_up.is_contiguous() && smooth.is_contiguous() &&
                  rotation.is_contiguous() && output.is_contiguous(),
              "fused GateUp rotation tensors must be contiguous");
  TORCH_CHECK(gate_up.dim() == 2 && output.dim() == 2 &&
                  gate_up.scalar_type() == torch::kBFloat16 &&
                  smooth.scalar_type() == torch::kBFloat16 &&
                  rotation.scalar_type() == torch::kBFloat16 &&
                  output.scalar_type() == torch::kBFloat16 &&
                  gate_up.size(0) == output.size(0) &&
                  gate_up.size(1) == 2 * output.size(1) &&
                  smooth.dim() == 1 && smooth.numel() == output.size(1) &&
                  rotation.dim() == 2 &&
                  rotation.size(0) == kBlock32 &&
                  rotation.size(1) == kBlock32 &&
                  output.size(1) % kBlock32 == 0,
              "fused GateUp rotation requires BF16 [M,2K], [K], [32,32], [M,K]");
  TORCH_CHECK(gate_up.device() == smooth.device() &&
                  gate_up.device() == rotation.device() &&
                  gate_up.device() == output.device(),
              "fused GateUp rotation tensors must share one device");
  c10::cuda::CUDAGuard guard(gate_up.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  const std::int64_t flattened_rows = output.numel() / kBlock32;
  const int grid = static_cast<int>(
      (flattened_rows + kFlowGateRowsPerCta - 1) /
      kFlowGateRowsPerCta);
  const int threads =
      output.size(0) == 10 ? kFlowGateThreads : kPrefixGateThreads;
  gate_up_product_smooth_rotate32_bf16_tensorcore_kernel<false><<<
      grid, threads, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(
          gate_up.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(
          smooth.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(
          rotation.data_ptr<at::BFloat16>()),
      nullptr,
      reinterpret_cast<__nv_bfloat16*>(output.data_ptr<at::BFloat16>()),
      output.size(1), flattened_rows);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void gate_up_product_smooth_rotate32_permute_bf16_out_cuda(
    torch::Tensor gate_up, torch::Tensor smooth, torch::Tensor rotation,
    torch::Tensor inverse_permutation, torch::Tensor output) {
  TORCH_CHECK(gate_up.is_cuda() && smooth.is_cuda() && rotation.is_cuda() &&
                  inverse_permutation.is_cuda() && output.is_cuda(),
              "fused GateUp permuted R1 tensors must be CUDA");
  TORCH_CHECK(gate_up.is_contiguous() && smooth.is_contiguous() &&
                  rotation.is_contiguous() &&
                  inverse_permutation.is_contiguous() &&
                  output.is_contiguous() && gate_up.dim() == 2 &&
                  output.dim() == 2 &&
                  gate_up.scalar_type() == torch::kBFloat16 &&
                  smooth.scalar_type() == torch::kBFloat16 &&
                  rotation.scalar_type() == torch::kBFloat16 &&
                  inverse_permutation.scalar_type() == torch::kInt32 &&
                  output.scalar_type() == torch::kBFloat16 &&
                  gate_up.size(0) == output.size(0) &&
                  gate_up.size(1) == 2 * output.size(1) &&
                  smooth.numel() == output.size(1) &&
                  inverse_permutation.numel() == output.size(1) &&
                  rotation.dim() == 2 &&
                  rotation.size(0) == kBlock32 &&
                  rotation.size(1) == kBlock32 &&
                  output.size(1) % kBlock32 == 0,
              "fused GateUp permuted R1 shape/dtype mismatch");
  TORCH_CHECK(gate_up.device() == smooth.device() &&
                  gate_up.device() == rotation.device() &&
                  gate_up.device() == inverse_permutation.device() &&
                  gate_up.device() == output.device(),
              "fused GateUp permuted R1 tensors must share one device");
  c10::cuda::CUDAGuard guard(gate_up.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  const std::int64_t flattened_rows = output.numel() / kBlock32;
  const int grid = static_cast<int>(
      (flattened_rows + kFlowGateRowsPerCta - 1) /
      kFlowGateRowsPerCta);
  gate_up_product_smooth_rotate32_bf16_tensorcore_kernel<true><<<
      grid, kFlowGateThreads, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(
          gate_up.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(
          smooth.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(
          rotation.data_ptr<at::BFloat16>()),
      inverse_permutation.data_ptr<std::int32_t>(),
      reinterpret_cast<__nv_bfloat16*>(output.data_ptr<at::BFloat16>()),
      output.size(1), flattened_rows);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
