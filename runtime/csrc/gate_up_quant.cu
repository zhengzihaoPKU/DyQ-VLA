#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <cuda_bf16.h>

#include <algorithm>
#include <cstdint>
#include <mutex>

namespace {

constexpr int kDefaultThreads = 256;
constexpr int kWarpSize = 32;
constexpr int kMaxWarps = 32;

__device__ __forceinline__ __nv_bfloat16 gelu_tanh_bf16(__nv_bfloat16 input) {
  const float x = __bfloat162float(input);
  // Matches aten::gelu(..., approximate="tanh") before the model-visible
  // BF16 materialization. Keep explicit operations so fast-math is not used.
  const float inner = 0.7978845608028654f * (x + 0.044715f * x * x * x);
  return __float2bfloat16_rn(0.5f * x * (1.0f + tanhf(inner)));
}

// SM80 hardware approximation used only by an explicitly selected
// performance Oracle.  The production QDQ path continues to call tanhf().
// Keeping this device function separate makes it impossible for nvcc to
// silently substitute the approximation into the exact path.
__device__ __forceinline__ __nv_bfloat16 gelu_tanh_bf16_approx(
    __nv_bfloat16 input) {
  const float x = __bfloat162float(input);
  const float inner = 0.7978845608028654f * (x + 0.044715f * x * x * x);
  float approximate;
  asm("tanh.approx.f32 %0, %1;" : "=f"(approximate) : "f"(inner));
  return __float2bfloat16_rn(0.5f * x * (1.0f + approximate));
}

// A GateUp projection is materialized as BF16 before tanh-GELU, so the
// activation has exactly 2^16 possible input bit patterns.  Build the table
// with the same device function and BF16 rounding as the production path.
// The 128 KiB table is read-only after initialization and fits comfortably in
// A100 L2.  This is opt-in until full-model timing proves that replacing SFU
// work with the lookup is profitable.
__device__ __nv_bfloat16 gelu_tanh_bf16_lut[1 << 16];
// One bit per BF16 input records whether SM80 tanh.approx changes the
// model-visible BF16 GELU result.  The hot path can therefore use the SFU
// approximation for every exact code and consult the exact LUT only for the
// exceptional codes.  Both tables are generated on the GPU with the same
// device functions used below, so the hybrid path is exact for all 2^16 BF16
// inputs rather than merely for a calibration sample.
__device__ std::uint32_t gelu_tanh_approx_mismatch_mask[1 << 11];

__global__ void initialize_gelu_tanh_bf16_lut_kernel() {
  const int bits = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (bits >= (1 << 16)) return;
  union {
    std::uint16_t bits;
    __nv_bfloat16 value;
  } input;
  input.bits = static_cast<std::uint16_t>(bits);
  const __nv_bfloat16 exact = gelu_tanh_bf16(input.value);
  const __nv_bfloat16 approximate = gelu_tanh_bf16_approx(input.value);
  gelu_tanh_bf16_lut[bits] = exact;
  union {
    __nv_bfloat16 value;
    std::uint16_t bits;
  } exact_representation, approximate_representation;
  exact_representation.value = exact;
  approximate_representation.value = approximate;
  if (exact_representation.bits != approximate_representation.bits) {
    atomicOr(
        gelu_tanh_approx_mismatch_mask + (bits >> 5),
        std::uint32_t{1} << (bits & 31));
  }
}

// Diagnostic-only exhaustive BF16 GELU surface. This lets the offline
// tournament inspect the exact-vs-SM80-approx mismatch set before any
// predicate is admitted to a production epilogue.
__global__ void gelu_tanh_bf16_exact_approx_kernel(
    const __nv_bfloat16* input, __nv_bfloat16* exact,
    __nv_bfloat16* approximate, std::int64_t count) {
  const std::int64_t index =
      static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= count) return;
  exact[index] = gelu_tanh_bf16(input[index]);
  approximate[index] = gelu_tanh_bf16_approx(input[index]);
}

__device__ __forceinline__ __nv_bfloat16 gelu_tanh_bf16_lookup(
    __nv_bfloat16 input) {
  union {
    __nv_bfloat16 value;
    std::uint16_t bits;
  } representation;
  representation.value = input;
  return __ldg(gelu_tanh_bf16_lut + representation.bits);
}

__device__ __forceinline__ __nv_bfloat16 gelu_tanh_bf16_hybrid_exact(
    __nv_bfloat16 input) {
  union {
    __nv_bfloat16 value;
    std::uint16_t bits;
  } representation;
  representation.value = input;
  const std::uint32_t mismatches = __ldg(
      gelu_tanh_approx_mismatch_mask + (representation.bits >> 5));
  if (mismatches & (std::uint32_t{1} << (representation.bits & 31))) {
    return __ldg(gelu_tanh_bf16_lut + representation.bits);
  }
  return gelu_tanh_bf16_approx(input);
}

// Exhaustive comparison over all 65,536 BF16 inputs shows that SM80's
// tanh.approx changes the model-visible BF16 GELU result for exactly 60
// input codes.  Encode that complete set in immediates, so the common path
// needs no LUT/mask memory access while exceptional codes fall back to the
// original tanhf implementation.  This is exact over the full BF16 domain,
// not a calibration-set shortcut.
__device__ __forceinline__ __nv_bfloat16
gelu_tanh_bf16_immediate_hybrid_exact(__nv_bfloat16 input) {
  union {
    __nv_bfloat16 value;
    std::uint16_t bits;
  } representation;
  representation.value = input;
  const std::uint32_t bits = representation.bits;
  bool mismatch = bits == 49060U || bits == 49061U || bits == 49215U;
  if (bits >= 49240U && bits < 49304U) {
    mismatch |=
        ((0xc7cc2efb6fe7bfc7ULL >> (bits - 49240U)) & 1ULL) != 0ULL;
  } else if (bits >= 49304U && bits < 49318U) {
    mismatch |= ((0x3ffdULL >> (bits - 49304U)) & 1ULL) != 0ULL;
  }
  return mismatch ? gelu_tanh_bf16(input) : gelu_tanh_bf16_approx(input);
}

std::once_flag gelu_tanh_bf16_lut_once;

void ensure_gelu_tanh_bf16_lut(cudaStream_t stream) {
  std::call_once(gelu_tanh_bf16_lut_once, [stream]() {
    initialize_gelu_tanh_bf16_lut_kernel<<<256, 256, 0, stream>>>();
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  });
}

// Fixed-shape SigLIP uses tanh-GELU on a 256x4304 BF16 activation 81 times
// per inference (three cameras x 27 layers).  ATen materializes a second
// tensor for this pointwise operation.  This kernel is deliberately safe for
// input == output, preserving the model-visible BF16 rounding while removing
// that allocation and exposing several independent tanh operations per
// thread.  Variants are retained for an SM80 ILP tournament; production picks
// one before CUDA Graph capture and never dispatches dynamically.
template <int Items>
__global__ void gelu_tanh_bf16_inplace_kernel(
    const __nv_bfloat16* input, __nv_bfloat16* output, std::int64_t count) {
  const std::int64_t thread =
      static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::int64_t stride =
      static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t base = thread; base < count; base += stride * Items) {
    __nv_bfloat16 values[Items];
#pragma unroll
    for (int item = 0; item < Items; ++item) {
      const std::int64_t index = base + static_cast<std::int64_t>(item) * stride;
      if (index < count) values[item] = input[index];
    }
#pragma unroll
    for (int item = 0; item < Items; ++item) {
      const std::int64_t index = base + static_cast<std::int64_t>(item) * stride;
      if (index < count) values[item] = gelu_tanh_bf16(values[item]);
    }
#pragma unroll
    for (int item = 0; item < Items; ++item) {
      const std::int64_t index = base + static_cast<std::int64_t>(item) * stride;
      if (index < count) output[index] = values[item];
    }
  }
}

template <
    int MaxColumns, int QMax, bool PackInt4, bool Interleaved,
    bool UseGeluLut = false, bool UseGeluApprox = false>
__global__ void gate_up_quantize_single_read_kernel(
    const __nv_bfloat16* gate_up, std::uint8_t* packed,
    std::int8_t* qinput, float* scales, std::int64_t columns,
    std::int64_t packed_columns) {
  const std::int64_t row = blockIdx.x;
  const std::int64_t input_columns = 2 * columns;
  __shared__ __nv_bfloat16 products[MaxColumns];
  __shared__ float warp_maxima[kMaxWarps];
  __shared__ float shared_scale;

  float local_max = 0.0f;
  for (std::int64_t column = threadIdx.x; column < columns;
       column += blockDim.x) {
    __nv_bfloat16 gate;
    __nv_bfloat16 up;
    if constexpr (Interleaved) {
      const __nv_bfloat162 pair =
          reinterpret_cast<const __nv_bfloat162*>(
              gate_up + row * input_columns)[column];
      gate = __low2bfloat16(pair);
      up = __high2bfloat16(pair);
    } else {
      gate = gate_up[row * input_columns + column];
      up = gate_up[row * input_columns + columns + column];
    }
    // PyTorch BF16 GELU produces BF16, then the BF16 pointwise multiply is
    // materialized before Down. Preserve both visible rounding boundaries.
    static_assert(!(UseGeluLut && UseGeluApprox));
    __nv_bfloat16 activated;
    if constexpr (UseGeluApprox) {
      activated = gelu_tanh_bf16_approx(gate);
    } else if constexpr (UseGeluLut) {
      activated = gelu_tanh_bf16_lookup(gate);
    } else {
      activated = gelu_tanh_bf16(gate);
    }
    const __nv_bfloat16 product = __float2bfloat16_rn(
        __bfloat162float(activated) * __bfloat162float(up));
    products[column] = product;
    local_max = fmaxf(local_max, fabsf(__bfloat162float(product)));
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
      shared_scale = __fdividef(
          fmaxf(block_max, 1.0e-8f), static_cast<float>(QMax));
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
          __bfloat162float(products[first]) / scale)));
      int high = 0;
      if (first + 1 < columns) {
        high = max(-7, min(7, __float2int_rn(
            __bfloat162float(products[first + 1]) / scale)));
      }
      packed[row * packed_columns + packed_column] =
          (static_cast<std::uint8_t>(low) & 0xF) |
          ((static_cast<std::uint8_t>(high) & 0xF) << 4);
    }
  } else {
    for (std::int64_t column = threadIdx.x; column < columns;
         column += blockDim.x) {
      const int quantized = max(-127, min(127, __float2int_rn(
          __bfloat162float(products[column]) / scale)));
      qinput[row * columns + column] = static_cast<std::int8_t>(quantized);
    }
  }
}

template <bool Interleaved, bool ApplySmooth = false>
__global__ void gate_up_product_bf16_kernel(
    const __nv_bfloat16* gate_up, const __nv_bfloat16* smooth,
    __nv_bfloat16* product, std::int64_t columns) {
  const std::int64_t row = blockIdx.x;
  const std::int64_t input_columns = 2 * columns;
  for (std::int64_t column = threadIdx.x; column < columns;
       column += blockDim.x) {
    __nv_bfloat16 gate;
    __nv_bfloat16 up;
    if constexpr (Interleaved) {
      const __nv_bfloat162 pair =
          reinterpret_cast<const __nv_bfloat162*>(
              gate_up + row * input_columns)[column];
      gate = __low2bfloat16(pair);
      up = __high2bfloat16(pair);
    } else {
      gate = gate_up[row * input_columns + column];
      up = gate_up[row * input_columns + columns + column];
    }
    const __nv_bfloat16 activated = gelu_tanh_bf16(gate);
    __nv_bfloat16 visible_product = __float2bfloat16_rn(
        __bfloat162float(activated) * __bfloat162float(up));
    if constexpr (ApplySmooth) {
      visible_product = __float2bfloat16_rn(
          __bfloat162float(visible_product) /
          __bfloat162float(smooth[column]));
    }
    product[row * columns + column] = visible_product;
  }
}

// Exact product boundary for Gate and Up projections that were launched on
// independent CUDA streams.  PyTorch exposes two BF16 materialization points:
// GELU(gate) is rounded to BF16 first, then the multiply is rounded to BF16.
// Preserve both boundaries explicitly while eliminating the two pointwise
// launches and the temporary activated tensor.
__global__ void gate_up_product_separate_bf16_kernel(
    const __nv_bfloat16* gate, const __nv_bfloat16* up,
    __nv_bfloat16* product, std::int64_t count) {
  // A row-per-CTA launch provides only ten CTAs for the fixed Flow shape and
  // severely under-fills A100 while executing tanhf.  Flatten the independent
  // pointwise work so the exact implementation exposes the same device-wide
  // parallelism as ATen's two kernels.
  for (std::int64_t index =
           static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < count;
       index += static_cast<std::int64_t>(blockDim.x) * gridDim.x) {
    const __nv_bfloat16 activated = gelu_tanh_bf16(gate[index]);
    product[index] = __float2bfloat16_rn(
        __bfloat162float(activated) * __bfloat162float(up[index]));
  }
}

// Exact A8 GateUp producer for the dual-INT4 Down mainloop.  It preserves the
// same BF16 GELU/product materialization, row absmax, scale, and INT8 rounding
// as gate_up_quantize_single_read_kernel, but writes q=low_u4+16*high_s4
// directly.  The two packed planes occupy exactly the bytes of one INT8
// activation, so no carrier expansion or conversion kernel is introduced.
template <int MaxColumns, bool Interleaved, bool PowerOfTwoScale = false>
__global__ void gate_up_quantize_dual_int4_single_read_kernel(
    const __nv_bfloat16* gate_up, std::uint8_t* low_plane,
    std::uint8_t* high_plane, float* scales, std::int64_t columns,
    std::int64_t packed_columns) {
  const std::int64_t row = blockIdx.x;
  const std::int64_t input_columns = 2 * columns;
  __shared__ __nv_bfloat16 products[MaxColumns];
  __shared__ float warp_maxima[kMaxWarps];
  __shared__ float shared_scale;

  float local_max = 0.0f;
  for (std::int64_t column = threadIdx.x; column < columns;
       column += blockDim.x) {
    __nv_bfloat16 gate;
    __nv_bfloat16 up;
    if constexpr (Interleaved) {
      const __nv_bfloat162 pair =
          reinterpret_cast<const __nv_bfloat162*>(
              gate_up + row * input_columns)[column];
      gate = __low2bfloat16(pair);
      up = __high2bfloat16(pair);
    } else {
      gate = gate_up[row * input_columns + column];
      up = gate_up[row * input_columns + columns + column];
    }
    const __nv_bfloat16 activated = gelu_tanh_bf16(gate);
    const __nv_bfloat16 product = __float2bfloat16_rn(
        __bfloat162float(activated) * __bfloat162float(up));
    products[column] = product;
    local_max = fmaxf(local_max, fabsf(__bfloat162float(product)));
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
                           __bfloat162float(products[first]) / scale)));
    const std::uint8_t first_bits = static_cast<std::uint8_t>(
        static_cast<std::int8_t>(first_quantized));
    std::uint8_t second_bits = 0;
    if (first + 1 < columns) {
      const int second_quantized = max(
          -127, min(127, __float2int_rn(
                             __bfloat162float(products[first + 1]) / scale)));
      second_bits = static_cast<std::uint8_t>(
          static_cast<std::int8_t>(second_quantized));
    }
    const std::int64_t index = row * packed_columns + packed_column;
    low_plane[index] =
        (first_bits & 0x0fU) | ((second_bits & 0x0fU) << 4);
    high_plane[index] =
        ((first_bits >> 4) & 0x0fU) |
        (((second_bits >> 4) & 0x0fU) << 4);
  }
}

// The exact dual-INT4 GateUp mainloop stores logical [N,M] contiguously.
// Fuse its otherwise-expensive layout recovery with GELU(gate)*up. Each CTA
// reads a coalesced 32-channel x 32-row tile from [N,M], computes the two
// model-visible BF16 roundings, transposes through shared memory, and writes
// the compact row-major [M,H] product. One exact maximum per row/tile is
// emitted for the following deterministic A8 quantization kernel.
constexpr int kPrefixRows = 544;
constexpr int kPrefixProductColumns = 16384;
constexpr int kTransposeTile = 32;

template <int TileChannels>
__global__ void gate_up_transposed_product_tile_max_bf16_kernel(
    const __nv_bfloat16* transposed_gate_up,
    __nv_bfloat16* product, float* tile_max) {
  static_assert(
      TileChannels == 32 || TileChannels == 64 || TileChannels == 128,
      "transposed GateUp tile must use 32/64/128 channels");
  constexpr int kItems =
      TileChannels * kTransposeTile / 256;
  constexpr int kSegments = TileChannels / kWarpSize;
  constexpr int kTiles = kPrefixProductColumns / TileChannels;
  __shared__ __nv_bfloat16 values[TileChannels][kTransposeTile + 1];
  __shared__ float segment_max[kTransposeTile][kSegments];
  const int channel_tile = blockIdx.x;
  const int row_tile = blockIdx.y;
  const int thread = threadIdx.x;

#pragma unroll
  for (int item = 0; item < kItems; ++item) {
    const int linear = thread + item * blockDim.x;
    const int local_channel = linear / kTransposeTile;
    const int local_row = linear % kTransposeTile;
    const int channel =
        channel_tile * TileChannels + local_channel;
    const int row = row_tile * kTransposeTile + local_row;
    __nv_bfloat16 compact = __float2bfloat16_rn(0.0f);
    if (row < kPrefixRows) {
      const __nv_bfloat16 gate =
          transposed_gate_up[(2 * channel) * kPrefixRows + row];
      const __nv_bfloat16 up =
          transposed_gate_up[(2 * channel + 1) * kPrefixRows + row];
      const __nv_bfloat16 activated = gelu_tanh_bf16(gate);
      compact = __float2bfloat16_rn(
          __bfloat162float(activated) * __bfloat162float(up));
    }
    values[local_channel][local_row] = compact;
  }
  __syncthreads();

#pragma unroll
  for (int item = 0; item < kItems; ++item) {
    const int linear = thread + item * blockDim.x;
    const int local_row = linear / TileChannels;
    const int local_channel = linear % TileChannels;
    const int row = row_tile * kTransposeTile + local_row;
    const int channel =
        channel_tile * TileChannels + local_channel;
    const __nv_bfloat16 compact = values[local_channel][local_row];
    float maximum = fabsf(__bfloat162float(compact));
    if (row < kPrefixRows) {
      product[row * kPrefixProductColumns + channel] = compact;
    }
#pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
      maximum = fmaxf(
          maximum, __shfl_down_sync(0xffffffffu, maximum, offset));
    }
    if ((threadIdx.x & (kWarpSize - 1)) == 0) {
      segment_max[local_row][local_channel / kWarpSize] = maximum;
    }
  }
  __syncthreads();
  if (thread < kTransposeTile) {
    float maximum = 0.0f;
#pragma unroll
    for (int segment = 0; segment < kSegments; ++segment) {
      maximum = fmaxf(maximum, segment_max[thread][segment]);
    }
    const int row = row_tile * kTransposeTile + thread;
    if (row < kPrefixRows) {
      tile_max[row * kTiles + channel_tile] = maximum;
    }
  }
}

template <int TileChannels>
__global__ void gate_up_product_tile_max_quantize_int8_kernel(
    const __nv_bfloat16* product, const float* tile_max,
    std::int8_t* qinput, float* scales) {
  constexpr int kTiles = kPrefixProductColumns / TileChannels;
  const int row = blockIdx.x;
  __shared__ float warp_maxima[16];
  __shared__ float shared_scale;
  float maximum = threadIdx.x < kTiles
      ? tile_max[row * kTiles + threadIdx.x]
      : 0.0f;
  for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
    maximum = fmaxf(
        maximum, __shfl_down_sync(0xffffffffu, maximum, offset));
  }
  const int lane = threadIdx.x & (kWarpSize - 1);
  const int warp = threadIdx.x / kWarpSize;
  if (lane == 0) warp_maxima[warp] = maximum;
  __syncthreads();
  if (warp == 0) {
    float block_max = lane < 16 ? warp_maxima[lane] : 0.0f;
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
      block_max = fmaxf(
          block_max, __shfl_down_sync(0xffffffffu, block_max, offset));
    }
    if (lane == 0) {
      shared_scale = __fdividef(fmaxf(block_max, 1.0e-8f), 127.0f);
      scales[row] = shared_scale;
    }
  }
  __syncthreads();
  const float scale = shared_scale;
  for (int column = threadIdx.x; column < kPrefixProductColumns;
       column += blockDim.x) {
    const int quantized = max(-127, min(127, __float2int_rn(
        __bfloat162float(
            product[row * kPrefixProductColumns + column]) /
        scale)));
    qinput[row * kPrefixProductColumns + column] =
        static_cast<std::int8_t>(quantized);
  }
}

// Final exact stage for the fused dual-plane GateUp producer.  The preceding
// GEMM epilogue has already materialized the model-visible BF16 product and
// one maximum for each 64-product output tile.  Reduce those 256 maxima in a
// deterministic single CTA per row and emit the lossless U4/S4 encoding of
// the exact signed INT8 QDQ code used by Prefix Down.
__global__ void gate_up_product_tile_max_quantize_dual_int4_kernel(
    const __nv_bfloat16* product, const float* tile_max,
    std::uint8_t* low_plane, std::uint8_t* high_plane, float* scales) {
  constexpr int kTiles = 256;
  constexpr int kColumns = 16384;
  constexpr int kPackedColumns = kColumns / 2;
  constexpr int kThreads = 512;
  const int row = blockIdx.x;
  __shared__ float warp_maxima[kThreads / kWarpSize];
  __shared__ float shared_scale;
  float maximum = threadIdx.x < kTiles
      ? tile_max[row * kTiles + threadIdx.x]
      : 0.0f;
  for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
    maximum = fmaxf(
        maximum, __shfl_down_sync(0xffffffffu, maximum, offset));
  }
  const int lane = threadIdx.x & (kWarpSize - 1);
  const int warp = threadIdx.x / kWarpSize;
  if (lane == 0) warp_maxima[warp] = maximum;
  __syncthreads();
  if (warp == 0) {
    float block_max = lane < kThreads / kWarpSize
        ? warp_maxima[lane]
        : 0.0f;
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
      block_max = fmaxf(
          block_max,
          __shfl_down_sync(0xffffffffu, block_max, offset));
    }
    if (lane == 0) {
      shared_scale =
          __fdividef(fmaxf(block_max, 1.0e-8f), 127.0f);
      scales[row] = shared_scale;
    }
  }
  __syncthreads();
  const float scale = shared_scale;
  for (int packed_column = threadIdx.x;
       packed_column < kPackedColumns; packed_column += kThreads) {
    const int first = 2 * packed_column;
    const int first_quantized = max(
        -127, min(127, __float2int_rn(
                           __bfloat162float(
                               product[row * kColumns + first]) /
                           scale)));
    const int second_quantized = max(
        -127, min(127, __float2int_rn(
                           __bfloat162float(
                               product[row * kColumns + first + 1]) /
                           scale)));
    const std::uint8_t first_bits = static_cast<std::uint8_t>(
        static_cast<std::int8_t>(first_quantized));
    const std::uint8_t second_bits = static_cast<std::uint8_t>(
        static_cast<std::int8_t>(second_quantized));
    const int output = row * kPackedColumns + packed_column;
    low_plane[output] =
        (first_bits & 0x0fU) | ((second_bits & 0x0fU) << 4);
    high_plane[output] =
        ((first_bits >> 4) & 0x0fU) |
        (((second_bits >> 4) & 0x0fU) << 4);
  }
}

// Fixed M544/H16384 compact-product producer for Prefix Down.  The dual-INT4
// GateUp epilogue has already computed the exact BF16 GELU*Up product and 256
// deterministic tile maxima per row.  Each thread loads eight adjacent BF16
// pairs once and keeps them in registers while the row scale is reduced.  The
// old kernel read one pair per loop iteration after the reduction, creating a
// long dependency/memory issue chain; this version has the same scale,
// rounding, clipping and U4/S4 encoding with no second product read.
template <int Threads, bool ReciprocalScale = false>
__global__ void
gate_up_product_tile_max_quantize_dual_int4_register_kernel(
    const __nv_bfloat16* product, const float* tile_max,
    std::uint8_t* low_plane, std::uint8_t* high_plane, float* scales) {
  constexpr int kTiles = 256;
  constexpr int kColumns = 16384;
  constexpr int kPackedColumns = kColumns / 2;
  constexpr int kPairStripes = kPackedColumns / Threads;
  constexpr int kWarps = Threads / kWarpSize;
  static_assert(Threads == 512 || Threads == 1024);
  static_assert(kPackedColumns % Threads == 0);

  const int row = blockIdx.x;
  const auto* source = reinterpret_cast<const __nv_bfloat162*>(
      product + static_cast<std::int64_t>(row) * kColumns);
  __nv_bfloat162 cached[kPairStripes];
#pragma unroll
  for (int stripe = 0; stripe < kPairStripes; ++stripe) {
    cached[stripe] = source[threadIdx.x + stripe * Threads];
  }

  float maximum = threadIdx.x < kTiles
      ? tile_max[static_cast<std::int64_t>(row) * kTiles + threadIdx.x]
      : 0.0f;
#pragma unroll
  for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
    maximum = fmaxf(
        maximum, __shfl_down_sync(0xffffffffu, maximum, offset));
  }
  __shared__ float warp_maxima[kWarps];
  __shared__ float shared_scale;
  const int lane = threadIdx.x & (kWarpSize - 1);
  const int warp = threadIdx.x / kWarpSize;
  if (lane == 0) warp_maxima[warp] = maximum;
  __syncthreads();
  if (warp == 0) {
    float block_max = lane < kWarps ? warp_maxima[lane] : 0.0f;
#pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
      block_max = fmaxf(
          block_max, __shfl_down_sync(0xffffffffu, block_max, offset));
    }
    if (lane == 0) {
      shared_scale =
          __fdividef(fmaxf(block_max, 1.0e-8f), 127.0f);
      scales[row] = shared_scale;
    }
  }
  __syncthreads();
  const float scale = shared_scale;
  const float inverse_scale = ReciprocalScale
      ? __fdividef(1.0f, scale)
      : 0.0f;
  const std::int64_t output_base =
      static_cast<std::int64_t>(row) * kPackedColumns + threadIdx.x;

#pragma unroll
  for (int stripe = 0; stripe < kPairStripes; ++stripe) {
    const float first_value =
        __bfloat162float(__low2bfloat16(cached[stripe]));
    const float second_value =
        __bfloat162float(__high2bfloat16(cached[stripe]));
    const int first_quantized = max(
        -127, min(127, __float2int_rn(
                           ReciprocalScale
                               ? first_value * inverse_scale
                               : first_value / scale)));
    const int second_quantized = max(
        -127, min(127, __float2int_rn(
                           ReciprocalScale
                               ? second_value * inverse_scale
                               : second_value / scale)));
    const std::uint8_t first_bits = static_cast<std::uint8_t>(
        static_cast<std::int8_t>(first_quantized));
    const std::uint8_t second_bits = static_cast<std::uint8_t>(
        static_cast<std::int8_t>(second_quantized));
    const std::int64_t output =
        output_base + static_cast<std::int64_t>(stripe) * Threads;
    low_plane[output] =
        (first_bits & 0x0fU) | ((second_bits & 0x0fU) << 4);
    high_plane[output] =
        ((first_bits >> 4) & 0x0fU) |
        (((second_bits >> 4) & 0x0fU) << 4);
  }
}

// Diagnostic exact-A8 specialization for the two frozen interleaved pi0.5
// GateUp shapes.  Multiple independent GELUs are issued per loop iteration to
// expose instruction-level parallelism across the high-latency tanh path.
// Products retain the same BF16 materialization, and the row maximum/scale and
// final quantization are mathematically identical to the production kernel.
template <int MaxColumns, int Unroll>
__global__ void gate_up_quantize_interleaved_a8_unroll_kernel(
    const __nv_bfloat16* gate_up, std::int8_t* qinput, float* scales) {
  const std::int64_t row = blockIdx.x;
  constexpr std::int64_t columns = MaxColumns;
  constexpr std::int64_t input_columns = 2 * MaxColumns;
  __shared__ __nv_bfloat16 products[MaxColumns];
  __shared__ float warp_maxima[kMaxWarps];
  __shared__ float shared_scale;

  float local_max = 0.0f;
  for (std::int64_t base = threadIdx.x; base < columns;
       base += blockDim.x * Unroll) {
#pragma unroll
    for (int item = 0; item < Unroll; ++item) {
      const std::int64_t column = base + item * blockDim.x;
      if (column < columns) {
        const __nv_bfloat162 pair =
            reinterpret_cast<const __nv_bfloat162*>(
                gate_up + row * input_columns)[column];
        const __nv_bfloat16 activated = gelu_tanh_bf16(
            __low2bfloat16(pair));
        const __nv_bfloat16 product = __float2bfloat16_rn(
            __bfloat162float(activated) *
            __bfloat162float(__high2bfloat16(pair)));
        products[column] = product;
        local_max = fmaxf(local_max, fabsf(__bfloat162float(product)));
      }
    }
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
      shared_scale = __fdividef(fmaxf(block_max, 1.0e-8f), 127.0f);
      scales[row] = shared_scale;
    }
  }
  __syncthreads();
  const float scale = shared_scale;
  for (std::int64_t base = threadIdx.x; base < columns;
       base += blockDim.x * Unroll) {
#pragma unroll
    for (int item = 0; item < Unroll; ++item) {
      const std::int64_t column = base + item * blockDim.x;
      if (column < columns) {
        const int quantized = max(-127, min(127, __float2int_rn(
            __bfloat162float(products[column]) / scale)));
        qinput[row * columns + column] = static_cast<std::int8_t>(quantized);
      }
    }
  }
}

// Fixed compact-prefix specialization: M=544, H=16384, 1024 threads.
// Each thread owns eight adjacent channel pairs spaced by one 2048-channel
// cooperative stripe.  Pair ownership makes both BF16x2 Gate/Up loads and
// INT8x2 stores coalesced while all sixteen BF16 products remain in registers
// across the exact row absmax reduction.  This removes the 32 KiB shared
// product materialization used by the generic A8 path.
__global__ void gate_up_quantize_interleaved_a8_prefix_register_kernel(
    const __nv_bfloat16* gate_up, std::int8_t* qinput, float* scales) {
  constexpr int Threads = 1024;
  constexpr int Columns = 16384;
  constexpr int InputColumns = 2 * Columns;
  constexpr int PairStripes = Columns / (2 * Threads);
  static_assert(PairStripes == 8);
  const int row = blockIdx.x;
  const auto* source = reinterpret_cast<const __nv_bfloat162*>(
      gate_up + static_cast<std::int64_t>(row) * InputColumns);
  __nv_bfloat16 low_products[PairStripes];
  __nv_bfloat16 high_products[PairStripes];

#pragma unroll
  for (int stripe = 0; stripe < PairStripes; ++stripe) {
    const int column = 2 * threadIdx.x + stripe * (2 * Threads);
    const __nv_bfloat162 low_pair = source[column];
    const __nv_bfloat162 high_pair = source[column + 1];
    const __nv_bfloat16 low_activated = gelu_tanh_bf16(
        __low2bfloat16(low_pair));
    const __nv_bfloat16 high_activated = gelu_tanh_bf16(
        __low2bfloat16(high_pair));
    low_products[stripe] = __float2bfloat16_rn(
        __bfloat162float(low_activated) *
        __bfloat162float(__high2bfloat16(low_pair)));
    high_products[stripe] = __float2bfloat16_rn(
        __bfloat162float(high_activated) *
        __bfloat162float(__high2bfloat16(high_pair)));
  }

  float local_max = 0.0f;
#pragma unroll
  for (int stripe = 0; stripe < PairStripes; ++stripe) {
    local_max = fmaxf(
        local_max, fabsf(__bfloat162float(low_products[stripe])));
    local_max = fmaxf(
        local_max, fabsf(__bfloat162float(high_products[stripe])));
  }
#pragma unroll
  for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
    local_max = fmaxf(
        local_max,
        __shfl_down_sync(0xffffffffu, local_max, offset));
  }
  __shared__ float warp_maxima[Threads / kWarpSize];
  __shared__ float shared_scale;
  const int lane = threadIdx.x & (kWarpSize - 1);
  const int warp = threadIdx.x / kWarpSize;
  if (lane == 0) warp_maxima[warp] = local_max;
  __syncthreads();
  if (warp == 0) {
    float block_max = warp_maxima[lane];
#pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
      block_max = fmaxf(
          block_max,
          __shfl_down_sync(0xffffffffu, block_max, offset));
    }
    if (lane == 0) {
      shared_scale =
          __fdividef(fmaxf(block_max, 1.0e-8f), 127.0f);
      scales[row] = shared_scale;
    }
  }
  __syncthreads();
  const float scale = shared_scale;

#pragma unroll
  for (int stripe = 0; stripe < PairStripes; ++stripe) {
    const int column = 2 * threadIdx.x + stripe * (2 * Threads);
    const int low = max(-127, min(127, __float2int_rn(
        __bfloat162float(low_products[stripe]) / scale)));
    const int high = max(-127, min(127, __float2int_rn(
        __bfloat162float(high_products[stripe]) / scale)));
    const std::uint16_t pair_bits =
        static_cast<std::uint8_t>(static_cast<std::int8_t>(low)) |
        (static_cast<std::uint16_t>(
             static_cast<std::uint8_t>(static_cast<std::int8_t>(high)))
         << 8);
    reinterpret_cast<std::uint16_t*>(
        qinput + static_cast<std::int64_t>(row) * Columns)[column / 2] =
        pair_bits;
  }
}

// Exact register-resident producer for the production U4/S4 A8 carrier.
// It mirrors gate_up_quantize_interleaved_a8_prefix_register_kernel, but
// decomposes each signed INT8 result as q = low_u4 + 16 * high_s4 while the
// values are still in registers.  The two planes occupy exactly the same
// bytes as the original INT8 carrier and retain the generic dual-plane
// kernel's BF16 products, FP32 absmax, scale, rounding and clipping.
template <int Threads, int GeluMode, bool PowerOfTwoScale = false>
__global__ void gate_up_quantize_interleaved_dual_int4_prefix_register_kernel(
    const __nv_bfloat16* gate_up, std::uint8_t* low_plane,
    std::uint8_t* high_plane, float* scales) {
  constexpr int Columns = 16384;
  constexpr int InputColumns = 2 * Columns;
  constexpr int PairStripes = Columns / (2 * Threads);
  constexpr int Warps = Threads / kWarpSize;
  static_assert(Threads == 256 || Threads == 512 || Threads == 1024);
  const int row = blockIdx.x;
  const auto* source = reinterpret_cast<const __nv_bfloat162*>(
      gate_up + static_cast<std::int64_t>(row) * InputColumns);
  __nv_bfloat16 low_products[PairStripes];
  __nv_bfloat16 high_products[PairStripes];

#pragma unroll
  for (int stripe = 0; stripe < PairStripes; ++stripe) {
    const int column = 2 * threadIdx.x + stripe * (2 * Threads);
    const __nv_bfloat162 low_pair = source[column];
    const __nv_bfloat162 high_pair = source[column + 1];
    static_assert(GeluMode >= 0 && GeluMode <= 3);
    const __nv_bfloat16 low_gate = __low2bfloat16(low_pair);
    const __nv_bfloat16 high_gate = __low2bfloat16(high_pair);
    const __nv_bfloat16 low_activated = GeluMode == 1
        ? gelu_tanh_bf16_approx(low_gate)
        : GeluMode == 2 ? gelu_tanh_bf16_hybrid_exact(low_gate)
        : GeluMode == 3 ? gelu_tanh_bf16_immediate_hybrid_exact(low_gate)
                        : gelu_tanh_bf16(low_gate);
    const __nv_bfloat16 high_activated = GeluMode == 1
        ? gelu_tanh_bf16_approx(high_gate)
        : GeluMode == 2 ? gelu_tanh_bf16_hybrid_exact(high_gate)
        : GeluMode == 3 ? gelu_tanh_bf16_immediate_hybrid_exact(high_gate)
                        : gelu_tanh_bf16(high_gate);
    low_products[stripe] = __float2bfloat16_rn(
        __bfloat162float(low_activated) *
        __bfloat162float(__high2bfloat16(low_pair)));
    high_products[stripe] = __float2bfloat16_rn(
        __bfloat162float(high_activated) *
        __bfloat162float(__high2bfloat16(high_pair)));
  }

  float local_max = 0.0f;
#pragma unroll
  for (int stripe = 0; stripe < PairStripes; ++stripe) {
    local_max = fmaxf(
        local_max, fabsf(__bfloat162float(low_products[stripe])));
    local_max = fmaxf(
        local_max, fabsf(__bfloat162float(high_products[stripe])));
  }
#pragma unroll
  for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
    local_max = fmaxf(
        local_max,
        __shfl_down_sync(0xffffffffu, local_max, offset));
  }
  __shared__ float warp_maxima[Warps];
  __shared__ float shared_scale;
  const int lane = threadIdx.x & (kWarpSize - 1);
  const int warp = threadIdx.x / kWarpSize;
  if (lane == 0) warp_maxima[warp] = local_max;
  __syncthreads();
  if (warp == 0) {
    float block_max = lane < Warps ? warp_maxima[lane] : 0.0f;
#pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
      block_max = fmaxf(
          block_max,
          __shfl_down_sync(0xffffffffu, block_max, offset));
    }
    if (lane == 0) {
      const float raw_scale =
          __fdividef(fmaxf(block_max, 1.0e-8f), 127.0f);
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
  const std::int64_t output_base =
      static_cast<std::int64_t>(row) * (Columns / 2) + threadIdx.x;

#pragma unroll
  for (int stripe = 0; stripe < PairStripes; ++stripe) {
    const int low = max(-127, min(127, __float2int_rn(
        __bfloat162float(low_products[stripe]) / scale)));
    const int high = max(-127, min(127, __float2int_rn(
        __bfloat162float(high_products[stripe]) / scale)));
    const std::uint8_t low_bits = static_cast<std::uint8_t>(
        static_cast<std::int8_t>(low));
    const std::uint8_t high_bits = static_cast<std::uint8_t>(
        static_cast<std::int8_t>(high));
    const std::int64_t output_index =
        output_base + static_cast<std::int64_t>(stripe) * Threads;
    low_plane[output_index] =
        (low_bits & 0x0fU) | ((high_bits & 0x0fU) << 4);
    high_plane[output_index] =
        ((low_bits >> 4) & 0x0fU) | (((high_bits >> 4) & 0x0fU) << 4);
  }
}

// Prefix A4 specialization that deliberately separates four independent
// tanh-GELU/product evaluations from the local-max dependency chain.  The
// generic loop updates local_max after every element, which serializes the
// high-latency transcendental path.  All model-visible BF16 products, the
// reduction order, scale definition, rounding and nibble packing remain
// identical to gate_up_quantize_single_read_kernel.
__global__ void gate_up_quantize_interleaved_a4_ilp4_kernel(
    const __nv_bfloat16* gate_up, std::uint8_t* packed, float* scales) {
  constexpr std::int64_t columns = 16384;
  constexpr std::int64_t input_columns = 2 * columns;
  constexpr std::int64_t packed_columns = columns / 2;
  const std::int64_t row = blockIdx.x;
  __shared__ __nv_bfloat16 products[columns];
  __shared__ float warp_maxima[kMaxWarps];
  __shared__ float shared_scale;

  float local_max = 0.0f;
  for (std::int64_t base = threadIdx.x; base < columns;
       base += blockDim.x * 4) {
    __nv_bfloat16 values[4];
    bool valid[4];
#pragma unroll
    for (int item = 0; item < 4; ++item) {
      const std::int64_t column = base + item * blockDim.x;
      valid[item] = column < columns;
      if (valid[item]) {
        const __nv_bfloat162 pair =
            reinterpret_cast<const __nv_bfloat162*>(
                gate_up + row * input_columns)[column];
        const __nv_bfloat16 activated = gelu_tanh_bf16(
            __low2bfloat16(pair));
        values[item] = __float2bfloat16_rn(
            __bfloat162float(activated) *
            __bfloat162float(__high2bfloat16(pair)));
      }
    }
#pragma unroll
    for (int item = 0; item < 4; ++item) {
      const std::int64_t column = base + item * blockDim.x;
      if (valid[item]) {
        products[column] = values[item];
        local_max = fmaxf(local_max, fabsf(__bfloat162float(values[item])));
      }
    }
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
      shared_scale = __fdividef(fmaxf(block_max, 1.0e-8f), 7.0f);
      scales[row] = shared_scale;
    }
  }
  __syncthreads();
  const float scale = shared_scale;
  for (std::int64_t packed_column = threadIdx.x;
       packed_column < packed_columns; packed_column += blockDim.x) {
    const std::int64_t first = 2 * packed_column;
    const int low = max(-7, min(7, __float2int_rn(
        __bfloat162float(products[first]) / scale)));
    const int high = max(-7, min(7, __float2int_rn(
        __bfloat162float(products[first + 1]) / scale)));
    packed[row * packed_columns + packed_column] =
        (static_cast<std::uint8_t>(low) & 0xF) |
        ((static_cast<std::uint8_t>(high) & 0xF) << 4);
  }
}

// Fixed M=10/H=4096 Flow specialization.  At the production 1024-thread
// launch, the generic row kernel serializes four tanh-GELU/product operations
// through the local-max dependency chain.  Compute independent products first
// and join that chain afterwards; all BF16 rounding points, reduction values,
// scales, and packed nibbles remain identical.
template <int Threads, int Unroll>
__global__ void gate_up_quantize_interleaved_a4_flow_ilp_kernel(
    const __nv_bfloat16* gate_up, std::uint8_t* packed, float* scales) {
  static_assert(
      Threads == 256 || Threads == 512 || Threads == 1024,
      "Flow GateUp ILP threads must be 256/512/1024");
  static_assert(
      Unroll == 2 || Unroll == 4 || Unroll == 8,
      "Flow GateUp ILP unroll must be 2/4/8");
  constexpr std::int64_t columns = 4096;
  constexpr std::int64_t input_columns = 2 * columns;
  constexpr std::int64_t packed_columns = columns / 2;
  const std::int64_t row = blockIdx.x;
  __shared__ __nv_bfloat16 products[columns];
  __shared__ float warp_maxima[Threads / kWarpSize];
  __shared__ float shared_scale;

  float local_max = 0.0f;
  for (std::int64_t base = threadIdx.x; base < columns;
       base += Threads * Unroll) {
    __nv_bfloat16 values[Unroll];
    bool valid[Unroll];
#pragma unroll
    for (int item = 0; item < Unroll; ++item) {
      const std::int64_t column = base + item * Threads;
      valid[item] = column < columns;
      if (valid[item]) {
        const __nv_bfloat162 pair =
            reinterpret_cast<const __nv_bfloat162*>(
                gate_up + row * input_columns)[column];
        const __nv_bfloat16 activated =
            gelu_tanh_bf16(__low2bfloat16(pair));
        values[item] = __float2bfloat16_rn(
            __bfloat162float(activated) *
            __bfloat162float(__high2bfloat16(pair)));
      }
    }
#pragma unroll
    for (int item = 0; item < Unroll; ++item) {
      const std::int64_t column = base + item * Threads;
      if (valid[item]) {
        products[column] = values[item];
        local_max =
            fmaxf(local_max, fabsf(__bfloat162float(values[item])));
      }
    }
  }
#pragma unroll
  for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
    local_max = fmaxf(
        local_max,
        __shfl_down_sync(0xffffffffu, local_max, offset));
  }
  const int lane = threadIdx.x & (kWarpSize - 1);
  const int warp = threadIdx.x / kWarpSize;
  if (lane == 0) warp_maxima[warp] = local_max;
  __syncthreads();
  if (warp == 0) {
    float block_max =
        lane < Threads / kWarpSize ? warp_maxima[lane] : 0.0f;
#pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
      block_max = fmaxf(
          block_max,
          __shfl_down_sync(0xffffffffu, block_max, offset));
    }
    if (lane == 0) {
      shared_scale =
          __fdividef(fmaxf(block_max, 1.0e-8f), 7.0f);
      scales[row] = shared_scale;
    }
  }
  __syncthreads();
  const float scale = shared_scale;
  for (std::int64_t packed_column = threadIdx.x;
       packed_column < packed_columns; packed_column += Threads) {
    const std::int64_t first = 2 * packed_column;
    const int low = max(-7, min(7, __float2int_rn(
        __bfloat162float(products[first]) / scale)));
    const int high = max(-7, min(7, __float2int_rn(
        __bfloat162float(products[first + 1]) / scale)));
    packed[row * packed_columns + packed_column] =
        (static_cast<std::uint8_t>(low) & 0xF) |
        ((static_cast<std::uint8_t>(high) & 0xF) << 4);
  }
}

// Fixed M=10/H=4096 Flow specialization that keeps the complete four-value
// ownership group in registers.  The existing ILP kernel materializes all
// 4096 BF16 products in shared memory and rereads them after the row absmax is
// known.  With exactly 1024 threads, one thread can instead own four adjacent
// channels, retain both model-visible BF16 results, and emit the corresponding
// two packed bytes after the scale broadcast.  Consecutive ownership also
// preserves coalesced BF16x2 Gate/Up loads and packed stores.
template <bool PrefetchDown>
__global__ void gate_up_quantize_interleaved_a4_flow_register_kernel(
    const __nv_bfloat16* gate_up, std::uint8_t* packed, float* scales,
    const std::uint8_t* down_weight, std::int64_t down_weight_bytes) {
  constexpr int Threads = 1024;
  constexpr int Columns = 4096;
  constexpr int InputColumns = 2 * Columns;
  constexpr int PackedColumns = Columns / 2;
  constexpr int Items = 4;
  const int row = blockIdx.x;
  const int first_column = threadIdx.x * Items;
  const auto* pairs = reinterpret_cast<const __nv_bfloat162*>(
      gate_up + static_cast<std::int64_t>(row) * InputColumns);
  __nv_bfloat16 products[Items];

#pragma unroll
  for (int item = 0; item < Items; ++item) {
    const __nv_bfloat162 pair = pairs[first_column + item];
    const __nv_bfloat16 activated = gelu_tanh_bf16(
        __low2bfloat16(pair));
    products[item] = __float2bfloat16_rn(
        __bfloat162float(activated) *
        __bfloat162float(__high2bfloat16(pair)));
  }

  if constexpr (PrefetchDown) {
    // The following Down projection consumes a fixed 2 MiB W4 tensor.  Issue
    // its cache hints while tanh-GELU/row reduction still occupy this kernel,
    // avoiding the extra side-stream kernel used by the earlier prefetch
    // experiment.  The ten M=10 row CTAs partition cache lines globally, so
    // every 128-byte line is requested exactly once rather than once per row.
    constexpr std::int64_t CacheLineBytes = 128;
    const std::int64_t cache_lines =
        (down_weight_bytes + CacheLineBytes - 1) / CacheLineBytes;
    const std::int64_t global_thread =
        static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t global_stride =
        static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t line = global_thread; line < cache_lines;
         line += global_stride) {
      const void* address = down_weight + line * CacheLineBytes;
      asm volatile("prefetch.global.L2 [%0];" : : "l"(address));
    }
  }

  float local_max = 0.0f;
#pragma unroll
  for (int item = 0; item < Items; ++item) {
    local_max = fmaxf(
        local_max, fabsf(__bfloat162float(products[item])));
  }
#pragma unroll
  for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
    local_max = fmaxf(
        local_max,
        __shfl_down_sync(0xffffffffu, local_max, offset));
  }
  __shared__ float warp_maxima[Threads / kWarpSize];
  __shared__ float shared_scale;
  const int lane = threadIdx.x & (kWarpSize - 1);
  const int warp = threadIdx.x / kWarpSize;
  if (lane == 0) warp_maxima[warp] = local_max;
  __syncthreads();
  if (warp == 0) {
    float block_max = warp_maxima[lane];
#pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
      block_max = fmaxf(
          block_max,
          __shfl_down_sync(0xffffffffu, block_max, offset));
    }
    if (lane == 0) {
      shared_scale = __fdividef(fmaxf(block_max, 1.0e-8f), 7.0f);
      scales[row] = shared_scale;
    }
  }
  __syncthreads();
  const float scale = shared_scale;
  const int output_base = row * PackedColumns + threadIdx.x * 2;
#pragma unroll
  for (int pair_index = 0; pair_index < Items / 2; ++pair_index) {
    const int low = max(-7, min(7, __float2int_rn(
        __bfloat162float(products[2 * pair_index]) / scale)));
    const int high = max(-7, min(7, __float2int_rn(
        __bfloat162float(products[2 * pair_index + 1]) / scale)));
    packed[output_base + pair_index] =
        (static_cast<std::uint8_t>(low) & 0xF) |
        ((static_cast<std::uint8_t>(high) & 0xF) << 4);
  }
}

template <
    int QMax, bool PackInt4, bool Interleaved, bool UseGeluLut = false,
    bool UseGeluApprox = false>
void launch_gate_up(
    const torch::Tensor& gate_up, torch::Tensor& output,
    torch::Tensor& scale, std::int64_t columns, int threads,
    cudaStream_t stream) {
  const auto* input = reinterpret_cast<const __nv_bfloat16*>(
      gate_up.data_ptr<at::BFloat16>());
  std::uint8_t* packed = PackInt4 ? output.data_ptr<std::uint8_t>() : nullptr;
  std::int8_t* qinput = PackInt4 ? nullptr : output.data_ptr<std::int8_t>();
  const std::int64_t packed_columns = (columns + 1) / 2;
  if (columns <= 4096) {
    gate_up_quantize_single_read_kernel<
        4096, QMax, PackInt4, Interleaved, UseGeluLut, UseGeluApprox>
        <<<gate_up.size(0), threads, 0, stream>>>(
            input, packed, qinput, scale.data_ptr<float>(), columns,
            packed_columns);
  } else {
    gate_up_quantize_single_read_kernel<
        16384, QMax, PackInt4, Interleaved, UseGeluLut, UseGeluApprox>
        <<<gate_up.size(0), threads, 0, stream>>>(
            input, packed, qinput, scale.data_ptr<float>(), columns,
            packed_columns);
  }
}

// Flow-only fixed H=4096 producer.  The production single-CTA row kernel
// exposes only ten CTAs on A100.  Splitting each row into independent column
// tiles increases tanh-GELU parallelism while preserving both BF16
// materialization points.  The following exact reduction/pack kernel combines
// the unique tile maxima, so no atomics or order-dependent sum is introduced.
template <int Tiles>
__global__ void gate_up_product_interleaved_a4_tile_max_kernel(
    const __nv_bfloat16* gate_up, __nv_bfloat16* product,
    float* tile_max) {
  static_assert(Tiles == 2 || Tiles == 4 || Tiles == 8,
                "Flow GateUp supports 2/4/8 fixed column tiles");
  constexpr int kColumns = 4096;
  constexpr int kInputColumns = 8192;
  constexpr int kTileColumns = kColumns / Tiles;
  const int row = blockIdx.x / Tiles;
  const int tile = blockIdx.x % Tiles;
  const int begin = tile * kTileColumns;
  const int end = begin + kTileColumns;
  float local_max = 0.0f;
  for (int column = begin + threadIdx.x; column < end;
       column += blockDim.x) {
    const __nv_bfloat162 pair =
        reinterpret_cast<const __nv_bfloat162*>(
            gate_up + static_cast<std::int64_t>(row) * kInputColumns)[column];
    const __nv_bfloat16 activated =
        gelu_tanh_bf16(__low2bfloat16(pair));
    const __nv_bfloat16 value = __float2bfloat16_rn(
        __bfloat162float(activated) *
        __bfloat162float(__high2bfloat16(pair)));
    product[static_cast<std::int64_t>(row) * kColumns + column] = value;
    local_max = fmaxf(
        local_max, fabsf(__bfloat162float(value)));
  }
  for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
    local_max = fmaxf(
        local_max, __shfl_down_sync(0xffffffffu, local_max, offset));
  }
  __shared__ float warp_maxima[8];
  const int lane = threadIdx.x & (kWarpSize - 1);
  const int warp = threadIdx.x / kWarpSize;
  if (lane == 0) {
    warp_maxima[warp] = local_max;
  }
  __syncthreads();
  if (warp == 0) {
    float block_max = lane < 8 ? warp_maxima[lane] : 0.0f;
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
      block_max = fmaxf(
          block_max, __shfl_down_sync(0xffffffffu, block_max, offset));
    }
    if (lane == 0) {
      tile_max[row * Tiles + tile] = block_max;
    }
  }
}

template <int QMax, bool PackInt4>
__global__ void product_given_max_quantize_kernel(
    const __nv_bfloat16* product, const float* row_max,
    std::uint8_t* packed, std::int8_t* qinput, float* scales,
    std::int64_t columns, std::int64_t packed_columns) {
  const std::int64_t row = blockIdx.x;
  const float scale = __fdividef(
      fmaxf(row_max[row], 1.0e-8f), static_cast<float>(QMax));
  if (threadIdx.x == 0) scales[row] = scale;
  if constexpr (PackInt4) {
    for (std::int64_t packed_column = threadIdx.x;
         packed_column < packed_columns; packed_column += blockDim.x) {
      const std::int64_t first = 2 * packed_column;
      const int low = max(-7, min(7, __float2int_rn(
          __bfloat162float(product[row * columns + first]) / scale)));
      int high = 0;
      if (first + 1 < columns) {
        high = max(-7, min(7, __float2int_rn(
            __bfloat162float(product[row * columns + first + 1]) / scale)));
      }
      packed[row * packed_columns + packed_column] =
          (static_cast<std::uint8_t>(low) & 0xF) |
          ((static_cast<std::uint8_t>(high) & 0xF) << 4);
    }
  } else {
    for (std::int64_t column = threadIdx.x; column < columns;
         column += blockDim.x) {
      const int quantized = max(-127, min(127, __float2int_rn(
          __bfloat162float(product[row * columns + column]) / scale)));
      qinput[row * columns + column] = static_cast<std::int8_t>(quantized);
    }
  }
}

template <int QMax, bool PackInt4>
__global__ void product_given_tile_max_quantize_kernel(
    const __nv_bfloat16* product, const float* tile_max,
    std::uint8_t* packed, std::int8_t* qinput, float* scales,
    std::int64_t columns, std::int64_t packed_columns,
    std::int64_t tile_count) {
  const std::int64_t row = blockIdx.x;
  __shared__ float warp_maxima[kMaxWarps];
  __shared__ float shared_scale;
  float local_max = 0.0f;
  for (std::int64_t tile = threadIdx.x; tile < tile_count;
       tile += blockDim.x) {
    local_max = fmaxf(local_max, tile_max[row * tile_count + tile]);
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
    float block_max = lane < blockDim.x / kWarpSize ? warp_maxima[lane] : 0.0f;
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
      block_max = fmaxf(
          block_max, __shfl_down_sync(0xffffffffu, block_max, offset));
    }
    if (lane == 0) {
      shared_scale = __fdividef(
          fmaxf(block_max, 1.0e-8f), static_cast<float>(QMax));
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
          __bfloat162float(product[row * columns + first]) / scale)));
      int high = 0;
      if (first + 1 < columns) {
        high = max(-7, min(7, __float2int_rn(
            __bfloat162float(product[row * columns + first + 1]) / scale)));
      }
      packed[row * packed_columns + packed_column] =
          (static_cast<std::uint8_t>(low) & 0xF) |
          ((static_cast<std::uint8_t>(high) & 0xF) << 4);
    }
  } else {
    for (std::int64_t column = threadIdx.x; column < columns;
         column += blockDim.x) {
      const int quantized = max(-127, min(127, __float2int_rn(
          __bfloat162float(product[row * columns + column]) / scale)));
      qinput[row * columns + column] = static_cast<std::int8_t>(quantized);
    }
  }
}

}  // namespace

void gate_up_quantize_interleaved_a4_tiled_out_cuda(
    torch::Tensor gate_up, torch::Tensor product, torch::Tensor tile_max,
    torch::Tensor output, torch::Tensor scale, std::int64_t tiles) {
  TORCH_CHECK(
      gate_up.is_cuda() && product.is_cuda() && tile_max.is_cuda() &&
          output.is_cuda() && scale.is_cuda(),
      "tiled Flow GateUp tensors must be CUDA");
  TORCH_CHECK(
      gate_up.is_contiguous() && product.is_contiguous() &&
          tile_max.is_contiguous() && output.is_contiguous() &&
          scale.is_contiguous(),
      "tiled Flow GateUp tensors must be contiguous");
  TORCH_CHECK(
      gate_up.scalar_type() == torch::kBFloat16 &&
          product.scalar_type() == torch::kBFloat16 &&
          tile_max.scalar_type() == torch::kFloat32 &&
          output.scalar_type() == torch::kUInt8 &&
          scale.scalar_type() == torch::kFloat32,
      "invalid tiled Flow GateUp dtypes");
  TORCH_CHECK(
      gate_up.sizes() == torch::IntArrayRef({10, 8192}) &&
          product.sizes() == torch::IntArrayRef({10, 4096}) &&
          tile_max.dim() == 2 && tile_max.size(0) == 10 &&
          tile_max.size(1) == tiles &&
          output.sizes() == torch::IntArrayRef({10, 2048}) &&
          scale.numel() == 10,
      "tiled Flow GateUp supports only M10 H4096");
  TORCH_CHECK(
      tiles == 2 || tiles == 4 || tiles == 8,
      "tiled Flow GateUp tiles must be 2, 4 or 8");
  const auto device = gate_up.device();
  TORCH_CHECK(
      product.device() == device && tile_max.device() == device &&
          output.device() == device && scale.device() == device,
      "tiled Flow GateUp tensors must share one device");
  c10::cuda::CUDAGuard guard(device);
  const auto stream = c10::cuda::getCurrentCUDAStream();
  const auto* source = reinterpret_cast<const __nv_bfloat16*>(
      gate_up.data_ptr<at::BFloat16>());
  auto* compact = reinterpret_cast<__nv_bfloat16*>(
      product.data_ptr<at::BFloat16>());
  if (tiles == 2) {
    gate_up_product_interleaved_a4_tile_max_kernel<2>
        <<<20, 256, 0, stream>>>(
            source, compact, tile_max.data_ptr<float>());
  } else if (tiles == 4) {
    gate_up_product_interleaved_a4_tile_max_kernel<4>
        <<<40, 256, 0, stream>>>(
            source, compact, tile_max.data_ptr<float>());
  } else {
    gate_up_product_interleaved_a4_tile_max_kernel<8>
        <<<80, 256, 0, stream>>>(
            source, compact, tile_max.data_ptr<float>());
  }
  product_given_tile_max_quantize_kernel<7, true>
      <<<10, 512, 0, stream>>>(
          compact, tile_max.data_ptr<float>(),
          output.data_ptr<std::uint8_t>(), nullptr,
          scale.data_ptr<float>(), 4096, 2048, tiles);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void gate_up_product_given_max_quantize_out_cuda(
    torch::Tensor product, torch::Tensor row_max, torch::Tensor output,
    torch::Tensor scale, std::int64_t bits) {
  TORCH_CHECK(product.is_cuda() && row_max.is_cuda() && output.is_cuda() &&
                  scale.is_cuda(),
              "GateUp product quantization tensors must be CUDA");
  TORCH_CHECK(product.is_contiguous() && row_max.is_contiguous() &&
                  output.is_contiguous() && scale.is_contiguous(),
              "GateUp product quantization tensors must be contiguous");
  TORCH_CHECK(product.dim() == 2 && row_max.dim() == 1 && scale.dim() == 1 &&
                  product.scalar_type() == torch::kBFloat16 &&
                  row_max.scalar_type() == torch::kFloat32 &&
                  scale.scalar_type() == torch::kFloat32 &&
                  scale.numel() == product.size(0),
              "invalid GateUp product/row-max shapes or dtypes");
  const auto rows = product.size(0);
  const auto columns = product.size(1);
  const auto packed_columns = (columns + 1) / 2;
  TORCH_CHECK(row_max.numel() >= rows && row_max.numel() % rows == 0,
              "GateUp row/tile maxima must contain an integral tile count per row");
  const auto tile_count = row_max.numel() / rows;
  if (bits == 4) {
    TORCH_CHECK(output.scalar_type() == torch::kUInt8 &&
                    output.size(0) == rows && output.size(1) == packed_columns,
                "A4 GateUp product output shape mismatch");
  } else if (bits == 8) {
    TORCH_CHECK(output.scalar_type() == torch::kInt8 &&
                    output.size(0) == rows && output.size(1) == columns,
                "A8 GateUp product output shape mismatch");
  } else {
    TORCH_CHECK(false, "GateUp product quantization only supports A4/A8");
  }
  TORCH_CHECK(product.device() == row_max.device() &&
                  product.device() == output.device() &&
                  product.device() == scale.device(),
              "GateUp product quantization tensors must share one device");
  c10::cuda::CUDAGuard guard(product.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  const auto* source = reinterpret_cast<const __nv_bfloat16*>(
      product.data_ptr<at::BFloat16>());
  if (tile_count == 1) {
    if (bits == 4) {
      product_given_max_quantize_kernel<7, true>
          <<<rows, kDefaultThreads, 0, stream>>>(
          source, row_max.data_ptr<float>(), output.data_ptr<std::uint8_t>(),
          nullptr, scale.data_ptr<float>(), columns, packed_columns);
    } else {
      product_given_max_quantize_kernel<127, false>
          <<<rows, kDefaultThreads, 0, stream>>>(
          source, row_max.data_ptr<float>(), nullptr,
          output.data_ptr<std::int8_t>(), scale.data_ptr<float>(), columns,
          packed_columns);
    }
  } else if (bits == 4) {
    product_given_tile_max_quantize_kernel<7, true>
        <<<rows, 512, 0, stream>>>(
        source, row_max.data_ptr<float>(), output.data_ptr<std::uint8_t>(),
        nullptr, scale.data_ptr<float>(), columns, packed_columns, tile_count);
  } else {
    product_given_tile_max_quantize_kernel<127, false>
        <<<rows, 512, 0, stream>>>(
        source, row_max.data_ptr<float>(), nullptr,
        output.data_ptr<std::int8_t>(), scale.data_ptr<float>(), columns,
        packed_columns, tile_count);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void gate_up_product_bf16_out_cuda(
    torch::Tensor gate_up, torch::Tensor output, bool interleaved) {
  TORCH_CHECK(gate_up.is_cuda() && output.is_cuda(),
              "GateUp BF16 product tensors must be CUDA");
  TORCH_CHECK(gate_up.is_contiguous() && output.is_contiguous(),
              "GateUp BF16 product tensors must be contiguous");
  TORCH_CHECK(gate_up.dim() == 2 && output.dim() == 2 &&
                  gate_up.scalar_type() == torch::kBFloat16 &&
                  output.scalar_type() == torch::kBFloat16 &&
                  gate_up.size(1) == 2 * output.size(1) &&
                  gate_up.size(0) == output.size(0),
              "GateUp BF16 product shape/dtype mismatch");
  TORCH_CHECK(gate_up.device() == output.device(),
              "GateUp BF16 product tensors must share one device");
  TORCH_CHECK(output.size(1) > 0 && output.size(1) <= 16384,
              "GateUp BF16 product supports H<=16384");
  c10::cuda::CUDAGuard guard(gate_up.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  const auto* input = reinterpret_cast<const __nv_bfloat16*>(
      gate_up.data_ptr<at::BFloat16>());
  auto* result = reinterpret_cast<__nv_bfloat16*>(
      output.data_ptr<at::BFloat16>());
  if (interleaved) {
    gate_up_product_bf16_kernel<true, false>
        <<<gate_up.size(0), kDefaultThreads, 0, stream>>>(
        input, nullptr, result, output.size(1));
  } else {
    gate_up_product_bf16_kernel<false, false>
        <<<gate_up.size(0), kDefaultThreads, 0, stream>>>(
        input, nullptr, result, output.size(1));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void gate_up_product_separate_bf16_out_cuda(
    torch::Tensor gate, torch::Tensor up, torch::Tensor output) {
  TORCH_CHECK(gate.is_cuda() && up.is_cuda() && output.is_cuda(),
              "separate Gate/Up BF16 product tensors must be CUDA");
  TORCH_CHECK(gate.is_contiguous() && up.is_contiguous() &&
                  output.is_contiguous(),
              "separate Gate/Up BF16 product tensors must be contiguous");
  TORCH_CHECK(gate.dim() == 2 && up.dim() == 2 && output.dim() == 2 &&
                  gate.scalar_type() == torch::kBFloat16 &&
                  up.scalar_type() == torch::kBFloat16 &&
                  output.scalar_type() == torch::kBFloat16 &&
                  gate.sizes() == up.sizes() && gate.sizes() == output.sizes(),
              "separate Gate/Up BF16 product shape/dtype mismatch");
  TORCH_CHECK(gate.device() == up.device() && gate.device() == output.device(),
              "separate Gate/Up BF16 product tensors must share one device");
  TORCH_CHECK(output.size(1) > 0 && output.size(1) <= 16384,
              "separate Gate/Up BF16 product supports H<=16384");
  c10::cuda::CUDAGuard guard(gate.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  const std::int64_t count = output.numel();
  const int blocks = static_cast<int>(
      std::min<std::int64_t>((count + kDefaultThreads - 1) / kDefaultThreads,
                             65535));
  gate_up_product_separate_bf16_kernel
      <<<blocks, kDefaultThreads, 0, stream>>>(
          reinterpret_cast<const __nv_bfloat16*>(
              gate.data_ptr<at::BFloat16>()),
          reinterpret_cast<const __nv_bfloat16*>(up.data_ptr<at::BFloat16>()),
          reinterpret_cast<__nv_bfloat16*>(output.data_ptr<at::BFloat16>()),
          count);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void gate_up_product_smooth_bf16_out_cuda(
    torch::Tensor gate_up, torch::Tensor smooth, torch::Tensor output,
    bool interleaved) {
  TORCH_CHECK(gate_up.is_cuda() && smooth.is_cuda() && output.is_cuda(),
              "smoothed GateUp product tensors must be CUDA");
  TORCH_CHECK(gate_up.is_contiguous() && smooth.is_contiguous() &&
                  output.is_contiguous(),
              "smoothed GateUp product tensors must be contiguous");
  TORCH_CHECK(gate_up.dim() == 2 && output.dim() == 2 && smooth.dim() == 1 &&
                  gate_up.scalar_type() == torch::kBFloat16 &&
                  smooth.scalar_type() == torch::kBFloat16 &&
                  output.scalar_type() == torch::kBFloat16 &&
                  gate_up.size(1) == 2 * output.size(1) &&
                  gate_up.size(0) == output.size(0) &&
                  smooth.numel() == output.size(1),
              "smoothed GateUp product shape/dtype mismatch");
  TORCH_CHECK(gate_up.device() == smooth.device() &&
                  gate_up.device() == output.device(),
              "smoothed GateUp product tensors must share one device");
  TORCH_CHECK(output.size(1) > 0 && output.size(1) <= 16384,
              "smoothed GateUp product supports H<=16384");
  c10::cuda::CUDAGuard guard(gate_up.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  const auto* input = reinterpret_cast<const __nv_bfloat16*>(
      gate_up.data_ptr<at::BFloat16>());
  const auto* scale = reinterpret_cast<const __nv_bfloat16*>(
      smooth.data_ptr<at::BFloat16>());
  auto* result = reinterpret_cast<__nv_bfloat16*>(
      output.data_ptr<at::BFloat16>());
  if (interleaved) {
    gate_up_product_bf16_kernel<true, true>
        <<<gate_up.size(0), kDefaultThreads, 0, stream>>>(
        input, scale, result, output.size(1));
  } else {
    gate_up_product_bf16_kernel<false, true>
        <<<gate_up.size(0), kDefaultThreads, 0, stream>>>(
        input, scale, result, output.size(1));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void gelu_tanh_bf16_inplace_out_cuda(
    torch::Tensor input, torch::Tensor output, std::int64_t variant) {
  TORCH_CHECK(input.is_cuda() && output.is_cuda(),
              "SigLIP GELU tensors must be CUDA");
  TORCH_CHECK(input.is_contiguous() && output.is_contiguous(),
              "SigLIP GELU tensors must be contiguous");
  TORCH_CHECK(input.scalar_type() == torch::kBFloat16 &&
                  output.scalar_type() == torch::kBFloat16 &&
                  input.sizes() == output.sizes(),
              "SigLIP GELU input/output must be equal-shape BF16");
  TORCH_CHECK(input.device() == output.device(),
              "SigLIP GELU tensors must share one device");
  TORCH_CHECK(variant >= 0 && variant <= 7,
              "SigLIP GELU variant must be in [0,7]");
  c10::cuda::CUDAGuard guard(input.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  constexpr int threads = 256;
  // Enough CTAs to occupy the A100 while leaving room for the three parallel
  // camera streams.  ILP, rather than a very large grid, hides tanh latency.
  const int requested_blocks =
      variant == 4 ? 32 : variant == 5 ? 64 : variant == 6 ? 128
                                                     : variant == 7 ? 32 : 256;
  const int blocks = static_cast<int>(std::min<std::int64_t>(
      requested_blocks, (input.numel() + threads - 1) / threads));
  const auto* source = reinterpret_cast<const __nv_bfloat16*>(
      input.data_ptr<at::BFloat16>());
  auto* destination = reinterpret_cast<__nv_bfloat16*>(
      output.data_ptr<at::BFloat16>());
  if (variant == 0) {
    gelu_tanh_bf16_inplace_kernel<1><<<blocks, threads, 0, stream>>>(
        source, destination, input.numel());
  } else if (variant == 1) {
    gelu_tanh_bf16_inplace_kernel<2><<<blocks, threads, 0, stream>>>(
        source, destination, input.numel());
  } else if (variant == 2) {
    gelu_tanh_bf16_inplace_kernel<4><<<blocks, threads, 0, stream>>>(
        source, destination, input.numel());
  } else if (variant == 3) {
    gelu_tanh_bf16_inplace_kernel<8><<<blocks, threads, 0, stream>>>(
        source, destination, input.numel());
  } else if (variant <= 6) {
    gelu_tanh_bf16_inplace_kernel<4><<<blocks, threads, 0, stream>>>(
        source, destination, input.numel());
  } else {
    gelu_tanh_bf16_inplace_kernel<8><<<blocks, threads, 0, stream>>>(
        source, destination, input.numel());
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void gate_up_quantize_impl(
    torch::Tensor gate_up, torch::Tensor output, torch::Tensor scale,
    std::int64_t bits, bool interleaved, std::int64_t threads,
    bool use_gelu_lut, bool use_gelu_approx) {
  TORCH_CHECK(gate_up.is_cuda() && output.is_cuda() && scale.is_cuda(),
              "GateUp quantization tensors must be CUDA");
  TORCH_CHECK(gate_up.is_contiguous() && output.is_contiguous() &&
                  scale.is_contiguous(),
              "GateUp quantization tensors must be contiguous");
  TORCH_CHECK(gate_up.dim() == 2 && output.dim() == 2 && scale.dim() == 1,
              "GateUp quantization expects 2D input/output and 1D scale");
  TORCH_CHECK(gate_up.scalar_type() == torch::kBFloat16 &&
                  scale.scalar_type() == torch::kFloat32,
              "GateUp production input must be BF16 and scale FP32");
  TORCH_CHECK(gate_up.size(1) % 2 == 0,
              "GateUp concatenated output must have an even column count");
  const std::int64_t columns = gate_up.size(1) / 2;
  TORCH_CHECK(columns > 0 && columns <= 16384,
              "GateUp production quantization supports H <= 16384");
  TORCH_CHECK(scale.numel() == gate_up.size(0),
              "GateUp scale must contain one value per row");
  // Both frozen pi0.5 shapes currently select 512 threads. Explicit values
  // remain available for audited tournaments; 1024 was neutral for prefix and
  // only ~0.08 ms/inference better in isolated flow tests, below promotion.
  const std::int64_t selected_threads =
      threads == 0 ? (columns >= 4096 ? 512 : 256) : threads;
  TORCH_CHECK(selected_threads == 128 || selected_threads == 256 ||
                  selected_threads == 512 || selected_threads == 1024,
              "GateUp threads must be auto(0) or one of {128, 256, 512, 1024}");
  TORCH_CHECK(gate_up.device() == output.device() &&
                  gate_up.device() == scale.device(),
              "GateUp quantization tensors must share one device");
  if (bits == 4) {
    TORCH_CHECK(output.scalar_type() == torch::kUInt8 &&
                    output.size(0) == gate_up.size(0) &&
                    output.size(1) == (columns + 1) / 2,
                "A4 GateUp output must be packed uint8 [M,ceil(H/2)]");
  } else if (bits == 8) {
    TORCH_CHECK(output.scalar_type() == torch::kInt8 &&
                    output.size(0) == gate_up.size(0) &&
                    output.size(1) == columns,
                "A8 GateUp output must be int8 [M,H]");
  } else {
    TORCH_CHECK(false, "GateUp quantization only supports A4/A8");
  }

  c10::cuda::CUDAGuard guard(gate_up.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  if (use_gelu_lut) ensure_gelu_tanh_bf16_lut(stream);
  if (use_gelu_approx) {
    const bool frozen_flow =
        bits == 4 && gate_up.size(0) == 10 && columns == 4096;
    const bool frozen_prefix =
        bits == 8 && gate_up.size(0) == 544 && columns == 16384;
    TORCH_CHECK(
        !use_gelu_lut && interleaved && (frozen_flow || frozen_prefix),
        "approximate GateUp supports only frozen Flow M10/H4096 A4 or "
        "Prefix M544/H16384 A8 diagnostics");
    if (frozen_flow) {
      launch_gate_up<7, true, true, false, true>(
          gate_up, output, scale, columns,
          static_cast<int>(selected_threads), stream);
    } else {
      launch_gate_up<127, false, true, false, true>(
          gate_up, output, scale, columns,
          static_cast<int>(selected_threads), stream);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
  if (bits == 4) {
    if (interleaved) {
      if (use_gelu_lut) {
        launch_gate_up<7, true, true, true>(
            gate_up, output, scale, columns,
            static_cast<int>(selected_threads), stream);
      } else {
        launch_gate_up<7, true, true>(
            gate_up, output, scale, columns,
            static_cast<int>(selected_threads), stream);
      }
    } else {
      if (use_gelu_lut) {
        launch_gate_up<7, true, false, true>(
            gate_up, output, scale, columns,
            static_cast<int>(selected_threads), stream);
      } else {
        launch_gate_up<7, true, false>(
            gate_up, output, scale, columns,
            static_cast<int>(selected_threads), stream);
      }
    }
  } else {
    if (interleaved) {
      if (use_gelu_lut) {
        launch_gate_up<127, false, true, true>(
            gate_up, output, scale, columns,
            static_cast<int>(selected_threads), stream);
      } else {
        launch_gate_up<127, false, true>(
            gate_up, output, scale, columns,
            static_cast<int>(selected_threads), stream);
      }
    } else {
      if (use_gelu_lut) {
        launch_gate_up<127, false, false, true>(
            gate_up, output, scale, columns,
            static_cast<int>(selected_threads), stream);
      } else {
        launch_gate_up<127, false, false>(
            gate_up, output, scale, columns,
            static_cast<int>(selected_threads), stream);
      }
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void gate_up_quantize_out_cuda(
    torch::Tensor gate_up, torch::Tensor output, torch::Tensor scale,
    std::int64_t bits, bool interleaved, std::int64_t threads) {
  gate_up_quantize_impl(
      gate_up, output, scale, bits, interleaved, threads, false, false);
}

void gate_up_quantize_dual_int4_out_cuda(
    torch::Tensor gate_up, torch::Tensor low_plane,
    torch::Tensor high_plane, torch::Tensor scale,
    bool interleaved, std::int64_t threads) {
  TORCH_CHECK(
      gate_up.is_cuda() && low_plane.is_cuda() && high_plane.is_cuda() &&
          scale.is_cuda(),
      "dual-plane GateUp tensors must be CUDA");
  TORCH_CHECK(
      gate_up.is_contiguous() && low_plane.is_contiguous() &&
          high_plane.is_contiguous() && scale.is_contiguous(),
      "dual-plane GateUp tensors must be contiguous");
  TORCH_CHECK(
      gate_up.dim() == 2 && low_plane.dim() == 2 &&
          high_plane.dim() == 2 && scale.dim() == 1 &&
          gate_up.scalar_type() == torch::kBFloat16 &&
          low_plane.scalar_type() == torch::kUInt8 &&
          high_plane.scalar_type() == torch::kUInt8 &&
          scale.scalar_type() == torch::kFloat32,
      "invalid dual-plane GateUp shapes or dtypes");
  TORCH_CHECK(gate_up.size(1) % 2 == 0,
              "dual-plane GateUp width must be even");
  const std::int64_t rows = gate_up.size(0);
  const std::int64_t columns = gate_up.size(1) / 2;
  const std::int64_t packed_columns = (columns + 1) / 2;
  TORCH_CHECK(
      rows == 544 && columns == 16384 && interleaved,
      "dual-plane GateUp is specialized for interleaved M544/H16384");
  TORCH_CHECK(
      low_plane.sizes() == torch::IntArrayRef({rows, packed_columns}) &&
          high_plane.sizes() == low_plane.sizes() && scale.numel() == rows,
      "dual-plane GateUp output shape mismatch");
  TORCH_CHECK(
      threads == 512 || threads == 1024,
      "dual-plane GateUp threads must be 512 or 1024");
  const auto device = gate_up.device();
  TORCH_CHECK(
      low_plane.device() == device && high_plane.device() == device &&
          scale.device() == device,
      "dual-plane GateUp tensors must share one device");
  c10::cuda::CUDAGuard guard(device);
  const auto stream = c10::cuda::getCurrentCUDAStream();
  gate_up_quantize_dual_int4_single_read_kernel<16384, true>
      <<<rows, threads, 0, stream>>>(
          reinterpret_cast<const __nv_bfloat16*>(
              gate_up.data_ptr<at::BFloat16>()),
          low_plane.data_ptr<std::uint8_t>(),
          high_plane.data_ptr<std::uint8_t>(),
          scale.data_ptr<float>(), columns, packed_columns);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void gate_up_quantize_pow2_dual_int4_out_cuda(
    torch::Tensor gate_up, torch::Tensor low_plane,
    torch::Tensor high_plane, torch::Tensor scale,
    std::int64_t threads) {
  TORCH_CHECK(
      gate_up.is_cuda() && low_plane.is_cuda() && high_plane.is_cuda() &&
          scale.is_cuda(),
      "power-of-two dual-plane GateUp tensors must be CUDA");
  TORCH_CHECK(
      gate_up.is_contiguous() && low_plane.is_contiguous() &&
          high_plane.is_contiguous() && scale.is_contiguous(),
      "power-of-two dual-plane GateUp tensors must be contiguous");
  TORCH_CHECK(
      gate_up.scalar_type() == torch::kBFloat16 &&
          low_plane.scalar_type() == torch::kUInt8 &&
          high_plane.scalar_type() == torch::kUInt8 &&
          scale.scalar_type() == torch::kFloat32 && gate_up.dim() == 2 &&
          gate_up.sizes() == torch::IntArrayRef({544, 32768}) &&
          low_plane.sizes() == torch::IntArrayRef({544, 8192}) &&
          high_plane.sizes() == low_plane.sizes() && scale.numel() == 544,
      "power-of-two dual-plane GateUp is restricted to M544/H16384");
  TORCH_CHECK(
      gate_up.device() == low_plane.device() &&
          gate_up.device() == high_plane.device() &&
          gate_up.device() == scale.device(),
      "power-of-two dual-plane GateUp tensors must share one device");
  TORCH_CHECK(threads == 512 || threads == 1024,
              "power-of-two dual-plane GateUp threads must be 512 or 1024");
  c10::cuda::CUDAGuard guard(gate_up.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
#define DYQ_LAUNCH_POW2_GATE_UP_DUAL(Threads)                            \
  gate_up_quantize_dual_int4_single_read_kernel<16384, true, true>       \
      <<<544, Threads, 0, stream>>>(                                    \
          reinterpret_cast<const __nv_bfloat16*>(                       \
              gate_up.data_ptr<at::BFloat16>()),                        \
          low_plane.data_ptr<std::uint8_t>(),                           \
          high_plane.data_ptr<std::uint8_t>(), scale.data_ptr<float>(), \
          16384, 8192)
  if (threads == 512) {
    DYQ_LAUNCH_POW2_GATE_UP_DUAL(512);
  } else {
    DYQ_LAUNCH_POW2_GATE_UP_DUAL(1024);
  }
#undef DYQ_LAUNCH_POW2_GATE_UP_DUAL
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void gate_up_quantize_dual_int4_register_out_cuda(
    torch::Tensor gate_up, torch::Tensor low_plane,
    torch::Tensor high_plane, torch::Tensor scale, std::int64_t threads,
    bool approximate_gelu, bool hybrid_exact_gelu,
    bool immediate_hybrid_exact_gelu) {
  TORCH_CHECK(
      gate_up.is_cuda() && low_plane.is_cuda() && high_plane.is_cuda() &&
          scale.is_cuda(),
      "register dual-plane GateUp tensors must be CUDA");
  TORCH_CHECK(
      gate_up.is_contiguous() && low_plane.is_contiguous() &&
          high_plane.is_contiguous() && scale.is_contiguous(),
      "register dual-plane GateUp tensors must be contiguous");
  TORCH_CHECK(
      gate_up.scalar_type() == torch::kBFloat16 &&
          low_plane.scalar_type() == torch::kUInt8 &&
          high_plane.scalar_type() == torch::kUInt8 &&
          scale.scalar_type() == torch::kFloat32,
      "invalid register dual-plane GateUp dtypes");
  const auto rows = gate_up.size(0);
  TORCH_CHECK(
      gate_up.dim() == 2 && rows > 0 && gate_up.size(1) == 32768 &&
          low_plane.sizes() == torch::IntArrayRef({rows, 8192}) &&
          high_plane.sizes() == low_plane.sizes() && scale.numel() == rows,
      "register dual-plane GateUp requires Mx32768 input and Mx8192 planes");
  TORCH_CHECK(
      threads == 256 || threads == 512 || threads == 1024,
      "register dual-plane GateUp threads must be 256, 512, or 1024");
  const auto device = gate_up.device();
  TORCH_CHECK(
      low_plane.device() == device && high_plane.device() == device &&
          scale.device() == device,
      "register dual-plane GateUp tensors must share one device");
  c10::cuda::CUDAGuard guard(device);
#define LAUNCH_REGISTER_DUAL(Threads, Mode)                                \
  gate_up_quantize_interleaved_dual_int4_prefix_register_kernel<          \
      Threads, Mode>                                                       \
      <<<rows, Threads, 0, c10::cuda::getCurrentCUDAStream()>>>(           \
          reinterpret_cast<const __nv_bfloat16*>(                          \
              gate_up.data_ptr<at::BFloat16>()),                           \
          low_plane.data_ptr<std::uint8_t>(),                              \
          high_plane.data_ptr<std::uint8_t>(), scale.data_ptr<float>())
  TORCH_CHECK(
      static_cast<int>(approximate_gelu) + static_cast<int>(hybrid_exact_gelu) +
              static_cast<int>(immediate_hybrid_exact_gelu) <=
          1,
      "GELU modes are mutually exclusive");
  if (hybrid_exact_gelu) ensure_gelu_tanh_bf16_lut(
      c10::cuda::getCurrentCUDAStream());
  if (threads == 256 && approximate_gelu) {
    LAUNCH_REGISTER_DUAL(256, 1);
  } else if (threads == 512 && approximate_gelu) {
    LAUNCH_REGISTER_DUAL(512, 1);
  } else if (threads == 1024 && approximate_gelu) {
    LAUNCH_REGISTER_DUAL(1024, 1);
  } else if (threads == 256 && hybrid_exact_gelu) {
    LAUNCH_REGISTER_DUAL(256, 2);
  } else if (threads == 512 && hybrid_exact_gelu) {
    LAUNCH_REGISTER_DUAL(512, 2);
  } else if (threads == 1024 && hybrid_exact_gelu) {
    LAUNCH_REGISTER_DUAL(1024, 2);
  } else if (threads == 256 && immediate_hybrid_exact_gelu) {
    LAUNCH_REGISTER_DUAL(256, 3);
  } else if (threads == 512 && immediate_hybrid_exact_gelu) {
    LAUNCH_REGISTER_DUAL(512, 3);
  } else if (threads == 1024 && immediate_hybrid_exact_gelu) {
    LAUNCH_REGISTER_DUAL(1024, 3);
  } else if (threads == 256) {
    LAUNCH_REGISTER_DUAL(256, 0);
  } else if (threads == 512) {
    LAUNCH_REGISTER_DUAL(512, 0);
  } else {
    LAUNCH_REGISTER_DUAL(1024, 0);
  }
#undef LAUNCH_REGISTER_DUAL
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void gelu_tanh_bf16_exact_approx_out_cuda(
    torch::Tensor input, torch::Tensor exact, torch::Tensor approximate) {
  TORCH_CHECK(
      input.is_cuda() && exact.is_cuda() && approximate.is_cuda() &&
          input.is_contiguous() && exact.is_contiguous() &&
          approximate.is_contiguous() &&
          input.scalar_type() == torch::kBFloat16 &&
          exact.scalar_type() == torch::kBFloat16 &&
          approximate.scalar_type() == torch::kBFloat16 &&
          exact.sizes() == input.sizes() && approximate.sizes() == input.sizes(),
      "BF16 GELU diagnostic tensors must be matching contiguous CUDA tensors");
  const auto device = input.device();
  TORCH_CHECK(
      exact.device() == device && approximate.device() == device,
      "BF16 GELU diagnostic tensors must share one device");
  c10::cuda::CUDAGuard guard(device);
  constexpr int threads = 256;
  const int blocks = static_cast<int>((input.numel() + threads - 1) / threads);
  gelu_tanh_bf16_exact_approx_kernel<<<
      blocks, threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
          reinterpret_cast<const __nv_bfloat16*>(
              input.data_ptr<at::BFloat16>()),
          reinterpret_cast<__nv_bfloat16*>(exact.data_ptr<at::BFloat16>()),
          reinterpret_cast<__nv_bfloat16*>(
              approximate.data_ptr<at::BFloat16>()),
          input.numel());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void gate_up_quantize_pow2_dual_int4_register_out_cuda(
    torch::Tensor gate_up, torch::Tensor low_plane,
    torch::Tensor high_plane, torch::Tensor scale, std::int64_t threads) {
  TORCH_CHECK(
      gate_up.is_cuda() && low_plane.is_cuda() && high_plane.is_cuda() &&
          scale.is_cuda(),
      "power-of-two register dual-plane GateUp tensors must be CUDA");
  TORCH_CHECK(
      gate_up.is_contiguous() && low_plane.is_contiguous() &&
          high_plane.is_contiguous() && scale.is_contiguous(),
      "power-of-two register dual-plane GateUp tensors must be contiguous");
  TORCH_CHECK(
          gate_up.scalar_type() == torch::kBFloat16 &&
          low_plane.scalar_type() == torch::kUInt8 &&
          high_plane.scalar_type() == torch::kUInt8 &&
          scale.scalar_type() == torch::kFloat32 && gate_up.dim() == 2 &&
          gate_up.sizes() == torch::IntArrayRef({544, 32768}) &&
          low_plane.sizes() == torch::IntArrayRef({544, 8192}) &&
          high_plane.sizes() == low_plane.sizes() && scale.numel() == 544,
      "power-of-two register dual-plane GateUp requires M544/H16384");
  TORCH_CHECK(
      gate_up.device() == low_plane.device() &&
          gate_up.device() == high_plane.device() &&
          gate_up.device() == scale.device(),
      "power-of-two register dual-plane GateUp tensors must share one device");
  TORCH_CHECK(threads == 256 || threads == 512 || threads == 1024,
              "power-of-two register GateUp threads must be 256/512/1024");
  c10::cuda::CUDAGuard guard(gate_up.device());
#define LAUNCH_POW2_REGISTER_DUAL(Threads)                                 \
  gate_up_quantize_interleaved_dual_int4_prefix_register_kernel<          \
      Threads, 0, true>                                                    \
      <<<544, Threads, 0, c10::cuda::getCurrentCUDAStream()>>>(           \
          reinterpret_cast<const __nv_bfloat16*>(                          \
              gate_up.data_ptr<at::BFloat16>()),                           \
          low_plane.data_ptr<std::uint8_t>(),                              \
          high_plane.data_ptr<std::uint8_t>(), scale.data_ptr<float>())
  if (threads == 256) {
    LAUNCH_POW2_REGISTER_DUAL(256);
  } else if (threads == 512) {
    LAUNCH_POW2_REGISTER_DUAL(512);
  } else {
    LAUNCH_POW2_REGISTER_DUAL(1024);
  }
#undef LAUNCH_POW2_REGISTER_DUAL
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void gate_up_quantize_lut_out_cuda(
    torch::Tensor gate_up, torch::Tensor output, torch::Tensor scale,
    std::int64_t bits, bool interleaved, std::int64_t threads) {
  gate_up_quantize_impl(
      gate_up, output, scale, bits, interleaved, threads, true, false);
}

void gate_up_quantize_approx_out_cuda(
    torch::Tensor gate_up, torch::Tensor output, torch::Tensor scale,
    std::int64_t bits, bool interleaved, std::int64_t threads) {
  gate_up_quantize_impl(
      gate_up, output, scale, bits, interleaved, threads, false, true);
}

void gate_up_quantize_interleaved_a8_unroll_out_cuda(
    torch::Tensor gate_up, torch::Tensor output, torch::Tensor scale,
    std::int64_t threads, std::int64_t unroll) {
  TORCH_CHECK(gate_up.is_cuda() && output.is_cuda() && scale.is_cuda(),
              "GateUp A8 ILP tensors must be CUDA");
  TORCH_CHECK(gate_up.is_contiguous() && output.is_contiguous() &&
                  scale.is_contiguous(),
              "GateUp A8 ILP tensors must be contiguous");
  TORCH_CHECK(gate_up.dim() == 2 && output.dim() == 2 && scale.dim() == 1 &&
                  gate_up.scalar_type() == torch::kBFloat16 &&
                  output.scalar_type() == torch::kInt8 &&
                  scale.scalar_type() == torch::kFloat32 &&
                  gate_up.size(1) == 2 * output.size(1) &&
                  gate_up.size(0) == output.size(0) &&
                  scale.numel() == gate_up.size(0),
              "invalid GateUp A8 ILP shapes or dtypes");
  TORCH_CHECK(output.size(1) == 4096 || output.size(1) == 16384,
              "GateUp A8 ILP supports only frozen H=4096/16384");
  TORCH_CHECK(threads == 256 || threads == 512 || threads == 1024,
              "GateUp A8 ILP threads must be 256/512/1024");
  TORCH_CHECK(unroll == 1 || unroll == 2 || unroll == 4 || unroll == 16,
              "GateUp A8 ILP unroll must be 1/2/4 or register mode 16");
  TORCH_CHECK(gate_up.device() == output.device() &&
                  gate_up.device() == scale.device(),
              "GateUp A8 ILP tensors must share one device");
  c10::cuda::CUDAGuard guard(gate_up.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
#define DYQ_LAUNCH_GATE_UP_A8_ILP(Columns, Threads, Unroll)                  \
  gate_up_quantize_interleaved_a8_unroll_kernel<Columns, Unroll><<<         \
      gate_up.size(0), Threads, 0, stream>>>(                               \
      reinterpret_cast<const __nv_bfloat16*>(                               \
          gate_up.data_ptr<at::BFloat16>()),                                \
      output.data_ptr<std::int8_t>(), scale.data_ptr<float>())
#define DYQ_DISPATCH_GATE_UP_A8_ILP(Columns, Threads)                        \
  if (unroll == 1) {                                                         \
    DYQ_LAUNCH_GATE_UP_A8_ILP(Columns, Threads, 1);                          \
  } else if (unroll == 2) {                                                  \
    DYQ_LAUNCH_GATE_UP_A8_ILP(Columns, Threads, 2);                          \
  } else {                                                                   \
    DYQ_LAUNCH_GATE_UP_A8_ILP(Columns, Threads, 4);                          \
  }
  if (unroll == 16) {
    TORCH_CHECK(
        output.size(1) == 16384 && threads == 1024 &&
            gate_up.size(0) == 544,
        "GateUp A8 register mode requires frozen M544/H16384/t1024");
    gate_up_quantize_interleaved_a8_prefix_register_kernel<<<
        544, 1024, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(
            gate_up.data_ptr<at::BFloat16>()),
        output.data_ptr<std::int8_t>(), scale.data_ptr<float>());
  } else if (output.size(1) == 4096) {
    if (threads == 256) {
      DYQ_DISPATCH_GATE_UP_A8_ILP(4096, 256);
    } else if (threads == 512) {
      DYQ_DISPATCH_GATE_UP_A8_ILP(4096, 512);
    } else {
      DYQ_DISPATCH_GATE_UP_A8_ILP(4096, 1024);
    }
  } else if (threads == 256) {
    DYQ_DISPATCH_GATE_UP_A8_ILP(16384, 256);
  } else if (threads == 512) {
    DYQ_DISPATCH_GATE_UP_A8_ILP(16384, 512);
  } else {
    DYQ_DISPATCH_GATE_UP_A8_ILP(16384, 1024);
  }
#undef DYQ_DISPATCH_GATE_UP_A8_ILP
#undef DYQ_LAUNCH_GATE_UP_A8_ILP
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void gate_up_transposed_quantize_int8_out_cuda(
    torch::Tensor transposed_gate_up, torch::Tensor product,
    torch::Tensor tile_max, torch::Tensor output, torch::Tensor scale,
    std::int64_t tile_channels) {
  TORCH_CHECK(
      transposed_gate_up.is_cuda() && product.is_cuda() &&
          tile_max.is_cuda() && output.is_cuda() && scale.is_cuda(),
      "transposed GateUp tensors must be CUDA");
  TORCH_CHECK(
      transposed_gate_up.is_contiguous() && product.is_contiguous() &&
          tile_max.is_contiguous() && output.is_contiguous() &&
          scale.is_contiguous(),
      "transposed GateUp tensors must be contiguous");
  TORCH_CHECK(
      transposed_gate_up.scalar_type() == torch::kBFloat16 &&
          product.scalar_type() == torch::kBFloat16 &&
          tile_max.scalar_type() == torch::kFloat32 &&
          output.scalar_type() == torch::kInt8 &&
          scale.scalar_type() == torch::kFloat32,
      "invalid transposed GateUp dtypes");
  TORCH_CHECK(
      transposed_gate_up.sizes() ==
              torch::IntArrayRef({kPrefixRows, 2 * kPrefixProductColumns}) &&
          product.sizes() ==
              torch::IntArrayRef({kPrefixRows, kPrefixProductColumns}) &&
          tile_max.size(0) == kPrefixRows &&
          tile_max.size(1) * tile_channels == kPrefixProductColumns &&
          output.sizes() ==
              torch::IntArrayRef({kPrefixRows, kPrefixProductColumns}) &&
          scale.numel() == kPrefixRows,
      "transposed GateUp supports only fixed M544/H16384");
  TORCH_CHECK(
      tile_channels == 32 || tile_channels == 64 || tile_channels == 128,
      "transposed GateUp tile_channels must be 32/64/128");
  const auto device = transposed_gate_up.device();
  TORCH_CHECK(
      product.device() == device && tile_max.device() == device &&
          output.device() == device && scale.device() == device,
      "transposed GateUp tensors must share one device");
  c10::cuda::CUDAGuard guard(device);
  const auto stream = c10::cuda::getCurrentCUDAStream();
  const dim3 grid(
      kPrefixProductColumns / tile_channels,
      (kPrefixRows + kTransposeTile - 1) / kTransposeTile);
  const auto* source = reinterpret_cast<const __nv_bfloat16*>(
      transposed_gate_up.data_ptr<at::BFloat16>());
  auto* compact = reinterpret_cast<__nv_bfloat16*>(
      product.data_ptr<at::BFloat16>());
  if (tile_channels == 32) {
    gate_up_transposed_product_tile_max_bf16_kernel<32><<<
        grid, 256, 0, stream>>>(
            source, compact, tile_max.data_ptr<float>());
    gate_up_product_tile_max_quantize_int8_kernel<32><<<
        kPrefixRows, 512, 0, stream>>>(
            compact, tile_max.data_ptr<float>(),
            output.data_ptr<std::int8_t>(), scale.data_ptr<float>());
  } else if (tile_channels == 64) {
    gate_up_transposed_product_tile_max_bf16_kernel<64><<<
        grid, 256, 0, stream>>>(
            source, compact, tile_max.data_ptr<float>());
    gate_up_product_tile_max_quantize_int8_kernel<64><<<
        kPrefixRows, 512, 0, stream>>>(
            compact, tile_max.data_ptr<float>(),
            output.data_ptr<std::int8_t>(), scale.data_ptr<float>());
  } else {
    gate_up_transposed_product_tile_max_bf16_kernel<128><<<
        grid, 256, 0, stream>>>(
            source, compact, tile_max.data_ptr<float>());
    gate_up_product_tile_max_quantize_int8_kernel<128><<<
        kPrefixRows, 512, 0, stream>>>(
            compact, tile_max.data_ptr<float>(),
            output.data_ptr<std::int8_t>(), scale.data_ptr<float>());
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void gate_up_product_tile_max_quantize_dual_int4_out_cuda(
    torch::Tensor product, torch::Tensor tile_max,
    torch::Tensor low_plane, torch::Tensor high_plane,
    torch::Tensor scale) {
  TORCH_CHECK(
      product.is_cuda() && tile_max.is_cuda() && low_plane.is_cuda() &&
          high_plane.is_cuda() && scale.is_cuda(),
      "compact GateUp dual-pack tensors must be CUDA");
  TORCH_CHECK(
      product.is_contiguous() && tile_max.is_contiguous() &&
          low_plane.is_contiguous() && high_plane.is_contiguous() &&
          scale.is_contiguous(),
      "compact GateUp dual-pack tensors must be contiguous");
  TORCH_CHECK(
      product.scalar_type() == torch::kBFloat16 &&
          tile_max.scalar_type() == torch::kFloat32 &&
          low_plane.scalar_type() == torch::kUInt8 &&
          high_plane.scalar_type() == torch::kUInt8 &&
          scale.scalar_type() == torch::kFloat32,
      "invalid compact GateUp dual-pack dtypes");
  TORCH_CHECK(
      product.sizes() == torch::IntArrayRef({544, 16384}) &&
          tile_max.sizes() == torch::IntArrayRef({544, 256}) &&
          low_plane.sizes() == torch::IntArrayRef({544, 8192}) &&
          high_plane.sizes() == low_plane.sizes() &&
          scale.numel() == 544,
      "compact GateUp dual-pack supports only M544/H16384");
  const auto device = product.device();
  TORCH_CHECK(
      tile_max.device() == device && low_plane.device() == device &&
          high_plane.device() == device && scale.device() == device,
      "compact GateUp dual-pack tensors must share one device");
  c10::cuda::CUDAGuard guard(device);
  const auto stream = c10::cuda::getCurrentCUDAStream();
  gate_up_product_tile_max_quantize_dual_int4_kernel<<<
      544, 512, 0, stream>>>(
          reinterpret_cast<const __nv_bfloat16*>(
              product.data_ptr<at::BFloat16>()),
          tile_max.data_ptr<float>(), low_plane.data_ptr<std::uint8_t>(),
          high_plane.data_ptr<std::uint8_t>(), scale.data_ptr<float>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void gate_up_product_tile_max_quantize_dual_int4_register_out_cuda(
    torch::Tensor product, torch::Tensor tile_max,
    torch::Tensor low_plane, torch::Tensor high_plane,
    torch::Tensor scale, std::int64_t threads) {
  TORCH_CHECK(
      product.is_cuda() && tile_max.is_cuda() && low_plane.is_cuda() &&
          high_plane.is_cuda() && scale.is_cuda(),
      "register compact GateUp dual-pack tensors must be CUDA");
  TORCH_CHECK(
      product.is_contiguous() && tile_max.is_contiguous() &&
          low_plane.is_contiguous() && high_plane.is_contiguous() &&
          scale.is_contiguous(),
      "register compact GateUp dual-pack tensors must be contiguous");
  TORCH_CHECK(
      product.scalar_type() == torch::kBFloat16 &&
          tile_max.scalar_type() == torch::kFloat32 &&
          low_plane.scalar_type() == torch::kUInt8 &&
          high_plane.scalar_type() == torch::kUInt8 &&
          scale.scalar_type() == torch::kFloat32,
      "invalid register compact GateUp dual-pack dtypes");
  TORCH_CHECK(
      product.sizes() == torch::IntArrayRef({544, 16384}) &&
          tile_max.sizes() == torch::IntArrayRef({544, 256}) &&
          low_plane.sizes() == torch::IntArrayRef({544, 8192}) &&
          high_plane.sizes() == low_plane.sizes() && scale.numel() == 544,
      "register compact GateUp dual-pack supports only M544/H16384");
  TORCH_CHECK(
      threads == 512 || threads == 1024,
      "register compact GateUp dual-pack threads must be 512 or 1024");
  const auto device = product.device();
  TORCH_CHECK(
      tile_max.device() == device && low_plane.device() == device &&
          high_plane.device() == device && scale.device() == device,
      "register compact GateUp dual-pack tensors must share one device");
  c10::cuda::CUDAGuard guard(device);
  const auto stream = c10::cuda::getCurrentCUDAStream();
#define LAUNCH_PRODUCT_REGISTER_DUAL(Threads)                            \
  gate_up_product_tile_max_quantize_dual_int4_register_kernel<Threads>  \
      <<<544, Threads, 0, stream>>>(                                    \
          reinterpret_cast<const __nv_bfloat16*>(                       \
              product.data_ptr<at::BFloat16>()),                        \
          tile_max.data_ptr<float>(), low_plane.data_ptr<std::uint8_t>(), \
          high_plane.data_ptr<std::uint8_t>(), scale.data_ptr<float>())
  if (threads == 512) {
    LAUNCH_PRODUCT_REGISTER_DUAL(512);
  } else {
    LAUNCH_PRODUCT_REGISTER_DUAL(1024);
  }
#undef LAUNCH_PRODUCT_REGISTER_DUAL
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void gate_up_product_tile_max_quantize_dual_int4_reciprocal_register_out_cuda(
    torch::Tensor product, torch::Tensor tile_max,
    torch::Tensor low_plane, torch::Tensor high_plane,
    torch::Tensor scale, std::int64_t threads) {
  TORCH_CHECK(
      product.is_cuda() && tile_max.is_cuda() && low_plane.is_cuda() &&
          high_plane.is_cuda() && scale.is_cuda(),
      "reciprocal compact GateUp dual-pack tensors must be CUDA");
  TORCH_CHECK(
      product.is_contiguous() && tile_max.is_contiguous() &&
          low_plane.is_contiguous() && high_plane.is_contiguous() &&
          scale.is_contiguous(),
      "reciprocal compact GateUp dual-pack tensors must be contiguous");
  TORCH_CHECK(
      product.scalar_type() == torch::kBFloat16 &&
          tile_max.scalar_type() == torch::kFloat32 &&
          low_plane.scalar_type() == torch::kUInt8 &&
          high_plane.scalar_type() == torch::kUInt8 &&
          scale.scalar_type() == torch::kFloat32,
      "invalid reciprocal compact GateUp dual-pack dtypes");
  TORCH_CHECK(
      product.sizes() == torch::IntArrayRef({544, 16384}) &&
          tile_max.sizes() == torch::IntArrayRef({544, 256}) &&
          low_plane.sizes() == torch::IntArrayRef({544, 8192}) &&
          high_plane.sizes() == low_plane.sizes() && scale.numel() == 544,
      "reciprocal compact GateUp dual-pack supports only M544/H16384");
  TORCH_CHECK(
      threads == 512 || threads == 1024,
      "reciprocal compact GateUp dual-pack threads must be 512 or 1024");
  const auto device = product.device();
  TORCH_CHECK(
      tile_max.device() == device && low_plane.device() == device &&
          high_plane.device() == device && scale.device() == device,
      "reciprocal compact GateUp dual-pack tensors must share one device");
  c10::cuda::CUDAGuard guard(device);
  const auto stream = c10::cuda::getCurrentCUDAStream();
#define LAUNCH_PRODUCT_RECIPROCAL_DUAL(Threads)                         \
  gate_up_product_tile_max_quantize_dual_int4_register_kernel<         \
      Threads, true><<<544, Threads, 0, stream>>>(                      \
          reinterpret_cast<const __nv_bfloat16*>(                      \
              product.data_ptr<at::BFloat16>()),                       \
          tile_max.data_ptr<float>(), low_plane.data_ptr<std::uint8_t>(), \
          high_plane.data_ptr<std::uint8_t>(), scale.data_ptr<float>())
  if (threads == 512) {
    LAUNCH_PRODUCT_RECIPROCAL_DUAL(512);
  } else {
    LAUNCH_PRODUCT_RECIPROCAL_DUAL(1024);
  }
#undef LAUNCH_PRODUCT_RECIPROCAL_DUAL
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void gate_up_quantize_interleaved_a4_ilp4_out_cuda(
    torch::Tensor gate_up, torch::Tensor output, torch::Tensor scale) {
  TORCH_CHECK(gate_up.is_cuda() && output.is_cuda() && scale.is_cuda(),
              "GateUp A4 ILP tensors must be CUDA");
  TORCH_CHECK(gate_up.is_contiguous() && output.is_contiguous() &&
                  scale.is_contiguous(),
              "GateUp A4 ILP tensors must be contiguous");
  TORCH_CHECK(gate_up.dim() == 2 && output.dim() == 2 && scale.dim() == 1 &&
                  gate_up.scalar_type() == torch::kBFloat16 &&
                  output.scalar_type() == torch::kUInt8 &&
                  scale.scalar_type() == torch::kFloat32 &&
                  gate_up.size(0) == 968 && gate_up.size(1) == 32768 &&
                  output.size(0) == 968 && output.size(1) == 8192 &&
                  scale.numel() == 968,
              "GateUp A4 ILP supports only frozen prefix M968/H16384");
  TORCH_CHECK(gate_up.device() == output.device() &&
                  gate_up.device() == scale.device(),
              "GateUp A4 ILP tensors must share one device");
  c10::cuda::CUDAGuard guard(gate_up.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  gate_up_quantize_interleaved_a4_ilp4_kernel<<<968, 512, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(
          gate_up.data_ptr<at::BFloat16>()),
      output.data_ptr<std::uint8_t>(), scale.data_ptr<float>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void gate_up_quantize_interleaved_a4_flow_ilp_out_cuda(
    torch::Tensor gate_up, torch::Tensor output, torch::Tensor scale,
    std::int64_t threads, std::int64_t unroll) {
  TORCH_CHECK(gate_up.is_cuda() && output.is_cuda() && scale.is_cuda(),
              "Flow GateUp A4 ILP tensors must be CUDA");
  TORCH_CHECK(gate_up.is_contiguous() && output.is_contiguous() &&
                  scale.is_contiguous(),
              "Flow GateUp A4 ILP tensors must be contiguous");
  TORCH_CHECK(gate_up.dim() == 2 && output.dim() == 2 && scale.dim() == 1 &&
                  gate_up.scalar_type() == torch::kBFloat16 &&
                  output.scalar_type() == torch::kUInt8 &&
                  scale.scalar_type() == torch::kFloat32 &&
                  gate_up.size(0) == 10 && gate_up.size(1) == 8192 &&
                  output.size(0) == 10 && output.size(1) == 2048 &&
                  scale.numel() == 10,
              "Flow GateUp A4 ILP supports only fixed M10/H4096");
  TORCH_CHECK(gate_up.device() == output.device() &&
                  gate_up.device() == scale.device(),
              "Flow GateUp A4 ILP tensors must share one device");
  TORCH_CHECK(threads == 256 || threads == 512 || threads == 1024,
              "Flow GateUp A4 ILP threads must be 256/512/1024");
  TORCH_CHECK(unroll == 2 || unroll == 4 || unroll == 8 || unroll == 16,
              "Flow GateUp A4 ILP unroll must be 2/4/8 or register mode 16");
  c10::cuda::CUDAGuard guard(gate_up.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
#define DYQ_LAUNCH_FLOW_GATE_UP_A4_ILP(Threads, Unroll)                    \
  gate_up_quantize_interleaved_a4_flow_ilp_kernel<Threads, Unroll><<<      \
      10, Threads, 0, stream>>>(                                           \
      reinterpret_cast<const __nv_bfloat16*>(                              \
          gate_up.data_ptr<at::BFloat16>()),                               \
      output.data_ptr<std::uint8_t>(), scale.data_ptr<float>())
#define DYQ_DISPATCH_FLOW_GATE_UP_A4_ILP(Threads)                          \
  if (unroll == 2) {                                                        \
    DYQ_LAUNCH_FLOW_GATE_UP_A4_ILP(Threads, 2);                             \
  } else if (unroll == 4) {                                                 \
    DYQ_LAUNCH_FLOW_GATE_UP_A4_ILP(Threads, 4);                             \
  } else {                                                                  \
    DYQ_LAUNCH_FLOW_GATE_UP_A4_ILP(Threads, 8);                             \
  }
  if (unroll == 16) {
    TORCH_CHECK(
        threads == 1024,
        "Flow GateUp A4 register mode requires exactly 1024 threads");
    gate_up_quantize_interleaved_a4_flow_register_kernel<false><<<
        10, 1024, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(
            gate_up.data_ptr<at::BFloat16>()),
        output.data_ptr<std::uint8_t>(), scale.data_ptr<float>(), nullptr, 0);
  } else if (threads == 256) {
    DYQ_DISPATCH_FLOW_GATE_UP_A4_ILP(256);
  } else if (threads == 512) {
    DYQ_DISPATCH_FLOW_GATE_UP_A4_ILP(512);
  } else {
    DYQ_DISPATCH_FLOW_GATE_UP_A4_ILP(1024);
  }
#undef DYQ_DISPATCH_FLOW_GATE_UP_A4_ILP
#undef DYQ_LAUNCH_FLOW_GATE_UP_A4_ILP
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void gate_up_quantize_interleaved_a4_flow_register_prefetch_out_cuda(
    torch::Tensor gate_up, torch::Tensor output, torch::Tensor scale,
    torch::Tensor down_weight) {
  TORCH_CHECK(
      gate_up.is_cuda() && output.is_cuda() && scale.is_cuda() &&
          down_weight.is_cuda(),
      "Flow GateUp register-prefetch tensors must be CUDA");
  TORCH_CHECK(
      gate_up.is_contiguous() && output.is_contiguous() &&
          scale.is_contiguous() && down_weight.is_contiguous(),
      "Flow GateUp register-prefetch tensors must be contiguous");
  TORCH_CHECK(
      gate_up.scalar_type() == torch::kBFloat16 &&
          output.scalar_type() == torch::kUInt8 &&
          scale.scalar_type() == torch::kFloat32 &&
          down_weight.scalar_type() == torch::kUInt8,
      "invalid Flow GateUp register-prefetch dtypes");
  TORCH_CHECK(
      gate_up.sizes() == torch::IntArrayRef({10, 8192}) &&
          output.sizes() == torch::IntArrayRef({10, 2048}) &&
          scale.numel() == 10 &&
          down_weight.sizes() == torch::IntArrayRef({1024, 2048}),
      "Flow GateUp register-prefetch supports only M10/H4096 and "
      "Down N1024/K4096");
  TORCH_CHECK(
      gate_up.device() == output.device() && gate_up.device() == scale.device() &&
          gate_up.device() == down_weight.device(),
      "Flow GateUp register-prefetch tensors must share one device");
  c10::cuda::CUDAGuard guard(gate_up.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  gate_up_quantize_interleaved_a4_flow_register_kernel<true><<<
      10, 1024, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(
          gate_up.data_ptr<at::BFloat16>()),
      output.data_ptr<std::uint8_t>(), scale.data_ptr<float>(),
      down_weight.data_ptr<std::uint8_t>(),
      static_cast<std::int64_t>(down_weight.numel()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
