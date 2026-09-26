 


#ifndef MARLIN_CUDA_KERNEL_CUH
#define MARLIN_CUDA_KERNEL_CUH


#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <iostream>

 
 

constexpr int ceildiv(int a, int b) {
  return (a + b - 1) / b;
}

 
 
 
template <typename T, int n>
struct Vec {
  T elems[n];
  __device__ T& operator[](int i) {
    return elems[i];
  }
};

using I4 = Vec<int, 4>;

 
 
using FragA = Vec<half2, 4>;
using FragB = Vec<half2, 2>;
using FragC = Vec<float, 4>;
using FragS = Vec<half2, 1>;  

 
 
__device__ inline void cp_async4_pred(void* smem_ptr, const void* glob_ptr, bool pred = true) {
  const int BYTES = 16;
  uint32_t smem = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
   
   
   
   
   
   
  const int source_bytes = pred ? BYTES : 0;
  asm volatile(
    "cp.async.cg.shared.global [%0], [%1], %2, %3;\n"
    :: "r"(smem), "l"(glob_ptr), "n"(BYTES), "r"(source_bytes)
  );
}

 
 
 
__device__ inline void cp_async4_stream(void* smem_ptr, const void* glob_ptr) {
  const int BYTES = 16;
  uint32_t smem = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile(
    "{\n"
    "   .reg .b64 p;\n"
    "   createpolicy.fractional.L2::evict_first.b64 p, 1.0;"
    "   cp.async.cg.shared.global.L2::cache_hint [%0], [%1], %2, p;\n"
    "}\n" :: "r"(smem), "l"(glob_ptr), "n"(BYTES)
  );
}

 
__device__ inline void cp_async_fence() {
  asm volatile("cp.async.commit_group;\n" ::);
}

 
template <int n>
__device__ inline void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(n));
}

 
__device__ inline void mma(const FragA& a_frag, const FragB& frag_b, FragC& frag_c) {
  const uint32_t* a = reinterpret_cast<const uint32_t*>(&a_frag);
  const uint32_t* b = reinterpret_cast<const uint32_t*>(&frag_b);
  float* c = reinterpret_cast<float*>(&frag_c);
  asm volatile(
    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
    : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3])
    :  "r"(a[0]),  "r"(a[1]),  "r"(a[2]),  "r"(a[3]),  "r"(b[0]),  "r"(b[1]),
       "f"(c[0]),  "f"(c[1]),  "f"(c[2]),  "f"(c[3])
  );
}

 
 
__device__ inline void mma_bf16(const FragA& a_frag, const FragB& frag_b, FragC& frag_c) {
  const uint32_t* a = reinterpret_cast<const uint32_t*>(&a_frag);
  const uint32_t* b = reinterpret_cast<const uint32_t*>(&frag_b);
  float* c = reinterpret_cast<float*>(&frag_c);
  asm volatile(
    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
    : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3])
    :  "r"(a[0]),  "r"(a[1]),  "r"(a[2]),  "r"(a[3]),  "r"(b[0]),  "r"(b[1]),
       "f"(c[0]),  "f"(c[1]),  "f"(c[2]),  "f"(c[3])
  );
}

 
__device__ inline void ldsm4(FragA& frag_a, const void* smem_ptr) {
  uint32_t* a = reinterpret_cast<uint32_t*>(&frag_a);
  uint32_t smem = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile(
    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
    : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(smem)
  );
}

 
 
template <int lut>
__device__ inline int lop3(int a, int b, int c) {
  int res;
  asm volatile(
    "lop3.b32 %0, %1, %2, %3, %4;\n"
    : "=r"(res) : "r"(a), "r"(b), "r"(c), "n"(lut)
  );
  return res;
}

 
 
 
__device__ inline FragB dequant(int q) {
  const int LO = 0x000f000f;
  const int HI = 0x00f000f0;
  const int EX = 0x64006400;
   
  int lo = lop3<(0xf0 & 0xcc) | 0xaa>(q, LO, EX);
  int hi = lop3<(0xf0 & 0xcc) | 0xaa>(q, HI, EX);
   
  const int SUB = 0x64086408;
  const int MUL = 0x2c002c00;
  const int ADD = 0xd480d480;
  FragB frag_b;
  frag_b[0] = __hsub2(
    *reinterpret_cast<half2*>(&lo),
    *reinterpret_cast<const half2*>(&SUB)
  );
  frag_b[1] = __hfma2(
    *reinterpret_cast<half2*>(&hi),
    *reinterpret_cast<const half2*>(&MUL), *reinterpret_cast<const half2*>(&ADD)
  );
  return frag_b;
}

 
 
 
__device__ inline FragB dequant_bf16(int q) {
  FragB fp16 = dequant(q);
  FragB bf16;
  #pragma unroll
  for (int i = 0; i < 2; i++) {
    const half2 value = fp16[i];
    const __nv_bfloat162 converted = __floats2bfloat162_rn(
        __half2float(__low2half(value)),
        __half2float(__high2half(value)));
    reinterpret_cast<uint32_t*>(&bf16)[i] =
        *reinterpret_cast<const uint32_t*>(&converted);
  }
  return bf16;
}

 
 
 
 
 
__device__ inline FragB dequant_bf16_direct(int q) {
  const int LO = 0x000f000f;
  const int EX = 0x43004300;
  const int SUB = 0x43084308;
  const int lo = lop3<(0xf0 & 0xcc) | 0xaa>(q, LO, EX);
  const int hi = lop3<(0xf0 & 0xcc) | 0xaa>(q >> 4, LO, EX);
  FragB bf16;
  const __nv_bfloat162 low_values = __hsub2(
      *reinterpret_cast<const __nv_bfloat162*>(&lo),
      *reinterpret_cast<const __nv_bfloat162*>(&SUB));
  const __nv_bfloat162 high_values = __hsub2(
      *reinterpret_cast<const __nv_bfloat162*>(&hi),
      *reinterpret_cast<const __nv_bfloat162*>(&SUB));
  reinterpret_cast<uint32_t*>(&bf16)[0] =
      *reinterpret_cast<const uint32_t*>(&low_values);
  reinterpret_cast<uint32_t*>(&bf16)[1] =
      *reinterpret_cast<const uint32_t*>(&high_values);
  return bf16;
}

 
 
 
 
 
__device__ inline int4 load_shared_canonical_as_marlin(
    const uint8_t* canonical_weight, int local_k_block,
    int local_n_chunk, int index, int weight_k_bytes,
    int tile_n_base, int tile_k_byte_base) {
  int4 result;
  int* words = reinterpret_cast<int*>(&result);

   
   
   
   
   
   
  const int r = index & 3;
  const int n_inner_low = index >> 2;
  const int k_word_global = tile_k_byte_base + local_k_block * 8;

   
   
  #pragma unroll
  for (int word = 0; word < 4; word++) {
    const int n_base = tile_n_base +
        (local_n_chunk * 4 + word) * 16 + n_inner_low;
    const uint2 first_row = *reinterpret_cast<const uint2*>(
        canonical_weight + static_cast<int64_t>(n_base) * weight_k_bytes +
        k_word_global);
    const uint2 second_row = *reinterpret_cast<const uint2*>(
        canonical_weight + static_cast<int64_t>(n_base + 8) * weight_k_bytes +
        k_word_global);
    const uint32_t pair_selector =
        static_cast<uint32_t>(r | ((r + 4) << 4));
    const uint32_t first_pair =
        __byte_perm(first_row.x, first_row.y, pair_selector);
    const uint32_t second_pair =
        __byte_perm(second_row.x, second_row.y, pair_selector);
    const uint32_t lane_bytes =
        __byte_perm(first_pair, second_pair, 0x5410);
    auto compact_low_nibbles = [](uint32_t value) {
      value &= 0x0f0f0f0fu;
      value = (value | (value >> 4)) & 0x00ff00ffu;
      return (value | (value >> 8)) & 0x0000ffffu;
    };
    const uint32_t packed = compact_low_nibbles(lane_bytes) |
        (compact_low_nibbles(lane_bytes >> 4) << 16);
    words[word] = static_cast<int>(packed ^ 0x88888888u);
  }
  return result;
}

 
__device__ inline void scale(FragB& frag_b, FragS& frag_s, int i) {
  half2 s = __half2half2(reinterpret_cast<__half*>(&frag_s)[i]);
  frag_b[0] = __hmul2(frag_b[0], s);
  frag_b[1] = __hmul2(frag_b[1], s);
}

 
 
 
 
__device__ inline void scale_qdq_bf16(
    FragB& frag_b, float scale_value) {
#pragma unroll
  for (int pair = 0; pair < 2; ++pair) {
    const auto values =
        *reinterpret_cast<const __nv_bfloat162*>(&frag_b[pair]);
    const __nv_bfloat162 scaled = __floats2bfloat162_rn(
        __bfloat162float(__low2bfloat16(values)) * scale_value,
        __bfloat162float(__high2bfloat16(values)) * scale_value);
    reinterpret_cast<std::uint32_t*>(&frag_b)[pair] =
        *reinterpret_cast<const std::uint32_t*>(&scaled);
  }
}

 
__device__ inline void barrier_acquire(int* lock, int count) {
  if (threadIdx.x == 0) {
    int state = -1;
    do
       
      asm volatile ("ld.global.acquire.gpu.b32 %0, [%1];\n" : "=r"(state) : "l"(lock));
    while (state != count);
  }
  __syncthreads();
}

 
__device__ inline void barrier_release(int* lock, bool reset = false) {
  __syncthreads();
  if (threadIdx.x == 0) {
    if (reset) {
       
       
       
       
      int zero = 0;
      asm volatile ("fence.acq_rel.gpu;\n");
      asm volatile ("st.global.release.gpu.b32 [%0], %1;\n"
                    : : "l"(lock), "r"(zero));
      return;
    }
    int val = 1;
     
    asm volatile ("fence.acq_rel.gpu;\n");
    asm volatile ("red.relaxed.gpu.global.add.s32 [%0], %1;\n" : : "l"(lock), "r"(val)); 
  }
}

__device__ __forceinline__ __nv_bfloat16 marlin_gelu_tanh_bf16(
    __nv_bfloat16 input) {
  const float x = __bfloat162float(input);
  const float inner =
      0.7978845608028654f * (x + 0.044715f * x * x * x);
  return __float2bfloat16_rn(0.5f * x * (1.0f + tanhf(inner)));
}


template <
  const int threads,  
  const int thread_m_blocks,  
  const int thread_n_blocks,  
  const int thread_k_blocks,  
  const int stages,  
  const int group_blocks = -1,  
  const bool bfloat16 = false,
  const bool canonical_weight = false,
  const bool fused_residual = false,
  const bool fused_gate_up = false,
  const bool independent_qdq = false
>
__global__ void Marlin(
  const int4* __restrict__ A,  
  const int4* __restrict__ B,  
        int4* __restrict__ C,  
  const int4* __restrict__ s,  
  int  prob_m,  
  int  prob_n,  
  int  prob_k,  
  int* locks,  
  const int4* __restrict__ residual,
  const int4* __restrict__ gate
) {
  static_assert(!bfloat16 || group_blocks == -1,
                "the BF16 production path currently supports per-channel scales only");
  static_assert(!canonical_weight || bfloat16,
                "canonical virtual Marlin loads are only implemented for BF16");
  static_assert(!fused_residual || (canonical_weight && bfloat16),
                "residual epilogue is only implemented for canonical BF16");
  static_assert(!fused_gate_up || (canonical_weight && bfloat16),
                "GateUp epilogue is only implemented for canonical BF16");
  static_assert(!(fused_residual && fused_gate_up),
                "residual and GateUp epilogues are mutually exclusive");
  static_assert(!independent_qdq || (canonical_weight && bfloat16 &&
                                    group_blocks == -1),
                "independent QDQ requires canonical per-channel BF16 W4");
   
   
   
   
   
   
   
   
  
   
  int parallel = 1;
  if (prob_m > 16 * thread_m_blocks) {
    parallel = prob_m / (16 * thread_m_blocks);
    prob_m = 16 * thread_m_blocks;
  }

  int k_tiles = prob_k / 16 / thread_k_blocks;
  int n_tiles = prob_n / 16 / thread_n_blocks;
  int iters = ceildiv(k_tiles * n_tiles * parallel, gridDim.x);
   
   
  if constexpr (group_blocks != -1)
    iters = (group_blocks / thread_k_blocks) * ceildiv(iters, (group_blocks / thread_k_blocks));

  int slice_row = (iters * blockIdx.x) % k_tiles;
  int slice_col_par = (iters * blockIdx.x) / k_tiles;
  int slice_col = slice_col_par;
  int slice_iters;  
  int slice_count = 0;  
  int slice_idx;  

   
  if (slice_col_par >= n_tiles) {
    A += (slice_col_par / n_tiles) * 16 * thread_m_blocks * prob_k / 8;
    C += (slice_col_par / n_tiles) * 16 * thread_m_blocks * prob_n / 8;
    if constexpr (fused_residual)
      residual += (slice_col_par / n_tiles) *
          16 * thread_m_blocks * prob_n / 8;
    else if constexpr (fused_gate_up)
      residual += (slice_col_par / n_tiles) *
          16 * thread_m_blocks * prob_n / 16;
    locks += (slice_col_par / n_tiles) * n_tiles;
    slice_col = slice_col_par % n_tiles;
  }

   
  auto init_slice = [&] () {
    slice_iters = iters * (blockIdx.x + 1) - (k_tiles * slice_col_par + slice_row);
    if (slice_iters < 0 || slice_col_par >= n_tiles * parallel)
      slice_iters = 0;
    if (slice_iters == 0)
      return;
    if (slice_row + slice_iters > k_tiles) 
      slice_iters = k_tiles - slice_row;
    slice_count = 1;
    slice_idx = 0;
    int col_first = iters * ceildiv(k_tiles * slice_col_par, iters);
    if (col_first <= k_tiles * (slice_col_par + 1)) {
      int col_off = col_first - k_tiles * slice_col_par;
      slice_count = ceildiv(k_tiles - col_off, iters);
      if (col_off > 0)
        slice_count++;
      int delta_first = iters * blockIdx.x - col_first;
      if (delta_first < 0 || (col_off == 0 && delta_first == 0))
        slice_idx = slice_count - 1;
      else {
        slice_idx = slice_count - 1 - delta_first / iters;
        if (col_off > 0)
          slice_idx--;
      }
    }
    if (slice_col == n_tiles) {
      A += 16 * thread_m_blocks * prob_k / 8;
      C += 16 * thread_m_blocks * prob_n / 8;
      if constexpr (fused_residual)
        residual += 16 * thread_m_blocks * prob_n / 8;
      else if constexpr (fused_gate_up)
        residual += 16 * thread_m_blocks * prob_n / 16;
      locks += n_tiles;
      slice_col = 0;
    }
  };
  init_slice();

  int a_gl_stride = prob_k / 8;  
   
  constexpr int a_sh_stride = 16 * thread_k_blocks / 8;  
  constexpr int a_gl_rd_delta_o = 16 * thread_k_blocks / 8;  
  int a_gl_rd_delta_i = a_gl_stride * (threads / a_gl_rd_delta_o);  
  constexpr int a_sh_wr_delta = a_sh_stride * (threads / a_gl_rd_delta_o);  
  constexpr int a_sh_rd_delta_o = 2 * ((threads / 32) / (thread_n_blocks / 4));  
  constexpr int a_sh_rd_delta_i = a_sh_stride * 16;  
  constexpr int a_sh_stage = a_sh_stride * (16 * thread_m_blocks);  
  constexpr int a_sh_wr_iters = ceildiv(a_sh_stage, a_sh_wr_delta);  

  int b_gl_stride = 16 * prob_n / 32;
  constexpr int b_sh_stride = 32 * thread_n_blocks / 4;
  int b_gl_rd_delta_o = b_gl_stride * thread_k_blocks;
  int b_gl_rd_delta_i = b_gl_stride * (threads / b_sh_stride);
  constexpr int b_sh_wr_delta = threads;
  constexpr int b_sh_rd_delta = threads;
  constexpr int b_sh_stage = b_sh_stride * thread_k_blocks;
  constexpr int b_sh_wr_iters = b_sh_stage / b_sh_wr_delta;

  int s_gl_stride = prob_n / 8;
  constexpr int s_sh_stride = 16 * thread_n_blocks / 8;
  constexpr int s_sh_stage = s_sh_stride;
  int s_gl_rd_delta = s_gl_stride;

   
  int a_gl_rd = a_gl_stride * (threadIdx.x / a_gl_rd_delta_o) + (threadIdx.x % a_gl_rd_delta_o);
  a_gl_rd += a_gl_rd_delta_o * slice_row;
   
  int a_sh_wr = a_sh_stride * (threadIdx.x / a_gl_rd_delta_o) + (threadIdx.x % a_gl_rd_delta_o);
   
  int a_sh_rd = a_sh_stride * ((threadIdx.x % 32) % 16) + (threadIdx.x % 32) / 16;
  a_sh_rd += 2 * ((threadIdx.x / 32) / (thread_n_blocks / 4));

  int b_gl_rd = b_gl_stride * (threadIdx.x / b_sh_stride) + (threadIdx.x % b_sh_stride);
  b_gl_rd += b_sh_stride * slice_col;
  b_gl_rd += b_gl_rd_delta_o * slice_row;
  int b_sh_wr = threadIdx.x;
  int b_sh_rd = threadIdx.x;

  int s_gl_rd = s_gl_stride * ((thread_k_blocks * slice_row) / group_blocks) + s_sh_stride * slice_col + threadIdx.x;
  int s_sh_wr = threadIdx.x;
  int s_sh_rd;
   
   
  if constexpr (group_blocks != -1)
    s_sh_rd = 8 * ((threadIdx.x / 32) % (thread_n_blocks / 4)) + (threadIdx.x % 32) / 4;
  else
    s_sh_rd = 8 * ((threadIdx.x / 32) % (thread_n_blocks / 4)) + (threadIdx.x % 32) % 4;
  
   
   
  bool a_sh_wr_pred[a_sh_wr_iters];
  #pragma unroll
  for (int i = 0; i < a_sh_wr_iters; i++)
    a_sh_wr_pred[i] = a_sh_wr_delta * i + a_sh_wr < a_sh_stride * prob_m;
  bool s_sh_wr_pred = threadIdx.x < s_sh_stride;

   
   
   
   
  auto transform_a = [&] (int i) {
    int row = i / a_gl_rd_delta_o;
    return a_gl_rd_delta_o * row + (i % a_gl_rd_delta_o) ^ row;
  };
   
   
  int a_sh_wr_trans[a_sh_wr_iters];
  #pragma unroll
  for (int i = 0; i < a_sh_wr_iters; i++)
    a_sh_wr_trans[i] = transform_a(a_sh_wr_delta * i + a_sh_wr);
  int a_sh_rd_trans[b_sh_wr_iters][thread_m_blocks];
  #pragma unroll
  for (int i = 0; i < b_sh_wr_iters; i++) {
    #pragma unroll
    for (int j = 0; j < thread_m_blocks; j++)
      a_sh_rd_trans[i][j] = transform_a(a_sh_rd_delta_o * i + a_sh_rd_delta_i * j + a_sh_rd); 
  }

   
   
  const int4* B_ptr[b_sh_wr_iters];
  #pragma unroll
  for (int i = 0; i < b_sh_wr_iters; i++)
    B_ptr[i] = B + b_gl_rd_delta_i * i + b_gl_rd;

  extern __shared__ int4 sh[];
   
  int4* sh_a = sh;
  int4* sh_b = sh_a + (stages * a_sh_stage);
  int4* sh_s = sh_b + (stages * b_sh_stage);
   
   
   
   
   
  uint8_t* sh_b_canonical = reinterpret_cast<uint8_t*>(sh_b);
   
  FragA frag_a[2][thread_m_blocks];
  I4 frag_b_quant[2];
  FragC frag_c[thread_m_blocks][4][2];
  FragS frag_s[2][4];
  float qdq_scales[8];
  int canonical_tile_row = slice_row;

   
   
   
  auto load_qdq_scales = [&] () {
    if constexpr (independent_qdq) {
       
       
       
      const int qdq_s_rd =
          8 * ((threadIdx.x / 32) % (thread_n_blocks / 4)) +
          (threadIdx.x % 32) / 4;
       
       
      const auto* qdq_scale_ptr = reinterpret_cast<const float4*>(s) +
          2 * (s_sh_stride * slice_col + qdq_s_rd);
      const float4 first = qdq_scale_ptr[0];
      const float4 second = qdq_scale_ptr[1];
      qdq_scales[0] = first.x;
      qdq_scales[1] = first.y;
      qdq_scales[2] = first.z;
      qdq_scales[3] = first.w;
      qdq_scales[4] = second.x;
      qdq_scales[5] = second.y;
      qdq_scales[6] = second.z;
      qdq_scales[7] = second.w;
    }
  };

   
  auto zero_accums = [&] () {
    #pragma unroll
    for (int i = 0; i < thread_m_blocks * 4 * 2 * 4; i++)
      reinterpret_cast<float*>(frag_c)[i] = 0;
  };

   
  auto fetch_to_shared = [&] (int pipe, int a_off, bool pred = true) {
    if (pred) {
      int4* sh_a_stage = sh_a + a_sh_stage * pipe;
      #pragma unroll
      for (int i = 0; i < a_sh_wr_iters; i++) {
        cp_async4_pred(
          &sh_a_stage[a_sh_wr_trans[i]],
          &A[a_gl_rd_delta_i * i + a_gl_rd + a_gl_rd_delta_o * a_off],
          a_sh_wr_pred[i]
        );
      }
      int4* sh_b_stage = sh_b + b_sh_stage * pipe;
      if constexpr (canonical_weight) {
        constexpr int tile_k = 16 * thread_k_blocks;
        constexpr int tile_n = 16 * thread_n_blocks;
        constexpr int tile_k_bytes = tile_k / 2;
        constexpr int canonical_row_bytes = tile_k_bytes + 16;
        constexpr int canonical_stage_bytes =
            tile_n * canonical_row_bytes;
        constexpr int vectors_per_row = tile_k_bytes / 16;
        constexpr int raw_vectors = tile_n * vectors_per_row;
        static_assert(
            stages * a_sh_stage * sizeof(int4) +
                    stages * canonical_stage_bytes <=
                96 * 1024,
            "padded canonical W4 pipeline exceeds SM80 shared memory");
        uint8_t* raw_stage =
            sh_b_canonical + pipe * canonical_stage_bytes;
        const int tile_n_base = slice_col * tile_n;
        const int tile_k_byte_base = canonical_tile_row * tile_k_bytes;
        for (int vector = threadIdx.x; vector < raw_vectors;
             vector += threads) {
          const int local_n = vector / vectors_per_row;
          const int local_k_byte =
              (vector % vectors_per_row) * 16;
          cp_async4_stream(
              reinterpret_cast<int4*>(
                  raw_stage + local_n * canonical_row_bytes +
                  local_k_byte),
              reinterpret_cast<const int4*>(
                  reinterpret_cast<const uint8_t*>(B) +
                  static_cast<int64_t>(tile_n_base + local_n) *
                      (prob_k / 2) +
                  tile_k_byte_base + local_k_byte));
        }
      }
      #pragma unroll
      for (int i = 0; i < b_sh_wr_iters; i++) {
        if constexpr (!canonical_weight) {
          cp_async4_stream(&sh_b_stage[b_sh_wr_delta * i + b_sh_wr], B_ptr[i]);
        }
        B_ptr[i] += b_gl_rd_delta_o;
      }
      if constexpr (canonical_weight)
        canonical_tile_row++;
       
      if constexpr (group_blocks != -1) {
        if (pipe % (group_blocks / thread_k_blocks) == 0) {
        int4* sh_s_stage = sh_s + s_sh_stage * pipe;
        if (s_sh_wr_pred)
          cp_async4_stream(&sh_s_stage[s_sh_wr], &s[s_gl_rd]);
        s_gl_rd += s_gl_rd_delta;
        }
      }
    }
     
    cp_async_fence();
  };

   
  auto wait_for_stage = [&] (int pipe) {
     
     
    if constexpr (canonical_weight) {
      cp_async_wait<1>();
    } else {
      cp_async_wait<stages - 2>();
    }
    __syncthreads();
  };

   
  auto fetch_to_registers = [&] (int k, int pipe) {
     
     
     
    if constexpr (group_blocks != -1) {
      int4* sh_s_stage = sh_s + s_sh_stage * ((group_blocks / thread_k_blocks) * (pipe / (group_blocks / thread_k_blocks)));
      reinterpret_cast<int4*>(&frag_s[k % 2])[0] = sh_s_stage[s_sh_rd];
    }
    int4* sh_a_stage = sh_a + a_sh_stage * pipe;
    #pragma unroll
    for (int i = 0; i < thread_m_blocks; i++)
      ldsm4(frag_a[k % 2][i], &sh_a_stage[a_sh_rd_trans[k % b_sh_wr_iters][i]]);
    if constexpr (canonical_weight) {
       
       
       
       
       
       
      constexpr int tile_k = 16 * thread_k_blocks;
      constexpr int tile_n = 16 * thread_n_blocks;
      constexpr int tile_k_bytes = tile_k / 2;
      constexpr int canonical_row_bytes = tile_k_bytes + 16;
      constexpr int canonical_stage_bytes =
          tile_n * canonical_row_bytes;
      const uint8_t* raw_stage =
          sh_b_canonical + pipe * canonical_stage_bytes;
      const int local_k_block =
          threadIdx.x / b_sh_stride +
          (threads / b_sh_stride) * (k % b_sh_wr_iters);
      const int local_n_int4 = threadIdx.x % b_sh_stride;
      reinterpret_cast<int4*>(&frag_b_quant[k % 2])[0] =
          load_shared_canonical_as_marlin(
              raw_stage, local_k_block, local_n_int4 >> 5,
              local_n_int4 & 31, canonical_row_bytes, 0, 0);
    } else {
      int4* sh_b_stage = sh_b + b_sh_stage * pipe;
      frag_b_quant[k % 2] = *reinterpret_cast<I4*>(
          &sh_b_stage[b_sh_rd_delta * (k % b_sh_wr_iters) + b_sh_rd]);
    }
  };

   
  auto matmul = [&] (int k) {
     
    #pragma unroll
    for (int j = 0; j < 4; j++) {
      int b_quant = frag_b_quant[k % 2][j];
      int b_quant_shift = b_quant >> 8;
      FragB frag_b0;
      if constexpr (bfloat16) {
        frag_b0 = dequant_bf16(b_quant);
      } else {
        frag_b0 = dequant(b_quant);
      }
       
      if constexpr (group_blocks != -1)
        scale(frag_b0, frag_s[k % 2][j], 0);
      else if constexpr (independent_qdq)
        scale_qdq_bf16(frag_b0, qdq_scales[2 * j + 0]);
      FragB frag_b1;
      if constexpr (bfloat16) {
        frag_b1 = dequant_bf16(b_quant_shift);
      } else {
        frag_b1 = dequant(b_quant_shift);
      }
      if constexpr (group_blocks != -1)
        scale(frag_b1, frag_s[k % 2][j], 1);
      else if constexpr (independent_qdq)
        scale_qdq_bf16(frag_b1, qdq_scales[2 * j + 1]);
      #pragma unroll
      for (int i = 0; i < thread_m_blocks; i++) {
        if constexpr (bfloat16) {
          mma_bf16(frag_a[k % 2][i], frag_b0, frag_c[i][j][0]);
          mma_bf16(frag_a[k % 2][i], frag_b1, frag_c[i][j][1]);
        } else {
          mma(frag_a[k % 2][i], frag_b0, frag_c[i][j][0]);
          mma(frag_a[k % 2][i], frag_b1, frag_c[i][j][1]);
        }
      }
    }
  };

   
   
   
  auto thread_block_reduce = [&] () {
    constexpr int red_off = threads / b_sh_stride / 2;
    if (red_off >= 1) {
      int red_idx = threadIdx.x / b_sh_stride;
      constexpr int red_sh_stride = b_sh_stride * 4 * 2;
      constexpr int red_sh_delta = b_sh_stride; 
      int red_sh_rd = red_sh_stride * (threadIdx.x / b_sh_stride) + (threadIdx.x % b_sh_stride);

       
       

      #pragma unroll
      for (int m_block = 0; m_block < thread_m_blocks; m_block++) {
        #pragma unroll
        for (int i = red_off; i > 0; i /= 2) {
          if (i <= red_idx && red_idx < 2 * i) {
            #pragma unroll
            for (int j = 0; j < 4 * 2; j++) {
              int red_sh_wr = red_sh_delta * j + (red_sh_rd - red_sh_stride * i);
              if (i < red_off) {
                float* c_rd = reinterpret_cast<float*>(&sh[red_sh_delta * j + red_sh_rd]);
                float* c_wr = reinterpret_cast<float*>(&sh[red_sh_wr]);
                #pragma unroll
                for (int k = 0; k < 4; k++)
                  reinterpret_cast<FragC*>(frag_c)[4 * 2 * m_block + j][k] += c_rd[k] + c_wr[k];
              }
              sh[red_sh_wr] = reinterpret_cast<int4*>(&frag_c)[4 * 2 * m_block + j];
            }
          }
          __syncthreads();
        }
        if (red_idx == 0) {
          #pragma unroll
          for (int i = 0; i < 4 * 2; i++) {
            float* c_rd = reinterpret_cast<float*>(&sh[red_sh_delta * i + red_sh_rd]);
            #pragma unroll
            for (int j = 0; j < 4; j++)
              reinterpret_cast<FragC*>(frag_c)[4 * 2 * m_block + i][j] += c_rd[j];
          }
        }
        __syncthreads();
      }
    }
  };

   
   
   
  auto global_reduce = [&] (bool first = false, bool last = false) {
     
     
    constexpr int active_threads = 32 * thread_n_blocks / 4;
    if (threadIdx.x < active_threads) {
      int c_gl_stride = prob_n / 8;
      int c_gl_wr_delta_o = 8 * c_gl_stride;
      int c_gl_wr_delta_i = 4 * (active_threads / 32);
      int c_gl_wr = c_gl_stride * ((threadIdx.x % 32) / 4) + 4 * (threadIdx.x / 32) + threadIdx.x % 4;
      c_gl_wr += (2 * thread_n_blocks) * slice_col;
      constexpr int c_sh_wr_delta = active_threads;
      int c_sh_wr = threadIdx.x;

      int row = (threadIdx.x % 32) / 4;

      if (!first) {
         
         
        #pragma unroll
        for (int i = 0; i < thread_m_blocks * 4; i++) {
          cp_async4_pred(
            &sh[c_sh_wr + c_sh_wr_delta * i],
            &C[c_gl_wr + c_gl_wr_delta_o * (i / 2) + c_gl_wr_delta_i * (i % 2)],
            i < (thread_m_blocks - 1) * 4 || 8 * (i / 2) + row < prob_m
          );
        }
        cp_async_fence();
        cp_async_wait<0>();
      }

      #pragma unroll
      for (int i = 0; i < thread_m_blocks * 4; i++) {
        if (i < (thread_m_blocks - 1) * 4 || 8 * (i / 2) + row < prob_m) {
          if (!first) {
            int4 c_red = sh[c_sh_wr + i * c_sh_wr_delta];
            #pragma unroll
            for (int j = 0; j < 2 * 4; j++) {
              if constexpr (bfloat16) {
                reinterpret_cast<float*>(&frag_c)[4 * 2 * 4 * (i / 4) + 4 * j + (i % 4)] +=
                    __bfloat162float(reinterpret_cast<__nv_bfloat16*>(&c_red)[j]);
              } else {
                reinterpret_cast<float*>(&frag_c)[4 * 2 * 4 * (i / 4) + 4 * j + (i % 4)] +=
                    __half2float(reinterpret_cast<__half*>(&c_red)[j]);
              }
            }
          }
          if (!last) {
            int4 c;
            #pragma unroll
            for (int j = 0; j < 2 * 4; j++) {
              if constexpr (bfloat16) {
                reinterpret_cast<__nv_bfloat16*>(&c)[j] = __float2bfloat16_rn(
                    reinterpret_cast<float*>(&frag_c)[4 * 2 * 4 * (i / 4) + 4 * j + (i % 4)]);
              } else {
                reinterpret_cast<__half*>(&c)[j] = __float2half(
                    reinterpret_cast<float*>(&frag_c)[4 * 2 * 4 * (i / 4) + 4 * j + (i % 4)]);
              }
            }
            C[c_gl_wr + c_gl_wr_delta_o * (i / 2) + c_gl_wr_delta_i * (i % 2)] = c;
          }
        }
      }
    }
  };

   
   
  auto write_result = [&] () {
    int c_gl_stride = prob_n / 8;
    constexpr int c_sh_stride = 2 * thread_n_blocks + 1;
    int c_gl_wr_delta = c_gl_stride * (threads / (2 * thread_n_blocks));
    constexpr int c_sh_rd_delta = c_sh_stride * (threads / (2 * thread_n_blocks));

    int c_gl_wr = c_gl_stride * (threadIdx.x / (2 * thread_n_blocks)) + (threadIdx.x % (2 * thread_n_blocks));
    c_gl_wr += (2 * thread_n_blocks) * slice_col;
    int c_sh_wr = (4 * c_sh_stride) * ((threadIdx.x % 32) / 4) + (threadIdx.x % 32) % 4;
    c_sh_wr += 32 * (threadIdx.x / 32);
    int c_sh_rd = c_sh_stride * (threadIdx.x / (2 * thread_n_blocks)) + (threadIdx.x % (2 * thread_n_blocks));

    int c_gl_wr_end = c_gl_stride * prob_m;

     
    auto write = [&] (int idx, float c0, float c1, FragS& s) {
      if constexpr (bfloat16) {
        const half2 scales = s[0];
        if (group_blocks == -1 && !independent_qdq) {
          c0 *= __half2float(__low2half(scales));
          c1 *= __half2float(__high2half(scales));
        }
        ((__nv_bfloat162*) sh)[idx] = __floats2bfloat162_rn(c0, c1);
      } else {
        half2 res = __halves2half2(__float2half(c0), __float2half(c1));
        if (group_blocks == -1)  
          res = __hmul2(res, s[0]);
        ((half2*) sh)[idx] = res;
      }
    };
    if (threadIdx.x / 32 < thread_n_blocks / 4) {
      #pragma unroll
      for (int i = 0; i < thread_m_blocks; i++) {
        #pragma unroll
        for (int j = 0; j < 4; j++) {
          int wr = c_sh_wr + 8 * j;
          write(wr + (4 * c_sh_stride) * 0 + 0, frag_c[i][j][0][0], frag_c[i][j][0][1], frag_s[j / 2][2 * (j % 2) + 0]);
          write(wr + (4 * c_sh_stride) * 8 + 0, frag_c[i][j][0][2], frag_c[i][j][0][3], frag_s[j / 2][2 * (j % 2) + 0]);
          write(wr + (4 * c_sh_stride) * 0 + 4, frag_c[i][j][1][0], frag_c[i][j][1][1], frag_s[j / 2][2 * (j % 2) + 1]);
          write(wr + (4 * c_sh_stride) * 8 + 4, frag_c[i][j][1][2], frag_c[i][j][1][3], frag_s[j / 2][2 * (j % 2) + 1]);
        }
        c_sh_wr += 16 * (4 * c_sh_stride);
      }
    }
    __syncthreads();

    #pragma unroll
    for (int i = 0; i < ceildiv(16 * thread_m_blocks, threads / (2 * thread_n_blocks)); i++) {
      if (c_gl_wr < c_gl_wr_end) {
        if constexpr (fused_gate_up) {
           
           
           
           
          const int source_column = c_gl_wr % c_gl_stride;
          if ((source_column & 1) == 0) {
            const int4 first = sh[c_sh_rd];
            const int4 second = sh[c_sh_rd + 1];
            int4 result;
            #pragma unroll
            for (int source = 0; source < 2; source++) {
              const int4 values = source == 0 ? first : second;
              #pragma unroll
              for (int pair = 0; pair < 4; pair++) {
                const __nv_bfloat16 gate_value =
                    reinterpret_cast<const __nv_bfloat16*>(&values)[2 * pair];
                const __nv_bfloat16 up_value =
                    reinterpret_cast<const __nv_bfloat16*>(&values)[2 * pair + 1];
                const __nv_bfloat16 activated =
                    marlin_gelu_tanh_bf16(gate_value);
                reinterpret_cast<__nv_bfloat16*>(&result)[4 * source + pair] =
                    __float2bfloat16_rn(
                        __bfloat162float(activated) *
                        __bfloat162float(up_value));
              }
            }
            const int destination_stride = c_gl_stride / 2;
            const int destination =
                (c_gl_wr / c_gl_stride) * destination_stride +
                source_column / 2;
            const_cast<int4*>(residual)[destination] = result;
          }
        } else if constexpr (fused_residual) {
          int4 projected = sh[c_sh_rd];
          const int4 residual_value = residual[c_gl_wr];
          int4 result;
          const int4 gate_value = gate == nullptr
              ? int4{0, 0, 0, 0}
              : gate[c_gl_wr % c_gl_stride];
          #pragma unroll
          for (int element = 0; element < 8; element++) {
            __nv_bfloat16 projected_element =
                reinterpret_cast<__nv_bfloat16*>(&projected)[element];
            if (gate != nullptr) {
              projected_element = __float2bfloat16_rn(
                  __bfloat162float(projected_element) *
                  __bfloat162float(
                      reinterpret_cast<const __nv_bfloat16*>(&gate_value)[element]));
            }
            reinterpret_cast<__nv_bfloat16*>(&result)[element] =
                __float2bfloat16_rn(
                    __bfloat162float(
                        reinterpret_cast<const __nv_bfloat16*>(&residual_value)[element]) +
                    __bfloat162float(projected_element));
          }
          C[c_gl_wr] = result;
        } else {
          C[c_gl_wr] = sh[c_sh_rd];
        }
        c_gl_wr += c_gl_wr_delta;
        c_sh_rd += c_sh_rd_delta;
      }
    }
  };

   
  auto start_pipes = [&] () {
    #pragma unroll
    for (int i = 0; i < stages - 1; i++)
      fetch_to_shared(i, i, i < slice_iters);
    zero_accums();
    wait_for_stage(0);
    fetch_to_registers(0, 0);
    a_gl_rd += a_gl_rd_delta_o * (stages - 1);
  };
  load_qdq_scales();
  start_pipes();

   
  while (slice_iters) {
     
     
    #pragma unroll
    for (int pipe = 0; pipe < stages;) {
      #pragma unroll
      for (int k = 0; k < b_sh_wr_iters; k++) {
        fetch_to_registers(k + 1, pipe % stages);
        if (k == b_sh_wr_iters - 2) {
          fetch_to_shared((pipe + stages - 1) % stages, pipe, slice_iters >= stages);
          pipe++;
          wait_for_stage(pipe % stages);
        }
        matmul(k);
      }
      slice_iters--;
      if (slice_iters == 0)
        break;
    }
    a_gl_rd += a_gl_rd_delta_o * stages;

     
     
    if (slice_iters == 0) {
      cp_async_wait<0>();
      bool last = slice_idx == slice_count - 1;
       
      if (group_blocks == -1 && last && !independent_qdq) {
        if (s_sh_wr_pred)
          cp_async4_stream(&sh_s[s_sh_wr], &s[s_gl_rd]);
        cp_async_fence();
      }
      thread_block_reduce();
      if (group_blocks == -1 && last && !independent_qdq) {
        cp_async_wait<0>();
        __syncthreads();
        if (threadIdx.x / 32 < thread_n_blocks / 4) {
          reinterpret_cast<int4*>(&frag_s)[0] = sh_s[s_sh_rd + 0];
          reinterpret_cast<int4*>(&frag_s)[1] = sh_s[s_sh_rd + 4];
        }
      }
      if (slice_count > 1) {  
        barrier_acquire(&locks[slice_col], slice_idx);
        global_reduce(slice_idx == 0, last);
        barrier_release(&locks[slice_col], last);
      }
      if (last)  
        write_result();
      slice_row = 0;
      slice_col_par++;
      slice_col++;
      init_slice();
      if (slice_iters) {
        if constexpr (canonical_weight)
          canonical_tile_row = slice_row;
        a_gl_rd = a_gl_stride * (threadIdx.x / a_gl_rd_delta_o) + (threadIdx.x % a_gl_rd_delta_o);
        #pragma unroll
        for (int i = 0; i < b_sh_wr_iters; i++)
          B_ptr[i] += b_sh_stride - b_gl_rd_delta_o * k_tiles;
        if (slice_col == 0) {
          #pragma unroll
          for (int i = 0; i < b_sh_wr_iters; i++)
            B_ptr[i] -= b_gl_stride;
        }
        s_gl_rd = s_sh_stride * slice_col + threadIdx.x;
        load_qdq_scales();
        start_pipes();
      }
    }
  }
}


 
 
const int THREADS = 256;
const int STAGES = 4;  
const int SHARED_MEM = 96 * 1024;  

#define CALL_IF(THREAD_M_BLOCKS, THREAD_N_BLOCKS, THREAD_K_BLOCKS, GROUP_BLOCKS) \
  else if ( \
    thread_m_blocks == THREAD_M_BLOCKS && thread_n_blocks == THREAD_N_BLOCKS && thread_k_blocks == THREAD_K_BLOCKS && \
    group_blocks == GROUP_BLOCKS \
  ) { \
    cudaFuncSetAttribute( \
      Marlin<THREADS, THREAD_M_BLOCKS, THREAD_N_BLOCKS, THREAD_K_BLOCKS, STAGES, GROUP_BLOCKS, bfloat16, canonical_weight, fused_residual, fused_gate_up, independent_qdq>, \
      cudaFuncAttributeMaxDynamicSharedMemorySize, \
      SHARED_MEM \
    ); \
    Marlin< \
      THREADS, THREAD_M_BLOCKS, THREAD_N_BLOCKS, THREAD_K_BLOCKS, STAGES, GROUP_BLOCKS, bfloat16, canonical_weight, fused_residual, fused_gate_up, independent_qdq \
    ><<<blocks, THREADS, SHARED_MEM, stream>>>( \
      A_ptr, B_ptr, C_ptr, s_ptr, \
      prob_m, prob_n, prob_k, \
      locks, residual_ptr, gate_ptr \
    ); \
  }

const int ERR_PROB_SHAPE = 1;
const int ERR_KERN_SHAPE = 2;

template <bool bfloat16 = false, bool canonical_weight = false,
          bool fused_residual = false, bool fused_gate_up = false,
          bool independent_qdq = false>
int marlin_cuda_impl(
  const void* A,
  const void* B,
        void* C,
        void* s,
  int prob_m,
  int prob_n,
  int prob_k,
  void* workspace,
  int groupsize = -1,
  int dev = 0,
  cudaStream_t stream = 0,
  int thread_k = -1,
  int thread_n = -1,
  int sms = -1,
  int max_par = 16,
  const void* residual = nullptr,
  const void* gate = nullptr
) {
  int tot_m = prob_m;
  int tot_m_blocks = ceildiv(tot_m, 16);
  int pad = 16 * tot_m_blocks - tot_m;

  if (sms == -1)
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  if (thread_k == -1 || thread_n == -1) {
    if (prob_m <= 16) {
       
      thread_k = 128;
      thread_n = 128;
    } else {
      thread_k = 64;
      thread_n = 256;
    }
  }

  int thread_k_blocks = thread_k / 16;
  int thread_n_blocks = thread_n / 16;
  int group_blocks = (groupsize == -1) ? -1 : groupsize / 16;
  int blocks = sms;

  if (prob_n % thread_n != 0 || prob_k % thread_k != 0 || (group_blocks != -1 && prob_k % group_blocks != 0))
    return ERR_PROB_SHAPE;
  if (prob_m == 0 || prob_n == 0 || prob_k == 0)
    return 0;

  const int4* A_ptr = (const int4*) A;
  const int4* B_ptr = (const int4*) B;
  int4* C_ptr = (int4*) C;
  const int4* residual_ptr = (const int4*) residual;
  const int4* gate_ptr = (const int4*) gate;
  const int4* s_ptr = (const int4*) s;

  int* locks = (int*) workspace;

  int ret = 0;
  for (int i = 0; i < tot_m_blocks; i += 4) {
    int thread_m_blocks = tot_m_blocks - i;
    prob_m = tot_m - 16 * i;
    int par = 1;
    if (thread_m_blocks > 4) {
       
      par = (16 * thread_m_blocks - pad) / 64;
      if (par > max_par)
        par = max_par;
      prob_m = 64 * par;
      i += 4 * (par - 1);
      thread_m_blocks = 4;
    }

     
     
     
     
     
     
    cudaMemsetAsync(
        locks, 0,
        static_cast<size_t>(prob_n / 128) * max_par * sizeof(int),
        stream);
    
     
     
    if constexpr (bfloat16) {
      if (false) {}
      CALL_IF(1,  8,  8, -1)
      CALL_IF(1, 16,  4, -1)
      CALL_IF(2, 16,  4, -1)
      CALL_IF(3, 16,  4, -1)
      CALL_IF(4, 16,  4, -1)
      else
        ret = ERR_KERN_SHAPE;
    } else {
      if (false) {}
      CALL_IF(1,  8,  8, -1)
      CALL_IF(1,  8,  8,  8)
      CALL_IF(1, 16,  4, -1)
      CALL_IF(1, 16,  4,  8)
      CALL_IF(2, 16,  4, -1)
      CALL_IF(2, 16,  4,  8)
      CALL_IF(3, 16,  4, -1)
      CALL_IF(3, 16,  4,  8)
      CALL_IF(4, 16,  4, -1)
      CALL_IF(4, 16,  4,  8)
      else
        ret = ERR_KERN_SHAPE;
    }

    A_ptr += 16 * thread_m_blocks * (prob_k / 8) * par;
    C_ptr += 16 * thread_m_blocks * (prob_n / 8) * par;
    if constexpr (fused_residual)
      residual_ptr += 16 * thread_m_blocks * (prob_n / 8) * par;
    else if constexpr (fused_gate_up)
      residual_ptr += 16 * thread_m_blocks * (prob_n / 16) * par;
  }

  return ret;
}

int marlin_cuda(
  const void* A, const void* B, void* C, void* s,
  int prob_m, int prob_n, int prob_k, void* workspace,
  int groupsize = -1, int dev = 0, cudaStream_t stream = 0,
  int thread_k = -1, int thread_n = -1, int sms = -1,
  int max_par = 16
) {
  return marlin_cuda_impl<false, false>(
      A, B, C, s, prob_m, prob_n, prob_k, workspace, groupsize, dev,
      stream, thread_k, thread_n, sms, max_par);
}

int marlin_bf16_cuda(
  const void* A, const void* B, void* C, void* s,
  int prob_m, int prob_n, int prob_k, void* workspace,
  int dev = 0, cudaStream_t stream = 0,
  int thread_k = -1, int thread_n = -1, int sms = -1,
  int max_par = 16
) {
  return marlin_cuda_impl<true, false>(
      A, B, C, s, prob_m, prob_n, prob_k, workspace, -1, dev,
      stream, thread_k, thread_n, sms, max_par);
}

int marlin_canonical_bf16_cuda(
  const void* A, const void* B, void* C, void* s,
  int prob_m, int prob_n, int prob_k, void* workspace,
  int dev = 0, cudaStream_t stream = 0,
  int thread_k = -1, int thread_n = -1, int sms = -1,
  int max_par = 16
) {
  return marlin_cuda_impl<true, true>(
      A, B, C, s, prob_m, prob_n, prob_k, workspace, -1, dev,
      stream, thread_k, thread_n, sms, max_par);
}

int marlin_canonical_bf16_qdq_cuda(
  const void* A, const void* B, void* C, void* s,
  int prob_m, int prob_n, int prob_k, void* workspace,
  int dev = 0, cudaStream_t stream = 0,
  int thread_k = -1, int thread_n = -1, int sms = -1,
  int max_par = 16
) {
  return marlin_cuda_impl<true, true, false, false, true>(
      A, B, C, s, prob_m, prob_n, prob_k, workspace, -1, dev,
      stream, thread_k, thread_n, sms, max_par);
}

int marlin_canonical_bf16_residual_cuda(
  const void* A, const void* B, void* C, void* s,
  int prob_m, int prob_n, int prob_k, void* workspace,
  const void* residual, const void* gate,
  int dev = 0, cudaStream_t stream = 0,
  int thread_k = -1, int thread_n = -1, int sms = -1,
  int max_par = 16
) {
  return marlin_cuda_impl<true, true, true>(
      A, B, C, s, prob_m, prob_n, prob_k, workspace, -1, dev,
      stream, thread_k, thread_n, sms, max_par, residual, gate);
}

int marlin_canonical_bf16_gate_up_cuda(
  const void* A, const void* B, void* output, void* s,
  int prob_m, int prob_n, int prob_k, void* workspace, void* scratch,
  int dev = 0, cudaStream_t stream = 0,
  int thread_k = -1, int thread_n = -1, int sms = -1,
  int max_par = 16
) {
  return marlin_cuda_impl<true, true, false, true>(
      A, B, scratch, s, prob_m, prob_n, prob_k, workspace, -1, dev,
      stream, thread_k, thread_n, sms, max_par, output, nullptr);
}

#endif
