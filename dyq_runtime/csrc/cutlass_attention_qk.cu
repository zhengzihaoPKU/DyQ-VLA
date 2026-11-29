#include "cutlass/cutlass.h"
#include "cutlass/epilogue/thread/linear_combination.h"
#include "cutlass/gemm/device/gemm.h"
#include "cutlass/gemm/device/gemm_batched.h"
#include "cutlass/gemm/device/gemm_splitk_parallel.h"

// CUTLASS's SM80 templates must be visible before PyTorch headers.
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
namespace at::cuda {
int warp_size();
}
#include <ATen/native/cuda/PersistentSoftmax.cuh>
#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <mma.h>
#include <torch/extension.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace {

using Element = cutlass::bfloat16_t;
using Accumulator = float;
using Instruction = cutlass::gemm::GemmShape<16, 8, 16>;
using Epilogue = cutlass::epilogue::thread::LinearCombination<
    Element, 2, Accumulator, Accumulator>;

template <typename Threadblock, typename Warp, int Stages>
using FlowQK = cutlass::gemm::device::GemmBatched<
    Element, cutlass::layout::RowMajor,
    Element, cutlass::layout::ColumnMajor,
    Element, cutlass::layout::RowMajor,
    Accumulator, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
    Threadblock, Warp, Instruction, Epilogue,
    cutlass::gemm::threadblock::GemmBatchedIdentityThreadblockSwizzle,
    Stages, 8, 8>;

using V0 = FlowQK<
    cutlass::gemm::GemmShape<16, 64, 32>,
    cutlass::gemm::GemmShape<16, 32, 32>, 3>;
using V1 = FlowQK<
    cutlass::gemm::GemmShape<16, 128, 32>,
    cutlass::gemm::GemmShape<16, 64, 32>, 3>;
using V2 = FlowQK<
    cutlass::gemm::GemmShape<32, 32, 32>,
    cutlass::gemm::GemmShape<16, 32, 32>, 3>;
using V5 = FlowQK<
    cutlass::gemm::GemmShape<32, 128, 32>,
    cutlass::gemm::GemmShape<16, 64, 32>, 3>;

// pi0.5 uses one KV head broadcast over eight query heads.  Flattening the
// contiguous [8,10,256] queries to [80,256] turns eight under-filled M=10
// batched GEMMs into one substantially better occupied Tensor Core GEMM while
// preserving the contiguous [8,10,978] score layout exactly.
template <typename Threadblock, typename Warp, int Stages>
using FlowFlatGqaQK = cutlass::gemm::device::Gemm<
    Element, cutlass::layout::RowMajor,
    Element, cutlass::layout::ColumnMajor,
    Element, cutlass::layout::RowMajor,
    Accumulator, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
    Threadblock, Warp, Instruction, Epilogue,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
    Stages, 8, 8>;

using V8 = FlowFlatGqaQK<
    cutlass::gemm::GemmShape<64, 64, 32>,
    cutlass::gemm::GemmShape<32, 32, 32>, 3>;
using V9 = FlowFlatGqaQK<
    cutlass::gemm::GemmShape<128, 64, 32>,
    cutlass::gemm::GemmShape<64, 32, 32>, 3>;
using V10 = FlowFlatGqaQK<
    cutlass::gemm::GemmShape<64, 128, 32>,
    cutlass::gemm::GemmShape<32, 64, 32>, 3>;

// Fixed action-expert O projection: [10,2048] x [2048,1024].  The original
// contiguous BF16 Linear weight is interpreted as ColumnMajor, so this path
// needs neither a repack nor a second weight representation.
template <typename Threadblock, typename Warp, int Stages>
using FlowO = cutlass::gemm::device::Gemm<
    Element, cutlass::layout::RowMajor,
    Element, cutlass::layout::ColumnMajor,
    Element, cutlass::layout::RowMajor,
    Accumulator, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
    Threadblock, Warp, Instruction, Epilogue,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
    Stages, 8, 8>;

using FlowO0 = FlowO<
    cutlass::gemm::GemmShape<16, 64, 32>,
    cutlass::gemm::GemmShape<16, 32, 32>, 3>;
using FlowO1 = FlowO<
    cutlass::gemm::GemmShape<16, 128, 32>,
    cutlass::gemm::GemmShape<16, 64, 32>, 3>;
using FlowO2 = FlowO<
    cutlass::gemm::GemmShape<32, 64, 32>,
    cutlass::gemm::GemmShape<16, 32, 32>, 3>;
using FlowO3 = FlowO<
    cutlass::gemm::GemmShape<32, 128, 32>,
    cutlass::gemm::GemmShape<16, 64, 32>, 3>;
using FlowO4 = FlowO<
    cutlass::gemm::GemmShape<16, 32, 32>,
    cutlass::gemm::GemmShape<16, 32, 32>, 3>;
using FlowO5 = FlowO<
    cutlass::gemm::GemmShape<16, 64, 32>,
    cutlass::gemm::GemmShape<16, 32, 32>, 4>;

// Fixed coalesced action-expert K/V projection:
// [10,1024] x [1024,512].  As for Flow O, the contiguous Linear weight is
// consumed directly as ColumnMajor; the production model keeps one storage
// for K and V and this kernel introduces no repack or duplicate weights.
using FlowKV0 = FlowO<
    cutlass::gemm::GemmShape<16, 32, 32>,
    cutlass::gemm::GemmShape<16, 32, 32>, 3>;
using FlowKV1 = FlowO<
    cutlass::gemm::GemmShape<16, 64, 32>,
    cutlass::gemm::GemmShape<16, 32, 32>, 3>;
using FlowKV2 = FlowO<
    cutlass::gemm::GemmShape<16, 128, 32>,
    cutlass::gemm::GemmShape<16, 64, 32>, 3>;
using FlowKV3 = FlowO<
    cutlass::gemm::GemmShape<32, 64, 32>,
    cutlass::gemm::GemmShape<16, 32, 32>, 3>;
using FlowKV4 = FlowO<
    cutlass::gemm::GemmShape<16, 32, 32>,
    cutlass::gemm::GemmShape<16, 32, 32>, 4>;
using FlowKV5 = FlowO<
    cutlass::gemm::GemmShape<16, 64, 32>,
    cutlass::gemm::GemmShape<16, 32, 32>, 4>;

// Fixed action-expert Q projection: [10,1024] x [1024,2048].  Keep the
// K32/warp-N32 reduction tree used by the exact PyTorch kernel while varying
// CTA N and pipeline depth.  N32 exposes 64 CTAs instead of the generic
// kernel's 32, which is important for the 108-SM A100 at batch one.
using FlowQ0 = FlowO<
    cutlass::gemm::GemmShape<16, 32, 32>,
    cutlass::gemm::GemmShape<16, 32, 32>, 2>;
using FlowQ1 = FlowO<
    cutlass::gemm::GemmShape<16, 32, 32>,
    cutlass::gemm::GemmShape<16, 32, 32>, 3>;
using FlowQ2 = FlowO<
    cutlass::gemm::GemmShape<16, 32, 32>,
    cutlass::gemm::GemmShape<16, 32, 32>, 4>;
using FlowQ3 = FlowO<
    cutlass::gemm::GemmShape<16, 64, 32>,
    cutlass::gemm::GemmShape<16, 32, 32>, 2>;
using FlowQ4 = FlowO<
    cutlass::gemm::GemmShape<16, 64, 32>,
    cutlass::gemm::GemmShape<16, 32, 32>, 3>;
using FlowQ5 = FlowO<
    cutlass::gemm::GemmShape<16, 64, 32>,
    cutlass::gemm::GemmShape<16, 32, 32>, 4>;
using FlowQ6 = FlowO<
    cutlass::gemm::GemmShape<16, 128, 32>,
    cutlass::gemm::GemmShape<16, 64, 32>, 2>;
using FlowQ7 = FlowO<
    cutlass::gemm::GemmShape<16, 128, 32>,
    cutlass::gemm::GemmShape<16, 64, 32>, 3>;
using FlowQ8 = FlowO<
    cutlass::gemm::GemmShape<16, 128, 32>,
    cutlass::gemm::GemmShape<16, 64, 32>, 4>;

// Fixed action-expert BF16 Down projection: [10,4096] x [4096,1024].
// These candidates consume the checkpoint weight directly and preserve one
// complete K traversal per output.  The tournament varies only the N tile and
// pipeline depth to expose enough CTAs for the under-filled M=10 problem.
using FlowDown0 = FlowO<
    cutlass::gemm::GemmShape<16, 128, 32>,
    cutlass::gemm::GemmShape<16, 64, 32>, 3>;
using FlowDown1 = FlowO<
    cutlass::gemm::GemmShape<16, 64, 32>,
    cutlass::gemm::GemmShape<16, 32, 32>, 3>;
using FlowDown2 = FlowO<
    cutlass::gemm::GemmShape<16, 64, 32>,
    cutlass::gemm::GemmShape<16, 32, 32>, 4>;
using FlowDown3 = FlowO<
    cutlass::gemm::GemmShape<16, 64, 32>,
    cutlass::gemm::GemmShape<16, 32, 32>, 5>;
using FlowDown4 = FlowO<
    cutlass::gemm::GemmShape<16, 32, 32>,
    cutlass::gemm::GemmShape<16, 32, 32>, 3>;
using FlowDown5 = FlowO<
    cutlass::gemm::GemmShape<16, 32, 32>,
    cutlass::gemm::GemmShape<16, 32, 32>, 4>;
using FlowDown6 = FlowO<
    cutlass::gemm::GemmShape<16, 32, 32>,
    cutlass::gemm::GemmShape<16, 32, 32>, 5>;
using FlowDown7 = FlowO<
    cutlass::gemm::GemmShape<16, 16, 32>,
    cutlass::gemm::GemmShape<16, 16, 32>, 5>;
using FlowDown8 = FlowO<
    cutlass::gemm::GemmShape<16, 16, 32>,
    cutlass::gemm::GemmShape<16, 16, 32>, 7>;
using FlowDown9 = FlowO<
    cutlass::gemm::GemmShape<16, 8, 32>,
    cutlass::gemm::GemmShape<16, 8, 32>, 5>;
using FlowDown10 = FlowO<
    cutlass::gemm::GemmShape<16, 8, 32>,
    cutlass::gemm::GemmShape<16, 8, 32>, 7>;
using FlowDown11 = FlowO<
    cutlass::gemm::GemmShape<16, 8, 32>,
    cutlass::gemm::GemmShape<16, 8, 32>, 9>;

// Diagnostic fixed-shape counterpart of the cuBLASLt sliced-K kernel used by
// the unquantized QuantVLA Q and fused-KV projections.  These variants keep a
// caller-owned static workspace so they are graph-capturable.  The tournament
// first checks bitwise equality against the accepted PyTorch reduction before
// any candidate is allowed into the runtime.
template <typename Threadblock, typename Warp, int Stages>
using FlowProjectionSplitK = cutlass::gemm::device::GemmSplitKParallel<
    Element, cutlass::layout::RowMajor,
    Element, cutlass::layout::ColumnMajor,
    Element, cutlass::layout::RowMajor,
    Accumulator, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
    Threadblock, Warp, Instruction, Epilogue,
    cutlass::epilogue::thread::Convert<
        Accumulator, Epilogue::kCount, Accumulator>,
    cutlass::reduction::thread::ReduceAdd<
        Accumulator, typename Epilogue::ElementAccumulator,
        Epilogue::kCount>,
    cutlass::gemm::threadblock::GemmSplitKHorizontalThreadblockSwizzle,
    Stages, 8, 8>;

using FlowProjectionSplitK0 = FlowProjectionSplitK<
    cutlass::gemm::GemmShape<16, 64, 32>,
    cutlass::gemm::GemmShape<16, 32, 32>, 3>;
using FlowProjectionSplitK1 = FlowProjectionSplitK<
    cutlass::gemm::GemmShape<16, 64, 32>,
    cutlass::gemm::GemmShape<16, 32, 32>, 4>;
using FlowProjectionSplitK2 = FlowProjectionSplitK<
    cutlass::gemm::GemmShape<16, 128, 32>,
    cutlass::gemm::GemmShape<16, 64, 32>, 3>;
using FlowProjectionSplitK3 = FlowProjectionSplitK<
    cutlass::gemm::GemmShape<64, 64, 32>,
    cutlass::gemm::GemmShape<32, 32, 32>, 3>;
using FlowProjectionSplitK4 = FlowProjectionSplitK<
    cutlass::gemm::GemmShape<64, 64, 32>,
    cutlass::gemm::GemmShape<32, 32, 32>, 4>;
using FlowProjectionSplitK5 = FlowProjectionSplitK<
    cutlass::gemm::GemmShape<64, 64, 32>,
    cutlass::gemm::GemmShape<32, 32, 32>, 5>;
using FlowProjectionSplitK6 = FlowProjectionSplitK<
    cutlass::gemm::GemmShape<64, 64, 32>,
    cutlass::gemm::GemmShape<32, 32, 32>, 6>;

// The frozen Flow cache mask has two permanently invalid key regions:
// [512,768) and [800,960).  With V8's N64 tiling, tiles 8--11 and 13--14 are
// completely masked.  Their raw scores are never model-visible: the following
// exact softmax adds float32-min before exponentiation.  Skip the QK mainloop
// for those CTAs and explicitly zero their score tile so the downstream input
// remains deterministic.  All partially-active and active tiles execute the
// unchanged V8 kernel.
template <typename BaseKernel>
struct StaticMaskedFlowQkGemm {
  using Params = typename BaseKernel::Params;
  using SharedStorage = typename BaseKernel::SharedStorage;
  using ThreadblockSwizzle = typename BaseKernel::ThreadblockSwizzle;
  static int const kThreadCount = BaseKernel::kThreadCount;

  CUTLASS_DEVICE
  void operator()(Params const& params, SharedStorage& shared_storage) {
    ThreadblockSwizzle swizzle;
    const cutlass::gemm::GemmCoord tile =
        swizzle.get_tile_offset(params.swizzle_log_tile);
    const int n_tile = tile.n();
    const bool fully_masked =
        (n_tile >= 8 && n_tile < 12) || (n_tile >= 13 && n_tile < 15);
    if (!fully_masked) {
      BaseKernel base;
      base(params, shared_storage);
      return;
    }

    constexpr int kRowsPerTile = BaseKernel::Mma::Shape::kM;
    constexpr int kColumnsPerTile = BaseKernel::Mma::Shape::kN;
    const int first_row = tile.m() * kRowsPerTile;
    const int first_column = n_tile * kColumnsPerTile;
    auto* output = reinterpret_cast<Element*>(params.ref_D.data());
    for (int linear = threadIdx.x;
         linear < kRowsPerTile * kColumnsPerTile;
         linear += blockDim.x) {
      const int local_row = linear / kColumnsPerTile;
      const int local_column = linear % kColumnsPerTile;
      const int row = first_row + local_row;
      const int column = first_column + local_column;
      if (row < params.problem_size.m() &&
          column < params.problem_size.n()) {
        output[static_cast<std::int64_t>(row) * params.problem_size.n() +
               column] = Element(0.0f);
      }
    }
  }
};

// Fixed pi0.5 Flow QK -> exact-softmax cooperative superkernel.  The first
// phase is the *unchanged* accepted V8 CUTLASS GEMM.  Expanding the launch to
// 80 CTAs is safe because CUTLASS's identity swizzle returns immediately for
// tiles outside its 2x16 QK grid.  A device-wide barrier then lets those same
// 80 CTAs map one-to-one onto [head, query] rows for the existing lane-major
// exact softmax.  Raw BF16 scores remain model-visible, which makes this a
// strict launch-fusion experiment rather than a changed attention algorithm.
template <typename GemmKernel>
__global__ void flow_qk_softmax_exact_cooperative_kernel(
    typename GemmKernel::Params qk_params,
    const __nv_bfloat16* scores,
    const float* mask,
    __nv_bfloat16* probabilities,
    std::int64_t mask_stride_head,
    std::int64_t mask_stride_query,
    float scaling) {
  extern __shared__ __align__(16) unsigned char shared_bytes[];
  auto& qk_storage =
      *reinterpret_cast<typename GemmKernel::SharedStorage*>(shared_bytes);
  GemmKernel qk;
  qk(qk_params, qk_storage);

  cooperative_groups::this_grid().sync();

  constexpr int kElements = 978;
  constexpr int kQueries = 10;
  constexpr int kHeads = 8;
  constexpr int kPairs = kElements / 2;
  float* values = reinterpret_cast<float*>(shared_bytes);
  __shared__ float reduction;
  const int row =
      static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
  if (row >= kHeads * kQueries) return;
  const int query = row % kQueries;
  const int head = row / kQueries;
  const std::int64_t score_base =
      static_cast<std::int64_t>(row) * kElements;
  const std::int64_t mask_base =
      static_cast<std::int64_t>(head) * mask_stride_head +
      static_cast<std::int64_t>(query) * mask_stride_query;

  for (int pair_index = threadIdx.x; pair_index < kPairs;
       pair_index += blockDim.x) {
    const int column = pair_index * 2;
    const __nv_bfloat162 pair =
        reinterpret_cast<const __nv_bfloat162*>(
            scores + score_base)[pair_index];
    const float2 mask_pair =
        reinterpret_cast<const float2*>(mask + mask_base)[pair_index];
    const __nv_bfloat16 scaled0 = __float2bfloat16_rn(
        __bfloat162float(__low2bfloat16(pair)) * scaling);
    const __nv_bfloat16 scaled1 = __float2bfloat16_rn(
        __bfloat162float(__high2bfloat16(pair)) * scaling);
    values[column] = __bfloat162float(scaled0) + mask_pair.x;
    values[column + 1] = __bfloat162float(scaled1) + mask_pair.y;
  }
  __syncthreads();

  if (threadIdx.x < 32) {
    const int lane = threadIdx.x;
    float maximum = -std::numeric_limits<float>::infinity();
#pragma unroll
    for (int iteration = 0; iteration < 32; ++iteration) {
      const int column = lane + iteration * 32;
      const float candidate = column < kElements
          ? values[column]
          : -std::numeric_limits<float>::infinity();
      maximum = maximum > candidate ? maximum : candidate;
    }
    float maximum_array[1] {maximum};
    warp_reduce<float, 1, 32, Max>(maximum_array);
    if (lane == 0) reduction = maximum_array[0];
  }
  __syncthreads();
  const float maximum = reduction;

  for (int pair_index = threadIdx.x; pair_index < kPairs;
       pair_index += blockDim.x) {
    const int column = pair_index * 2;
    values[column] = std::exp(values[column] - maximum);
    values[column + 1] = std::exp(values[column + 1] - maximum);
  }
  __syncthreads();

  if (threadIdx.x < 32) {
    const int lane = threadIdx.x;
    float sum = 0.0f;
#pragma unroll
    for (int iteration = 0; iteration < 32; ++iteration) {
      const int column = lane + iteration * 32;
      if (column < kElements) sum += values[column];
    }
    float sum_array[1] {sum};
    warp_reduce<float, 1, 32, Add>(sum_array);
    if (lane == 0) reduction = sum_array[0];
  }
  __syncthreads();
  const float total = reduction;

  for (int pair_index = threadIdx.x; pair_index < kPairs;
       pair_index += blockDim.x) {
    const int column = pair_index * 2;
    reinterpret_cast<__nv_bfloat162*>(
        probabilities + score_base)[pair_index] = __halves2bfloat162(
            __float2bfloat16_rn(values[column] / total),
            __float2bfloat16_rn(values[column + 1] / total));
  }
}

// Fixed flow AV: [8,10,978] x [8,978,256].  D is intentionally written
// with ldc=8*256 and batch_stride=256, which is the contiguous
// [1,query,head,dim] layout consumed directly by the O projection.
template <typename Threadblock, typename Warp, int Stages>
using FlowAV = cutlass::gemm::device::GemmBatched<
    Element, cutlass::layout::RowMajor,
    Element, cutlass::layout::RowMajor,
    Element, cutlass::layout::RowMajor,
    Accumulator, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
    Threadblock, Warp, Instruction, Epilogue,
    cutlass::gemm::threadblock::GemmBatchedIdentityThreadblockSwizzle,
    Stages, 2, 8>;

using AV0 = FlowAV<
    cutlass::gemm::GemmShape<16, 64, 32>,
    cutlass::gemm::GemmShape<16, 32, 32>, 3>;
using AV1 = FlowAV<
    cutlass::gemm::GemmShape<16, 128, 32>,
    cutlass::gemm::GemmShape<16, 64, 32>, 3>;
using AV5 = FlowAV<
    cutlass::gemm::GemmShape<32, 128, 32>,
    cutlass::gemm::GemmShape<16, 64, 32>, 3>;
// Fixed-shape occupancy candidates for A100.  AV0 launches only
// 8 heads * 4 N-tiles = 32 CTAs.  Narrower N tiles preserve the K traversal
// and FP32 accumulation order while exposing 64 or 128 independent CTAs.
using AV16 = FlowAV<
    cutlass::gemm::GemmShape<16, 32, 32>,
    cutlass::gemm::GemmShape<16, 32, 32>, 2>;
using AV17 = FlowAV<
    cutlass::gemm::GemmShape<16, 32, 32>,
    cutlass::gemm::GemmShape<16, 32, 32>, 3>;
using AV18 = FlowAV<
    cutlass::gemm::GemmShape<16, 32, 32>,
    cutlass::gemm::GemmShape<16, 16, 32>, 2>;
using AV19 = FlowAV<
    cutlass::gemm::GemmShape<16, 32, 32>,
    cutlass::gemm::GemmShape<16, 16, 32>, 3>;
using AV20 = FlowAV<
    cutlass::gemm::GemmShape<16, 16, 32>,
    cutlass::gemm::GemmShape<16, 16, 32>, 2>;
using AV21 = FlowAV<
    cutlass::gemm::GemmShape<16, 16, 32>,
    cutlass::gemm::GemmShape<16, 16, 32>, 3>;

// The flat AV GEMM sees logical rows in [head, query] order because the
// probabilities tensor is contiguous [8,10,978].  The O projection consumes
// [query, head, width].  Permuting stores in the epilogue avoids both a
// workspace and a follow-up transpose:
//
//   logical row = head * 10 + query
//   physical row = query * 8 + head
//
// CUTLASS passes pitch-linear coordinates as (column, row) to PermuteDLayout.
class FlowAvHeadToTokenMajor : public cutlass::layout::PermuteBase {
 public:
  CUTLASS_HOST_DEVICE
  FlowAvHeadToTokenMajor(cutlass::MatrixCoord, Index) {}

  CUTLASS_HOST_DEVICE
  FlowAvHeadToTokenMajor(cutlass::PitchLinearCoord, Index) {}

  CUTLASS_HOST_DEVICE
  LongIndex operator()(cutlass::MatrixCoord coord) const {
    constexpr Index kQueries = 10;
    constexpr Index kHeads = 8;
    constexpr Index kWidth = 256;
    const Index head = coord.row() / kQueries;
    const Index query = coord.row() % kQueries;
    return LongIndex(query * kHeads + head) * kWidth + coord.column();
  }

  CUTLASS_HOST_DEVICE
  LongIndex operator()(cutlass::PitchLinearCoord coord) const {
    return operator()(cutlass::MatrixCoord(coord.strided(), coord.contiguous()));
  }
};

// Fixed pi0.5 GQA has one V head shared by all eight query heads.  Pairing two
// adjacent heads into one logical M=20 GEMM lets the four-warp CTA load each V
// tile once and reuse it for both heads.  The batch pointer advances by two
// physical heads, while this epilogue maps the two logical [head, query] row
// groups directly to the existing [query, head, width] output.  There is no
// transpose or workspace.
class FlowAvPairToTokenMajor : public cutlass::layout::PermuteBase {
 public:
  CUTLASS_HOST_DEVICE
  FlowAvPairToTokenMajor(cutlass::MatrixCoord, Index) {}

  CUTLASS_HOST_DEVICE
  FlowAvPairToTokenMajor(cutlass::PitchLinearCoord, Index) {}

  CUTLASS_HOST_DEVICE
  LongIndex operator()(cutlass::MatrixCoord coord) const {
    constexpr Index kQueries = 10;
    constexpr Index kHeads = 8;
    constexpr Index kWidth = 256;
    const Index local_head = coord.row() / kQueries;
    const Index query = coord.row() % kQueries;
    return LongIndex(query * kHeads + local_head) * kWidth + coord.column();
  }

  CUTLASS_HOST_DEVICE
  LongIndex operator()(cutlass::PitchLinearCoord coord) const {
    return operator()(cutlass::MatrixCoord(coord.strided(), coord.contiguous()));
  }
};

using FlowPairedGqaAVDefault = typename cutlass::gemm::kernel::DefaultGemm<
    Element, cutlass::layout::RowMajor, 2,
    Element, cutlass::layout::RowMajor, 8,
    Element, cutlass::layout::RowMajor,
    Accumulator, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<32, 64, 32>,
    cutlass::gemm::GemmShape<16, 32, 32>, Instruction, Epilogue,
    cutlass::gemm::threadblock::GemmBatchedIdentityThreadblockSwizzle,
    3, false, cutlass::arch::OpMultiplyAdd,
    cutlass::gemm::SharedMemoryClearOption::kNone,
    false, false, false, FlowAvPairToTokenMajor>::GemmKernel;

using FlowPairedGqaAVKernel = cutlass::gemm::kernel::GemmBatched<
    typename FlowPairedGqaAVDefault::Mma,
    typename FlowPairedGqaAVDefault::Epilogue,
    cutlass::gemm::threadblock::GemmBatchedIdentityThreadblockSwizzle>;

// Flattening [8,10,978] to [80,978] makes AV one GEMM.  The V operand is the
// single broadcast KV head and the epilogue above writes directly to the final
// token-major output.
template <typename Threadblock, typename Warp, int Stages>
using FlowFlatGqaAV = cutlass::gemm::device::Gemm<
    Element, cutlass::layout::RowMajor,
    Element, cutlass::layout::RowMajor,
    Element, cutlass::layout::RowMajor,
    Accumulator, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
    Threadblock, Warp, Instruction, Epilogue,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
    Stages, 2, 8, false, cutlass::arch::OpMultiplyAdd,
    false, false, false, FlowAvHeadToTokenMajor>;

using AV8 = FlowFlatGqaAV<
    cutlass::gemm::GemmShape<64, 64, 32>,
    cutlass::gemm::GemmShape<32, 32, 32>, 2>;
using AV9 = FlowFlatGqaAV<
    cutlass::gemm::GemmShape<64, 64, 32>,
    cutlass::gemm::GemmShape<32, 32, 32>, 3>;
using AV10 = FlowFlatGqaAV<
    cutlass::gemm::GemmShape<64, 128, 32>,
    cutlass::gemm::GemmShape<32, 64, 32>, 2>;
using AV11 = FlowFlatGqaAV<
    cutlass::gemm::GemmShape<64, 128, 32>,
    cutlass::gemm::GemmShape<32, 64, 32>, 3>;
using AV12 = FlowFlatGqaAV<
    cutlass::gemm::GemmShape<128, 64, 32>,
    cutlass::gemm::GemmShape<64, 32, 32>, 2>;
using AV13 = FlowFlatGqaAV<
    cutlass::gemm::GemmShape<128, 64, 32>,
    cutlass::gemm::GemmShape<64, 32, 32>, 3>;
using AV14 = FlowFlatGqaAV<
    cutlass::gemm::GemmShape<128, 128, 32>,
    cutlass::gemm::GemmShape<64, 64, 32>, 2>;
using AV15 = FlowFlatGqaAV<
    cutlass::gemm::GemmShape<128, 128, 32>,
    cutlass::gemm::GemmShape<64, 64, 32>, 3>;
// GQA-aware fixed-shape candidates for SM80.  The earlier flat variants used
// M64/M128 tiles and exposed only 8--20 CTAs for the full 80x256 output.  M16
// keeps the exact K32 traversal while producing 40 CTAs at N32 (or 20 at
// N64), enough to occupy the A100 and still reuse the single broadcast V head
// across adjacent flattened [head, query] rows.
using AV22 = FlowFlatGqaAV<
    cutlass::gemm::GemmShape<16, 32, 32>,
    cutlass::gemm::GemmShape<16, 32, 32>, 2>;
using AV23 = FlowFlatGqaAV<
    cutlass::gemm::GemmShape<16, 32, 32>,
    cutlass::gemm::GemmShape<16, 32, 32>, 3>;
using AV24 = FlowFlatGqaAV<
    cutlass::gemm::GemmShape<16, 64, 32>,
    cutlass::gemm::GemmShape<16, 32, 32>, 2>;
using AV25 = FlowFlatGqaAV<
    cutlass::gemm::GemmShape<16, 64, 32>,
    cutlass::gemm::GemmShape<16, 32, 32>, 3>;

// Reuse CUTLASS's exact AV0 iterators, pipeline and epilogue while invoking
// the sparse-static entry point added to MmaMultistage.  The logical problem
// remains K=978; only MMA instructions whose A fragment is statically zero
// are omitted.  Loads and stage progression remain unchanged in this first
// correctness-oriented implementation.
template <typename BaseKernel>
struct StaticZeroAvGemmBatched {
  using Mma = typename BaseKernel::Mma;
  using Epilogue = typename BaseKernel::Epilogue;
  using OutputOp = typename BaseKernel::OutputOp;
  using ThreadblockSwizzle = typename BaseKernel::ThreadblockSwizzle;
  using Params = typename BaseKernel::Params;
  using SharedStorage = typename BaseKernel::SharedStorage;
  static int const kThreadCount = BaseKernel::kThreadCount;

  CUTLASS_DEVICE
  void operator()(Params const& params, SharedStorage& shared_storage) {
    ThreadblockSwizzle swizzle;
    cutlass::gemm::GemmCoord tile =
        swizzle.get_tile_offset(params.swizzle_log_tile);
    if (params.grid_tiled_shape.m() <= tile.m() ||
        params.grid_tiled_shape.n() <= tile.n()) {
      return;
    }
    for (int batch = swizzle.get_batch_idx();
         batch < params.batch_count;
         batch += gridDim.z) {
      cutlass::MatrixCoord offset_a{
          tile.m() * Mma::Shape::kM, 0};
      cutlass::MatrixCoord offset_b{
          0, tile.n() * Mma::Shape::kN};
      const int thread = threadIdx.x;
      typename Mma::IteratorA iterator_a(
          params.params_A, params.ref_A.data(), params.problem_size.mk(),
          thread, offset_a);
      iterator_a.add_pointer_offset(params.stride_A * batch);
      typename Mma::IteratorB iterator_b(
          params.params_B, params.ref_B.data(), params.problem_size.kn(),
          thread, offset_b);
      iterator_b.add_pointer_offset(params.stride_B * batch);

      const int warp = cutlass::canonical_warp_idx_sync();
      const int lane = threadIdx.x % 32;
      Mma mma(shared_storage.main_loop, thread, warp, lane);
      typename Mma::FragmentC accumulators;
      accumulators.clear();
      mma.sparse_static_zero_av(
          params.gemm_k_iterations, accumulators, iterator_a, iterator_b,
          accumulators);

      OutputOp output_op(params.epilogue);
      tile = swizzle.get_tile_offset(params.swizzle_log_tile);
      cutlass::MatrixCoord output_offset{
          tile.m() * Mma::Shape::kM,
          tile.n() * Mma::Shape::kN};
      typename Epilogue::OutputTileIterator iterator_c(
          params.params_C, params.ref_C.data(), params.problem_size.mn(),
          thread, output_offset);
      iterator_c.add_pointer_offset(params.stride_C * batch);
      typename Epilogue::OutputTileIterator iterator_d(
          params.params_D, params.ref_D.data(), params.problem_size.mn(),
          thread, output_offset);
      iterator_d.add_pointer_offset(params.stride_D * batch);
      Epilogue epilogue(shared_storage.epilogue, thread, warp, lane);
      epilogue(output_op, iterator_d, accumulators, iterator_c);
    }
  }
};

// Execute only the three contiguous K regions that may carry nonzero flow
// probabilities, while keeping AV0's exact warp MMA and epilogue.  Unlike the
// earlier K576 materialization, the iterators retain their original K=978
// coordinates.  Each segment drains its own CUTLASS pipeline into the same
// FP32 accumulator, so masked spans neither load V nor issue zero MMAs.
template <typename BaseKernel>
struct SegmentedActiveAvGemmBatched {
  using Mma = typename BaseKernel::Mma;
  using Epilogue = typename BaseKernel::Epilogue;
  using OutputOp = typename BaseKernel::OutputOp;
  using ThreadblockSwizzle = typename BaseKernel::ThreadblockSwizzle;
  using Params = typename BaseKernel::Params;
  using SharedStorage = typename BaseKernel::SharedStorage;
  static int const kThreadCount = BaseKernel::kThreadCount;

  CUTLASS_DEVICE
  static void run_segment(
      Params const& params, SharedStorage& shared_storage,
      cutlass::gemm::GemmCoord const& tile, int batch,
      int k_begin, int k_extent, int thread, int warp, int lane,
      typename Mma::FragmentC& accumulators) {
    cutlass::MatrixCoord offset_a{
        tile.m() * Mma::Shape::kM, k_begin};
    cutlass::MatrixCoord offset_b{
        k_begin, tile.n() * Mma::Shape::kN};
    typename Mma::IteratorA iterator_a(
        params.params_A, params.ref_A.data(), params.problem_size.mk(),
        thread, offset_a);
    iterator_a.add_pointer_offset(params.stride_A * batch);
    typename Mma::IteratorB iterator_b(
        params.params_B, params.ref_B.data(), params.problem_size.kn(),
        thread, offset_b);
    iterator_b.add_pointer_offset(params.stride_B * batch);
    Mma mma(shared_storage.main_loop, thread, warp, lane);
    typename Mma::FragmentC next;
    const int iterations =
        (k_extent + Mma::Shape::kK - 1) / Mma::Shape::kK;
    mma(
        iterations, next, iterator_a, iterator_b, accumulators);
    accumulators = next;
  }

  CUTLASS_DEVICE
  void operator()(Params const& params, SharedStorage& shared_storage) {
    ThreadblockSwizzle swizzle;
    cutlass::gemm::GemmCoord tile =
        swizzle.get_tile_offset(params.swizzle_log_tile);
    if (params.grid_tiled_shape.m() <= tile.m() ||
        params.grid_tiled_shape.n() <= tile.n()) {
      return;
    }
    for (int batch = swizzle.get_batch_idx();
         batch < params.batch_count;
         batch += gridDim.z) {
      const int thread = threadIdx.x;
      const int warp = cutlass::canonical_warp_idx_sync();
      const int lane = threadIdx.x % 32;
      typename Mma::FragmentC accumulators;
      accumulators.clear();

      // Nonzero or mixed regions in physical ascending order:
      // [0,512), [768,800), [960,978).
      run_segment(
          params, shared_storage, tile, batch,
          0, 512, thread, warp, lane, accumulators);
      run_segment(
          params, shared_storage, tile, batch,
          768, 32, thread, warp, lane, accumulators);
      run_segment(
          params, shared_storage, tile, batch,
          960, 18, thread, warp, lane, accumulators);

      OutputOp output_op(params.epilogue);
      cutlass::MatrixCoord output_offset{
          tile.m() * Mma::Shape::kM,
          tile.n() * Mma::Shape::kN};
      typename Epilogue::OutputTileIterator iterator_c(
          params.params_C, params.ref_C.data(), params.problem_size.mn(),
          thread, output_offset);
      iterator_c.add_pointer_offset(params.stride_C * batch);
      typename Epilogue::OutputTileIterator iterator_d(
          params.params_D, params.ref_D.data(), params.problem_size.mn(),
          thread, output_offset);
      iterator_d.add_pointer_offset(params.stride_D * batch);
      Epilogue epilogue(shared_storage.epilogue, thread, warp, lane);
      epilogue(output_op, iterator_d, accumulators, iterator_c);
    }
  }
};

// Retain only the 36 K16 tiles that may contain nonzero probabilities, while
// gathering the corresponding V rows from the restored K=978 cache.  The M16
// shape is important: it matches the production AV0 instruction traversal
// and was already verified to produce the same BF16 epilogue result.
using FlowFlatGqaGatherAV = cutlass::gemm::device::Gemm<
    Element, cutlass::layout::RowMajor,
    Element, cutlass::layout::RowMajor,
    Element, cutlass::layout::RowMajor,
    Accumulator, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<16, 64, 32>,
    cutlass::gemm::GemmShape<16, 32, 32>,
    Instruction, Epilogue,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
    3, 2, 8, false, cutlass::arch::OpMultiplyAdd,
    false, true, false, FlowAvHeadToTokenMajor>;

__device__ __forceinline__ int compact_av_key_to_full(int key) {
  const int tile = key >> 4;
  const int within = key & 15;
  const int physical_tile =
      tile < 32 ? tile : tile < 34 ? tile + 16 : tile + 26;
  return physical_tile * 16 + within;
}

__global__ void compact_flow_av_probabilities_bf16x2_kernel(
    const std::uint32_t* input, std::uint32_t* output,
    std::int64_t vectors) {
  constexpr int kFullKeys = 978;
  constexpr int kCompactKeys = 576;
  // A K=978 BF16 row is only four-byte aligned across rows.  BF16x2 is the
  // widest vector that is valid for every [head,query] source row.
  constexpr int kElementsPerVector = 2;
  constexpr int kVectorsPerRow = kCompactKeys / kElementsPerVector;
  for (std::int64_t index =
           static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < vectors;
       index += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
    const int row = static_cast<int>(index / kVectorsPerRow);
    const int compact_vector =
        static_cast<int>(index % kVectorsPerRow);
    const int compact_key = compact_vector * kElementsPerVector;
    const int physical_key = compact_av_key_to_full(compact_key);
    if (physical_key < kFullKeys) {
      const auto* input_bytes = reinterpret_cast<const char*>(input);
      output[index] = *reinterpret_cast<const std::uint32_t*>(
          input_bytes +
          (static_cast<std::int64_t>(row) * kFullKeys + physical_key) *
              sizeof(__nv_bfloat16));
    } else {
      output[index] = 0;
    }
  }
}

// Materialize the three active K regions in their original K32 MMA order:
//
//   compact [0,512)   <- physical [0,512)
//   compact [512,544) <- physical [768,800)
//   compact [544,576) <- physical [960,992)
//
// The last physical range is zero-padded beyond K=978.  Consequently the
// compact AV mainloop executes the exact same nonzero K32 fragments as AV0,
// in the same order, while omitting thirteen all-zero K32 fragments.  The
// probability tensor is head-specific; pi0.5's single KV value head is
// materialized only once and broadcast by the following batched GEMM.
__global__ void compact_flow_av_active_tiles_kernel(
    const std::uint32_t* probabilities,
    const uint4* value,
    std::uint32_t* compact_probabilities,
    uint4* compact_value) {
  constexpr int kProbabilityRows = 8 * 10;
  constexpr int kCompactKeys = 576;
  constexpr int kProbabilityVectorsPerRow = kCompactKeys / 2;
  constexpr int kProbabilityVectors =
      kProbabilityRows * kProbabilityVectorsPerRow;
  constexpr int kValueVectorsPerRow = 256 / 8;
  constexpr int kValueVectors = kCompactKeys * kValueVectorsPerRow;
  constexpr int kTotalVectors = kProbabilityVectors + kValueVectors;
  constexpr int kPhysicalKeys = 978;

  for (int index = blockIdx.x * blockDim.x + threadIdx.x;
       index < kTotalVectors;
       index += gridDim.x * blockDim.x) {
    if (index < kProbabilityVectors) {
      const int row = index / kProbabilityVectorsPerRow;
      const int vector = index % kProbabilityVectorsPerRow;
      const int compact_key = vector * 2;
      const int physical_key = compact_av_key_to_full(compact_key);
      if (physical_key < kPhysicalKeys) {
        const auto* source_bytes =
            reinterpret_cast<const char*>(probabilities);
        compact_probabilities[index] =
            *reinterpret_cast<const std::uint32_t*>(
                source_bytes +
                (static_cast<std::int64_t>(row) * kPhysicalKeys +
                 physical_key) *
                    sizeof(__nv_bfloat16));
      } else {
        compact_probabilities[index] = 0;
      }
      continue;
    }
    const int value_index = index - kProbabilityVectors;
    const int compact_key = value_index / kValueVectorsPerRow;
    const int vector = value_index % kValueVectorsPerRow;
    const int physical_key = compact_av_key_to_full(compact_key);
    if (physical_key < kPhysicalKeys) {
      compact_value[value_index] =
          value[physical_key * kValueVectorsPerRow + vector];
    } else {
      compact_value[value_index] = make_uint4(0, 0, 0, 0);
    }
  }
}

__device__ __forceinline__ int tiled626_av_key_to_full(int key) {
  if (key < 530) return key;
  if (key < 594) return key + 224;
  return key + 352;
}

// Materialize only dense residue/K32 groups that contain an unmasked token.
// Unlike the legacy K576 packing, the K626 layout preserves the exact K=978
// CUTLASS residue-18 and K32 grouping, hence its FP32 accumulator and BF16
// epilogue are bitwise identical for arbitrary runtime values.
__global__ void tiled626_flow_av_active_tiles_kernel(
    const std::uint32_t* probabilities,
    const uint4* value,
    std::uint32_t* compact_probabilities,
    uint4* compact_value) {
  constexpr int kProbabilityRows = 8 * 10;
  constexpr int kCompactKeys = 626;
  constexpr int kProbabilityVectorsPerRow = kCompactKeys / 2;
  constexpr int kProbabilityVectors =
      kProbabilityRows * kProbabilityVectorsPerRow;
  constexpr int kValueVectorsPerRow = 256 / 8;
  constexpr int kValueVectors = kCompactKeys * kValueVectorsPerRow;
  constexpr int kTotalVectors = kProbabilityVectors + kValueVectors;
  constexpr int kPhysicalKeys = 978;

  for (int index = blockIdx.x * blockDim.x + threadIdx.x;
       index < kTotalVectors;
       index += gridDim.x * blockDim.x) {
    if (index < kProbabilityVectors) {
      const int row = index / kProbabilityVectorsPerRow;
      const int vector = index % kProbabilityVectorsPerRow;
      const int compact_key = vector * 2;
      const int physical_key = tiled626_av_key_to_full(compact_key);
      const auto* source_bytes =
          reinterpret_cast<const char*>(probabilities);
      compact_probabilities[index] =
          *reinterpret_cast<const std::uint32_t*>(
              source_bytes +
              (static_cast<std::int64_t>(row) * kPhysicalKeys +
               physical_key) * sizeof(__nv_bfloat16));
      continue;
    }
    const int value_index = index - kProbabilityVectors;
    const int compact_key = value_index / kValueVectorsPerRow;
    const int vector = value_index % kValueVectorsPerRow;
    const int physical_key = tiled626_av_key_to_full(compact_key);
    compact_value[value_index] =
        value[physical_key * kValueVectorsPerRow + vector];
  }
}

// The restored pi0.5-LIBERO flow cache keeps the reference K=978 layout.
// Two statically masked regions are exactly zero after prefix restoration:
//
//   [512, 768)  skipped right-wrist camera
//   [788, 968)  restored prompt padding
//
// AV probabilities are therefore exactly zero there.  The mixed tiles
// [784,800) and [960,976) are retained, while the 26 fully-zero K16 tiles are
// skipped.  Skipping an MMA whose A operand is all zero leaves the FP32
// accumulator bitwise unchanged, so the original K traversal and epilogue
// rounding are preserved for every nonzero tile.
__global__ void flow_av_skip_zero_tiles_bf16_kernel(
    const __nv_bfloat16* probabilities,
    const __nv_bfloat16* value,
    __nv_bfloat16* output) {
  namespace wmma = nvcuda::wmma;
  constexpr int kHeads = 8;
  constexpr int kQueries = 10;
  constexpr int kKeys = 978;
  constexpr int kWidth = 256;
  constexpr int kColumnsPerBlock = 64;
  constexpr int kWarps = 2;
  constexpr int kColumnsPerWarp = 32;
  constexpr int kKeyTile = 16;
  constexpr int kKeyTiles = (kKeys + kKeyTile - 1) / kKeyTile;

  const int head = blockIdx.x / (kWidth / kColumnsPerBlock);
  const int column_group = blockIdx.x % (kWidth / kColumnsPerBlock);
  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  if (head >= kHeads || warp >= kWarps) return;

  __shared__ __nv_bfloat16 probability_tile[16 * 16];
  __shared__ __nv_bfloat16 value_tail[kWarps][16 * kColumnsPerWarp];
  __shared__ float accumulator_store[kWarps][16 * kColumnsPerWarp];

  wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16,
                 wmma::row_major> probability_fragment;
  wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16,
                 wmma::row_major> value_fragment0;
  wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16,
                 wmma::row_major> value_fragment1;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> accumulator0;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> accumulator1;
  wmma::fill_fragment(accumulator0, 0.0f);
  wmma::fill_fragment(accumulator1, 0.0f);

  const int column_start =
      column_group * kColumnsPerBlock + warp * kColumnsPerWarp;
  const __nv_bfloat16* head_probabilities =
      probabilities + static_cast<std::int64_t>(head) * kQueries * kKeys;
  const __nv_bfloat16* head_value =
      value + static_cast<std::int64_t>(head) * kKeys * kWidth;

#pragma unroll 1
  for (int tile = 0; tile < kKeyTiles; ++tile) {
    // [512,768) and [800,960) are complete zero-probability K16 tiles.
    if ((tile >= 32 && tile < 48) || (tile >= 50 && tile < 60)) continue;
    const int key_start = tile * kKeyTile;

    for (int index = threadIdx.x; index < 16 * 16; index += blockDim.x) {
      const int query = index / 16;
      const int key = key_start + index % 16;
      probability_tile[index] =
          query < kQueries && key < kKeys
          ? head_probabilities[
                static_cast<std::int64_t>(query) * kKeys + key]
          : __float2bfloat16_rn(0.0f);
    }
    if (key_start + 15 >= kKeys) {
      for (int index = threadIdx.x;
           index < kWarps * 16 * kColumnsPerWarp;
           index += blockDim.x) {
        const int target_warp = index / (16 * kColumnsPerWarp);
        const int within = index % (16 * kColumnsPerWarp);
        const int key = key_start + within / kColumnsPerWarp;
        const int column =
            column_group * kColumnsPerBlock +
            target_warp * kColumnsPerWarp +
            within % kColumnsPerWarp;
        value_tail[target_warp][within] =
            key < kKeys
            ? head_value[static_cast<std::int64_t>(key) * kWidth + column]
            : __float2bfloat16_rn(0.0f);
      }
    }
    __syncthreads();

    wmma::load_matrix_sync(
        probability_fragment, probability_tile, 16);
    if (key_start + 15 < kKeys) {
      wmma::load_matrix_sync(
          value_fragment0,
          head_value + static_cast<std::int64_t>(key_start) * kWidth +
              column_start,
          kWidth);
      wmma::load_matrix_sync(
          value_fragment1,
          head_value + static_cast<std::int64_t>(key_start) * kWidth +
              column_start + 16,
          kWidth);
    } else {
      wmma::load_matrix_sync(
          value_fragment0, value_tail[warp], kColumnsPerWarp);
      wmma::load_matrix_sync(
          value_fragment1, value_tail[warp] + 16, kColumnsPerWarp);
    }
    wmma::mma_sync(
        accumulator0, probability_fragment, value_fragment0, accumulator0);
    wmma::mma_sync(
        accumulator1, probability_fragment, value_fragment1, accumulator1);
    __syncthreads();
  }

  wmma::store_matrix_sync(
      accumulator_store[warp], accumulator0, kColumnsPerWarp,
      wmma::mem_row_major);
  wmma::store_matrix_sync(
      accumulator_store[warp] + 16, accumulator1, kColumnsPerWarp,
      wmma::mem_row_major);
  __syncwarp();
  for (int index = lane; index < kQueries * kColumnsPerWarp; index += 32) {
    const int query = index / kColumnsPerWarp;
    const int column = index % kColumnsPerWarp;
    output[
        (static_cast<std::int64_t>(query) * kHeads + head) * kWidth +
        column_start + column] =
        __float2bfloat16_rn(accumulator_store[warp][index]);
  }
}

template <typename Gemm>
void launch(
    const torch::Tensor& query, const torch::Tensor& key,
    torch::Tensor& output, int keys, cudaStream_t stream) {
  constexpr int kQueries = 10;
  constexpr int kWidth = 256;
  constexpr int kHeads = 8;
  const auto* a = reinterpret_cast<const Element*>(query.data_ptr());
  const auto* b = reinterpret_cast<const Element*>(key.data_ptr());
  auto* d = reinterpret_cast<Element*>(output.data_ptr());
  typename Gemm::Arguments arguments{
      {kQueries, keys, kWidth},
      {a, kWidth}, query.stride(1),
      {b, kWidth}, key.stride(1),
      {d, keys}, output.stride(1),
      {d, keys}, output.stride(1),
      {1.0f, 0.0f}, kHeads};
  Gemm operation;
  const cutlass::Status status = operation(arguments, nullptr, stream);
  TORCH_CHECK(status == cutlass::Status::kSuccess,
              "CUTLASS flow QK failed: ", cutlassGetStatusString(status));
}

template <typename Gemm>
void launch_flow_o(
    const torch::Tensor& input, const torch::Tensor& weight,
    torch::Tensor& output, cudaStream_t stream) {
  constexpr int kRows = 10;
  constexpr int kColumns = 1024;
  constexpr int kWidth = 2048;
  const auto* a = reinterpret_cast<const Element*>(input.data_ptr());
  const auto* b = reinterpret_cast<const Element*>(weight.data_ptr());
  auto* d = reinterpret_cast<Element*>(output.data_ptr());
  typename Gemm::Arguments arguments{
      {kRows, kColumns, kWidth},
      {a, kWidth},
      {b, kWidth},
      {d, kColumns},
      {d, kColumns},
      {1.0f, 0.0f}};
  Gemm operation;
  const cutlass::Status status = operation(arguments, nullptr, stream);
  TORCH_CHECK(status == cutlass::Status::kSuccess,
              "CUTLASS fixed Flow O failed: ", cutlassGetStatusString(status));
}

template <typename Gemm>
void launch_flow_down(
    const torch::Tensor& input, const torch::Tensor& weight,
    torch::Tensor& output, cudaStream_t stream) {
  constexpr int kRows = 10;
  constexpr int kColumns = 1024;
  constexpr int kWidth = 4096;
  const auto* a = reinterpret_cast<const Element*>(input.data_ptr());
  const auto* b = reinterpret_cast<const Element*>(weight.data_ptr());
  auto* d = reinterpret_cast<Element*>(output.data_ptr());
  typename Gemm::Arguments arguments{
      {kRows, kColumns, kWidth},
      {a, kWidth},
      {b, kWidth},
      {d, kColumns},
      {d, kColumns},
      {1.0f, 0.0f}};
  Gemm operation;
  const cutlass::Status status = operation(arguments, nullptr, stream);
  TORCH_CHECK(status == cutlass::Status::kSuccess,
              "CUTLASS fixed Flow Down failed: ",
              cutlassGetStatusString(status));
}


template <typename Gemm>
void launch_flow_kv(
    const torch::Tensor& input, const torch::Tensor& weight,
    torch::Tensor& output, cudaStream_t stream) {
  constexpr int kRows = 10;
  constexpr int kColumns = 512;
  constexpr int kWidth = 1024;
  const auto* a = reinterpret_cast<const Element*>(input.data_ptr());
  const auto* b = reinterpret_cast<const Element*>(weight.data_ptr());
  auto* d = reinterpret_cast<Element*>(output.data_ptr());
  typename Gemm::Arguments arguments{
      {kRows, kColumns, kWidth},
      {a, kWidth},
      {b, kWidth},
      {d, kColumns},
      {d, kColumns},
      {1.0f, 0.0f}};
  Gemm operation;
  const cutlass::Status status = operation(arguments, nullptr, stream);
  TORCH_CHECK(status == cutlass::Status::kSuccess,
              "CUTLASS fixed Flow KV failed: ", cutlassGetStatusString(status));
}

template <typename Gemm>
void launch_flow_q(
    const torch::Tensor& input, const torch::Tensor& weight,
    torch::Tensor& output, cudaStream_t stream) {
  constexpr int kRows = 10;
  constexpr int kColumns = 2048;
  constexpr int kWidth = 1024;
  const auto* a = reinterpret_cast<const Element*>(input.data_ptr());
  const auto* b = reinterpret_cast<const Element*>(weight.data_ptr());
  auto* d = reinterpret_cast<Element*>(output.data_ptr());
  typename Gemm::Arguments arguments{
      {kRows, kColumns, kWidth},
      {a, kWidth},
      {b, kWidth},
      {d, kColumns},
      {d, kColumns},
      {1.0f, 0.0f}};
  Gemm operation;
  const cutlass::Status status = operation(arguments, nullptr, stream);
  TORCH_CHECK(status == cutlass::Status::kSuccess,
              "CUTLASS fixed Flow Q failed: ", cutlassGetStatusString(status));
}


template <typename Gemm>
void launch_flow_projection_splitk(
    const torch::Tensor& input, const torch::Tensor& weight,
    torch::Tensor& workspace, torch::Tensor& output, int split_count,
    cudaStream_t stream) {
  const int rows = static_cast<int>(input.size(0));
  const int width = static_cast<int>(input.size(1));
  const int columns = static_cast<int>(weight.size(0));
  const auto* a = reinterpret_cast<const Element*>(input.data_ptr());
  const auto* b = reinterpret_cast<const Element*>(weight.data_ptr());
  auto* d = reinterpret_cast<Element*>(output.data_ptr());
  typename Gemm::Arguments arguments{
      {rows, columns, width},
      {a, width},
      {b, width},
      {d, columns},
      {d, columns},
      {1.0f, 0.0f},
      split_count};
  const std::size_t required = Gemm::get_workspace_size(arguments);
  TORCH_CHECK(workspace.nbytes() >= required,
              "Flow projection split-K workspace too small: need ", required,
              " bytes, got ", workspace.nbytes());
  Gemm operation;
  const cutlass::Status implementable = operation.can_implement(arguments);
  TORCH_CHECK(implementable == cutlass::Status::kSuccess,
              "CUTLASS Flow projection split-K cannot implement shape: ",
              cutlassGetStatusString(implementable));
  const cutlass::Status initialized =
      operation.initialize(arguments, workspace.data_ptr());
  TORCH_CHECK(initialized == cutlass::Status::kSuccess,
              "CUTLASS Flow projection split-K initialize failed: ",
              cutlassGetStatusString(initialized));
  const cutlass::Status launched = operation(stream);
  TORCH_CHECK(launched == cutlass::Status::kSuccess,
              "CUTLASS Flow projection split-K launch failed: ",
              cutlassGetStatusString(launched));
}

template <typename Gemm>
void launch_flat_gqa(
    const torch::Tensor& query, const torch::Tensor& key,
    torch::Tensor& output, int keys, cudaStream_t stream) {
  constexpr int kQueries = 10;
  constexpr int kWidth = 256;
  constexpr int kHeads = 8;
  const auto* a = reinterpret_cast<const Element*>(query.data_ptr());
  const auto* b = reinterpret_cast<const Element*>(key.data_ptr());
  auto* d = reinterpret_cast<Element*>(output.data_ptr());
  typename Gemm::Arguments arguments{
      {kHeads * kQueries, keys, kWidth},
      {a, kWidth},
      {b, kWidth},
      {d, keys},
      {d, keys},
      {1.0f, 0.0f}};
  Gemm operation;
  const cutlass::Status status = operation(arguments, nullptr, stream);
  TORCH_CHECK(status == cutlass::Status::kSuccess,
              "CUTLASS flat-GQA flow QK failed: ",
              cutlassGetStatusString(status));
}

void launch_static_masked_flat_gqa(
    const torch::Tensor& query, const torch::Tensor& key,
    torch::Tensor& output, cudaStream_t stream) {
  constexpr int kWidth = 256;
  constexpr int kRows = 8 * 10;
  constexpr int kKeys = 978;
  using BaseKernel = typename V8::GemmKernel;
  using Kernel = StaticMaskedFlowQkGemm<BaseKernel>;
  using Swizzle = typename V8::ThreadblockSwizzle;
  const auto* a = reinterpret_cast<const Element*>(query.data_ptr());
  const auto* b = reinterpret_cast<const Element*>(key.data_ptr());
  auto* d = reinterpret_cast<Element*>(output.data_ptr());
  typename V8::Arguments arguments{
      {kRows, kKeys, kWidth},
      {a, kWidth},
      {b, kWidth},
      {d, kKeys},
      {d, kKeys},
      {1.0f, 0.0f}};
  Swizzle swizzle;
  const auto tiled_shape = swizzle.get_tiled_shape(
      arguments.problem_size,
      {V8::ThreadblockShape::kM,
       V8::ThreadblockShape::kN,
       V8::ThreadblockShape::kK},
      arguments.split_k_slices);
  typename Kernel::Params params{
      arguments.problem_size,
      tiled_shape,
      arguments.ref_A.non_const_ref(),
      arguments.ref_B.non_const_ref(),
      arguments.ref_C.non_const_ref(),
      arguments.ref_D,
      arguments.epilogue,
      nullptr,
      arguments.gather_A_indices,
      arguments.gather_B_indices,
      arguments.scatter_D_indices};
  const dim3 grid = swizzle.get_grid_shape(tiled_shape);
  const dim3 block(Kernel::kThreadCount, 1, 1);
  const int smem_size =
      static_cast<int>(sizeof(typename Kernel::SharedStorage));
  if (smem_size >= (48 << 10)) {
    const cudaError_t attribute = cudaFuncSetAttribute(
        cutlass::Kernel<Kernel>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        smem_size);
    TORCH_CHECK(attribute == cudaSuccess,
                "static-masked QK shared-memory attribute failed: ",
                cudaGetErrorString(attribute));
  }
  cutlass::arch::synclog_setup();
  cutlass::Kernel<Kernel><<<grid, block, smem_size, stream>>>(params);
}

template <typename Gemm>
void launch_av(
    const torch::Tensor& probabilities, const torch::Tensor& value,
    torch::Tensor& output, int keys, cudaStream_t stream) {
  constexpr int kQueries = 10;
  constexpr int kWidth = 256;
  constexpr int kHeads = 8;
  const auto* a = reinterpret_cast<const Element*>(probabilities.data_ptr());
  const auto* b = reinterpret_cast<const Element*>(value.data_ptr());
  auto* d = reinterpret_cast<Element*>(output.data_ptr());
  constexpr std::int64_t kOutputLeadingDimension = kHeads * kWidth;
  constexpr std::int64_t kOutputBatchStride = kWidth;
  typename Gemm::Arguments arguments{
      {kQueries, kWidth, keys},
      {a, keys}, probabilities.stride(1),
      {b, kWidth}, value.stride(1),
      {d, kOutputLeadingDimension}, kOutputBatchStride,
      {d, kOutputLeadingDimension}, kOutputBatchStride,
      {1.0f, 0.0f}, kHeads};
  Gemm operation;
  const cutlass::Status status = operation(arguments, nullptr, stream);
  TORCH_CHECK(status == cutlass::Status::kSuccess,
              "CUTLASS flow AV failed: ", cutlassGetStatusString(status));
}

template <typename BaseGemm>
void launch_static_zero_sparse_av(
    const torch::Tensor& probabilities,
    const torch::Tensor& value,
    torch::Tensor& output,
    cudaStream_t stream) {
  constexpr int kQueries = 10;
  constexpr int kWidth = 256;
  constexpr int kHeads = 8;
  constexpr int kKeys = 978;
  using BaseKernel = typename BaseGemm::GemmKernel;
  using SparseKernel = StaticZeroAvGemmBatched<BaseKernel>;
  using Swizzle = typename BaseGemm::ThreadblockSwizzle;
  const auto* a = reinterpret_cast<const Element*>(
      probabilities.data_ptr());
  const auto* b = reinterpret_cast<const Element*>(value.data_ptr());
  auto* d = reinterpret_cast<Element*>(output.data_ptr());
  typename BaseGemm::Arguments arguments{
      {kQueries, kWidth, kKeys},
      {a, kKeys}, probabilities.stride(1),
      {b, kWidth}, value.stride(1),
      {d, kHeads * kWidth}, kWidth,
      {d, kHeads * kWidth}, kWidth,
      {1.0f, 0.0f}, kHeads};
  Swizzle swizzle;
  const auto tiled_shape = swizzle.get_tiled_shape(
      arguments.problem_size,
      {BaseGemm::ThreadblockShape::kM,
       BaseGemm::ThreadblockShape::kN,
       BaseGemm::ThreadblockShape::kK},
      arguments.batch_count);
  typename SparseKernel::Params params{
      arguments.problem_size,
      tiled_shape,
      arguments.ref_A.non_const_ref(),
      arguments.stride_A,
      arguments.ref_B.non_const_ref(),
      arguments.stride_B,
      arguments.ref_C.non_const_ref(),
      arguments.stride_C,
      arguments.ref_D,
      arguments.stride_D,
      arguments.epilogue,
      arguments.batch_count};
  const dim3 grid = swizzle.get_grid_shape(tiled_shape);
  const dim3 block(SparseKernel::kThreadCount, 1, 1);
  const int smem_size =
      static_cast<int>(sizeof(typename SparseKernel::SharedStorage));
  if (smem_size >= (48 << 10)) {
    const cudaError_t attribute = cudaFuncSetAttribute(
        cutlass::Kernel<SparseKernel>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        smem_size);
    TORCH_CHECK(attribute == cudaSuccess,
                "static-zero AV shared-memory attribute failed: ",
                cudaGetErrorString(attribute));
  }
  cutlass::arch::synclog_setup();
  cutlass::Kernel<SparseKernel>
      <<<grid, block, smem_size, stream>>>(params);
}

void launch_segmented_active_av(
    const torch::Tensor& probabilities,
    const torch::Tensor& value,
    torch::Tensor& output,
    cudaStream_t stream) {
  constexpr int kQueries = 10;
  constexpr int kWidth = 256;
  constexpr int kHeads = 8;
  constexpr int kKeys = 978;
  using BaseKernel = typename AV0::GemmKernel;
  using SegmentedKernel = SegmentedActiveAvGemmBatched<BaseKernel>;
  using Swizzle = typename AV0::ThreadblockSwizzle;
  const auto* a = reinterpret_cast<const Element*>(
      probabilities.data_ptr());
  const auto* b = reinterpret_cast<const Element*>(value.data_ptr());
  auto* d = reinterpret_cast<Element*>(output.data_ptr());
  typename AV0::Arguments arguments{
      {kQueries, kWidth, kKeys},
      {a, kKeys}, probabilities.stride(1),
      {b, kWidth}, value.stride(1),
      {d, kHeads * kWidth}, kWidth,
      {d, kHeads * kWidth}, kWidth,
      {1.0f, 0.0f}, kHeads};
  Swizzle swizzle;
  const auto tiled_shape = swizzle.get_tiled_shape(
      arguments.problem_size,
      {AV0::ThreadblockShape::kM,
       AV0::ThreadblockShape::kN,
       AV0::ThreadblockShape::kK},
      arguments.batch_count);
  typename SegmentedKernel::Params params{
      arguments.problem_size,
      tiled_shape,
      arguments.ref_A.non_const_ref(),
      arguments.stride_A,
      arguments.ref_B.non_const_ref(),
      arguments.stride_B,
      arguments.ref_C.non_const_ref(),
      arguments.stride_C,
      arguments.ref_D,
      arguments.stride_D,
      arguments.epilogue,
      arguments.batch_count};
  const dim3 grid = swizzle.get_grid_shape(tiled_shape);
  const dim3 block(SegmentedKernel::kThreadCount, 1, 1);
  const int smem_size =
      static_cast<int>(sizeof(typename SegmentedKernel::SharedStorage));
  if (smem_size >= (48 << 10)) {
    const cudaError_t attribute = cudaFuncSetAttribute(
        cutlass::Kernel<SegmentedKernel>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        smem_size);
    TORCH_CHECK(
        attribute == cudaSuccess,
        "segmented active AV shared-memory attribute failed: ",
        cudaGetErrorString(attribute));
  }
  cutlass::arch::synclog_setup();
  cutlass::Kernel<SegmentedKernel>
      <<<grid, block, smem_size, stream>>>(params);
}

template <typename Gemm>
void launch_compact_broadcast_av(
    const torch::Tensor& compact_probabilities,
    const torch::Tensor& compact_value,
    torch::Tensor& output,
    cudaStream_t stream) {
  constexpr int kQueries = 10;
  constexpr int kWidth = 256;
  constexpr int kHeads = 8;
  const int kKeys = static_cast<int>(compact_probabilities.size(3));
  const auto* a = reinterpret_cast<const Element*>(
      compact_probabilities.data_ptr());
  const auto* b = reinterpret_cast<const Element*>(
      compact_value.data_ptr());
  auto* d = reinterpret_cast<Element*>(output.data_ptr());
  constexpr std::int64_t kOutputLeadingDimension = kHeads * kWidth;
  constexpr std::int64_t kOutputBatchStride = kWidth;
  typename Gemm::Arguments arguments{
      {kQueries, kWidth, kKeys},
      {a, kKeys}, std::int64_t(kQueries) * kKeys,
      {b, kWidth}, 0,
      {d, kOutputLeadingDimension}, kOutputBatchStride,
      {d, kOutputLeadingDimension}, kOutputBatchStride,
      {1.0f, 0.0f}, kHeads};
  Gemm operation;
  const cutlass::Status status = operation(arguments, nullptr, stream);
  TORCH_CHECK(
      status == cutlass::Status::kSuccess,
      "CUTLASS compact broadcast flow AV failed: ",
      cutlassGetStatusString(status));
}

template <typename Gemm>
void launch_flat_gqa_av(
    const torch::Tensor& probabilities, const torch::Tensor& value,
    torch::Tensor& output, int keys, cudaStream_t stream) {
  constexpr int kQueries = 10;
  constexpr int kWidth = 256;
  constexpr int kHeads = 8;
  const auto* a =
      reinterpret_cast<const Element*>(probabilities.data_ptr());
  const auto* b = reinterpret_cast<const Element*>(value.data_ptr());
  auto* d = reinterpret_cast<Element*>(output.data_ptr());
  typename Gemm::Arguments arguments{
      {kHeads * kQueries, kWidth, keys},
      {a, keys},
      {b, kWidth},
      {d, kWidth},
      {d, kWidth},
      {1.0f, 0.0f}};
  Gemm operation;
  const cutlass::Status status = operation(arguments, nullptr, stream);
  TORCH_CHECK(status == cutlass::Status::kSuccess,
              "CUTLASS flat-GQA flow AV failed: ",
              cutlassGetStatusString(status));
}

void launch_paired_gqa_av(
    const torch::Tensor& probabilities, const torch::Tensor& value,
    torch::Tensor& output, int keys, cudaStream_t stream) {
  constexpr int kQueries = 10;
  constexpr int kWidth = 256;
  constexpr int kHeads = 8;
  constexpr int kHeadsPerBatch = 2;
  constexpr int kBatchCount = kHeads / kHeadsPerBatch;
  using Kernel = FlowPairedGqaAVKernel;
  using Swizzle = typename Kernel::ThreadblockSwizzle;
  const auto* a =
      reinterpret_cast<const Element*>(probabilities.data_ptr());
  const auto* b = reinterpret_cast<const Element*>(value.data_ptr());
  auto* d = reinterpret_cast<Element*>(output.data_ptr());
  const cutlass::gemm::GemmCoord problem{
      kHeadsPerBatch * kQueries, kWidth, keys};
  Swizzle swizzle;
  const auto tiled_shape = swizzle.get_tiled_shape(
      problem,
      {Kernel::Mma::Shape::kM,
       Kernel::Mma::Shape::kN,
       Kernel::Mma::Shape::kK},
      kBatchCount);
  typename Kernel::Params params{
      problem,
      tiled_shape,
      {const_cast<Element*>(a), keys},
      std::int64_t(kHeadsPerBatch * kQueries) * keys,
      {const_cast<Element*>(b), kWidth},
      0,
      {d, kWidth},
      std::int64_t(kHeadsPerBatch) * kWidth,
      {d, kWidth},
      std::int64_t(kHeadsPerBatch) * kWidth,
      {1.0f, 0.0f},
      kBatchCount};
  const dim3 grid = swizzle.get_grid_shape(tiled_shape);
  const dim3 block(Kernel::kThreadCount, 1, 1);
  const int smem_size =
      static_cast<int>(sizeof(typename Kernel::SharedStorage));
  if (smem_size >= (48 << 10)) {
    const cudaError_t attribute = cudaFuncSetAttribute(
        cutlass::Kernel<Kernel>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        smem_size);
    TORCH_CHECK(attribute == cudaSuccess,
                "paired-GQA AV shared-memory attribute failed: ",
                cudaGetErrorString(attribute));
  }
  cutlass::arch::synclog_setup();
  cutlass::Kernel<Kernel><<<grid, block, smem_size, stream>>>(params);
}

void launch_compact_active_tile_variant(
    const torch::Tensor& compact_probabilities,
    const torch::Tensor& compact_value,
    torch::Tensor& output,
    std::int64_t variant,
    cudaStream_t stream) {
  const int kKeys = static_cast<int>(compact_probabilities.size(3));
  switch (variant) {
    case 0:
      launch_compact_broadcast_av<AV0>(
          compact_probabilities, compact_value, output, stream);
      break;
    case 1:
      launch_compact_broadcast_av<AV1>(
          compact_probabilities, compact_value, output, stream);
      break;
    case 5:
      launch_compact_broadcast_av<AV5>(
          compact_probabilities, compact_value, output, stream);
      break;
    case 8:
      launch_flat_gqa_av<AV8>(
          compact_probabilities, compact_value, output, kKeys, stream);
      break;
    case 9:
      launch_flat_gqa_av<AV9>(
          compact_probabilities, compact_value, output, kKeys, stream);
      break;
    case 10:
      launch_flat_gqa_av<AV10>(
          compact_probabilities, compact_value, output, kKeys, stream);
      break;
    case 11:
      launch_flat_gqa_av<AV11>(
          compact_probabilities, compact_value, output, kKeys, stream);
      break;
    case 12:
      launch_flat_gqa_av<AV12>(
          compact_probabilities, compact_value, output, kKeys, stream);
      break;
    case 13:
      launch_flat_gqa_av<AV13>(
          compact_probabilities, compact_value, output, kKeys, stream);
      break;
    case 14:
      launch_flat_gqa_av<AV14>(
          compact_probabilities, compact_value, output, kKeys, stream);
      break;
    case 15:
      launch_flat_gqa_av<AV15>(
          compact_probabilities, compact_value, output, kKeys, stream);
      break;
    case 16:
      launch_compact_broadcast_av<AV16>(
          compact_probabilities, compact_value, output, stream);
      break;
    case 17:
      launch_compact_broadcast_av<AV17>(
          compact_probabilities, compact_value, output, stream);
      break;
    case 18:
      launch_compact_broadcast_av<AV18>(
          compact_probabilities, compact_value, output, stream);
      break;
    case 19:
      launch_compact_broadcast_av<AV19>(
          compact_probabilities, compact_value, output, stream);
      break;
    case 20:
      launch_compact_broadcast_av<AV20>(
          compact_probabilities, compact_value, output, stream);
      break;
    case 21:
      launch_compact_broadcast_av<AV21>(
          compact_probabilities, compact_value, output, stream);
      break;
    case 22:
      launch_flat_gqa_av<AV22>(
          compact_probabilities, compact_value, output, kKeys, stream);
      break;
    case 23:
      launch_flat_gqa_av<AV23>(
          compact_probabilities, compact_value, output, kKeys, stream);
      break;
    case 24:
      launch_flat_gqa_av<AV24>(
          compact_probabilities, compact_value, output, kKeys, stream);
      break;
    case 25:
      launch_flat_gqa_av<AV25>(
          compact_probabilities, compact_value, output, kKeys, stream);
      break;
    case 26:
      launch_paired_gqa_av(
          compact_probabilities, compact_value, output, kKeys, stream);
      break;
    default:
      TORCH_CHECK(false, "unsupported compact flow AV variant: ", variant);
  }
}

void launch_flat_gqa_gather_av(
    const torch::Tensor& compact_probabilities,
    const torch::Tensor& value,
    const torch::Tensor& gather_indices,
    torch::Tensor& output,
    cudaStream_t stream) {
  constexpr int kQueries = 10;
  constexpr int kWidth = 256;
  constexpr int kHeads = 8;
  constexpr int kCompactKeys = 576;
  const auto* a =
      reinterpret_cast<const Element*>(compact_probabilities.data_ptr());
  const auto* b = reinterpret_cast<const Element*>(value.data_ptr());
  auto* d = reinterpret_cast<Element*>(output.data_ptr());
  FlowFlatGqaGatherAV::Arguments arguments{
      {kHeads * kQueries, kWidth, kCompactKeys},
      {a, kCompactKeys},
      {b, kWidth},
      {d, kWidth},
      {d, kWidth},
      {1.0f, 0.0f},
      1,
      nullptr,
      gather_indices.data_ptr<int>(),
      nullptr};
  FlowFlatGqaGatherAV operation;
  const cutlass::Status status = operation(arguments, nullptr, stream);
  TORCH_CHECK(status == cutlass::Status::kSuccess,
              "CUTLASS gathered flow AV failed: ",
              cutlassGetStatusString(status));
}

}  // namespace

void cutlass_flow_qk_bf16_variant_out_cuda(
    torch::Tensor query, torch::Tensor key, torch::Tensor output,
    std::int64_t variant) {
  TORCH_CHECK(query.is_cuda() && key.is_cuda() && output.is_cuda(),
              "flow QK tensors must be CUDA");
  TORCH_CHECK(query.scalar_type() == torch::kBFloat16 &&
                  key.scalar_type() == torch::kBFloat16 &&
                  output.scalar_type() == torch::kBFloat16,
              "flow QK tensors must be BF16");
  TORCH_CHECK(query.dim() == 4 && key.dim() == 4 && output.dim() == 4 &&
                  query.size(0) == 1 && query.size(1) == 8 &&
                  query.size(2) == 10 && query.size(3) == 256 &&
                  key.size(0) == 1 && key.size(1) == 8 &&
                  (key.size(2) == 554 || key.size(2) == 562 ||
                   key.size(2) == 576 || key.size(2) == 626 ||
                   key.size(2) == 978) &&
                  key.size(3) == 256 &&
                  output.size(0) == 1 && output.size(1) == 8 &&
                  output.size(2) == 10 &&
                  output.size(3) == key.size(2),
              "flow QK tournament supports only [1,8,10,256] x "
              "[1,8,K,256], K=554/562/576/626/978");
  TORCH_CHECK(query.is_contiguous() && output.is_contiguous() &&
                  key.stride(3) == 1 && key.stride(2) == 256 &&
                  (key.stride(1) == 0 ||
                   key.stride(1) == key.size(2) * 256),
              "flow QK tensor strides are unsupported");
  TORCH_CHECK(query.device() == key.device() && query.device() == output.device(),
              "flow QK tensors must share one device");
  c10::cuda::CUDAGuard guard(query.device());
  const auto stream = c10::cuda::getCurrentCUDAStream(query.get_device());
  const int keys = static_cast<int>(key.size(2));
  switch (variant) {
    case 0: launch<V0>(query, key, output, keys, stream); break;
    case 1: launch<V1>(query, key, output, keys, stream); break;
    case 2: launch<V2>(query, key, output, keys, stream); break;
    case 5: launch<V5>(query, key, output, keys, stream); break;
    case 8:
      TORCH_CHECK(key.stride(1) == 0,
                  "flat-GQA flow QK requires broadcast KV heads");
      launch_flat_gqa<V8>(query, key, output, keys, stream);
      break;
    case 9:
      TORCH_CHECK(key.stride(1) == 0,
                  "flat-GQA flow QK requires broadcast KV heads");
      launch_flat_gqa<V9>(query, key, output, keys, stream);
      break;
    case 10:
      TORCH_CHECK(key.stride(1) == 0,
                  "flat-GQA flow QK requires broadcast KV heads");
      launch_flat_gqa<V10>(query, key, output, keys, stream);
      break;
    case 11:
      TORCH_CHECK(keys == 978 && key.stride(1) == 0,
                  "static-masked Flow QK requires broadcast K978");
      launch_static_masked_flat_gqa(query, key, output, stream);
      break;
    default: TORCH_CHECK(false, "unsupported flow QK variant: ", variant);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void cutlass_flow_o_bf16_variant_out_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor output,
    std::int64_t variant) {
  TORCH_CHECK(input.is_cuda() && weight.is_cuda() && output.is_cuda(),
              "Flow O tensors must be CUDA");
  TORCH_CHECK(input.scalar_type() == torch::kBFloat16 &&
                  weight.scalar_type() == torch::kBFloat16 &&
                  output.scalar_type() == torch::kBFloat16,
              "Flow O tensors must be BF16");
  TORCH_CHECK(input.sizes() == torch::IntArrayRef({10, 2048}) &&
                  weight.sizes() == torch::IntArrayRef({1024, 2048}) &&
                  output.sizes() == torch::IntArrayRef({10, 1024}),
              "Flow O supports only M10 N1024 K2048");
  TORCH_CHECK(input.is_contiguous() && weight.is_contiguous() &&
                  output.is_contiguous(),
              "Flow O tensors must be contiguous");
  TORCH_CHECK(input.device() == weight.device() &&
                  input.device() == output.device(),
              "Flow O tensors must share one device");
  c10::cuda::CUDAGuard guard(input.device());
  const auto stream = c10::cuda::getCurrentCUDAStream(input.get_device());
  switch (variant) {
    case 0: launch_flow_o<FlowO0>(input, weight, output, stream); break;
    case 1: launch_flow_o<FlowO1>(input, weight, output, stream); break;
    case 2: launch_flow_o<FlowO2>(input, weight, output, stream); break;
    case 3: launch_flow_o<FlowO3>(input, weight, output, stream); break;
    case 4: launch_flow_o<FlowO4>(input, weight, output, stream); break;
    case 5: launch_flow_o<FlowO5>(input, weight, output, stream); break;
    default: TORCH_CHECK(false, "unsupported Flow O variant: ", variant);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void cutlass_flow_down_bf16_variant_out_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor output,
    std::int64_t variant) {
  TORCH_CHECK(input.is_cuda() && weight.is_cuda() && output.is_cuda(),
              "Flow Down tensors must be CUDA");
  TORCH_CHECK(input.scalar_type() == torch::kBFloat16 &&
                  weight.scalar_type() == torch::kBFloat16 &&
                  output.scalar_type() == torch::kBFloat16,
              "Flow Down tensors must be BF16");
  TORCH_CHECK(input.sizes() == torch::IntArrayRef({10, 4096}) &&
                  weight.sizes() == torch::IntArrayRef({1024, 4096}) &&
                  output.sizes() == torch::IntArrayRef({10, 1024}),
              "Flow Down supports only M10 N1024 K4096");
  TORCH_CHECK(input.is_contiguous() && weight.is_contiguous() &&
                  output.is_contiguous(),
              "Flow Down tensors must be contiguous");
  TORCH_CHECK(input.device() == weight.device() &&
                  input.device() == output.device(),
              "Flow Down tensors must share one device");
  c10::cuda::CUDAGuard guard(input.device());
  const auto stream = c10::cuda::getCurrentCUDAStream(input.get_device());
  switch (variant) {
    case 0: launch_flow_down<FlowDown0>(input, weight, output, stream); break;
    case 1: launch_flow_down<FlowDown1>(input, weight, output, stream); break;
    case 2: launch_flow_down<FlowDown2>(input, weight, output, stream); break;
    case 3: launch_flow_down<FlowDown3>(input, weight, output, stream); break;
    case 4: launch_flow_down<FlowDown4>(input, weight, output, stream); break;
    case 5: launch_flow_down<FlowDown5>(input, weight, output, stream); break;
    case 6: launch_flow_down<FlowDown6>(input, weight, output, stream); break;
    case 7: launch_flow_down<FlowDown7>(input, weight, output, stream); break;
    case 8: launch_flow_down<FlowDown8>(input, weight, output, stream); break;
    case 9: launch_flow_down<FlowDown9>(input, weight, output, stream); break;
    case 10: launch_flow_down<FlowDown10>(input, weight, output, stream); break;
    case 11: launch_flow_down<FlowDown11>(input, weight, output, stream); break;
    default: TORCH_CHECK(false, "unsupported Flow Down variant: ", variant);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void cutlass_flow_kv_bf16_variant_out_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor output,
    std::int64_t variant) {
  TORCH_CHECK(input.is_cuda() && weight.is_cuda() && output.is_cuda(),
              "Flow KV tensors must be CUDA");
  TORCH_CHECK(input.scalar_type() == torch::kBFloat16 &&
                  weight.scalar_type() == torch::kBFloat16 &&
                  output.scalar_type() == torch::kBFloat16,
              "Flow KV tensors must be BF16");
  TORCH_CHECK(input.sizes() == torch::IntArrayRef({10, 1024}) &&
                  weight.sizes() == torch::IntArrayRef({512, 1024}) &&
                  output.sizes() == torch::IntArrayRef({10, 512}),
              "Flow KV supports only M10 N512 K1024");
  TORCH_CHECK(input.is_contiguous() && weight.is_contiguous() &&
                  output.is_contiguous(),
              "Flow KV tensors must be contiguous");
  TORCH_CHECK(input.device() == weight.device() &&
                  input.device() == output.device(),
              "Flow KV tensors must share one device");
  c10::cuda::CUDAGuard guard(input.device());
  const auto stream = c10::cuda::getCurrentCUDAStream(input.get_device());
  switch (variant) {
    case 0: launch_flow_kv<FlowKV0>(input, weight, output, stream); break;
    case 1: launch_flow_kv<FlowKV1>(input, weight, output, stream); break;
    case 2: launch_flow_kv<FlowKV2>(input, weight, output, stream); break;
    case 3: launch_flow_kv<FlowKV3>(input, weight, output, stream); break;
    case 4: launch_flow_kv<FlowKV4>(input, weight, output, stream); break;
    case 5: launch_flow_kv<FlowKV5>(input, weight, output, stream); break;
    default: TORCH_CHECK(false, "unsupported Flow KV variant: ", variant);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void cutlass_flow_q_bf16_variant_out_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor output,
    std::int64_t variant) {
  TORCH_CHECK(input.is_cuda() && weight.is_cuda() && output.is_cuda(),
              "Flow Q tensors must be CUDA");
  TORCH_CHECK(input.scalar_type() == torch::kBFloat16 &&
                  weight.scalar_type() == torch::kBFloat16 &&
                  output.scalar_type() == torch::kBFloat16,
              "Flow Q tensors must be BF16");
  TORCH_CHECK(input.sizes() == torch::IntArrayRef({10, 1024}) &&
                  weight.sizes() == torch::IntArrayRef({2048, 1024}) &&
                  output.sizes() == torch::IntArrayRef({10, 2048}),
              "Flow Q supports only M10 N2048 K1024");
  TORCH_CHECK(input.is_contiguous() && weight.is_contiguous() &&
                  output.is_contiguous(),
              "Flow Q tensors must be contiguous");
  TORCH_CHECK(input.device() == weight.device() &&
                  input.device() == output.device(),
              "Flow Q tensors must share one device");
  c10::cuda::CUDAGuard guard(input.device());
  const auto stream = c10::cuda::getCurrentCUDAStream(input.get_device());
  switch (variant) {
    case 0: launch_flow_q<FlowQ0>(input, weight, output, stream); break;
    case 1: launch_flow_q<FlowQ1>(input, weight, output, stream); break;
    case 2: launch_flow_q<FlowQ2>(input, weight, output, stream); break;
    case 3: launch_flow_q<FlowQ3>(input, weight, output, stream); break;
    case 4: launch_flow_q<FlowQ4>(input, weight, output, stream); break;
    case 5: launch_flow_q<FlowQ5>(input, weight, output, stream); break;
    case 6: launch_flow_q<FlowQ6>(input, weight, output, stream); break;
    case 7: launch_flow_q<FlowQ7>(input, weight, output, stream); break;
    case 8: launch_flow_q<FlowQ8>(input, weight, output, stream); break;
    default: TORCH_CHECK(false, "unsupported Flow Q variant: ", variant);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void cutlass_flow_projection_bf16_splitk_variant_out_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor workspace,
    torch::Tensor output, std::int64_t split_count, std::int64_t variant) {
  TORCH_CHECK(input.is_cuda() && weight.is_cuda() && workspace.is_cuda() &&
                  output.is_cuda(),
              "Flow projection split-K tensors must be CUDA");
  TORCH_CHECK(input.scalar_type() == torch::kBFloat16 &&
                  weight.scalar_type() == torch::kBFloat16 &&
                  output.scalar_type() == torch::kBFloat16 &&
                  workspace.scalar_type() == torch::kUInt8,
              "Flow projection split-K requires BF16 operands/output and "
              "a uint8 workspace");
  TORCH_CHECK(input.sizes() == torch::IntArrayRef({10, 1024}) &&
                  weight.dim() == 2 && weight.size(1) == 1024 &&
                  (weight.size(0) == 512 || weight.size(0) == 2048) &&
                  output.sizes() ==
                      torch::IntArrayRef({10, weight.size(0)}),
              "Flow projection split-K supports M10 K1024 N512/N2048");
  TORCH_CHECK(input.is_contiguous() && weight.is_contiguous() &&
                  workspace.is_contiguous() && output.is_contiguous(),
              "Flow projection split-K tensors must be contiguous");
  TORCH_CHECK(input.device() == weight.device() &&
                  input.device() == workspace.device() &&
                  input.device() == output.device(),
              "Flow projection split-K tensors must share one device");
  TORCH_CHECK(split_count == 2 || split_count == 4,
              "Flow projection split-K count must be 2 or 4");
  TORCH_CHECK(variant >= 0 && variant <= 6,
              "Flow projection split-K variant must be in [0,6]");
  c10::cuda::CUDAGuard guard(input.device());
  const auto stream = c10::cuda::getCurrentCUDAStream(input.get_device());
  switch (variant) {
    case 0:
      launch_flow_projection_splitk<FlowProjectionSplitK0>(
          input, weight, workspace, output, split_count, stream);
      break;
    case 1:
      launch_flow_projection_splitk<FlowProjectionSplitK1>(
          input, weight, workspace, output, split_count, stream);
      break;
    case 2:
      launch_flow_projection_splitk<FlowProjectionSplitK2>(
          input, weight, workspace, output, split_count, stream);
      break;
    case 3:
      launch_flow_projection_splitk<FlowProjectionSplitK3>(
          input, weight, workspace, output, split_count, stream);
      break;
    case 4:
      launch_flow_projection_splitk<FlowProjectionSplitK4>(
          input, weight, workspace, output, split_count, stream);
      break;
    case 5:
      launch_flow_projection_splitk<FlowProjectionSplitK5>(
          input, weight, workspace, output, split_count, stream);
      break;
    case 6:
      launch_flow_projection_splitk<FlowProjectionSplitK6>(
          input, weight, workspace, output, split_count, stream);
      break;
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void cutlass_flow_qk_softmax_exact_cooperative_bf16_out_cuda(
    torch::Tensor query, torch::Tensor key, torch::Tensor mask,
    double scaling, torch::Tensor scores, torch::Tensor probabilities) {
  TORCH_CHECK(
      query.is_cuda() && key.is_cuda() && mask.is_cuda() &&
          scores.is_cuda() && probabilities.is_cuda(),
      "cooperative QK-softmax tensors must be CUDA");
  TORCH_CHECK(
      query.scalar_type() == torch::kBFloat16 &&
          key.scalar_type() == torch::kBFloat16 &&
          mask.scalar_type() == torch::kFloat32 &&
          scores.scalar_type() == torch::kBFloat16 &&
          probabilities.scalar_type() == torch::kBFloat16,
      "cooperative QK-softmax requires BF16 query/key/scores/output and FP32 mask");
  TORCH_CHECK(
      query.sizes() == torch::IntArrayRef({1, 8, 10, 256}) &&
          key.dim() == 4 && key.size(0) == 1 && key.size(1) == 8 &&
          key.size(2) == 978 && key.size(3) == 256 &&
          scores.sizes() == torch::IntArrayRef({1, 8, 10, 978}) &&
          probabilities.sizes() == scores.sizes(),
      "cooperative QK-softmax supports only pi0.5 Flow K=978");
  TORCH_CHECK(
      query.is_contiguous() && scores.is_contiguous() &&
          probabilities.is_contiguous() && key.stride(3) == 1 &&
          key.stride(2) == 256 && key.stride(1) == 0,
      "cooperative QK-softmax requires contiguous query/output and broadcast GQA key");
  TORCH_CHECK(
      mask.dim() == 4 && mask.size(0) == 1 &&
          (mask.size(1) == 1 || mask.size(1) == 8) &&
          mask.size(2) == 10 && mask.size(3) == 978 &&
          mask.stride(3) == 1,
      "cooperative QK-softmax mask shape/stride is unsupported");
  TORCH_CHECK(
      query.device() == key.device() && query.device() == mask.device() &&
          query.device() == scores.device() &&
          query.device() == probabilities.device(),
      "cooperative QK-softmax tensors must share one device");

  c10::cuda::CUDAGuard guard(query.device());
  const auto stream = c10::cuda::getCurrentCUDAStream(query.get_device());
  constexpr int kRows = 80;
  constexpr int kKeys = 978;
  constexpr int kWidth = 256;
  using Gemm = V8;
  using Kernel = typename Gemm::GemmKernel;
  using Swizzle = typename Gemm::ThreadblockSwizzle;
  const auto* a = reinterpret_cast<const Element*>(query.data_ptr());
  const auto* b = reinterpret_cast<const Element*>(key.data_ptr());
  auto* d = reinterpret_cast<Element*>(scores.data_ptr());
  typename Gemm::Arguments arguments{
      {kRows, kKeys, kWidth},
      {a, kWidth},
      {b, kWidth},
      {d, kKeys},
      {d, kKeys},
      {1.0f, 0.0f}};
  Swizzle swizzle;
  const auto tiled_shape = swizzle.get_tiled_shape(
      arguments.problem_size,
      {Gemm::ThreadblockShape::kM,
       Gemm::ThreadblockShape::kN,
       Gemm::ThreadblockShape::kK},
      arguments.split_k_slices);
  typename Kernel::Params params{
      arguments.problem_size,
      tiled_shape,
      arguments.ref_A.non_const_ref(),
      arguments.ref_B.non_const_ref(),
      arguments.ref_C.non_const_ref(),
      arguments.ref_D,
      arguments.epilogue,
      nullptr,
      arguments.gather_A_indices,
      arguments.gather_B_indices,
      arguments.scatter_D_indices};

  constexpr int kSoftmaxSharedBytes = 1024 * sizeof(float);
  const int shared_bytes = std::max(
      static_cast<int>(sizeof(typename Kernel::SharedStorage)),
      kSoftmaxSharedBytes);
  auto kernel = flow_qk_softmax_exact_cooperative_kernel<Kernel>;
  cudaError_t status = cudaFuncSetAttribute(
      kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes);
  TORCH_CHECK(status == cudaSuccess,
              "cooperative QK-softmax shared-memory attribute failed: ",
              cudaGetErrorString(status));
  int active_blocks_per_sm = 0;
  status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &active_blocks_per_sm, kernel, Kernel::kThreadCount, shared_bytes);
  TORCH_CHECK(status == cudaSuccess,
              "cooperative QK-softmax occupancy query failed: ",
              cudaGetErrorString(status));
  cudaDeviceProp properties{};
  status = cudaGetDeviceProperties(&properties, query.get_device());
  TORCH_CHECK(status == cudaSuccess,
              "cooperative QK-softmax device query failed: ",
              cudaGetErrorString(status));
  TORCH_CHECK(
      active_blocks_per_sm * properties.multiProcessorCount >= kRows,
      "cooperative QK-softmax grid cannot be resident: capacity=",
      active_blocks_per_sm * properties.multiProcessorCount,
      ", required=", kRows);

  const auto* score_pointer =
      reinterpret_cast<const __nv_bfloat16*>(scores.data_ptr());
  const auto* mask_pointer = mask.data_ptr<float>();
  auto* probability_pointer =
      reinterpret_cast<__nv_bfloat16*>(probabilities.data_ptr());
  std::int64_t head_stride =
      mask.size(1) == 1 ? 0 : mask.stride(1);
  std::int64_t query_stride = mask.stride(2);
  float scale = static_cast<float>(scaling);
  void* launch_arguments[] = {
      &params, &score_pointer, &mask_pointer, &probability_pointer,
      &head_stride, &query_stride, &scale};
  // Preserve V8's original 2x16 identity-swizzle coordinates.  The extra
  // three X columns return from QK and supply the remaining softmax rows.
  status = cudaLaunchCooperativeKernel(
      reinterpret_cast<const void*>(kernel), dim3(5, 16, 1),
      dim3(Kernel::kThreadCount), launch_arguments, shared_bytes, stream);
  TORCH_CHECK(status == cudaSuccess,
              "cooperative QK-softmax launch failed: ",
              cudaGetErrorString(status));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void cutlass_flow_av_bf16_variant_out_cuda(
    torch::Tensor probabilities, torch::Tensor value, torch::Tensor output,
    std::int64_t variant) {
  TORCH_CHECK(probabilities.is_cuda() && value.is_cuda() && output.is_cuda(),
              "flow AV tensors must be CUDA");
  TORCH_CHECK(probabilities.scalar_type() == torch::kBFloat16 &&
                  value.scalar_type() == torch::kBFloat16 &&
                  output.scalar_type() == torch::kBFloat16,
              "flow AV tensors must be BF16");
  TORCH_CHECK(probabilities.dim() == 4 && value.dim() == 4 &&
                  output.dim() == 4 && probabilities.size(0) == 1 &&
                  probabilities.size(1) == 8 &&
                  probabilities.size(2) == 10 &&
                  (probabilities.size(3) == 554 ||
                   probabilities.size(3) == 562 ||
                   probabilities.size(3) == 576 ||
                   probabilities.size(3) == 626 ||
                   probabilities.size(3) == 978) &&
                  value.size(0) == 1 && value.size(1) == 8 &&
                  value.size(2) == probabilities.size(3) &&
                  value.size(3) == 256 &&
                  output.sizes() == torch::IntArrayRef({1, 10, 8, 256}),
              "flow AV tournament supports only [1,8,10,K] x "
              "[1,8,K,256], K=554/562/576/626/978");
  TORCH_CHECK(probabilities.is_contiguous() && output.is_contiguous() &&
                  value.stride(3) == 1 && value.stride(2) == 256 &&
                  (value.stride(1) == 0 ||
                   value.stride(1) == value.size(2) * 256),
              "flow AV value must be contiguous per token and either "
              "broadcast or contiguous across heads");
  TORCH_CHECK(probabilities.device() == value.device() &&
                  probabilities.device() == output.device(),
              "flow AV tensors must share one device");
  c10::cuda::CUDAGuard guard(probabilities.device());
  const auto stream =
      c10::cuda::getCurrentCUDAStream(probabilities.get_device());
  const int keys = static_cast<int>(probabilities.size(3));
  switch (variant) {
    case 0: launch_av<AV0>(probabilities, value, output, keys, stream); break;
    case 1: launch_av<AV1>(probabilities, value, output, keys, stream); break;
    case 5: launch_av<AV5>(probabilities, value, output, keys, stream); break;
    case 16: launch_av<AV16>(probabilities, value, output, keys, stream); break;
    case 17: launch_av<AV17>(probabilities, value, output, keys, stream); break;
    case 18: launch_av<AV18>(probabilities, value, output, keys, stream); break;
    case 19: launch_av<AV19>(probabilities, value, output, keys, stream); break;
    case 20: launch_av<AV20>(probabilities, value, output, keys, stream); break;
    case 21: launch_av<AV21>(probabilities, value, output, keys, stream); break;
    case 8:
      TORCH_CHECK(value.stride(1) == 0,
                  "flat-GQA flow AV requires broadcast KV heads");
      launch_flat_gqa_av<AV8>(probabilities, value, output, keys, stream);
      break;
    case 9:
      TORCH_CHECK(value.stride(1) == 0,
                  "flat-GQA flow AV requires broadcast KV heads");
      launch_flat_gqa_av<AV9>(probabilities, value, output, keys, stream);
      break;
    case 10:
      TORCH_CHECK(value.stride(1) == 0,
                  "flat-GQA flow AV requires broadcast KV heads");
      launch_flat_gqa_av<AV10>(probabilities, value, output, keys, stream);
      break;
    case 11:
      TORCH_CHECK(value.stride(1) == 0,
                  "flat-GQA flow AV requires broadcast KV heads");
      launch_flat_gqa_av<AV11>(probabilities, value, output, keys, stream);
      break;
    case 12:
      TORCH_CHECK(value.stride(1) == 0,
                  "flat-GQA flow AV requires broadcast KV heads");
      launch_flat_gqa_av<AV12>(probabilities, value, output, keys, stream);
      break;
    case 13:
      TORCH_CHECK(value.stride(1) == 0,
                  "flat-GQA flow AV requires broadcast KV heads");
      launch_flat_gqa_av<AV13>(probabilities, value, output, keys, stream);
      break;
    case 14:
      TORCH_CHECK(value.stride(1) == 0,
                  "flat-GQA flow AV requires broadcast KV heads");
      launch_flat_gqa_av<AV14>(probabilities, value, output, keys, stream);
      break;
    case 15:
      TORCH_CHECK(value.stride(1) == 0,
                  "flat-GQA flow AV requires broadcast KV heads");
      launch_flat_gqa_av<AV15>(probabilities, value, output, keys, stream);
      break;
    case 22:
      TORCH_CHECK(value.stride(1) == 0,
                  "flat-GQA flow AV requires broadcast KV heads");
      launch_flat_gqa_av<AV22>(probabilities, value, output, keys, stream);
      break;
    case 23:
      TORCH_CHECK(value.stride(1) == 0,
                  "flat-GQA flow AV requires broadcast KV heads");
      launch_flat_gqa_av<AV23>(probabilities, value, output, keys, stream);
      break;
    case 24:
      TORCH_CHECK(value.stride(1) == 0,
                  "flat-GQA flow AV requires broadcast KV heads");
      launch_flat_gqa_av<AV24>(probabilities, value, output, keys, stream);
      break;
    case 25:
      TORCH_CHECK(value.stride(1) == 0,
                  "flat-GQA flow AV requires broadcast KV heads");
      launch_flat_gqa_av<AV25>(probabilities, value, output, keys, stream);
      break;
    case 26:
      TORCH_CHECK(value.stride(1) == 0,
                  "paired-GQA flow AV requires broadcast KV heads");
      launch_paired_gqa_av(probabilities, value, output, keys, stream);
      break;
    default: TORCH_CHECK(false, "unsupported flow AV variant: ", variant);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void flow_av_skip_zero_tiles_bf16_out_cuda(
    torch::Tensor probabilities, torch::Tensor value, torch::Tensor output) {
  TORCH_CHECK(probabilities.is_cuda() && value.is_cuda() && output.is_cuda(),
              "sparse-zero flow AV tensors must be CUDA");
  TORCH_CHECK(probabilities.scalar_type() == torch::kBFloat16 &&
                  value.scalar_type() == torch::kBFloat16 &&
                  output.scalar_type() == torch::kBFloat16,
              "sparse-zero flow AV tensors must be BF16");
  TORCH_CHECK(
      probabilities.sizes() == torch::IntArrayRef({1, 8, 10, 978}) &&
          value.sizes() == torch::IntArrayRef({1, 8, 978, 256}) &&
          output.sizes() == torch::IntArrayRef({1, 10, 8, 256}),
      "sparse-zero flow AV requires fixed [1,8,10,978] x "
      "[1,8,978,256] shapes");
  TORCH_CHECK(probabilities.is_contiguous() && output.is_contiguous() &&
                  value.stride(3) == 1 && value.stride(2) == 256 &&
                  value.stride(1) == 978 * 256,
              "sparse-zero flow AV requires contiguous restored K=978 tensors");
  TORCH_CHECK(probabilities.device() == value.device() &&
                  probabilities.device() == output.device(),
              "sparse-zero flow AV tensors must share one device");
  c10::cuda::CUDAGuard guard(probabilities.device());
  constexpr int kBlocks = 8 * (256 / 64);
  flow_av_skip_zero_tiles_bf16_kernel<<<
      kBlocks, 64, 0,
      c10::cuda::getCurrentCUDAStream(probabilities.get_device())>>>(
      reinterpret_cast<const __nv_bfloat16*>(probabilities.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(value.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(output.data_ptr()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void flow_av_skip_zero_mma_exact_bf16_out_cuda(
    torch::Tensor probabilities, torch::Tensor value,
    torch::Tensor output) {
  TORCH_CHECK(
      probabilities.is_cuda() && value.is_cuda() && output.is_cuda(),
      "static-zero exact flow AV tensors must be CUDA");
  TORCH_CHECK(
      probabilities.scalar_type() == torch::kBFloat16 &&
          value.scalar_type() == torch::kBFloat16 &&
          output.scalar_type() == torch::kBFloat16,
      "static-zero exact flow AV tensors must be BF16");
  TORCH_CHECK(
      probabilities.sizes() == torch::IntArrayRef({1, 8, 10, 978}) &&
          value.sizes() == torch::IntArrayRef({1, 8, 978, 256}) &&
          output.sizes() == torch::IntArrayRef({1, 10, 8, 256}),
      "static-zero exact flow AV fixed shapes changed");
  TORCH_CHECK(
      probabilities.is_contiguous() && output.is_contiguous() &&
          value.stride(3) == 1 && value.stride(2) == 256 &&
          (value.stride(1) == 0 ||
           value.stride(1) == 978 * 256),
      "static-zero exact flow AV tensor strides are unsupported");
  TORCH_CHECK(
      probabilities.device() == value.device() &&
          probabilities.device() == output.device(),
      "static-zero exact flow AV tensors must share one device");
  c10::cuda::CUDAGuard guard(probabilities.device());
  const auto stream =
      c10::cuda::getCurrentCUDAStream(probabilities.get_device());
  launch_static_zero_sparse_av<AV0>(
      probabilities, value, output, stream);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void flow_av_skip_zero_mma_exact_variant_bf16_out_cuda(
    torch::Tensor probabilities, torch::Tensor value,
    torch::Tensor output, std::int64_t variant) {
  TORCH_CHECK(
      probabilities.is_cuda() && value.is_cuda() && output.is_cuda(),
      "static-zero exact flow AV variant tensors must be CUDA");
  TORCH_CHECK(
      probabilities.scalar_type() == torch::kBFloat16 &&
          value.scalar_type() == torch::kBFloat16 &&
          output.scalar_type() == torch::kBFloat16,
      "static-zero exact flow AV variant tensors must be BF16");
  TORCH_CHECK(
      probabilities.sizes() == torch::IntArrayRef({1, 8, 10, 978}) &&
          value.sizes() == torch::IntArrayRef({1, 8, 978, 256}) &&
          output.sizes() == torch::IntArrayRef({1, 10, 8, 256}),
      "static-zero exact flow AV variant fixed shapes changed");
  TORCH_CHECK(
      probabilities.is_contiguous() && output.is_contiguous() &&
          value.stride(3) == 1 && value.stride(2) == 256 &&
          (value.stride(1) == 0 || value.stride(1) == 978 * 256),
      "static-zero exact flow AV variant tensor strides are unsupported");
  TORCH_CHECK(
      probabilities.device() == value.device() &&
          probabilities.device() == output.device(),
      "static-zero exact flow AV variant tensors must share one device");
  c10::cuda::CUDAGuard guard(probabilities.device());
  const auto stream =
      c10::cuda::getCurrentCUDAStream(probabilities.get_device());
  switch (variant) {
    case 0:
      launch_static_zero_sparse_av<AV0>(
          probabilities, value, output, stream);
      break;
    case 17:
      launch_static_zero_sparse_av<AV17>(
          probabilities, value, output, stream);
      break;
    case 21:
      launch_static_zero_sparse_av<AV21>(
          probabilities, value, output, stream);
      break;
    default:
      TORCH_CHECK(false, "unsupported static-zero flow AV variant: ", variant);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void flow_av_segmented_active_exact_bf16_out_cuda(
    torch::Tensor probabilities, torch::Tensor value,
    torch::Tensor output) {
  TORCH_CHECK(
      probabilities.is_cuda() && value.is_cuda() && output.is_cuda(),
      "segmented exact flow AV tensors must be CUDA");
  TORCH_CHECK(
      probabilities.scalar_type() == torch::kBFloat16 &&
          value.scalar_type() == torch::kBFloat16 &&
          output.scalar_type() == torch::kBFloat16,
      "segmented exact flow AV tensors must be BF16");
  TORCH_CHECK(
      probabilities.sizes() == torch::IntArrayRef({1, 8, 10, 978}) &&
          value.sizes() == torch::IntArrayRef({1, 8, 978, 256}) &&
          output.sizes() == torch::IntArrayRef({1, 10, 8, 256}),
      "segmented exact flow AV fixed shapes changed");
  TORCH_CHECK(
      probabilities.is_contiguous() && output.is_contiguous() &&
          value.stride(3) == 1 && value.stride(2) == 256 &&
          (value.stride(1) == 0 ||
           value.stride(1) == 978 * 256),
      "segmented exact flow AV tensor strides are unsupported");
  TORCH_CHECK(
      probabilities.device() == value.device() &&
          probabilities.device() == output.device(),
      "segmented exact flow AV tensors must share one device");
  c10::cuda::CUDAGuard guard(probabilities.device());
  const auto stream =
      c10::cuda::getCurrentCUDAStream(probabilities.get_device());
  launch_segmented_active_av(probabilities, value, output, stream);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void flow_av_gather_zero_tiles_bf16_out_cuda(
    torch::Tensor probabilities, torch::Tensor value,
    torch::Tensor gather_indices, torch::Tensor compact_probabilities,
    torch::Tensor output) {
  TORCH_CHECK(
      probabilities.is_cuda() && value.is_cuda() && gather_indices.is_cuda() &&
          compact_probabilities.is_cuda() && output.is_cuda(),
      "gathered flow AV tensors must be CUDA");
  TORCH_CHECK(
      probabilities.scalar_type() == torch::kBFloat16 &&
          value.scalar_type() == torch::kBFloat16 &&
          compact_probabilities.scalar_type() == torch::kBFloat16 &&
          output.scalar_type() == torch::kBFloat16 &&
          gather_indices.scalar_type() == torch::kInt32,
      "gathered flow AV requires BF16 data and INT32 indices");
  TORCH_CHECK(
      probabilities.sizes() == torch::IntArrayRef({1, 8, 10, 978}) &&
          value.sizes() == torch::IntArrayRef({1, 8, 978, 256}) &&
          compact_probabilities.sizes() ==
              torch::IntArrayRef({1, 8, 10, 576}) &&
          gather_indices.sizes() == torch::IntArrayRef({576}) &&
          output.sizes() == torch::IntArrayRef({1, 10, 8, 256}),
      "gathered flow AV fixed shapes changed");
  TORCH_CHECK(
      probabilities.is_contiguous() && compact_probabilities.is_contiguous() &&
          gather_indices.is_contiguous() && output.is_contiguous() &&
          value.stride(3) == 1 && value.stride(2) == 256,
      "gathered flow AV requires contiguous probabilities/indices/output");
  TORCH_CHECK(
      probabilities.device() == value.device() &&
          probabilities.device() == gather_indices.device() &&
          probabilities.device() == compact_probabilities.device() &&
          probabilities.device() == output.device(),
      "gathered flow AV tensors must share one device");
  c10::cuda::CUDAGuard guard(probabilities.device());
  const auto stream =
      c10::cuda::getCurrentCUDAStream(probabilities.get_device());
  constexpr int kElementsPerVector = 2;
  const std::int64_t vectors =
      compact_probabilities.numel() / kElementsPerVector;
  const int blocks = static_cast<int>((vectors + 255) / 256);
  compact_flow_av_probabilities_bf16x2_kernel<<<blocks, 256, 0, stream>>>(
      reinterpret_cast<const std::uint32_t*>(probabilities.data_ptr()),
      reinterpret_cast<std::uint32_t*>(compact_probabilities.data_ptr()),
      vectors);
  launch_flat_gqa_gather_av(
      compact_probabilities, value, gather_indices, output, stream);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void flow_av_compact_active_tiles_prepacked_bf16_out_cuda(
    torch::Tensor compact_probabilities, torch::Tensor compact_value,
    torch::Tensor output, std::int64_t variant) {
  TORCH_CHECK(
      compact_probabilities.is_cuda() && compact_value.is_cuda() &&
          output.is_cuda(),
      "compact active-tile flow AV tensors must be CUDA");
  TORCH_CHECK(
      compact_probabilities.scalar_type() == torch::kBFloat16 &&
          compact_value.scalar_type() == torch::kBFloat16 &&
          output.scalar_type() == torch::kBFloat16,
      "compact active-tile flow AV tensors must be BF16");
  const auto keys = compact_probabilities.size(3);
  TORCH_CHECK(
      (keys == 576 || keys == 626) &&
          compact_probabilities.sizes() ==
              torch::IntArrayRef({1, 8, 10, keys}) &&
          compact_value.sizes() ==
              torch::IntArrayRef({1, 1, keys, 256}) &&
          output.sizes() == torch::IntArrayRef({1, 10, 8, 256}),
      "compact active-tile flow AV supports only K576/K626 fixed shapes");
  TORCH_CHECK(
      compact_probabilities.is_contiguous() &&
          compact_value.is_contiguous() && output.is_contiguous(),
      "compact active-tile flow AV tensors must be contiguous");
  TORCH_CHECK(
      compact_probabilities.device() == compact_value.device() &&
          compact_probabilities.device() == output.device(),
      "compact active-tile flow AV tensors must share one device");
  c10::cuda::CUDAGuard guard(compact_probabilities.device());
  const auto stream = c10::cuda::getCurrentCUDAStream(
      compact_probabilities.get_device());
  launch_compact_active_tile_variant(
      compact_probabilities, compact_value, output, variant, stream);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void flow_av_compact_active_tiles_bf16_out_cuda(
    torch::Tensor probabilities, torch::Tensor value,
    torch::Tensor compact_probabilities, torch::Tensor compact_value,
    torch::Tensor output, std::int64_t variant) {
  TORCH_CHECK(
      probabilities.is_cuda() && value.is_cuda() &&
          compact_probabilities.is_cuda() && compact_value.is_cuda() &&
          output.is_cuda(),
      "active-tile flow AV tensors must be CUDA");
  TORCH_CHECK(
      probabilities.scalar_type() == torch::kBFloat16 &&
          value.scalar_type() == torch::kBFloat16 &&
          compact_probabilities.scalar_type() == torch::kBFloat16 &&
          compact_value.scalar_type() == torch::kBFloat16 &&
          output.scalar_type() == torch::kBFloat16,
      "active-tile flow AV tensors must be BF16");
  TORCH_CHECK(
      probabilities.sizes() == torch::IntArrayRef({1, 8, 10, 978}) &&
          value.sizes() == torch::IntArrayRef({1, 8, 978, 256}) &&
          compact_probabilities.sizes() ==
              torch::IntArrayRef({1, 8, 10, 576}) &&
          compact_value.sizes() ==
              torch::IntArrayRef({1, 1, 576, 256}) &&
          output.sizes() == torch::IntArrayRef({1, 10, 8, 256}),
      "active-tile flow AV fixed shapes changed");
  TORCH_CHECK(
      probabilities.is_contiguous() && output.is_contiguous() &&
          compact_probabilities.is_contiguous() &&
          compact_value.is_contiguous() && value.stride(3) == 1 &&
          value.stride(2) == 256 &&
          (value.stride(1) == 0 ||
           value.stride(1) == 978 * 256),
      "active-tile flow AV requires contiguous probabilities/output and "
      "identical broadcast or materialized KV heads");
  TORCH_CHECK(
      probabilities.device() == value.device() &&
          probabilities.device() == compact_probabilities.device() &&
          probabilities.device() == compact_value.device() &&
          probabilities.device() == output.device(),
      "active-tile flow AV tensors must share one device");
  c10::cuda::CUDAGuard guard(probabilities.device());
  const auto stream =
      c10::cuda::getCurrentCUDAStream(probabilities.get_device());
  constexpr int kProbabilityVectors = 8 * 10 * (576 / 2);
  constexpr int kValueVectors = 576 * (256 / 8);
  constexpr int kThreads = 256;
  constexpr int kBlocks =
      (kProbabilityVectors + kValueVectors + kThreads - 1) / kThreads;
  compact_flow_av_active_tiles_kernel<<<kBlocks, kThreads, 0, stream>>>(
      reinterpret_cast<const std::uint32_t*>(probabilities.data_ptr()),
      reinterpret_cast<const uint4*>(value.data_ptr()),
      reinterpret_cast<std::uint32_t*>(
          compact_probabilities.data_ptr()),
      reinterpret_cast<uint4*>(compact_value.data_ptr()));
  launch_compact_active_tile_variant(
      compact_probabilities, compact_value, output, variant, stream);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void flow_av_compact_tiled626_bf16_out_cuda(
    torch::Tensor probabilities, torch::Tensor value,
    torch::Tensor compact_probabilities, torch::Tensor compact_value,
    torch::Tensor output, std::int64_t variant) {
  TORCH_CHECK(
      probabilities.is_cuda() && value.is_cuda() &&
          compact_probabilities.is_cuda() && compact_value.is_cuda() &&
          output.is_cuda(),
      "tiled-K626 flow AV tensors must be CUDA");
  TORCH_CHECK(
      probabilities.scalar_type() == torch::kBFloat16 &&
          value.scalar_type() == torch::kBFloat16 &&
          compact_probabilities.scalar_type() == torch::kBFloat16 &&
          compact_value.scalar_type() == torch::kBFloat16 &&
          output.scalar_type() == torch::kBFloat16,
      "tiled-K626 flow AV tensors must be BF16");
  TORCH_CHECK(
      probabilities.sizes() == torch::IntArrayRef({1, 8, 10, 978}) &&
          value.sizes() == torch::IntArrayRef({1, 8, 978, 256}) &&
          compact_probabilities.sizes() ==
              torch::IntArrayRef({1, 8, 10, 626}) &&
          compact_value.sizes() ==
              torch::IntArrayRef({1, 1, 626, 256}) &&
          output.sizes() == torch::IntArrayRef({1, 10, 8, 256}),
      "tiled-K626 flow AV fixed shapes changed");
  TORCH_CHECK(
      probabilities.is_contiguous() && output.is_contiguous() &&
          compact_probabilities.is_contiguous() &&
          compact_value.is_contiguous() && value.stride(3) == 1 &&
          value.stride(2) == 256 &&
          (value.stride(1) == 0 || value.stride(1) == 978 * 256),
      "tiled-K626 flow AV requires contiguous probability/output tensors");
  TORCH_CHECK(
      probabilities.device() == value.device() &&
          probabilities.device() == compact_probabilities.device() &&
          probabilities.device() == compact_value.device() &&
          probabilities.device() == output.device(),
      "tiled-K626 flow AV tensors must share one device");
  c10::cuda::CUDAGuard guard(probabilities.device());
  const auto stream =
      c10::cuda::getCurrentCUDAStream(probabilities.get_device());
  constexpr int kProbabilityVectors = 8 * 10 * (626 / 2);
  constexpr int kValueVectors = 626 * (256 / 8);
  constexpr int kThreads = 256;
  constexpr int kBlocks =
      (kProbabilityVectors + kValueVectors + kThreads - 1) / kThreads;
  tiled626_flow_av_active_tiles_kernel<<<kBlocks, kThreads, 0, stream>>>(
      reinterpret_cast<const std::uint32_t*>(probabilities.data_ptr()),
      reinterpret_cast<const uint4*>(value.data_ptr()),
      reinterpret_cast<std::uint32_t*>(compact_probabilities.data_ptr()),
      reinterpret_cast<uint4*>(compact_value.data_ptr()));
  launch_compact_active_tile_variant(
      compact_probabilities, compact_value, output, variant, stream);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
