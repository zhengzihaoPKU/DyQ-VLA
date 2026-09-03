#include "cutlass/cutlass.h"
#include "cutlass/device_kernel.h"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/default_gemm_universal_with_visitor.h"
#include "cutlass/gemm/kernel/gemm_universal_with_visitor.h"
#include "cutlass/gemm/threadblock/default_mma.h"
#include "cutlass/gemm/threadblock/mma_multistage.h"
#include "cutlass/epilogue/threadblock/fusion/visitors.hpp"
#include "cutlass/layout/tensor_op_multiplicand_sm75.h"
#include "cutlass/transform/threadblock/predicated_tile_iterator.h"

// CUTLASS ships this dual-mainloop implementation as an example rather than
// as a public include.  It loads one A tile and two B tiles, then executes two
// MMA streams.  We transpose W4A8 so A is the shared W4 weight tile while B0
// and B1 are the lossless U4-low/S4-high activation planes.
#include "../third_party/cutlass/examples/45_dual_gemm/threadblock/dual_mma_multistage.h"

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <cstdint>

namespace dyq_dual_int4_w4a8 {

using namespace cute;

using ElementWeight = cutlass::int4b_t;
using ElementLow = cutlass::uint4b_t;
using ElementHigh = cutlass::int4b_t;
using ElementOutput = cutlass::bfloat16_t;
using ElementAccumulator = std::int32_t;
using ElementCompute = float;

// Opt-in SM80 performance Oracle.  The exact production path continues to
// call tanhf().  Keeping the PTX approximation behind a uniform callback
// flag lets the fused GateUp epilogue quantify the *actual* opportunity after
// A8 product requantization, where a standalone pointwise benchmark cannot.
__device__ __forceinline__ float tanh_approx_f32(float input) {
  float output;
  asm("tanh.approx.f32 %0, %1;" : "=f"(output) : "f"(input));
  return output;
}

// CUTLASS 2.x's stock VisitorAuxStore vectorizes according to the row-major
// epilogue thread map.  Our transposed dual mainloop instead needs a
// column-major physical store in logical [N,M] coordinates.  Transpose each
// CTA tile in shared memory so the final model-visible [M,N] stores remain
// aligned and vectorized.
template <
    class ThreadMap, class ThreadblockShape_, int ThreadCount,
    class Element, cutlass::FloatRoundStyle RoundStyle,
    class StrideMNL>
struct VisitorTransposedVectorStore {
  struct Arguments {
    Element* ptr_aux = nullptr;
    Element const* ptr_residual = nullptr;
    Element* ptr_compact_product = nullptr;
    float* ptr_tile_max = nullptr;
    bool approximate_gelu = false;
    StrideMNL dAux = {};
  };
  using Params = Arguments;

  template <class ProblemShape>
  static constexpr Params to_underlying_arguments(
      ProblemShape const&, Arguments const& args, void*) {
    return args;
  }

  template <class ProblemShape>
  static std::size_t get_workspace_size(ProblemShape const&, Arguments const&) {
    return 0;
  }

  // The dual mainloop computes [feature, token].  Accumulator exchange
  // therefore exposes vectors contiguous in token, while the model consumes
  // row-major [token, feature].  The correctness baseline used one 2-byte
  // global store per BF16.  Stage the CTA tile once, transpose it in shared
  // memory, then issue aligned 16-byte stores along feature.
  struct SharedStorage {
    alignas(16) Element tile[
        ThreadblockShape_::kM * ThreadblockShape_::kN];
  };
  Params const* params_ptr;
  SharedStorage* shared_ptr;

  CUTLASS_HOST_DEVICE VisitorTransposedVectorStore()
      : params_ptr(nullptr), shared_ptr(nullptr) {}
  CUTLASS_HOST_DEVICE VisitorTransposedVectorStore(
      Params const& params, SharedStorage const& shared_storage)
      : params_ptr(&params),
        shared_ptr(const_cast<SharedStorage*>(&shared_storage)) {}

  template <class GTensor, class RTensor, class CTensor, class ProblemShape>
  struct Callbacks
      : cutlass::epilogue::threadblock::EmptyCallbacks {
    RTensor tC_rAux;
    CTensor tC_cAux;
    ProblemShape problem_shape;
    Params const* params_ptr;
    SharedStorage* shared_ptr;
    int thread_idx;
    int feature_base;
    int token_base;
    int feature_count;
    int token_count;

    CUTLASS_DEVICE Callbacks(
        GTensor&&, RTensor&& registers, CTensor&& coordinates,
        ProblemShape shape, Params const* params, SharedStorage* shared,
        int thread, int feature_base_, int token_base_)
        : tC_rAux(cute::forward<RTensor>(registers)),
          tC_cAux(cute::forward<CTensor>(coordinates)),
          problem_shape(shape),
          params_ptr(params),
          shared_ptr(shared),
          thread_idx(thread),
          feature_base(feature_base_),
          token_base(token_base_),
          feature_count(static_cast<int>(cute::get<0>(shape))),
          token_count(static_cast<int>(cute::get<1>(shape))) {}

    CUTLASS_DEVICE void begin_step(int) { clear(tC_rAux); }

    template <
        class ElementAccumulator_, class ElementInput, int FragmentSize>
    CUTLASS_DEVICE auto visit(
        int, int, int, int fragment_index,
        cutlass::Array<ElementAccumulator_, FragmentSize> const&,
        cutlass::Array<ElementInput, FragmentSize> const& fragment) {
      using Convert = cutlass::NumericArrayConverter<
          Element, ElementInput, FragmentSize, RoundStyle>;
      cute::Tensor register_fragments =
          recast<cutlass::Array<Element, FragmentSize>>(
              coalesce(tC_rAux));
      register_fragments(fragment_index) = Convert{}(fragment);
      return fragment;
    }

    CUTLASS_DEVICE void end_step(int step_index) {
      auto source = filter(tC_rAux);
      auto coordinates = filter(tC_cAux(_, _, _, step_index));
      CUTLASS_PRAGMA_UNROLL
      for (int index = 0; index < size(source); ++index) {
        const bool guard = elem_less(coordinates(index), problem_shape);
        if (guard) {
          const auto coordinate = coordinates(index);
          const int feature =
              static_cast<int>(cute::get<0>(coordinate)) - feature_base;
          const int token =
              static_cast<int>(cute::get<1>(coordinate)) - token_base;
          shared_ptr->tile[
              token * ThreadblockShape_::kM + feature] = source(index);
        }
      }
    }

    CUTLASS_DEVICE void end_epilogue() {
      __syncthreads();
      if (params_ptr->ptr_compact_product != nullptr) {
        // Fixed pi0.5 interleaved GateUp epilogue.  The transposed dual-MMA
        // tile already contains 128 adjacent [gate,up] feature pairs for up
        // to 64 tokens.  Four warps each own every fourth token; every lane
        // computes two adjacent products.  This preserves the two observable
        // BF16 roundings while avoiding the 2x-wide Gate/Up global tensor.
        const int warp = thread_idx / 32;
        const int lane = thread_idx & 31;
        const int product_width = feature_count / 2;
        const int tile_count =
            (feature_count + ThreadblockShape_::kM - 1) /
            ThreadblockShape_::kM;
        const int valid_tokens = min(
            ThreadblockShape_::kN, token_count - token_base);
        for (int token = warp; token < valid_tokens;
             token += ThreadCount / 32) {
          const int first_feature = 2 * lane;
          const int second_feature = 64 + 2 * lane;
          const Element first_gate = shared_ptr->tile[
              token * ThreadblockShape_::kM + first_feature];
          const Element first_up = shared_ptr->tile[
              token * ThreadblockShape_::kM + first_feature + 1];
          const Element second_gate = shared_ptr->tile[
              token * ThreadblockShape_::kM + second_feature];
          const Element second_up = shared_ptr->tile[
              token * ThreadblockShape_::kM + second_feature + 1];
          const float first_x = static_cast<float>(first_gate);
          const float second_x = static_cast<float>(second_gate);
          const float first_inner =
              0.7978845608028654f *
              (first_x + 0.044715f * first_x * first_x * first_x);
          const float second_inner =
              0.7978845608028654f *
              (second_x + 0.044715f * second_x * second_x * second_x);
          const float first_tanh = params_ptr->approximate_gelu
              ? tanh_approx_f32(first_inner)
              : tanhf(first_inner);
          const float second_tanh = params_ptr->approximate_gelu
              ? tanh_approx_f32(second_inner)
              : tanhf(second_inner);
          const Element first_activated(
              0.5f * first_x * (1.0f + first_tanh));
          const Element second_activated(
              0.5f * second_x * (1.0f + second_tanh));
          const Element first_product(
              static_cast<float>(first_activated) *
              static_cast<float>(first_up));
          const Element second_product(
              static_cast<float>(second_activated) *
              static_cast<float>(second_up));
          const int output_row = token_base + token;
          const int product_base = feature_base / 2;
          params_ptr->ptr_compact_product[
              output_row * product_width + product_base + lane] =
              first_product;
          params_ptr->ptr_compact_product[
              output_row * product_width + product_base + 32 + lane] =
              second_product;
          float maximum = fmaxf(
              fabsf(static_cast<float>(first_product)),
              fabsf(static_cast<float>(second_product)));
          CUTLASS_PRAGMA_UNROLL
          for (int offset = 16; offset > 0; offset >>= 1) {
            maximum = fmaxf(
                maximum,
                __shfl_down_sync(0xffffffffu, maximum, offset));
          }
          if (lane == 0) {
            params_ptr->ptr_tile_max[
                output_row * tile_count +
                feature_base / ThreadblockShape_::kM] = maximum;
          }
        }
        return;
      }
      constexpr int kVectorElements = 16 / sizeof(Element);
      using Vector = cutlass::Array<Element, kVectorElements>;
      constexpr int kVectorsPerTile =
          ThreadblockShape_::kM * ThreadblockShape_::kN /
          kVectorElements;
      const int valid_tokens =
          token_count - token_base < ThreadblockShape_::kN
              ? token_count - token_base
              : ThreadblockShape_::kN;
      const int valid_features =
          feature_count - feature_base < ThreadblockShape_::kM
              ? feature_count - feature_base
              : ThreadblockShape_::kM;
      CUTLASS_PRAGMA_UNROLL
      for (int vector_index = thread_idx;
           vector_index < kVectorsPerTile;
           vector_index += ThreadCount) {
        const int scalar_index = vector_index * kVectorElements;
        const int token = scalar_index / ThreadblockShape_::kM;
        const int feature = scalar_index % ThreadblockShape_::kM;
        const bool guard =
            token < valid_tokens &&
            feature + kVectorElements <= valid_features;
        if (guard) {
          Vector value =
              *reinterpret_cast<Vector const*>(
                  &shared_ptr->tile[scalar_index]);
          Element* destination =
              params_ptr->ptr_aux +
              (token_base + token) * feature_count +
              feature_base + feature;
          if (params_ptr->ptr_residual != nullptr) {
            const Element* residual =
                params_ptr->ptr_residual +
                (token_base + token) * feature_count +
                feature_base + feature;
            using Convert = cutlass::NumericConverter<
                Element, float, RoundStyle>;
            Convert convert;
            CUTLASS_PRAGMA_UNROLL
            for (int element = 0; element < kVectorElements; ++element) {
              // `value` was converted to BF16 in visit(), preserving the
              // model-visible rounded Linear output before the BF16 residual
              // add.  This is the same two-rounding sequence as the accepted
              // signed-W4A8 residual epilogue.
              value[element] = convert(
                  static_cast<float>(value[element]) +
                  static_cast<float>(residual[element]));
            }
          }
          cutlass::arch::global_store<Vector, sizeof(Vector)>(
              value, static_cast<void*>(destination), true);
        }
      }
    }
  };

  template <class ProblemShape>
  CUTLASS_DEVICE auto get_callbacks(
      cutlass::gemm::GemmCoord threadblock_tile_offset, int thread_idx,
      ProblemShape problem_shape) {
    auto global_tensor = make_tensor(
        make_gmem_ptr(params_ptr->ptr_aux), problem_shape,
        params_ptr->dAux);
    auto thread_global = group_modes<3, 6>(
        ThreadMap::partition(
            global_tensor, thread_idx, threadblock_tile_offset));
    auto thread_registers =
        make_tensor_like(take<0, 3>(thread_global));
    auto coordinate_tensor = make_identity_tensor(global_tensor.shape());
    auto thread_coordinates = group_modes<3, 6>(
        ThreadMap::partition(
            coordinate_tensor, thread_idx, threadblock_tile_offset));
    return Callbacks<
        decltype(thread_global), decltype(thread_registers),
        decltype(thread_coordinates), ProblemShape>(
            cute::move(thread_global), cute::move(thread_registers),
            cute::move(thread_coordinates), problem_shape,
            params_ptr, shared_ptr, thread_idx,
            threadblock_tile_offset.m() * ThreadblockShape_::kM,
            threadblock_tile_offset.n() * ThreadblockShape_::kN);
  }
};

// The first diagnostic used a 128x128 CTA with a 64x64 warp tile.  Holding
// both exact INT32 accumulator fragments then consumed 255 registers/thread
// and spilled, making the mathematically attractive dual-plane path unusable.
//
// Each K128 threadblock stage contains two native SM80 INT4 K64 warp groups,
// which lets the stock multistage pipeline overlap asynchronous loads with
// the remaining MMA group.
// Variant v2: double the token-column span while retaining the accepted
// 64x32 warp accumulator.  Unlike the rejected 64x64-warp prototype, each
// thread still owns the same two exact low/high INT32 fragments, so register
// pressure does not grow.  Eight warps share each long-K weight tile and the
// fixed M544 Prefix Down launch drops from 144 to 80 CTAs.
// The accepted fixed Prefix Down tile balances long-K reuse against enough
// independent CTAs on SM80.  Wider output or token tiles reduce bytes but
// lose more occupancy than they save in this exact dual-accumulator path.
using ThreadblockShape = cutlass::gemm::GemmShape<128, 64, 128>;
using WarpShape = cutlass::gemm::GemmShape<64, 32, 128>;
using InstructionShape = cutlass::gemm::GemmShape<16, 8, 64>;
constexpr int kVisitorStages = 3;
constexpr int kAlignmentA = 32;
constexpr int kAlignmentB = 32;
// The GEMM is transposed ([N,K] @ [K,M]) so the desired model-visible [M,N]
// row-major output is a *column-major* store in logical [N,M] coordinates.
constexpr int kAlignmentOutput = 8;
constexpr int kEpilogueStages = 1;

// Transposed problem:
//
//   [N,K] W4 @ [K,M] activation = [N,M].
//
// Activation scale varies by logical output column and weight scale varies by
// logical output row.
using OutputTileThreadMap =
    cutlass::epilogue::threadblock::OutputTileThreadLayout<
        ThreadblockShape, WarpShape, ElementOutput, kAlignmentOutput,
        kEpilogueStages>;
using Accum = cutlass::epilogue::threadblock::VisitorAccFetch;
using WeightScale =
    cutlass::epilogue::threadblock::VisitorColBroadcast<
        OutputTileThreadMap, float,
        cute::Stride<cute::_1, cute::_0, std::int64_t>>;
using InputScale =
    cutlass::epilogue::threadblock::VisitorRowBroadcast<
        OutputTileThreadMap, float,
        cute::Stride<cute::_0, cute::_1, std::int64_t>>;
using Multiply = cutlass::epilogue::threadblock::VisitorCompute<
    cutlass::multiplies, ElementCompute, ElementCompute,
    cutlass::FloatRoundStyle::round_to_nearest>;
using MultiplyWeight = cutlass::epilogue::threadblock::Sm80EVT<
    Multiply, Accum, WeightScale>;
using MultiplyInput = cutlass::epilogue::threadblock::Sm80EVT<
    Multiply, MultiplyWeight, InputScale>;
using Store = VisitorTransposedVectorStore<
    OutputTileThreadMap, ThreadblockShape, 128, ElementOutput,
    cutlass::FloatRoundStyle::round_to_nearest,
    cute::Stride<cute::_1, std::int64_t, std::int64_t>>;
using EVT = cutlass::epilogue::threadblock::Sm80EVT<Store, MultiplyInput>;

// Build the visitor descriptor from the *low-plane* U4 warp operator.  The
// accumulator fragment-to-shared-memory iterator is templated on that exact
// warp operator; borrowing the signed-high descriptor looks layout-compatible
// at the value level but generates misaligned ldmatrix accesses in the
// epilogue.  This descriptor's mainloop is not launched.
using VisitorKernel =
    typename cutlass::gemm::kernel::DefaultGemmWithVisitor<
        ElementWeight, cutlass::layout::RowMajor,
        cutlass::ComplexTransform::kNone, kAlignmentA,
        ElementLow, cutlass::layout::ColumnMajor,
        cutlass::ComplexTransform::kNone, kAlignmentB,
        // CUTLASS 2.x requires a row-major logical epilogue.  The visitor's
        // explicit store stride below still writes column-major [N,M]
        // physical storage, which is row-major [M,N] to the model.
        ElementOutput, cutlass::layout::RowMajor, kAlignmentOutput,
        ElementAccumulator, ElementCompute,
        cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
        ThreadblockShape, WarpShape, InstructionShape, EVT,
        cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
        kVisitorStages, cutlass::arch::OpMultiplyAddSaturate,
        kEpilogueStages>::GemmKernel;
using VisitorUniversal = typename VisitorKernel::Base;
using Epilogue = typename VisitorUniversal::Epilogue;
using FusionCallbacks = typename Epilogue::FusionCallbacks;

// Split-K uses the same dual INT4 tensor-core mainloop but defers all scale,
// BF16 rounding, and residual work until exact INT32 partials have been
// reduced.  A 16-byte vector store keeps the workspace write coalesced for
// both BF16 and INT32 visitor instantiations.
constexpr int kPartialAlignment = 8;
using PartialOutputTileThreadMap =
    cutlass::epilogue::threadblock::OutputTileThreadLayout<
        ThreadblockShape, WarpShape, ElementAccumulator, kPartialAlignment,
        kEpilogueStages>;
using PartialAccum = cutlass::epilogue::threadblock::VisitorAccFetch;
using PartialStore = VisitorTransposedVectorStore<
    PartialOutputTileThreadMap, ThreadblockShape, 128, ElementAccumulator,
    cutlass::FloatRoundStyle::round_to_nearest,
    cute::Stride<cute::_1, std::int64_t, std::int64_t>>;
using PartialEVT =
    cutlass::epilogue::threadblock::Sm80EVT<PartialStore, PartialAccum>;
using PartialVisitorKernel =
    typename cutlass::gemm::kernel::DefaultGemmWithVisitor<
        ElementWeight, cutlass::layout::RowMajor,
        cutlass::ComplexTransform::kNone, kAlignmentA,
        ElementLow, cutlass::layout::ColumnMajor,
        cutlass::ComplexTransform::kNone, kAlignmentB,
        ElementAccumulator, cutlass::layout::RowMajor, kPartialAlignment,
        ElementAccumulator, ElementCompute,
        cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
        ThreadblockShape, WarpShape, InstructionShape, PartialEVT,
        cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
        kVisitorStages, cutlass::arch::OpMultiplyAddSaturate,
        kEpilogueStages>::GemmKernel;
using PartialVisitorUniversal = typename PartialVisitorKernel::Base;
using PartialEpilogue = typename PartialVisitorUniversal::Epilogue;
using PartialFusionCallbacks = typename PartialEpilogue::FusionCallbacks;

// Occupancy candidate for the long-K Prefix Down.  The accepted kernel uses
// four M64xN32 warps per CTA and is register-bound at 232 registers/thread.
// Splitting each M64 warp accumulator into two M32 accumulators keeps the
// exact CTA tile, global traffic, INT32 accumulation order, and epilogue
// rounding, while doubling the participating warps and halving per-thread
// accumulator ownership.  This targets the measured Prefix Down bottleneck
// without changing the resident W4 representation.
using WarpShapeM32 = cutlass::gemm::GemmShape<32, 32, 128>;
using OutputTileThreadMapM32 =
    cutlass::epilogue::threadblock::OutputTileThreadLayout<
        ThreadblockShape, WarpShapeM32, ElementOutput, kAlignmentOutput,
        kEpilogueStages>;
using AccumM32 = cutlass::epilogue::threadblock::VisitorAccFetch;
using WeightScaleM32 =
    cutlass::epilogue::threadblock::VisitorColBroadcast<
        OutputTileThreadMapM32, float,
        cute::Stride<cute::_1, cute::_0, std::int64_t>>;
using InputScaleM32 =
    cutlass::epilogue::threadblock::VisitorRowBroadcast<
        OutputTileThreadMapM32, float,
        cute::Stride<cute::_0, cute::_1, std::int64_t>>;
using MultiplyM32 = cutlass::epilogue::threadblock::VisitorCompute<
    cutlass::multiplies, ElementCompute, ElementCompute,
    cutlass::FloatRoundStyle::round_to_nearest>;
using MultiplyWeightM32 = cutlass::epilogue::threadblock::Sm80EVT<
    MultiplyM32, AccumM32, WeightScaleM32>;
using MultiplyInputM32 = cutlass::epilogue::threadblock::Sm80EVT<
    MultiplyM32, MultiplyWeightM32, InputScaleM32>;
using StoreM32 = VisitorTransposedVectorStore<
    OutputTileThreadMapM32, ThreadblockShape, 256, ElementOutput,
    cutlass::FloatRoundStyle::round_to_nearest,
    cute::Stride<cute::_1, std::int64_t, std::int64_t>>;
using EVTM32 =
    cutlass::epilogue::threadblock::Sm80EVT<StoreM32, MultiplyInputM32>;
using VisitorKernelM32 =
    typename cutlass::gemm::kernel::DefaultGemmWithVisitor<
        ElementWeight, cutlass::layout::RowMajor,
        cutlass::ComplexTransform::kNone, kAlignmentA,
        ElementLow, cutlass::layout::ColumnMajor,
        cutlass::ComplexTransform::kNone, kAlignmentB,
        ElementOutput, cutlass::layout::RowMajor, kAlignmentOutput,
        ElementAccumulator, ElementCompute,
        cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
        ThreadblockShape, WarpShapeM32, InstructionShape, EVTM32,
        cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
        kVisitorStages, cutlass::arch::OpMultiplyAddSaturate,
        kEpilogueStages>::GemmKernel;
using VisitorUniversalM32 = typename VisitorKernelM32::Base;
using EpilogueM32 = typename VisitorUniversalM32::Epilogue;
using FusionCallbacksM32 = typename EpilogueM32::FusionCallbacks;

template <int Stages>
struct DualMmaConfig {
  using LowMmaBase =
      typename cutlass::gemm::threadblock::DefaultMma<
          ElementWeight, cutlass::layout::RowMajor, kAlignmentA,
          ElementLow, cutlass::layout::ColumnMajor, kAlignmentB,
          ElementAccumulator, cutlass::layout::RowMajor,
          cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
          ThreadblockShape, WarpShape, InstructionShape, Stages,
          cutlass::arch::OpMultiplyAddSaturate>::ThreadblockMma;
  using HighMmaBase =
      typename cutlass::gemm::threadblock::DefaultMma<
          ElementWeight, cutlass::layout::RowMajor, kAlignmentA,
          ElementHigh, cutlass::layout::ColumnMajor, kAlignmentB,
          ElementAccumulator, cutlass::layout::RowMajor,
          cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
          ThreadblockShape, WarpShape, InstructionShape, Stages,
          cutlass::arch::OpMultiplyAddSaturate>::ThreadblockMma;

  static_assert(
      cute::is_same<typename LowMmaBase::IteratorA,
                    typename HighMmaBase::IteratorA>::value,
      "low/high streams must share the exact W4 iterator");

  using DualMma =
      cutlass::gemm::threadblock::DualMmaMultistage<
          typename LowMmaBase::Shape,
          typename LowMmaBase::IteratorA,
          typename LowMmaBase::SmemIteratorA,
          LowMmaBase::kCacheOpA,
          typename LowMmaBase::IteratorB,
          typename LowMmaBase::SmemIteratorB,
          LowMmaBase::kCacheOpB,
          typename HighMmaBase::IteratorB,
          typename HighMmaBase::SmemIteratorB,
          typename LowMmaBase::ElementC,
          typename LowMmaBase::LayoutC,
          typename LowMmaBase::Policy,
          typename HighMmaBase::Policy,
          LowMmaBase::kStages,
          cutlass::gemm::SharedMemoryClearOption::kNone>;

  static_assert(
      cute::is_same<typename VisitorUniversal::Mma::Policy::Operator,
                    typename DualMma::Operator0>::value,
      "visitor epilogue must use the exact low-plane warp MMA operator");
};

template <int Stages>
struct DualMmaConfigM32 {
  using LowMmaBase =
      typename cutlass::gemm::threadblock::DefaultMma<
          ElementWeight, cutlass::layout::RowMajor, kAlignmentA,
          ElementLow, cutlass::layout::ColumnMajor, kAlignmentB,
          ElementAccumulator, cutlass::layout::RowMajor,
          cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
          ThreadblockShape, WarpShapeM32, InstructionShape, Stages,
          cutlass::arch::OpMultiplyAddSaturate>::ThreadblockMma;
  using HighMmaBase =
      typename cutlass::gemm::threadblock::DefaultMma<
          ElementWeight, cutlass::layout::RowMajor, kAlignmentA,
          ElementHigh, cutlass::layout::ColumnMajor, kAlignmentB,
          ElementAccumulator, cutlass::layout::RowMajor,
          cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
          ThreadblockShape, WarpShapeM32, InstructionShape, Stages,
          cutlass::arch::OpMultiplyAddSaturate>::ThreadblockMma;
  static_assert(
      cute::is_same<typename LowMmaBase::IteratorA,
                    typename HighMmaBase::IteratorA>::value,
      "M32 low/high streams must share the exact W4 iterator");
  using DualMma = cutlass::gemm::threadblock::DualMmaMultistage<
      typename LowMmaBase::Shape,
      typename LowMmaBase::IteratorA,
      typename LowMmaBase::SmemIteratorA,
      LowMmaBase::kCacheOpA,
      typename LowMmaBase::IteratorB,
      typename LowMmaBase::SmemIteratorB,
      LowMmaBase::kCacheOpB,
      typename HighMmaBase::IteratorB,
      typename HighMmaBase::SmemIteratorB,
      typename LowMmaBase::ElementC,
      typename LowMmaBase::LayoutC,
      typename LowMmaBase::Policy,
      typename HighMmaBase::Policy,
      LowMmaBase::kStages,
      cutlass::gemm::SharedMemoryClearOption::kNone>;
  static_assert(
      cute::is_same<typename VisitorUniversalM32::Mma::Policy::Operator,
                    typename DualMma::Operator0>::value,
      "M32 visitor epilogue must use the exact low-plane warp MMA operator");
};

template <int Stages>
struct DualPlaneKernel {
  using DualMma = typename DualMmaConfig<Stages>::DualMma;
  using ThreadblockSwizzle =
      cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>;
  static constexpr int kThreadCount =
      32 * DualMma::WarpCount::kCount;

  struct Params {
    cutlass::gemm::GemmCoord problem_size;
    cute::Shape<std::int32_t, std::int32_t, std::int32_t> problem_shape;
    typename DualMma::IteratorA::Params params_weight;
    typename DualMma::IteratorB0::Params params_low;
    typename DualMma::IteratorB1::Params params_high;
    typename FusionCallbacks::Params output_op;
    ElementWeight* weight;
    ElementLow* low;
    ElementHigh* high;
    bool mainloop_only;

    Params(
        cutlass::gemm::GemmCoord problem_size_,
        typename EVT::Arguments const& epilogue,
        ElementWeight* weight_,
        ElementLow* low_,
        ElementHigh* high_,
        bool mainloop_only_)
        : problem_size(problem_size_),
          problem_shape(
              {problem_size_.m(), problem_size_.n(), std::int32_t(1)}),
          params_weight(cutlass::layout::RowMajor(problem_size_.k())),
          params_low(cutlass::layout::ColumnMajor(problem_size_.k())),
          params_high(cutlass::layout::ColumnMajor(problem_size_.k())),
          output_op(FusionCallbacks::to_underlying_arguments(
              problem_size_, epilogue, nullptr)),
          weight(weight_),
          low(low_),
          high(high_),
          mainloop_only(mainloop_only_) {}
  };

  union SharedStorage {
    typename DualMma::SharedStorage main_loop;
    typename Epilogue::SharedStorage epilogue;
  };

  CUTLASS_DEVICE void operator()(
      Params const& params, SharedStorage& shared_storage) {
    const int tile_m = static_cast<int>(blockIdx.x);
    const int tile_n = static_cast<int>(blockIdx.y);
    if (tile_m * ThreadblockShape::kM >= params.problem_size.m() ||
        tile_n * ThreadblockShape::kN >= params.problem_size.n()) {
      return;
    }

    const cutlass::MatrixCoord weight_offset{
        tile_m * ThreadblockShape::kM, 0};
    const cutlass::MatrixCoord activation_offset{
        0, tile_n * ThreadblockShape::kN};
    const int thread_idx = static_cast<int>(threadIdx.x);

    typename DualMma::IteratorA weight_iterator(
        params.params_weight, params.weight,
        {params.problem_size.m(), params.problem_size.k()},
        thread_idx, weight_offset, nullptr);
    typename DualMma::IteratorB0 low_iterator(
        params.params_low, params.low,
        {params.problem_size.k(), params.problem_size.n()},
        thread_idx, activation_offset, nullptr);
    typename DualMma::IteratorB1 high_iterator(
        params.params_high, params.high,
        {params.problem_size.k(), params.problem_size.n()},
        thread_idx, activation_offset, nullptr);

    const int warp_idx = cutlass::canonical_warp_idx_sync();
    const int lane_idx = thread_idx & 31;
    DualMma mma(
        shared_storage.main_loop, thread_idx, warp_idx, lane_idx);
    typename DualMma::FragmentC low_accumulator;
    typename DualMma::FragmentC high_accumulator;
    low_accumulator.clear();
    high_accumulator.clear();
    const int k_iterations =
        (params.problem_size.k() + ThreadblockShape::kK - 1) /
        ThreadblockShape::kK;
    mma(
        k_iterations, low_accumulator, high_accumulator,
        weight_iterator, low_iterator, high_iterator,
        low_accumulator, high_accumulator);

    // q = low_u4 + 16 * high_s4.  Combine while both results are still
    // exact INT32 fragments, before any FP32 scaling or BF16 rounding.
    CUTLASS_PRAGMA_UNROLL
    for (int index = 0; index < DualMma::FragmentC::kElements; ++index) {
      low_accumulator[index] += 16 * high_accumulator[index];
    }
    if (params.mainloop_only) {
      return;
    }

    Epilogue epilogue(
        params.output_op, shared_storage.epilogue,
        thread_idx, warp_idx, lane_idx);
    epilogue(
        low_accumulator,
        cutlass::gemm::GemmCoord(tile_m, tile_n, 0),
        params.problem_shape, thread_idx);
  }
};

template <int Stages, int Splits>
struct DualPlaneSplitKKernel {
  using DualMma = typename DualMmaConfig<Stages>::DualMma;
  static constexpr int kThreadCount = 32 * DualMma::WarpCount::kCount;

  struct Params {
    cutlass::gemm::GemmCoord problem_size;
    cute::Shape<std::int32_t, std::int32_t, std::int32_t> problem_shape;
    typename DualMma::IteratorA::Params params_weight;
    typename DualMma::IteratorB0::Params params_low;
    typename DualMma::IteratorB1::Params params_high;
    typename PartialFusionCallbacks::Params output_op;
    ElementWeight* weight;
    ElementLow* low;
    ElementHigh* high;
    ElementAccumulator* workspace;

    Params(
        cutlass::gemm::GemmCoord problem_size_,
        typename PartialEVT::Arguments const& epilogue,
        ElementWeight* weight_, ElementLow* low_, ElementHigh* high_,
        ElementAccumulator* workspace_)
        : problem_size(problem_size_),
          problem_shape(
              {problem_size_.m(), problem_size_.n(), std::int32_t(1)}),
          params_weight(cutlass::layout::RowMajor(problem_size_.k())),
          params_low(cutlass::layout::ColumnMajor(problem_size_.k())),
          params_high(cutlass::layout::ColumnMajor(problem_size_.k())),
          output_op(PartialFusionCallbacks::to_underlying_arguments(
              problem_size_, epilogue, nullptr)),
          weight(weight_), low(low_), high(high_), workspace(workspace_) {}
  };

  union SharedStorage {
    typename DualMma::SharedStorage main_loop;
    typename PartialEpilogue::SharedStorage epilogue;
  };

  CUTLASS_DEVICE void operator()(
      Params const& params, SharedStorage& shared_storage) {
    static_assert(Splits == 2 || Splits == 4, "unsupported Split-K count");
    const int tile_m = static_cast<int>(blockIdx.x);
    const int tile_n = static_cast<int>(blockIdx.y);
    const int split = static_cast<int>(blockIdx.z);
    if (tile_m * ThreadblockShape::kM >= params.problem_size.m() ||
        tile_n * ThreadblockShape::kN >= params.problem_size.n()) {
      return;
    }
    const int split_k = params.problem_size.k() / Splits;
    const int k_begin = split * split_k;
    const cutlass::MatrixCoord weight_offset{
        tile_m * ThreadblockShape::kM, k_begin};
    const cutlass::MatrixCoord activation_offset{
        k_begin, tile_n * ThreadblockShape::kN};
    const int thread_idx = static_cast<int>(threadIdx.x);
    typename DualMma::IteratorA weight_iterator(
        params.params_weight, params.weight,
        {params.problem_size.m(), params.problem_size.k()},
        thread_idx, weight_offset, nullptr);
    typename DualMma::IteratorB0 low_iterator(
        params.params_low, params.low,
        {params.problem_size.k(), params.problem_size.n()},
        thread_idx, activation_offset, nullptr);
    typename DualMma::IteratorB1 high_iterator(
        params.params_high, params.high,
        {params.problem_size.k(), params.problem_size.n()},
        thread_idx, activation_offset, nullptr);
    const int warp_idx = cutlass::canonical_warp_idx_sync();
    const int lane_idx = thread_idx & 31;
    DualMma mma(shared_storage.main_loop, thread_idx, warp_idx, lane_idx);
    typename DualMma::FragmentC low_accumulator;
    typename DualMma::FragmentC high_accumulator;
    low_accumulator.clear();
    high_accumulator.clear();
    const int k_iterations = split_k / ThreadblockShape::kK;
    mma(k_iterations, low_accumulator, high_accumulator,
        weight_iterator, low_iterator, high_iterator,
        low_accumulator, high_accumulator);
    CUTLASS_PRAGMA_UNROLL
    for (int index = 0; index < DualMma::FragmentC::kElements; ++index) {
      low_accumulator[index] += 16 * high_accumulator[index];
    }
    typename PartialFusionCallbacks::Params split_output = params.output_op;
    split_output.op_1.ptr_aux =
        params.workspace +
        static_cast<std::int64_t>(split) * params.problem_size.m() *
            params.problem_size.n();
    PartialEpilogue epilogue(
        split_output, shared_storage.epilogue,
        thread_idx, warp_idx, lane_idx);
    epilogue(
        low_accumulator,
        cutlass::gemm::GemmCoord(tile_m, tile_n, 0),
        params.problem_shape, thread_idx);
  }
};

template <int Splits>
__global__ void reduce_dual_plane_splitk_residual_kernel(
    const ElementAccumulator* __restrict__ workspace,
    const float* __restrict__ input_scale,
    const float* __restrict__ weight_scale,
    const __nv_bfloat16* __restrict__ residual,
    __nv_bfloat16* __restrict__ output, int m, int n) {
  const int index = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int total = m * n;
  if (index >= total) {
    return;
  }
  ElementAccumulator accumulator = workspace[index];
  CUTLASS_PRAGMA_UNROLL
  for (int split = 1; split < Splits; ++split) {
    accumulator += workspace[split * total + index];
  }
  const int row = index / n;
  const int column = index - row * n;
  float projected = __fmul_rn(
      static_cast<float>(accumulator), weight_scale[column]);
  projected = __fmul_rn(projected, input_scale[row]);
  const __nv_bfloat16 rounded = __float2bfloat16_rn(projected);
  output[index] = __float2bfloat16_rn(__fadd_rn(
      __bfloat162float(rounded), __bfloat162float(residual[index])));
}

// Fixed pi0.5 Prefix-Down reduction.  The generic kernel derives row/column
// with an integer divide for every one of the 544*2048 output elements and
// moves one scalar per thread.  This exact-shape successor maps row directly
// to grid.y and consumes four adjacent columns per thread.  It preserves the
// scalar split accumulation, FP32 multiply order, intermediate BF16 rounding,
// residual addition, and final BF16 rounding exactly; only address generation
// and global-memory transaction width change.
template <int Splits>
__global__ void reduce_dual_plane_splitk_residual_m544n2048_vec4_kernel(
    const ElementAccumulator* __restrict__ workspace,
    const float* __restrict__ input_scale,
    const float* __restrict__ weight_scale,
    const __nv_bfloat16* __restrict__ residual,
    __nv_bfloat16* __restrict__ output) {
  constexpr int kM = 544;
  constexpr int kN = 2048;
  constexpr int kVector = 4;
  const int row = static_cast<int>(blockIdx.y);
  const int column =
      (static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x) * kVector;
  if (row >= kM || column >= kN) {
    return;
  }
  const int base = row * kN + column;
  int4 accumulator =
      *reinterpret_cast<const int4*>(workspace + base);
  CUTLASS_PRAGMA_UNROLL
  for (int split = 1; split < Splits; ++split) {
    const int4 partial = *reinterpret_cast<const int4*>(
        workspace + split * kM * kN + base);
    accumulator.x += partial.x;
    accumulator.y += partial.y;
    accumulator.z += partial.z;
    accumulator.w += partial.w;
  }
  const float4 weights =
      *reinterpret_cast<const float4*>(weight_scale + column);
  const float row_scale = input_scale[row];
  const __nv_bfloat162 residual01 =
      *reinterpret_cast<const __nv_bfloat162*>(residual + base);
  const __nv_bfloat162 residual23 =
      *reinterpret_cast<const __nv_bfloat162*>(residual + base + 2);
  const int accumulators[4] = {
      accumulator.x, accumulator.y, accumulator.z, accumulator.w};
  const float weight_scales[4] = {
      weights.x, weights.y, weights.z, weights.w};
  const __nv_bfloat16 residuals[4] = {
      residual01.x, residual01.y, residual23.x, residual23.y};
  __nv_bfloat16 results[4];
  CUTLASS_PRAGMA_UNROLL
  for (int item = 0; item < kVector; ++item) {
    float projected = __fmul_rn(
        static_cast<float>(accumulators[item]), weight_scales[item]);
    projected = __fmul_rn(projected, row_scale);
    const __nv_bfloat16 rounded = __float2bfloat16_rn(projected);
    results[item] = __float2bfloat16_rn(__fadd_rn(
        __bfloat162float(rounded), __bfloat162float(residuals[item])));
  }
  *reinterpret_cast<__nv_bfloat162*>(output + base) =
      __halves2bfloat162(results[0], results[1]);
  *reinterpret_cast<__nv_bfloat162*>(output + base + 2) =
      __halves2bfloat162(results[2], results[3]);
}

template <int Stages>
struct DualPlaneKernelM32 {
  using DualMma = typename DualMmaConfigM32<Stages>::DualMma;
  using ThreadblockSwizzle =
      cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>;
  static constexpr int kThreadCount = 32 * DualMma::WarpCount::kCount;

  struct Params {
    cutlass::gemm::GemmCoord problem_size;
    cute::Shape<std::int32_t, std::int32_t, std::int32_t> problem_shape;
    typename DualMma::IteratorA::Params params_weight;
    typename DualMma::IteratorB0::Params params_low;
    typename DualMma::IteratorB1::Params params_high;
    typename FusionCallbacksM32::Params output_op;
    ElementWeight* weight;
    ElementLow* low;
    ElementHigh* high;

    Params(
        cutlass::gemm::GemmCoord problem_size_,
        typename EVTM32::Arguments const& epilogue,
        ElementWeight* weight_, ElementLow* low_, ElementHigh* high_)
        : problem_size(problem_size_),
          problem_shape(
              {problem_size_.m(), problem_size_.n(), std::int32_t(1)}),
          params_weight(cutlass::layout::RowMajor(problem_size_.k())),
          params_low(cutlass::layout::ColumnMajor(problem_size_.k())),
          params_high(cutlass::layout::ColumnMajor(problem_size_.k())),
          output_op(FusionCallbacksM32::to_underlying_arguments(
              problem_size_, epilogue, nullptr)),
          weight(weight_), low(low_), high(high_) {}
  };

  union SharedStorage {
    typename DualMma::SharedStorage main_loop;
    typename EpilogueM32::SharedStorage epilogue;
  };

  CUTLASS_DEVICE void operator()(
      Params const& params, SharedStorage& shared_storage) {
    const int tile_m = static_cast<int>(blockIdx.x);
    const int tile_n = static_cast<int>(blockIdx.y);
    if (tile_m * ThreadblockShape::kM >= params.problem_size.m() ||
        tile_n * ThreadblockShape::kN >= params.problem_size.n()) {
      return;
    }
    const cutlass::MatrixCoord weight_offset{
        tile_m * ThreadblockShape::kM, 0};
    const cutlass::MatrixCoord activation_offset{
        0, tile_n * ThreadblockShape::kN};
    const int thread_idx = static_cast<int>(threadIdx.x);
    typename DualMma::IteratorA weight_iterator(
        params.params_weight, params.weight,
        {params.problem_size.m(), params.problem_size.k()},
        thread_idx, weight_offset, nullptr);
    typename DualMma::IteratorB0 low_iterator(
        params.params_low, params.low,
        {params.problem_size.k(), params.problem_size.n()},
        thread_idx, activation_offset, nullptr);
    typename DualMma::IteratorB1 high_iterator(
        params.params_high, params.high,
        {params.problem_size.k(), params.problem_size.n()},
        thread_idx, activation_offset, nullptr);

    const int warp_idx = cutlass::canonical_warp_idx_sync();
    const int lane_idx = thread_idx & 31;
    DualMma mma(shared_storage.main_loop, thread_idx, warp_idx, lane_idx);
    typename DualMma::FragmentC low_accumulator;
    typename DualMma::FragmentC high_accumulator;
    low_accumulator.clear();
    high_accumulator.clear();
    const int k_iterations =
        (params.problem_size.k() + ThreadblockShape::kK - 1) /
        ThreadblockShape::kK;
    mma(k_iterations, low_accumulator, high_accumulator,
        weight_iterator, low_iterator, high_iterator,
        low_accumulator, high_accumulator);
    CUTLASS_PRAGMA_UNROLL
    for (int index = 0; index < DualMma::FragmentC::kElements; ++index) {
      low_accumulator[index] += 16 * high_accumulator[index];
    }
    EpilogueM32 epilogue(
        params.output_op, shared_storage.epilogue,
        thread_idx, warp_idx, lane_idx);
    epilogue(
        low_accumulator,
        cutlass::gemm::GemmCoord(tile_m, tile_n, 0),
        params.problem_shape, thread_idx);
  }
};

template <int Stages>
void launch_dual_plane(
    typename EVT::Arguments const& callbacks,
    ElementWeight* weight, ElementLow* low, ElementHigh* high,
    int n, int m, int logical_k, bool mainloop_only,
    cudaStream_t stream) {
  using Kernel = DualPlaneKernel<Stages>;
  typename Kernel::Params params(
      {n, m, logical_k}, callbacks,
      weight, low, high, mainloop_only);
  const dim3 grid(
      (n + ThreadblockShape::kM - 1) / ThreadblockShape::kM,
      (m + ThreadblockShape::kN - 1) / ThreadblockShape::kN);
  constexpr std::size_t shared_bytes =
      sizeof(typename Kernel::SharedStorage);
  static_assert(
      shared_bytes <= 163840,
      "dual-INT4 W4A8 shared memory exceeds A100 limit");
  const auto kernel = cutlass::Kernel<Kernel>;
  if constexpr (shared_bytes >= 48 * 1024) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(shared_bytes)));
  }
  kernel<<<grid, Kernel::kThreadCount, shared_bytes, stream>>>(params);
}

template <int Stages>
void launch_dual_plane_m32(
    typename EVTM32::Arguments const& callbacks,
    ElementWeight* weight, ElementLow* low, ElementHigh* high,
    int n, int m, int logical_k, cudaStream_t stream) {
  using Kernel = DualPlaneKernelM32<Stages>;
  typename Kernel::Params params(
      {n, m, logical_k}, callbacks, weight, low, high);
  const dim3 grid(
      (n + ThreadblockShape::kM - 1) / ThreadblockShape::kM,
      (m + ThreadblockShape::kN - 1) / ThreadblockShape::kN);
  constexpr std::size_t shared_bytes = sizeof(typename Kernel::SharedStorage);
  static_assert(
      shared_bytes <= 163840,
      "M32 dual-INT4 W4A8 shared memory exceeds A100 limit");
  const auto kernel = cutlass::Kernel<Kernel>;
  if constexpr (shared_bytes >= 48 * 1024) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(shared_bytes)));
  }
  kernel<<<grid, Kernel::kThreadCount, shared_bytes, stream>>>(params);
}

template <int Stages, int Splits>
void launch_dual_plane_splitk(
    typename PartialEVT::Arguments const& callbacks,
    ElementWeight* weight, ElementLow* low, ElementHigh* high,
    ElementAccumulator* workspace, int n, int m, int logical_k,
    cudaStream_t stream) {
  using Kernel = DualPlaneSplitKKernel<Stages, Splits>;
  typename Kernel::Params params(
      {n, m, logical_k}, callbacks, weight, low, high, workspace);
  const dim3 grid(
      (n + ThreadblockShape::kM - 1) / ThreadblockShape::kM,
      (m + ThreadblockShape::kN - 1) / ThreadblockShape::kN,
      Splits);
  constexpr std::size_t shared_bytes = sizeof(typename Kernel::SharedStorage);
  static_assert(
      shared_bytes <= 163840,
      "Split-K dual-INT4 W4A8 shared memory exceeds A100 limit");
  const auto kernel = cutlass::Kernel<Kernel>;
  if constexpr (shared_bytes >= 48 * 1024) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(shared_bytes)));
  }
  kernel<<<grid, Kernel::kThreadCount, shared_bytes, stream>>>(params);
}

}  // namespace dyq_dual_int4_w4a8

void cutlass_w4a8_dual_int4_splitk_residual_out_cuda(
    torch::Tensor low_plane, torch::Tensor high_plane,
    torch::Tensor input_scale, torch::Tensor packed_weight,
    torch::Tensor weight_scale, torch::Tensor residual,
    torch::Tensor workspace, torch::Tensor output,
    std::int64_t logical_k, std::int64_t splits,
    std::int64_t pipeline_stages) {
  using namespace dyq_dual_int4_w4a8;
  TORCH_CHECK(
      low_plane.is_cuda() && high_plane.is_cuda() && input_scale.is_cuda() &&
          packed_weight.is_cuda() && weight_scale.is_cuda() &&
          residual.is_cuda() && workspace.is_cuda() && output.is_cuda(),
      "Split-K dual-INT4 W4A8 tensors must be CUDA");
  TORCH_CHECK(
      low_plane.is_contiguous() && high_plane.is_contiguous() &&
          input_scale.is_contiguous() && packed_weight.is_contiguous() &&
          weight_scale.is_contiguous() && residual.is_contiguous() &&
          workspace.is_contiguous() && output.is_contiguous(),
      "Split-K dual-INT4 W4A8 tensors must be contiguous");
  TORCH_CHECK(
      low_plane.scalar_type() == torch::kUInt8 &&
          high_plane.scalar_type() == torch::kUInt8 &&
          packed_weight.scalar_type() == torch::kUInt8 &&
          input_scale.scalar_type() == torch::kFloat32 &&
          weight_scale.scalar_type() == torch::kFloat32 &&
          residual.scalar_type() == torch::kBFloat16 &&
          workspace.scalar_type() == torch::kInt32 &&
          output.scalar_type() == torch::kBFloat16,
      "invalid Split-K dual-INT4 W4A8 dtypes");
  const int m = static_cast<int>(low_plane.size(0));
  const int n = static_cast<int>(packed_weight.size(0));
  TORCH_CHECK(
      (splits == 2 || splits == 4) && logical_k % (splits * 128) == 0 &&
          high_plane.sizes() == low_plane.sizes() &&
          low_plane.size(1) * 2 == logical_k &&
          packed_weight.size(1) * 2 == logical_k &&
          input_scale.numel() == m && weight_scale.numel() == n &&
          residual.sizes() == torch::IntArrayRef({m, n}) &&
          output.sizes() == torch::IntArrayRef({m, n}) &&
          workspace.numel() >= splits * m * n,
      "invalid Split-K dual-INT4 W4A8 shapes");
  TORCH_CHECK(
      pipeline_stages == 3 || pipeline_stages == 4,
      "Split-K dual-INT4 pipeline stages must be 3 or 4");
  c10::cuda::CUDAGuard guard(low_plane.device());
  auto* low = reinterpret_cast<ElementLow*>(low_plane.data_ptr<std::uint8_t>());
  auto* high = reinterpret_cast<ElementHigh*>(high_plane.data_ptr<std::uint8_t>());
  auto* weight = reinterpret_cast<ElementWeight*>(
      packed_weight.data_ptr<std::uint8_t>());
  auto* partials = workspace.data_ptr<ElementAccumulator>();
  typename PartialAccum::Arguments accumulator_args{};
  typename PartialStore::Arguments store_args{};
  store_args.ptr_aux = partials;
  store_args.dAux = decltype(store_args.dAux){
      cute::_1{}, std::int64_t(n), std::int64_t(m) * n};
  typename PartialEVT::Arguments callbacks{};
  callbacks.op_0 = accumulator_args;
  callbacks.op_1 = store_args;
  const auto stream = c10::cuda::getCurrentCUDAStream();
  if (splits == 2) {
    if (pipeline_stages == 3) {
      launch_dual_plane_splitk<3, 2>(
          callbacks, weight, low, high, partials, n, m,
          static_cast<int>(logical_k), stream);
    } else {
      launch_dual_plane_splitk<4, 2>(
          callbacks, weight, low, high, partials, n, m,
          static_cast<int>(logical_k), stream);
    }
    constexpr int threads = 256;
    if (m == 544 && n == 2048) {
      const dim3 grid(2, 544, 1);
      reduce_dual_plane_splitk_residual_m544n2048_vec4_kernel<2>
          <<<grid, threads, 0, stream>>>(
              partials, input_scale.data_ptr<float>(),
              weight_scale.data_ptr<float>(),
              reinterpret_cast<const __nv_bfloat16*>(
                  residual.data_ptr<at::BFloat16>()),
              reinterpret_cast<__nv_bfloat16*>(
                  output.data_ptr<at::BFloat16>()));
    } else {
      const int blocks = (m * n + threads - 1) / threads;
      reduce_dual_plane_splitk_residual_kernel<2>
          <<<blocks, threads, 0, stream>>>(
              partials, input_scale.data_ptr<float>(),
              weight_scale.data_ptr<float>(),
              reinterpret_cast<const __nv_bfloat16*>(
                  residual.data_ptr<at::BFloat16>()),
              reinterpret_cast<__nv_bfloat16*>(
                  output.data_ptr<at::BFloat16>()),
              m, n);
    }
  } else {
    if (pipeline_stages == 3) {
      launch_dual_plane_splitk<3, 4>(
          callbacks, weight, low, high, partials, n, m,
          static_cast<int>(logical_k), stream);
    } else {
      launch_dual_plane_splitk<4, 4>(
          callbacks, weight, low, high, partials, n, m,
          static_cast<int>(logical_k), stream);
    }
    constexpr int threads = 256;
    if (m == 544 && n == 2048) {
      const dim3 grid(2, 544, 1);
      reduce_dual_plane_splitk_residual_m544n2048_vec4_kernel<4>
          <<<grid, threads, 0, stream>>>(
              partials, input_scale.data_ptr<float>(),
              weight_scale.data_ptr<float>(),
              reinterpret_cast<const __nv_bfloat16*>(
                  residual.data_ptr<at::BFloat16>()),
              reinterpret_cast<__nv_bfloat16*>(
                  output.data_ptr<at::BFloat16>()));
    } else {
      const int blocks = (m * n + threads - 1) / threads;
      reduce_dual_plane_splitk_residual_kernel<4>
          <<<blocks, threads, 0, stream>>>(
              partials, input_scale.data_ptr<float>(),
              weight_scale.data_ptr<float>(),
              reinterpret_cast<const __nv_bfloat16*>(
                  residual.data_ptr<at::BFloat16>()),
              reinterpret_cast<__nv_bfloat16*>(
                  output.data_ptr<at::BFloat16>()),
              m, n);
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void cutlass_w4a8_dual_int4_scaled_out_cuda(
    torch::Tensor low_plane, torch::Tensor high_plane,
    torch::Tensor input_scale, torch::Tensor packed_weight,
    torch::Tensor weight_scale, torch::Tensor output,
    std::int64_t logical_k, bool mainloop_only, bool disable_scales,
    std::int64_t pipeline_stages) {
  using namespace dyq_dual_int4_w4a8;
  TORCH_CHECK(
      low_plane.is_cuda() && high_plane.is_cuda() &&
          input_scale.is_cuda() && packed_weight.is_cuda() &&
          weight_scale.is_cuda() && output.is_cuda(),
      "dual-INT4 W4A8 tensors must be CUDA");
  TORCH_CHECK(
      low_plane.is_contiguous() && high_plane.is_contiguous() &&
          input_scale.is_contiguous() && packed_weight.is_contiguous() &&
          weight_scale.is_contiguous() && output.is_contiguous(),
      "dual-INT4 W4A8 tensors must be contiguous");
  TORCH_CHECK(
      low_plane.scalar_type() == torch::kUInt8 &&
          high_plane.scalar_type() == torch::kUInt8 &&
          packed_weight.scalar_type() == torch::kUInt8 &&
          input_scale.scalar_type() == torch::kFloat32 &&
          weight_scale.scalar_type() == torch::kFloat32 &&
          output.scalar_type() == torch::kBFloat16,
      "invalid dual-INT4 W4A8 dtypes");
  TORCH_CHECK(
      logical_k > 0 && logical_k % 128 == 0 &&
          low_plane.dim() == 2 && high_plane.sizes() == low_plane.sizes() &&
          low_plane.size(1) * 2 == logical_k &&
          packed_weight.dim() == 2 &&
          packed_weight.size(1) * 2 == logical_k,
      "invalid dual-INT4 W4A8 packed shape");
  TORCH_CHECK(
      pipeline_stages == 3 || pipeline_stages == 4,
      "dual-INT4 W4A8 pipeline stages must be 3 or 4");
  const auto m = low_plane.size(0);
  const auto n = packed_weight.size(0);
  TORCH_CHECK(
      input_scale.numel() == m && weight_scale.numel() == n &&
          output.sizes() == torch::IntArrayRef({m, n}),
      "dual-INT4 W4A8 scale/output shape mismatch");
  const auto device = low_plane.device();
  TORCH_CHECK(
      high_plane.device() == device && input_scale.device() == device &&
          packed_weight.device() == device && weight_scale.device() == device &&
          output.device() == device,
      "dual-INT4 W4A8 tensors must share one device");

  c10::cuda::CUDAGuard guard(device);
  auto* low = reinterpret_cast<ElementLow*>(
      low_plane.data_ptr<std::uint8_t>());
  auto* high = reinterpret_cast<ElementHigh*>(
      high_plane.data_ptr<std::uint8_t>());
  auto* weight = reinterpret_cast<ElementWeight*>(
      packed_weight.data_ptr<std::uint8_t>());
  auto* result = reinterpret_cast<ElementOutput*>(
      output.data_ptr<at::BFloat16>());

  // Visitor coordinates are transposed [N,M]. Build every tree node
  // explicitly; the CUTLASS aggregate order is ChildOps..., NodeOp.
  typename Accum::Arguments accumulator_args{};
  typename WeightScale::Arguments weight_args{};
  weight_args.ptr_col =
      disable_scales ? nullptr : weight_scale.data_ptr<float>();
  weight_args.null_default = 1.0f;
  weight_args.dCol = decltype(weight_args.dCol){
      cute::_1{}, cute::_0{}, std::int64_t(n)};
  typename Multiply::Arguments multiply_weight_op{};
  typename MultiplyWeight::Arguments multiply_weight_args{};
  multiply_weight_args.op_0 = accumulator_args;
  multiply_weight_args.op_1 = weight_args;
  multiply_weight_args.op_2 = multiply_weight_op;

  typename InputScale::Arguments input_args{};
  input_args.ptr_row =
      disable_scales ? nullptr : input_scale.data_ptr<float>();
  input_args.null_default = 1.0f;
  input_args.dRow = decltype(input_args.dRow){
      cute::_0{}, cute::_1{}, std::int64_t(m)};
  typename Multiply::Arguments multiply_input_op{};
  typename MultiplyInput::Arguments multiply_input_args{};
  multiply_input_args.op_0 = multiply_weight_args;
  multiply_input_args.op_1 = input_args;
  multiply_input_args.op_2 = multiply_input_op;

  typename Store::Arguments store_args{};
  store_args.ptr_aux = result;
  store_args.dAux = decltype(store_args.dAux){
      cute::_1{}, std::int64_t(n), std::int64_t(m) * n};
  typename EVT::Arguments callbacks{};
  callbacks.op_0 = multiply_input_args;
  callbacks.op_1 = store_args;
  const auto stream = c10::cuda::getCurrentCUDAStream();
  if (pipeline_stages == 3) {
    launch_dual_plane<3>(
        callbacks, weight, low, high, static_cast<int>(n),
        static_cast<int>(m), static_cast<int>(logical_k),
        mainloop_only, stream);
  } else {
    launch_dual_plane<4>(
        callbacks, weight, low, high, static_cast<int>(n),
        static_cast<int>(m), static_cast<int>(logical_k),
        mainloop_only, stream);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void cutlass_w4a8_dual_int4_scaled_residual_out_cuda(
    torch::Tensor low_plane, torch::Tensor high_plane,
    torch::Tensor input_scale, torch::Tensor packed_weight,
    torch::Tensor weight_scale, torch::Tensor residual,
    torch::Tensor output, std::int64_t logical_k,
    std::int64_t pipeline_stages, bool warp_m32) {
  using namespace dyq_dual_int4_w4a8;
  TORCH_CHECK(
      low_plane.is_cuda() && high_plane.is_cuda() &&
          input_scale.is_cuda() && packed_weight.is_cuda() &&
          weight_scale.is_cuda() && residual.is_cuda() && output.is_cuda(),
      "dual-INT4 residual W4A8 tensors must be CUDA");
  TORCH_CHECK(
      low_plane.is_contiguous() && high_plane.is_contiguous() &&
          input_scale.is_contiguous() && packed_weight.is_contiguous() &&
          weight_scale.is_contiguous() && residual.is_contiguous() &&
          output.is_contiguous(),
      "dual-INT4 residual W4A8 tensors must be contiguous");
  TORCH_CHECK(
      low_plane.scalar_type() == torch::kUInt8 &&
          high_plane.scalar_type() == torch::kUInt8 &&
          packed_weight.scalar_type() == torch::kUInt8 &&
          input_scale.scalar_type() == torch::kFloat32 &&
          weight_scale.scalar_type() == torch::kFloat32 &&
          residual.scalar_type() == torch::kBFloat16 &&
          output.scalar_type() == torch::kBFloat16,
      "invalid dual-INT4 residual W4A8 dtypes");
  TORCH_CHECK(
      logical_k > 0 && logical_k % 128 == 0 &&
          low_plane.dim() == 2 && high_plane.sizes() == low_plane.sizes() &&
          low_plane.size(1) * 2 == logical_k &&
          packed_weight.dim() == 2 &&
          packed_weight.size(1) * 2 == logical_k,
      "invalid dual-INT4 residual W4A8 packed shape");
  TORCH_CHECK(
      pipeline_stages == 3 || pipeline_stages == 4,
      "dual-INT4 residual W4A8 pipeline stages must be 3 or 4");
  const auto m = low_plane.size(0);
  const auto n = packed_weight.size(0);
  TORCH_CHECK(
      input_scale.numel() == m && weight_scale.numel() == n &&
          residual.sizes() == torch::IntArrayRef({m, n}) &&
          output.sizes() == torch::IntArrayRef({m, n}),
      "dual-INT4 residual W4A8 scale/output shape mismatch");
  const auto device = low_plane.device();
  TORCH_CHECK(
      high_plane.device() == device && input_scale.device() == device &&
          packed_weight.device() == device && weight_scale.device() == device &&
          residual.device() == device && output.device() == device,
      "dual-INT4 residual W4A8 tensors must share one device");

  c10::cuda::CUDAGuard guard(device);
  auto* low = reinterpret_cast<ElementLow*>(
      low_plane.data_ptr<std::uint8_t>());
  auto* high = reinterpret_cast<ElementHigh*>(
      high_plane.data_ptr<std::uint8_t>());
  auto* weight = reinterpret_cast<ElementWeight*>(
      packed_weight.data_ptr<std::uint8_t>());
  auto* residual_pointer = reinterpret_cast<ElementOutput*>(
      residual.data_ptr<at::BFloat16>());
  auto* result = reinterpret_cast<ElementOutput*>(
      output.data_ptr<at::BFloat16>());

  if (warp_m32) {
    typename AccumM32::Arguments accumulator_args{};
    typename WeightScaleM32::Arguments weight_args{};
    weight_args.ptr_col = weight_scale.data_ptr<float>();
    weight_args.null_default = 1.0f;
    weight_args.dCol = decltype(weight_args.dCol){
        cute::_1{}, cute::_0{}, std::int64_t(n)};
    typename MultiplyM32::Arguments multiply_weight_op{};
    typename MultiplyWeightM32::Arguments multiply_weight_args{};
    multiply_weight_args.op_0 = accumulator_args;
    multiply_weight_args.op_1 = weight_args;
    multiply_weight_args.op_2 = multiply_weight_op;

    typename InputScaleM32::Arguments input_args{};
    input_args.ptr_row = input_scale.data_ptr<float>();
    input_args.null_default = 1.0f;
    input_args.dRow = decltype(input_args.dRow){
        cute::_0{}, cute::_1{}, std::int64_t(m)};
    typename MultiplyM32::Arguments multiply_input_op{};
    typename MultiplyInputM32::Arguments multiply_input_args{};
    multiply_input_args.op_0 = multiply_weight_args;
    multiply_input_args.op_1 = input_args;
    multiply_input_args.op_2 = multiply_input_op;

    typename StoreM32::Arguments store_args{};
    store_args.ptr_aux = result;
    store_args.ptr_residual = residual_pointer;
    store_args.dAux = decltype(store_args.dAux){
        cute::_1{}, std::int64_t(n), std::int64_t(m) * n};
    typename EVTM32::Arguments callbacks{};
    callbacks.op_0 = multiply_input_args;
    callbacks.op_1 = store_args;
    const auto stream = c10::cuda::getCurrentCUDAStream();
    if (pipeline_stages == 3) {
      launch_dual_plane_m32<3>(
          callbacks, weight, low, high, static_cast<int>(n),
          static_cast<int>(m), static_cast<int>(logical_k), stream);
    } else {
      launch_dual_plane_m32<4>(
          callbacks, weight, low, high, static_cast<int>(n),
          static_cast<int>(m), static_cast<int>(logical_k), stream);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }

  typename Accum::Arguments accumulator_args{};
  typename WeightScale::Arguments weight_args{};
  weight_args.ptr_col = weight_scale.data_ptr<float>();
  weight_args.null_default = 1.0f;
  weight_args.dCol = decltype(weight_args.dCol){
      cute::_1{}, cute::_0{}, std::int64_t(n)};
  typename Multiply::Arguments multiply_weight_op{};
  typename MultiplyWeight::Arguments multiply_weight_args{};
  multiply_weight_args.op_0 = accumulator_args;
  multiply_weight_args.op_1 = weight_args;
  multiply_weight_args.op_2 = multiply_weight_op;

  typename InputScale::Arguments input_args{};
  input_args.ptr_row = input_scale.data_ptr<float>();
  input_args.null_default = 1.0f;
  input_args.dRow = decltype(input_args.dRow){
      cute::_0{}, cute::_1{}, std::int64_t(m)};
  typename Multiply::Arguments multiply_input_op{};
  typename MultiplyInput::Arguments multiply_input_args{};
  multiply_input_args.op_0 = multiply_weight_args;
  multiply_input_args.op_1 = input_args;
  multiply_input_args.op_2 = multiply_input_op;

  typename Store::Arguments store_args{};
  store_args.ptr_aux = result;
  store_args.ptr_residual = residual_pointer;
  store_args.dAux = decltype(store_args.dAux){
      cute::_1{}, std::int64_t(n), std::int64_t(m) * n};
  typename EVT::Arguments callbacks{};
  callbacks.op_0 = multiply_input_args;
  callbacks.op_1 = store_args;
  const auto stream = c10::cuda::getCurrentCUDAStream();
  if (pipeline_stages == 3) {
    launch_dual_plane<3>(
        callbacks, weight, low, high, static_cast<int>(n),
        static_cast<int>(m), static_cast<int>(logical_k), false, stream);
  } else {
    launch_dual_plane<4>(
        callbacks, weight, low, high, static_cast<int>(n),
        static_cast<int>(m), static_cast<int>(logical_k), false, stream);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void cutlass_w4a8_dual_int4_gate_up_product_out_cuda(
    torch::Tensor low_plane, torch::Tensor high_plane,
    torch::Tensor input_scale, torch::Tensor packed_weight,
    torch::Tensor weight_scale, torch::Tensor product,
    torch::Tensor tile_max, std::int64_t logical_k,
    std::int64_t pipeline_stages, bool approximate_gelu) {
  using namespace dyq_dual_int4_w4a8;
  TORCH_CHECK(
      low_plane.is_cuda() && high_plane.is_cuda() && input_scale.is_cuda() &&
          packed_weight.is_cuda() && weight_scale.is_cuda() &&
          product.is_cuda() && tile_max.is_cuda(),
      "dual-INT4 compact GateUp tensors must be CUDA");
  TORCH_CHECK(
      low_plane.is_contiguous() && high_plane.is_contiguous() &&
          input_scale.is_contiguous() && packed_weight.is_contiguous() &&
          weight_scale.is_contiguous() && product.is_contiguous() &&
          tile_max.is_contiguous(),
      "dual-INT4 compact GateUp tensors must be contiguous");
  TORCH_CHECK(
      low_plane.scalar_type() == torch::kUInt8 &&
          high_plane.scalar_type() == torch::kUInt8 &&
          packed_weight.scalar_type() == torch::kUInt8 &&
          input_scale.scalar_type() == torch::kFloat32 &&
          weight_scale.scalar_type() == torch::kFloat32 &&
          product.scalar_type() == torch::kBFloat16 &&
          tile_max.scalar_type() == torch::kFloat32,
      "invalid dual-INT4 compact GateUp dtypes");
  TORCH_CHECK(
      low_plane.sizes() == torch::IntArrayRef({544, 1024}) &&
          high_plane.sizes() == low_plane.sizes() &&
          input_scale.numel() == 544 && logical_k == 2048 &&
          packed_weight.sizes() == torch::IntArrayRef({32768, 1024}) &&
          weight_scale.numel() == 32768 &&
          product.sizes() == torch::IntArrayRef({544, 16384}) &&
          tile_max.sizes() == torch::IntArrayRef({544, 256}),
      "compact dual-INT4 GateUp supports only M544/N32768/K2048");
  TORCH_CHECK(
      pipeline_stages == 3 || pipeline_stages == 4,
      "compact dual-INT4 GateUp stages must be 3 or 4");
  const auto device = low_plane.device();
  TORCH_CHECK(
      high_plane.device() == device && input_scale.device() == device &&
          packed_weight.device() == device && weight_scale.device() == device &&
          product.device() == device && tile_max.device() == device,
      "dual-INT4 compact GateUp tensors must share one device");

  c10::cuda::CUDAGuard guard(device);
  auto* low = reinterpret_cast<ElementLow*>(low_plane.data_ptr<std::uint8_t>());
  auto* high = reinterpret_cast<ElementHigh*>(high_plane.data_ptr<std::uint8_t>());
  auto* weight = reinterpret_cast<ElementWeight*>(
      packed_weight.data_ptr<std::uint8_t>());
  auto* compact = reinterpret_cast<ElementOutput*>(
      product.data_ptr<at::BFloat16>());

  typename Accum::Arguments accumulator_args{};
  typename WeightScale::Arguments weight_args{};
  weight_args.ptr_col = weight_scale.data_ptr<float>();
  weight_args.null_default = 1.0f;
  weight_args.dCol = decltype(weight_args.dCol){
      cute::_1{}, cute::_0{}, std::int64_t(32768)};
  typename Multiply::Arguments multiply_weight_op{};
  typename MultiplyWeight::Arguments multiply_weight_args{};
  multiply_weight_args.op_0 = accumulator_args;
  multiply_weight_args.op_1 = weight_args;
  multiply_weight_args.op_2 = multiply_weight_op;

  typename InputScale::Arguments input_args{};
  input_args.ptr_row = input_scale.data_ptr<float>();
  input_args.null_default = 1.0f;
  input_args.dRow = decltype(input_args.dRow){
      cute::_0{}, cute::_1{}, std::int64_t(544)};
  typename Multiply::Arguments multiply_input_op{};
  typename MultiplyInput::Arguments multiply_input_args{};
  multiply_input_args.op_0 = multiply_weight_args;
  multiply_input_args.op_1 = input_args;
  multiply_input_args.op_2 = multiply_input_op;

  typename Store::Arguments store_args{};
  // ptr_aux only supplies the coordinate tensor's base; compact mode never
  // dereferences it through the generic store path.
  store_args.ptr_aux = compact;
  store_args.ptr_compact_product = compact;
  store_args.ptr_tile_max = tile_max.data_ptr<float>();
  store_args.approximate_gelu = approximate_gelu;
  store_args.dAux = decltype(store_args.dAux){
      cute::_1{}, std::int64_t(32768), std::int64_t(544) * 32768};
  typename EVT::Arguments callbacks{};
  callbacks.op_0 = multiply_input_args;
  callbacks.op_1 = store_args;
  const auto stream = c10::cuda::getCurrentCUDAStream();
  if (pipeline_stages == 3) {
    launch_dual_plane<3>(
        callbacks, weight, low, high, 32768, 544, 2048, false, stream);
  } else {
    launch_dual_plane<4>(
        callbacks, weight, low, high, 32768, 544, 2048, false, stream);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
