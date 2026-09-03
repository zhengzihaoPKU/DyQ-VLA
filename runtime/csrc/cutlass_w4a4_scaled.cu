#include "cutlass/cutlass.h"
#include "cutlass/gemm/device/gemm_universal.h"
#include "cutlass/gemm/device/gemm_universal_with_broadcast.h"
#include "cutlass/gemm/kernel/gemm_universal_with_visitor.h"
#include "cutlass/epilogue/thread/linear_combination_residual_block.h"
#include "cutlass/epilogue/threadblock/fusion/visitors.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/default_gemm_universal_with_visitor.h"
#include "cutlass/gemm/threadblock/mma_multistage.h"
#include "cutlass/gemm/threadblock/mma_pipelined.h"
#include "cutlass/layout/tensor_op_multiplicand_sm75.h"
#include "cutlass/transform/threadblock/predicated_tile_iterator.h"

// CUTLASS 2.x fusion visitors intentionally come before the PyTorch headers.
// PyTorch exposes several unqualified numeric/gemm symbols that otherwise
// interfere with two-phase lookup inside the legacy Ampere visitor templates.
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <cooperative_groups.h>
#include <cuda_bf16.h>

#include <cstdint>

namespace dyq_w4a4_internal {

using namespace cute;
using Element = cutlass::int4b_t;
using ElementOutput = cutlass::bfloat16_t;
using ElementAccumulator = std::int32_t;
using ElementCompute = float;
using InstructionShape = cutlass::gemm::GemmShape<16, 8, 64>;

template <typename T>
struct Identity {
  CUTLASS_HOST_DEVICE T operator()(T const& value) const { return value; }
};

// Fixed Flow M10 GateUp-product iterator.  The logical A tensor remains the
// exact BF16 GELU(Gate)*Up product, while the CUTLASS shared-memory operand is
// signed INT4.  The ten FP32 per-token scales live immediately before the
// product pointer.  Quantizing while the mainloop loads A removes the global
// packed-A4 write/read pair without changing the frozen per-token QDQ rule.
template <typename OriginalIterator>
class FlowProductA4QuantizingIterator {
 public:
  using Shape = typename OriginalIterator::Shape;
  using Element = cutlass::int4b_t;
  using Layout = cutlass::layout::RowMajor;
  using ThreadMap = typename OriginalIterator::ThreadMap;
  using Index = typename Layout::Index;
  using LongIndex = typename Layout::LongIndex;
  using TensorCoord = typename Layout::TensorCoord;
  using Pointer = Element*;
  using NonConstPointer = Element*;
  using AccessType = cutlass::AlignedArray<
      Element, OriginalIterator::AccessType::kElements,
      OriginalIterator::AccessType::kElements>;
  using Fragment = cutlass::Array<
      Element,
      ThreadMap::Iterations::kCount * ThreadMap::kElementsPerAccess>;
  using Mask = typename OriginalIterator::Mask;
  using BFloatIterator =
      cutlass::transform::threadblock::PredicatedTileIterator<
          Shape, cutlass::bfloat16_t, Layout,
          OriginalIterator::kAdvanceRank, ThreadMap, 8>;

  class Params {
   public:
    typename BFloatIterator::Params base;

    Params() = default;
    CUTLASS_HOST_DEVICE explicit Params(Layout const& layout)
        : base(cutlass::layout::RowMajor(layout.stride(0))) {}
  };

 private:
  BFloatIterator iterator_;
  const float* scales_;
  int row_base_;
  int rows_;

 public:
  FlowProductA4QuantizingIterator() = default;

  CUTLASS_HOST_DEVICE FlowProductA4QuantizingIterator(
      Params const& params, Pointer pointer, TensorCoord extent,
      int thread_id, TensorCoord const& threadblock_offset,
      int const* indices = nullptr)
      : iterator_(
            params.base,
            reinterpret_cast<cutlass::bfloat16_t*>(pointer),
            extent, thread_id, threadblock_offset, indices),
        scales_(
            reinterpret_cast<const float*>(
                reinterpret_cast<cutlass::bfloat16_t*>(pointer)) -
            10),
        row_base_(
            threadblock_offset.row() +
            ThreadMap::initial_offset(thread_id).strided()),
        rows_(extent.row()) {}

  CUTLASS_HOST_DEVICE FlowProductA4QuantizingIterator(
      Params const& params, Pointer pointer, TensorCoord extent, int thread_id)
      : FlowProductA4QuantizingIterator(
            params, pointer, extent, thread_id,
            cutlass::MatrixCoord(0, 0)) {}

  CUTLASS_HOST_DEVICE void add_pointer_offset(LongIndex offset) {
    iterator_.add_pointer_offset(offset);
  }

  CUTLASS_HOST_DEVICE FlowProductA4QuantizingIterator& operator++() {
    ++iterator_;
    return *this;
  }

  CUTLASS_HOST_DEVICE FlowProductA4QuantizingIterator operator++(int) {
    FlowProductA4QuantizingIterator result(*this);
    ++(*this);
    return result;
  }

  CUTLASS_HOST_DEVICE void clear_mask(bool enable = true) {
    iterator_.clear_mask(enable);
  }
  CUTLASS_HOST_DEVICE void enable_mask() { iterator_.enable_mask(); }
  CUTLASS_HOST_DEVICE void set_mask(Mask const& mask) {
    iterator_.set_mask(mask);
  }
  CUTLASS_HOST_DEVICE void get_mask(Mask& mask) {
    iterator_.get_mask(mask);
  }

  CUTLASS_DEVICE void load(Fragment& fragment) {
    typename BFloatIterator::Fragment source;
    iterator_.load(source);
    constexpr int kSourceElementsPerAccess =
        BFloatIterator::AccessType::kElements;
    constexpr int kAccessesPerStrided =
        ThreadMap::Iterations::kContiguous *
        BFloatIterator::UnderlyingIterator::kAccessesPerVector;
    CUTLASS_PRAGMA_UNROLL
    for (int index = 0; index < Fragment::kElements; ++index) {
      const int source_access = index / kSourceElementsPerAccess;
      const int strided_iteration =
          source_access / kAccessesPerStrided;
      const int row =
          row_base_ + strided_iteration * ThreadMap::Delta::kStrided;
      float scale = 1.0f;
      if (row >= 0 && row < rows_) {
        scale = scales_[row];
      }
      const int quantized = max(
          -7, min(7, __float2int_rn(
              static_cast<float>(source[index]) / scale)));
      fragment[index] = Element(quantized);
    }
  }
};

// SM80 exposes dense signed INT4 Tensor Core MMA but no dense INT2 MMA.  A2
// activations therefore remain packed at two bits in global memory and are
// sign-extended to INT4 only in the CUTLASS A-operand load fragment.  This
// avoids both a second activation buffer and a standalone expansion kernel;
// the canonical W4 weight bitstream and the exact ternary {-1,0,+1} QDQ rule
// are unchanged.
template <typename BaseMma>
struct PackedA2SharedStageTransform {
  static bool const kEnabled = true;
  using Base = typename BaseMma::Base;
  using SharedStorage = typename Base::SharedStorage;
  using A4Element = typename BaseMma::Operator::ElementA;

  SharedStorage* storage;
  int thread_idx;

  CUTLASS_DEVICE PackedA2SharedStageTransform(
      SharedStorage& storage, int thread_id)
      : storage(&storage), thread_idx(thread_id) {}

  // cp.async writes one packed INT2 byte for every four logical activation
  // values into the lower half of the corresponding 16-byte A4 shared-memory
  // access.  Once a stage is complete, expand each 32-value access in place.
  // The Tensor Core warp iterators consequently see the ordinary signed INT4
  // shared-memory layout, while global activation traffic remains two bits.
  CUTLASS_DEVICE void operator()(int stage) {
    typename BaseMma::SmemIteratorA iterator(
        storage->operand_A_ref(), thread_idx);
    iterator.add_tile_offset({0, stage});
    iterator.set_iteration_index(0);

    CUTLASS_PRAGMA_UNROLL
    for (int access = 0;
         access < BaseMma::Detail::AsyncCopyIterationsPerStageA;
         ++access) {
      auto* bytes = reinterpret_cast<std::uint8_t*>(iterator.get());
      const std::uint64_t packed =
          *reinterpret_cast<const std::uint64_t*>(bytes);

      // Dilate sixteen packed two-bit fields into the low two bits of sixteen
      // nibbles, then replicate each sign bit into the high nibble bits.  This
      // replaces the original 32-iteration scalar expansion with a fixed set
      // of word-level logical operations.
      auto expand_half = [](std::uint32_t input) {
        std::uint64_t value = input;
        value = (value | (value << 16)) &
                std::uint64_t(0x0000ffff0000ffff);
        value = (value | (value << 8)) &
                std::uint64_t(0x00ff00ff00ff00ff);
        value = (value | (value << 4)) &
                std::uint64_t(0x0f0f0f0f0f0f0f0f);
        value = (value | (value << 2)) &
                std::uint64_t(0x3333333333333333);
        const std::uint64_t sign =
            value & std::uint64_t(0x2222222222222222);
        return value | (sign << 1) | (sign << 2);
      };
      const std::uint64_t expanded_lo =
          expand_half(static_cast<std::uint32_t>(packed));
      const std::uint64_t expanded_hi =
          expand_half(static_cast<std::uint32_t>(packed >> 32));
      *reinterpret_cast<std::uint64_t*>(bytes + 8) = expanded_hi;
      *reinterpret_cast<std::uint64_t*>(bytes) = expanded_lo;
      ++iterator;
    }
    __syncthreads();
  }
};

// Flow-only compact GateUp epilogue.  The frozen W4 pack interleaves gate/up
// channels, so every adjacent output pair can be rounded to BF16, transformed
// with the model's tanh-GELU, multiplied with a second BF16 rounding point,
// and stored as one compact product.  Positive-float bit ordering permits an
// exact row absmax to be accumulated with atomicMax across the 64 N tiles.
template <typename ThreadMap, bool TrackMax>
struct VisitorInterleavedGateUpProductStore {
  struct Arguments {
    ElementOutput* product = nullptr;
    float* row_max = nullptr;
  };
  using Params = Arguments;

  template <class ProblemShape>
  static constexpr Params to_underlying_arguments(
      ProblemShape const&, Arguments const& args, void*) {
    return args;
  }
  template <class ProblemShape>
  static size_t get_workspace_size(ProblemShape const&, Arguments const&) {
    return 0;
  }
  struct SharedStorage {};

  CUTLASS_HOST_DEVICE VisitorInterleavedGateUpProductStore() = default;
  CUTLASS_HOST_DEVICE VisitorInterleavedGateUpProductStore(
      Params const& params, SharedStorage const&) : params_ptr(&params) {}
  Params const* params_ptr;

  template <class CTensor, class ProblemShape>
  struct Callbacks : cutlass::epilogue::threadblock::EmptyCallbacks {
    CTensor coordinates;
    ProblemShape problem_shape;
    Params const* params;
    bool writing_thread;
    int current_iteration;
    float local_max;

    CUTLASS_DEVICE Callbacks(
        CTensor&& coordinates_, ProblemShape problem_shape_,
        Params const* params_, int thread_idx)
        : coordinates(cute::forward<CTensor>(coordinates_)),
          problem_shape(problem_shape_),
          params(params_),
          writing_thread(
              thread_idx % ThreadMap::Detail::kAccessWidth == 0),
          current_iteration(0),
          local_max(0.0f) {}

    CUTLASS_DEVICE void begin_row(int) { local_max = 0.0f; }

    template <class ElementAcc, class ElementInput, int FragmentSize>
    CUTLASS_DEVICE auto visit(
        int iter_idx, int row_idx, int column_idx, int,
        cutlass::Array<ElementAcc, FragmentSize> const&,
        cutlass::Array<ElementInput, FragmentSize> const& input) {
      static_assert(FragmentSize == 8,
                    "compact Flow GateUp expects BF16x8 output access");
      current_iteration = iter_idx;
      const auto coordinate = coordinates(column_idx, row_idx, iter_idx);
      const int row = cute::get<0>(coordinate);
      const int column = cute::get<1>(coordinate);
      cutlass::NumericArrayConverter<
          ElementOutput, ElementInput, FragmentSize,
          cutlass::FloatRoundStyle::round_to_nearest> converter;
      const auto projected = converter(input);
      cutlass::Array<ElementOutput, FragmentSize / 2> compact;
      CUTLASS_PRAGMA_UNROLL
      for (int pair = 0; pair < FragmentSize / 2; ++pair) {
        const float gate = static_cast<float>(projected[2 * pair]);
        const float up = static_cast<float>(projected[2 * pair + 1]);
        const float inner =
            0.7978845608028654f *
            (gate + 0.044715f * gate * gate * gate);
        const ElementOutput activated(
            0.5f * gate * (1.0f + tanhf(inner)));
        compact[pair] =
            ElementOutput(static_cast<float>(activated) * up);
        if constexpr (TrackMax) {
          local_max = fmaxf(
              local_max, fabsf(static_cast<float>(compact[pair])));
        }
      }
      const int m = cute::get<0>(problem_shape);
      const int n = cute::get<1>(problem_shape);
      if (row < m && column < n) {
        auto* destination = params->product +
            static_cast<std::int64_t>(row) * (n / 2) + column / 2;
        cutlass::arch::global_store<std::uint64_t, 8>(
            *reinterpret_cast<const std::uint64_t*>(&compact),
            destination, true);
      }
      if constexpr (TrackMax) {
        if (column_idx + 1 == ThreadMap::Iterations::kColumn) {
          constexpr int width = ThreadMap::Detail::kAccessWidth;
          for (int offset = width / 2; offset > 0; offset >>= 1) {
            local_max = fmaxf(
                local_max,
                __shfl_xor_sync(0xffffffffu, local_max, offset));
          }
        }
      }
      return input;
    }

    CUTLASS_DEVICE void end_row(int row_idx) {
      if constexpr (TrackMax) {
        const auto coordinate =
            coordinates(cute::_0{}, row_idx, current_iteration);
        const int row = cute::get<0>(coordinate);
        if (row < cute::get<0>(problem_shape) && writing_thread) {
          atomicMax(
              reinterpret_cast<int*>(params->row_max + row),
              __float_as_int(local_max));
        }
      }
    }
  };

  template <class ProblemShape>
  CUTLASS_DEVICE auto get_callbacks(
      cutlass::gemm::GemmCoord threadblock_tile_offset,
      int thread_idx, ProblemShape problem_shape) {
    auto identity = cute::make_identity_tensor(problem_shape);
    auto coordinates = cute::group_modes<2, 5>(
        ThreadMap::partition(identity, thread_idx, threadblock_tile_offset)(
            cute::_0{}, cute::_, cute::_, cute::_, cute::_, cute::_));
    return Callbacks<decltype(coordinates), ProblemShape>(
        cute::move(coordinates), problem_shape, params_ptr, thread_idx);
  }
};

// QuantVLA-specific Flow GateUp epilogue.  A single M16xN128 CTA owns 64
// adjacent gate/up feature pairs, i.e. exactly two DuQuant block-32 groups.
// Keep the dequantized GateUp projection inside the epilogue, preserve every
// model-visible BF16 rounding point, and apply smooth + R1 before the half-width
// result ever reaches global memory.  This removes the [10,8192] GateUp
// write/read and the standalone product/smooth/R1 launch.
template <typename ThreadMap, bool PermuteOutput,
          int ProjectedColumns = 128, bool CacheMetadata = false,
          bool CacheRotation = false, bool ApproximateGelu = false>
struct VisitorInterleavedGateUpSmoothR1Store {
  static constexpr int kRows = 16;
  static constexpr int kProjectedColumns = ProjectedColumns;
  static constexpr int kProductColumns = kProjectedColumns / 2;
  static constexpr int kBlock = 32;
  static constexpr int kTile = 16;
  static constexpr int kProductBlocks = kProductColumns / kBlock;
  static_assert(kProjectedColumns == 64 || kProjectedColumns == 128);
  static_assert(kProductColumns == kProjectedColumns / 2);

  struct Arguments {
    ElementOutput* output = nullptr;
    const ElementOutput* smooth = nullptr;
    const ElementOutput* rotation = nullptr;
    const std::int32_t* inverse_permutation = nullptr;
  };
  using Params = Arguments;

  template <class ProblemShape>
  static constexpr Params to_underlying_arguments(
      ProblemShape const&, Arguments const& args, void*) {
    return args;
  }
  template <class ProblemShape>
  static size_t get_workspace_size(ProblemShape const&, Arguments const&) {
    return 0;
  }

  struct SharedStorage {
    alignas(16) ElementOutput product[kRows * kProductColumns];
    alignas(16) float rotated[kProductBlocks][2][kRows * kTile];
    alignas(16) ElementOutput cached_smooth[
        CacheMetadata ? kProductColumns : 1];
    alignas(16) std::int32_t cached_destination[
        CacheMetadata ? kProductColumns : 1];
    alignas(16) ElementOutput cached_rotation[
        CacheRotation ? kBlock * kBlock : 1];
  };

  CUTLASS_HOST_DEVICE VisitorInterleavedGateUpSmoothR1Store() = default;
  CUTLASS_HOST_DEVICE VisitorInterleavedGateUpSmoothR1Store(
      Params const& params, SharedStorage const& shared)
      : params_ptr(&params),
        shared_ptr(const_cast<SharedStorage*>(&shared)) {}
  Params const* params_ptr;
  SharedStorage* shared_ptr;

  template <class CTensor, class ProblemShape>
  struct Callbacks : cutlass::epilogue::threadblock::EmptyCallbacks {
    CTensor coordinates;
    ProblemShape problem_shape;
    Params const* params;
    SharedStorage* shared;
    int thread_idx;
    int tile_m;
    int tile_n;

    CUTLASS_DEVICE Callbacks(
        CTensor&& coordinates_, ProblemShape problem_shape_,
        Params const* params_, SharedStorage* shared_, int thread_idx_,
        cutlass::gemm::GemmCoord threadblock_tile_offset)
        : coordinates(cute::forward<CTensor>(coordinates_)),
          problem_shape(problem_shape_),
          params(params_),
          shared(shared_),
          thread_idx(thread_idx_),
          tile_m(threadblock_tile_offset.m()),
          tile_n(threadblock_tile_offset.n()) {}

    CUTLASS_DEVICE void begin_epilogue() {
      if constexpr (CacheMetadata) {
        for (int local_feature = thread_idx;
             local_feature < kProductColumns;
             local_feature += blockDim.x) {
          const int source_feature =
              tile_n * kProductColumns + local_feature;
          shared->cached_smooth[local_feature] =
              params->smooth[source_feature];
          shared->cached_destination[local_feature] = PermuteOutput
              ? params->inverse_permutation[source_feature]
              : source_feature;
        }
      }
      if constexpr (CacheRotation) {
        for (int index = thread_idx; index < kBlock * kBlock;
             index += blockDim.x) {
          shared->cached_rotation[index] = params->rotation[index];
        }
      }
      if constexpr (CacheMetadata || CacheRotation) {
        __syncthreads();
      }
    }

    template <class ElementAcc, class ElementInput, int FragmentSize>
    CUTLASS_DEVICE auto visit(
        int iter_idx, int row_idx, int column_idx, int,
        cutlass::Array<ElementAcc, FragmentSize> const&,
        cutlass::Array<ElementInput, FragmentSize> const& input) {
      static_assert(FragmentSize == 8,
                    "fused QuantVLA Flow GateUp expects BF16x8 access");
      const auto coordinate = coordinates(column_idx, row_idx, iter_idx);
      const int row = cute::get<0>(coordinate);
      const int column = cute::get<1>(coordinate);
      const int local_row = row - tile_m * kRows;
      const int local_column = column - tile_n * kProjectedColumns;
      cutlass::NumericArrayConverter<
          ElementOutput, ElementInput, FragmentSize,
          cutlass::FloatRoundStyle::round_to_nearest> converter;
      const auto rounded = converter(input);
      if (row < cute::get<0>(problem_shape) &&
          local_row >= 0 && local_row < kRows &&
          local_column >= 0 &&
          local_column + FragmentSize <= kProjectedColumns) {
        cutlass::Array<ElementOutput, FragmentSize / 2> compact;
        CUTLASS_PRAGMA_UNROLL
        for (int pair = 0; pair < FragmentSize / 2; ++pair) {
          const float gate = static_cast<float>(rounded[2 * pair]);
          const float up = static_cast<float>(rounded[2 * pair + 1]);
          const float inner =
              0.7978845608028654f *
              (gate + 0.044715f * gate * gate * gate);
          float tanh_value;
          if constexpr (ApproximateGelu) {
            // Explicit performance candidate.  The production path never
            // receives fast-math implicitly; promotion requires unchanged
            // frozen-request actions after downstream R2/A4 quantization.
            asm("tanh.approx.f32 %0, %1;"
                : "=f"(tanh_value) : "f"(inner));
          } else {
            tanh_value = tanhf(inner);
          }
          const ElementOutput activated(
              0.5f * gate * (1.0f + tanh_value));
          const ElementOutput visible_product(
              static_cast<float>(activated) * up);
          const int feature = column / 2 + pair;
          const int local_feature = local_column / 2 + pair;
          const ElementOutput smooth = CacheMetadata
              ? shared->cached_smooth[local_feature]
              : params->smooth[feature];
          compact[pair] = ElementOutput(
              static_cast<float>(visible_product) /
              static_cast<float>(smooth));
        }
        *reinterpret_cast<std::uint64_t*>(
            shared->product + local_row * kProductColumns +
            local_column / 2) =
            *reinterpret_cast<const std::uint64_t*>(&compact);
      }
      return input;
    }

    CUTLASS_DEVICE void end_epilogue() {
#if __CUDA_ARCH__ >= 800
      using namespace nvcuda;
      __syncthreads();

      const int warp = thread_idx >> 5;
      if (warp < 2) {
        wmma::fragment<wmma::accumulator, kTile, kTile, kTile, float>
            accumulators[kProductBlocks];
        CUTLASS_PRAGMA_UNROLL
        for (int block = 0; block < kProductBlocks; ++block) {
          wmma::fill_fragment(accumulators[block], 0.0f);
        }
        CUTLASS_PRAGMA_UNROLL
        for (int reduction = 0; reduction < kBlock; reduction += kTile) {
          wmma::fragment<wmma::matrix_b, kTile, kTile, kTile,
                         __nv_bfloat16, wmma::row_major> b;
          wmma::load_matrix_sync(
              b,
              reinterpret_cast<const __nv_bfloat16*>(CacheRotation
                  ? shared->cached_rotation
                  : params->rotation) +
                  reduction * kBlock + warp * kTile,
              kBlock);
          CUTLASS_PRAGMA_UNROLL
          for (int block = 0; block < kProductBlocks; ++block) {
            wmma::fragment<wmma::matrix_a, kTile, kTile, kTile,
                           __nv_bfloat16, wmma::row_major> a;
            wmma::load_matrix_sync(
                a,
                reinterpret_cast<const __nv_bfloat16*>(shared->product) +
                    block * kBlock + reduction,
                kProductColumns);
            wmma::mma_sync(
                accumulators[block], a, b, accumulators[block]);
          }
        }
        CUTLASS_PRAGMA_UNROLL
        for (int block = 0; block < kProductBlocks; ++block) {
          wmma::store_matrix_sync(
              shared->rotated[block][warp], accumulators[block], kTile,
              wmma::mem_row_major);
        }
      }
      __syncthreads();

      for (int index = thread_idx; index < kRows * kProductColumns;
           index += blockDim.x) {
        const int local_row = index / kProductColumns;
        const int local_feature = index - local_row * kProductColumns;
        const int row = tile_m * kRows + local_row;
        if (row < cute::get<0>(problem_shape)) {
          const int block = local_feature / kBlock;
          const int column = local_feature - block * kBlock;
          const int output_warp = column / kTile;
          const int output_column = column - output_warp * kTile;
          const int source_feature =
              tile_n * kProductColumns + local_feature;
          const int destination_feature = CacheMetadata
              ? shared->cached_destination[local_feature]
              : (PermuteOutput
                    ? params->inverse_permutation[source_feature]
                    : source_feature);
          params->output[static_cast<std::int64_t>(row) * 4096 +
                         destination_feature] = ElementOutput(
              shared->rotated[block][output_warp]
                             [local_row * kTile + output_column]);
        }
      }
#endif
    }
  };

  template <class ProblemShape>
  CUTLASS_DEVICE auto get_callbacks(
      cutlass::gemm::GemmCoord threadblock_tile_offset,
      int thread_idx, ProblemShape problem_shape) {
    auto identity = cute::make_identity_tensor(problem_shape);
    auto coordinates = cute::group_modes<2, 5>(
        ThreadMap::partition(identity, thread_idx, threadblock_tile_offset)(
            cute::_0{}, cute::_, cute::_, cute::_, cute::_, cute::_));
    return Callbacks<decltype(coordinates), ProblemShape>(
        cute::move(coordinates), problem_shape, params_ptr, shared_ptr,
        thread_idx, threadblock_tile_offset);
  }
};

// Cooperative Flow-only GateUp store with deterministic per-N-tile maxima.
// Each CTA reduces its 16 output rows in shared memory and writes one unique
// [row, N-tile] maximum.  Unlike the ordinary TrackMax visitor, this needs no
// globally cleared row buffer and performs no cross-CTA atomic operation.
// The cooperative consumer reduces the 64 tile maxima after its first grid
// barrier and then produces the identical per-token A4 scale.
template <typename ThreadMap, int TileColumns>
struct VisitorInterleavedGateUpTileMaxStore {
  struct Arguments {
    ElementOutput* product = nullptr;
    float* tile_max = nullptr;
  };
  using Params = Arguments;

  template <class ProblemShape>
  static constexpr Params to_underlying_arguments(
      ProblemShape const&, Arguments const& args, void*) {
    return args;
  }
  template <class ProblemShape>
  static size_t get_workspace_size(ProblemShape const&, Arguments const&) {
    return 0;
  }
  struct SharedStorage {
    float row_max[16];
  };

  CUTLASS_HOST_DEVICE VisitorInterleavedGateUpTileMaxStore() = default;
  CUTLASS_HOST_DEVICE VisitorInterleavedGateUpTileMaxStore(
      Params const& params, SharedStorage const& shared)
      : params_ptr(&params),
        shared_ptr(const_cast<SharedStorage*>(&shared)) {}
  Params const* params_ptr;
  SharedStorage* shared_ptr;

  template <class CTensor, class ProblemShape>
  struct Callbacks : cutlass::epilogue::threadblock::EmptyCallbacks {
    CTensor coordinates;
    ProblemShape problem_shape;
    Params const* params;
    SharedStorage* shared;
    int thread_idx;
    int tile_m;
    int tile_n;
    bool writing_thread;
    int current_iteration;
    float local_max;

    CUTLASS_DEVICE Callbacks(
        CTensor&& coordinates_, ProblemShape problem_shape_,
        Params const* params_, SharedStorage* shared_, int thread_idx_,
        cutlass::gemm::GemmCoord threadblock_tile_offset)
        : coordinates(cute::forward<CTensor>(coordinates_)),
          problem_shape(problem_shape_),
          params(params_),
          shared(shared_),
          thread_idx(thread_idx_),
          tile_m(threadblock_tile_offset.m()),
          tile_n(threadblock_tile_offset.n()),
          writing_thread(
              thread_idx_ % ThreadMap::Detail::kAccessWidth == 0),
          current_iteration(0),
          local_max(0.0f) {}

    CUTLASS_DEVICE void begin_epilogue() {
      if (thread_idx < 16) {
        shared->row_max[thread_idx] = 0.0f;
      }
      __syncthreads();
    }

    CUTLASS_DEVICE void begin_row(int) { local_max = 0.0f; }

    template <class ElementAcc, class ElementInput, int FragmentSize>
    CUTLASS_DEVICE auto visit(
        int iter_idx, int row_idx, int column_idx, int,
        cutlass::Array<ElementAcc, FragmentSize> const&,
        cutlass::Array<ElementInput, FragmentSize> const& input) {
      static_assert(FragmentSize == 8,
                    "tile-max Flow GateUp expects BF16x8 output access");
      current_iteration = iter_idx;
      const auto coordinate = coordinates(column_idx, row_idx, iter_idx);
      const int row = cute::get<0>(coordinate);
      const int column = cute::get<1>(coordinate);
      cutlass::NumericArrayConverter<
          ElementOutput, ElementInput, FragmentSize,
          cutlass::FloatRoundStyle::round_to_nearest> converter;
      const auto projected = converter(input);
      cutlass::Array<ElementOutput, FragmentSize / 2> compact;
      CUTLASS_PRAGMA_UNROLL
      for (int pair = 0; pair < FragmentSize / 2; ++pair) {
        const float gate = static_cast<float>(projected[2 * pair]);
        const float up = static_cast<float>(projected[2 * pair + 1]);
        const float inner =
            0.7978845608028654f *
            (gate + 0.044715f * gate * gate * gate);
        const ElementOutput activated(
            0.5f * gate * (1.0f + tanhf(inner)));
        compact[pair] =
            ElementOutput(static_cast<float>(activated) * up);
        local_max = fmaxf(
            local_max, fabsf(static_cast<float>(compact[pair])));
      }
      const int m = cute::get<0>(problem_shape);
      const int n = cute::get<1>(problem_shape);
      if (row < m && column < n) {
        auto* destination = params->product +
            static_cast<std::int64_t>(row) * (n / 2) + column / 2;
        cutlass::arch::global_store<std::uint64_t, 8>(
            *reinterpret_cast<const std::uint64_t*>(&compact),
            destination, true);
      }
      if (column_idx + 1 == ThreadMap::Iterations::kColumn) {
        constexpr int width = ThreadMap::Detail::kAccessWidth;
        for (int offset = width / 2; offset > 0; offset >>= 1) {
          local_max = fmaxf(
              local_max,
              __shfl_xor_sync(0xffffffffu, local_max, offset));
        }
      }
      return input;
    }

    CUTLASS_DEVICE void end_row(int row_idx) {
      const auto coordinate =
          coordinates(cute::_0{}, row_idx, current_iteration);
      const int row = cute::get<0>(coordinate);
      if (row < cute::get<0>(problem_shape) && writing_thread) {
        atomicMax(
            reinterpret_cast<int*>(
                shared->row_max + (row - tile_m * 16)),
            __float_as_int(local_max));
      }
    }

    CUTLASS_DEVICE void end_epilogue() {
      __syncthreads();
      const int local_row = thread_idx;
      const int row = tile_m * 16 + local_row;
      if (local_row < 16 && row < cute::get<0>(problem_shape)) {
        constexpr int kNTiles = 8192 / TileColumns;
        params->tile_max[row * kNTiles + tile_n] =
            shared->row_max[local_row];
      }
    }
  };

  template <class ProblemShape>
  CUTLASS_DEVICE auto get_callbacks(
      cutlass::gemm::GemmCoord threadblock_tile_offset,
      int thread_idx, ProblemShape problem_shape) {
    auto identity = cute::make_identity_tensor(problem_shape);
    auto coordinates = cute::group_modes<2, 5>(
        ThreadMap::partition(identity, thread_idx, threadblock_tile_offset)(
            cute::_0{}, cute::_, cute::_, cute::_, cute::_, cute::_));
    return Callbacks<decltype(coordinates), ProblemShape>(
        cute::move(coordinates), problem_shape, params_ptr, shared_ptr,
        thread_idx, threadblock_tile_offset);
  }
};

// Fixed Flow QKV epilogue. The concatenated projection is exactly ten
// 256-wide heads: eight Q heads followed by one K and one V head. An N=256
// CTA therefore owns both halves required by rotate_half. Materialize the
// dequantized projection in BF16 shared memory, preserve the reference BF16
// multiply/add rounding order, and write Q plus the K/V suffix caches directly.
// This removes the global concatenated QKV tensor and the following
// RoPE/cache-update launch without changing the QDQ definition.
template <typename ThreadMap>
struct VisitorFlowQKVRopeCacheStore {
  static constexpr int kRows = 16;
  static constexpr int kHeadWidth = 256;
  static constexpr int kQueryHeads = 8;

  struct Arguments {
    ElementOutput* query_output = nullptr;
    ElementOutput* key_cache = nullptr;
    ElementOutput* value_cache = nullptr;
    const ElementOutput* cosine = nullptr;
    const ElementOutput* sine = nullptr;
    int cache_length = 0;
    int cache_start = 0;
  };
  using Params = Arguments;

  template <class ProblemShape>
  static constexpr Params to_underlying_arguments(
      ProblemShape const&, Arguments const& args, void*) {
    return args;
  }
  template <class ProblemShape>
  static size_t get_workspace_size(ProblemShape const&, Arguments const&) {
    return 0;
  }
  struct SharedStorage {
    alignas(16) ElementOutput tile[kRows * kHeadWidth];
  };

  CUTLASS_HOST_DEVICE VisitorFlowQKVRopeCacheStore() = default;
  CUTLASS_HOST_DEVICE VisitorFlowQKVRopeCacheStore(
      Params const& params, SharedStorage const& shared)
      : params_ptr(&params),
        shared_ptr(const_cast<SharedStorage*>(&shared)) {}
  Params const* params_ptr;
  SharedStorage* shared_ptr;

  template <class CTensor, class ProblemShape>
  struct Callbacks : cutlass::epilogue::threadblock::EmptyCallbacks {
    CTensor coordinates;
    ProblemShape problem_shape;
    Params const* params;
    SharedStorage* shared;
    int thread_idx;
    int tile_m;
    int tile_n;

    CUTLASS_DEVICE Callbacks(
        CTensor&& coordinates_, ProblemShape problem_shape_,
        Params const* params_, SharedStorage* shared_, int thread_idx_,
        cutlass::gemm::GemmCoord threadblock_tile_offset)
        : coordinates(cute::forward<CTensor>(coordinates_)),
          problem_shape(problem_shape_),
          params(params_),
          shared(shared_),
          thread_idx(thread_idx_),
          tile_m(threadblock_tile_offset.m()),
          tile_n(threadblock_tile_offset.n()) {}

    template <class ElementAcc, class ElementInput, int FragmentSize>
    CUTLASS_DEVICE auto visit(
        int iter_idx, int row_idx, int column_idx, int,
        cutlass::Array<ElementAcc, FragmentSize> const&,
        cutlass::Array<ElementInput, FragmentSize> const& input) {
      static_assert(FragmentSize == 8,
                    "Flow QKV RoPE expects BF16x8 output access");
      const auto coordinate = coordinates(column_idx, row_idx, iter_idx);
      const int row = cute::get<0>(coordinate);
      const int column = cute::get<1>(coordinate);
      cutlass::NumericArrayConverter<
          ElementOutput, ElementInput, FragmentSize,
          cutlass::FloatRoundStyle::round_to_nearest> converter;
      const auto projected = converter(input);
      const int local_row = row - tile_m * kRows;
      const int local_column = column - tile_n * kHeadWidth;
      if (row < cute::get<0>(problem_shape) &&
          column < cute::get<1>(problem_shape)) {
        CUTLASS_PRAGMA_UNROLL
        for (int element = 0; element < FragmentSize; ++element) {
          shared->tile[local_row * kHeadWidth + local_column + element] =
              projected[element];
        }
      }
      return input;
    }

    CUTLASS_DEVICE void end_epilogue() {
      __syncthreads();
      const int logical_rows = cute::get<0>(problem_shape);
      for (int linear = thread_idx; linear < kRows * kHeadWidth;
           linear += blockDim.x) {
        const int local_row = linear / kHeadWidth;
        const int column = linear % kHeadWidth;
        const int row = tile_m * kRows + local_row;
        if (row >= logical_rows) continue;
        const ElementOutput source_value = shared->tile[linear];
        if (tile_n == kQueryHeads + 1) {
          const std::int64_t destination =
              (static_cast<std::int64_t>(params->cache_start + row) *
                   kHeadWidth +
               column);
          params->value_cache[destination] = source_value;
          continue;
        }

        const int partner = column < kHeadWidth / 2
            ? column + kHeadWidth / 2
            : column - kHeadWidth / 2;
        const float value = static_cast<float>(source_value);
        float rotated = static_cast<float>(
            shared->tile[local_row * kHeadWidth + partner]);
        if (column < kHeadWidth / 2) rotated = -rotated;
        const std::int64_t trig_index =
            static_cast<std::int64_t>(row) * kHeadWidth + column;
        const __nv_bfloat16 first = __float2bfloat16_rn(
            value * static_cast<float>(params->cosine[trig_index]));
        const __nv_bfloat16 second = __float2bfloat16_rn(
            rotated * static_cast<float>(params->sine[trig_index]));
        const ElementOutput result(
            __bfloat162float(first) + __bfloat162float(second));
        if (tile_n == kQueryHeads) {
          const std::int64_t destination =
              (static_cast<std::int64_t>(params->cache_start + row) *
                   kHeadWidth +
               column);
          params->key_cache[destination] = result;
        } else {
          const std::int64_t destination =
              ((static_cast<std::int64_t>(tile_n) * logical_rows + row) *
                   kHeadWidth +
               column);
          params->query_output[destination] = result;
        }
      }
    }
  };

  template <class ProblemShape>
  CUTLASS_DEVICE auto get_callbacks(
      cutlass::gemm::GemmCoord threadblock_tile_offset,
      int thread_idx, ProblemShape problem_shape) {
    auto identity = cute::make_identity_tensor(problem_shape);
    auto coordinates = cute::group_modes<2, 5>(
        ThreadMap::partition(identity, thread_idx, threadblock_tile_offset)(
            cute::_0{}, cute::_, cute::_, cute::_, cute::_, cute::_));
    return Callbacks<decltype(coordinates), ProblemShape>(
        cute::move(coordinates), problem_shape, params_ptr, shared_ptr,
        thread_idx, threadblock_tile_offset);
  }
};

template <typename ThreadblockShape, typename WarpShape, int Stages = 3>
struct ScaledQKVRopeCacheKernel {
  static constexpr int kAlignmentA = 32;
  static constexpr int kAlignmentB = 32;
  static constexpr int kAlignmentOutput = 8;
  static constexpr int kEpilogueStages = 1;
  using OutputTileThreadMap =
      cutlass::epilogue::threadblock::OutputTileThreadLayout<
          ThreadblockShape, WarpShape, ElementOutput, kAlignmentOutput,
          kEpilogueStages>;
  using Accum = cutlass::epilogue::threadblock::VisitorAccFetch;
  using WeightScale = cutlass::epilogue::threadblock::VisitorRowBroadcast<
      OutputTileThreadMap, float,
      cute::Stride<cute::_0, cute::_1, std::int64_t>>;
  using InputScale = cutlass::epilogue::threadblock::VisitorColBroadcast<
      OutputTileThreadMap, float,
      cute::Stride<cute::_1, cute::_0, std::int64_t>>;
  using Multiply = cutlass::epilogue::threadblock::VisitorCompute<
      cutlass::multiplies, ElementCompute, ElementCompute,
      cutlass::FloatRoundStyle::round_to_nearest>;
  using MultiplyWeight = cutlass::epilogue::threadblock::Sm80EVT<
      Multiply, Accum, WeightScale>;
  using MultiplyInput = cutlass::epilogue::threadblock::Sm80EVT<
      Multiply, MultiplyWeight, InputScale>;
  using Store = VisitorFlowQKVRopeCacheStore<OutputTileThreadMap>;
  using EVT = cutlass::epilogue::threadblock::Sm80EVT<Store, MultiplyInput>;
  using GemmKernel = typename cutlass::gemm::kernel::DefaultGemmWithVisitor<
      Element, cutlass::layout::RowMajor, cutlass::ComplexTransform::kNone,
      kAlignmentA, Element, cutlass::layout::ColumnMajor,
      cutlass::ComplexTransform::kNone, kAlignmentB, ElementOutput,
      cutlass::layout::RowMajor, kAlignmentOutput, ElementAccumulator,
      ElementCompute, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
      ThreadblockShape, WarpShape, InstructionShape, EVT,
      cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>, Stages,
      cutlass::arch::OpMultiplyAddSaturate, kEpilogueStages>::GemmKernel;
  using Device = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
};

template <typename ThreadblockShape, typename WarpShape,
          typename WeightLayout = cutlass::layout::ColumnMajor,
          int Stages = 3>
struct ScaledKernel {
  static constexpr int kAlignmentA = 32;
  static constexpr int kAlignmentB = 32;
  static constexpr int kAlignmentOutput = 8;
  static constexpr int kStages = Stages;
  static constexpr int kEpilogueStages = 1;

  using OutputTileThreadMap = cutlass::epilogue::threadblock::OutputTileThreadLayout<
      ThreadblockShape, WarpShape, ElementOutput, kAlignmentOutput, kEpilogueStages>;
  using Accum = cutlass::epilogue::threadblock::VisitorAccFetch;
  using WeightScale = cutlass::epilogue::threadblock::VisitorRowBroadcast<
      OutputTileThreadMap, float, cute::Stride<_0, _1, std::int64_t>>;
  using InputScale = cutlass::epilogue::threadblock::VisitorColBroadcast<
      OutputTileThreadMap, float, cute::Stride<_1, _0, std::int64_t>>;
  using Multiply = cutlass::epilogue::threadblock::VisitorCompute<
      cutlass::multiplies, ElementCompute, ElementCompute,
      cutlass::FloatRoundStyle::round_to_nearest>;
  using MultiplyWeight = cutlass::epilogue::threadblock::Sm80EVT<
      Multiply, Accum, WeightScale>;
  using MultiplyInput = cutlass::epilogue::threadblock::Sm80EVT<
      Multiply, MultiplyWeight, InputScale>;
  using Store = cutlass::epilogue::threadblock::VisitorAuxStore<
      OutputTileThreadMap, ElementOutput,
      cutlass::FloatRoundStyle::round_to_nearest,
      cute::Stride<std::int64_t, _1, std::int64_t>>;
  using EVT = cutlass::epilogue::threadblock::Sm80EVT<Store, MultiplyInput>;
  using GemmKernel = typename cutlass::gemm::kernel::DefaultGemmWithVisitor<
      Element, cutlass::layout::RowMajor, cutlass::ComplexTransform::kNone, kAlignmentA,
      Element, WeightLayout, cutlass::ComplexTransform::kNone, kAlignmentB,
      ElementOutput, cutlass::layout::RowMajor, kAlignmentOutput,
      ElementAccumulator, ElementCompute,
      cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
      ThreadblockShape, WarpShape, InstructionShape,
      EVT, cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
      kStages, cutlass::arch::OpMultiplyAddSaturate, kEpilogueStages>::GemmKernel;
  using Device = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
};

template <typename ThreadblockShape, typename WarpShape, bool TrackMax,
          int Stages = 3>
struct ScaledGateUpKernel {
  static constexpr bool kTrackMax = TrackMax;
  static constexpr bool kTileMax = false;
  static constexpr int kAlignmentA = 32;
  static constexpr int kAlignmentB = 32;
  static constexpr int kAlignmentOutput = 8;
  static constexpr int kEpilogueStages = 1;
  using OutputTileThreadMap =
      cutlass::epilogue::threadblock::OutputTileThreadLayout<
          ThreadblockShape, WarpShape, ElementOutput, kAlignmentOutput,
          kEpilogueStages>;
  using Accum = cutlass::epilogue::threadblock::VisitorAccFetch;
  using WeightScale = cutlass::epilogue::threadblock::VisitorRowBroadcast<
      OutputTileThreadMap, float, cute::Stride<_0, _1, std::int64_t>>;
  using InputScale = cutlass::epilogue::threadblock::VisitorColBroadcast<
      OutputTileThreadMap, float, cute::Stride<_1, _0, std::int64_t>>;
  using Multiply = cutlass::epilogue::threadblock::VisitorCompute<
      cutlass::multiplies, ElementCompute, ElementCompute,
      cutlass::FloatRoundStyle::round_to_nearest>;
  using MultiplyWeight = cutlass::epilogue::threadblock::Sm80EVT<
      Multiply, Accum, WeightScale>;
  using MultiplyInput = cutlass::epilogue::threadblock::Sm80EVT<
      Multiply, MultiplyWeight, InputScale>;
  using Store =
      VisitorInterleavedGateUpProductStore<OutputTileThreadMap, TrackMax>;
  using EVT = cutlass::epilogue::threadblock::Sm80EVT<Store, MultiplyInput>;
  using GemmKernel = typename cutlass::gemm::kernel::DefaultGemmWithVisitor<
      Element, cutlass::layout::RowMajor, cutlass::ComplexTransform::kNone,
      kAlignmentA,
      Element, cutlass::layout::ColumnMajor, cutlass::ComplexTransform::kNone,
      kAlignmentB,
      ElementOutput, cutlass::layout::RowMajor, kAlignmentOutput,
      ElementAccumulator, ElementCompute,
      cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
      ThreadblockShape, WarpShape, InstructionShape,
      EVT, cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
      Stages, cutlass::arch::OpMultiplyAddSaturate,
      kEpilogueStages>::GemmKernel;
  using Device = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
};

template <typename ThreadblockShape, typename WarpShape, bool PermuteOutput,
          int Stages = 3, bool CacheMetadata = false,
          bool CacheRotation = false, bool ApproximateGelu = false>
struct ScaledGateUpSmoothR1Kernel {
  static constexpr int kAlignmentA = 32;
  static constexpr int kAlignmentB = 32;
  static constexpr int kAlignmentOutput = 8;
  static constexpr int kEpilogueStages = 1;
  using OutputTileThreadMap =
      cutlass::epilogue::threadblock::OutputTileThreadLayout<
          ThreadblockShape, WarpShape, ElementOutput, kAlignmentOutput,
          kEpilogueStages>;
  using Accum = cutlass::epilogue::threadblock::VisitorAccFetch;
  using WeightScale = cutlass::epilogue::threadblock::VisitorRowBroadcast<
      OutputTileThreadMap, float, cute::Stride<_0, _1, std::int64_t>>;
  using InputScale = cutlass::epilogue::threadblock::VisitorColBroadcast<
      OutputTileThreadMap, float, cute::Stride<_1, _0, std::int64_t>>;
  using Multiply = cutlass::epilogue::threadblock::VisitorCompute<
      cutlass::multiplies, ElementCompute, ElementCompute,
      cutlass::FloatRoundStyle::round_to_nearest>;
  using MultiplyWeight = cutlass::epilogue::threadblock::Sm80EVT<
      Multiply, Accum, WeightScale>;
  using MultiplyInput = cutlass::epilogue::threadblock::Sm80EVT<
      Multiply, MultiplyWeight, InputScale>;
  using Store = VisitorInterleavedGateUpSmoothR1Store<
      OutputTileThreadMap, PermuteOutput, ThreadblockShape::kN,
      CacheMetadata, CacheRotation, ApproximateGelu>;
  using EVT = cutlass::epilogue::threadblock::Sm80EVT<Store, MultiplyInput>;
  using GemmKernel = typename cutlass::gemm::kernel::DefaultGemmWithVisitor<
      Element, cutlass::layout::RowMajor, cutlass::ComplexTransform::kNone,
      kAlignmentA,
      Element, cutlass::layout::ColumnMajor, cutlass::ComplexTransform::kNone,
      kAlignmentB,
      ElementOutput, cutlass::layout::RowMajor, kAlignmentOutput,
      ElementAccumulator, ElementCompute,
      cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
      ThreadblockShape, WarpShape, InstructionShape,
      EVT, cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
      Stages, cutlass::arch::OpMultiplyAddSaturate,
      kEpilogueStages>::GemmKernel;
  using Device = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
};

template <typename ThreadblockShape, typename WarpShape, int Stages = 3>
struct ScaledGateUpTileMaxKernel {
  static constexpr bool kTrackMax = true;
  static constexpr bool kTileMax = true;
  static constexpr int kTileColumns = ThreadblockShape::kN;
  static constexpr int kAlignmentA = 32;
  static constexpr int kAlignmentB = 32;
  static constexpr int kAlignmentOutput = 8;
  static constexpr int kEpilogueStages = 1;
  using OutputTileThreadMap =
      cutlass::epilogue::threadblock::OutputTileThreadLayout<
          ThreadblockShape, WarpShape, ElementOutput, kAlignmentOutput,
          kEpilogueStages>;
  using Accum = cutlass::epilogue::threadblock::VisitorAccFetch;
  using WeightScale = cutlass::epilogue::threadblock::VisitorRowBroadcast<
      OutputTileThreadMap, float,
      cute::Stride<cute::_0, cute::_1, std::int64_t>>;
  using InputScale = cutlass::epilogue::threadblock::VisitorColBroadcast<
      OutputTileThreadMap, float,
      cute::Stride<cute::_1, cute::_0, std::int64_t>>;
  using Multiply = cutlass::epilogue::threadblock::VisitorCompute<
      cutlass::multiplies, ElementCompute, ElementCompute,
      cutlass::FloatRoundStyle::round_to_nearest>;
  using MultiplyWeight = cutlass::epilogue::threadblock::Sm80EVT<
      Multiply, Accum, WeightScale>;
  using MultiplyInput = cutlass::epilogue::threadblock::Sm80EVT<
      Multiply, MultiplyWeight, InputScale>;
  using Store = VisitorInterleavedGateUpTileMaxStore<
      OutputTileThreadMap, ThreadblockShape::kN>;
  using EVT = cutlass::epilogue::threadblock::Sm80EVT<Store, MultiplyInput>;
  using GemmKernel = typename cutlass::gemm::kernel::DefaultGemmWithVisitor<
      Element, cutlass::layout::RowMajor, cutlass::ComplexTransform::kNone,
      kAlignmentA,
      Element, cutlass::layout::ColumnMajor,
      cutlass::ComplexTransform::kNone, kAlignmentB,
      ElementOutput, cutlass::layout::RowMajor, kAlignmentOutput,
      ElementAccumulator, ElementCompute,
      cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
      ThreadblockShape, WarpShape, InstructionShape,
      EVT, cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
      Stages, cutlass::arch::OpMultiplyAddSaturate,
      kEpilogueStages>::GemmKernel;
  using Device = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
};

template <typename ThreadblockShape, typename WarpShape, int Stages = 3>
struct ScaledResidualKernel {
  static constexpr int kAlignmentA = 32;
  static constexpr int kAlignmentB = 32;
  static constexpr int kAlignmentOutput = 8;
  static constexpr int kStages = Stages;
  static constexpr int kEpilogueStages = 1;

  using OutputTileThreadMap = cutlass::epilogue::threadblock::OutputTileThreadLayout<
      ThreadblockShape, WarpShape, ElementOutput, kAlignmentOutput, kEpilogueStages>;
  using Accum = cutlass::epilogue::threadblock::VisitorAccFetch;
  using WeightScale = cutlass::epilogue::threadblock::VisitorRowBroadcast<
      OutputTileThreadMap, float, cute::Stride<_0, _1, std::int64_t>>;
  using InputScale = cutlass::epilogue::threadblock::VisitorColBroadcast<
      OutputTileThreadMap, float, cute::Stride<_1, _0, std::int64_t>>;
  using Multiply = cutlass::epilogue::threadblock::VisitorCompute<
      cutlass::multiplies, ElementCompute, ElementCompute,
      cutlass::FloatRoundStyle::round_to_nearest>;
  using MultiplyWeight = cutlass::epilogue::threadblock::Sm80EVT<
      Multiply, Accum, WeightScale>;
  using MultiplyInput = cutlass::epilogue::threadblock::Sm80EVT<
      Multiply, MultiplyWeight, InputScale>;
  // Preserve the model's QDQ semantics: the projection is materialized as
  // BF16 before the residual is added.  Without this node CUTLASS would add
  // the residual to the unrounded FP32 dequantization result.
  using RoundProjection = cutlass::epilogue::threadblock::VisitorCompute<
      Identity, ElementOutput, ElementCompute,
      cutlass::FloatRoundStyle::round_to_nearest>;
  using RoundedProjection = cutlass::epilogue::threadblock::Sm80EVT<
      RoundProjection, MultiplyInput>;
  using Residual = cutlass::epilogue::threadblock::VisitorAuxLoad<
      OutputTileThreadMap, ElementOutput,
      cute::Stride<std::int64_t, _1, std::int64_t>>;
  using Add = cutlass::epilogue::threadblock::VisitorCompute<
      cutlass::plus, ElementOutput, ElementCompute,
      cutlass::FloatRoundStyle::round_to_nearest>;
  using AddResidual = cutlass::epilogue::threadblock::Sm80EVT<
      Add, RoundedProjection, Residual>;
  using Store = cutlass::epilogue::threadblock::VisitorAuxStore<
      OutputTileThreadMap, ElementOutput,
      cutlass::FloatRoundStyle::round_to_nearest,
      cute::Stride<std::int64_t, _1, std::int64_t>>;
  using EVT = cutlass::epilogue::threadblock::Sm80EVT<Store, AddResidual>;
  using GemmKernel = typename cutlass::gemm::kernel::DefaultGemmWithVisitor<
      Element, cutlass::layout::RowMajor, cutlass::ComplexTransform::kNone, kAlignmentA,
      Element, cutlass::layout::ColumnMajor, cutlass::ComplexTransform::kNone, kAlignmentB,
      ElementOutput, cutlass::layout::RowMajor, kAlignmentOutput,
      ElementAccumulator, ElementCompute,
      cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
      ThreadblockShape, WarpShape, InstructionShape,
      EVT, cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
      kStages, cutlass::arch::OpMultiplyAddSaturate, kEpilogueStages>::GemmKernel;
  using Device = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
};

template <typename ThreadblockShape, typename WarpShape, int Stages = 3>
struct ScaledGatedResidualKernel {
  static constexpr int kAlignmentA = 32;
  static constexpr int kAlignmentB = 32;
  static constexpr int kAlignmentOutput = 8;
  static constexpr int kStages = Stages;
  static constexpr int kEpilogueStages = 1;

  using OutputTileThreadMap = cutlass::epilogue::threadblock::OutputTileThreadLayout<
      ThreadblockShape, WarpShape, ElementOutput, kAlignmentOutput, kEpilogueStages>;
  using Accum = cutlass::epilogue::threadblock::VisitorAccFetch;
  using WeightScale = cutlass::epilogue::threadblock::VisitorRowBroadcast<
      OutputTileThreadMap, float, cute::Stride<_0, _1, std::int64_t>>;
  using InputScale = cutlass::epilogue::threadblock::VisitorColBroadcast<
      OutputTileThreadMap, float, cute::Stride<_1, _0, std::int64_t>>;
  using Multiply = cutlass::epilogue::threadblock::VisitorCompute<
      cutlass::multiplies, ElementCompute, ElementCompute,
      cutlass::FloatRoundStyle::round_to_nearest>;
  using MultiplyWeight = cutlass::epilogue::threadblock::Sm80EVT<
      Multiply, Accum, WeightScale>;
  using MultiplyInput = cutlass::epilogue::threadblock::Sm80EVT<
      Multiply, MultiplyWeight, InputScale>;
  using RoundProjection = cutlass::epilogue::threadblock::VisitorCompute<
      Identity, ElementOutput, ElementCompute,
      cutlass::FloatRoundStyle::round_to_nearest>;
  using RoundedProjection = cutlass::epilogue::threadblock::Sm80EVT<
      RoundProjection, MultiplyInput>;
  using Gate = cutlass::epilogue::threadblock::VisitorRowBroadcast<
      OutputTileThreadMap, ElementOutput,
      cute::Stride<_0, _1, std::int64_t>>;
  // PyTorch's BF16 projection * BF16 gate materializes another BF16 tensor
  // before the residual add, so retain both model-visible rounding points.
  using MultiplyGate = cutlass::epilogue::threadblock::VisitorCompute<
      cutlass::multiplies, ElementOutput, ElementCompute,
      cutlass::FloatRoundStyle::round_to_nearest>;
  using GatedProjection = cutlass::epilogue::threadblock::Sm80EVT<
      MultiplyGate, RoundedProjection, Gate>;
  using Residual = cutlass::epilogue::threadblock::VisitorAuxLoad<
      OutputTileThreadMap, ElementOutput,
      cute::Stride<std::int64_t, _1, std::int64_t>>;
  using Add = cutlass::epilogue::threadblock::VisitorCompute<
      cutlass::plus, ElementOutput, ElementCompute,
      cutlass::FloatRoundStyle::round_to_nearest>;
  using AddResidual = cutlass::epilogue::threadblock::Sm80EVT<
      Add, GatedProjection, Residual>;
  using Store = cutlass::epilogue::threadblock::VisitorAuxStore<
      OutputTileThreadMap, ElementOutput,
      cutlass::FloatRoundStyle::round_to_nearest,
      cute::Stride<std::int64_t, _1, std::int64_t>>;
  using EVT = cutlass::epilogue::threadblock::Sm80EVT<Store, AddResidual>;
  using GemmKernel = typename cutlass::gemm::kernel::DefaultGemmWithVisitor<
      Element, cutlass::layout::RowMajor, cutlass::ComplexTransform::kNone, kAlignmentA,
      Element, cutlass::layout::ColumnMajor, cutlass::ComplexTransform::kNone, kAlignmentB,
      ElementOutput, cutlass::layout::RowMajor, kAlignmentOutput,
      ElementAccumulator, ElementCompute,
      cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
      ThreadblockShape, WarpShape, InstructionShape,
      EVT, cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
      kStages, cutlass::arch::OpMultiplyAddSaturate, kEpilogueStages>::GemmKernel;
  using Device = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
};

template <typename BaseConfiguration>
struct FlowProductA4QuantOnLoadGatedResidualKernel {
  using EVT = typename BaseConfiguration::EVT;
  using BaseKernel = typename BaseConfiguration::GemmKernel;
  using BaseUniversal = typename BaseKernel::Base;
  using BaseMma = typename BaseUniversal::Mma;
  using IteratorA =
      FlowProductA4QuantizingIterator<typename BaseMma::IteratorA>;
  using Mma = cutlass::gemm::threadblock::MmaPipelined<
      typename BaseMma::Shape,
      IteratorA,
      typename BaseMma::SmemIteratorA,
      typename BaseMma::IteratorB,
      typename BaseMma::SmemIteratorB,
      typename BaseMma::ElementC,
      typename BaseMma::LayoutC,
      typename BaseMma::Policy>;
  using GemmKernel = cutlass::gemm::kernel::GemmWithEpilogueVisitor<
      Mma,
      typename BaseUniversal::Epilogue,
      typename BaseKernel::ThreadblockSwizzle>;
  using Device = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
};

template <typename BaseConfiguration>
struct PackedA2ExpandingKernel {
  using EVT = typename BaseConfiguration::EVT;
  using BaseKernel = typename BaseConfiguration::GemmKernel;
  using BaseUniversal = typename BaseKernel::Base;
  using BaseMma = typename BaseUniversal::Mma;
  using IteratorA =
      cutlass::transform::threadblock::PredicatedTileAccessIterator<
          typename BaseMma::IteratorA::Shape,
          cutlass::int2b_t,
          cutlass::layout::RowMajor,
          BaseMma::IteratorA::kAdvanceRank,
          typename BaseMma::IteratorA::ThreadMap,
          cutlass::Array<
              cutlass::int2b_t,
              BaseMma::IteratorA::ThreadMap::kElementsPerAccess>>;
  using StageTransform = PackedA2SharedStageTransform<BaseMma>;
  using Mma = cutlass::gemm::threadblock::MmaMultistage<
      typename BaseMma::Shape,
      IteratorA,
      typename BaseMma::SmemIteratorA,
      cutlass::arch::CacheOperation::Always,
      typename BaseMma::IteratorB,
      typename BaseMma::SmemIteratorB,
      BaseMma::kCacheOpB,
      typename BaseMma::ElementC,
      typename BaseMma::LayoutC,
      typename BaseMma::Policy,
      BaseMma::Detail::kStages,
      cutlass::gemm::SharedMemoryClearOption::kNone,
      bool,
      StageTransform>;
  using GemmKernel = cutlass::gemm::kernel::GemmWithEpilogueVisitor<
      Mma,
      typename BaseUniversal::Epilogue,
      typename BaseKernel::ThreadblockSwizzle>;
  using Device = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
};

using Large = ScaledKernel<
    cutlass::gemm::GemmShape<128, 128, 256>,
    cutlass::gemm::GemmShape<64, 64, 256>>;
using LargeN256 = ScaledKernel<
    cutlass::gemm::GemmShape<128, 256, 256>,
    cutlass::gemm::GemmShape<64, 64, 256>>;
using LargeN64 = ScaledKernel<
    cutlass::gemm::GemmShape<128, 64, 256>,
    cutlass::gemm::GemmShape<64, 64, 256>>;
using LargeM64N128 = ScaledKernel<
    cutlass::gemm::GemmShape<64, 128, 256>,
    cutlass::gemm::GemmShape<32, 64, 256>>;
using LargeK128 = ScaledKernel<
    cutlass::gemm::GemmShape<128, 128, 128>,
    cutlass::gemm::GemmShape<64, 64, 128>>;
using LargeN256K128 = ScaledKernel<
    cutlass::gemm::GemmShape<128, 256, 128>,
    cutlass::gemm::GemmShape<64, 64, 128>>;
using LargeM64N256K128 = ScaledKernel<
    cutlass::gemm::GemmShape<64, 256, 128>,
    cutlass::gemm::GemmShape<32, 64, 128>>;
using LargeM64N128K128 = ScaledKernel<
    cutlass::gemm::GemmShape<64, 128, 128>,
    cutlass::gemm::GemmShape<32, 64, 128>>;
using LargeN64K128 = ScaledKernel<
    cutlass::gemm::GemmShape<128, 64, 128>,
    cutlass::gemm::GemmShape<64, 64, 128>>;
// Candidate-only large-M tiles for the fixed pi0.5 Prefix Gate/Up shape.
// They retain the exact S4xS4 INT32 accumulation and BF16 scale epilogue;
// the production dispatcher remains unchanged until full-graph promotion.
using LargeM256N128K128 = ScaledKernel<
    cutlass::gemm::GemmShape<256, 128, 128>,
    cutlass::gemm::GemmShape<64, 64, 128>>;
using LargeM256N64K128 = ScaledKernel<
    cutlass::gemm::GemmShape<256, 64, 128>,
    cutlass::gemm::GemmShape<64, 64, 128>>;
using LargeM256N128K128Stage2 = ScaledKernel<
    cutlass::gemm::GemmShape<256, 128, 128>,
    cutlass::gemm::GemmShape<64, 64, 128>,
    cutlass::layout::ColumnMajor, 2>;
using Small = ScaledKernel<
    cutlass::gemm::GemmShape<64, 128, 256>,
    cutlass::gemm::GemmShape<32, 64, 256>>;
using SmallM16N128K256 = ScaledKernel<
    cutlass::gemm::GemmShape<16, 128, 256>,
    cutlass::gemm::GemmShape<16, 64, 256>>;
using SmallM16N128K256GateUpCooperative = ScaledGateUpKernel<
    cutlass::gemm::GemmShape<16, 128, 256>,
    cutlass::gemm::GemmShape<16, 64, 256>, true>;
using SmallM16N128K256GateUpTileMax = ScaledGateUpTileMaxKernel<
    cutlass::gemm::GemmShape<16, 128, 256>,
    cutlass::gemm::GemmShape<16, 64, 256>>;
using SmallM16N256K256W128GateUpTileMax = ScaledGateUpTileMaxKernel<
    cutlass::gemm::GemmShape<16, 256, 256>,
    cutlass::gemm::GemmShape<16, 128, 256>>;
using SmallM16N128K256GateUpProductOnly = ScaledGateUpKernel<
    cutlass::gemm::GemmShape<16, 128, 256>,
    cutlass::gemm::GemmShape<16, 64, 256>, false>;
using SmallM16N128K256GateUpSmoothR1 = ScaledGateUpSmoothR1Kernel<
    cutlass::gemm::GemmShape<16, 128, 256>,
    cutlass::gemm::GemmShape<16, 64, 256>, false>;
using SmallM16N128K256GateUpSmoothR1Permute = ScaledGateUpSmoothR1Kernel<
    cutlass::gemm::GemmShape<16, 128, 256>,
    cutlass::gemm::GemmShape<16, 64, 256>, true>;
using SmallM16N128K256GateUpSmoothR1PermuteStage2 =
    ScaledGateUpSmoothR1Kernel<
        cutlass::gemm::GemmShape<16, 128, 256>,
        cutlass::gemm::GemmShape<16, 64, 256>, true, 2>;
using SmallM16N128K256GateUpSmoothR1PermuteStage4 =
    ScaledGateUpSmoothR1Kernel<
        cutlass::gemm::GemmShape<16, 128, 256>,
        cutlass::gemm::GemmShape<16, 64, 256>, true, 4>;
using SmallM16N128K128GateUpSmoothR1Permute =
    ScaledGateUpSmoothR1Kernel<
        cutlass::gemm::GemmShape<16, 128, 128>,
        cutlass::gemm::GemmShape<16, 64, 128>, true, 3>;
using SmallM16N128K128GateUpSmoothR1PermuteStage4 =
    ScaledGateUpSmoothR1Kernel<
        cutlass::gemm::GemmShape<16, 128, 128>,
        cutlass::gemm::GemmShape<16, 64, 128>, true, 4>;
using SmallM16N128K256W128GateUpSmoothR1Permute =
    ScaledGateUpSmoothR1Kernel<
        cutlass::gemm::GemmShape<16, 128, 256>,
        cutlass::gemm::GemmShape<16, 128, 256>, true, 3>;
// Flow GateUp has only 64 N128 CTAs, which under-fills the 108-SM A100.
// Split each exact interleaved gate/up tile in half while retaining two
// warps per CTA for the two 16-column halves of the block-32 R1 rotation.
// This doubles grid-level parallelism without changing any QDQ boundary.
using SmallM16N64K256W32GateUpSmoothR1Permute =
    ScaledGateUpSmoothR1Kernel<
        cutlass::gemm::GemmShape<16, 64, 256>,
        cutlass::gemm::GemmShape<16, 32, 256>, true, 3>;
using SmallM16N64K256W32GateUpSmoothR1PermuteStage2 =
    ScaledGateUpSmoothR1Kernel<
        cutlass::gemm::GemmShape<16, 64, 256>,
        cutlass::gemm::GemmShape<16, 32, 256>, true, 2>;
using SmallM16N64K256W32GateUpSmoothR1PermuteStage4 =
    ScaledGateUpSmoothR1Kernel<
        cutlass::gemm::GemmShape<16, 64, 256>,
        cutlass::gemm::GemmShape<16, 32, 256>, true, 4>;
using SmallM16N64K128W32GateUpSmoothR1PermuteStage2 =
    ScaledGateUpSmoothR1Kernel<
        cutlass::gemm::GemmShape<16, 64, 128>,
        cutlass::gemm::GemmShape<16, 32, 128>, true, 2>;
using SmallM16N64K128W32GateUpSmoothR1PermuteStage3 =
    ScaledGateUpSmoothR1Kernel<
        cutlass::gemm::GemmShape<16, 64, 128>,
        cutlass::gemm::GemmShape<16, 32, 128>, true, 3>;
using SmallM16N64K128W32GateUpSmoothR1PermuteStage4 =
    ScaledGateUpSmoothR1Kernel<
        cutlass::gemm::GemmShape<16, 64, 128>,
        cutlass::gemm::GemmShape<16, 32, 128>, true, 4>;
using SmallM16N64K256W32GateUpSmoothR1PermuteCachedMetadata =
    ScaledGateUpSmoothR1Kernel<
        cutlass::gemm::GemmShape<16, 64, 256>,
        cutlass::gemm::GemmShape<16, 32, 256>, true, 3, true, false>;
// Exact scatter-to-gather diagnostic.  Keep R1 in source-feature order so
// this bandwidth-dominant epilogue writes contiguous BF16.  The existing R2
// consumer applies the same frozen permutation while loading its 32-wide
// blocks, preserving both BF16 boundaries and every quantized code.
using SmallM16N64K256W32GateUpSmoothR1UnpermutedCachedMetadata =
    ScaledGateUpSmoothR1Kernel<
        cutlass::gemm::GemmShape<16, 64, 256>,
        cutlass::gemm::GemmShape<16, 32, 256>, false, 3, true, false>;
using SmallM16N64K256W32GateUpSmoothR1PermuteCachedMetadataApproxGelu =
    ScaledGateUpSmoothR1Kernel<
        cutlass::gemm::GemmShape<16, 64, 256>,
        cutlass::gemm::GemmShape<16, 32, 256>, true, 3, true, false, true>;
using SmallM16N64K256W32GateUpSmoothR1PermuteCachedMetadataStage2 =
    ScaledGateUpSmoothR1Kernel<
        cutlass::gemm::GemmShape<16, 64, 256>,
        cutlass::gemm::GemmShape<16, 32, 256>, true, 2, true, false>;
using SmallM16N64K256W32GateUpSmoothR1PermuteCachedMetadataStage4 =
    ScaledGateUpSmoothR1Kernel<
        cutlass::gemm::GemmShape<16, 64, 256>,
        cutlass::gemm::GemmShape<16, 32, 256>, true, 4, true, false>;
using SmallM16N64K256W32GateUpSmoothR1PermuteCachedAll =
    ScaledGateUpSmoothR1Kernel<
        cutlass::gemm::GemmShape<16, 64, 256>,
        cutlass::gemm::GemmShape<16, 32, 256>, true, 3, true, true>;
using SmallM16N64K256 = ScaledKernel<
    cutlass::gemm::GemmShape<16, 64, 256>,
    cutlass::gemm::GemmShape<16, 64, 256>>;
using SmallM16N128K128 = ScaledKernel<
    cutlass::gemm::GemmShape<16, 128, 128>,
    cutlass::gemm::GemmShape<16, 64, 128>>;
using SmallM16N64K128 = ScaledKernel<
    cutlass::gemm::GemmShape<16, 64, 128>,
    cutlass::gemm::GemmShape<16, 64, 128>>;
using SmallM16N256K256 = ScaledKernel<
    cutlass::gemm::GemmShape<16, 256, 256>,
    cutlass::gemm::GemmShape<16, 64, 256>>;
using FlowM16N256K256QKVRopeCache = ScaledQKVRopeCacheKernel<
    cutlass::gemm::GemmShape<16, 256, 256>,
    cutlass::gemm::GemmShape<16, 64, 256>>;
using SmallM16N128K256Stage2 = ScaledKernel<
    cutlass::gemm::GemmShape<16, 128, 256>,
    cutlass::gemm::GemmShape<16, 64, 256>,
    cutlass::layout::ColumnMajor, 2>;
using SmallM16N128K256Stage4 = ScaledKernel<
    cutlass::gemm::GemmShape<16, 128, 256>,
    cutlass::gemm::GemmShape<16, 64, 256>,
    cutlass::layout::ColumnMajor, 4>;
#if 0  // CUTLASS legacy DefaultMmaCore only accepts logical Row/ColumnMajor here.
using CongruousW4 = cutlass::layout::ColumnMajorTensorOpMultiplicandCongruous<4, 64>;
using CongruousLarge = ScaledKernel<
    cutlass::gemm::GemmShape<128, 128, 256>,
    cutlass::gemm::GemmShape<64, 64, 256>, CongruousW4>;
using CongruousSmall = ScaledKernel<
    cutlass::gemm::GemmShape<64, 128, 256>,
    cutlass::gemm::GemmShape<32, 64, 256>, CongruousW4>;
#endif
using LargeResidual = ScaledResidualKernel<
    cutlass::gemm::GemmShape<128, 128, 256>,
    cutlass::gemm::GemmShape<64, 64, 256>>;
using LargeK128Residual = ScaledResidualKernel<
    cutlass::gemm::GemmShape<128, 128, 128>,
    cutlass::gemm::GemmShape<64, 64, 128>>;
using LargeM64N128K128Residual = ScaledResidualKernel<
    cutlass::gemm::GemmShape<64, 128, 128>,
    cutlass::gemm::GemmShape<32, 64, 128>>;
using SmallResidual = ScaledResidualKernel<
    cutlass::gemm::GemmShape<64, 128, 256>,
    cutlass::gemm::GemmShape<32, 64, 256>>;
using SmallM16N128K256Residual = ScaledResidualKernel<
    cutlass::gemm::GemmShape<16, 128, 256>,
    cutlass::gemm::GemmShape<16, 64, 256>>;
using SmallM16N256K256Residual = ScaledResidualKernel<
    cutlass::gemm::GemmShape<16, 256, 256>,
    cutlass::gemm::GemmShape<16, 64, 256>>;
using SmallM16N128K256Stage2Residual = ScaledResidualKernel<
    cutlass::gemm::GemmShape<16, 128, 256>,
    cutlass::gemm::GemmShape<16, 64, 256>, 2>;
using SmallM16N128K256Stage4Residual = ScaledResidualKernel<
    cutlass::gemm::GemmShape<16, 128, 256>,
    cutlass::gemm::GemmShape<16, 64, 256>, 4>;
using SmallGatedResidual = ScaledGatedResidualKernel<
    cutlass::gemm::GemmShape<64, 128, 256>,
    cutlass::gemm::GemmShape<32, 64, 256>>;
using SmallM16N128K256GatedResidual = ScaledGatedResidualKernel<
    cutlass::gemm::GemmShape<16, 128, 256>,
    cutlass::gemm::GemmShape<16, 64, 256>>;
using SmallM16N256K256GatedResidual = ScaledGatedResidualKernel<
    cutlass::gemm::GemmShape<16, 256, 256>,
    cutlass::gemm::GemmShape<16, 64, 256>>;
using SmallM16N128K256Stage2GatedResidual = ScaledGatedResidualKernel<
    cutlass::gemm::GemmShape<16, 128, 256>,
    cutlass::gemm::GemmShape<16, 64, 256>, 2>;
using SmallM16N128K256Stage4GatedResidual = ScaledGatedResidualKernel<
    cutlass::gemm::GemmShape<16, 128, 256>,
    cutlass::gemm::GemmShape<16, 64, 256>, 4>;
// Fixed Flow Down candidates using CTA-local sliced K.  Unlike grid split-K,
// these configurations assign two or four warp partitions to K inside one
// CTA.  CUTLASS's tensor-op epilogue reduces the INT32 warp partitions in
// shared memory before invoking the existing exact QDQ/gate/residual visitor,
// so no global partial workspace or second reduction launch is required.
//
// M=10 is padded only to the Tensor Core instruction M=16.  The INT4
// crosswise shared-memory layout caps a threadblock K tile at 256 (one
// 128-byte cache line).  N128 leaves enough epilogue lanes for CUTLASS's
// sliced-K reduction: two N64 warp tiles times two K128 partitions.
using FlowM16N128K256WarpN64K128GatedResidual =
    ScaledGatedResidualKernel<
        cutlass::gemm::GemmShape<16, 128, 256>,
        cutlass::gemm::GemmShape<16, 64, 128>, 3>;
using FlowProductA4QuantOnLoadBase = ScaledGatedResidualKernel<
    cutlass::gemm::GemmShape<16, 128, 256>,
    cutlass::gemm::GemmShape<16, 64, 256>, 2>;
using FlowProductA4QuantOnLoadGatedResidual =
    FlowProductA4QuantOnLoadGatedResidualKernel<
        FlowProductA4QuantOnLoadBase>;
using A2SmallM16N128K256 =
    PackedA2ExpandingKernel<SmallM16N128K256>;
using A2LargeK128 = PackedA2ExpandingKernel<LargeK128>;
using A2LargeM64N128K128 =
    PackedA2ExpandingKernel<LargeM64N128K128>;
using A2SmallM16N128K256Residual =
    PackedA2ExpandingKernel<SmallM16N128K256Residual>;
using A2LargeM64N128K128Residual =
    PackedA2ExpandingKernel<LargeM64N128K128Residual>;
using A2SmallM16N128K256GatedResidual =
    PackedA2ExpandingKernel<SmallM16N128K256GatedResidual>;

template <typename Configuration>
void launch_scaled(const torch::Tensor& packed_input,
                   const torch::Tensor& input_scale,
                   const torch::Tensor& packed_weight,
                   const torch::Tensor& weight_scale,
                   torch::Tensor& output,
                   std::int64_t logical_k,
                   cudaStream_t stream) {
  using Device = typename Configuration::Device;
  using EVT = typename Configuration::EVT;
  using InputElement = typename Device::ElementA;
  const int m = static_cast<int>(packed_input.size(0));
  const int n = static_cast<int>(packed_weight.size(0));
  const int k = static_cast<int>(logical_k);
  const InputElement* input = reinterpret_cast<const InputElement*>(
      packed_input.data_ptr<std::uint8_t>());
  const Element* weight = reinterpret_cast<const Element*>(packed_weight.data_ptr<std::uint8_t>());
  auto* result = reinterpret_cast<ElementOutput*>(output.data_ptr<at::BFloat16>());

  typename EVT::Arguments callbacks{
      {
          {
              {},
              {weight_scale.data_ptr<float>(), 0.0f,
               {_0{}, _1{}, std::int64_t(n)}},
              {},
          },
          {input_scale.data_ptr<float>(), 0.0f,
           {_1{}, _0{}, std::int64_t(m)}},
          {},
      },
      {result, {std::int64_t(n), _1{}, std::int64_t(m) * n}},
  };

  typename Device::Arguments arguments(
      cutlass::gemm::GemmUniversalMode::kGemm,
      {m, n, k}, 1, callbacks,
      input, weight, nullptr, nullptr,
      std::int64_t(m) * k, std::int64_t(k) * n, 0, 0,
      k, k, 0, 0);
  Device operation;
  const cutlass::Status implementable = operation.can_implement(arguments);
  TORCH_CHECK(implementable == cutlass::Status::kSuccess,
              "fused CUTLASS W4A4 cannot implement shape M=", m,
              " N=", n, " K=", k, ": ", cutlassGetStatusString(implementable));
  const std::size_t workspace_size = operation.get_workspace_size(arguments);
  TORCH_CHECK(workspace_size == 0,
              "fused W4A4 unexpectedly requires runtime workspace: ", workspace_size);
  const cutlass::Status initialized = operation.initialize(arguments, nullptr, stream);
  TORCH_CHECK(initialized == cutlass::Status::kSuccess,
              "fused CUTLASS W4A4 initialize failed: ", cutlassGetStatusString(initialized));
  const cutlass::Status launched = operation(stream);
  TORCH_CHECK(launched == cutlass::Status::kSuccess,
              "fused CUTLASS W4A4 launch failed: ", cutlassGetStatusString(launched));
}

template <typename Configuration>
void launch_scaled_gate_up_product(
    const torch::Tensor& packed_input, const torch::Tensor& input_scale,
    const torch::Tensor& packed_weight, const torch::Tensor& weight_scale,
    torch::Tensor& product, std::int64_t logical_k, cudaStream_t stream) {
  static_assert(!Configuration::kTrackMax,
                "product-only launch must not track a row maximum");
  using Device = typename Configuration::Device;
  using EVT = typename Configuration::EVT;
  const int m = static_cast<int>(packed_input.size(0));
  const int n = static_cast<int>(packed_weight.size(0));
  const int k = static_cast<int>(logical_k);
  const auto* input = reinterpret_cast<const Element*>(
      packed_input.data_ptr<std::uint8_t>());
  const auto* weight = reinterpret_cast<const Element*>(
      packed_weight.data_ptr<std::uint8_t>());
  auto* compact = reinterpret_cast<ElementOutput*>(
      product.data_ptr<at::BFloat16>());

  typename EVT::Arguments callbacks{
      {
          {
              {},
              {weight_scale.data_ptr<float>(), 0.0f,
               {_0{}, _1{}, std::int64_t(n)}},
              {},
          },
          {input_scale.data_ptr<float>(), 0.0f,
           {_1{}, _0{}, std::int64_t(m)}},
          {},
      },
      {compact, nullptr},
  };
  typename Device::Arguments arguments(
      cutlass::gemm::GemmUniversalMode::kGemm,
      {m, n, k}, 1, callbacks,
      input, weight, nullptr, nullptr,
      std::int64_t(m) * k, std::int64_t(k) * n, 0, 0,
      k, k, 0, 0);
  Device operation;
  const cutlass::Status implementable = operation.can_implement(arguments);
  TORCH_CHECK(
      implementable == cutlass::Status::kSuccess,
      "compact W4A4 GateUp cannot implement M=", m, " N=", n,
      " K=", k, ": ", cutlassGetStatusString(implementable));
  TORCH_CHECK(operation.get_workspace_size(arguments) == 0,
              "compact W4A4 GateUp unexpectedly requires workspace");
  const cutlass::Status initialized =
      operation.initialize(arguments, nullptr, stream);
  TORCH_CHECK(initialized == cutlass::Status::kSuccess,
              "compact W4A4 GateUp initialize failed: ",
              cutlassGetStatusString(initialized));
  const cutlass::Status launched = operation(stream);
  TORCH_CHECK(launched == cutlass::Status::kSuccess,
              "compact W4A4 GateUp launch failed: ",
              cutlassGetStatusString(launched));
}

template <typename Configuration>
void launch_scaled_gate_up_smooth_r1(
    const torch::Tensor& packed_input, const torch::Tensor& input_scale,
    const torch::Tensor& packed_weight, const torch::Tensor& weight_scale,
    const torch::Tensor& smooth, const torch::Tensor& rotation,
    const torch::Tensor& inverse_permutation, torch::Tensor& output,
    std::int64_t logical_k, cudaStream_t stream) {
  using Device = typename Configuration::Device;
  using EVT = typename Configuration::EVT;
  const int m = static_cast<int>(packed_input.size(0));
  const int n = static_cast<int>(packed_weight.size(0));
  const int k = static_cast<int>(logical_k);
  const auto* input = reinterpret_cast<const Element*>(
      packed_input.data_ptr<std::uint8_t>());
  const auto* weight = reinterpret_cast<const Element*>(
      packed_weight.data_ptr<std::uint8_t>());

  typename EVT::Arguments callbacks{
      {
          {
              {},
              {weight_scale.data_ptr<float>(), 0.0f,
               {_0{}, _1{}, std::int64_t(n)}},
              {},
          },
          {input_scale.data_ptr<float>(), 0.0f,
           {_1{}, _0{}, std::int64_t(m)}},
          {},
      },
      {
          reinterpret_cast<ElementOutput*>(
              output.data_ptr<at::BFloat16>()),
          reinterpret_cast<const ElementOutput*>(
              smooth.data_ptr<at::BFloat16>()),
          reinterpret_cast<const ElementOutput*>(
              rotation.data_ptr<at::BFloat16>()),
          inverse_permutation.defined()
              ? inverse_permutation.data_ptr<std::int32_t>()
              : nullptr,
      },
  };
  typename Device::Arguments arguments(
      cutlass::gemm::GemmUniversalMode::kGemm,
      {m, n, k}, 1, callbacks,
      input, weight, nullptr, nullptr,
      std::int64_t(m) * k, std::int64_t(k) * n, 0, 0,
      k, k, 0, 0);
  Device operation;
  const cutlass::Status implementable = operation.can_implement(arguments);
  TORCH_CHECK(
      implementable == cutlass::Status::kSuccess,
      "fused QuantVLA Flow GateUp/R1 cannot implement: ",
      cutlassGetStatusString(implementable));
  TORCH_CHECK(operation.get_workspace_size(arguments) == 0,
              "fused QuantVLA Flow GateUp/R1 unexpectedly needs workspace");
  const cutlass::Status initialized =
      operation.initialize(arguments, nullptr, stream);
  TORCH_CHECK(initialized == cutlass::Status::kSuccess,
              "fused QuantVLA Flow GateUp/R1 initialize failed: ",
              cutlassGetStatusString(initialized));
  const cutlass::Status launched = operation(stream);
  TORCH_CHECK(launched == cutlass::Status::kSuccess,
              "fused QuantVLA Flow GateUp/R1 launch failed: ",
              cutlassGetStatusString(launched));
}

struct alignas(16) QuantVLAFlowR2Shared {
  __nv_bfloat16 a[16 * 16];
  float c[2][16 * 16];
  __nv_bfloat16 visible[10 * 32];
  float warp_max[2];
};

template <typename GemmKernel>
__global__ void cooperative_quantvla_flow_gate_up_r1_r2_a4_kernel(
    typename GemmKernel::Params gemm_params, ElementOutput* r1_workspace,
    const __nv_bfloat16* rotation_2, float* block_max,
    std::uint8_t* packed, float* scales);

template <typename Configuration>
void launch_cooperative_quantvla_flow_gate_up_r1_r2_a4(
    const torch::Tensor& packed_input, const torch::Tensor& input_scale,
    const torch::Tensor& packed_weight, const torch::Tensor& weight_scale,
    const torch::Tensor& smooth, const torch::Tensor& rotation_1,
    const torch::Tensor& inverse_permutation,
    const torch::Tensor& rotation_2, torch::Tensor& r1_workspace,
    torch::Tensor& block_max, torch::Tensor& packed, torch::Tensor& scale,
    cudaStream_t stream) {
  using Device = typename Configuration::Device;
  using EVT = typename Configuration::EVT;
  using GemmKernel = typename Device::GemmKernel;
  static_assert(GemmKernel::kThreadCount == 64);
  constexpr int kM = 10;
  constexpr int kN = 8192;
  constexpr int kK = 1024;
  constexpr int kFeatureBlocks = 4096 / 32;
  const auto* input = reinterpret_cast<const Element*>(
      packed_input.data_ptr<std::uint8_t>());
  const auto* weight = reinterpret_cast<const Element*>(
      packed_weight.data_ptr<std::uint8_t>());

  typename EVT::Arguments callbacks{
      {
          {
              {},
              {weight_scale.data_ptr<float>(), 0.0f,
               {_0{}, _1{}, std::int64_t(kN)}},
              {},
          },
          {input_scale.data_ptr<float>(), 0.0f,
           {_1{}, _0{}, std::int64_t(kM)}},
          {},
      },
      {
          reinterpret_cast<ElementOutput*>(
              r1_workspace.data_ptr<at::BFloat16>()),
          reinterpret_cast<const ElementOutput*>(
              smooth.data_ptr<at::BFloat16>()),
          reinterpret_cast<const ElementOutput*>(
              rotation_1.data_ptr<at::BFloat16>()),
          inverse_permutation.data_ptr<std::int32_t>(),
      },
  };
  typename Device::Arguments arguments(
      cutlass::gemm::GemmUniversalMode::kGemm,
      {kM, kN, kK}, 1, callbacks,
      input, weight, nullptr, nullptr,
      std::int64_t(kM) * kK, std::int64_t(kK) * kN, 0, 0,
      kK, kK, 0, 0);
  const cutlass::Status implementable = Device::can_implement(arguments);
  TORCH_CHECK(
      implementable == cutlass::Status::kSuccess,
      "cooperative QuantVLA Flow GateUp/R2 cannot implement: ",
      cutlassGetStatusString(implementable));
  TORCH_CHECK(
      Device::get_workspace_size(arguments) == 0,
      "cooperative QuantVLA Flow GateUp/R2 unexpectedly needs workspace");

  constexpr std::size_t kGemmShared =
      sizeof(typename GemmKernel::SharedStorage);
  constexpr std::size_t kR2Shared = sizeof(QuantVLAFlowR2Shared);
  constexpr std::size_t kSharedStorageSize =
      kGemmShared > kR2Shared ? kGemmShared : kR2Shared;
  auto kernel =
      cooperative_quantvla_flow_gate_up_r1_r2_a4_kernel<GemmKernel>;
  if constexpr (kSharedStorageSize >= (48 << 10)) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
        kSharedStorageSize));
  }
  int device = 0;
  int sm_count = 0;
  C10_CUDA_CHECK(cudaGetDevice(&device));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(
      &sm_count, cudaDevAttrMultiProcessorCount, device));
  int active_blocks_per_sm = 0;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &active_blocks_per_sm, kernel, GemmKernel::kThreadCount,
      kSharedStorageSize));
  TORCH_CHECK(
      active_blocks_per_sm > 0,
      "cooperative QuantVLA Flow GateUp/R2 has zero occupancy");
  typename GemmKernel::Params params(
      arguments, sm_count, active_blocks_per_sm);
  const dim3 grid = params.get_grid_dims();
  const std::int64_t grid_blocks =
      static_cast<std::int64_t>(grid.x) * grid.y * grid.z;
  TORCH_CHECK(
      grid_blocks == kFeatureBlocks,
      "cooperative QuantVLA Flow GateUp/R2 requires exactly 128 CTAs, got ",
      grid_blocks);
  TORCH_CHECK(
      grid_blocks <=
          static_cast<std::int64_t>(sm_count) * active_blocks_per_sm,
      "cooperative QuantVLA Flow GateUp/R2 cannot co-reside: blocks=",
      grid_blocks, " capacity=", sm_count * active_blocks_per_sm);

  auto* r1_pointer = reinterpret_cast<ElementOutput*>(
      r1_workspace.data_ptr<at::BFloat16>());
  const auto* rotation_2_pointer = reinterpret_cast<const __nv_bfloat16*>(
      rotation_2.data_ptr<at::BFloat16>());
  auto* block_max_pointer = block_max.data_ptr<float>();
  auto* packed_pointer = packed.data_ptr<std::uint8_t>();
  auto* scale_pointer = scale.data_ptr<float>();
  void* kernel_arguments[] = {
      &params, &r1_pointer, &rotation_2_pointer, &block_max_pointer,
      &packed_pointer, &scale_pointer,
  };
  C10_CUDA_CHECK(cudaLaunchCooperativeKernel(
      reinterpret_cast<void*>(kernel), grid,
      dim3(GemmKernel::kThreadCount), kernel_arguments,
      kSharedStorageSize, stream));
}

template <typename Configuration>
void launch_flow_qkv_rope_cache(
    const torch::Tensor& packed_input, const torch::Tensor& input_scale,
    const torch::Tensor& packed_weight, const torch::Tensor& weight_scale,
    const torch::Tensor& cosine, const torch::Tensor& sine,
    torch::Tensor& query_output, torch::Tensor& key_cache,
    torch::Tensor& value_cache, int cache_start, cudaStream_t stream) {
  using Device = typename Configuration::Device;
  using EVT = typename Configuration::EVT;
  constexpr int kRows = 10;
  constexpr int kColumns = 2560;
  constexpr int kReduction = 1024;
  const auto* input = reinterpret_cast<const Element*>(
      packed_input.data_ptr<std::uint8_t>());
  const auto* weight = reinterpret_cast<const Element*>(
      packed_weight.data_ptr<std::uint8_t>());
  auto* query_pointer = reinterpret_cast<ElementOutput*>(
      query_output.data_ptr<at::BFloat16>());
  auto* key_pointer = reinterpret_cast<ElementOutput*>(
      key_cache.data_ptr<at::BFloat16>());
  auto* value_pointer = reinterpret_cast<ElementOutput*>(
      value_cache.data_ptr<at::BFloat16>());
  const auto* cosine_pointer = reinterpret_cast<const ElementOutput*>(
      cosine.data_ptr<at::BFloat16>());
  const auto* sine_pointer = reinterpret_cast<const ElementOutput*>(
      sine.data_ptr<at::BFloat16>());
  const int cache_length = static_cast<int>(key_cache.size(2));

  typename EVT::Arguments callbacks{
      {
          {
              {},
              {weight_scale.data_ptr<float>(), 0.0f,
               {_0{}, _1{}, std::int64_t(kColumns)}},
              {},
          },
          {input_scale.data_ptr<float>(), 0.0f,
           {_1{}, _0{}, std::int64_t(kRows)}},
          {},
      },
      {query_pointer, key_pointer, value_pointer, cosine_pointer,
       sine_pointer, cache_length, cache_start},
  };
  typename Device::Arguments arguments(
      cutlass::gemm::GemmUniversalMode::kGemm,
      {kRows, kColumns, kReduction}, 1, callbacks, input, weight, nullptr,
      nullptr, std::int64_t(kRows) * kReduction,
      std::int64_t(kReduction) * kColumns, 0, 0, kReduction, kReduction, 0,
      0);
  Device operation;
  const cutlass::Status implementable = operation.can_implement(arguments);
  TORCH_CHECK(
      implementable == cutlass::Status::kSuccess,
      "Flow QKV/RoPE/cache cannot implement fixed shape: ",
      cutlassGetStatusString(implementable));
  TORCH_CHECK(operation.get_workspace_size(arguments) == 0,
              "Flow QKV/RoPE/cache unexpectedly requires workspace");
  const cutlass::Status initialized =
      operation.initialize(arguments, nullptr, stream);
  TORCH_CHECK(initialized == cutlass::Status::kSuccess,
              "Flow QKV/RoPE/cache initialize failed: ",
              cutlassGetStatusString(initialized));
  const cutlass::Status launched = operation(stream);
  TORCH_CHECK(launched == cutlass::Status::kSuccess,
              "Flow QKV/RoPE/cache launch failed: ",
              cutlassGetStatusString(launched));
}

template <typename Configuration>
void launch_scaled_residual(const torch::Tensor& packed_input,
                            const torch::Tensor& input_scale,
                            const torch::Tensor& packed_weight,
                            const torch::Tensor& weight_scale,
                            const torch::Tensor& residual,
                            torch::Tensor& output,
                            std::int64_t logical_k,
                            cudaStream_t stream) {
  using Device = typename Configuration::Device;
  using EVT = typename Configuration::EVT;
  using InputElement = typename Device::ElementA;
  const int m = static_cast<int>(packed_input.size(0));
  const int n = static_cast<int>(packed_weight.size(0));
  const int k = static_cast<int>(logical_k);
  const InputElement* input = reinterpret_cast<const InputElement*>(
      packed_input.data_ptr<std::uint8_t>());
  const Element* weight = reinterpret_cast<const Element*>(packed_weight.data_ptr<std::uint8_t>());
  // VisitorAuxLoad's legacy SM80 interface stores a mutable pointer in its
  // Params even though the visitor only reads it.  Preserve that API contract
  // without marking the tensor itself writable at the Python boundary.
  auto* residual_pointer = reinterpret_cast<ElementOutput*>(residual.data_ptr<at::BFloat16>());
  auto* result = reinterpret_cast<ElementOutput*>(output.data_ptr<at::BFloat16>());
  typename EVT::Arguments callbacks{
      {
          {
              {
                  {
                      {},
                      {weight_scale.data_ptr<float>(), 0.0f, {_0{}, _1{}, std::int64_t(n)}},
                      {},
                  },
                  {input_scale.data_ptr<float>(), 0.0f, {_1{}, _0{}, std::int64_t(m)}},
                  {},
              },
              {},
          },
          {residual_pointer, ElementOutput(0),
           {std::int64_t(n), _1{}, std::int64_t(m) * n}},
          {},
      },
      {result, {std::int64_t(n), _1{}, std::int64_t(m) * n}},
  };
  typename Device::Arguments arguments(
      cutlass::gemm::GemmUniversalMode::kGemm,
      {m, n, k}, 1, callbacks,
      input, weight, nullptr, nullptr,
      std::int64_t(m) * k, std::int64_t(k) * n, 0, 0,
      k, k, 0, 0);
  Device operation;
  const cutlass::Status implementable = operation.can_implement(arguments);
  TORCH_CHECK(implementable == cutlass::Status::kSuccess,
              "fused residual W4A4 cannot implement shape M=", m,
              " N=", n, " K=", k, ": ", cutlassGetStatusString(implementable));
  TORCH_CHECK(operation.get_workspace_size(arguments) == 0,
              "fused residual W4A4 unexpectedly requires workspace");
  const cutlass::Status initialized = operation.initialize(arguments, nullptr, stream);
  TORCH_CHECK(initialized == cutlass::Status::kSuccess,
              "fused residual W4A4 initialize failed: ", cutlassGetStatusString(initialized));
  const cutlass::Status launched = operation(stream);
  TORCH_CHECK(launched == cutlass::Status::kSuccess,
              "fused residual W4A4 launch failed: ", cutlassGetStatusString(launched));
}

template <typename Configuration>
void launch_scaled_gated_residual(
    const torch::Tensor& packed_input, const torch::Tensor& input_scale,
    const torch::Tensor& packed_weight, const torch::Tensor& weight_scale,
    const torch::Tensor& gate, const torch::Tensor& residual,
    torch::Tensor& output, std::int64_t logical_k, cudaStream_t stream) {
  using Device = typename Configuration::Device;
  using EVT = typename Configuration::EVT;
  using InputElement = typename Device::ElementA;
  const int m = static_cast<int>(packed_input.size(0));
  const int n = static_cast<int>(packed_weight.size(0));
  const int k = static_cast<int>(logical_k);
  const InputElement* input = reinterpret_cast<const InputElement*>(
      packed_input.data_ptr<std::uint8_t>());
  const Element* weight = reinterpret_cast<const Element*>(packed_weight.data_ptr<std::uint8_t>());
  auto* gate_pointer = reinterpret_cast<ElementOutput*>(gate.data_ptr<at::BFloat16>());
  auto* residual_pointer = reinterpret_cast<ElementOutput*>(residual.data_ptr<at::BFloat16>());
  auto* result = reinterpret_cast<ElementOutput*>(output.data_ptr<at::BFloat16>());
  typename EVT::Arguments callbacks{
      {  // AddResidual
          {  // GatedProjection
              {  // RoundedProjection
                  {  // MultiplyInput
                      {  // MultiplyWeight
                          {},
                          {weight_scale.data_ptr<float>(), 0.0f,
                           {_0{}, _1{}, std::int64_t(n)}},
                          {},
                      },
                      {input_scale.data_ptr<float>(), 0.0f,
                       {_1{}, _0{}, std::int64_t(m)}},
                      {},
                  },
                  {},
              },
              {gate_pointer, ElementOutput(0),
               {_0{}, _1{}, std::int64_t(n)}},
              {},
          },
          {residual_pointer, ElementOutput(0),
           {std::int64_t(n), _1{}, std::int64_t(m) * n}},
          {},
      },
      {result, {std::int64_t(n), _1{}, std::int64_t(m) * n}},
  };
  typename Device::Arguments arguments(
      cutlass::gemm::GemmUniversalMode::kGemm,
      {m, n, k}, 1, callbacks,
      input, weight, nullptr, nullptr,
      std::int64_t(m) * k, std::int64_t(k) * n, 0, 0,
      k, k, 0, 0);
  Device operation;
  const cutlass::Status implementable = operation.can_implement(arguments);
  TORCH_CHECK(implementable == cutlass::Status::kSuccess,
              "fused gated-residual W4A4 cannot implement shape M=", m,
              " N=", n, " K=", k, ": ", cutlassGetStatusString(implementable));
  TORCH_CHECK(operation.get_workspace_size(arguments) == 0,
              "fused gated-residual W4A4 unexpectedly requires workspace");
  const cutlass::Status initialized = operation.initialize(arguments, nullptr, stream);
  TORCH_CHECK(initialized == cutlass::Status::kSuccess,
              "fused gated-residual W4A4 initialize failed: ", cutlassGetStatusString(initialized));
  const cutlass::Status launched = operation(stream);
  TORCH_CHECK(launched == cutlass::Status::kSuccess,
              "fused gated-residual W4A4 launch failed: ", cutlassGetStatusString(launched));
}

template <typename ParamT>
CUTLASS_DEVICE float load_flow_adarms_parameter(
    const ParamT* values, int column) {
  return static_cast<float>(values[column]);
}

template <>
CUTLASS_DEVICE float load_flow_adarms_parameter<__nv_bfloat16>(
    const __nv_bfloat16* values, int column) {
  return __bfloat162float(values[column]);
}

// Reproduce the frozen K=1024 ATen RMS reduction used by
// adarms_quantize_single_read_kernel.  The reference launches 512 threads for
// affine/packing throughput, but its sum reduction intentionally uses only the
// first 64 threads.  The Flow GEMM has exactly 64 threads, so its cooperative
// producer can retain the identical reduction tree.
CUTLASS_DEVICE float flow_adarms_exact_inverse_k1024(
    const __nv_bfloat16* cached, float* reductions, float epsilon) {
  float values[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int vector_index = threadIdx.x;
       vector_index * 4 + 3 < 1024; vector_index += 64) {
    const int base = vector_index * 4;
    CUTLASS_PRAGMA_UNROLL
    for (int index = 0; index < 4; ++index) {
      const float value = __bfloat162float(cached[base + index]);
      values[index] = __fadd_rn(values[index], value * value);
    }
  }
  float sum = values[0];
  CUTLASS_PRAGMA_UNROLL
  for (int index = 1; index < 4; ++index) {
    sum = __fadd_rn(sum, values[index]);
  }
  reductions[threadIdx.x] = sum;
  __syncthreads();
  if (threadIdx.x < 32) {
    sum = __fadd_rn(sum, reductions[threadIdx.x + 32]);
    CUTLASS_PRAGMA_UNROLL
    for (int offset = 1; offset < 32; offset <<= 1) {
      sum = __fadd_rn(
          sum, __shfl_down_sync(0xffffffffu, sum, offset));
    }
    if (threadIdx.x == 0) {
      const float mean = __fmul_rn(sum, 1.0f / 1024.0f);
      reductions[0] = rsqrtf(__fadd_rn(mean, epsilon));
    }
  }
  __syncthreads();
  return reductions[0];
}

template <typename ParamT>
CUTLASS_DEVICE void flow_adarms_pack_a4_k1024(
    const __nv_bfloat16* input, const ParamT* modulation_scale,
    const ParamT* modulation_shift, float* inverse_rms,
    std::uint8_t* packed, float* quant_scale, int row, float epsilon,
    void* shared_storage) {
  auto* cached = reinterpret_cast<__nv_bfloat16*>(shared_storage);
  auto* reductions = reinterpret_cast<float*>(cached + 1024);
  const int row_offset = row * 1024;
  for (int column = threadIdx.x; column < 1024; column += blockDim.x) {
    cached[column] = input[row_offset + column];
  }
  __syncthreads();
  const float inverse =
      flow_adarms_exact_inverse_k1024(cached, reductions, epsilon);
  if (threadIdx.x == 0) {
    inverse_rms[row] = inverse;
  }

  float local_max = 0.0f;
  for (int column = threadIdx.x; column < 1024; column += blockDim.x) {
    const float value = __bfloat162float(cached[column]);
    const float normed = __fmul_rn(value, inverse);
    const float gain = __fadd_rn(
        1.0f, load_flow_adarms_parameter(modulation_scale, column));
    const float affine = __fmul_rn(normed, gain);
    const __nv_bfloat16 normalized = __float2bfloat16_rn(__fadd_rn(
        affine, load_flow_adarms_parameter(modulation_shift, column)));
    cached[column] = normalized;
    local_max = fmaxf(
        local_max, fabsf(__bfloat162float(normalized)));
  }
  reductions[threadIdx.x] = local_max;
  __syncthreads();
  for (int stride = 32; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      reductions[threadIdx.x] = fmaxf(
          reductions[threadIdx.x], reductions[threadIdx.x + stride]);
    }
    __syncthreads();
  }
  const float scale = __fdividef(
      fmaxf(reductions[0], 1.0e-8f), 7.0f);
  if (threadIdx.x == 0) {
    quant_scale[row] = scale;
  }
  __syncthreads();
  for (int packed_column = threadIdx.x;
       packed_column < 512; packed_column += blockDim.x) {
    const int first = 2 * packed_column;
    const int low = max(-7, min(7, __float2int_rn(
        __bfloat162float(cached[first]) / scale)));
    const int high = max(-7, min(7, __float2int_rn(
        __bfloat162float(cached[first + 1]) / scale)));
    packed[row * 512 + packed_column] =
        (static_cast<std::uint8_t>(low) & 0xF) |
        ((static_cast<std::uint8_t>(high) & 0xF) << 4);
  }
}

// Fixed Flow boundary experiment:
//   AdaRMS -> exact per-token A4 pack -> first W4A4 projection.
// Ten CTAs produce the ten token rows, the cooperative barrier makes the
// packed activation visible, and every CTA then executes the unchanged
// production CUTLASS GEMM.  The packed tensor remains model-visible so this
// candidate changes neither the QDQ definition nor downstream buffer layout.
template <typename GemmKernel, typename ParamT>
__global__ void cooperative_flow_adarms_a4_gemm_kernel(
    typename GemmKernel::Params params, const __nv_bfloat16* input,
    const ParamT* modulation_scale, const ParamT* modulation_shift,
    float* inverse_rms, std::uint8_t* packed_input, float* input_scale,
    float epsilon) {
  static_assert(
      GemmKernel::kThreadCount == 64,
      "fixed Flow AdaRMS fusion requires the production 64-thread GEMM");
  namespace cg = cooperative_groups;
  cg::grid_group grid = cg::this_grid();
  extern __shared__ int SharedStorageBase[];
  const int linear_block =
      (static_cast<int>(blockIdx.z) * gridDim.y + blockIdx.y) *
          gridDim.x +
      blockIdx.x;
  if (linear_block < 10) {
    flow_adarms_pack_a4_k1024(
        input, modulation_scale, modulation_shift, inverse_rms,
        packed_input, input_scale, linear_block, epsilon,
        SharedStorageBase);
  }
  grid.sync();
  auto* gemm_storage =
      reinterpret_cast<typename GemmKernel::SharedStorage*>(
          SharedStorageBase);
  GemmKernel::invoke(params, *gemm_storage);
}

// Diagnostic same-CTA producer/consumer boundary.  Every output-N CTA forms
// its own exact M10xK1024 packed-A tile in a disjoint global scratch slice and
// immediately feeds that slice to the unchanged production CUTLASS mainloop.
// This deliberately trades redundant AdaRMS work for removal of the global
// grid barrier while retaining the proven cp.async/MMA pipeline.  The kernel
// is an isolated feasibility Oracle; production dispatch never selects it.
template <typename GemmKernel, typename ParamT>
__global__ void cta_local_flow_adarms_a4_gemm_kernel(
    typename GemmKernel::Params params, const __nv_bfloat16* input,
    const ParamT* modulation_scale, const ParamT* modulation_shift,
    float* inverse_rms, float* input_scale,
    std::uint8_t* packed_scratch, float* scale_scratch,
    float* inverse_scratch, float epsilon) {
  static_assert(
      GemmKernel::kThreadCount == 64,
      "CTA-local Flow AdaRMS fusion requires the production 64-thread GEMM");
  constexpr int kRows = 10;
  constexpr int kPackedColumns = 512;
  extern __shared__ int SharedStorageBase[];
  const int linear_block =
      (static_cast<int>(blockIdx.z) * gridDim.y + blockIdx.y) * gridDim.x +
      blockIdx.x;
  auto* local_packed =
      packed_scratch + linear_block * kRows * kPackedColumns;
  auto* local_scale = scale_scratch + linear_block * kRows;
  auto* local_inverse = inverse_scratch + linear_block * kRows;

#pragma unroll
  for (int row = 0; row < kRows; ++row) {
    flow_adarms_pack_a4_k1024(
        input, modulation_scale, modulation_shift, local_inverse,
        local_packed, local_scale, row, epsilon, SharedStorageBase);
  }

  // Aligned 32-bit atomics make publication well-defined even though every
  // CTA computes identical scale bits.  The first CTA alone materializes the
  // diagnostic inverse-RMS output.
  if (threadIdx.x < kRows) {
    atomicExch(
        reinterpret_cast<int*>(input_scale + threadIdx.x),
        __float_as_int(local_scale[threadIdx.x]));
    if (linear_block == 0) {
      inverse_rms[threadIdx.x] = local_inverse[threadIdx.x];
    }
  }
  __threadfence_block();
  __syncthreads();

  typename GemmKernel::Params local_params = params;
  local_params.ptr_A = local_packed;
  auto* gemm_storage =
      reinterpret_cast<typename GemmKernel::SharedStorage*>(
          SharedStorageBase);
  GemmKernel::invoke(local_params, *gemm_storage);
}

// Exact fixed Flow attention-output boundary:
// BF16 [10,2048] -> per-token signed A4 -> W4A4 O -> gate + residual.
// The production O projection has eight N128 CTAs. Those same CTAs quantify
// disjoint K256 slices, synchronize, and execute the unchanged CUTLASS GEMM.
// No CTA repeats an activation slice and all model-visible rounding is kept.
template <typename GemmKernel>
__global__ void cooperative_flow_attention_o_a4_gated_residual_kernel(
    typename GemmKernel::Params params, const __nv_bfloat16* input,
    std::uint8_t* packed_input, float* input_scale, float* partial_max) {
  namespace cg = cooperative_groups;
  cg::grid_group grid = cg::this_grid();
  constexpr int kRows = 10;
  constexpr int kColumns = 2048;
  constexpr int kBlocks = 8;
  constexpr int kColumnsPerBlock = kColumns / kBlocks;
  constexpr int kPackedPerBlock = kColumnsPerBlock / 2;

  extern __shared__ int SharedStorageBase[];
  auto* shared_max = reinterpret_cast<float*>(SharedStorageBase);
  auto* shared_scale = shared_max + kRows * 2;
  const int block = static_cast<int>(
      (static_cast<std::int64_t>(blockIdx.z) * gridDim.y + blockIdx.y) *
          gridDim.x +
      blockIdx.x);
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int column_begin = block * kColumnsPerBlock;

#pragma unroll
  for (int row = 0; row < kRows; ++row) {
    float maximum = 0.0f;
#pragma unroll
    for (int offset = threadIdx.x; offset < kColumnsPerBlock;
         offset += blockDim.x) {
      maximum = fmaxf(
          maximum,
          fabsf(__bfloat162float(
              input[row * kColumns + column_begin + offset])));
    }
#pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
      maximum = fmaxf(
          maximum,
          __shfl_down_sync(0xffffffffu, maximum, delta));
    }
    if (lane == 0) {
      shared_max[row * 2 + warp] = maximum;
    }
  }
  __syncthreads();
  if (threadIdx.x < kRows) {
    const int row = threadIdx.x;
    partial_max[row * kBlocks + block] =
        fmaxf(shared_max[row * 2], shared_max[row * 2 + 1]);
  }
  grid.sync();

  if (threadIdx.x < kRows) {
    const int row = threadIdx.x;
    float maximum = 0.0f;
#pragma unroll
    for (int part = 0; part < kBlocks; ++part) {
      maximum = fmaxf(maximum, partial_max[row * kBlocks + part]);
    }
    const float scale =
        __fdividef(fmaxf(maximum, 1.0e-8f), 7.0f);
    shared_scale[row] = scale;
    if (block == 0) {
      input_scale[row] = scale;
    }
  }
  __syncthreads();

#pragma unroll
  for (int row = 0; row < kRows; ++row) {
    const float scale = shared_scale[row];
    for (int packed_offset = threadIdx.x;
         packed_offset < kPackedPerBlock; packed_offset += blockDim.x) {
      const int first = column_begin + 2 * packed_offset;
      const int low = max(-7, min(7, __float2int_rn(
          __bfloat162float(input[row * kColumns + first]) / scale)));
      const int high = max(-7, min(7, __float2int_rn(
          __bfloat162float(input[row * kColumns + first + 1]) / scale)));
      packed_input[row * (kColumns / 2) + first / 2] =
          (static_cast<std::uint8_t>(low) & 0xF) |
          ((static_cast<std::uint8_t>(high) & 0xF) << 4);
    }
  }
  grid.sync();

  auto* gemm_storage =
      reinterpret_cast<typename GemmKernel::SharedStorage*>(SharedStorageBase);
  GemmKernel::invoke(params, *gemm_storage);
}

template <typename GemmKernel>
__global__ void cooperative_flow_gate_up_quantize_kernel(
    typename GemmKernel::Params params,
    ElementOutput* product, std::uint8_t* packed_output, float* scales,
    int rows, int product_columns) {
  namespace cg = cooperative_groups;
  cg::grid_group grid = cg::this_grid();

  if (blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0 &&
      threadIdx.x < rows) {
    scales[threadIdx.x] = 0.0f;
  }
  grid.sync();

  extern __shared__ int SharedStorageBase[];
  auto* shared_storage =
      reinterpret_cast<typename GemmKernel::SharedStorage*>(
          SharedStorageBase);
  GemmKernel::invoke(params, *shared_storage);
  grid.sync();

  if (blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0 &&
      threadIdx.x < rows) {
    scales[threadIdx.x] =
        __fdividef(fmaxf(scales[threadIdx.x], 1.0e-8f), 7.0f);
  }
  grid.sync();

  const std::int64_t blocks =
      static_cast<std::int64_t>(gridDim.x) * gridDim.y * gridDim.z;
  const std::int64_t block =
      (static_cast<std::int64_t>(blockIdx.z) * gridDim.y + blockIdx.y) *
          gridDim.x +
      blockIdx.x;
  const std::int64_t global_thread =
      block * blockDim.x + threadIdx.x;
  const std::int64_t global_threads = blocks * blockDim.x;
  const int packed_columns = product_columns / 2;
  const std::int64_t total =
      static_cast<std::int64_t>(rows) * packed_columns;
  for (std::int64_t index = global_thread; index < total;
       index += global_threads) {
    const int row = static_cast<int>(index / packed_columns);
    const int packed_column = static_cast<int>(index % packed_columns);
    const int first = 2 * packed_column;
    const float scale = scales[row];
    const int low = max(-7, min(7, __float2int_rn(
        static_cast<float>(
            product[static_cast<std::int64_t>(row) * product_columns + first]) /
        scale)));
    const int high = max(-7, min(7, __float2int_rn(
        static_cast<float>(
            product[static_cast<std::int64_t>(row) * product_columns +
                    first + 1]) /
        scale)));
    packed_output[index] =
        (static_cast<std::uint8_t>(low) & 0xF) |
        ((static_cast<std::uint8_t>(high) & 0xF) << 4);
  }
}

// Complete fixed-shape Flow MLP.  The GateUp grid is the larger of the two
// GEMMs (64 CTAs versus 8 for Down), so it owns the cooperative launch.  After
// the exact BF16 product and per-token A4 packing are globally visible, the
// first eight CTAs execute the ordinary CUTLASS Down kernel while the excess
// GateUp CTAs take CUTLASS's out-of-range tile path.  This removes both the
// standalone quantization launch and the standalone Down launch without
// changing any model-visible rounding point.
template <
    typename GateUpKernel, typename DownKernel, bool TileMax,
    int GateUpTileColumns>
__global__ void cooperative_flow_mlp_kernel(
    typename GateUpKernel::Params gate_up_params,
    typename DownKernel::Params down_params,
    ElementOutput* product, std::uint8_t* packed_product, float* product_scale,
    float* tile_max, int rows, int product_columns) {
  namespace cg = cooperative_groups;
  cg::grid_group grid = cg::this_grid();

  if constexpr (!TileMax) {
    if (blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0 &&
        threadIdx.x < rows) {
      product_scale[threadIdx.x] = 0.0f;
    }
    grid.sync();
  }

  extern __shared__ int SharedStorageBase[];
  auto* gate_up_storage =
      reinterpret_cast<typename GateUpKernel::SharedStorage*>(
          SharedStorageBase);
  GateUpKernel::invoke(gate_up_params, *gate_up_storage);
  grid.sync();

  if constexpr (TileMax) {
    const std::int64_t block =
        (static_cast<std::int64_t>(blockIdx.z) * gridDim.y + blockIdx.y) *
            gridDim.x +
        blockIdx.x;
    constexpr int kNTiles = 8192 / GateUpTileColumns;
    const int row = static_cast<int>(block % rows);
    const int replica = static_cast<int>(block / rows);
    const int grid_blocks =
        static_cast<int>(gridDim.x * gridDim.y * gridDim.z);
    const int replicas =
        (grid_blocks - row + rows - 1) / rows;
    float maximum = threadIdx.x < kNTiles
          ? tile_max[row * kNTiles + threadIdx.x]
          : 0.0f;
    for (int offset = 16; offset > 0; offset >>= 1) {
      maximum = fmaxf(
          maximum,
          __shfl_down_sync(0xffffffffu, maximum, offset));
    }
    float* warp_max = reinterpret_cast<float*>(SharedStorageBase);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) {
      warp_max[warp] = maximum;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      maximum = fmaxf(warp_max[0], warp_max[1]);
      warp_max[0] =
          __fdividef(fmaxf(maximum, 1.0e-8f), 7.0f);
      if (replica == 0) {
        product_scale[row] = warp_max[0];
      }
    }
    __syncthreads();

    const float scale = warp_max[0];
    const int packed_columns = product_columns / 2;
    for (int packed_column = replica * blockDim.x + threadIdx.x;
         packed_column < packed_columns;
         packed_column += replicas * blockDim.x) {
      const int first = 2 * packed_column;
      const int low = max(-7, min(7, __float2int_rn(
          static_cast<float>(
              product[static_cast<std::int64_t>(row) * product_columns +
                      first]) /
          scale)));
      const int high = max(-7, min(7, __float2int_rn(
          static_cast<float>(
              product[static_cast<std::int64_t>(row) * product_columns +
                      first + 1]) /
          scale)));
      packed_product[
          static_cast<std::int64_t>(row) * packed_columns + packed_column] =
          (static_cast<std::uint8_t>(low) & 0xF) |
          ((static_cast<std::uint8_t>(high) & 0xF) << 4);
    }
  } else {
    if (blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0 &&
        threadIdx.x < rows) {
      product_scale[threadIdx.x] =
          __fdividef(fmaxf(product_scale[threadIdx.x], 1.0e-8f), 7.0f);
    }
    grid.sync();

    const std::int64_t blocks =
        static_cast<std::int64_t>(gridDim.x) * gridDim.y * gridDim.z;
    const std::int64_t block =
        (static_cast<std::int64_t>(blockIdx.z) * gridDim.y + blockIdx.y) *
            gridDim.x +
        blockIdx.x;
    const std::int64_t global_thread =
        block * blockDim.x + threadIdx.x;
    const std::int64_t global_threads = blocks * blockDim.x;
    const int packed_columns = product_columns / 2;
    const std::int64_t total =
        static_cast<std::int64_t>(rows) * packed_columns;
    for (std::int64_t index = global_thread; index < total;
         index += global_threads) {
      const int row = static_cast<int>(index / packed_columns);
      const int packed_column = static_cast<int>(index % packed_columns);
      const int first = 2 * packed_column;
      const float scale = product_scale[row];
      const int low = max(-7, min(7, __float2int_rn(
          static_cast<float>(
              product[static_cast<std::int64_t>(row) * product_columns +
                      first]) /
          scale)));
      const int high = max(-7, min(7, __float2int_rn(
          static_cast<float>(
              product[static_cast<std::int64_t>(row) * product_columns +
                      first + 1]) /
          scale)));
      packed_product[index] =
          (static_cast<std::uint8_t>(low) & 0xF) |
          ((static_cast<std::uint8_t>(high) & 0xF) << 4);
    }
  }
  grid.sync();

  auto* down_storage =
      reinterpret_cast<typename DownKernel::SharedStorage*>(
          SharedStorageBase);
  DownKernel::invoke(down_params, *down_storage);
}

// Non-cooperative fixed-shape Flow MLP.  The cooperative implementation above
// is locally fast, but all 64 GateUp CTAs remain resident until the eight-CTA
// Down GEMM finishes.  That unnecessarily blocks independent work in the
// captured multi-stream graph.  This producer/consumer version uses three
// persistent device counters:
//
//   64 GateUp producers -> 8 quantization consumers -> 8 Down consumers.
//
// The 56 producer-only CTAs return immediately after publishing their GateUp
// tiles.  The final Down CTA resets the counters, so the same addresses are
// safe across CUDA Graph replays without a memset launch.
template <typename GateUpKernel, typename DownKernel>
__global__ void producer_consumer_flow_mlp_kernel(
    typename GateUpKernel::Params gate_up_params,
    typename DownKernel::Params down_params,
    ElementOutput* product, std::uint8_t* packed_product, float* product_scale,
    float* tile_max, int* stage_counters, int rows, int product_columns) {
  constexpr int kGateUpTiles = 64;
  constexpr int kDownTiles = 8;
  constexpr int kNTiles = 8192 / 128;

  extern __shared__ int SharedStorageBase[];
  auto* gate_up_storage =
      reinterpret_cast<typename GateUpKernel::SharedStorage*>(
          SharedStorageBase);
  GateUpKernel::invoke(gate_up_params, *gate_up_storage);

  // Every producer fences its own global writes before one thread publishes
  // CTA completion.  Only the first eight CTAs stay alive as consumers.
  __syncthreads();
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    atomicAdd(stage_counters + 0, 1);
  }
  const int consumer = static_cast<int>(
      (static_cast<std::int64_t>(blockIdx.z) * gridDim.y + blockIdx.y) *
          gridDim.x +
      blockIdx.x);
  if (consumer >= kDownTiles) {
    return;
  }
  if (threadIdx.x == 0) {
    while (atomicAdd(stage_counters + 0, 0) < kGateUpTiles) {
      __nanosleep(64);
    }
    __threadfence();
  }
  __syncthreads();

  // Eight consumers cover all ten rows.  Rows 8 and 9 are handled by
  // consumers 0 and 1.  The reduction and BF16->A4 rounding exactly match the
  // existing per-token QDQ definition.
  float* warp_max = reinterpret_cast<float*>(SharedStorageBase);
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int packed_columns = product_columns / 2;
  for (int row = consumer; row < rows; row += kDownTiles) {
    float maximum =
        threadIdx.x < kNTiles
            ? tile_max[row * kNTiles + threadIdx.x]
            : 0.0f;
    for (int offset = 16; offset > 0; offset >>= 1) {
      maximum = fmaxf(
          maximum,
          __shfl_down_sync(0xffffffffu, maximum, offset));
    }
    if (lane == 0) {
      warp_max[warp] = maximum;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      maximum = fmaxf(warp_max[0], warp_max[1]);
      warp_max[0] =
          __fdividef(fmaxf(maximum, 1.0e-8f), 7.0f);
      product_scale[row] = warp_max[0];
    }
    __syncthreads();

    const float scale = warp_max[0];
    for (int packed_column = threadIdx.x;
         packed_column < packed_columns;
         packed_column += blockDim.x) {
      const int first = 2 * packed_column;
      const int low = max(-7, min(7, __float2int_rn(
          static_cast<float>(
              product[static_cast<std::int64_t>(row) * product_columns +
                      first]) /
          scale)));
      const int high = max(-7, min(7, __float2int_rn(
          static_cast<float>(
              product[static_cast<std::int64_t>(row) * product_columns +
                      first + 1]) /
          scale)));
      packed_product[
          static_cast<std::int64_t>(row) * packed_columns + packed_column] =
          (static_cast<std::uint8_t>(low) & 0xF) |
          ((static_cast<std::uint8_t>(high) & 0xF) << 4);
    }
    __syncthreads();
  }

  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    atomicAdd(stage_counters + 1, 1);
    while (atomicAdd(stage_counters + 1, 0) < kDownTiles) {
      __nanosleep(64);
    }
    __threadfence();
  }
  __syncthreads();

  auto* down_storage =
      reinterpret_cast<typename DownKernel::SharedStorage*>(
          SharedStorageBase);
  DownKernel::invoke(down_params, *down_storage);

  // Reset only after every Down CTA has finished.  No CTA reads the counters
  // after this point, and same-stream ordering prevents the next invocation
  // from starting before this kernel completes.
  __syncthreads();
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    const int completed = atomicAdd(stage_counters + 2, 1);
    if (completed == kDownTiles - 1) {
      atomicExch(stage_counters + 0, 0);
      atomicExch(stage_counters + 1, 0);
      atomicExch(stage_counters + 2, 0);
      __threadfence();
    }
  }
}

// Fixed QuantVLA Flow MLP producer. The accepted GateUp visitor already
// materializes the exact BF16 GELU*Up -> Smooth -> R1 -> permutation boundary.
// Keep that CUTLASS mainloop unchanged, then use a cooperative grid barrier so
// the same launch can apply R2, derive the row-wise power-of-two A4 scale, and
// pack the carrier consumed by Down. One CTA owns one 32-wide R2 feature block;
// the ten token rows form WMMA's M dimension. This removes the standalone R2
// launch and avoids writing an otherwise-unused BF16 R2 tensor.
template <typename GemmKernel>
__global__ void cooperative_quantvla_flow_gate_up_r1_r2_a4_kernel(
    typename GemmKernel::Params gemm_params, ElementOutput* r1_workspace,
    const __nv_bfloat16* rotation_2, float* block_max,
    std::uint8_t* packed, float* scales) {
#if __CUDA_ARCH__ >= 800
  namespace cg = cooperative_groups;
  using namespace nvcuda;
  static_assert(GemmKernel::kThreadCount == 64);
  constexpr int kTokens = 10;
  constexpr int kColumns = 4096;
  constexpr int kFeatureBlocks = kColumns / 32;
  constexpr int kPackedPerBlock = 16;

  extern __shared__ int SharedStorageBase[];
  auto* gemm_storage =
      reinterpret_cast<typename GemmKernel::SharedStorage*>(
          SharedStorageBase);
  GemmKernel::invoke(gemm_params, *gemm_storage);
  __syncthreads();
  cg::grid_group grid = cg::this_grid();
  grid.sync();

  const int linear_block = static_cast<int>(
      (static_cast<std::int64_t>(blockIdx.z) * gridDim.y + blockIdx.y) *
          gridDim.x +
      blockIdx.x);
  if (linear_block >= kFeatureBlocks) return;

  auto* stage = reinterpret_cast<QuantVLAFlowR2Shared*>(SharedStorageBase);
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> accumulator;
  wmma::fill_fragment(accumulator, 0.0f);
#pragma unroll
  for (int k_start = 0; k_start < 32; k_start += 16) {
    for (int index = threadIdx.x; index < 16 * 16;
         index += blockDim.x) {
      const int token = index / 16;
      const int local_k = index - token * 16;
      __nv_bfloat16 value = __float2bfloat16(0.0f);
      if (token < kTokens) {
        value = reinterpret_cast<const __nv_bfloat16*>(r1_workspace)[
            token * kColumns + linear_block * 32 + k_start + local_k];
      }
      stage->a[index] = value;
    }
    __syncthreads();
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16,
                   wmma::row_major>
        a_fragment;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16,
                   wmma::row_major>
        b_fragment;
    wmma::load_matrix_sync(a_fragment, stage->a, 16);
    wmma::load_matrix_sync(
        b_fragment, rotation_2 + k_start * 32 + warp * 16, 32);
    wmma::mma_sync(accumulator, a_fragment, b_fragment, accumulator);
    __syncthreads();
  }
  wmma::store_matrix_sync(
      stage->c[warp], accumulator, 16, wmma::mem_row_major);
  __syncthreads();

  // Preserve QuantVLA's model-visible BF16 R2 boundary before both absmax and
  // integer rounding. Each warp owns alternating token rows and all 32 values.
  for (int token = warp; token < kTokens; token += 2) {
    const int column = lane;
    const __nv_bfloat16 value = __float2bfloat16_rn(
        stage->c[column / 16][token * 16 + column % 16]);
    stage->visible[token * 32 + column] = value;
    float maximum = fabsf(__bfloat162float(value));
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      maximum = fmaxf(
          maximum, __shfl_down_sync(0xffffffffu, maximum, offset));
    }
    if (lane == 0) {
      block_max[token * kFeatureBlocks + linear_block] = maximum;
    }
  }
  __syncthreads();
  grid.sync();

  // Ten CTAs reduce the 128 independent R2-block maxima into the exact
  // per-token nearest-power-of-two scale.
  if (linear_block < kTokens) {
    const int token = linear_block;
    float maximum = fmaxf(
        block_max[token * kFeatureBlocks + threadIdx.x],
        block_max[token * kFeatureBlocks + threadIdx.x + 64]);
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      maximum = fmaxf(
          maximum, __shfl_down_sync(0xffffffffu, maximum, offset));
    }
    if (lane == 0) stage->warp_max[warp] = maximum;
    __syncthreads();
    if (threadIdx.x == 0) {
      maximum = fmaxf(stage->warp_max[0], stage->warp_max[1]);
      const float raw_scale = __fdividef(fmaxf(maximum, 1.0e-8f), 7.0f);
      scales[token] = exp2f(nearbyintf(log2f(raw_scale)));
    }
  }
  grid.sync();

  // The R2 values remain in each CTA's shared memory across both grid
  // barriers, so packing only reads the ten FP32 scales from global memory.
  for (int index = threadIdx.x; index < kTokens * kPackedPerBlock;
       index += blockDim.x) {
    const int token = index / kPackedPerBlock;
    const int local_pair = index - token * kPackedPerBlock;
    const float scale = scales[token];
    const int first = 2 * local_pair;
    const int low = max(
        -7, min(7, __float2int_rn(
                        __bfloat162float(stage->visible[token * 32 + first]) /
                        scale)));
    const int high = max(
        -7, min(7, __float2int_rn(
                        __bfloat162float(
                            stage->visible[token * 32 + first + 1]) /
                        scale)));
    packed[token * (kColumns / 2) +
           linear_block * kPackedPerBlock + local_pair] =
        (static_cast<std::uint8_t>(low) & 0x0fU) |
        ((static_cast<std::uint8_t>(high) & 0x0fU) << 4);
  }
#endif
}

template <typename Configuration>
void launch_cooperative_flow_gate_up_quantize(
    const torch::Tensor& packed_input, const torch::Tensor& input_scale,
    const torch::Tensor& packed_weight, const torch::Tensor& weight_scale,
    torch::Tensor& product, torch::Tensor& packed_output,
    torch::Tensor& output_scale, std::int64_t logical_k,
    cudaStream_t stream) {
  using Device = typename Configuration::Device;
  using EVT = typename Configuration::EVT;
  using GemmKernel = typename Device::GemmKernel;
  constexpr std::size_t kSharedStorageSize =
      sizeof(typename GemmKernel::SharedStorage);
  int m = static_cast<int>(packed_input.size(0));
  const int n = static_cast<int>(packed_weight.size(0));
  const int k = static_cast<int>(logical_k);
  int product_columns = n / 2;
  const auto* input = reinterpret_cast<const Element*>(
      packed_input.data_ptr<std::uint8_t>());
  const auto* weight = reinterpret_cast<const Element*>(
      packed_weight.data_ptr<std::uint8_t>());
  auto* compact = reinterpret_cast<ElementOutput*>(
      product.data_ptr<at::BFloat16>());
  auto* packed = packed_output.data_ptr<std::uint8_t>();
  float* scales = output_scale.data_ptr<float>();

  typename EVT::Arguments callbacks{
      {
          {
              {},
              {weight_scale.data_ptr<float>(), 0.0f,
               {_0{}, _1{}, std::int64_t(n)}},
              {},
          },
          {input_scale.data_ptr<float>(), 0.0f,
           {_1{}, _0{}, std::int64_t(m)}},
          {},
      },
      {compact, scales},
  };
  typename Device::Arguments arguments(
      cutlass::gemm::GemmUniversalMode::kGemm,
      {m, n, k}, 1, callbacks,
      input, weight, nullptr, nullptr,
      std::int64_t(m) * k, std::int64_t(k) * n, 0, 0,
      k, k, 0, 0);
  const cutlass::Status implementable = Device::can_implement(arguments);
  TORCH_CHECK(
      implementable == cutlass::Status::kSuccess,
      "cooperative Flow GateUp cannot implement M=", m, " N=", n,
      " K=", k, ": ", cutlassGetStatusString(implementable));
  TORCH_CHECK(Device::get_workspace_size(arguments) == 0,
              "cooperative Flow GateUp unexpectedly requires workspace");

  int device = 0;
  int sm_count = 0;
  C10_CUDA_CHECK(cudaGetDevice(&device));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(
      &sm_count, cudaDevAttrMultiProcessorCount, device));
  if constexpr (kSharedStorageSize >= (48 << 10)) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        cooperative_flow_gate_up_quantize_kernel<GemmKernel>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        kSharedStorageSize));
  }
  int active_blocks_per_sm = 0;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &active_blocks_per_sm,
      cooperative_flow_gate_up_quantize_kernel<GemmKernel>,
      GemmKernel::kThreadCount, kSharedStorageSize));
  TORCH_CHECK(active_blocks_per_sm > 0,
              "cooperative Flow GateUp has zero occupancy");
  typename GemmKernel::Params params(
      arguments, sm_count, active_blocks_per_sm);
  const dim3 grid = params.get_grid_dims();
  const std::int64_t grid_blocks =
      static_cast<std::int64_t>(grid.x) * grid.y * grid.z;
  TORCH_CHECK(
      grid_blocks <=
          static_cast<std::int64_t>(sm_count) * active_blocks_per_sm,
      "cooperative Flow GateUp grid cannot co-reside: blocks=", grid_blocks,
      " capacity=", sm_count * active_blocks_per_sm);
  const dim3 block(GemmKernel::kThreadCount, 1, 1);
  void* kernel_arguments[] = {
      &params, &compact, &packed, &scales, &m, &product_columns,
  };
  C10_CUDA_CHECK(cudaLaunchCooperativeKernel(
      reinterpret_cast<void*>(
          cooperative_flow_gate_up_quantize_kernel<GemmKernel>),
      grid, block, kernel_arguments, kSharedStorageSize, stream));
}

template <typename Configuration, typename ParamT>
void launch_cooperative_flow_adarms_a4_gemm(
    const torch::Tensor& input, const torch::Tensor& modulation_scale,
    const torch::Tensor& modulation_shift, float epsilon,
    torch::Tensor& inverse_rms, torch::Tensor& packed_input,
    torch::Tensor& input_scale, const torch::Tensor& packed_weight,
    const torch::Tensor& weight_scale, torch::Tensor& output,
    cudaStream_t stream) {
  using Device = typename Configuration::Device;
  using EVT = typename Configuration::EVT;
  using GemmKernel = typename Device::GemmKernel;
  static_assert(GemmKernel::kThreadCount == 64,
                "Flow AdaRMS fusion requires a 64-thread GEMM");
  constexpr std::size_t kQuantStorageSize =
      1024 * sizeof(__nv_bfloat16) + 64 * sizeof(float);
  constexpr std::size_t kSharedStorageSize =
      sizeof(typename GemmKernel::SharedStorage) > kQuantStorageSize
          ? sizeof(typename GemmKernel::SharedStorage)
          : kQuantStorageSize;
  constexpr int kRows = 10;
  constexpr int kColumns = 1024;
  const int n = static_cast<int>(packed_weight.size(0));
  const auto* packed = reinterpret_cast<const Element*>(
      packed_input.data_ptr<std::uint8_t>());
  const auto* weight = reinterpret_cast<const Element*>(
      packed_weight.data_ptr<std::uint8_t>());
  auto* result = reinterpret_cast<ElementOutput*>(
      output.data_ptr<at::BFloat16>());

  typename EVT::Arguments callbacks{
      {
          {
              {},
              {weight_scale.data_ptr<float>(), 0.0f,
               {_0{}, _1{}, std::int64_t(n)}},
              {},
          },
          {input_scale.data_ptr<float>(), 0.0f,
           {_1{}, _0{}, std::int64_t(kRows)}},
          {},
      },
      {result, {std::int64_t(n), _1{},
                std::int64_t(kRows) * n}},
  };
  typename Device::Arguments arguments(
      cutlass::gemm::GemmUniversalMode::kGemm,
      {kRows, n, kColumns}, 1, callbacks,
      packed, weight, nullptr, nullptr,
      std::int64_t(kRows) * kColumns,
      std::int64_t(kColumns) * n, 0, 0,
      kColumns, kColumns, 0, 0);
  const cutlass::Status implementable = Device::can_implement(arguments);
  TORCH_CHECK(
      implementable == cutlass::Status::kSuccess,
      "cooperative Flow AdaRMS W4A4 cannot implement M=10 N=", n,
      " K=1024: ", cutlassGetStatusString(implementable));
  TORCH_CHECK(
      Device::get_workspace_size(arguments) == 0,
      "cooperative Flow AdaRMS W4A4 unexpectedly requires workspace");

  int device = 0;
  int sm_count = 0;
  C10_CUDA_CHECK(cudaGetDevice(&device));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(
      &sm_count, cudaDevAttrMultiProcessorCount, device));
  if constexpr (kSharedStorageSize >= (48 << 10)) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        cooperative_flow_adarms_a4_gemm_kernel<GemmKernel, ParamT>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        kSharedStorageSize));
  }
  int active_blocks_per_sm = 0;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &active_blocks_per_sm,
      cooperative_flow_adarms_a4_gemm_kernel<GemmKernel, ParamT>,
      GemmKernel::kThreadCount, kSharedStorageSize));
  TORCH_CHECK(
      active_blocks_per_sm > 0,
      "cooperative Flow AdaRMS W4A4 has zero occupancy");
  typename GemmKernel::Params params(
      arguments, sm_count, active_blocks_per_sm);
  const dim3 grid = params.get_grid_dims();
  const std::int64_t grid_blocks =
      static_cast<std::int64_t>(grid.x) * grid.y * grid.z;
  TORCH_CHECK(
      grid_blocks >= kRows,
      "cooperative Flow AdaRMS W4A4 requires at least ten CTAs");
  TORCH_CHECK(
      grid_blocks <=
          static_cast<std::int64_t>(sm_count) * active_blocks_per_sm,
      "cooperative Flow AdaRMS W4A4 grid cannot co-reside: blocks=",
      grid_blocks, " capacity=", sm_count * active_blocks_per_sm);
  const dim3 block(GemmKernel::kThreadCount, 1, 1);
  const auto* raw_input = reinterpret_cast<const __nv_bfloat16*>(
      input.data_ptr<at::BFloat16>());
  const auto* scale_pointer = reinterpret_cast<const ParamT*>(
      modulation_scale.data_ptr());
  const auto* shift_pointer = reinterpret_cast<const ParamT*>(
      modulation_shift.data_ptr());
  auto* inverse_pointer = inverse_rms.data_ptr<float>();
  auto* packed_pointer = packed_input.data_ptr<std::uint8_t>();
  auto* input_scale_pointer = input_scale.data_ptr<float>();
  void* kernel_arguments[] = {
      &params, &raw_input, &scale_pointer, &shift_pointer,
      &inverse_pointer, &packed_pointer, &input_scale_pointer, &epsilon,
  };
  C10_CUDA_CHECK(cudaLaunchCooperativeKernel(
      reinterpret_cast<void*>(
          cooperative_flow_adarms_a4_gemm_kernel<GemmKernel, ParamT>),
      grid, block, kernel_arguments, kSharedStorageSize, stream));
}

template <typename Configuration, typename ParamT>
void launch_cta_local_flow_adarms_a4_gemm(
    const torch::Tensor& input, const torch::Tensor& modulation_scale,
    const torch::Tensor& modulation_shift, float epsilon,
    torch::Tensor& inverse_rms, torch::Tensor& input_scale,
    torch::Tensor& packed_scratch, torch::Tensor& scale_scratch,
    torch::Tensor& inverse_scratch, const torch::Tensor& packed_weight,
    const torch::Tensor& weight_scale, torch::Tensor& output,
    cudaStream_t stream) {
  using Device = typename Configuration::Device;
  using EVT = typename Configuration::EVT;
  using GemmKernel = typename Device::GemmKernel;
  static_assert(GemmKernel::kThreadCount == 64,
                "CTA-local Flow fusion requires a 64-thread GEMM");
  constexpr std::size_t kQuantStorageSize =
      1024 * sizeof(__nv_bfloat16) + 64 * sizeof(float);
  constexpr std::size_t kSharedStorageSize =
      sizeof(typename GemmKernel::SharedStorage) > kQuantStorageSize
          ? sizeof(typename GemmKernel::SharedStorage)
          : kQuantStorageSize;
  constexpr int kRows = 10;
  constexpr int kColumns = 1024;
  constexpr int kPackedColumns = 512;
  const int n = static_cast<int>(packed_weight.size(0));
  const auto* weight = reinterpret_cast<const Element*>(
      packed_weight.data_ptr<std::uint8_t>());
  auto* result = reinterpret_cast<ElementOutput*>(
      output.data_ptr<at::BFloat16>());

  // The A pointer is replaced per CTA immediately before GemmKernel::invoke.
  const auto* placeholder = reinterpret_cast<const Element*>(
      packed_scratch.data_ptr<std::uint8_t>());
  typename EVT::Arguments callbacks{
      {
          {
              {},
              {weight_scale.data_ptr<float>(), 0.0f,
               {_0{}, _1{}, std::int64_t(n)}},
              {},
          },
          {input_scale.data_ptr<float>(), 0.0f,
           {_1{}, _0{}, std::int64_t(kRows)}},
          {},
      },
      {result, {std::int64_t(n), _1{}, std::int64_t(kRows) * n}},
  };
  typename Device::Arguments arguments(
      cutlass::gemm::GemmUniversalMode::kGemm,
      {kRows, n, kColumns}, 1, callbacks,
      placeholder, weight, nullptr, nullptr,
      std::int64_t(kRows) * kColumns,
      std::int64_t(kColumns) * n, 0, 0,
      kColumns, kColumns, 0, 0);
  TORCH_CHECK(
      Device::can_implement(arguments) == cutlass::Status::kSuccess,
      "CTA-local Flow AdaRMS W4A4 cannot implement M10 N", n,
      " K1024");
  TORCH_CHECK(Device::get_workspace_size(arguments) == 0,
              "CTA-local Flow fusion unexpectedly requires workspace");

  int device = 0;
  int sm_count = 0;
  C10_CUDA_CHECK(cudaGetDevice(&device));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(
      &sm_count, cudaDevAttrMultiProcessorCount, device));
  if constexpr (kSharedStorageSize >= (48 << 10)) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        cta_local_flow_adarms_a4_gemm_kernel<GemmKernel, ParamT>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        kSharedStorageSize));
  }
  int active_blocks_per_sm = 0;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &active_blocks_per_sm,
      cta_local_flow_adarms_a4_gemm_kernel<GemmKernel, ParamT>,
      GemmKernel::kThreadCount, kSharedStorageSize));
  TORCH_CHECK(active_blocks_per_sm > 0,
              "CTA-local Flow fusion has zero occupancy");
  typename GemmKernel::Params params(
      arguments, sm_count, active_blocks_per_sm);
  const dim3 grid = params.get_grid_dims();
  const std::int64_t grid_blocks =
      static_cast<std::int64_t>(grid.x) * grid.y * grid.z;
  TORCH_CHECK(
      packed_scratch.numel() >=
          grid_blocks * kRows * kPackedColumns,
      "CTA-local packed scratch is too small");
  TORCH_CHECK(scale_scratch.numel() >= grid_blocks * kRows &&
                  inverse_scratch.numel() >= grid_blocks * kRows,
              "CTA-local FP32 scratch is too small");
  const dim3 block(GemmKernel::kThreadCount, 1, 1);
  cta_local_flow_adarms_a4_gemm_kernel<GemmKernel, ParamT>
      <<<grid, block, kSharedStorageSize, stream>>>(
          params,
          reinterpret_cast<const __nv_bfloat16*>(
              input.data_ptr<at::BFloat16>()),
          reinterpret_cast<const ParamT*>(modulation_scale.data_ptr()),
          reinterpret_cast<const ParamT*>(modulation_shift.data_ptr()),
          inverse_rms.data_ptr<float>(), input_scale.data_ptr<float>(),
          packed_scratch.data_ptr<std::uint8_t>(),
          scale_scratch.data_ptr<float>(),
          inverse_scratch.data_ptr<float>(), epsilon);
}

template <typename GateUpConfiguration, typename DownConfiguration>
void launch_flow_mlp(
    const torch::Tensor& packed_input, const torch::Tensor& input_scale,
    const torch::Tensor& gate_up_weight,
    const torch::Tensor& gate_up_weight_scale,
    const torch::Tensor& down_weight, const torch::Tensor& down_weight_scale,
    const torch::Tensor& gate, const torch::Tensor& residual,
    torch::Tensor& product, torch::Tensor& packed_product,
    torch::Tensor& product_scale, torch::Tensor& output,
    torch::Tensor* stage_counters,
    cudaStream_t stream) {
  using GateUpDevice = typename GateUpConfiguration::Device;
  using GateUpEVT = typename GateUpConfiguration::EVT;
  using GateUpKernel = typename GateUpDevice::GemmKernel;
  using DownDevice = typename DownConfiguration::Device;
  using DownEVT = typename DownConfiguration::EVT;
  using DownKernel = typename DownDevice::GemmKernel;
  constexpr std::size_t kSharedStorageSize =
      sizeof(typename GateUpKernel::SharedStorage) >
              sizeof(typename DownKernel::SharedStorage)
          ? sizeof(typename GateUpKernel::SharedStorage)
          : sizeof(typename DownKernel::SharedStorage);
  constexpr int kRows = 10;
  constexpr int kInputColumns = 1024;
  constexpr int kGateUpColumns = 8192;
  constexpr int kProductColumns = 4096;
  constexpr int kOutputColumns = 1024;

  const auto* input = reinterpret_cast<const Element*>(
      packed_input.data_ptr<std::uint8_t>());
  const auto* gate_up = reinterpret_cast<const Element*>(
      gate_up_weight.data_ptr<std::uint8_t>());
  auto* compact = reinterpret_cast<ElementOutput*>(
      product.data_ptr<at::BFloat16>());
  auto* packed = packed_product.data_ptr<std::uint8_t>();
  float* scales = product_scale.data_ptr<float>();
  float* gate_up_max = GateUpConfiguration::kTileMax
      ? reinterpret_cast<float*>(output.data_ptr<at::BFloat16>())
      : scales;

  typename GateUpEVT::Arguments gate_up_callbacks{
      {
          {
              {},
              {gate_up_weight_scale.data_ptr<float>(), 0.0f,
               {_0{}, _1{}, std::int64_t(kGateUpColumns)}},
              {},
          },
          {input_scale.data_ptr<float>(), 0.0f,
           {_1{}, _0{}, std::int64_t(kRows)}},
          {},
      },
      {compact, gate_up_max},
  };
  typename GateUpDevice::Arguments gate_up_arguments(
      cutlass::gemm::GemmUniversalMode::kGemm,
      {kRows, kGateUpColumns, kInputColumns}, 1, gate_up_callbacks,
      input, gate_up, nullptr, nullptr,
      std::int64_t(kRows) * kInputColumns,
      std::int64_t(kInputColumns) * kGateUpColumns, 0, 0,
      kInputColumns, kInputColumns, 0, 0);
  const cutlass::Status gate_up_implementable =
      GateUpDevice::can_implement(gate_up_arguments);
  TORCH_CHECK(
      gate_up_implementable == cutlass::Status::kSuccess,
      "cooperative Flow MLP GateUp cannot implement: ",
      cutlassGetStatusString(gate_up_implementable));
  TORCH_CHECK(GateUpDevice::get_workspace_size(gate_up_arguments) == 0,
              "cooperative Flow MLP GateUp unexpectedly needs workspace");

  const auto* down_input = reinterpret_cast<const Element*>(
      packed_product.data_ptr<std::uint8_t>());
  const auto* down = reinterpret_cast<const Element*>(
      down_weight.data_ptr<std::uint8_t>());
  auto* gate_pointer =
      reinterpret_cast<ElementOutput*>(gate.data_ptr<at::BFloat16>());
  auto* residual_pointer =
      reinterpret_cast<ElementOutput*>(residual.data_ptr<at::BFloat16>());
  auto* result =
      reinterpret_cast<ElementOutput*>(output.data_ptr<at::BFloat16>());
  typename DownEVT::Arguments down_callbacks{
      {
          {
              {
                  {
                      {
                          {},
                          {down_weight_scale.data_ptr<float>(), 0.0f,
                           {_0{}, _1{}, std::int64_t(kOutputColumns)}},
                          {},
                      },
                      {product_scale.data_ptr<float>(), 0.0f,
                       {_1{}, _0{}, std::int64_t(kRows)}},
                      {},
                  },
                  {},
              },
              {gate_pointer, ElementOutput(0),
               {_0{}, _1{}, std::int64_t(kOutputColumns)}},
              {},
          },
          {residual_pointer, ElementOutput(0),
           {std::int64_t(kOutputColumns), _1{},
            std::int64_t(kRows) * kOutputColumns}},
          {},
      },
      {result,
       {std::int64_t(kOutputColumns), _1{},
        std::int64_t(kRows) * kOutputColumns}},
  };
  typename DownDevice::Arguments down_arguments(
      cutlass::gemm::GemmUniversalMode::kGemm,
      {kRows, kOutputColumns, kProductColumns}, 1, down_callbacks,
      down_input, down, nullptr, nullptr,
      std::int64_t(kRows) * kProductColumns,
      std::int64_t(kProductColumns) * kOutputColumns, 0, 0,
      kProductColumns, kProductColumns, 0, 0);
  const cutlass::Status down_implementable =
      DownDevice::can_implement(down_arguments);
  TORCH_CHECK(
      down_implementable == cutlass::Status::kSuccess,
      "cooperative Flow MLP Down cannot implement: ",
      cutlassGetStatusString(down_implementable));
  TORCH_CHECK(DownDevice::get_workspace_size(down_arguments) == 0,
              "cooperative Flow MLP Down unexpectedly needs workspace");

  int device = 0;
  int sm_count = 0;
  C10_CUDA_CHECK(cudaGetDevice(&device));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(
      &sm_count, cudaDevAttrMultiProcessorCount, device));
  if (stage_counters != nullptr) {
    if constexpr (kSharedStorageSize >= (48 << 10)) {
      C10_CUDA_CHECK(cudaFuncSetAttribute(
          producer_consumer_flow_mlp_kernel<GateUpKernel, DownKernel>,
          cudaFuncAttributeMaxDynamicSharedMemorySize,
          kSharedStorageSize));
    }
    int active_blocks_per_sm = 0;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &active_blocks_per_sm,
        producer_consumer_flow_mlp_kernel<GateUpKernel, DownKernel>,
        GateUpKernel::kThreadCount, kSharedStorageSize));
    TORCH_CHECK(active_blocks_per_sm > 0,
                "producer/consumer Flow MLP has zero occupancy");
    typename GateUpKernel::Params gate_up_params(
        gate_up_arguments, sm_count, active_blocks_per_sm);
    typename DownKernel::Params down_params(
        down_arguments, sm_count, active_blocks_per_sm);
    const dim3 grid = gate_up_params.get_grid_dims();
    const dim3 down_grid = down_params.get_grid_dims();
    const std::int64_t gate_up_blocks =
        static_cast<std::int64_t>(grid.x) * grid.y * grid.z;
    const std::int64_t down_blocks =
        static_cast<std::int64_t>(down_grid.x) * down_grid.y * down_grid.z;
    TORCH_CHECK(
        gate_up_blocks == 64 && down_blocks == 8,
        "producer/consumer Flow MLP requires 64 GateUp blocks and 8 Down "
        "blocks, got GateUp=", grid.x, "x", grid.y, "x", grid.z,
        " Down=", down_grid.x, "x", down_grid.y, "x", down_grid.z);
    const dim3 block(GateUpKernel::kThreadCount, 1, 1);
    int rows = kRows;
    int product_columns = kProductColumns;
    producer_consumer_flow_mlp_kernel<GateUpKernel, DownKernel>
        <<<grid, block, kSharedStorageSize, stream>>>(
            gate_up_params, down_params, compact, packed, scales,
            gate_up_max, stage_counters->data_ptr<int>(), rows,
            product_columns);
    return;
  }
  if constexpr (kSharedStorageSize >= (48 << 10)) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        cooperative_flow_mlp_kernel<
            GateUpKernel, DownKernel, GateUpConfiguration::kTileMax,
            GateUpConfiguration::kTileColumns>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        kSharedStorageSize));
  }
  int active_blocks_per_sm = 0;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &active_blocks_per_sm,
      cooperative_flow_mlp_kernel<
          GateUpKernel, DownKernel, GateUpConfiguration::kTileMax,
          GateUpConfiguration::kTileColumns>,
      GateUpKernel::kThreadCount, kSharedStorageSize));
  TORCH_CHECK(active_blocks_per_sm > 0,
              "cooperative Flow MLP has zero occupancy");
  typename GateUpKernel::Params gate_up_params(
      gate_up_arguments, sm_count, active_blocks_per_sm);
  typename DownKernel::Params down_params(
      down_arguments, sm_count, active_blocks_per_sm);
  const dim3 grid = gate_up_params.get_grid_dims();
  const std::int64_t grid_blocks =
      static_cast<std::int64_t>(grid.x) * grid.y * grid.z;
  TORCH_CHECK(
      grid_blocks <=
          static_cast<std::int64_t>(sm_count) * active_blocks_per_sm,
      "cooperative Flow MLP grid cannot co-reside: blocks=", grid_blocks,
      " capacity=", sm_count * active_blocks_per_sm);
  const dim3 block(GateUpKernel::kThreadCount, 1, 1);
  int rows = kRows;
  int product_columns = kProductColumns;
  void* kernel_arguments[] = {
      &gate_up_params, &down_params, &compact, &packed, &scales,
      &gate_up_max, &rows, &product_columns,
  };
  C10_CUDA_CHECK(cudaLaunchCooperativeKernel(
      reinterpret_cast<void*>(
          cooperative_flow_mlp_kernel<
              GateUpKernel, DownKernel, GateUpConfiguration::kTileMax,
              GateUpConfiguration::kTileColumns>),
      grid, block, kernel_arguments, kSharedStorageSize, stream));
}

}  // namespace dyq_w4a4_internal

using namespace dyq_w4a4_internal;

void cutlass_w4a4_flow_attention_o_quant_gated_residual_out_cuda(
    torch::Tensor input, torch::Tensor packed_input,
    torch::Tensor input_scale, torch::Tensor partial_max,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor gate, torch::Tensor residual, torch::Tensor output) {
  TORCH_CHECK(
      input.is_cuda() && packed_input.is_cuda() && input_scale.is_cuda() &&
          partial_max.is_cuda() && packed_weight.is_cuda() &&
          weight_scale.is_cuda() && gate.is_cuda() && residual.is_cuda() &&
          output.is_cuda(),
      "Flow O cooperative tensors must be CUDA");
  TORCH_CHECK(
      input.is_contiguous() && packed_input.is_contiguous() &&
          input_scale.is_contiguous() && partial_max.is_contiguous() &&
          packed_weight.is_contiguous() && weight_scale.is_contiguous() &&
          gate.is_contiguous() && residual.is_contiguous() &&
          output.is_contiguous(),
      "Flow O cooperative tensors must be contiguous");
  TORCH_CHECK(
      input.scalar_type() == torch::kBFloat16 &&
          packed_input.scalar_type() == torch::kUInt8 &&
          input_scale.scalar_type() == torch::kFloat32 &&
          partial_max.scalar_type() == torch::kFloat32 &&
          packed_weight.scalar_type() == torch::kUInt8 &&
          weight_scale.scalar_type() == torch::kFloat32 &&
          gate.scalar_type() == torch::kBFloat16 &&
          residual.scalar_type() == torch::kBFloat16 &&
          output.scalar_type() == torch::kBFloat16,
      "invalid Flow O cooperative dtypes");
  TORCH_CHECK(
      input.sizes() == torch::IntArrayRef({10, 2048}) &&
          packed_input.sizes() == torch::IntArrayRef({10, 1024}) &&
          input_scale.numel() == 10 && partial_max.numel() == 80 &&
          packed_weight.sizes() == torch::IntArrayRef({1024, 1024}) &&
          weight_scale.numel() == 1024 && gate.numel() == 1024 &&
          residual.sizes() == torch::IntArrayRef({10, 1024}) &&
          output.sizes() == residual.sizes(),
      "Flow O cooperative supports only M10 K2048 N1024");
  TORCH_CHECK(
      input.device() == packed_input.device() &&
          input.device() == input_scale.device() &&
          input.device() == partial_max.device() &&
          input.device() == packed_weight.device() &&
          input.device() == weight_scale.device() &&
          input.device() == gate.device() && input.device() == residual.device() &&
          input.device() == output.device(),
      "Flow O cooperative tensors must share one device");

  c10::cuda::CUDAGuard guard(input.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  using Configuration = SmallM16N128K256GatedResidual;
  using Device = typename Configuration::Device;
  using EVT = typename Configuration::EVT;
  using GemmKernel = typename Device::GemmKernel;
  static_assert(GemmKernel::kThreadCount == 64,
                "Flow O cooperative requires the production 64-thread GEMM");
  constexpr std::size_t kQuantStorageSize = 30 * sizeof(float);
  constexpr std::size_t kSharedStorageSize =
      sizeof(typename GemmKernel::SharedStorage) > kQuantStorageSize
          ? sizeof(typename GemmKernel::SharedStorage)
          : kQuantStorageSize;
  constexpr int kRows = 10;
  constexpr int kColumns = 1024;
  constexpr int kReduction = 2048;
  const int m = kRows;
  const int n = kColumns;
  const int k = kReduction;

  const auto* packed = reinterpret_cast<const Element*>(
      packed_input.data_ptr<std::uint8_t>());
  const auto* weight = reinterpret_cast<const Element*>(
      packed_weight.data_ptr<std::uint8_t>());
  auto* gate_pointer = reinterpret_cast<ElementOutput*>(
      gate.data_ptr<at::BFloat16>());
  auto* residual_pointer = reinterpret_cast<ElementOutput*>(
      residual.data_ptr<at::BFloat16>());
  auto* result = reinterpret_cast<ElementOutput*>(
      output.data_ptr<at::BFloat16>());
  EVT::Arguments callbacks{
      {  // AddResidual
          {  // GatedProjection
              {  // RoundedProjection
                  {  // MultiplyInput
                      {  // MultiplyWeight
                          {},
                          {weight_scale.data_ptr<float>(), 0.0f,
                           {_0{}, _1{}, std::int64_t(n)}},
                          {},
                      },
                      {input_scale.data_ptr<float>(), 0.0f,
                       {_1{}, _0{}, std::int64_t(m)}},
                      {},
                  },
                  {},
              },
              {gate_pointer, ElementOutput(0),
               {_0{}, _1{}, std::int64_t(n)}},
              {},
          },
          {residual_pointer, ElementOutput(0),
           {std::int64_t(n), _1{}, std::int64_t(m) * n}},
          {},
      },
      {result, {std::int64_t(n), _1{}, std::int64_t(m) * n}},
  };
  Device::Arguments arguments(
      cutlass::gemm::GemmUniversalMode::kGemm,
      {m, n, k}, 1, callbacks,
      packed, weight, nullptr, nullptr,
      std::int64_t(m) * k, std::int64_t(k) * n, 0, 0,
      k, k, 0, 0);
  const cutlass::Status implementable = Device::can_implement(arguments);
  TORCH_CHECK(
      implementable == cutlass::Status::kSuccess,
      "Flow O cooperative cannot implement fixed shape: ",
      cutlassGetStatusString(implementable));
  TORCH_CHECK(Device::get_workspace_size(arguments) == 0,
              "Flow O cooperative unexpectedly requires workspace");

  int device = 0;
  int sm_count = 0;
  C10_CUDA_CHECK(cudaGetDevice(&device));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(
      &sm_count, cudaDevAttrMultiProcessorCount, device));
  if constexpr (kSharedStorageSize >= (48 << 10)) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        cooperative_flow_attention_o_a4_gated_residual_kernel<GemmKernel>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, kSharedStorageSize));
  }
  int active_blocks_per_sm = 0;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &active_blocks_per_sm,
      cooperative_flow_attention_o_a4_gated_residual_kernel<GemmKernel>,
      GemmKernel::kThreadCount, kSharedStorageSize));
  TORCH_CHECK(active_blocks_per_sm > 0,
              "Flow O cooperative has zero occupancy");
  GemmKernel::Params params(arguments, sm_count, active_blocks_per_sm);
  const dim3 grid = params.get_grid_dims();
  const std::int64_t grid_blocks =
      static_cast<std::int64_t>(grid.x) * grid.y * grid.z;
  TORCH_CHECK(grid_blocks == 8,
              "Flow O cooperative requires exactly eight N128 CTAs, got ",
              grid.x, "x", grid.y, "x", grid.z);
  TORCH_CHECK(
      grid_blocks <=
          static_cast<std::int64_t>(sm_count) * active_blocks_per_sm,
      "Flow O cooperative grid cannot co-reside");
  const auto* source = reinterpret_cast<const __nv_bfloat16*>(
      input.data_ptr<at::BFloat16>());
  auto* packed_pointer = packed_input.data_ptr<std::uint8_t>();
  auto* scale_pointer = input_scale.data_ptr<float>();
  auto* partial_pointer = partial_max.data_ptr<float>();
  const dim3 block(GemmKernel::kThreadCount, 1, 1);
  void* kernel_arguments[] = {
      &params, &source, &packed_pointer, &scale_pointer, &partial_pointer,
  };
  C10_CUDA_CHECK(cudaLaunchCooperativeKernel(
      reinterpret_cast<void*>(
          cooperative_flow_attention_o_a4_gated_residual_kernel<GemmKernel>),
      grid, block, kernel_arguments, kSharedStorageSize, stream));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void cutlass_w4a4_flow_adarms_scaled_out_cuda(
    torch::Tensor input, torch::Tensor modulation_scale,
    torch::Tensor modulation_shift, double epsilon,
    torch::Tensor inverse_rms, torch::Tensor packed_input,
    torch::Tensor input_scale, torch::Tensor packed_weight,
    torch::Tensor weight_scale, torch::Tensor output) {
  TORCH_CHECK(
      input.is_cuda() && modulation_scale.is_cuda() &&
          modulation_shift.is_cuda() && inverse_rms.is_cuda() &&
          packed_input.is_cuda() && input_scale.is_cuda() &&
          packed_weight.is_cuda() && weight_scale.is_cuda() &&
          output.is_cuda(),
      "cooperative Flow AdaRMS W4A4 tensors must be CUDA");
  TORCH_CHECK(
      input.is_contiguous() && modulation_scale.is_contiguous() &&
          modulation_shift.is_contiguous() && inverse_rms.is_contiguous() &&
          packed_input.is_contiguous() && input_scale.is_contiguous() &&
          packed_weight.is_contiguous() && weight_scale.is_contiguous() &&
          output.is_contiguous(),
      "cooperative Flow AdaRMS W4A4 tensors must be contiguous");
  TORCH_CHECK(
      input.scalar_type() == torch::kBFloat16 &&
          (modulation_scale.scalar_type() == torch::kBFloat16 ||
           modulation_scale.scalar_type() == torch::kFloat32) &&
          modulation_shift.scalar_type() == modulation_scale.scalar_type() &&
          inverse_rms.scalar_type() == torch::kFloat32 &&
          packed_input.scalar_type() == torch::kUInt8 &&
          input_scale.scalar_type() == torch::kFloat32 &&
          packed_weight.scalar_type() == torch::kUInt8 &&
          weight_scale.scalar_type() == torch::kFloat32 &&
          output.scalar_type() == torch::kBFloat16,
      "invalid cooperative Flow AdaRMS W4A4 dtypes");
  TORCH_CHECK(
      input.sizes() == torch::IntArrayRef({10, 1024}) &&
          modulation_scale.numel() == 1024 &&
          modulation_shift.numel() == 1024 &&
          inverse_rms.numel() == 10 &&
          packed_input.sizes() == torch::IntArrayRef({10, 512}) &&
          input_scale.numel() == 10 &&
          packed_weight.dim() == 2 &&
          packed_weight.size(1) == 512 &&
          (packed_weight.size(0) == 2560 ||
           packed_weight.size(0) == 8192) &&
          weight_scale.numel() == packed_weight.size(0) &&
          output.dim() == 2 && output.size(0) == 10 &&
          output.size(1) == packed_weight.size(0),
      "cooperative Flow AdaRMS W4A4 supports only M10 K1024 "
      "QKV(N2560) or GateUp(N8192)");
  const auto device = input.device();
  TORCH_CHECK(
      modulation_scale.device() == device &&
          modulation_shift.device() == device &&
          inverse_rms.device() == device &&
          packed_input.device() == device &&
          input_scale.device() == device &&
          packed_weight.device() == device &&
          weight_scale.device() == device && output.device() == device,
      "cooperative Flow AdaRMS W4A4 tensors must share one device");
  TORCH_CHECK(
      epsilon > 0.0,
      "cooperative Flow AdaRMS W4A4 epsilon must be positive");
  c10::cuda::CUDAGuard guard(device);
  const auto stream = c10::cuda::getCurrentCUDAStream();
  if (modulation_scale.scalar_type() == torch::kBFloat16) {
    launch_cooperative_flow_adarms_a4_gemm<
        SmallM16N128K256, __nv_bfloat16>(
        input, modulation_scale, modulation_shift,
        static_cast<float>(epsilon), inverse_rms, packed_input,
        input_scale, packed_weight, weight_scale, output, stream);
  } else {
    launch_cooperative_flow_adarms_a4_gemm<
        SmallM16N128K256, float>(
        input, modulation_scale, modulation_shift,
        static_cast<float>(epsilon), inverse_rms, packed_input,
        input_scale, packed_weight, weight_scale, output, stream);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void cutlass_w4a4_flow_adarms_cta_local_scaled_out_cuda(
    torch::Tensor input, torch::Tensor modulation_scale,
    torch::Tensor modulation_shift, double epsilon,
    torch::Tensor inverse_rms, torch::Tensor input_scale,
    torch::Tensor packed_scratch, torch::Tensor scale_scratch,
    torch::Tensor inverse_scratch, torch::Tensor packed_weight,
    torch::Tensor weight_scale, torch::Tensor output) {
  TORCH_CHECK(
      input.is_cuda() && modulation_scale.is_cuda() &&
          modulation_shift.is_cuda() && inverse_rms.is_cuda() &&
          input_scale.is_cuda() && packed_scratch.is_cuda() &&
          scale_scratch.is_cuda() && inverse_scratch.is_cuda() &&
          packed_weight.is_cuda() && weight_scale.is_cuda() &&
          output.is_cuda(),
      "CTA-local Flow tensors must be CUDA");
  for (const auto& tensor : {input, modulation_scale, modulation_shift,
                             inverse_rms, input_scale, packed_scratch,
                             scale_scratch, inverse_scratch, packed_weight,
                             weight_scale, output}) {
    TORCH_CHECK(tensor.is_contiguous(),
                "CTA-local Flow tensors must be contiguous");
    TORCH_CHECK(tensor.device() == input.device(),
                "CTA-local Flow tensors must share one device");
  }
  TORCH_CHECK(
      input.scalar_type() == torch::kBFloat16 &&
          (modulation_scale.scalar_type() == torch::kBFloat16 ||
           modulation_scale.scalar_type() == torch::kFloat32) &&
          modulation_shift.scalar_type() == modulation_scale.scalar_type() &&
          inverse_rms.scalar_type() == torch::kFloat32 &&
          input_scale.scalar_type() == torch::kFloat32 &&
          packed_scratch.scalar_type() == torch::kUInt8 &&
          scale_scratch.scalar_type() == torch::kFloat32 &&
          inverse_scratch.scalar_type() == torch::kFloat32 &&
          packed_weight.scalar_type() == torch::kUInt8 &&
          weight_scale.scalar_type() == torch::kFloat32 &&
          output.scalar_type() == torch::kBFloat16,
      "invalid CTA-local Flow dtypes");
  TORCH_CHECK(
      input.sizes() == torch::IntArrayRef({10, 1024}) &&
          modulation_scale.numel() == 1024 &&
          modulation_shift.numel() == 1024 &&
          inverse_rms.numel() == 10 && input_scale.numel() == 10 &&
          packed_weight.dim() == 2 && packed_weight.size(1) == 512 &&
          (packed_weight.size(0) == 2560 ||
           packed_weight.size(0) == 8192) &&
          weight_scale.numel() == packed_weight.size(0) &&
          output.sizes() ==
              torch::IntArrayRef({10, packed_weight.size(0)}),
      "CTA-local Flow supports only M10 K1024 QKV/GateUp");
  TORCH_CHECK(epsilon > 0.0,
              "CTA-local Flow epsilon must be positive");
  c10::cuda::CUDAGuard guard(input.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  if (modulation_scale.scalar_type() == torch::kBFloat16) {
    launch_cta_local_flow_adarms_a4_gemm<
        SmallM16N128K256, __nv_bfloat16>(
        input, modulation_scale, modulation_shift,
        static_cast<float>(epsilon), inverse_rms, input_scale,
        packed_scratch, scale_scratch, inverse_scratch, packed_weight,
        weight_scale, output, stream);
  } else {
    launch_cta_local_flow_adarms_a4_gemm<SmallM16N128K256, float>(
        input, modulation_scale, modulation_shift,
        static_cast<float>(epsilon), inverse_rms, input_scale,
        packed_scratch, scale_scratch, inverse_scratch, packed_weight,
        weight_scale, output, stream);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void cutlass_w4a4_flow_qkv_rope_cache_out_cuda(
    torch::Tensor packed_input, torch::Tensor input_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor cosine, torch::Tensor sine, torch::Tensor query_output,
    torch::Tensor key_cache, torch::Tensor value_cache,
    std::int64_t cache_start) {
  TORCH_CHECK(
      packed_input.is_cuda() && input_scale.is_cuda() &&
          packed_weight.is_cuda() && weight_scale.is_cuda() &&
          cosine.is_cuda() && sine.is_cuda() && query_output.is_cuda() &&
          key_cache.is_cuda() && value_cache.is_cuda(),
      "Flow QKV/RoPE/cache tensors must be CUDA");
  TORCH_CHECK(
      packed_input.is_contiguous() && input_scale.is_contiguous() &&
          packed_weight.is_contiguous() && weight_scale.is_contiguous() &&
          cosine.is_contiguous() && sine.is_contiguous() &&
          query_output.is_contiguous() && key_cache.is_contiguous() &&
          value_cache.is_contiguous(),
      "Flow QKV/RoPE/cache tensors must be contiguous");
  TORCH_CHECK(
      packed_input.scalar_type() == torch::kUInt8 &&
          input_scale.scalar_type() == torch::kFloat32 &&
          packed_weight.scalar_type() == torch::kUInt8 &&
          weight_scale.scalar_type() == torch::kFloat32 &&
          cosine.scalar_type() == torch::kBFloat16 &&
          sine.scalar_type() == torch::kBFloat16 &&
          query_output.scalar_type() == torch::kBFloat16 &&
          key_cache.scalar_type() == torch::kBFloat16 &&
          value_cache.scalar_type() == torch::kBFloat16,
      "invalid Flow QKV/RoPE/cache dtypes");
  TORCH_CHECK(
      packed_input.sizes() == torch::IntArrayRef({10, 512}) &&
          input_scale.numel() == 10 &&
          packed_weight.sizes() == torch::IntArrayRef({2560, 512}) &&
          weight_scale.numel() == 2560 &&
          cosine.sizes() == torch::IntArrayRef({1, 10, 256}) &&
          sine.sizes() == cosine.sizes() &&
          query_output.sizes() == torch::IntArrayRef({1, 8, 10, 256}) &&
          key_cache.dim() == 4 && value_cache.sizes() == key_cache.sizes() &&
          key_cache.size(0) == 1 && key_cache.size(1) == 1 &&
          key_cache.size(3) == 256,
      "Flow QKV/RoPE/cache supports only the fixed pi0.5 M10 layout");
  TORCH_CHECK(cache_start >= 0 && cache_start + 10 <= key_cache.size(2),
              "Flow QKV/RoPE/cache suffix is out of bounds");
  const auto device = packed_input.device();
  for (const auto& tensor : {input_scale, packed_weight, weight_scale,
                             cosine, sine, query_output, key_cache,
                             value_cache}) {
    TORCH_CHECK(tensor.device() == device,
                "Flow QKV/RoPE/cache tensors must share one device");
  }
  c10::cuda::CUDAGuard guard(device);
  launch_flow_qkv_rope_cache<FlowM16N256K256QKVRopeCache>(
      packed_input, input_scale, packed_weight, weight_scale, cosine, sine,
      query_output, key_cache, value_cache, static_cast<int>(cache_start),
      c10::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void cutlass_w4a4_flow_product_quant_on_load_gated_residual_out_cuda(
    torch::Tensor product, torch::Tensor product_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor gate, torch::Tensor residual, torch::Tensor output) {
  TORCH_CHECK(
      product.is_cuda() && product_scale.is_cuda() &&
          packed_weight.is_cuda() && weight_scale.is_cuda() &&
          gate.is_cuda() && residual.is_cuda() && output.is_cuda(),
      "Flow product quant-on-load tensors must be CUDA");
  TORCH_CHECK(
      product.is_contiguous() && product_scale.is_contiguous() &&
          packed_weight.is_contiguous() && weight_scale.is_contiguous() &&
          gate.is_contiguous() && residual.is_contiguous() &&
          output.is_contiguous(),
      "Flow product quant-on-load tensors must be contiguous");
  TORCH_CHECK(
      product.scalar_type() == torch::kBFloat16 &&
          product_scale.scalar_type() == torch::kFloat32 &&
          packed_weight.scalar_type() == torch::kUInt8 &&
          weight_scale.scalar_type() == torch::kFloat32 &&
          gate.scalar_type() == torch::kBFloat16 &&
          residual.scalar_type() == torch::kBFloat16 &&
          output.scalar_type() == torch::kBFloat16,
      "invalid Flow product quant-on-load dtypes");
  TORCH_CHECK(
      product.sizes() == torch::IntArrayRef({10, 4096}) &&
          product_scale.numel() == 10 &&
          packed_weight.sizes() == torch::IntArrayRef({1024, 2048}) &&
          weight_scale.numel() == 1024 && gate.numel() == 1024 &&
          residual.sizes() == torch::IntArrayRef({10, 1024}) &&
          output.sizes() == torch::IntArrayRef({10, 1024}),
      "Flow product quant-on-load supports only M10 K4096 N1024");
  TORCH_CHECK(
      reinterpret_cast<std::uintptr_t>(
          product.data_ptr<at::BFloat16>()) ==
          reinterpret_cast<std::uintptr_t>(
              product_scale.data_ptr<float>()) +
              10 * sizeof(float),
      "Flow product scale must be the contiguous ten-float header "
      "immediately before product");
  const auto device = product.device();
  TORCH_CHECK(
      product_scale.device() == device &&
          packed_weight.device() == device &&
          weight_scale.device() == device && gate.device() == device &&
          residual.device() == device && output.device() == device,
      "Flow product quant-on-load tensors must share one device");
  c10::cuda::CUDAGuard guard(device);
  // launch_scaled_gated_residual obtains its opaque A pointer through the
  // production packed-INT4 Byte interface.  The custom iterator immediately
  // reinterprets that same address as BF16.  This dtype view changes neither
  // storage nor shape and performs no device work.
  auto product_pointer_view = product.view(torch::kUInt8);
  launch_scaled_gated_residual<
      FlowProductA4QuantOnLoadGatedResidual>(
      product_pointer_view, product_scale, packed_weight, weight_scale,
      gate, residual, output, 4096,
      c10::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void cutlass_w4a4_flow_gate_up_product_only_out_cuda(
    torch::Tensor packed_input, torch::Tensor input_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor product, std::int64_t logical_k) {
  TORCH_CHECK(
      packed_input.is_cuda() && input_scale.is_cuda() &&
          packed_weight.is_cuda() && weight_scale.is_cuda() &&
          product.is_cuda(),
      "compact Flow GateUp tensors must be CUDA");
  TORCH_CHECK(
      packed_input.is_contiguous() && input_scale.is_contiguous() &&
          packed_weight.is_contiguous() && weight_scale.is_contiguous() &&
          product.is_contiguous(),
      "compact Flow GateUp tensors must be contiguous");
  TORCH_CHECK(
      packed_input.scalar_type() == torch::kUInt8 &&
          packed_weight.scalar_type() == torch::kUInt8 &&
          input_scale.scalar_type() == torch::kFloat32 &&
          weight_scale.scalar_type() == torch::kFloat32 &&
          product.scalar_type() == torch::kBFloat16,
      "invalid compact Flow GateUp dtypes");
  TORCH_CHECK(
      logical_k == 1024 &&
          packed_input.sizes() == torch::IntArrayRef({10, 512}) &&
          input_scale.numel() == 10 &&
          packed_weight.sizes() == torch::IntArrayRef({8192, 512}) &&
          weight_scale.numel() == 8192 &&
          product.sizes() == torch::IntArrayRef({10, 4096}),
      "compact Flow GateUp supports only M10 N8192 K1024");
  const auto device = packed_input.device();
  TORCH_CHECK(
      input_scale.device() == device && packed_weight.device() == device &&
          weight_scale.device() == device && product.device() == device,
      "compact Flow GateUp tensors must share one device");
  c10::cuda::CUDAGuard guard(device);
  launch_scaled_gate_up_product<SmallM16N128K256GateUpProductOnly>(
      packed_input, input_scale, packed_weight, weight_scale, product,
      logical_k, c10::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void cutlass_w4a4_quantvla_flow_gate_up_smooth_r1_out_cuda(
    torch::Tensor packed_input, torch::Tensor input_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor smooth, torch::Tensor rotation,
    torch::Tensor inverse_permutation, torch::Tensor output,
    bool permute_output, std::int64_t variant) {
  TORCH_CHECK(
      packed_input.is_cuda() && input_scale.is_cuda() &&
          packed_weight.is_cuda() && weight_scale.is_cuda() &&
          smooth.is_cuda() && rotation.is_cuda() && output.is_cuda(),
      "fused QuantVLA Flow GateUp/R1 tensors must be CUDA");
  TORCH_CHECK(
      packed_input.is_contiguous() && input_scale.is_contiguous() &&
          packed_weight.is_contiguous() && weight_scale.is_contiguous() &&
          smooth.is_contiguous() && rotation.is_contiguous() &&
          output.is_contiguous(),
      "fused QuantVLA Flow GateUp/R1 tensors must be contiguous");
  TORCH_CHECK(
      packed_input.scalar_type() == torch::kUInt8 &&
          packed_weight.scalar_type() == torch::kUInt8 &&
          input_scale.scalar_type() == torch::kFloat32 &&
          weight_scale.scalar_type() == torch::kFloat32 &&
          smooth.scalar_type() == torch::kBFloat16 &&
          rotation.scalar_type() == torch::kBFloat16 &&
          output.scalar_type() == torch::kBFloat16,
      "invalid fused QuantVLA Flow GateUp/R1 dtypes");
  TORCH_CHECK(
      packed_input.sizes() == torch::IntArrayRef({10, 512}) &&
          input_scale.numel() == 10 &&
          packed_weight.sizes() == torch::IntArrayRef({8192, 512}) &&
          weight_scale.numel() == 8192 && smooth.numel() == 4096 &&
          rotation.sizes() == torch::IntArrayRef({32, 32}) &&
          output.sizes() == torch::IntArrayRef({10, 4096}),
      "fused QuantVLA Flow GateUp/R1 supports only M10 K1024 N8192");
  if (permute_output) {
    TORCH_CHECK(
        inverse_permutation.is_cuda() &&
            inverse_permutation.is_contiguous() &&
            inverse_permutation.scalar_type() == torch::kInt32 &&
            inverse_permutation.numel() == 4096,
        "permuted fused QuantVLA Flow GateUp/R1 requires int32 [4096]");
  }
  const auto device = packed_input.device();
  for (const auto& tensor : {input_scale, packed_weight, weight_scale,
                             smooth, rotation, output}) {
    TORCH_CHECK(tensor.device() == device,
                "fused QuantVLA Flow GateUp/R1 tensors must share device");
  }
  if (permute_output) {
    TORCH_CHECK(inverse_permutation.device() == device,
                "fused QuantVLA Flow GateUp/R1 permutation device mismatch");
  }
  c10::cuda::CUDAGuard guard(device);
  const auto stream = c10::cuda::getCurrentCUDAStream();
  if (permute_output) {
    switch (variant) {
      case 0:
        launch_scaled_gate_up_smooth_r1<
            SmallM16N128K256GateUpSmoothR1Permute>(
            packed_input, input_scale, packed_weight, weight_scale, smooth,
            rotation, inverse_permutation, output, 1024, stream);
        break;
      case 1:
        launch_scaled_gate_up_smooth_r1<
            SmallM16N128K256GateUpSmoothR1PermuteStage2>(
            packed_input, input_scale, packed_weight, weight_scale, smooth,
            rotation, inverse_permutation, output, 1024, stream);
        break;
      case 2:
        launch_scaled_gate_up_smooth_r1<
            SmallM16N128K256GateUpSmoothR1PermuteStage4>(
            packed_input, input_scale, packed_weight, weight_scale, smooth,
            rotation, inverse_permutation, output, 1024, stream);
        break;
      case 3:
        launch_scaled_gate_up_smooth_r1<
            SmallM16N128K128GateUpSmoothR1Permute>(
            packed_input, input_scale, packed_weight, weight_scale, smooth,
            rotation, inverse_permutation, output, 1024, stream);
        break;
      case 4:
        launch_scaled_gate_up_smooth_r1<
            SmallM16N128K128GateUpSmoothR1PermuteStage4>(
            packed_input, input_scale, packed_weight, weight_scale, smooth,
            rotation, inverse_permutation, output, 1024, stream);
        break;
      case 5:
        launch_scaled_gate_up_smooth_r1<
            SmallM16N128K256W128GateUpSmoothR1Permute>(
            packed_input, input_scale, packed_weight, weight_scale, smooth,
            rotation, inverse_permutation, output, 1024, stream);
        break;
      case 6:
        launch_scaled_gate_up_smooth_r1<
            SmallM16N64K256W32GateUpSmoothR1Permute>(
            packed_input, input_scale, packed_weight, weight_scale, smooth,
            rotation, inverse_permutation, output, 1024, stream);
        break;
      case 7:
        launch_scaled_gate_up_smooth_r1<
            SmallM16N64K256W32GateUpSmoothR1PermuteStage2>(
            packed_input, input_scale, packed_weight, weight_scale, smooth,
            rotation, inverse_permutation, output, 1024, stream);
        break;
      case 8:
        launch_scaled_gate_up_smooth_r1<
            SmallM16N64K256W32GateUpSmoothR1PermuteStage4>(
            packed_input, input_scale, packed_weight, weight_scale, smooth,
            rotation, inverse_permutation, output, 1024, stream);
        break;
      case 9:
        launch_scaled_gate_up_smooth_r1<
            SmallM16N64K128W32GateUpSmoothR1PermuteStage2>(
            packed_input, input_scale, packed_weight, weight_scale, smooth,
            rotation, inverse_permutation, output, 1024, stream);
        break;
      case 10:
        launch_scaled_gate_up_smooth_r1<
            SmallM16N64K128W32GateUpSmoothR1PermuteStage3>(
            packed_input, input_scale, packed_weight, weight_scale, smooth,
            rotation, inverse_permutation, output, 1024, stream);
        break;
      case 11:
        launch_scaled_gate_up_smooth_r1<
            SmallM16N64K128W32GateUpSmoothR1PermuteStage4>(
            packed_input, input_scale, packed_weight, weight_scale, smooth,
            rotation, inverse_permutation, output, 1024, stream);
        break;
      case 12:
        launch_scaled_gate_up_smooth_r1<
            SmallM16N64K256W32GateUpSmoothR1PermuteCachedMetadata>(
            packed_input, input_scale, packed_weight, weight_scale, smooth,
            rotation, inverse_permutation, output, 1024, stream);
        break;
      case 13:
        launch_scaled_gate_up_smooth_r1<
            SmallM16N64K256W32GateUpSmoothR1PermuteCachedAll>(
            packed_input, input_scale, packed_weight, weight_scale, smooth,
            rotation, inverse_permutation, output, 1024, stream);
        break;
      case 14:
        launch_scaled_gate_up_smooth_r1<
            SmallM16N64K256W32GateUpSmoothR1PermuteCachedMetadataStage2>(
            packed_input, input_scale, packed_weight, weight_scale, smooth,
            rotation, inverse_permutation, output, 1024, stream);
        break;
      case 15:
        launch_scaled_gate_up_smooth_r1<
            SmallM16N64K256W32GateUpSmoothR1PermuteCachedMetadataStage4>(
            packed_input, input_scale, packed_weight, weight_scale, smooth,
            rotation, inverse_permutation, output, 1024, stream);
        break;
      case 17:
        launch_scaled_gate_up_smooth_r1<
            SmallM16N64K256W32GateUpSmoothR1PermuteCachedMetadataApproxGelu>(
            packed_input, input_scale, packed_weight, weight_scale, smooth,
            rotation, inverse_permutation, output, 1024, stream);
        break;
      default:
        TORCH_CHECK(false, "unsupported fused QuantVLA GateUp/R1 variant: ",
                    variant);
    }
  } else {
    if (variant == 16) {
      launch_scaled_gate_up_smooth_r1<
          SmallM16N64K256W32GateUpSmoothR1UnpermutedCachedMetadata>(
          packed_input, input_scale, packed_weight, weight_scale, smooth,
          rotation, torch::Tensor(), output, 1024, stream);
    } else {
      TORCH_CHECK(
          variant == 0,
          "non-permuted fused QuantVLA GateUp/R1 only supports variant 0 or 16");
      launch_scaled_gate_up_smooth_r1<SmallM16N128K256GateUpSmoothR1>(
          packed_input, input_scale, packed_weight, weight_scale, smooth,
          rotation, torch::Tensor(), output, 1024, stream);
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void cutlass_w4a4_quantvla_flow_gate_up_r1_r2_a4_cooperative_out_cuda(
    torch::Tensor packed_input, torch::Tensor input_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor smooth, torch::Tensor rotation_1,
    torch::Tensor inverse_permutation, torch::Tensor rotation_2,
    torch::Tensor r1_workspace, torch::Tensor block_max,
    torch::Tensor packed, torch::Tensor scale) {
  TORCH_CHECK(
      packed_input.is_cuda() && input_scale.is_cuda() &&
          packed_weight.is_cuda() && weight_scale.is_cuda() &&
          smooth.is_cuda() && rotation_1.is_cuda() &&
          inverse_permutation.is_cuda() && rotation_2.is_cuda() &&
          r1_workspace.is_cuda() && block_max.is_cuda() &&
          packed.is_cuda() && scale.is_cuda(),
      "cooperative QuantVLA Flow GateUp/R2 tensors must be CUDA");
  TORCH_CHECK(
      packed_input.is_contiguous() && input_scale.is_contiguous() &&
          packed_weight.is_contiguous() && weight_scale.is_contiguous() &&
          smooth.is_contiguous() && rotation_1.is_contiguous() &&
          inverse_permutation.is_contiguous() && rotation_2.is_contiguous() &&
          r1_workspace.is_contiguous() && block_max.is_contiguous() &&
          packed.is_contiguous() && scale.is_contiguous(),
      "cooperative QuantVLA Flow GateUp/R2 tensors must be contiguous");
  TORCH_CHECK(
      packed_input.scalar_type() == torch::kUInt8 &&
          packed_input.sizes() == torch::IntArrayRef({10, 512}) &&
          input_scale.scalar_type() == torch::kFloat32 &&
          input_scale.numel() == 10 &&
          packed_weight.scalar_type() == torch::kUInt8 &&
          packed_weight.sizes() == torch::IntArrayRef({8192, 512}) &&
          weight_scale.scalar_type() == torch::kFloat32 &&
          weight_scale.numel() == 8192 &&
          smooth.scalar_type() == torch::kBFloat16 &&
          smooth.numel() == 4096 &&
          rotation_1.scalar_type() == torch::kBFloat16 &&
          rotation_1.sizes() == torch::IntArrayRef({32, 32}) &&
          inverse_permutation.scalar_type() == torch::kInt32 &&
          inverse_permutation.numel() == 4096 &&
          rotation_2.scalar_type() == torch::kBFloat16 &&
          rotation_2.sizes() == torch::IntArrayRef({32, 32}) &&
          r1_workspace.scalar_type() == torch::kBFloat16 &&
          r1_workspace.sizes() == torch::IntArrayRef({10, 4096}) &&
          block_max.scalar_type() == torch::kFloat32 &&
          block_max.sizes() == torch::IntArrayRef({10, 128}) &&
          packed.scalar_type() == torch::kUInt8 &&
          packed.sizes() == torch::IntArrayRef({10, 2048}) &&
          scale.scalar_type() == torch::kFloat32 && scale.numel() == 10,
      "cooperative QuantVLA Flow GateUp/R2 requires fixed pi0.5 tensors");
  const auto device = packed_input.device();
  for (const auto& tensor : {
           input_scale, packed_weight, weight_scale, smooth, rotation_1,
           inverse_permutation, rotation_2, r1_workspace, block_max, packed,
           scale}) {
    TORCH_CHECK(
        tensor.device() == device,
        "cooperative QuantVLA Flow GateUp/R2 tensors must share one device");
  }
  c10::cuda::CUDAGuard guard(device);
  launch_cooperative_quantvla_flow_gate_up_r1_r2_a4<
      SmallM16N64K256W32GateUpSmoothR1PermuteCachedMetadata>(
      packed_input, input_scale, packed_weight, weight_scale, smooth,
      rotation_1, inverse_permutation, rotation_2, r1_workspace, block_max,
      packed, scale, c10::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void cutlass_w4a4_flow_gate_up_quantize_cooperative_out_cuda(
    torch::Tensor packed_input, torch::Tensor input_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor product, torch::Tensor packed_output,
    torch::Tensor output_scale, std::int64_t logical_k) {
  TORCH_CHECK(
      packed_input.is_cuda() && input_scale.is_cuda() &&
          packed_weight.is_cuda() && weight_scale.is_cuda() &&
          product.is_cuda() && packed_output.is_cuda() &&
          output_scale.is_cuda(),
      "cooperative Flow GateUp tensors must be CUDA");
  TORCH_CHECK(
      packed_input.is_contiguous() && input_scale.is_contiguous() &&
          packed_weight.is_contiguous() && weight_scale.is_contiguous() &&
          product.is_contiguous() && packed_output.is_contiguous() &&
          output_scale.is_contiguous(),
      "cooperative Flow GateUp tensors must be contiguous");
  TORCH_CHECK(
      packed_input.scalar_type() == torch::kUInt8 &&
          packed_weight.scalar_type() == torch::kUInt8 &&
          input_scale.scalar_type() == torch::kFloat32 &&
          weight_scale.scalar_type() == torch::kFloat32 &&
          product.scalar_type() == torch::kBFloat16 &&
          packed_output.scalar_type() == torch::kUInt8 &&
          output_scale.scalar_type() == torch::kFloat32,
      "invalid cooperative Flow GateUp dtypes");
  TORCH_CHECK(
      packed_input.sizes() == torch::IntArrayRef({10, 512}) &&
          packed_weight.sizes() == torch::IntArrayRef({8192, 512}) &&
          logical_k == 1024 &&
          input_scale.numel() == 10 &&
          weight_scale.numel() == 8192 &&
          product.sizes() == torch::IntArrayRef({10, 4096}) &&
          packed_output.sizes() == torch::IntArrayRef({10, 2048}) &&
          output_scale.numel() == 10,
      "cooperative Flow GateUp supports only M10 N8192 K1024");
  TORCH_CHECK(
      packed_input.device() == input_scale.device() &&
          packed_input.device() == packed_weight.device() &&
          packed_input.device() == weight_scale.device() &&
          packed_input.device() == product.device() &&
          packed_input.device() == packed_output.device() &&
          packed_input.device() == output_scale.device(),
      "cooperative Flow GateUp tensors must share one device");
  c10::cuda::CUDAGuard guard(packed_input.device());
  launch_cooperative_flow_gate_up_quantize<
      SmallM16N128K256GateUpCooperative>(
      packed_input, input_scale, packed_weight, weight_scale,
      product, packed_output, output_scale, logical_k,
      c10::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void cutlass_w4a4_flow_mlp_cooperative_variant_out_cuda(
    torch::Tensor packed_input, torch::Tensor input_scale,
    torch::Tensor gate_up_weight, torch::Tensor gate_up_weight_scale,
    torch::Tensor down_weight, torch::Tensor down_weight_scale,
    torch::Tensor gate, torch::Tensor residual,
    torch::Tensor product, torch::Tensor packed_product,
    torch::Tensor product_scale, torch::Tensor output,
    std::int64_t variant) {
  TORCH_CHECK(
      packed_input.is_cuda() && input_scale.is_cuda() &&
          gate_up_weight.is_cuda() && gate_up_weight_scale.is_cuda() &&
          down_weight.is_cuda() && down_weight_scale.is_cuda() &&
          gate.is_cuda() && residual.is_cuda() && product.is_cuda() &&
          packed_product.is_cuda() && product_scale.is_cuda() &&
          output.is_cuda(),
      "cooperative Flow MLP tensors must be CUDA");
  TORCH_CHECK(
      packed_input.is_contiguous() && input_scale.is_contiguous() &&
          gate_up_weight.is_contiguous() &&
          gate_up_weight_scale.is_contiguous() &&
          down_weight.is_contiguous() &&
          down_weight_scale.is_contiguous() && gate.is_contiguous() &&
          residual.is_contiguous() && product.is_contiguous() &&
          packed_product.is_contiguous() && product_scale.is_contiguous() &&
          output.is_contiguous(),
      "cooperative Flow MLP tensors must be contiguous");
  TORCH_CHECK(
      packed_input.scalar_type() == torch::kUInt8 &&
          gate_up_weight.scalar_type() == torch::kUInt8 &&
          down_weight.scalar_type() == torch::kUInt8 &&
          input_scale.scalar_type() == torch::kFloat32 &&
          gate_up_weight_scale.scalar_type() == torch::kFloat32 &&
          down_weight_scale.scalar_type() == torch::kFloat32 &&
          gate.scalar_type() == torch::kBFloat16 &&
          residual.scalar_type() == torch::kBFloat16 &&
          product.scalar_type() == torch::kBFloat16 &&
          packed_product.scalar_type() == torch::kUInt8 &&
          product_scale.scalar_type() == torch::kFloat32 &&
          output.scalar_type() == torch::kBFloat16,
      "invalid cooperative Flow MLP dtypes");
  TORCH_CHECK(
      packed_input.sizes() == torch::IntArrayRef({10, 512}) &&
          input_scale.numel() == 10 &&
          gate_up_weight.sizes() == torch::IntArrayRef({8192, 512}) &&
          gate_up_weight_scale.numel() == 8192 &&
          down_weight.sizes() == torch::IntArrayRef({1024, 2048}) &&
          down_weight_scale.numel() == 1024 &&
          gate.numel() == 1024 &&
          residual.sizes() == torch::IntArrayRef({10, 1024}) &&
          product.sizes() == torch::IntArrayRef({10, 4096}) &&
          packed_product.sizes() == torch::IntArrayRef({10, 2048}) &&
          product_scale.numel() == 10 &&
          output.sizes() == torch::IntArrayRef({10, 1024}),
      "cooperative Flow MLP supports only M10 K1024 H4096");
  const auto device = packed_input.device();
  TORCH_CHECK(
      input_scale.device() == device &&
          gate_up_weight.device() == device &&
          gate_up_weight_scale.device() == device &&
          down_weight.device() == device &&
          down_weight_scale.device() == device && gate.device() == device &&
          residual.device() == device && product.device() == device &&
          packed_product.device() == device &&
          product_scale.device() == device && output.device() == device,
      "cooperative Flow MLP tensors must share one device");
  c10::cuda::CUDAGuard guard(device);
  if (variant == 0) {
    launch_flow_mlp<
        SmallM16N128K256GateUpTileMax,
        SmallM16N128K256GatedResidual>(
        packed_input, input_scale, gate_up_weight, gate_up_weight_scale,
        down_weight, down_weight_scale, gate, residual, product,
        packed_product, product_scale, output, nullptr,
        c10::cuda::getCurrentCUDAStream());
  } else if (variant == 1) {
    launch_flow_mlp<
        SmallM16N256K256W128GateUpTileMax,
        SmallM16N128K256GatedResidual>(
        packed_input, input_scale, gate_up_weight, gate_up_weight_scale,
        down_weight, down_weight_scale, gate, residual, product,
        packed_product, product_scale, output, nullptr,
        c10::cuda::getCurrentCUDAStream());
  } else {
    TORCH_CHECK(false, "unknown cooperative Flow MLP variant: ", variant);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void cutlass_w4a4_flow_mlp_cooperative_out_cuda(
    torch::Tensor packed_input, torch::Tensor input_scale,
    torch::Tensor gate_up_weight, torch::Tensor gate_up_weight_scale,
    torch::Tensor down_weight, torch::Tensor down_weight_scale,
    torch::Tensor gate, torch::Tensor residual,
    torch::Tensor product, torch::Tensor packed_product,
    torch::Tensor product_scale, torch::Tensor output) {
  cutlass_w4a4_flow_mlp_cooperative_variant_out_cuda(
      packed_input, input_scale, gate_up_weight, gate_up_weight_scale,
      down_weight, down_weight_scale, gate, residual, product,
      packed_product, product_scale, output, 0);
}

void cutlass_w4a4_flow_mlp_producer_consumer_out_cuda(
    torch::Tensor packed_input, torch::Tensor input_scale,
    torch::Tensor gate_up_weight, torch::Tensor gate_up_weight_scale,
    torch::Tensor down_weight, torch::Tensor down_weight_scale,
    torch::Tensor gate, torch::Tensor residual,
    torch::Tensor product, torch::Tensor packed_product,
    torch::Tensor product_scale, torch::Tensor stage_counters,
    torch::Tensor output) {
  TORCH_CHECK(
      stage_counters.is_cuda() && stage_counters.is_contiguous() &&
          stage_counters.scalar_type() == torch::kInt32 &&
          stage_counters.numel() == 3,
      "producer/consumer Flow MLP requires three contiguous CUDA int32 counters");
  TORCH_CHECK(
      packed_input.is_cuda() && input_scale.is_cuda() &&
          gate_up_weight.is_cuda() && gate_up_weight_scale.is_cuda() &&
          down_weight.is_cuda() && down_weight_scale.is_cuda() &&
          gate.is_cuda() && residual.is_cuda() && product.is_cuda() &&
          packed_product.is_cuda() && product_scale.is_cuda() &&
          output.is_cuda(),
      "producer/consumer Flow MLP tensors must be CUDA");
  TORCH_CHECK(
      packed_input.is_contiguous() && input_scale.is_contiguous() &&
          gate_up_weight.is_contiguous() &&
          gate_up_weight_scale.is_contiguous() &&
          down_weight.is_contiguous() &&
          down_weight_scale.is_contiguous() && gate.is_contiguous() &&
          residual.is_contiguous() && product.is_contiguous() &&
          packed_product.is_contiguous() && product_scale.is_contiguous() &&
          output.is_contiguous(),
      "producer/consumer Flow MLP tensors must be contiguous");
  TORCH_CHECK(
      packed_input.scalar_type() == torch::kUInt8 &&
          gate_up_weight.scalar_type() == torch::kUInt8 &&
          down_weight.scalar_type() == torch::kUInt8 &&
          input_scale.scalar_type() == torch::kFloat32 &&
          gate_up_weight_scale.scalar_type() == torch::kFloat32 &&
          down_weight_scale.scalar_type() == torch::kFloat32 &&
          gate.scalar_type() == torch::kBFloat16 &&
          residual.scalar_type() == torch::kBFloat16 &&
          product.scalar_type() == torch::kBFloat16 &&
          packed_product.scalar_type() == torch::kUInt8 &&
          product_scale.scalar_type() == torch::kFloat32 &&
          output.scalar_type() == torch::kBFloat16,
      "invalid producer/consumer Flow MLP dtypes");
  TORCH_CHECK(
      packed_input.sizes() == torch::IntArrayRef({10, 512}) &&
          input_scale.numel() == 10 &&
          gate_up_weight.sizes() == torch::IntArrayRef({8192, 512}) &&
          gate_up_weight_scale.numel() == 8192 &&
          down_weight.sizes() == torch::IntArrayRef({1024, 2048}) &&
          down_weight_scale.numel() == 1024 &&
          gate.numel() == 1024 &&
          residual.sizes() == torch::IntArrayRef({10, 1024}) &&
          product.sizes() == torch::IntArrayRef({10, 4096}) &&
          packed_product.sizes() == torch::IntArrayRef({10, 2048}) &&
          product_scale.numel() == 10 &&
          output.sizes() == torch::IntArrayRef({10, 1024}),
      "producer/consumer Flow MLP supports only M10 K1024 H4096");
  const auto device = packed_input.device();
  TORCH_CHECK(
      input_scale.device() == device &&
          gate_up_weight.device() == device &&
          gate_up_weight_scale.device() == device &&
          down_weight.device() == device &&
          down_weight_scale.device() == device && gate.device() == device &&
          residual.device() == device && product.device() == device &&
          packed_product.device() == device &&
          product_scale.device() == device &&
          stage_counters.device() == device && output.device() == device,
      "producer/consumer Flow MLP tensors must share one device");
  c10::cuda::CUDAGuard guard(device);
  launch_flow_mlp<
      SmallM16N128K256GateUpTileMax,
      SmallM16N128K256GatedResidual>(
      packed_input, input_scale, gate_up_weight, gate_up_weight_scale,
      down_weight, down_weight_scale, gate, residual, product,
      packed_product, product_scale, output, &stage_counters,
      c10::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void cutlass_w4a4_scaled_variant_out_cuda(
    torch::Tensor packed_input, torch::Tensor input_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor output, std::int64_t logical_k, std::int64_t variant) {
  TORCH_CHECK(packed_input.is_cuda() && packed_weight.is_cuda() && input_scale.is_cuda() && weight_scale.is_cuda(),
              "W4A4 tensors must be CUDA");
  TORCH_CHECK(packed_input.is_contiguous() && packed_weight.is_contiguous() && input_scale.is_contiguous() && weight_scale.is_contiguous(),
              "W4A4 tensors must be contiguous");
  TORCH_CHECK(packed_input.scalar_type() == torch::kUInt8 && packed_weight.scalar_type() == torch::kUInt8,
              "packed tensors must be uint8");
  TORCH_CHECK(input_scale.scalar_type() == torch::kFloat32 && weight_scale.scalar_type() == torch::kFloat32,
              "scales must be float32");
  TORCH_CHECK(logical_k > 0 && logical_k % 64 == 0, "K must be a positive multiple of 64");
  TORCH_CHECK(packed_input.size(1) * 2 == logical_k && packed_weight.size(1) * 2 == logical_k,
              "packed K mismatch");
  TORCH_CHECK(input_scale.numel() == packed_input.size(0) && weight_scale.numel() == packed_weight.size(0),
              "scale dimensions do not match matrices");
  TORCH_CHECK(output.is_cuda() && output.is_contiguous() && output.scalar_type() == torch::kBFloat16,
              "output must be contiguous CUDA BF16");
  TORCH_CHECK(output.device() == packed_input.device() && packed_weight.device() == packed_input.device() &&
                  input_scale.device() == packed_input.device() && weight_scale.device() == packed_input.device(),
              "all W4A4 tensors must be on the same device");
  TORCH_CHECK(output.dim() == 2 && output.size(0) == packed_input.size(0) &&
                  output.size(1) == packed_weight.size(0),
              "output shape mismatch");
  c10::cuda::CUDAGuard guard(packed_input.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  if (packed_input.size(0) <= 64) {
    if (variant == 0) {
      launch_scaled<Small>(packed_input, input_scale, packed_weight,
                           weight_scale, output, logical_k, stream);
    } else if (variant == 1) {
      launch_scaled<SmallM16N128K256>(
          packed_input, input_scale, packed_weight,
          weight_scale, output, logical_k, stream);
    } else if (variant == 2) {
      launch_scaled<SmallM16N64K256>(
          packed_input, input_scale, packed_weight,
          weight_scale, output, logical_k, stream);
    } else if (variant == 3) {
      launch_scaled<SmallM16N128K128>(
          packed_input, input_scale, packed_weight,
          weight_scale, output, logical_k, stream);
    } else if (variant == 4) {
      launch_scaled<SmallM16N64K128>(
          packed_input, input_scale, packed_weight,
          weight_scale, output, logical_k, stream);
    } else if (variant == 5) {
      launch_scaled<SmallM16N256K256>(
          packed_input, input_scale, packed_weight,
          weight_scale, output, logical_k, stream);
    } else if (variant == 6) {
      launch_scaled<SmallM16N128K256Stage2>(
          packed_input, input_scale, packed_weight,
          weight_scale, output, logical_k, stream);
    } else if (variant == 7) {
      launch_scaled<SmallM16N128K256Stage4>(
          packed_input, input_scale, packed_weight,
          weight_scale, output, logical_k, stream);
    } else {
      TORCH_CHECK(false, "unknown small-M W4A4 variant: ", variant);
    }
  } else {
    if (variant == 0) {
      launch_scaled<Large>(packed_input, input_scale, packed_weight, weight_scale,
                           output, logical_k, stream);
    } else if (variant == 1) {
      launch_scaled<LargeN256>(packed_input, input_scale, packed_weight,
                               weight_scale, output, logical_k, stream);
    } else if (variant == 2) {
      launch_scaled<LargeN64>(packed_input, input_scale, packed_weight,
                              weight_scale, output, logical_k, stream);
    } else if (variant == 3) {
      launch_scaled<LargeM64N128>(packed_input, input_scale, packed_weight,
                                  weight_scale, output, logical_k, stream);
    } else if (variant == 4) {
      launch_scaled<LargeK128>(packed_input, input_scale, packed_weight,
                               weight_scale, output, logical_k, stream);
    } else if (variant == 5) {
      launch_scaled<LargeN256K128>(packed_input, input_scale, packed_weight,
                                   weight_scale, output, logical_k, stream);
    } else if (variant == 6) {
      launch_scaled<LargeM64N256K128>(packed_input, input_scale, packed_weight,
                                      weight_scale, output, logical_k, stream);
    } else if (variant == 7) {
      launch_scaled<LargeM64N128K128>(packed_input, input_scale, packed_weight,
                                      weight_scale, output, logical_k, stream);
    } else if (variant == 8) {
      launch_scaled<LargeN64K128>(packed_input, input_scale, packed_weight,
                                  weight_scale, output, logical_k, stream);
    } else if (variant == 9) {
      launch_scaled<LargeM256N128K128>(
          packed_input, input_scale, packed_weight, weight_scale,
          output, logical_k, stream);
    } else if (variant == 10) {
      launch_scaled<LargeM256N64K128>(
          packed_input, input_scale, packed_weight, weight_scale,
          output, logical_k, stream);
    } else if (variant == 11) {
      launch_scaled<LargeM256N128K128Stage2>(
          packed_input, input_scale, packed_weight, weight_scale,
          output, logical_k, stream);
    } else {
      TORCH_CHECK(false, "unknown large-M W4A4 variant: ", variant);
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void cutlass_w4a4_scaled_out_cuda(
    torch::Tensor packed_input, torch::Tensor input_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor output, std::int64_t logical_k) {
  // The frozen pi0.5 flow path has M=10.  A 16-row CTA avoids computing the
  // 54 empty rows imposed by the generic 64-row tile.  The large prefix path
  // keeps its independently tuned 128-row kernel.
  // Frozen SM80 shape policy from the v2 hot-shape tournament. The very-wide
  // prefix GateUp retains the 128-row CTA; QKV benefits from a 64-row CTA.
  const std::int64_t variant = packed_input.size(0) <= 16
      ? 1
      : (packed_input.size(0) <= 64
             ? 0
             : (packed_weight.size(0) == 32768 ? 4 : 7));
  cutlass_w4a4_scaled_variant_out_cuda(
      packed_input, input_scale, packed_weight, weight_scale,
      output, logical_k, variant);
}

void cutlass_w4a2_scaled_out_cuda(
    torch::Tensor packed_input, torch::Tensor input_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor output, std::int64_t logical_k) {
  TORCH_CHECK(
      packed_input.is_cuda() && input_scale.is_cuda() &&
          packed_weight.is_cuda() && weight_scale.is_cuda() &&
          output.is_cuda(),
      "W4A2 tensors must be CUDA");
  TORCH_CHECK(
      packed_input.is_contiguous() && input_scale.is_contiguous() &&
          packed_weight.is_contiguous() && weight_scale.is_contiguous() &&
          output.is_contiguous(),
      "W4A2 tensors must be contiguous");
  TORCH_CHECK(
      packed_input.scalar_type() == torch::kUInt8 &&
          packed_weight.scalar_type() == torch::kUInt8 &&
          input_scale.scalar_type() == torch::kFloat32 &&
          weight_scale.scalar_type() == torch::kFloat32 &&
          output.scalar_type() == torch::kBFloat16,
      "invalid W4A2 dtypes");
  TORCH_CHECK(
      logical_k > 0 && logical_k % 64 == 0 &&
          packed_input.size(1) * 4 == logical_k &&
          packed_weight.size(1) * 2 == logical_k,
      "invalid packed W4A2 K");
  TORCH_CHECK(
      input_scale.numel() == packed_input.size(0) &&
          weight_scale.numel() == packed_weight.size(0) &&
          output.dim() == 2 && output.size(0) == packed_input.size(0) &&
          output.size(1) == packed_weight.size(0),
      "W4A2 shape mismatch");
  TORCH_CHECK(
      packed_input.device() == packed_weight.device() &&
          packed_input.device() == input_scale.device() &&
          packed_input.device() == weight_scale.device() &&
          packed_input.device() == output.device(),
      "W4A2 tensors must share one device");
  c10::cuda::CUDAGuard guard(packed_input.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  if (packed_input.size(0) <= 16) {
    launch_scaled<A2SmallM16N128K256>(
        packed_input, input_scale, packed_weight, weight_scale,
        output, logical_k, stream);
  } else if (packed_weight.size(0) == 32768) {
    launch_scaled<A2LargeK128>(
        packed_input, input_scale, packed_weight, weight_scale,
        output, logical_k, stream);
  } else {
    launch_scaled<A2LargeM64N128K128>(
        packed_input, input_scale, packed_weight, weight_scale,
        output, logical_k, stream);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void cutlass_w4a2_scaled_residual_out_cuda(
    torch::Tensor packed_input, torch::Tensor input_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor residual, torch::Tensor output,
    std::int64_t logical_k) {
  TORCH_CHECK(
      packed_input.is_cuda() && input_scale.is_cuda() &&
          packed_weight.is_cuda() && weight_scale.is_cuda() &&
          residual.is_cuda() && output.is_cuda(),
      "W4A2 residual tensors must be CUDA");
  TORCH_CHECK(
      packed_input.is_contiguous() && input_scale.is_contiguous() &&
          packed_weight.is_contiguous() && weight_scale.is_contiguous() &&
          residual.is_contiguous() && output.is_contiguous(),
      "W4A2 residual tensors must be contiguous");
  TORCH_CHECK(
      packed_input.scalar_type() == torch::kUInt8 &&
          packed_weight.scalar_type() == torch::kUInt8 &&
          input_scale.scalar_type() == torch::kFloat32 &&
          weight_scale.scalar_type() == torch::kFloat32 &&
          residual.scalar_type() == torch::kBFloat16 &&
          output.scalar_type() == torch::kBFloat16,
      "invalid W4A2 residual dtypes");
  TORCH_CHECK(
      logical_k > 0 && logical_k % 64 == 0 &&
          packed_input.size(1) * 4 == logical_k &&
          packed_weight.size(1) * 2 == logical_k,
      "invalid residual W4A2 K");
  TORCH_CHECK(
      input_scale.numel() == packed_input.size(0) &&
          weight_scale.numel() == packed_weight.size(0) &&
          residual.dim() == 2 && output.dim() == 2 &&
          residual.sizes() == output.sizes() &&
          output.size(0) == packed_input.size(0) &&
          output.size(1) == packed_weight.size(0),
      "W4A2 residual shape mismatch");
  TORCH_CHECK(
      packed_input.device() == packed_weight.device() &&
          packed_input.device() == input_scale.device() &&
          packed_input.device() == weight_scale.device() &&
          packed_input.device() == residual.device() &&
          packed_input.device() == output.device(),
      "W4A2 residual tensors must share one device");
  c10::cuda::CUDAGuard guard(packed_input.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  if (packed_input.size(0) <= 16) {
    launch_scaled_residual<A2SmallM16N128K256Residual>(
        packed_input, input_scale, packed_weight, weight_scale,
        residual, output, logical_k, stream);
  } else {
    launch_scaled_residual<A2LargeM64N128K128Residual>(
        packed_input, input_scale, packed_weight, weight_scale,
        residual, output, logical_k, stream);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void cutlass_w4a2_scaled_gated_residual_out_cuda(
    torch::Tensor packed_input, torch::Tensor input_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor gate, torch::Tensor residual, torch::Tensor output,
    std::int64_t logical_k) {
  TORCH_CHECK(
      packed_input.is_cuda() && input_scale.is_cuda() &&
          packed_weight.is_cuda() && weight_scale.is_cuda() && gate.is_cuda() &&
          residual.is_cuda() && output.is_cuda(),
      "W4A2 gated residual tensors must be CUDA");
  TORCH_CHECK(
      packed_input.is_contiguous() && input_scale.is_contiguous() &&
          packed_weight.is_contiguous() && weight_scale.is_contiguous() &&
          gate.is_contiguous() && residual.is_contiguous() &&
          output.is_contiguous(),
      "W4A2 gated residual tensors must be contiguous");
  TORCH_CHECK(
      packed_input.scalar_type() == torch::kUInt8 &&
          packed_weight.scalar_type() == torch::kUInt8 &&
          input_scale.scalar_type() == torch::kFloat32 &&
          weight_scale.scalar_type() == torch::kFloat32 &&
          gate.scalar_type() == torch::kBFloat16 &&
          residual.scalar_type() == torch::kBFloat16 &&
          output.scalar_type() == torch::kBFloat16,
      "invalid W4A2 gated residual dtypes");
  TORCH_CHECK(
      packed_input.size(0) <= 16 && logical_k > 0 && logical_k % 64 == 0 &&
          packed_input.size(1) * 4 == logical_k &&
          packed_weight.size(1) * 2 == logical_k,
      "invalid gated residual W4A2 shape");
  TORCH_CHECK(
      input_scale.numel() == packed_input.size(0) &&
          weight_scale.numel() == packed_weight.size(0) &&
          gate.dim() == 1 && gate.numel() == packed_weight.size(0) &&
          residual.dim() == 2 && output.dim() == 2 &&
          residual.sizes() == output.sizes() &&
          output.size(0) == packed_input.size(0) &&
          output.size(1) == packed_weight.size(0),
      "W4A2 gated residual shape mismatch");
  TORCH_CHECK(
      packed_input.device() == packed_weight.device() &&
          packed_input.device() == input_scale.device() &&
          packed_input.device() == weight_scale.device() &&
          packed_input.device() == gate.device() &&
          packed_input.device() == residual.device() &&
          packed_input.device() == output.device(),
      "W4A2 gated residual tensors must share one device");
  c10::cuda::CUDAGuard guard(packed_input.device());
  launch_scaled_gated_residual<A2SmallM16N128K256GatedResidual>(
      packed_input, input_scale, packed_weight, weight_scale, gate,
      residual, output, logical_k, c10::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

#if 0  // Retained as a rejected layout experiment; see compile audit.
void cutlass_congruous_w4a4_scaled_out_cuda(
    torch::Tensor packed_input, torch::Tensor input_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor output, std::int64_t logical_k) {
  TORCH_CHECK(packed_input.is_cuda() && packed_weight.is_cuda() &&
                  input_scale.is_cuda() && weight_scale.is_cuda() && output.is_cuda(),
              "congruous W4A4 tensors must be CUDA");
  TORCH_CHECK(packed_input.is_contiguous() && packed_weight.is_contiguous() &&
                  input_scale.is_contiguous() && weight_scale.is_contiguous() &&
                  output.is_contiguous(),
              "congruous W4A4 tensors must be contiguous");
  TORCH_CHECK(packed_input.scalar_type() == torch::kUInt8 &&
                  packed_weight.scalar_type() == torch::kUInt8 &&
                  input_scale.scalar_type() == torch::kFloat32 &&
                  weight_scale.scalar_type() == torch::kFloat32 &&
                  output.scalar_type() == torch::kBFloat16,
              "invalid congruous W4A4 dtypes");
  TORCH_CHECK(logical_k > 0 && logical_k % 256 == 0 &&
                  packed_input.size(1) * 2 == logical_k &&
                  packed_weight.size(1) * 2 == logical_k,
              "invalid congruous W4A4 K");
  TORCH_CHECK(input_scale.numel() == packed_input.size(0) &&
                  weight_scale.numel() == packed_weight.size(0) &&
                  output.size(0) == packed_input.size(0) &&
                  output.size(1) == packed_weight.size(0),
              "congruous W4A4 shape mismatch");
  c10::cuda::CUDAGuard guard(packed_input.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  if (packed_input.size(0) <= 64) {
    launch_scaled<CongruousSmall>(packed_input, input_scale, packed_weight,
                                  weight_scale, output, logical_k, stream);
  } else {
    launch_scaled<CongruousLarge>(packed_input, input_scale, packed_weight,
                                  weight_scale, output, logical_k, stream);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
#endif

torch::Tensor cutlass_w4a4_scaled_cuda(torch::Tensor packed_input,
                                       torch::Tensor input_scale,
                                       torch::Tensor packed_weight,
                                       torch::Tensor weight_scale,
                                       std::int64_t logical_k) {
  auto output = torch::empty(
      {packed_input.size(0), packed_weight.size(0)},
      packed_input.options().dtype(torch::kBFloat16));
  cutlass_w4a4_scaled_out_cuda(
      packed_input, input_scale, packed_weight, weight_scale, output, logical_k);
  return output;
}

void cutlass_w4a4_scaled_residual_variant_out_cuda(
    torch::Tensor packed_input, torch::Tensor input_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor residual, torch::Tensor output, std::int64_t logical_k,
    std::int64_t variant) {
  TORCH_CHECK(packed_input.is_cuda() && packed_weight.is_cuda() && input_scale.is_cuda() &&
                  weight_scale.is_cuda() && residual.is_cuda() && output.is_cuda(),
              "fused residual tensors must be CUDA");
  TORCH_CHECK(packed_input.is_contiguous() && packed_weight.is_contiguous() && input_scale.is_contiguous() &&
                  weight_scale.is_contiguous() && residual.is_contiguous() && output.is_contiguous(),
              "fused residual tensors must be contiguous");
  TORCH_CHECK(packed_input.scalar_type() == torch::kUInt8 && packed_weight.scalar_type() == torch::kUInt8 &&
                  input_scale.scalar_type() == torch::kFloat32 && weight_scale.scalar_type() == torch::kFloat32,
              "invalid packed/scaling dtypes");
  TORCH_CHECK(residual.scalar_type() == torch::kBFloat16 && output.scalar_type() == torch::kBFloat16,
              "residual and output must be BF16");
  TORCH_CHECK(logical_k > 0 && logical_k % 64 == 0 && packed_input.size(1) * 2 == logical_k &&
                  packed_weight.size(1) * 2 == logical_k,
              "invalid packed K");
  TORCH_CHECK(residual.dim() == 2 && output.dim() == 2 && residual.sizes() == output.sizes() &&
                  output.size(0) == packed_input.size(0) && output.size(1) == packed_weight.size(0),
              "residual/output shape mismatch");
  c10::cuda::CUDAGuard guard(packed_input.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  if (packed_input.size(0) <= 64) {
    if (variant == 0) {
      launch_scaled_residual<SmallResidual>(
          packed_input, input_scale, packed_weight, weight_scale,
          residual, output, logical_k, stream);
    } else if (variant == 1) {
      launch_scaled_residual<SmallM16N128K256Residual>(
          packed_input, input_scale, packed_weight, weight_scale,
          residual, output, logical_k, stream);
    } else if (variant == 2) {
      launch_scaled_residual<SmallM16N256K256Residual>(
          packed_input, input_scale, packed_weight, weight_scale,
          residual, output, logical_k, stream);
    } else if (variant == 3) {
      launch_scaled_residual<SmallM16N128K256Stage2Residual>(
          packed_input, input_scale, packed_weight, weight_scale,
          residual, output, logical_k, stream);
    } else if (variant == 4) {
      launch_scaled_residual<SmallM16N128K256Stage4Residual>(
          packed_input, input_scale, packed_weight, weight_scale,
          residual, output, logical_k, stream);
    } else {
      TORCH_CHECK(false, "unknown small-M residual W4A4 variant: ", variant);
    }
  } else {
    if (variant == 0) {
      launch_scaled_residual<LargeResidual>(
          packed_input, input_scale, packed_weight, weight_scale,
          residual, output, logical_k, stream);
    } else if (variant == 4) {
      launch_scaled_residual<LargeK128Residual>(
          packed_input, input_scale, packed_weight, weight_scale,
          residual, output, logical_k, stream);
    } else if (variant == 7) {
      launch_scaled_residual<LargeM64N128K128Residual>(
          packed_input, input_scale, packed_weight, weight_scale,
          residual, output, logical_k, stream);
    } else {
      TORCH_CHECK(false, "unknown large-M residual W4A4 variant: ", variant);
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void cutlass_w4a4_scaled_residual_out_cuda(
    torch::Tensor packed_input, torch::Tensor input_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor residual, torch::Tensor output, std::int64_t logical_k) {
  // Prefix O and Down both favor the exact M64N128K128 residual epilogue.
  const std::int64_t variant = packed_input.size(0) <= 16 ? 1 : 7;
  cutlass_w4a4_scaled_residual_variant_out_cuda(
      packed_input, input_scale, packed_weight, weight_scale,
      residual, output, logical_k, variant);
}

void cutlass_w4a4_scaled_gated_residual_variant_out_cuda(
    torch::Tensor packed_input, torch::Tensor input_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor gate, torch::Tensor residual,
    torch::Tensor output, std::int64_t logical_k, std::int64_t variant) {
  TORCH_CHECK(packed_input.is_cuda() && packed_weight.is_cuda() && input_scale.is_cuda() &&
                  weight_scale.is_cuda() && gate.is_cuda() && residual.is_cuda() && output.is_cuda(),
              "fused gated-residual tensors must be CUDA");
  TORCH_CHECK(packed_input.is_contiguous() && packed_weight.is_contiguous() && input_scale.is_contiguous() &&
                  weight_scale.is_contiguous() && gate.is_contiguous() && residual.is_contiguous() && output.is_contiguous(),
              "fused gated-residual tensors must be contiguous");
  TORCH_CHECK(packed_input.scalar_type() == torch::kUInt8 && packed_weight.scalar_type() == torch::kUInt8 &&
                  input_scale.scalar_type() == torch::kFloat32 && weight_scale.scalar_type() == torch::kFloat32,
              "invalid packed/scaling dtypes");
  TORCH_CHECK(gate.scalar_type() == torch::kBFloat16 && residual.scalar_type() == torch::kBFloat16 &&
                  output.scalar_type() == torch::kBFloat16,
              "gate, residual, and output must be BF16");
  TORCH_CHECK(packed_input.size(0) <= 64,
              "v1 gated residual is specialized for flow M<=64");
  TORCH_CHECK(logical_k > 0 && logical_k % 64 == 0 && packed_input.size(1) * 2 == logical_k &&
                  packed_weight.size(1) * 2 == logical_k,
              "invalid packed K");
  TORCH_CHECK(gate.dim() == 1 && gate.numel() == packed_weight.size(0),
              "gate must contain one value per output channel");
  TORCH_CHECK(residual.dim() == 2 && output.dim() == 2 && residual.sizes() == output.sizes() &&
                  output.size(0) == packed_input.size(0) && output.size(1) == packed_weight.size(0),
              "residual/output shape mismatch");
  TORCH_CHECK(packed_input.device() == packed_weight.device() && packed_input.device() == input_scale.device() &&
                  packed_input.device() == weight_scale.device() && packed_input.device() == gate.device() &&
                  packed_input.device() == residual.device() && packed_input.device() == output.device(),
              "all fused gated-residual tensors must share a CUDA device");
  c10::cuda::CUDAGuard guard(packed_input.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  if (variant == 0) {
    launch_scaled_gated_residual<SmallGatedResidual>(
        packed_input, input_scale, packed_weight, weight_scale,
        gate, residual, output, logical_k, stream);
  } else if (variant == 1) {
    launch_scaled_gated_residual<SmallM16N128K256GatedResidual>(
        packed_input, input_scale, packed_weight, weight_scale,
        gate, residual, output, logical_k, stream);
  } else if (variant == 2) {
    launch_scaled_gated_residual<SmallM16N256K256GatedResidual>(
        packed_input, input_scale, packed_weight, weight_scale,
        gate, residual, output, logical_k, stream);
  } else if (variant == 3) {
    launch_scaled_gated_residual<SmallM16N128K256Stage2GatedResidual>(
        packed_input, input_scale, packed_weight, weight_scale,
        gate, residual, output, logical_k, stream);
  } else if (variant == 4) {
    launch_scaled_gated_residual<SmallM16N128K256Stage4GatedResidual>(
        packed_input, input_scale, packed_weight, weight_scale,
        gate, residual, output, logical_k, stream);
  } else if (variant == 5) {
    launch_scaled_gated_residual<
        FlowM16N128K256WarpN64K128GatedResidual>(
        packed_input, input_scale, packed_weight, weight_scale,
        gate, residual, output, logical_k, stream);
  } else {
    TORCH_CHECK(false, "unknown small-M gated-residual W4A4 variant: ", variant);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void cutlass_w4a4_scaled_gated_residual_out_cuda(
    torch::Tensor packed_input, torch::Tensor input_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor gate, torch::Tensor residual,
    torch::Tensor output, std::int64_t logical_k) {
  cutlass_w4a4_scaled_gated_residual_variant_out_cuda(
      packed_input, input_scale, packed_weight, weight_scale,
      gate, residual, output, logical_k, 1);
}
