#include "cutlass/cutlass.h"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/default_gemm_universal_with_visitor.h"
#include "cutlass/gemm/kernel/gemm_universal_with_visitor.h"
#include "cutlass/gemm/threadblock/mma_multistage.h"
#include "cutlass/gemm/threadblock/mma_pipelined.h"
#include "cutlass/epilogue/threadblock/fusion/visitors.hpp"
#include "cutlass/layout/tensor_op_multiplicand_sm75.h"
#include "cutlass/transform/threadblock/predicated_tile_iterator.h"
#include "cutlass/transform/threadblock/regular_tile_iterator.h"

// Keep CUTLASS's legacy SM80 visitor templates ahead of PyTorch headers.
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <cstdint>

namespace {

using namespace cute;
using ElementA = std::int8_t;
using ElementB = cutlass::int4b_t;
using ElementOutput = cutlass::bfloat16_t;
using ElementAccumulator = std::int32_t;
using ElementCompute = float;
using InstructionShape = cutlass::gemm::GemmShape<16, 8, 32>;
constexpr int kPrefixRows = 544;

template <typename T>
struct Identity {
  CUTLASS_HOST_DEVICE T operator()(T const& value) const { return value; }
};

// Fixed M544 quant-on-load iterator. The logical A tensor is an exact BF16
// GateUp product, while the shared-memory operand consumed by IMMA is signed
// INT8. Per-token scales occupy a 544-float header immediately before the
// product pointer. This lets the ordinary two-stage CUTLASS mainloop retain
// its Tensor Core mapping without materializing a global INT8 activation.
template <typename OriginalIterator>
class PrefixProductQuantizingIterator {
 public:
  using Shape = typename OriginalIterator::Shape;
  using Element = std::int8_t;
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
  using BFloatIterator = cutlass::transform::threadblock::PredicatedTileIterator<
      Shape, cutlass::bfloat16_t, Layout, OriginalIterator::kAdvanceRank,
      ThreadMap, 8>;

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
  PrefixProductQuantizingIterator() = default;

  CUTLASS_HOST_DEVICE PrefixProductQuantizingIterator(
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
            kPrefixRows),
        row_base_(
            threadblock_offset.row() +
            ThreadMap::initial_offset(thread_id).strided()),
        rows_(extent.row()) {}

  CUTLASS_HOST_DEVICE PrefixProductQuantizingIterator(
      Params const& params, Pointer pointer, TensorCoord extent, int thread_id)
      : PrefixProductQuantizingIterator(
            params, pointer, extent, thread_id, cutlass::MatrixCoord(0, 0)) {}

  CUTLASS_HOST_DEVICE void add_pointer_offset(LongIndex offset) {
    iterator_.add_pointer_offset(offset);
  }

  CUTLASS_HOST_DEVICE PrefixProductQuantizingIterator& operator++() {
    ++iterator_;
    return *this;
  }

  CUTLASS_HOST_DEVICE PrefixProductQuantizingIterator operator++(int) {
    PrefixProductQuantizingIterator result(*this);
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
          -127, min(127, __float2int_rn(
              static_cast<float>(source[index]) / scale)));
      fragment[index] = static_cast<std::int8_t>(quantized);
    }
  }
};

// MmaPipelined predates CUTLASS's mixed-input warp operator and calls the
// warp MMA directly with the fragments loaded from shared memory.  Mixed
// S8xS4 first needs a register shuffle/upcast.  Keep CUTLASS's mainloop but
// adapt the warp operator so each call performs that mandatory transform.
template <typename WarpOperator>
class PipelinedMixedInputWarpAdapter {
 public:
  using Shape = typename WarpOperator::Shape;
  using ElementA = typename WarpOperator::ElementA;
  using LayoutA = typename WarpOperator::LayoutA;
  using ElementB = typename WarpOperator::ElementB;
  using LayoutB = typename WarpOperator::LayoutB;
  using ElementC = typename WarpOperator::ElementC;
  using LayoutC = typename WarpOperator::LayoutC;
  using Policy = typename WarpOperator::Policy;
  using ArchMmaOperator = typename WarpOperator::ArchMmaOperator;
  using MathOperator = typename WarpOperator::MathOperator;
  using ArchTag = typename WarpOperator::ArchTag;
  using OperatorClass = typename WarpOperator::OperatorClass;
  using InstructionShape = typename WarpOperator::InstructionShape;
  using IteratorA = typename WarpOperator::IteratorA;
  using IteratorB = typename WarpOperator::IteratorB;
  using FragmentA = typename WarpOperator::FragmentA;
  using FragmentB = typename WarpOperator::FragmentB;
  using FragmentC = typename WarpOperator::FragmentC;

  static cutlass::ComplexTransform const kTransformA =
      WarpOperator::kTransformA;
  static cutlass::ComplexTransform const kTransformB =
      WarpOperator::kTransformB;
  static int const kThreadCount = WarpOperator::kThreadCount;
  static int const kPartitionsK = WarpOperator::kPartitionsK;

 private:
  WarpOperator operator_;

 public:
  CUTLASS_DEVICE PipelinedMixedInputWarpAdapter() = default;

  CUTLASS_DEVICE void operator()(
      FragmentC& destination, FragmentA const& a, FragmentB const& b,
      FragmentC const& accumulator) const {
    typename WarpOperator::TransformedFragmentA transformed_a;
    typename WarpOperator::TransformedFragmentB transformed_b;
    operator_.transform(transformed_a, transformed_b, a, b);
    operator_(destination, transformed_a, transformed_b, accumulator);
  }
};

// CUTLASS's generic signed INT4 -> INT8 converter is exact, but separately
// materializes the sign mask and OR for every group of four nibbles.  Preserve
// its PRMT sign-replication path (which schedules better than an integer
// multiply on SM80), while folding `(sign & 0xf0) | value` into one LOP3.
// Two final PRMTs interleave even/odd values into the exact CUTLASS order.
// This path changes neither the shared-memory iterator nor IMMA accumulation.
CUTLASS_DEVICE
cutlass::Array<std::int8_t, 8> fast_signed_int4_to_int8(
    cutlass::Array<cutlass::int4b_t, 8> const& source) {
  const std::uint32_t packed =
      reinterpret_cast<std::uint32_t const&>(source);
  std::uint32_t output[2];
  asm volatile(
      "{\n"
      "  .reg .u32 even_hi, odd_hi, even_sign, odd_sign;\n"
      "  .reg .u32 even_value, odd_value, even_signed, odd_signed;\n"
      "  shl.b32 even_hi, %2, 4;\n"
      "  and.b32 even_hi, even_hi, 0xf0f0f0f0;\n"
      "  and.b32 odd_hi, %2, 0xf0f0f0f0;\n"
      "  prmt.b32 even_sign, even_hi, even_hi, 0xba98;\n"
      "  prmt.b32 odd_sign, odd_hi, odd_hi, 0xba98;\n"
      "  shr.u32 even_value, even_hi, 4;\n"
      "  shr.u32 odd_value, odd_hi, 4;\n"
      "  lop3.b32 even_signed, even_sign, 0xf0f0f0f0, "
      "even_value, 0xea;\n"
      "  lop3.b32 odd_signed, odd_sign, 0xf0f0f0f0, "
      "odd_value, 0xea;\n"
      "  prmt.b32 %0, even_signed, odd_signed, 0x5140;\n"
      "  prmt.b32 %1, even_signed, odd_signed, 0x7362;\n"
      "}\n"
      : "=r"(output[0]), "=r"(output[1])
      : "r"(packed));
  return reinterpret_cast<cutlass::Array<std::int8_t, 8> const&>(output);
}

template <int N>
CUTLASS_DEVICE
cutlass::Array<std::int8_t, N> fast_signed_int4_to_int8(
    cutlass::Array<cutlass::int4b_t, N> const& source) {
  static_assert(N % 8 == 0, "signed INT4 fragment must be divisible by eight");
  cutlass::Array<std::int8_t, N> result;
  auto const* source_vectors =
      reinterpret_cast<cutlass::Array<cutlass::int4b_t, 8> const*>(&source);
  auto* result_vectors =
      reinterpret_cast<cutlass::Array<std::int8_t, 8>*>(&result);
  CUTLASS_PRAGMA_UNROLL
  for (int index = 0; index < N / 8; ++index) {
    result_vectors[index] = fast_signed_int4_to_int8(source_vectors[index]);
  }
  return result;
}

// Drop-in warp operator for CUTLASS MmaMultistage.  Only operand B's numeric
// conversion is specialized; CUTLASS's audited fragment shuffler, A operand
// transform, serpentine MMA order and accumulator layout remain unchanged.
template <typename WarpOperator>
class FastSignedInt4ExpandWarpOperator {
 public:
  using Shape = typename WarpOperator::Shape;
  using ElementA = typename WarpOperator::ElementA;
  using LayoutA = typename WarpOperator::LayoutA;
  using ElementB = typename WarpOperator::ElementB;
  using LayoutB = typename WarpOperator::LayoutB;
  using ElementC = typename WarpOperator::ElementC;
  using LayoutC = typename WarpOperator::LayoutC;
  using Policy = typename WarpOperator::Policy;
  using ArchMmaOperator = typename WarpOperator::ArchMmaOperator;
  using ElementAMma = typename WarpOperator::ElementAMma;
  using ElementBMma = typename WarpOperator::ElementBMma;
  using MmaOperandA = typename WarpOperator::MmaOperandA;
  using MmaOperandB = typename WarpOperator::MmaOperandB;
  using MathOperator = typename WarpOperator::MathOperator;
  using ArchTag = typename WarpOperator::ArchTag;
  using OperatorClass = typename WarpOperator::OperatorClass;
  using InstructionShape = typename WarpOperator::InstructionShape;
  using IteratorA = typename WarpOperator::IteratorA;
  using IteratorB = typename WarpOperator::IteratorB;
  using FragmentA = typename WarpOperator::FragmentA;
  using FragmentB = typename WarpOperator::FragmentB;
  using TransformedFragmentA =
      typename WarpOperator::TransformedFragmentA;
  using TransformedFragmentB =
      typename WarpOperator::TransformedFragmentB;
  using FragmentC = typename WarpOperator::FragmentC;
  using MmaIterations = typename WarpOperator::MmaIterations;

  static cutlass::ComplexTransform const kTransformA =
      WarpOperator::kTransformA;
  static cutlass::ComplexTransform const kTransformB =
      WarpOperator::kTransformB;
  static int const kThreadCount = WarpOperator::kThreadCount;
  static int const kPartitionsK = WarpOperator::kPartitionsK;

 private:
  WarpOperator operator_;

 public:
  CUTLASS_DEVICE FastSignedInt4ExpandWarpOperator() = default;

  CUTLASS_DEVICE void transform(
      TransformedFragmentA& destination_a,
      TransformedFragmentB& destination_b,
      FragmentA const& source_a,
      FragmentB const& source_b) const {
    cutlass::gemm::warp::detail::FragmentShuffler<
        ElementBMma, ElementB, MmaIterations::kColumn,
        FragmentB::kElements, MmaOperandB::kElements,
        cutlass::gemm::Operand::kB>
        shuffler_b;
    const FragmentB shuffled_b = shuffler_b(source_b);
    destination_b = fast_signed_int4_to_int8(shuffled_b);

    // ElementA is already signed INT8 for W4A8, so CUTLASS's A shuffler and
    // converter are identity operations.  Keep the compile-time checks close
    // to the assignment so this diagnostic cannot silently generalize to a
    // different mixed-input pair.
    static_assert(
        cutlass::sizeof_bits<ElementA>::value ==
            cutlass::sizeof_bits<ElementAMma>::value,
        "fast W4A8 operator expects an already-native A operand");
    static_assert(
        FragmentA::kElements == TransformedFragmentA::kElements,
        "A fragment sizes must match");
    destination_a =
        reinterpret_cast<TransformedFragmentA const&>(source_a);
  }

  CUTLASS_DEVICE void operator()(
      FragmentC& destination, TransformedFragmentA const& a,
      TransformedFragmentB const& b,
      FragmentC const& accumulator) const {
    operator_(destination, a, b, accumulator);
  }
};

// SM80 has no mixed S8xS4 Tensor Core instruction.  The production path
// therefore expands every W4 fragment to S8 and executes two K32 S8xS8 MMAs.
// An exact signed byte q can instead be written as
//
//   q = low_u4(q) + 16 * high_s4(q).
//
// This operator consumes the unchanged S8 activation tile and unchanged W4
// shared-memory tile, packs the two activation nibble planes in registers,
// executes one U4xS4 plus one S4xS4 K64 MMA, and combines both results in
// INT32 before the ordinary scaled epilogue.  It retains two Tensor Core
// instructions per K64 while removing the W4->S8 expansion.
template <typename BaseWarpOperator>
class DualPlaneInt8Int4WarpOperator {
 public:
  using Shape = typename BaseWarpOperator::Shape;
  using ElementA = typename BaseWarpOperator::ElementA;
  using LayoutA = typename BaseWarpOperator::LayoutA;
  using ElementB = typename BaseWarpOperator::ElementB;
  using LayoutB = typename BaseWarpOperator::LayoutB;
  using ElementC = typename BaseWarpOperator::ElementC;
  using LayoutC = typename BaseWarpOperator::LayoutC;
  using MathOperator = cutlass::arch::OpMultiplyAddSaturate;
  using ArchTag = cutlass::arch::Sm80;
  using OperatorClass = cutlass::arch::OpClassTensorOp;
  using InstructionShape = cutlass::gemm::GemmShape<16, 8, 64>;
  using LowMma = cutlass::arch::Mma<
      InstructionShape, 32,
      cutlass::uint4b_t, cutlass::layout::RowMajor,
      cutlass::int4b_t, cutlass::layout::ColumnMajor,
      std::int32_t, cutlass::layout::RowMajor,
      cutlass::arch::OpMultiplyAddSaturate>;
  using HighMma = cutlass::arch::Mma<
      InstructionShape, 32,
      cutlass::int4b_t, cutlass::layout::RowMajor,
      cutlass::int4b_t, cutlass::layout::ColumnMajor,
      std::int32_t, cutlass::layout::RowMajor,
      cutlass::arch::OpMultiplyAddSaturate>;
  // CUTLASS's universal adapter and staged-accumulation trait inspect this
  // conventional alias.  Both component MMAs have the same shape and
  // accumulator contract, so the low-plane instruction is representative.
  using ArchMmaOperator = LowMma;
  using Policy = cutlass::gemm::warp::MmaTensorOpPolicy<
      LowMma, cutlass::MatrixShape<1, 1>>;

  static cutlass::ComplexTransform const kTransformA =
      cutlass::ComplexTransform::kNone;
  static cutlass::ComplexTransform const kTransformB =
      cutlass::ComplexTransform::kNone;
  static int const kThreadCount = 32;
  static int const kPartitionsK = BaseWarpOperator::kPartitionsK;

  using IteratorA =
      cutlass::gemm::warp::MmaTensorOpMultiplicandTileIterator<
          cutlass::MatrixShape<Shape::kM, Shape::kK>,
          cutlass::gemm::Operand::kA, ElementA, LayoutA,
          cutlass::MatrixShape<InstructionShape::kM, InstructionShape::kK>,
          Policy::OpDelta::kRow, kThreadCount, kPartitionsK>;
  using FragmentA = typename IteratorA::Fragment;
  using IteratorB =
      cutlass::gemm::warp::MmaTensorOpMultiplicandTileIterator<
          cutlass::MatrixShape<Shape::kK, Shape::kN>,
          cutlass::gemm::Operand::kB, ElementB, LayoutB,
          cutlass::MatrixShape<InstructionShape::kK, InstructionShape::kN>,
          Policy::OpDelta::kRow, kThreadCount, kPartitionsK>;
  using FragmentB = typename IteratorB::Fragment;
  using MmaOperandA = typename LowMma::FragmentA;
  using MmaOperandB = typename LowMma::FragmentB;

  struct TransformedFragmentA {
    cutlass::Array<cutlass::uint4b_t, FragmentA::kElements> low;
    cutlass::Array<cutlass::int4b_t, FragmentA::kElements> high;
  };
  using TransformedFragmentB = FragmentB;
  using IteratorC =
      cutlass::gemm::warp::MmaTensorOpAccumulatorTileIterator<
          cutlass::MatrixShape<Shape::kM, Shape::kN>, ElementC, LayoutC,
          InstructionShape, typename Policy::OpDelta>;
  using FragmentC = typename IteratorC::Fragment;
  using MmaIterations = cutlass::MatrixShape<
      (Shape::kM + InstructionShape::kM - 1) / InstructionShape::kM,
      (Shape::kN + InstructionShape::kN - 1) / InstructionShape::kN>;

  static_assert(
      cutlass::sizeof_bits<ElementA>::value == 8 &&
          cutlass::sizeof_bits<ElementB>::value == 4,
      "dual-plane operator requires S8 activations and W4 weights");

  CUTLASS_DEVICE DualPlaneInt8Int4WarpOperator() = default;

  CUTLASS_DEVICE void transform(
      TransformedFragmentA& destination_a,
      TransformedFragmentB& destination_b,
      FragmentA const& source_a,
      FragmentB const& source_b) const {
    cutlass::gemm::warp::detail::FragmentShuffler<
        cutlass::uint4b_t, ElementA, MmaIterations::kRow,
        FragmentA::kElements, MmaOperandA::kElements,
        cutlass::gemm::Operand::kA>
        shuffler_a;
    cutlass::gemm::warp::detail::FragmentShuffler<
        cutlass::int4b_t, ElementB, MmaIterations::kColumn,
        FragmentB::kElements, MmaOperandB::kElements,
        cutlass::gemm::Operand::kB>
        shuffler_b;
    const FragmentA shuffled_a = shuffler_a(source_a);
    destination_b = shuffler_b(source_b);
    CUTLASS_PRAGMA_UNROLL
    for (int index = 0; index < FragmentA::kElements; ++index) {
      const std::uint8_t bits =
          static_cast<std::uint8_t>(shuffled_a[index]);
      destination_a.low[index] =
          cutlass::uint4b_t(bits & 0xF);
      const int high_nibble =
          static_cast<int>(bits >> 4) -
          ((bits & 0x80) ? 16 : 0);
      destination_a.high[index] =
          cutlass::int4b_t(high_nibble);
    }
  }

  CUTLASS_DEVICE void operator()(
      FragmentC& destination, TransformedFragmentA const& a,
      TransformedFragmentB const& b,
      FragmentC const& accumulator) const {
    using LowOperandA = typename LowMma::FragmentA;
    using HighOperandA = typename HighMma::FragmentA;
    using OperandB = typename LowMma::FragmentB;
    using OperandC = typename LowMma::FragmentC;
    auto const* low_a =
        reinterpret_cast<LowOperandA const*>(&a.low);
    auto const* high_a =
        reinterpret_cast<HighOperandA const*>(&a.high);
    auto const* operand_b =
        reinterpret_cast<OperandB const*>(&b);
    auto* output =
        reinterpret_cast<OperandC*>(&destination);
    auto const* source =
        reinterpret_cast<OperandC const*>(&accumulator);
    LowMma low_mma;
    HighMma high_mma;
    OperandC zero;
    zero.clear();

    CUTLASS_PRAGMA_UNROLL
    for (int m = 0; m < MmaIterations::kRow; ++m) {
      CUTLASS_PRAGMA_UNROLL
      for (int n = 0; n < MmaIterations::kColumn; ++n) {
        const int serpentine_n =
            (m & 1) ? MmaIterations::kColumn - 1 - n : n;
        const int destination_index =
            m + serpentine_n * MmaIterations::kRow;
        OperandC low_accumulator;
        OperandC high_accumulator;
        low_mma(
            low_accumulator, low_a[m], operand_b[serpentine_n], zero);
        high_mma(
            high_accumulator, high_a[m], operand_b[serpentine_n], zero);
        CUTLASS_PRAGMA_UNROLL
        for (int element = 0; element < OperandC::kElements; ++element) {
          output[destination_index][element] =
              source[destination_index][element] +
              low_accumulator[element] +
              16 * high_accumulator[element];
        }
      }
    }
  }
};

// The first register-only dual-plane experiment changed the warp iterator to
// a K64 instruction while continuing to read the production S8 shared-memory
// layout.  Those two layouts are not lane-compatible.  Keep the audited K32
// S8/S4 iterators instead and pair two consecutive K32 fragments in registers
// before issuing the native K64 U4xS4 and S4xS4 instructions.  This preserves
// the exact production shared-memory mapping and consumes the same global A8
// bytes; only the warp-level arithmetic changes.
template <typename BaseWarpOperator>
class PairedDualPlaneInt8Int4WarpOperator {
 public:
  using Shape = typename BaseWarpOperator::Shape;
  using ElementA = typename BaseWarpOperator::ElementA;
  using LayoutA = typename BaseWarpOperator::LayoutA;
  using ElementB = typename BaseWarpOperator::ElementB;
  using LayoutB = typename BaseWarpOperator::LayoutB;
  using ElementC = typename BaseWarpOperator::ElementC;
  using LayoutC = typename BaseWarpOperator::LayoutC;
  using Policy = typename BaseWarpOperator::Policy;
  using ArchMmaOperator = typename BaseWarpOperator::ArchMmaOperator;
  using MathOperator = cutlass::arch::OpMultiplyAddSaturate;
  using ArchTag = cutlass::arch::Sm80;
  using OperatorClass = cutlass::arch::OpClassTensorOp;
  // MmaMultistage must retain the production K32 iterator cadence.  The
  // actual instructions issued on every second call are K64.
  using InstructionShape = typename BaseWarpOperator::InstructionShape;
  using IteratorA = typename BaseWarpOperator::IteratorA;
  using IteratorB = typename BaseWarpOperator::IteratorB;
  using FragmentA = typename BaseWarpOperator::FragmentA;
  using FragmentB = typename BaseWarpOperator::FragmentB;
  using TransformedFragmentA = FragmentA;
  using TransformedFragmentB = FragmentB;
  using FragmentC = typename BaseWarpOperator::FragmentC;
  using MmaIterations = typename BaseWarpOperator::MmaIterations;
  using BaseMmaOperandA = typename BaseWarpOperator::MmaOperandA;
  using BaseMmaOperandB = cutlass::Array<
      ElementB, FragmentB::kElements / MmaIterations::kColumn>;

  using NativeInstructionShape = cutlass::gemm::GemmShape<16, 8, 64>;
  using LowMma = cutlass::arch::Mma<
      NativeInstructionShape, 32,
      cutlass::uint4b_t, cutlass::layout::RowMajor,
      cutlass::int4b_t, cutlass::layout::ColumnMajor,
      std::int32_t, cutlass::layout::RowMajor,
      cutlass::arch::OpMultiplyAddSaturate>;
  using HighMma = cutlass::arch::Mma<
      NativeInstructionShape, 32,
      cutlass::int4b_t, cutlass::layout::RowMajor,
      cutlass::int4b_t, cutlass::layout::ColumnMajor,
      std::int32_t, cutlass::layout::RowMajor,
      cutlass::arch::OpMultiplyAddSaturate>;
  using LowOperandA = typename LowMma::FragmentA;
  using HighOperandA = typename HighMma::FragmentA;
  using NativeOperandB = typename LowMma::FragmentB;
  using OperandC = typename LowMma::FragmentC;

  static cutlass::ComplexTransform const kTransformA =
      BaseWarpOperator::kTransformA;
  static cutlass::ComplexTransform const kTransformB =
      BaseWarpOperator::kTransformB;
  static int const kThreadCount = BaseWarpOperator::kThreadCount;
  static int const kPartitionsK = BaseWarpOperator::kPartitionsK;

 private:
  FragmentA cached_a_;
  FragmentB cached_b_;
  bool have_first_;

  CUTLASS_DEVICE static std::uint32_t pack_byte_nibbles(
      std::uint32_t first, std::uint32_t second, int shift) {
    // Compact four byte-wise nibbles into one 16-bit word.  The previous
    // element loop expanded into a long shift/or dependency chain at every
    // MMA issue.  These two butterfly stages compile to a handful of LOP3/
    // shift instructions and preserve the same little-endian nibble order.
    auto compact = [](std::uint32_t value) {
      value &= 0x0F0F0F0Fu;
      value = (value | (value >> 4)) & 0x00FF00FFu;
      value = (value | (value >> 8)) & 0x0000FFFFu;
      return value;
    };
    return compact(first >> shift) | (compact(second >> shift) << 16);
  }

  CUTLASS_DEVICE static std::uint32_t pack_s8_word(
      BaseMmaOperandA const& source, int word) {
    std::uint32_t packed = 0;
    CUTLASS_PRAGMA_UNROLL
    for (int byte = 0; byte < 4; ++byte) {
      packed |= static_cast<std::uint32_t>(
                    static_cast<std::uint8_t>(source[4 * word + byte]))
                << (8 * byte);
    }
    return packed;
  }

  CUTLASS_DEVICE static std::uint32_t pack_s4_word(
      BaseMmaOperandB const& source) {
    static_assert(
        BaseMmaOperandB::kStorageElements == 1,
        "one production K32 B operand must occupy one packed word");
    return source.raw_data()[0];
  }

  CUTLASS_DEVICE static void store_u4_word(
      LowOperandA& destination, int word, std::uint32_t packed) {
    static_assert(
        LowOperandA::kElementsPerStoredItem == 8,
        "native U4 fragment word must contain eight nibbles");
    destination.raw_data()[word] = packed;
  }

  CUTLASS_DEVICE static void store_s4_word(
      HighOperandA& destination, int word, std::uint32_t packed) {
    static_assert(
        HighOperandA::kElementsPerStoredItem == 8,
        "native S4 fragment word must contain eight nibbles");
    destination.raw_data()[word] = packed;
  }

  CUTLASS_DEVICE static void store_s4_word(
      NativeOperandB& destination, int word, std::uint32_t packed) {
    static_assert(
        NativeOperandB::kElementsPerStoredItem == 8,
        "native S4 fragment word must contain eight nibbles");
    destination.raw_data()[word] = packed;
  }

  CUTLASS_DEVICE static void make_native_a_operand(
      LowOperandA& low, HighOperandA& high,
      BaseMmaOperandA const& first,
      BaseMmaOperandA const& second) {
    // PTX mma.m16n8k32.s8 gives each lane four consecutive columns, while
    // mma.m16n8k64.s4 needs eight.  Target lanes 0/2 gather source lanes 0/1
    // and target lanes 1/3 gather source lanes 2/3 inside the same quad.
    const int lane = cutlass::arch::LaneId();
    const int lane_in_group = lane & 3;
    const int source_lane = (lane & ~3) + 2 * (lane_in_group & 1);
    const int column_half = lane_in_group >> 1;
    CUTLASS_PRAGMA_UNROLL
    for (int k_half = 0; k_half < 2; ++k_half) {
      BaseMmaOperandA const& source = k_half ? second : first;
      CUTLASS_PRAGMA_UNROLL
      for (int row_half = 0; row_half < 2; ++row_half) {
        // Every lane prepares both fixed words before the shuffle.  Selecting
        // the word before __shfl would make the source lane use its own
        // lane_in_group and silently mix the two 16-column halves.
        const std::uint32_t own_first_columns =
            pack_s8_word(source, row_half);
        const std::uint32_t own_second_columns =
            pack_s8_word(source, 2 + row_half);
        const std::uint32_t left_first = __shfl_sync(
            0xFFFFFFFFu, own_first_columns, source_lane);
        const std::uint32_t right_first = __shfl_sync(
            0xFFFFFFFFu, own_first_columns, source_lane + 1);
        const std::uint32_t left_second = __shfl_sync(
            0xFFFFFFFFu, own_second_columns, source_lane);
        const std::uint32_t right_second = __shfl_sync(
            0xFFFFFFFFu, own_second_columns, source_lane + 1);
        const std::uint32_t left =
            column_half ? left_second : left_first;
        const std::uint32_t right =
            column_half ? right_second : right_first;
        const int destination_word = 2 * k_half + row_half;
        store_u4_word(
            low, destination_word, pack_byte_nibbles(left, right, 0));
        store_s4_word(
            high, destination_word, pack_byte_nibbles(left, right, 4));
      }
    }
  }

  CUTLASS_DEVICE static void make_native_b_operand(
      NativeOperandB& destination,
      BaseMmaOperandB const& first,
      BaseMmaOperandB const& second) {
    // The corresponding B mapping also combines two adjacent S8-K32 lanes.
    // Lanes 0/1 select the low four source nibbles; lanes 2/3 select the high
    // four.  Each K32 half becomes one native K64 B register.
    const int lane = cutlass::arch::LaneId();
    const int lane_in_group = lane & 3;
    const int source_lane = (lane & ~3) + 2 * (lane_in_group & 1);
    const int shift = (lane_in_group >> 1) * 16;
    const std::uint32_t first_word = pack_s4_word(first);
    const std::uint32_t second_word = pack_s4_word(second);
    const std::uint32_t first_left = __shfl_sync(
        0xFFFFFFFFu, first_word, source_lane);
    const std::uint32_t first_right = __shfl_sync(
        0xFFFFFFFFu, first_word, source_lane + 1);
    const std::uint32_t second_left = __shfl_sync(
        0xFFFFFFFFu, second_word, source_lane);
    const std::uint32_t second_right = __shfl_sync(
        0xFFFFFFFFu, second_word, source_lane + 1);
    const std::uint32_t packed_first =
        ((first_left >> shift) & 0xFFFFu) |
        (((first_right >> shift) & 0xFFFFu) << 16);
    const std::uint32_t packed_second =
        ((second_left >> shift) & 0xFFFFu) |
        (((second_right >> shift) & 0xFFFFu) << 16);
    store_s4_word(destination, 0, packed_first);
    store_s4_word(destination, 1, packed_second);
  }

 public:
  CUTLASS_DEVICE PairedDualPlaneInt8Int4WarpOperator()
      : have_first_(false) {}

  CUTLASS_DEVICE void transform(
      TransformedFragmentA& destination_a,
      TransformedFragmentB& destination_b,
      FragmentA const& source_a,
      FragmentB const& source_b) const {
    // A is already native S8.  B must retain CUTLASS's audited cross-lane
    // shuffle for the mixed S4->S8 K32 path before two logical K32 halves are
    // concatenated into one native K64 S4 fragment.
    destination_a = source_a;
    cutlass::gemm::warp::detail::FragmentShuffler<
        typename BaseWarpOperator::ElementBMma, ElementB,
        MmaIterations::kColumn, FragmentB::kElements,
        BaseWarpOperator::MmaOperandB::kElements,
        cutlass::gemm::Operand::kB>
        shuffler_b;
    destination_b = shuffler_b(source_b);
  }

  CUTLASS_DEVICE void operator()(
      FragmentC& destination, TransformedFragmentA const& a,
      TransformedFragmentB const& b,
      FragmentC const& accumulator) {
    if (!have_first_) {
      cached_a_ = a;
      cached_b_ = b;
      destination = accumulator;
      have_first_ = true;
      return;
    }

    auto const* first_a =
        reinterpret_cast<BaseMmaOperandA const*>(&cached_a_);
    auto const* second_a =
        reinterpret_cast<BaseMmaOperandA const*>(&a);
    auto const* first_b =
        reinterpret_cast<BaseMmaOperandB const*>(&cached_b_);
    auto const* second_b =
        reinterpret_cast<BaseMmaOperandB const*>(&b);
    auto* output = reinterpret_cast<OperandC*>(&destination);
    auto const* source = reinterpret_cast<OperandC const*>(&accumulator);

    static_assert(
        LowOperandA::kElements == 2 * BaseMmaOperandA::kElements,
        "K64 A operand must concatenate two K32 A fragments");
    static_assert(
        NativeOperandB::kElements == 2 * BaseMmaOperandB::kElements,
        "K64 B operand must concatenate two K32 B fragments");

    LowMma low_mma;
    HighMma high_mma;
    OperandC zero;
    zero.clear();
    CUTLASS_PRAGMA_UNROLL
    for (int m = 0; m < MmaIterations::kRow; ++m) {
      LowOperandA low_a;
      HighOperandA high_a;
      make_native_a_operand(low_a, high_a, first_a[m], second_a[m]);
      CUTLASS_PRAGMA_UNROLL
      for (int n = 0; n < MmaIterations::kColumn; ++n) {
        const int serpentine_n =
            (m & 1) ? MmaIterations::kColumn - 1 - n : n;
        NativeOperandB native_b;
        make_native_b_operand(
            native_b, first_b[serpentine_n], second_b[serpentine_n]);
        OperandC low_accumulator;
        OperandC high_accumulator;
        low_mma(low_accumulator, low_a, native_b, zero);
        high_mma(high_accumulator, high_a, native_b, zero);
        const int destination_index =
            m + serpentine_n * MmaIterations::kRow;
        CUTLASS_PRAGMA_UNROLL
        for (int element = 0; element < OperandC::kElements; ++element) {
          output[destination_index][element] =
              source[destination_index][element] +
              low_accumulator[element] + 16 * high_accumulator[element];
        }
      }
    }
    have_first_ = false;
  }
};

template <typename ThreadMap, bool TrackMax>
struct VisitorInterleavedGateUpStore {
  struct Arguments {
    ElementOutput* product = nullptr;
    float* row_max = nullptr;
    int tile_count = 1;
    int product_columns_per_tile = 1;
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

  CUTLASS_HOST_DEVICE VisitorInterleavedGateUpStore() = default;
  CUTLASS_HOST_DEVICE VisitorInterleavedGateUpStore(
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
      static_assert(FragmentSize % 2 == 0, "GateUp fragment must contain pairs");
      static_assert(FragmentSize == 8, "GateUp compact store expects BF16x8 access");
      current_iteration = iter_idx;
      auto coordinate = coordinates(column_idx, row_idx, iter_idx);
      const int row = cute::get<0>(coordinate);
      const int column = cute::get<1>(coordinate);
      cutlass::NumericArrayConverter<
          ElementOutput, ElementInput, FragmentSize,
          cutlass::FloatRoundStyle::round_to_nearest> converter;
      const auto projected = converter(input);
      cutlass::Array<ElementOutput, FragmentSize / 2> compact;
      CUTLASS_PRAGMA_UNROLL
      for (int pair = 0; pair < FragmentSize / 2; pair++) {
        const float gate = static_cast<float>(projected[2 * pair]);
        const float up = static_cast<float>(projected[2 * pair + 1]);
        const float inner =
            0.7978845608028654f *
            (gate + 0.044715f * gate * gate * gate);
        const ElementOutput activated(
            0.5f * gate * (1.0f + tanhf(inner)));
        compact[pair] = ElementOutput(static_cast<float>(activated) * up);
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
        const int column = cute::get<1>(coordinate);
        if (row < cute::get<0>(problem_shape) && writing_thread) {
          const int product_column = column / 2;
          const int tile = min(
              params->tile_count - 1,
              product_column / params->product_columns_per_tile);
          atomicMax(reinterpret_cast<int*>(
                        params->row_max + row * params->tile_count + tile),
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

template <typename ThreadblockShape, typename WarpShape, int Stages,
          typename WeightLayout = cutlass::layout::ColumnMajor>
struct SignedScaledKernel {
  static constexpr int kAlignmentA = 16;
  static constexpr int kAlignmentB = 32;
  static constexpr int kAlignmentOutput = 8;
  static constexpr int kEpilogueStages = 1;

  using OutputTileThreadMap = cutlass::epilogue::threadblock::OutputTileThreadLayout<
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
  using Store = cutlass::epilogue::threadblock::VisitorAuxStore<
      OutputTileThreadMap, ElementOutput,
      cutlass::FloatRoundStyle::round_to_nearest,
      cute::Stride<std::int64_t, _1, std::int64_t>>;
  using EVT = cutlass::epilogue::threadblock::Sm80EVT<Store, MultiplyInput>;

  using GemmKernel = typename cutlass::gemm::kernel::DefaultGemmWithVisitor<
      ElementA, cutlass::layout::RowMajor, cutlass::ComplexTransform::kNone,
      kAlignmentA,
      ElementB, WeightLayout, cutlass::ComplexTransform::kNone,
      kAlignmentB,
      ElementOutput, cutlass::layout::RowMajor, kAlignmentOutput,
      ElementAccumulator, ElementCompute,
      cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
      ThreadblockShape, WarpShape, InstructionShape,
      EVT, cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
      Stages, cutlass::arch::OpMultiplyAddMixedInputUpcast,
      kEpilogueStages>::GemmKernel;
  using Device = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
};

// Diagnostic W8A8 oracle for isolating the cost of the mixed W4->S8
// transform.  It deliberately keeps the same integer accumulation, FP32
// per-row/per-channel scaling and BF16 store as the production W4A8 path.
// The expanded W8 tensor is benchmark-only and is never accepted by the
// production archive or dispatcher.
template <typename ThreadblockShape, typename WarpShape, int Stages>
struct W8SignedScaledKernel {
  static constexpr bool kTrackMax = false;
  static constexpr int kAlignmentA = 16;
  static constexpr int kAlignmentB = 16;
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
  using Store = cutlass::epilogue::threadblock::VisitorAuxStore<
      OutputTileThreadMap, ElementOutput,
      cutlass::FloatRoundStyle::round_to_nearest,
      cute::Stride<std::int64_t, cute::_1, std::int64_t>>;
  using EVT =
      cutlass::epilogue::threadblock::Sm80EVT<Store, MultiplyInput>;

  using GemmKernel = typename cutlass::gemm::kernel::DefaultGemmWithVisitor<
      ElementA, cutlass::layout::RowMajor,
      cutlass::ComplexTransform::kNone, kAlignmentA,
      std::int8_t, cutlass::layout::ColumnMajor,
      cutlass::ComplexTransform::kNone, kAlignmentB,
      ElementOutput, cutlass::layout::RowMajor, kAlignmentOutput,
      ElementAccumulator, ElementCompute,
      cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
      ThreadblockShape, WarpShape, InstructionShape, EVT,
      cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
      Stages, cutlass::arch::OpMultiplyAddSaturate,
      kEpilogueStages>::GemmKernel;
  using Device =
      cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
};

// Native S8xS8 counterpart of the compact GateUp epilogue.  This is paired
// with AsyncSharedExpandSignedScaledKernel below: the resident/global tensor
// remains canonical W4, each CTA expands one B stage in shared memory, and
// the epilogue stores the model-visible BF16 GELU(gate)*up product directly.
// Keeping this as a W8 configuration lets the accepted async shared-expansion
// mainloop be reused without introducing an expanded global weight copy.
template <typename ThreadblockShape, typename WarpShape, int Stages,
          bool TrackMax>
struct W8SignedScaledGateUpKernel {
  static constexpr bool kTrackMax = TrackMax;
  static constexpr int kAlignmentA = 16;
  static constexpr int kAlignmentB = 16;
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
  using Store = VisitorInterleavedGateUpStore<OutputTileThreadMap, TrackMax>;
  using EVT = cutlass::epilogue::threadblock::Sm80EVT<Store, MultiplyInput>;

  using GemmKernel = typename cutlass::gemm::kernel::DefaultGemmWithVisitor<
      ElementA, cutlass::layout::RowMajor,
      cutlass::ComplexTransform::kNone, kAlignmentA,
      std::int8_t, cutlass::layout::ColumnMajor,
      cutlass::ComplexTransform::kNone, kAlignmentB,
      ElementOutput, cutlass::layout::RowMajor, kAlignmentOutput,
      ElementAccumulator, ElementCompute,
      cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
      ThreadblockShape, WarpShape, InstructionShape, EVT,
      cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
      Stages, cutlass::arch::OpMultiplyAddSaturate,
      kEpilogueStages>::GemmKernel;
  using Device =
      cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
};

// Reuse the complete production CUTLASS threadblock schedule and epilogue,
// replacing only the warp-level signed INT4 expansion above.  This makes the
// benchmark an attribution experiment rather than another independent GEMM
// implementation.
template <typename BaseConfiguration>
struct FastExpandSignedScaledKernel {
  using EVT = typename BaseConfiguration::EVT;
  using BaseKernel = typename BaseConfiguration::GemmKernel;
  using BaseUniversal = typename BaseKernel::Base;
  using BaseMma = typename BaseUniversal::Mma;
  using BasePolicy = typename BaseMma::Policy;
  using WarpOperator =
      FastSignedInt4ExpandWarpOperator<typename BasePolicy::Operator>;
  using Policy = cutlass::gemm::threadblock::MmaPolicy<
      WarpOperator, typename BasePolicy::SmemPaddingA,
      typename BasePolicy::SmemPaddingB, BasePolicy::kPartitionsK>;
  using Mma = cutlass::gemm::threadblock::MmaMultistage<
      typename BaseMma::Shape,
      typename BaseMma::IteratorA,
      typename BaseMma::SmemIteratorA,
      BaseMma::kCacheOpA,
      typename BaseMma::IteratorB,
      typename BaseMma::SmemIteratorB,
      BaseMma::kCacheOpB,
      typename BaseMma::ElementC,
      typename BaseMma::LayoutC,
      Policy,
      BaseMma::Detail::kStages>;
  using GemmKernel = cutlass::gemm::kernel::GemmWithEpilogueVisitor<
      Mma, typename BaseUniversal::Epilogue,
      typename BaseKernel::ThreadblockSwizzle>;
  using Device =
      cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
};

// CTA-shared W4 -> S8 expansion experiment for the dominant Prefix GateUp.
// The production mixed-input operator expands the same N-tile once per
// M-warp.  Here the canonical W4 global iterator loads one compact tile,
// NumericArrayConverter sign-extends it while writing the ordinary S8 shared
// tile, and all M-warps consume that shared S8 tile with native S8xS8 MMA.
// MmaPipelined is used deliberately: unlike MmaMultistage it exposes a
// global-fragment -> shared-fragment transform hook.  No expanded weight is
// ever written to global memory and the resident W4 bitstream is unchanged.
template <typename W4Configuration, typename W8Configuration>
struct SharedExpandSignedScaledKernel {
  using EVT = typename W8Configuration::EVT;
  using W4Kernel = typename W4Configuration::GemmKernel;
  using W8Kernel = typename W8Configuration::GemmKernel;
  using W4Universal = typename W4Kernel::Base;
  using W8Universal = typename W8Kernel::Base;
  using W4Mma = typename W4Universal::Mma;
  using W8Mma = typename W8Universal::Mma;
  using W8Policy = typename W8Mma::Policy;
  using W8IteratorA = typename W8Mma::IteratorA;
  using W8SmemIteratorA = typename W8Mma::SmemIteratorA;
  using W4IteratorB = typename W4Mma::IteratorB;
  using W8SmemIteratorB = typename W8Mma::SmemIteratorB;
  // A W4 DefaultMmaCore assigns a different set of logical B elements to
  // each thread than the native W8 shared-memory iterator.  Converting the
  // ordinary W4 fragment element-by-element therefore puts valid values in
  // the wrong shared-memory addresses.  Read compact W4 with the *W8* B
  // thread map instead.  Each access is 16 int4 values (64 bits), and the
  // transformed fragment then has exactly the ownership/order expected by
  // W8SmemIteratorB.  This preserves the canonical packed global bitstream;
  // it only changes which CTA thread performs each load.
  using SharedExpandThreadMapB = typename W8SmemIteratorB::ThreadMap;
  // CUTLASS may select PredicatedTileAccessIterator (the address-only helper)
  // rather than PredicatedTileIterator for operand A when the CTA has four
  // M128xN64 warps.  MmaPipelined needs a real fragment-owning iterator, so
  // materialize it explicitly from the shared-memory iterator's identical
  // thread map.  This is the same global A layout and access width as the W8
  // kernel; only the wrapper supplying load()/Fragment is made explicit.
  using SharedExpandThreadMapA = typename W8SmemIteratorA::ThreadMap;
  using SharedExpandSmemIteratorA =
      cutlass::transform::threadblock::RegularTileIterator<
          typename W8SmemIteratorA::Shape,
          typename W8SmemIteratorA::Element,
          typename W8SmemIteratorA::Layout,
          W8SmemIteratorA::kAdvanceRank,
          SharedExpandThreadMapA,
          W8SmemIteratorA::kAlignment>;
  using SharedExpandSmemIteratorB =
      cutlass::transform::threadblock::RegularTileIterator<
          typename W8SmemIteratorB::Shape,
          typename W8SmemIteratorB::Element,
          typename W8SmemIteratorB::Layout,
          W8SmemIteratorB::kAdvanceRank,
          SharedExpandThreadMapB,
          W8SmemIteratorB::kAlignment>;
  using SharedExpandIteratorA =
      cutlass::transform::threadblock::PredicatedTileIterator<
          cutlass::MatrixShape<W8Mma::Shape::kM, W8Mma::Shape::kK>,
          typename W8IteratorA::Element,
          cutlass::layout::RowMajor, 1,
          SharedExpandThreadMapA,
          SharedExpandThreadMapA::kElementsPerAccess>;
  using SharedExpandIteratorB =
      cutlass::transform::threadblock::PredicatedTileIterator<
          cutlass::MatrixShape<W8Mma::Shape::kK, W8Mma::Shape::kN>,
          typename W4IteratorB::Element,
          cutlass::layout::ColumnMajor, 0,
          SharedExpandThreadMapB,
          SharedExpandThreadMapB::kElementsPerAccess>;
  using TransformA = cutlass::NumericArrayConverter<
      typename SharedExpandSmemIteratorA::Element,
      typename SharedExpandIteratorA::Element,
      SharedExpandIteratorA::Fragment::kElements>;
  using TransformB = cutlass::NumericArrayConverter<
      typename SharedExpandSmemIteratorB::Element,
      typename SharedExpandIteratorB::Element,
      SharedExpandIteratorB::Fragment::kElements>;
  static_assert(
      SharedExpandIteratorB::Fragment::kElements ==
          SharedExpandSmemIteratorB::Fragment::kElements,
      "shared W4 expansion must preserve the logical B tile size");
  using Mma = cutlass::gemm::threadblock::MmaPipelined<
      typename W8Mma::Shape,
      SharedExpandIteratorA,
      SharedExpandSmemIteratorA,
      SharedExpandIteratorB,
      SharedExpandSmemIteratorB,
      typename W8Mma::ElementC,
      typename W8Mma::LayoutC,
      W8Policy, TransformA, TransformB>;
  using GemmKernel = cutlass::gemm::kernel::GemmWithEpilogueVisitor<
      Mma, typename W8Universal::Epilogue,
      typename W8Kernel::ThreadblockSwizzle>;
  using Device =
      cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
};

// Store each compact 8-byte W4 access at the address of its corresponding
// 16-byte W8 TensorOp access. The unused upper eight bytes are deliberate:
// after cp.async completes, the stage hook loads the packed lower half and
// overwrites the same 16-byte slot with sign-extended S8. This preserves the
// native CUTLASS crosswise stage layout, avoids a second shared buffer, and
// keeps future circular-buffer stages disjoint.
template <typename FullSmemIteratorB, typename CompactElement>
class DoubleStageCompactSmemIteratorB {
 public:
  using Shape = typename FullSmemIteratorB::Shape;
  using Element = CompactElement;
  using Layout = typename FullSmemIteratorB::Layout;
  static int const kAdvanceRank = FullSmemIteratorB::kAdvanceRank;
  using ThreadMap = typename FullSmemIteratorB::ThreadMap;
  static_assert(ThreadMap::kElementsPerAccess % 2 == 0,
                "packed W4 access must contain whole bytes");
  static int const kAlignment =
      cutlass::sizeof_bits<Element>::value *
      ThreadMap::kElementsPerAccess / 8;
  using TensorCoord = cutlass::MatrixCoord;
  using FullTensorRef = cutlass::TensorRef<
      typename FullSmemIteratorB::Element,
      typename FullSmemIteratorB::Layout>;
  using AccessType = cutlass::Array<Element, ThreadMap::kElementsPerAccess>;
  using Fragment = cutlass::Array<
      Element,
      ThreadMap::Iterations::kCount * ThreadMap::kElementsPerAccess>;

 private:
  FullSmemIteratorB iterator_;

 public:
  CUTLASS_DEVICE DoubleStageCompactSmemIteratorB(
      FullTensorRef ref, int thread_idx)
      : iterator_(ref, thread_idx) {}

  CUTLASS_DEVICE void set_iteration_index(int index) {
    iterator_.set_iteration_index(index);
  }

  CUTLASS_DEVICE AccessType* get() const {
    return reinterpret_cast<AccessType*>(iterator_.get());
  }

  CUTLASS_DEVICE void add_tile_offset(TensorCoord const& offset) {
    iterator_.add_tile_offset(offset);
  }

  CUTLASS_DEVICE DoubleStageCompactSmemIteratorB& operator++() {
    ++iterator_;
    return *this;
  }

  CUTLASS_DEVICE void load(Fragment& fragment) {
    AccessType* fragment_access = reinterpret_cast<AccessType*>(&fragment);
    CUTLASS_PRAGMA_UNROLL
    for (int index = 0; index < ThreadMap::Iterations::kCount; ++index) {
      set_iteration_index(index);
      fragment_access[index] = *get();
    }
  }
};

// Once a compact W4 stage is resident, every CTA thread loads its disjoint
// logical fragment before any thread writes.  After the barrier the fragments
// are sign-extended and stored with the native W8 shared-memory iterator.  A
// second barrier makes the expanded stage visible to all M-warps.  The total
// activation/weight representation in global memory remains the single
// canonical W4 bitstream.
template <typename FullSmemIteratorB, typename CompactElement>
class CooperativeW4ToS8StageTransform {
 public:
  static bool const kEnabled = true;
  using Shape = typename FullSmemIteratorB::Shape;
  using FullLayout = typename FullSmemIteratorB::Layout;
  using ThreadMap = typename FullSmemIteratorB::ThreadMap;
  using FullElement = typename FullSmemIteratorB::Element;
  using FullTensorRef = cutlass::TensorRef<FullElement, FullLayout>;
  using CompactIterator =
      DoubleStageCompactSmemIteratorB<FullSmemIteratorB, CompactElement>;
  using ExpandedIterator = cutlass::transform::threadblock::RegularTileIterator<
      Shape, FullElement, FullLayout, FullSmemIteratorB::kAdvanceRank,
      ThreadMap, FullSmemIteratorB::kAlignment>;
  using CompactFragment = typename CompactIterator::Fragment;
  using ExpandedFragment = typename ExpandedIterator::Fragment;

 private:
  FullElement* base_;
  FullLayout full_layout_;
  int thread_idx_;

 public:
  template <typename SharedStorage>
  CUTLASS_DEVICE CooperativeW4ToS8StageTransform(
      SharedStorage& storage, int thread_idx)
      : base_(storage.operand_B_ref().data()),
        full_layout_(storage.operand_B_ref().layout()),
        thread_idx_(thread_idx) {
    static_assert(
        CompactFragment::kElements == ExpandedFragment::kElements,
        "cooperative expansion must preserve the logical B tile");
  }

  CUTLASS_DEVICE void operator()(int stage) {
    CompactIterator compact(FullTensorRef(base_, full_layout_), thread_idx_);
    ExpandedIterator expanded(
        FullTensorRef(base_, full_layout_), thread_idx_);
    compact.add_tile_offset({stage, 0});
    expanded.add_tile_offset({stage, 0});

    CompactFragment packed;
    compact.load(packed);
    // Each compact W4 access occupies the lower half of its own 16-byte W8
    // slot (DoubleStageCompactSmemIteratorB deliberately keeps the full-W8
    // physical stride).  A thread therefore reads exactly the slot it later
    // overwrites; no other thread's compact fragment aliases those upper
    // bytes.  MmaMultistage has already completed the cp.async stage before
    // invoking this transform, so the pre-conversion CTA barrier carried no
    // dependency.  Retain the post-store barrier because all M warps consume
    // the shared expanded B tile.
    cutlass::NumericArrayConverter<
        FullElement, CompactElement, CompactFragment::kElements> convert;
    ExpandedFragment unpacked = convert(packed);
    expanded.store(unpacked);
    __syncthreads();
  }
};

// SM80-specific vector unpack for the same compact shared-memory stage.
// One 32-bit packed word contains eight signed nibbles. Two byte-permute
// instructions interleave the independently sign-extended low/high nibble
// lanes into the exact 8-byte S8 fragment expected by CUTLASS. This replaces
// the generic element converter without changing either global W4 layout or
// any integer value observed by IMMA.
template <typename FullSmemIteratorB, typename CompactElement>
class VectorizedW4ToS8StageTransform {
 public:
  static bool const kEnabled = true;
  using Shape = typename FullSmemIteratorB::Shape;
  using FullLayout = typename FullSmemIteratorB::Layout;
  using ThreadMap = typename FullSmemIteratorB::ThreadMap;
  using FullElement = typename FullSmemIteratorB::Element;
  using FullTensorRef = cutlass::TensorRef<FullElement, FullLayout>;
  using CompactIterator =
      DoubleStageCompactSmemIteratorB<FullSmemIteratorB, CompactElement>;
  using ExpandedIterator = cutlass::transform::threadblock::RegularTileIterator<
      Shape, FullElement, FullLayout, FullSmemIteratorB::kAdvanceRank,
      ThreadMap, FullSmemIteratorB::kAlignment>;
  using CompactFragment = typename CompactIterator::Fragment;
  using ExpandedFragment = typename ExpandedIterator::Fragment;

 private:
  FullElement* base_;
  FullLayout full_layout_;
  int thread_idx_;

 public:
  template <typename SharedStorage>
  CUTLASS_DEVICE VectorizedW4ToS8StageTransform(
      SharedStorage& storage, int thread_idx)
      : base_(storage.operand_B_ref().data()),
        full_layout_(storage.operand_B_ref().layout()),
        thread_idx_(thread_idx) {
    static_assert(
        CompactFragment::kElements == ExpandedFragment::kElements,
        "vector W4 expansion must preserve the logical B tile");
    static_assert(
        sizeof(ExpandedFragment) == 2 * sizeof(CompactFragment),
        "signed nibble expansion must exactly double storage");
    static_assert(
        sizeof(CompactFragment) % sizeof(std::uint32_t) == 0,
        "vector W4 expansion requires complete 32-bit packed words");
  }

  CUTLASS_DEVICE void operator()(int stage) {
    CompactIterator compact(FullTensorRef(base_, full_layout_), thread_idx_);
    ExpandedIterator expanded(FullTensorRef(base_, full_layout_), thread_idx_);
    compact.add_tile_offset({stage, 0});
    expanded.add_tile_offset({stage, 0});
    CompactFragment packed;
    compact.load(packed);
    ExpandedFragment unpacked;
    auto const* source = reinterpret_cast<std::uint32_t const*>(&packed);
    auto* destination = reinterpret_cast<std::uint32_t*>(&unpacked);
    constexpr int kPackedWords = sizeof(CompactFragment) / sizeof(std::uint32_t);
#pragma unroll
    for (int word = 0; word < kPackedWords; ++word) {
      const std::uint32_t bits = source[word];
      std::uint32_t low = bits & 0x0f0f0f0fU;
      std::uint32_t high = (bits >> 4) & 0x0f0f0f0fU;
      // Sign-extend each nibble independently.  For sign bit 0x08,
      // 0x08*31 == 0xf8 and the products from distinct byte lanes never
      // overlap.  This is both lane-safe (unlike a packed subtract, whose
      // borrow crosses bytes) and materially shorter than four shifts/ORs.
      low |= (low & 0x08080808U) * 31U;
      high |= (high & 0x08080808U) * 31U;
      destination[2 * word] = __byte_perm(low, high, 0x5140);
      destination[2 * word + 1] = __byte_perm(low, high, 0x7362);
    }
    expanded.store(unpacked);
    __syncthreads();
  }
};

// Byte-SIMD successor to VectorizedW4ToS8StageTransform.  __vsub4 performs
// four independent modulo-256 byte subtractions, so (nibble ^ 8) - 8 is an
// exact signed four-bit extension without cross-byte borrow.  This removes
// the two byte-wise multiply/OR sign-extension chains while preserving every
// S8 value consumed by IMMA.  Keep it as a separate transform so the full
// model tournament can reject it independently on architectures where the
// compiler lowers the video instruction poorly.
template <typename FullSmemIteratorB, typename CompactElement>
class ByteSimdW4ToS8StageTransform {
 public:
  static bool const kEnabled = true;
  using Shape = typename FullSmemIteratorB::Shape;
  using FullLayout = typename FullSmemIteratorB::Layout;
  using ThreadMap = typename FullSmemIteratorB::ThreadMap;
  using FullElement = typename FullSmemIteratorB::Element;
  using FullTensorRef = cutlass::TensorRef<FullElement, FullLayout>;
  using CompactIterator =
      DoubleStageCompactSmemIteratorB<FullSmemIteratorB, CompactElement>;
  using ExpandedIterator = cutlass::transform::threadblock::RegularTileIterator<
      Shape, FullElement, FullLayout, FullSmemIteratorB::kAdvanceRank,
      ThreadMap, FullSmemIteratorB::kAlignment>;
  using CompactFragment = typename CompactIterator::Fragment;
  using ExpandedFragment = typename ExpandedIterator::Fragment;

 private:
  FullElement* base_;
  FullLayout full_layout_;
  int thread_idx_;

 public:
  template <typename SharedStorage>
  CUTLASS_DEVICE ByteSimdW4ToS8StageTransform(
      SharedStorage& storage, int thread_idx)
      : base_(storage.operand_B_ref().data()),
        full_layout_(storage.operand_B_ref().layout()),
        thread_idx_(thread_idx) {
    static_assert(
        CompactFragment::kElements == ExpandedFragment::kElements,
        "byte-SIMD W4 expansion must preserve the logical B tile");
    static_assert(
        sizeof(ExpandedFragment) == 2 * sizeof(CompactFragment),
        "signed nibble expansion must exactly double storage");
    static_assert(
        sizeof(CompactFragment) % sizeof(std::uint32_t) == 0,
        "byte-SIMD W4 expansion requires complete 32-bit packed words");
  }

  CUTLASS_DEVICE void operator()(int stage) {
    CompactIterator compact(FullTensorRef(base_, full_layout_), thread_idx_);
    ExpandedIterator expanded(FullTensorRef(base_, full_layout_), thread_idx_);
    compact.add_tile_offset({stage, 0});
    expanded.add_tile_offset({stage, 0});
    CompactFragment packed;
    compact.load(packed);
    ExpandedFragment unpacked;
    auto const* source = reinterpret_cast<std::uint32_t const*>(&packed);
    auto* destination = reinterpret_cast<std::uint32_t*>(&unpacked);
    constexpr int kPackedWords = sizeof(CompactFragment) / sizeof(std::uint32_t);
#pragma unroll
    for (int word = 0; word < kPackedWords; ++word) {
      const std::uint32_t bits = source[word];
      std::uint32_t low = bits & 0x0f0f0f0fU;
      std::uint32_t high = (bits >> 4) & 0x0f0f0f0fU;
      low = __vsub4(low ^ 0x08080808U, 0x08080808U);
      high = __vsub4(high ^ 0x08080808U, 0x08080808U);
      destination[2 * word] = __byte_perm(low, high, 0x5140);
      destination[2 * word + 1] = __byte_perm(low, high, 0x7362);
    }
    expanded.store(unpacked);
    __syncthreads();
  }
};

// Multistage successor to SharedExpandSignedScaledKernel.  Global W4 loads
// retain the production cp.async pipeline; only one cooperative expansion is
// performed per CTA stage, and native S8xS8 warp MMA consumes the result.
template <
    typename W4Configuration, typename W8Configuration,
    cutlass::gemm::SharedMemoryClearOption SharedClear =
        cutlass::gemm::SharedMemoryClearOption::kZfill,
    template <typename, typename> class StageTransformTemplate =
        CooperativeW4ToS8StageTransform>
struct AsyncSharedExpandSignedScaledKernel {
  static constexpr bool kTrackMax = W8Configuration::kTrackMax;
  using EVT = typename W8Configuration::EVT;
  using W4Kernel = typename W4Configuration::GemmKernel;
  using W8Kernel = typename W8Configuration::GemmKernel;
  using W4Universal = typename W4Kernel::Base;
  using W8Universal = typename W8Kernel::Base;
  using W4Mma = typename W4Universal::Mma;
  using W8Mma = typename W8Universal::Mma;
  using W4IteratorB = typename W4Mma::IteratorB;
  using W8SmemIteratorB = typename W8Mma::SmemIteratorB;
  using ThreadMapB = typename W8SmemIteratorB::ThreadMap;
  using GlobalAccessB = cutlass::Array<
      typename W4IteratorB::Element, ThreadMapB::kElementsPerAccess>;
  using GlobalIteratorB =
      cutlass::transform::threadblock::PredicatedTileAccessIterator<
          cutlass::MatrixShape<W8Mma::Shape::kK, W8Mma::Shape::kN>,
          typename W4IteratorB::Element,
          cutlass::layout::ColumnMajor, 0,
          ThreadMapB, GlobalAccessB>;
  using CompactSmemIteratorB = DoubleStageCompactSmemIteratorB<
      W8SmemIteratorB, typename W4IteratorB::Element>;
  using StageTransform = StageTransformTemplate<
      W8SmemIteratorB, typename W4IteratorB::Element>;
  using Mma = cutlass::gemm::threadblock::MmaMultistage<
      typename W8Mma::Shape,
      typename W8Mma::IteratorA,
      typename W8Mma::SmemIteratorA,
      W8Mma::kCacheOpA,
      GlobalIteratorB,
      CompactSmemIteratorB,
      // Compact W4 accesses are 8 B. SM80 cp.async.cg only accepts 16 B,
      // while cp.async.ca natively accepts 4/8/16 B. The production weight
      // stream is read-only and reused, so cache-all is also the appropriate
      // policy for this diagnostic pipeline.
      cutlass::arch::CacheOperation::Always,
      typename W8Mma::ElementC,
      typename W8Mma::LayoutC,
      typename W8Mma::Policy,
      W8Mma::Detail::kStages,
      SharedClear,
      bool,
      StageTransform>;
  using GemmKernel = cutlass::gemm::kernel::GemmWithEpilogueVisitor<
      Mma, typename W8Universal::Epilogue,
      typename W8Kernel::ThreadblockSwizzle>;
  using Device = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
};

template <typename BaseConfiguration>
struct DualPlaneSignedScaledKernel {
  using EVT = typename BaseConfiguration::EVT;
  using BaseKernel = typename BaseConfiguration::GemmKernel;
  using BaseUniversal = typename BaseKernel::Base;
  using BaseMma = typename BaseUniversal::Mma;
  using BasePolicy = typename BaseMma::Policy;
  using WarpOperator =
      DualPlaneInt8Int4WarpOperator<typename BasePolicy::Operator>;
  using Policy = cutlass::gemm::threadblock::MmaPolicy<
      WarpOperator, typename BasePolicy::SmemPaddingA,
      typename BasePolicy::SmemPaddingB, BasePolicy::kPartitionsK>;
  using Mma = cutlass::gemm::threadblock::MmaMultistage<
      typename BaseMma::Shape,
      typename BaseMma::IteratorA,
      typename BaseMma::SmemIteratorA,
      BaseMma::kCacheOpA,
      typename BaseMma::IteratorB,
      typename BaseMma::SmemIteratorB,
      BaseMma::kCacheOpB,
      typename BaseMma::ElementC,
      typename BaseMma::LayoutC,
      Policy,
      BaseMma::Detail::kStages>;
  using GemmKernel = cutlass::gemm::kernel::GemmWithEpilogueVisitor<
      Mma, typename BaseUniversal::Epilogue,
      typename BaseKernel::ThreadblockSwizzle>;
  using Device =
      cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
};

template <typename BaseConfiguration>
struct PairedDualPlaneSignedScaledKernel {
  using EVT = typename BaseConfiguration::EVT;
  using BaseKernel = typename BaseConfiguration::GemmKernel;
  using BaseUniversal = typename BaseKernel::Base;
  using BaseMma = typename BaseUniversal::Mma;
  using BasePolicy = typename BaseMma::Policy;
  using WarpOperator =
      PairedDualPlaneInt8Int4WarpOperator<typename BasePolicy::Operator>;
  using Policy = cutlass::gemm::threadblock::MmaPolicy<
      WarpOperator, typename BasePolicy::SmemPaddingA,
      typename BasePolicy::SmemPaddingB, BasePolicy::kPartitionsK>;
  using Mma = cutlass::gemm::threadblock::MmaMultistage<
      typename BaseMma::Shape,
      typename BaseMma::IteratorA,
      typename BaseMma::SmemIteratorA,
      BaseMma::kCacheOpA,
      typename BaseMma::IteratorB,
      typename BaseMma::SmemIteratorB,
      BaseMma::kCacheOpB,
      typename BaseMma::ElementC,
      typename BaseMma::LayoutC,
      Policy,
      BaseMma::Detail::kStages>;
  using GemmKernel = cutlass::gemm::kernel::GemmWithEpilogueVisitor<
      Mma, typename BaseUniversal::Epilogue,
      typename BaseKernel::ThreadblockSwizzle>;
  using Device =
      cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
};

template <typename ThreadblockShape, typename WarpShape, int Stages,
          bool TrackMax>
struct SignedScaledGateUpKernel {
  static constexpr bool kTrackMax = TrackMax;
  static constexpr int kAlignmentA = 16;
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
  using Store = VisitorInterleavedGateUpStore<OutputTileThreadMap, TrackMax>;
  using EVT = cutlass::epilogue::threadblock::Sm80EVT<Store, MultiplyInput>;
  using GemmKernel = typename cutlass::gemm::kernel::DefaultGemmWithVisitor<
      ElementA, cutlass::layout::RowMajor, cutlass::ComplexTransform::kNone,
      kAlignmentA,
      ElementB, cutlass::layout::ColumnMajor,
      cutlass::ComplexTransform::kNone, kAlignmentB,
      ElementOutput, cutlass::layout::RowMajor, kAlignmentOutput,
      ElementAccumulator, ElementCompute,
      cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
      ThreadblockShape, WarpShape, InstructionShape,
      EVT, cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
      Stages, cutlass::arch::OpMultiplyAddMixedInputUpcast,
      kEpilogueStages>::GemmKernel;
  using Device = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
};

template <typename ThreadblockShape, typename WarpShape, int Stages>
struct SignedScaledResidualKernel {
  static constexpr int kAlignmentA = 16;
  static constexpr int kAlignmentB = 32;
  static constexpr int kAlignmentOutput = 8;
  static constexpr int kEpilogueStages = 1;

  using OutputTileThreadMap = cutlass::epilogue::threadblock::OutputTileThreadLayout<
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
  // The unfused model materializes the dequantized Linear result as BF16
  // before the residual add.  Retain that observable rounding point.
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
      ElementA, cutlass::layout::RowMajor, cutlass::ComplexTransform::kNone,
      kAlignmentA,
      ElementB, cutlass::layout::ColumnMajor, cutlass::ComplexTransform::kNone,
      kAlignmentB,
      ElementOutput, cutlass::layout::RowMajor, kAlignmentOutput,
      ElementAccumulator, ElementCompute,
      cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
      ThreadblockShape, WarpShape, InstructionShape,
      EVT, cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
      Stages, cutlass::arch::OpMultiplyAddMixedInputUpcast,
      kEpilogueStages>::GemmKernel;
  using Device = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
};

template <typename ThreadblockShape, typename WarpShape, int Stages>
struct SignedScaledGatedResidualKernel {
  static constexpr int kAlignmentA = 16;
  static constexpr int kAlignmentB = 32;
  static constexpr int kAlignmentOutput = 8;
  static constexpr int kEpilogueStages = 1;

  using OutputTileThreadMap = cutlass::epilogue::threadblock::OutputTileThreadLayout<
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
  using RoundProjection = cutlass::epilogue::threadblock::VisitorCompute<
      Identity, ElementOutput, ElementCompute,
      cutlass::FloatRoundStyle::round_to_nearest>;
  using RoundedProjection = cutlass::epilogue::threadblock::Sm80EVT<
      RoundProjection, MultiplyInput>;
  using Gate = cutlass::epilogue::threadblock::VisitorRowBroadcast<
      OutputTileThreadMap, ElementOutput,
      cute::Stride<_0, _1, std::int64_t>>;
  // Match pi0.5 exactly: BF16 Linear -> BF16 gate product -> BF16 add.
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
      ElementA, cutlass::layout::RowMajor, cutlass::ComplexTransform::kNone,
      kAlignmentA,
      ElementB, cutlass::layout::ColumnMajor, cutlass::ComplexTransform::kNone,
      kAlignmentB,
      ElementOutput, cutlass::layout::RowMajor, kAlignmentOutput,
      ElementAccumulator, ElementCompute,
      cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
      ThreadblockShape, WarpShape, InstructionShape,
      EVT, cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
      Stages, cutlass::arch::OpMultiplyAddMixedInputUpcast,
      kEpilogueStages>::GemmKernel;
  using Device = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
};

template <typename BaseConfiguration>
struct PrefixQuantOnLoadGatedResidualKernel {
  using EVT = typename BaseConfiguration::EVT;
  using BaseKernel = typename BaseConfiguration::GemmKernel;
  using BaseUniversal = typename BaseKernel::Base;
  using BaseMma = typename BaseUniversal::Mma;
  using BasePolicy = typename BaseMma::Policy;
  using IteratorA =
      PrefixProductQuantizingIterator<typename BaseMma::IteratorA>;
  using WarpOperator =
      PipelinedMixedInputWarpAdapter<typename BasePolicy::Operator>;
  using Policy = cutlass::gemm::threadblock::MmaPolicy<
      WarpOperator, typename BasePolicy::SmemPaddingA,
      typename BasePolicy::SmemPaddingB, BasePolicy::kPartitionsK>;
  using Mma = cutlass::gemm::threadblock::MmaPipelined<
      typename BaseMma::Shape,
      IteratorA,
      typename BaseMma::SmemIteratorA,
      typename BaseMma::IteratorB,
      typename BaseMma::SmemIteratorB,
      typename BaseMma::ElementC,
      typename BaseMma::LayoutC,
      Policy>;
  using GemmKernel = cutlass::gemm::kernel::GemmWithEpilogueVisitor<
      Mma,
      typename BaseUniversal::Epilogue,
      typename BaseKernel::ThreadblockSwizzle>;
  using Device = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
};

using Large = SignedScaledKernel<
    cutlass::gemm::GemmShape<128, 128, 64>,
    cutlass::gemm::GemmShape<64, 64, 64>, 4>;
using LargeGateUp = SignedScaledGateUpKernel<
    cutlass::gemm::GemmShape<128, 128, 64>,
    cutlass::gemm::GemmShape<64, 64, 64>, 3, true>;
using LargeGateUpProductOnly = SignedScaledGateUpKernel<
    cutlass::gemm::GemmShape<128, 128, 64>,
    cutlass::gemm::GemmShape<64, 64, 64>, 3, false>;
using LargeGateUpProductOnlyStage4 = SignedScaledGateUpKernel<
    cutlass::gemm::GemmShape<128, 128, 64>,
    cutlass::gemm::GemmShape<64, 64, 64>, 4, false>;
using LargeGateUpProductOnlyStage5 = SignedScaledGateUpKernel<
    cutlass::gemm::GemmShape<128, 128, 64>,
    cutlass::gemm::GemmShape<64, 64, 64>, 5, false>;
using LargeGateUpProductOnlyN64Stage3 = SignedScaledGateUpKernel<
    cutlass::gemm::GemmShape<128, 64, 64>,
    cutlass::gemm::GemmShape<64, 64, 64>, 3, false>;
using LargeGateUpProductOnlyN64Stage4 = SignedScaledGateUpKernel<
    cutlass::gemm::GemmShape<128, 64, 64>,
    cutlass::gemm::GemmShape<64, 64, 64>, 4, false>;
using LargeGateUpProductOnlyN256Stage3 = SignedScaledGateUpKernel<
    cutlass::gemm::GemmShape<128, 256, 64>,
    cutlass::gemm::GemmShape<64, 64, 64>, 3, false>;
using LargeGateUpProductOnlyK128Stage3 = SignedScaledGateUpKernel<
    cutlass::gemm::GemmShape<128, 128, 128>,
    cutlass::gemm::GemmShape<64, 64, 64>, 3, false>;
using LargeGateUpProductOnlyM64N128WarpM64Stage3 =
    SignedScaledGateUpKernel<
        cutlass::gemm::GemmShape<64, 128, 64>,
        cutlass::gemm::GemmShape<64, 64, 64>, 3, false>;
using LargeGateUpProductOnlyM64N128WarpM64Stage4 =
    SignedScaledGateUpKernel<
        cutlass::gemm::GemmShape<64, 128, 64>,
        cutlass::gemm::GemmShape<64, 64, 64>, 4, false>;
using LargeGateUpProductOnlyM64N64WarpM64Stage3 =
    SignedScaledGateUpKernel<
        cutlass::gemm::GemmShape<64, 64, 64>,
        cutlass::gemm::GemmShape<64, 64, 64>, 3, false>;
using LargeGateUpProductOnlyM64N256WarpM64Stage3 =
    SignedScaledGateUpKernel<
        cutlass::gemm::GemmShape<64, 256, 64>,
        cutlass::gemm::GemmShape<64, 64, 64>, 3, false>;
// The compact GateUp epilogue performs BF16 rounding, tanh-GELU and the
// elementwise product before storing half as many columns.  The plain GEMM
// prefers two warps for this M64xN128 tile, but that leaves the nonlinear
// epilogue under-parallelized.  These fixed-shape candidates deliberately
// spend four/eight warps on the same tile without changing the MMA reduction
// order or any model-visible BF16 boundary.
using LargeGateUpProductOnlyM64N128WarpM32N64Stage3 =
    SignedScaledGateUpKernel<
        cutlass::gemm::GemmShape<64, 128, 64>,
        cutlass::gemm::GemmShape<32, 64, 64>, 3, false>;
using LargeGateUpProductOnlyM64N128WarpM32N32Stage3 =
    SignedScaledGateUpKernel<
        cutlass::gemm::GemmShape<64, 128, 64>,
        cutlass::gemm::GemmShape<32, 32, 64>, 3, false>;
using LargeGateUpProductOnlyM128N128WarpM32N64Stage3 =
    SignedScaledGateUpKernel<
        cutlass::gemm::GemmShape<128, 128, 64>,
        cutlass::gemm::GemmShape<32, 64, 64>, 3, false>;
using Small = SignedScaledKernel<
    cutlass::gemm::GemmShape<32, 128, 64>,
    cutlass::gemm::GemmShape<16, 64, 64>, 4>;
using LargeStage3 = SignedScaledKernel<
    cutlass::gemm::GemmShape<128, 128, 64>,
    cutlass::gemm::GemmShape<64, 64, 64>, 3>;
using LargeN256Stage3 = SignedScaledKernel<
    cutlass::gemm::GemmShape<128, 256, 64>,
    cutlass::gemm::GemmShape<64, 64, 64>, 3>;
using LargeN64Stage4 = SignedScaledKernel<
    cutlass::gemm::GemmShape<128, 64, 64>,
    cutlass::gemm::GemmShape<64, 64, 64>, 4>;
using LargeN64Stage3 = SignedScaledKernel<
    cutlass::gemm::GemmShape<128, 64, 64>,
    cutlass::gemm::GemmShape<64, 64, 64>, 3>;
using LargeK128Stage3 = SignedScaledKernel<
    cutlass::gemm::GemmShape<128, 128, 128>,
    cutlass::gemm::GemmShape<64, 64, 64>, 3>;
using LargeK128Stage4 = SignedScaledKernel<
    cutlass::gemm::GemmShape<128, 128, 128>,
    cutlass::gemm::GemmShape<64, 64, 64>, 4>;
using LargeK128Stage5 = SignedScaledKernel<
    cutlass::gemm::GemmShape<128, 128, 128>,
    cutlass::gemm::GemmShape<64, 64, 64>, 5>;
using LargeM64N128Stage3 = SignedScaledKernel<
    cutlass::gemm::GemmShape<64, 128, 64>,
    cutlass::gemm::GemmShape<32, 64, 64>, 3>;
using LargeStage5 = SignedScaledKernel<
    cutlass::gemm::GemmShape<128, 128, 64>,
    cutlass::gemm::GemmShape<64, 64, 64>, 5>;
using LargeWarpN32Stage3 = SignedScaledKernel<
    cutlass::gemm::GemmShape<128, 128, 64>,
    cutlass::gemm::GemmShape<64, 32, 64>, 3>;
using LargeWarpM32Stage3 = SignedScaledKernel<
    cutlass::gemm::GemmShape<128, 128, 64>,
    cutlass::gemm::GemmShape<32, 64, 64>, 3>;
using LargeN256WarpN128Stage3 = SignedScaledKernel<
    cutlass::gemm::GemmShape<128, 256, 64>,
    cutlass::gemm::GemmShape<64, 128, 64>, 3>;
using LargeM64N128WarpM64Stage3 = SignedScaledKernel<
    cutlass::gemm::GemmShape<64, 128, 64>,
    cutlass::gemm::GemmShape<64, 64, 64>, 3>;
using LargeM64N128WarpM64Stage4 = SignedScaledKernel<
    cutlass::gemm::GemmShape<64, 128, 64>,
    cutlass::gemm::GemmShape<64, 64, 64>, 4>;
using LargeM64N128WarpM64Stage5 = SignedScaledKernel<
    cutlass::gemm::GemmShape<64, 128, 64>,
    cutlass::gemm::GemmShape<64, 64, 64>, 5>;
// Fixed M544 GateUp occupancy experiment.  The production M64xN128 CTA has
// two warps and a 235-register/thread footprint, which limits SM80 to four
// resident CTAs (eight warps).  Halving N lets one warp own the whole output
// tile and cuts its accumulator footprint without changing the K64 reduction
// order or the canonical W4 bitstream.  Variant 30 is diagnostic until a
// complete Prefix graph promotes it; production dispatch remains variant 13.
using LargeM64N64WarpM64Stage3 = SignedScaledKernel<
    cutlass::gemm::GemmShape<64, 64, 64>,
    cutlass::gemm::GemmShape<64, 64, 64>, 3>;
// Register-pressure candidate for the dominant fixed M544 GateUp.  Splitting
// the N128 CTA into four N32 warps halves each warp's accumulator footprint
// without assigning any W4 output column to more than one warp.  Prior
// four/eight-warp candidates split M and therefore repeated the expensive W4
// transform; this variant duplicates only the much smaller activation
// fragment.
using LargeM64N128WarpM64N32Stage3 = SignedScaledKernel<
    cutlass::gemm::GemmShape<64, 128, 64>,
    cutlass::gemm::GemmShape<64, 32, 64>, 3>;
using W8LargeM64N128WarpM64Stage3 = W8SignedScaledKernel<
    cutlass::gemm::GemmShape<64, 128, 64>,
    cutlass::gemm::GemmShape<64, 64, 64>, 3>;
using W8LargeM64N128WarpM64Stage2 = W8SignedScaledKernel<
    cutlass::gemm::GemmShape<64, 128, 64>,
    cutlass::gemm::GemmShape<64, 64, 64>, 2>;
using W8LargeM64N128WarpM64Stage4 = W8SignedScaledKernel<
    cutlass::gemm::GemmShape<64, 128, 64>,
    cutlass::gemm::GemmShape<64, 64, 64>, 4>;
using W8LargeM64N128WarpM64Stage5 = W8SignedScaledKernel<
    cutlass::gemm::GemmShape<64, 128, 64>,
    cutlass::gemm::GemmShape<64, 64, 64>, 5>;
using W8LargeM64N64WarpM64Stage3 = W8SignedScaledKernel<
    cutlass::gemm::GemmShape<64, 64, 64>,
    cutlass::gemm::GemmShape<64, 64, 64>, 3>;
using W8LargeM64N256WarpM64Stage3 = W8SignedScaledKernel<
    cutlass::gemm::GemmShape<64, 256, 64>,
    cutlass::gemm::GemmShape<64, 64, 64>, 3>;
using W8LargeM64N256WarpM64Stage2 = W8SignedScaledKernel<
    cutlass::gemm::GemmShape<64, 256, 64>,
    cutlass::gemm::GemmShape<64, 64, 64>, 2>;
using W8LargeM64N256WarpM64Stage4 = W8SignedScaledKernel<
    cutlass::gemm::GemmShape<64, 256, 64>,
    cutlass::gemm::GemmShape<64, 64, 64>, 4>;
using W8LargeM64N256WarpN128Stage3 = W8SignedScaledKernel<
    cutlass::gemm::GemmShape<64, 256, 64>,
    cutlass::gemm::GemmShape<64, 128, 64>, 3>;
using W8LargeM64N256WarpN32Stage3 = W8SignedScaledKernel<
    cutlass::gemm::GemmShape<64, 256, 64>,
    cutlass::gemm::GemmShape<64, 32, 64>, 3>;
using W8LargeM128N256WarpN64Stage2 = W8SignedScaledKernel<
    cutlass::gemm::GemmShape<128, 256, 64>,
    cutlass::gemm::GemmShape<64, 64, 64>, 2>;
using W8LargeM128N256WarpN128Stage2 = W8SignedScaledKernel<
    cutlass::gemm::GemmShape<128, 256, 64>,
    cutlass::gemm::GemmShape<64, 128, 64>, 2>;
using W8LargeM64N128K128WarpM64Stage2 = W8SignedScaledKernel<
    cutlass::gemm::GemmShape<64, 128, 128>,
    cutlass::gemm::GemmShape<64, 64, 64>, 2>;
using W8LargeM128N128WarpM64Stage3 = W8SignedScaledKernel<
    cutlass::gemm::GemmShape<128, 128, 64>,
    cutlass::gemm::GemmShape<64, 64, 64>, 3>;
using W8LargeM128N128WarpM64Stage4 = W8SignedScaledKernel<
    cutlass::gemm::GemmShape<128, 128, 64>,
    cutlass::gemm::GemmShape<64, 64, 64>, 4>;
using W8LargeM128N256WarpM64Stage3 = W8SignedScaledKernel<
    cutlass::gemm::GemmShape<128, 256, 64>,
    cutlass::gemm::GemmShape<64, 64, 64>, 3>;
using LargeM128N128WarpM64Stage2 = SignedScaledKernel<
    cutlass::gemm::GemmShape<128, 128, 64>,
    cutlass::gemm::GemmShape<64, 64, 64>, 2>;
using W8LargeM128N128WarpM64Stage2 = W8SignedScaledKernel<
    cutlass::gemm::GemmShape<128, 128, 64>,
    cutlass::gemm::GemmShape<64, 64, 64>, 2>;
using FastExpandLargeM64N128WarpM64Stage3 =
    FastExpandSignedScaledKernel<LargeM64N128WarpM64Stage3>;
using SharedExpandLargeM128N128WarpM64 =
    SharedExpandSignedScaledKernel<
        LargeM128N128WarpM64Stage2,
        W8LargeM128N128WarpM64Stage2>;
using AsyncSharedExpandLargeM128N128WarpM64 =
    AsyncSharedExpandSignedScaledKernel<
        LargeStage3,
        W8LargeM128N128WarpM64Stage3>;
using AsyncSharedExpandLargeM128N128WarpM64Stage4 =
    AsyncSharedExpandSignedScaledKernel<
        LargeStage3,
        W8LargeM128N128WarpM64Stage4>;
using AsyncSharedExpandLargeM128N256WarpM64 =
    AsyncSharedExpandSignedScaledKernel<
        LargeN256Stage3,
        W8LargeM128N256WarpM64Stage3>;
// Preserve the M128 cross-warp reuse of one expanded W4 tile without the
// N128 candidate's loss of grid parallelism.  The fixed M544/N32768 GateUp
// launches 5*512=2560 M128xN64 CTAs (versus production's 9*256=2304). Four
// M64xN32 warps retain the ordinary CUTLASS fragment iterator while pairs of
// M warps share each one-time W4->S8 expansion in shared memory.
using LargeM128N64WarpM64N32Stage3 = SignedScaledKernel<
    cutlass::gemm::GemmShape<128, 64, 64>,
    cutlass::gemm::GemmShape<64, 32, 64>, 3>;
using W8LargeM128N64WarpM64N32Stage3 = W8SignedScaledKernel<
    cutlass::gemm::GemmShape<128, 64, 64>,
    cutlass::gemm::GemmShape<64, 32, 64>, 3>;
using SharedExpandLargeM128N64WarpM64N32 =
    SharedExpandSignedScaledKernel<
        LargeM128N64WarpM64N32Stage3,
        W8LargeM128N64WarpM64N32Stage3>;
// MmaMultistage requires an even number of instruction-K groups inside each
// warp tile.  The native dual-plane operator consumes K64 per group, so both
// the threadblock and warp span K128 while retaining the production
// M64xN128 output tile.
using LargeM64N128K128WarpM64Stage3 = SignedScaledKernel<
    cutlass::gemm::GemmShape<64, 128, 128>,
    cutlass::gemm::GemmShape<64, 64, 128>, 3>;
using DualPlaneLargeM64N128WarpM64Stage3 =
    DualPlaneSignedScaledKernel<LargeM64N128K128WarpM64Stage3>;
using PairedDualPlaneLargeM64N128WarpM64Stage3 =
    PairedDualPlaneSignedScaledKernel<LargeM64N128WarpM64Stage3>;
// Fixed-shape pi0.5 prefix candidate.  Eight warps keep one N128 weight tile
// resident while covering four times as many M rows as the production M64
// kernel.  Variant 21 measures the ordinary padded M544 launch; variant 22
// uses this kernel only for the exact M512 main region and delegates the
// remaining 32 rows to the audited small-M kernel.
using LargeM256N128WarpM64Stage3 = SignedScaledKernel<
    cutlass::gemm::GemmShape<256, 128, 64>,
    cutlass::gemm::GemmShape<64, 64, 64>, 3>;
using W8LargeM256N128WarpM64Stage3 = W8SignedScaledKernel<
    cutlass::gemm::GemmShape<256, 128, 64>,
    cutlass::gemm::GemmShape<64, 64, 64>, 3>;
// The accepted M256 main tile is register-bound at 228 registers/thread and
// exposes only eight resident warps.  Split each M64 warp tile into two M32
// tiles: the CTA still expands each W4 stage only once, but 16 warps can hide
// the cooperative expansion/barrier latency while each thread owns half as
// many accumulators.
using W8LargeM256N128WarpM32Stage3 = W8SignedScaledKernel<
    cutlass::gemm::GemmShape<256, 128, 64>,
    cutlass::gemm::GemmShape<32, 64, 64>, 3>;
// Legal 12-warp counterpart: 139 registers/thread fits comfortably at 384
// threads while three M tiles cover the fixed 544 rows with only 32 padded
// rows.  This removes the separate tail launch without returning to the
// eight-warp latency exposure of the M256 production kernel.
using W8LargeM192N128WarpM32Stage3 = W8SignedScaledKernel<
    cutlass::gemm::GemmShape<192, 128, 64>,
    cutlass::gemm::GemmShape<32, 64, 64>, 3>;
using W8LargeM256N128WarpM64GateUpStage3 = W8SignedScaledGateUpKernel<
    cutlass::gemm::GemmShape<256, 128, 64>,
    cutlass::gemm::GemmShape<64, 64, 64>, 3, false>;
using LargeM256N128WarpM64Stage4 = SignedScaledKernel<
    cutlass::gemm::GemmShape<256, 128, 64>,
    cutlass::gemm::GemmShape<64, 64, 64>, 4>;
using W8LargeM256N128WarpM64Stage4 = W8SignedScaledKernel<
    cutlass::gemm::GemmShape<256, 128, 64>,
    cutlass::gemm::GemmShape<64, 64, 64>, 4>;
// Exact M512 Prefix GateUp weight-reuse experiment.  The production
// M256xN128 main tile launches two CTA rows for the fixed M512 main region,
// so every canonical W4 N tile is fetched twice.  M512xN64 keeps the same
// eight-warps-per-CTA schedule but covers all main rows in one CTA row,
// trading a second read of the much smaller activation tile for one fewer
// read of every W4 tile.  The M32 tail remains on the already audited
// SmallK128 path.  CUTLASS maps the corresponding stage-2 configuration to
// MmaPipelined, which is incompatible with the cooperative cp.async stage
// transform, so only the legal stage-3 candidate is instantiated.
using W8LargeM512N64WarpM64Stage3 = W8SignedScaledKernel<
    cutlass::gemm::GemmShape<512, 64, 64>,
    cutlass::gemm::GemmShape<64, 64, 64>, 3>;
// Zero-global-memory GateUp diagnostic.  The fixed M512 main region is
// covered by two M256 CTA rows.  Eight warps share one cooperative W4->S8
// expansion of every B stage in CTA-local shared memory; the resident model
// remains the single canonical W4 bitstream.  The M32 tail is dispatched to
// the existing audited Small kernel, so no padded rows or global workspace
// are introduced.
using AsyncSharedExpandLargeM256N128WarpM64 =
    AsyncSharedExpandSignedScaledKernel<
        LargeM256N128WarpM64Stage3,
        W8LargeM256N128WarpM64Stage3>;
using AsyncVectorExpandLargeM256N128WarpM64 =
    AsyncSharedExpandSignedScaledKernel<
        LargeM256N128WarpM64Stage3,
        W8LargeM256N128WarpM64Stage3,
        cutlass::gemm::SharedMemoryClearOption::kZfill,
        VectorizedW4ToS8StageTransform>;
// The M512 main region, N32768 output, and K2048 reduction are all exact tile
// multiples.  Its cp.async iterator therefore never needs zero fill.  The
// separately dispatched M32 tail keeps the ordinary audited kernel, so kNone
// cannot expose an out-of-range load while avoiding predicated zfill work in
// the dominant main launch.
using AsyncVectorExpandLargeM256N128WarpM64NoZfill =
    AsyncSharedExpandSignedScaledKernel<
        LargeM256N128WarpM64Stage3,
        W8LargeM256N128WarpM64Stage3,
        cutlass::gemm::SharedMemoryClearOption::kNone,
        VectorizedW4ToS8StageTransform>;
using AsyncVectorExpandLargeM512N64WarpM64NoZfillStage3 =
    AsyncSharedExpandSignedScaledKernel<
        LargeStage3,
        W8LargeM512N64WarpM64Stage3,
        cutlass::gemm::SharedMemoryClearOption::kNone,
        VectorizedW4ToS8StageTransform>;
using AsyncByteSimdExpandLargeM256N128WarpM64 =
    AsyncSharedExpandSignedScaledKernel<
        LargeM256N128WarpM64Stage3,
        W8LargeM256N128WarpM64Stage3,
        cutlass::gemm::SharedMemoryClearOption::kZfill,
        ByteSimdW4ToS8StageTransform>;
using AsyncVectorExpandLargeM256N128WarpM64Stage4 =
    AsyncSharedExpandSignedScaledKernel<
        LargeM256N128WarpM64Stage4,
        W8LargeM256N128WarpM64Stage4,
        cutlass::gemm::SharedMemoryClearOption::kZfill,
        VectorizedW4ToS8StageTransform>;
using AsyncSharedExpandLargeM256N128WarpM32 =
    AsyncSharedExpandSignedScaledKernel<
        // AsyncSharedExpand only consumes ElementB from the compact W4
        // descriptor; the full M/N/thread map comes from the W8 descriptor.
        // Reuse the valid 256-thread W4 descriptor so the 512-thread W8
        // configuration is not rejected by an otherwise-unused compact-B
        // thread map.
        LargeStage3,
        W8LargeM256N128WarpM32Stage3>;
using AsyncSharedExpandLargeM192N128WarpM32 =
    AsyncSharedExpandSignedScaledKernel<
        LargeStage3,
        W8LargeM192N128WarpM32Stage3>;
using AsyncSharedExpandLargeM256N128WarpM64GateUp =
    AsyncSharedExpandSignedScaledKernel<
        LargeM256N128WarpM64Stage3,
        W8LargeM256N128WarpM64GateUpStage3>;
using AsyncSharedExpandLargeM256N128WarpM64Stage4 =
    AsyncSharedExpandSignedScaledKernel<
        LargeM256N128WarpM64Stage4,
        W8LargeM256N128WarpM64Stage4>;
using LargeM64N128Warp32Stage3 = SignedScaledKernel<
    cutlass::gemm::GemmShape<64, 128, 64>,
    cutlass::gemm::GemmShape<32, 32, 64>, 3>;
using LargeM64N64Warp32Stage3 = SignedScaledKernel<
    cutlass::gemm::GemmShape<64, 64, 64>,
    cutlass::gemm::GemmShape<32, 32, 64>, 3>;
using LargeN256Warp64Stage3 = SignedScaledKernel<
    cutlass::gemm::GemmShape<128, 256, 64>,
    cutlass::gemm::GemmShape<64, 64, 64>, 3>;
using LargeN256Warp64Stage4 = SignedScaledKernel<
    cutlass::gemm::GemmShape<128, 256, 64>,
    cutlass::gemm::GemmShape<64, 64, 64>, 4>;
using LargeN64WarpN32Stage3 = SignedScaledKernel<
    cutlass::gemm::GemmShape<128, 64, 64>,
    cutlass::gemm::GemmShape<64, 32, 64>, 3>;
using SmallK128 = SignedScaledKernel<
    cutlass::gemm::GemmShape<32, 128, 128>,
    cutlass::gemm::GemmShape<32, 64, 64>, 3>;
using SmallK128Stage4 = SignedScaledKernel<
    cutlass::gemm::GemmShape<32, 128, 128>,
    cutlass::gemm::GemmShape<32, 64, 64>, 4>;
using SmallN64K128Stage3 = SignedScaledKernel<
    cutlass::gemm::GemmShape<32, 64, 128>,
    cutlass::gemm::GemmShape<32, 64, 64>, 3>;
using SmallN256K128Stage3 = SignedScaledKernel<
    cutlass::gemm::GemmShape<32, 256, 128>,
    cutlass::gemm::GemmShape<32, 64, 64>, 3>;
using SmallM16K128 = SignedScaledKernel<
    cutlass::gemm::GemmShape<16, 128, 128>,
    cutlass::gemm::GemmShape<16, 64, 64>, 3>;
using SmallM16N64K128 = SignedScaledKernel<
    cutlass::gemm::GemmShape<16, 64, 128>,
    cutlass::gemm::GemmShape<16, 64, 64>, 3>;
#if 0  // CUTLASS legacy DefaultMmaCore only accepts logical Row/ColumnMajor here.
using CongruousW4 = cutlass::layout::ColumnMajorTensorOpMultiplicandCongruous<4, 64>;
using CongruousLarge = SignedScaledKernel<
    cutlass::gemm::GemmShape<128, 128, 64>,
    cutlass::gemm::GemmShape<64, 64, 64>, 4, CongruousW4>;
using CongruousSmall = SignedScaledKernel<
    cutlass::gemm::GemmShape<16, 64, 128>,
    cutlass::gemm::GemmShape<16, 64, 64>, 3, CongruousW4>;
#endif
using LargeResidual = SignedScaledResidualKernel<
    cutlass::gemm::GemmShape<128, 128, 64>,
    cutlass::gemm::GemmShape<64, 64, 64>, 4>;
using LargeStage3Residual = SignedScaledResidualKernel<
    cutlass::gemm::GemmShape<128, 128, 64>,
    cutlass::gemm::GemmShape<64, 64, 64>, 3>;
using LargeN256Stage3Residual = SignedScaledResidualKernel<
    cutlass::gemm::GemmShape<128, 256, 64>,
    cutlass::gemm::GemmShape<64, 64, 64>, 3>;
using LargeN64Stage4Residual = SignedScaledResidualKernel<
    cutlass::gemm::GemmShape<128, 64, 64>,
    cutlass::gemm::GemmShape<64, 64, 64>, 4>;
using LargeN64Stage3Residual = SignedScaledResidualKernel<
    cutlass::gemm::GemmShape<128, 64, 64>,
    cutlass::gemm::GemmShape<64, 64, 64>, 3>;
using LargeK128Stage3Residual = SignedScaledResidualKernel<
    cutlass::gemm::GemmShape<128, 128, 128>,
    cutlass::gemm::GemmShape<64, 64, 64>, 3>;
using LargeK128Stage4Residual = SignedScaledResidualKernel<
    cutlass::gemm::GemmShape<128, 128, 128>,
    cutlass::gemm::GemmShape<64, 64, 64>, 4>;
using LargeK128Stage5Residual = SignedScaledResidualKernel<
    cutlass::gemm::GemmShape<128, 128, 128>,
    cutlass::gemm::GemmShape<64, 64, 64>, 5>;
// Exact A8=U4+16*S4 residual projection.  Reuse the accepted M544
// K128/stage-3 schedule and its complete BF16 residual epilogue, replacing
// only the warp arithmetic.  This tests the two native INT4 MMA planes on
// the long-K Down and O projections without a second weight layout/copy.
using PairedDualPlaneLargeK128Stage3Residual =
    PairedDualPlaneSignedScaledKernel<LargeK128Stage3Residual>;
using LargeM64N128Stage3Residual = SignedScaledResidualKernel<
    cutlass::gemm::GemmShape<64, 128, 64>,
    cutlass::gemm::GemmShape<32, 64, 64>, 3>;
using LargeStage5Residual = SignedScaledResidualKernel<
    cutlass::gemm::GemmShape<128, 128, 64>,
    cutlass::gemm::GemmShape<64, 64, 64>, 5>;
using LargeWarpN32Stage3Residual = SignedScaledResidualKernel<
    cutlass::gemm::GemmShape<128, 128, 64>,
    cutlass::gemm::GemmShape<64, 32, 64>, 3>;
using LargeWarpM32Stage3Residual = SignedScaledResidualKernel<
    cutlass::gemm::GemmShape<128, 128, 64>,
    cutlass::gemm::GemmShape<32, 64, 64>, 3>;
using SmallK128Residual = SignedScaledResidualKernel<
    cutlass::gemm::GemmShape<32, 128, 128>,
    cutlass::gemm::GemmShape<32, 64, 64>, 3>;
using SmallK128GatedResidual = SignedScaledGatedResidualKernel<
    cutlass::gemm::GemmShape<32, 128, 128>,
    cutlass::gemm::GemmShape<32, 64, 64>, 3>;
using SmallM16N64K128Residual = SignedScaledResidualKernel<
    cutlass::gemm::GemmShape<16, 64, 128>,
    cutlass::gemm::GemmShape<16, 64, 64>, 3>;
using SmallM16N64K128GatedResidual = SignedScaledGatedResidualKernel<
    cutlass::gemm::GemmShape<16, 64, 128>,
    cutlass::gemm::GemmShape<16, 64, 64>, 3>;
using PrefixQuantOnLoadBase = SignedScaledGatedResidualKernel<
    cutlass::gemm::GemmShape<128, 128, 128>,
    cutlass::gemm::GemmShape<64, 64, 64>, 2>;
using PrefixQuantOnLoadGatedResidual =
    PrefixQuantOnLoadGatedResidualKernel<PrefixQuantOnLoadBase>;

template <typename Configuration>
void launch_signed_scaled(
    const torch::Tensor& qinput, const torch::Tensor& input_scale,
    const torch::Tensor& packed_weight, const torch::Tensor& weight_scale,
    torch::Tensor& output, std::int64_t logical_k, cudaStream_t stream) {
  using Device = typename Configuration::Device;
  using EVT = typename Configuration::EVT;
  const int m = static_cast<int>(qinput.size(0));
  const int n = static_cast<int>(packed_weight.size(0));
  const int k = static_cast<int>(logical_k);
  const auto* input = qinput.data_ptr<std::int8_t>();
  const auto* weight = reinterpret_cast<const ElementB*>(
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
              "signed W4A8 cannot implement M=", m, " N=", n,
              " K=", k, ": ", cutlassGetStatusString(implementable));
  const std::size_t workspace_size = operation.get_workspace_size(arguments);
  TORCH_CHECK(workspace_size == 0,
              "signed W4A8 unexpectedly requires workspace: ", workspace_size);
  const cutlass::Status initialized = operation.initialize(arguments, nullptr, stream);
  TORCH_CHECK(initialized == cutlass::Status::kSuccess,
              "signed W4A8 initialize failed: ",
              cutlassGetStatusString(initialized));
  const cutlass::Status launched = operation(stream);
  TORCH_CHECK(launched == cutlass::Status::kSuccess,
              "signed W4A8 launch failed: ", cutlassGetStatusString(launched));
}

template <typename Configuration>
void launch_w8_signed_scaled(
    const torch::Tensor& qinput, const torch::Tensor& input_scale,
    const torch::Tensor& weight, const torch::Tensor& weight_scale,
    torch::Tensor& output, cudaStream_t stream) {
  using Device = typename Configuration::Device;
  using EVT = typename Configuration::EVT;
  const int m = static_cast<int>(qinput.size(0));
  const int n = static_cast<int>(weight.size(0));
  const int k = static_cast<int>(weight.size(1));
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
           {_1{}, _0{}, std::int64_t(m)}},
          {},
      },
      {result, {std::int64_t(n), _1{}, std::int64_t(m) * n}},
  };
  typename Device::Arguments arguments(
      cutlass::gemm::GemmUniversalMode::kGemm,
      {m, n, k}, 1, callbacks,
      qinput.data_ptr<std::int8_t>(), weight.data_ptr<std::int8_t>(),
      nullptr, nullptr,
      std::int64_t(m) * k, std::int64_t(k) * n, 0, 0,
      k, k, 0, 0);
  Device operation;
  const cutlass::Status implementable = operation.can_implement(arguments);
  TORCH_CHECK(
      implementable == cutlass::Status::kSuccess,
      "diagnostic W8A8 cannot implement M=", m, " N=", n, " K=", k,
      ": ", cutlassGetStatusString(implementable));
  TORCH_CHECK(
      operation.get_workspace_size(arguments) == 0,
      "diagnostic W8A8 unexpectedly requires workspace");
  const cutlass::Status initialized =
      operation.initialize(arguments, nullptr, stream);
  TORCH_CHECK(
      initialized == cutlass::Status::kSuccess,
      "diagnostic W8A8 initialize failed: ",
      cutlassGetStatusString(initialized));
  const cutlass::Status launched = operation(stream);
  TORCH_CHECK(
      launched == cutlass::Status::kSuccess,
      "diagnostic W8A8 launch failed: ",
      cutlassGetStatusString(launched));
}

template <typename MainConfiguration, typename TailConfiguration>
void launch_signed_scaled_m544_split(
    const torch::Tensor& qinput, const torch::Tensor& input_scale,
    const torch::Tensor& packed_weight, const torch::Tensor& weight_scale,
    torch::Tensor& output, std::int64_t logical_k, cudaStream_t stream) {
  constexpr std::int64_t kMainRows = 512;
  constexpr std::int64_t kTailRows = 32;
  TORCH_CHECK(qinput.size(0) == kMainRows + kTailRows,
              "fixed W4A8 split requires M=544");

  auto main_input = qinput.narrow(0, 0, kMainRows);
  auto main_scale = input_scale.narrow(0, 0, kMainRows);
  auto main_output = output.narrow(0, 0, kMainRows);
  launch_signed_scaled<MainConfiguration>(
      main_input, main_scale, packed_weight, weight_scale,
      main_output, logical_k, stream);

  auto tail_input = qinput.narrow(0, kMainRows, kTailRows);
  auto tail_scale = input_scale.narrow(0, kMainRows, kTailRows);
  auto tail_output = output.narrow(0, kMainRows, kTailRows);
  launch_signed_scaled<TailConfiguration>(
      tail_input, tail_scale, packed_weight, weight_scale,
      tail_output, logical_k, stream);
}

template <typename Configuration>
void launch_signed_scaled_gate_up(
    const torch::Tensor& qinput, const torch::Tensor& input_scale,
    const torch::Tensor& packed_weight, const torch::Tensor& weight_scale,
    torch::Tensor& product, torch::Tensor* row_max,
    std::int64_t logical_k, cudaStream_t stream) {
  using Device = typename Configuration::Device;
  using EVT = typename Configuration::EVT;
  const int m = static_cast<int>(qinput.size(0));
  const int n = static_cast<int>(packed_weight.size(0));
  const int k = static_cast<int>(logical_k);
  const auto* input = qinput.data_ptr<std::int8_t>();
  const auto* weight = reinterpret_cast<const ElementB*>(
      packed_weight.data_ptr<std::uint8_t>());
  auto* compact = reinterpret_cast<ElementOutput*>(
      product.data_ptr<at::BFloat16>());
  int tile_count = 1;
  int product_columns_per_tile = n / 2;
  float* row_max_pointer = nullptr;
  if constexpr (Configuration::kTrackMax) {
    TORCH_CHECK(row_max != nullptr, "GateUp max-tracking requires row_max");
    tile_count = static_cast<int>(row_max->numel() / m);
    product_columns_per_tile = (n / 2) / tile_count;
    row_max_pointer = row_max->data_ptr<float>();
    C10_CUDA_CHECK(cudaMemsetAsync(
        row_max_pointer, 0, row_max->numel() * sizeof(float), stream));
  }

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
      {compact, row_max_pointer, tile_count,
       product_columns_per_tile},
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
              "signed W4A8 GateUp cannot implement M=", m, " N=", n,
              " K=", k, ": ", cutlassGetStatusString(implementable));
  TORCH_CHECK(operation.get_workspace_size(arguments) == 0,
              "signed W4A8 GateUp unexpectedly requires workspace");
  const cutlass::Status initialized =
      operation.initialize(arguments, nullptr, stream);
  TORCH_CHECK(initialized == cutlass::Status::kSuccess,
              "signed W4A8 GateUp initialize failed: ",
              cutlassGetStatusString(initialized));
  const cutlass::Status launched = operation(stream);
  TORCH_CHECK(launched == cutlass::Status::kSuccess,
              "signed W4A8 GateUp launch failed: ",
              cutlassGetStatusString(launched));
}

template <typename MainConfiguration, typename TailConfiguration>
void launch_signed_scaled_gate_up_m544_split(
    const torch::Tensor& qinput, const torch::Tensor& input_scale,
    const torch::Tensor& packed_weight, const torch::Tensor& weight_scale,
    torch::Tensor& product, std::int64_t logical_k, cudaStream_t stream) {
  constexpr std::int64_t kMainRows = 512;
  constexpr std::int64_t kTailRows = 32;
  TORCH_CHECK(qinput.size(0) == kMainRows + kTailRows,
              "fixed compact GateUp split requires M=544");
  static_assert(!MainConfiguration::kTrackMax,
                "fixed compact GateUp split is product-only");
  static_assert(!TailConfiguration::kTrackMax,
                "fixed compact GateUp tail is product-only");

  auto main_input = qinput.narrow(0, 0, kMainRows);
  auto main_scale = input_scale.narrow(0, 0, kMainRows);
  auto main_product = product.narrow(0, 0, kMainRows);
  launch_signed_scaled_gate_up<MainConfiguration>(
      main_input, main_scale, packed_weight, weight_scale,
      main_product, nullptr, logical_k, stream);

  auto tail_input = qinput.narrow(0, kMainRows, kTailRows);
  auto tail_scale = input_scale.narrow(0, kMainRows, kTailRows);
  auto tail_product = product.narrow(0, kMainRows, kTailRows);
  launch_signed_scaled_gate_up<TailConfiguration>(
      tail_input, tail_scale, packed_weight, weight_scale,
      tail_product, nullptr, logical_k, stream);
}

template <typename Configuration>
void launch_signed_scaled_residual(
    const torch::Tensor& qinput, const torch::Tensor& input_scale,
    const torch::Tensor& packed_weight, const torch::Tensor& weight_scale,
    const torch::Tensor& residual, torch::Tensor& output,
    std::int64_t logical_k, cudaStream_t stream) {
  using Device = typename Configuration::Device;
  using EVT = typename Configuration::EVT;
  const int m = static_cast<int>(qinput.size(0));
  const int n = static_cast<int>(packed_weight.size(0));
  const int k = static_cast<int>(logical_k);
  const auto* input = qinput.data_ptr<std::int8_t>();
  const auto* weight = reinterpret_cast<const ElementB*>(
      packed_weight.data_ptr<std::uint8_t>());
  auto* residual_pointer = reinterpret_cast<ElementOutput*>(
      residual.data_ptr<at::BFloat16>());
  auto* result = reinterpret_cast<ElementOutput*>(
      output.data_ptr<at::BFloat16>());

  typename EVT::Arguments callbacks{
      {
          {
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
              "signed residual W4A8 cannot implement M=", m, " N=", n,
              " K=", k, ": ", cutlassGetStatusString(implementable));
  TORCH_CHECK(operation.get_workspace_size(arguments) == 0,
              "signed residual W4A8 unexpectedly requires workspace");
  const cutlass::Status initialized = operation.initialize(arguments, nullptr, stream);
  TORCH_CHECK(initialized == cutlass::Status::kSuccess,
              "signed residual W4A8 initialize failed: ",
              cutlassGetStatusString(initialized));
  const cutlass::Status launched = operation(stream);
  TORCH_CHECK(launched == cutlass::Status::kSuccess,
              "signed residual W4A8 launch failed: ",
              cutlassGetStatusString(launched));
}

template <typename MainConfiguration, typename TailConfiguration>
void launch_signed_scaled_residual_m544_split(
    const torch::Tensor& qinput, const torch::Tensor& input_scale,
    const torch::Tensor& packed_weight, const torch::Tensor& weight_scale,
    const torch::Tensor& residual, torch::Tensor& output,
    std::int64_t logical_k, cudaStream_t stream) {
  constexpr std::int64_t kMainRows = 512;
  constexpr std::int64_t kTailRows = 32;
  TORCH_CHECK(qinput.size(0) == kMainRows + kTailRows,
              "fixed residual W4A8 split requires M=544");

  auto main_input = qinput.narrow(0, 0, kMainRows);
  auto main_scale = input_scale.narrow(0, 0, kMainRows);
  auto main_residual = residual.narrow(0, 0, kMainRows);
  auto main_output = output.narrow(0, 0, kMainRows);
  launch_signed_scaled_residual<MainConfiguration>(
      main_input, main_scale, packed_weight, weight_scale,
      main_residual, main_output, logical_k, stream);

  auto tail_input = qinput.narrow(0, kMainRows, kTailRows);
  auto tail_scale = input_scale.narrow(0, kMainRows, kTailRows);
  auto tail_residual = residual.narrow(0, kMainRows, kTailRows);
  auto tail_output = output.narrow(0, kMainRows, kTailRows);
  launch_signed_scaled_residual<TailConfiguration>(
      tail_input, tail_scale, packed_weight, weight_scale,
      tail_residual, tail_output, logical_k, stream);
}

template <typename Configuration>
void launch_signed_scaled_gated_residual(
    const torch::Tensor& qinput, const torch::Tensor& input_scale,
    const torch::Tensor& packed_weight, const torch::Tensor& weight_scale,
    const torch::Tensor& gate, const torch::Tensor& residual,
    torch::Tensor& output, std::int64_t logical_k, cudaStream_t stream) {
  using Device = typename Configuration::Device;
  using EVT = typename Configuration::EVT;
  const int m = static_cast<int>(qinput.size(0));
  const int n = static_cast<int>(packed_weight.size(0));
  const int k = static_cast<int>(logical_k);
  const auto* input = qinput.data_ptr<std::int8_t>();
  const auto* weight = reinterpret_cast<const ElementB*>(
      packed_weight.data_ptr<std::uint8_t>());
  auto* gate_pointer = reinterpret_cast<ElementOutput*>(
      gate.data_ptr<at::BFloat16>());
  auto* residual_pointer = reinterpret_cast<ElementOutput*>(
      residual.data_ptr<at::BFloat16>());
  auto* result = reinterpret_cast<ElementOutput*>(
      output.data_ptr<at::BFloat16>());

  typename EVT::Arguments callbacks{
      {
          {
              {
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
              "signed gated-residual W4A8 cannot implement M=", m,
              " N=", n, " K=", k, ": ",
              cutlassGetStatusString(implementable));
  TORCH_CHECK(operation.get_workspace_size(arguments) == 0,
              "signed gated-residual W4A8 unexpectedly requires workspace");
  const cutlass::Status initialized = operation.initialize(arguments, nullptr, stream);
  TORCH_CHECK(initialized == cutlass::Status::kSuccess,
              "signed gated-residual W4A8 initialize failed: ",
              cutlassGetStatusString(initialized));
  const cutlass::Status launched = operation(stream);
  TORCH_CHECK(launched == cutlass::Status::kSuccess,
              "signed gated-residual W4A8 launch failed: ",
              cutlassGetStatusString(launched));
}

template <typename Configuration>
void launch_prefix_quant_on_load_gated_residual(
    const torch::Tensor& product, const torch::Tensor& product_scale,
    const torch::Tensor& packed_weight, const torch::Tensor& weight_scale,
    const torch::Tensor& gate, const torch::Tensor& residual,
    torch::Tensor& output, cudaStream_t stream) {
  using Device = typename Configuration::Device;
  using EVT = typename Configuration::EVT;
  constexpr int m = kPrefixRows;
  constexpr int n = 2048;
  constexpr int k = 16384;
  const auto* input = reinterpret_cast<const std::int8_t*>(
      product.data_ptr<at::BFloat16>());
  const auto* weight = reinterpret_cast<const ElementB*>(
      packed_weight.data_ptr<std::uint8_t>());
  auto* gate_pointer = reinterpret_cast<ElementOutput*>(
      gate.data_ptr<at::BFloat16>());
  auto* residual_pointer = reinterpret_cast<ElementOutput*>(
      residual.data_ptr<at::BFloat16>());
  auto* result = reinterpret_cast<ElementOutput*>(
      output.data_ptr<at::BFloat16>());

  typename EVT::Arguments callbacks{
      {
          {
              {
                  {
                      {
                          {},
                          {weight_scale.data_ptr<float>(), 0.0f,
                           {_0{}, _1{}, std::int64_t(n)}},
                          {},
                      },
                      {product_scale.data_ptr<float>(), 0.0f,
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
  TORCH_CHECK(
      implementable == cutlass::Status::kSuccess,
      "prefix quant-on-load W4A8 cannot implement: ",
      cutlassGetStatusString(implementable));
  TORCH_CHECK(
      operation.get_workspace_size(arguments) == 0,
      "prefix quant-on-load W4A8 unexpectedly requires workspace");
  const cutlass::Status initialized =
      operation.initialize(arguments, nullptr, stream);
  TORCH_CHECK(
      initialized == cutlass::Status::kSuccess,
      "prefix quant-on-load W4A8 initialize failed: ",
      cutlassGetStatusString(initialized));
  const cutlass::Status launched = operation(stream);
  TORCH_CHECK(
      launched == cutlass::Status::kSuccess,
      "prefix quant-on-load W4A8 launch failed: ",
      cutlassGetStatusString(launched));
}

}  // namespace

void cutlass_w4a8_prefix_quant_on_load_gated_residual_out_cuda(
    torch::Tensor product, torch::Tensor product_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor gate, torch::Tensor residual, torch::Tensor output) {
  TORCH_CHECK(
      product.is_cuda() && product_scale.is_cuda() &&
          packed_weight.is_cuda() && weight_scale.is_cuda() &&
          gate.is_cuda() && residual.is_cuda() && output.is_cuda(),
      "prefix quant-on-load tensors must be CUDA");
  TORCH_CHECK(
      product.is_contiguous() && product_scale.is_contiguous() &&
          packed_weight.is_contiguous() && weight_scale.is_contiguous() &&
          gate.is_contiguous() && residual.is_contiguous() &&
          output.is_contiguous(),
      "prefix quant-on-load tensors must be contiguous");
  TORCH_CHECK(
      product.scalar_type() == torch::kBFloat16 &&
          product_scale.scalar_type() == torch::kFloat32 &&
          packed_weight.scalar_type() == torch::kUInt8 &&
          weight_scale.scalar_type() == torch::kFloat32 &&
          gate.scalar_type() == torch::kBFloat16 &&
          residual.scalar_type() == torch::kBFloat16 &&
          output.scalar_type() == torch::kBFloat16,
      "invalid prefix quant-on-load dtypes");
  TORCH_CHECK(
      product.sizes() == torch::IntArrayRef({kPrefixRows, 16384}) &&
          product_scale.numel() == kPrefixRows &&
          packed_weight.sizes() == torch::IntArrayRef({2048, 8192}) &&
          weight_scale.numel() == 2048 && gate.numel() == 2048 &&
          residual.sizes() == torch::IntArrayRef({kPrefixRows, 2048}) &&
          output.sizes() == torch::IntArrayRef({kPrefixRows, 2048}),
      "prefix quant-on-load supports only M544 K16384 N2048");
  TORCH_CHECK(
      reinterpret_cast<std::uintptr_t>(
          product.data_ptr<at::BFloat16>()) ==
          reinterpret_cast<std::uintptr_t>(product_scale.data_ptr<float>()) +
              kPrefixRows * sizeof(float),
      "product scale must be the contiguous 544-float header before product");
  const auto device = product.device();
  TORCH_CHECK(
      product_scale.device() == device && packed_weight.device() == device &&
          weight_scale.device() == device && gate.device() == device &&
          residual.device() == device && output.device() == device,
      "prefix quant-on-load tensors must share one device");
  c10::cuda::CUDAGuard guard(device);
  launch_prefix_quant_on_load_gated_residual<
      PrefixQuantOnLoadGatedResidual>(
      product, product_scale, packed_weight, weight_scale,
      gate, residual, output, c10::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void cutlass_w4a8_signed_gate_up_product_out_cuda(
    torch::Tensor qinput, torch::Tensor input_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor product, torch::Tensor row_max,
    std::int64_t logical_k) {
  TORCH_CHECK(qinput.is_cuda() && input_scale.is_cuda() &&
                  packed_weight.is_cuda() && weight_scale.is_cuda() &&
                  product.is_cuda() && row_max.is_cuda(),
              "signed W4A8 GateUp tensors must be CUDA");
  TORCH_CHECK(qinput.is_contiguous() && input_scale.is_contiguous() &&
                  packed_weight.is_contiguous() && weight_scale.is_contiguous() &&
                  product.is_contiguous() && row_max.is_contiguous(),
              "signed W4A8 GateUp tensors must be contiguous");
  TORCH_CHECK(qinput.scalar_type() == torch::kInt8 &&
                  packed_weight.scalar_type() == torch::kUInt8 &&
                  input_scale.scalar_type() == torch::kFloat32 &&
                  weight_scale.scalar_type() == torch::kFloat32 &&
                  product.scalar_type() == torch::kBFloat16 &&
                  row_max.scalar_type() == torch::kFloat32,
              "invalid signed W4A8 GateUp dtypes");
  TORCH_CHECK(qinput.size(0) == 968 && logical_k == 2048 &&
                  qinput.size(1) == logical_k &&
                  packed_weight.size(0) == 32768 &&
                  packed_weight.size(1) * 2 == logical_k,
              "signed W4A8 GateUp supports only prefix M968 N32768 K2048");
  TORCH_CHECK(input_scale.numel() == qinput.size(0) &&
                  weight_scale.numel() == packed_weight.size(0) &&
                  product.size(0) == qinput.size(0) &&
                  product.size(1) * 2 == packed_weight.size(0) &&
                  (row_max.numel() == qinput.size(0) ||
                   row_max.numel() == qinput.size(0) * 256),
              "signed W4A8 GateUp output shape mismatch");
  TORCH_CHECK(qinput.device() == input_scale.device() &&
                  qinput.device() == packed_weight.device() &&
                  qinput.device() == weight_scale.device() &&
                  qinput.device() == product.device() &&
                  qinput.device() == row_max.device(),
              "signed W4A8 GateUp tensors must share one device");
  c10::cuda::CUDAGuard guard(qinput.device());
  launch_signed_scaled_gate_up<LargeGateUp>(
      qinput, input_scale, packed_weight, weight_scale,
      product, &row_max, logical_k, c10::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void cutlass_w4a8_signed_gate_up_product_only_out_cuda(
    torch::Tensor qinput, torch::Tensor input_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor product, std::int64_t logical_k) {
  TORCH_CHECK(qinput.is_cuda() && input_scale.is_cuda() &&
                  packed_weight.is_cuda() && weight_scale.is_cuda() &&
                  product.is_cuda(),
              "signed W4A8 compact GateUp tensors must be CUDA");
  TORCH_CHECK(qinput.is_contiguous() && input_scale.is_contiguous() &&
                  packed_weight.is_contiguous() && weight_scale.is_contiguous() &&
                  product.is_contiguous(),
              "signed W4A8 compact GateUp tensors must be contiguous");
  TORCH_CHECK(qinput.scalar_type() == torch::kInt8 &&
                  packed_weight.scalar_type() == torch::kUInt8 &&
                  input_scale.scalar_type() == torch::kFloat32 &&
                  weight_scale.scalar_type() == torch::kFloat32 &&
                  product.scalar_type() == torch::kBFloat16,
              "invalid signed W4A8 compact GateUp dtypes");
  TORCH_CHECK(qinput.size(0) == 968 && logical_k == 2048 &&
                  qinput.size(1) == logical_k &&
                  packed_weight.size(0) == 32768 &&
                  packed_weight.size(1) * 2 == logical_k,
              "signed W4A8 compact GateUp supports only prefix M968 N32768 K2048");
  TORCH_CHECK(input_scale.numel() == qinput.size(0) &&
                  weight_scale.numel() == packed_weight.size(0) &&
                  product.size(0) == qinput.size(0) &&
                  product.size(1) * 2 == packed_weight.size(0),
              "signed W4A8 compact GateUp output shape mismatch");
  TORCH_CHECK(qinput.device() == input_scale.device() &&
                  qinput.device() == packed_weight.device() &&
                  qinput.device() == weight_scale.device() &&
                  qinput.device() == product.device(),
              "signed W4A8 compact GateUp tensors must share one device");
  c10::cuda::CUDAGuard guard(qinput.device());
  launch_signed_scaled_gate_up<LargeGateUpProductOnly>(
      qinput, input_scale, packed_weight, weight_scale,
      product, nullptr, logical_k, c10::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void cutlass_w4a8_signed_gate_up_product_only_variant_out_cuda(
    torch::Tensor qinput, torch::Tensor input_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor product, std::int64_t logical_k, std::int64_t variant) {
  TORCH_CHECK(qinput.is_cuda() && input_scale.is_cuda() &&
                  packed_weight.is_cuda() && weight_scale.is_cuda() &&
                  product.is_cuda(),
              "signed W4A8 compact GateUp variant tensors must be CUDA");
  TORCH_CHECK(qinput.is_contiguous() && input_scale.is_contiguous() &&
                  packed_weight.is_contiguous() && weight_scale.is_contiguous() &&
                  product.is_contiguous(),
              "signed W4A8 compact GateUp variant tensors must be contiguous");
  TORCH_CHECK(qinput.scalar_type() == torch::kInt8 &&
                  packed_weight.scalar_type() == torch::kUInt8 &&
                  input_scale.scalar_type() == torch::kFloat32 &&
                  weight_scale.scalar_type() == torch::kFloat32 &&
                  product.scalar_type() == torch::kBFloat16,
              "invalid signed W4A8 compact GateUp variant dtypes");
  TORCH_CHECK((qinput.size(0) == 968 || qinput.size(0) == 544) &&
                  logical_k == 2048 &&
                  qinput.size(1) == logical_k &&
                  packed_weight.size(0) == 32768 &&
                  packed_weight.size(1) * 2 == logical_k,
              "signed W4A8 compact GateUp variants support only "
              "prefix M544/M968 N32768 K2048");
  TORCH_CHECK(input_scale.numel() == qinput.size(0) &&
                  weight_scale.numel() == packed_weight.size(0) &&
                  product.size(0) == qinput.size(0) &&
                  product.size(1) * 2 == packed_weight.size(0),
              "signed W4A8 compact GateUp variant output shape mismatch");
  TORCH_CHECK(qinput.device() == input_scale.device() &&
                  qinput.device() == packed_weight.device() &&
                  qinput.device() == weight_scale.device() &&
                  qinput.device() == product.device(),
              "signed W4A8 compact GateUp variant tensors must share one device");
  c10::cuda::CUDAGuard guard(qinput.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  switch (variant) {
    case 0:
      launch_signed_scaled_gate_up<LargeGateUpProductOnly>(
          qinput, input_scale, packed_weight, weight_scale,
          product, nullptr, logical_k, stream);
      break;
    case 1:
      launch_signed_scaled_gate_up<LargeGateUpProductOnlyStage4>(
          qinput, input_scale, packed_weight, weight_scale,
          product, nullptr, logical_k, stream);
      break;
    case 2:
      launch_signed_scaled_gate_up<LargeGateUpProductOnlyStage5>(
          qinput, input_scale, packed_weight, weight_scale,
          product, nullptr, logical_k, stream);
      break;
    case 3:
      launch_signed_scaled_gate_up<LargeGateUpProductOnlyN64Stage3>(
          qinput, input_scale, packed_weight, weight_scale,
          product, nullptr, logical_k, stream);
      break;
    case 4:
      launch_signed_scaled_gate_up<LargeGateUpProductOnlyN64Stage4>(
          qinput, input_scale, packed_weight, weight_scale,
          product, nullptr, logical_k, stream);
      break;
    case 5:
      launch_signed_scaled_gate_up<LargeGateUpProductOnlyN256Stage3>(
          qinput, input_scale, packed_weight, weight_scale,
          product, nullptr, logical_k, stream);
      break;
    case 6:
      launch_signed_scaled_gate_up<LargeGateUpProductOnlyK128Stage3>(
          qinput, input_scale, packed_weight, weight_scale,
          product, nullptr, logical_k, stream);
      break;
    case 7:
      launch_signed_scaled_gate_up<
          LargeGateUpProductOnlyM64N128WarpM64Stage3>(
          qinput, input_scale, packed_weight, weight_scale,
          product, nullptr, logical_k, stream);
      break;
    case 9:
      launch_signed_scaled_gate_up<
          LargeGateUpProductOnlyM64N128WarpM64Stage4>(
          qinput, input_scale, packed_weight, weight_scale,
          product, nullptr, logical_k, stream);
      break;
    case 10:
      launch_signed_scaled_gate_up<
          LargeGateUpProductOnlyM64N64WarpM64Stage3>(
          qinput, input_scale, packed_weight, weight_scale,
          product, nullptr, logical_k, stream);
      break;
    case 11:
      launch_signed_scaled_gate_up<
          LargeGateUpProductOnlyM64N256WarpM64Stage3>(
          qinput, input_scale, packed_weight, weight_scale,
          product, nullptr, logical_k, stream);
      break;
    case 12:
      launch_signed_scaled_gate_up<
          LargeGateUpProductOnlyM64N128WarpM32N64Stage3>(
          qinput, input_scale, packed_weight, weight_scale,
          product, nullptr, logical_k, stream);
      break;
    case 13:
      launch_signed_scaled_gate_up<
          LargeGateUpProductOnlyM64N128WarpM32N32Stage3>(
          qinput, input_scale, packed_weight, weight_scale,
          product, nullptr, logical_k, stream);
      break;
    case 14:
      launch_signed_scaled_gate_up<
          LargeGateUpProductOnlyM128N128WarpM32N64Stage3>(
          qinput, input_scale, packed_weight, weight_scale,
          product, nullptr, logical_k, stream);
      break;
    case 15:
      TORCH_CHECK(
          qinput.size(0) == 544,
          "async compact GateUp variant 15 is specialized for prefix M544");
      launch_signed_scaled_gate_up_m544_split<
          AsyncSharedExpandLargeM256N128WarpM64GateUp,
          LargeGateUpProductOnlyK128Stage3>(
          qinput, input_scale, packed_weight, weight_scale,
          product, logical_k, stream);
      break;
    default:
      TORCH_CHECK(false, "unsupported compact GateUp variant: ", variant);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void cutlass_w4a8_signed_scaled_variant_out_cuda(
    torch::Tensor qinput, torch::Tensor input_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor output, std::int64_t logical_k, std::int64_t variant) {
  TORCH_CHECK(qinput.is_cuda() && input_scale.is_cuda() &&
                  packed_weight.is_cuda() && weight_scale.is_cuda() &&
                  output.is_cuda(),
              "signed W4A8 tensors must be CUDA");
  TORCH_CHECK(qinput.is_contiguous() && input_scale.is_contiguous() &&
                  packed_weight.is_contiguous() && weight_scale.is_contiguous() &&
                  output.is_contiguous(),
              "signed W4A8 tensors must be contiguous");
  TORCH_CHECK(qinput.scalar_type() == torch::kInt8 &&
                  packed_weight.scalar_type() == torch::kUInt8,
              "signed W4A8 input must be int8 and packed weight uint8");
  TORCH_CHECK(input_scale.scalar_type() == torch::kFloat32 &&
                  weight_scale.scalar_type() == torch::kFloat32 &&
                  output.scalar_type() == torch::kBFloat16,
              "signed W4A8 scales must be float32 and output BF16");
  TORCH_CHECK(logical_k > 0 && logical_k % 64 == 0 &&
                  qinput.size(1) == logical_k &&
                  packed_weight.size(1) * 2 == logical_k,
              "invalid signed W4A8 K");
  TORCH_CHECK(input_scale.numel() == qinput.size(0) &&
                  weight_scale.numel() == packed_weight.size(0),
              "signed W4A8 scale dimensions do not match");
  TORCH_CHECK(output.dim() == 2 && output.size(0) == qinput.size(0) &&
                  output.size(1) == packed_weight.size(0),
              "signed W4A8 output shape mismatch");
  TORCH_CHECK(qinput.device() == packed_weight.device() &&
                  qinput.device() == input_scale.device() &&
                  qinput.device() == weight_scale.device() &&
                  qinput.device() == output.device(),
              "signed W4A8 tensors must share one device");
  c10::cuda::CUDAGuard guard(qinput.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  if (qinput.size(0) <= 32) {
    if (variant == 0) {
      launch_signed_scaled<Small>(qinput, input_scale, packed_weight,
                                  weight_scale, output, logical_k, stream);
    } else if (variant == 1) {
      launch_signed_scaled<SmallK128>(qinput, input_scale, packed_weight,
                                      weight_scale, output, logical_k, stream);
    } else if (variant == 2) {
      launch_signed_scaled<SmallM16K128>(qinput, input_scale, packed_weight,
                                         weight_scale, output, logical_k, stream);
    } else if (variant == 3) {
      launch_signed_scaled<SmallM16N64K128>(
          qinput, input_scale, packed_weight,
          weight_scale, output, logical_k, stream);
    } else {
      TORCH_CHECK(false, "unknown small-M signed W4A8 variant: ", variant);
    }
  } else {
    if (variant == 0) {
      launch_signed_scaled<Large>(qinput, input_scale, packed_weight,
                                  weight_scale, output, logical_k, stream);
    } else if (variant == 1) {
      launch_signed_scaled<LargeStage3>(
          qinput, input_scale, packed_weight, weight_scale,
          output, logical_k, stream);
    } else if (variant == 2) {
      launch_signed_scaled<LargeN256Stage3>(
          qinput, input_scale, packed_weight, weight_scale,
          output, logical_k, stream);
    } else if (variant == 3) {
      launch_signed_scaled<LargeN64Stage4>(
          qinput, input_scale, packed_weight, weight_scale,
          output, logical_k, stream);
    } else if (variant == 4) {
      launch_signed_scaled<LargeN64Stage3>(
          qinput, input_scale, packed_weight, weight_scale,
          output, logical_k, stream);
    } else if (variant == 5) {
      launch_signed_scaled<LargeK128Stage3>(
          qinput, input_scale, packed_weight, weight_scale,
          output, logical_k, stream);
    } else if (variant == 7) {
      launch_signed_scaled<LargeM64N128Stage3>(
          qinput, input_scale, packed_weight, weight_scale,
          output, logical_k, stream);
    } else if (variant == 9) {
      launch_signed_scaled<LargeStage5>(
          qinput, input_scale, packed_weight, weight_scale,
          output, logical_k, stream);
    } else if (variant == 10) {
      launch_signed_scaled<LargeWarpN32Stage3>(
          qinput, input_scale, packed_weight, weight_scale,
          output, logical_k, stream);
    } else if (variant == 11) {
      launch_signed_scaled<LargeWarpM32Stage3>(
          qinput, input_scale, packed_weight, weight_scale,
          output, logical_k, stream);
    } else if (variant == 12) {
      launch_signed_scaled<LargeN256WarpN128Stage3>(
          qinput, input_scale, packed_weight, weight_scale,
          output, logical_k, stream);
    } else if (variant == 13) {
      launch_signed_scaled<LargeM64N128WarpM64Stage3>(
          qinput, input_scale, packed_weight, weight_scale,
          output, logical_k, stream);
    } else if (variant == 14) {
      launch_signed_scaled<LargeM64N128Warp32Stage3>(
          qinput, input_scale, packed_weight, weight_scale,
          output, logical_k, stream);
    } else if (variant == 15) {
      launch_signed_scaled<LargeM64N64Warp32Stage3>(
          qinput, input_scale, packed_weight, weight_scale,
          output, logical_k, stream);
    } else if (variant == 16) {
      launch_signed_scaled<LargeN256Warp64Stage3>(
          qinput, input_scale, packed_weight, weight_scale,
          output, logical_k, stream);
    } else if (variant == 17) {
      launch_signed_scaled<LargeN256Warp64Stage4>(
          qinput, input_scale, packed_weight, weight_scale,
          output, logical_k, stream);
    } else if (variant == 18) {
      launch_signed_scaled<LargeN64WarpN32Stage3>(
          qinput, input_scale, packed_weight, weight_scale,
          output, logical_k, stream);
    } else if (variant == 19) {
      // Fixed pi0.5 GateUp: the main region is exactly M512 and the M32 tail
      // no longer occupies a half-empty M64 CTA row.
      launch_signed_scaled_m544_split<
          LargeM64N128WarpM64Stage3, Small>(
          qinput, input_scale, packed_weight, weight_scale,
          output, logical_k, stream);
    } else if (variant == 20) {
      // Fixed pi0.5 QKV: the accepted M128 main tile handles exactly M512,
      // followed by one exact M32 tail.
      launch_signed_scaled_m544_split<
          LargeWarpN32Stage3, Small>(
          qinput, input_scale, packed_weight, weight_scale,
          output, logical_k, stream);
    } else if (variant == 21) {
      launch_signed_scaled<LargeM256N128WarpM64Stage3>(
          qinput, input_scale, packed_weight, weight_scale,
          output, logical_k, stream);
    } else if (variant == 22) {
      launch_signed_scaled_m544_split<
          LargeM256N128WarpM64Stage3, Small>(
          qinput, input_scale, packed_weight, weight_scale,
          output, logical_k, stream);
    } else if (variant == 23) {
      // Exact pi0.5 GateUp: four M128 tiles cover the first 512 rows and one
      // M32 tile covers the tail.  Unlike variant 19 this cuts the number of
      // weight-consuming M partitions from nine to five; unlike a padded
      // M128 launch it never computes the 96 nonexistent tail rows.
      launch_signed_scaled_m544_split<
          LargeStage5, Small>(
          qinput, input_scale, packed_weight, weight_scale,
          output, logical_k, stream);
    } else if (variant == 24) {
      launch_signed_scaled<LargeM64N128WarpM64N32Stage3>(
          qinput, input_scale, packed_weight, weight_scale,
          output, logical_k, stream);
    } else if (variant == 25) {
      // GateUp-only attribution candidate: identical M64xN128xK64 CUTLASS
      // schedule with the specialized signed INT4 expansion.
      launch_signed_scaled<FastExpandLargeM64N128WarpM64Stage3>(
          qinput, input_scale, packed_weight, weight_scale,
          output, logical_k, stream);
    } else if (variant == 26) {
      // Exact A8xW4 experiment without materializing W8 weights.  Split every
      // signed INT8 activation into an unsigned low nibble plus sixteen times
      // a signed high nibble, then accumulate one U4xS4 and one S4xS4 K64
      // tensor-core product into the same INT32 output.
      TORCH_CHECK(
          qinput.size(0) == 544 && logical_k == 2048 &&
              packed_weight.size(0) == 32768,
          "dual-plane variant 26 is specialized for pi0.5 prefix GateUp");
      launch_signed_scaled<DualPlaneLargeM64N128WarpM64Stage3>(
          qinput, input_scale, packed_weight, weight_scale,
          output, logical_k, stream);
    } else if (variant == 27) {
      // Production GateUp tile with one extra asynchronous pipeline stage.
      launch_signed_scaled<LargeM64N128WarpM64Stage4>(
          qinput, input_scale, packed_weight, weight_scale,
          output, logical_k, stream);
    } else if (variant == 28) {
      // Production GateUp tile with two extra asynchronous pipeline stages.
      launch_signed_scaled<LargeM64N128WarpM64Stage5>(
          qinput, input_scale, packed_weight, weight_scale,
          output, logical_k, stream);
    } else if (variant == 29) {
      // Preserve the production K32 shared-memory iterator and pair adjacent
      // fragments in registers before native K64 dual-plane MMA.  This is the
      // exact-layout successor to the rejected variant 26 experiment.
      TORCH_CHECK(
          qinput.size(0) == 544 && logical_k == 2048 &&
              packed_weight.size(0) == 32768,
          "paired dual-plane variant 29 is specialized for pi0.5 prefix GateUp");
      launch_signed_scaled<PairedDualPlaneLargeM64N128WarpM64Stage3>(
          qinput, input_scale, packed_weight, weight_scale,
          output, logical_k, stream);
    } else if (variant == 30) {
      TORCH_CHECK(
          qinput.size(0) == 544 && logical_k == 2048 &&
              packed_weight.size(0) == 32768,
          "one-warp N64 variant 30 is specialized for pi0.5 prefix GateUp");
      launch_signed_scaled<LargeM64N64WarpM64Stage3>(
          qinput, input_scale, packed_weight, weight_scale,
          output, logical_k, stream);
    } else if (variant == 31) {
      TORCH_CHECK(
          qinput.size(0) == 544 && logical_k == 2048 &&
              packed_weight.size(0) == 32768,
          "CTA-shared W4 expansion variant 31 is specialized for pi0.5 Prefix GateUp");
      launch_signed_scaled<SharedExpandLargeM128N128WarpM64>(
          qinput, input_scale, packed_weight, weight_scale,
          output, logical_k, stream);
    } else if (variant == 32) {
      TORCH_CHECK(
          qinput.size(0) == 544 && logical_k == 2048 &&
              packed_weight.size(0) == 32768,
          "M128xN64 CTA-shared W4 expansion variant 32 is specialized for pi0.5 Prefix GateUp");
      launch_signed_scaled<SharedExpandLargeM128N64WarpM64N32>(
          qinput, input_scale, packed_weight, weight_scale,
          output, logical_k, stream);
    } else if (variant == 33) {
      TORCH_CHECK(
          qinput.size(0) == 544 && logical_k == 2048 &&
              packed_weight.size(0) == 32768,
          "async CTA-shared W4 expansion variant 33 is specialized for pi0.5 Prefix GateUp");
      launch_signed_scaled<AsyncSharedExpandLargeM128N128WarpM64>(
          qinput, input_scale, packed_weight, weight_scale,
          output, logical_k, stream);
    } else if (variant == 34) {
      TORCH_CHECK(
          qinput.size(0) == 544 && logical_k == 2048 &&
              packed_weight.size(0) == 32768,
          "M256 async CTA-shared W4 expansion variant 34 is specialized for pi0.5 Prefix GateUp");
      launch_signed_scaled_m544_split<
          AsyncSharedExpandLargeM256N128WarpM64, SmallK128>(
          qinput, input_scale, packed_weight, weight_scale,
          output, logical_k, stream);
    } else if (variant == 48) {
      TORCH_CHECK(
          qinput.size(0) == 544 && logical_k == 2048 &&
              packed_weight.size(0) == 32768,
          "vector-unpack M256 variant 48 is specialized for pi0.5 Prefix GateUp");
      launch_signed_scaled_m544_split<
          AsyncVectorExpandLargeM256N128WarpM64, SmallK128>(
          qinput, input_scale, packed_weight, weight_scale,
          output, logical_k, stream);
    } else if (variant == 49) {
      TORCH_CHECK(
          qinput.size(0) == 544 && logical_k == 2048 &&
              packed_weight.size(0) == 32768,
          "byte-SIMD M256 variant 49 is specialized for pi0.5 Prefix GateUp");
      launch_signed_scaled_m544_split<
          AsyncByteSimdExpandLargeM256N128WarpM64, SmallK128>(
          qinput, input_scale, packed_weight, weight_scale,
          output, logical_k, stream);
    } else if (variant == 50) {
      TORCH_CHECK(
          qinput.size(0) == 544 && logical_k == 2048 &&
              packed_weight.size(0) == 32768,
          "vector-unpack stage-4 M256 variant 50 is specialized for pi0.5 Prefix GateUp");
      launch_signed_scaled_m544_split<
          AsyncVectorExpandLargeM256N128WarpM64Stage4, SmallK128>(
          qinput, input_scale, packed_weight, weight_scale,
          output, logical_k, stream);
    } else if (variant == 52) {
      TORCH_CHECK(
          qinput.size(0) == 544 && logical_k == 2048 &&
              packed_weight.size(0) == 32768,
          "no-zfill vector M256 variant 52 is specialized for pi0.5 Prefix GateUp");
      launch_signed_scaled_m544_split<
          AsyncVectorExpandLargeM256N128WarpM64NoZfill, SmallK128>(
          qinput, input_scale, packed_weight, weight_scale,
          output, logical_k, stream);
    } else if (variant == 54) {
      TORCH_CHECK(
          qinput.size(0) == 544 && logical_k == 2048 &&
              packed_weight.size(0) == 32768,
          "no-zfill M512xN64 stage-3 variant 54 is specialized for pi0.5 Prefix GateUp");
      launch_signed_scaled_m544_split<
          AsyncVectorExpandLargeM512N64WarpM64NoZfillStage3, SmallK128>(
          qinput, input_scale, packed_weight, weight_scale,
          output, logical_k, stream);
    } else if (variant == 39) {
      TORCH_CHECK(
          qinput.size(0) == 544 && logical_k == 2048 &&
              packed_weight.size(0) == 32768,
          "M256 stage-4 async CTA-shared W4 expansion variant 39 is specialized for pi0.5 Prefix GateUp");
      launch_signed_scaled_m544_split<
          AsyncSharedExpandLargeM256N128WarpM64Stage4, SmallK128>(
          qinput, input_scale, packed_weight, weight_scale,
          output, logical_k, stream);
    } else if (variant == 40) {
      launch_signed_scaled_m544_split<
          AsyncSharedExpandLargeM256N128WarpM64, Small>(
          qinput, input_scale, packed_weight, weight_scale,
          output, logical_k, stream);
    } else if (variant == 42) {
      launch_signed_scaled_m544_split<
          AsyncSharedExpandLargeM256N128WarpM64, SmallK128Stage4>(
          qinput, input_scale, packed_weight, weight_scale,
          output, logical_k, stream);
    } else if (variant == 43) {
      launch_signed_scaled_m544_split<
          AsyncSharedExpandLargeM256N128WarpM64, SmallN64K128Stage3>(
          qinput, input_scale, packed_weight, weight_scale,
          output, logical_k, stream);
    } else if (variant == 44) {
      launch_signed_scaled_m544_split<
          AsyncSharedExpandLargeM256N128WarpM64, SmallN256K128Stage3>(
          qinput, input_scale, packed_weight, weight_scale,
          output, logical_k, stream);
    } else if (variant == 45) {
      // Main half of the exact M544 Prefix GateUp parallel-tail schedule.
      // Python submits the independent final 32 rows on a side stream.  This
      // entry therefore consumes exactly the first 512 rows and preserves the
      // accepted variant-34 M256 mainloop and reduction order byte-for-byte.
      TORCH_CHECK(
          qinput.size(0) == 512 && logical_k == 2048 &&
              packed_weight.size(0) == 32768,
          "parallel-tail GateUp main variant 45 requires M512/N32768/K2048");
      launch_signed_scaled<AsyncSharedExpandLargeM256N128WarpM64>(
          qinput, input_scale, packed_weight, weight_scale,
          output, logical_k, stream);
    } else if (variant == 46) {
      TORCH_CHECK(
          qinput.size(0) == 544 && logical_k == 2048 &&
              packed_weight.size(0) == 32768,
          "M256/16-warp GateUp variant 46 requires M544/N32768/K2048");
      launch_signed_scaled_m544_split<
          AsyncSharedExpandLargeM256N128WarpM32, SmallK128>(
          qinput, input_scale, packed_weight, weight_scale,
          output, logical_k, stream);
    } else if (variant == 47) {
      TORCH_CHECK(
          qinput.size(0) == 544 && logical_k == 2048 &&
              packed_weight.size(0) == 32768,
          "M192/12-warp GateUp variant 47 requires M544/N32768/K2048");
      launch_signed_scaled<AsyncSharedExpandLargeM192N128WarpM32>(
          qinput, input_scale, packed_weight, weight_scale,
          output, logical_k, stream);
    } else if (variant == 36) {
      TORCH_CHECK(
          qinput.size(0) == 544 && logical_k == 2048 &&
              packed_weight.size(0) == 32768,
          "four-stage async CTA-shared W4 expansion variant 36 is specialized for pi0.5 Prefix GateUp");
      launch_signed_scaled<AsyncSharedExpandLargeM128N128WarpM64Stage4>(
          qinput, input_scale, packed_weight, weight_scale,
          output, logical_k, stream);
    } else if (variant == 37) {
      TORCH_CHECK(
          qinput.size(0) == 544 && logical_k == 2048 &&
              packed_weight.size(0) == 32768,
          "M128xN256 async CTA-shared W4 expansion variant 37 is specialized for pi0.5 Prefix GateUp");
      launch_signed_scaled<AsyncSharedExpandLargeM128N256WarpM64>(
          qinput, input_scale, packed_weight, weight_scale,
          output, logical_k, stream);
    } else {
      TORCH_CHECK(false, "unknown large-M signed W4A8 variant: ", variant);
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void cutlass_w4a8_signed_scaled_out_cuda(
    torch::Tensor qinput, torch::Tensor input_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor output, std::int64_t logical_k) {
  // Frozen pi0.5-LIBERO shape tournament (50 warmups, 500 interleaved
  // repetitions on an uncontended A100) selected the K=128 pipeline for all
  // small-M flow projections.  For the large-M prefix it only wins on the
  // very wide fused Gate/Up projection; the K=64/stage-4 pipeline remains
  // faster for Down/QKV/O.  This is a constant-time shape dispatch: it does
  // not search, repack, allocate, or create a second weight layout at runtime.
  std::int64_t variant = 0;
  if (qinput.size(0) <= 32) {
    // The M=16 tile avoids wasting 22 of 32 rows on pi0.5's M=10 flow.
    // Wide GateUp uses N128 (variant 2); QKV/O/Down use N64 (variant 3).
    variant = (packed_weight.size(0) == 8192 && logical_k == 1024) ? 2 : 3;
  } else if (qinput.size(0) == 544 && packed_weight.size(0) == 32768 &&
             logical_k == 2048) {
    // Exact compact LIBERO prefix GateUp: the M64xN128 two-warp CTA wins the
    // clean M544-v2 tournament while consuming the same canonical W4
    // bitstream.
    variant = 13;
  } else if (qinput.size(0) == 544 && packed_weight.size(0) == 2560 &&
             logical_k == 2048) {
    // Exact compact LIBERO prefix QKV: the 64x32 warp tile wins at M544.
    variant = 10;
  } else if (qinput.size(0) == 968 && packed_weight.size(0) == 32768 &&
             logical_k == 2048) {
    variant = 1;
  } else if (qinput.size(0) == 968) {
    variant = 2;
  }
  cutlass_w4a8_signed_scaled_variant_out_cuda(
      qinput, input_scale, packed_weight, weight_scale,
      output, logical_k, variant);
}

void cutlass_w8a8_signed_scaled_oracle_out_cuda(
    torch::Tensor qinput, torch::Tensor input_scale,
    torch::Tensor weight, torch::Tensor weight_scale,
    torch::Tensor output, std::int64_t variant) {
  TORCH_CHECK(
      qinput.is_cuda() && input_scale.is_cuda() && weight.is_cuda() &&
          weight_scale.is_cuda() && output.is_cuda(),
      "diagnostic W8A8 tensors must be CUDA");
  TORCH_CHECK(
      qinput.is_contiguous() && input_scale.is_contiguous() &&
          weight.is_contiguous() && weight_scale.is_contiguous() &&
          output.is_contiguous(),
      "diagnostic W8A8 tensors must be contiguous");
  TORCH_CHECK(
      qinput.scalar_type() == torch::kInt8 &&
          weight.scalar_type() == torch::kInt8 &&
          input_scale.scalar_type() == torch::kFloat32 &&
          weight_scale.scalar_type() == torch::kFloat32 &&
          output.scalar_type() == torch::kBFloat16,
      "invalid diagnostic W8A8 dtypes");
  TORCH_CHECK(
      qinput.dim() == 2 && weight.dim() == 2 && output.dim() == 2 &&
          qinput.size(0) == output.size(0) &&
          qinput.size(1) == weight.size(1) &&
          weight.size(0) == output.size(1) &&
          input_scale.numel() == qinput.size(0) &&
          weight_scale.numel() == weight.size(0),
      "invalid diagnostic W8A8 dimensions");
  TORCH_CHECK(
      qinput.size(0) == 544 && qinput.size(1) % 128 == 0 &&
          weight.size(0) % 128 == 0,
      "diagnostic W8A8 oracle supports fixed Prefix M544 shapes with "
      "K/N divisible by 128");
  TORCH_CHECK(
      qinput.device() == input_scale.device() &&
          qinput.device() == weight.device() &&
          qinput.device() == weight_scale.device() &&
          qinput.device() == output.device(),
      "diagnostic W8A8 tensors must share one device");
  c10::cuda::CUDAGuard guard(qinput.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  if (variant == 0) {
    launch_w8_signed_scaled<W8LargeM64N128WarpM64Stage3>(
        qinput, input_scale, weight, weight_scale, output, stream);
  } else if (variant == 1) {
    launch_w8_signed_scaled<W8LargeM64N128WarpM64Stage2>(
        qinput, input_scale, weight, weight_scale, output, stream);
  } else if (variant == 2) {
    launch_w8_signed_scaled<W8LargeM64N128WarpM64Stage4>(
        qinput, input_scale, weight, weight_scale, output, stream);
  } else if (variant == 3) {
    launch_w8_signed_scaled<W8LargeM64N128WarpM64Stage5>(
        qinput, input_scale, weight, weight_scale, output, stream);
  } else if (variant == 4) {
    launch_w8_signed_scaled<W8LargeM128N128WarpM64Stage2>(
        qinput, input_scale, weight, weight_scale, output, stream);
  } else if (variant == 5) {
    launch_w8_signed_scaled<W8LargeM128N128WarpM64Stage3>(
        qinput, input_scale, weight, weight_scale, output, stream);
  } else if (variant == 6) {
    launch_w8_signed_scaled<W8LargeM128N128WarpM64Stage4>(
        qinput, input_scale, weight, weight_scale, output, stream);
  } else if (variant == 7) {
    launch_w8_signed_scaled<W8LargeM64N256WarpM64Stage3>(
        qinput, input_scale, weight, weight_scale, output, stream);
  } else if (variant == 8) {
    launch_w8_signed_scaled<W8LargeM128N64WarpM64N32Stage3>(
        qinput, input_scale, weight, weight_scale, output, stream);
  } else if (variant == 9) {
    launch_w8_signed_scaled<W8LargeM64N64WarpM64Stage3>(
        qinput, input_scale, weight, weight_scale, output, stream);
  } else if (variant == 10) {
    launch_w8_signed_scaled<W8LargeM64N256WarpM64Stage2>(
        qinput, input_scale, weight, weight_scale, output, stream);
  } else if (variant == 11) {
    launch_w8_signed_scaled<W8LargeM64N256WarpM64Stage4>(
        qinput, input_scale, weight, weight_scale, output, stream);
  } else if (variant == 12) {
    launch_w8_signed_scaled<W8LargeM64N256WarpN128Stage3>(
        qinput, input_scale, weight, weight_scale, output, stream);
  } else if (variant == 13) {
    launch_w8_signed_scaled<W8LargeM64N256WarpN32Stage3>(
        qinput, input_scale, weight, weight_scale, output, stream);
  } else if (variant == 14) {
    launch_w8_signed_scaled<W8LargeM128N256WarpN64Stage2>(
        qinput, input_scale, weight, weight_scale, output, stream);
  } else if (variant == 15) {
    launch_w8_signed_scaled<W8LargeM128N256WarpN128Stage2>(
        qinput, input_scale, weight, weight_scale, output, stream);
  } else if (variant == 16) {
    launch_w8_signed_scaled<W8LargeM64N128K128WarpM64Stage2>(
        qinput, input_scale, weight, weight_scale, output, stream);
  } else {
    TORCH_CHECK(false, "unknown diagnostic W8A8 variant: ", variant);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

#if 0  // Retained as a rejected layout experiment; see compile audit.
void cutlass_congruous_w4a8_signed_scaled_out_cuda(
    torch::Tensor qinput, torch::Tensor input_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor output, std::int64_t logical_k) {
  TORCH_CHECK(qinput.is_cuda() && input_scale.is_cuda() &&
                  packed_weight.is_cuda() && weight_scale.is_cuda() && output.is_cuda(),
              "congruous W4A8 tensors must be CUDA");
  TORCH_CHECK(qinput.is_contiguous() && input_scale.is_contiguous() &&
                  packed_weight.is_contiguous() && weight_scale.is_contiguous() &&
                  output.is_contiguous(),
              "congruous W4A8 tensors must be contiguous");
  TORCH_CHECK(qinput.scalar_type() == torch::kInt8 &&
                  packed_weight.scalar_type() == torch::kUInt8 &&
                  input_scale.scalar_type() == torch::kFloat32 &&
                  weight_scale.scalar_type() == torch::kFloat32 &&
                  output.scalar_type() == torch::kBFloat16,
              "invalid congruous W4A8 dtypes");
  TORCH_CHECK(logical_k > 0 && logical_k % 256 == 0 &&
                  qinput.size(1) == logical_k &&
                  packed_weight.size(1) * 2 == logical_k,
              "invalid congruous W4A8 K");
  TORCH_CHECK(input_scale.numel() == qinput.size(0) &&
                  weight_scale.numel() == packed_weight.size(0) &&
                  output.size(0) == qinput.size(0) &&
                  output.size(1) == packed_weight.size(0),
              "congruous W4A8 shape mismatch");
  c10::cuda::CUDAGuard guard(qinput.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  if (qinput.size(0) <= 32) {
    launch_signed_scaled<CongruousSmall>(
        qinput, input_scale, packed_weight, weight_scale,
        output, logical_k, stream);
  } else {
    launch_signed_scaled<CongruousLarge>(
        qinput, input_scale, packed_weight, weight_scale,
        output, logical_k, stream);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
#endif

void cutlass_w4a8_signed_scaled_residual_variant_out_cuda(
    torch::Tensor qinput, torch::Tensor input_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor residual, torch::Tensor output, std::int64_t logical_k,
    std::int64_t variant) {
  TORCH_CHECK(qinput.is_cuda() && input_scale.is_cuda() &&
                  packed_weight.is_cuda() && weight_scale.is_cuda() &&
                  residual.is_cuda() && output.is_cuda(),
              "signed residual W4A8 tensors must be CUDA");
  TORCH_CHECK(qinput.is_contiguous() && input_scale.is_contiguous() &&
                  packed_weight.is_contiguous() && weight_scale.is_contiguous() &&
                  residual.is_contiguous() && output.is_contiguous(),
              "signed residual W4A8 tensors must be contiguous");
  TORCH_CHECK(qinput.scalar_type() == torch::kInt8 &&
                  packed_weight.scalar_type() == torch::kUInt8 &&
                  input_scale.scalar_type() == torch::kFloat32 &&
                  weight_scale.scalar_type() == torch::kFloat32 &&
                  residual.scalar_type() == torch::kBFloat16 &&
                  output.scalar_type() == torch::kBFloat16,
              "invalid signed residual W4A8 dtypes");
  TORCH_CHECK(logical_k > 0 && logical_k % 64 == 0 &&
                  qinput.size(1) == logical_k &&
                  packed_weight.size(1) * 2 == logical_k,
              "invalid signed residual W4A8 K");
  TORCH_CHECK(input_scale.numel() == qinput.size(0) &&
                  weight_scale.numel() == packed_weight.size(0),
              "signed residual W4A8 scale dimensions do not match");
  TORCH_CHECK(residual.dim() == 2 && output.dim() == 2 &&
                  residual.sizes() == output.sizes() &&
                  output.size(0) == qinput.size(0) &&
                  output.size(1) == packed_weight.size(0),
              "signed residual W4A8 output shape mismatch");
  TORCH_CHECK(qinput.device() == input_scale.device() &&
                  qinput.device() == packed_weight.device() &&
                  qinput.device() == weight_scale.device() &&
                  qinput.device() == residual.device() &&
                  qinput.device() == output.device(),
              "signed residual W4A8 tensors must share one device");
  c10::cuda::CUDAGuard guard(qinput.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  if (qinput.size(0) <= 32) {
    TORCH_CHECK(variant == 0,
                "small-M residual only supports diagnostic variant 0");
    launch_signed_scaled_residual<SmallM16N64K128Residual>(
        qinput, input_scale, packed_weight, weight_scale,
        residual, output, logical_k, stream);
  } else {
    if (variant == 0) {
      launch_signed_scaled_residual<LargeResidual>(
          qinput, input_scale, packed_weight, weight_scale,
          residual, output, logical_k, stream);
    } else if (variant == 1) {
      launch_signed_scaled_residual<LargeStage3Residual>(
          qinput, input_scale, packed_weight, weight_scale,
          residual, output, logical_k, stream);
    } else if (variant == 2) {
      launch_signed_scaled_residual<LargeN256Stage3Residual>(
          qinput, input_scale, packed_weight, weight_scale,
          residual, output, logical_k, stream);
    } else if (variant == 3) {
      launch_signed_scaled_residual<LargeN64Stage4Residual>(
          qinput, input_scale, packed_weight, weight_scale,
          residual, output, logical_k, stream);
    } else if (variant == 4) {
      launch_signed_scaled_residual<LargeN64Stage3Residual>(
          qinput, input_scale, packed_weight, weight_scale,
          residual, output, logical_k, stream);
    } else if (variant == 5) {
      launch_signed_scaled_residual<LargeK128Stage3Residual>(
          qinput, input_scale, packed_weight, weight_scale,
          residual, output, logical_k, stream);
    } else if (variant == 7) {
      launch_signed_scaled_residual<LargeM64N128Stage3Residual>(
          qinput, input_scale, packed_weight, weight_scale,
          residual, output, logical_k, stream);
    } else if (variant == 9) {
      launch_signed_scaled_residual<LargeStage5Residual>(
          qinput, input_scale, packed_weight, weight_scale,
          residual, output, logical_k, stream);
    } else if (variant == 10) {
      launch_signed_scaled_residual<LargeWarpN32Stage3Residual>(
          qinput, input_scale, packed_weight, weight_scale,
          residual, output, logical_k, stream);
    } else if (variant == 11) {
      launch_signed_scaled_residual<LargeWarpM32Stage3Residual>(
          qinput, input_scale, packed_weight, weight_scale,
          residual, output, logical_k, stream);
    } else if (variant == 12) {
      // Fixed pi0.5 O/Down: exact M512 main region plus an M32 K128 tail.
      launch_signed_scaled_residual_m544_split<
          LargeK128Stage3Residual, SmallK128Residual>(
          qinput, input_scale, packed_weight, weight_scale,
          residual, output, logical_k, stream);
    } else if (variant == 13) {
      // Long-K pi0.5 Down candidate: retain the accepted K128 tile while
      // increasing asynchronous lookahead by one stage.
      launch_signed_scaled_residual<LargeK128Stage4Residual>(
          qinput, input_scale, packed_weight, weight_scale,
          residual, output, logical_k, stream);
    } else if (variant == 14) {
      // Long-K pi0.5 Down candidate with two additional lookahead stages.
      launch_signed_scaled_residual<LargeK128Stage5Residual>(
          qinput, input_scale, packed_weight, weight_scale,
          residual, output, logical_k, stream);
    } else if (variant == 15) {
      TORCH_CHECK(
          qinput.size(0) == 544 && packed_weight.size(0) == 2048 &&
              (logical_k == 2048 || logical_k == 16384),
          "paired dual-plane residual variant 15 only supports fixed "
          "pi0.5 M544 O/Down projections");
      launch_signed_scaled_residual<
          PairedDualPlaneLargeK128Stage3Residual>(
          qinput, input_scale, packed_weight, weight_scale,
          residual, output, logical_k, stream);
    } else {
      TORCH_CHECK(false, "unknown large-M residual W4A8 variant: ", variant);
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void cutlass_w4a8_signed_scaled_residual_out_cuda(
    torch::Tensor qinput, torch::Tensor input_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor residual, torch::Tensor output, std::int64_t logical_k) {
  // The legacy M968 graph keeps N256/stage-3 because it wins at full-model
  // level.  Exact M544 prefix profiling and a 50-warmup/500-repeat tournament
  // select the 64x32 warp tile instead.  Small-M flow remains unchanged.
  const std::int64_t variant =
      qinput.size(0) <= 32 ? 0 : (qinput.size(0) == 544 ? 5 : 2);
  cutlass_w4a8_signed_scaled_residual_variant_out_cuda(
      qinput, input_scale, packed_weight, weight_scale,
      residual, output, logical_k, variant);
}

void cutlass_w4a8_signed_scaled_gated_residual_variant_out_cuda(
    torch::Tensor qinput, torch::Tensor input_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor gate, torch::Tensor residual,
    torch::Tensor output, std::int64_t logical_k, std::int64_t variant) {
  TORCH_CHECK(qinput.is_cuda() && input_scale.is_cuda() &&
                  packed_weight.is_cuda() && weight_scale.is_cuda() &&
                  gate.is_cuda() && residual.is_cuda() && output.is_cuda(),
              "signed gated-residual W4A8 tensors must be CUDA");
  TORCH_CHECK(qinput.is_contiguous() && input_scale.is_contiguous() &&
                  packed_weight.is_contiguous() && weight_scale.is_contiguous() &&
                  gate.is_contiguous() && residual.is_contiguous() &&
                  output.is_contiguous(),
              "signed gated-residual W4A8 tensors must be contiguous");
  TORCH_CHECK(qinput.scalar_type() == torch::kInt8 &&
                  packed_weight.scalar_type() == torch::kUInt8 &&
                  input_scale.scalar_type() == torch::kFloat32 &&
                  weight_scale.scalar_type() == torch::kFloat32 &&
                  gate.scalar_type() == torch::kBFloat16 &&
                  residual.scalar_type() == torch::kBFloat16 &&
                  output.scalar_type() == torch::kBFloat16,
              "invalid signed gated-residual W4A8 dtypes");
  TORCH_CHECK(qinput.size(0) <= 32,
              "signed gated-residual W4A8 is specialized for flow M<=32");
  TORCH_CHECK(logical_k > 0 && logical_k % 64 == 0 &&
                  qinput.size(1) == logical_k &&
                  packed_weight.size(1) * 2 == logical_k,
              "invalid signed gated-residual W4A8 K");
  TORCH_CHECK(input_scale.numel() == qinput.size(0) &&
                  weight_scale.numel() == packed_weight.size(0) &&
                  gate.dim() == 1 && gate.numel() == packed_weight.size(0),
              "signed gated-residual W4A8 scale/gate shape mismatch");
  TORCH_CHECK(residual.dim() == 2 && output.dim() == 2 &&
                  residual.sizes() == output.sizes() &&
                  output.size(0) == qinput.size(0) &&
                  output.size(1) == packed_weight.size(0),
              "signed gated-residual W4A8 output shape mismatch");
  TORCH_CHECK(qinput.device() == input_scale.device() &&
                  qinput.device() == packed_weight.device() &&
                  qinput.device() == weight_scale.device() &&
                  qinput.device() == gate.device() &&
                  qinput.device() == residual.device() &&
                  qinput.device() == output.device(),
              "signed gated-residual W4A8 tensors must share one device");
  c10::cuda::CUDAGuard guard(qinput.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  if (variant == 0) {
    launch_signed_scaled_gated_residual<SmallM16N64K128GatedResidual>(
        qinput, input_scale, packed_weight, weight_scale,
        gate, residual, output, logical_k, stream);
  } else if (variant == 1) {
    launch_signed_scaled_gated_residual<SmallK128GatedResidual>(
        qinput, input_scale, packed_weight, weight_scale,
        gate, residual, output, logical_k, stream);
  } else {
    TORCH_CHECK(false, "unknown gated-residual W4A8 variant: ", variant);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void cutlass_w4a8_signed_scaled_gated_residual_out_cuda(
    torch::Tensor qinput, torch::Tensor input_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor gate, torch::Tensor residual,
    torch::Tensor output, std::int64_t logical_k) {
  cutlass_w4a8_signed_scaled_gated_residual_variant_out_cuda(
      qinput, input_scale, packed_weight, weight_scale,
      gate, residual, output, logical_k, 0);
}
