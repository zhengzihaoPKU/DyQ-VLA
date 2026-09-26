 
 

#pragma once

#include "cutlass/cutlass.h"
#include "cutlass/array.h"
#include "cutlass/platform/platform.h"

#include "cutlass/numeric_conversion.h"
#include "cutlass/numeric_types.h"
#include "cutlass/matrix_shape.h"

#include "cutlass/arch/memory_sm75.h"
#include "cutlass/arch/mma_sm75.h"
#include "cutlass/arch/mma_sm80.h"

#include "cutlass/gemm/gemm.h"
#include "cutlass/gemm/warp/mma.h"

#include "cutlass/gemm/warp/mma_tensor_op_policy.h"
#include "cutlass/gemm/warp/mma_tensor_op.h"
#include "cutlass/gemm/warp/mma_tensor_op_tile_iterator.h"
#include "cutlass/gemm/warp/mma_tensor_op_tile_iterator_sm80.h"

 

namespace cutlass {
namespace gemm {
namespace warp {

 

 
template <
   
  typename Shape_,
   
  typename ElementA_,
   
  typename LayoutA_,
   
  typename ElementB_,
   
  typename LayoutB_,
   
  typename ElementC_,
   
  typename LayoutC_,
   
  typename Policy_,
   
  bool ReduceKForA_,
   
  int PartitionsK_ = 1,
   
   
  bool AccumulatorsInRowMajor = false,
   
  typename Enable = bool
>
class MmaWithReductionTensorOp {
public:
   
  using Shape = Shape_;

   
  using ElementA = ElementA_;

   
  using LayoutA = LayoutA_;

   
  using ElementB = ElementB_;

   
  using LayoutB = LayoutB_;

   
  using ElementC = ElementC_;

   
  using LayoutC = LayoutC_;

   
  using Policy = Policy_;

   
  using ArchMmaOperator = typename Policy::Operator;

   
  using MathOperator = typename ArchMmaOperator::Operator;

   
  using ArchTag = typename ArchMmaOperator::ArchTag;

   
  using OperatorClass = arch::OpClassTensorOp;

   
  using InstructionShape = typename ArchMmaOperator::Shape;

   
  static ComplexTransform const kTransformA = ComplexTransform::kNone;

   
  static ComplexTransform const kTransformB = ComplexTransform::kNone;

   
  static int const kThreadCount = 32;

   
  static int const kPartitionsK = PartitionsK_;

  static bool const kReduceKForA = ReduceKForA_;

  static_assert(platform::is_same<ElementA, cutlass::half_t>::value ||
                platform::is_same<ElementA, cutlass::bfloat16_t>::value,
                "ElementA needs to be fp16 or bf16.");

  static_assert(platform::is_same<ElementB, cutlass::half_t>::value ||
                platform::is_same<ElementB, cutlass::bfloat16_t>::value,
                "ElementB needs to be fp16 or bf16.");

  static_assert(platform::is_same<InstructionShape,
                                  cutlass::gemm::GemmShape<16, 8, 16>>::value,
                "Only supports 16x8x16 tensor core instruction.");

  static_assert(!AccumulatorsInRowMajor,
                "Only calls tensor core instructions in column major.");

public:

   
  using IteratorA = MmaTensorOpMultiplicandTileIterator<
     MatrixShape<Shape::kM, Shape::kK>, Operand::kA, ElementA, LayoutA,
     MatrixShape<ArchMmaOperator::Shape::kM, ArchMmaOperator::Shape::kK>,
     Policy::OpDelta::kRow, kThreadCount, kPartitionsK>;

   
  using FragmentA = typename IteratorA::Fragment;

   
  using TransformedFragmentA =
      Array<typename ArchMmaOperator::ElementA, FragmentA::kElements>;

   
  using IteratorB = MmaTensorOpMultiplicandTileIterator<
      MatrixShape<Shape::kK, Shape::kN>, Operand::kB, ElementB, LayoutB,
      MatrixShape<ArchMmaOperator::Shape::kK, ArchMmaOperator::Shape::kN>,
      Policy::OpDelta::kRow, kThreadCount, kPartitionsK>;

   
  using FragmentB = typename IteratorB::Fragment;

   
  using TransformedFragmentB =
      Array<typename ArchMmaOperator::ElementB, FragmentB::kElements>;

   
  using IteratorC = MmaTensorOpAccumulatorTileIterator<
     MatrixShape<Shape::kM, Shape::kN>, ElementC, LayoutC,
     typename ArchMmaOperator::Shape, typename Policy::OpDelta>;

   
  using FragmentC = typename IteratorC::Fragment;

   
  using MmaIterations = MatrixShape<
    (Shape::kM + ArchMmaOperator::Shape::kM - 1) / ArchMmaOperator::Shape::kM,
    (Shape::kN + ArchMmaOperator::Shape::kN - 1) / ArchMmaOperator::Shape::kN
  >;

  using FragmentReduction = Array<ElementC, kReduceKForA ? (Shape::kM / 8) : (Shape::kN / 8)>;

public:

   
  ArchMmaOperator mma;

public:

   
   
   

   
  CUTLASS_DEVICE
  MmaWithReductionTensorOp() {}

   
  CUTLASS_DEVICE
  void operator()(
    FragmentC &D,
    TransformedFragmentA const &A,
    TransformedFragmentB const &B,
    FragmentC const &C,
    FragmentReduction &gemm_k_reduction
  ) const {

    using MmaOperandA = typename ArchMmaOperator::FragmentA;
    using MmaOperandB = typename ArchMmaOperator::FragmentB;
    using MmaOperandC = typename ArchMmaOperator::FragmentC;

    D = C;

    [[maybe_unused]] MmaOperandA const *ptr_A = reinterpret_cast<MmaOperandA const *>(&A);
    [[maybe_unused]] MmaOperandB const *ptr_B = reinterpret_cast<MmaOperandB const *>(&B);
    [[maybe_unused]] MmaOperandC *ptr_D = reinterpret_cast<MmaOperandC *>(&D);

    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
      assert(0);
    #elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
       
      CUTLASS_PRAGMA_UNROLL
      for (int m = 0; m < MmaIterations::kRow; ++m) {

        CUTLASS_PRAGMA_UNROLL
        for (int n = 0; n < MmaIterations::kColumn; ++n) {

          int n_serpentine = ((m % 2) ? (MmaIterations::kColumn - 1 - n) : n);

          mma(ptr_D[m + n_serpentine * MmaIterations::kRow],
              ptr_A[m],
              ptr_B[n_serpentine],
              ptr_D[m + n_serpentine * MmaIterations::kRow]);

          if (!kReduceKForA && m == 0) {
            #if 0
            gemm_k_reduction[n_serpentine] += float(B[n_serpentine * 4]);
            gemm_k_reduction[n_serpentine] += float(B[n_serpentine * 4 + 1]);
            gemm_k_reduction[n_serpentine] += float(B[n_serpentine * 4 + 2]);
            gemm_k_reduction[n_serpentine] += float(B[n_serpentine * 4 + 3]);
            #else
            uint32_t const *tmp = reinterpret_cast<uint32_t const *>(&B);

            if (platform::is_same<ElementB, cutlass::half_t>::value) {
              asm volatile(
                "{\n\t"
                " .reg .f16 low, high;\n\t"
                " .reg .f32 tmp;\n\t"
                " mov.b32 {low, high}, %1;\n\t"
                " cvt.f32.f16 tmp, low;\n\t"
                " add.f32 %0, tmp, %0;\n\t"
                " cvt.f32.f16 tmp, high;\n\t"
                " add.f32 %0, tmp, %0;\n\t"
                " mov.b32 {low, high}, %2;\n\t"
                " cvt.f32.f16 tmp, low;\n\t"
                " add.f32 %0, tmp, %0;\n\t"
                " cvt.f32.f16 tmp, high;\n\t"
                " add.f32 %0, tmp, %0;\n\t"
                "}\n\t"
                : "+f"(gemm_k_reduction[n_serpentine])
                : "r"(tmp[n_serpentine * 2]), "r"(tmp[n_serpentine * 2 + 1]));
            } else if (platform::is_same<ElementB, cutlass::bfloat16_t>::value) {
              asm volatile(
                "{\n\t"
                " .reg .f32 tmp;\n\t"
                " shl.b32 tmp, %1, 16;\n\t"
                " add.f32 %0, tmp, %0;\n\t"
                " and.b32 tmp, %1, 0xffff0000;\n\t"
                " add.f32 %0, tmp, %0;\n\t"
                " shl.b32 tmp, %2, 16;\n\t"
                " add.f32 %0, tmp, %0;\n\t"
                " and.b32 tmp, %2, 0xffff0000;\n\t"
                " add.f32 %0, tmp, %0;\n\t"
                "}\n\t"
                : "+f"(gemm_k_reduction[n_serpentine])
              : "r"(tmp[n_serpentine * 2]), "r"(tmp[n_serpentine * 2 + 1]));
            } else {
                assert(0);
            }
            #endif
          }

          if (kReduceKForA && (n == 0)) {
            #if 0
            gemm_k_reduction[m * 2] += float(A[m * 8]);
            gemm_k_reduction[m * 2] += float(A[m * 8 + 1]);
            gemm_k_reduction[m * 2] += float(A[m * 8 + 4]);
            gemm_k_reduction[m * 2] += float(A[m * 8 + 5]);

            gemm_k_reduction[m * 2 + 1] += float(A[m * 8 + 2]);
            gemm_k_reduction[m * 2 + 1] += float(A[m * 8 + 3]);
            gemm_k_reduction[m * 2 + 1] += float(A[m * 8 + 6]);
            gemm_k_reduction[m * 2 + 1] += float(A[m * 8 + 7]);
            #else
            uint32_t const *tmp = reinterpret_cast<uint32_t const *>(&A);

            if (platform::is_same<ElementA, cutlass::half_t>::value) {
              asm volatile(
                "{\n\t"
                " .reg .f16 low, high;\n\t"
                " .reg .f32 tmp;\n\t"
                " mov.b32 {low, high}, %2;\n\t"
                " cvt.f32.f16 tmp, low;\n\t"
                " add.f32 %0, tmp, %0;\n\t"
                " cvt.f32.f16 tmp, high;\n\t"
                " add.f32 %0, tmp, %0;\n\t"
                " mov.b32 {low, high}, %3;\n\t"
                " cvt.f32.f16 tmp, low;\n\t"
                " add.f32 %1, tmp, %1;\n\t"
                " cvt.f32.f16 tmp, high;\n\t"
                " add.f32 %1, tmp, %1;\n\t"
                " mov.b32 {low, high}, %4;\n\t"
                " cvt.f32.f16 tmp, low;\n\t"
                " add.f32 %0, tmp, %0;\n\t"
                " cvt.f32.f16 tmp, high;\n\t"
                " add.f32 %0, tmp, %0;\n\t"
                " mov.b32 {low, high}, %5;\n\t"
                " cvt.f32.f16 tmp, low;\n\t"
                " add.f32 %1, tmp, %1;\n\t"
                " cvt.f32.f16 tmp, high;\n\t"
                " add.f32 %1, tmp, %1;\n\t"
                "}\n\t"
                : "+f"(gemm_k_reduction[m * 2]), "+f"(gemm_k_reduction[m * 2 + 1])
                : "r"(tmp[m * 4]), "r"(tmp[m * 4 + 1]),"r"(tmp[m * 4 + 2]), "r"(tmp[m * 4 + 3]));

            } else if (platform::is_same<ElementA, cutlass::bfloat16_t>::value) {

              asm volatile(
                "{\n\t"
                " .reg .f32 tmp;\n\t"
                " shl.b32 tmp, %2, 16;\n\t"
                " add.f32 %0, tmp, %0;\n\t"
                " and.b32 tmp, %2, 0xffff0000;\n\t"
                " add.f32 %0, tmp, %0;\n\t"
                " shl.b32 tmp, %3, 16;\n\t"
                " add.f32 %1, tmp, %1;\n\t"
                " and.b32 tmp, %3, 0xffff0000;\n\t"
                " add.f32 %1, tmp, %1;\n\t"
                " shl.b32 tmp, %4, 16;\n\t"
                " add.f32 %0, tmp, %0;\n\t"
                " and.b32 tmp, %4, 0xffff0000;\n\t"
                " add.f32 %0, tmp, %0;\n\t"
                " shl.b32 tmp, %5, 16;\n\t"
                " add.f32 %1, tmp, %1;\n\t"
                " and.b32 tmp, %5, 0xffff0000;\n\t"
                " add.f32 %1, tmp, %1;\n\t"
                "}\n\t"
                : "+f"(gemm_k_reduction[m * 2]), "+f"(gemm_k_reduction[m * 2 + 1])
                : "r"(tmp[m * 4]), "r"(tmp[m * 4 + 1]),"r"(tmp[m * 4 + 2]), "r"(tmp[m * 4 + 3]));

            } else {
              assert(0);
            }
            #endif
          }
        }
      }
    #else
      assert(0);
    #endif
  }

   
  CUTLASS_DEVICE
  void transform(TransformedFragmentA &dst_A, TransformedFragmentB &dst_B,
                 FragmentA const &A, FragmentB const &B) const {

     
     
     
    FloatRoundStyle const kRoundA =
        PreferredRoundingMode<typename ArchMmaOperator::ElementA,
                              ElementA>::kRound;
    FloatRoundStyle const kRoundB =
        PreferredRoundingMode<typename ArchMmaOperator::ElementB,
                              ElementB>::kRound;
    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
      detail::ConvertAndPack<typename ArchMmaOperator::ElementA, ElementA,
                            FragmentA::kElements, kRoundA>
          convert_A;
      NumericArrayConverter<typename ArchMmaOperator::ElementB, ElementB,
                            FragmentB::kElements / 2, kRoundB>
          convert_B;
      Array<ElementB, FragmentB::kElements / 2> const *ptr_B =
          reinterpret_cast<Array<ElementB, FragmentB::kElements / 2> const *>(&B);
      Array<typename ArchMmaOperator::ElementB, FragmentB::kElements / 2> *
          ptr_dst_B = reinterpret_cast<Array<typename ArchMmaOperator::ElementB,
                                             FragmentB::kElements / 2> *>(&dst_B);

      dst_A = convert_A(A);

      ptr_dst_B[0] = convert_B(ptr_B[0]);
      ptr_dst_B[1] = convert_B(ptr_B[1]);

    #elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
      detail::ConvertAndPack<typename ArchMmaOperator::ElementA, ElementA,
                            FragmentA::kElements / 2, kRoundA>
          convert_A;
      NumericArrayConverter<typename ArchMmaOperator::ElementB, ElementB,
                            FragmentB::kElements, kRoundB>
          convert_B;
      Array<ElementA, FragmentA::kElements / 2> const *ptr_A =
          reinterpret_cast<Array<ElementA, FragmentA::kElements / 2> const *>(&A);
      Array<typename ArchMmaOperator::ElementA, FragmentA::kElements / 2> *
          ptr_dst_A = reinterpret_cast<Array<typename ArchMmaOperator::ElementA,
                                             FragmentA::kElements / 2> *>(&dst_A);

      dst_B = convert_B(B);

      ptr_dst_A[0] = convert_A(ptr_A[0]);
      ptr_dst_A[1] = convert_A(ptr_A[1]);
    #else
      assert(0);
    #endif
  }
};

 

}  
}  
}  

 
