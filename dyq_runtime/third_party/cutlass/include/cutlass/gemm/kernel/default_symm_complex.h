 

 

#pragma once

#include "cutlass/blas3.h"

#include "cutlass/layout/matrix.h"
#include "cutlass/arch/wmma.h"

#include "cutlass/epilogue/threadblock/epilogue.h"
#include "cutlass/epilogue/thread/linear_combination.h"

#include "cutlass/gemm/gemm.h"
#include "cutlass/gemm/kernel/symm_universal.h"
#include "cutlass/gemm/threadblock/default_mma_core_sm80.h"
#include "cutlass/gemm/threadblock/default_mma.h"
#include "cutlass/gemm/threadblock/default_multistage_trmm_complex.h"
#include "cutlass/gemm/threadblock/default_multistage_mma_complex.h"
#include "cutlass/gemm/threadblock/threadblock_swizzle.h"

#include "cutlass/epilogue/threadblock/default_epilogue_complex_tensor_op.h"
#include "cutlass/transform/threadblock/predicated_tile_iterator.h"

#if defined(CUTLASS_ARCH_WMMA_ENABLED)
#include "cutlass/epilogue/threadblock/default_epilogue_wmma_tensor_op.h"
#endif  


 

namespace cutlass {
namespace gemm {
namespace kernel {

 

template <
     
    typename ElementA_,
     
    typename LayoutA_,
     
    SideMode kSideModeA,
     
    FillMode kFillModeA,
     
    typename ElementB_,
     
    typename LayoutB_,
     
    typename ElementC_,
     
    typename LayoutC_,
     
    typename ElementAccumulator,
     
    typename OperatorClass,
     
    typename ArchTag,
     
    typename ThreadblockShape,
     
    typename WarpShape,
     
    typename InstructionShape,
     
    typename EpilogueOutputOp,
     
    typename ThreadblockSwizzle,
     
    int Stages,
     
    typename Operator,
     
     
    bool SplitKSerial,
     
    BlasMode BlasMode_ = BlasMode::kSymmetric>
struct DefaultSymmComplex;

 

 
template <
     
    typename ElementA,
     
    typename LayoutA,
     
    SideMode kSideModeA,
     
    FillMode kFillModeA,
     
    typename ElementB,
     
    typename LayoutB,
     
    typename ElementC,
     
    typename ElementAccumulator,
     
    typename ThreadblockShape,
     
    typename WarpShape,
     
    typename InstructionShape,
     
    typename EpilogueOutputOp,
     
    typename ThreadblockSwizzle,
     
    int Stages,
     
    typename Operator,
     
     
    bool SplitKSerial>
struct DefaultSymmComplex<
  ElementA, LayoutA, kSideModeA, kFillModeA, ElementB, LayoutB, ElementC, 
  layout::RowMajor, ElementAccumulator, arch::OpClassTensorOp,
  arch::Sm90, ThreadblockShape, WarpShape, InstructionShape, 
  EpilogueOutputOp, ThreadblockSwizzle, Stages, 
  Operator, SplitKSerial, BlasMode::kSymmetric> {

  static BlasMode const kBlasMode = BlasMode::kSymmetric;
   
  static ComplexTransform const TransformA = ComplexTransform::kNone; 
  static ComplexTransform const TransformB = ComplexTransform::kNone; 

   
   
	static const DiagType kDiagTypeMma1 = DiagType::kNonUnit;
  using Mma1 = typename cutlass::gemm::threadblock::DefaultMultistageTrmmComplex<
      ElementA, LayoutA, 
      ElementB, LayoutB, 
      kSideModeA, kFillModeA, kDiagTypeMma1, 
      ElementAccumulator, layout::RowMajor, 
      arch::OpClassTensorOp, arch::Sm90,
      ThreadblockShape, WarpShape, InstructionShape,
      Stages, TransformA, TransformB, Operator>::ThreadblockMma;

   
   
	static const DiagType kDiagTypeMma2 = DiagType::kZero;
  using LayoutAMma2 = typename platform::conditional<
                                (kSideModeA == SideMode::kLeft), 
                                typename layout::LayoutTranspose<LayoutA>::type, 
                                LayoutA
                              >::type;
  using LayoutBMma2 = typename platform::conditional<
                                (kSideModeA == SideMode::kLeft), 
                                LayoutB, 
                                typename layout::LayoutTranspose<LayoutB>::type
                              >::type; 
	using Mma2 = typename cutlass::gemm::threadblock::DefaultMultistageTrmmComplex<
			ElementA, LayoutAMma2, 
			ElementB, LayoutBMma2, 
			kSideModeA, InvertFillMode<kFillModeA>::mode, kDiagTypeMma2, 
			ElementAccumulator, layout::RowMajor, 
			arch::OpClassTensorOp, arch::Sm90,
			ThreadblockShape, WarpShape, InstructionShape,
			Stages, TransformA, TransformB, Operator>::ThreadblockMma;

   
  using Epilogue =
      typename cutlass::epilogue::threadblock::DefaultEpilogueComplexTensorOp<
          ThreadblockShape, typename Mma1::Operator, 1, EpilogueOutputOp,
          EpilogueOutputOp::kCount, Operator>::Epilogue;

   
  using SymmKernel = kernel::SymmUniversal<Mma1, Mma2, Epilogue, ThreadblockSwizzle, kSideModeA, kFillModeA>;

};

 

 
template <
     
    typename ElementA,
     
    typename LayoutA,
     
    SideMode kSideModeA,
     
    FillMode kFillModeA,
     
    typename ElementB,
     
    typename LayoutB,
     
    typename ElementC,
     
    typename ElementAccumulator,
     
    typename ThreadblockShape,
     
    typename WarpShape,
     
    typename InstructionShape,
     
    typename EpilogueOutputOp,
     
    typename ThreadblockSwizzle,
     
    int Stages,
     
    typename Operator,
     
     
    bool SplitKSerial>
struct DefaultSymmComplex<
  ElementA, LayoutA, kSideModeA, kFillModeA, ElementB, LayoutB, ElementC, 
  layout::RowMajor, ElementAccumulator, arch::OpClassTensorOp,
  arch::Sm90, ThreadblockShape, WarpShape, InstructionShape, 
  EpilogueOutputOp, ThreadblockSwizzle, Stages, 
  Operator, SplitKSerial, BlasMode::kHermitian> {

  static BlasMode const kBlasMode = BlasMode::kHermitian;


   
   
	static const DiagType kDiagTypeMma1 = DiagType::kNonUnit;
  static ComplexTransform const TransformAMma1 = ComplexTransform::kNone; 
  static ComplexTransform const TransformBMma1 = ComplexTransform::kNone; 
  using Mma1 = typename cutlass::gemm::threadblock::DefaultMultistageTrmmComplex<
      ElementA, LayoutA, 
      ElementB, LayoutB, 
      kSideModeA, kFillModeA, kDiagTypeMma1, 
      ElementAccumulator, layout::RowMajor, 
      arch::OpClassTensorOp, arch::Sm90,
      ThreadblockShape, WarpShape, InstructionShape,
      Stages, TransformAMma1, TransformBMma1, Operator, BlasMode::kHermitian>::ThreadblockMma;

   
   
	static const DiagType kDiagTypeMma2 = DiagType::kZero;
  using LayoutAMma2 = typename platform::conditional<
                                (kSideModeA == SideMode::kLeft), 
                                typename layout::LayoutTranspose<LayoutA>::type, 
                                LayoutA
                              >::type;
  using LayoutBMma2 = typename platform::conditional<
                                (kSideModeA == SideMode::kLeft), 
                                LayoutB, 
                                typename layout::LayoutTranspose<LayoutB>::type
                              >::type;
  static ComplexTransform const TransformAMma2 = (kSideModeA == SideMode::kLeft) ? 
                                              ComplexTransform::kConjugate : ComplexTransform::kNone;
  static ComplexTransform const TransformBMma2 = (kSideModeA == SideMode::kLeft) ? 
                                              ComplexTransform::kNone : ComplexTransform::kConjugate;

	using Mma2 = typename cutlass::gemm::threadblock::DefaultMultistageTrmmComplex<
			ElementA, LayoutAMma2, 
			ElementB, LayoutBMma2, 
			kSideModeA, InvertFillMode<kFillModeA>::mode, kDiagTypeMma2, 
			ElementAccumulator, layout::RowMajor, 
			arch::OpClassTensorOp, arch::Sm90,
			ThreadblockShape, WarpShape, InstructionShape,
			Stages, TransformAMma2, TransformBMma2, Operator>::ThreadblockMma;

   
  using Epilogue =
      typename cutlass::epilogue::threadblock::DefaultEpilogueComplexTensorOp<
          ThreadblockShape, typename Mma1::Operator, 1, EpilogueOutputOp,
          EpilogueOutputOp::kCount, Operator>::Epilogue;

   
  using SymmKernel = kernel::SymmUniversal<Mma1, Mma2, Epilogue, ThreadblockSwizzle, kSideModeA, kFillModeA>;

};

 

 
template <
     
    typename ElementA,
     
    typename LayoutA,
     
    SideMode kSideModeA,
     
    FillMode kFillModeA,
     
    typename ElementB,
     
    typename LayoutB,
     
    typename ElementC,
     
    typename ElementAccumulator,
     
    typename ThreadblockShape,
     
    typename WarpShape,
     
    typename InstructionShape,
     
    typename EpilogueOutputOp,
     
    typename ThreadblockSwizzle,
     
    int Stages,
     
    typename Operator,
     
     
    bool SplitKSerial>
struct DefaultSymmComplex<
  ElementA, LayoutA, kSideModeA, kFillModeA, ElementB, LayoutB, ElementC, 
  layout::RowMajor, ElementAccumulator, arch::OpClassTensorOp,
  arch::Sm80, ThreadblockShape, WarpShape, InstructionShape, 
  EpilogueOutputOp, ThreadblockSwizzle, Stages, 
  Operator, SplitKSerial, BlasMode::kSymmetric> {

  static BlasMode const kBlasMode = BlasMode::kSymmetric;
   
  static ComplexTransform const TransformA = ComplexTransform::kNone; 
  static ComplexTransform const TransformB = ComplexTransform::kNone; 

   
   
	static const DiagType kDiagTypeMma1 = DiagType::kNonUnit;
  using Mma1 = typename cutlass::gemm::threadblock::DefaultMultistageTrmmComplex<
      ElementA, LayoutA, 
      ElementB, LayoutB, 
      kSideModeA, kFillModeA, kDiagTypeMma1, 
      ElementAccumulator, layout::RowMajor, 
      arch::OpClassTensorOp, arch::Sm80,
      ThreadblockShape, WarpShape, InstructionShape,
      Stages, TransformA, TransformB, Operator>::ThreadblockMma;

   
   
	static const DiagType kDiagTypeMma2 = DiagType::kZero;
  using LayoutAMma2 = typename platform::conditional<
                                (kSideModeA == SideMode::kLeft), 
                                typename layout::LayoutTranspose<LayoutA>::type, 
                                LayoutA
                              >::type;
  using LayoutBMma2 = typename platform::conditional<
                                (kSideModeA == SideMode::kLeft), 
                                LayoutB, 
                                typename layout::LayoutTranspose<LayoutB>::type
                              >::type; 
	using Mma2 = typename cutlass::gemm::threadblock::DefaultMultistageTrmmComplex<
			ElementA, LayoutAMma2, 
			ElementB, LayoutBMma2, 
			kSideModeA, InvertFillMode<kFillModeA>::mode, kDiagTypeMma2, 
			ElementAccumulator, layout::RowMajor, 
			arch::OpClassTensorOp, arch::Sm80,
			ThreadblockShape, WarpShape, InstructionShape,
			Stages, TransformA, TransformB, Operator>::ThreadblockMma;

   
  using Epilogue =
      typename cutlass::epilogue::threadblock::DefaultEpilogueComplexTensorOp<
          ThreadblockShape, typename Mma1::Operator, 1, EpilogueOutputOp,
          EpilogueOutputOp::kCount, Operator>::Epilogue;

   
  using SymmKernel = kernel::SymmUniversal<Mma1, Mma2, Epilogue, ThreadblockSwizzle, kSideModeA, kFillModeA>;

};

 

 
template <
     
    typename ElementA,
     
    typename LayoutA,
     
    SideMode kSideModeA,
     
    FillMode kFillModeA,
     
    typename ElementB,
     
    typename LayoutB,
     
    typename ElementC,
     
    typename ElementAccumulator,
     
    typename ThreadblockShape,
     
    typename WarpShape,
     
    typename InstructionShape,
     
    typename EpilogueOutputOp,
     
    typename ThreadblockSwizzle,
     
    int Stages,
     
    typename Operator,
     
     
    bool SplitKSerial>
struct DefaultSymmComplex<
  ElementA, LayoutA, kSideModeA, kFillModeA, ElementB, LayoutB, ElementC, 
  layout::RowMajor, ElementAccumulator, arch::OpClassTensorOp,
  arch::Sm80, ThreadblockShape, WarpShape, InstructionShape, 
  EpilogueOutputOp, ThreadblockSwizzle, Stages, 
  Operator, SplitKSerial, BlasMode::kHermitian> {

  static BlasMode const kBlasMode = BlasMode::kHermitian;


   
   
	static const DiagType kDiagTypeMma1 = DiagType::kNonUnit;
  static ComplexTransform const TransformAMma1 = ComplexTransform::kNone; 
  static ComplexTransform const TransformBMma1 = ComplexTransform::kNone; 
  using Mma1 = typename cutlass::gemm::threadblock::DefaultMultistageTrmmComplex<
      ElementA, LayoutA, 
      ElementB, LayoutB, 
      kSideModeA, kFillModeA, kDiagTypeMma1, 
      ElementAccumulator, layout::RowMajor, 
      arch::OpClassTensorOp, arch::Sm80,
      ThreadblockShape, WarpShape, InstructionShape,
      Stages, TransformAMma1, TransformBMma1, Operator, BlasMode::kHermitian>::ThreadblockMma;

   
   
	static const DiagType kDiagTypeMma2 = DiagType::kZero;
  using LayoutAMma2 = typename platform::conditional<
                                (kSideModeA == SideMode::kLeft), 
                                typename layout::LayoutTranspose<LayoutA>::type, 
                                LayoutA
                              >::type;
  using LayoutBMma2 = typename platform::conditional<
                                (kSideModeA == SideMode::kLeft), 
                                LayoutB, 
                                typename layout::LayoutTranspose<LayoutB>::type
                              >::type;
  static ComplexTransform const TransformAMma2 = (kSideModeA == SideMode::kLeft) ? 
                                              ComplexTransform::kConjugate : ComplexTransform::kNone;
  static ComplexTransform const TransformBMma2 = (kSideModeA == SideMode::kLeft) ? 
                                              ComplexTransform::kNone : ComplexTransform::kConjugate;

	using Mma2 = typename cutlass::gemm::threadblock::DefaultMultistageTrmmComplex<
			ElementA, LayoutAMma2, 
			ElementB, LayoutBMma2, 
			kSideModeA, InvertFillMode<kFillModeA>::mode, kDiagTypeMma2, 
			ElementAccumulator, layout::RowMajor, 
			arch::OpClassTensorOp, arch::Sm80,
			ThreadblockShape, WarpShape, InstructionShape,
			Stages, TransformAMma2, TransformBMma2, Operator>::ThreadblockMma;

   
  using Epilogue =
      typename cutlass::epilogue::threadblock::DefaultEpilogueComplexTensorOp<
          ThreadblockShape, typename Mma1::Operator, 1, EpilogueOutputOp,
          EpilogueOutputOp::kCount, Operator>::Epilogue;

   
  using SymmKernel = kernel::SymmUniversal<Mma1, Mma2, Epilogue, ThreadblockSwizzle, kSideModeA, kFillModeA>;

};

 

}   
}   
}   
