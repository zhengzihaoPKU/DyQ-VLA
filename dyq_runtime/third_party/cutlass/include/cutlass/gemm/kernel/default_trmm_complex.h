 

 

#pragma once

#include "cutlass/blas3.h"

#include "cutlass/layout/matrix.h"

#include "cutlass/epilogue/threadblock/epilogue.h"
#include "cutlass/epilogue/thread/linear_combination.h"

#include "cutlass/gemm/gemm.h"
#include "cutlass/gemm/kernel/trmm_universal.h"
#include "cutlass/gemm/threadblock/default_mma_core_sm75.h"
#include "cutlass/gemm/threadblock/default_mma_core_sm70.h"
#include "cutlass/gemm/threadblock/default_multistage_mma_complex_core_sm80.h"
#include "cutlass/gemm/threadblock/default_mma.h"
#include "cutlass/gemm/threadblock/default_multistage_trmm_complex.h"
#include "cutlass/gemm/threadblock/default_mma_core_simt.h"
#include "cutlass/gemm/threadblock/threadblock_swizzle.h"
#include "cutlass/epilogue/threadblock/default_epilogue_complex_tensor_op.h"
#include "cutlass/epilogue/threadblock/default_epilogue_simt.h"

#include "cutlass/transform/threadblock/predicated_tile_iterator.h"

 

namespace cutlass {
namespace gemm {
namespace kernel {

 

template <
   
  typename ElementA_,
   
  typename LayoutA_,
   
  typename ElementB_,
   
  typename LayoutB_,
   
  SideMode SideMode_,
   
  FillMode FillMode_,
   
  DiagType DiagType_,
   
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
   
  ComplexTransform TransformA,
   
  ComplexTransform TransformB,
   
   
  typename Operator,
   
  bool SplitKSerial
>
struct DefaultTrmmComplex;

 

 
template <
     
    typename ElementA,
     
    typename LayoutA,
     
    typename ElementB,
     
    typename LayoutB,
     
    SideMode kSideMode,
     
    FillMode kFillMode,
     
    DiagType kDiagType,
     
    typename ElementC,
     
    typename ElementAccumulator,
     
    typename ThreadblockShape,
     
    typename WarpShape,
     
    typename InstructionShape,
     
    typename EpilogueOutputOp,
     
    typename ThreadblockSwizzle,
     
    int Stages,
     
    ComplexTransform TransformA,
     
    ComplexTransform TransformB,
     
     
    typename Operator,
     
    bool SplitKSerial
  >
struct DefaultTrmmComplex<
  ElementA, LayoutA, ElementB, LayoutB, 
  kSideMode, kFillMode, kDiagType,
  ElementC, layout::RowMajor, ElementAccumulator, arch::OpClassTensorOp,
  arch::Sm90, ThreadblockShape, WarpShape, InstructionShape,
  EpilogueOutputOp, ThreadblockSwizzle, Stages, TransformA, TransformB, Operator, SplitKSerial> {

   
  using Mma = typename cutlass::gemm::threadblock::DefaultMultistageTrmmComplex<
      ElementA, LayoutA, ElementB, LayoutB, 
      kSideMode, kFillMode, kDiagType,
      ElementAccumulator,layout::RowMajor, arch::OpClassTensorOp, arch::Sm90, ThreadblockShape,
      WarpShape, InstructionShape, Stages, TransformA, TransformB, Operator>::ThreadblockMma;

   
  using Epilogue =
      typename cutlass::epilogue::threadblock::DefaultEpilogueComplexTensorOp<
          ThreadblockShape, typename Mma::Operator, 1, EpilogueOutputOp,
          EpilogueOutputOp::kCount, Operator>::Epilogue;

   
  using TrmmKernel = kernel::TrmmUniversal<Mma, Epilogue, ThreadblockSwizzle, kSideMode, kFillMode, kDiagType>;
};

 

 
template <
     
    typename ElementA,
     
    typename LayoutA,
     
    typename ElementB,
     
    typename LayoutB,
     
    SideMode kSideMode,
     
    FillMode kFillMode,
     
    DiagType kDiagType,
     
    typename ElementC,
     
    typename ElementAccumulator,
     
    typename ThreadblockShape,
     
    typename WarpShape,
     
    typename InstructionShape,
     
    typename EpilogueOutputOp,
     
    typename ThreadblockSwizzle,
     
    int Stages,
     
    ComplexTransform TransformA,
     
    ComplexTransform TransformB,
     
     
    typename Operator,
     
    bool SplitKSerial
  >
struct DefaultTrmmComplex<
  ElementA, LayoutA, ElementB, LayoutB, 
  kSideMode, kFillMode, kDiagType,
  ElementC, layout::RowMajor, ElementAccumulator, arch::OpClassTensorOp,
  arch::Sm80, ThreadblockShape, WarpShape, InstructionShape,
  EpilogueOutputOp, ThreadblockSwizzle, Stages, TransformA, TransformB, Operator, SplitKSerial> {

   
  using Mma = typename cutlass::gemm::threadblock::DefaultMultistageTrmmComplex<
      ElementA, LayoutA, ElementB, LayoutB, 
      kSideMode, kFillMode, kDiagType,
      ElementAccumulator,layout::RowMajor, arch::OpClassTensorOp, arch::Sm80, ThreadblockShape,
      WarpShape, InstructionShape, Stages, TransformA, TransformB, Operator>::ThreadblockMma;

   
  using Epilogue =
      typename cutlass::epilogue::threadblock::DefaultEpilogueComplexTensorOp<
          ThreadblockShape, typename Mma::Operator, 1, EpilogueOutputOp,
          EpilogueOutputOp::kCount, Operator>::Epilogue;

   
  using TrmmKernel = kernel::TrmmUniversal<Mma, Epilogue, ThreadblockSwizzle, kSideMode, kFillMode, kDiagType>;
};

 

}   
}   
}   

 
