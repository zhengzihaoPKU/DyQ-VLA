 

 

#pragma once

#include "cutlass/cutlass.h"

#include "cutlass/gemm/kernel/gemm_with_fused_epilogue.h"
#include "cutlass/gemm/kernel/default_gemm_universal.h"

#include "cutlass/epilogue/threadblock/default_epilogue_with_broadcast.h"
#include "cutlass/epilogue/threadblock/epilogue_with_broadcast.h"

 

namespace cutlass {
namespace gemm {
namespace kernel {

 

template <
   
  typename ElementA_,
   
  typename LayoutA_,
   
  ComplexTransform TransformA,
   
  int kAlignmentA,
   
  typename ElementB_,
   
  typename LayoutB_,
   
  ComplexTransform TransformB,
   
  int kAlignmentB,
   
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
   
  typename Enable = void
>
struct DefaultGemmWithBroadcast {

  using GemmBase = typename DefaultGemmUniversal<
    ElementA_, LayoutA_, TransformA, kAlignmentA,
    ElementB_, LayoutB_, TransformB, kAlignmentB,
    ElementC_, LayoutC_, ElementAccumulator,
    OperatorClass,
    ArchTag,
    ThreadblockShape,
    WarpShape,
    InstructionShape,
    EpilogueOutputOp,
    ThreadblockSwizzle,
    Stages,
    Operator
  >::GemmKernel;

   
  using Epilogue = typename cutlass::epilogue::threadblock::DefaultEpilogueWithBroadcastTensorOp<
    typename GemmBase::Epilogue::Shape,
    typename GemmBase::Epilogue::WarpMmaOperator,
    GemmBase::Epilogue::kPartitionsK,
    ElementC_,
    typename EpilogueOutputOp::ElementT,
    typename EpilogueOutputOp::ElementVector,
    EpilogueOutputOp,
    GemmBase::Epilogue::kElementsPerAccess
  >::Epilogue;

   
  using GemmKernel = GemmWithFusedEpilogue<
    typename GemmBase::Mma,
    Epilogue,
    ThreadblockSwizzle
  >;
};


 

 
 
 
template <
   
  typename ElementA_,
   
  typename LayoutA_,
   
  ComplexTransform TransformA,
   
  int kAlignmentA,
   
  typename ElementB_,
   
  typename LayoutB_,
   
  ComplexTransform TransformB,
   
  int kAlignmentB,
   
  typename ElementC_,
   
  typename LayoutC_,
   
  typename ElementAccumulator,
   
  typename OperatorClass,
   
  typename ThreadblockShape,
   
  typename WarpShape,
   
  typename InstructionShape,
   
  typename EpilogueOutputOp,
   
  typename ThreadblockSwizzle,
   
  int Stages,
   
  typename Operator,
   
  typename Enable
>
struct DefaultGemmWithBroadcast<
  ElementA_, LayoutA_, TransformA, kAlignmentA, 
  ElementB_, LayoutB_, TransformB, kAlignmentB,
  ElementC_, LayoutC_,
  ElementAccumulator,
  OperatorClass,
  cutlass::arch::Sm70,
  ThreadblockShape,
  WarpShape,
  InstructionShape,
  EpilogueOutputOp,
  ThreadblockSwizzle,
  Stages,
  Operator,
  Enable
  > {

  using GemmBase = typename DefaultGemmUniversal<
    ElementA_, LayoutA_, TransformA, kAlignmentA,
    ElementB_, LayoutB_, TransformB, kAlignmentB,
    ElementC_, LayoutC_, ElementAccumulator,
    OperatorClass,
    cutlass::arch::Sm70,
    ThreadblockShape,
    WarpShape,
    InstructionShape,
    EpilogueOutputOp,
    ThreadblockSwizzle,
    Stages,
    Operator
  >::GemmKernel;

   
  using Epilogue = typename cutlass::epilogue::threadblock::DefaultEpilogueWithBroadcastVoltaTensorOp<
    typename GemmBase::Epilogue::Shape,
    typename GemmBase::Epilogue::WarpMmaOperator,
    GemmBase::Epilogue::kPartitionsK,
    ElementC_,
    typename EpilogueOutputOp::ElementT,
    typename EpilogueOutputOp::ElementVector,
    EpilogueOutputOp,
    GemmBase::Epilogue::kElementsPerAccess
  >::Epilogue;

   
  using GemmKernel = GemmWithFusedEpilogue<
    typename GemmBase::Mma,
    Epilogue,
    ThreadblockSwizzle
  >;
};

 

}   
}   
}   

 
