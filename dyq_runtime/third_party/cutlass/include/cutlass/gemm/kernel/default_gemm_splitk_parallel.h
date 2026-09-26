 

 

#pragma once

#include "cutlass/cutlass.h"
#include "cutlass/gemm/kernel/default_gemm.h"
#include "cutlass/gemm/kernel/gemm_splitk_parallel.h"

 

namespace cutlass {
namespace gemm {
namespace kernel {

 

template <
   
  typename ElementA_,
   
  typename LayoutA_,
   
  int kAlignmentA,
   
  typename ElementB_,
   
  typename LayoutB_,
   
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
   
  typename Operator
>
struct DefaultGemmSplitKParallel {

   
   
  using Default = DefaultGemm<
    ElementA_,
    LayoutA_,
    kAlignmentA,
    ElementB_,
    LayoutB_,
    kAlignmentB,
    ElementAccumulator,
    LayoutC_,
    ElementAccumulator,
    OperatorClass,
    ArchTag,
    ThreadblockShape,
    WarpShape,
    InstructionShape,
    EpilogueOutputOp,
    ThreadblockSwizzle,
    Stages,
    false,
    Operator
  >;

   
  using Mma = typename Default::Mma;

   
  using Epilogue = typename Default::Epilogue;

   
  using GemmKernel = kernel::GemmSplitKParallel<Mma, Epilogue, ThreadblockSwizzle>;
};

 

}   
}   
}   

 
