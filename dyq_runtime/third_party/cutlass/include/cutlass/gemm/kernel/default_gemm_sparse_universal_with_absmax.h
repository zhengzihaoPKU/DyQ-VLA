 

 

#pragma once

#include "cutlass/cutlass.h"

#include "cutlass/complex.h"
#include "cutlass/layout/matrix.h"
#include "cutlass/numeric_types.h"

#include "cutlass/epilogue/threadblock/default_epilogue_with_absmax.h"
#include "cutlass/gemm/kernel/gemm_sparse_universal_with_absmax.h"
#include "cutlass/gemm/kernel/default_gemm_sparse.h"

 

namespace cutlass {
namespace gemm {
namespace kernel {

 

 
 
 

template <
     
    typename ElementA,
     
    typename LayoutA,
     
    int kAlignmentA,
     
    typename ElementB,
     
    typename LayoutB,
     
    int kAlignmentB,
     
    typename ElementC,
     
    typename LayoutC,
     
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
struct DefaultGemmSparseUniversalWithAbsmax {

  using GemmBase = typename DefaultSparseGemm<
    ElementA, LayoutA, kAlignmentA,
    ElementB, LayoutB, kAlignmentB,
    ElementC, LayoutC, ElementAccumulator,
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
  >::GemmKernel;

  using Epilogue = typename cutlass::epilogue::threadblock::DefaultEpilogueWithAbsMax<
    typename GemmBase::Epilogue::Shape,
    typename GemmBase::Epilogue::WarpMmaOperator,
    GemmBase::Epilogue::kPartitionsK,
    ElementC,
    typename EpilogueOutputOp::ElementAuxOutput,
    ElementC,
    EpilogueOutputOp,
    GemmBase::Epilogue::kElementsPerAccess
  >::Epilogue;

  using GemmKernel = kernel::GemmSparseUniversalWithAbsmax<
      typename GemmBase::Mma, Epilogue, ThreadblockSwizzle>;
};

 

}   
}   
}   

 
