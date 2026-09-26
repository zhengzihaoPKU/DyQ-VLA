 

 

#pragma once

#include "cutlass/cutlass.h"

#include "cutlass/complex.h"
#include "cutlass/layout/matrix.h"
#include "cutlass/numeric_types.h"

#include "cutlass/gemm/kernel/gemm_sparse_universal.h"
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
struct DefaultGemmSparseUniversal {

  using DefaultGemmKernel = typename kernel::DefaultSparseGemm<
    ElementA,
    LayoutA,
    kAlignmentA,
    ElementB,
    LayoutB,
    kAlignmentB,
    ElementC,
    LayoutC,
    ElementAccumulator,
    OperatorClass,
    ArchTag,
    ThreadblockShape,
    WarpShape,
    InstructionShape,
    EpilogueOutputOp,
    ThreadblockSwizzle,
    Stages,
    true,
    Operator
  >::GemmKernel;

   
  using GemmKernel = kernel::GemmSparseUniversal<
      typename DefaultGemmKernel::Mma,
      typename DefaultGemmKernel::Epilogue,
      ThreadblockSwizzle>;
};

 

}   
}   
}   

 
