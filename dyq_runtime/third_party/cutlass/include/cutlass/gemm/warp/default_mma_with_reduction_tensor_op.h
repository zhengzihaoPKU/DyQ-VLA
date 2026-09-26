 
 

#pragma once

#include "cutlass/cutlass.h"
#include "cutlass/gemm/warp/mma_with_reduction_tensor_op.h"

namespace cutlass {
namespace gemm {
namespace warp {

 

template <
     
    typename WarpShape_,
     
    typename InstructionShape_,
     
    typename ElementA,
     
    typename LayoutA,
     
    typename ElementB,
     
    typename LayoutB,
     
    typename ElementC,
     
    typename LayoutC,
     
    typename Operator_,
     
    bool ReduceKForA_,
     
    int PartitionsK = 1,
     
     
    bool AccumulatorsInRowMajor = false>
struct DefaultMmaWithReductionTensorOp {
  using Policy = cutlass::gemm::warp::MmaTensorOpPolicy<
      cutlass::arch::Mma<InstructionShape_, 32, ElementA,
                         cutlass::layout::RowMajor, ElementB,
                         cutlass::layout::ColumnMajor, ElementC,
                         cutlass::layout::RowMajor, Operator_>,
      cutlass::MatrixShape<1, 1> >;

   
  using Type = cutlass::gemm::warp::MmaWithReductionTensorOp<
      WarpShape_, ElementA, LayoutA, ElementB, LayoutB, ElementC, LayoutC,
      Policy, ReduceKForA_, PartitionsK, AccumulatorsInRowMajor>;
};

 

}  
}  
}  

 
