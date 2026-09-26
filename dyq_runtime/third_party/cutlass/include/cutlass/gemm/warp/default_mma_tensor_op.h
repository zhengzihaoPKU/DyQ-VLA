 
 

#pragma once

#include "cutlass/cutlass.h"
#include "cutlass/gemm/warp/mma_tensor_op.h"

namespace cutlass {
namespace gemm {
namespace warp {

 

template <
     
    typename WarpShape_,
     
    typename InstructionShape_,
     
    typename ElementA_,
     
    typename LayoutA_,
     
    typename ElementB_,
     
    typename LayoutB_,
     
    typename ElementC_,
     
    typename LayoutC_,
     
    typename Operator_ = arch::OpMultiplyAdd,
     
    int PartitionsK = 1,
     
     
    bool AccumulatorsInRowMajor = false>
struct DefaultMmaTensorOp;

 

 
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
     
    int PartitionsK,
     
     
    bool AccumulatorsInRowMajor>
struct DefaultMmaTensorOp {
  using Policy = cutlass::gemm::warp::MmaTensorOpPolicy<
      cutlass::arch::Mma<InstructionShape_, 32, ElementA,
                         cutlass::layout::RowMajor, ElementB,
                         cutlass::layout::ColumnMajor, ElementC,
                         cutlass::layout::RowMajor, Operator_>,
      cutlass::MatrixShape<1, 1> >;

   
  using Type = cutlass::gemm::warp::MmaTensorOp<
      WarpShape_, ElementA, LayoutA, ElementB, LayoutB, ElementC, LayoutC,
      Policy, PartitionsK, AccumulatorsInRowMajor>;
};

 

}  
}  
}  

 

#include "cutlass/gemm/warp/default_mma_tensor_op_sm80.h"

 
