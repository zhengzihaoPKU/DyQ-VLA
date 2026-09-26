 
 

#pragma once

#include "cutlass/cutlass.h"
#include "cutlass/gemm/warp/mma_sparse_tensor_op.h"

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
     
     
    bool AccumulatorsInRowMajor = false
>
struct DefaultSparseMmaTensorOp;

 

 
template <
     
    typename WarpShape_,
     
    typename InstructionShape_,
     
    typename LayoutA,
     
    typename LayoutB,
     
    typename LayoutC,
     
    int PartitionsK,
     
     
    bool AccumulatorsInRowMajor>
struct DefaultSparseMmaTensorOp<
  WarpShape_, 
  InstructionShape_, 
  float, LayoutA, 
  float, LayoutB, 
  float, LayoutC, 
  arch::OpMultiplyAdd, PartitionsK, AccumulatorsInRowMajor> {

   
  using Policy = cutlass::gemm::warp::MmaTensorOpPolicy<
      cutlass::arch::SparseMma<
        InstructionShape_, 
        32, 
        tfloat32_t, cutlass::layout::RowMajor, 
        tfloat32_t, cutlass::layout::ColumnMajor,
        float, cutlass::layout::RowMajor, 
        arch::OpMultiplyAdd
      >,
      cutlass::MatrixShape<1, 1> >;

   
  using Type = cutlass::gemm::warp::SparseMmaTensorOp<
      WarpShape_, float, LayoutA, float, LayoutB, float, LayoutC,
      Policy, PartitionsK, AccumulatorsInRowMajor>;
};

 

 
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
struct DefaultSparseMmaTensorOp {
  using Policy = cutlass::gemm::warp::MmaTensorOpPolicy<
      cutlass::arch::SparseMma<InstructionShape_, 32, ElementA,
                               cutlass::layout::RowMajor, ElementB,
                               cutlass::layout::ColumnMajor, ElementC,
                               cutlass::layout::RowMajor, Operator_>,
      cutlass::MatrixShape<1, 1> >;

   
  using Type = cutlass::gemm::warp::SparseMmaTensorOp<
      WarpShape_, ElementA, LayoutA, ElementB, LayoutB, ElementC, LayoutC,
      Policy, PartitionsK, AccumulatorsInRowMajor>;
};

 

}  
}  
}  

 
