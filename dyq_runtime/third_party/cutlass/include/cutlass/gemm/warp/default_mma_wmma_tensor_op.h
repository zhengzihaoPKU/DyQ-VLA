 
 

#pragma once

#include "cutlass/arch/wmma.h"

#if defined(CUTLASS_ARCH_WMMA_ENABLED)

#include "cutlass/cutlass.h"
#include "cutlass/gemm/warp/mma_tensor_op_wmma.h"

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
     
    int PartitionsK = 1
>
struct DefaultMmaTensorOpWmma;

 

 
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
     
    int PartitionsK>
struct DefaultMmaTensorOpWmma {
  using Policy = cutlass::gemm::warp::MmaTensorOpPolicy<
      cutlass::arch::Wmma<
          InstructionShape_, 
          ElementA,
          LayoutA, 
          ElementB,
          LayoutB, 
          ElementC,
          LayoutC, 
          Operator_>,
      cutlass::MatrixShape<1, 1> >;

   
  using Type = cutlass::gemm::warp::MmaTensorOpWmma<
        WarpShape_,
        ElementA, 
        LayoutA, 
        ElementB, 
        LayoutB,
        ElementC, 
        LayoutC, 
        Policy, 
        PartitionsK>;
};

 

}  
}  
}  

#endif
