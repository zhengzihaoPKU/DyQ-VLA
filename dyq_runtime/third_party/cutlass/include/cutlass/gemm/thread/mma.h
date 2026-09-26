 
 

#pragma once

#include "cutlass/cutlass.h"
#include "cutlass/array.h"
#include "cutlass/numeric_types.h"
#include "cutlass/gemm/gemm.h"
#include "cutlass/arch/mma.h"

 

namespace cutlass {
namespace gemm {
namespace thread {

 

 
template <
   
  typename Shape,
   
  typename ElementA,
   
  typename LayoutA,
   
  typename ElementB,
   
  typename LayoutB,
   
  typename ElementC,
   
  typename LayoutC,
   
  typename Operator = arch::OpMultiplyAdd,
   
  typename Enable = bool
>
struct Mma;

 

}  
}  
}  

 

 
 
 

#include "cutlass/gemm/thread/mma_sm50.h"
#include "cutlass/gemm/thread/mma_sm60.h"
#include "cutlass/gemm/thread/mma_sm61.h"

 
