 
 

#pragma once

#include "cutlass/cutlass.h"
#include "cutlass/matrix_shape.h"
#include "cutlass/gemm/gemm.h"

 

namespace cutlass {
namespace gemm {
namespace warp {

 

 
template <
  typename Operator_,         
  typename OpDelta_           
>
struct MmaTensorOpPolicy {

  using Operator = Operator_;     
  using OpDelta = OpDelta_;       
  using MmaShape = typename Operator::Shape;
};

 

}  
}  
}  
