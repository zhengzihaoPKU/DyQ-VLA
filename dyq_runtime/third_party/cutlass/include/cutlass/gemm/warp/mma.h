 
 

#pragma once

#include "cutlass/cutlass.h"

 

namespace cutlass {
namespace gemm {
namespace warp {

 

 
template <typename OperatorClass>
struct WarpSize {
  static int const value = 32;
};

 

}  
}  
}  

 

