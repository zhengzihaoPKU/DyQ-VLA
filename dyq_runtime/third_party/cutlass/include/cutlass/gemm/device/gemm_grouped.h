 
 

#pragma once

#include "cutlass/gemm/device/base_grouped.h"

 

namespace cutlass {
namespace gemm {
namespace device {

 

 
template <typename GemmKernel_>
class GemmGrouped : public BaseGrouped<GemmKernel_> {
public:
  using GemmKernel = GemmKernel_;
};

 

}  
}  
}  

 
