 
 

#pragma once

#include "cutlass/gemm/device/base_grouped.h"

 

namespace cutlass {
namespace gemm {
namespace device {

 

 
template <typename Rank2Kkernel_>
class Rank2KGrouped : public BaseGrouped<Rank2Kkernel_> {
public:
  using Rank2Kkernel = Rank2Kkernel_;
  static const cutlass::FillMode kFillModeC = Rank2Kkernel::kFillModeC;
  static const cutlass::BlasMode kBlasMode = Rank2Kkernel::kBlasMode;
};

 

}  
}  
}  

 
