 
 

#pragma once

#include "cutlass/cutlass.h"

namespace cutlass {
namespace gemm {
namespace warp {

 

 
template <
  typename WarpShape_,               
  typename LaneLayout_,              
  typename LaneMmaShape_             
>
struct MmaSimtPolicy {
  using WarpShape = WarpShape_;
  using LaneLayout = LaneLayout_;
  using LaneMmaShape = LaneMmaShape_;
  using MmaShape = LaneMmaShape;

   
  CUTLASS_HOST_DEVICE
  static LaneLayout get_lane_layout() {
    return LaneLayout::packed({WarpShape::kRow, WarpShape::kColumn});
  }
};

 

}  
}  
}  
