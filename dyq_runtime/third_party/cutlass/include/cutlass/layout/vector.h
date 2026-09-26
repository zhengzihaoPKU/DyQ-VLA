 
 
#pragma once

#include "cutlass/cutlass.h"
#include "cutlass/coord.h"

namespace cutlass {
namespace layout {

 
class PackedVectorLayout {
public:
   
  static int const kRank = 1;

   
  static int const kStrideRank = 1;

   
  using Index = int32_t;

   
  using LongIndex = int64_t;

   
  using TensorCoord = Coord<kRank, Index>;

   
  using Stride = Coord<kStrideRank, Index>;

private:

   
   
   

public:

   
   
   

  CUTLASS_HOST_DEVICE
  PackedVectorLayout() { }

   
  CUTLASS_HOST_DEVICE
  static PackedVectorLayout packed(TensorCoord const &size) {
    CUTLASS_UNUSED(size);
    return PackedVectorLayout();
  }

   
  CUTLASS_HOST_DEVICE
  LongIndex operator()(TensorCoord const &coord) const {
    return coord[0];
  }

   
  CUTLASS_HOST_DEVICE
  Stride stride() const {
    return make_Coord(1);
  }

   
  CUTLASS_HOST_DEVICE
  LongIndex capacity(TensorCoord const &size) const {
    return size[0];
  }
};

}  
}  
