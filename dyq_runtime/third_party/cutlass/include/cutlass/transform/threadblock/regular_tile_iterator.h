 
 

#pragma once

#include "cutlass/cutlass.h"
#include "cutlass/numeric_types.h"

 

namespace cutlass {
namespace transform {
namespace threadblock {

 

template <
  typename Shape,
  typename Element,
  typename Layout,
  int AdvanceRank,
  typename ThreadMap,
  int Alignment = sizeof_bits<Element>::value * ThreadMap::kElementsPerAccess / 8
>
class RegularTileIterator;

 

}  
}  
}  
