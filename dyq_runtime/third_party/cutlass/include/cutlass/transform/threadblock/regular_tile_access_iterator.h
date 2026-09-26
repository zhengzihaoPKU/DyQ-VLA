 
 

#pragma once

#include "cutlass/cutlass.h"

 

namespace cutlass {
namespace transform {
namespace threadblock {

 

template <typename Shape, typename Element, typename Layout, int AdvanceRank,
          typename ThreadMap,
          int Alignment =
              sizeof_bits<Element>::value* ThreadMap::kElementsPerAccess / 8>
class RegularTileAccessIterator;

 

}   
}   
}   
