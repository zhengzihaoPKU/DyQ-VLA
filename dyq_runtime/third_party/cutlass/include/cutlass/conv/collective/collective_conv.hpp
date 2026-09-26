 
#pragma once

#include "cutlass/detail/dependent_false.hpp"
#include "cutlass/conv/collective/detail.hpp"

 

namespace cutlass::conv::collective {

 

template <
  class DispatchPolicy,
  class TileShape,
  class ElementA,
  class ElementB,
  class TiledMma,
  class TileTraitsA,
  class TileTraitsB
>
struct CollectiveConv {
  static_assert(cutlass::detail::dependent_false<ElementA>, "Could not find a mainloop specialization.");
};

 

}  

 

#include "sm90_implicit_gemm_gmma_ss_warpspecialized.hpp"
#include "sm100_implicit_gemm_umma_warpspecialized.hpp" 
 
