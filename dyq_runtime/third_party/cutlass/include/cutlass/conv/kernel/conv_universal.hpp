 
#pragma once

#include "cutlass/conv/convnd_problem_shape.hpp"
#include "cutlass/detail/dependent_false.hpp"

 

namespace cutlass::conv::kernel {

 

 
template <
  class ProblemShape_,
  class CollectiveMainloop_,
  class CollectiveEpilogue_,
  class TileSchedulerTag_ = void,
  class Enable = void
>
class ConvUniversal {
  static_assert(cutlass::detail::dependent_false<Enable>,
      "Could not find a valid specialization at the kernel layer to dispatch against.");
};

 

}  

 
#include "cutlass/conv/kernel/sm90_implicit_gemm_tma_warpspecialized.hpp"
#include "cutlass/conv/kernel/sm100_implicit_gemm_tma_warpspecialized.hpp" 
 
