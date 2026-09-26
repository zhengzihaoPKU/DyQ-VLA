 
#pragma once

#include <cutlass/detail/dependent_false.hpp>

 

namespace cutlass::epilogue::collective {

 

template <
  class DispatchPolicy,
  class... Args
>
class CollectiveEpilogue {
  static_assert(cutlass::detail::dependent_false<DispatchPolicy>, "Could not find an epilogue specialization.");
};

 

}  

 

#include "detail.hpp"

 
 
 
#include "default_epilogue.hpp"
#include "default_epilogue_array.hpp"
#include "epilogue_tensor_broadcast.hpp"
#include "sm70_epilogue_vectorized.hpp"
#include "sm70_epilogue_vectorized_array.hpp"
#include "sm90_epilogue_tma_warpspecialized.hpp"
#include "sm90_epilogue_tma_warpspecialized_bias_elementwise.hpp"
#include "sm90_epilogue_array_tma_warpspecialized.hpp"
#include "sm100_epilogue_nosmem.hpp"  
#include "sm100_epilogue_array_nosmem.hpp"  
#include "sm100_epilogue_tma_warpspecialized.hpp" 
#include "sm100_epilogue_array_tma_warpspecialized.hpp" 
 
 
 
 
