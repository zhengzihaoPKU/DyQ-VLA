
 
#pragma once

#include <cmath>

#include "cutlass/cutlass.h"
#include "cutlass/complex.h"
#include "cutlass/util/reference/host/tensor_reduce.h"
#include "cutlass/core_io.h"

namespace cutlass  {
namespace reference {
namespace host {

 
template <
  typename Element,
  typename Layout,
  typename ComputeType = double
>
ComputeType TensorRelativeErrorMetric(
  TensorView<Element, Layout> view_A_computed,
  TensorView<Element, Layout> view_B_reference,
  ComputeType identity = ComputeType()
) {

  return cutlass::reference::host::TensorNormDiff(view_A_computed, view_B_reference, identity) /
   cutlass::reference::host::TensorNorm(view_B_reference, identity);
}


 

}  
}  
}  
