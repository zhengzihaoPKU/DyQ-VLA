 
 

#pragma once

 
#include <utility>
#include <cstdlib>
#include <cmath>

 
#include "cute/tensor.hpp"

 
#include "cutlass/cutlass.h"
#include "cutlass/complex.h"
#include "cutlass/quaternion.h"
#include "cutlass/array.h"
#include "cutlass/numeric_types.h"

 

namespace cutlass {
namespace reference {
namespace host {

 

 
template <
  typename TensorL,
  typename TensorR
>
bool TensorEquals(
  TensorL lhs,
  TensorR rhs) {

   
  if (cute::size(lhs) != cute::size(rhs)) {
    return false;
  }

  for (int64_t idx = 0; idx < cute::size(lhs); ++idx) {
    if (lhs(idx) != rhs(idx)) {
      return false;
    }
  }

  return true;
}

 
template <
  typename TensorL,
  typename TensorR
>
bool TensorNotEquals(
  TensorL lhs,
  TensorR rhs) {

  return TensorEquals(lhs, rhs);
}

 

}  
}  
}  

 
