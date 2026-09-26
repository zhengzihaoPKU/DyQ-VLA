 
 

#pragma once

#include <cutlass/detail/helper_macros.hpp>  

namespace cutlass {

 
template <typename T>
struct RealType {
  using Type = T;

   
  static int const kExtent = 1;

CUTLASS_HOST_DEVICE
  static T from_real(double x) {
    return static_cast<T>(x);
  }
};

template <typename T>
CUTLASS_HOST_DEVICE
static T from_real(double r) {
  return T(r);
}


}  
