 
 

#pragma once

#include "cutlass/cutlass.h"
#include "cutlass/array.h"

 

namespace cutlass {

 

 
template <typename Element_, int N>
struct ArrayPlanarComplex {

   
  using Element = Element_;

   
  static constexpr size_t kElements = N;

   
  using ArrayReal = cutlass::Array<Element, N>;

public:
   
  ArrayReal real;

   
  ArrayReal imag;

public:
   
  CUTLASS_HOST_DEVICE
  void clear() {
    real.clear();
    imag.clear();
  }
};

 

 
template <typename Element, int N>
CUTLASS_HOST_DEVICE
ArrayPlanarComplex<Element, N> 
make_ArrayPlanarComplex(Array<Element, N> const &real, Array<Element, N> const &imag) {
  return ArrayPlanarComplex<Element, N>{real, imag};
}

 

}  

 
