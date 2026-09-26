 
 

#pragma once

#include "cutlass/arch/array.h"
#include "cutlass/arch/numeric_types.h"

namespace cutlass {
namespace arch {

 

 
 
 

CUTLASS_HOST_DEVICE
template <typename T, int N>
Array<T, N> operator*(Array<T, N> const &a, Array<T, N> const &b) {
  Array<T, N> d;
  CUTLASS_PRAGMA_UNROLL
  for (int i = 0; i < N; ++i) {
    d[i] = a[i] * b[i];
  }
  return d;
}

CUTLASS_HOST_DEVICE
template <typename T, int N>
Array<T, N> operator+(Array<T, N> const &a, Array<T, N> const &b) {
  Array<T, N> d;
  CUTLASS_PRAGMA_UNROLL
  for (int i = 0; i < N; ++i) {
    d[i] = a[i] + b[i];
  }
  return d;
}

CUTLASS_HOST_DEVICE
template <typename T, int N>
Array<T, N> operator-(Array<T, N> const &a, Array<T, N> const &b) {
  Array<T, N> d;
  CUTLASS_PRAGMA_UNROLL
  for (int i = 0; i < N; ++i) {
    d[i] = a[i] - b[i];
  }
  return d;
}

 

 
 
 

CUTLASS_HOST_DEVICE
template <typename T, int N>
Array<T, N> mac(Array<T, N> const &a, Array<T, N> const &b, Array<T, N> const &c) {
  Array<T, N> d;
  CUTLASS_PRAGMA_UNROLL
  for (int i = 0; i < N; ++i) {
    d[i] = a[i] * b[i] + c[i];
  }
  return d;
}

 

 
 
 

CUTLASS_HOST_DEVICE
template <typename Element, typename Accumulator, int N>
Accumulator dot(Array<T, N> const &a, Array<T, N> const &b, Accumulator accum) {
  CUTLASS_PRAGMA_UNROLL
  for (int i = 0; i < N; ++i) {
    accum += a[i] * b[i];
  }
  return accum;
}

 

}  
}  

 

#include "simd_sm60.h"
#include "simd_sm61.h"

 
