 
 

#pragma once

#include "cutlass/cutlass.h"

 

namespace cutlass {

 

 
template <typename T>
struct sizeof_bits {
  static constexpr int value = int(sizeof(T) * 8);
};

template <typename T>
struct sizeof_bits<T const>: sizeof_bits<T> {};

template <>
struct sizeof_bits<void> {
  static constexpr int value = 0;
};

 

 
template <class R = int, class T>
CUTLASS_HOST_DEVICE
constexpr
R
bits_to_bytes(T bits) {
  return (R(bits) + R(7)) / R(8);
}

 
template <class R = int, class T>
CUTLASS_HOST_DEVICE
constexpr
R
bytes_to_bits(T bytes) {
  return R(bytes) * R(8);
}

 

template <class T>
struct is_subbyte {
  static constexpr bool value = sizeof_bits<T>::value < 8;
};

template <class T>
struct is_subbyte<T const> : is_subbyte<T> {};

}   

 
