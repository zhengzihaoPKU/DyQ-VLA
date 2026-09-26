 
 
#pragma once

#include "cutlass/cutlass.h"
#include "cutlass/array.h"

namespace cutlass {
namespace reference {
namespace detail {

 

 
#pragma hd_warning_disable   
                             
template <typename Atype, typename Btype, typename Ctype>
CUTLASS_HOST_DEVICE
Ctype inner_product(Atype a, Btype b, Ctype c) {
  return Ctype(a) * Ctype(b) + c;
}

 
template <>
CUTLASS_HOST_DEVICE
int inner_product<Array<bin1_t, 32>, Array<bin1_t, 32>, int>(
    Array<bin1_t, 32> a,
    Array<bin1_t, 32> b,
    int c) {

  int accum = 0;
  for (int bit = 0; bit < 32; bit++) {
    accum += a[bit] ^ b[bit];
  }
  return accum + c;
}

 

 

template <typename SrcType, typename DstType>
struct Cast {
   
#pragma hd_warning_disable   
                             
  CUTLASS_HOST_DEVICE
  static DstType apply(SrcType src) { return static_cast<DstType>(src); };
};

template <>
struct Cast<float, int8_t> {
  CUTLASS_HOST_DEVICE
  static int8_t apply(float src) {
     
    return static_cast<int8_t>(fmaxf(-128.f, fminf(127.f, src)));
  };
};

template <>
struct Cast<float, uint8_t> {
  CUTLASS_HOST_DEVICE
  static uint8_t apply(float src) {
     
    return static_cast<uint8_t>(fmaxf(0.f, fminf(255.f, src)));
  };
};

 

}  
}  
}  

