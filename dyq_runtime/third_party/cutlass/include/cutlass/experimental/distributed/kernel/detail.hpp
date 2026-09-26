 
 

#pragma once

#include "cutlass/cutlass.h"

 

namespace cutlass::distributed::kernel::detail {

 
 
 
 

CUTLASS_DEVICE
void ld_without_cache(uint64_t& val, void const * ptr) {
  asm volatile(
      "{\n"
      "  ld.global.cv.u64 %0, [%1];\n"
      "}\n"
      : "=l"(val)
      : "l"(ptr));
}

CUTLASS_DEVICE
void ld_without_cache(uint32_t& val, void const * ptr) {
  asm volatile(
      "{\n"
      "  ld.global.cv.u32 %0, [%1];\n"
      "}\n"
      : "=r"(val)
      : "l"(ptr));
}

}  

 


