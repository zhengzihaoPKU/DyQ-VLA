 
 

#pragma once

#include "cutlass/cutlass.h"

 

namespace cutlass {
namespace gemm {
namespace threadblock {

 

 
CUTLASS_DEVICE
int RematerializeThreadIdxX() {
  return threadIdx.x;
}

 
CUTLASS_DEVICE
int RematerializeThreadIdxY() {
  return threadIdx.y;
}

 
CUTLASS_DEVICE
int RematerializeThreadIdxZ() {
  return threadIdx.z;
}

 
CUTLASS_DEVICE
int RematerializeBlockIdxX() {
  return blockIdx.x;
}

 
CUTLASS_DEVICE
int RematerializeBlockIdxY() {
  return blockIdx.y;
}

 
CUTLASS_DEVICE
int RematerializeBlockIdxZ() {
  return blockIdx.z;
}

 
CUTLASS_DEVICE
int RematerializeBlockDimX() {
  return blockDim.x;
}

 
CUTLASS_DEVICE
int RematerializeBlockDimY() {
  return blockDim.y;
}

 
CUTLASS_DEVICE
int RematerializeBlockDimZ() {
  return blockDim.z;
}

 

}  
}  
}  


