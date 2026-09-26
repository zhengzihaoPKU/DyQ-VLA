 
 

#pragma once

#include "cutlass/cutlass.h"
#include "cutlass/experimental/distributed/kernel/full_barrier.hpp"

namespace cutlass::distributed::device {

template <int NP, typename IntType, int Iterations, typename FlagType>
void launch_full_barrier(
    cutlass::Array<IntType*, NP> device_arrival_ptrs,
    cutlass::Array<FlagType*, Iterations> iteration_flag_ptrs,
    IntType device_idx,
    cudaStream_t stream,
    bool launch_with_pdl) {

#if (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 4))
   
  cudaLaunchAttribute attributes[1];
  attributes[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attributes[0].val.programmaticStreamSerializationAllowed = 1;

  cudaLaunchConfig_t launch_config;
  launch_config.gridDim = 1;
  launch_config.blockDim = 1;
  launch_config.dynamicSmemBytes = 0;
  launch_config.stream = stream;
  launch_config.attrs = attributes;
  launch_config.numAttrs = launch_with_pdl ? 1 : 0;

  cudaLaunchKernelEx(
      &launch_config,
      cutlass::distributed::kernel::full_barrier_kernel<NP, IntType, Iterations, FlagType>,
      device_arrival_ptrs,
      iteration_flag_ptrs,
      device_idx);
#endif
}

}  

