 
 

#pragma once

#include "cutlass/cutlass.h"
#include "cutlass/arch/grid_dependency_control.h"

#include "cutlass/experimental/distributed/kernel/detail.hpp"

namespace cutlass::distributed::kernel {

template <int NP, typename IntType, int Iterations, typename FlagType>
__global__ void full_barrier_kernel(
    cutlass::Array<IntType*, NP> device_arrival_ptrs,
    cutlass::Array<FlagType*, Iterations> iteration_flag_ptrs,
    IntType device_idx) {

  arch::launch_dependent_grids();
  arch::wait_on_dependent_grids();

  CUTLASS_PRAGMA_UNROLL
  for (FlagType i = 0; i < Iterations; ++i) {
    iteration_flag_ptrs[i][0] = static_cast<FlagType>(0);
  }

  IntType val = 1;
  IntType max_val = static_cast<IntType>(NP - 1);

  CUTLASS_PRAGMA_UNROLL
  for (IntType d = 0; d < NP; ++d) {
    if (d != device_idx) {
      atomicAdd(device_arrival_ptrs[d], val);
    }
  }

  IntType curr_val = 0;
  detail::ld_without_cache(curr_val, device_arrival_ptrs[device_idx]);
  while (curr_val < max_val) {
    __nanosleep(40);
    detail::ld_without_cache(curr_val, device_arrival_ptrs[device_idx]);
  }

  atomicSub(device_arrival_ptrs[device_idx], max_val);
}

}  

