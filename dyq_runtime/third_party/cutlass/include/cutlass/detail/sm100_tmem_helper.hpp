 



 

#pragma once

#include "cute/tensor.hpp"
#include "cute/atom/mma_atom.hpp"


namespace cutlass::detail{
constexpr uint32_t TmemColMask = 0x0000'FFFF;

template <class TmemTensor>
CUTE_HOST_DEVICE
static constexpr auto find_tmem_tensor_col_offset(TmemTensor tensor) {
  using namespace cute;
  return cosize(recast<uint32_t>(tensor).layout()) & TmemColMask;
}

template <int AccumulatorPipelineStageCount, bool IsOverlappingAccum,
          class TiledMma, class AccumulatorShape,
          class EpilogueTile>
CUTE_HOST_DEVICE 
static constexpr auto make_sm100_accumulator(TiledMma tiled_mma, AccumulatorShape acc_shape, EpilogueTile epilogue_tile) {
  using namespace cute;
  static_assert(rank(acc_shape) == 3 || (rank(acc_shape) == 4 && IsOverlappingAccum == false), 
    "Expect a rank >= 3 accumulator shape compatible with an SM100 tiled mma, Overlapping accumulators is only available for non-complex kernels");
  if constexpr (IsOverlappingAccum) {
    Tensor accumulators_tmp = TiledMma::make_fragment_C(append(acc_shape, Int<2>{}));
    return make_tensor(
        accumulators_tmp.data(),
        shape(accumulators_tmp),
        replace<3>(
            stride(accumulators_tmp),
            Int<(256 - size<1>(EpilogueTile{})) * stride<0, 1>(accumulators_tmp.layout())>{}));
  } else {
    return TiledMma::make_fragment_C(append(
        acc_shape,
        Int<AccumulatorPipelineStageCount>{}));   
  }
}
}  
