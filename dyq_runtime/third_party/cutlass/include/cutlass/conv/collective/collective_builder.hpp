 
#pragma once

#include "cutlass/detail/dependent_false.hpp"
#include "cutlass/conv/collective/collective_conv.hpp"

 

namespace cutlass::conv::collective {

 

 
template<int num_stages>
struct StageCount {
  static constexpr int value = num_stages;

  StageCount() = default;
  explicit StageCount(cute::Int<num_stages>) {}
};

template<int carveout_bytes>
struct StageCountAutoCarveout {
  static constexpr int bytes = carveout_bytes;

  StageCountAutoCarveout() = default;
  explicit StageCountAutoCarveout(cute::Int<carveout_bytes>) {}
};

 
 
struct KernelScheduleAuto {};

 

template <
  class ArchTag,
  class OpClass,
  conv::Operator,
  class ElementA,
  class GmemLayoutA,
  int AlignmentA,
  class ElementB,
  class GmemLayoutB,
  int AlignmentB,
  class ElementAccumulator,
  class TileShape_MNK,
  class ClusterShape_MNK,
  class StageCountType,
  class KernelScheduleType,
  class Enable = void
>
struct CollectiveBuilder {
  static_assert(cutlass::detail::dependent_false<ElementA>, "Could not build a collective for given parameters.");
};

 

}  

 

#include "builders/sm90_gmma_builder.inl"
#include "builders/sm100_umma_builder.inl" 
 
