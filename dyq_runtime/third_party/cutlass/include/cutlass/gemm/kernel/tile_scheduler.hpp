 

#pragma once

 

#include "cutlass/arch/arch.h"
#include "cutlass/detail/dependent_false.hpp"

 

namespace cutlass::gemm {

 
 
 

struct PersistentScheduler { };

struct StreamKScheduler { };

struct GroupScheduler { };  

struct DynamicPersistentScheduler { };

struct StaticPersistentScheduler { };

}  
 

#include "cutlass/gemm/kernel/sm90_tile_scheduler.hpp"
#include "cutlass/gemm/kernel/sm100_static_tile_scheduler.hpp" 

#include "cutlass/gemm/kernel/sm90_tile_scheduler_stream_k.hpp"
#include "cutlass/gemm/kernel/sm90_tile_scheduler_group.hpp"
#include "cutlass/gemm/kernel/sm100_tile_scheduler.hpp"            
#include "cutlass/gemm/kernel/sm100_tile_scheduler_stream_k.hpp"   
#include "cutlass/gemm/kernel/sm100_tile_scheduler_group.hpp"      
 

namespace cutlass::gemm::kernel::detail {

 
 
 

template <
  class TileSchedulerTag,
  class ArchTag,
  class TileShape,
  class ClusterShape
  , uint32_t SchedulerPipelineStageCount = 2 
  , class ProblemShapeType = void
>
struct TileSchedulerSelector {
  static_assert(cutlass::detail::dependent_false<ArchTag>,
      "Could not select a tile scheduler for given parameters.");
};

template <
  class ArchTag,
  class TileShape,
  class ClusterShape
  , uint32_t SchedulerPipelineStageCount     
>
struct TileSchedulerSelector<
    PersistentScheduler,
    ArchTag,
    TileShape,
    ClusterShape
    , SchedulerPipelineStageCount              
  > {
  using Scheduler = PersistentTileSchedulerSm90;
};

 
template <
  class ArchTag,
  class TileShape,
  class ClusterShape
  , uint32_t SchedulerPipelineStageCount     
>
struct TileSchedulerSelector<
    void,
    ArchTag,
    TileShape,
    ClusterShape
    , SchedulerPipelineStageCount              
  > {
  using Scheduler = typename TileSchedulerSelector<
      PersistentScheduler,
      ArchTag,
      TileShape,
      ClusterShape
      , SchedulerPipelineStageCount            
  >::Scheduler;
};

template <
  class TileShape,
  class ClusterShape
  , uint32_t SchedulerPipelineStageCount     
>
struct TileSchedulerSelector<
    StreamKScheduler,
    arch::Sm90,
    TileShape,
    ClusterShape
    , SchedulerPipelineStageCount              
  > {
  using Scheduler = PersistentTileSchedulerSm90StreamK<TileShape, ClusterShape>;
};

template <
  class ArchTag,
  class TileShape,
  class ClusterShape, 
  uint32_t SchedulerPipelineStageCount     
>
struct TileSchedulerSelector<
    StaticPersistentScheduler,
    ArchTag,
    TileShape,
    ClusterShape
    , SchedulerPipelineStageCount              
  > {
  using Scheduler = PersistentTileSchedulerSm90;
};

template <
  class TileShape,
  class ClusterShape, 
  uint32_t SchedulerPipelineStageCount, 
  class GroupProblemShape
>
struct TileSchedulerSelector<
    GroupScheduler,
    arch::Sm90,
    TileShape,
    ClusterShape
    , SchedulerPipelineStageCount              
    , GroupProblemShape
  > {
  using Scheduler = PersistentTileSchedulerSm90Group<GroupProblemShape, SchedulerPipelineStageCount>;
};

template <class TileShape, class ClusterShape, uint32_t SchedulerPipelineStageCount>
struct TileSchedulerSelector<
    PersistentScheduler,
    arch::Sm100,
    TileShape,
    ClusterShape,
    SchedulerPipelineStageCount> {
  using Scheduler = PersistentTileSchedulerSm100<
                        ClusterShape,
                        SchedulerPipelineStageCount>;
};

 
template <class TileShape,
  class ClusterShape,
  uint32_t SchedulerPipelineStageCount,
  class ProblemShape>
struct TileSchedulerSelector<
    PersistentScheduler,
    arch::Sm100,
    TileShape,
    ClusterShape,
    SchedulerPipelineStageCount,
    ProblemShape> {
  using Scheduler = PersistentTileSchedulerSm100<
                        ClusterShape,
                        SchedulerPipelineStageCount>;
};

 
template <class TileShape, class ClusterShape, uint32_t SchedulerPipelineStageCount>
struct TileSchedulerSelector<
    void,
    arch::Sm100,
    TileShape,
    ClusterShape,
    SchedulerPipelineStageCount> {
    using Scheduler = PersistentTileSchedulerSm100<
                ClusterShape,
                SchedulerPipelineStageCount
                >;
};

 
 
template <class TileShape,
  class ClusterShape,
  uint32_t SchedulerPipelineStageCount,
  class ProblemShape>
struct TileSchedulerSelector<
    void,
    arch::Sm100,
    TileShape,
    ClusterShape,
    SchedulerPipelineStageCount,
    ProblemShape> {
  using Scheduler = typename TileSchedulerSelector<
      PersistentScheduler,
      arch::Sm100,
      TileShape,
      ClusterShape,
      SchedulerPipelineStageCount>::Scheduler;
};

 
template <
  class TileShape,
  class ClusterShape,
  uint32_t SchedulerPipelineStageCount,
  class GroupProblemShape
>
struct TileSchedulerSelector<
    GroupScheduler,
    arch::Sm100,
    TileShape,
    ClusterShape,
    SchedulerPipelineStageCount,
    GroupProblemShape
  > {
  using Scheduler = PersistentTileSchedulerSm100Group<GroupProblemShape, SchedulerPipelineStageCount>;
};

 
template <class TileShape, class ClusterShape, uint32_t SchedulerPipelineStageCount>
struct TileSchedulerSelector<
    StreamKScheduler,
    arch::Sm100,
    TileShape,
    ClusterShape,
    SchedulerPipelineStageCount> {
  using Scheduler = PersistentTileSchedulerSm100StreamK<
                        TileShape,
                        ClusterShape,
                        SchedulerPipelineStageCount>;
};

 
template <class TileShape, class ClusterShape, uint32_t SchedulerPipelineStageCount>
struct TileSchedulerSelector<
    DynamicPersistentScheduler,
    arch::Sm100,
    TileShape,
    ClusterShape,
    SchedulerPipelineStageCount> {
  using Scheduler = PersistentTileSchedulerSm100<
                        ClusterShape,
                        SchedulerPipelineStageCount>;
};

template <
  class TileShape,
  class ClusterShape,
  uint32_t SchedulerPipelineStageCount
>
struct TileSchedulerSelector<
    StaticPersistentScheduler,
    arch::Sm100,
    TileShape,
    ClusterShape,
    SchedulerPipelineStageCount> {
  using Scheduler = StaticPersistentTileScheduler100;
};

 
template <class TileShape, class ClusterShape, uint32_t SchedulerPipelineStageCount>
struct TileSchedulerSelector<
    void,
    arch::Sm120,
    TileShape,
    ClusterShape,
    SchedulerPipelineStageCount> {
    using Scheduler = PersistentTileSchedulerSm100<
                ClusterShape,
                SchedulerPipelineStageCount
                >;
};

 
template <class TileShape, class ClusterShape, uint32_t SchedulerPipelineStageCount>
struct TileSchedulerSelector<
    PersistentScheduler,
    arch::Sm120,
    TileShape,
    ClusterShape,
    SchedulerPipelineStageCount> {
  using Scheduler = PersistentTileSchedulerSm100<ClusterShape, SchedulerPipelineStageCount>;
};


 
template <class TileShape, class ClusterShape, uint32_t SchedulerPipelineStageCount>
struct TileSchedulerSelector<
    StreamKScheduler,
    arch::Sm120,
    TileShape,
    ClusterShape,
    SchedulerPipelineStageCount> {
  using Scheduler = PersistentTileSchedulerSm100StreamK<
                        TileShape,
                        ClusterShape,
                        SchedulerPipelineStageCount>;
};

 
template <
  class TileShape,
  class ClusterShape, 
  uint32_t SchedulerPipelineStageCount, 
  class GroupProblemShape
>
struct TileSchedulerSelector<
    GroupScheduler,
    arch::Sm120,
    TileShape,
    ClusterShape,
    SchedulerPipelineStageCount,
    GroupProblemShape
  > {
  using Scheduler = PersistentTileSchedulerSm90Group<GroupProblemShape, SchedulerPipelineStageCount>;
};

 

}  

 
