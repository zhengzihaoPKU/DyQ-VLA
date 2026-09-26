 
 

 
#pragma once

#include "cutlass/layout/tensor.h"
#include "cute/atom/copy_traits_sm100_im2col.hpp"
#include "cutlass/arch/mma.h"
#include "cutlass/conv/convolution.h"
#include "cutlass/conv/dispatch_policy.hpp"
#include "cutlass/detail/layout.hpp"
#include "cutlass/conv/collective/builders/sm90_common.inl"
#include "cutlass/gemm/collective/builders/sm100_common.inl"

 

namespace cutlass::conv::collective::detail {

 

 
template<
  class GmemTiledCopy_,
  class SmemLayoutAtom_,
  class TmemLayoutAtom_ = void
>
struct Sm100ImplicitGemmTileTraits {
  using GmemTiledCopy = GmemTiledCopy_;
  using SmemLayoutAtom = SmemLayoutAtom_;
  using TmemLayoutAtom = TmemLayoutAtom_;
};

template <class ClusterShapeMNK, class AtomThrId>
constexpr auto
sm100_cluster_shape_to_im2col_tma_atom_A(ClusterShapeMNK cluster_shape_mnk, AtomThrId atom_thr_id) {
  static_assert(cute::rank(cluster_shape_mnk) == 3);
  constexpr bool IsDynamicCluster = not cute::is_static_v<ClusterShapeMNK>;

  if constexpr (cute::size(atom_thr_id) == 2) {
    if constexpr (!IsDynamicCluster) {
      static_assert(cute::size<0>(cluster_shape_mnk) % 2 == 0, "Cluster shape not divisible by MMA size");
      if constexpr (cute::size<1>(cluster_shape_mnk) == 1) {
        return cute::SM100_TMA_2SM_LOAD_IM2COL{};
      }
      else {
        return cute::SM100_TMA_2SM_LOAD_IM2COL_MULTICAST{};
      }
    }
    else {
      return cute::SM100_TMA_2SM_LOAD_IM2COL_MULTICAST{};
    }
  }
  else if constexpr (size(atom_thr_id) == 1) {
    if constexpr (!IsDynamicCluster) {
      return detail::sm90_cluster_shape_to_im2col_tma_atom(cute::size<1>(cluster_shape_mnk));
    }
    else {
       
       
      return detail::sm90_cluster_shape_to_im2col_tma_atom(cute::Int<2>{});
    }
  }
  else {
    static_assert(cutlass::detail::dependent_false<ClusterShapeMNK>,
        "Unsupported Configuration for SM100 TMA");
  }
}

template <class ClusterShapeMNK, class AtomThrId>
constexpr auto
sm100_cluster_shape_to_im2col_tma_atom_B(ClusterShapeMNK cluster_shape_mnk, AtomThrId atom_thr_id) {
  static_assert(cute::rank(cluster_shape_mnk) == 3);
  constexpr bool IsDynamicCluster = not cute::is_static_v<ClusterShapeMNK>;

  if constexpr (cute::size(atom_thr_id) == 2) {
    if constexpr (!IsDynamicCluster) {
      static_assert(cute::size<0>(cluster_shape_mnk) % 2 == 0, "Cluster shape not divisible by MMA size");
      if constexpr (cute::size<0>(cluster_shape_mnk) == 2) {
        return cute::SM100_TMA_2SM_LOAD_IM2COL{};
      }
      else {
        return cute::SM100_TMA_2SM_LOAD_IM2COL_MULTICAST{};
      }
    }
    else {
      return cute::SM100_TMA_2SM_LOAD_IM2COL_MULTICAST{};
    }
  } else if constexpr (size(atom_thr_id) == 1) {
    if constexpr (!IsDynamicCluster) {
      return detail::sm90_cluster_shape_to_im2col_tma_atom(cute::size<0>(cluster_shape_mnk));
    }
    else {
       
       
      return detail::sm90_cluster_shape_to_im2col_tma_atom(cute::Int<2>{});
    }
  }
  else {
    static_assert(cutlass::detail::dependent_false<ClusterShapeMNK>,
        "Unsupported Configuration for SM100 TMA");
  }
}

template<
  class ElementA,
  class ElementB,
  class ElementAccumulator,
  class TileShape_MNK,
  class ClusterShape_MNK,
  UMMA::Major UmmaMajorA,
  UMMA::Major UmmaMajorB,
  class KernelScheduleType
>
constexpr auto
sm100_make_tiled_mma() {
   
  if constexpr (cute::is_same_v<KernelScheduleType, KernelImplicitTmaWarpSpecialized2SmSm100>) {
    return cutlass::gemm::collective::detail::sm100_make_2sm_trivial_tiled_mma<
                ElementA, ElementB, ElementAccumulator,
                TileShape_MNK, ClusterShape_MNK, UmmaMajorA, UmmaMajorB>();
  }
   
  else if constexpr (cute::is_same_v<KernelScheduleType, KernelImplicitTmaWarpSpecialized1SmSm100>) {
    return cutlass::gemm::collective::detail::sm100_make_1sm_trivial_tiled_mma<
                ElementA, ElementB, ElementAccumulator,
                TileShape_MNK, ClusterShape_MNK, UmmaMajorA, UmmaMajorB>();
  }
   
  else if constexpr (cute::is_same_v<KernelScheduleType, KernelScheduleAuto>) {
     
    if constexpr (cute::is_static_v<ClusterShape_MNK>) {
       
       
      if constexpr (cute::size<0>(ClusterShape_MNK{}) % 2 == 0 &&
                    cute::size<0>(TileShape_MNK{}) % 128 == 0) {
        return cutlass::gemm::collective::detail::sm100_make_2sm_trivial_tiled_mma<
                  ElementA, ElementB, ElementAccumulator,
                  TileShape_MNK, ClusterShape_MNK, UmmaMajorA, UmmaMajorB>();
      }
      else {
        return cutlass::gemm::collective::detail::sm100_make_1sm_trivial_tiled_mma<
                  ElementA, ElementB, ElementAccumulator,
                  TileShape_MNK, ClusterShape_MNK, UmmaMajorA, UmmaMajorB>();
      }
     
    }
    else {
        return cutlass::gemm::collective::detail::sm100_make_1sm_trivial_tiled_mma<
                  ElementA, ElementB, ElementAccumulator,
                  TileShape_MNK, ClusterShape_MNK, UmmaMajorA, UmmaMajorB>();
    }
  }
  else {
    static_assert(cutlass::detail::dependent_false<ElementA>,
        "Unsupported policy for SM100 collective builder.");
  }
}

 

}  

 
