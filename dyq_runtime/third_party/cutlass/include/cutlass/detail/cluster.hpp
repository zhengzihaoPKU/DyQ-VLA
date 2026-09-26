 

#pragma once



#include "cute/container/tuple.hpp"
#include "cute/arch/cluster_sm90.hpp"
#include "cutlass/trace.h"
#include "cute/layout.hpp"  
#include "cutlass/trace.h"  

 

namespace cutlass::detail {

 
 
template <class ClusterShape>
CUTLASS_HOST_DEVICE
static auto
select_cluster_shape(ClusterShape cluster_shape, dim3 dynamic_cluster_shape) {
  return cute::conditional_return<not cute::is_static_v<ClusterShape>>(
    make_shape(static_cast<int>(dynamic_cluster_shape.x), static_cast<int>(dynamic_cluster_shape.y), cute::Int<1>{}),
    cluster_shape);
}

template <class ClusterShape>
CUTLASS_DEVICE
static auto
select_cluster_shape(ClusterShape cluster_shape) {
  if constexpr (cute::is_static_v<ClusterShape>) {
    return cluster_shape;
  }
  else {
    dim3 dynamic_cluster_shape = cute::cluster_shape();
    return make_shape(static_cast<int>(dynamic_cluster_shape.x), static_cast<int>(dynamic_cluster_shape.y), cute::Int<1>{});
  }
}

 
template <class AtomThrShapeMNK>
CUTLASS_HOST_DEVICE
bool
preferred_cluster_can_implement(dim3 cluster_shape, dim3 cluster_shape_fallback) {
  bool implementable{true};

   
  auto AtomThrShapeM = cute::size<0>(AtomThrShapeMNK{});
  implementable &= (cluster_shape.x > 0 && cluster_shape.y > 0 && cluster_shape.z > 0);
  implementable &= (cluster_shape.x % AtomThrShapeM == 0);

  implementable &= (cluster_shape_fallback.x > 0 && cluster_shape_fallback.y > 0 && cluster_shape_fallback.z > 0);
  implementable &= (cluster_shape_fallback.x % AtomThrShapeM == 0);

   
  implementable &= ispow2(cluster_shape.x) &&
                   ispow2(cluster_shape.y) &&
                   ispow2(cluster_shape.z);

  implementable &= ispow2(cluster_shape_fallback.x) &&
                   ispow2(cluster_shape_fallback.y) &&
                   ispow2(cluster_shape_fallback.z);

  return implementable;
}

}  

 
