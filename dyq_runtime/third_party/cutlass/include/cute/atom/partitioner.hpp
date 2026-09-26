 

#pragma once

#if defined(__CUDACC_RTC__)
#include <cuda/std/type_traits>
#else
#include <type_traits>
#endif

#include <cute/config.hpp>
#include <cute/tensor.hpp>

namespace cute {

 
 
 

template <class Layout_TV_,     
          class Tiler_MN_>      
struct TV_Tiler
{
  using Tiler_MN       = Tiler_MN_;
  using TiledLayout_TV = Layout_TV_;

   
   
   
   
   
   
   
   
   
  template <class Tensor>
  CUTE_HOST_DEVICE constexpr static
  auto
  apply(Tensor&& tensor)
  {
     

     
    return zipped_divide(tensor, Tiler_MN{}).compose(TiledLayout_TV{}, _);
  }

  template <class SliceCoord>
  struct TV_Partitioner
  {
    SliceCoord coord_;

    template <class TargetTensor>
    CUTE_HOST_DEVICE
    auto
    partition(TargetTensor&& target) {
      Tensor thr_tensor = make_tensor(static_cast<TargetTensor&&>(target).data(), apply(target.layout()));
      return thr_tensor(coord_, repeat<rank_v<TargetTensor>>(_));
    }
  };

  template <class SliceCoord>
  CUTE_HOST_DEVICE static
  auto
  get_slice(SliceCoord const& coord)
  {
    return TV_Partitioner<SliceCoord>{coord};
  }
};

template <class Layout_TV,
          class Tiler_MN>
CUTE_HOST_DEVICE
auto
make_tiler_impl(Layout_TV const&,
                Tiler_MN  const&)
{
  return TV_Tiler<Layout_TV, Tiler_MN>{};
}

}
