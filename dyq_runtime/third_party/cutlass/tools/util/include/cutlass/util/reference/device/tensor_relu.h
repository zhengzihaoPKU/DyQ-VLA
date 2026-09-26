 
 

#pragma once

 
#include "cutlass/cutlass.h"
#include "cutlass/tensor_view.h"

#include "cutlass/util/reference/device/tensor_foreach.h"

 

namespace cutlass {
namespace reference {
namespace device {

 
 

namespace detail {

template <
  typename Element,                
  typename Layout>                 
struct TensorReLuFunc {

   
  using TensorView = TensorView<Element, Layout>;

   
  using TensorCoord = typename TensorView::TensorCoord;

   
  struct Params {

     
     
     

    TensorView view;
    Element threshold;


     
     
     

    Params(
      TensorView view_ = TensorView(),
      Element threshold_ = Element(0)
    ):
      view(view_), threshold(threshold_) {

    }
  };

   
   
   

  Params params;

   
   
   

  CUTLASS_DEVICE
  TensorReLuFunc(Params const &params): params(params) {

  }

  CUTLASS_DEVICE
  void operator()(TensorCoord const &coord) {

    Element const & value = params.view.at(coord);
    params.view.at(coord) = (value < params.threshold) ? params.threshold : value;
  }
};

}  

 

 
template <
  typename Element,                
  typename Layout>                 
void TensorReLu(
  TensorView<Element, Layout> view,        
  Element threshold = Element(0)) {          
  
  using Func = detail::TensorReLuFunc<Element, Layout>;
  using Params = typename Func::Params;

  TensorForEach<Func, Layout::kRank, Params>(
    view.extent(),
    Params(view, threshold)
  );
}

 
 

}  
}  
}  
