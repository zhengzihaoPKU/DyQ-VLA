 
#pragma once

#include <cute/config.hpp>           
#include <cute/tensor_impl.hpp>      
#include <cute/algorithm/fill.hpp>   

namespace cute
{

 
 
 
template <class Engine, class Layout>
CUTE_HOST_DEVICE
void
clear(Tensor<Engine, Layout>&& tensor)
{
  return clear(tensor);
}

 
 
 
template <class Engine, class Layout>
CUTE_HOST_DEVICE
void
clear(Tensor<Engine, Layout>& tensor)
{
  using T = typename Tensor<Engine,Layout>::value_type;

  fill(tensor, T{});
}

}  
