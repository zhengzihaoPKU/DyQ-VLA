 
#pragma once

#include <cute/config.hpp>

#include <cute/tensor_impl.hpp>
#include <cute/algorithm/prefer.hpp>

namespace cute
{

 
 
 
template <class Engine, class Layout, class T>
CUTE_HOST_DEVICE
void
fill(Tensor<Engine, Layout>&& tensor, T const& value)
{
  return fill(tensor, value);
}

namespace detail
{

 
template <class Engine, class Layout, class T>
CUTE_HOST_DEVICE
auto
fill(Tensor<Engine, Layout>& tensor, T const& value, prefer<1>)
    -> decltype(fill(tensor.data(), value))
{
  fill(tensor.data(), value);
}

 
template <class Engine, class Layout, class T>
CUTE_HOST_DEVICE
void
fill(Tensor<Engine, Layout>& tensor, T const& value, prefer<0>)
{
  CUTE_UNROLL
  for (int i = 0; i < size(tensor); ++i) {
    tensor(i) = value;
  }
}

}  

template <class Engine, class Layout, class T>
CUTE_HOST_DEVICE
void
fill(Tensor<Engine, Layout>& tensor, T const& value)
{
  return detail::fill(tensor, value, prefer<1>{});
}

}  
