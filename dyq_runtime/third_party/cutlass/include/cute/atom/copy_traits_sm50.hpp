 
#pragma once

#include <cute/arch/copy_sm50.hpp>
#include <cute/atom/copy_traits.hpp>

#include <cute/layout.hpp>

namespace cute
{

template <>
struct Copy_Traits<SM50_Shuffle_U32_2x2Trans_XOR1>
{
   
  using ThrID = Layout<_32>;

   
  using SrcLayout = Layout<Shape <_32,_64>,
                           Stride<_64, _1>>;
   
  using DstLayout = Layout<Shape <Shape < _2,  _16>,Shape <_32,  _2>>,
                           Stride<Stride<_32, _128>,Stride< _1, _64>>>;

   
  using RefLayout = SrcLayout;
};

template <>
struct Copy_Traits<SM50_Shuffle_U32_2x2Trans_XOR4>
{
   
  using ThrID = Layout<_32>;
 
   
  using SrcLayout = Layout<Shape <_32,_64>,
                           Stride<_64, _1>>;
   
  using DstLayout = Layout<Shape <Shape < _4,  _2,   _4>, Shape<_32,   _2>>,
                           Stride<Stride<_64, _32, _512>,Stride< _1, _256>>>;

   
  using RefLayout = SrcLayout;
};

}  
