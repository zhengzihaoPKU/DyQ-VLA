 
#pragma once

#include <cute/arch/copy_sm75.hpp>
#include <cute/atom/copy_traits.hpp>

#include <cute/layout.hpp>

namespace cute
{

template <>
struct Copy_Traits<SM75_U32x1_LDSM_N>
{
   
  using ThrID = Layout<_32>;

   
  using SrcLayout = Layout<Shape <Shape <  _8,_4>,_128>,
                           Stride<Stride<_128,_0>,  _1>>;
   
  using DstLayout = Layout<Shape <_32,_32>,
                           Stride<_32, _1>>;

   
  using RefLayout = DstLayout;
};

template <>
struct Copy_Traits<SM75_U32x2_LDSM_N>
{
   
  using ThrID = Layout<_32>;

   
  using SrcLayout = Layout<Shape <Shape < _16,_2>,_128>,
                           Stride<Stride<_128,_0>,  _1>>;
   
  using DstLayout = Layout<Shape <_32,Shape <_32,   _2>>,
                           Stride<_32,Stride< _1,_1024>>>;

   
  using RefLayout = DstLayout;
};

template <>
struct Copy_Traits<SM75_U32x4_LDSM_N>
{
   
  using ThrID = Layout<_32>;

   
  using SrcLayout = Layout<Shape < _32,_128>,
                           Stride<_128,  _1>>;
   
  using DstLayout = Layout<Shape <_32,Shape <_32,   _4>>,
                           Stride<_32,Stride< _1,_1024>>>;

   
  using RefLayout = DstLayout;
};

template <>
struct Copy_Traits<SM75_U16x2_LDSM_T>
{
   
  using ThrID = Layout<_32>;

   
  using SrcLayout = Layout<Shape <Shape <  _8,_4>,_128>,
                           Stride<Stride<_128,_0>,  _1>>;
   
  using DstLayout = Layout<Shape <Shape <  _4, _8>,Shape <_16,  _2>>,
                           Stride<Stride<_256,_16>,Stride< _1,_128>>>;

   
  using RefLayout = DstLayout;
};

template <>
struct Copy_Traits<SM75_U16x4_LDSM_T>
{
   
  using ThrID = Layout<_32>;

   
  using SrcLayout = Layout<Shape <Shape < _16,_2>,_128>,
                           Stride<Stride<_128,_0>,  _1>>;
   
  using DstLayout = Layout<Shape <Shape <  _4, _8>,Shape <_16,  _2,   _2>>,
                           Stride<Stride<_256,_16>,Stride< _1,_128,_1024>>>;

   
  using RefLayout = DstLayout;
};

template <>
struct Copy_Traits<SM75_U16x8_LDSM_T>
{
   
  using ThrID = Layout<_32>;

   
  using SrcLayout = Layout<Shape < _32,_128>,
                           Stride<_128,  _1>>;
   
  using DstLayout = Layout<Shape <Shape <  _4, _8>,Shape <_16,  _2,   _4>>,
                           Stride<Stride<_256,_16>,Stride< _1,_128,_1024>>>;

   
  using RefLayout = DstLayout;
};

}  
