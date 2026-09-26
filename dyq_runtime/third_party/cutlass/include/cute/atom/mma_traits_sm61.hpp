 
#pragma once

#include <cute/arch/mma_sm61.hpp>

#include <cute/atom/mma_traits.hpp>
#include <cute/layout.hpp>

namespace cute
{

template <>
struct MMA_Traits<SM61_DP4A>
{
  using ValTypeD = int32_t;
  using ValTypeA = int8_t;
  using ValTypeB = int8_t;
  using ValTypeC = int32_t;

  using Shape_MNK = Shape<_1,_1,_4>;
  using ThrID   = Layout<_1>;
  using ALayout = Layout<Shape<_1,_4>>;
  using BLayout = Layout<Shape<_1,_4>>;
  using CLayout = Layout<Shape<_1,_1>>;
};

 

template <>
struct MMA_Traits<SM61_DP2A>
{
  using ValTypeD = int32_t;
  using ValTypeA = int16_t;
  using ValTypeB = int16_t;
  using ValTypeC = int32_t;

  using Shape_MNK = Shape<_1,_1,_2>;
  using ThrID   = Layout<_1>;
  using ALayout = Layout<Shape<_1,_2>>;
  using BLayout = Layout<Shape<_1,_2>>;
  using CLayout = Layout<Shape<_1,_1>>;
};

}  
