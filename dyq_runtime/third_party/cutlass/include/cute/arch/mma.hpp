 
#pragma once

#include <cute/config.hpp>            
#include <cute/numeric/complex.hpp>   
#include <cute/numeric/real.hpp>      

namespace cute
{

 
 
 

template <class D, class A = D, class B = A, class C = D>
struct UniversalFMA
{
  using DRegisters = D[1];
  using ARegisters = A[1];
  using BRegisters = B[1];
  using CRegisters = C[1];

  CUTE_HOST_DEVICE static constexpr void
  fma(D      & d,
      A const& a,
      B const& b,
      C const& c)
  {
     
    using cute::fma;
    fma(d, a, b, c);
  }
};

}  
