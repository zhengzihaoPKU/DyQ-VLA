 
#pragma once

#include <cute/config.hpp>     

#include <cutlass/complex.h>   

namespace cute
{

using cutlass::complex;
using cutlass::is_complex;
using cutlass::RealType;
using cutlass::real;
using cutlass::imag;
using cutlass::conj;

template <class T>
static constexpr auto is_complex_v = is_complex<T>::value;

 
template <class D, class A, class B, class C>
CUTE_HOST_DEVICE constexpr
void
fma(complex<D>      & d,
    complex<A> const& a,
    complex<B> const& b,
    complex<C> const& c)
{
  fma(d.real(),  a.real(), b.real(), c.real());
  fma(d.imag(),  a.real(), b.imag(), c.imag());
  fma(d.real(), -a.imag(), b.imag(), d.real());
  fma(d.imag(),  a.imag(), b.real(), d.imag());
}

 
template <class A, class B, class C>
CUTE_HOST_DEVICE constexpr
void
fma(complex<A> const& a,
    complex<B> const& b,
    complex<C>      & c)
{
  return fma(c, a, b, c);
}

}  
