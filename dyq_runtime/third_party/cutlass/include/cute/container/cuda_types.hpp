 
#pragma once

#include <cute/config.hpp>                      
#include <cute/numeric/integral_constant.hpp>   

namespace cute
{

 
 
 

using dim3 = ::dim3;

 
 
 
template <size_t I>
CUTE_HOST_DEVICE
#if ! defined(_MSC_VER)
constexpr
#endif
uint32_t& get(dim3& a)
{
  static_assert(I < 3, "Index out of range");
  if constexpr (I == 0) {
    return a.x;
  } else if constexpr (I == 1) {
    return a.y;
  } else if constexpr (I == 2) {
    return a.z;
  }

  CUTE_GCC_UNREACHABLE;
}

template <size_t I>
CUTE_HOST_DEVICE
#if ! defined(_MSC_VER)
constexpr
#endif
uint32_t const& get(dim3 const& a)
{
  static_assert(I < 3, "Index out of range");
  if constexpr (I == 0) {
    return a.x;
  } else if constexpr (I == 1) {
    return a.y;
  } else if constexpr (I == 2) {
    return a.z;
  }

  CUTE_GCC_UNREACHABLE;
}

template <size_t I>
CUTE_HOST_DEVICE
#if ! defined(_MSC_VER)
constexpr
#endif
uint32_t&& get(dim3&& a)
{
  static_assert(I < 3, "Index out of range");
  if constexpr (I == 0) {
    return cute::move(a.x);
  } else if constexpr (I == 1) {
    return cute::move(a.y);
  } else if constexpr (I == 2) {
    return cute::move(a.z);
  }

  CUTE_GCC_UNREACHABLE;
}

 
template <>
struct tuple_size<dim3>
    : integral_constant<size_t, 3>
{};

template <size_t I>
struct tuple_element<I, dim3>
{
  using type = uint32_t;
};

 
 
 

using uint3 = ::uint3;

template <size_t I>
CUTE_HOST_DEVICE constexpr
uint32_t& get(uint3& a)
{
  static_assert(I < 3, "Index out of range");
  if constexpr (I == 0) {
    return a.x;
  } else if constexpr (I == 1) {
    return a.y;
  } else if constexpr (I == 2) {
    return a.z;
  }

  CUTE_GCC_UNREACHABLE;
}

template <size_t I>
CUTE_HOST_DEVICE constexpr
uint32_t const& get(uint3 const& a)
{
  static_assert(I < 3, "Index out of range");
  if constexpr (I == 0) {
    return a.x;
  } else if constexpr (I == 1) {
    return a.y;
  } else if constexpr (I == 2) {
    return a.z;
  }

  CUTE_GCC_UNREACHABLE;
}

template <size_t I>
CUTE_HOST_DEVICE constexpr
uint32_t&& get(uint3&& a)
{
  static_assert(I < 3, "Index out of range");
  if constexpr (I == 0) {
    return cute::move(a.x);
  } else if constexpr (I == 1) {
    return cute::move(a.y);
  } else if constexpr (I == 2) {
    return cute::move(a.z);
  }

  CUTE_GCC_UNREACHABLE;
}

 
template <>
struct tuple_size<uint3>
    : integral_constant<size_t, 3>
{};

template <size_t I>
struct tuple_element<I, uint3>
{
  using type = uint32_t;
};

}  
