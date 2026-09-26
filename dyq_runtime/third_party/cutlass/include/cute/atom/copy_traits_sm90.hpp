 
#pragma once

#include <cute/arch/copy_sm90.hpp>
#include <cute/atom/copy_traits.hpp>
#include <cute/atom/copy_traits_sm75.hpp>

#include <cute/layout.hpp>

namespace cute
{

template <>
struct Copy_Traits<SM90_U32x1_STSM_N>
{
   
  using ThrID   = Layout<_32>;

   
  using SrcLayout = typename Copy_Traits<SM75_U32x1_LDSM_N>::DstLayout;
   
  using DstLayout = typename Copy_Traits<SM75_U32x1_LDSM_N>::SrcLayout;

   
  using RefLayout = SrcLayout;
};

template <>
struct Copy_Traits<SM90_U32x2_STSM_N>
{
   
  using ThrID   = Layout<_32>;

   
  using SrcLayout = typename Copy_Traits<SM75_U32x2_LDSM_N>::DstLayout;
   
  using DstLayout = typename Copy_Traits<SM75_U32x2_LDSM_N>::SrcLayout;

   
  using RefLayout = SrcLayout;
};

template <>
struct Copy_Traits<SM90_U32x4_STSM_N>
{
   
  using ThrID   = Layout<_32>;

   
  using SrcLayout = typename Copy_Traits<SM75_U32x4_LDSM_N>::DstLayout;
   
  using DstLayout = typename Copy_Traits<SM75_U32x4_LDSM_N>::SrcLayout;

   
  using RefLayout = SrcLayout;
};

template <>
struct Copy_Traits<SM90_U16x2_STSM_T>
{
   
  using ThrID   = Layout<_32>;

   
  using SrcLayout = typename Copy_Traits<SM75_U16x2_LDSM_T>::DstLayout;
   
  using DstLayout = typename Copy_Traits<SM75_U16x2_LDSM_T>::SrcLayout;

   
  using RefLayout = SrcLayout;
};

template <>
struct Copy_Traits<SM90_U16x4_STSM_T>
{
   
  using ThrID   = Layout<_32>;

   
  using SrcLayout = typename Copy_Traits<SM75_U16x4_LDSM_T>::DstLayout;
   
  using DstLayout = typename Copy_Traits<SM75_U16x4_LDSM_T>::SrcLayout;

   
  using RefLayout = SrcLayout;
};

template <>
struct Copy_Traits<SM90_U16x8_STSM_T>
{
   
  using ThrID   = Layout<_32>;

   
  using SrcLayout = typename Copy_Traits<SM75_U16x8_LDSM_T>::DstLayout;
   
  using DstLayout = typename Copy_Traits<SM75_U16x8_LDSM_T>::SrcLayout;

   
  using RefLayout = SrcLayout;
};

}  
