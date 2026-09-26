 
#pragma once

#include <cute/arch/copy.hpp>

#include <cute/tensor_impl.hpp>

namespace cute
{

 

template <class CopyOperation, class... CopyOpArgs>
struct Copy_Traits
{
  static_assert(dependent_false<CopyOperation>, "Copy_Traits not implemented for this CopyOperation.");
};

template <class S, class D>
struct Copy_Traits<UniversalCopy<S,D>>
{
   
  using ThrID = Layout<_1>;

   
  using SrcLayout = Layout<Shape<_1,Int<sizeof_bits<S>::value>>>;
   
  using DstLayout = Layout<Shape<_1,Int<sizeof_bits<D>::value>>>;

   
  using RefLayout = SrcLayout;
};

template <int MaxVecBits>
struct Copy_Traits<AutoVectorizingCopyWithAssumedAlignment<MaxVecBits>>
{
   
  using ThrID = Layout<_1>;

   
  using SrcLayout = Layout<Shape<_1,_1>, Stride<_0,_0>>;
   
  using DstLayout = Layout<Shape<_1,_1>, Stride<_0,_0>>;

   
  using RefLayout = SrcLayout;
};

 
template <class CPY_Traits>
struct CPY_Op {};

template <class CPY_Op_Arg, class... Args>
struct CPY_Op<Copy_Traits<CPY_Op_Arg, Args...>> {
  using type = CPY_Op_Arg;
};
  
 
 
 

template <class AnyCPYTraits,
          class SEngine, class SLayout,
          class DEngine, class DLayout>
CUTE_HOST_DEVICE constexpr
void
copy_unpack(AnyCPYTraits            const&,
            Tensor<SEngine,SLayout> const& src,
            Tensor<DEngine,DLayout>      & dst)
{
  using CopyOp       = typename CPY_Op<AnyCPYTraits>::type;  
  using RegistersSrc = typename CopyOp::SRegisters;
  using RegistersDst = typename CopyOp::DRegisters;
  using RegTypeSrc   = typename remove_extent<RegistersSrc>::type;
  using RegTypeDst   = typename remove_extent<RegistersDst>::type;
  constexpr int RegNumSrc = extent<RegistersSrc>::value;
  constexpr int RegNumDst = extent<RegistersDst>::value;

  Tensor rS = recast<RegTypeSrc>(src);
  Tensor rD = recast<RegTypeDst>(dst);

  CUTE_STATIC_ASSERT_V(size(rS) == Int<RegNumSrc>{},
    "Copy_Traits: src failed to vectorize into registers. Layout is incompatible with this CopyOp.");
  CUTE_STATIC_ASSERT_V(size(rD) == Int<RegNumDst>{},
    "Copy_Traits: dst failed to vectorize into registers. Layout is incompatible with this CopyOp.");

  detail::explode(detail::CallCOPY<CopyOp>{},
                  rS, make_int_sequence<RegNumSrc>{},
                  rD, make_int_sequence<RegNumDst>{});
}

 
template <class AnyCPYTraits,
          class SEngine, class SLayout,
          class DEngine, class DLayout>
CUTE_HOST_DEVICE constexpr
void
copy_unpack(AnyCPYTraits            const& traits,
            Tensor<SEngine,SLayout> const& src,
            Tensor<DEngine,DLayout>     && dst)
{
  copy_unpack(traits, src, dst);
}

namespace detail {

template <class CopyOp, class = void>
constexpr bool is_prefetch = false;

template <class CopyOp>
constexpr bool is_prefetch<CopyOp, void_t<typename CopyOp::PREFETCH>> = is_same_v<CopyOp, typename CopyOp::PREFETCH>;

}  


}  
