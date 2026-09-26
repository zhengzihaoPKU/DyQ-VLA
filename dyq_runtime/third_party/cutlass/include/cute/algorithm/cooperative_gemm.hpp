 
#pragma once

#include <cute/config.hpp>
#include <cute/util/type_traits.hpp>

#include <cute/atom/mma_atom.hpp>

#include <cute/algorithm/axpby.hpp>
#include <cute/algorithm/functional.hpp>
#include <cute/algorithm/gemm.hpp>

#include <cute/tensor_impl.hpp>

namespace cute
{

 
 
 

namespace detail {

 
template<typename ... Args,
         typename Alpha, typename TRC, typename RCLayout,
         typename Beta, class TSC, typename CLayout, typename SCLayout,
         typename CLoadTransformOp, typename CStoreTransformOp>
CUTE_HOST_DEVICE
void
epilogue_predication(ThrMMA<Args...>    const& thr_mma,
                     Alpha              const& alpha,
                     Tensor<TRC, RCLayout>   & tCrC,
                     Beta               const& beta,
                     Tensor<TSC, CLayout>    & sC,
                     Tensor<TSC, SCLayout>   & tCsC,
                     CLoadTransformOp   const& sC_load_op,   
                     CStoreTransformOp  const& sC_store_op)  
{
  using InputTypeC   = typename TSC::value_type;
  using ComputeTypeC = typename ThrMMA<Args...>::ValTypeC;
  CUTE_STATIC_ASSERT(CUTE_STL_NAMESPACE::is_same_v<ComputeTypeC, typename TRC::value_type>);

   
  Tensor cC   = make_identity_tensor(shape(sC));                      
   
  Tensor tCcC = thr_mma.partition_C(cC);                              

  const bool isBetaZero = [&] () {
    if constexpr (is_complex<Beta>::value) {
      return beta.real() == Int<0>{} && beta.imag() == Int<0>{};
    }
    else {
      return beta == Int<0>{};
    }
    CUTE_GCC_UNREACHABLE;
  } ();

   
  CUTE_UNROLL
  for (int i = 0; i < size(tCrC); ++i)
  {
    if (elem_less(tCcC(i), shape(sC)))
    {
      tCsC(i) = sC_store_op(isBetaZero ? alpha * tCrC(i)
                                       : alpha * tCrC(i) +
                                          beta * static_cast<ComputeTypeC>(sC_load_op(tCsC(i))));
    }
  }
}

template<class ... Args, 
         class Alpha, class TRC, class RCLayout,
         class Beta, class TSC, class SCLayout,
         class CLoadTransformOp, class CStoreTransformOp,
         class SmemCopyLdOpC, class SmemCopyStOpC>
CUTE_HOST_DEVICE
void
epilogue_no_predication(uint32_t                   thread_idx,
                        ThrMMA<Args...>     const& thr_mma,
                        Alpha              const& alpha,
                        Tensor<TRC, RCLayout>   & tCrC,
                        Beta               const& beta,
                        Tensor<TSC, SCLayout>   & sC,
                        CLoadTransformOp   const& sC_load_op,   
                        CStoreTransformOp  const& sC_store_op,  
                        SmemCopyLdOpC      const& sC_copy_ld_op,
                        SmemCopyStOpC      const& sC_copy_st_op)
{
  using InputTypeC   = typename TSC::value_type;
  using ComputeTypeC = typename TRC::value_type;

  const bool isBetaZero = [&] () {
    if constexpr (is_complex<Beta>::value) {
      return beta.real() == Int<0>{} && beta.imag() == Int<0>{};
    }
    else {
      return beta == Int<0>{};
    }
    CUTE_GCC_UNREACHABLE;
  } ();

  Tensor tCrD = make_fragment_like(tCrC);
  Tensor tCrDi = make_fragment_like<InputTypeC>(tCrD);

  if(!isBetaZero) {
    auto smem_tiled_copy_C = make_tiled_copy_C(Copy_Atom<SmemCopyLdOpC, InputTypeC>{}, thr_mma);
    auto smem_thr_copy_C   = smem_tiled_copy_C.get_thread_slice(thread_idx);
    Tensor tCsC            = smem_thr_copy_C.partition_S(sC);
    Tensor tCrDi_copy_view = smem_thr_copy_C.retile_D(tCrDi);
    CUTE_STATIC_ASSERT_V(size<1>(tCsC) == size<1>(tCrDi_copy_view));              
    CUTE_STATIC_ASSERT_V(size<2>(tCsC) == size<2>(tCrDi_copy_view));              
    copy(smem_tiled_copy_C, tCsC, tCrDi_copy_view);

     
    cute::transform(tCrDi, tCrD, sC_load_op);
  }
   
  axpby(alpha, tCrC, beta, tCrD);
   
  cute::transform(tCrD, tCrDi, sC_store_op);

  auto smem_tiled_copy_C = make_tiled_copy_C(Copy_Atom<SmemCopyStOpC, InputTypeC>{}, thr_mma);
  auto smem_thr_copy_C   = smem_tiled_copy_C.get_thread_slice(thread_idx);
  Tensor tCsC            = smem_thr_copy_C.partition_D(sC);
  Tensor tCrDi_copy_view = smem_thr_copy_C.retile_S(tCrDi);
  CUTE_STATIC_ASSERT_V(size<1>(tCsC) == size<1>(tCrDi_copy_view));              
  CUTE_STATIC_ASSERT_V(size<2>(tCsC) == size<2>(tCrDi_copy_view));              
  copy(smem_tiled_copy_C, tCrDi_copy_view, tCsC);
}

 
template <class... Args,
          class TA, class ALayout, class TB, class BLayout,
          class TC, class RCLayout,
          class ALoadTransformOp, class BLoadTransformOp>
CUTE_HOST_DEVICE
void
cooperative_gemm_predication(ThrMMA<Args...>     const& thr_mma,
                             Tensor<TA, ALayout> const& sA,
                             Tensor<TB, BLayout> const& sB,
                             Tensor<TC, RCLayout>     & tCrC,
                             ALoadTransformOp    const& sA_load_op,   
                             BLoadTransformOp    const& sB_load_op)   
{
  using InputTypeA        = typename TA::value_type;
  using InputTypeB        = typename TB::value_type;
  using InputTypeC        = typename TC::value_type;
  using ComputeTypeA = typename ThrMMA<Args...>::ValTypeA;
  using ComputeTypeB = typename ThrMMA<Args...>::ValTypeB;
  using ComputeTypeC = typename ThrMMA<Args...>::ValTypeC;

   
   
   

   
  Tensor tCsA = thr_mma.partition_A(sA);                             
  Tensor tCsB = thr_mma.partition_B(sB);                             

   
  Tensor tCrA = thr_mma.make_fragment_A(tCsA);                       
  Tensor tCrB = thr_mma.make_fragment_B(tCsB);                       
   
   
   

   
  Tensor cA = make_identity_tensor(shape(sA));                       
  Tensor cB = make_identity_tensor(shape(sB));                       

   
  Tensor tCcA = thr_mma.partition_A(cA);                             
  Tensor tCcB = thr_mma.partition_B(cB);                             

   
  Tensor tCpA = make_tensor<bool>(make_shape(size<0>(tCsA), size<1>(tCsA)));
  Tensor tCpB = make_tensor<bool>(make_shape(size<0>(tCsB), size<1>(tCsB)));
   
  CUTE_UNROLL
  for (int i = 0; i < size(tCpA); ++i) {
    tCpA(i) = elem_less(get<0>(tCcA(_,_,Int<0>{})(i)), shape<0>(sA));
  }
  CUTE_UNROLL
  for (int i = 0; i < size(tCpB); ++i) {
    tCpB(i) = elem_less(get<0>(tCcB(_,_,Int<0>{})(i)), shape<0>(sB));
  }
   
   
   
   
   

  constexpr int K_BLOCK_MAX = size<2>(tCrA);

  CUTE_UNROLL
  for (int m = 0; m < size<1>(tCrA); ++m) {      
    CUTE_UNROLL
    for (int i = 0; i < size<0>(tCrA); ++i) {    
      tCrA(i,m,0) = (tCpA(i,m) && (0 < K_BLOCK_MAX-1 || elem_less(get<1>(tCcA(i,m,0)), shape<1>(sA)))) ? static_cast<ComputeTypeA>(sA_load_op(tCsA(i,m,0))) : ComputeTypeA{};
    }
  }
  CUTE_UNROLL
  for (int n = 0; n < size<1>(tCrB); ++n) {      
    CUTE_UNROLL
    for (int i = 0; i < size<0>(tCrB); ++i) {    
      tCrB(i,n,0) = (tCpB(i,n) && (0 < K_BLOCK_MAX-1 || elem_less(get<1>(tCcB(i,n,0)), shape<1>(sB)))) ? static_cast<ComputeTypeB>(sB_load_op(tCsB(i,n,0))) : ComputeTypeB{};
    }
  }
   
   
   

  CUTE_UNROLL
  for (int k_block = 0; k_block < K_BLOCK_MAX; ++k_block)
  {
    if (k_block < K_BLOCK_MAX-1)    
    {
      int k_next = k_block + 1;     

       
       

      CUTE_UNROLL
      for (int m = 0; m < size<1>(tCrA); ++m) {        
        CUTE_UNROLL
        for (int i = 0; i < size<0>(tCrA); ++i) {      
          tCrA(i,m,k_next) = (tCpA(i,m) && (k_next < K_BLOCK_MAX-1 || elem_less(get<1>(tCcA(i,m,k_next)), shape<1>(sA)))) ? static_cast<ComputeTypeA>(sA_load_op(tCsA(i,m,k_next))) : ComputeTypeA{};
        }
      }
      CUTE_UNROLL
      for (int n = 0; n < size<1>(tCrB); ++n) {        
        CUTE_UNROLL
        for (int i = 0; i < size<0>(tCrB); ++i) {      
          tCrB(i,n,k_next) = (tCpB(i,n) && (k_next < K_BLOCK_MAX-1 || elem_less(get<1>(tCcB(i,n,k_next)), shape<1>(sB)))) ? static_cast<ComputeTypeB>(sB_load_op(tCsB(i,n,k_next))) : ComputeTypeB{};
        }
      }
    }
     
    gemm(thr_mma, tCrA(_,_,k_block), tCrB(_,_,k_block), tCrC);
  }
}

 
template <class... Args,
          class TA, class ALayout, class TB, class BLayout,
          class TC, class CLayout,
          class ALoadTransformOp, class BLoadTransformOp,
          class SmemCopyOpA, class SmemCopyOpB>
CUTE_HOST_DEVICE
void
cooperative_gemm_no_predication(uint32_t                   thread_idx,
                                ThrMMA<Args...>     const& thr_mma,
                                Tensor<TA, ALayout> const& sA,
                                Tensor<TB, BLayout> const& sB,
                                Tensor<TC, CLayout>      & tCrC,
                                ALoadTransformOp    const& sA_load_op,   
                                BLoadTransformOp    const& sB_load_op,   
                                SmemCopyOpA         const& sA_copy_op,
                                SmemCopyOpB         const& sB_copy_op)
{
  using InputTypeA        = typename TA::value_type;
  using InputTypeB        = typename TB::value_type;
  using InputTypeC        = typename TC::value_type;
  using ComputeTypeA = typename ThrMMA<Args...>::ValTypeA;
  using ComputeTypeB = typename ThrMMA<Args...>::ValTypeB;
  using ComputeTypeC = typename ThrMMA<Args...>::ValTypeC;


   
   
   

   
  Tensor tCrA  = thr_mma.partition_fragment_A(sA);                     
  Tensor tCrAi = make_fragment_like<InputTypeA>(tCrA);
  Tensor tCrB  = thr_mma.partition_fragment_B(sB);                     
  Tensor tCrBi = make_fragment_like<InputTypeB>(tCrB);

  using CopyOpAType = SmemCopyOpA;
  using CopyOpBType = SmemCopyOpB;

  auto smem_tiled_copy_A = make_tiled_copy_A(Copy_Atom<CopyOpAType, InputTypeA>{}, thr_mma);
  auto smem_thr_copy_A   = smem_tiled_copy_A.get_thread_slice(thread_idx);
  Tensor tCsA            = smem_thr_copy_A.partition_S(sA);
  Tensor tCrAi_copy_view = smem_thr_copy_A.retile_D(tCrAi);
  CUTE_STATIC_ASSERT_V(size<1>(tCsA) == size<1>(tCrAi_copy_view));              
  CUTE_STATIC_ASSERT_V(size<2>(tCsA) == size<2>(tCrAi_copy_view));              

  auto smem_tiled_copy_B = make_tiled_copy_B(Copy_Atom<CopyOpBType, InputTypeB>{}, thr_mma);
  auto smem_thr_copy_B   = smem_tiled_copy_B.get_thread_slice(thread_idx);
  Tensor tCsB            = smem_thr_copy_B.partition_S(sB);
  Tensor tCrBi_copy_view = smem_thr_copy_B.retile_D(tCrBi);
  CUTE_STATIC_ASSERT_V(size<1>(tCsB) == size<1>(tCrBi_copy_view));             
  CUTE_STATIC_ASSERT_V(size<2>(tCsB) == size<2>(tCrBi_copy_view));             
   
   
   

  copy(smem_tiled_copy_A, tCsA(_,_,Int<0>{}), tCrAi_copy_view(_,_,Int<0>{}));
  copy(smem_tiled_copy_B, tCsB(_,_,Int<0>{}), tCrBi_copy_view(_,_,Int<0>{}));
   
   
   

  constexpr int K_BLOCK_MAX = size<2>(tCrA);

  CUTE_UNROLL
  for (int k_block = 0; k_block < K_BLOCK_MAX; ++k_block)
  {
     
    if (k_block < K_BLOCK_MAX-1)
    {
       
      int k_next = k_block + 1;        
      copy(smem_tiled_copy_A, tCsA(_,_,k_next), tCrAi_copy_view(_,_,k_next));
      copy(smem_tiled_copy_B, tCsB(_,_,k_next), tCrBi_copy_view(_,_,k_next));
    }

     
    cute::transform(tCrAi(_,_,k_block), tCrA(_,_,k_block), sA_load_op);
    cute::transform(tCrBi(_,_,k_block), tCrB(_,_,k_block), sB_load_op);

     
    gemm(thr_mma, tCrA(_,_,k_block), tCrB(_,_,k_block), tCrC);
  }
}

}  

 
 
template <class... Args,
          class Alpha, class TA, class ALayout, class TB, class BLayout,
          class Beta,  class TC, class CLayout,
          class ALoadTransformOp = cute::identity, class BLoadTransformOp  = cute::identity,
          class CLoadTransformOp = cute::identity, class CStoreTransformOp = cute::identity,
          class SmemCopyOpA = DefaultCopy, class SmemCopyOpB = DefaultCopy,
          class SmemCopyLdOpC = DefaultCopy, class SmemCopyStOpC = DefaultCopy>
CUTE_HOST_DEVICE
void
cooperative_gemm(uint32_t                   thread_idx,
                 TiledMMA<Args...>   const& tiled_mma,
                 Alpha               const& alpha,
                 Tensor<TA, ALayout> const& sA,
                 Tensor<TB, BLayout> const& sB,
                 Beta                const& beta,
                 Tensor<TC, CLayout>      & sC,
                 ALoadTransformOp    const& sA_load_op    = {},  
                 BLoadTransformOp    const& sB_load_op    = {},  
                 CLoadTransformOp    const& sC_load_op    = {},  
                 CStoreTransformOp   const& sC_store_op   = {},  
                 SmemCopyOpA         const& sA_copy_op    = {},
                 SmemCopyOpB         const& sB_copy_op    = {},
                 SmemCopyLdOpC       const& sC_copy_ld_op = {},
                 SmemCopyStOpC       const& sC_copy_st_op = {})
{
  CUTE_STATIC_ASSERT_V(rank(sA) == Int<2>{});
  CUTE_STATIC_ASSERT_V(rank(sB) == Int<2>{});
  CUTE_STATIC_ASSERT_V(rank(sC) == Int<2>{});

  CUTE_STATIC_ASSERT_V(size<0>(sA) == size<0>(sC));   
  CUTE_STATIC_ASSERT_V(size<0>(sB) == size<1>(sC));   
  CUTE_STATIC_ASSERT_V(size<1>(sA) == size<1>(sB));   

  using InputTypeA        = typename TA::value_type;
  using InputTypeB        = typename TB::value_type;
  using InputTypeC        = typename TC::value_type;
  using ComputeTypeA = typename TiledMMA<Args...>::ValTypeA;
  using ComputeTypeB = typename TiledMMA<Args...>::ValTypeB;
  using ComputeTypeC = typename TiledMMA<Args...>::ValTypeC;

  auto compat = evenly_divides(make_shape(size<0>(sA), size<0>(sB), size<1>(sA)),
                               tile_shape(TiledMMA<Args...>{}));

   
  auto thr_mma = tiled_mma.get_thread_slice(thread_idx);
  Tensor tCsC  = thr_mma.partition_C(sC);                              
  Tensor tCrC  = thr_mma.make_fragment_C(tCsC);                        

   
  clear(tCrC);
  if constexpr (is_constant<true, decltype(compat)>::value) {
    detail::cooperative_gemm_no_predication(
        thread_idx, thr_mma, sA, sB, tCrC, sA_load_op, sB_load_op, sA_copy_op, sB_copy_op
    );
    detail::epilogue_no_predication(
        thread_idx, thr_mma,alpha, tCrC, beta, sC, sC_load_op, sC_store_op, sC_copy_ld_op, sC_copy_st_op
    );
  } else {
    detail::cooperative_gemm_predication(
        thr_mma, sA, sB, tCrC, sA_load_op, sB_load_op
    );
    detail::epilogue_predication(
        thr_mma, alpha, tCrC, beta, sC, tCsC, sC_load_op, sC_store_op
    );
  }
}

 
 
 
template <class... Args,
          class TA, class ALayout, class TB, class BLayout,
          class TC, class CLayout,
          class ALoadTransformOp = cute::identity, class BLoadTransformOp  = cute::identity,
          class SmemCopyOpA = DefaultCopy, class SmemCopyOpB = DefaultCopy>
CUTE_HOST_DEVICE
void
cooperative_gemm(uint32_t                   thread_idx,
                 TiledMMA<Args...>   const& tiled_mma,
                 Tensor<TA, ALayout> const& sA,
                 Tensor<TB, BLayout> const& sB,
                 Tensor<TC, CLayout>      & tCrC,
                 ALoadTransformOp    const& sA_load_op  = {},  
                 BLoadTransformOp    const& sB_load_op  = {},  
                 SmemCopyOpA         const& sA_copy_op  = {},
                 SmemCopyOpB         const& sB_copy_op  = {})
{
  CUTE_STATIC_ASSERT_V(rank(sA) == Int<2>{});
  CUTE_STATIC_ASSERT_V(rank(sB) == Int<2>{});

  CUTE_STATIC_ASSERT_V(size<1>(sA) == size<1>(sB));   

  using InputTypeA        = typename TA::value_type;
  using InputTypeB        = typename TB::value_type;
  using InputTypeC        = typename TC::value_type;
  using ComputeTypeA = typename TiledMMA<Args...>::ValTypeA;
  using ComputeTypeB = typename TiledMMA<Args...>::ValTypeB;
  using ComputeTypeC = typename TiledMMA<Args...>::ValTypeC;

   
  using ref_c_frag = decltype(partition_shape_C(tiled_mma, make_shape(size<0>(sA), size<0>(sB))));
  CUTE_STATIC_ASSERT_V(compatible(shape(ref_c_frag{}), shape(tCrC)));

  auto compat = evenly_divides(make_shape(size<0>(sA), size<0>(sB), size<1>(sA)),
                               tile_shape(TiledMMA<Args...>{}));

   
  auto thr_mma = tiled_mma.get_thread_slice(thread_idx);

  if constexpr (is_constant<true, decltype(compat)>::value) {
    detail::cooperative_gemm_no_predication(
        thread_idx, thr_mma, sA, sB, tCrC, sA_load_op, sB_load_op, sA_copy_op, sB_copy_op
    );
  } else {
    detail::cooperative_gemm_predication(
        thr_mma, sA, sB, tCrC, sA_load_op, sB_load_op
    );
  }
}

 
template <class... Args,
          class Alpha, class TA, class ALayout, class TB, class BLayout,
          class Beta,  class TC, class CLayout,
          class ALoadTransformOp = cute::identity, class BLoadTransformOp  = cute::identity,
          class CLoadTransformOp = cute::identity, class CStoreTransformOp = cute::identity,
          class SmemCopyOpA = DefaultCopy, class SmemCopyOpB = DefaultCopy,
          class SmemCopyLdOpC = DefaultCopy, class SmemCopyStOpC = DefaultCopy>
CUTE_HOST_DEVICE
void
cooperative_gemm(uint32_t thread_idx,
                 TiledMMA<Args...>   const& tiled_mma,
                 Alpha               const& alpha,
                 Tensor<TA, ALayout> const& sA,
                 Tensor<TB, BLayout> const& sB,
                 Beta                const& beta,
                 Tensor<TC, CLayout>     && sC,
                 ALoadTransformOp    const& sA_load_op    = {},  
                 BLoadTransformOp    const& sB_load_op    = {},  
                 CLoadTransformOp    const& sC_load_op    = {},  
                 CStoreTransformOp   const& sC_store_op   = {},  
                 SmemCopyOpA         const& sA_copy_op    = {},
                 SmemCopyOpB         const& sB_copy_op    = {},
                 SmemCopyLdOpC       const& sC_copy_ld_op = {},
                 SmemCopyStOpC       const& sC_copy_st_op = {})
{
  cooperative_gemm(thread_idx, tiled_mma, alpha, sA, sB, beta, sC,
                   sA_load_op, sB_load_op, sC_load_op, sC_store_op,
                   sA_copy_op, sB_copy_op, sC_copy_ld_op, sC_copy_st_op);
}

 
template <class... Args,
          class Alpha, class TA, class ALayout, class TB, class BLayout,
          class Beta,  class TC, class CLayout,
          class ALoadTransformOp = cute::identity, class BLoadTransformOp  = cute::identity,
          class CLoadTransformOp = cute::identity, class CStoreTransformOp = cute::identity>
CUTE_HOST_DEVICE
void
gemm(ThrMMA<Args...>     const& thr_mma,
     Alpha               const& alpha,
     Tensor<TA, ALayout> const& sA,
     Tensor<TB, BLayout> const& sB,
     Beta                const& beta,
     Tensor<TC, CLayout>      & sC,
     ALoadTransformOp    const& sA_load_op  = {},  
     BLoadTransformOp    const& sB_load_op  = {},  
     CLoadTransformOp    const& sC_load_op  = {},  
     CStoreTransformOp   const& sC_store_op = {})  
{
  CUTE_STATIC_ASSERT_V(rank(sA) == Int<2>{});
  CUTE_STATIC_ASSERT_V(rank(sB) == Int<2>{});
  CUTE_STATIC_ASSERT_V(rank(sC) == Int<2>{});

  CUTE_STATIC_ASSERT_V(size<0>(sA) == size<0>(sC));   
  CUTE_STATIC_ASSERT_V(size<0>(sB) == size<1>(sC));   
  CUTE_STATIC_ASSERT_V(size<1>(sA) == size<1>(sB));   

  Tensor tCsC  = thr_mma.partition_C(sC);                            
  Tensor tCrC  = thr_mma.make_fragment_C(tCsC);                      

   
  detail::cooperative_gemm_predication(
    thr_mma, sA, sB, sC, sA_load_op, sB_load_op
  );

  detail::epilogue_predication(
      thr_mma, alpha, tCrC, beta, sC, tCsC, sC_load_op, sC_store_op
  );
}

}  
