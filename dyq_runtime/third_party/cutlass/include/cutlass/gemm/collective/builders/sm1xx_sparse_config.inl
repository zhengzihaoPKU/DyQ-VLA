 

#pragma once

#include "cute/config.hpp"                      
#include "cute/layout.hpp"                      
#include "cute/numeric/integral_constant.hpp"   
#include "cute/numeric/numeric_types.hpp"       
#include "cute/pointer_sparse.hpp"              
#include "cute/util/type_traits.hpp"            
#include "cutlass/fast_math.h"                  
#include "cutlass/layout/matrix.h"              

namespace cutlass {

using namespace cute;

template<
  class ElementAMma_,
  class LayoutA,
  class ElementEMma_
>
struct Sm1xxGemmSparseConfig {
   
  static_assert(cute::is_sparse<ElementAMma_>::value, "ElementAMma MUST be sparse elem");
  static_assert(cute::is_sparse<ElementEMma_>::value, "ElementEMma MUST be sparse elem");

   
  using ElementAMma         = ElementAMma_;
  using ElementAMmaRaw      = typename ElementAMma::raw_type;
  using ElementAMmaSparsity = Int<ElementAMma::sparsity>;

   
  using ElementEMma         = ElementEMma_;
  using ElementEMmaRaw      = typename ElementEMma::raw_type;
  using ElementEMmaSparsity = Int<ElementEMma::sparsity>;

   
  static constexpr bool IsF4 =(cute::is_same_v<ElementAMmaRaw, uint8_t> && ElementAMmaSparsity{} == _4{}) &&
                              (cute::is_same_v<ElementEMmaRaw, uint8_t> && ElementEMmaSparsity{} == _16{});
  static constexpr bool IsF8F6F4 =(cute::is_same_v<ElementAMmaRaw, detail::float_e2m1_unpacksmem_t> && ElementAMmaSparsity{} == _2{} ||
                                   cute::is_same_v<ElementAMmaRaw, detail::type_erased_dynamic_float4_unpacksmem_t> && ElementAMmaSparsity{} == _2{} ||
                                   cute::is_same_v<ElementAMmaRaw, detail::float_e3m2_unpacksmem_t> && ElementAMmaSparsity{} == _2{} ||
                                   cute::is_same_v<ElementAMmaRaw, detail::float_e2m3_unpacksmem_t> && ElementAMmaSparsity{} == _2{} ||
                                   cute::is_same_v<ElementAMmaRaw, detail::type_erased_dynamic_float6_unpacksmem_t> && ElementAMmaSparsity{} == _2{} ||
                                   cute::is_same_v<ElementAMmaRaw, float_e2m1_t> && ElementAMmaSparsity{} == _2{} ||
                                   cute::is_same_v<ElementAMmaRaw, type_erased_dynamic_float4_t> && ElementAMmaSparsity{} == _2{} ||
                                   cute::is_same_v<ElementAMmaRaw, float_e3m2_t> && ElementAMmaSparsity{} == _2{} ||
                                   cute::is_same_v<ElementAMmaRaw, float_e2m3_t> && ElementAMmaSparsity{} == _2{} ||
                                   cute::is_same_v<ElementAMmaRaw, type_erased_dynamic_float6_t> && ElementAMmaSparsity{} == _2{} ||
                                   cute::is_same_v<ElementAMmaRaw, float_e4m3_t> && ElementAMmaSparsity{} == _2{} ||
                                   cute::is_same_v<ElementAMmaRaw, float_e5m2_t> && ElementAMmaSparsity{} == _2{} ||
                                   cute::is_same_v<ElementAMmaRaw, type_erased_dynamic_float8_t> && ElementAMmaSparsity{} == _2{}) &&
                                  (cute::is_same_v<ElementEMmaRaw, uint8_t> && ElementEMmaSparsity{} == _8{});
  static constexpr bool IsI8   =(cute::is_same_v<ElementAMmaRaw, int8_t> && ElementAMmaSparsity{} == _2{}) &&
                                (cute::is_same_v<ElementEMmaRaw, uint8_t> && ElementEMmaSparsity{} == _8{});
  static constexpr bool IsF16BF16 =(cute::is_same_v<ElementAMmaRaw, half_t> && ElementAMmaSparsity{} == _2{} ||
                                    cute::is_same_v<ElementAMmaRaw, bfloat16_t> && ElementAMmaSparsity{} == _2{}) &&
                                   (cute::is_same_v<ElementEMmaRaw, uint8_t> && ElementEMmaSparsity{} == _8{});
  static constexpr bool IsTF32 =(cute::is_same_v<ElementAMmaRaw, tfloat32_t> && ElementAMmaSparsity{} == _2{} || 
                                 cute::is_same_v<ElementAMmaRaw, float> && ElementAMmaSparsity{} == _2{}) &&
                                (cute::is_same_v<ElementEMmaRaw, uint8_t> && ElementEMmaSparsity{} == _4{});
  static_assert(int(IsF4) + int(IsF8F6F4) + int(IsI8) + int(IsF16BF16) + int(IsTF32) == 1, "Ambiguous Input Type Config (failed to choose Instruction type)");
  static constexpr bool IsF4F6 = IsF8F6F4 && not 
                                    (cute::is_same_v<ElementAMmaRaw, float_e4m3_t> && ElementAMmaSparsity{} == _2{} ||
                                     cute::is_same_v<ElementAMmaRaw, float_e5m2_t> && ElementAMmaSparsity{} == _2{} ||
                                     cute::is_same_v<ElementAMmaRaw, type_erased_dynamic_float8_t> && ElementAMmaSparsity{} == _2{});

   
  using ElemsARawPerElementAMmaRaw = cute::conditional_t<IsF4, _2, _1>;

   
  using ElementASparsity = _2;
  static_assert(ElementASparsity{} == _2{}, "ElementASparsity must be 2 for Blackwell Sparse Gemm");

   
  using LogicalElemsAPerChunk = cute::conditional_t<IsF4, _8,
                                cute::conditional_t<IsTF32, _2,
                                _4>>;
  using PhysicalElemsAPerChunk = Int<LogicalElemsAPerChunk{} / ElementASparsity{}>;

   
  using ElementEBitsPerChunk = _4;
  using ElementEBitsPerElementAMma = cute::conditional_t<IsTF32, _4, _2>;

   
  using TensorEAtom_MMA_F4 = Layout<Shape<_128,  _256>,
                                  Stride<_256, _1>>;

  using TensorEAtom_MMA_S8orF8F6F4 = Layout<Shape<_128, _128>,
                                     Stride<_128, _1>>;

  using TensorEAtom_MMA_F16 =  Layout<Shape <Shape <  _8, _2,   _8>, Shape <_16,   _2, _4>>,
                                   Stride<Stride<_128,_16,_2048>, Stride< _1,_1024,_32>>>;

  using TensorEAtom_MMA_TF32 =  Layout<Shape <Shape < _8,_2,   _8>, Shape <_8,  _2,_4>>,
                                    Stride<Stride<_64,_8,_1024>, Stride<_1,_512,_16>>>;

  using TensorEAtom = cute::conditional_t<(IsF8F6F4 || IsI8), TensorEAtom_MMA_S8orF8F6F4,
                      cute::conditional_t<IsF4, TensorEAtom_MMA_F4,
                      cute::conditional_t<IsTF32, TensorEAtom_MMA_TF32,
                      TensorEAtom_MMA_F16>>>;

   
  using TensorEAtomK = Int<size<1>(TensorEAtom{})>;
  using TensorEAtomM = Int<size<0>(TensorEAtom{})>;

   
  using TensorEAlignmentM = TensorEAtomM;
  using TensorEAlignmentK = TensorEAtomK;
  static_assert(TensorEAlignmentK{} / ElementEMmaSparsity{} == _16{}, "TensorE must be 16B aligned in the K-dim.");

   
   
   
   
   
  static constexpr bool IsKMajor = cute::is_same_v<LayoutA, cutlass::layout::RowMajor>;
  using TensorAAlignmentK = cute::conditional_t<not IsKMajor,
                                                LogicalElemsAPerChunk,
                                                cute::conditional_t<IsF4F6,
                                                                    Int<128 * ElementASparsity{}>,
                                                                    Int<128 / cute::sizeof_bits_v<ElementAMma>>>>;

   
   
  using TensorAAlignmentM = cute::conditional_t<not IsKMajor,
                                                cute::conditional_t<IsF4F6,
                                                         Int<128>,
                                                         Int<128 / cute::sizeof_bits_v<ElementAMmaRaw> * ElemsARawPerElementAMmaRaw{}>>,
                                                _1>;

   
  CUTE_HOST_DEVICE
  static constexpr auto
  deduce_layoutA() {
    using LayoutMMajor = Layout<Shape<int32_t,
                                      Shape<ElementASparsity, int32_t>,
                                      int32_t>,
                                Stride<ElementASparsity,
                                       Stride<_1, int64_t>,
                                       int64_t>>;

    using LayoutKMajor = Layout<Shape<int32_t,
                                      Shape<ElementASparsity, int32_t>,
                                      int32_t>,
                                Stride<int64_t,
                                       Stride<_1, ElementASparsity>,
                                       int64_t>>;

    if constexpr (IsKMajor) {
      return LayoutKMajor{};
    }
    else {
      return LayoutMMajor{};
    }
  }

  CUTE_HOST_DEVICE
  static constexpr auto
  deduce_layoutE() {
    return make_layout(
      make_shape(make_shape(shape<0>(TensorEAtom{}), int32_t(0)),
                 make_shape(shape<1>(TensorEAtom{}), int32_t(0)),
                 int32_t(0)),
      make_stride(make_stride(stride<0>(TensorEAtom{}), cute::Int<cute::cosize(TensorEAtom{})>{}),
                  make_stride(stride<1>(TensorEAtom{}), int64_t(0)),
                  int64_t(0))
    );
  }

   
  template <
    typename ShapeA,
    typename StrideA
  >
  CUTE_HOST_DEVICE
  static constexpr auto
  deduce_layoutA_tag(Layout<ShapeA, StrideA> layout_a) {
     
     
    static_assert(rank_v<ShapeA> == 3 && depth_v<ShapeA> == 2, "Rank and depth mismatch with the sparse tensorA's layout.");
    static_assert(rank(get<1>(ShapeA{})) == 2 && rank(flatten(ShapeA{})) == 4,
                  "Not likely to be a sparse tensorA's layout.");
    static_assert(get<1,0>(StrideA{}) == 1 && get<1,0>(ShapeA{}) == ElementASparsity{},
                  "Not likely to be a sparse tensorA's layout.");
    static_assert(get<0>(StrideA{}) == ElementASparsity{} || get<1,1>(StrideA{}) == ElementASparsity{},
                  "Not likely to be a sparse tensorA's layout.");

    if constexpr (get<0>(StrideA{}) == ElementASparsity{}) {
      return cutlass::layout::ColumnMajor{};
    }
    else {
      return  cutlass::layout::RowMajor{};
    }
  }

   
  template <
    class ProblemShape
  >
  CUTE_HOST_DEVICE
  static constexpr auto
  fill_layoutA(ProblemShape problem_shape) {
     
     
     
     
     
     
     
     
     
     
     
     
     
     
     
     
     
     
     
    const auto [M, N, K, L] = problem_shape;

     
    const auto M_AlignedAC = cutlass::round_up(M, TensorAAlignmentM{});
    const auto K_AlignedAC = cutlass::round_up(K, TensorAAlignmentK{});

    if constexpr (IsKMajor) {
      return make_layout(
        make_shape(int32_t(M_AlignedAC),
                   make_shape(ElementASparsity{}, int32_t(K_AlignedAC / ElementASparsity{})),
                   int32_t(L)),
        make_stride(int64_t(K_AlignedAC),
                    make_stride(_1{}, ElementASparsity{}),
                    (L == 1) ? int64_t(0) : int64_t(M_AlignedAC * K_AlignedAC))
      );
    }
    else {
      return make_layout(
        make_shape(int32_t(M_AlignedAC),
                   make_shape(ElementASparsity{}, int32_t(K_AlignedAC) / ElementASparsity{}),
                   int32_t(L)),
        make_stride(ElementASparsity{},
                    make_stride(_1{}, int64_t(M_AlignedAC) * ElementASparsity{}),
                    (L == 1) ? int64_t(0) : int64_t(M_AlignedAC * K_AlignedAC))
      );
    }
  }

  template <
    class ProblemShape
  >
  CUTE_HOST_DEVICE
  static constexpr auto
  fill_layoutE(ProblemShape problem_shape) {
    const auto [M, N, K, L] = problem_shape;

     
    const auto M_AlignedE = cutlass::round_up(M, TensorEAlignmentM{});
    const auto K_AlignedE = cutlass::round_up(K, TensorEAlignmentK{});

     
    static_assert(TensorEAlignmentM{} == TensorEAtomM{}, "below shape assume tensorEAlignmentM eq TensorEAtomM");
    static_assert(TensorEAlignmentK{} == TensorEAtomK{}, "below shape assume tensorEAlignmentK eq TensorEAtomK");

    return make_layout(
      make_shape(make_shape(shape<0>(TensorEAtom{}), int32_t(M_AlignedE / TensorEAtomM{})),
                 make_shape(shape<1>(TensorEAtom{}), int32_t(K_AlignedE / TensorEAtomK{})),
                 int32_t(L)),
      make_stride(make_stride(stride<0>(TensorEAtom{}), cute::Int<cute::cosize(TensorEAtom{})>{}),
                  make_stride(stride<1>(TensorEAtom{}), int64_t(M_AlignedE * TensorEAtomK{})),
                  (L == 1) ? int64_t(0) : int64_t(M_AlignedE * K_AlignedE))
    );
  }
};

}  
