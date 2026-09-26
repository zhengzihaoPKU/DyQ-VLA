 
#pragma once

#include "cutlass/arch/mma.h"
#include "cute/layout.hpp"

 

namespace cutlass::detail {

 

template <class TiledMma, class = void>
struct IsSparseTensorOp : cute::false_type { };

 
template <class TiledMma>
struct IsSparseTensorOp<TiledMma, cute::void_t<typename TiledMma::ValTypeE>>
    : cute::true_type { };


template <class TiledMma, class = void>
struct IsBlockScaledTensorOp : cute::false_type { };

 
template <class TiledMma>
struct IsBlockScaledTensorOp<TiledMma, cute::void_t<typename TiledMma::FrgTypeSFA>>
    : cute::true_type { };


 
template <class TiledMma>
struct get_operator_class {
  static constexpr bool is_sparse_op = IsSparseTensorOp<TiledMma>::value;
  static constexpr bool is_block_scaled_op = IsBlockScaledTensorOp<TiledMma>::value;    
   
  static constexpr bool is_tensor_op = cute::size<0>(typename TiledMma::AtomShape_MNK{}) >= 8;
  using type = cute::conditional_t<
                is_tensor_op, 
                cute::conditional_t<
                  is_sparse_op,
                  cutlass::arch::OpClassSparseTensorOp,
                  cute::conditional_t<                          
                    is_block_scaled_op,                         
                    cutlass::arch::OpClassBlockScaledTensorOp,  
                    cutlass::arch::OpClassTensorOp
                    >                                           
                  >,
                cutlass::arch::OpClassSimt
                >;
};

template <class T>
using get_operator_class_t = typename get_operator_class<T>::type;

 

}  
