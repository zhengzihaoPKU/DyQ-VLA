 
 

#pragma once

 
#include <utility>
#include <cstdlib>
#include <cmath>

 
#include "cute/tensor.hpp"

 
#include "cutlass/cutlass.h"
#include "cutlass/complex.h"
#include "cutlass/functional.h"
#include "cutlass/numeric_conversion.h"
#include "cutlass/quaternion.h"
#include "cutlass/array.h"
#include "cutlass/numeric_types.h"

 

namespace cutlass {
namespace reference {
namespace host {

 
 
 
 
 

 
 
template <
  typename Tensor,
  typename ComputeType,
  typename ReduceOp,
  typename TransformOp
>
ComputeType TensorTransformReduce(
  Tensor view,
  ComputeType identity,
  ReduceOp reduce,
  TransformOp transform
) {

  for (int64_t idx = 0; idx < cute::size(view); ++idx) {
    identity = reduce(identity, transform(view(idx)));
  }

  return identity;
}

 
 
template <
  typename TensorA,
  typename TensorB,
  typename ComputeType,
  typename ReduceOp,
  typename TransformOp
>
ComputeType TensorTransformReduce(
  TensorA view_A,
  TensorB view_B,
  ComputeType identity,
  ReduceOp reduce,
  TransformOp transform) {
  
  if (cute::size(view_A) != cute::size(view_B)) {
    throw std::runtime_error("Tensor sizes must match.");
  }

  for (int64_t idx = 0; idx < cute::size(view_A); ++idx) {
    identity = reduce(identity, transform(view_A(idx), view_B(idx)));
  }

  return identity;
}

 
template <
  typename Tensor,
  typename ComputeType = typename Tensor::value_type
>
ComputeType TensorSum(
  Tensor view,
  ComputeType identity = ComputeType()
) {

  plus<ComputeType> reduce;
  NumericConverter<ComputeType, typename Tensor::value_type> transform;

  return TensorTransformReduce(
    view, identity, reduce, transform);
}

 
template <
  typename Tensor,
  typename ComputeType = typename Tensor::value_type
>
ComputeType TensorSumSq(
  Tensor view,
  ComputeType identity = ComputeType()
) {

  plus<ComputeType> reduce;
  magnitude_squared<typename Tensor::value_type, ComputeType> transform;

  return TensorTransformReduce(
    view, identity, reduce, transform);
}

 
template <
  typename Tensor,
  typename ComputeType = double
>
ComputeType TensorNorm(
  Tensor view,
  ComputeType identity = ComputeType()
) {

  return std::sqrt(TensorSumSq(view, identity));
}

 
template <
  typename TensorA,
  typename TensorB,
  typename ComputeType = double
>
ComputeType TensorSumSqDiff(
  TensorA view_A,
  TensorB view_B,
  ComputeType identity = ComputeType()
) {

  plus<ComputeType> reduce;
  magnitude_squared_difference<typename TensorA::value_type, ComputeType> transform;

  return TensorTransformReduce(
    view_A, view_B, identity, reduce, transform);
}


 
template <
  typename TensorA,
  typename TensorB,
  typename ComputeType = double
>
ComputeType TensorNormDiff(
  TensorA view_A,
  TensorB view_B,
  ComputeType identity = ComputeType()
) {

  return std::sqrt(TensorSumSqDiff(view_A, view_B, identity));
}

 

}  
}  
}  

 
