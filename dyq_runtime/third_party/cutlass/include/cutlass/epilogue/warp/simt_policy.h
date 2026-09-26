 
 

#pragma once

#include "cutlass/matrix_shape.h"
#include "cutlass/layout/matrix.h"

 

namespace cutlass {
namespace epilogue {
namespace warp {

 

template <
  typename WarpShape,             
  typename Operator,              
  typename Layout,                
  typename MmaSimtPolicy          
>
struct SimtPolicy;

 

 
template <
  typename WarpShape_,            
  typename Operator_,             
  typename MmaSimtPolicy_         
>
struct SimtPolicy<WarpShape_, Operator_, layout::RowMajor, MmaSimtPolicy_> {

  using WarpShape = WarpShape_;
  using Operator = Operator_;
  using MmaSimtPolicy = MmaSimtPolicy_;

  static_assert(!(WarpShape::kM % MmaSimtPolicy::WarpShape::kRow), "Divisibility");
  static_assert(!(WarpShape::kN % MmaSimtPolicy::WarpShape::kColumn), "Divisibility");

   
  static int const kIterations = WarpShape::kM / MmaSimtPolicy::WarpShape::kRow;

   
  static int const kElementsPerIteration = 
    (WarpShape::kN / MmaSimtPolicy::WarpShape::kColumn);

   
  static int const kAccumulatorElementCount = kElementsPerIteration * kIterations;

   
  static int const kElementsPerAccess = MmaSimtPolicy::LaneMmaShape::kN;

   
  static int const kRowsPerIteration = MmaSimtPolicy::WarpShape::kRow;

   
  static int const kAccessesPerIteration = kElementsPerIteration / kElementsPerAccess;

   
  using Delta = MatrixShape<
    MmaSimtPolicy::WarpShape::kRow * MmaSimtPolicy::LaneMmaShape::kM,
    MmaSimtPolicy::WarpShape::kColumn * MmaSimtPolicy::LaneMmaShape::kN
  >;
};

 

}  
}  
}  

 
