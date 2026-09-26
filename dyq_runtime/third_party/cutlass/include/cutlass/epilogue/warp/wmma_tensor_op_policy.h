 
 

#pragma once

#include "cutlass/arch/wmma.h"
#include "cutlass/matrix_shape.h"
#include "cutlass/layout/matrix.h"

#if defined(CUTLASS_ARCH_WMMA_ENABLED)

 

namespace cutlass {
namespace epilogue {
namespace warp {

 

 
template <
  typename WarpShape,      
  typename OperatorShape,  
  typename Layout          
>
struct WmmaTensorOpPolicy; 

 

 
template <
  typename WarpShape,            
  typename OperatorShape         
>
struct WmmaTensorOpPolicy<WarpShape, OperatorShape, layout::RowMajor> {

   
  using OperatorCount = MatrixShape<
    WarpShape::kM / OperatorShape::kM,
    WarpShape::kN / OperatorShape::kN
  >;

   
   
   
  static int const kElementsPerAccess = 2;
  static int const kRowsPerIteration = OperatorShape::kM;
  static int const kWmmaFragmentsPerAccess = 1;

   
   
   

   
  static int const kIterations = OperatorCount::kRow;

};

 

}  
}  
}  

 

#endif

