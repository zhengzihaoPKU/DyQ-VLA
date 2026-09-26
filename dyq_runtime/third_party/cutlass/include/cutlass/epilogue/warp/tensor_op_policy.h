 
 

#pragma once

#include "cutlass/matrix_shape.h"
#include "cutlass/layout/matrix.h"

 

namespace cutlass {
namespace epilogue {
namespace warp {

 

 
template <
  typename WarpShape,      
  typename OperatorShape,  
  typename Layout          
>
struct TensorOpPolicy; 

 

 
template <
  typename WarpShape,            
  typename OperatorShape         
>
struct TensorOpPolicy<WarpShape, OperatorShape, layout::RowMajor> {

   
  using OperatorCount = MatrixShape<
    (WarpShape::kM + OperatorShape::kM - 1) / OperatorShape::kM,
    (WarpShape::kN + OperatorShape::kN - 1) / OperatorShape::kN
  >;

   
   
   

  static int const kElementsPerAccess = 2;
  static int const kRowsPerIteration = 8;
  static bool const kDivisible = 
    !(WarpShape::kM % OperatorShape::kM) && !(WarpShape::kN % OperatorShape::kN);

   
   
   

   
  static int const kIterationsPerInstruction = OperatorShape::kM / kRowsPerIteration;

   
  static int const kIterations = OperatorCount::kRow * kIterationsPerInstruction;

  using TileIterations = MatrixShape<kIterations, 1>;

  static int const kAccumulatorRowStride = kElementsPerAccess;
  static int const kAccumulatorColumnStride = kElementsPerAccess * OperatorCount::kRow * kIterationsPerInstruction;

};

 

 
template <
  typename WarpShape,            
  typename OperatorShape         
>
struct TensorOpPolicy<WarpShape, OperatorShape, layout::ColumnMajor> {

   
  using OperatorCount = MatrixShape<
    (WarpShape::kM + OperatorShape::kM - 1) / OperatorShape::kM,
    (WarpShape::kN + OperatorShape::kN - 1) / OperatorShape::kN
  >;

   
   
   

  static int const kElementsPerAccess = 1;
  static int const kColumnsPerIteration = 8;
  static bool const kDivisible = 
    !(WarpShape::kM % OperatorShape::kM) && !(WarpShape::kN % OperatorShape::kN);

   
   
   

   
  static int const kIterationsPerInstruction = OperatorShape::kN / kColumnsPerIteration;

   
  static int const kIterations = OperatorCount::kColumn * kIterationsPerInstruction;

  using TileIterations = MatrixShape<kIterations, 1>;

   
  static int const kAccumulatorRowStride = 2;
  static int const kAccumulatorColumnStride = 4 * OperatorCount::kRow;
};

 

 
template <
    typename WarpShape,   
    typename OperatorShape,    
    int InterleavedK      
    >
struct TensorOpPolicy<WarpShape, OperatorShape,
                      layout::ColumnMajorInterleaved<InterleavedK> > {
   
  using OperatorCount = MatrixShape<WarpShape::kM / OperatorShape::kM,
                                    WarpShape::kN / OperatorShape::kN>;

   
   
   

  static int const kElementsPerAccess = 2;
  static int const kRowsPerIteration = 8;

   
   
   

   
  static int const kIterationsPerInstruction =
      OperatorShape::kM / kRowsPerIteration;

   
  static int const kIterations = WarpShape::kN / InterleavedK *
                                 OperatorCount::kRow *
                                 kIterationsPerInstruction;

  static int const kElementsPerIteration = InterleavedK / OperatorShape::kN * kElementsPerAccess;

  static int const kAccessPerIteration = kElementsPerIteration / kElementsPerAccess;

   
   
  using TileIterations = MatrixShape<1, WarpShape::kN / InterleavedK>;
};

 

}  
}  
}  

 
