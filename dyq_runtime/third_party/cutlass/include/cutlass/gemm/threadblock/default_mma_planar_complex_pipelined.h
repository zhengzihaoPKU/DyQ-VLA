 
 

#pragma once

#include "cutlass/cutlass.h"
#include "cutlass/transform/threadblock/predicated_tile_iterator.h"

#include "cutlass/gemm/warp/mma_planar_complex.h"
#include "cutlass/gemm/threadblock/default_mma.h"
#include "cutlass/gemm/threadblock/mma_planar_complex_pipelined.h"

 

namespace cutlass {
namespace gemm {
namespace threadblock {

 

template <
   
  typename ElementA_,
   
  typename LayoutA_,
   
  int kAlignmentA,
   
  typename ElementB_,
   
  typename LayoutB_,
   
  int kAlignmentB,
   
  typename ElementAccumulator_,
   
  typename LayoutC_,
   
  typename OperatorClass_,
   
  typename ArchTag_,
   
  typename ThreadblockShape_,
   
  typename WarpShape_,
   
  typename InstructionShape_,
   
  int Stages,
   
  ComplexTransform TransformA = ComplexTransform::kNone,
   
  ComplexTransform TransformB = ComplexTransform::kNone,
   
  typename Operator = arch::OpMultiplyAdd
>
struct DefaultMmaPlanarComplexPipelined {

   
  using RealMma = typename DefaultMma<
    ElementA_,
    LayoutA_,
    kAlignmentA,
    ElementB_,
    LayoutB_,
    kAlignmentB,
    ElementAccumulator_,
    LayoutC_,
    OperatorClass_,
    ArchTag_,
    ThreadblockShape_,
    WarpShape_,
    InstructionShape_,
    Stages,
    Operator
  >::ThreadblockMma;

  using ThreadblockMma = MmaPlanarComplexPipelined<
    ThreadblockShape_,
    typename RealMma::IteratorA,
    typename RealMma::SmemIteratorA,
    typename RealMma::IteratorB,
    typename RealMma::SmemIteratorB,
    ElementAccumulator_,
    LayoutC_,
    typename RealMma::Policy,
    Stages,
    TransformA,
    TransformB
  >;
};

 

}  
}  
}  

 
