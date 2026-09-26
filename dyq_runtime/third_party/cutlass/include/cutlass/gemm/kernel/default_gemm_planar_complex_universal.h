 

 

#pragma once

#include "cutlass/cutlass.h"

#include "cutlass/complex.h"
#include "cutlass/layout/matrix.h"
#include "cutlass/numeric_types.h"

#include "cutlass/gemm/kernel/gemm_planar_complex.h"
#include "cutlass/gemm/kernel/gemm_planar_complex_array.h"
#include "cutlass/gemm/kernel/default_gemm.h"
#include "cutlass/gemm/kernel/default_gemm_complex.h"

#include "cutlass/epilogue/threadblock/default_epilogue_planar_complex.h"
#include "cutlass/gemm/threadblock/default_mma_planar_complex_pipelined.h"
#include "cutlass/gemm/threadblock/default_mma_planar_complex_multistage.h" 

 

namespace cutlass {
namespace gemm {
namespace kernel {

 

template <
     
    typename ElementA,
     
    typename LayoutA,
     
    ComplexTransform TransformA,
     
    int kAlignmentA,
     
    typename ElementB,
     
    typename LayoutB,
     
    ComplexTransform TransformB,
     
    int kAlignmentB,
     
    typename ElementC,
     
    typename LayoutC,
     
    typename ElementAccumulator,
     
    typename OperatorClass,
     
    typename ArchTag,
     
    typename ThreadblockShape,
     
    typename WarpShape,
     
    typename InstructionShape,
     
    typename EpilogueOutputOp,
     
    typename ThreadblockSwizzle,
     
    int Stages,
     
    typename Operator,
     
    typename Enable = void
  >
struct DefaultGemmPlanarComplexUniversal;

 

 
template <
     
    typename ElementA,
     
    typename LayoutA,
     
    ComplexTransform TransformA,
     
    int kAlignmentA,
     
    typename ElementB,
     
    typename LayoutB,
     
    ComplexTransform TransformB,
     
    int kAlignmentB,
     
    typename ElementC,
     
    typename LayoutC,
     
    typename ElementAccumulator,
     
    typename OperatorClass,
     
    typename ArchTag,
     
    typename ThreadblockShape,
     
    typename WarpShape,
     
    typename InstructionShape,
     
    typename EpilogueOutputOp,
     
    typename ThreadblockSwizzle,
     
    int Stages,
     
    typename Operator
  >
struct DefaultGemmPlanarComplexUniversal<
  ElementA,
  LayoutA,
  TransformA,
  kAlignmentA,
  ElementB,
  LayoutB,
  TransformB,
  kAlignmentB,
  ElementC,
  LayoutC,
  ElementAccumulator,
  OperatorClass,
  ArchTag,
  ThreadblockShape,
  WarpShape,
  InstructionShape,
  EpilogueOutputOp,
  ThreadblockSwizzle,
  Stages,
  Operator,
  typename platform::enable_if<(Stages <= 2)>::type 
> {

   
  using Mma = typename gemm::threadblock::DefaultMmaPlanarComplexPipelined<
    ElementA,
    LayoutA,
    kAlignmentA,
    ElementB,
    LayoutB,
    kAlignmentB,
    ElementAccumulator,
    LayoutC,
    OperatorClass,
    ArchTag,
    ThreadblockShape,
    WarpShape,
    InstructionShape,
    Stages,
    TransformA,
    TransformB,
    Operator
  >::ThreadblockMma;

   
  using Epilogue = typename epilogue::threadblock::DefaultEpiloguePlanarComplex<
    ThreadblockShape,
    typename Mma::Policy::Operator,
    OperatorClass,
    ArchTag,
    ThreadblockShape::kK / WarpShape::kK,
    EpilogueOutputOp,
    EpilogueOutputOp::kCount  
  >::Epilogue;

   
  using GemmKernel = kernel::GemmPlanarComplex<
    Mma,
    Epilogue, 
    ThreadblockSwizzle
  >;

   
  using GemmArrayKernel = kernel::GemmPlanarComplexArray<
    Mma,
    Epilogue,
    ThreadblockSwizzle
  >;
};
  
 

 
template <
     
    typename ElementA,
     
    typename LayoutA,
     
    ComplexTransform TransformA,
     
    int kAlignmentA,
     
    typename ElementB,
     
    typename LayoutB,
     
    ComplexTransform TransformB,
     
    int kAlignmentB,
     
    typename ElementC,
     
    typename LayoutC,
     
    typename ElementAccumulator,
     
    typename OperatorClass,
     
    typename ArchTag,
     
    typename ThreadblockShape,
     
    typename WarpShape,
     
    typename InstructionShape,
     
    typename EpilogueOutputOp,
     
    typename ThreadblockSwizzle,
     
    int Stages,
     
    typename Operator
  >
struct DefaultGemmPlanarComplexUniversal<
  ElementA,
  LayoutA,
  TransformA,
  kAlignmentA,
  ElementB,
  LayoutB,
  TransformB,
  kAlignmentB,
  ElementC,
  LayoutC,
  ElementAccumulator,
  OperatorClass,
  ArchTag,
  ThreadblockShape,
  WarpShape,
  InstructionShape,
  EpilogueOutputOp,
  ThreadblockSwizzle,
  Stages,
  Operator,
  typename platform::enable_if<(Stages > 2)>::type 
> {

   
  using Mma = typename gemm::threadblock::DefaultMmaPlanarComplexMultistage<
    ElementA,
    LayoutA,
    kAlignmentA,
    ElementB,
    LayoutB,
    kAlignmentB,
    ElementAccumulator,
    LayoutC,
    OperatorClass,
    ArchTag,
    ThreadblockShape,
    WarpShape,
    InstructionShape,
    Stages,
    TransformA,
    TransformB,
    Operator
  >::ThreadblockMma;

   
  using Epilogue = typename epilogue::threadblock::DefaultEpiloguePlanarComplex<
    ThreadblockShape,
    typename Mma::Policy::Operator,
    OperatorClass,
    ArchTag,
    ThreadblockShape::kK / WarpShape::kK,
    EpilogueOutputOp,
    EpilogueOutputOp::kCount  
  >::Epilogue;

   
  using GemmKernel = kernel::GemmPlanarComplex<
    Mma,
    Epilogue, 
    ThreadblockSwizzle
  >;

   
  using GemmArrayKernel = kernel::GemmPlanarComplexArray<
    Mma,
    Epilogue,
    ThreadblockSwizzle
  >;
};

 

}   
}   
}   

 
