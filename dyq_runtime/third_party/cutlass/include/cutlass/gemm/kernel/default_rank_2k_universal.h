 

 

#pragma once

#include "cutlass/blas3.h"

#include "cutlass/complex.h"
#include "cutlass/layout/matrix.h"

#include "cutlass/gemm/kernel/rank_2k_universal.h"
#include "cutlass/gemm/kernel/default_rank_2k.h"
#include "cutlass/gemm/kernel/default_rank_2k_complex.h"

 

namespace cutlass {
namespace gemm {
namespace kernel {

 

template <
     
    typename ElementA_,
     
    typename LayoutA_,
     
    ComplexTransform TransformA,
     
    int kAlignmentA,
     
    typename ElementB_,
     
    typename LayoutB_,
     
    ComplexTransform TransformB,
     
    int kAlignmentB,
     
    typename ElementC_,
     
    typename LayoutC_,
     
    FillMode FillModeC_,
     
    typename ElementAccumulator,
     
    typename OperatorClass,
     
    typename ArchTag,
     
    typename ThreadblockShape,
     
    typename WarpShape,
     
    typename InstructionShape,
     
    typename EpilogueOutputOp,
     
    typename ThreadblockSwizzle,
     
    int Stages,
     
     
    bool SplitKSerial,
     
    typename Operator,
     
    BlasMode BlasMode_ = BlasMode::kSymmetric,
     
    typename Enable = void
    >
struct DefaultRank2KUniversal;

 
 
 
 

template <
     
    typename ElementA,
     
    typename LayoutA,
     
    int kAlignmentA,
     
    typename ElementB,
     
    typename LayoutB,
     
    int kAlignmentB,
     
    typename ElementC,
     
    typename LayoutC,
     
    FillMode FillModeC,
     
    typename ElementAccumulator,
     
    typename OperatorClass,
     
    typename ArchTag,
     
    typename ThreadblockShape,
     
    typename WarpShape,
     
    typename InstructionShape,
     
    typename EpilogueOutputOp,
     
    typename ThreadblockSwizzle,
     
    int Stages,
     
     
    bool SplitKSerial,
     
    typename Operator>
struct DefaultRank2KUniversal<
  ElementA,
  LayoutA,
  ComplexTransform::kNone,    
  kAlignmentA,
  ElementB,
  LayoutB,
  ComplexTransform::kNone,    
  kAlignmentB,
  ElementC,
  LayoutC,
  FillModeC,
  ElementAccumulator,
  OperatorClass,
  ArchTag,
  ThreadblockShape,
  WarpShape,
  InstructionShape,
  EpilogueOutputOp,
  ThreadblockSwizzle,
  Stages,
  SplitKSerial,
  Operator,
  BlasMode::kSymmetric,
  typename platform::enable_if< ! cutlass::is_complex<ElementAccumulator>::value>::type
> {

  using DefaultRank2Kkernel = typename kernel::DefaultRank2K<
    ElementA,
    LayoutA,
    kAlignmentA,
    ElementB,
    LayoutB,
    kAlignmentB,
    ElementC,
    LayoutC,
    FillModeC,
    ElementAccumulator,
    OperatorClass,
    ArchTag,
    ThreadblockShape,
    WarpShape,
    InstructionShape,
    EpilogueOutputOp,
    ThreadblockSwizzle,
    Stages,
    SplitKSerial,
    Operator,
    BlasMode::kSymmetric
  >::Rank2Kkernel;

     
  using Rank2Kkernel = kernel::Rank2KUniversal<
    typename DefaultRank2Kkernel::Mma1,
    typename DefaultRank2Kkernel::Mma2,
    typename DefaultRank2Kkernel::Epilogue, 
    ThreadblockSwizzle,
    FillModeC,
    BlasMode::kSymmetric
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
     
    FillMode FillModeC,
     
    typename ElementAccumulator,
     
    typename OperatorClass,
     
    typename ArchTag,
     
    typename ThreadblockShape,
     
    typename WarpShape,
     
    typename InstructionShape,
     
    typename EpilogueOutputOp,
     
    typename ThreadblockSwizzle,
     
    int Stages,
     
     
    bool SplitKSerial,
     
    typename Operator,
     
    BlasMode kBlasMode
  >

struct DefaultRank2KUniversal<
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
  FillModeC,
  ElementAccumulator,
  OperatorClass,
  ArchTag,
  ThreadblockShape,
  WarpShape,
  InstructionShape,
  EpilogueOutputOp,
  ThreadblockSwizzle,
  Stages,
  SplitKSerial,
  Operator,
  kBlasMode,
  typename platform::enable_if<cutlass::is_complex<ElementAccumulator>::value>::type
> {

  using DefaultRank2Kkernel = typename kernel::DefaultRank2KComplex<
    ElementA,
    LayoutA,
    ElementB,
    LayoutB,
    ElementC,
    LayoutC,
    FillModeC,
    ElementAccumulator,
    OperatorClass,
    ArchTag,
    ThreadblockShape,
    WarpShape,
    InstructionShape,
    EpilogueOutputOp,
    ThreadblockSwizzle,
    Stages,
    TransformA,
    TransformB,
    Operator,
    SplitKSerial,
    kBlasMode
  >::Rank2Kkernel;

     
  using Rank2Kkernel = kernel::Rank2KUniversal<
    typename DefaultRank2Kkernel::Mma1,
    typename DefaultRank2Kkernel::Mma2,
    typename DefaultRank2Kkernel::Epilogue, 
    ThreadblockSwizzle,
    FillModeC,
    kBlasMode
  >;
};

}   
}   
}   

 
