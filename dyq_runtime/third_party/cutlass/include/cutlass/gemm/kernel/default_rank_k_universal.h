 

 

#pragma once

#include "cutlass/blas3.h"

#include "cutlass/complex.h"
#include "cutlass/layout/matrix.h"

#include "cutlass/gemm/kernel/rank_k_universal.h"
#include "cutlass/gemm/kernel/default_rank_k.h"
#include "cutlass/gemm/kernel/default_rank_k_complex.h"

 

namespace cutlass {
namespace gemm {
namespace kernel {

 

template <
     
    typename ElementA_,
     
    typename LayoutA_,
     
    ComplexTransform TransformA,
     
    int kAlignmentA,
     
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
struct DefaultRankKUniversal;

 
 
 
 

template <
     
    typename ElementA,
     
    typename LayoutA,
     
    int kAlignmentA,
     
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
struct DefaultRankKUniversal<
  ElementA,
  LayoutA,
  ComplexTransform::kNone,    
  kAlignmentA,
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

  using DefaultRankKkernel = typename kernel::DefaultRankK<
    ElementA,
    LayoutA,
    kAlignmentA,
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
  >::RankKkernel;

     
  using RankKkernel = kernel::RankKUniversal<
    typename DefaultRankKkernel::Mma,
    typename DefaultRankKkernel::Epilogue, 
    ThreadblockSwizzle,
    FillModeC
  >;
};

 

 
 
 
template <
     
    typename ElementA,
     
    typename LayoutA,
     
    ComplexTransform TransformA,
     
    int kAlignmentA,
     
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

struct DefaultRankKUniversal<
  ElementA,
  LayoutA,
  TransformA,   
  kAlignmentA,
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

  using DefaultRankKkernel = typename kernel::DefaultRankKComplex<
    ElementA,
    LayoutA,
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
    Operator,
    SplitKSerial,
    kBlasMode
  >::RankKkernel;

     
  using RankKkernel = kernel::RankKUniversal<
    typename DefaultRankKkernel::Mma,
    typename DefaultRankKkernel::Epilogue, 
    ThreadblockSwizzle,
    FillModeC
  >;
};

}   
}   
}   

 
