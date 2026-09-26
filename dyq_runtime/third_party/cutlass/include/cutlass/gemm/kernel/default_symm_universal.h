 

 

#pragma once

#include "cutlass/blas3.h"

#include "cutlass/complex.h"
#include "cutlass/layout/matrix.h"

#include "cutlass/gemm/kernel/symm_universal.h"
#include "cutlass/gemm/kernel/default_symm.h"
#include "cutlass/gemm/kernel/default_symm_complex.h"

 

namespace cutlass {
namespace gemm {
namespace kernel {

 

template <
     
    typename ElementA_,
     
    typename LayoutA_,
     
    SideMode SideModeA,
     
    FillMode FillModeA,
     
    int kAlignmentA,
     
    typename ElementB_,
     
    typename LayoutB_,
     
    int kAlignmentB,
     
    typename ElementC_,
     
    typename LayoutC_,
     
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
struct DefaultSymmUniversal;

 
 
 
 

template <
     
    typename ElementA,
     
    typename LayoutA,
     
    SideMode SideModeA,
     
    FillMode FillModeA,
     
    int kAlignmentA,
     
    typename ElementB,
     
    typename LayoutB,
     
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
     
     
    bool SplitKSerial,
     
    typename Operator>
struct DefaultSymmUniversal<
  ElementA,
  LayoutA,
  SideModeA,
  FillModeA,
  kAlignmentA,
  ElementB,
  LayoutB,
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
  SplitKSerial,
  Operator,
  BlasMode::kSymmetric,
  typename platform::enable_if< ! cutlass::is_complex<ElementAccumulator>::value>::type
> {

  using DefaultSymmkernel = typename kernel::DefaultSymm<
    ElementA,
    LayoutA,
    SideModeA,
    FillModeA,
    kAlignmentA,
    ElementB,
    LayoutB,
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
    SplitKSerial,
    Operator,
    BlasMode::kSymmetric
  >::SymmKernel;

     
  using SymmKernel = kernel::SymmUniversal<
    typename DefaultSymmkernel::Mma1,
    typename DefaultSymmkernel::Mma2,
    typename DefaultSymmkernel::Epilogue, 
    ThreadblockSwizzle,
    SideModeA,
    FillModeA
  >;
};

 

 
 
 

template <
     
    typename ElementA,
     
    typename LayoutA,
     
    SideMode SideModeA,
     
    FillMode FillModeA,
     
    int kAlignmentA,
     
    typename ElementB,
     
    typename LayoutB,
     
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
     
     
    bool SplitKSerial,
     
    typename Operator,
     
    BlasMode kBlasMode
  >

struct DefaultSymmUniversal<
  ElementA,
  LayoutA,
  SideModeA,
  FillModeA, 
  kAlignmentA,
  ElementB,
  LayoutB,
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
  SplitKSerial,
  Operator,
  kBlasMode,
  typename platform::enable_if<cutlass::is_complex<ElementAccumulator>::value>::type
> {

  using DefaultSymmkernel = typename kernel::DefaultSymmComplex<
    ElementA,
    LayoutA,
    SideModeA,
    FillModeA,
    ElementB,
    LayoutB,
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
    SplitKSerial,
    kBlasMode
  >::SymmKernel;

     
  using SymmKernel = kernel::SymmUniversal<
    typename DefaultSymmkernel::Mma1,
    typename DefaultSymmkernel::Mma2,
    typename DefaultSymmkernel::Epilogue, 
    ThreadblockSwizzle,
    SideModeA,
    FillModeA
  >;
};

}   
}   
}   

 
