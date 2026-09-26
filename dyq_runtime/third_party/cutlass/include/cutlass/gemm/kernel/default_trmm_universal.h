 

 

#pragma once

#include "cutlass/blas3.h"

#include "cutlass/complex.h"
#include "cutlass/layout/matrix.h"

#include "cutlass/gemm/kernel/trmm_universal.h"
#include "cutlass/gemm/kernel/default_trmm.h"
#include "cutlass/gemm/kernel/default_trmm_complex.h"

 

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
     
    SideMode kSideMode,
     
    FillMode kFillMode,
     
    DiagType kDiagType,
     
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
     
    typename Enable = void
    >
struct DefaultTrmmUniversal;

 
 
 
 

template <
     
    typename ElementA,
     
    typename LayoutA,
     
    int kAlignmentA,
     
    typename ElementB,
     
    typename LayoutB,
     
    int kAlignmentB,
     
    SideMode kSideMode,
     
    FillMode kFillMode,
     
    DiagType kDiagType,
     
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
struct DefaultTrmmUniversal<
  ElementA,
  LayoutA,
  ComplexTransform::kNone,    
  kAlignmentA,
  ElementB,
  LayoutB,
  ComplexTransform::kNone,    
  kAlignmentB,
  kSideMode,
  kFillMode,
  kDiagType,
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
  typename platform::enable_if< ! cutlass::is_complex<ElementAccumulator>::value>::type
> {

  using DefaultTrmmKernel = typename kernel::DefaultTrmm<
    ElementA,
    LayoutA,
    kAlignmentA,
    ElementB,
    LayoutB,
    kAlignmentB,
    kSideMode,
    kFillMode,
    kDiagType,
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
    Operator
  >::TrmmKernel;

     
  using TrmmKernel = kernel::TrmmUniversal<
    typename DefaultTrmmKernel::Mma,
    typename DefaultTrmmKernel::Epilogue, 
    ThreadblockSwizzle,
    kSideMode,
    kFillMode,
    kDiagType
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
     
    SideMode kSideMode,
     
    FillMode kFillMode,
     
    DiagType kDiagType,
     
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
     
    typename Operator
  >
struct DefaultTrmmUniversal<
  ElementA,
  LayoutA,
  TransformA,
  kAlignmentA,
  ElementB,
  LayoutB,
  TransformB,
  kAlignmentB,
  kSideMode,
  kFillMode,
  kDiagType,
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
  typename platform::enable_if<cutlass::is_complex<ElementAccumulator>::value>::type
> {

  using DefaultTrmmKernel = typename kernel::DefaultTrmmComplex<
    ElementA,
    LayoutA,
    ElementB,
    LayoutB,
    kSideMode,
    kFillMode,
    kDiagType,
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
    TransformA,
    TransformB,
    Operator,
    SplitKSerial
  >::TrmmKernel;

   
  using TrmmKernel = kernel::TrmmUniversal<
    typename DefaultTrmmKernel::Mma,
    typename DefaultTrmmKernel::Epilogue, 
    ThreadblockSwizzle,
    kSideMode,
    kFillMode,
    kDiagType
  >;
};

 

}   
}   
}   

 
