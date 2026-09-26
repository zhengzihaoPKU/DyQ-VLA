 

 

#pragma once

#include "cutlass/cutlass.h"
#include "cutlass/gemm/kernel/default_gemm_universal.h"

#include "cutlass/gemm/kernel/gemm_universal_with_visitor.h"
#include "cutlass/gemm/kernel/gemm_universal_with_visitor_streamk.h"
#include "cutlass/epilogue/threadblock/epilogue_with_visitor_callbacks.h"

 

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
   
  int kAlignmentC,
   
  typename ElementAccumulator,
   
  typename ElementEpilogue,
   
  typename OperatorClass,
   
  typename ArchTag,
   
  typename ThreadblockShape,
   
  typename WarpShape,
   
  typename InstructionShape,
   
  typename FusionCallbacks,
   
  typename ThreadblockSwizzle,
   
  int Stages,
   
  typename Operator,
   
  int EpilogueStages = 1
>
struct DefaultGemmWithVisitor {

  using GemmBase = typename DefaultGemmUniversal<
    ElementA_, LayoutA_, TransformA, kAlignmentA, 
    ElementB_, LayoutB_, TransformB, kAlignmentB,
    ElementC_, LayoutC_, ElementAccumulator,
    OperatorClass,
    ArchTag,
    ThreadblockShape,
    WarpShape,
    InstructionShape,
    epilogue::thread::LinearCombination<
        ElementC_, kAlignmentC, 
        ElementAccumulator, ElementEpilogue 
    >,
    ThreadblockSwizzle,
    Stages,
    Operator
  >::GemmKernel;

   
  using Epilogue = cutlass::epilogue::threadblock::EpilogueWithVisitorCallbacks<
      typename GemmBase::Epilogue,
      FusionCallbacks,
      EpilogueStages
  >;

   
  template <class SwizzleT, class Enable = void>
  class SelectBase :
    public GemmWithEpilogueVisitor<
      typename GemmBase::Mma,
      Epilogue,
      SwizzleT>
  {};

   
  template <class SwizzleT>
  class SelectBase<SwizzleT, typename SwizzleT::StreamkFeature> :
    public GemmWithEpilogueVisitorStreamk<
      typename GemmBase::Mma,
      Epilogue,
      SwizzleT>
  {};

   
  using GemmKernel = SelectBase<ThreadblockSwizzle>;
};

 

}   
}   
}   

 
