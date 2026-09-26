 

 

#pragma once

#include "cutlass/arch/arch.h"
#include "cutlass/cutlass.h"
#include "cutlass/gemm/threadblock/default_mma_core_sm80.h"
#include "cutlass/gemm/threadblock/default_mma.h"
#include "cutlass/gemm/threadblock/mma_planar_complex_multistage.h"

#include "cutlass/numeric_types.h"
#include "cutlass/transform/threadblock/predicated_tile_iterator.h"

 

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
struct DefaultMmaPlanarComplexMultistage {

     
    using RealMmaMultistage = typename DefaultMma<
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

    using ThreadblockMma = MmaPlanarComplexMultistage<
      ThreadblockShape_,
      typename RealMmaMultistage::IteratorA,
      typename RealMmaMultistage::SmemIteratorA,
      cutlass::arch::CacheOperation::Global,
      typename RealMmaMultistage::IteratorB,
      typename RealMmaMultistage::SmemIteratorB,
      cutlass::arch::CacheOperation::Global,
      ElementAccumulator_,
      LayoutC_,
      typename RealMmaMultistage::Policy,
      Stages,
      TransformA,
      TransformB
    >;
};

 

}    
}    
}    


 
