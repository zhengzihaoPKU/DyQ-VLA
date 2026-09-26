 

#pragma once

#include "cutlass/gemm/threadblock/gemv.h"
#include "cutlass/gemm/threadblock/default_gemv_core.h"
#include "cutlass/gemm/threadblock/threadblock_swizzle.h"

namespace cutlass {
namespace gemm {
namespace kernel {

 

template <
     
    typename ThreadBlockShape_,
     
    typename ThreadShape_,
     
    typename ElementA_,
     
    typename LayoutA_,
     
    typename ElementB_,
     
    typename LayoutB_,
     
    typename ElementCD_,
     
    typename LayoutCD_,
     
    typename ElementAccumulator_ = ElementCD_>
struct DefaultGemv {

   
  using ThreadBlockShape = ThreadBlockShape_;

   
  using ThreadShape = ThreadShape_;

   
  using ElementA = ElementA_;

   
  using LayoutA = LayoutA_;

   
  using ElementB = ElementB_;

   
  using LayoutB = LayoutB_;

   
  using ElementAccumulator = ElementAccumulator_;

   
  using LayoutAccumulator = LayoutCD_;

   
  using ElementCD = ElementCD_;

   
  using LayoutCD = LayoutCD_;

   
  using Core = typename cutlass::gemm::threadblock::DefaultGemvCore<
      ThreadBlockShape, ThreadShape, ElementA, LayoutA, ElementB, LayoutB,
      ElementAccumulator, LayoutAccumulator>;

   
  using ThreadBlockGemv = cutlass::gemm::threadblock::Gemv<Core>;

   
  using IteratorA = typename ThreadBlockGemv::IteratorA;

   
  using IteratorB = typename ThreadBlockGemv::IteratorB;

   
  using IteratorPolicyCD = typename platform::conditional<
        platform::is_same<LayoutCD, layout::RowMajor>::value,
        cutlass::transform::PitchLinearTilePolicyStripminedThreadContiguous<
          layout::PitchLinearShape<ThreadBlockShape::kN, ThreadBlockShape::kM>, Core::kThreadsPerN, ThreadShape::kN>,
        cutlass::transform::PitchLinearTilePolicyStripminedThreadStrided<
          layout::PitchLinearShape<ThreadBlockShape::kM, ThreadBlockShape::kN>, Core::kThreadsPerN, ThreadShape::kM>>::type;

   
  using IteratorCD = cutlass::transform::threadblock::PredicatedTileIterator<
   cutlass::MatrixShape<ThreadBlockShape::kM, ThreadBlockShape::kN>, ElementCD, LayoutCD, 0, IteratorPolicyCD>;

   
  using FragmentCD = typename IteratorCD::Fragment;

   
  using ThreadBlockSwizzle = cutlass::gemm::threadblock::GemvBatchedStridedThreadblockDefaultSwizzle;
};

 

}   
}   
}   
