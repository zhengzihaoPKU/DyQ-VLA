 

 

#pragma once

#include "cutlass/blas3.h"

#include "cutlass/layout/matrix.h"
#include "cutlass/arch/wmma.h"

#include "cutlass/epilogue/threadblock/epilogue.h"
#include "cutlass/epilogue/thread/linear_combination.h"

#include "cutlass/gemm/gemm.h"
#include "cutlass/gemm/kernel/rank_k_universal.h"
#include "cutlass/gemm/threadblock/default_mma_core_sm75.h"
#include "cutlass/gemm/threadblock/default_mma_core_sm70.h"
#include "cutlass/gemm/threadblock/default_mma_core_sm80.h"
#include "cutlass/gemm/threadblock/default_mma.h"
#include "cutlass/gemm/threadblock/default_mma_core_simt.h"
#include "cutlass/gemm/threadblock/threadblock_swizzle.h"

#include "cutlass/epilogue/threadblock/default_epilogue_tensor_op_blas3.h"
#include "cutlass/epilogue/threadblock/default_epilogue_volta_tensor_op.h"
#include "cutlass/epilogue/threadblock/default_epilogue_simt.h"
#include "cutlass/transform/threadblock/predicated_tile_iterator.h"

#if defined(CUTLASS_ARCH_WMMA_ENABLED)
#include "cutlass/epilogue/threadblock/default_epilogue_wmma_tensor_op.h"
#endif  


 

namespace cutlass {
namespace gemm {
namespace kernel {

 

template <
     
    typename ElementA_,
     
    typename LayoutA_,
     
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
     
    BlasMode BlasMode_ = BlasMode::kSymmetric>
struct DefaultRankK;

 

 
template <
     
    typename ElementA,
     
    typename LayoutA,
     
    int kAlignmentA,
     
    typename ElementC,
     
    FillMode FillModeC,
     
    typename ElementAccumulator,
     
    typename ThreadblockShape,
     
    typename WarpShape,
     
    typename InstructionShape,
     
    typename EpilogueOutputOp,
     
    typename ThreadblockSwizzle,
     
    int Stages,
     
     
    bool SplitKSerial,
     
    typename Operator>
struct DefaultRankK<
                    ElementA, LayoutA, kAlignmentA, 
                    ElementC,layout::RowMajor, FillModeC, 
                    ElementAccumulator, arch::OpClassTensorOp, arch::Sm90, 
                    ThreadblockShape, WarpShape, InstructionShape,
                    EpilogueOutputOp, ThreadblockSwizzle, Stages, SplitKSerial,
                    Operator> {
   
  using Mma = typename cutlass::gemm::threadblock::DefaultMma<
      ElementA, LayoutA, 
      kAlignmentA, 
      ElementA, typename layout::LayoutTranspose<LayoutA>::type, 
      kAlignmentA,
      ElementAccumulator, layout::RowMajor, arch::OpClassTensorOp, arch::Sm90,
      ThreadblockShape, WarpShape, InstructionShape, Stages,
      Operator>::ThreadblockMma;
  

  static const int kPartitionsK = ThreadblockShape::kK / WarpShape::kK;

   
  using Epilogue =
      typename cutlass::epilogue::threadblock::DefaultEpilogueTensorOpBlas3<
          ThreadblockShape, typename Mma::Operator, kPartitionsK, EpilogueOutputOp,
          EpilogueOutputOp::kCount, BlasMode::kSymmetric>::Epilogue;

   
  using RankKkernel = kernel::RankKUniversal<Mma, Epilogue, ThreadblockSwizzle, FillModeC>;
};

 

 
template <
     
    typename ElementA,
     
    typename LayoutA,
     
    int kAlignmentA,
     
    typename ElementC,
     
    FillMode FillModeC,
     
    typename ElementAccumulator,
     
    typename ThreadblockShape,
     
    typename WarpShape,
     
    typename InstructionShape,
     
    typename EpilogueOutputOp,
     
    typename ThreadblockSwizzle,
     
    int Stages,
     
     
    bool SplitKSerial,
     
    typename Operator>
struct DefaultRankK<
                    ElementA, LayoutA, kAlignmentA, 
                    ElementC,layout::RowMajor, FillModeC, 
                    ElementAccumulator, arch::OpClassTensorOp, arch::Sm80, 
                    ThreadblockShape, WarpShape, InstructionShape,
                    EpilogueOutputOp, ThreadblockSwizzle, Stages, SplitKSerial,
                    Operator> {
   
  using Mma = typename cutlass::gemm::threadblock::DefaultMma<
      ElementA, LayoutA, 
      kAlignmentA, 
      ElementA, typename layout::LayoutTranspose<LayoutA>::type, 
      kAlignmentA,
      ElementAccumulator, layout::RowMajor, arch::OpClassTensorOp, arch::Sm80,
      ThreadblockShape, WarpShape, InstructionShape, Stages,
      Operator>::ThreadblockMma;
  

  static const int kPartitionsK = ThreadblockShape::kK / WarpShape::kK;

   
  using Epilogue =
      typename cutlass::epilogue::threadblock::DefaultEpilogueTensorOpBlas3<
          ThreadblockShape, typename Mma::Operator, kPartitionsK, EpilogueOutputOp,
          EpilogueOutputOp::kCount, BlasMode::kSymmetric>::Epilogue;

   
  using RankKkernel = kernel::RankKUniversal<Mma, Epilogue, ThreadblockSwizzle, FillModeC>;
};
 


}   
}   
}   
