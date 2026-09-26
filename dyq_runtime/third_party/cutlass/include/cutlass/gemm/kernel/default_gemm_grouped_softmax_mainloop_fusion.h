 

 

#pragma once

#include "cutlass/cutlass.h"

#include "cutlass/complex.h"
#include "cutlass/layout/matrix.h"
#include "cutlass/numeric_types.h"

#include "cutlass/gemm/kernel/gemm_grouped_softmax_mainloop_fusion.h"
#include "cutlass/gemm/kernel/gemm_transpose_operands.h"
#include "cutlass/gemm/kernel/default_gemm.h"
#include "cutlass/gemm/kernel/default_gemm_complex.h"
#include "cutlass/gemm/device/default_gemm_configuration.h"
#include "cutlass/gemm/threadblock/default_mma_softmax_mainloop_fusion.h"

#include "cutlass/layout/permute.h"

 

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
     
    typename ElementScaleBias_,
     
    typename LayoutScaleBias_,
     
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
     
    GroupScheduleMode GroupScheduleMode_ = GroupScheduleMode::kDeviceOnly,
     
    typename Operator = typename device::DefaultGemmConfiguration<
        OperatorClass, ArchTag, ElementA_, ElementB_, ElementC_,
        ElementAccumulator>::Operator,
     
    SharedMemoryClearOption SharedMemoryClear = SharedMemoryClearOption::kNone
    >
struct DefaultGemmGroupedSoftmaxMainloopFusion {
   
  static bool const kInternalTranspose = platform::is_same<LayoutC_, layout::ColumnMajor>::value;

  using MapArguments = kernel::detail::MapArguments<
    ElementA_,
    LayoutA_,
    ComplexTransform::kNone,
    kAlignmentA,
    ElementB_,
    LayoutB_,
    ComplexTransform::kNone,
    kAlignmentB,
    LayoutC_,
    kInternalTranspose
  >;

private:
   
  using Mma = typename cutlass::gemm::threadblock::DefaultMmaSoftmaxMainloopFusion<
      typename MapArguments::ElementA, typename MapArguments::LayoutA, MapArguments::kAlignmentA,
      typename MapArguments::ElementB, typename MapArguments::LayoutB, MapArguments::kAlignmentB,
      ElementScaleBias_, LayoutScaleBias_, ElementAccumulator, layout::RowMajor, OperatorClass, ArchTag,
      ThreadblockShape, WarpShape, InstructionShape, Stages, kInternalTranspose,
      Operator, false, SharedMemoryClear>::ThreadblockMma;

  static const int kPartitionsK = ThreadblockShape::kK / WarpShape::kK;

   
  using Epilogue =
      typename cutlass::epilogue::threadblock::DefaultEpilogueTensorOp<
          ThreadblockShape, typename Mma::Operator, kPartitionsK, EpilogueOutputOp,
          EpilogueOutputOp::kCount>::Epilogue;

public:
  using GemmKernel = kernel::GemmGroupedSoftmaxMainloopFusion<
    Mma,
    Epilogue,
    ThreadblockSwizzle,
    GroupScheduleMode_,
    kInternalTranspose
  >;
};

 

}   
}   
}   

 
