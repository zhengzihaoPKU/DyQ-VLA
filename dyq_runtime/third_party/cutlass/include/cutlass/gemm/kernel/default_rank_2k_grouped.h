 

 

#pragma once

#include "cutlass/cutlass.h"

#include "cutlass/complex.h"
#include "cutlass/layout/matrix.h"
#include "cutlass/numeric_types.h"

#include "cutlass/gemm/kernel/rank_2k_transpose_operands.h"
#include "cutlass/gemm/kernel/default_rank_2k.h"
#include "cutlass/gemm/kernel/default_rank_2k_complex.h"

 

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
     
    typename Operator,
     
    BlasMode BlasMode_ = BlasMode::kSymmetric,
     
    GroupScheduleMode GroupScheduleMode_ = GroupScheduleMode::kDeviceOnly,
     
    typename Enable = void
    >
struct DefaultRank2KGrouped;

 
 
 
 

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
     
    typename Operator,
     
    BlasMode BlasMode_,
     
    GroupScheduleMode GroupScheduleMode_
    >
struct DefaultRank2KGrouped<ElementA, LayoutA, TransformA, kAlignmentA,
          ElementB, LayoutB, TransformB, kAlignmentB,
          ElementC, LayoutC,
          FillModeC, ElementAccumulator, OperatorClass, ArchTag, ThreadblockShape,
          WarpShape, InstructionShape, EpilogueOutputOp,
          ThreadblockSwizzle, Stages, Operator, BlasMode_, GroupScheduleMode_,
          typename platform::enable_if< ! cutlass::is_complex<ElementAccumulator>::value>::type
> {
   
  static bool const kInternalTranspose = platform::is_same<LayoutC, layout::ColumnMajor>::value;

  using MapArguments = kernel::detail::Rank2KMapArguments<
    ElementA,
    LayoutA,
    TransformA,
    kAlignmentA,
    ElementB,
    LayoutB,
    TransformB,
    kAlignmentB,
    LayoutC,
    FillModeC,
    kInternalTranspose
  >;

   
  using DefaultRank2Kkernel = typename kernel::DefaultRank2K<
    typename MapArguments::ElementA,
    typename MapArguments::LayoutA,
    MapArguments::kAlignmentA,
    typename MapArguments::ElementB,
    typename MapArguments::LayoutB,
    MapArguments::kAlignmentB,
    ElementC,
    typename MapArguments::LayoutC,
    MapArguments::kFillModeC,
    ElementAccumulator,
    OperatorClass,
    ArchTag,
    ThreadblockShape,
    WarpShape,
    InstructionShape,
    EpilogueOutputOp,
    ThreadblockSwizzle,
    Stages,
    false,                   
    Operator,
    BlasMode_
  >::Rank2Kkernel;

   
  using Rank2Kkernel = kernel::Rank2KGrouped<
    typename DefaultRank2Kkernel::Mma1,
    typename DefaultRank2Kkernel::Mma2,
    typename DefaultRank2Kkernel::Epilogue,
    ThreadblockSwizzle,
    TransformA,
    TransformB,
    DefaultRank2Kkernel::kFillModeC,
    DefaultRank2Kkernel::kBlasMode,
    GroupScheduleMode_,
    kInternalTranspose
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
     
    typename Operator,
     
    BlasMode BlasMode_,
     
    GroupScheduleMode GroupScheduleMode_
    >
struct DefaultRank2KGrouped<ElementA, LayoutA, TransformA, kAlignmentA,
          ElementB, LayoutB, TransformB, kAlignmentB,
          ElementC, LayoutC,
          FillModeC, ElementAccumulator, OperatorClass, ArchTag, ThreadblockShape,
          WarpShape, InstructionShape, EpilogueOutputOp,
          ThreadblockSwizzle, Stages, Operator, BlasMode_, GroupScheduleMode_,
          typename platform::enable_if<cutlass::is_complex<ElementAccumulator>::value>::type
> {
   
  static bool const kInternalTranspose = platform::is_same<LayoutC, layout::ColumnMajor>::value;

  using MapArguments = kernel::detail::Rank2KMapArguments<
    ElementA,
    LayoutA,
    TransformA,
    kAlignmentA,
    ElementB,
    LayoutB,
    TransformB,
    kAlignmentB,
    LayoutC,
    FillModeC,
    kInternalTranspose
  >;

   
  using DefaultRank2Kkernel = typename kernel::DefaultRank2KComplex<
    typename MapArguments::ElementA,
    typename MapArguments::LayoutA,
    typename MapArguments::ElementB,
    typename MapArguments::LayoutB,
    ElementC,
    typename MapArguments::LayoutC,
    MapArguments::kFillModeC,
    ElementAccumulator,
    OperatorClass,
    ArchTag,
    ThreadblockShape,
    WarpShape,
    InstructionShape,
    EpilogueOutputOp,
    ThreadblockSwizzle,
    Stages,
    MapArguments::kTransformA,
    MapArguments::kTransformB,
    Operator,
    false,                   
    BlasMode_
  >::Rank2Kkernel;

   
   
   
   
   
  using Rank2Kkernel = kernel::Rank2KGrouped<
    typename DefaultRank2Kkernel::Mma1,
    typename DefaultRank2Kkernel::Mma2,
    typename DefaultRank2Kkernel::Epilogue,
    ThreadblockSwizzle,
    TransformA,
    TransformB,
    DefaultRank2Kkernel::kFillModeC,
    DefaultRank2Kkernel::kBlasMode,
    GroupScheduleMode_,
    kInternalTranspose
  >;
};

 

}   
}   
}   

 
