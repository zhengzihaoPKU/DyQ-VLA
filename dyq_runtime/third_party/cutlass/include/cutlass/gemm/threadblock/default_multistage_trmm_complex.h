 

 

#pragma once

#include "cutlass/blas3.h"
#include "cutlass/arch/arch.h"
#include "cutlass/gemm/threadblock/default_mma_core_sm80.h"
#include "cutlass/numeric_types.h"
#include "cutlass/transform/threadblock/predicated_tile_iterator_triangular_matrix.h"
#include "cutlass/gemm/threadblock/mma_blas3_multistage.h"

 

namespace cutlass {
namespace gemm {
namespace threadblock {

 

template <
     
    typename ElementA_,
     
    typename LayoutA_,
     
    typename ElementB_,
     
    typename LayoutB_,
     
    SideMode kSideMode,
     
    FillMode kFillMode,
     
    DiagType kDiagType,
     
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
     
    typename Operator = arch::OpMultiplyAddComplex,
     
    BlasMode BlasMode_ = BlasMode::kTriangular,
     
     
    bool AccumulatorsInRowMajor = false>
struct DefaultMultistageTrmmComplex;

 

 
template <
     
    typename ElementA,
     
    typename LayoutA,
     
    typename ElementB,
     
    typename LayoutB,
     
    SideMode kSideMode,
     
    FillMode kFillMode,
     
    DiagType kDiagType,
     
    typename ElementAccumulator,
     
    typename OperatorClass,
     
    typename ArchTag,
     
    typename ThreadblockShape,
     
    typename WarpShape,
     
    typename InstructionShape,
     
    int Stages,
     
    ComplexTransform TransformA,
     
    ComplexTransform TransformB,
     
    typename Operator>
struct DefaultMultistageTrmmComplex<ElementA, LayoutA, ElementB, LayoutB,
                            kSideMode, kFillMode, kDiagType,
                            ElementAccumulator, layout::RowMajor, OperatorClass, ArchTag, ThreadblockShape, WarpShape,
                            InstructionShape, Stages, TransformA, TransformB, Operator> {
   
  using MmaCore = typename cutlass::gemm::threadblock::DefaultMultistageMmaComplexCore<
      ThreadblockShape, WarpShape, InstructionShape, ElementA, LayoutA, 
      ElementB, LayoutB, ElementAccumulator, layout::RowMajor, OperatorClass,
      Stages, TransformA, TransformB, Operator>;

   
  using ThreadMapA = typename MmaCore::IteratorThreadMapA;
  using AccessTypeA = cutlass::Array<ElementA, ThreadMapA::kElementsPerAccess>;
  using IteratorA =
      cutlass::transform::threadblock::PredicatedTileAccessIteratorTriangularMatrix<
          cutlass::MatrixShape<ThreadblockShape::kM, ThreadblockShape::kK>,
          ElementA, LayoutA, 1, ThreadMapA, 
          kSideMode, kFillMode, kDiagType, 
          AccessTypeA>;

   
  using ThreadMapB = typename MmaCore::IteratorThreadMapB;
  using AccessTypeB = cutlass::Array<ElementB, ThreadMapB::kElementsPerAccess>;
  using IteratorB =
      cutlass::transform::threadblock::PredicatedTileAccessIteratorTriangularMatrix<
          cutlass::MatrixShape<ThreadblockShape::kK, ThreadblockShape::kN>,
          ElementB, LayoutB, 0, ThreadMapB, 
          kSideMode, FillMode::kFull, DiagType::kInvalid,
          AccessTypeB>;

   
  using ThreadblockMma = cutlass::gemm::threadblock::MmaMultistage<
      typename MmaCore::Shape, IteratorA, typename MmaCore::SmemIteratorA,
      MmaCore::kCacheOpA, IteratorB, typename MmaCore::SmemIteratorB,
      MmaCore::kCacheOpB, ElementAccumulator, layout::RowMajor,
      typename MmaCore::MmaPolicy, Stages, SharedMemoryClearOption::kZfill>;
};

 

 
template <
     
    typename ElementA,
     
    typename LayoutA,
     
    typename ElementB,
     
    typename LayoutB,
     
    FillMode kFillMode,
     
    DiagType kDiagType,
     
    typename ElementAccumulator,
     
    typename OperatorClass,
     
    typename ArchTag,
     
    typename ThreadblockShape,
     
    typename WarpShape,
     
    typename InstructionShape,
     
    int Stages,
     
    ComplexTransform TransformA,
     
    ComplexTransform TransformB,
     
    typename Operator>
struct DefaultMultistageTrmmComplex<ElementA, LayoutA, ElementB, LayoutB,
                            SideMode::kRight, kFillMode, kDiagType,
                            ElementAccumulator, layout::RowMajor, OperatorClass, ArchTag, ThreadblockShape, WarpShape,
                            InstructionShape, Stages, TransformA, TransformB, Operator> {
   
  using MmaCore = typename cutlass::gemm::threadblock::DefaultMultistageMmaComplexCore<
      ThreadblockShape, WarpShape, InstructionShape, ElementA, LayoutA, 
      ElementB, LayoutB, ElementAccumulator, layout::RowMajor, OperatorClass,
      Stages, TransformA, TransformB, Operator>;

   
  using ThreadMapA = typename MmaCore::IteratorThreadMapA;
  using AccessTypeA = cutlass::Array<ElementA, ThreadMapA::kElementsPerAccess>;
  using IteratorA =
      cutlass::transform::threadblock::PredicatedTileAccessIteratorTriangularMatrix<
          cutlass::MatrixShape<ThreadblockShape::kM, ThreadblockShape::kK>,
          ElementA, LayoutA, 1, ThreadMapA, 
          SideMode::kRight, FillMode::kFull, DiagType::kInvalid, 
          AccessTypeA>;

   
  using ThreadMapB = typename MmaCore::IteratorThreadMapB;
  using AccessTypeB = cutlass::Array<ElementB, ThreadMapB::kElementsPerAccess>;
  using IteratorB =
      cutlass::transform::threadblock::PredicatedTileAccessIteratorTriangularMatrix<
          cutlass::MatrixShape<ThreadblockShape::kK, ThreadblockShape::kN>,
          ElementB, LayoutB, 0, ThreadMapB, 
          SideMode::kRight, kFillMode, kDiagType,
          AccessTypeB>;

   
  using ThreadblockMma = cutlass::gemm::threadblock::MmaMultistage<
      typename MmaCore::Shape, IteratorA, typename MmaCore::SmemIteratorA,
      MmaCore::kCacheOpA, IteratorB, typename MmaCore::SmemIteratorB,
      MmaCore::kCacheOpB, ElementAccumulator, layout::RowMajor,
      typename MmaCore::MmaPolicy, Stages, SharedMemoryClearOption::kZfill>;
};

 

 
template <
     
    typename ElementA,
     
    typename LayoutA,
     
    typename ElementB,
     
    typename LayoutB,
     
    SideMode kSideMode,
     
    FillMode kFillMode,
     
    typename ElementAccumulator,
     
    typename OperatorClass,
     
    typename ArchTag,
     
    typename ThreadblockShape,
     
    typename WarpShape,
     
    typename InstructionShape,
     
    int Stages,
     
    ComplexTransform TransformA,
     
    ComplexTransform TransformB,
     
    typename Operator>
struct DefaultMultistageTrmmComplex<ElementA, LayoutA, ElementB, LayoutB,
                            kSideMode, kFillMode, DiagType::kUnit,
                            ElementAccumulator, layout::RowMajor, OperatorClass, ArchTag, ThreadblockShape, WarpShape,
                            InstructionShape, Stages, TransformA, TransformB, Operator> {
   
  using MmaCore = typename cutlass::gemm::threadblock::DefaultMultistageMmaComplexCore<
      ThreadblockShape, WarpShape, InstructionShape, ElementA, LayoutA, 
      ElementB, LayoutB, ElementAccumulator, layout::RowMajor, OperatorClass,
      Stages, TransformA, TransformB, Operator>;

   
  using ThreadMapA = typename MmaCore::IteratorThreadMapA;
  using AccessTypeA = cutlass::Array<ElementA, ThreadMapA::kElementsPerAccess>;
  using IteratorA =
      cutlass::transform::threadblock::PredicatedTileAccessIteratorTriangularMatrix<
          cutlass::MatrixShape<ThreadblockShape::kM, ThreadblockShape::kK>,
          ElementA, LayoutA, 1, ThreadMapA, 
          kSideMode, kFillMode, DiagType::kUnit, 
          AccessTypeA>;

   
  using ThreadMapB = typename MmaCore::IteratorThreadMapB;
  using AccessTypeB = cutlass::Array<ElementB, ThreadMapB::kElementsPerAccess>;
  using IteratorB =
      cutlass::transform::threadblock::PredicatedTileAccessIteratorTriangularMatrix<
          cutlass::MatrixShape<ThreadblockShape::kK, ThreadblockShape::kN>,
          ElementB, LayoutB, 0, ThreadMapB, 
          kSideMode, FillMode::kFull, DiagType::kInvalid,
          AccessTypeB>;

   
  using ThreadblockMma = cutlass::gemm::threadblock::MmaBlas3Multistage<
      typename MmaCore::Shape, IteratorA, typename MmaCore::SmemIteratorA,
      MmaCore::kCacheOpA, IteratorB, typename MmaCore::SmemIteratorB,
      MmaCore::kCacheOpB, ElementAccumulator, layout::RowMajor,
      typename MmaCore::MmaPolicy, Stages, SharedMemoryClearOption::kZfill>;
};

 

 
template <
     
    typename ElementA,
     
    typename LayoutA,
     
    typename ElementB,
     
    typename LayoutB,
     
    FillMode kFillMode,
     
    typename ElementAccumulator,
     
    typename OperatorClass,
     
    typename ArchTag,
     
    typename ThreadblockShape,
     
    typename WarpShape,
     
    typename InstructionShape,
     
    int Stages,
     
    ComplexTransform TransformA,
     
    ComplexTransform TransformB,
     
    typename Operator>
struct DefaultMultistageTrmmComplex<ElementA, LayoutA, ElementB, LayoutB,
                            SideMode::kRight, kFillMode, DiagType::kUnit,
                            ElementAccumulator, layout::RowMajor, OperatorClass, ArchTag, ThreadblockShape, WarpShape,
                            InstructionShape, Stages, TransformA, TransformB, Operator> {
   
  using MmaCore = typename cutlass::gemm::threadblock::DefaultMultistageMmaComplexCore<
      ThreadblockShape, WarpShape, InstructionShape, ElementA, LayoutA, 
      ElementB, LayoutB, ElementAccumulator, layout::RowMajor, OperatorClass,
      Stages, TransformA, TransformB, Operator>;

   
  using ThreadMapA = typename MmaCore::IteratorThreadMapA;
  using AccessTypeA = cutlass::Array<ElementA, ThreadMapA::kElementsPerAccess>;
  using IteratorA =
      cutlass::transform::threadblock::PredicatedTileAccessIteratorTriangularMatrix<
          cutlass::MatrixShape<ThreadblockShape::kM, ThreadblockShape::kK>,
          ElementA, LayoutA, 1, ThreadMapA, 
          SideMode::kRight, FillMode::kFull, DiagType::kInvalid, 
          AccessTypeA>;

   
  using ThreadMapB = typename MmaCore::IteratorThreadMapB;
  using AccessTypeB = cutlass::Array<ElementB, ThreadMapB::kElementsPerAccess>;
  using IteratorB =
      cutlass::transform::threadblock::PredicatedTileAccessIteratorTriangularMatrix<
          cutlass::MatrixShape<ThreadblockShape::kK, ThreadblockShape::kN>,
          ElementB, LayoutB, 0, ThreadMapB, 
          SideMode::kRight, kFillMode, DiagType::kUnit,
          AccessTypeB>;

   
  using ThreadblockMma = cutlass::gemm::threadblock::MmaBlas3Multistage<
      typename MmaCore::Shape, IteratorA, typename MmaCore::SmemIteratorA,
      MmaCore::kCacheOpA, IteratorB, typename MmaCore::SmemIteratorB,
      MmaCore::kCacheOpB, ElementAccumulator, layout::RowMajor,
      typename MmaCore::MmaPolicy, Stages, SharedMemoryClearOption::kZfill>;
};


 

 
template <
     
    typename ElementA,
     
    typename LayoutA,
     
    typename ElementB,
     
    typename LayoutB,
     
    SideMode kSideMode,
     
    FillMode kFillMode,
     
    typename ElementAccumulator,
     
    typename OperatorClass,
     
    typename ArchTag,
     
    typename ThreadblockShape,
     
    typename WarpShape,
     
    typename InstructionShape,
     
    int Stages,
     
    ComplexTransform TransformA,
     
    ComplexTransform TransformB,
     
    typename Operator>
struct DefaultMultistageTrmmComplex<ElementA, LayoutA, ElementB, LayoutB,
                            kSideMode, kFillMode, DiagType::kNonUnit,
                            ElementAccumulator, layout::RowMajor, OperatorClass, ArchTag, ThreadblockShape, WarpShape,
                            InstructionShape, Stages, TransformA, TransformB, Operator, BlasMode::kHermitian> {

   
  using MmaCore = typename cutlass::gemm::threadblock::DefaultMultistageMmaComplexCore<
      ThreadblockShape, WarpShape, InstructionShape, ElementA, LayoutA, 
      ElementB, LayoutB, ElementAccumulator, layout::RowMajor, OperatorClass,
      Stages, TransformA, TransformB, Operator>;

   
   
   
  using ThreadMapA = typename MmaCore::IteratorThreadMapA;
  using AccessTypeA = cutlass::Array<ElementA, ThreadMapA::kElementsPerAccess>;
  using IteratorA =
      cutlass::transform::threadblock::PredicatedTileAccessIteratorTriangularMatrix<
          cutlass::MatrixShape<ThreadblockShape::kM, ThreadblockShape::kK>,
          ElementA, LayoutA, 1, ThreadMapA, 
          kSideMode, kFillMode, DiagType::kUnit, 
          AccessTypeA>;

   
  using ThreadMapB = typename MmaCore::IteratorThreadMapB;
  using AccessTypeB = cutlass::Array<ElementB, ThreadMapB::kElementsPerAccess>;
  using IteratorB =
      cutlass::transform::threadblock::PredicatedTileAccessIteratorTriangularMatrix<
          cutlass::MatrixShape<ThreadblockShape::kK, ThreadblockShape::kN>,
          ElementB, LayoutB, 0, ThreadMapB, 
          kSideMode, FillMode::kFull, DiagType::kInvalid,
          AccessTypeB>;

   
  using ThreadblockMma = cutlass::gemm::threadblock::MmaBlas3Multistage<
      typename MmaCore::Shape, IteratorA, typename MmaCore::SmemIteratorA,
      MmaCore::kCacheOpA, IteratorB, typename MmaCore::SmemIteratorB,
      MmaCore::kCacheOpB, ElementAccumulator, layout::RowMajor,
      typename MmaCore::MmaPolicy, Stages, SharedMemoryClearOption::kZfill,
      BlasMode::kHermitian>;
};

 

 
template <
     
    typename ElementA,
     
    typename LayoutA,
     
    typename ElementB,
     
    typename LayoutB,
     
    FillMode kFillMode,
     
    typename ElementAccumulator,
     
    typename OperatorClass,
     
    typename ArchTag,
     
    typename ThreadblockShape,
     
    typename WarpShape,
     
    typename InstructionShape,
     
    int Stages,
     
    ComplexTransform TransformA,
     
    ComplexTransform TransformB,
     
    typename Operator>
struct DefaultMultistageTrmmComplex<ElementA, LayoutA, ElementB, LayoutB,
                            SideMode::kRight, kFillMode, DiagType::kNonUnit,
                            ElementAccumulator, layout::RowMajor, OperatorClass, ArchTag, ThreadblockShape, WarpShape,
                            InstructionShape, Stages, TransformA, TransformB, Operator, BlasMode::kHermitian> {

   
  using MmaCore = typename cutlass::gemm::threadblock::DefaultMultistageMmaComplexCore<
      ThreadblockShape, WarpShape, InstructionShape, ElementA, LayoutA, 
      ElementB, LayoutB, ElementAccumulator, layout::RowMajor, OperatorClass,
      Stages, TransformA, TransformB, Operator>;

   
  using ThreadMapA = typename MmaCore::IteratorThreadMapA;
  using AccessTypeA = cutlass::Array<ElementA, ThreadMapA::kElementsPerAccess>;
  using IteratorA =
      cutlass::transform::threadblock::PredicatedTileAccessIteratorTriangularMatrix<
          cutlass::MatrixShape<ThreadblockShape::kM, ThreadblockShape::kK>,
          ElementA, LayoutA, 1, ThreadMapA, 
          SideMode::kRight, FillMode::kFull, DiagType::kInvalid, 
          AccessTypeA>;

   
   
   
  using ThreadMapB = typename MmaCore::IteratorThreadMapB;
  using AccessTypeB = cutlass::Array<ElementB, ThreadMapB::kElementsPerAccess>;
  using IteratorB =
      cutlass::transform::threadblock::PredicatedTileAccessIteratorTriangularMatrix<
          cutlass::MatrixShape<ThreadblockShape::kK, ThreadblockShape::kN>,
          ElementB, LayoutB, 0, ThreadMapB, 
          SideMode::kRight, kFillMode, DiagType::kUnit,
          AccessTypeB>;

   
  using ThreadblockMma = cutlass::gemm::threadblock::MmaBlas3Multistage<
      typename MmaCore::Shape, IteratorA, typename MmaCore::SmemIteratorA,
      MmaCore::kCacheOpA, IteratorB, typename MmaCore::SmemIteratorB,
      MmaCore::kCacheOpB, ElementAccumulator, layout::RowMajor,
      typename MmaCore::MmaPolicy, Stages, SharedMemoryClearOption::kZfill,
      BlasMode::kHermitian>;
};

 

}   
}   
}   

 
