 
 

#pragma once

#include "cutlass/cutlass.h"
#include "cutlass/array.h"
#include "cutlass/fast_math.h"
#include "cutlass/arch/wmma.h"

#if defined(CUTLASS_ARCH_WMMA_ENABLED)

#include "cutlass/numeric_types.h"
#include "cutlass/matrix_shape.h"

#include "cutlass/transform/threadblock/regular_tile_iterator_pitch_linear.h"

#include "cutlass/gemm/warp/mma_tensor_op_wmma.h"

#include "cutlass/gemm/warp/mma_tensor_op_policy.h"
#include "cutlass/gemm/threadblock/default_mma_core.h"

 

namespace cutlass {
namespace gemm {
namespace threadblock {

 

 
 
 
 
 
 
 
template <
     
     
    typename Shape_,
     
    typename WarpShape_,
     
    typename InstructionShape_,
     
    typename ElementA_,
     
    typename ElementB_,
     
    typename ElementC_,
     
    typename LayoutC_,
     
    typename Operator_,
     
    int Stages>
struct DefaultMmaCore<Shape_, WarpShape_, InstructionShape_, ElementA_,
                      layout::ColumnMajor, ElementB_, layout::RowMajor,
                      ElementC_, LayoutC_, arch::OpClassWmmaTensorOp, Stages,
                      Operator_> {
  using Shape = Shape_;
  using WarpShape = WarpShape_;
  using InstructionShape = InstructionShape_;
  using ElementA = ElementA_;
  using LayoutA = layout::ColumnMajor;
  using ElementB = ElementB_;
  using LayoutB = layout::RowMajor;
  using ElementC = ElementC_;
  using LayoutC = LayoutC_;
  using OperatorClass = arch::OpClassWmmaTensorOp;

   
  using WarpCount = GemmShape<
    Shape::kM / WarpShape::kM,
    Shape::kN / WarpShape::kN,
    Shape::kK / WarpShape::kK
  >;

   
  static_assert(
    !(Shape::kM % WarpShape::kM) &&
    !(Shape::kN % WarpShape::kN),
    "Threadblock-scoped GEMM should be divisible by warp-scoped GEMM size."
  );

   
  static int const kWarpSize = warp::WarpSize<arch::OpClassWmmaTensorOp>::value;

   
  static int const kThreads = WarpCount::kCount * kWarpSize;

   
  static int const kAccessSizeInBits = 128;

   
  using Operator = Operator_;

   
   
   
   
  using SmemLayoutA = LayoutA;
  using SmemLayoutB = LayoutB;

   
  static int const kPaddingA = 128 / sizeof_bits<ElementA>::value;
  static int const kPaddingB = 128 / sizeof_bits<ElementB>::value;

   
   
   
  
   
  using IteratorThreadMapA = transform::PitchLinearStripminedThreadMap<
    layout::PitchLinearShape<Shape::kM, Shape::kK>,
    kThreads,
    kAccessSizeInBits / sizeof_bits<ElementB>::value
  >;

   
  using SmemIteratorA = transform::threadblock::RegularTileIterator<
    MatrixShape<Shape::kM, Shape::kK>, 
    ElementA, 
    SmemLayoutA,
    1,
    IteratorThreadMapA
  >;

   
  using IteratorThreadMapB = transform::PitchLinearStripminedThreadMap<
    layout::PitchLinearShape<Shape::kN, Shape::kK>,
    kThreads,
    kAccessSizeInBits / sizeof_bits<ElementB>::value
  >;

   
  using SmemIteratorB = transform::threadblock::RegularTileIterator<
    MatrixShape<Shape::kK, Shape::kN>, 
    ElementB, 
    SmemLayoutB,
    0,
    IteratorThreadMapB
  >;

   
   
   

   
  using Policy = cutlass::gemm::warp::MmaTensorOpPolicy<
    cutlass::arch::Wmma<
      InstructionShape,
      ElementA,
      LayoutA,
      ElementB,
      LayoutB,
      ElementC,
      LayoutC,
      Operator
    >,
    cutlass::MatrixShape<1, 1>
  >;

  using MmaTensorOp = cutlass::gemm::warp::MmaTensorOpWmma<
    WarpShape,
    ElementA,
    SmemLayoutA,
    ElementB,
    SmemLayoutB,
    ElementC,
    LayoutC,
    Policy
  >;

   
  using MmaPolicy = MmaPolicy<
    MmaTensorOp,
    MatrixShape<kPaddingA, 0>,
    MatrixShape<0, kPaddingB>,
    WarpCount::kK
  >;
};

 

 
 
 
 
 
 
 
template <
     
     
    typename Shape_,
     
    typename WarpShape_,
     
     
    typename InstructionShape_,
     
    typename ElementA_,
     
    typename ElementB_,
     
    typename ElementC_,
     
    typename LayoutC_,
     
    typename Operator_,
     
    int Stages>
struct DefaultMmaCore<Shape_, WarpShape_, InstructionShape_, ElementA_,
                      layout::RowMajor, ElementB_, layout::ColumnMajor,
                      ElementC_, LayoutC_, arch::OpClassWmmaTensorOp, Stages,
                      Operator_> {
  using Shape = Shape_;
  using WarpShape = WarpShape_;
  using InstructionShape = InstructionShape_;
  using ElementA = ElementA_;
  using LayoutA = layout::RowMajor;
  using ElementB = ElementB_;
  using LayoutB = layout::ColumnMajor;
  using ElementC = ElementC_;
  using LayoutC = LayoutC_;
  using OperatorClass = arch::OpClassWmmaTensorOp;

   
  using WarpCount = GemmShape<
    Shape::kM / WarpShape::kM,
    Shape::kN / WarpShape::kN,
    Shape::kK / WarpShape::kK
  >;

   
  static_assert(
    !(Shape::kM % WarpShape::kM) &&
    !(Shape::kN % WarpShape::kN),
    "Threadblock-scoped GEMM should be divisible by warp-scoped GEMM size."
  );

   
  static int const kWarpSize = warp::WarpSize<arch::OpClassWmmaTensorOp>::value;

   
  static int const kThreads = WarpCount::kCount * kWarpSize;


   
  static int const kAccessSizeInBits = 128;

   
  using Operator = Operator_;

   
  static int const kWarpThreadArrangementContiguousA =
      Shape::kK / (kAccessSizeInBits / sizeof_bits<ElementA>::value);

  static int const kWarpThreadArrangementStridedA =
      kWarpSize / kWarpThreadArrangementContiguousA;

  static int const kWarpThreadArrangementContiguousB =
      Shape::kK / (kAccessSizeInBits / sizeof_bits<ElementA>::value);

  static int const kWarpThreadArrangementStridedB =
      kWarpSize / kWarpThreadArrangementContiguousB;

   
   
   

   
  using SmemLayoutA = LayoutA;
  using SmemLayoutB = LayoutB;
  
   
  static int const kPaddingA = 128 / sizeof_bits<ElementA>::value;
  static int const kPaddingB = 128 / sizeof_bits<ElementB>::value;

   
   
   
  using IteratorThreadMapA = transform::PitchLinearStripminedThreadMap<
    layout::PitchLinearShape<Shape::kK, Shape::kM>,
    kThreads,
    kAccessSizeInBits / sizeof_bits<ElementA>::value
  >;

   
  using SmemIteratorA = transform::threadblock::RegularTileIterator<
    MatrixShape<Shape::kM, Shape::kK>, 
    ElementA, 
    SmemLayoutA,
    1,
    IteratorThreadMapA 
  >;

   
  using IteratorThreadMapB = transform::PitchLinearStripminedThreadMap<
    layout::PitchLinearShape<Shape::kK, Shape::kN>,
    kThreads,
    kAccessSizeInBits / sizeof_bits<ElementB>::value
  >;  

   
  using SmemIteratorB = transform::threadblock::RegularTileIterator<
    MatrixShape<Shape::kK, Shape::kN>, 
    ElementB, 
    SmemLayoutB,
    0,
    IteratorThreadMapB  
  >;

   
   
   

   
  using Policy = cutlass::gemm::warp::MmaTensorOpPolicy<
    cutlass::arch::Wmma<
      InstructionShape,
      ElementA,
      LayoutA,
      ElementB,
      LayoutB,
      ElementC,
      LayoutC,
      Operator
    >,
    cutlass::MatrixShape<1, 1>
  >;

  using MmaTensorOp = cutlass::gemm::warp::MmaTensorOpWmma<
    WarpShape,
    ElementA,
    SmemLayoutA,
    ElementB,
    SmemLayoutB,
    ElementC,
    LayoutC,
    Policy
  >;

   
  using MmaPolicy = MmaPolicy<
    MmaTensorOp,
    MatrixShape<0, kPaddingA>,
    MatrixShape<kPaddingB, 0>,
    WarpCount::kK
  >;
};

 

 

 
 
 
 
 
 
 
template <
     
     
    typename Shape_,
     
    typename WarpShape_,
     
    typename InstructionShape_,
     
    typename ElementA_,
     
    typename ElementB_,
     
    typename ElementC_,
     
    typename LayoutC_,
     
    typename Operator_,
     
    int Stages>
struct DefaultMmaCore<Shape_, WarpShape_, InstructionShape_, ElementA_,
                      layout::RowMajor, ElementB_, layout::RowMajor, ElementC_,
                      LayoutC_, arch::OpClassWmmaTensorOp, Stages, Operator_> {
  using Shape = Shape_;
  using WarpShape = WarpShape_;
  using InstructionShape = InstructionShape_;
  using ElementA = ElementA_;
  using LayoutA = layout::RowMajor;
  using ElementB = ElementB_;
  using LayoutB = layout::RowMajor;
  using ElementC = ElementC_;
  using LayoutC = LayoutC_;
  using OperatorClass = arch::OpClassWmmaTensorOp;

   
  using WarpCount = GemmShape<
    Shape::kM / WarpShape::kM,
    Shape::kN / WarpShape::kN,
    Shape::kK / WarpShape::kK
  >;

   
  static_assert(
    !(Shape::kM % WarpShape::kM) &&
    !(Shape::kN % WarpShape::kN),
    "Threadblock-scoped GEMM should be divisible by warp-scoped GEMM size."
  );

   
  static int const kWarpSize = warp::WarpSize<arch::OpClassWmmaTensorOp>::value;

   
  static int const kThreads = WarpCount::kCount * kWarpSize;

   
  static int const kAccessSizeInBits = 128;

   
  using Operator = Operator_;

   
  static int const kWarpThreadArrangementContiguousA =
      Shape::kK / (kAccessSizeInBits / sizeof_bits<ElementA>::value);

  static int const kWarpThreadArrangementStridedA =
      kWarpSize / kWarpThreadArrangementContiguousA;

   
   
   

   
  using SmemLayoutA = LayoutA;
  using SmemLayoutB = LayoutB;

   
  static int const kPaddingA = 128 / sizeof_bits<ElementA>::value;
  static int const kPaddingB = 128 / sizeof_bits<ElementB>::value;
  
   
   
   

   
  using IteratorThreadMapA = transform::PitchLinearStripminedThreadMap<
    layout::PitchLinearShape<Shape::kK, Shape::kM>,
    kThreads,
    kAccessSizeInBits / sizeof_bits<ElementA>::value
  >;


   
  using SmemIteratorA = transform::threadblock::RegularTileIterator<
    MatrixShape<Shape::kM, Shape::kK>, 
    ElementA, 
    SmemLayoutA,
    1,
    IteratorThreadMapA
  >;

   
  using IteratorThreadMapB = transform::PitchLinearStripminedThreadMap<
    layout::PitchLinearShape<Shape::kN, Shape::kK>,
    kThreads,
    kAccessSizeInBits / sizeof_bits<ElementB>::value
  >;

   
  using SmemIteratorB = transform::threadblock::RegularTileIterator<
    MatrixShape<Shape::kK, Shape::kN>, 
    ElementB, 
    SmemLayoutB,
    0,
    IteratorThreadMapB
  >;

   
   
   

   
  using Policy = cutlass::gemm::warp::MmaTensorOpPolicy<
    cutlass::arch::Wmma<
      InstructionShape,
      ElementA,
      LayoutA,
      ElementB,
      LayoutB,
      ElementC,
      LayoutC,
      Operator
    >,
    cutlass::MatrixShape<1, 1>
  >;

  using MmaTensorOp = cutlass::gemm::warp::MmaTensorOpWmma<
    WarpShape,
    ElementA,
    SmemLayoutA,
    ElementB,
    SmemLayoutB,
    ElementC,
    LayoutC,
    Policy
  >;

   
  using MmaPolicy = MmaPolicy<
    MmaTensorOp,
    MatrixShape<0, kPaddingA>,
    MatrixShape<0, kPaddingB>,
    WarpCount::kK
  >;
};

 

 
 
 
 
 
 
 
template <
     
     
    typename Shape_,
     
    typename WarpShape_,
     
    typename InstructionShape_,
     
    typename ElementA_,
     
    typename ElementB_,
     
    typename ElementC_,
     
    typename LayoutC_,
     
    typename Operator_,
     
    int Stages>
struct DefaultMmaCore<Shape_, WarpShape_, InstructionShape_, ElementA_,
                      layout::ColumnMajor, ElementB_, layout::ColumnMajor,
                      ElementC_, LayoutC_, arch::OpClassWmmaTensorOp, Stages,
                      Operator_> {
  using Shape = Shape_;
  using WarpShape = WarpShape_;
  using InstructionShape = InstructionShape_;
  using ElementA = ElementA_;
  using LayoutA = layout::ColumnMajor;
  using ElementB = ElementB_;
  using LayoutB = layout::ColumnMajor;
  using ElementC = ElementC_;
  using LayoutC = LayoutC_;
  using OperatorClass = arch::OpClassWmmaTensorOp;

   
  using WarpCount =
      GemmShape<Shape::kM / WarpShape::kM, Shape::kN / WarpShape::kN,
                Shape::kK / WarpShape::kK>;

   
  static_assert(
      !(Shape::kM % WarpShape::kM) && !(Shape::kN % WarpShape::kN),
      "Threadblock-scoped GEMM should be divisible by warp-scoped GEMM size.");

   
  static int const kWarpSize = warp::WarpSize<arch::OpClassWmmaTensorOp>::value;

   
  static int const kThreads = WarpCount::kCount * kWarpSize;

   
  static int const kAccessSizeInBits = 128;

   
  using Operator = Operator_; 

   
  static int const kWarpThreadArrangementContiguousB =
      Shape::kK / (kAccessSizeInBits / sizeof_bits<ElementA>::value);

  static int const kWarpThreadArrangementStridedB =
      kWarpSize / kWarpThreadArrangementContiguousB;

   
   
   

   
  using SmemLayoutA = LayoutA;
  using SmemLayoutB = LayoutB;

   
  static int const kPaddingA = 128 / sizeof_bits<ElementA>::value;
  static int const kPaddingB = 128 / sizeof_bits<ElementB>::value;
  
   
   
   

   
  using IteratorThreadMapA = transform::PitchLinearStripminedThreadMap<
    layout::PitchLinearShape<Shape::kM, Shape::kK>,
    kThreads,
    kAccessSizeInBits / sizeof_bits<ElementA>::value
  >;

   
  using SmemIteratorA = transform::threadblock::RegularTileIterator<
      MatrixShape<Shape::kM, Shape::kK>, ElementA, SmemLayoutA, 1,
      IteratorThreadMapA>;

   
  using IteratorThreadMapB =  transform::PitchLinearStripminedThreadMap<
    layout::PitchLinearShape<Shape::kK, Shape::kN>,
    kThreads,
    kAccessSizeInBits / sizeof_bits<ElementB>::value
  >;

   
  using SmemIteratorB = transform::threadblock::RegularTileIterator<
      MatrixShape<Shape::kK, Shape::kN>, ElementB, SmemLayoutB, 0,
      IteratorThreadMapB>;

   
   
   

   
  using Policy = cutlass::gemm::warp::MmaTensorOpPolicy<
    cutlass::arch::Wmma<
      InstructionShape,
      ElementA,
      LayoutA,
      ElementB,
      LayoutB,
      ElementC,
      LayoutC,
      Operator
    >,
    cutlass::MatrixShape<1, 1>
  >;

  using MmaTensorOp = cutlass::gemm::warp::MmaTensorOpWmma<
    WarpShape,
    ElementA,
    SmemLayoutA,
    ElementB,
    SmemLayoutB,
    ElementC,
    LayoutC,
    Policy
  >;

   
  using MmaPolicy = MmaPolicy<
    MmaTensorOp,
    MatrixShape<kPaddingA, 0>,
    MatrixShape<kPaddingB, 0>,
    WarpCount::kK
  >;
};

}  
}  
}  

#endif  

