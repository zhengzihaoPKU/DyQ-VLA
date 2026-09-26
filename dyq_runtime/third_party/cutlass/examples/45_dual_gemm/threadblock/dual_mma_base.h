 
 

#pragma once

#include "cutlass/aligned_buffer.h"
#include "cutlass/arch/memory.h"
#include "cutlass/array.h"
#include "cutlass/cutlass.h"
#include "cutlass/gemm/gemm.h"
#include "cutlass/matrix_shape.h"
#include "cutlass/numeric_types.h"

#include "cutlass/gemm/threadblock/mma_base.h"

 

namespace cutlass {
namespace gemm {
namespace threadblock {

 

 
 
template <
     
    typename Shape_,
     
    typename Policy0_,
     
    typename Policy1_,
     
    int Stages,
     
    typename Enable = bool>
class DualMmaBase {
 public:
   
  using Shape = Shape_;

   
  using Policy0 = Policy0_;
  using Policy1 = Policy1_;

   
   
   

   
  using Operator0 = typename Policy0::Operator;
  using Operator1 = typename Policy1::Operator;

   
   
  using WarpGemm = typename Policy0::Operator::Shape;

   
  using WarpCount = GemmShape<Shape::kM / WarpGemm::kM,
                              Shape::kN / WarpGemm::kN,
                              Shape::kK / WarpGemm::kK>;

   
  static int const kWarpGemmIterations =
      (WarpGemm::kK / Operator0::Policy::MmaShape::kK);

   
  static int const kStages = Stages;

   
  using TensorRefA = TensorRef<typename Operator0::ElementA, typename Operator0::LayoutA>;

   
  using TensorRefB0 = TensorRef<typename Operator0::ElementB, typename Operator0::LayoutB>;
  using TensorRefB1 = TensorRef<typename Operator1::ElementB, typename Operator1::LayoutB>;

  static_assert(kWarpGemmIterations > 1,
                "The pipelined structure requires at least two warp-level "
                "GEMM operation.");

  static_assert(kWarpGemmIterations % 2 == 0,
                "Inner loop iteration must be an even number.");

   
   
   

   
  class SharedStorage {
   public:
     
     
     

     
    using ShapeA = MatrixShape<Shape::kM + Policy0::SmemPaddingA::kRow,
                               Shape::kK * kStages +
                                   Policy0::SmemPaddingA::kColumn>;

     
    using ShapeB0 =
        MatrixShape<Shape::kK * kStages + Policy0::SmemPaddingB::kRow,
                    Shape::kN + Policy0::SmemPaddingB::kColumn>;
    using ShapeB1 =
        MatrixShape<Shape::kK * kStages + Policy1::SmemPaddingB::kRow,
                    Shape::kN + Policy1::SmemPaddingB::kColumn>;

   public:
     
     
     

     
    AlignedBuffer<typename Operator0::ElementA, ShapeA::kCount> operand_A;

     
    AlignedBuffer<typename Operator0::ElementB, ShapeB0::kCount> operand_B0;
    AlignedBuffer<typename Operator1::ElementB, ShapeB1::kCount> operand_B1;

   public:

     
     
     

     
    CUTLASS_DEVICE
    static typename Operator0::LayoutA LayoutA() {
      return Operator0::LayoutA::packed({ShapeA::kRow, ShapeA::kColumn});
    }

     
    CUTLASS_HOST_DEVICE
    static typename Operator0::LayoutB LayoutB0() {
      return Operator0::LayoutB::packed({ShapeB0::kRow, ShapeB0::kColumn});
    }

     
    CUTLASS_HOST_DEVICE
    static typename Operator1::LayoutB LayoutB1() {
      return Operator1::LayoutB::packed({ShapeB1::kRow, ShapeB1::kColumn});
    }

     
    CUTLASS_HOST_DEVICE
    TensorRefA operand_A_ref() {
      return TensorRefA{operand_A.data(), LayoutA()};
    }

     
    CUTLASS_HOST_DEVICE
    TensorRefB0 operand_B0_ref() {
      return TensorRefB0{operand_B0.data(), LayoutB0()};
    }
    CUTLASS_HOST_DEVICE
    TensorRefB1 operand_B1_ref() {
      return TensorRefB1{operand_B1.data(), LayoutB1()};
    }
  };

 protected:

   
   
   

   
  typename Operator0::IteratorA warp_tile_iterator_A_;

   
  typename Operator0::IteratorB warp_tile_iterator_B0_;
  typename Operator1::IteratorB warp_tile_iterator_B1_;

public:

   
  CUTLASS_DEVICE
  DualMmaBase(
       
      SharedStorage &shared_storage,
       
      int thread_idx,
       
      int warp_idx,
       
      int lane_idx
    ):
      warp_tile_iterator_A_(shared_storage.operand_A_ref(), lane_idx),
      warp_tile_iterator_B0_(shared_storage.operand_B0_ref(), lane_idx),
      warp_tile_iterator_B1_(shared_storage.operand_B1_ref(), lane_idx) {

  }
};

 

}   
}   
}   

 
