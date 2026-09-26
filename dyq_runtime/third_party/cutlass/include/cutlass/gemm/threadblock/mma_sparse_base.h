 
 

#pragma once

#include "cutlass/aligned_buffer.h"
#include "cutlass/arch/memory.h"
#include "cutlass/array.h"
#include "cutlass/cutlass.h"
#include "cutlass/gemm/gemm.h"
#include "cutlass/matrix_shape.h"
#include "cutlass/numeric_types.h"

 

namespace cutlass {
namespace gemm {
namespace threadblock {

 

 
template <
     
    typename Operator_,
     
    typename SmemPaddingA_,
     
    typename SmemPaddingB_,
     
    typename SmemPaddingE_,
     
    int PartitionsK = 1>
struct SparseMmaPolicy {
   
  using Operator = Operator_;

   
  using SmemPaddingA = SmemPaddingA_;

   
  using SmemPaddingB = SmemPaddingB_;

   
  using SmemPaddingE = SmemPaddingE_;

   
  static int const kPartitionsK = PartitionsK;
};

 

 
 
template <
     
    typename Shape_,
     
    typename Policy_,
     
    int Stages,
     
    typename Enable = bool>
class SparseMmaBase {
 public:
   
  using Shape = Shape_;

   
  using Policy = Policy_;

   
   
   

   
  using Operator = typename Policy::Operator;

   
   
  using WarpGemm = typename Policy::Operator::Shape;

   
  using WarpCount = GemmShape<Shape::kM / WarpGemm::kM,
                              Shape::kN / WarpGemm::kN,
                              Shape::kK / WarpGemm::kK>;

   
  static int const kWarpGemmIterations =
      (WarpGemm::kK / Operator::Policy::MmaShape::kK);

  static_assert(kWarpGemmIterations > 1,
                "The pipelined structure requires at least two warp-level "
                "GEMM operations.");

  static_assert((kWarpGemmIterations % 2) == 0,
                "Inner loop iteration must be an even number.");

   
  static int const kStages = Stages;

  static int const kSparse = Operator::kSparse;

  static int const kElementsPerElementE = Operator::kElementsPerElementE;

   
  using TensorRefA = TensorRef<typename Operator::ElementA, typename Operator::LayoutA>;

   
  using TensorRefB = TensorRef<typename Operator::ElementB, typename Operator::LayoutB>;

   
  using TensorRefE = TensorRef<typename Operator::ElementE, typename Operator::LayoutE>;

   
   
   

   
  class SharedStorage {
   public:
     
     
     

     
    using ShapeA = MatrixShape<Shape::kM + Policy::SmemPaddingA::kRow,
                               Shape::kK / kSparse * kStages +
                                   Policy::SmemPaddingA::kColumn>;

     
    using ShapeB =
        MatrixShape<Shape::kK * kStages + Policy::SmemPaddingB::kRow,
                    Shape::kN + Policy::SmemPaddingB::kColumn>;

     
    using ShapeE =
        MatrixShape<Shape::kM * 2 + Policy::SmemPaddingE::kRow,
                    Shape::kK / kSparse / kElementsPerElementE / 2 * kStages +
                        Policy::SmemPaddingE::kColumn>;

   public:
     
     
     

     
    AlignedBuffer<typename Operator::ElementA, ShapeA::kCount> operand_A;

     
    AlignedBuffer<typename Operator::ElementB, ShapeB::kCount> operand_B;

     
    AlignedBuffer<typename Operator::ElementE, ShapeE::kCount> operand_E;

   public:

     
     
     

     
    CUTLASS_DEVICE
    static typename Operator::LayoutA LayoutA() {
      return Operator::LayoutA::packed({ShapeA::kRow, ShapeA::kColumn});
    }

     
    CUTLASS_HOST_DEVICE
    static typename Operator::LayoutB LayoutB() {
      return Operator::LayoutB::packed({ShapeB::kRow, ShapeB::kColumn});
    }

     
    CUTLASS_HOST_DEVICE
    static typename Operator::LayoutE LayoutE() {
      return Operator::LayoutE::packed({ShapeE::kRow, ShapeE::kColumn});
    }

     
    CUTLASS_HOST_DEVICE
    TensorRefA operand_A_ref() {
      return TensorRefA{operand_A.data(), LayoutA()};
    }

     
    CUTLASS_HOST_DEVICE
    TensorRefB operand_B_ref() {
      return TensorRefB{operand_B.data(), LayoutB()};
    }

     
    CUTLASS_HOST_DEVICE
    TensorRefE operand_E_ref() {
      return TensorRefE{operand_E.data(), LayoutE()};
    }
  };

 protected:

   
   
   

   
  typename Operator::IteratorA warp_tile_iterator_A_;

   
  typename Operator::IteratorB warp_tile_iterator_B_;

   
  typename Operator::IteratorE warp_tile_iterator_E_;


public:

   
  CUTLASS_DEVICE
  SparseMmaBase(
       
      SharedStorage &shared_storage,
       
      int thread_idx,
       
      int warp_idx,
       
      int lane_idx
    ):
      warp_tile_iterator_A_(shared_storage.operand_A_ref(), lane_idx),
      warp_tile_iterator_B_(shared_storage.operand_B_ref(), lane_idx),
      warp_tile_iterator_E_(shared_storage.operand_E_ref(), lane_idx) {

  }
};

 

}   
}   
}   

 
