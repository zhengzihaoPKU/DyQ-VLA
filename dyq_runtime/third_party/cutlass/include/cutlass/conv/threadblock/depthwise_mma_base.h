 
 

#pragma once

#include "cutlass/aligned_buffer.h"
#include "cutlass/arch/memory.h"
#include "cutlass/array.h"
#include "cutlass/cutlass.h"
#include "cutlass/gemm/gemm.h"
#include "cutlass/matrix_shape.h"
#include "cutlass/numeric_types.h"

 

namespace cutlass {
namespace conv {
namespace threadblock {

 

 
template <
     
    typename Operator_,
     
    typename SmemPaddingA_,
     
    typename SmemPaddingB_,
     
    typename ThreadMapA_,
     
    typename ThreadMapB_,
     
    int PartitionsK = 1>
struct DepthwiseDirectConvMmaPolicy {
   
  using Operator = Operator_;

   
  using SmemPaddingA = SmemPaddingA_;

   
  using SmemPaddingB = SmemPaddingB_;

  using ThreadMapA = ThreadMapA_;
  using ThreadMapB = ThreadMapB_;

   
  static int const kPartitionsK = PartitionsK;
};

 

 
 
template <
     
    typename Shape_,
     
    typename Policy_,
     
    int Stages,
     
    typename Enable = bool>
class DepthwiseDirectConvMmaBase {
 public:
   
  using Shape = Shape_;

   
  using Policy = Policy_;

   
   
   

   
  using Operator = typename Policy::Operator;

   
   
  using WarpGemm = typename Policy::Operator::Shape;

   
  using WarpCount = cutlass::gemm::
      GemmShape<Shape::kM / WarpGemm::kM, Shape::kN / WarpGemm::kN, Shape::kK / WarpGemm::kK>;

   
   
  static int const kWarpGemmIterations = (WarpGemm::kK / Operator::Policy::MmaShape::kK);

   
  static int const kStages = Stages;

   
  using TensorRefA = TensorRef<typename Operator::ElementA, typename Operator::LayoutA>;

   
  using TensorRefB = TensorRef<typename Operator::ElementB, typename Operator::LayoutB>;

  static_assert(kWarpGemmIterations > 1,
                "The pipelined structure requires at least two warp-level "
                "GEMM operations.");

   
   
   

   
  class SharedStorage {
   public:
     
     
     

     
    using ShapeA = MatrixShape<1,   
                               Shape::kN + Policy::SmemPaddingA::kRow>;

     
    using ShapeB = MatrixShape<Policy::ThreadMapB::StorageShape::kStrided +
                                   Policy::SmemPaddingB::kRow,   
                               Policy::ThreadMapB::StorageShape::kContiguous +
                                   Policy::SmemPaddingB::kColumn>;   

   public:
     
     
     

     
     
    AlignedBuffer<typename Operator::ElementB, ShapeB::kCount> operand_B;

     
     
    AlignedBuffer<typename Operator::ElementA, 1> operand_A;  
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
    TensorRefA operand_A_ref() { return TensorRefA{operand_A.data(), LayoutA()}; }

     
    CUTLASS_HOST_DEVICE
    TensorRefB operand_B_ref() { return TensorRefB{operand_B.data(), LayoutB()}; }
  };

 protected:
   
   
   

   
  typename Operator::IteratorA warp_tile_iterator_A_;

   
  typename Operator::IteratorB warp_tile_iterator_B_;

 public:
   
  CUTLASS_DEVICE
  DepthwiseDirectConvMmaBase(
       
      SharedStorage &shared_storage,
       
      int thread_idx,
       
      int warp_idx,
       
      int lane_idx)
      : warp_tile_iterator_A_(shared_storage.operand_A_ref(), lane_idx),
        warp_tile_iterator_B_(shared_storage.operand_B_ref(), lane_idx) {}
};

 

}   
}   
}   

 
