 
 

#pragma once

#include "cutlass/array.h"
#include "cutlass/cutlass.h"
#include "cutlass/epilogue/thread/conversion_op.h"
#include "cutlass/epilogue/thread/linear_combination.h"
#include "cutlass/epilogue/thread/reduction_op.h"
#include "cutlass/gemm/gemm.h"
#include "cutlass/numeric_types.h"

 

namespace cutlass {
namespace epilogue {
namespace threadblock {

 

 
template <typename Shape_,                    
          typename ThreadOutputShape_,        
          typename ThreadBlockOutputShape_,   
          typename WarpMmaOperator_,          
                                              
          typename OutputTileIterator_,       
          typename AccumulatorFragmentIterator_,   
          typename WarpTileIterator_,     
          typename SharedLoadIterator_,   
          typename OutputOp_,             
          typename Padding_   
                              
          >
class EpilogueDepthwise {
 public:
  using Shape = Shape_;
  using WarpShape = typename WarpMmaOperator_::Shape;
  using ThreadOutputShape = ThreadOutputShape_;
  using ThreadBlockOutputShape = ThreadBlockOutputShape_;
  using WarpMmaOperator = WarpMmaOperator_;
  using OutputTileIterator = OutputTileIterator_;
  using AccumulatorFragmentIterator = AccumulatorFragmentIterator_;
  using WarpTileIterator = WarpTileIterator_;
  using SharedLoadIterator = SharedLoadIterator_;
  using OutputOp = OutputOp_;
  using Padding = Padding_;

  using Layout = layout::RowMajor;
  using LongIndex = typename Layout::LongIndex;

   
  using AccumulatorTile = typename AccumulatorFragmentIterator::AccumulatorTile;

   
  using ElementAccumulator = typename WarpTileIterator::Element;

   
  using ElementOutput = typename OutputTileIterator::Element;

   
  static int const kElementsPerAccess = OutputTileIterator::kElementsPerAccess;

   
  using TensorRef = typename OutputTileIterator::TensorRef;

   
  using SyncTensorRef = typename cutlass::TensorRef<int, cutlass::layout::PackedVectorLayout>;

   
  using ConstTensorRef = typename OutputTileIterator::ConstTensorRef;

   
  using OutputAccessType =
      Array<typename OutputTileIterator::Element, OutputTileIterator::kElementsPerAccess>;

   
  using AccumulatorAccessType =
      Array<typename WarpTileIterator::Element, OutputTileIterator::kElementsPerAccess>;

   
  using WarpCount =
      gemm::GemmShape<Shape::kM / WarpShape::kM, Shape::kN / WarpShape::kN>;

 public:
  static_assert(SharedLoadIterator::Fragment::kElements ==
  OutputTileIterator::Fragment::kElements,
    "Mismatch between shared load iterator and output tile iterator.");

  static_assert(OutputTileIterator::kElementsPerAccess,
                "OutputTileIterator::kElementsPerAccess must not be zero.");

  static_assert(!(OutputTileIterator::Fragment::kElements % OutputTileIterator::kElementsPerAccess),
                "Divisibility");

   
  struct SharedStorage {
     
     
     

     
    using Element = typename WarpTileIterator::Element;

     
    using TensorRef = typename WarpTileIterator::TensorRef;

     
    using Layout = typename WarpTileIterator::Layout;

     
    using Shape = MatrixShape<ThreadBlockOutputShape::kNHW, ThreadBlockOutputShape::kC>;

     
    using StorageShape = MatrixShape<Shape::kRow, Shape::kColumn>;

     
     
     

    AlignedBuffer<Element, StorageShape::kCount> storage;

     
     
     

     
    CUTLASS_DEVICE
    Element *data() { return storage.data(); }

     
    CUTLASS_DEVICE
    TensorRef reference() {
      return TensorRef(storage.data(), Layout::packed({StorageShape::kRow, StorageShape::kColumn}));
    }
  };

 private:
   
  SharedLoadIterator shared_load_iterator_;

   
  WarpTileIterator warp_tile_iterator_;

  LongIndex warp_offset;
  int thread_idx;
  int warp_idx;
  int lane_idx;
  int warp_m, warp_n;   
  int tid_m, tid_n;     

 public:
   
  CUTLASS_DEVICE
  EpilogueDepthwise(SharedStorage &shared_storage,   
                    int thread_idx_,                 
                    int warp_idx_,                   
                    int lane_idx_                    
                    )
      : thread_idx(thread_idx_),
        warp_idx(warp_idx_),
        lane_idx(lane_idx_),
        shared_load_iterator_(shared_storage.reference(), thread_idx_),
        warp_tile_iterator_(shared_storage.reference(), thread_idx_, lane_idx_) {}

   
  CUTLASS_DEVICE
  void operator()(OutputOp const &output_op,                 
                  OutputTileIterator destination_iterator,   
                  AccumulatorTile const &accumulators,   
                  OutputTileIterator source_iterator,    
                                                         
                  const int smem_base_offset) {          
     
    warp_tile_iterator_.set_smem_base_address(smem_base_offset);

    shared_load_iterator_.set_smem_base_address(smem_base_offset);

    if (!output_op.is_source_needed()) {
      compute_source_not_needed_(output_op, destination_iterator, accumulators);
    } else {
      compute_source_needed_(output_op, destination_iterator, accumulators, source_iterator);
    }
  }

 private:
   
  CUTLASS_DEVICE
  void compute_source_needed_(
      OutputOp const &output_op,                 
      OutputTileIterator destination_iterator,   
      AccumulatorTile const &accumulators,       
      OutputTileIterator source_iterator) {      

    typename OutputTileIterator::Fragment source_fragment;

    source_fragment.clear();

    source_iterator.load(source_fragment);

     
    warp_tile_iterator_.store(accumulators);

    __syncthreads();

    typename SharedLoadIterator::Fragment aligned_accum_fragment;

     
    shared_load_iterator_.load(aligned_accum_fragment);

    typename OutputTileIterator::Fragment output_fragment;

    apply_output_operator_(output_fragment, output_op, aligned_accum_fragment, source_fragment);

     
    destination_iterator.store(output_fragment);
  }

   
  CUTLASS_DEVICE
  void compute_source_not_needed_(
      OutputOp const &output_op,                 
      OutputTileIterator destination_iterator,   
      AccumulatorTile const &accumulators) {     

     
    warp_tile_iterator_.store(accumulators);

    __syncthreads();

    typename SharedLoadIterator::Fragment aligned_accum_fragment;

     
    shared_load_iterator_.load(aligned_accum_fragment);

    typename OutputTileIterator::Fragment output_fragment;

    apply_output_operator_source_not_needed_(output_fragment, output_op, aligned_accum_fragment);

     
    destination_iterator.store(output_fragment);
  }

   
  CUTLASS_DEVICE
  void apply_output_operator_(
    typename OutputTileIterator::Fragment &output_fragment,
    OutputOp const &output_op,                     
    typename SharedLoadIterator::Fragment const &aligned_accum_fragment,
    typename OutputTileIterator::Fragment const &source_fragment) {
      
    OutputAccessType *output_frag_ptr = 
      reinterpret_cast<OutputAccessType *>(&output_fragment);

    AccumulatorAccessType const *compute_frag_ptr = 
      reinterpret_cast<AccumulatorAccessType const *>(&aligned_accum_fragment);

    OutputAccessType const *source_frag_ptr = 
      reinterpret_cast<OutputAccessType const *>(&source_fragment);

    int const kOutputOpIterations = 
      OutputTileIterator::Fragment::kElements / OutputTileIterator::kElementsPerAccess;

    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < kOutputOpIterations; ++i) {
       
      output_frag_ptr[i] = output_op(compute_frag_ptr[i], source_frag_ptr[i]);
    }
  }

   
  CUTLASS_DEVICE
  void apply_output_operator_source_not_needed_(
      typename OutputTileIterator::Fragment &output_fragment,
      OutputOp const &output_op,   
      typename SharedLoadIterator::Fragment const &aligned_accum_fragment) {
    OutputAccessType *output_frag_ptr = reinterpret_cast<OutputAccessType *>(&output_fragment);

    AccumulatorAccessType const *compute_frag_ptr =
        reinterpret_cast<AccumulatorAccessType const *>(&aligned_accum_fragment);

    int const kOutputOpIterations =
        OutputTileIterator::Fragment::kElements / OutputTileIterator::kElementsPerAccess;

    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < kOutputOpIterations; ++i) {
       
      output_frag_ptr[i] = output_op(compute_frag_ptr[i]);
    }
  }
};

 

}   
}   
}   

 
