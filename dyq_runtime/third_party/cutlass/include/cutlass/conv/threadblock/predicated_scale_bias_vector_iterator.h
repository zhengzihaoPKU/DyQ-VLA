 

 

#pragma once

#include "cutlass/array.h"
#include "cutlass/coord.h"
#include "cutlass/cutlass.h"
#include "cutlass/layout/matrix.h"
#include "cutlass/layout/pitch_linear.h"
#include "cutlass/matrix_shape.h"
#include "cutlass/predicate_vector.h"
#include "cutlass/tensor_ref.h"
#include "cutlass/tensor_view.h"

 

namespace cutlass {
namespace conv {
namespace threadblock {

 

 
 
template <typename WarpShape,
          typename Element,
          typename Layout>
class PredicatedScaleBiasVectorIterator;

 

 
 
template <typename WarpShape_, typename Element_>
class PredicatedScaleBiasVectorIterator<WarpShape_,
                                        Element_,
                                        layout::PitchLinear> {
 public:

  using WarpShape = WarpShape_;
  using Element = Element_;
  using Layout = layout::PitchLinear;

  using Index = typename Layout::Index;
  using LongIndex = typename Layout::LongIndex;

  using TensorRef = TensorRef<Element, Layout>;
  using TensorView = TensorView<Element, Layout>;
  using TensorCoord = typename Layout::TensorCoord;

  using ConstPointer = const Element *;
  using NonConstPointer = typename platform::remove_const<Element>::type *;

  static int const kElementsPerAccess = 1;

  using AccessType = AlignedArray<Element, kElementsPerAccess>;

  static int const kIterations = WarpShape::kContiguous / 8;

   
  using Fragment = cutlass::Array<__half2, 2 * kIterations * kElementsPerAccess>;

   
  using Params = Conv2dWgradActivationIteratorOptimizedParams;

 private:
   
   
   

   
  Params const &params_;

   
  ConstPointer scale_pointer_;
  ConstPointer bias_pointer_;

   
  Conv2dProblemSize problem_size_;

  int32_t thread_offset_;

   
  int32_t filter_c_[kIterations];

 public:
   
   
  CUTLASS_HOST_DEVICE
  PredicatedScaleBiasVectorIterator(
       
      Params const &params,
       
      Conv2dProblemSize const &problem_size,
       
      ConstPointer scale_pointer,
       
      ConstPointer bias_pointer,
       
      int thread_id,
       
      TensorCoord const &threadblock_offset)
      : params_(params),
        problem_size_(problem_size),
        scale_pointer_(scale_pointer),
        bias_pointer_(bias_pointer) {

    thread_offset_ = threadblock_offset.contiguous() + (thread_id % 32) / 4;
  }

   
  CUTLASS_HOST_DEVICE
  PredicatedScaleBiasVectorIterator(
       
      Params const &params,
       
      Conv2dProblemSize const &problem_size,
       
      ConstPointer scale_pointer,
       
      ConstPointer bias_pointer,
       
      int thread_id)
      : PredicatedScaleBiasVectorIterator(params, problem_size,
                                          scale_pointer, bias_pointer,
                                          thread_id, make_Coord(0, 0)) {}

   
  CUTLASS_DEVICE
  void add_tile_offset(
      TensorCoord const &tile_offset) {

    thread_offset_ += (WarpShape::kContiguous * tile_offset.contiguous());

    CUTLASS_PRAGMA_UNROLL
    for(int c = 0; c < kIterations; ++c) {
      int rsc_offset = thread_offset_ + c * 8;

      int residual, tmp;
      params_.sc_divmod(tmp, residual, rsc_offset);
      params_.c_divmod(tmp, filter_c_[c], residual);
    }
  }

   
  CUTLASS_DEVICE
  void load_with_pointer_offset(Fragment &frag, Index pointer_offset) {

    frag.fill(__float2half2_rn(0.0f));
    __half2 *frag_ptr = reinterpret_cast<__half2 *>(&frag);

     
    CUTLASS_PRAGMA_UNROLL
    for (int c = 0; c < kIterations; ++c) {

      cutlass::arch::global_load<
        __half,
        sizeof(AccessType)
      >(
        frag_ptr[c * 2].x,
        scale_pointer_ + filter_c_[c],
        true
      );
    }

     
    CUTLASS_PRAGMA_UNROLL
    for (int c = 0; c < kIterations; ++c) {

      cutlass::arch::global_load<
        __half,
        sizeof(AccessType)
      >(
        frag_ptr[c * 2 + 1].x,
        bias_pointer_ + filter_c_[c],
        true 
      );
    }

     
    CUTLASS_PRAGMA_UNROLL
    for (int c = 0; c < kIterations; ++c) {
      frag_ptr[c * 2].y = frag_ptr[c * 2].x;
    }

     
    CUTLASS_PRAGMA_UNROLL
    for (int c = 0; c < kIterations; ++c) {
      frag_ptr[c * 2 + 1].y = frag_ptr[c * 2 + 1].x;
    }
  }

   
  CUTLASS_DEVICE
  void load(Fragment &frag) {
    load_with_pointer_offset(frag, 0);
  }
};

 

 
 
 
 
 
 
 
template <typename WarpShape_,
          typename Element_>
class PredicatedScaleBiasVectorIterator<WarpShape_,
                                        Element_,
                                        layout::RowMajor> {
 public:

  using WarpShape = WarpShape_;
  using Element = Element_;
  using Layout = layout::RowMajor;

  using Index = typename Layout::Index;
  using LongIndex = typename Layout::LongIndex;

  using TensorRef = TensorRef<Element, Layout>;
  using TensorView = TensorView<Element, Layout>;
  using TensorCoord = typename Layout::TensorCoord;

  using ConstPointer = const Element *;
  using NonConstPointer = typename platform::remove_const<Element>::type *;

  using UnderlyingIterator = PredicatedScaleBiasVectorIterator<
      layout::PitchLinearShape<WarpShape::kColumn, WarpShape::kRow>,
      Element,
      layout::PitchLinear>;

  using AccessType = typename UnderlyingIterator::AccessType;
  static int const kElementsPerAccess = UnderlyingIterator::kElementsPerAccess;
  using Fragment = typename UnderlyingIterator::Fragment;

   
  class Params {
   private:
    friend PredicatedScaleBiasVectorIterator;

     
    typename UnderlyingIterator::Params params_;

   public:

     
    CUTLASS_HOST_DEVICE
    Params() { }

     
    CUTLASS_HOST_DEVICE
    Params(Conv2dProblemSize const &problem_size, Layout const &layout)
        : params_(problem_size, layout::TensorNHWC(0, 0, 0)){};
  };

 private:
   
   
   

   
  UnderlyingIterator iterator_;

 public:
   
   
  CUTLASS_HOST_DEVICE
  PredicatedScaleBiasVectorIterator(
       
      Params const &params,
       
      Conv2dProblemSize const &problem_size,
       
      ConstPointer scale_pointer,
       
      ConstPointer bias_pointer,
       
      int thread_id,
       
      TensorCoord const &threadblock_offset)
      : iterator_(params.params_, problem_size, scale_pointer, bias_pointer,
                  thread_id,
                  layout::PitchLinearCoord(threadblock_offset.column(),
                                           threadblock_offset.row())) {}

   
  CUTLASS_HOST_DEVICE
  PredicatedScaleBiasVectorIterator(
      Params const &params,                    
      Conv2dProblemSize const &problem_size,   
      ConstPointer scale_pointer,   
      ConstPointer bias_pointer,    
      int thread_id                 
      )
      : PredicatedScaleBiasVectorIterator(params, problem_size,
                                          scale_pointer, bias_pointer,
                                          thread_id, make_Coord(0, 0)) {}

   
  CUTLASS_HOST_DEVICE
  void set_iteration_index(int index) { iterator_.set_iteration_index(index); }

   
   
  CUTLASS_HOST_DEVICE
  void add_tile_offset(TensorCoord const &tile_offset) {
    iterator_.add_tile_offset({tile_offset.column(), tile_offset.row()});
  }

   
  CUTLASS_DEVICE
  void load_with_pointer_offset(Fragment &frag, Index pointer_offset) {
    iterator_.load_with_pointer_offset(frag, pointer_offset);
  }

   
  CUTLASS_DEVICE
  void load(Fragment &frag) {
    iterator_.load(frag);
  }
};

 

}   
}   
}   

 
