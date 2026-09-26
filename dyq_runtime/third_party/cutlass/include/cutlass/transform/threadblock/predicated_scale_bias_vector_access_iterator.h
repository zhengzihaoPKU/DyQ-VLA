 

 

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
#include "cutlass/conv/threadblock/conv2d_params.h"

 

namespace cutlass {
namespace transform {
namespace threadblock {

 

 
 
template <typename ThreadblockShape,
          typename Element,
          typename Layout>
class PredicatedScaleBiasVectorAccessIterator;

 

 
 
template <typename ThreadblockShape_, typename Element_>
class PredicatedScaleBiasVectorAccessIterator<ThreadblockShape_,
                                              Element_,
                                              layout::PitchLinear> {
 public:

  using ThreadblockShape = ThreadblockShape_;
  using Element = Element_;
  using Layout = layout::PitchLinear;

  using Index = typename Layout::Index;
  using LongIndex = typename Layout::LongIndex;

  using TensorRef = TensorRef<Element, Layout>;
  using TensorView = TensorView<Element, Layout>;
  using TensorCoord = typename Layout::TensorCoord;

  using ConstPointer = const Element *;
  using NonConstPointer = typename platform::remove_const<Element>::type *;

  static int const kElementsPerAccess = 128 / sizeof_bits<Element>::value;
  static int const kThreads = ThreadblockShape::kContiguous / kElementsPerAccess;

  using AccessType = AlignedArray<Element, kElementsPerAccess>;

 private:
   
  using BytePointer = char *;

 private:
   
   
   

   
  BytePointer pointer_;

  TensorCoord thread_offset_;

  int problem_size_k_;

   
  bool is_residue_tile_;

  bool guard_;

  TensorCoord::Index residue_size_;

 public:
   
   
  CUTLASS_HOST_DEVICE
  PredicatedScaleBiasVectorAccessIterator(
       
      int problem_size_k,
       
      ConstPointer scale_pointer,
       
      ConstPointer bias_pointer,
       
      int thread_id,
       
      TensorCoord const &threadblock_offset) {
    pointer_ = (thread_id < kThreads)
                   ? reinterpret_cast<BytePointer>(
                         const_cast<NonConstPointer>(scale_pointer))
                   : reinterpret_cast<BytePointer>(
                         const_cast<NonConstPointer>(bias_pointer));

     
    int thread_base = (thread_id < kThreads) ? 0 : kThreads;

    problem_size_k_ = problem_size_k;

    is_residue_tile_ = true;

    residue_size_ = (problem_size_k_ - threadblock_offset.contiguous()) % ThreadblockShape::kContiguous;

    if (residue_size_ == 0) {
      residue_size_ = ThreadblockShape::kContiguous;
    }

    guard_ = ((thread_id - thread_base) * kElementsPerAccess) < residue_size_;

    thread_offset_ =
        threadblock_offset +
        TensorCoord((thread_id - thread_base) * kElementsPerAccess, 0);

    set_iteration_index(0);
  }

   
  CUTLASS_HOST_DEVICE
  PredicatedScaleBiasVectorAccessIterator(
       
      int problem_size_k,
       
      ConstPointer scale_pointer,
       
      ConstPointer bias_pointer,
       
      int thread_id)
      : PredicatedScaleBiasVectorAccessIterator(problem_size_k,
                                                scale_pointer, bias_pointer,
                                                thread_id, make_Coord(0, 0)) {}

   
  CUTLASS_HOST_DEVICE
  void set_iteration_index(int index) {}

   
  CUTLASS_DEVICE
  void add_tile_offset(
      TensorCoord const &tile_offset) {

    guard_ = threadIdx.x < kThreads * 2;

    TensorCoord offset = is_residue_tile_ ?
      TensorCoord(residue_size_ + ThreadblockShape::kContiguous * (tile_offset.contiguous() - 1), 0)
      : TensorCoord(ThreadblockShape::kContiguous * tile_offset.contiguous(), 0);

    thread_offset_ =
        thread_offset_ +
        offset;

    is_residue_tile_ = false;
  }

   
  CUTLASS_HOST_DEVICE
  AccessType *get() const {

    return reinterpret_cast<AccessType *>(
        pointer_ +
        (thread_offset_.contiguous() * sizeof_bits<Element>::value / 8));
  }

   
  CUTLASS_HOST_DEVICE
  PredicatedScaleBiasVectorAccessIterator &operator++() {
    return *this;
  }

   
  CUTLASS_DEVICE
  PredicatedScaleBiasVectorAccessIterator operator++(int) {
    PredicatedScaleBiasVectorAccessIterator self(*this);
    operator++();
    return self;
  }

   
  CUTLASS_HOST_DEVICE
  void clear_mask(bool enable = true) {
    guard_ &= (!enable);
  }

   
  CUTLASS_HOST_DEVICE
  bool valid() {
    return guard_;
  }
};

 

 
 
 
 
 
 
 
template <typename ThreadblockShape_,
          typename Element_>
class PredicatedScaleBiasVectorAccessIterator<ThreadblockShape_,
                                        Element_,
                                        layout::RowMajor> {
 public:

  using ThreadblockShape = ThreadblockShape_;
  using Element = Element_;
  using Layout = layout::RowMajor;

  using Index = typename Layout::Index;
  using LongIndex = typename Layout::LongIndex;

  using TensorRef = TensorRef<Element, Layout>;
  using TensorView = TensorView<Element, Layout>;
  using TensorCoord = typename Layout::TensorCoord;

  using ConstPointer = const Element *;
  using NonConstPointer = typename platform::remove_const<Element>::type *;

  using UnderlyingIterator = PredicatedScaleBiasVectorAccessIterator<
      layout::PitchLinearShape<ThreadblockShape::kColumn, ThreadblockShape::kRow>,
      Element,
      layout::PitchLinear>;

  using AccessType = typename UnderlyingIterator::AccessType;
  static int const kElementsPerAccess = UnderlyingIterator::kElementsPerAccess;

 private:
   
   
   

   
  UnderlyingIterator iterator_;

 public:
   
   
  CUTLASS_HOST_DEVICE
  PredicatedScaleBiasVectorAccessIterator(
       
      int problem_size_k,
       
      ConstPointer scale_pointer,
       
      ConstPointer bias_pointer,
       
      int thread_id,
       
      TensorCoord const &threadblock_offset)
      : iterator_(problem_size_k, scale_pointer, bias_pointer,
                  thread_id,
                  layout::PitchLinearCoord(threadblock_offset.column(),
                                           threadblock_offset.row())) {}

   
  CUTLASS_HOST_DEVICE
  PredicatedScaleBiasVectorAccessIterator(
      int problem_size_k,   
      ConstPointer scale_pointer,   
      ConstPointer bias_pointer,    
      int thread_id                 
      )
      : PredicatedScaleBiasVectorAccessIterator(problem_size_k,
                                                scale_pointer, bias_pointer,
                                                thread_id, make_Coord(0, 0)) {}

   
   
  CUTLASS_HOST_DEVICE
  void add_tile_offset(TensorCoord const &tile_offset) {
    iterator_.add_tile_offset({tile_offset.column(), tile_offset.row()});
  }

   
  CUTLASS_HOST_DEVICE
  AccessType *get() const {
    return reinterpret_cast<AccessType *>(iterator_.get());
  }

   
   
   
   
   
   
  CUTLASS_HOST_DEVICE
  PredicatedScaleBiasVectorAccessIterator &operator++() {
    ++iterator_;
    return *this;
  }

   
   
   
   
   
   
  CUTLASS_HOST_DEVICE
  PredicatedScaleBiasVectorAccessIterator operator++(int) {
    PredicatedScaleBiasVectorAccessIterator self(*this);
    operator++();
    return self;
  }

   
  CUTLASS_HOST_DEVICE
  void clear_mask(bool enable = true) {
    iterator_.clear_mask(enable);
  }

   
  CUTLASS_HOST_DEVICE
  bool valid() {
    return iterator_.valid();
  }
};

 

}   
}   
}   

 
