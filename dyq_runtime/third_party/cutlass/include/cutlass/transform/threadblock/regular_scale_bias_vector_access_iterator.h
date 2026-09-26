 

 

#pragma once

#include "cutlass/cutlass.h"
#include "cutlass/array.h"
#include "cutlass/layout/pitch_linear.h"
#include "cutlass/layout/matrix.h"
#include "cutlass/matrix_coord.h"
#include "cutlass/matrix_shape.h"
#include "cutlass/tensor_ref.h"

 

namespace cutlass {
namespace transform {
namespace threadblock {

 

 
 
template <typename Shape, typename Element, typename Layout>
class RegularScaleBiasVectorAccessIterator;

 

 
 
 
 
 
 
 
template <typename Shape_, typename Element_>
class RegularScaleBiasVectorAccessIterator<Shape_, Element_, layout::PitchLinear> {
 public:

  using Shape = Shape_;
  using Element = Element_;
  using Layout = layout::PitchLinear;

  using Index = typename Layout::Index;
  using LongIndex = typename Layout::LongIndex;

  using TensorRef = TensorRef<Element, Layout>;
  using TensorCoord = typename Layout::TensorCoord;

   
  static int const kElementsPerAccess = 128 / sizeof_bits<Element>::value;
  static int const kThreads = Shape::kContiguous / kElementsPerAccess;
  using AccessType = Array<Element, kElementsPerAccess>;

 private:
   
   
   

   
  AccessType *pointer_;

   
  Index byte_offset_;

 public:
   
  CUTLASS_HOST_DEVICE
  RegularScaleBiasVectorAccessIterator(
      TensorRef scale_bias_ref,   
                                  
      int thread_id               
      )
      : byte_offset_(0) {
     
    int thread_offset = thread_id * kElementsPerAccess;

     
    pointer_ =
        reinterpret_cast<AccessType *>(scale_bias_ref.data() + thread_offset);

    set_iteration_index(0);
  }

   
  CUTLASS_HOST_DEVICE
  void set_iteration_index(int index) {}

   
  CUTLASS_HOST_DEVICE
  void add_pointer_offset(LongIndex pointer_offset) {
    byte_offset_ += pointer_offset * sizeof(Element);
  }

   
  CUTLASS_DEVICE
  AccessType *get() const {

    char *access_byte_ptr =
        reinterpret_cast<char *>(pointer_);

    return reinterpret_cast<AccessType *>(access_byte_ptr + byte_offset_);
  }

   
  CUTLASS_HOST_DEVICE
  RegularScaleBiasVectorAccessIterator &operator++() { return *this; }

   
  CUTLASS_HOST_DEVICE
  RegularScaleBiasVectorAccessIterator operator++(int) {
    RegularScaleBiasVectorAccessIterator prev(*this);
    this->operator++();

    return prev;
  }

   
  CUTLASS_DEVICE
  void add_tile_offset(TensorCoord const &coord) {
     
     
    add_pointer_offset(coord.contiguous() * Shape::kContiguous * 2);
  }
};

 

 
 
 
 
 
 
 
template <typename Shape_, typename Element_>
class RegularScaleBiasVectorAccessIterator<
    Shape_, Element_,
    layout::RowMajor> {
 public:

  using Shape = Shape_;
  using Element = Element_;
  using Layout = layout::RowMajor;

  using Index = typename Layout::Index;
  using LongIndex = typename Layout::LongIndex;

  using TensorRef = TensorRef<Element, Layout>;
  using TensorCoord = typename Layout::TensorCoord;

   
  using UnderlyingIterator = RegularScaleBiasVectorAccessIterator<
      layout::PitchLinearShape<Shape::kColumn, Shape::kRow>, Element,
      layout::PitchLinear>;

  using AccessType = typename UnderlyingIterator::AccessType;

 private:

   
  UnderlyingIterator iterator_;

 public:
   
  CUTLASS_HOST_DEVICE
  RegularScaleBiasVectorAccessIterator(
      TensorRef scale_bias_ref,   
                                  
      int thread_id               
      )
      : iterator_({scale_bias_ref.data(), scale_bias_ref.stride()}, thread_id) {
  }

   
  CUTLASS_HOST_DEVICE
  void set_iteration_index(int index) { iterator_.set_iteration_index(index); }

   
  CUTLASS_HOST_DEVICE
  void add_pointer_offset(LongIndex pointer_offset) {
    iterator_.add_pointer_offset(pointer_offset);
  }

   
  CUTLASS_HOST_DEVICE
  AccessType *get() const {
    return reinterpret_cast<AccessType *>(iterator_.get());
  }

   
  CUTLASS_DEVICE
  void add_tile_offset(TensorCoord const &coord) {
    iterator_.add_tile_offset({coord.column(), coord.row()});
  }

   
  CUTLASS_HOST_DEVICE
  RegularScaleBiasVectorAccessIterator &operator++() {
    ++iterator_;
    return *this;
  }

   
  CUTLASS_HOST_DEVICE
  RegularScaleBiasVectorAccessIterator operator++(int) {
    RegularScaleBiasVectorAccessIterator prev(*this);
    ++iterator_;

    return prev;
  }
};

 

}   
}   
}   

 
