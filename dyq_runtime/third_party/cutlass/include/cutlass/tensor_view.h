 
 

#pragma once

#if !defined(__CUDACC_RTC__)
#include <cmath>
#endif

#include "cutlass/cutlass.h"
#include "cutlass/tensor_ref.h"

namespace cutlass {

 

template <
   
  typename Element_,
   
  typename Layout_
>
class TensorView : public TensorRef<Element_, Layout_> {
 public:

   
  using Base = cutlass::TensorRef<Element_, Layout_>;

   
  using Layout = Layout_;

   
  using ConstTensorRef = typename Base::ConstTensorRef;

   
  using TensorRef = Base;

   
  using Element = Element_;

   
  using Reference = Element &;

   
  static int const kRank = Layout::kRank;

   
  using Index = typename Layout::Index;

   
  using LongIndex = typename Layout::LongIndex;

   
  using TensorCoord = typename Layout::TensorCoord;

   
  using Stride = typename Layout::Stride;

   
  using ConstTensorView = TensorView<
    typename platform::remove_const<Element>::type const,
    Layout>;

   
  using NonConstTensorView = TensorView<
    typename platform::remove_const<Element>::type,
    Layout>;

   
   
   
  static_assert(kRank > 0, "Cannot define a zero-rank TensorRef");

 private:

   
  TensorCoord extent_;

 public:

   
   
   

   
  CUTLASS_HOST_DEVICE
  TensorView() { }

   
  CUTLASS_HOST_DEVICE
  TensorView(
    Element *ptr,                          
    Layout const &layout,                  
    TensorCoord const &extent              
  ):
    Base(ptr, layout), extent_(extent) {
  
  }

   
  CUTLASS_HOST_DEVICE
  TensorView(
    TensorRef const &ref,                  
    TensorCoord const &extent              
  ):
    Base(ref), extent_(extent) {
  
  }

   
  CUTLASS_HOST_DEVICE
  TensorView(
    NonConstTensorView const &view         
  ):
    Base(view), extent_(view.extent_) { }

   
  CUTLASS_HOST_DEVICE
  void reset(Element* ptr, Layout const &layout, TensorCoord const &extent) {
    Base::reset(ptr, layout);
    this->resize(extent);
  }

   
  CUTLASS_HOST_DEVICE
  void reset(Element* ptr) {
    Base::reset(ptr);
  }

   
  CUTLASS_HOST_DEVICE
  void resize(TensorCoord const &extent) {
    this->extent_ = extent;
  }

   
  CUTLASS_HOST_DEVICE
  TensorCoord const& extent() const { return extent_; }

   
  CUTLASS_HOST_DEVICE
  Index extent(int dim) const { return extent_.at(dim); }

   
  CUTLASS_HOST_DEVICE
  LongIndex size() const {
    return extent_.product();
  }

   
  CUTLASS_HOST_DEVICE
  bool contains(TensorCoord const& coord) const {
    CUTLASS_PRAGMA_UNROLL
    for (int dim = 0; dim < kRank; ++dim) {
      if (!(coord[dim] >= 0 && coord[dim] < extent(dim))) {
        return false;
      }
    }
    return true;
  }

   
  CUTLASS_HOST_DEVICE
  TensorRef ref() const {
    return TensorRef(this->data(), this->layout());
  }

   
  CUTLASS_HOST_DEVICE
  ConstTensorRef const_ref() const {
    return ConstTensorRef(this->data(), this->layout());
  }

   
  CUTLASS_HOST_DEVICE
  ConstTensorView const_view() const {
    return ConstTensorView(const_ref(), extent_);
  }

   
  CUTLASS_HOST_DEVICE
  TensorView subview(
    TensorCoord extent,                                
    TensorCoord const& location = TensorCoord()        
  ) const {

    TensorView result(this->ref(), extent.clamp(extent_ - location));
    result.add_coord_offset(location);
    return result;
  }

   
  CUTLASS_HOST_DEVICE
  size_t capacity() const {
    return Base::layout().capacity(extent_);
  }

   
  CUTLASS_HOST_DEVICE
  TensorView operator+(
    TensorCoord const& b             
  ) const {

    TensorView result(*this);
    result.add_pointer_offset(this->offset(b));
    return result;
  }

   
  CUTLASS_HOST_DEVICE
  TensorView& operator+=(
    TensorCoord const& b             
  ) {

    this->add_pointer_offset(this->offset(b));
    return *this;
  }

   
  CUTLASS_HOST_DEVICE
  TensorView operator-(
    TensorCoord const& b             
  ) const {

    TensorRef result(*this);
    result.add_pointer_offset(-this->offset(b));
    return result;
  }

   
  CUTLASS_HOST_DEVICE
  TensorView& operator-=(
    TensorCoord const& b             
  ) {

    this->add_pointer_offset(-this->offset(b));
    return *this;
  }
};

 

 
template <
  typename Element,
  typename Layout
>
CUTLASS_HOST_DEVICE TensorView<Element, Layout> make_TensorView(
  Element *ptr, 
  Layout const &layout,
  typename Layout::TensorCoord const &extent) {

  return TensorView<Element, Layout>(ptr, layout, extent);
}

 

}   
