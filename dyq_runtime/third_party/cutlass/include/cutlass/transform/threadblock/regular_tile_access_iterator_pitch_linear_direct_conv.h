 
 

#pragma once

#include "cutlass/cutlass.h"
#include "cutlass/array.h"
#include "cutlass/layout/pitch_linear.h"
#include "cutlass/layout/matrix.h"
#include "cutlass/matrix_coord.h"
#include "cutlass/matrix_shape.h"
#include "cutlass/tensor_ref.h"

#include "cutlass/transform/threadblock/regular_tile_access_iterator.h"

 

namespace cutlass {
namespace transform {
namespace threadblock {


 

template <typename Shape, typename Element, typename Layout, int AdvanceRank,
          typename ThreadMap,
           bool Dynamic_iterations = false,
          int Alignment =
              sizeof_bits<Element>::value* ThreadMap::kElementsPerAccess / 8
          >
class RegularTileAccessIteratorDirectConv;

 

 
 
 
 
 
 
 
template <typename Shape_, typename Element_, int AdvanceRank,
          typename ThreadMap_, int Alignment>
class RegularTileAccessIteratorDirectConv<
    Shape_, Element_,
    layout::PitchLinear,
    AdvanceRank, ThreadMap_, false, Alignment> {
 public:
  static_assert(
      AdvanceRank == 0 || AdvanceRank == 1,
      "Specialization for pitch-linear iterator may along advance along the "
      "contiguous(rank=0) or strided(rank=1) dimension.");

  using Shape = Shape_;
  using Element = Element_;
  using Layout = layout::PitchLinear;
  static int const kAdvanceRank = AdvanceRank;
  static int const kAlignment = Alignment;

  using Index = typename Layout::Index;
  using LongIndex = typename Layout::LongIndex;
  using StrideIndex = typename Layout::Stride::Index;

  using TensorRef = TensorRef<Element, Layout>;
  using TensorCoord = typename Layout::TensorCoord;

  using ThreadMap = ThreadMap_;

   
  using AccessType = Array<Element, ThreadMap::kElementsPerAccess>;

 private:
   
   
   

   
  StrideIndex stride_;

   
  AccessType *pointer_;

   
  Index byte_offset_;

   
  int iteration_contiguous_;

   
  int iteration_strided_;

 public:
   
  CUTLASS_HOST_DEVICE
  RegularTileAccessIteratorDirectConv(TensorRef ref,   
                            int thread_id    
                            )
      : stride_(ref.stride(0) / ThreadMap::kElementsPerAccess),
        byte_offset_(0) {

    layout::PitchLinearCoord thread_offset_base = ThreadMap::initial_offset(thread_id);

     
    pointer_ = reinterpret_cast<AccessType *>(ref.data() + ref.offset(thread_offset_base));

    set_iteration_index(0);
  }

   
  CUTLASS_HOST_DEVICE
  void set_iteration_index(int index) {
    iteration_contiguous_ = index % ThreadMap::Iterations::kContiguous;
    iteration_strided_ = index / ThreadMap::Iterations::kContiguous;
  }

   
  CUTLASS_HOST_DEVICE
  void set_iteration_num(int num) {
     
  }

   
  CUTLASS_HOST_DEVICE
  void add_pointer_offset(LongIndex pointer_offset) {
    byte_offset_ += pointer_offset * sizeof(Element);
  }

   
  CUTLASS_DEVICE
  AccessType *get() const {

    AccessType *access_ptr = pointer_;

    int access_offset = iteration_strided_ * ThreadMap::Delta::kStrided * stride_ +
                        iteration_contiguous_ * ThreadMap::Delta::kContiguous /
                            ThreadMap::kElementsPerAccess;

    char *access_byte_ptr =
        reinterpret_cast<char *>(access_ptr + access_offset);

    return reinterpret_cast<AccessType *>(access_byte_ptr + byte_offset_);
  }

   
  CUTLASS_HOST_DEVICE
  RegularTileAccessIteratorDirectConv &operator++() {
    ++iteration_contiguous_;

    if (iteration_contiguous_ < ThreadMap::Iterations::kContiguous)
      return *this;

     
     
    iteration_contiguous_ = 0;
    ++iteration_strided_;

    if (iteration_strided_ < ThreadMap::Iterations::kStrided) {
      return *this;
    }

     
     
    iteration_strided_ = 0;

    return *this;
  }

   
  CUTLASS_HOST_DEVICE
  RegularTileAccessIteratorDirectConv operator++(int) {
    RegularTileAccessIteratorDirectConv prev(*this);
    this->operator++();

    return prev;
  }

   
  CUTLASS_DEVICE
  void add_tile_offset(TensorCoord const &coord) {
    add_pointer_offset(coord.contiguous() * Shape::kContiguous +
                       coord.strided() * ThreadMap::Iterations::kStrided *
                           ThreadMap::Delta::kStrided * stride_ * ThreadMap::kElementsPerAccess);
  }
};

 

 
 
 
 
 
 
 
template <typename Shape_, typename Element_, int AdvanceRank,
          typename ThreadMap_, int Alignment>
class RegularTileAccessIteratorDirectConv<
    Shape_, Element_,
    layout::PitchLinear,
    AdvanceRank, ThreadMap_,true, Alignment> {
 public:
  static_assert(
      AdvanceRank == 0 || AdvanceRank == 1,
      "Specialization for pitch-linear iterator may along advance along the "
      "contiguous(rank=0) or strided(rank=1) dimension.");

  using Shape = Shape_;
  using Element = Element_;
  using Layout = layout::PitchLinear;
  static int const kAdvanceRank = AdvanceRank;
  static int const kAlignment = Alignment;

  using Index = typename Layout::Index;
  using LongIndex = typename Layout::LongIndex;
  using StrideIndex = typename Layout::Stride::Index;

  using TensorRef = TensorRef<Element, Layout>;
  using TensorCoord = typename Layout::TensorCoord;

  using ThreadMap = ThreadMap_;

   
  using AccessType = Array<Element, ThreadMap::kElementsPerAccess>;

 private:
   
   
   

   
  StrideIndex stride_;

   
  AccessType *pointer_;

   
  Index byte_offset_;

   
  int iteration_contiguous_;

   
  int iteration_strided_;

   
  int total_iteration_strided_;

 public:
   
  CUTLASS_HOST_DEVICE
  RegularTileAccessIteratorDirectConv(TensorRef ref,   
                            int thread_id    
                            )
      : stride_(ref.stride(0) / ThreadMap::kElementsPerAccess),
        byte_offset_(0) {

    layout::PitchLinearCoord thread_offset_base = ThreadMap::initial_offset(thread_id);

     
    pointer_ = reinterpret_cast<AccessType *>(ref.data() + ref.offset(thread_offset_base));

    set_iteration_index(0);
  }

   
  CUTLASS_HOST_DEVICE
  void set_iteration_index(int index) {
    iteration_contiguous_ = index % ThreadMap::Iterations::kContiguous;
    iteration_strided_ = index / ThreadMap::Iterations::kContiguous;
  }

   
  CUTLASS_HOST_DEVICE
  void set_iteration_num(int num) {
    total_iteration_strided_ = num;
  }

   
  CUTLASS_HOST_DEVICE
  void add_pointer_offset(LongIndex pointer_offset) {
    byte_offset_ += pointer_offset * sizeof(Element);
  }

   
  CUTLASS_DEVICE
  AccessType *get() const {

    AccessType *access_ptr = pointer_;

    int access_offset = iteration_strided_ * ThreadMap::Delta::kStrided * stride_ +
                        iteration_contiguous_ * ThreadMap::Delta::kContiguous /
                            ThreadMap::kElementsPerAccess;

    char *access_byte_ptr =
        reinterpret_cast<char *>(access_ptr + access_offset);

    return reinterpret_cast<AccessType *>(access_byte_ptr + byte_offset_);
  }

   
  CUTLASS_HOST_DEVICE
  RegularTileAccessIteratorDirectConv &operator++() {
    ++iteration_contiguous_;

    if (iteration_contiguous_ < ThreadMap::Iterations::kContiguous)
      return *this;

     
     
    iteration_contiguous_ = 0;
    ++iteration_strided_;

    if (iteration_strided_ < total_iteration_strided_) {
      return *this;
    }

     
     
    iteration_strided_ = 0;

    return *this;
  }

   
  CUTLASS_HOST_DEVICE
  RegularTileAccessIteratorDirectConv operator++(int) {
    RegularTileAccessIteratorDirectConv prev(*this);
    this->operator++();

    return prev;
  }

   
  CUTLASS_DEVICE
  void add_tile_offset(TensorCoord const &coord) {
    add_pointer_offset(coord.contiguous() * Shape::kContiguous +
                       coord.strided() * total_iteration_strided_ * ThreadMap::Delta::kStrided * stride_ *
                           ThreadMap::kElementsPerAccess);
  }
};

 

 
 
 
 
 
 
 
template <typename Shape_, typename Element_, int AdvanceRank,
          typename ThreadMap_,bool Dynamic_iterations, int Alignment >
class RegularTileAccessIteratorDirectConv<
    Shape_, Element_,
    layout::ColumnMajor,
    AdvanceRank, ThreadMap_, Dynamic_iterations , Alignment> {
 public:
  static_assert(
      AdvanceRank == 0 || AdvanceRank == 1,
      "Specialization for pitch-linear iterator may along advance along the "
      "contiguous(rank=0) or strided(rank=1) dimension.");

  using Shape = Shape_;
  using Element = Element_;
  using Layout = layout::ColumnMajor;
  static int const kAdvanceRank = AdvanceRank;
  static int const kAlignment = Alignment;

  using Index = typename Layout::Index;
  using LongIndex = typename Layout::LongIndex;

  using TensorRef = TensorRef<Element, Layout>;
  using TensorCoord = typename Layout::TensorCoord;

  using ThreadMap = ThreadMap_;

   
  using UnderlyingIterator = RegularTileAccessIteratorDirectConv<
      layout::PitchLinearShape<Shape::kRow, Shape::kColumn>, Element,
      layout::PitchLinear,
      (kAdvanceRank == 0 ? 0 : 1), 
      ThreadMap_,
      Dynamic_iterations>;

  using AccessType = typename UnderlyingIterator::AccessType;

 private:

   
  UnderlyingIterator iterator_;

 public:
   
  CUTLASS_HOST_DEVICE
  RegularTileAccessIteratorDirectConv(TensorRef ref,   
                            int thread_id    
                            )
      : iterator_({ref.data(), ref.stride()}, thread_id) {}

   
  CUTLASS_HOST_DEVICE
  void set_iteration_index(int index) { iterator_.set_iteration_index(index); }
  
   
  CUTLASS_HOST_DEVICE
  void set_iteration_num(int num) {
    iterator_.set_iteration_num(num);
  }

   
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
    iterator_.add_tile_offset({coord.row(), coord.column()});
  }

   
  CUTLASS_HOST_DEVICE
  RegularTileAccessIteratorDirectConv &operator++() {
    ++iterator_;
    return *this;
  }

   
  CUTLASS_HOST_DEVICE
  RegularTileAccessIteratorDirectConv operator++(int) {
    RegularTileAccessIteratorDirectConv prev(*this);
    ++iterator_;

    return prev;
  }
};


 

 
 
 
 
 
 
 
template <typename Shape_, typename Element_, int AdvanceRank,
          typename ThreadMap_,bool Dynamic_iterations, int Alignment>
class RegularTileAccessIteratorDirectConv<
    Shape_, Element_,
    layout::RowMajor,
    AdvanceRank, ThreadMap_, Dynamic_iterations, Alignment> {
 public:
  static_assert(
      AdvanceRank == 0 || AdvanceRank == 1,
      "Specialization for pitch-linear iterator may along advance along the "
      "contiguous(rank=0) or strided(rank=1) dimension.");

  using Shape = Shape_;
  using Element = Element_;
  using Layout = layout::RowMajor;
  static int const kAdvanceRank = AdvanceRank;
  static int const kAlignment = Alignment;

  using Index = typename Layout::Index;
  using LongIndex = typename Layout::LongIndex;

  using TensorRef = TensorRef<Element, Layout>;
  using TensorCoord = typename Layout::TensorCoord;

  using ThreadMap = ThreadMap_;

   
  using UnderlyingIterator = RegularTileAccessIteratorDirectConv<
      layout::PitchLinearShape<Shape::kColumn, Shape::kRow>, Element,
      layout::PitchLinear,
      (kAdvanceRank == 0 ? 1 : 0), 
      ThreadMap_,
      Dynamic_iterations>;

  using AccessType = typename UnderlyingIterator::AccessType;

 private:

   
  UnderlyingIterator iterator_;

 public:
   
  CUTLASS_HOST_DEVICE
  RegularTileAccessIteratorDirectConv(TensorRef ref,   
                            int thread_id    
                            )
      : iterator_({ref.data(), ref.stride()}, thread_id) {}

   
  CUTLASS_HOST_DEVICE
  void set_iteration_index(int index) { iterator_.set_iteration_index(index); }

   
  CUTLASS_HOST_DEVICE
  void set_iteration_num(int num) {
    iterator_.set_iteration_num(num);
  }

   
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
  RegularTileAccessIteratorDirectConv &operator++() {
    ++iterator_;
    return *this;
  }

   
  CUTLASS_HOST_DEVICE
  RegularTileAccessIteratorDirectConv operator++(int) {
    RegularTileAccessIteratorDirectConv prev(*this);
    ++iterator_;

    return prev;
  }
};

 

}   
}   
}   

 
