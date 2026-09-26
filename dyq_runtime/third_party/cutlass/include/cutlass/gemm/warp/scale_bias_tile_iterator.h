 

 

#pragma once

#include "cutlass/cutlass.h"

#include "cutlass/array.h"
#include "cutlass/numeric_types.h"
#include "cutlass/tensor_ref.h"
#include "cutlass/matrix_shape.h"

#include "cutlass/arch/memory_sm75.h"
#include "cutlass/gemm/gemm.h"

#include "cutlass/layout/matrix.h"
#include "cutlass/layout/tensor.h"
#include "cutlass/layout/pitch_linear.h"
#include "cutlass/layout/tensor_op_multiplicand_sm75.h"

#include "cutlass/platform/platform.h"
#include "cutlass/fast_math.h"

 

namespace cutlass {
namespace gemm {
namespace warp {

 

template <
     
    typename Shape_,
     
    typename Element_,
     
    typename Layout_,
     
    typename InstructionShape_,
     
    typename Policy_,
     
    int Threads,
     
    int PartitionsK_ = 1>
class ScaleBiasTileIterator;

 

 
 
 
 
 
 
 
template <
     
    typename Shape_,
     
    typename Element_,
     
    typename InstructionShape_,
     
    typename Policy_,
     
    int PartitionsK_>
class ScaleBiasTileIterator<Shape_, Element_, cutlass::layout::PitchLinear,
                             InstructionShape_, Policy_, 32, PartitionsK_> {
 public:
   
  using Shape = Shape_;

   
  using Element = Element_;

   
  using Layout = cutlass::layout::PitchLinear;

   
  using InstructionShape = InstructionShape_;

   
  static int const kThreads = 32;

   
  static int const kPartitionsK = PartitionsK_;

   
  static int const kElementsPerAccess = 128 / sizeof_bits<Element>::value;

   
  using TensorRef = TensorRef<Element, Layout>;

   
  using Index = typename TensorRef::Index;

   
  using LongIndex = typename TensorRef::LongIndex;

   
  using TensorCoord = typename TensorRef::TensorCoord;

   
  using Policy = Policy_;

 private:

   
  using AccessType = Array<Element, kElementsPerAccess>;

 public:
   
   
   

   
  using Fragment = Array<Element, 2 * Policy::kLdsmOpInner *
                                      InstructionShape::kContiguous / kThreads>;

 private:

   
  AccessType const *pointer_;

   
  Index byte_offset_;

   
   
  int k_group_idx_;

 public:
   
  CUTLASS_HOST_DEVICE
  ScaleBiasTileIterator()
      : pointer_(nullptr),
        byte_offset_(0),
        k_group_idx_(0) {}

   
  CUTLASS_DEVICE
  ScaleBiasTileIterator(TensorRef const &ref_scale_bias,
                         int lane_id)
      : byte_offset_(0), k_group_idx_(0) {
     
    pointer_ = reinterpret_cast<AccessType const *>(ref_scale_bias.data()) +
               ((lane_id >> 3) & 1) * Shape::kContiguous / kElementsPerAccess +
               (lane_id >> 4);
  }

   
  CUTLASS_DEVICE
  ScaleBiasTileIterator &add_pointer_offset(LongIndex offset) {
    byte_offset_ += offset * sizeof_bits<Element>::value / 8;

    return *this;
  }

   
   
  CUTLASS_DEVICE
  ScaleBiasTileIterator &add_tile_offset(
      TensorCoord const &tile_offset) {
    int whole_tiles = tile_offset.contiguous() / Policy::kGroupsPerTile;
    int k_groups_delta = tile_offset.contiguous() % Policy::kGroupsPerTile;

    byte_offset_ += k_groups_delta * sizeof_bits<Element>::value *
                    kElementsPerAccess * Policy::LdsmShape::kContiguous / 8;

     
     
    pointer_ += (2 * whole_tiles * Shape::kContiguous / kElementsPerAccess);

    return *this;
  }

   
  CUTLASS_DEVICE
  ScaleBiasTileIterator &operator++() {
    byte_offset_ += Policy::LdsmShape::kContiguous *
                    sizeof_bits<Element>::value * kElementsPerAccess / 8;

    k_group_idx_++;

    if (k_group_idx_ == (Policy::kGroupsPerTile / kPartitionsK)) {
      k_group_idx_ = 0;
      byte_offset_ -= (Policy::kGroupsPerTile / kPartitionsK) *
                      Policy::LdsmShape::kContiguous *
                      sizeof_bits<Element>::value * kElementsPerAccess / 8;
      add_tile_offset({Policy::kGroupsPerTile, 0});
    }

    return *this;
  }

   
  CUTLASS_HOST_DEVICE
  ScaleBiasTileIterator &operator--() { assert(0); }

   
   
  CUTLASS_DEVICE
  ScaleBiasTileIterator &operator+=(
      TensorCoord const &tile_offset) {
    add_tile_offset(tile_offset);
    return *this;
  }

   
   
  CUTLASS_DEVICE
  ScaleBiasTileIterator &operator-=(
      TensorCoord const &tile_offset) {
    add_tile_offset(-tile_offset);
    return *this;
  }

   
  CUTLASS_HOST_DEVICE
  void load(Fragment &frag) const { load_with_byte_offset(frag, 0); }

   
  CUTLASS_DEVICE
  void load_with_byte_offset(
       
      Fragment &frag,
       
      Index byte_offset) const {
    Array<unsigned, 4> *fetch_ptr =
        reinterpret_cast<Array<unsigned, 4> *>(&frag);

    CUTLASS_PRAGMA_UNROLL
    for (int s = 0; s < 1; ++s) {
      CUTLASS_PRAGMA_UNROLL
      for (int c = 0; c < Policy::LdsmIterations::kContiguous; ++c) {
        int access_idx = c + s * Policy::LdsmIterations::kContiguous;

        AccessType const *source_ptr =
            pointer_ + Policy::LdsmShape::kContiguous * c;

        char const *source_byte_ptr =
            reinterpret_cast<char const *>(source_ptr) + byte_offset +
            byte_offset_;

        cutlass::arch::ldsm<layout::RowMajor, 4>(
            fetch_ptr[access_idx], source_byte_ptr);
      }
    }
  }

   
  CUTLASS_DEVICE
  void load_with_pointer_offset(
       
      Fragment &frag,
       
      Index pointer_offset) const {
    load_with_byte_offset(frag, pointer_offset * sizeof(Element));
  }

   
  CUTLASS_DEVICE
  void load(
       
      Fragment &frag,
       
      TensorCoord const &tile_offset) const {
    load_with_byte_offset(frag, tile_offset, 0);
  }

   
  CUTLASS_DEVICE
  void load(
       
      Fragment &frag,
       
      TensorCoord const &tile_offset,
       
      Index pointer_offset) const {
    load_with_byte_offset(frag, tile_offset, pointer_offset * sizeof(Element));
  }

   
  CUTLASS_DEVICE
  void load_with_byte_offset(
       
      Fragment &frag,
       
      TensorCoord const &tile_offset,
       
      Index byte_offset) const {
    Index pointer_offset = tile_offset.contiguous() *
                               InstructionShape::kContiguous /
                               kElementsPerAccess;

    byte_offset += sizeof_bits<AccessType>::value * pointer_offset / 8;

    load_with_byte_offset(frag, byte_offset);
  }

   
   
   
   
   
   
   
  CUTLASS_DEVICE
  void set_kgroup_index(int k_group) {
    k_group_idx_ = k_group % (Policy::kGroupsPerTile / kPartitionsK);
  }
};

 

 
 
 
 
 
 
 
template <
     
    typename Shape_,
     
    typename Element_,
     
    typename InstructionShape_,
     
    typename Policy_,
     
    int PartitionsK_>
class ScaleBiasTileIterator<Shape_, Element_, cutlass::layout::RowMajor,
                             InstructionShape_, Policy_, 32, PartitionsK_> {
 public:
   
  using Shape = Shape_;

   
  using Element = Element_;

   
  using Layout = cutlass::layout::RowMajor;

   
  using InstructionShape = InstructionShape_;

   
  static int const kThreads = 32;

   
  using TensorRef = TensorRef<Element, Layout>;

   
  using Index = typename TensorRef::Index;

   
  using LongIndex = typename TensorRef::LongIndex;

   
  using TensorCoord = typename TensorRef::TensorCoord;

   
  using Policy = Policy_;

   
  using Base = ScaleBiasTileIterator<
      layout::PitchLinearShape<Shape::kColumn, Shape::kRow>, Element,
      layout::PitchLinear,
      layout::PitchLinearShape<InstructionShape::kColumn,
                               InstructionShape::kRow>,
      Policy, kThreads, PartitionsK_>;

 public:
   
   
   

   
  using Fragment = typename Base::Fragment;

 private:
   
  Base iterator_;

 public:
   
  CUTLASS_HOST_DEVICE
  ScaleBiasTileIterator() {}

   
  CUTLASS_HOST_DEVICE
  ScaleBiasTileIterator(TensorRef const &ref_scale_bias, int lane_id)
      : iterator_({ref_scale_bias.data(), ref_scale_bias.stride()}, lane_id) {}

   
  CUTLASS_HOST_DEVICE
  ScaleBiasTileIterator &add_pointer_offset(LongIndex offset) {
    iterator_.add_pointer_offset(offset);

    return *this;
  }

   
   
  CUTLASS_HOST_DEVICE
  ScaleBiasTileIterator &add_tile_offset(
      TensorCoord const &tile_offset) {
    iterator_.add_tile_offset({tile_offset.column(), tile_offset.row()});

    return *this;
  }

   
   
  CUTLASS_DEVICE
  ScaleBiasTileIterator &add_tile_offset_negative(
      TensorCoord const &tile_offset) {
    iterator_.add_tile_offset_negative({tile_offset.column(), tile_offset.row()});

    return *this;
  }

   
  CUTLASS_HOST_DEVICE
  ScaleBiasTileIterator &operator++() {
    ++iterator_;

    return *this;
  }

   
  CUTLASS_HOST_DEVICE
  ScaleBiasTileIterator &operator--() {
    --iterator_;

    return *this;
  }

   
   
  CUTLASS_DEVICE
  ScaleBiasTileIterator &operator+=(
      TensorCoord const &tile_offset) {
    add_tile_offset(PitchLinearCoord(tile_offset.column(), tile_offset.row()));
    return *this;
  }

   
   
  CUTLASS_DEVICE
  ScaleBiasTileIterator &operator-=(
      TensorCoord const &tile_offset) {
    add_tile_offset(-PitchLinearCoord(tile_offset.column(), tile_offset.row()));
    return *this;
  }

   
  CUTLASS_HOST_DEVICE
  void load(Fragment &frag) const { iterator_.load(frag); }

   
  CUTLASS_DEVICE
  void load_with_pointer_offset(
       
      Fragment &frag,
       
      Index pointer_offset) const {
    iterator_.load_with_pointer_offset(frag, pointer_offset);
  }

   
  CUTLASS_DEVICE
  void load_with_byte_offset(
       
      Fragment &frag,
       
      Index byte_offset) const {
    iterator_.load_with_byte_offset(frag, byte_offset);
  }

   
  CUTLASS_DEVICE
  void load(
       
      Fragment &frag,
       
      TensorCoord const &tile_offset) const {
    assert(0);
  }

   
  CUTLASS_DEVICE
  void load(
       
      Fragment &frag,
       
      TensorCoord const &tile_offset,
       
      Index pointer_offset) const {
    assert(0);
  }

   
  CUTLASS_DEVICE
  void load_with_byte_offset(
       
      Fragment &frag,
       
      TensorCoord const &tile_offset,
       
      Index byte_offset) const {
    iterator_.load_with_byte_offset(
        frag, {tile_offset.strided(), tile_offset.contiguous()}, byte_offset);
  }

   
   
   
   
   
   
   
  CUTLASS_DEVICE
  void set_kgroup_index(int k_group) {
    iterator_.set_kgroup_index(k_group); 
  }
};

 

}  
}  
}  

 
