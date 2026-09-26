 
 

#pragma once

#include "cutlass/array.h"
#include "cutlass/cutlass.h"
#include "cutlass/epilogue/threadblock/output_tile_thread_map.h"
#include "cutlass/transform/pitch_linear_thread_map.h"
#include "cutlass/layout/matrix.h"
#include "cutlass/matrix_shape.h"
#include "cutlass/numeric_types.h"
#include "cutlass/tensor_ref.h"

 

namespace cutlass {
namespace epilogue {
namespace threadblock {

 

 
 
 
 
template <typename ThreadMap_,   
          typename Element_,     
          int MaxAlignment = ThreadMap_::kElementsPerAccess *sizeof_bits<Element_>::value / 8>
class SharedLoadIteratorPitchLinear {
 public:
  using ThreadMap = ThreadMap_;
  using Element = Element_;

  using Layout = layout::RowMajor;
  using TensorRef = TensorRef<Element, Layout>;
  using ConstTensorRef = typename TensorRef::ConstTensorRef;

  using Index = typename Layout::Index;
  using LongIndex = typename Layout::LongIndex;
  using TensorCoord = MatrixCoord;

  static int const kElementsPerAccess = ThreadMap::kElementsPerAccess;

  static int const kMinAlignment =
      ThreadMap_::kElementsPerAccess * sizeof_bits<Element_>::value / 8;

  static int const kAlignment = (MaxAlignment < kMinAlignment ? MaxAlignment : kMinAlignment);

  static int const kThreads = ThreadMap::kThreads;

   
  using Fragment = Array<Element, ThreadMap::Iterations::kCount * kElementsPerAccess>;

   
  using AccessType = AlignedArray<Element, kElementsPerAccess, kAlignment>;

   
  using LoadType =
      AlignedArray<Element,
                   const_min(128 / sizeof_bits<Element>::value, ThreadMap::kElementsPerAccess),
                   const_min(16, kAlignment)>;

  static int const kLoadsPerAccess = AccessType::kElements / LoadType::kElements;

 private:
   
   
   

   
  uint8_t *byte_pointer_;

   
  int stride_;

   
  Index base_smem_address_;

 public:
   
   
   

   
  CUTLASS_DEVICE
  SharedLoadIteratorPitchLinear(TensorRef ref, int thread_idx)
      : byte_pointer_(reinterpret_cast<uint8_t *>(ref.data())),
        stride_((ref.stride(0) * sizeof_bits<Element>::value) / 8),
        base_smem_address_(0) {
    TensorCoord thread_offset = ThreadMap::initial_offset(thread_idx);

     
     
     
    byte_pointer_ += thread_offset.row() * sizeof(AccessType) / kElementsPerAccess+
                     thread_offset.column() * stride_ ;
  }

   
  CUTLASS_HOST_DEVICE
  void add_pointer_offset(LongIndex pointer_offset) {
    byte_pointer_ += pointer_offset * sizeof_bits<Element>::value / 8;
  }

  CUTLASS_DEVICE
  void add_tile_offset(TensorCoord const &offset) {
    byte_pointer_ +=
        offset.row() * ThreadMap::StorageShape::kContiguous * sizeof(AccessType) / kElementsPerAccess +
        offset.column() * ThreadMap::StorageShape::kStrided * stride_;
  }

   
  CUTLASS_DEVICE
  void load_with_pointer_offset(Fragment &frag, Index pointer_offset) const {
    CUTLASS_PRAGMA_UNROLL
    for (int s = 0; s < ThreadMap::Iterations::kStrided; ++s) {
      CUTLASS_PRAGMA_UNROLL
      for (int c = 0; c < ThreadMap::Iterations::kContiguous; ++c) {
        uint8_t const *byte_pointer =
            byte_pointer_ + s * ThreadMap::Delta::kStrided * stride_ +
            c * ThreadMap::Delta::kContiguous * ThreadMap::kElementsPerAccess *
                sizeof_bits<Element>::value / 8 +
            pointer_offset * sizeof_bits<Element>::value / 8 + base_smem_address_;

        int frag_base_idx = s * ThreadMap::Iterations::kContiguous + c;

        LoadType *frag_ptr = reinterpret_cast<LoadType *>(&frag);

        LoadType const *memory_pointer = reinterpret_cast<LoadType const *>(byte_pointer);

        CUTLASS_PRAGMA_UNROLL
        for (int v = 0; v < kLoadsPerAccess; ++v) {
          frag_ptr[frag_base_idx * kLoadsPerAccess + v] = memory_pointer[v];
        }
      }
    }
  }

   
  CUTLASS_DEVICE
  void set_smem_base_address(Index address) { base_smem_address_ = address; }

   
  CUTLASS_DEVICE
  void load(Fragment &frag) const { load_with_pointer_offset(frag, 0); }
};

 

}   
}   
}   

 
