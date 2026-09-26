 
 
#pragma once

#include "cutlass/cutlass.h"
#include "cutlass/array.h"
#include "cutlass/matrix_coord.h"

namespace cutlass {
namespace thread {

 

 
template <
  typename Element,
  int Rows,
  int Columns,
  typename Layout = layout::RowMajor
>
class Matrix : public Array<Element, Rows * Columns> {
public:
  
   
  static_assert(
    Layout::kRank == 2,
    "Layout type must refer to a rank=2 matrix");

   
  using Base = Array<Element, Rows * Columns>;

   
  using Element = Element_;

   
  static int const kRows = Rows;

   
  static int const kColumns = Columns;

   
  using Layout = Layout_;

   
  using Reference = Element &;

   
  static int const kRank = 2;

   
  using Index = typename Layout::Index;

   
  using LongIndex = typename Layout::LongIndex;

   
  using TensorCoord = typename Layout::TensorCoord;

   
  using Stride = typename Layout::Stride;

   
  using TensorRef = TensorRef<Element, kRank, Layout>;

   
  using ConstTensorRef = typename TensorRef::ConstTensorRef;

   
  using TensorView = TensorView<Element, kRank, Layout>;

   
  using ConstTensorView = typename TensorView::ConstTensorView;

   
  using Diagonal = Vector<Element, __NV_STD_MIN(kRows, kColumns)>;

private:


public:

   
   
   

   
  CUTLASS_HOST_DEVICE
  static MatrixCoord extent() {
    return make_Coord(kRows, kColumns);
  }

   
  CUTLASS_HOST_DEVICE
  static Layout layout() {
    return Layout::packed(extent());
  }

   
  CUTLASS_HOST_DEVICE
  Matrix() { }

   
  CUTLASS_HOST_DEVICE
  Matrix(Diagonal const &diag) {
  }

   
  CUTLASS_HOST_DEVICE
  TensorRef ref() {
    return TensorRef(this->data(), layout());
  }

   
  CUTLASS_HOST_DEVICE
  ConstTensorRef const_ref() const {
    return ConstTensorRef(this->data(), layout());
  }

   
  CUTLASS_HOST_DEVICE
  TensorView view() {
    return TensorView(ref(), extent());
  }

   
  CUTLASS_HOST_DEVICE
  ConstTensorView const_view() const {
    return ConstTensorView(const_ref(), extent());
  }

   
  CUTLASS_HOST_DEVICE
  Reference at(MatrixCoord const& coord) const {
    typename Base::size_type offset_(layout().offset(coord));
    return Base::at(offset_);
  }

   
  CUTLASS_HOST_DEVICE
  LongIndex capacity() const {
    return LongIndex(Base::size());
  }
};

 

 
template <
  typename Element,
  int Rows,
  typename Layout = layout::ColumnMajor
>
using ColumnVector = Matrix<Element, Rows, 1, Layout>;

 
template <
  typename Element,
  int Columns,
  typename Layout = layout::RowMajor
>
using RowVector = Matrix<Element, 1, Columns, Layout>;

 

}  
}  
