 

 

#pragma once

#include "cutlass/cutlass.h"

#include "cutlass/array.h"
#include "cutlass/complex.h"
#include "cutlass/numeric_types.h"
#include "cutlass/matrix_shape.h"
#include "cutlass/functional.h"

#include "cutlass/arch/memory_sm75.h"
#include "cutlass/arch/mma_sm75.h"
#include "cutlass/arch/mma_sm80.h"

#include "cutlass/gemm/gemm.h"
#include "cutlass/gemm/warp/mma.h"

#include "cutlass/gemm/warp/mma_tensor_op_policy.h"
#include "cutlass/gemm/warp/mma_tensor_op.h"

#include "cutlass/gemm/warp/mma_tensor_op_tile_iterator.h"
#include "cutlass/gemm/warp/mma_tensor_op_tile_iterator_sm80.h"
#include "cutlass/gemm/warp/mma_complex_tensor_op_tile_iterator_sm80.h"

 

namespace cutlass {
namespace gemm {
namespace warp {

namespace detail {

template <
   
  typename RealElement,
   
  typename DestinationFragment,
   
  typename SourceFragment,
   
  typename MmaIterations,
   
  typename MmaOperandShape,
   
  ComplexTransform Transform_,
   
  Operand Operand_,
   
  FloatRoundStyle RoundBig_,
   
  FloatRoundStyle RoundSmall_>
struct UnpackComplexConvertAndPackForMmaFastF32;

 
template <
  typename RealElement,
  typename DestinationFragment, 
  typename SourceFragment,
  typename MmaIterations,
  typename MmaOperandShape,
  ComplexTransform Transform_,
  FloatRoundStyle RoundBig_,
  FloatRoundStyle RoundSmall_>
struct UnpackComplexConvertAndPackForMmaFastF32 <
  RealElement,
  DestinationFragment,
  SourceFragment,
  MmaIterations,
  MmaOperandShape,
  Transform_,
  Operand::kA,
  RoundBig_,
  RoundSmall_> {
  
   
   
   
  static Operand const kOperand = Operand::kA;
  static ComplexTransform const kTransform = Transform_;
  static FloatRoundStyle const kRoundBig = RoundBig_;
  static FloatRoundStyle const kRoundSmall = RoundSmall_;

   
  using MmaElement = typename DestinationFragment::Element;

   
  using Converter = NumericConverterFastF32<kRoundBig, kRoundSmall>;

   
  using SourceFragmentLayout = layout::ColumnMajor;
  static int const kLdm = MmaIterations::kRow * MmaOperandShape::kRow;

   
  using BigSmallFragment = Array<MmaElement, 2>;

   
  static int const kBigIndex = 0;
  static int const kSmallIndex = 1;

   
  CUTLASS_DEVICE
  UnpackComplexConvertAndPackForMmaFastF32() {}

  CUTLASS_DEVICE
  void operator()(DestinationFragment *dest, SourceFragment const &source) {
    
    Converter convert_op;
    SourceFragmentLayout layout(kLdm);

    DestinationFragment *dest_big_ = reinterpret_cast<DestinationFragment*>(dest);
    DestinationFragment *dest_small_ = reinterpret_cast<DestinationFragment*>(&dest[MmaIterations::kRow * 2]);

    CUTLASS_PRAGMA_UNROLL
    for(int i=0; i<MmaIterations::kRow; i++) {
      int pos = 0;
      CUTLASS_PRAGMA_UNROLL
      for(int c=0; c<MmaOperandShape::kColumn; c++) {
        CUTLASS_PRAGMA_UNROLL
        for(int r=0; r<MmaOperandShape::kRow; r++) {
           
          int row = r + i * MmaOperandShape::kRow;
          int col = c;

           
          BigSmallFragment a = convert_op(source[layout(MatrixCoord{row,col})].real());
          BigSmallFragment b = convert_op(source[layout(MatrixCoord{row,col})].imag());

           
          dest_big_[i][pos] = a[kBigIndex];
          dest_big_[i+MmaIterations::kRow][pos] = (kTransform == ComplexTransform::kConjugate ? -b[kBigIndex] : b[kBigIndex]);

           
          dest_small_[i][pos] = a[kSmallIndex];
          dest_small_[i+MmaIterations::kRow][pos] = (kTransform == ComplexTransform::kConjugate ? -b[kSmallIndex] : b[kSmallIndex]);

           
          pos++;
        }
      }
    }
  }
};

 
template <
  typename RealElement,
  typename DestinationFragment, 
  typename SourceFragment,
  typename MmaIterations,
  typename MmaOperandShape,
  ComplexTransform Transform_,
  FloatRoundStyle RoundBig_,
  FloatRoundStyle RoundSmall_>
struct UnpackComplexConvertAndPackForMmaFastF32 <
  RealElement,
  DestinationFragment,
  SourceFragment,
  MmaIterations,
  MmaOperandShape,
  Transform_,
  Operand::kB,
  RoundBig_,
  RoundSmall_> {
  
   
   
   
  static Operand const kOperand = Operand::kB;
  static ComplexTransform const kTransform = Transform_;
  static FloatRoundStyle const kRoundBig = RoundBig_;
  static FloatRoundStyle const kRoundSmall = RoundSmall_;

   
  using MmaElement = typename DestinationFragment::Element;

   
  using Converter = NumericConverterFastF32<kRoundBig, kRoundSmall>;

   
  using SourceFragmentLayout = layout::RowMajor;
  static int const kLdm = MmaIterations::kColumn * MmaOperandShape::kColumn;

   
  using BigSmallFragment = Array<MmaElement, 2>;

   
  static int const kBigIndex = 0;
  static int const kSmallIndex = 1;

   
  CUTLASS_DEVICE
  UnpackComplexConvertAndPackForMmaFastF32() {}

  CUTLASS_HOST_DEVICE
  void operator()(DestinationFragment *dest, SourceFragment const &source) {
    
    Converter convert_op;
    SourceFragmentLayout layout(kLdm);

    DestinationFragment *dest_big_ = reinterpret_cast<DestinationFragment*>(dest);
    DestinationFragment *dest_small_ = reinterpret_cast<DestinationFragment*>(&dest[MmaIterations::kColumn * 2]);

    CUTLASS_PRAGMA_UNROLL
    for(int i=0; i<MmaIterations::kColumn; i++) {
      int pos = 0;
      CUTLASS_PRAGMA_UNROLL
      for(int c=0; c<MmaOperandShape::kColumn; c++) {
        CUTLASS_PRAGMA_UNROLL
        for(int r=0; r<MmaOperandShape::kRow; r++) {
           
          int row = r;
          int col = c + i * MmaOperandShape::kColumn;

           
          BigSmallFragment a = convert_op(source[layout(MatrixCoord{row,col})].real());
          BigSmallFragment b = convert_op(source[layout(MatrixCoord{row,col})].imag());

           
          dest_big_[i][pos] = a[kBigIndex];
          dest_big_[i+MmaIterations::kColumn][pos] = (kTransform == ComplexTransform::kConjugate ? -b[kBigIndex] : b[kBigIndex]);

           
          dest_small_[i][pos] = a[kSmallIndex];
          dest_small_[i+MmaIterations::kColumn][pos] = (kTransform == ComplexTransform::kConjugate ? -b[kSmallIndex] : b[kSmallIndex]);

           
          pos++;       
        }
      }
    }
  }
};
}  

 

template <
   
  typename Shape_,
   
  typename RealElementA,
   
  typename LayoutA_,
   
  typename RealElementB,
   
  typename LayoutB_,
   
  typename RealElementC,
   
  typename LayoutC_,
   
  typename Policy_,
   
  ComplexTransform TransformA = ComplexTransform::kNone,
   
  ComplexTransform TransformB = ComplexTransform::kNone,
   
  typename Enable = bool
>
class MmaComplexTensorOpFastF32;

 

 
 
 
 
 
 
 
template <
   
  typename Shape_,
   
  typename LayoutA_,
   
  typename LayoutB_,
   
  typename LayoutC_,
   
  typename Policy_,
   
  ComplexTransform TransformA,
   
  ComplexTransform TransformB,
   
  typename Enable
>
class MmaComplexTensorOpFastF32<
  Shape_, 
  complex<float>, 
  LayoutA_, 
  complex<float>,
  LayoutB_,
  complex<float>,
  LayoutC_,
  Policy_,
  TransformA,
  TransformB,
  Enable>  {
public:
   
  using Shape = Shape_;

   
  using RealElementA = float;

   
  using ElementA = complex<RealElementA>;

   
  using LayoutA = LayoutA_;

   
  using RealElementB = float;

   
  using ElementB = complex<RealElementB>;

   
  using LayoutB = LayoutB_;

   
  using RealElementC = float;

   
  using ElementC = complex<RealElementC>;

   
  using LayoutC = LayoutC_;

   
  using Policy = Policy_;

   
  using ArchMmaOperator = typename Policy::Operator;

   
  using InstructionShape = typename ArchMmaOperator::Shape;

   
  using ArchTag = typename ArchMmaOperator::ArchTag;

   
  using OperatorClass = arch::OpClassTensorOp;

   
  using MathOperator = arch::OpMultiplyAddComplexFastF32;
  
   
  static ComplexTransform const kTransformA = TransformA;

   
  static ComplexTransform const kTransformB = TransformB;

   
  static int const kThreadCount = 32;


   
   
   
   
  using ComplexFastF32 = FastF32 <
    FloatRoundStyle::round_toward_zero,         
    FloatRoundStyle::round_half_ulp_truncate,   
    FloatRoundStyle::round_toward_zero,         
    FloatRoundStyle::round_half_ulp_truncate,   
    TensorFloat32Op::k3xTF32                    
  >;

   
  static int const kBigIndex = 0;
  static int const kSmallIndex = 1;

public:

   
  using IteratorA = MmaTensorOpMultiplicandTileIterator<
    MatrixShape<Shape::kM, Shape::kK>,
    Operand::kA,
    ElementA,
    LayoutA,
    MatrixShape<ArchMmaOperator::Shape::kM, ArchMmaOperator::Shape::kK>,
    Policy::OpDelta::kRow,
    32,
    1
  >;

   
  using FragmentA = typename IteratorA::Fragment;

   
   
   
  using TransformedFragmentA = Array<typename ArchMmaOperator::ElementA, 
                                              FragmentA::kElements * 2 * 2>;

   
   
  using AccessTypeFragmentA = Array<typename ArchMmaOperator::ElementA, 
                                                    FragmentA::kElements * 2>;

   
  using IteratorB = MmaTensorOpMultiplicandTileIterator<
    MatrixShape<Shape::kK, Shape::kN>,
    Operand::kB,
    ElementB,
    LayoutB,
    MatrixShape<ArchMmaOperator::Shape::kK, ArchMmaOperator::Shape::kN>,
    Policy::OpDelta::kColumn,
    32,
    1
  >;

   
  using FragmentB = typename IteratorB::Fragment;

   
   
   
  using TransformedFragmentB = Array<typename ArchMmaOperator::ElementB, 
                                              FragmentB::kElements * 2 * 2>;

   
   
  using AccessTypeFragmentB = Array<typename ArchMmaOperator::ElementB, 
                                                    FragmentB::kElements * 2>;

  static_assert(
    !(Shape::kM % ArchMmaOperator::Shape::kM) && 
    !(Shape::kN % ArchMmaOperator::Shape::kN),
    "Shape of warp-level Mma must be divisible by operator shape.");

   
  using MmaIterations = MatrixShape<
    Shape::kM / ArchMmaOperator::Shape::kM,
    Shape::kN / ArchMmaOperator::Shape::kN
  >;

   
  using IteratorC = MmaTensorOpAccumulatorTileIterator<
     MatrixShape<Shape::kM, Shape::kN>, 
     ElementC, 
     LayoutC,
     typename ArchMmaOperator::Shape, 
     typename Policy::OpDelta>;

   
   
   
   
  using FragmentC = typename IteratorC::Fragment;

   
   
   
  using InstMmaOperandA = typename ArchMmaOperator::FragmentA;
  using InstMmaOperandB = typename ArchMmaOperator::FragmentB;
  using MmaOperandC = typename ArchMmaOperator::FragmentC;

  static_assert(platform::is_same<cutlass::gemm::GemmShape<16, 8, 8>, typename ArchMmaOperator::Shape>::value, 
    "This implementation only supports mma.m16n8k8 math instructions.");

  static_assert(InstMmaOperandA::kElements == 4, 
    "This implementation only supports math instructions in which exactly four element is needed for the A operand."
    "We can geneneralize later.");

  static_assert(InstMmaOperandB::kElements == 2, 
    "This implementation only supports math instructions in which exactly two element is needed for the B operand."
    "We can geneneralize later.");

private:

   
   
   

   
  ArchMmaOperator mma;

public:

   
   
   

   
  CUTLASS_DEVICE
  MmaComplexTensorOpFastF32() {}

   
  CUTLASS_DEVICE
  void operator()(
    FragmentC &D, 
    TransformedFragmentA const &A, 
    TransformedFragmentB const &B, 
    FragmentC const &C
  ) const {

    AccessTypeFragmentA const *complex_A = reinterpret_cast<AccessTypeFragmentA const*>(&A);
    AccessTypeFragmentB const *complex_B = reinterpret_cast<AccessTypeFragmentB const*>(&B);

     
     
     
    D = C;


    complex_mma_operator(D, complex_A[kSmallIndex], complex_B[kBigIndex], D);

    complex_mma_operator(D, complex_A[kBigIndex], complex_B[kSmallIndex], D);

    complex_mma_operator(D, complex_A[kBigIndex], complex_B[kBigIndex], D);

    if (ComplexFastF32::kPrecision == TensorFloat32Op::k4xTF32)
      complex_mma_operator(D, complex_A[kSmallIndex], complex_B[kSmallIndex], D);
  }

   
  CUTLASS_DEVICE
  void complex_mma_operator(
    FragmentC &D, 
    AccessTypeFragmentA const &complex_A, 
    AccessTypeFragmentB const &complex_B, 
    FragmentC const &C
  ) const {

     
    InstMmaOperandA const *operand_A = reinterpret_cast<InstMmaOperandA const *>(&complex_A);
    InstMmaOperandB const *operand_B = reinterpret_cast<InstMmaOperandB const *>(&complex_B);


    CUTLASS_PRAGMA_UNROLL
    for (int m = 0; m < MmaIterations::kRow; ++m) {

       
      CUTLASS_PRAGMA_UNROLL
      for (int n = 0; n < MmaIterations::kColumn; ++n) {

         
        MmaOperandC *accum = reinterpret_cast<MmaOperandC *>(&D) + 
          (m + n * MmaIterations::kRow);

          mma(*accum, operand_A[m], operand_B[n], *accum);
      }

       
      CUTLASS_PRAGMA_UNROLL
      for (int n = MmaIterations::kColumn - 1; n >= 0; --n) {

         
        MmaOperandC *accum = reinterpret_cast<MmaOperandC *>(&D) + 
          (m + n * MmaIterations::kRow) + MmaIterations::kCount;

        mma(*accum, operand_A[m], operand_B[n+MmaIterations::kColumn], *accum);
      }

       
      CUTLASS_PRAGMA_UNROLL
      for (int n = 0; n < MmaIterations::kColumn; ++n) {

         
         
        negate<InstMmaOperandB> negate_op;

         
        MmaOperandC *accum = reinterpret_cast<MmaOperandC *>(&D) + 
          (m + n * MmaIterations::kRow);

         mma(*accum, operand_A[m+MmaIterations::kRow], negate_op(operand_B[n+MmaIterations::kColumn]), *accum);
      }

       
      CUTLASS_PRAGMA_UNROLL
      for (int n = MmaIterations::kColumn - 1; n >= 0; --n) {

         
        MmaOperandC *accum = reinterpret_cast<MmaOperandC *>(&D) + 
          (m + n * MmaIterations::kRow) + MmaIterations::kCount;

        mma(*accum, operand_A[m+MmaIterations::kRow], operand_B[n], *accum);
      }
    }
  }

   
  CUTLASS_DEVICE
  void transform(TransformedFragmentA &dst_A, TransformedFragmentB &dst_B,
                 FragmentA const &A, FragmentB const &B) const {

    detail::UnpackComplexConvertAndPackForMmaFastF32 <
      RealElementA,
      InstMmaOperandA,
      FragmentA,
      MmaIterations,
      MatrixShape<2, 2>,
      kTransformA,
      Operand::kA,
      ComplexFastF32::kRoundBigA,
      ComplexFastF32::kRoundSmallA> convert_A;

    detail::UnpackComplexConvertAndPackForMmaFastF32 <
      RealElementB,
      InstMmaOperandB,
      FragmentB,
      MmaIterations,
      MatrixShape<2, 1>,
      kTransformB,
      Operand::kB,
      ComplexFastF32::kRoundBigB,
      ComplexFastF32::kRoundSmallB> convert_B;

     
    convert_A(reinterpret_cast<InstMmaOperandA *>(&dst_A), A); 
    convert_B(reinterpret_cast<InstMmaOperandB *>(&dst_B), B); 
  }
};

 

}  
}  
}  

 
