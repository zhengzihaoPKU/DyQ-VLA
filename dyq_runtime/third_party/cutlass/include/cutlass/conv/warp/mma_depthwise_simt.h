 
 

#pragma once

#include "cutlass/cutlass.h"
#include "cutlass/array.h"
#include "cutlass/numeric_types.h"
#include "cutlass/matrix_shape.h"
#include "cutlass/gemm/gemm.h"
#include "cutlass/gemm/warp/mma.h"

#include "cutlass/gemm/thread/mma.h"
#include "cutlass/conv/convolution.h"
#include "cutlass/conv/thread/depthwise_mma.h"


#include "cutlass/gemm/warp/mma_simt_tile_iterator.h"
#include "cutlass/gemm/warp/mma_simt_policy.h"

#include "cutlass/gemm/warp/mma_simt.h"
#include "cutlass/conv/warp/mma_depthwise_simt_tile_iterator.h"

 

namespace cutlass {
namespace conv {
namespace warp {

 

 
template <
     
    typename Shape_,
     
    typename ElementA_,
     
    typename LayoutA_,
     
    typename ElementB_,
     
    typename LayoutB_,
     
    typename ElementC_,
     
    typename LayoutC_,
     
    typename Policy_,
     
    int PartitionsK = 1,
     
    ComplexTransform TransformA = ComplexTransform::kNone,
     
    ComplexTransform TransformB = ComplexTransform::kNone,
     
    typename Enable = bool>
class MmaDepthwiseSimt
    : public cutlass::gemm::warp::
          MmaSimt<Shape_, ElementA_, LayoutA_, ElementB_, LayoutB_, ElementC_, LayoutC_, Policy_> {
  using Base = cutlass::gemm::warp::
      MmaSimt<Shape_, ElementA_, LayoutA_, ElementB_, LayoutB_, ElementC_, LayoutC_, Policy_>;
      
public:
   
  using Shape = Shape_;

   
  using ElementA = ElementA_;

   
  using LayoutA = LayoutA_;

   
  using ElementB = ElementB_;

   
  using LayoutB = LayoutB_;

   
  using ElementC = ElementC_;

   
  using LayoutC = LayoutC_;

   
  using Policy = Policy_;

   
  using OperatorClass = arch::OpClassSimt;

   
  using ArchTag = arch::Sm50;

   
  static ComplexTransform const kTransformA = TransformA;

   
  static ComplexTransform const kTransformB = TransformB;

public:

   
  using IteratorB = cutlass::conv::warp::DepthwiseMmaSimtTileIterator<
    MatrixShape<Policy::LaneMmaShape::kK, Shape::kN>,
    cutlass::gemm::Operand::kB,
    ElementB,
    LayoutB,
    Policy,
    PartitionsK,
    Shape::kK
  >;

   
  using FragmentB = typename IteratorB::Fragment;

   
  using TransformedFragmentB = FragmentB;

public:

   
   
   

   
  CUTLASS_DEVICE
  MmaDepthwiseSimt():Base() {}
};

 
template <
     
    typename Shape_,
     
    typename FilterShape_,
     
    typename ThreadOutputShape_,
     
    typename ThreadBlockOutputShape_,
     
    typename ElementA_,
     
    typename LayoutA_,
     
    typename ElementB_,
     
    typename LayoutB_,
     
    typename ElementC_,
     
    typename LayoutC_,
     
    typename Policy_,
     
    conv::IteratorAlgorithm IteratorAlgorithm_ = IteratorAlgorithm::kAnalytic,
     
    typename StrideShape_ = cutlass::MatrixShape<-1, -1>,   
     
    typename DilationShape_ =  cutlass::MatrixShape<-1, -1>,
     
    typename ActivationShape_ = cutlass::conv::TensorNHWCShape<-1,-1,-1,-1>,
     
    int PartitionsK = 1,
     
    ComplexTransform TransformA = ComplexTransform::kNone,
     
    ComplexTransform TransformB = ComplexTransform::kNone,
     
    typename Enable = bool>
class MmaDepthwiseDirectConvSimt {
 public:
   
  using Shape = Shape_;

   
  using FilterShape = FilterShape_;

   
  using ThreadOutputShape = ThreadOutputShape_;

   
  using ThreadBlockOutputShape = ThreadBlockOutputShape_;

   
  using ElementA = ElementA_;

   
  using LayoutA = LayoutA_;

   
  using ElementB = ElementB_;

   
  using LayoutB = LayoutB_;

   
  using ElementC = ElementC_;

   
  using LayoutC = LayoutC_;

   
  using Policy = Policy_;

   
  static conv::IteratorAlgorithm const IteratorAlgorithm = IteratorAlgorithm_;

   
  using StrideShape = StrideShape_; 

   
  using DilationShape = DilationShape_;
  
   
  using ActivationShape = ActivationShape_;

   
  using OperatorClass = arch::OpClassSimt;

   
  using ArchTag = arch::Sm50;

   
  static ComplexTransform const kTransformA = TransformA;

   
  static ComplexTransform const kTransformB = TransformB;

  static constexpr bool use_dp4a = (platform::is_same< layout::ColumnMajorInterleaved<4>, LayoutA>::value || 
                                    platform::is_same< layout::RowMajorInterleaved<4>, LayoutA >::value) && 
                                    platform::is_same< ElementA, int8_t >::value && 
                                    platform::is_same< ElementB, int8_t >::value;

  using dp4a_type = typename platform::conditional< use_dp4a , int8_t, bool >::type;

   
  using ThreadMma = cutlass::conv::thread::DepthwiseDirectConvElementwiseInnerProduct<
    cutlass::gemm::GemmShape<
      Shape::kM / Policy::WarpShape::kRow,     
      Shape::kN / Policy::WarpShape::kColumn,  
      1>,
    ElementA,
    ElementB,
    ElementC,
    arch::OpMultiplyAdd,
    dp4a_type
  >;

   
  using ArchMmaOperator = typename ThreadMma::ArchMmaOperator;

   
  using MathOperator = typename ArchMmaOperator::Operator;
  
   
  using InstructionShape = cutlass::gemm::GemmShape<1,1,use_dp4a ? 4 : 1>;

public:

   
  using IteratorA = cutlass::conv::warp::DepthwiseDirect2dConvSimtTileIterator<
    MatrixShape<Shape::kM, Shape::kN>,  
    FilterShape,
    ThreadOutputShape,
    ThreadBlockOutputShape,
    cutlass::gemm::Operand::kA,
    ElementA,
    Policy,
    IteratorAlgorithm,
    StrideShape,
    DilationShape,
    ActivationShape,
    PartitionsK,
    Shape::kK
  >;

   
  using FragmentA = typename IteratorA::Fragment;

   
  using TransformedFragmentA = FragmentA;

   
  using IteratorB = cutlass::gemm::warp::MmaSimtTileIterator<
    MatrixShape<1, Shape::kN>,
    cutlass::gemm::Operand::kB,
    ElementB,
    LayoutB,
    Policy,
    PartitionsK,
    Shape::kK
  >;

   
  using FragmentB = typename IteratorB::Fragment;

   
  using TransformedFragmentB = FragmentB;

   
  using IteratorC = cutlass::gemm::warp::MmaSimtTileIterator<
    MatrixShape<Shape::kM, Shape::kN>,
    cutlass::gemm::Operand::kC,
    ElementC,
    LayoutC,
    Policy
  >;

   
  using FragmentC = typename ThreadMma::FragmentC;

public:

   
   
   

   
  CUTLASS_DEVICE
  MmaDepthwiseDirectConvSimt() {}

   
  CUTLASS_DEVICE
  void operator()(
    FragmentC &d, 
    FragmentA a, 
    FragmentB b, 
    FragmentC const &c, int group_idx = 0) const {

    ThreadMma mma;

    mma(d, a, b, c);
  }

   
  CUTLASS_DEVICE
  void transform(TransformedFragmentA &dst_A, TransformedFragmentB &dst_B,
                 FragmentA const &A, FragmentB const &B) const {
    dst_A = A;
    dst_B = B;
  }
};

 

}  
}  
}  
