 
 

#pragma once

#include "cutlass/array.h"
#include "cutlass/numeric_types.h"
#include "cutlass/functional.h"

#include "cutlass/gemm/gemm.h"
#include "cutlass/arch/arch.h"

 

namespace cutlass {
namespace arch {

 

 
struct OpMultiplyAdd {};

 

 
struct OpMultiplyAddSaturate {};

 

 
struct OpMultiplyAddFastBF16 {};

 

 
struct OpMultiplyAddFastF16 {};

 

 
 
struct OpMultiplyAddMixedInputUpcast {};

 
 
 
 
struct OpMultiplyAddFastF32 {};

 
 
 
 
struct OpMultiplyAddComplexFastF32 {};

 

 
 
struct OpMultiplyAddFastAccum;

 

 
struct OpMultiplyAddComplex {};

 

 
struct OpMultiplyAddGaussianComplex {};

 

 
struct OpXorPopc {};

 

 
struct OpAndPopc {};

 

 
struct OpClassSimt {};

 

 
struct OpClassTensorOp {};

 
 
struct OpClassWmmaTensorOp {};

 

 
struct OpClassSparseTensorOp {};


 
struct OpClassBlockScaledTensorOp {};

 
struct OpClassBlockScaledSparseTensorOp {};

 

 
template <
   
  typename Shape_,
   
  int kThreads_,
   
  typename ElementA,
   
  typename LayoutA,
   
  typename ElementB,
   
  typename LayoutB,
   
  typename ElementC,
   
  typename LayoutC,
   
  typename Operator
>
struct Mma;

 

 
template <
   
  typename ElementA,
   
  typename LayoutA,
   
  typename ElementB,
   
  typename LayoutB,
   
  typename ElementC_,
   
  typename LayoutC,
   
  typename Operator_
>
struct Mma<gemm::GemmShape<1, 1, 1>, 1, ElementA, LayoutA, ElementB, LayoutB, ElementC_, LayoutC, Operator_> {

  using Shape = gemm::GemmShape<1, 1, 1>;
  using Operator = Operator_;
  using ElementC = ElementC_;

  CUTLASS_HOST_DEVICE
  void operator()(
    Array<ElementC, 1> &d,
    Array<ElementA, 1> const &a,
    Array<ElementB, 1> const &b,
    Array<ElementC, 1> const &c
  ) {

    multiply_add<ElementA, ElementB, ElementC> op;

    d[0] = op(a[0], b[0], c[0]);
  }
};

 

 

 
struct SPFormatType {
  enum Kind {
    Thread
  };
};

 

 
template <
   
  typename Shape_,
   
  int kThreads_,
   
  typename ElementA,
   
  typename LayoutA,
   
  typename ElementB,
   
  typename LayoutB,
   
  typename ElementC,
   
  typename LayoutC,
   
  typename Operator,
   
  SPFormatType::Kind SPFormat = SPFormatType::Thread
>
struct SparseMma;

}  
}  

 

 
 
 

#include "cutlass/arch/mma_sm50.h"
#include "cutlass/arch/mma_sm60.h"
#include "cutlass/arch/mma_sm61.h"
#include "cutlass/arch/mma_sm70.h"
#include "cutlass/arch/mma_sm75.h"
#include "cutlass/arch/mma_sm80.h"
#include "cutlass/arch/mma_sparse_sm80.h"
#include "cutlass/arch/mma_sm89.h"
#include "cutlass/arch/mma_sparse_sm89.h"
#include "cutlass/arch/mma_sm90.h"
 

namespace cutlass {
namespace arch {
namespace detail {
 
template <typename Operator>
struct UseStagedAccumulation {
  static bool const value = platform::is_same<typename Operator::MathOperator, OpMultiplyAddFastF32>::value ||
                            platform::is_same<typename Operator::MathOperator, OpMultiplyAddComplexFastF32>::value ||
                            is_sm89_staged_policy_v<Operator>;
};
}  
}  
}  

 
