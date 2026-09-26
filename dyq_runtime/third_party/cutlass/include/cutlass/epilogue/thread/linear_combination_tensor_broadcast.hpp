 

 

#pragma once

#include "cutlass/cutlass.h"
#include "cutlass/array.h"
#include "cutlass/functional.h"
#include "cutlass/numeric_conversion.h"
#include "cutlass/numeric_types.h"
#include "cutlass/epilogue/thread/activation.h"
#include "cutlass/epilogue/thread/detail.hpp"
#include "cutlass/epilogue/thread/scale_type.h"

 

namespace cutlass {
namespace epilogue {
namespace thread {

namespace detail {

 
 
 
template <class BinaryOp, class ElementCompute, ScaleType::Kind Scale>
CUTLASS_HOST_DEVICE
bool is_binary_op_source_needed(ElementCompute scale) {
  if constexpr (cute::is_same_v<BinaryOp, NoOp<ElementCompute>>) {
    return false;
  }
  else if constexpr (cute::is_same_v<BinaryOp, plus<ElementCompute>> || cute::is_same_v<BinaryOp, minus<ElementCompute>>) {
     
    if constexpr (Scale == ScaleType::NoBetaScaling) return true;

    if constexpr (Scale == ScaleType::OnlyAlphaScaling) return false;

    if constexpr (Scale == ScaleType::Nothing) return false;

    return scale != ElementCompute(0);
  }

  return true;
}

}  

 

 
template <
  class ElementOutput_,
  class ElementAccumulator_ = ElementOutput_,
  class ElementCompute_ = ElementOutput_,
  class ElementBias_ = ElementCompute_,
  template <class T> class ActivationFunctor_ = Identity,
  template <class T> class BinaryOp0_ = plus,
  template <class T> class BinaryOp1_ = detail::NoOp,
  template <class T> class UnaryOp_ = Identity,
  ScaleType::Kind Scale = ScaleType::Default,
  FloatRoundStyle Round = FloatRoundStyle::round_to_nearest,
  class ElementSource_ = ElementOutput_
>
class LinearCombinationTensorBroadcast {
public:

  using ElementOutput = ElementOutput_;
  using ElementAccumulator = ElementAccumulator_;
  using ElementCompute = ElementCompute_;
  using ElementScalar = ElementCompute;
  using ElementBias = ElementBias_;
  using ElementC = ElementSource_;
  using ElementD = ElementOutput_;
  using ElementScalingFactor = ElementAccumulator_;

  using UnaryOp = UnaryOp_<ElementCompute>;
  using BinaryOp0 = BinaryOp0_<ElementCompute>;
  using BinaryOp1 = BinaryOp1_<ElementCompute>;
  using ActivationFunctor = ActivationFunctor_<ElementCompute>;

  static constexpr int kCount = 1;
  static constexpr ScaleType::Kind kScale = Scale;

  using FragmentOutput = Array<ElementOutput, kCount>;
  using FragmentAccumulator = Array<ElementAccumulator, kCount>;
  using ComputeFragment = Array<ElementCompute, kCount>;
  using FragmentBias = Array<ElementBias, kCount>;

  static constexpr FloatRoundStyle kRound = Round;
  using NoOpType = detail::NoOp<ElementCompute>;
  static constexpr bool IsBinaryOp0Enabled = !cute::is_same_v<BinaryOp0, NoOpType>;
  static constexpr bool IsBinaryOp1Enabled = !cute::is_same_v<BinaryOp1, NoOpType>;
  static constexpr bool IsUnaryOpEnabled = !cute::is_same_v<UnaryOp, NoOpType> && !cute::is_same_v<UnaryOp, Identity<ElementCompute>>;

   
  struct Params {

    ElementCompute alpha{};                           
    ElementCompute beta{};                            
    ElementCompute const* alpha_ptr = nullptr;        
    ElementCompute const* beta_ptr = nullptr;         

     
     
     
    Params() = default;

    CUTLASS_HOST_DEVICE
    Params(ElementCompute const* alpha_ptr, ElementCompute const* beta_ptr)
        : alpha_ptr(alpha_ptr),
          beta_ptr(beta_ptr) {}

    CUTLASS_HOST_DEVICE
    Params(ElementCompute const* alpha_ptr)
        : alpha_ptr(alpha_ptr) {}

    CUTLASS_HOST_DEVICE
    Params(ElementCompute alpha,
           ElementCompute beta)
        : alpha(alpha),
          beta(beta) {}
  };

private:
   
   
   

  ElementCompute alpha_;
  ElementCompute beta_;

public:

   
  CUTLASS_HOST_DEVICE
  LinearCombinationTensorBroadcast(Params const& params)
      : alpha_(params.alpha_ptr ? *params.alpha_ptr : params.alpha),
        beta_(params.beta_ptr ? *params.beta_ptr : params.beta) {}

   
  CUTLASS_HOST_DEVICE
  bool is_source0_needed() const {
    return detail::is_binary_op_source_needed<BinaryOp0, ElementCompute, Scale>(beta_);
  }

   
  CUTLASS_HOST_DEVICE
  bool is_source1_needed() const {
    return detail::is_binary_op_source_needed<BinaryOp1, ElementCompute, Scale>(beta_);
  }

   
   
   
  CUTLASS_HOST_DEVICE
  ElementD operator()(ElementAccumulator const accumulator, ElementC const source0, ElementC source1, ElementBias const bias) {
     
    NumericConverter<ElementCompute, ElementAccumulator, Round> accumulator_converter;
    NumericConverter<ElementCompute, ElementBias, Round> bias_converter;
    NumericConverter<ElementCompute, ElementC, Round> source_converter;
    NumericConverter<ElementD, ElementCompute, Round> destination_converter;

    ActivationFunctor act;
    multiplies<ElementCompute> mul;
    multiply_add<ElementCompute> madd;

    ElementCompute intermediate = accumulator_converter(accumulator);
    intermediate = madd(alpha_, intermediate, bias_converter(bias));
    intermediate = act(intermediate);

     
    if constexpr (IsBinaryOp0Enabled) {
      BinaryOp0 bin0;
      ElementCompute converted_source = source_converter(source0);
      intermediate = bin0(intermediate, mul(beta_, converted_source));
    }

     
    if constexpr (IsBinaryOp1Enabled) {
      BinaryOp1 bin1;
      ElementCompute converted_source = source_converter(source1);
      intermediate = bin1(intermediate, mul(beta_, converted_source));
    }

     
    if constexpr (IsUnaryOpEnabled) {
      UnaryOp unary;
      intermediate = unary(intermediate);
    }

    return destination_converter(intermediate);
  }
};

 

}  
}  
}  

 
