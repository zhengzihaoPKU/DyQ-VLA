 

#pragma once

#include "cutlass/cutlass.h"
#include "cutlass/numeric_types.h"
#include "cutlass/array.h"
#include "cutlass/functional.h"
#include "cutlass/numeric_conversion.h"
#include "cutlass/epilogue/thread/activation.h"
#include "cutlass/epilogue/thread/scale_type.h"

 

namespace cutlass {
namespace epilogue {
namespace thread {

 

 
 
 
 
template <
  typename ElementOutput_,                              
  int Count,                                            
  typename ElementAccumulator_ = ElementOutput_,        
  typename ElementCompute_ = ElementOutput_,            
  ScaleType::Kind Scale = ScaleType::Default,           
  FloatRoundStyle Round = FloatRoundStyle::round_to_nearest
>
class LinearCombinationLeakyRelu {
public:

  using ElementOutput = ElementOutput_;
  using ElementAccumulator = ElementAccumulator_;
  using ElementCompute = ElementCompute_;

  static int const kCount = Count;
  static const ScaleType::Kind kScale = Scale;

  using FragmentOutput = Array<ElementOutput, kCount>;
  using FragmentAccumulator = Array<ElementAccumulator, kCount>;
  using ComputeFragment = Array<ElementCompute, kCount>;
  using FragmentSource = Array<ElementOutput, kCount>;

  static FloatRoundStyle const kRound = Round;

   
  struct Params {

    ElementCompute alpha;                   
    ElementCompute beta_bias;               
    ElementCompute leaky_alpha;             
     
     
     

    CUTLASS_HOST_DEVICE
    Params(): 
      alpha(ElementCompute(1)), 
      beta_bias(ElementCompute(0)),
      leaky_alpha(ElementCompute(1)) 
       { }

    CUTLASS_HOST_DEVICE
    Params(
      ElementCompute alpha,
      ElementCompute beta_bias,
      ElementCompute leaky_alpha = ElementCompute(1)
    ): alpha(alpha), beta_bias(beta_bias), leaky_alpha(leaky_alpha) {

    }

  };

private:

   
   
   

  ElementCompute alpha_;
  ElementCompute beta_bias_;
  ElementCompute leaky_alpha_recip_;

public:

   
  CUTLASS_HOST_DEVICE
  LinearCombinationLeakyRelu(Params const &params) {
    alpha_ = (params.alpha);
    beta_bias_ = (params.beta_bias);
    leaky_alpha_recip_ = (ElementCompute(params.leaky_alpha));    
  }

   
  CUTLASS_HOST_DEVICE
  bool is_source_needed() const {
    if (Scale == ScaleType::NoBetaScaling) return true;

    if (Scale == ScaleType::OnlyAlphaScaling) return false;

    if (Scale == ScaleType::Nothing) return false;

    return beta_bias_ != ElementCompute(0);
  }

   
  CUTLASS_HOST_DEVICE
  void set_k_partition(int k_partition) {
    if (k_partition) {
      beta_bias_ = ElementCompute(1);
    }
  }
  CUTLASS_HOST_DEVICE
  void set_k_partition(int k_partition, int k_partition_count) {
    if (k_partition) {
      beta_bias_ = ElementCompute(1);
    }
  }
  
   
  CUTLASS_HOST_DEVICE
  FragmentOutput operator()(
    FragmentAccumulator const &accumulator, 
    FragmentOutput const &source) const {

     
    NumericArrayConverter<ElementCompute, ElementOutput, kCount, Round> source_converter;
    NumericArrayConverter<ElementCompute, ElementAccumulator, kCount, Round> accumulator_converter;

    ComputeFragment converted_source = source_converter(source);
    ComputeFragment converted_accumulator = accumulator_converter(accumulator);

     
    ComputeFragment intermediate;

    multiplies<ComputeFragment> mul_add_source;
    multiply_add<ComputeFragment> mul_add_accumulator;

    LeakyReLU<ComputeFragment> leakyrelu;

    if (Scale == ScaleType::NoBetaScaling) {
      intermediate = converted_source;
      intermediate = mul_add_accumulator(alpha_, converted_accumulator, intermediate);     
    }  else if (Scale == ScaleType::Nothing) {
      intermediate = converted_accumulator;
    } else {
      intermediate = mul_add_source(beta_bias_, converted_source);                         
      intermediate = mul_add_accumulator(alpha_, converted_accumulator, intermediate);     
    }
     
    intermediate = leakyrelu(intermediate, leaky_alpha_recip_);

     
    NumericArrayConverter<ElementOutput, ElementCompute, kCount, Round> destination_converter;

    return destination_converter(intermediate);
  }

   
  CUTLASS_HOST_DEVICE
  FragmentOutput operator()(
    FragmentAccumulator const &accumulator) const {

     
    NumericArrayConverter<ElementCompute, ElementAccumulator, kCount, Round> accumulator_converter;
    
    ComputeFragment converted_accumulator = accumulator_converter(accumulator);
    
     
    ComputeFragment intermediate;

    multiplies<ComputeFragment> mul_accumulator;
    LeakyReLU<ComputeFragment> leakyrelu;
     
    if (Scale == ScaleType::Nothing) {
      intermediate = converted_accumulator;
    } else {
      intermediate = mul_accumulator(alpha_, converted_accumulator);     
    }
    
     
    intermediate = leakyrelu(intermediate, leaky_alpha_recip_);
    
    
     
    NumericArrayConverter<ElementOutput, ElementCompute, kCount, Round> destination_converter;

    return destination_converter(intermediate);
  }
};

 

}  
}  
}  

 
