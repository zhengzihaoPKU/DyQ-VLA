 

 

#pragma once

#include "cutlass/cutlass.h"
#include "cutlass/numeric_types.h"
#include "cutlass/array.h"
#include "cutlass/functional.h"
#include "cutlass/numeric_conversion.h"
#include "cutlass/epilogue/thread/scale_type.h"
#include "cutlass/epilogue/thread/linear_combination_generic.h"

 

namespace cutlass {
namespace epilogue {
namespace thread {

 

 
 
 
 
 
template <
  template<typename T> class ActivationFunctor,
  typename ElementOutput_,                              
  typename ElementAuxOutput_,                           
  int Count,                                            
                                                        
                                                        
  typename ElementAccumulator_ = ElementOutput_,        
  typename ElementCompute_ = ElementOutput_,            
  ScaleType::Kind Scale = ScaleType::Default,           
  FloatRoundStyle Round = FloatRoundStyle::round_to_nearest,
  bool IsHeavy = false
>
class LinearCombinationGenericWithScalingAndAbsMax {
public:

  using ElementOutput = ElementOutput_;
  using ElementAuxOutput = ElementAuxOutput_;
  using ElementAccumulator = ElementAccumulator_;
  using ElementCompute = ElementCompute_;
  using ElementScalingFactor = ElementAccumulator_;

   
  using ElementAbsmax = float;

  static bool const kIsScalingAndAmaxAuxOutputNeeded = (platform::is_same<ElementAuxOutput, cutlass::float_e4m3_t>::value ||
                                                        platform::is_same<ElementAuxOutput, cutlass::float_e5m2_t>::value);
  static bool const kIsScalingAndAmaxOutputNeeded    = (platform::is_same<ElementOutput, cutlass::float_e4m3_t>::value ||
                                                        platform::is_same<ElementOutput, cutlass::float_e5m2_t>::value);

  static bool const kIsHeavy = IsHeavy;
  static int const kCount = Count;
  static const ScaleType::Kind kScale = Scale;

  using FragmentOutput = Array<ElementOutput, kCount>;
  using FragmentAuxOutput = Array<ElementAuxOutput, kCount>;
  using FragmentAccumulator = Array<ElementAccumulator, kCount>;
  using FragmentCompute = Array<ElementCompute, kCount>;

  static FloatRoundStyle const kRound = Round;

   
  struct Params {
    struct ActivationParams
      : LinearCombinationGenericParams<ElementCompute>,
        GenericActivationTraits<ActivationFunctor<ElementCompute>>::Arguments {
      using LinearCombinationGenericParams<ElementCompute>::LinearCombinationGenericParams;
    };

    ActivationParams activation;
    ElementScalingFactor const* scale_a_ptr = nullptr;    
    ElementScalingFactor const* scale_b_ptr = nullptr;    
    ElementScalingFactor const* scale_c_ptr = nullptr;    
    ElementScalingFactor const* scale_d_ptr = nullptr;    
    ElementScalingFactor const* scale_aux_ptr = nullptr;  

    ElementAbsmax * abs_max_aux_ptr = nullptr;       
    ElementAbsmax * abs_max_D_ptr   = nullptr;       

    CUTLASS_HOST_DEVICE
    Params() :
      scale_a_ptr(nullptr),
      scale_b_ptr(nullptr),
      scale_c_ptr(nullptr),
      scale_d_ptr(nullptr),
      scale_aux_ptr(nullptr),
      abs_max_aux_ptr(nullptr),
      abs_max_D_ptr(nullptr) {}

    CUTLASS_HOST_DEVICE
    Params(ActivationParams activation_params,
           ElementScalingFactor const* scale_a_ptr,
           ElementScalingFactor const* scale_b_ptr,
           ElementScalingFactor const* scale_c_ptr,
           ElementScalingFactor const* scale_d_ptr,
           ElementScalingFactor const* scale_aux_ptr,
           ElementAbsmax * abs_max_aux_ptr,
           ElementAbsmax * abs_max_D_ptr) :
           activation(activation_params),
           scale_a_ptr(scale_a_ptr),
           scale_b_ptr(scale_b_ptr),
           scale_c_ptr(scale_c_ptr),
           scale_d_ptr(scale_d_ptr),
           scale_aux_ptr(scale_aux_ptr),
           abs_max_aux_ptr(abs_max_aux_ptr),
           abs_max_D_ptr(abs_max_D_ptr) {}
  };

private:

   
   
   

  Params params_;
  bool skip_elementwise_;

   
  ElementCompute scale_d_;
  ElementCompute scale_aux_;

public:

   
  CUTLASS_HOST_DEVICE
  LinearCombinationGenericWithScalingAndAbsMax(Params const &params) :
    params_(params),
    skip_elementwise_(false),
    scale_d_(ElementCompute(params.scale_d_ptr ? *(params.scale_d_ptr) : ElementScalingFactor(1))),
    scale_aux_(ElementCompute(params.scale_aux_ptr ? *(params.scale_aux_ptr) : ElementScalingFactor(1)))
  {
    params_.activation.alpha = (params.activation.alpha_ptr ? *params.activation.alpha_ptr : params.activation.alpha);
    params_.activation.beta = (params.activation.beta_ptr ? *params.activation.beta_ptr : params.activation.beta);
    auto scale_a =
        ElementCompute(params.scale_a_ptr ? *(params.scale_a_ptr) : ElementScalingFactor(1));
    auto scale_b =
        ElementCompute(params.scale_b_ptr ? *(params.scale_b_ptr) : ElementScalingFactor(1));
    auto scale_c =
        ElementCompute(params.scale_c_ptr ? *(params.scale_c_ptr) : ElementScalingFactor(1));

    multiplies<ElementCompute> multiply;
    params_.activation.alpha = multiply(params.activation.alpha, multiply(scale_a, scale_b));
    params_.activation.beta = multiply(params.activation.beta, scale_c);
  }

   
  CUTLASS_HOST_DEVICE
  bool is_source_needed() const {
    if (Scale == ScaleType::NoBetaScaling) return true;

    if (Scale == ScaleType::OnlyAlphaScaling) return false;

    if (Scale == ScaleType::Nothing) return false;

    return params_.activation.beta != ElementCompute(0);
  }

   
  CUTLASS_HOST_DEVICE
  void set_k_partition(int k_partition, int k_partition_count) {
    if (k_partition) {
      params_.activation.beta = ElementCompute(1);
    }

     
     
    if (k_partition != k_partition_count - 1) {
      skip_elementwise_ = true;
      scale_d_ = ElementCompute(1.);
      scale_aux_ = ElementCompute(1.);
    }
  }

   
   
   
  CUTLASS_HOST_DEVICE
  void operator()(
    FragmentCompute& output,
    FragmentCompute& aux_output,
    FragmentAccumulator const &accumulator,
    FragmentCompute const& bias,
    FragmentOutput const &source) {

     
    NumericArrayConverter<ElementCompute, ElementOutput, kCount, Round> source_converter;
    NumericArrayConverter<ElementCompute, ElementAccumulator, kCount, Round> accumulator_converter;

    FragmentCompute converted_source = source_converter(source);
    FragmentCompute converted_accumulator = accumulator_converter(accumulator);

     

    FragmentCompute intermediate;

    multiplies<FragmentCompute> multiply;
    plus<FragmentCompute> add;
    multiply_add<FragmentCompute> mul_add_accumulator;
    ActivationFunctor<FragmentCompute> activation;

    if (Scale == ScaleType::NoBetaScaling) {
      intermediate = converted_source;
      intermediate = mul_add_accumulator(params_.activation.alpha, converted_accumulator, intermediate);
    }  else if (Scale == ScaleType::Nothing) {
      intermediate = converted_accumulator;
    } else {
      intermediate = multiply(params_.activation.beta, converted_source);
      intermediate = mul_add_accumulator(params_.activation.alpha, converted_accumulator, intermediate);
    }

    intermediate = add(intermediate, bias);

    aux_output = intermediate;
    if constexpr (GenericActivationTraits<ActivationFunctor<ElementCompute>>::IsArgumentsNeeded) {
      output = skip_elementwise_ ? intermediate : activation(intermediate, params_.activation);
    } else {
      output = skip_elementwise_ ? intermediate : activation(intermediate);
    }
  }

   
   
   
  CUTLASS_DEVICE
  void operator()(
    FragmentCompute& output,
    FragmentCompute& aux_output,
    FragmentAccumulator const &accumulator,
    FragmentCompute const& bias) {

     
    NumericArrayConverter<ElementCompute, ElementAccumulator, kCount, Round> accumulator_converter;

    FragmentCompute converted_accumulator = accumulator_converter(accumulator);

     

    FragmentCompute intermediate;

    multiplies<FragmentCompute> multiply;
    plus<FragmentCompute> add;
    ActivationFunctor<FragmentCompute> activation;

    if (Scale == ScaleType::Nothing) {
      intermediate = converted_accumulator;
    } else {
      intermediate = multiply(params_.activation.alpha, converted_accumulator);
    }

    intermediate = add(intermediate, bias);

    aux_output = intermediate;
    if constexpr (GenericActivationTraits<ActivationFunctor<FragmentCompute>>::IsArgumentsNeeded) {
      output = skip_elementwise_ ? intermediate : activation(intermediate, params_.activation);
    } else {
      output = skip_elementwise_ ? intermediate : activation(intermediate);
    }
  }

  CUTLASS_HOST_DEVICE
  ElementAbsmax* get_ptr_output_abs_max() const {
    return params_.abs_max_D_ptr;
  }

  CUTLASS_HOST_DEVICE
  ElementAbsmax* get_ptr_aux_output_abs_max() const {
    return params_.abs_max_aux_ptr;
  }

  CUTLASS_HOST_DEVICE
  ElementCompute get_scale_d() const {
    return scale_d_;
  }

  CUTLASS_HOST_DEVICE
  ElementCompute get_scale_aux() const {
    return scale_aux_;
  }
};

 

}  
}  
}  
