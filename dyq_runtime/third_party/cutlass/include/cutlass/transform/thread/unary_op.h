 
#pragma once

#include "cutlass/cutlass.h"
#include "cutlass/complex.h"

namespace cutlass {
namespace transform {
namespace thread {

namespace UnaryTransform {
    struct Identity;     
    struct Conjugate;    
}

 
template<
    typename FragmentIn,  
    typename FragmentOut, 
    typename Transform>   
class UnaryOp
{
    public:
        CUTLASS_DEVICE
        static FragmentOut execute(FragmentIn &in)
        {
            static_assert(FragmentIn::kElements == FragmentOut::kElements, "Number of elements must match.");
            static_assert(platform::is_same<Transform, UnaryTransform::Identity>::value ||
                          platform::is_same<Transform, UnaryTransform::Conjugate>::value,
                          "Unary Operator not supported.");

            FragmentOut out;
            if (platform::is_same<Transform, UnaryTransform::Identity>::value )
            {
                CUTLASS_PRAGMA_UNROLL
                for (int i=0; i < FragmentIn::kElements; ++i){
                   out[i] = static_cast<typename FragmentOut::Element>(in[i]);
                }
            }
            else if (platform::is_same<Transform, UnaryTransform::Conjugate>::value )
            {
                for (int i=0; i < FragmentIn::kElements; ++i){
                   out[i] = conj(static_cast<typename FragmentOut::Element>(in[i]));
                }
            }
            return out;
        }
};

template<typename FragmentIn, typename Transform>
class UnaryOp<FragmentIn, FragmentIn, Transform>
{
    public:
        CUTLASS_DEVICE
        static FragmentIn execute(FragmentIn &in)
        {
            static_assert(platform::is_same<Transform, UnaryTransform::Identity>::value ||
                          platform::is_same<Transform, UnaryTransform::Conjugate>::value,
                          "Unary Operator not supported.");

            if (platform::is_same<Transform, UnaryTransform::Identity>::value )
            {
                return in;
            }
            else if (platform::is_same<Transform, UnaryTransform::Conjugate>::value )
            {
                for(int i=0; i < FragmentIn::kElements; ++i){
                   in[i] = conj(in[i]);
                }
            }
            return in;
        }
      };
    }
  }
}
