 
 

#pragma once

#include "cutlass/cutlass.h"

 

namespace cutlass {
namespace epilogue {
namespace thread {

 

 
 
 
 
struct ScaleType {
  enum Kind {
    Default,                            
    NoBetaScaling,                      
    OnlyAlphaScaling,                   
    PerChannelScaling,                  
    OnlyAlphaPerChannelScaling,         
    Nothing                             
  };
};

 

}  
}  
}  
