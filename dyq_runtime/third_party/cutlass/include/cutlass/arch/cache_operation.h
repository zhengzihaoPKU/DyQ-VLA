 
 
#pragma once

#include "cutlass/cutlass.h"

namespace cutlass {
namespace arch {

 

 
struct CacheOperation {
  enum Kind {
     
    Always,
     
    Global,
     
    Streaming,
     
    LastUse,
     
    Volatile,
     
    WriteBack,
     
    WriteThrough
  };
};

 

}   
}   
