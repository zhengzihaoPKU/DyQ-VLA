 
 

#pragma once

 

 
#ifndef CUTLASS_DEBUG_TRACE_LEVEL
#define CUTLASS_DEBUG_TRACE_LEVEL 0
#endif

#if CUTLASS_DEBUG_TRACE_LEVEL
#include <iostream>
#include "cutlass/core_io.h"
#if defined(__CUDA_ARCH__)
#define CUTLASS_TRACE_HOST(x)
#else
#define CUTLASS_TRACE_HOST(x) { std::cout << __FILE__ << ":" << __LINE__ << "  " << x << std::endl; }
#endif
#else
#define CUTLASS_TRACE_HOST(x)
#endif

 

