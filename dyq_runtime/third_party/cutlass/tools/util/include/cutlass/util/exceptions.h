 

#pragma once

 

#include <cuda_runtime.h>
#include <iosfwd>
#include <stdexcept>

#include "cutlass/platform/platform.h"

namespace cutlass {

 
class cuda_exception : public std::exception {
 public:
   
  cuda_exception(const char* msg = "", cudaError_t err = cudaErrorUnknown) : msg(msg), err(err) {}

   
  cudaError_t cudaError() const { return err; }

 protected:
   
  const char* msg;

   
  cudaError_t err;
};

 
inline std::ostream& operator<<(std::ostream& out, cuda_exception const& e) {
  return out << e.what() << ": " << cudaGetErrorString(e.cudaError());
}

}   
