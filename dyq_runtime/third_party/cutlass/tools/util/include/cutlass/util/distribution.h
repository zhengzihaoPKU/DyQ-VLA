 
#pragma once

 

#include <ostream>

namespace cutlass {

 

 
struct Distribution {
   
  enum Kind { Invalid, Uniform, Gaussian, Identity, Sequential, AllZeros, AllOnes };

   
  union {
     
    struct {
      double min;
      double max;
       
      double pnan;
    } uniform;

     
    struct {
      double mean;
      double stddev;
      double pnz;
      double pnzA;
      double pnzB;
      double pnzC;
    } gaussian;

     
    struct {
      double start;
      double delta;
    } sequential;
  };

   
  Kind kind;

   
  int int_scale;

   
   
   

  Distribution() : kind(Invalid), int_scale(0) {}

 
  Distribution &set_uniform(double _min, double _max, int _int_scale = 0, double _pnan = 0) {
    kind = Uniform;
    uniform.min = _min;
    uniform.max = _max;
    int_scale = _int_scale;
    uniform.pnan = _pnan;
    return *this;
  }

   
  Distribution &set_gaussian(double _mean, double _stddev, int _int_scale = 0, double _pnz = 1.0) {
    kind = Gaussian;
    gaussian.mean = _mean;
    gaussian.stddev = _stddev;
    gaussian.pnz = _pnz;
    gaussian.pnzA = _pnz;
    gaussian.pnzB = _pnz;
    gaussian.pnzC = _pnz;
    int_scale = _int_scale;
    return *this;
  }

   
  Distribution &set_identity() {
    kind = Identity;
    return *this;
  }

   
  Distribution &set_sequential(double start, double delta, int _int_scale = 0) {
    kind = Sequential;
    sequential.start = start;
    sequential.delta = delta;
    int_scale = _int_scale;
    return *this;
  }
};

}   

 

 
inline std::ostream &operator<<(std::ostream &out, cutlass::Distribution const &dist) {
  switch (dist.kind) {
    case cutlass::Distribution::Uniform:
      out << "uniform, min: " << dist.uniform.min << ", max: " << dist.uniform.max
          << ", pnan: " << dist.uniform.pnan;
      break;
    case cutlass::Distribution::Gaussian:
      out << "gaussian, mean: " << dist.gaussian.mean << ", stddev: " << dist.gaussian.stddev
          << ", pnzA: " << dist.gaussian.pnzA << ", pnzB: "
          << dist.gaussian.pnzB << ", pnzC: " << dist.gaussian.pnzC;
      break;
    case cutlass::Distribution::Identity:
      out << "identity";
      break;
    case cutlass::Distribution::Sequential:
      out << "sequential";
      break;
    default:
      out << "unknown";
  }

  out << ", int_scale: " << dist.int_scale;

  return out;
}

 
