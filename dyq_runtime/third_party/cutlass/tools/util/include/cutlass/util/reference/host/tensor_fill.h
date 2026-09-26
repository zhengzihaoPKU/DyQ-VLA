 
 

#pragma once

 
#include <utility>
#include <cstdlib>
#include <cmath>
#include <random>
#include <stdexcept>

 
#include "cutlass/cutlass.h"
#include "cutlass/complex.h"
#include "cutlass/quaternion.h"
#include "cutlass/array.h"
#include "cutlass/numeric_types.h"
#include "cutlass/subbyte_reference.h"
#include "cutlass/tensor_view.h"
#include "cutlass/tensor_view_planar_complex.h"
#include "cutlass/blas3.h"

#include "cutlass/util/distribution.h"
#include "tensor_foreach.h"

 

namespace cutlass {
namespace reference {
namespace host {

 
 

namespace detail {

template <
  typename Element,                
  typename Layout>                 
struct TensorFillFunc {

  using TensorView = TensorView<Element, Layout>;

   
   
   

  TensorView view;
  Element value;

   
   
   

  TensorFillFunc(
    TensorView const &view_ = TensorView(), 
    Element value_ = Element(0)
  ): view(view_), value(value_) { }

  void operator()(Coord<Layout::kRank> const & coord) const {
    view.at(coord) = value;
  }
};

 
struct BoxMullerFunc {

  BoxMullerFunc() {}

  void operator()(
    double* rnd,                      
    double  mean = 0,                 
    double  stddev = 1,               
    double  pi = std::acos(-1)) const {

    double u1 = double(std::rand()) / double(RAND_MAX);
    double u2 = double(std::rand()) / double(RAND_MAX);
    rnd[0] = std::sqrt(-2 * std::log(u1)) * std::cos(2 * pi * u2);
    rnd[1] = std::sqrt(-2 * std::log(u1)) * std::sin(2 * pi * u2);
    rnd[0] = mean + stddev * rnd[0];
    rnd[1] = mean + stddev * rnd[1];
  }
};
}  

 

 
template <
  typename Element,                
  typename Layout>                 
void TensorFill(
  TensorView<Element, Layout> dst,     
  Element val = Element(0)) {                

  detail::TensorFillFunc<Element, Layout> func(dst, val);

  TensorForEach(
    dst.extent(),
    func
  );
}

 
template <
  typename Element,                                                    
  typename Layout>                                                     
void TensorFill(
  TensorViewPlanarComplex<Element, Layout> dst,                        
  cutlass::complex<Element> val = cutlass::complex<Element>(0)) {      

  TensorFill(dst.view_real(), val.real());
  TensorFill(dst.view_imag(), val.imag());
}

 
 

namespace detail {

template <typename Element>
struct RandomGaussianFunc {

  uint64_t seed;
  double mean;
  double stddev;
  int int_scale;
  double pi;
  double pnz;
  bool exclude_zero;

   
   
   
  RandomGaussianFunc(
    uint64_t seed_ = 0, 
    double mean_ = 0, 
    double stddev_ = 1,
    int int_scale_ = -1,
    double pnz_ = 1.0,
    bool exclude_zero_ = false
  ):
    seed(seed_), mean(mean_), stddev(stddev_), int_scale(int_scale_), pi(std::acos(-1)), pnz(pnz_), exclude_zero(exclude_zero_) {
      std::srand((unsigned)seed);
  }

   
  Element operator()() const {

     
    double u1 = double(std::rand()) / double(RAND_MAX);
    double u2 = double(std::rand()) / double(RAND_MAX);

     
    double rnd = std::sqrt(-2 * std::log(u1)) * std::cos(2 * pi * u2);
    rnd = mean + stddev * rnd;

     
    Element result;

     
    std::random_device rnd_device;
    std::mt19937 bernoulli_rnd(rnd_device());
    std::bernoulli_distribution bernoulli_dist(pnz);
    bool bernoulli_result = bernoulli_dist(bernoulli_rnd);

     
    if (bernoulli_result) {
      if (int_scale >= 0) {
        rnd = double(std::llround(rnd * double(1 << int_scale))) / double(1 << int_scale);
        result = static_cast<Element>(rnd);
      }
      else {
        result = static_cast<Element>(rnd);
      }
    }
    else {
      result = static_cast<Element>(0);
    }

     
    if (exclude_zero && result == Element(0)) {
      if (rnd > 0) {
        rnd += 1;
      } else {
        rnd -= 1;
      }
      result = Element(rnd);
    }    

    return result;
  }
};

 
template <typename Element>
struct RandomGaussianFunc<complex<Element> > {

  uint64_t seed;
  double mean;
  double stddev;
  int int_scale;
  double pi;
  double pnz;
  bool exclude_zero;

   
   
   
  RandomGaussianFunc(
    uint64_t seed_ = 0, 
    double mean_ = 0, 
    double stddev_ = 1,
    int int_scale_ = -1,
    double pnz_ = 1.0,
    bool exclude_zero_ = false
  ):
    seed(seed_), mean(mean_), stddev(stddev_), int_scale(int_scale_), pi(std::acos(-1)), pnz(pnz_), exclude_zero(exclude_zero_) {
      std::srand((unsigned)seed);
  }

   
  complex<Element> operator()() const {

    Element reals[2];

    double rnd[2];
    detail::BoxMullerFunc func;
    func(rnd, mean, stddev, pi);

     
    std::random_device rnd_device;
    std::mt19937 bernoulli_rnd(rnd_device());
    std::bernoulli_distribution bernoulli_dist(pnz);
    bool bernoulli_result = bernoulli_dist(bernoulli_rnd);

     
    if (bernoulli_result) {
      if (int_scale >= 0) {
        rnd[0] = double(std::llround(rnd[0] * double(1 << int_scale)));
        rnd[1] = double(std::llround(rnd[1] * double(1 << int_scale)));
        reals[0] = from_real<Element>(rnd[0] / double(1 << int_scale));
        reals[1] = from_real<Element>(rnd[1] / double(1 << int_scale));
      }
      else {
        reals[0] = from_real<Element>(rnd[0]);
        reals[1] = from_real<Element>(rnd[1]);
      }
    }
    else {
      reals[0] = from_real<Element>(0);
      reals[1] = from_real<Element>(0);
    }

     
    if (exclude_zero &&
        reals[0] == from_real<Element>(0.0) &&
        reals[1] == from_real<Element>(0.0)) {

      if (rnd[0] > 0.0) {
        rnd[0] += 1.0;
      } else {
        rnd[0] -= 1.0;
      }
      reals[0] = from_real<Element>(rnd[0]);
    }

    return complex<Element>(reals[0], reals[1]);
  }
};

 
template <typename Element>
struct RandomGaussianFunc<Quaternion<Element> > {

  uint64_t seed;
  double mean;
  double stddev;
  int int_scale;
  double pi;
  double pnz;
  bool exclude_zero;

   
   
   
  RandomGaussianFunc(
    uint64_t seed_ = 0,
    double mean_ = 0,
    double stddev_ = 1,
    int int_scale_ = -1,
    double pnz_ = 1.0,
    bool exclude_zero_ = false
  ):
    seed(seed_), mean(mean_), stddev(stddev_), int_scale(int_scale_), pi(std::acos(-1)), pnz(pnz_), exclude_zero(exclude_zero_) {
      std::srand((unsigned)seed);
  }

   
  Quaternion<Element> operator()() const {

    Element reals[4];

    double rnd1[2];
    double rnd2[2];
    detail::BoxMullerFunc func;
    func(rnd1, mean, stddev, pi);
    func(rnd2, mean, stddev, pi);

     
    std::random_device rnd_device;
    std::mt19937 bernoulli_rnd(rnd_device());
    std::bernoulli_distribution bernoulli_dist(pnz);
    bool bernoulli_result = bernoulli_dist(bernoulli_rnd);

     
    if (bernoulli_result) {
      if (int_scale >= 0) {
        rnd1[0] = double(std::llround(rnd1[0] * double(1 << int_scale)));
        rnd1[1] = double(std::llround(rnd1[1] * double(1 << int_scale)));
        rnd2[0] = double(std::llround(rnd2[0] * double(1 << int_scale)));
        rnd2[1] = double(std::llround(rnd2[1] * double(1 << int_scale)));

        reals[0] = from_real<Element>(rnd1[0] / double(1 << int_scale));
        reals[1] = from_real<Element>(rnd1[1] / double(1 << int_scale));
        reals[2] = from_real<Element>(rnd2[0] / double(1 << int_scale));
        reals[3] = from_real<Element>(rnd2[1] / double(1 << int_scale));
      }
      else {
        reals[0] = from_real<Element>(rnd1[0]);
        reals[1] = from_real<Element>(rnd1[1]);
        reals[2] = from_real<Element>(rnd2[0]);
        reals[3] = from_real<Element>(rnd2[1]);
      }
    }
    else {
      reals[0] = from_real<Element>(0);
      reals[1] = from_real<Element>(0);
      reals[2] = from_real<Element>(0);
      reals[3] = from_real<Element>(0);
    }

     
    if (exclude_zero &&
        reals[0] == from_real<Element>(0) &&
        reals[1] == from_real<Element>(0) &&
        reals[2] == from_real<Element>(0) &&
        reals[3] == from_real<Element>(0)) {

      if (rnd1[0] > 0.0) {
        rnd1[0] += 1.0;
      } else {
        rnd1[0] -= 1.0;
      }
      reals[0] = from_real<Element>(rnd1[0]);
    }

    return Quaternion<Element>(reals[0], reals[1], reals[2], reals[3]);
  }
};

 
template <
  typename Element,                
  typename Layout>                 
struct TensorFillGaussianFunc {

  using TensorView = TensorView<Element, Layout>;

   
   
   

  TensorView view;
  RandomGaussianFunc<Element> func;

   
   
   

   
  TensorFillGaussianFunc(
    TensorView view_ = TensorView(),
    RandomGaussianFunc<Element> func_ = RandomGaussianFunc<Element>()
  ):
    view(view_), func(func_) {

  }

   
  void operator()(Coord<Layout::kRank> const &coord) const {
    view.at(coord) = func();
  }
};

 
template <
  typename Element,                
  typename Layout>                 
struct TensorFillSymmetricGaussianFunc {

  using TensorView = TensorView<Element, Layout>;

   
   
   

  TensorView view;
  RandomGaussianFunc<Element> func;
  cutlass::FillMode fill_mode;

   
   
   

   
  TensorFillSymmetricGaussianFunc(
    TensorView view_ = TensorView(),
    RandomGaussianFunc<Element> func_ = RandomGaussianFunc<Element>(),
    cutlass::FillMode fill_mode_ = cutlass::FillMode::kInvalid
  ):
    view(view_), func(func_), fill_mode(fill_mode_) {

  }

   
  void operator()(Coord<Layout::kRank> const &coord) const {
     
    if (Layout::kRank == 2 && 
        fill_mode == cutlass::FillMode::kLower &&
        coord[0] >= coord[1]) {
      view.at(coord) = func();
    } else if (Layout::kRank == 2 && 
        fill_mode == cutlass::FillMode::kUpper &&
        coord[0] <= coord[1]) {
      view.at(coord) = func();
    }
  }
};

}  

 

 
template <
  typename Element,                
  typename Layout>                 
void TensorFillRandomGaussian(
  TensorView<Element, Layout> dst,         
  uint64_t seed,                           
  double mean = 0,                         
  double stddev = 1,                       
  int bits = -1,                           
  double pnz = 1.0,                      
                                           
  bool exclude_zero = false) {             
  
  detail::RandomGaussianFunc<Element> random_func(seed, mean, stddev, bits, pnz, exclude_zero);

  detail::TensorFillGaussianFunc<Element, Layout> func(
    dst,
    random_func
  );

  TensorForEach(
    dst.extent(),
    func
  );
}

 
template <
  typename Element,                
  typename Layout>                 
void TensorFillRandomGaussian(
  TensorViewPlanarComplex<Element, Layout> dst,          
  uint64_t seed,                                         
  double mean = 0,                                       
  double stddev = 1,                                     
  int bits = -1,                                         
  double pnz = 1.0,                                    
                                                         
  bool exclude_zero = false) {                           
  
  TensorFillRandomGaussian(dst.view_real(), seed, mean, stddev, bits, pnz);
  TensorFillRandomGaussian(dst.view_imag(), ~seed, mean, stddev, bits, pnz);
}

 
 
template <
  typename Element,                
  typename Layout>                 
void TensorFillSymmetricRandomGaussian(
  TensorView<Element, Layout> dst,         
  uint64_t seed,                           
  cutlass::FillMode fill_mode,             
  double mean = 0,                         
  double stddev = 1,                       
  int bits = -1,                           
  double pnz = 1.0) {                    
                                           

  detail::RandomGaussianFunc<Element> random_func(seed, mean, stddev, bits, pnz);

  detail::TensorFillSymmetricGaussianFunc<Element, Layout> func(
    dst,
    random_func,
    fill_mode
  );

  TensorForEach(
    dst.extent(),
    func
  );
}

 

 
template <
  typename Element                         
>
void BlockFillRandomGaussian(
  Element *ptr,                            
  size_t capacity,                         
  uint64_t seed,                           
  double mean = 0,                         
  double stddev = 1,                       
  int bits = -1,                           
  double pnz = 1.0) {                    
                                           
  

  detail::RandomGaussianFunc<Element> random_func(seed, mean, stddev, bits, pnz);

  for (size_t i = 0; i < capacity; ++i) {
    ReferenceFactory<Element>::get(ptr, i) = random_func();
  }
}

 

 

namespace detail {

template <typename Element>
struct RandomUniformFunc {

  using Real = typename RealType<Element>::Type;
  
  uint64_t seed;
  double range;
  double min;
  int int_scale;

  double pnan;
private:
  using engine_type = std::mt19937;
public:
  engine_type bernoulli_rnd;
  std::bernoulli_distribution bernoulli_dist;

  bool exclude_zero;

  RandomUniformFunc(
    uint64_t seed_ = 0, 
    double max = 1,
    double min_ = 0,
    int int_scale_ = -1,
    double pnan_ = 0,
    bool exclude_zero_ = false
  ):
    seed(seed_), range(max - min_), min(min_), int_scale(int_scale_), pnan(pnan_)
    , bernoulli_rnd{static_cast<engine_type::result_type>(seed_)}
    , bernoulli_dist(pnan_)
    , exclude_zero(exclude_zero_) 
    {
      std::srand((unsigned)seed);
      
       
      if (exclude_zero) {
        min = (min == 0.0) ? min + 1: min;
        range = (max == 0.0) ? range - 1: range; 
      }
  }


   
  Element operator()() {

     
    if constexpr (std::numeric_limits<Element>::has_quiet_NaN) {
      if (pnan > 0 && bernoulli_dist(bernoulli_rnd)) {
        return Element(NAN);
      }
    }

    double rnd = double(std::rand()) / double(RAND_MAX);

    rnd = min + range * rnd;

     
     
    Element result;
    if (int_scale >= 0) {
      rnd = double(std::llround(rnd * double(1 << int_scale))) / double(1 << int_scale);
      result = static_cast<Element>(Real(rnd));
    }
    else {
      result = static_cast<Element>(Real(rnd));
    }

    if (exclude_zero && result == Element(0)) {
      if (rnd > 0.0) {
        rnd = std::min(min + range, rnd + 1.0);
      } else {
        rnd = std::max(min, rnd - 1.0);
      }
      result = static_cast<Element>(Real(rnd));
    }

    return result;
  }
};

 
template <typename Element>
struct RandomUniformFunc<complex<Element> > {

  using Real = typename RealType<Element>::Type;
  
  uint64_t seed;
  double range;
  double min;
  int int_scale;

  double pnan;
private:
  using engine_type = std::mt19937;
public:
  engine_type bernoulli_rnd;
  std::bernoulli_distribution bernoulli_dist;

  bool exclude_zero;

   
   
   

  RandomUniformFunc(
    uint64_t seed_ = 0, 
    double max = 1,
    double min_ = 0,
    int int_scale_ = -1,
    double pnan_ = 0,
    bool exclude_zero_ = false
  ):
    seed(seed_), range(max - min_), min(min_), int_scale(int_scale_), pnan(pnan_)
    , bernoulli_rnd{static_cast<engine_type::result_type>(seed_)}
    , bernoulli_dist(pnan_)
    , exclude_zero(exclude_zero_) {
      std::srand((unsigned)seed);

       
      if (exclude_zero) {
        min = (min == 0.0) ? min + 1: min;
        range = (max == 0.0) ? range - 1: range; 
      }
  }


   
  complex<Element> operator()() {

     
    if constexpr (std::numeric_limits<Element>::has_quiet_NaN) {
      if (pnan > 0 && bernoulli_dist(bernoulli_rnd)) {
        return Element(NAN);
      }
    }

    Element reals[2];

    for (int i = 0; i < 2; ++i) {
      double rnd = double(std::rand()) / double(RAND_MAX);

      rnd = min + range * rnd;

       
       
      
      if (int_scale >= 0) {
        rnd = double(std::llround(rnd * double(1 << int_scale)));
        reals[i] = from_real<Element>(Real(rnd / double(1 << int_scale)));
      }
      else {
        reals[i] = from_real<Element>(Real(rnd));
      }

      if (exclude_zero && 
          i == 0 &&
          reals[0] == from_real<Element>(0.0)) {

        if (rnd > 0.0) {
          rnd = std::min(min + range, rnd + 1.0);
        } else {
          rnd = std::max(min, rnd - 1.0);
        }
        reals[0] = from_real<Element>(Real(rnd));
      }

    }

    return complex<Element>(reals[0], reals[1]);
  }
};

 
template <typename Element>
struct RandomUniformFunc<Quaternion<Element> > {

  using Real = typename RealType<Element>::Type;

  uint64_t seed;
  double range;
  double min;
  int int_scale;

  double pnan;
private:
  using engine_type = std::mt19937;
public:
  engine_type bernoulli_rnd;
  std::bernoulli_distribution bernoulli_dist;

   
   
   

  RandomUniformFunc(
    uint64_t seed_ = 0,
    double max = 1,
    double min_ = 0,
    int int_scale_ = -1,
    double pnan_ = 0
  ):
    seed(seed_), range(max - min_), min(min_), int_scale(int_scale_), pnan(pnan_),
    bernoulli_rnd{static_cast<engine_type::result_type>(seed_)},
    bernoulli_dist(pnan_)
  {
    std::srand((unsigned)seed);
  }


   
  Quaternion<Element> operator()() {

     
    if constexpr (std::numeric_limits<Element>::has_quiet_NaN) {
      if (pnan > 0 && bernoulli_dist(bernoulli_rnd)) {
        return Element(NAN);
      }
    }

    Element reals[4];

    for (int i = 0; i < 4; ++i) {
      double rnd = double(std::rand()) / double(RAND_MAX);

      rnd = min + range * rnd;

       
       

      if (int_scale >= 0) {
        rnd = double(std::llround(rnd * double(1 << int_scale)));
        reals[i] = from_real<Element>(Real(rnd / double(1 << int_scale)));
      }
      else {
        reals[i] = from_real<Element>(Real(rnd));
      }
    }

    return make_Quaternion(reals[0], reals[1], reals[2], reals[3]);
  }
};

 
template <
  typename Element,                
  typename Layout>                 
struct TensorFillRandomUniformFunc {

  using TensorView = TensorView<Element, Layout>;

   
   
   

  TensorView view;
  RandomUniformFunc<Element> func;

   
   
   

   
  TensorFillRandomUniformFunc(
    TensorView view_ = TensorView(),
    RandomUniformFunc<Element> func_ = RandomUniformFunc<Element>()
  ):
    view(view_), func(func_) {

  }

   
  void operator()(Coord<Layout::kRank> const &coord) {

    view.at(coord) = func();
  }
};

 
template <
  typename Element,                
  typename Layout>                 
struct TensorFillSymmetricRandomUniformFunc {

  using TensorView = TensorView<Element, Layout>;

   
   
   

  TensorView view;
  RandomUniformFunc<Element> func;
  cutlass::FillMode fill_mode;

   
   
   

   
  TensorFillSymmetricRandomUniformFunc(
    TensorView view_ = TensorView(),
    RandomUniformFunc<Element> func_ = RandomUniformFunc<Element>(),
    cutlass::FillMode fill_mode_ = cutlass::FillMode::kInvalid
  ):
    view(view_), func(func_), fill_mode(fill_mode_) {

  }

   
  void operator()(Coord<Layout::kRank> const &coord) {
     
    if (Layout::kRank == 2 && 
        fill_mode == cutlass::FillMode::kLower &&
        coord[0] >= coord[1]) {
      view.at(coord) = func();
    } else if (Layout::kRank == 2 && 
        fill_mode == cutlass::FillMode::kUpper &&
        coord[0] <= coord[1]) {
      view.at(coord) = func();
    }
  }
};

 
template <
  typename Element,                
  typename Layout>                 
struct TensorFillPadDiagonalRandomUniformFunc {

  using TensorView = TensorView<Element, Layout>;

   
   
   

  TensorView view;
  RandomUniformFunc<Element> func;
  cutlass::FillMode fill_mode;
  int alignment;

   
   
   

   
  TensorFillPadDiagonalRandomUniformFunc(
    TensorView view_ = TensorView(),
    RandomUniformFunc<Element> func_ = RandomUniformFunc<Element>(),
    cutlass::FillMode fill_mode_ = cutlass::FillMode::kInvalid,
    int alignment_ = 1
  ):
    view(view_), func(func_), fill_mode(fill_mode_), alignment(alignment_) {

  }

   
  void operator()(Coord<Layout::kRank> const &coord) {
     
    if (Layout::kRank == 2 && 
        (fill_mode == cutlass::FillMode::kLower) &&
        (coord[0] >= coord[1]) || 
        ((coord[1] - coord[0]) >= alignment)) {
      view.at(coord) = func();
    } else if (Layout::kRank == 2 && 
        fill_mode == cutlass::FillMode::kUpper &&
        (coord[0] <= coord[1]) ||
        ((coord[0] - coord[1]) >= alignment)) {
      view.at(coord) = func();
    }
  }
};

}  

 

 
template <
  typename Element,                
  typename Layout>                 
void TensorFillRandomUniform(
  TensorView<Element, Layout> dst,         
  uint64_t seed,                           
  double max = 1,                          
  double min = 0,                          
  int bits = -1,                           
                                           
                                           
  double pnan = 0,                         
  bool exclude_zero = false) {             
  detail::RandomUniformFunc<Element> random_func(seed, max, min, bits, pnan, exclude_zero);

  detail::TensorFillRandomUniformFunc<Element, Layout> func(
    dst,
    random_func
  );

  TensorForEach(
    dst.extent(),
    func
  );
}

 
template <
  typename Element,                
  typename Layout>                 
void TensorFillRandomUniform(
  TensorViewPlanarComplex<Element, Layout> dst,         
  uint64_t seed,                                        
  double max = 1,                                       
  double min = 0,                                       
  int bits = -1,                                        
                                                        
                                                        
  double pnan = 0,                                      
  bool exclude_zero = false) {                          

  TensorFillRandomUniform(dst.view_real(), seed, max, min, bits, pnan, exclude_zero);
  TensorFillRandomUniform(dst.view_imag(), ~seed, max, min, bits, pnan, exclude_zero);
}


 
template <
  typename Element,                
  typename Layout>                 
void TensorFillRandomUniform(
  TensorView<Quaternion<Element>, Layout> dst,         
  uint64_t seed,                                       
  double max = 1,                                      
  double min = 0,                                      
  int bits = -1) {                                     
                                                       
                                                       
  detail::RandomUniformFunc<Quaternion<Element>> random_func(seed, max, min, bits);

  detail::TensorFillRandomUniformFunc<Quaternion<Element>, Layout> func(
    dst,
    random_func
  );

  TensorForEach(
    dst.extent(),
    func
  );
}

 

 
template <
  typename Element,                
  typename Layout>                 
void TensorFillSymmetricRandomUniform(
  TensorView<Element, Layout> dst,         
  uint64_t seed,                           
  cutlass::FillMode fill_mode,             
  double max = 1,                          
  double min = 0,                          
  int bits = -1) {                         
                                           
                                           

  detail::RandomUniformFunc<Element> random_func(seed, max, min, bits);

  detail::TensorFillSymmetricRandomUniformFunc<Element, Layout> func(
    dst,
    random_func,
    fill_mode
  );

  TensorForEach(
    dst.extent(),
    func
  );
}

 
template <
  typename Element,                        
  typename Layout>                         
void TensorFillPadDiagonalRandomUniform(
  TensorView<Element, Layout> dst,         
  uint64_t seed,                           
  cutlass::FillMode fill_mode,             
  double max = 1,                          
  double min = 0,                          
  int bits = -1,                           
                                           
                                           
  int alignment = 1 
) {

  detail::RandomUniformFunc<Element> random_func(seed, max, min, bits);

  detail::TensorFillPadDiagonalRandomUniformFunc<Element, Layout> func(
    dst,
    random_func,
    fill_mode,
    alignment
  );

  TensorForEach(
    dst.extent(),
    func
  );
}
 

 

 
template <
  typename Element                         
>
void BlockFill(
  Element *ptr,
  size_t capacity,
  Element val
  ) {                                       
  for (size_t i = 0; i < capacity; ++i) {
    ReferenceFactory<Element>::get(ptr, i) = val;
  }
}

 
template <
  typename Element                         
>
void BlockFillRandomUniform(
  Element *ptr,
  size_t capacity,
  uint64_t seed,                           
  double max = 1,                          
  double min = 0,                          
  int bits = -1,                           
                                           
                                           
  double pnan = 0) {                       
  detail::RandomUniformFunc<Element> random_func(seed, max, min, bits, pnan);

  for (size_t i = 0; i < capacity; ++i) {
    ReferenceFactory<Element>::get(ptr, i) = random_func();
  }
}

 

namespace detail {

template <
  typename Element,                
  typename Layout>                 
struct TensorFillDiagonalFunc {

  using TensorView = TensorView<Element, Layout>;

   
   
   

  TensorView view;
  Element diag;
  Element other;

   
   
   

  TensorFillDiagonalFunc(
    TensorView const &view_ = TensorView(),
    Element diag_ = Element(1),
    Element other_ = Element(0)
  ):
    view(view_), diag(diag_), other(other_) { }

  void operator()(Coord<Layout::kRank> const & coord) const {
    bool is_diag = true;
    
    CUTLASS_PRAGMA_UNROLL
    for (int i = 1; i < Layout::kRank; ++i) {
      if (coord[i] != coord[i - 1]) {
        is_diag = false;
        break;
      }
    }

    view.at(coord) = (is_diag ? diag : other);
  }
};

}  

 

 
template <
  typename Element,                
  typename Layout>                 
void TensorFillDiagonal(
  TensorView<Element, Layout> dst,         
  Element diag = Element(1),               
  Element other = Element(0)) {            

  detail::TensorFillDiagonalFunc<Element, Layout> func(
    dst,
    diag,
    other
  );

  TensorForEach(
    dst.extent(),
    func
  );
}

 
 

 
template <
  typename Element,                
  typename Layout>                 
void TensorFillIdentity(
  TensorView<Element, Layout> dst) {                

  TensorFillDiagonal(dst, Element(1), Element(0));
}

 
 

 
template <
  typename Element,                
  typename Layout>                 
void TensorUpdateDiagonal(
  TensorView<Element, Layout> dst,                  
  Element val = Element(1)) {

  typename Layout::Index extent = dst.extent().min();

  for (typename Layout::Index i = 0; i < extent; ++i) {
    Coord<Layout::kRank> coord(i);
    dst.at(coord) = val;
  }
}

 
 

namespace detail {

template <
  typename Element,                
  typename Layout>                 
struct TensorUpdateOffDiagonalFunc {

  using TensorView = TensorView<Element, Layout>;

   
   
   

  TensorView view;
  Element other;

   
   
   

  TensorUpdateOffDiagonalFunc(
    TensorView const &view_ = TensorView(),
    Element other_ = Element(0)
  ):
    view(view_), other(other_) { }

  void operator()(Coord<Layout::kRank> const & coord) const {
    bool is_diag = true;
    
    CUTLASS_PRAGMA_UNROLL
    for (int i = 1; i < Layout::kRank; ++i) {
      if (coord[i] != coord[i - 1]) {
        is_diag = false;
        break;
      }
    }

    if (!is_diag) {
      view.at(coord) = other;
    }
  }
};

}  

 

 
template <
  typename Element,                
  typename Layout>                 
void TensorUpdateOffDiagonal(
  TensorView<Element, Layout> dst,       
  Element other = Element(1)) {

  detail::TensorUpdateOffDiagonalFunc<Element, Layout> func(
    dst,
    other
  );

  TensorForEach(
    dst.extent(),
    func
  );
}


 
 

namespace detail {

template <
  typename Element,                
  typename Layout>                 
struct TensorFillLinearFunc {

  using TensorView = TensorView<Element, Layout>;

   
   
   

  TensorView view;
  Array<Element, Layout::kRank> v;
  Element s;

   
   
   
  
  TensorFillLinearFunc() { }

   
  TensorFillLinearFunc(
    TensorView const &view_,
    Array<Element, Layout::kRank> const & v_,
    Element s_ = Element(0)
  ):
    view(view_), v(v_), s(s_) { }

   
  void operator()(Coord<Layout::kRank> const & coord) const {
    
    Element sum(s);

    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < Layout::kRank; ++i) {
      sum += Element(coord[i]) * v[i];
    }

    view.at(coord) = sum;
  }
};

}  

 

 
template <
  typename Element,                
  typename Layout>                 
void TensorFillLinear(
  TensorView<Element, Layout> dst,       
  Array<Element, Layout::kRank> const & v,
  Element s = Element(0)) {

  detail::TensorFillLinearFunc<Element, Layout> func(
    dst,
    v,
    s
  );

  TensorForEach(
    dst.extent(),
    func
  );
}

 

 
template <
  typename Element,                
  typename Layout>                 
void TensorFillSequential(
  TensorView<Element, Layout> dst,      
  Element s = Element(0)) {

  Array<Element, Layout::kRank> stride;

  stride[0] = Element(1);

  CUTLASS_PRAGMA_UNROLL
  for (int i = 1; i < Layout::kRank; ++i) {
    stride[i] = stride[i - 1] * Element(dst.extent()[i - 1]);
  }

  TensorFillLinear(dst, stride, s);
}

 
 

 
template <
  typename Element,                
  typename Layout>                 
void TensorFillRandom(
  TensorView<Element, Layout> view,        
  uint64_t seed,
  Distribution dist,
  bool exclude_zero = false                
                                           
                                           
) {

  using Real = typename RealType<Element>::Type;

  if (dist.kind == Distribution::Gaussian) {
    TensorFillRandomGaussian(
      view,
      seed,
      dist.gaussian.mean,
      dist.gaussian.stddev,
      dist.int_scale,
      dist.gaussian.pnz,
      exclude_zero);
  } else if (dist.kind == Distribution::Uniform) {
    TensorFillRandomUniform(
      view,
      seed,
      dist.uniform.max,
      dist.uniform.min,
      dist.int_scale,
      dist.uniform.pnan,
      exclude_zero);
  }
}

 
 

 
template <
  typename Element
>
void BlockFillSequential(
  Element *ptr,
  int64_t capacity,
  Element v = Element(1),
  Element s = Element(0)) {
  int i = 0;

  while (i < capacity) {
    cutlass::ReferenceFactory<Element, (cutlass::sizeof_bits<Element>::value <
                                        8)>::get(ptr, i) = s;

    s = Element(s + v);
    ++i;
  }
}

 
template <
  typename Element
>
void BlockFillSequentialModN(
  Element *ptr,
  int64_t capacity,
  int64_t mod,
  int64_t v = int64_t(1),
  int64_t s = int64_t(0)) {
  int i = 0;

  while (i < capacity) {
    cutlass::ReferenceFactory<Element, (cutlass::sizeof_bits<Element>::value <
                                        8)>::get(ptr, i) = Element(s);

    s = int64_t(s + v) % mod;
    ++i;
  }
}

 
 

 
template <
  typename Element
>
void BlockFillRandom(
  Element *ptr,
  size_t capacity,
  uint64_t seed,
  Distribution dist) {

  if (dist.kind == Distribution::Gaussian) {
    BlockFillRandomGaussian<Element>(
      ptr, 
      capacity, 
      seed, 
      dist.gaussian.mean, 
      dist.gaussian.stddev, 
      dist.int_scale,
      dist.gaussian.pnz);
  }
  else if (dist.kind == Distribution::Uniform) {
    BlockFillRandomUniform<Element>(
      ptr, 
      capacity, 
      seed, 
      dist.uniform.max,
      dist.uniform.min, 
      dist.int_scale,
      dist.uniform.pnan);
  }
}

 
 

namespace detail {

template <typename Element>
struct RandomSparseMetaFunc {
  
  uint64_t seed;
  int range;
  int MetaSizeInBits;

   
   
   

  RandomSparseMetaFunc(
    uint64_t seed_ = 0, 
    int MetaSizeInBits_ = 2
  ):
    seed(seed_), MetaSizeInBits(MetaSizeInBits_) {
      std::srand((unsigned)seed);
      if (MetaSizeInBits_ == 2) {
        range = 6;
      }
      else if (MetaSizeInBits_ == 4) {
        range = 2;
      }
      else {
        throw std::invalid_argument("Invalid MetaSizeInBits");
      }
    }

   
  Element operator()() const {
    Element FourToTwoMeta[6] = {0x4, 0x8, 0x9, 0xc, 0xd, 0xe};
    Element TwoToOneMeta[2] = {0x4, 0xe};

    Element * MetaArray = (MetaSizeInBits == 2) ? FourToTwoMeta : TwoToOneMeta;

    Element result = 0x0;

    for (int i = 0; i < cutlass::sizeof_bits<Element>::value / 4; ++i) {
      int rnd = std::rand() % range;
      Element meta = MetaArray[rnd];

      result = (Element)(result | ((Element)(meta << (i * 4))));
    }

    return result;
  }
};

 
template <
  typename Element,                
  typename Layout>                 
struct TensorFillRandomSparseMetaFunc {

  using TensorView = TensorView<Element, Layout>;

   
   
   

  TensorView view;
  RandomSparseMetaFunc<Element> func;

   
   
   

   
  TensorFillRandomSparseMetaFunc(
    TensorView view_ = TensorView(),
    RandomSparseMetaFunc<Element> func_ = RandomSparseMetaFunc<Element>()
  ):
    view(view_), func(func_) {

  }

   
  void operator()(Coord<Layout::kRank> const &coord) const {

    view.at(coord) = func();
  }
};

}  

 

 
template <
  typename Element,                  
  typename Layout>                   
void TensorFillRandomSparseMeta(
  TensorView<Element, Layout> dst,   
  uint64_t seed,                     
  int MetaSizeInBits) {              

  detail::RandomSparseMetaFunc<Element> random_func(seed, MetaSizeInBits);

  detail::TensorFillRandomSparseMetaFunc<Element, Layout> func(
    dst,
    random_func
  );

  TensorForEach(
    dst.extent(),
    func
  );
}

 

 
template <
  typename Element                         
>
void BlockFillRandomSparseMeta(
  Element *ptr,
  size_t capacity,
  uint64_t seed,                           
  int MetaSizeInBits) {                    

  detail::RandomSparseMetaFunc<Element> random_func(seed, MetaSizeInBits);

  for (size_t i = 0; i < capacity; ++i) {
    ptr[i] = random_func();
  }
}

 
 

 
template <
  typename Element,                                 
  typename Layout>                                  
void TensorFillRandomEllIdx(
  TensorView<Element, Layout> dst,                  
  uint64_t seed,                                    
  int rows, int ell_cols, int cols) {               

  std::srand((unsigned)seed);

  for (int i = 0; i < rows; ++i) {
    int col_idx = std::rand() % cols;
   
    for (int j = 0; j < ell_cols; ++j) {
      dst.at({i, j}) = col_idx;

      if (col_idx != -1) {
        if (col_idx == (cols - 1)) {
          col_idx = -1;
        } else {
          col_idx = std::rand() % (cols - col_idx - 1) + col_idx + 1;
        }
      }
    }
  }
}

 

 
template <
  typename Element,                
  typename Layout>                 
void TensorCopyDiagonalIn(
  TensorView<Element, Layout> dst,           
  Element const *ptr) {                      

  typename Layout::Index extent = dst.extent().min();
  
  for (typename Layout::Index i = 0; i < extent; ++i) {
    Coord<Layout::kRank> coord(i);
    dst.at(coord) = ReferenceFactory<Element>::get(ptr, i);
  }
}

 
 

 
template <
  typename Element,                
  typename Layout>                 
void TensorCopyDiagonalOut(
  Element *ptr,                                
  TensorView<Element, Layout> src) {           

  typename Layout::Index extent = src.extent().min();
  
  for (typename Layout::Index i = 0; i < extent; ++i) {
    Coord<Layout::kRank> coord(i);
    ReferenceFactory<Element>::get(ptr, i) = src.at(coord);
  }
}

 
 

}  
}  
}  
