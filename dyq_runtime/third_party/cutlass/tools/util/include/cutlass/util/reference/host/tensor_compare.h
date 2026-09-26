 
 

#pragma once

 
#include <utility>

 
#include "cutlass/cutlass.h"
#include "cutlass/relatively_equal.h"
#include "cutlass/tensor_view.h"
#include "cutlass/tensor_view_planar_complex.h"

#include "cutlass/util/distribution.h"
#include "tensor_foreach.h"

namespace cutlass {
namespace reference {
namespace host {

 
 

namespace detail {

template <
  typename Element,                
  typename Layout>                 
struct TensorGreatestErrorFunc {

   
   
   

  TensorView<Element, Layout> lhs;
  TensorView<Element, Layout> rhs;
  double result;

   
  TensorGreatestErrorFunc(
    TensorView<Element, Layout> const &lhs_,
    TensorView<Element, Layout> const &rhs_
  ) :
    lhs(lhs_),
    rhs(rhs_),
    result(0.0) { }

   
  void operator()(Coord<Layout::kRank> const &coord) {

    Element lhs_ = lhs.at(coord);
    Element rhs_ = rhs.at(coord);

    result = std::max(result, std::abs(double(lhs_) - double(rhs_)));
  }

   
  operator double() const {
    return result;
  }
};

template <
  typename Element,                
  typename Layout>                 
struct TensorMREFunc {

   
   
   

  TensorView<Element, Layout> lhs;
  TensorView<Element, Layout> rhs;
  double sum;
  uint64_t count;
  static constexpr double epsilon = 1e-6;

   
  TensorMREFunc(
    TensorView<Element, Layout> const &lhs_,
    TensorView<Element, Layout> const &rhs_
  ) :
    lhs(lhs_),
    rhs(rhs_),
    sum(0.0),
    count(0) { }

   
  void operator()(Coord<Layout::kRank> const &coord) {

    Element lhs_ = lhs.at(coord);
    Element rhs_ = rhs.at(coord);

    sum += std::abs(double(lhs_) - double(rhs_) / (double(rhs_) + epsilon));
    ++count;
  }

   
  operator double() const {
    return sum / double(count);
  }
};

template <
  typename Element,                
  typename Layout>                 
struct TensorMSEFunc {

   
   
   

  TensorView<Element, Layout> lhs;
  TensorView<Element, Layout> rhs;
  double sum;
  uint64_t count;

   
  TensorMSEFunc(
    TensorView<Element, Layout> const &lhs_,
    TensorView<Element, Layout> const &rhs_
  ) :
    lhs(lhs_),
    rhs(rhs_),
    sum(0.0),
    count(0) { }

   
  void operator()(Coord<Layout::kRank> const &coord) {

    Element lhs_ = lhs.at(coord);
    Element rhs_ = rhs.at(coord);

    sum += std::pow((double(lhs_) - double(rhs_)), 2);
    ++count;
  }

   
  operator double() const {
    return sum / double(count);
  }
};

template <
  typename Element,                
  typename Layout>                 
struct TensorEqualsFunc {

   
   
   

  TensorView<Element, Layout> lhs;
  TensorView<Element, Layout> rhs;
  bool result;

   
  TensorEqualsFunc(): result(true) { }

   
  TensorEqualsFunc(
    TensorView<Element, Layout> const &lhs_,
    TensorView<Element, Layout> const &rhs_
  ) :
    lhs(lhs_), rhs(rhs_), result(true) { }

   
  void operator()(Coord<Layout::kRank> const &coord) {

    Element lhs_ = lhs.at(coord);
    Element rhs_ = rhs.at(coord);

    if (lhs_ != rhs_) {
      result = false;
    }
  }

   
  operator bool() const {
    return result;
  }
};

template <
  typename Element,                
  typename Layout>                 
struct TensorRelativelyEqualsFunc {

   
   
   

  TensorView<Element, Layout> lhs;
  TensorView<Element, Layout> rhs;
  Element epsilon;
  Element nonzero_floor;
  bool result;

   
  TensorRelativelyEqualsFunc(
    TensorView<Element, Layout> const &lhs_,
    TensorView<Element, Layout> const &rhs_,
    Element epsilon_,
    Element nonzero_floor_
  ) :
    lhs(lhs_),
    rhs(rhs_),
    epsilon(epsilon_),
    nonzero_floor(nonzero_floor_),
    result(true) { }

   
  void operator()(Coord<Layout::kRank> const &coord) {

    Element lhs_ = lhs.at(coord);
    Element rhs_ = rhs.at(coord);

    if (!relatively_equal(lhs_, rhs_, epsilon, nonzero_floor)) {
      result = false;
    }
  }

   
  operator bool() const {
    return result;
  }
};

}  

 

 
template <
  typename Element,                
  typename Layout>                 
double TensorMSE(
  TensorView<Element, Layout> const &lhs,
  TensorView<Element, Layout> const &rhs) {

   
  if (lhs.extent() != rhs.extent()) {
    return -1;
  }

  detail::TensorMSEFunc<Element, Layout> func(lhs, rhs);
  TensorForEach(
    lhs.extent(),
    func
  );

  return double(func);
}

 
 

 
template <
  typename Element,                
  typename Layout>                 
double TensorMRE(
  TensorView<Element, Layout> const &lhs,
  TensorView<Element, Layout> const &rhs) {

   
  if (lhs.extent() != rhs.extent()) {
    return -1;
  }

  detail::TensorMREFunc<Element, Layout> func(lhs, rhs);
  TensorForEach(
    lhs.extent(),
    func
  );

  return double(func);
}

 
 

 
template <
  typename Element,                
  typename Layout>                 
double TensorGreatestError(
  TensorView<Element, Layout> const &lhs,
  TensorView<Element, Layout> const &rhs) {

   
  if (lhs.extent() != rhs.extent()) {
    return -1;
  }

  detail::TensorGreatestErrorFunc<Element, Layout> func(lhs, rhs);
  TensorForEach(
    lhs.extent(),
    func
  );

  return double(func);
}

 
 

 
template <
  typename Element,                
  typename Layout>                 
bool TensorEquals(
  TensorView<Element, Layout> const &lhs,
  TensorView<Element, Layout> const &rhs) {

   
  if (lhs.extent() != rhs.extent()) {
    return false;
  }

  detail::TensorEqualsFunc<Element, Layout> func(lhs, rhs);
  TensorForEach(
    lhs.extent(),
    func
  );

  return bool(func);
}

 
template <
  typename Element,                
  typename Layout>                 
bool TensorEquals(
  TensorViewPlanarComplex<Element, Layout> const &lhs,
  TensorViewPlanarComplex<Element, Layout> const &rhs) {

   
  if (lhs.extent() != rhs.extent()) {
    return false;
  }

  detail::TensorEqualsFunc<Element, Layout> real_func(
    {lhs.data(), lhs.layout(), lhs.extent()},
    {rhs.data(), rhs.layout(), rhs.extent()}
  );

  TensorForEach(
    lhs.extent(),
    real_func
  );

  if (!bool(real_func)) {
    return false;
  }

  detail::TensorEqualsFunc<Element, Layout> imag_func(
    {lhs.data() + lhs.imaginary_stride(), lhs.layout(), lhs.extent()}, 
    {rhs.data() + rhs.imaginary_stride(), rhs.layout(), rhs.extent()}
    );

  TensorForEach(
    lhs.extent(),
    imag_func
  );

  return bool(imag_func);
}

 
 

 
template <
  typename Element,                
  typename Layout>                 
bool TensorRelativelyEquals(
  TensorView<Element, Layout> const &lhs,
  TensorView<Element, Layout> const &rhs,
  Element epsilon,
  Element nonzero_floor) {

   
  if (lhs.extent() != rhs.extent()) {
    return false;
  }

  detail::TensorRelativelyEqualsFunc<Element, Layout> func(lhs, rhs, epsilon, nonzero_floor);
  TensorForEach(
    lhs.extent(),
    func
  );

  return bool(func);
}

 
template <
  typename Element,                
  typename Layout>                 
bool TensorRelativelyEquals(
  TensorViewPlanarComplex<Element, Layout> const &lhs,
  TensorViewPlanarComplex<Element, Layout> const &rhs,
  Element epsilon,
  Element nonzero_floor) {

   
  if (lhs.extent() != rhs.extent()) {
    return false;
  }

  detail::TensorRelativelyEqualsFunc<Element, Layout> real_func(
    {lhs.data(), lhs.layout(), lhs.extent()},
    {rhs.data(), rhs.layout(), rhs.extent()},
    epsilon,
    nonzero_floor
  );

  TensorForEach(
    lhs.extent(),
    real_func
  );

  if (!bool(real_func)) {
    return false;
  }

  detail::TensorEqualsFunc<Element, Layout> imag_func(
    {lhs.data() + lhs.imaginary_stride(), lhs.layout(), lhs.extent()},
    {rhs.data() + rhs.imaginary_stride(), rhs.layout(), rhs.extent()},
    epsilon,
    nonzero_floor
  );

  TensorForEach(
    lhs.extent(),
    imag_func
  );

  return bool(imag_func);
}

 
 

 
template <
  typename Element,                
  typename Layout>                 
bool TensorNotEquals(
  TensorView<Element, Layout> const &lhs,
  TensorView<Element, Layout> const &rhs) {

   
  if (lhs.extent() != rhs.extent()) {
    return true;
  }

  detail::TensorEqualsFunc<Element, Layout> func(lhs, rhs);
  TensorForEach(
    lhs.extent(),
    func
  );

  return !bool(func);
}

 
template <
  typename Element,                
  typename Layout>                 
bool TensorNotEquals(
  TensorViewPlanarComplex<Element, Layout> const &lhs,
  TensorViewPlanarComplex<Element, Layout> const &rhs) {

  return !TensorEquals(lhs, rhs);
}

 
 

namespace detail {

template <
  typename Element,                
  typename Layout>                 
struct TensorContainsFunc {

   
   
   

  TensorView<Element, Layout> view;
  Element value;
  bool contains;
  Coord<Layout::kRank> location;

   
   
   

   
  TensorContainsFunc(): contains(false) { }

   
  TensorContainsFunc(
    TensorView<Element, Layout> const &view_,
    Element value_
  ) :
    view(view_), value(value_), contains(false) { }

   
  void operator()(Coord<Layout::kRank> const &coord) {

    if (view.at(coord) == value) {
      if (!contains) {
        location = coord;
      }
      contains = true;
    }
  }

   
  operator bool() const {
    return contains;
  }
};

}  

 

 
template <
  typename Element,                
  typename Layout>                 
bool TensorContains(
  TensorView<Element, Layout> const & view,
  Element value) {

  detail::TensorContainsFunc<Element, Layout> func(
    view,
    value
  );

  TensorForEach(
    view.extent(),
    func
  );

  return bool(func);
}

 

 
 
 
template <
  typename Element,                
  typename Layout>                 
std::pair<bool, Coord<Layout::kRank> > TensorFind(
  TensorView<Element, Layout> const & view,
  Element value) {

  detail::TensorContainsFunc<Element, Layout> func(
    view,
    value
  );

  TensorForEach(
    view.extent(),
    func
  );

  return std::make_pair(bool(func), func.location);
}

 
 

}  
}  
}  
