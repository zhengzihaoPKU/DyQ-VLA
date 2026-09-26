 

 

#pragma once

#include <cute/util/type_traits.hpp>  

namespace cutlass::detail {

 
template <typename CollectiveMainloop, typename = void>
struct ElementSFType {
  using type = void;
};

template <typename CollectiveMainloop>
struct ElementSFType<CollectiveMainloop, cute::void_t<typename CollectiveMainloop::ElementSF>> {
  using type = typename CollectiveMainloop::ElementSF;
};

template <typename CollectiveMainloop, typename = void>
struct LayoutSFAType {
  using type = void;
};

template <typename CollectiveMainloop>
struct LayoutSFAType<CollectiveMainloop, cute::void_t<typename CollectiveMainloop::LayoutSFA>> {
  using type = typename CollectiveMainloop::LayoutSFA;
};

template <typename CollectiveMainloop, typename = void>
struct LayoutSFBType {
  using type = void;
};

template <typename CollectiveMainloop>
struct LayoutSFBType<CollectiveMainloop, cute::void_t<typename CollectiveMainloop::LayoutSFB>> {
  using type = typename CollectiveMainloop::LayoutSFB;
};

 

}  
