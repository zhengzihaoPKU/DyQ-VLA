 
#pragma once

 

namespace cutlass::detail {

 
 
 
 
template <bool Value, class... Args>
inline constexpr bool dependent_bool_value = Value;

 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
template <class... Args>
inline constexpr bool dependent_false = dependent_bool_value<false, Args...>;

}   
