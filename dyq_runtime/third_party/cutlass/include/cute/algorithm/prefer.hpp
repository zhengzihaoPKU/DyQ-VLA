 
#pragma once

namespace cute
{

 
template <size_t N>
struct prefer : prefer<N-1> {};

template <>
struct prefer<0> {};

 
 

}  
