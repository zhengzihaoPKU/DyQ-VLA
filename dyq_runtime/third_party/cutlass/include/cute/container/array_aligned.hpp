 
#pragma once

#include <cute/container/alignment.hpp>   
#include <cute/container/array.hpp>       

namespace cute
{

template <class T, size_t N, size_t Alignment = 16>
struct CUTE_ALIGNAS(Alignment) array_aligned : cute::array<T,N> {};

}  
