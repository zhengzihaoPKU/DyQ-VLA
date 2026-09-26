 

 

 

#pragma once

#include <cute/config.hpp>


namespace cute {


 
 
 
CUTE_HOST
bool
initialize_preferred_cluster_launch(void const* const kernel_function,
                                   dim3 const& grid_dims,
                                   dim3 const& cluster_dims_preferred,
                                   dim3 const& cluster_dims_fallback)
{
   
   
   

   
  if (cluster_dims_preferred.x * cluster_dims_preferred.y * cluster_dims_preferred.z <= 0 ||
      cluster_dims_preferred.x * cluster_dims_preferred.y * cluster_dims_preferred.z > 32) {
    std::cout << "Invalid preferred cluster dimensions: Attempting to init preferred cluster (" << cluster_dims_preferred.x << "," << cluster_dims_preferred.y << "," << cluster_dims_preferred.z
              << ") [" << (cluster_dims_preferred.x * cluster_dims_preferred.y * cluster_dims_preferred.z) << "] which must be within (0,32]." << std::endl;
    return false;
  }

   
  if (cluster_dims_fallback.x * cluster_dims_fallback.y * cluster_dims_fallback.z <= 0 ||
      cluster_dims_fallback.x * cluster_dims_fallback.y * cluster_dims_fallback.z > 32) {
    std::cout << "Invalid cluster dimensions: Attempting to init fallback cluster (" << cluster_dims_fallback.x << "," << cluster_dims_fallback.y << "," << cluster_dims_fallback.z
              << ") [" << (cluster_dims_fallback.x * cluster_dims_fallback.y * cluster_dims_fallback.z) << "] which must be within (0,32]." << std::endl;
    return false;
  }

   
  if (grid_dims.y > (1 << 16) || grid_dims.z > (1 << 16)) {
    std::cout << "Invalid grid dimensions: Attempting to init grid dimensions (" << grid_dims.x << "," << grid_dims.y << "," << grid_dims.z
              << ") which must be within (2^32, 2^16, 2^16)." << std::endl;
    return false;
  }

   
  if (grid_dims.x % cluster_dims_preferred.x != 0 ||
      grid_dims.y % cluster_dims_preferred.y != 0 ||
      grid_dims.z % cluster_dims_preferred.z != 0) {
    std::cout << "Invalid grid dimensions: Preferred cluster (" << cluster_dims_preferred.x << "," << cluster_dims_preferred.y << "," << cluster_dims_preferred.z
              << ") does not divide Grid (" << grid_dims.x << "," << grid_dims.y << "," << grid_dims.z << ")." << std::endl;
    return false;
  }

   
  if (cluster_dims_preferred.x % cluster_dims_fallback.x != 0 ||
      cluster_dims_preferred.y % cluster_dims_fallback.y != 0 ||
      cluster_dims_preferred.z % cluster_dims_fallback.z != 0) {
    std::cout << "Invalid cluster dimensions: Fallback cluster (" << cluster_dims_fallback.x << "," << cluster_dims_fallback.y << "," << cluster_dims_fallback.z
              << ") does not divide Preferred cluster (" << cluster_dims_preferred.x << "," << cluster_dims_preferred.y << "," << cluster_dims_preferred.z << ")." << std::endl;
    return false;
  }

   
  if (cluster_dims_preferred.z != cluster_dims_fallback.z) {
    std::cout << "Invalid cluster dimensions: Fallback cluster (" << cluster_dims_fallback.x << "," << cluster_dims_fallback.y << "," << cluster_dims_fallback.z
              << ") and Preferred cluster (" << cluster_dims_preferred.x << "," << cluster_dims_preferred.y << "," << cluster_dims_preferred.z << ") does not have the same depth." << std::endl;
    return false;
  }

  return true;
}
}  
