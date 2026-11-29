#pragma once

// The CUDA 12.6 runtime is supplied by the isolated OpenPI environment while
// nvcc itself comes from the lightweight workspace toolchain. Keep the public
// include name stable for PyTorch/CUDA sources without globally changing every
// extension compilation command (which would force a multi-gigabyte rebuild).
#include "../../envs/openpi-server/lib/python3.11/site-packages/nvidia/cublas/include/cublas_v2.h"
