 
 
 
 
 
 
 
 
 
 
 
 

#include <torch/extension.h>

void gemm_forward_cuda(torch::Tensor _in_feats, torch::Tensor _kernel, torch::Tensor _wscales, torch::Tensor _ascales, torch::Tensor _w_szs, torch::Tensor _a_ssums, torch::Tensor _out_feats);
