from __future__ import annotations
import os
from pathlib import Path
from setuptools import find_packages, setup
ROOT = Path(__file__).resolve().parent
ext_modules = []
cmdclass = {}
if os.environ.get('DYQ_BUILD_CUDA', '0') == '1':
    from torch.utils.cpp_extension import BuildExtension, CUDAExtension, CUDA_HOME
    if CUDA_HOME is None:
        raise RuntimeError('DYQ_BUILD_CUDA=1 requires CUDA_HOME')
    ext_modules.append(CUDAExtension('dyq_runtime._C', ['csrc/bindings.cpp', 'csrc/cache_policy.cpp', 'csrc/weight_prefetch.cu', 'csrc/graph_dispatcher.cpp', 'csrc/marlin_adapter.cpp', 'csrc/reference_kernels.cu', 'csrc/signed_quant.cu', 'csrc/block_rotation.cu', 'csrc/dual_int4_w4a8.cu', 'csrc/gate_up_quant.cu', 'csrc/rmsnorm_quant.cu', 'csrc/siglip_layernorm.cu', 'csrc/siglip_grouped_qkv.cu', 'csrc/rope.cu', 'csrc/euler.cu', 'csrc/libero_preprocess.cu', 'csrc/attention.cu', 'csrc/cutlass_attention_qk.cu', 'csrc/cutlass_flow_o_epilogue.cu', 'csrc/flow_attention_splitkv.cu', 'csrc/cutlass_w4a4.cu', 'csrc/cutlass_w4a4_scaled.cu', 'csrc/cutlass_w4a2_sparse.cu', 'csrc/warp_w4a2_m16.cu', 'csrc/cutlass_w4a8_scaled.cu', 'csrc/cutlass_w4a16_scaled.cu', 'csrc/marlin_w4a8_tile.cu', 'csrc/mma_native_w4_tile.cu', 'third_party/qserve/kernels/csrc/qgemm/w4a8_per_chn/gemm_cuda.cu', 'third_party/marlin/marlin/marlin_cuda_kernel.cu'], include_dirs=[str(ROOT / 'include'), str(ROOT / 'third_party' / 'cutlass' / 'include'), str(ROOT / 'third_party' / 'cutlass' / 'tools' / 'util' / 'include'), str(Path(CUDA_HOME) / 'include'), str(Path(CUDA_HOME) / 'targets' / 'x86_64-linux' / 'include'), str(ROOT / 'third_party' / 'qserve' / 'kernels' / 'csrc' / 'qgemm' / 'w4a8_per_chn')], library_dirs=[str(ROOT.parent / 'envs' / 'openpi-server' / 'lib' / 'python3.11' / 'site-packages' / 'nvidia' / 'cublas' / 'lib')], libraries=[':libcublas.so.12'], extra_compile_args={'cxx': ['-O3', '-std=c++17'], 'nvcc': ['-O3', '-std=c++17', '-lineinfo', *(['--ptxas-options=-v'] if os.environ.get('DYQ_PTXAS_VERBOSE', '0') == '1' else []), '-U__CUDA_NO_HALF_OPERATORS__', '-U__CUDA_NO_HALF_CONVERSIONS__', '-U__CUDA_NO_BFLOAT16_CONVERSIONS__', '-U__CUDA_NO_HALF2_OPERATORS__', '-gencode=arch=compute_80,code=sm_80']}))
    cmdclass['build_ext'] = BuildExtension.with_options(no_python_abi_suffix=False)
setup(package_dir={'': 'python'}, packages=find_packages('python'), ext_modules=ext_modules, cmdclass=cmdclass)
