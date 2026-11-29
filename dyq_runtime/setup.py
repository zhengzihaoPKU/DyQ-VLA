from __future__ import annotations

import os
from importlib.util import find_spec
from pathlib import Path

from setuptools import find_packages, setup


ROOT = Path(__file__).resolve().parent
ext_modules = []
cmdclass = {}


def cuda_dependency_paths(cuda_home: str) -> tuple[list[str], list[str]]:
    """Find cuBLAS in the active Python environment or CUDA toolkit."""
    includes: list[Path] = []
    libraries: list[Path] = []
    try:
        spec = find_spec("nvidia.cublas")
    except ModuleNotFoundError:
        spec = None
    if spec is not None:
        for package_dir in spec.submodule_search_locations or ():
            includes.append(Path(package_dir) / "include")
            libraries.append(Path(package_dir) / "lib")
    toolkit = Path(cuda_home)
    libraries.extend([toolkit / "lib64", toolkit / "lib"])
    libraries.extend(sorted((toolkit / "targets").glob("*/lib")))

    def existing_unique(paths: list[Path]) -> list[str]:
        return list(dict.fromkeys(str(path.resolve()) for path in paths if path.is_dir()))

    return existing_unique(includes), existing_unique(libraries)


def cublas_link_library(library_dirs: list[str]) -> str:
    for directory in map(Path, library_dirs):
        if (directory / "libcublas.so").is_file():
            return "cublas"
        # NVIDIA wheels may ship only a versioned soname, without the
        # libcublas.so development symlink. Use the installed version.
        versioned = sorted(directory.glob("libcublas.so.*"), key=lambda p: (len(p.name), p.name))
        if versioned:
            return ":" + versioned[0].name
    raise RuntimeError(
        "cuBLAS was not found in the active Python environment or CUDA_HOME; "
        "install the CUDA dependencies matching PyTorch or a CUDA toolkit. "
        f"Searched: {library_dirs}"
    )


if os.environ.get("DYQ_BUILD_CUDA", "0") == "1":
    from torch.utils.cpp_extension import BuildExtension, CUDAExtension, CUDA_HOME

    if CUDA_HOME is None:
        raise RuntimeError("DYQ_BUILD_CUDA=1 requires CUDA_HOME")
    cuda_include_dirs, cuda_library_dirs = cuda_dependency_paths(CUDA_HOME)

    ext_modules.append(
        CUDAExtension(
            "dyq_runtime._C",
            [
                "csrc/bindings.cpp",
                "csrc/cache_policy.cpp",
                "csrc/weight_prefetch.cu",
                "csrc/graph_dispatcher.cpp",
                "csrc/marlin_adapter.cpp",
                "csrc/reference_kernels.cu",
                "csrc/signed_quant.cu",
                "csrc/block_rotation.cu",
                "csrc/dual_int4_w4a8.cu",
                "csrc/gate_up_quant.cu",
                "csrc/rmsnorm_quant.cu",
                "csrc/siglip_layernorm.cu",
                "csrc/siglip_grouped_qkv.cu",
                "csrc/rope.cu",
                "csrc/euler.cu",
                "csrc/libero_preprocess.cu",
                "csrc/attention.cu",
                "csrc/cutlass_attention_qk.cu",
                "csrc/cutlass_flow_o_epilogue.cu",
                "csrc/flow_attention_splitkv.cu",
                "csrc/cutlass_w4a4.cu",
                "csrc/cutlass_w4a4_scaled.cu",
                "csrc/cutlass_w4a2_sparse.cu",
                "csrc/warp_w4a2_m16.cu",
                "csrc/cutlass_w4a8_scaled.cu",
                "csrc/cutlass_w4a16_scaled.cu",
                "csrc/marlin_w4a8_tile.cu",
                "csrc/mma_native_w4_tile.cu",
                "third_party/qserve/kernels/csrc/qgemm/w4a8_per_chn/gemm_cuda.cu",
                "third_party/marlin/marlin/marlin_cuda_kernel.cu",
            ],
            include_dirs=[
                *cuda_include_dirs,
                str(ROOT / "include"),
                str(ROOT / "third_party" / "cutlass" / "include"),
                str(ROOT / "third_party" / "cutlass" / "tools" / "util" / "include"),
                str(Path(CUDA_HOME) / "include"),
                str(Path(CUDA_HOME) / "targets" / "x86_64-linux" / "include"),
                str(ROOT / "third_party" / "qserve" / "kernels" / "csrc" / "qgemm" / "w4a8_per_chn"),
            ],
            library_dirs=cuda_library_dirs,
            libraries=[cublas_link_library(cuda_library_dirs)],
            extra_compile_args={
                "cxx": ["-O3", "-std=c++17"],
                "nvcc": [
                    "-O3",
                    "-std=c++17",
                    "-lineinfo",
                    *(
                        ["--ptxas-options=-v"]
                        if os.environ.get("DYQ_PTXAS_VERBOSE", "0") == "1"
                        else []
                    ),
                    "-U__CUDA_NO_HALF_OPERATORS__",
                    "-U__CUDA_NO_HALF_CONVERSIONS__",
                    "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                    "-U__CUDA_NO_HALF2_OPERATORS__",
                    "-gencode=arch=compute_80,code=sm_80",
                ],
            },
        )
    )
    cmdclass["build_ext"] = BuildExtension.with_options(no_python_abi_suffix=False)

setup(
    package_dir={"": "python"},
    packages=find_packages("python"),
    ext_modules=ext_modules,
    cmdclass=cmdclass,
)
