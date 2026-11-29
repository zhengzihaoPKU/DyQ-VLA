# First-time setup for the A100 reproduction path

Start here from a fresh source checkout. This guide installs the two Python
environments, fetches the pinned dependencies, builds the runtime, and prepares
the public downloads used by [QUANTIZATION_REPRODUCTION.md](QUANTIZATION_REPRODUCTION.md).
It does not require a pre-existing quantized checkpoint, compiled extension, or
the authors' Python environments.

The setup and frozen artifact recipe were validated on 2026-11-04 on Linux
with an A100 40 GB and CUDA 12.6; see the
[baseline validation record](../results/first_run_validation_20261104.json).
That check used fresh Python dependencies, public model/tokenizer downloads into
an empty cache, and a newly compiled runtime. It regenerated the exact W4
archive, passed 127 CPU and 250 CUDA tests, and completed successful BF16 and
DyQ smoke episodes. The host driver, toolkit, system libraries and managed
Python interpreters were reused.

The [2026-11-05 validation](../results/reproduction_validation_20261105.json)
separately rebuilt the weights and native extension, compared 320 requests with
the production baseline, and completed dynamic and fixed-low runs across all
ten LIBERO-10 tasks at initial state 0 (9/10 and 10/10 successes). It reused
the installed dependencies and public checkpoint; the fresh dependency and
download check is the earlier record above. These checks do not establish the
full benchmark success rate or performance. This procedure uses the included
frozen calibration parameters. See [TESTING.md](TESTING.md) for scope.

## Machine requirements

- Linux x86_64 with one NVIDIA A100 40 GB exposed to the operating system or
  container, a working NVIDIA driver, and EGL rendering support. The runtime is
  specialized for SM80. Its GPU guard queries `nvidia-smi`; setting
  `CUDA_VISIBLE_DEVICES` alone does not hide additional GPUs from that guard.
- A real CUDA 12.6 toolkit, including `nvcc`, headers, and libraries. The NVIDIA
  Python wheels installed by PyTorch/JAX do not replace this toolkit.
- Git, `uv`, a C/C++ build toolchain, Ninja, Linux headers, FFmpeg, EGL/OpenGL
  libraries, and network access to GitHub, PyPI, the PyTorch wheel index, and
  Google Cloud Storage. On Ubuntu, the host packages include `build-essential`,
  `ninja-build`, `linux-libc-dev`, `ffmpeg`, `libegl1`, and `libgl1`.
- At least 64 GB host RAM and approximately 80 GB free disk space for dependency
  downloads and caches, both Python environments, the 12.4 GB original
  checkpoint, its converted copy, the W4 archive, and build products.

Install `uv` using its [official installation instructions](https://docs.astral.sh/uv/getting-started/installation/)
if it is not already available. Run all commands below from the repository root.
Use a fresh checkout for the patch steps; applying a patch twice is an error.

```bash
export DYQ_REPO="$PWD"
export DYQ_ARTIFACTS="$DYQ_REPO/runs/reproduction"
export OPENPI_DATA_HOME="$DYQ_REPO/cache/openpi"
export UV_CACHE_DIR="$DYQ_REPO/cache/uv"
export SERVER_PY="$DYQ_REPO/.venv/server/bin/python"
export CLIENT_PY="$DYQ_REPO/.venv/client/bin/python"
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
export GIT_LFS_SKIP_SMUDGE=1
export JAX_PLATFORMS=cpu
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export LIBERO_CONFIG_PATH="$DYQ_REPO/config/libero"
export CUDA_HOME=/usr/local/cuda-12.6
mkdir -p "$DYQ_ARTIFACTS" "$OPENPI_DATA_HOME" "$UV_CACHE_DIR"
uv --version
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"$CUDA_HOME/bin/nvcc" --version
```

Set `CUDA_HOME` to the actual CUDA 12.6 installation if its location differs.
`JAX_PLATFORMS=cpu` keeps checkpoint conversion and the PyTorch runtime from
creating an unnecessary JAX GPU context. Unset it when running the separate
official JAX GPU baseline.

## Fetch the source dependencies and apply the runtime patches

The dependency sources are intentionally fetched from the pinned upstream
commits below instead of being vendored in this repository. Removing the old
vendored copies does not remove a required installation step: a fresh checkout
needs these downloads and the checked-in patches before environment setup or
native compilation. The patches contain the runtime's changes to those exact
upstream revisions.

```bash
mkdir -p upstream dyq_runtime/third_party
git init upstream/openpi
git -C upstream/openpi remote add origin https://github.com/Physical-Intelligence/openpi.git
git -C upstream/openpi fetch --depth 1 origin 15a9616a00943ada6c20a0f158e3adb39df2ccac
git -C upstream/openpi checkout --detach FETCH_HEAD
git -C upstream/openpi submodule update --init third_party/libero
test "$(git -C upstream/openpi/third_party/libero rev-parse HEAD)" = \
  f78abd68ee283de9f9be3c8f7e2a9ad60246e95c
git -C upstream/openpi apply --check "$DYQ_REPO/patches/openpi-runtime-15a9616.patch"
git -C upstream/openpi apply "$DYQ_REPO/patches/openpi-runtime-15a9616.patch"

git init dyq_runtime/third_party/cutlass
git -C dyq_runtime/third_party/cutlass remote add origin https://github.com/NVIDIA/cutlass.git
git -C dyq_runtime/third_party/cutlass fetch --depth 1 origin ad7b2f5e84fcfa124cb02b91d5bd26d238c0459e
git -C dyq_runtime/third_party/cutlass checkout --detach FETCH_HEAD
git -C dyq_runtime/third_party/cutlass apply --check "$DYQ_REPO/patches/cutlass-runtime-ad7b2f5.patch"
git -C dyq_runtime/third_party/cutlass apply "$DYQ_REPO/patches/cutlass-runtime-ad7b2f5.patch"

git init dyq_runtime/third_party/qserve
git -C dyq_runtime/third_party/qserve remote add origin https://github.com/mit-han-lab/qserve.git
git -C dyq_runtime/third_party/qserve fetch --depth 1 origin 02b2925aa6fa3b92b06316a1524b7f38922cd9c8
git -C dyq_runtime/third_party/qserve checkout --detach FETCH_HEAD

git init dyq_runtime/third_party/marlin
git -C dyq_runtime/third_party/marlin remote add origin https://github.com/IST-DASLab/marlin.git
git -C dyq_runtime/third_party/marlin fetch --depth 1 origin 1f25790bdd49fba53106164a24666dade68d7c90
git -C dyq_runtime/third_party/marlin checkout --detach FETCH_HEAD
git -C dyq_runtime/third_party/marlin apply --check "$DYQ_REPO/patches/marlin-runtime-1f25790.patch"
git -C dyq_runtime/third_party/marlin apply "$DYQ_REPO/patches/marlin-runtime-1f25790.patch"
```

The patches provide the model and kernel interfaces needed by this runtime.
The pinned LIBERO checkout contains the simulator assets, BDDL task definitions,
and initial-state files. A LIBERO demonstration dataset download is not required
for reference collection or closed-loop evaluation.

## Install the policy-server environment

Use OpenPI's committed lockfile rather than resolving current package versions.
The supplemental test/build packages below use fixed, tested versions.
Installing the local runtime with `--no-deps` preserves that stack.

```bash
UV_PROJECT_ENVIRONMENT="$DYQ_REPO/.venv/server" UV_LINK_MODE=copy \
  uv sync --project "$DYQ_REPO/upstream/openpi" --frozen --no-dev --python 3.11

UV_LINK_MODE=copy uv pip install --python "$SERVER_PY" --no-deps \
  pytest==8.3.5 iniconfig==2.1.0 pluggy==1.6.0 \
  setuptools==80.9.0 wheel==0.45.1

UV_LINK_MODE=copy uv pip install --python "$SERVER_PY" \
  --no-deps --no-build-isolation -e ./dyq_runtime
uv pip check --python "$SERVER_PY"

export PATH="$DYQ_REPO/.venv/server/bin:$CUDA_HOME/bin:$PATH"
export PYTHONPATH="$DYQ_REPO:$DYQ_REPO/dyq_runtime/python:$DYQ_REPO/upstream/openpi/src:$DYQ_REPO/upstream/openpi/packages/openpi-client/src"
```

OpenPI needs its patched Transformers replacement files. Copy them after the
environment installation; repeat this step if Transformers is reinstalled.
Copy-mode installation above prevents these edits from changing shared cache
files through hardlinks.

```bash
"$SERVER_PY" - <<'PY'
import os
from pathlib import Path
import shutil
import transformers

assert transformers.__version__ == "4.53.2", transformers.__version__
source = Path(os.environ["DYQ_REPO"]) / "upstream/openpi/src/openpi/models_pytorch/transformers_replace"
shutil.copytree(source, Path(transformers.__file__).resolve().parent, dirs_exist_ok=True)
PY

"$SERVER_PY" - <<'PY'
import torch
from openpi.policies import policy_config
from openpi.training import config
from dyq_runtime.quantvla_quant_only import DuQuantInputTransform

assert torch.__version__.split("+")[0] == "2.7.1", torch.__version__
assert torch.cuda.is_available(), "CUDA is unavailable to PyTorch"
assert torch.cuda.get_device_capability() == (8, 0), "This runtime requires SM80"
print(torch.cuda.get_device_name(), torch.version.cuda)
PY
```

## Install the separate LIBERO client environment

The simulator uses Python 3.8.20 and its own locked dependencies. Do not install
these into the policy-server environment. Its CPU PyTorch wheel only loads
LIBERO initial states; rendering still uses the NVIDIA EGL libraries.

```bash
uv venv --python 3.8.20 "$DYQ_REPO/.venv/client"
UV_LINK_MODE=copy uv pip install --python "$CLIENT_PY" \
  --index-strategy unsafe-best-match -r requirements/reproduction-client.txt
UV_LINK_MODE=copy uv pip install --python "$CLIENT_PY" --no-deps \
  -e upstream/openpi/packages/openpi-client -e upstream/openpi/third_party/libero
uv pip check --python "$CLIENT_PY"

"$CLIENT_PY" - <<'PY'
import h5py
import mujoco
import robosuite
from libero.libero import benchmark
from openpi_client import websocket_client_policy

print("LIBERO task suites:", sorted(benchmark.get_benchmark_dict()))
PY
```

`unsafe-best-match` is limited here to the fully pinned requirements, because the
exact `torch==1.11.0+cpu` wheel is served by the PyTorch CPU wheel index. It is not
an instruction to install arbitrary unpinned dependencies from multiple indexes.

## Build and test the native extension

Stop any policy server before GPU tests or artifact packing. Keep the same shell
variables and use the explicit server interpreter:

```bash
export TORCH_CUDA_ARCH_LIST=8.0
export MAX_JOBS=4
DYQ_BUILD_CUDA=1 UV_LINK_MODE=copy uv pip install --python "$SERVER_PY" \
  --no-deps --no-build-isolation --reinstall-package dyq-runtime -e ./dyq_runtime

"$SERVER_PY" -m pytest -q dyq_runtime/tests/test_native_cuda.py
```

The source-level test command is in [TESTING.md](TESTING.md#source-level-tests).
Do not report formal latency from a shared GPU or from compilation/warmup.

## Fetch public assets, then reconstruct and run

The model and tokenizer are separate downloads. Prefetch both into the explicit
cache so that startup does not depend on an existing user's tokenizer cache.
These public assets do not require a Hugging Face token.

```bash
"$SERVER_PY" - <<'PY'
from openpi.shared import download

print(download.maybe_download(
    "gs://big_vision/paligemma_tokenizer.model", token="anon",
    session_kwargs={"trust_env": True},
))
print(download.maybe_download(
    "gs://openpi-assets/checkpoints/pi05_libero", token="anon",
    session_kwargs={"trust_env": True},
))
PY
```

`trust_env=True` makes the downloader respect existing HTTP(S) proxy environment
variables; it does not require a proxy.

Continue with [QUANTIZATION_REPRODUCTION.md](QUANTIZATION_REPRODUCTION.md):

1. Convert the downloaded checkpoint and copy its normalization assets.
2. Generate and verify the DuQuant W4 archive using the included calibration.
3. Start the BF16 server with `"$SERVER_PY"`; collect a graph-capture observation
   in another terminal with `"$CLIENT_PY"` and the client `PYTHONPATH` shown there.
4. Stop the BF16 server, then run `runtime/run_dyq_vla.py --mode dynamic`
   with the explicit `--client-python "$CLIENT_PY"` and prepared artifact paths.

The artifact guide uses `"$SERVER_PY"` and `"$CLIENT_PY"` explicitly. Recreate the
root/cache/environment variables in any new terminal, keep the working directory
at the repository root, and keep the two environments separate.

Completion means a successful W4 hash check and a completed closed-loop smoke
episode, not merely a server that started or passing unit tests. One smoke
episode does not reproduce the full 500-pair accuracy or latency evaluation.
