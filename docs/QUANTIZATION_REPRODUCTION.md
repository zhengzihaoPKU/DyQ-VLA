# Rebuild the DuQuant W4 archive

The production archive is generated from the public PI0.5-LIBERO BF16 checkpoint
and the frozen calibration files in
[`config/quantization/pi05_libero_duquant`](../config/quantization/pi05_libero_duquant).
An existing quantized checkpoint or the authors' `runs/` directory is not required.
The calibration files contain input transforms and the rotation projection bank;
they do not contain the model weights or calibration camera images.

The frozen transform is smoothing, R1, zigzag permutation, and R2, with a
per-group local-error choice that retains identity or smoothing only in some
groups. It uses block size 32. Packing uses W4 MSE scale search restricted to
powers of two. The public builder below selects this exact recipe and verifies
the final packed-weight hash.

The parameters were fitted from 40 fixed observations from the original
JAX-FP Spatial and LIBERO-10 reference trajectories. Sampling new observations
and fitting new transforms creates another quantized model, even if its request
count is also 40. Reproducing the frozen weights uses the included parameters.

## Environment and public checkpoint

First complete [FIRST_RUN.md](FIRST_RUN.md), including the pinned source patches,
separate server/client environments, Transformers replacements, native build, and
public tokenizer/checkpoint downloads. Use the Python 3.11 policy-server
environment for conversion and packing. Run the commands below from this
repository root. They require an idle CUDA GPU; the validated target is an A100
40 GB. Keep enough disk space for the public JAX checkpoint, the 7.2 GB converted
checkpoint, and the approximately 1.0 GB W4 archive.

```bash
export DYQ_REPO="$PWD"
export DYQ_ARTIFACTS="$DYQ_REPO/runs/reproduction"
export OPENPI_DATA_HOME="$DYQ_REPO/cache/openpi"
export SERVER_PY="$DYQ_REPO/.venv/server/bin/python"
export CLIENT_PY="$DYQ_REPO/.venv/client/bin/python"
export PYTHONNOUSERSITE=1
export JAX_PLATFORMS=cpu
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export LIBERO_CONFIG_PATH="$DYQ_REPO/config/libero"
export PATH="$DYQ_REPO/.venv/server/bin:$PATH"
export PYTHONPATH="$DYQ_REPO:$DYQ_REPO/dyq_runtime/python:$DYQ_REPO/upstream/openpi/src:$DYQ_REPO/upstream/openpi/packages/openpi-client/src"
mkdir -p "$DYQ_ARTIFACTS" "$OPENPI_DATA_HOME"
```

Download the original public checkpoint with OpenPI and invoke its pinned
converter. The explicit asset copy preserves the LIBERO normalization statistics;
the pinned converter does not reliably copy assets from the checkpoint root.

```bash
"$SERVER_PY" - <<'PY'
import os
from pathlib import Path
import shutil
import subprocess
import sys
from openpi.shared import download

root = Path(os.environ["DYQ_REPO"])
source = Path(download.maybe_download(
    "gs://openpi-assets/checkpoints/pi05_libero", token="anon",
    session_kwargs={"trust_env": True},
))
output = Path(os.environ["DYQ_ARTIFACTS"]) / "pi05_libero_pytorch"
if output.exists():
    raise FileExistsError(f"Use a new output directory: {output}")
subprocess.run([
    sys.executable, str(root / "upstream/openpi/examples/convert_jax_model_to_pytorch.py"),
    "--checkpoint-dir", str(source), "--config-name", "pi05_libero",
    "--output-path", str(output), "--precision", "bfloat16",
], check=True)
shutil.copytree(source / "assets", output / "assets", dirs_exist_ok=True)
print(output)
PY
```

The original converted `model.safetensors` had this SHA-256:

```text
08450241da9ca30cc177810f602c4f45cb57560c69b3db58823eaa29b110ca1d
```

The upstream converter randomly initializes the unused expert language-model
head, so a fresh conversion can have a different whole-file hash. The pinned
PI0.5 policy calls `gemma_expert.model`, not `gemma_expert.lm_head`.
The dedicated exporter first checks the whole-file hash. If it differs, it
requires the shipped canonical tensor fingerprint:

```text
11ba5444c58a8f59f69110027d0433b03f261eaed55d63d7f4d8b679872bf1b0
```

This fingerprint checks every tensor name, shape, dtype, the tied-weight metadata,
and all inference-weight bytes. Only the values of
`paligemma_with_expert.gemma_expert.lm_head.weight` are excluded; its descriptor
still participates. A changed inference tensor is rejected. After a successful
check, the exporter binds the output manifest and copied calibration to the new
checkpoint's actual whole-file hash and retains the original hash as provenance.
Do not edit hashes to bypass verification. A different inference checkpoint
requires new calibration.

At runtime, the W4 server requires the supplied checkpoint's exact whole-file
hash to match the archive manifest before loading the policy onto the GPU. Keep
each converted checkpoint with the archive generated from it. If you convert
again, regenerate its matching archive, even when only the unused head changed.

## Build the quantized weights

Stop any policy server before packing, because the exporter requires an idle GPU.
The output directory must not already exist.

```bash
"$SERVER_PY" tools/pack_weights.py \
  --checkpoint "$DYQ_ARTIFACTS/pi05_libero_pytorch" \
  --output "$DYQ_ARTIFACTS/duquant_w4"
```

The output contains `model.w4pack`, its index, `runtime_manifest.json`,
`transform_manifest.json`, the transform tensors, and `pack_report.json`. Keep all
of these together. The runtime verifies that the transforms belong to the packed
archive. The rotation projection bank remains in the checked-in calibration
directory and is supplied separately to the runtime.

The frozen `model.w4pack` hash is:

```text
8345ea3ee180455364be9069a309c35a38e7111a35718eed7b9fb0523565c878
```

```bash
sha256sum --check <<EOF
8345ea3ee180455364be9069a309c35a38e7111a35718eed7b9fb0523565c878  $DYQ_ARTIFACTS/duquant_w4/model.w4pack
EOF
```

Only the packed binary is compared to this historical hash. Runtime metadata
includes output-independent provenance such as source paths and calibration
manifest hashes, which can differ after anonymizing paths. A matching weight hash
establishes weight reconstruction, not reproduction of the reported success rate
or latency.

The [baseline first-run validation record](../results/first_run_validation_20261104.json)
records fresh public downloads, new dependency environments, exact W4
reconstruction, a native build, and successful BF16 and dynamic DyQ smoke
episodes. The DyQ episode completed 52 replans: 19 using the selective
low-precision plan and 33 using the higher-precision plan. The host driver,
CUDA toolkit, system libraries and Python interpreters were reused. That check
did not refit calibration or rerun the formal benchmark.

The [2026-11-05 validation](../results/reproduction_validation_20261105.json)
used the public builder above to regenerate the same W4 binary in 78.72 seconds
from the original converted checkpoint. The new native build and 320-request
comparison matched production actions exactly. The public launcher then
completed ten LIBERO-10 tasks at initial state 0 in each mode: dynamic 9/10,
fixed-low 10/10. This run reused the installed dependencies and checkpoint;
it is separate from the fresh-download check and is not a full benchmark rerun.
See [TESTING.md](TESTING.md) for validation scope.

## Generate a graph-capture observation

The runtime also needs an HDF5 observation to initialize its static graphs. Generate
it from LIBERO; it is not part of weight calibration and does not require the
original authors' recorded episodes. Run from this repository root so that the
relative paths in `config/libero/config.yaml` resolve correctly.

In the server terminal, with the same environment variables as above:

```bash
"$SERVER_PY" -m analysis1.server \
  --checkpoint "$DYQ_ARTIFACTS/pi05_libero_pytorch" \
  --host 127.0.0.1 --port 8001 --weight-bits 16
```

In a second terminal, change to the repository root and use the separate LIBERO
client interpreter explicitly:

```bash
export DYQ_REPO="$PWD"
export DYQ_ARTIFACTS="$DYQ_REPO/runs/reproduction"
export CLIENT_PY="$DYQ_REPO/.venv/client/bin/python"
export PYTHONNOUSERSITE=1
export PYTHONPATH="$DYQ_REPO:$DYQ_REPO/upstream/openpi/packages/openpi-client/src:$DYQ_REPO/upstream/openpi/third_party/libero"
export LIBERO_CONFIG_PATH="$DYQ_REPO/config/libero"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
"$CLIENT_PY" -m analysis1.collect reference \
  --host 127.0.0.1 --port 8001 \
  --suite libero_spatial --task-ids 0 --init-indices 0 \
  --backend-label torch_fp --output-root "$DYQ_ARTIFACTS/capture"
```

This writes:

```text
runs/reproduction/capture/data/references/torch_fp/libero_spatial/task_00/init_00_policyseed_0.h5
```

Stop the BF16 server before starting the DyQ runtime. In the policy-server
terminal, preserve the environment variables above and run:

```bash
"$SERVER_PY" runtime/run_dyq_vla.py \
  --client-python "$CLIENT_PY" \
  --checkpoint "$DYQ_ARTIFACTS/pi05_libero_pytorch" \
  --archive "$DYQ_ARTIFACTS/duquant_w4" \
  --capture-reference "$DYQ_ARTIFACTS/capture/data/references/torch_fp/libero_spatial/task_00/init_00_policyseed_0.h5" \
  --mode dynamic --suite libero_10 \
  --task-ids 0 --init-indices 0 \
  --output-root "$DYQ_ARTIFACTS/dyq_smoke"
```

The launcher uses the frozen controller profile and rotation projection bank,
starts the server, runs the separate simulator client and stops the server on
completion. Add `--dry-run` to inspect the command before execution. Use a new
output directory for every run.

For fixed-plan controls, replace `--mode dynamic` with `--mode low` or
`--mode high` and select a new output directory. Both fixed modes disable action
compensation. The mode labels preserve the scope described in the
[README](../README.md#public-modes-and-numerical-scope); they do not apply one
bitwidth to every model layer. Numeric Prefix and Flow bits remain recorded in
the HDF5 schedule.

This command evaluates one initial state. Larger evaluations must specify the
complete task and initial-state sets, retain failures, and use the same protocol
for every compared method. A smoke success does not establish the historical
success rate or a new performance result.

## New calibration is a separate experiment

The supplied calibration, archive hash, controller profile and rotation
projection are one frozen configuration. New model weights, reference
observations, transform choices, layer scopes or scale rules require new
calibration and validation. The production entrypoints intentionally verify the
frozen contract instead of silently accepting such a variant. Keep new research
artifacts separate and do not overwrite the frozen evidence.
