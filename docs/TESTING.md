# Testing DyQ-VLA

For a first-time setup, follow [FIRST_RUN.md](FIRST_RUN.md) for system
prerequisites, the locked server/client environments, source dependency patches,
native build, and explicit model/tokenizer cache. The sections below provide
individual checks and the evaluation protocol.

## What has already been run

The reported evaluation is not inferred from unit tests. It was collected in the
real LIBERO simulator with the official PI0.5 policy interface:

- LIBERO-10, all 10 tasks and all 50 initial states per task;
- 500 paired initial states and 1,000 closed-loop episodes;
- 10 flow steps and `replan_steps=5`;
- official OpenPI JAX/Orbax W16A16 baseline: 464/500 successes;
- DyQ-VLA with the frozen DuQuant W4 weights: 482/500 successes.

The exact frozen protocol and aggregate result are:

- [Quantization and evaluation scope](../dyq_method/configs/libero_quantization_scope.json)
- [Controller profile](../dyq_method/configs/libero_controller_profile.json)
- [Paired evaluation results](../results/formal_libero10_500/formal_paired_analysis.json)

The Git repository excludes the 1,000 raw episode HDF5 files, the public PI0.5
checkpoint, and the packed W4 archive. It includes the frozen DuQuant transforms
and rotation projection bank. Follow
[QUANTIZATION_REPRODUCTION.md](QUANTIZATION_REPRODUCTION.md) to download and convert
the public checkpoint, regenerate the W4 archive, verify its hash, and collect a
graph-capture observation. No pre-existing quantized weights or private `runs/`
directory is needed for that procedure. Unit tests, weight reconstruction, runtime
smoke tests, and the full closed-loop benchmark are separate validation levels.

The [2026-11-04 first-run check](../results/first_run_validation_20261104.json)
passed with new dependency environments, public downloads and a newly compiled
runtime: 127 CPU tests, 250 CUDA tests, exact W4 reconstruction, one BF16
reference episode and one dynamic DyQ episode. It reused the host driver,
toolkit, system libraries and managed Python interpreters.

The [2026-11-05 validation](../results/reproduction_validation_20261105.json)
rebuilt the W4 archive and native extension. The final CPU suite passed 208
checks with 313 GPU checks skipped. The GPU-enabled suite passed all 516 checks
before five additional CPU-only projection-bank guard tests were added; those
five passed in the final CPU run, and the runtime core was unchanged. Two
additional GPU residual checks also passed. On 160 frozen observations spanning
all four suites, both plans produced exactly matching action arrays and residual
chunks in 320 requests; the maximum projected-residual difference was 1.49e-8.

New public-launcher runs completed all ten LIBERO-10 tasks at initial state 0:
dynamic 9/10 and fixed-low 10/10 successes. Every success and failure is
retained in the validation record. This run reused dependency
environments and the public checkpoint. It did not rerun the full 500-pair
benchmark, official JAX baseline or formal timing.

## Pinned upstream sources

| Component | Repository | Validated revision |
|---|---|---|
| OpenPI | <https://github.com/Physical-Intelligence/openpi> | `15a9616a00943ada6c20a0f158e3adb39df2ccac` |
| LIBERO | <https://github.com/Lifelong-Robot-Learning/LIBERO> | `f78abd68ee283de9f9be3c8f7e2a9ad60246e95c` |
| QuantVLA reference | <https://github.com/AIoT-MLSys-Lab/QuantVLA> | `9e435e56aac4e743526557e5d9ba6e4fddd6ccca` |
| CUTLASS | <https://github.com/NVIDIA/cutlass> | `ad7b2f5e84fcfa124cb02b91d5bd26d238c0459e` |
| QServe kernels | <https://github.com/mit-han-lab/qserve> | `02b2925aa6fa3b92b06316a1524b7f38922cd9c8` |
| Marlin kernels | <https://github.com/IST-DASLab/marlin> | `1f25790bdd49fba53106164a24666dade68d7c90` |

Use the [pinned source setup](FIRST_RUN.md#fetch-the-source-dependencies-and-apply-the-runtime-patches)
to fetch these revisions and apply the bundled patches. OpenPI already pins
LIBERO as `third_party/libero`. Do not apply patches a second time to an existing
patched checkout.

The OpenPI patch supplies graph-capturable mask construction and deferred-residual
support used by the runtime, together with its SDPA attention option. It does not
modify the JAX policy used for the official baseline. An unpatched upstream
checkout alone is insufficient for the native DyQ path.

Install OpenPI's pinned dependencies using the exact environment commands in
[FIRST_RUN.md](FIRST_RUN.md#install-the-policy-server-environment).
For PyTorch, OpenPI requires Transformers 4.53.2 and replacement model files.
The same guide copies those files into the isolated policy-server environment
after installation. Repeat that copy if Transformers is reinstalled, preserving
copy-mode installation so the shared package cache is not modified.

## Source-level tests

Complete the locked policy-server installation in [FIRST_RUN.md](FIRST_RUN.md)
first; it includes the pinned test packages and local runtime. From the
DyQ-VLA repository root, run tests with that interpreter:

```bash
export DYQ_REPO="$PWD"
export SERVER_PY="$DYQ_REPO/.venv/server/bin/python"

CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu \
  PYTHONPATH="$DYQ_REPO:$DYQ_REPO/dyq_runtime/python:$DYQ_REPO/upstream/openpi/src:$DYQ_REPO/upstream/openpi/packages/openpi-client/src" \
  "$SERVER_PY" -m pytest -q dyq_method/tests dyq_runtime/tests tests
```

The command above runs the complete CPU suite and skips GPU-dependent checks.
The broader Analysis 1/2 suite imports the LIBERO simulator. Its simulator checks
require the separate locked client environment from FIRST_RUN; do not merge the
server and simulator dependency stacks.

The frozen aggregate result can be checked without the simulator:

```bash
"$SERVER_PY" - <<'PY'
import json
from pathlib import Path

result = json.loads(Path(
    "results/formal_libero10_500/formal_paired_analysis.json"
).read_text())
assert result["episodes"] == 500
assert result["official_success"] == 464
assert result["candidate_success"] == 482
assert result["candidate_gpu_audit_all_clean"] is True
print("frozen formal result verified")
PY
```

## Official OpenPI/LIBERO smoke test

The official JAX baseline is a separate evaluation path. It was used in the
frozen paired result above; it has not been rerun as part of the current fresh
environment check. Consult the
[frozen protocol](../dyq_method/configs/libero_quantization_scope.json)
and the pinned upstream [LIBERO example](https://github.com/Physical-Intelligence/openpi/blob/15a9616a00943ada6c20a0f158e3adb39df2ccac/examples/libero/README.md)
for that path. The upstream example has additional client dependencies, including
video-writing and CLI packages, beyond the minimal DyQ client lock.

Unset `JAX_PLATFORMS=cpu` before an official JAX GPU run. The repository's
`config/libero/config.yaml` uses paths relative to this repository root; retain
that working directory when using this configuration. Do not treat a successful
DyQ smoke episode as verification of the official baseline or the paired result.

## Native A100 runtime

The source snapshot does not vendor third-party kernel trees. Restore the pinned
CUTLASS, QServe, and Marlin repositories into:

```text
dyq_runtime/third_party/cutlass
dyq_runtime/third_party/qserve
dyq_runtime/third_party/marlin
```

The [first-run source setup](FIRST_RUN.md#fetch-the-source-dependencies-and-apply-the-runtime-patches)
restores the exact revisions and applies the bundled integration patches.

The CUTLASS patch supplies shared-stage transform and static attention APIs used
by the shipped kernels. The Marlin patch supplies the BF16 entry points used by
the runtime. QServe needs no local patch. Cloning the pinned revisions without
these patches is insufficient to build the native extension.

Build for A100 SM80 with the exact
[locked-environment build command](FIRST_RUN.md#build-and-test-the-native-extension).
It uses CUDA 12.6 and `uv pip install --no-deps --no-build-isolation` to preserve
the frozen dependency stack. To rerun the native tests from the repository root:

```bash
export DYQ_REPO="$PWD"
export SERVER_PY="$DYQ_REPO/.venv/server/bin/python"
PYTHONPATH="$DYQ_REPO:$DYQ_REPO/dyq_runtime/python" \
  "$SERVER_PY" -m pytest -q dyq_runtime/tests/test_native_cuda.py
```

Formal timing must start only after the GPU guard observes five clean samples with no
foreign compute process. Do not use a shared or thermally throttled card for reported
latency.

## Public closed-loop evaluation

Prepare the checkpoint, frozen DuQuant archive and graph-capture observation
using [QUANTIZATION_REPRODUCTION.md](QUANTIZATION_REPRODUCTION.md). The public
launcher fixes the production scope and controller profile. From the repository
root, with the setup environment variables still defined:

```bash
"$SERVER_PY" runtime/run_dyq_vla.py \
  --client-python "$CLIENT_PY" \
  --checkpoint "$DYQ_ARTIFACTS/pi05_libero_pytorch" \
  --archive "$DYQ_ARTIFACTS/duquant_w4" \
  --capture-reference "$DYQ_ARTIFACTS/capture/data/references/torch_fp/libero_spatial/task_00/init_00_policyseed_0.h5" \
  --mode dynamic --suite libero_10 \
  --task-ids 0,1,2,3,4,5,6,7,8,9 --init-indices 0 \
  --output-root "$DYQ_ARTIFACTS/dynamic_ten_tasks"
```

Use `--mode low` or `--mode high` with a new output directory for fixed-plan
controls without action compensation. Available suites are `libero_spatial`,
`libero_object`, `libero_goal` and `libero_10`. Public labels are separate from
the two numeric stage bitwidths preserved in each episode's schedule.

For a larger accuracy comparison, freeze the task/state set and comparison
protocol before running. Include every completed success and failure, keep raw
outputs immutable, and report sample counts and layer scope with the success
rate. A fixed-low run here uses selective Prefix A4; its result cannot be labeled
as an all-layer A4 benchmark. Changes to the Flow bypass or target modules are
separate experiments and are not public mode switches.

A successful smoke run verifies execution. Reproducing a formal success rate
requires its full sample set and matching baseline. Latency comparisons require
an independent timing protocol with GPU isolation and completed warmup.
