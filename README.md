# DyQ-VLA

Dynamic quantization and compensation for PI0.5-LIBERO on NVIDIA A100.

Fixes quantization and evaluation reproducibility.

## Run from a fresh checkout

1. Follow [FIRST_RUN.md](docs/FIRST_RUN.md) to install the pinned server and
   simulator environments, fetch the source dependencies, and build the runtime.
2. Follow [QUANTIZATION_REPRODUCTION.md](docs/QUANTIZATION_REPRODUCTION.md) to
   download the public model, reconstruct the frozen DuQuant weights, and
   collect a graph-capture observation.
3. Use `runtime/run_dyq_vla.py` for evaluation. It starts the policy server,
   runs the simulator client, and stops the server when the run finishes.

No pre-existing quantized weights or private experiment directory is needed.
The package includes frozen calibration parameters; it reconstructs the model
weights from the public checkpoint and verifies the resulting archive hash.

## Public modes and numerical scope

| Mode | Selection | Action compensation |
|---|---|---|
| `dynamic` | Original controller selects `low` or `high` for each query | Original production compensation |
| `low` | Fixed selective low-precision plan | Disabled |
| `high` | Fixed higher-precision plan | Disabled |

The `low` plan uses A4 for Prefix Gate/Up projections in layers 12–17; other
packed Prefix modules use A8. The `high` plan uses A8 for all packed Prefix
modules. Both plans use A4 in the packed Flow MLPs. Flow layers
0, 1, 3, 4, 6, 7, 9, 10, 12, 13, 15 and 16 retain the original BF16 bypass.
Vision and attention retain BF16. The two plans share one DuQuant W4 archive.

The frozen weight recipe uses block size 32 and power-of-two scales. The archive,
transforms and original controller profile form one validated configuration.
Changing a display name never changes these settings. Traces retain separate
numeric Prefix and Flow bitwidth fields for reproducibility.

## Validation

See [TESTING.md](docs/TESTING.md) for validation results and commands.
