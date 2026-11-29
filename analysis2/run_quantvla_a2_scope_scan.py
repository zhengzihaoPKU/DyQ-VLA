"""Sequential clean-GPU launcher for the 18 singleton A2 scope scans.

The launcher intentionally starts one model at a time.  Every server uses the
same W4 archive, exact production kernels, capture request, and matched-input
collector; only the frozen Prefix A2 layer scope changes.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import socket
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = ROOT / "runs/dyq_method_quantvla_six_plan_scope_v1"


def server_command(args: argparse.Namespace, scope: str) -> list[str]:
    return [
        sys.executable,
        str(ROOT / "dyq_runtime/benchmarks/serve_libero_runtime.py"),
        "--checkpoint", str(args.checkpoint),
        "--archive", str(args.archive),
        "--weight-bits", "4",
        "--capture-reference", str(args.capture_reference),
        "--host", args.host,
        "--port", str(args.port),
        "--activation-bits", "2,4,8",
        "--initial-prefix-bits", "8",
        "--initial-flow-bits", "4",
        "--prefix-a2-layers", scope,
        "--fused-image-preprocess",
        "--fast-output-transform",
        "--mapped-gpu-keepalive-stop",
        "--pinned-output-copy",
        "--raw-shared-memory-transport",
        "--shared-memory-cuda-host-register",
        "--borrow-graph-input-buffers",
        "--parallel-vision-prefix",
        "--skip-masked-vision",
        "--compact-masked-vision",
        "--compact-flow-av-active-tiles",
        "--fused-flow-tiled626-softmax-value-pack",
        "--restore-masked-flow-padding",
        "--compact-language-tokens", "32",
        "--flow-o-variant", "33",
        "--deferred-flow-o-gated-residual",
        "--fused-flow-o-gated-residual-epilogue",
        "--fused-flow-kv",
        "--parallel-flow-q-kv",
        "--fused-bf16-flow-adarms",
        "--fused-flow-down-next-adarms",
        "--a4-flow-splitk-fused-down",
        "--fused-siglip-residual-layernorm",
        "--parallel-siglip-qkv",
        "--a8-prefix-down-dual-plane",
        "--a8-prefix-down-register-quant",
        "--a8-prefix-signed-register-quant",
        "--fused-final-flow-norm",
        "--quantvla-fused-permute-r2-prefix",
        "--quantvla-fused-flow-product-r1",
        "--quantvla-fused-flow-gate-up-r1-epilogue",
        "--quantvla-fused-flow-r2-quant",
        "--quantvla-fused-flow-r2-quant-scope", "all",
        "--quantvla-fused-prefix-r2-quant",
        "--quantvla-fused-flow-norm-r1",
        "--quantvla-fused-flow-r1-permute",
        "--quantvla-fused-flow-r1-permute-scope", "all",
        "--quantvla-fused-flow-norm-r1-r2-quant",
        "--quantvla-deferred-flow-down",
        "--fused-action-projection-euler",
        "--cached-flow-rotary-embeddings",
        "--runtime-flow-bf16-layers", "0,1,3,4,6,7,9,10,12,13,15,16",
        "--rotation-projection-bank", str(args.rotation_projection_bank),
    ]


def wait_for_server(process: subprocess.Popen[bytes], host: str, port: int) -> None:
    deadline = time.monotonic() + 300.0
    while time.monotonic() < deadline:
        return_code = process.poll()
        if return_code is not None:
            raise RuntimeError(f"runtime server exited during startup: {return_code}")
        try:
            with socket.create_connection((host, port), timeout=0.2):
                return
        except OSError:
            time.sleep(0.5)
    raise TimeoutError("runtime server did not listen within 300 seconds")


def stop_server(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=10)


def run_scope(args: argparse.Namespace, scope: str, output: Path) -> None:
    environment = os.environ.copy()
    python_path = [str(ROOT / "dyq_runtime/python"), str(ROOT)]
    if environment.get("PYTHONPATH"):
        python_path.append(environment["PYTHONPATH"])
    environment["PYTHONPATH"] = os.pathsep.join(python_path)
    process = subprocess.Popen(
        server_command(args, scope),
        cwd=ROOT,
        env=environment,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        wait_for_server(process, args.host, args.port)
        subprocess.run(
            [
                sys.executable,
                "-m", "analysis2.quantvla_a2_layer_scan",
                "--host", args.host,
                "--port", str(args.port),
                "--episode-root", str(args.episode_root),
                "--states-per-task", str(args.states_per_task),
                "--output", str(output),
            ],
            cwd=ROOT,
            env=environment,
            check=True,
        )
    finally:
        stop_server(process)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8016)
    parser.add_argument(
        "--checkpoint", type=Path,
        default=ROOT / "models/openpi/pi05_libero_pytorch",
    )
    parser.add_argument(
        "--archive", type=Path,
        default=(
            ROOT / "runs/dyq_runtime_sm80_v2/"
            "pi05_libero_quantvla_quant_only_w4pack_v5_crosssuite_block32_pow2"
        ),
    )
    parser.add_argument(
        "--capture-reference", type=Path,
        default=(
            ROOT / "runs/analysis1/data/references/torch_fp_smoke/"
            "libero_spatial/task_00/init_00_policyseed_0.h5"
        ),
    )
    parser.add_argument(
        "--episode-root", type=Path,
        default=(
            ROOT / "runs/dyq_method_final_confirm_v1/optimized_bf16/episodes"
        ),
    )
    parser.add_argument(
        "--rotation-projection-bank", type=Path,
        default=(
            ROOT / "runs/analysis1_rotation_projection_v1/"
            "quantvla_final_pilot_dev1_val1_p2/rotation_projection_bank.npz"
        ),
    )
    parser.add_argument("--states-per-task", type=int, default=2)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_RUN / "layer_scan")
    parser.add_argument("--layers", default="all")
    args = parser.parse_args()

    layers = (
        tuple(range(18))
        if args.layers.strip().lower() == "all"
        else tuple(int(value) for value in args.layers.split(","))
    )
    if not layers or len(layers) != len(set(layers)) or any(
        value < 0 or value >= 18 for value in layers
    ):
        raise ValueError(f"invalid layer list: {layers}")
    args.output_root.mkdir(parents=True, exist_ok=True)
    for ordinal, layer in enumerate(layers, start=1):
        output = args.output_root / f"layer_{layer:02d}.json"
        if output.exists():
            print(f"skip completed {output}", flush=True)
            continue
        print(f"A2 singleton scope {ordinal}/{len(layers)}: layer {layer}", flush=True)
        run_scope(args, str(layer), output)


if __name__ == "__main__":
    main()
