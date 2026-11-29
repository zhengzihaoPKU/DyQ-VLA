"""Clean-GPU matched-input screen for component-refined QuantVLA Flow-A8.

Each server captures the same four production plans.  An F8 request either
keeps all packed Flow MLP components at A8 or keeps only GateUp/Down at A8 and
runs the other component at A4.  The scope is fixed before CUDA Graph capture;
there is no replay-time branch, weight copy, or additional model forward.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

from analysis2.run_quantvla_a2_scope_scan import ROOT, stop_server, wait_for_server
from analysis2.run_quantvla_flow_mixed_a8_scan import assert_gpu_idle


DEFAULT_RUN = ROOT / "runs/dyq_method_quantvla_flow_a8_component_v1"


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
        "--prefix-a2-layers", "all",
        "--flow-a2-layers", "none",
        "--flow-a2-iterations", "all",
        "--flow-a8-iterations", "all",
        "--flow-a8-module-scope", scope,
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
        "--flow-qk-variant", "11",
        "--flow-o-variant", "33",
        "--deferred-flow-o-gated-residual",
        "--fused-flow-o-gated-residual-epilogue",
        "--fused-flow-kv",
        "--parallel-flow-q-kv",
        "--parallel-bf16-flow-gate-up",
        "--fused-parallel-bf16-flow-gate-up-product",
        "--deferred-bf16-flow-mlp-residual",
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


def run_scope(args: argparse.Namespace, scope: str) -> None:
    assert_gpu_idle()
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT / "dyq_runtime/python"), str(ROOT), environment.get("PYTHONPATH", "")]
    )
    output = args.output_root / f"scope_{scope}_pilot.json"
    if output.exists():
        raise FileExistsError(f"refusing to overwrite completed screen: {output}")
    log = args.output_root / f"scope_{scope}.server.log"
    with log.open("xb") as server_log:
        process = subprocess.Popen(
            server_command(args, scope), cwd=ROOT, env=environment,
            stdout=server_log, stderr=subprocess.STDOUT,
        )
        try:
            wait_for_server(process, args.host, args.port)
            subprocess.run(
                [
                    sys.executable,
                    "-m", "analysis2.quantvla_six_plan_profile",
                    "--host", args.host,
                    "--port", str(args.port),
                    "--episode-root", str(args.episode_root),
                    "--output", str(output),
                    "--max-episodes", str(args.max_episodes),
                    "--max-replans-per-episode", str(args.replans_per_episode),
                    "--switch-audit-states", "2",
                ],
                cwd=ROOT,
                env=environment,
                check=True,
            )
        finally:
            stop_server(process)
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        try:
            assert_gpu_idle()
            return
        except RuntimeError:
            time.sleep(0.5)
    assert_gpu_idle()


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
        default=ROOT / "runs/dyq_runtime_sm80_v2/pi05_libero_quantvla_quant_only_w4pack_v5_crosssuite_block32_pow2",
    )
    parser.add_argument(
        "--capture-reference", type=Path,
        default=ROOT / "runs/analysis1/data/references/torch_fp_smoke/libero_spatial/task_00/init_00_policyseed_0.h5",
    )
    parser.add_argument(
        "--episode-root", type=Path,
        default=ROOT / "runs/dyq_method_final_confirm_v1/optimized_bf16/episodes/libero_spatial",
    )
    parser.add_argument(
        "--rotation-projection-bank", type=Path,
        default=ROOT / "runs/analysis1_rotation_projection_v1/quantvla_final_pilot_dev1_val1_p2/rotation_projection_bank.npz",
    )
    parser.add_argument("--max-episodes", type=int, default=10)
    parser.add_argument("--replans-per-episode", type=int, default=2)
    parser.add_argument("--scopes", default="all,gate_up,down")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_RUN)
    args = parser.parse_args()
    scopes = tuple(value.strip() for value in args.scopes.split(",") if value.strip())
    if not scopes or len(scopes) != len(set(scopes)):
        raise ValueError("scopes must be a nonempty unique list")
    if not set(scopes).issubset({"all", "gate_up", "down"}):
        raise ValueError(f"invalid scopes: {scopes}")
    args.output_root.mkdir(parents=True, exist_ok=False)
    for scope in scopes:
        print(f"Flow-A8 component scope: {scope}", flush=True)
        run_scope(args, scope)


if __name__ == "__main__":
    main()
