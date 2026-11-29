"""Sequential clean-GPU scan of mixed A4/A8 denoising schedules.

An F8 request executes A8 only at the listed Euler-flow iterations and A4 at
all other iterations.  The server is restarted for every frozen schedule so a
captured CUDA graph has no runtime branch or scheduling overhead.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

from analysis2.run_quantvla_a2_scope_scan import ROOT, stop_server, wait_for_server


DEFAULT_RUN = ROOT / "runs/dyq_method_quantvla_flow_mixed_a8_v1"


def assert_gpu_idle() -> None:
    output = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,process_name,used_memory",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if output:
        raise RuntimeError(f"GPU has an external compute process:\n{output}")


def server_command(args: argparse.Namespace, schedule: str) -> list[str]:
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
        "--flow-a8-iterations", schedule,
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


def run_schedule(args: argparse.Namespace, schedule: str, output: Path) -> None:
    assert_gpu_idle()
    environment = os.environ.copy()
    python_path = [str(ROOT / "dyq_runtime/python"), str(ROOT)]
    if environment.get("PYTHONPATH"):
        python_path.append(environment["PYTHONPATH"])
    environment["PYTHONPATH"] = os.pathsep.join(python_path)
    log = output.with_suffix(".server.log")
    with log.open("wb") as server_log:
        process = subprocess.Popen(
            server_command(args, schedule),
            cwd=ROOT,
            env=environment,
            stdout=server_log,
            stderr=subprocess.STDOUT,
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
            ROOT / "runs/dyq_method_final_confirm_v1/optimized_bf16/"
            "episodes/libero_spatial"
        ),
    )
    parser.add_argument(
        "--rotation-projection-bank", type=Path,
        default=(
            ROOT / "runs/analysis1_rotation_projection_v1/"
            "quantvla_final_pilot_dev1_val1_p2/rotation_projection_bank.npz"
        ),
    )
    parser.add_argument("--max-episodes", type=int, default=10)
    parser.add_argument("--replans-per-episode", type=int, default=2)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_RUN)
    parser.add_argument(
        "--schedules",
        default="9;8,9;6,7,8,9",
        help="semicolon-separated A8 iteration sets",
    )
    args = parser.parse_args()
    schedules = tuple(value.strip() for value in args.schedules.split(";") if value.strip())
    if not schedules:
        raise ValueError("at least one A8 schedule is required")
    args.output_root.mkdir(parents=True, exist_ok=True)
    for ordinal, schedule in enumerate(schedules, start=1):
        indices = tuple(int(value) for value in schedule.split(","))
        if len(indices) != len(set(indices)) or any(value < 0 or value >= 10 for value in indices):
            raise ValueError(f"invalid Flow-A8 schedule: {schedule}")
        label = "_".join(f"{value:02d}" for value in indices)
        output = args.output_root / f"a8_iterations_{label}_pilot20.json"
        if output.exists():
            print(f"skip completed {output}", flush=True)
            continue
        print(f"Flow-A8 schedule {ordinal}/{len(schedules)}: {schedule}", flush=True)
        run_schedule(args, schedule, output)


if __name__ == "__main__":
    main()
