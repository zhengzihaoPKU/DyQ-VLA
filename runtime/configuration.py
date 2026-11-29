"""Build public inference and evaluation commands."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

from runtime.presentation import PLAN_ALIASES


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "runtime/configs/dyq_vla_runtime.json"
PROFILE_PATH = ROOT / "dyq_method/configs/libero_controller_profile.json"
PROFILE_SHA256 = "a214ee8780ce7f923c21b104d8488636670218d1ca0a2e3b1b9fca3544adacda"
PROJECTION_BANK_PATH = ROOT / "config/quantization/pi05_libero_duquant/rotation_projection_bank.npz"
PROJECTION_BANK_SHA256 = "feb5fb8629befeea8ffdb119a82deb849b976dab349a265ae988c80d20adeffd"
SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")


def load_configuration() -> dict:
    config = json.loads(CONFIG_PATH.read_text())
    if config.get("schema") != "dyq-validated-runtime-v1":
        raise ValueError("Unsupported public runtime configuration")
    actual = hashlib.sha256(PROFILE_PATH.read_bytes()).hexdigest()
    if actual != PROFILE_SHA256:
        raise ValueError("The validated controller profile changed. Use the supplied profile.")
    if config["controller_profile_sha256"] != PROFILE_SHA256:
        raise ValueError("The public configuration must identify the validated controller profile")
    if config["rotation_projection_bank_sha256"] != PROJECTION_BANK_SHA256:
        raise ValueError("The public configuration must identify the validated rotation projection bank")
    plans = {
        item["name"]: (item["prefix_bits"], item["flow_bits"])
        for item in config["plans"]
    }
    if plans != PLAN_ALIASES:
        raise ValueError("Display aliases must preserve the validated per-stage precision")
    return config


def absolute_path(value: str) -> Path:
    return Path(value).expanduser().resolve()


def interpreter_path(value: str) -> Path:
    # Resolving venv/bin/python symlinks would silently discard that environment.
    return Path(os.path.abspath(Path(value).expanduser()))


def add_server_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--checkpoint", type=absolute_path, required=True)
    parser.add_argument("--archive", type=absolute_path, required=True)
    parser.add_argument("--capture-reference", type=absolute_path, required=True)
    parser.add_argument(
        "--rotation-projection-bank", type=absolute_path,
        default=PROJECTION_BANK_PATH,
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8125)
    parser.add_argument("--dry-run", action="store_true", help="print commands without loading models")


def server_command(args: argparse.Namespace, python: str | Path | None = None) -> list[str]:
    config = load_configuration()
    fields = {name: str(getattr(args, name)) for name in (
        "checkpoint", "archive", "capture_reference", "rotation_projection_bank", "host", "port"
    )}
    return [
        str(python or sys.executable),
        str(ROOT / "dyq_runtime/benchmarks/serve_libero_runtime.py"),
        *(item.format_map(fields) for item in config["server_arguments"]),
    ]


def client_command(args: argparse.Namespace) -> list[str]:
    load_configuration()
    plans = "low,high" if args.mode == "dynamic" else args.mode
    command = [
        str(args.client_python), str(ROOT / "dyq_runtime/benchmarks/benchmark_libero_closed_loop.py"),
        "--host", args.host, "--port", str(args.port), "--suite", args.suite,
        "--task-ids", args.task_ids, "--init-indices", args.init_indices,
        "--plans", plans, "--selector", "dyq_clean" if args.mode == "dynamic" else "fixed",
        "--run-label", f"dyq_vla_{args.mode}",
        "--shared-memory-transport", "--server-side-image-preprocess",
        "--compact-eval-output", "--output-root", str(args.output_root),
    ]
    if args.mode == "dynamic":
        command.extend(["--dyq-profile", str(PROFILE_PATH)])
    return command


def environment() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(map(str, (
        ROOT, ROOT / "dyq_runtime/python", ROOT / "upstream/openpi/src",
        ROOT / "upstream/openpi/packages/openpi-client/src", ROOT / "upstream/openpi/third_party/libero",
    )))
    env["LIBERO_CONFIG_PATH"] = str(ROOT / "config/libero")
    env["PYTHONNOUSERSITE"] = "1"
    env.setdefault("JAX_PLATFORMS", "cpu")
    env.setdefault("MUJOCO_GL", "egl")
    env.setdefault("PYOPENGL_PLATFORM", "egl")
    return env


def verify_projection_bank(path: str | Path) -> dict[str, str]:
    path = Path(path)
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != PROJECTION_BANK_SHA256:
        raise ValueError(
            "Rotation projection bank SHA-256 differs from the validated production configuration: "
            f"expected {PROJECTION_BANK_SHA256}, got {actual}. Use the supplied rotation projection bank."
        )
    return {"rotation_projection_bank": str(path.resolve()), "rotation_projection_bank_sha256": actual}


def validate_inputs(args: argparse.Namespace):
    load_configuration()
    for file in (args.checkpoint / "model.safetensors", args.capture_reference, args.rotation_projection_bank):
        if not file.is_file():
            raise FileNotFoundError(file)
    from runtime.frozen_artifacts import verify_archive
    projection = verify_projection_bank(args.rotation_projection_bank)
    return {
        **verify_archive(args.archive), **projection,
        "controller_profile": str(PROFILE_PATH), "controller_profile_sha256": PROFILE_SHA256,
    }
