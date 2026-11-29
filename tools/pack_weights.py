"""Reconstruct the validated DuQuant weights from the public checkpoint."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from runtime.frozen_artifacts import CALIBRATION, verify_archive, verify_calibration


def command(checkpoint: Path, output: Path) -> list[str]:
    return [
        sys.executable,
        str(ROOT / "dyq_runtime/benchmarks/pack_pi05_quantvla_quant_only.py"),
        "--checkpoint", str(checkpoint),
        "--calibration", str(CALIBRATION),
        "--output", str(output),
        "--power-of-two-scales",
        "--quantized-stage", "both",
    ]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    calibration = verify_calibration()
    invocation = command(args.checkpoint.resolve(), args.output.resolve())
    if args.dry_run:
        print(json.dumps({"command": invocation, "calibration": calibration}, indent=2))
        return
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite packed weights: {args.output}")
    env = os.environ.copy()
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONPATH"] = os.pathsep.join([
        str(ROOT), str(ROOT / "dyq_runtime/python"),
        str(ROOT / "upstream/openpi/src"),
        str(ROOT / "upstream/openpi/packages/openpi-client/src"),
    ])
    subprocess.run(invocation, cwd=ROOT, env=env, check=True)
    print(json.dumps({"archive": str(args.output.resolve()), **verify_archive(args.output)}, indent=2))


if __name__ == "__main__":
    main()
