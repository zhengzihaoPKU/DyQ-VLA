"""Explicit RTN research exporter; production weights use pack_weights.py."""

from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "dyq_runtime/python")]

if __name__ == "__main__":
    runpy.run_path(str(ROOT / "dyq_runtime/benchmarks/pack_pi05_runtime.py"), run_name="__main__")
