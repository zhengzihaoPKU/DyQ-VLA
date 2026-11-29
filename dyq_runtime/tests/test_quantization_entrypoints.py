from pathlib import Path
import subprocess
import sys


def test_generic_exporter_requires_explicit_rtn_scope(tmp_path: Path) -> None:
    script = Path(__file__).parents[1] / "benchmarks/pack_pi05_runtime.py"
    output = tmp_path / "packed"
    result = subprocess.run(
        [sys.executable, str(script), "--checkpoint", "missing", "--output", str(output)],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 2
    assert "required: --policy" in result.stderr
    assert not output.exists()


def test_generic_exporter_rejects_duquant_before_loading_checkpoint(tmp_path: Path) -> None:
    script = Path(__file__).parents[1] / "benchmarks/pack_pi05_runtime.py"
    output = tmp_path / "packed"
    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--checkpoint", str(tmp_path / "missing-checkpoint"),
            "--output", str(output),
            "--policy", "quantvla_quant_only",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2
    assert "requires calibrated DuQuant transforms" in result.stderr
    assert "pack_pi05_quantvla_quant_only.py" in result.stderr
    assert "--calibration" in result.stderr
    assert not output.exists()


def test_core_quantization_and_cli_guard_do_not_import_openpi_or_jax(tmp_path: Path) -> None:
    script = Path(__file__).parents[1] / "benchmarks/pack_pi05_runtime.py"
    program = """
import importlib.abc
import runpy
import sys

class BlockPolicyStack(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'openpi', 'jax'}:
            raise AssertionError('Core import reached optional policy stack: ' + fullname)

sys.meta_path.insert(0, BlockPolicyStack())
from dyq_runtime import quantize_weight_w4, pack_model_linears
from dyq_runtime.quantvla_quant_only import fit_duquant_input_transform
import dyq_runtime
assert 'dyq_runtime.libero_policy' not in sys.modules
sys.argv = [sys.argv[1], '--checkpoint', 'missing', '--output', sys.argv[2],
            '--policy', 'quantvla_quant_only']
try:
    runpy.run_path(sys.argv[0], run_name='__main__')
except SystemExit as error:
    assert error.code == 2
else:
    raise AssertionError('Invalid quantization route was accepted')
"""
    result = subprocess.run(
        [sys.executable, "-c", program, str(script), str(tmp_path / "packed")],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "requires calibrated DuQuant transforms" in result.stderr
