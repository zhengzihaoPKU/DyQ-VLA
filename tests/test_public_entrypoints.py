"""Protect the original inference recipe from public naming/launcher changes."""

import argparse
import ast
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from runtime import configuration
from runtime.presentation import parse_plans, validate_run_label


def arguments(tmp_path, mode="dynamic"):
    return argparse.Namespace(
        checkpoint=tmp_path / "checkpoint", archive=tmp_path / "archive",
        capture_reference=tmp_path / "capture.npz", rotation_projection_bank=tmp_path / "projection.npz",
        host="127.0.0.1", port=8125, server_python=Path(sys.executable),
        client_python=tmp_path / "client/bin/python", output_root=tmp_path / "results",
        mode=mode, suite="libero_10", task_ids="all", init_indices="0",
    )


def option(command, name):
    return command[command.index(name) + 1]


def test_server_argv_matches_original_production_recipe(tmp_path):
    # Extract the independent historical builder without importing GPU or LIBERO
    # dependencies. The public implementation reads JSON, not this helper.
    historical = ROOT / "analysis2/run_quantvla_flow_a8_component_scan.py"
    tree = ast.parse(historical.read_text())
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "server_command")
    namespace = {"argparse": argparse, "sys": sys, "ROOT": ROOT}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(historical), "exec"), namespace)
    args = arguments(tmp_path)
    expected = namespace["server_command"](args, "down")
    # Original production prefix restriction; capture only the two plans used by
    # that controller. Removing unused graph captures does not alter their math.
    expected[expected.index("--activation-bits") + 1] = "4,8"
    expected.extend([
        "--prefix-a4-module-scope", "gate_up", "--prefix-a4-layers", "12,13,14,15,16,17",
        "--precision-plans", "low,high",
    ])
    assert configuration.server_command(args) == expected
    assert option(expected, "--initial-prefix-bits") == "8"
    assert option(expected, "--initial-flow-bits") == "4"


@pytest.mark.parametrize("mode,plans,selector", [
    ("dynamic", ((4, 4), (8, 4)), "dyq_clean"),
    ("low", ((4, 4),), "fixed"), ("high", ((8, 4),), "fixed"),
])
def test_public_modes_preserve_stage_bits(tmp_path, mode, plans, selector):
    args = arguments(tmp_path, mode)
    command = configuration.client_command(args)
    assert parse_plans(option(command, "--plans")) == plans
    assert option(command, "--selector") == selector
    assert option(command, "--run-label") == "dyq_vla_" + mode
    assert option(command, "--output-root") == str(args.output_root)
    assert ("--dyq-profile" in command) == (mode == "dynamic")
    if mode == "dynamic":
        assert option(command, "--dyq-profile") == str(configuration.PROFILE_PATH)
    assert not any("P8F4" in part or "P4F4" in part for part in command)


@pytest.mark.parametrize("suite", configuration.SUITES)
def test_public_dry_run_without_installed_dependencies(tmp_path, suite):
    command = [
        sys.executable, "-S", str(ROOT / "runtime/run_dyq_vla.py"),
        "--checkpoint", "checkpoint", "--archive", "archive", "--capture-reference", "capture.npz",
        "--client-python", "client/bin/python", "--output-root", "results", "--suite", suite, "--dry-run",
    ]
    result = subprocess.run(command, cwd=tmp_path, text=True, capture_output=True, check=True)
    manifest = json.loads(result.stdout)
    assert manifest["method"] == "DyQ-VLA"
    assert option(manifest["client_command"], "--suite") == suite
    assert not (tmp_path / "results").exists()
    assert {plan["name"]: (plan["prefix_bits"], plan["flow_bits"]) for plan in manifest["configuration"]["plans"]} == {
        "low": (4, 4), "high": (8, 4),
    }


def test_server_dry_run_without_installed_dependencies(tmp_path):
    result = subprocess.run([
        sys.executable, "-S", str(ROOT / "runtime/serve_dyq_vla.py"),
        "--checkpoint", "checkpoint", "--archive", "archive", "--capture-reference", "capture.npz", "--dry-run",
    ], cwd=tmp_path, text=True, capture_output=True, check=True)
    assert option(json.loads(result.stdout)["command"], "--precision-plans") == "low,high"


@pytest.mark.parametrize("removed_argument", ["--profile", "--activation-bits"])
def test_unsupported_entrypoint_options_fail_explicitly(tmp_path, removed_argument):
    result = subprocess.run([
        sys.executable, "-S", str(ROOT / "runtime/run_dyq_vla.py"),
        "--checkpoint", "checkpoint", "--archive", "archive", "--capture-reference", "capture.npz",
        "--client-python", "client/bin/python", "--output-root", "results", "--dry-run",
        removed_argument, "unsupported",
    ], cwd=tmp_path, text=True, capture_output=True)
    assert result.returncode == 2
    assert "unrecognized arguments" in result.stderr


def test_interpreter_symlink_keeps_virtual_environment(tmp_path):
    interpreter = tmp_path / "venv/bin/python"
    interpreter.parent.mkdir(parents=True)
    interpreter.symlink_to(sys.executable)
    assert configuration.interpreter_path(str(interpreter)) == interpreter
    assert configuration.interpreter_path(str(interpreter)) != interpreter.resolve()


def test_frozen_controller_profile_is_checked(monkeypatch, tmp_path):
    modified = tmp_path / "profile.json"
    modified.write_bytes(configuration.PROFILE_PATH.read_bytes() + b"\n")
    monkeypatch.setattr(configuration, "PROFILE_PATH", modified)
    with pytest.raises(ValueError, match="controller profile changed"):
        configuration.load_configuration()


@pytest.mark.parametrize("copy_to_other_path", [False, True])
def test_validated_projection_bank_accepts_identical_bytes_at_any_path(tmp_path, copy_to_other_path):
    path = configuration.PROJECTION_BANK_PATH
    if copy_to_other_path:
        path = tmp_path / "copied_bank.npz"
        path.write_bytes(configuration.PROJECTION_BANK_PATH.read_bytes())
    verified = configuration.verify_projection_bank(path)
    assert verified == {
        "rotation_projection_bank": str(path.resolve()),
        "rotation_projection_bank_sha256": configuration.PROJECTION_BANK_SHA256,
    }
    config = configuration.load_configuration()
    assert config["rotation_projection_bank_sha256"] == verified["rotation_projection_bank_sha256"]
    assert config["controller_profile_sha256"] == configuration.PROFILE_SHA256


def test_wrong_projection_bank_is_rejected_before_archive_loading(monkeypatch, tmp_path):
    import numpy as np
    from runtime import frozen_artifacts

    args = arguments(tmp_path)
    args.checkpoint.mkdir()
    (args.checkpoint / "model.safetensors").write_bytes(b"unused checkpoint")
    args.capture_reference.write_bytes(b"unused capture")
    # A real, readable NPZ is insufficient: the calibrated payload must match.
    np.savez(args.rotation_projection_bank, projection=np.eye(3, dtype=np.float32))
    monkeypatch.setattr(frozen_artifacts, "verify_archive", lambda _: pytest.fail("wrong bank must fail first"))
    with pytest.raises(ValueError, match="Rotation projection bank SHA-256 differs"):
        configuration.validate_inputs(args)


def test_validate_inputs_records_projection_and_profile_hashes(monkeypatch, tmp_path):
    from runtime import frozen_artifacts

    args = arguments(tmp_path)
    args.checkpoint.mkdir()
    (args.checkpoint / "model.safetensors").write_bytes(b"unused checkpoint")
    args.capture_reference.write_bytes(b"unused capture")
    args.rotation_projection_bank = configuration.PROJECTION_BANK_PATH
    monkeypatch.setattr(frozen_artifacts, "verify_archive", lambda _: {"archive_verified": True})
    verified = configuration.validate_inputs(args)
    assert verified["archive_verified"] is True
    assert verified["rotation_projection_bank_sha256"] == configuration.PROJECTION_BANK_SHA256
    assert verified["controller_profile_sha256"] == configuration.PROFILE_SHA256


def test_standalone_server_records_artifact_hashes_before_exec(monkeypatch, capsys, tmp_path):
    from runtime import serve_dyq_vla as server

    verified = configuration.verify_projection_bank(configuration.PROJECTION_BANK_PATH)
    monkeypatch.setattr(server, "validate_inputs", lambda _: verified)
    monkeypatch.setattr(server.os, "chdir", lambda _: None)
    monkeypatch.setattr(server.os, "execve", lambda *args: None)
    server.main(["--checkpoint", str(tmp_path), "--archive", str(tmp_path),
                 "--capture-reference", str(tmp_path / "capture.npz")])
    manifest = json.loads(capsys.readouterr().out)
    assert manifest["artifact_verification"]["rotation_projection_bank_sha256"] == configuration.PROJECTION_BANK_SHA256
    assert manifest["configuration"]["controller_profile_sha256"] == configuration.PROFILE_SHA256


def launcher_arguments(tmp_path):
    return [
        "--checkpoint", str(tmp_path / "checkpoint"), "--archive", str(tmp_path / "archive"),
        "--capture-reference", str(tmp_path / "capture.npz"), "--client-python", sys.executable,
        "--output-root", str(tmp_path / "results"),
    ]


def test_launcher_rejects_bad_archive_before_starting_processes(monkeypatch, tmp_path):
    from runtime import run_dyq_vla as runner

    def reject(_):
        raise ValueError("bad archive")

    monkeypatch.setattr(runner, "validate_inputs", reject)
    monkeypatch.setattr(runner.subprocess, "Popen", lambda *a, **kw: pytest.fail("server must not start"))
    with pytest.raises(ValueError, match="bad archive"):
        runner.main(launcher_arguments(tmp_path))
    assert not (tmp_path / "results").exists()


@pytest.mark.parametrize("stage", ["startup", "client"])
def test_launcher_stops_server_on_failure(monkeypatch, tmp_path, stage):
    from runtime import run_dyq_vla as runner

    events = []

    class Process:
        def poll(self):
            return None

        def terminate(self):
            events.append("terminate")

        def wait(self, timeout):
            events.append("wait")
            return 0

    def start(*args, **kwargs):
        events.append("start")
        return Process()

    def ready(*args, **kwargs):
        if stage == "startup":
            raise RuntimeError("startup failed")

    def client(*args, **kwargs):
        events.append("client")
        raise RuntimeError("client failed")

    verified = {"verified": True, "rotation_projection_bank_sha256": configuration.PROJECTION_BANK_SHA256}
    monkeypatch.setattr(runner, "validate_inputs", lambda _: verified)
    monkeypatch.setattr(runner.subprocess, "Popen", start)
    monkeypatch.setattr(runner.subprocess, "run", client)
    monkeypatch.setattr(runner, "wait_for_server", ready)
    with pytest.raises(RuntimeError, match=stage + " failed"):
        runner.main(launcher_arguments(tmp_path))
    assert events[0] == "start"
    assert events[-2:] == ["terminate", "wait"]
    assert ("client" in events) == (stage == "client")
    manifest = json.loads((tmp_path / "results/run_manifest.json").read_text())
    assert manifest["artifact_verification"] == verified
    server_record = json.loads((tmp_path / "results/server.log").read_text().splitlines()[0])
    assert server_record["artifact_verification"] == verified


@pytest.mark.parametrize("value", ["../escape", "has/slash", "", "a" * 65])
def test_display_label_cannot_change_output_directory(value):
    with pytest.raises(ValueError):
        validate_run_label(value)


@pytest.fixture
def collector(monkeypatch):
    """Use the real collector/controller/H5 writer with a deterministic plant.

    Only the simulator and network boundary are replaced. No controller,
    precision, request, compensation or H5 implementation is mocked.
    """
    import numpy as np

    libero = ModuleType("analysis1.libero_env")
    libero.LIBERO_DUMMY_ACTION = np.zeros(7)
    for name in ("make_environment", "make_suite", "official_policy_observation", "policy_observation", "raw_policy_observation"):
        setattr(libero, name, None)
    protocol = ModuleType("analysis1.protocol")
    protocol.DeterministicPolicyClient = object
    monkeypatch.setitem(sys.modules, "analysis1.libero_env", libero)
    monkeypatch.setitem(sys.modules, "analysis1.protocol", protocol)
    spec = importlib.util.spec_from_file_location("public_collector_test", ROOT / "dyq_runtime/benchmarks/benchmark_libero_closed_loop.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "NUM_WAIT_STEPS", 0)
    monkeypatch.setattr(module, "MAX_STEPS", {"libero_10": 25})

    class Plant:
        def reset(self):
            pass

        def set_init_state(self, initial):
            self.state = np.array(initial, dtype=np.float32)
            return self.state.copy()

        def step(self, action):
            self.state[:6] += np.asarray(action[:6], dtype=np.float32) * 0.01
            return self.state.copy(), 0.0, False, {}

        def close(self):
            pass

    def observation(state, prompt):
        return {"observation/state": state.copy(), "observation/image": np.zeros((2, 2, 3), dtype=np.uint8),
                "observation/wrist_image": np.ones((2, 2, 3), dtype=np.uint8), "prompt": prompt}

    monkeypatch.setattr(module, "make_environment", lambda task, seed: Plant())
    monkeypatch.setattr(module, "policy_observation", observation)
    return module


@pytest.mark.parametrize("mode", ["dynamic", "low", "high"])
def test_display_label_does_not_change_requests_controller_or_h5_arrays(collector, tmp_path, mode):
    import numpy as np
    from analysis1.storage import load_episode

    class Client:
        metadata = {"server_pid": 123}

        def __init__(self):
            self.calls = []

        def register_benchmark_client(self, **kwargs):
            return {}

        def infer(self, request, noise, **kwargs):
            self.calls.append((collector.request_sha256(request), noise.copy(), dict(kwargs)))
            actions = np.zeros((10, 7), dtype=np.float32)
            actions[:, :3] = [0.1, 0.02, -0.04]
            actions[:, 3:6] = 0.005 if kwargs["prefix_bits"] == 8 else 0.007
            if len(self.calls) == 2:
                # Trigger the actual controller's recovery and debt repayment
                # after its first high-to-low transition.
                actions[5:, 3] = np.linspace(0.0, 0.3, 5)
            actions[:, -1] = 1.0
            return {"actions": {"runtime": actions}, "normalized_actions": {"runtime": np.zeros((10, 32), dtype=np.float32)},
                    "runtime_timing_ms": {name: 1.0 for name in ("input_transform_ms", "prefix_gpu_ms", "flow_gpu_ms", "output_transform_ms")},
                    "server_total_ms": 4.0, "gpu_audit": {"clean": True}}

    suite = SimpleNamespace(get_task=lambda _: SimpleNamespace(language="test task"),
                            get_task_init_states=lambda _: [np.zeros(8)])
    selector = "dyq_clean" if mode == "dynamic" else "fixed"
    plans = parse_plans("low,high" if mode == "dynamic" else mode)
    config = collector.load_controller_config(configuration.PROFILE_PATH) if mode == "dynamic" else None
    traces = []
    for index, label in enumerate((None, "dyq_vla_" + mode)):
        client = Client()
        output = collector.destination(tmp_path / str(index), "libero_10", 0, 0, plans, selector, label)
        result = collector.collect_episode(client, "libero_10", suite, 0, 0, plans, output,
                                           selector=selector, dyq_config=config, run_label=label)
        attrs, arrays = load_episode(output)
        assert result["schedule"] == attrs["schedule"]
        traces.append((client.calls, attrs, arrays))
    old_calls, old_attrs, old_arrays = traces[0]
    new_calls, new_attrs, new_arrays = traces[1]
    assert len(old_calls) == len(new_calls) >= 3
    for old, new in zip(old_calls, new_calls):
        assert old[0] == new[0]
        np.testing.assert_array_equal(old[1], new[1])
        assert old[2] == new[2]
    assert new_attrs["schedule"] == "dyq_vla_" + mode
    assert old_attrs["schedule"] != new_attrs["schedule"]
    assert old_arrays.keys() == new_arrays.keys()
    for key in old_arrays:
        if not key.startswith("timing/"):
            np.testing.assert_array_equal(old_arrays[key], new_arrays[key], err_msg=key)
    assert set(new_arrays["schedule/flow_bits"]) == {4}
    expected_prefixes = {4, 8} if mode == "dynamic" else {4 if mode == "low" else 8}
    assert set(new_arrays["schedule/prefix_bits"]) == expected_prefixes
    if mode == "dynamic":
        assert new_arrays["schedule/precision_transition"].any()
        assert np.any(new_arrays["action/runtime"] != new_arrays["action/runtime_raw"])
