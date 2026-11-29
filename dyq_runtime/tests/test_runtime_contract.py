"""Behavioral coverage for the CUDA graph and residual execution paths."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from dyq_runtime.quantization import pack_int4, unpack_int4
import dyq_runtime.torch_adapter as adapter
from dyq_runtime.torch_adapter import PackedActivation, PackedW4Linear
from dyq_runtime.types import PrecisionPlan


@pytest.fixture(scope="module")
def server():
    pytest.importorskip("openpi")
    path = Path(__file__).parents[1] / "benchmarks" / "serve_libero_runtime.py"
    spec = importlib.util.spec_from_file_location("restored_runtime_server", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_display_aliases_preserve_the_original_stage_precisions(server):
    expected = (PrecisionPlan(4, 4), PrecisionPlan(8, 4))
    assert server.parse_precision_plans("low,high", (4, 8), expected[1]) == expected
    assert server.parse_precision_plans(" P4F4 , p8f4 ", (4, 8), expected[1]) == expected
    assert server.parse_precision_plans(None, (4, 8), expected[1]) is None


@pytest.mark.parametrize(
    "value,bits,initial,error",
    [
        ("low,P4F4", (4, 8), PrecisionPlan(4, 4), "duplicate"),
        ("low,high", (4,), PrecisionPlan(4, 4), "outside"),
        ("low", (4, 8), PrecisionPlan(8, 4), "initial plan"),
        ("low,", (4, 8), PrecisionPlan(4, 4), "stage pairs"),
        ("W4A8", (4, 8), PrecisionPlan(4, 4), "stage pairs"),
    ],
)
def test_invalid_capture_plans_fail_before_model_loading(server, value, bits, initial, error):
    with pytest.raises(ValueError, match=error):
        server.parse_precision_plans(value, bits, initial)


@pytest.mark.parametrize("axes", [3, 6])
def test_unfused_projection_keeps_each_token_and_averages_flow_steps(monkeypatch, axes):
    # Only the native byte unpack is replaced; use the real residual recorder
    # and export method, and compare against separate matrix-vector products.
    width = 8
    decoded = (torch.arange(10 * width).reshape(10, width) % 15 - 7).to(torch.int8)
    carrier = PackedActivation(
        values=pack_int4(decoded),
        scale=torch.linspace(0.25, 0.75, 10),
        logical_shape=(10, width),
        activation_bits=4,
    )
    monkeypatch.setattr(
        adapter,
        "_native",
        lambda: SimpleNamespace(
            unpack_int4_signed_out=lambda values, output: output.copy_(
                unpack_int4(values, width)
            )
        ),
    )
    projection = torch.arange(10 * axes * width, dtype=torch.float32).reshape(
        10, axes, width
    ) / 100
    monitor = SimpleNamespace(
        logical_k=width,
        rotation_residual_projection=projection,
        rotation_residual_slots=torch.zeros(10, 5, axes),
        _rotation_projection_capture_index=0,
    )
    expected_slots = torch.zeros(10, 5, axes)
    for step in range(12):
        matrix = torch.arange(10 * width, dtype=torch.float32).reshape(10, width) / 7
        matrix = matrix + step / 4
        residual = decoded.float() * carrier.scale[:, None] - matrix
        expected = torch.stack([projection[token] @ residual[token] for token in range(5)])
        PackedW4Linear._record_rotation_residual(monitor, matrix, carrier)
        expected_slots[step % 10] = expected
        torch.testing.assert_close(monitor.rotation_residual_slots, expected_slots)
        assert not torch.equal(expected[0], expected[1])
    torch.testing.assert_close(
        PackedW4Linear.action_residual_chunk(monitor), -expected_slots.mean(dim=0)
    )
    assert monitor._rotation_projection_capture_index == 12


class _DeferredHostCopy:
    """CPU stand-in that exposes host data only after the simulated CUDA fence."""

    def __init__(self, shape, pending, log, name):
        self.data = np.empty(shape, dtype=np.float32)
        self.pending = pending
        self.log = log
        self.name = name
        self.ready = False

    def copy_(self, source, non_blocking):
        assert non_blocking
        self.ready = False
        value = source.numpy().copy()
        self.log.append(f"copy:{self.name}")
        self.pending.append((self, value))

    def numpy(self):
        assert self.ready, "host residual read before the D2H copy completion fence"
        return self.data


def _make_policy(monkeypatch, *, pinned, axes, monitored=True):
    pytest.importorskip("openpi")
    from dyq_runtime.libero_policy import DynamicLiberoPolicy

    pending, log = [], []

    def complete(label):
        log.append(label)
        while pending:
            destination, value = pending.pop(0)
            destination.data[:] = value
            destination.ready = True

    def event(name):
        return SimpleNamespace(
            record=lambda: log.append(f"event:{name}"),
            synchronize=lambda: complete(f"sync:{name}"),
            elapsed_time=lambda other: 0.25,
        )

    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda: SimpleNamespace(synchronize=lambda: complete("sync:stream"))
    )
    policy = object.__new__(DynamicLiberoPolicy)
    normalized = torch.arange(320, dtype=torch.float32).reshape(1, 10, 32) / 100
    policy.runtime = SimpleNamespace(
        precision_plans=(PrecisionPlan(4, 4), PrecisionPlan(8, 4)),
        masked_vision_skipped_camera_names=(),
        replay_prefix=lambda bits, observation: log.append(f"prefix:{int(bits)}"),
        replay_flow=lambda bits, noise: normalized,
    )
    policy._stop_gpu_keepalive = lambda: None
    policy._launch_gpu_keepalive = lambda: None
    policy._prepare_input = lambda *args, **kwargs: (None, None, {"image_mask": {}})
    policy.compact_language_tokens = 0
    policy._prefix_start = event("prefix_start")
    policy._prefix_end = event("prefix_end")
    policy._flow_end = event("flow_end")
    policy._output_copy_done = event("output_copy")
    policy._normalized_host_cache = _DeferredHostCopy((10, 32), pending, log, "actions")
    policy._residual_host_cache = _DeferredHostCopy((5, axes), pending, log, "residual")
    policy.pinned_output_copy_enabled = pinned
    policy.fast_output_transform = lambda actions: actions[:, :7].copy()
    policy._last_input_transform_host_ms = 0.0
    policy._last_input_tensor_upload_ms = 0.0
    residual = torch.arange(5 * axes, dtype=torch.float32).reshape(5, axes) / 20

    def export_chunk():
        log.append("reduce:residual")
        return residual

    def duplicate_reduction():
        pytest.fail("aggregate residual must reuse the token export")

    policy.rotation_projection_module = (
        SimpleNamespace(action_residual_chunk=export_chunk, rotation_residual_step=duplicate_reduction)
        if monitored else None
    )
    return policy, residual, log


@pytest.mark.parametrize("pinned", [False, True])
@pytest.mark.parametrize("axes", [3, 6])
def test_infer_exports_residual_once_after_copy_completion(monkeypatch, pinned, axes):
    policy, residual, log = _make_policy(monkeypatch, pinned=pinned, axes=axes)
    expected = residual.numpy().copy()
    result = policy.infer({}, np.zeros((10, 32), dtype=np.float32), PrecisionPlan(8, 4))
    rotation = expected if axes == 3 else expected[:, 3:6]
    np.testing.assert_allclose(result["action_residual_chunk"], rotation)
    np.testing.assert_allclose(result["rotation_residual"], rotation.sum(axis=0))
    np.testing.assert_allclose(result["action_residual_direction"], expected.sum(axis=0))
    assert result["residual_monitor_active"] is True
    assert log.count("reduce:residual") == log.count("copy:residual") == 1
    assert [entry for entry in log if entry.startswith("sync:")] == [
        "sync:output_copy" if pinned else "sync:stream"
    ]
    # Reusing the pinned host buffer on a later request cannot mutate results
    # already returned to a controller or transport.
    residual.add_(10)
    policy.infer({}, np.zeros((10, 32), dtype=np.float32), PrecisionPlan(4, 4))
    np.testing.assert_allclose(result["action_residual_chunk"], rotation)


def test_unmonitored_infer_exports_zero_residual_without_copy(monkeypatch):
    policy, _, log = _make_policy(monkeypatch, pinned=True, axes=3, monitored=False)
    result = policy.infer({}, np.zeros((10, 32), dtype=np.float32), PrecisionPlan(4, 4))
    assert result["residual_monitor_active"] is False
    np.testing.assert_array_equal(result["action_residual_chunk"], np.zeros((5, 3)))
    assert "copy:residual" not in log


def test_uncaptured_plan_is_rejected_before_replay(monkeypatch):
    policy, _, log = _make_policy(monkeypatch, pinned=True, axes=3)
    with pytest.raises(ValueError, match="uncaptured precision plan"):
        policy.infer({}, np.zeros((10, 32), dtype=np.float32), PrecisionPlan(8, 8))
    assert log == []
