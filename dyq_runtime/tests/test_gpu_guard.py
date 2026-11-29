from unittest import mock

import pytest

from dyq_runtime.gpu_guard import ForeignProcessMonitor, GpuSnapshot, assert_gpu_idle


def _snapshot(
    *, utilization: int = 0, memory: int = 0, temperature: int = 35, processes=()
) -> GpuSnapshot:
    return GpuSnapshot(
        timestamp=0.0,
        utilization_gpu=utilization,
        utilization_memory=utilization,
        memory_used_mib=memory,
        memory_total_mib=40960,
        sm_clock_mhz=210,
        memory_clock_mhz=1215,
        temperature_gpu_c=temperature,
        pstate="P8",
        compute_processes=tuple(processes),
    )


def test_idle_guard_accepts_repeated_idle_samples() -> None:
    with mock.patch("dyq_runtime.gpu_guard.snapshot_gpu", return_value=_snapshot()):
        assert len(assert_gpu_idle(samples=3, interval_seconds=0)) == 3


@pytest.mark.parametrize(
    "snapshot,match",
    [
        (_snapshot(processes=((123, "python", 100),)), "foreign compute"),
        (_snapshot(memory=2048), "memory is not idle"),
        (_snapshot(utilization=17), "utilization is not idle"),
    ],
)
def test_idle_guard_rejects_contamination(snapshot: GpuSnapshot, match: str) -> None:
    with mock.patch("dyq_runtime.gpu_guard.snapshot_gpu", return_value=snapshot):
        with pytest.raises(RuntimeError, match=match):
            assert_gpu_idle(samples=1, interval_seconds=0)


def test_idle_guard_rejects_thermally_hot_gpu() -> None:
    hot = _snapshot(temperature=76)
    with mock.patch("dyq_runtime.gpu_guard.snapshot_gpu", return_value=hot):
        with pytest.raises(RuntimeError, match="thermally idle"):
            assert_gpu_idle(samples=1, interval_seconds=0)


def test_monitor_whitelists_driver_namespace_owner_pid() -> None:
    monitor = ForeignProcessMonitor(owner_pids={98765})
    monitor.foreign_processes.update(
        process
        for process in ((98765, "python", 1000), (12345, "python", 100))
        if process[0] not in monitor.owner_pids
    )
    assert monitor.foreign_processes == {(12345, "python", 100)}
    assert not monitor.clean


def test_monitor_allows_registered_libero_egl_client() -> None:
    monitor = ForeignProcessMonitor(owner_pids={98765})
    monitor.allow_pid(12345)
    assert 12345 in monitor.owner_pids
    with pytest.raises(ValueError, match="invalid allowed"):
        monitor.allow_pid(0)


def test_monitor_error_invalidates_session() -> None:
    monitor = ForeignProcessMonitor()
    monitor.monitor_errors.append("nvidia-smi failed")
    assert not monitor.clean


def test_monitor_rejects_sustained_busy_downclock() -> None:
    monitor = ForeignProcessMonitor()
    monitor.snapshots.extend(
        [
            GpuSnapshot(
                timestamp=float(index),
                utilization_gpu=100,
                utilization_memory=80,
                memory_used_mib=1024,
                memory_total_mib=40960,
                sm_clock_mhz=765,
                memory_clock_mhz=1215,
                temperature_gpu_c=87,
                pstate="P0",
                compute_processes=(),
            )
            for index in range(3)
        ]
    )
    monitor._validate_timing_clocks()
    assert not monitor.clean
    assert "downclock" in monitor.timing_errors[0]


def test_monitor_takes_synchronous_boundary_samples() -> None:
    with mock.patch("dyq_runtime.gpu_guard.snapshot_gpu", return_value=_snapshot()):
        with ForeignProcessMonitor(
            interval_seconds=10.0, require_clock_health=False
        ) as monitor:
            assert len(monitor.snapshots) == 1
        assert len(monitor.snapshots) == 2
        assert monitor.clean
