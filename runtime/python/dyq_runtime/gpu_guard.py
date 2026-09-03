from __future__ import annotations

import csv
import io
import os
import subprocess
import threading
import time
from dataclasses import asdict, dataclass
from statistics import median


@dataclass(frozen=True, slots=True)
class GpuSnapshot:
    timestamp: float
    utilization_gpu: int
    utilization_memory: int
    memory_used_mib: int
    memory_total_mib: int
    sm_clock_mhz: int
    memory_clock_mhz: int
    temperature_gpu_c: int
    pstate: str
    compute_processes: tuple[tuple[int, str, int], ...]

    def payload(self) -> dict[str, object]:
        value = asdict(self)
        value["compute_processes"] = [
            {"pid": pid, "name": name, "used_memory_mib": memory}
            for pid, name, memory in self.compute_processes
        ]
        return value


def _integer(value: str) -> int:
    digits = "".join(character for character in value if character.isdigit())
    if not digits:
        raise ValueError(f"nvidia-smi returned no integer in {value!r}")
    return int(digits)


def snapshot_gpu() -> GpuSnapshot:
    gpu_line = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total,clocks.sm,clocks.mem,temperature.gpu,pstate",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip().splitlines()
    if len(gpu_line) != 1:
        raise RuntimeError(f"v1 requires exactly one visible GPU, got {len(gpu_line)}")
    row = next(csv.reader(io.StringIO(gpu_line[0]), skipinitialspace=True))
    process_output = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,process_name,used_memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    processes: list[tuple[int, str, int]] = []
    if process_output:
        for process_row in csv.reader(io.StringIO(process_output), skipinitialspace=True):
            processes.append((int(process_row[0]), process_row[1], _integer(process_row[2])))
    return GpuSnapshot(
        timestamp=time.time(),
        utilization_gpu=_integer(row[0]),
        utilization_memory=_integer(row[1]),
        memory_used_mib=_integer(row[2]),
        memory_total_mib=_integer(row[3]),
        sm_clock_mhz=_integer(row[4]),
        memory_clock_mhz=_integer(row[5]),
        temperature_gpu_c=_integer(row[6]),
        pstate=row[7].strip(),
        compute_processes=tuple(processes),
    )


def assert_gpu_idle(
    samples: int = 5,
    interval_seconds: float = 0.5,
    max_utilization: int = 5,
    max_memory_used_mib: int = 1024,
    max_temperature_gpu_c: int = 65,
) -> list[GpuSnapshot]:
    """Refuse formal timing unless the GPU is consistently idle.

    This must run before creating a CUDA context.  A foreign compute process,
    elevated memory residency, or a single busy utilization sample invalidates
    the timing session.
    """

    snapshots = []
    for index in range(samples):
        current = snapshot_gpu()
        snapshots.append(current)
        if current.compute_processes:
            raise RuntimeError(f"GPU has foreign compute processes: {current.compute_processes}")
        if current.memory_used_mib > max_memory_used_mib:
            raise RuntimeError(
                f"GPU memory is not idle: {current.memory_used_mib} MiB > {max_memory_used_mib} MiB"
            )
        if current.utilization_gpu > max_utilization or current.utilization_memory > max_utilization:
            raise RuntimeError(
                "GPU utilization is not idle: "
                f"compute={current.utilization_gpu}% memory={current.utilization_memory}%"
            )
        if current.temperature_gpu_c > max_temperature_gpu_c:
            raise RuntimeError(
                "GPU is not thermally idle: "
                f"temperature={current.temperature_gpu_c} C > "
                f"{max_temperature_gpu_c} C"
            )
        if index + 1 < samples:
            time.sleep(interval_seconds)
    return snapshots


class ForeignProcessMonitor:
    """Continuously detect compute processes that appear after preflight."""

    def __init__(
        self,
        interval_seconds: float = 0.25,
        owner_pids: set[int] | None = None,
        require_clock_health: bool = True,
    ) -> None:
        self.interval_seconds = interval_seconds
        self.owner_pids = {os.getpid(), *(owner_pids or set())}
        self.snapshots: list[GpuSnapshot] = []
        self.foreign_processes: set[tuple[int, str, int]] = set()
        self.monitor_errors: list[str] = []
        self.timing_errors: list[str] = []
        self.require_clock_health = require_clock_health
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def __enter__(self) -> "ForeignProcessMonitor":
        # Take a synchronous boundary sample so even sub-second microbenchmarks
        # cannot complete before the first background poll.
        self._sample_once()
        self._thread = threading.Thread(target=self._run, name="dyq-gpu-guard", daemon=True)
        self._thread.start()
        return self

    def allow_pid(self, pid: int) -> None:
        """Allow a benchmark peer before it creates its CUDA/EGL context.

        Real LIBERO timing has two legitimate GPU processes: the policy server
        and the MuJoCo EGL client.  The client registers its PID immediately
        after the WebSocket handshake and before constructing the environment.
        """

        parsed = int(pid)
        if parsed <= 0:
            raise ValueError(f"invalid allowed GPU process PID: {pid}")
        self.owner_pids.add(parsed)
        self.foreign_processes = {
            process for process in self.foreign_processes if process[0] != parsed
        }

    def _sample_once(self) -> None:
        try:
            current = snapshot_gpu()
        except (OSError, subprocess.SubprocessError, ValueError) as error:
            self.monitor_errors.append(repr(error))
            return
        self.snapshots.append(current)
        for process in current.compute_processes:
            if process[0] not in self.owner_pids:
                self.foreign_processes.add(process)

    def _run(self) -> None:
        while not self._stop.wait(self.interval_seconds):
            self._sample_once()

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        # A synchronous postflight catches a process that arrives between the
        # final periodic sample and benchmark completion.
        self._sample_once()
        if self.require_clock_health:
            self._validate_timing_clocks()

    @property
    def clock_summary(self) -> dict[str, object]:
        busy = [snapshot for snapshot in self.snapshots if snapshot.utilization_gpu >= 50]
        if not busy:
            return {"busy_sample_count": 0}
        sm = [snapshot.sm_clock_mhz for snapshot in busy]
        memory = [snapshot.memory_clock_mhz for snapshot in busy]
        temperatures = [snapshot.temperature_gpu_c for snapshot in busy]
        return {
            "busy_sample_count": len(busy),
            "busy_sm_clock_mhz_min": min(sm),
            "busy_sm_clock_mhz_median": median(sm),
            "busy_sm_clock_mhz_max": max(sm),
            "busy_memory_clock_mhz_min": min(memory),
            "busy_memory_clock_mhz_median": median(memory),
            "busy_memory_clock_mhz_max": max(memory),
            "busy_temperature_gpu_c_max": max(temperatures),
            "busy_pstates": sorted({snapshot.pstate for snapshot in busy}),
        }

    def _validate_timing_clocks(self) -> None:
        summary = self.clock_summary
        count = int(summary["busy_sample_count"])
        if count < 3:
            self.timing_errors.append(
                f"insufficient busy clock samples for formal timing: {count} < 3"
            )
            return
        if float(summary["busy_sm_clock_mhz_median"]) < 1000:
            self.timing_errors.append(
                "abnormal SM downclock during timing: "
                f"median={summary['busy_sm_clock_mhz_median']} MHz"
            )
        if float(summary["busy_memory_clock_mhz_median"]) < 1200:
            self.timing_errors.append(
                "abnormal memory downclock during timing: "
                f"median={summary['busy_memory_clock_mhz_median']} MHz"
            )
        if summary["busy_pstates"] != ["P0"]:
            self.timing_errors.append(
                f"unexpected busy performance states: {summary['busy_pstates']}"
            )
        if int(summary["busy_temperature_gpu_c_max"]) >= 85:
            self.timing_errors.append(
                "thermal limit reached during timing: "
                f"max={summary['busy_temperature_gpu_c_max']} C"
            )

    @property
    def clean(self) -> bool:
        return (
            not self.foreign_processes
            and not self.monitor_errors
            and not self.timing_errors
        )
