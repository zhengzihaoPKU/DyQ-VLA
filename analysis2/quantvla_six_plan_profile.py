"""Matched-input six-plan profile and dynamic-switch audit for DyQ-VLA.

This collector deliberately does not fit or change a runtime budget.  It sends
the same frozen LIBERO observation and flow noise through the six independent
Prefix/Flow precision combinations required by the next controller profile:

    P2F4, P2F8, P4F4, P4F8, P8F4, P8F8.

Plan order is rotated per request to avoid assigning one precision a fixed
cache position.  A small paired switch audit separately measures
``other -> target`` followed immediately by ``target -> target`` on the same
input.  All results are written atomically and completed files are immutable.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
from typing import Iterable

import numpy as np

from analysis1.constants import ACTION_SCALES, REPLAN_STEPS
from analysis1.protocol import DeterministicPolicyClient
from analysis1.storage import load_episode


PLANS: tuple[tuple[str, int, int], ...] = (
    ("P2F4", 2, 4),
    ("P2F8", 2, 8),
    ("P4F4", 4, 4),
    ("P4F8", 4, 8),
    ("P8F4", 8, 4),
    ("P8F8", 8, 8),
)
PROTOCOL = "dyq-quantvla-six-plan-profile-v1"


def rotated_plans(ordinal: int) -> tuple[tuple[str, int, int], ...]:
    offset = int(ordinal) % len(PLANS)
    return PLANS[offset:] + PLANS[:offset]


def directional_rms(candidate: np.ndarray, reference: np.ndarray) -> tuple[float, float]:
    residual = (
        np.asarray(candidate, dtype=np.float64)[:REPLAN_STEPS, :6]
        - np.asarray(reference, dtype=np.float64)[:REPLAN_STEPS, :6]
    ) / ACTION_SCALES[None, :]
    return (
        float(np.sqrt(np.mean(np.square(residual[:, :3])))),
        float(np.sqrt(np.mean(np.square(residual[:, 3:6])))),
    )


def distribution(values: Iterable[float]) -> dict[str, float | int]:
    array = np.asarray(tuple(values), dtype=np.float64)
    if array.size == 0 or not np.isfinite(array).all():
        raise ValueError("profile distribution must be finite and nonempty")
    return {
        "count": int(array.size),
        "mean": float(np.mean(array)),
        "median": float(np.median(array)),
        "q90": float(np.quantile(array, 0.90)),
        "q95": float(np.quantile(array, 0.95)),
        "max": float(np.max(array)),
    }


def atomic_json(path: Path, payload: dict[str, object]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite completed profile: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".partial", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def request_payload(
    attrs: dict[str, object], arrays: dict[str, np.ndarray], index: int
) -> tuple[dict[str, object], np.ndarray, np.ndarray]:
    observation = {
        "observation/image": arrays["policy/image"][index],
        "observation/wrist_image": arrays["policy/wrist_image"][index],
        "observation/state": arrays["policy/state"][index],
        "prompt": str(attrs["prompt"]),
    }
    noise_key = (
        "policy/flow_noise"
        if "policy/flow_noise" in arrays
        else "flow_noise"
    )
    reference_key = (
        "action/runtime" if "action/runtime" in arrays else "actions/fp"
    )
    return (
        observation,
        np.asarray(arrays[noise_key][index], dtype=np.float32),
        np.asarray(arrays[reference_key][index], dtype=np.float32),
    )


def infer(
    client: DeterministicPolicyClient,
    observation: dict[str, object],
    noise: np.ndarray,
    prefix_bits: int,
    flow_bits: int,
) -> tuple[np.ndarray, dict[str, float], float, bool]:
    started = time.perf_counter_ns()
    response = client.infer(
        observation,
        noise,
        variants=("runtime",),
        monitor_qre=False,
        prefix_bits=prefix_bits,
        flow_bits=flow_bits,
    )
    client_ms = (time.perf_counter_ns() - started) / 1e6
    timing = {
        key: float(value) for key, value in response["runtime_timing_ms"].items()
    }
    timing["server_total_ms"] = float(response["server_total_ms"])
    return (
        np.asarray(response["actions"]["runtime"], dtype=np.float32),
        timing,
        float(client_ms),
        bool(response["gpu_audit"]["clean"]),
    )


def summarize_rows(rows: list[dict[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for name, _, _ in PLANS:
        selected = [row for row in rows if row["plan"] == name]
        result[name] = {
            "translation_error": distribution(
                float(row["translation_error"]) for row in selected
            ),
            "rotation_error": distribution(
                float(row["rotation_error"]) for row in selected
            ),
            "client_ms": distribution(float(row["client_ms"]) for row in selected),
            "server_total_ms": distribution(
                float(row["server_total_ms"]) for row in selected
            ),
            "prefix_gpu_ms": distribution(
                float(row["prefix_gpu_ms"]) for row in selected
            ),
            "flow_gpu_ms": distribution(
                float(row["flow_gpu_ms"]) for row in selected
            ),
            "all_gpu_audits_clean": all(bool(row["gpu_clean"]) for row in selected),
        }
    return result


def summarize_switch(rows: list[dict[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for name, _, _ in PLANS:
        selected = [row for row in rows if row["target_plan"] == name]
        deltas = [float(row["first_client_ms"]) - float(row["repeat_client_ms"]) for row in selected]
        result[name] = {
            "pairs": len(selected),
            "switch_minus_repeat_client_ms": distribution(deltas),
            "all_first_repeat_actions_equal": all(
                bool(row["first_repeat_actions_equal"]) for row in selected
            ),
            "all_gpu_audits_clean": all(bool(row["gpu_clean"]) for row in selected),
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8016)
    parser.add_argument("--unix-socket")
    parser.add_argument(
        "--raw-shared-memory-transport",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="preserve the production raw-256 camera preprocessing path",
    )
    parser.add_argument("--episode-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-episodes", type=int, default=0)
    parser.add_argument("--max-replans-per-episode", type=int, default=0)
    parser.add_argument("--switch-audit-states", type=int, default=30)
    args = parser.parse_args()

    files = sorted(args.episode_root.rglob("*.h5"))
    if args.max_episodes:
        files = files[: args.max_episodes]
    if not files:
        raise FileNotFoundError(f"no HDF5 episodes below {args.episode_root}")

    rows: list[dict[str, object]] = []
    switch_inputs: list[tuple[dict[str, object], np.ndarray]] = []
    baseline_digest = hashlib.sha256()
    ordinal = 0
    with DeterministicPolicyClient(
        args.host,
        args.port,
        unix_socket=args.unix_socket,
        raw_shared_memory_transport=args.raw_shared_memory_transport,
    ) as client:
        metadata = dict(client.metadata)
        if int(metadata.get("weight_bits", -1)) != 4:
            raise RuntimeError(f"six-plan profile requires one W4 server: {metadata}")
        for episode_index, path in enumerate(files, start=1):
            attrs, arrays = load_episode(path)
            count = len(arrays["policy/state"])
            if args.max_replans_per_episode:
                count = min(count, args.max_replans_per_episode)
            for replan in range(count):
                observation, noise, reference = request_payload(attrs, arrays, replan)
                baseline_digest.update(np.ascontiguousarray(reference).tobytes())
                if len(switch_inputs) < args.switch_audit_states:
                    switch_inputs.append((observation, noise))
                for name, prefix_bits, flow_bits in rotated_plans(ordinal):
                    action, timing, client_ms, gpu_clean = infer(
                        client, observation, noise, prefix_bits, flow_bits
                    )
                    translation, rotation = directional_rms(action, reference)
                    rows.append(
                        {
                            "episode": str(path),
                            "task_id": int(attrs["task_id"]),
                            "init_index": int(attrs["init_index"]),
                            "replan": replan,
                            "plan": name,
                            "translation_error": translation,
                            "rotation_error": rotation,
                            "runtime_actions": action.tolist(),
                            "client_ms": client_ms,
                            "server_total_ms": timing["server_total_ms"],
                            "prefix_gpu_ms": timing["prefix_gpu_ms"],
                            "flow_gpu_ms": timing["flow_gpu_ms"],
                            "gpu_clean": gpu_clean,
                        }
                    )
                ordinal += 1
            print(f"six-plan profile {episode_index}/{len(files)}", flush=True)

        switch_rows: list[dict[str, object]] = []
        for state_index, (observation, noise) in enumerate(switch_inputs):
            for target_index, (name, prefix_bits, flow_bits) in enumerate(PLANS):
                predecessor = PLANS[(target_index + 1 + state_index) % len(PLANS)]
                infer(client, observation, noise, predecessor[1], predecessor[2])
                first, _, first_ms, first_clean = infer(
                    client, observation, noise, prefix_bits, flow_bits
                )
                repeat, _, repeat_ms, repeat_clean = infer(
                    client, observation, noise, prefix_bits, flow_bits
                )
                switch_rows.append(
                    {
                        "state": state_index,
                        "predecessor_plan": predecessor[0],
                        "target_plan": name,
                        "first_client_ms": first_ms,
                        "repeat_client_ms": repeat_ms,
                        "first_repeat_actions_equal": bool(np.array_equal(first, repeat)),
                        "gpu_clean": bool(first_clean and repeat_clean),
                    }
                )

    payload: dict[str, object] = {
        "protocol": PROTOCOL,
        "episode_root": str(args.episode_root),
        "episodes": len(files),
        "states": ordinal,
        "plans": [name for name, _, _ in PLANS],
        "same_input_and_flow_noise": True,
        "rotated_plan_order": True,
        "raw_shared_memory_transport": bool(args.raw_shared_memory_transport),
        "server_metadata": metadata,
        "baseline_action_sha256": baseline_digest.hexdigest(),
        "profiles": summarize_rows(rows),
        "switch_audit": summarize_switch(switch_rows),
        "rows": rows,
        "switch_rows": switch_rows,
    }
    atomic_json(args.output, payload)
    print(json.dumps({"profiles": payload["profiles"], "switch_audit": payload["switch_audit"]}, indent=2))


if __name__ == "__main__":
    main()
