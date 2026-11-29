"""Matched-input scan of one QuantVLA Flow BF16-bypass layer moved to W4.

The current production P8F4 action from an immutable baseline profile is the
incremental reference. Independently stored W16 episode actions remain the
total-error reference. Rollout outcomes are never read.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from analysis1.constants import ACTION_SCALES, REPLAN_STEPS
from analysis1.protocol import DeterministicPolicyClient
from analysis1.storage import load_episode
from analysis2.quantvla_six_plan_profile import (
    atomic_json,
    directional_rms,
    distribution,
    infer,
    request_payload,
)


PRODUCTION_BYPASS = (0, 1, 3, 4, 6, 7, 9, 10, 12, 13, 15, 16)
PROTOCOL = "dyq-quantvla-flow-bypass-layer-scan-v1"


def vector_rms(candidate: np.ndarray, reference: np.ndarray) -> float:
    residual = (
        np.asarray(candidate, dtype=np.float64)[:REPLAN_STEPS, :6]
        - np.asarray(reference, dtype=np.float64)[:REPLAN_STEPS, :6]
    ) / ACTION_SCALES[None, :]
    return float(np.sqrt(np.mean(np.square(residual))))


def baseline_actions(
    payload: dict[str, object],
) -> tuple[
    dict[tuple[str, int], np.ndarray],
    dict[tuple[str, int], int],
]:
    result: dict[tuple[str, int], np.ndarray] = {}
    task_ids: dict[tuple[str, int], int] = {}
    for row in payload["rows"]:
        if row["plan"] != "P8F4":
            continue
        key = (str(Path(str(row["episode"]))), int(row["replan"]))
        if key in result:
            raise ValueError(f"duplicate baseline P8F4 row: {key}")
        result[key] = np.asarray(row["runtime_actions"], dtype=np.float32)
        task_ids[key] = int(row["task_id"])
    if not result:
        raise ValueError("baseline profile has no P8F4 actions")
    return result, task_ids


def summarize(rows: list[dict[str, object]], plan: str) -> dict[str, object]:
    selected = [row for row in rows if row["plan"] == plan]
    return {
        "incremental_vector_error": distribution(
            float(row["incremental_vector_error"]) for row in selected
        ),
        "incremental_translation_error": distribution(
            float(row["incremental_translation_error"]) for row in selected
        ),
        "incremental_rotation_error": distribution(
            float(row["incremental_rotation_error"]) for row in selected
        ),
        "total_translation_error": distribution(
            float(row["total_translation_error"]) for row in selected
        ),
        "total_rotation_error": distribution(
            float(row["total_rotation_error"]) for row in selected
        ),
        "client_ms": distribution(float(row["client_ms"]) for row in selected),
        "flow_gpu_ms": distribution(float(row["flow_gpu_ms"]) for row in selected),
        "all_gpu_audits_clean": all(bool(row["gpu_clean"]) for row in selected),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8017)
    parser.add_argument("--baseline-profile", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--states-per-task", type=int, default=2)
    args = parser.parse_args()

    baseline_payload = json.loads(args.baseline_profile.read_text())
    baseline, task_ids = baseline_actions(baseline_payload)
    keys: list[tuple[str, int]] = []
    for task_id in sorted(set(task_ids.values())):
        task_keys = sorted(key for key, value in task_ids.items() if value == task_id)
        keys.extend(task_keys[: args.states_per_task])
    rows: list[dict[str, object]] = []
    with DeterministicPolicyClient(
        args.host, args.port, raw_shared_memory_transport=True
    ) as client:
        metadata = dict(client.metadata)
        current_bypass = tuple(int(value) for value in metadata["runtime_flow_bf16_layers"])
        promoted = tuple(sorted(set(PRODUCTION_BYPASS) - set(current_bypass)))
        if not promoted:
            raise RuntimeError("scan server did not promote a BF16 Flow layer to W4")
        if not set(current_bypass).issubset(PRODUCTION_BYPASS):
            raise RuntimeError("scan server introduced an unknown BF16 bypass layer")
        if metadata.get("flow_a2_iterations") != [0, 1]:
            raise RuntimeError("scan requires the frozen Flow-A2 scope [0,1]")
        for ordinal, (episode_text, replan) in enumerate(keys):
            episode = Path(episode_text)
            attrs, arrays = load_episode(episode)
            observation, noise, w16 = request_payload(attrs, arrays, replan)
            reference = baseline[(episode_text, replan)]
            plans = (("P8F4", 8, 4), ("P8F2", 8, 2))
            if ordinal % 2:
                plans = plans[::-1]
            for name, prefix_bits, flow_bits in plans:
                action, timing, client_ms, clean = infer(
                    client, observation, noise, prefix_bits, flow_bits
                )
                inc_t, inc_r = directional_rms(action, reference)
                total_t, total_r = directional_rms(action, w16)
                rows.append(
                    {
                        "episode": episode_text,
                        "task_id": int(attrs["task_id"]),
                        "init_index": int(attrs["init_index"]),
                        "replan": int(replan),
                        "plan": name,
                        "incremental_vector_error": vector_rms(action, reference),
                        "incremental_translation_error": inc_t,
                        "incremental_rotation_error": inc_r,
                        "total_translation_error": total_t,
                        "total_rotation_error": total_r,
                        "client_ms": client_ms,
                        "flow_gpu_ms": timing["flow_gpu_ms"],
                        "runtime_actions": action.tolist(),
                        "gpu_clean": clean,
                    }
                )

    payload: dict[str, object] = {
        "protocol": PROTOCOL,
        "baseline_profile": str(args.baseline_profile),
        "states": len(keys),
        "production_bf16_layers": list(PRODUCTION_BYPASS),
        "candidate_bf16_layers": list(current_bypass),
        "promoted_w4_layers": list(promoted),
        "flow_a2_iterations": [0, 1],
        "same_input_and_flow_noise": True,
        "rotated_plan_order": True,
        "server_metadata": metadata,
        "profiles": {
            "P8F4": summarize(rows, "P8F4"),
            "P8F2": summarize(rows, "P8F2"),
        },
        "rows": rows,
    }
    atomic_json(args.output, payload)
    print(json.dumps({"promoted": promoted, "profiles": payload["profiles"]}, indent=2))


if __name__ == "__main__":
    main()
