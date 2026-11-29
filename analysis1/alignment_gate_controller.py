"""Held-out causal test of a three-dimensional rotation-debt alignment gate.

The protocol is deliberately minimal. Translation receives only the current
signed-QDQ correction. Rotation keeps a three-vector debt. The sole gate is
the sign of one dot product between retained debt and the current rotation
proxy. No FP/A8 output, task identity, trajectory bank, or extra policy call is
available to a runtime branch.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, Mapping, Sequence

import numpy as np

from analysis1.component_debt_controller import apply_correction, sha256_file
from analysis1.constants import ACTION_SCALES, REPLAN_STEPS
from analysis1.storage import episode_complete, load_episode, save_episode
from analysis1.visual_propagation_protocol import array_sha256, observation_sha256


PROTOCOL_VERSION = "analysis1-alignment-gate-controller-v1"
REFERENCE_ROOT = Path("runs/analysis1/data/references/torch_fp/libero_10")
OUTPUT_ROOT = Path("runs/analysis1_alignment_gate_v1")
MANIFEST = OUTPUT_ROOT / "manifests" / "protocol.json"
STATS = OUTPUT_ROOT / "analysis" / "stats.json"
FIGURE = OUTPUT_ROOT / "analysis" / "alignment_gate_v2.png"

ROTATION_RETENTION = 0.967
LOCAL_FRACTION = 0.10
HISTORY_FRACTION = 0.10
ROLLOUT_REPLANS = 7
CONTINUOUS_DIMS = 6
STATE_TOLERANCE = 1e-6
ACTION_TOLERANCE = 1e-7
RENDER_TOLERANCE_UINT8 = 1
BOOTSTRAP_REPLICATES = 10_000
PROGRESSES = (0.20, 0.50, 0.80)

# Frozen candidate-held-out list specified before any PyTorch W4 result existed.
# The first successful item is used for the pilot; later items are reserved for
# a preregistered expansion and are not opened here.
FROZEN_CANDIDATES = {
    0: (0, 5, 9),
    1: (0, 3, 5),
    2: (0, 1, 4),
    3: (1, 2, 4),
    4: (1, 2, 4),
    5: (0, 4, 7),
    6: (1, 2, 3),
    7: (1, 2, 4),
    8: (0, 1, 2),
    9: (0, 2, 3),
}

MODES = (
    "w4a4",
    "local_only",
    "always_history",
    "positive_gate",
    "negative_gate",
)


def write_json_exclusive(path: Path, payload: Mapping[str, object]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite frozen output: {path}")
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def alignment_update(
    mode: str,
    previous_rotation_debt: np.ndarray,
    q_step: np.ndarray,
    *,
    retention: float = ROTATION_RETENTION,
    local_fraction: float = LOCAL_FRACTION,
    history_fraction: float = HISTORY_FRACTION,
    previous_chunk: np.ndarray | None = None,
    current_chunk: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Return correction, next rotation debt, signed work, and binary gate."""

    state = np.asarray(previous_rotation_debt, dtype=np.float64)
    q = np.asarray(q_step, dtype=np.float64)
    if state.shape != (3,) or q.shape != (CONTINUOUS_DIMS,):
        raise ValueError(f"Expected (3,) state and (6,) q, got {state.shape}/{q.shape}")
    if mode not in MODES:
        raise ValueError(f"Unknown mode: {mode}")
    if mode == "w4a4":
        return np.zeros(6, dtype=np.float64), np.zeros(3, dtype=np.float64), 0.0, 0.0

    retained = retention * state
    work = float(np.dot(retained, q[3:6]))
    if mode == "always_history":
        gate = 1.0
    elif mode == "positive_gate":
        gate = float(work > 0.0)
    elif mode == "negative_gate":
        gate = float(work < 0.0)
    else:  # local_only
        gate = 0.0

    correction = np.zeros(6, dtype=np.float64)
    correction[:3] = -local_fraction * q[:3]
    correction[3:6] = (
        -local_fraction * q[3:6] - history_fraction * gate * retained
    )
    # Compensation-aware accounting: executed corrections are subtracted from
    # the predicted action-space debt. Translation is intentionally stateless.
    next_state = retained + q[3:6] + correction[3:6]
    return correction, next_state, work, gate


def _reference(task_id: int, init_index: int) -> Path:
    return (
        REFERENCE_ROOT
        / f"task_{task_id:02d}"
        / f"init_{init_index:02d}_policyseed_0.h5"
    )


def _anchors(num_replans: int) -> list[int]:
    latest = num_replans - ROLLOUT_REPLANS - 1
    if latest < 1:
        raise ValueError(f"Reference too short: {num_replans}")
    values = [int(round(progress * latest)) for progress in PROGRESSES]
    if len(set(values)) != len(values):
        raise ValueError(f"Non-unique anchors for N={num_replans}: {values}")
    return values


def freeze_protocol(args: argparse.Namespace) -> None:
    units = []
    selected = {}
    for task_id in range(10):
        chosen = None
        for init_index in FROZEN_CANDIDATES[task_id]:
            path = _reference(task_id, init_index)
            if not episode_complete(path):
                continue
            attrs, _ = load_episode(path)
            if bool(attrs.get("success")):
                chosen = (init_index, path, attrs)
                break
        if chosen is None:
            raise RuntimeError(f"No successful frozen candidate for task {task_id}")
        init_index, path, attrs = chosen
        selected[str(task_id)] = init_index
        for anchor in _anchors(int(attrs["num_replans"])):
            units.append(
                {
                    "task_id": task_id,
                    "init_index": init_index,
                    "anchor": anchor,
                    "reference_file": str(path.resolve()),
                    "reference_sha256": sha256_file(path),
                }
            )
    if len(units) != 30:
        raise RuntimeError(f"Expected 30 pilot units, got {len(units)}")
    payload: Dict[str, object] = {
        "protocol_version": PROTOCOL_VERSION,
        "selection": "first successful entry in the previously frozen candidate-held-out list; one initial state per LIBERO-10 task",
        "selection_result_access_audit": "success and reference length only; no W4 action, debt, drift, or controller outcome accessed",
        "selected_initial_states": selected,
        "reserved_expansion_candidates": {
            str(task): list(values[1:]) for task, values in FROZEN_CANDIDATES.items()
        },
        "constants": {
            "modes": list(MODES),
            "progresses": list(PROGRESSES),
            "rollout_replans": ROLLOUT_REPLANS,
            "rotation_retention": ROTATION_RETENTION,
            "local_fraction": LOCAL_FRACTION,
            "history_fraction": HISTORY_FRACTION,
            "positive_gate": "dot(retained_rotation_debt,current_rotation_q)>0",
            "negative_control": "dot(retained_rotation_debt,current_rotation_q)<0",
            "translation_memory": "none",
            "runtime_forward_per_replan": "one W4A4 call",
            "runtime_fp": False,
            "runtime_a8": False,
            "training": False,
            "trajectory_bank": False,
            "clipping": "forbidden",
        },
        "units": units,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    payload["protocol_sha256"] = hashlib.sha256(encoded).hexdigest()
    write_json_exclusive(args.output, payload)
    print(json.dumps({"output": str(args.output), "units": 30, "selected": selected}, indent=2))


def load_protocol(path: Path) -> Dict[str, object]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("protocol_version") != PROTOCOL_VERSION:
        raise RuntimeError(f"Protocol mismatch: {path}")
    copied = dict(payload)
    expected = str(copied.pop("protocol_sha256"))
    encoded = json.dumps(copied, sort_keys=True, separators=(",", ":")).encode()
    if hashlib.sha256(encoded).hexdigest() != expected:
        raise RuntimeError(f"Protocol hash mismatch: {path}")
    return payload


def destination(root: Path, unit: Mapping[str, object]) -> Path:
    return (
        Path(root)
        / "data"
        / f"task_{int(unit['task_id']):02d}"
        / f"init_{int(unit['init_index']):02d}"
        / f"anchor_{int(unit['anchor']):03d}.h5"
    )


def collect_unit(
    client,
    suite,
    protocol,
    unit,
    output: Path,
    *,
    modes: Sequence[str] = MODES,
    update_fn=alignment_update,
    protocol_version: str = PROTOCOL_VERSION,
    kind: str = "alignment_gate_controller",
) -> Dict[str, object]:
    from analysis1.libero_env import arrays_to_pose, current_pose, policy_observation, restore_observation
    from analysis1.mechanism_collect import _reset_to_reference, _step_prefix
    from analysis1.mechanism_protocol import signed_pose_response

    if output.exists():
        if episode_complete(output):
            return {"status": "complete", "file": str(output)}
        raise FileExistsError(f"Refusing to overwrite incomplete output: {output}")

    reference_attrs, reference = load_episode(Path(str(unit["reference_file"])))
    task_id, init_index, anchor = (int(unit[k]) for k in ("task_id", "init_index", "anchor"))
    task = suite.get_task(task_id)
    initial_state = np.asarray(suite.get_task_init_states(task_id)[init_index], dtype=np.float64)
    prompt = str(reference_attrs["prompt"])
    env_seed = int(reference_attrs["env_seed"])
    object_names = [str(value) for value in reference["pose/object_names"]]

    all_q, all_correction, all_state, all_work, all_gate = [], [], [], [], []
    all_base, all_action, all_pose, all_done, all_hashes = [], [], [], [], []
    resets, initial_sims, first_bases, first_hashes = [], [], [], []
    reachable_modes, requested_maxima = [], []
    monitor_difference = 0.0
    maximum_realization_error = 0.0
    maximum_executed_abs = 0.0

    for mode_index, mode in enumerate(modes):
        env, observation, reset = _reset_to_reference(
            task, initial_state, env_seed, reference, prompt, anchor
        )
        resets.append([reset["sim_state_max_abs"], reset["policy_state_max_abs"], reset["render_max_abs"]])
        initial_sims.append(np.asarray(env.get_sim_state(), dtype=np.float64).copy())
        state = np.zeros(3, dtype=np.float64)
        q_values, corrections, states, works, gates = [], [], [], [], []
        bases, actions, poses, dones, hashes = [], [], [], [], []
        reachable, requested_maximum = True, 0.0
        first_base = None
        first_hash = None
        try:
            for local in range(ROLLOUT_REPLANS):
                absolute = anchor + local
                request = restore_observation(reference, absolute, prompt) if local == 0 else policy_observation(observation, prompt)
                noise = np.asarray(reference["flow_noise"][absolute], dtype=np.float32)
                response = client.infer(
                    dict(request), noise, variants=("w4a4",),
                    monitor_qre=False, monitor_signed_qdq=True,
                )
                base = np.asarray(response["actions"]["w4a4"], dtype=np.float32)
                signed = np.asarray(response["signed_qdq"]["w4a4"]["action_residual_last1"], dtype=np.float64)
                if signed.shape[0] < REPLAN_STEPS or signed.shape[1] < CONTINUOUS_DIMS:
                    raise ValueError(f"Unexpected signed proxy shape: {signed.shape}")
                q_step = np.sum(signed[:REPLAN_STEPS, :CONTINUOUS_DIMS], axis=0)
                correction, next_state, work, gate = update_fn(
                    mode,
                    state,
                    q_step,
                    previous_chunk=None if not bases else bases[-1],
                    current_chunk=base,
                )

                requested = np.asarray(base, dtype=np.float64).copy()
                delta = correction * ACTION_SCALES / float(REPLAN_STEPS)
                requested[:REPLAN_STEPS, :CONTINUOUS_DIMS] += delta[None, :]
                requested_maximum = max(requested_maximum, float(np.max(np.abs(requested[:REPLAN_STEPS, :CONTINUOUS_DIMS]))))
                realized = np.clip(requested[:REPLAN_STEPS, :CONTINUOUS_DIMS], -1.0, 1.0) - np.clip(np.asarray(base, dtype=np.float64)[:REPLAN_STEPS, :CONTINUOUS_DIMS], -1.0, 1.0)
                realization_error = float(np.max(np.abs(realized - delta[None, :])))
                maximum_realization_error = max(maximum_realization_error, realization_error)
                if realization_error > ACTION_TOLERANCE:
                    reachable = False
                    break
                action = apply_correction(base, correction)

                if local == 0:
                    first_base = base.copy()
                    first_hash = observation_sha256(request)
                if mode_index == 0 and local == 0:
                    unmonitored = client.infer(dict(request), noise, variants=("w4a4",), monitor_qre=False, monitor_signed_qdq=False)
                    monitor_difference = float(np.max(np.abs(base - np.asarray(unmonitored["actions"]["w4a4"], dtype=np.float32))))

                observation, done_offset = _step_prefix(env, observation, action)
                pose = current_pose(observation, object_names=object_names)
                pose_vector = signed_pose_response(pose, arrays_to_pose(reference, absolute + 1))[:CONTINUOUS_DIMS]
                q_values.append(q_step)
                corrections.append(correction)
                states.append(next_state)
                works.append(work)
                gates.append(gate)
                bases.append(base)
                actions.append(action)
                poses.append(pose_vector)
                dones.append(done_offset)
                hashes.append(observation_sha256(request))
                maximum_executed_abs = max(maximum_executed_abs, float(np.max(np.abs(np.clip(action[:REPLAN_STEPS, :CONTINUOUS_DIMS], -1.0, 1.0)))))
                state = next_state
        finally:
            env.close()

        if first_base is None:
            first_base = base.copy()
            first_hash = observation_sha256(request)
        first_bases.append(first_base)
        first_hashes.append(first_hash)
        reachable_modes.append(reachable)
        requested_maxima.append(requested_maximum)
        if not reachable:
            q_values = np.full((ROLLOUT_REPLANS, 6), np.nan)
            corrections = np.full_like(q_values, np.nan)
            states = np.full((ROLLOUT_REPLANS, 3), np.nan)
            works = np.full(ROLLOUT_REPLANS, np.nan)
            gates = np.full(ROLLOUT_REPLANS, np.nan)
            bases = np.full((ROLLOUT_REPLANS, 10, 7), np.nan)
            actions = np.full_like(bases, np.nan)
            poses = np.full((ROLLOUT_REPLANS, 6), np.nan)
            dones = np.full(ROLLOUT_REPLANS, -2, dtype=np.int16)
            hashes = ["unreachable"] * ROLLOUT_REPLANS
        all_q.append(np.stack(q_values))
        all_correction.append(np.stack(corrections))
        all_state.append(np.stack(states))
        all_work.append(np.asarray(works))
        all_gate.append(np.asarray(gates))
        all_base.append(np.stack(bases))
        all_action.append(np.stack(actions))
        all_pose.append(np.stack(poses))
        all_done.append(np.asarray(dones))
        all_hashes.append(hashes)

    initial_difference = float(np.max(np.abs(np.stack(initial_sims) - initial_sims[0])))
    first_action_difference = float(np.max(np.abs(np.stack(first_bases) - first_bases[0])))
    reset_values = np.asarray(resets, dtype=np.float64)
    if initial_difference >= STATE_TOLERANCE or first_action_difference >= STATE_TOLERANCE:
        raise RuntimeError(f"Paired start mismatch: state={initial_difference} action={first_action_difference}")
    if len(set(first_hashes)) != 1:
        raise RuntimeError("Paired branches do not share their first policy input")
    if float(np.max(reset_values[:, :2])) >= STATE_TOLERANCE or int(np.max(reset_values[:, 2])) > RENDER_TOLERANCE_UINT8:
        raise RuntimeError(f"Reset audit failed: {reset_values}")
    if monitor_difference >= STATE_TOLERANCE:
        raise RuntimeError(f"Monitor changed action by {monitor_difference}")

    flow_hashes = [array_sha256(np.asarray(reference["flow_noise"][anchor + local], dtype=np.float32)) for local in range(ROLLOUT_REPLANS)]
    save_episode(
        output,
        {
            "kind": kind,
            "protocol_version": protocol_version,
            "protocol_sha256": str(protocol["protocol_sha256"]),
            "suite": "libero_10",
            "task_id": task_id,
            "init_index": init_index,
            "anchor": anchor,
            "reference_file": str(unit["reference_file"]),
            "runtime_fp": False,
            "runtime_a8": False,
            "training": False,
            "trajectory_bank": False,
        },
        {
            "runtime/q_step": np.asarray(all_q, dtype=np.float32),
            "runtime/correction": np.asarray(all_correction, dtype=np.float32),
            "runtime/rotation_debt": np.asarray(all_state, dtype=np.float32),
            "runtime/signed_work": np.asarray(all_work, dtype=np.float32),
            "runtime/gate": np.asarray(all_gate, dtype=np.float32),
            "action/base": np.asarray(all_base, dtype=np.float32),
            "action/executed": np.asarray(all_action, dtype=np.float32),
            "truth/eef_pose_vector": np.asarray(all_pose, dtype=np.float64),
            "outcome/done_offset": np.asarray(all_done, dtype=np.int16),
            "audit/reset": reset_values,
            "audit/initial_state_difference": np.asarray(initial_difference),
            "audit/first_action_difference": np.asarray(first_action_difference),
            "audit/monitor_action_difference": np.asarray(monitor_difference),
            "audit/maximum_executed_abs": np.asarray(maximum_executed_abs),
            "audit/maximum_requested_abs": np.asarray(requested_maxima),
            "audit/mode_reachable": np.asarray(reachable_modes, dtype=np.bool_),
            "audit/maximum_realization_error": np.asarray(maximum_realization_error),
        },
        {
            "runtime/mode_names": list(modes),
            "runtime/input_hashes": ["|".join(values) for values in all_hashes],
            "runtime/flow_noise_hashes": flow_hashes,
        },
    )
    return {"status": "collected", "task_id": task_id, "init_index": init_index, "anchor": anchor, "reachable_modes": int(sum(reachable_modes))}


def collect(args: argparse.Namespace) -> None:
    from analysis1.libero_env import make_suite
    from analysis1.protocol import DeterministicPolicyClient

    protocol = load_protocol(args.manifest)
    units = list(protocol["units"])
    if args.task_id is not None:
        units = [u for u in units if int(u["task_id"]) == args.task_id]
    if args.limit is not None:
        units = units[: args.limit]
    suite = make_suite("libero_10")
    started = time.monotonic()
    with DeterministicPolicyClient(args.host, args.port) as client:
        if "w4a4" not in client.metadata.get("variants", []):
            raise RuntimeError(f"Port {args.port} is not a W4A4 server")
        if not bool(client.metadata.get("signed_qdq_monitor", False)):
            raise RuntimeError("Server does not expose signed-QDQ monitoring")
        for position, unit in enumerate(units, start=1):
            result = collect_unit(client, suite, protocol, unit, destination(args.output, unit))
            elapsed = time.monotonic() - started
            print(json.dumps({**result, "position": position, "units": len(units), "elapsed_s": elapsed, "eta_s": elapsed / position * (len(units) - position)}), flush=True)


def _hierarchical(rows: Sequence[Mapping[str, object]], key: str, seed: int) -> Dict[str, object]:
    by_task_init: Dict[int, Dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        by_task_init[int(row["task_id"])][int(row["init_index"])].append(float(row[key]))
    collapsed = {task: {init: float(np.mean(values)) for init, values in inits.items()} for task, inits in by_task_init.items()}
    task_values = {task: float(np.mean(list(inits.values()))) for task, inits in collapsed.items()}
    tasks = sorted(task_values)
    if not tasks:
        return {"estimate": float("nan"), "ci95": [float("nan"), float("nan")], "positive_tasks": 0, "task_effects": {}, "tasks": 0, "initial_states": 0}
    rng = np.random.default_rng(seed)
    draws = np.empty(BOOTSTRAP_REPLICATES)
    for draw in range(BOOTSTRAP_REPLICATES):
        values = []
        for sampled_task in rng.choice(tasks, size=len(tasks), replace=True):
            inits = list(collapsed[int(sampled_task)].values())
            values.append(float(np.mean(rng.choice(inits, size=len(inits), replace=True))))
        draws[draw] = float(np.mean(values))
    return {
        "estimate": float(np.mean(list(task_values.values()))),
        "ci95": np.quantile(draws, [0.025, 0.975]).tolist(),
        "positive_tasks": int(sum(v > 0 for v in task_values.values())),
        "task_effects": {str(k): v for k, v in task_values.items()},
        "tasks": len(tasks),
        "initial_states": int(sum(len(v) for v in collapsed.values())),
    }


def analyze(args: argparse.Namespace) -> Dict[str, object]:
    protocol = load_protocol(args.manifest)
    index = {name: i for i, name in enumerate(MODES)}
    units, missing = [], []
    audit = {"initial_state_difference": 0.0, "first_action_difference": 0.0, "monitor_action_difference": 0.0, "maximum_executed_abs": 0.0, "maximum_realization_error": 0.0}
    reachable_counts = np.zeros(len(MODES), dtype=np.int64)
    for unit in protocol["units"]:
        path = destination(args.output, unit)
        if not episode_complete(path):
            missing.append(str(path))
            continue
        attrs, arrays = load_episode(path)
        pose = np.asarray(arrays["truth/eef_pose_vector"], dtype=np.float64)
        reachable = np.asarray(arrays["audit/mode_reachable"], dtype=bool)
        reachable_counts += reachable
        units.append({
            "task_id": int(attrs["task_id"]), "init_index": int(attrs["init_index"]), "anchor": int(attrs["anchor"]),
            "translation": np.linalg.norm(pose[..., :3], axis=-1),
            "rotation": np.linalg.norm(pose[..., 3:6], axis=-1),
            "gate": np.asarray(arrays["runtime/gate"], dtype=np.float64),
            "work": np.asarray(arrays["runtime/signed_work"], dtype=np.float64),
            "reachable": reachable,
        })
        for key in audit:
            audit[key] = max(audit[key], float(arrays[f"audit/{key}"]))
    if missing:
        raise RuntimeError(f"Missing {len(missing)} units; first={missing[0]}")

    late = slice(ROLLOUT_REPLANS - 2, ROLLOUT_REPLANS)
    effects: Dict[str, object] = {}
    comparisons = [
        ("local_vs_w4a4", "w4a4", "local_only"),
        ("always_vs_w4a4", "w4a4", "always_history"),
        ("positive_vs_w4a4", "w4a4", "positive_gate"),
        ("positive_vs_local", "local_only", "positive_gate"),
        ("positive_vs_always", "always_history", "positive_gate"),
        ("positive_vs_negative", "negative_gate", "positive_gate"),
    ]
    for label, lhs, rhs in comparisons:
        for metric in ("translation", "rotation"):
            rows = []
            for unit in units:
                if not (unit["reachable"][index[lhs]] and unit["reachable"][index[rhs]]):
                    continue
                lhs_value = float(np.mean(unit[metric][index[lhs], late]))
                rhs_value = float(np.mean(unit[metric][index[rhs], late]))
                rows.append({**unit, "effect": lhs_value - rhs_value})
            effects[f"{label}/{metric}"] = _hierarchical(rows, "effect", 20260830 + len(effects))

    curves = {}
    for metric in ("translation", "rotation"):
        for mode in MODES:
            entries = []
            for local in range(ROLLOUT_REPLANS):
                rows = [{**u, "value": float(u[metric][index[mode], local])} for u in units if u["reachable"][index[mode]]]
                entries.append(_hierarchical(rows, "value", 20260930 + local))
            curves[f"{mode}/{metric}"] = entries

    gate_rates = {}
    for mode in ("positive_gate", "negative_gate"):
        rows = [{**u, "value": float(np.nanmean(u["gate"][index[mode]]))} for u in units if u["reachable"][index[mode]]]
        gate_rates[mode] = _hierarchical(rows, "value", 20261030 + len(gate_rates))

    primary = effects["positive_vs_always/rotation"]
    sign_control = effects["positive_vs_negative/rotation"]
    result: Dict[str, object] = {
        "schema": PROTOCOL_VERSION,
        "units": len(units),
        "tasks": len({u["task_id"] for u in units}),
        "initial_states": len({(u["task_id"], u["init_index"]) for u in units}),
        "effects": effects,
        "curves": curves,
        "gate_rates": gate_rates,
        "reachability": {mode: {"units": int(reachable_counts[i]), "fraction": float(reachable_counts[i] / len(units))} for i, mode in enumerate(MODES)},
        "audit": audit,
        "pilot_gate": {
            "expand_if_positive_gate_beats_always_in_at_least_7_tasks": bool(primary["positive_tasks"] >= 7),
            "strict_success": bool(primary["ci95"][0] > 0 and primary["positive_tasks"] >= 8 and sign_control["ci95"][0] > 0 and sign_control["positive_tasks"] >= 8),
        },
    }
    write_json_exclusive(args.stats, result)
    print(json.dumps({k: v for k, v in result.items() if k != "curves"}, indent=2))
    return result


def plot(args: argparse.Namespace) -> None:
    import matplotlib.pyplot as plt

    stats = json.loads(Path(args.stats).read_text(encoding="utf-8"))
    labels = {"w4a4": "W4A4", "local_only": "Local only", "always_history": "Always history", "positive_gate": "Positive-dot gate", "negative_gate": "Negative-dot control"}
    colors = {"w4a4": "#4A5568", "local_only": "#D69E2E", "always_history": "#2B6CB0", "positive_gate": "#2F855A", "negative_gate": "#C53030"}
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    x = np.arange(1, ROLLOUT_REPLANS + 1)
    for mode in MODES:
        entries = stats["curves"][f"{mode}/rotation"]
        y = np.asarray([e["estimate"] for e in entries])
        lo = np.asarray([e["ci95"][0] for e in entries])
        hi = np.asarray([e["ci95"][1] for e in entries])
        axes[0].plot(x, y, label=labels[mode], color=colors[mode], linewidth=1.9)
        axes[0].fill_between(x, lo, hi, color=colors[mode], alpha=0.09, linewidth=0)
    axes[0].set(title="Held-out LIBERO-10 rotation drift", xlabel="Closed-loop replan", ylabel="EEF rotation drift")
    axes[0].grid(alpha=0.25, linewidth=0.6)

    names = ["local_vs_w4a4/rotation", "always_vs_w4a4/rotation", "positive_vs_w4a4/rotation", "positive_vs_always/rotation", "positive_vs_negative/rotation"]
    display = ["Local vs W4A4", "Always vs W4A4", "Gate vs W4A4", "Gate vs always", "Gate vs negative"]
    entries = [stats["effects"][name] for name in names]
    y = np.arange(len(entries))
    estimates = np.asarray([e["estimate"] for e in entries])
    lo = np.asarray([e["ci95"][0] for e in entries])
    hi = np.asarray([e["ci95"][1] for e in entries])
    axes[1].errorbar(estimates, y, xerr=np.vstack((estimates - lo, hi - estimates)), fmt="o", color="#2D3748", capsize=3)
    axes[1].axvline(0, color="#718096", linestyle="--", linewidth=1)
    axes[1].set_yticks(y, display)
    axes[1].invert_yaxis()
    axes[1].set(title="Late paired causal effects", xlabel="Rotation drift reduction")
    axes[1].grid(axis="x", alpha=0.25, linewidth=0.6)
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.985),
        ncol=5,
        frameon=False,
    )
    fig.subplots_adjust(left=0.08, right=0.985, bottom=0.15, top=0.79, wspace=0.32)
    fig.savefig(args.figure, dpi=220, bbox_inches="tight")
    fig.savefig(args.figure.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(args.figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    freeze = sub.add_parser("freeze")
    freeze.add_argument("--output", type=Path, default=MANIFEST)
    freeze.set_defaults(func=freeze_protocol)
    collect_parser = sub.add_parser("collect")
    collect_parser.add_argument("--manifest", type=Path, default=MANIFEST)
    collect_parser.add_argument("--output", type=Path, default=OUTPUT_ROOT)
    collect_parser.add_argument("--host", default="127.0.0.1")
    collect_parser.add_argument("--port", type=int, default=8001)
    collect_parser.add_argument("--task-id", type=int)
    collect_parser.add_argument("--limit", type=int)
    collect_parser.set_defaults(func=collect)
    analyze_parser = sub.add_parser("analyze")
    analyze_parser.add_argument("--manifest", type=Path, default=MANIFEST)
    analyze_parser.add_argument("--output", type=Path, default=OUTPUT_ROOT)
    analyze_parser.add_argument("--stats", type=Path, default=STATS)
    analyze_parser.set_defaults(func=analyze)
    plot_parser = sub.add_parser("plot")
    plot_parser.add_argument("--stats", type=Path, default=STATS)
    plot_parser.add_argument("--figure", type=Path, default=FIGURE)
    plot_parser.set_defaults(func=plot)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
