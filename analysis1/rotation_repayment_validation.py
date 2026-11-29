"""Independent initial-state confirmation of half rotation-debt repayment.

The candidate is frozen from the development dose curve:

    dose = 0.5 * min(34.181 * ||z_rotation||, controller headroom)

Only pre-intervention W4A4 signed-QDQ proxies enter ``z_rotation``.  The
intervention performs one W4A8 forward and never computes the same-step A4
proxy.  All later recovery replans use ordinary W4A4.  The three paired modes
are A8-only, the frozen half repayment, and its exact equal-dose reverse.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Dict, Mapping

import numpy as np

from analysis1.alignment_gate_controller import _hierarchical
from analysis1.budget_projection_compensation import apply_rotation_treatment
from analysis1.component_debt_controller import sha256_file, write_json_exclusive
from analysis1.constants import flow_noise
from analysis1.precision_aware_rotation_compensation import (
    FOLLOWUP_REPLANS,
    HISTORY_REPLANS,
    _metric_arrays,
    history_only_scaled_debt,
    paired_history_treatments,
)
from analysis1.scaled_rotation_debt import _anchors, _signed_q_step
from analysis1.storage import episode_complete, load_episode, save_episode
from analysis1.visual_propagation_protocol import array_sha256, observation_sha256


PROTOCOL_VERSION = "analysis1-rotation-repayment-validation-v1"
OUTPUT_ROOT = Path("runs/analysis1_rotation_repayment_validation_v1")
MANIFEST = OUTPUT_ROOT / "manifests/protocol.json"
STATS = OUTPUT_ROOT / "analysis/stats.json"
FIGURE = OUTPUT_ROOT / "analysis/rotation_repayment_validation.png"
REFERENCE_ROOT = Path("runs/analysis1/data/references/torch_fp/libero_10")
DEVELOPMENT_STATS = Path("runs/analysis1_rotation_repayment_fraction_v1/analysis/stats.json")

ROTATION_RETENTION = 0.967
FROZEN_BETA = 0.50
FROZEN_GAMMA = 34.18133143797358
MODES = ("a8_only", "beta_half", "beta_half_anti")
STATE_TOLERANCE = 1e-6
RENDER_TOLERANCE_UINT8 = 1

# The order predates this validation.  Selection reads only FP success, never
# any A4/A8/controller outcome.  Tasks 8 and 9 skip failed FP references.
CANDIDATE_ORDER = {
    0: (0, 5, 9),
    1: (0, 3, 5),
    2: (0, 1, 4),
    3: (1, 2, 4),
    4: (1, 2, 4),
    5: (0, 4, 7),
    6: (1, 2, 3),
    7: (1, 2, 4),
    8: (0, 1, 2, 8, 11),
    9: (0, 2, 3, 4),
}


def reference_path(task_id: int, init_index: int) -> Path:
    return (
        REFERENCE_ROOT / f"task_{task_id:02d}"
        / f"init_{init_index:02d}_policyseed_0.h5"
    )


def stage_destination(root: Path, stage: str, unit: Mapping[str, object]) -> Path:
    return (
        Path(root) / stage / f"task_{int(unit['task_id']):02d}"
        / f"init_{int(unit['init_index']):02d}"
        / f"anchor_{int(unit['anchor']):03d}.h5"
    )


def _hash_payload(payload: Mapping[str, object]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def select_first_success(task_id: int) -> tuple[int, list[Dict[str, object]]]:
    """Select by frozen order using FP success as the sole admissibility check."""

    attempts = []
    for init_index in CANDIDATE_ORDER[task_id]:
        path = reference_path(task_id, init_index)
        if not episode_complete(path):
            attempts.append({"init_index": init_index, "status": "missing"})
            continue
        attrs, _ = load_episode(path)
        success = bool(attrs.get("success"))
        attempts.append({"init_index": init_index, "status": "success" if success else "fp_failed"})
        if success:
            return init_index, attempts
    raise RuntimeError(f"No successful frozen FP candidate for task {task_id}")


def freeze(args: argparse.Namespace) -> None:
    development = json.loads(Path(args.development_stats).read_text(encoding="utf-8"))
    selected_beta = float(development["selected_beta"])
    if selected_beta != FROZEN_BETA:
        raise RuntimeError(f"Expected frozen beta={FROZEN_BETA}, got {selected_beta}")
    units = []
    selection = {}
    for task_id in range(10):
        init_index, attempts = select_first_success(task_id)
        reference = reference_path(task_id, init_index)
        attrs, _ = load_episode(reference)
        selection[str(task_id)] = {"selected": init_index, "attempts": attempts}
        for anchor in _anchors(int(attrs["num_replans"])):
            units.append({
                "task_id": task_id,
                "init_index": init_index,
                "anchor": anchor,
                "reference_file": str(reference.resolve()),
                "reference_sha256": sha256_file(reference),
            })
    if len(units) != 30:
        raise RuntimeError(f"Expected 30 validation units, got {len(units)}")
    payload: Dict[str, object] = {
        "protocol_version": PROTOCOL_VERSION,
        "scope": "candidate-held-out for this controller; not globally unused across all prior analyses",
        "selection": selection,
        "development_stats": str(Path(args.development_stats).resolve()),
        "development_stats_sha256": sha256_file(args.development_stats),
        "constants": {
            "beta": FROZEN_BETA,
            "gamma": FROZEN_GAMMA,
            "rotation_retention": ROTATION_RETENTION,
            "history_replans": HISTORY_REPLANS,
            "followup_replans": FOLLOWUP_REPLANS,
            "modes": list(MODES),
            "history_state": "gamma*retention*z[k-1]; current-step A4 proxy forbidden",
            "intervention": "one W4A8 forward",
            "recovery": "one W4A4 forward per later replan",
            "runtime_fp": False,
            "same_step_dual_precision": False,
            "training": False,
            "trajectory_bank": False,
        },
        "acceptance": {
            "primary": "beta_half vs a8_only late whitened 6D effect CI lower >0 and >=8/10 tasks",
            "direction": "correct vs exact equal-dose reverse 6D effect CI lower >0 and >=8/10 tasks",
            "translation_safety": "beta_half vs a8_only translation effect CI upper >=0",
            "no_parameter_changes": True,
        },
        "units": units,
    }
    payload["protocol_sha256"] = _hash_payload(payload)
    write_json_exclusive(args.output, payload)
    print(json.dumps({"output": str(args.output), "units": len(units), "selection": selection}, indent=2))


def load_protocol(path: Path) -> Dict[str, object]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("protocol_version") != PROTOCOL_VERSION:
        raise RuntimeError(f"Protocol mismatch: {path}")
    copied = dict(payload)
    expected = str(copied.pop("protocol_sha256"))
    if _hash_payload(copied) != expected:
        raise RuntimeError(f"Protocol hash mismatch: {path}")
    return payload


def _reset_and_replay(suite, unit, history_actions: np.ndarray | None = None):
    from analysis1.libero_env import policy_observation
    from analysis1.mechanism_collect import _reset_to_reference, _step_prefix

    reference_attrs, reference = load_episode(Path(str(unit["reference_file"])))
    task_id = int(unit["task_id"])
    init_index = int(unit["init_index"])
    anchor = int(unit["anchor"])
    start = anchor - HISTORY_REPLANS
    prompt = str(reference_attrs["prompt"])
    task = suite.get_task(task_id)
    initial_state = np.asarray(suite.get_task_init_states(task_id)[init_index], dtype=np.float64)
    env, observation, reset = _reset_to_reference(
        task, initial_state, int(reference_attrs["env_seed"]), reference, prompt, start
    )
    if history_actions is not None:
        for action in np.asarray(history_actions, dtype=np.float32):
            observation, _ = _step_prefix(env, observation, action)
    request = policy_observation(observation, prompt)
    return env, observation, request, reset, reference_attrs, reference


def collect_history_unit(client, suite, protocol, unit, output: Path) -> Dict[str, object]:
    from analysis1.libero_env import policy_observation
    from analysis1.mechanism_collect import _step_prefix

    if output.exists():
        if episode_complete(output):
            return {"status": "complete", "file": str(output)}
        raise FileExistsError(f"Refusing to overwrite incomplete output: {output}")
    if sha256_file(unit["reference_file"]) != str(unit["reference_sha256"]):
        raise RuntimeError("Frozen FP reference changed")
    env, observation, _, reset, reference_attrs, reference = _reset_and_replay(suite, unit)
    task_id = int(unit["task_id"])
    init_index = int(unit["init_index"])
    anchor = int(unit["anchor"])
    start = anchor - HISTORY_REPLANS
    prompt = str(reference_attrs["prompt"])
    actions, q_steps, monitor_ms = [], [], []
    try:
        for absolute in range(start, anchor):
            request = policy_observation(observation, prompt)
            noise = np.asarray(reference["flow_noise"][absolute], dtype=np.float32)
            response = client.infer(
                dict(request), noise, variants=("w4a4",), monitor_qre=False,
                monitor_signed_qdq=True,
            )
            action = np.asarray(response["actions"]["w4a4"], dtype=np.float32)
            qhat = _signed_q_step(response)
            actions.append(action)
            q_steps.append(qhat)
            monitor_ms.append(float(response["signed_qdq"]["w4a4"]["local_projection_cpu_ms"]))
            observation, _ = _step_prefix(env, observation, action)
        request = policy_observation(observation, prompt)
        simulator_state = np.asarray(env.get_sim_state(), dtype=np.float64).copy()
    finally:
        env.close()
    debt = history_only_scaled_debt(
        np.stack(q_steps), FROZEN_GAMMA, retention=ROTATION_RETENTION
    )
    reset_values = np.asarray([
        reset["sim_state_max_abs"], reset["policy_state_max_abs"], reset["render_max_abs"]
    ], dtype=np.float64)
    if np.max(reset_values[:2]) >= STATE_TOLERANCE or reset_values[2] > RENDER_TOLERANCE_UINT8:
        raise RuntimeError(f"History reset audit failed: {reset_values}")
    save_episode(
        output,
        {
            "kind": "rotation_repayment_validation_history",
            "protocol_version": PROTOCOL_VERSION,
            "protocol_sha256": str(protocol["protocol_sha256"]),
            "task_id": task_id, "init_index": init_index, "anchor": anchor,
            "current_step_a4_proxy": False,
        },
        {
            "history/action": np.stack(actions),
            "history/runtime_q_step": np.stack(q_steps),
            "state/history_only_scaled_rotation_debt": debt,
            "state/simulator": simulator_state,
            "audit/reset": reset_values,
            "audit/monitor_cpu_ms": np.asarray(monitor_ms),
        },
        {
            "audit/intervention_input_hash": observation_sha256(request),
            "audit/intervention_flow_noise_hash": array_sha256(
                np.asarray(reference["flow_noise"][anchor], dtype=np.float32)
            ),
        },
    )
    return {"status": "collected_history", "file": str(output), "debt_norm": float(np.linalg.norm(debt))}


def _collect_stage(args: argparse.Namespace, stage: str, unit_fn, required_variant: str) -> None:
    from analysis1.libero_env import make_suite
    from analysis1.protocol import DeterministicPolicyClient

    protocol = load_protocol(args.manifest)
    units = list(protocol["units"])
    if args.task_id is not None:
        units = [unit for unit in units if int(unit["task_id"]) == args.task_id]
    if args.limit is not None:
        units = units[: args.limit]
    suite = make_suite("libero_10")
    started = time.monotonic()
    with DeterministicPolicyClient(args.host, args.port) as client:
        if required_variant not in set(client.metadata.get("variants", [])):
            raise RuntimeError(f"Server must expose {required_variant}")
        if stage == "history" and not bool(client.metadata.get("signed_qdq_monitor", False)):
            raise RuntimeError("History server must expose signed-QDQ monitor")
        for position, unit in enumerate(units, start=1):
            result = unit_fn(client, suite, protocol, unit, stage_destination(args.output, stage, unit))
            elapsed = time.monotonic() - started
            print(json.dumps({**result, "position": position, "units": len(units),
                              "eta_s": elapsed / position * (len(units) - position)}), flush=True)


def collect_history(args: argparse.Namespace) -> None:
    _collect_stage(args, "history", collect_history_unit, "w4a4")


def collect_a8_unit(client, suite, protocol, unit, output: Path) -> Dict[str, object]:
    if output.exists():
        if episode_complete(output):
            return {"status": "complete", "file": str(output)}
        raise FileExistsError(f"Refusing to overwrite incomplete output: {output}")
    history_path = stage_destination(OUTPUT_ROOT, "history", unit)
    if not episode_complete(history_path):
        raise FileNotFoundError(history_path)
    history_attrs, history = load_episode(history_path)
    if str(history_attrs["protocol_sha256"]) != str(protocol["protocol_sha256"]):
        raise RuntimeError("History protocol mismatch")
    env, _, request, reset, _, reference = _reset_and_replay(
        suite, unit, history["history/action"]
    )
    anchor = int(unit["anchor"])
    noise = np.asarray(reference["flow_noise"][anchor], dtype=np.float32)
    try:
        replay_difference = float(np.max(
            np.abs(np.asarray(env.get_sim_state()) - np.asarray(history["state/simulator"]))
        ))
        response = client.infer(
            dict(request), noise, variants=("w4a8",), monitor_qre=False,
            monitor_signed_qdq=False,
        )
        action = np.asarray(response["actions"]["w4a8"], dtype=np.float32)
    finally:
        env.close()
    if replay_difference >= STATE_TOLERANCE:
        raise RuntimeError(f"A8 history replay mismatch: {replay_difference}")
    save_episode(
        output,
        {
            "kind": "rotation_repayment_validation_a8",
            "protocol_version": PROTOCOL_VERSION,
            "protocol_sha256": str(protocol["protocol_sha256"]),
            "task_id": int(unit["task_id"]), "init_index": int(unit["init_index"]),
            "anchor": anchor, "same_step_a4": False,
        },
        {
            "action/w4a8": action,
            "state/simulator": np.asarray(history["state/simulator"]),
            "flow_noise": noise,
            "audit/reset": np.asarray([
                reset["sim_state_max_abs"], reset["policy_state_max_abs"],
                reset["render_max_abs"], replay_difference,
            ]),
        },
        {"audit/input_hash": observation_sha256(request), "audit/noise_hash": array_sha256(noise)},
    )
    return {"status": "collected_a8", "file": str(output)}


def collect_a8(args: argparse.Namespace) -> None:
    _collect_stage(args, "a8", collect_a8_unit, "w4a8")


def half_treatments(base_action: np.ndarray, debt: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Frozen beta=0.5 correct and exact equal-dose reverse actions."""

    _, _, full_dose, capacity = paired_history_treatments(base_action, debt)
    dose = FROZEN_BETA * full_dose
    correct, correct_realized = apply_rotation_treatment(base_action, debt, dose, anti=False)
    reverse, reverse_realized = apply_rotation_treatment(base_action, debt, dose, anti=True)
    if abs(correct_realized - reverse_realized) > 1e-6 or abs(correct_realized - dose) > 1e-6:
        raise RuntimeError("Half-dose treatment realization failed")
    return correct, reverse, correct_realized, capacity


def _w4a4(client, observation, prompt, noise):
    from analysis1.libero_env import policy_observation

    request = policy_observation(observation, prompt)
    response = client.infer(
        dict(request), noise, variants=("w4a4",), monitor_qre=False,
        monitor_signed_qdq=False,
    )
    return request, np.asarray(response["actions"]["w4a4"], dtype=np.float32)


def collect_recovery_unit(client, suite, protocol, unit, output: Path) -> Dict[str, object]:
    from analysis1.libero_env import arrays_to_pose, current_pose
    from analysis1.mechanism_collect import _step_prefix
    from analysis1.mechanism_protocol import signed_pose_response

    if output.exists():
        if episode_complete(output):
            return {"status": "complete", "file": str(output)}
        raise FileExistsError(f"Refusing to overwrite incomplete output: {output}")
    history_path = stage_destination(OUTPUT_ROOT, "history", unit)
    a8_path = stage_destination(OUTPUT_ROOT, "a8", unit)
    if not episode_complete(history_path) or not episode_complete(a8_path):
        raise FileNotFoundError(f"Missing history/A8 companion for {unit}")
    _, history = load_episode(history_path)
    _, a8 = load_episode(a8_path)
    reference_attrs, reference = load_episode(Path(str(unit["reference_file"])))
    base = np.asarray(a8["action/w4a8"], dtype=np.float32)
    debt = np.asarray(history["state/history_only_scaled_rotation_debt"], dtype=np.float64)
    correct, reverse, dose, capacity = half_treatments(base, debt)
    interventions = {"a8_only": base, "beta_half": correct, "beta_half_anti": reverse}
    task_id = int(unit["task_id"])
    init_index = int(unit["init_index"])
    anchor = int(unit["anchor"])
    prompt = str(reference_attrs["prompt"])
    object_names = [str(value) for value in reference["pose/object_names"]]
    mode_pose, mode_actions, mode_resets = [], [], []
    for mode in MODES:
        env, observation, _, reset, _, _ = _reset_and_replay(
            suite, unit, history["history/action"]
        )
        replay = float(np.max(
            np.abs(np.asarray(env.get_sim_state()) - np.asarray(history["state/simulator"]))
        ))
        poses, actions = [], []
        try:
            for local in range(FOLLOWUP_REPLANS):
                absolute = anchor + local
                if local == 0:
                    action = interventions[mode]
                else:
                    noise = (
                        np.asarray(reference["flow_noise"][absolute], dtype=np.float32)
                        if absolute < len(reference["flow_noise"])
                        else flow_noise(
                            "libero_10", task_id, init_index, absolute,
                            int(reference_attrs["policy_seed"]),
                        )
                    )
                    _, action = _w4a4(client, observation, prompt, noise)
                observation, _ = _step_prefix(env, observation, action)
                pose = current_pose(observation, object_names=object_names)
                poses.append(signed_pose_response(
                    pose, arrays_to_pose(reference, absolute + 1)
                )[:6])
                actions.append(action)
        finally:
            env.close()
        mode_pose.append(np.stack(poses))
        mode_actions.append(np.stack(actions))
        mode_resets.append([
            reset["sim_state_max_abs"], reset["policy_state_max_abs"],
            reset["render_max_abs"], replay,
        ])
    reset_values = np.asarray(mode_resets, dtype=np.float64)
    if np.max(reset_values[:, :2]) >= STATE_TOLERANCE or np.max(reset_values[:, 2]) > RENDER_TOLERANCE_UINT8:
        raise RuntimeError(f"Recovery reset audit failed: {reset_values}")
    if np.max(reset_values[:, 3]) >= STATE_TOLERANCE:
        raise RuntimeError(f"Recovery replay audit failed: {reset_values}")
    save_episode(
        output,
        {
            "kind": "rotation_repayment_validation_recovery",
            "protocol_version": PROTOCOL_VERSION,
            "protocol_sha256": str(protocol["protocol_sha256"]),
            "task_id": task_id, "init_index": init_index, "anchor": anchor,
            "beta": FROZEN_BETA, "same_step_dual_precision": False,
        },
        {
            "state/history_only_scaled_rotation_debt": debt,
            "action/w4a8": base,
            "action/executed": np.asarray(mode_actions),
            "truth/eef_pose_vector": np.asarray(mode_pose),
            "treatment/realized_nrmse": np.asarray([0.0, dose, dose]),
            "treatment/common_capacity_nrmse": np.asarray(capacity),
            "audit/reset": reset_values,
        },
        {"mode/names": list(MODES)},
    )
    return {"status": "collected_recovery", "file": str(output), "dose": dose}


def collect_recovery(args: argparse.Namespace) -> None:
    _collect_stage(args, "data", collect_recovery_unit, "w4a4")


def analyze(args: argparse.Namespace) -> Dict[str, object]:
    protocol = load_protocol(args.manifest)
    index = {name: position for position, name in enumerate(MODES)}
    units = []
    audit = {"maximum_reset": 0.0, "maximum_replay_difference": 0.0}
    for unit in protocol["units"]:
        path = stage_destination(args.output, "data", unit)
        if not episode_complete(path):
            raise RuntimeError(f"Missing validation result: {path}")
        attrs, arrays = load_episode(path)
        metrics = _metric_arrays(arrays["truth/eef_pose_vector"])
        reset = np.asarray(arrays["audit/reset"], dtype=np.float64)
        units.append({
            "task_id": int(attrs["task_id"]), "init_index": int(attrs["init_index"]),
            "anchor": int(attrs["anchor"]), "metrics": metrics,
            "dose": float(np.asarray(arrays["treatment/realized_nrmse"])[1]),
        })
        audit["maximum_reset"] = max(audit["maximum_reset"], float(np.max(reset[:, :3])))
        audit["maximum_replay_difference"] = max(
            audit["maximum_replay_difference"], float(np.max(reset[:, 3]))
        )
    late = slice(FOLLOWUP_REPLANS - 2, FOLLOWUP_REPLANS)
    comparisons = (
        ("half_vs_a8", "a8_only", "beta_half"),
        ("correct_vs_reverse", "beta_half_anti", "beta_half"),
    )
    effects: Dict[str, object] = {}
    for label, lhs, rhs in comparisons:
        for metric in ("translation", "rotation", "eef"):
            rows = [{
                **unit,
                "effect": float(
                    np.mean(unit["metrics"][metric][index[lhs]][late])
                    - np.mean(unit["metrics"][metric][index[rhs]][late])
                ),
            } for unit in units]
            effects[f"{label}/{metric}"] = _hierarchical(
                rows, "effect", 20268400 + len(effects)
            )
    curves: Dict[str, object] = {}
    for mode in MODES:
        curves[mode] = []
        for local in range(FOLLOWUP_REPLANS):
            rows = [{**unit, "value": float(unit["metrics"]["eef"][index[mode], local])}
                    for unit in units]
            curves[mode].append(_hierarchical(rows, "value", 20268500 + local))
    primary = effects["half_vs_a8/eef"]
    direction = effects["correct_vs_reverse/eef"]
    translation = effects["half_vs_a8/translation"]
    result: Dict[str, object] = {
        "schema": PROTOCOL_VERSION,
        "scope": protocol["scope"],
        "units": len(units), "tasks": 10, "initial_states": 10,
        "frozen_beta": FROZEN_BETA, "frozen_gamma": FROZEN_GAMMA,
        "dose_quantiles": np.quantile([unit["dose"] for unit in units], [0.1, 0.5, 0.9]).tolist(),
        "effects": effects, "curves": curves, "audit": audit,
        "acceptance": {
            "half_improves_6d": bool(primary["ci95"][0] > 0 and primary["positive_tasks"] >= 8),
            "correct_beats_equal_reverse": bool(direction["ci95"][0] > 0 and direction["positive_tasks"] >= 8),
            "translation_not_significantly_harmed": bool(translation["ci95"][1] >= 0),
            "translation_point_not_worse": bool(translation["estimate"] >= 0),
        },
    }
    result["acceptance"]["controller_confirmed"] = bool(
        result["acceptance"]["half_improves_6d"]
        and result["acceptance"]["correct_beats_equal_reverse"]
        and result["acceptance"]["translation_not_significantly_harmed"]
    )
    write_json_exclusive(args.stats, result)
    print(json.dumps({key: value for key, value in result.items() if key != "curves"}, indent=2))
    return result


def plot(args: argparse.Namespace) -> None:
    import matplotlib.pyplot as plt

    stats = json.loads(Path(args.stats).read_text(encoding="utf-8"))
    colors = {"a8_only": "#3182CE", "beta_half": "#2F855A", "beta_half_anti": "#C53030"}
    labels = {"a8_only": "A8 only", "beta_half": "A8 + half debt", "beta_half_anti": "Equal reverse"}
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2))
    x = np.arange(1, FOLLOWUP_REPLANS + 1)
    for mode in MODES:
        entries = stats["curves"][mode]
        mean = np.asarray([entry["estimate"] for entry in entries])
        low = np.asarray([entry["ci95"][0] for entry in entries])
        high = np.asarray([entry["ci95"][1] for entry in entries])
        axes[0].plot(x, mean, color=colors[mode], linewidth=2, label=labels[mode])
        axes[0].fill_between(x, low, high, color=colors[mode], alpha=0.08)
    axes[0].set(title="Candidate-held-out recovery", xlabel="Replans after intervention", ylabel="Whitened 6D EEF drift")
    axes[0].grid(alpha=0.22)
    keys = (
        "half_vs_a8/translation", "half_vs_a8/rotation", "half_vs_a8/eef",
        "correct_vs_reverse/eef",
    )
    display = ("half: translation", "half: rotation", "half: 6D", "correct vs reverse: 6D")
    entries = [stats["effects"][key] for key in keys]
    estimate = np.asarray([entry["estimate"] for entry in entries])
    low = np.asarray([entry["ci95"][0] for entry in entries])
    high = np.asarray([entry["ci95"][1] for entry in entries])
    y = np.arange(len(keys))
    axes[1].errorbar(estimate, y, xerr=np.vstack((estimate-low, high-estimate)), fmt="o", color="#2D3748", capsize=3)
    axes[1].axvline(0, color="#718096", linestyle="--", linewidth=1)
    axes[1].set_yticks(y, display)
    axes[1].invert_yaxis()
    axes[1].set(title="Late paired causal effects", xlabel="Drift reduction (>0 is better)")
    axes[1].grid(axis="x", alpha=0.22)
    axes[0].legend(frameon=False)
    fig.tight_layout()
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.figure, dpi=220, bbox_inches="tight")
    fig.savefig(args.figure.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(args.figure)


def _add_collect_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--output", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--task-id", type=int)
    parser.add_argument("--limit", type=int)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freezing = commands.add_parser("freeze")
    freezing.add_argument("--development-stats", type=Path, default=DEVELOPMENT_STATS)
    freezing.add_argument("--output", type=Path, default=MANIFEST)
    freezing.set_defaults(func=freeze)
    history = commands.add_parser("collect-history")
    _add_collect_args(history)
    history.set_defaults(func=collect_history)
    a8 = commands.add_parser("collect-a8")
    _add_collect_args(a8)
    a8.set_defaults(func=collect_a8)
    recovery = commands.add_parser("collect-recovery")
    _add_collect_args(recovery)
    recovery.set_defaults(func=collect_recovery)
    analysis = commands.add_parser("analyze")
    analysis.add_argument("--manifest", type=Path, default=MANIFEST)
    analysis.add_argument("--output", type=Path, default=OUTPUT_ROOT)
    analysis.add_argument("--stats", type=Path, default=STATS)
    analysis.set_defaults(func=analyze)
    plotting = commands.add_parser("plot")
    plotting.add_argument("--stats", type=Path, default=STATS)
    plotting.add_argument("--figure", type=Path, default=FIGURE)
    plotting.set_defaults(func=plot)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
