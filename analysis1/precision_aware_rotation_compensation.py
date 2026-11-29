"""Mechanism screen for precision-aware local correction plus rotation debt.

The experiment combines two independently supported observations without ever
running A4 and A8 at the same deployed replan:

* a single W4A8 replan is the local-error treatment (the dynamic-precision
  policy would choose A8 instead of A4 at that step); and
* a three-dimensional signed state accumulated during the preceding W4A4
  replans repays historical rotation debt.

Collection is deliberately split into two immutable stages.  The W4A8 server
first produces only the intervention action on the frozen state.  A subsequent
W4A4 server replays that action, applies the cheap rotation correction, and is
used for every recovery replan.  Thus no branch performs a same-step A4/A8
dual forward, and A8 has no access to rollout outcomes.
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
from analysis1.budget_projection_compensation import (
    apply_rotation_treatment,
    directional_capacity,
    equivalent_prefix_nrmse,
)
from analysis1.component_debt_controller import sha256_file, write_json_exclusive
from analysis1.constants import flow_noise
from analysis1.scaled_rotation_debt import FOLLOWUP_REPLANS, HISTORY_REPLANS
from analysis1.storage import episode_complete, load_episode, save_episode
from analysis1.visual_propagation_protocol import array_sha256, observation_sha256


PROTOCOL_VERSION = "analysis1-precision-aware-rotation-v1"
HISTORY_ONLY_PROTOCOL_VERSION = "analysis1-precision-aware-rotation-v2-history-only"
OUTPUT_ROOT = Path("runs/analysis1_precision_aware_rotation_v1")
MANIFEST = OUTPUT_ROOT / "manifests/protocol.json"
STATS = OUTPUT_ROOT / "analysis/stats.json"
FIGURE = OUTPUT_ROOT / "analysis/precision_aware_rotation.png"
SOURCE_ROOT = Path("runs/analysis1_scaled_rotation_debt_v1")
SOURCE_MANIFEST = SOURCE_ROOT / "manifests/protocol.json"
HISTORY_ONLY_ROOT = Path("runs/analysis1_precision_aware_rotation_v2")
HISTORY_ONLY_MANIFEST = HISTORY_ONLY_ROOT / "manifests/protocol.json"

NEW_MODES = (
    "a8_no_history",
    "a8_rotation_history",
    "a8_rotation_history_anti",
)
ALL_MODES = (
    "w4a4_no_history",
    "w4a4_rotation_history",
    *NEW_MODES,
)
STATE_TOLERANCE = 1e-6
ACTION_TOLERANCE = 1e-6
RENDER_TOLERANCE_UINT8 = 1


def source_destination(unit: Mapping[str, object]) -> Path:
    return Path(str(unit["source_file"]))


def companion_destination(root: Path, unit: Mapping[str, object]) -> Path:
    return (
        Path(root)
        / "companions/w4a8"
        / f"task_{int(unit['task_id']):02d}"
        / f"init_{int(unit['init_index']):02d}"
        / f"anchor_{int(unit['anchor']):03d}.h5"
    )


def result_destination(root: Path, unit: Mapping[str, object]) -> Path:
    return (
        Path(root)
        / "data"
        / f"task_{int(unit['task_id']):02d}"
        / f"init_{int(unit['init_index']):02d}"
        / f"anchor_{int(unit['anchor']):03d}.h5"
    )


def _hash_payload(payload: Mapping[str, object]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def freeze_protocol(args: argparse.Namespace) -> None:
    source_protocol = json.loads(Path(args.source_manifest).read_text(encoding="utf-8"))
    units = []
    for source_unit in source_protocol["units"]:
        source = (
            Path(args.source_root)
            / "data"
            / f"task_{int(source_unit['task_id']):02d}"
            / f"init_{int(source_unit['init_index']):02d}"
            / f"anchor_{int(source_unit['anchor']):03d}.h5"
        )
        if not episode_complete(source):
            raise FileNotFoundError(source)
        units.append(
            {
                **{key: source_unit[key] for key in (
                    "task_id", "init_index", "anchor", "reference_file", "reference_sha256"
                )},
                "source_file": str(source.resolve()),
                "source_sha256": sha256_file(source),
            }
        )
    if len(units) != 30 or sorted({int(unit["task_id"]) for unit in units}) != list(range(10)):
        raise RuntimeError(f"Expected 30 states across ten tasks, got {len(units)}")
    payload: Dict[str, object] = {
        "protocol_version": PROTOCOL_VERSION,
        "screen_scope": "mechanism/development; opened held-out states from scaled-rotation-v1",
        "source_manifest": str(Path(args.source_manifest).resolve()),
        "source_manifest_sha256": sha256_file(args.source_manifest),
        "constants": {
            "new_modes": list(NEW_MODES),
            "all_modes": list(ALL_MODES),
            "history_replans": HISTORY_REPLANS,
            "followup_replans": FOLLOWUP_REPLANS,
            "global_scale_gamma": float(source_protocol["constants"]["global_scale_gamma"]),
            "local_treatment": "one W4A8 forward replaces W4A4 at the intervention; never a dual forward",
            "history_treatment": "repay min(norm(gamma*zR), common +/- controller headroom) along -zR",
            "recovery": "all later replans use one ordinary W4A4 forward",
            "runtime_fp": False,
            "runtime_dual_precision": False,
            "training": False,
            "trajectory_bank": False,
        },
        "acceptance": {
            "primary": "A8+history reduces late whitened 6D EEF drift vs A8 alone; hierarchical CI lower > 0; >=8/10 tasks",
            "direction": "correct history direction beats equal-dose reverse under same gate",
            "translation": "history addition is not significantly worse than A8 alone",
            "next_stage": "only a passing mechanism screen may open new initial states",
        },
        "units": units,
    }
    payload["protocol_sha256"] = _hash_payload(payload)
    write_json_exclusive(args.output, payload)
    print(json.dumps({"output": str(args.output), "units": len(units)}, indent=2))


def history_only_scaled_debt(
    history_runtime_q: np.ndarray,
    gamma: float,
    retention: float = 0.967,
) -> np.ndarray:
    """Debt available before an A8 intervention, excluding current-step A4."""

    values = np.asarray(history_runtime_q, dtype=np.float64)
    if values.shape != (HISTORY_REPLANS, 6):
        raise ValueError(f"Expected ({HISTORY_REPLANS},6) history, got {values.shape}")
    state = np.zeros(3, dtype=np.float64)
    for value in values:
        state = float(retention) * state + value[3:6]
    # Move the state from the end of k-1 to the start of k.  No q_k is read.
    return float(gamma) * float(retention) * state


def freeze_history_only(args: argparse.Namespace) -> None:
    """Freeze a deployable v2 that never reads the intervention-step A4 proxy."""

    source_protocol = load_protocol(args.source_protocol)
    units = []
    for unit in source_protocol["units"]:
        companion = companion_destination(args.companion_root, unit)
        if not episode_complete(companion):
            raise FileNotFoundError(companion)
        companion_attrs, _ = load_episode(companion)
        identity = tuple(
            int(companion_attrs[key]) for key in ("task_id", "init_index", "anchor")
        )
        expected = tuple(int(unit[key]) for key in ("task_id", "init_index", "anchor"))
        if identity != expected:
            raise RuntimeError(f"A8 companion identity mismatch: {companion}")
        units.append(
            {
                **unit,
                "a8_companion_file": str(companion.resolve()),
                "a8_companion_sha256": sha256_file(companion),
            }
        )
    payload: Dict[str, object] = {
        "protocol_version": HISTORY_ONLY_PROTOCOL_VERSION,
        "screen_scope": "mechanism/development correction of v1 same-step observability leak",
        "source_protocol": str(Path(args.source_protocol).resolve()),
        "source_protocol_sha256": sha256_file(args.source_protocol),
        "constants": {
            **source_protocol["constants"],
            "history_debt_definition": "gamma*0.967*z[k-1], using only four pre-intervention A4 signed-QDQ proxies",
            "current_step_a4_proxy": False,
            "current_step_forward": "one W4A8 only",
            "same_step_dual_precision": False,
        },
        "acceptance": source_protocol["acceptance"],
        "units": units,
    }
    payload["protocol_sha256"] = _hash_payload(payload)
    write_json_exclusive(args.output, payload)
    print(json.dumps({"output": str(args.output), "units": len(units)}, indent=2))


def load_protocol(path: Path) -> Dict[str, object]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("protocol_version") not in {
        PROTOCOL_VERSION, HISTORY_ONLY_PROTOCOL_VERSION,
    }:
        raise RuntimeError(f"Protocol mismatch: {path}")
    copied = dict(payload)
    expected = str(copied.pop("protocol_sha256"))
    if _hash_payload(copied) != expected:
        raise RuntimeError(f"Protocol hash mismatch: {path}")
    return payload


def paired_history_treatments(
    base_action: np.ndarray, scaled_rotation_debt: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Return exact equal-dose correct/reverse actions and common capacity."""

    base = np.asarray(base_action, dtype=np.float32)
    debt = np.asarray(scaled_rotation_debt, dtype=np.float64)
    if base.shape != (10, 7) or debt.shape != (3,):
        raise ValueError(f"Unexpected base/debt shape: {base.shape}/{debt.shape}")
    common_capacity = min(
        directional_capacity(base, debt, -1.0),
        directional_capacity(base, debt, 1.0),
    )
    requested = min(equivalent_prefix_nrmse(debt), common_capacity)
    correct, correct_realized = apply_rotation_treatment(base, debt, requested, anti=False)
    reverse, reverse_realized = apply_rotation_treatment(base, debt, requested, anti=True)
    if abs(correct_realized - reverse_realized) > ACTION_TOLERANCE:
        raise RuntimeError("Correct/reverse treatments do not realize the same dose")
    return correct, reverse, correct_realized, common_capacity


def _reconstruct_intervention(suite, unit: Mapping[str, object]):
    from analysis1.libero_env import policy_observation
    from analysis1.mechanism_collect import _reset_to_reference, _step_prefix

    source_attrs, source = load_episode(source_destination(unit))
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
    for action in np.asarray(source["history/action"], dtype=np.float32):
        observation, _ = _step_prefix(env, observation, action)
    request = policy_observation(observation, prompt)
    return env, observation, request, reset, source_attrs, source, reference_attrs, reference


def collect_a8_unit(client, suite, protocol, unit, output: Path) -> Dict[str, object]:
    if output.exists():
        if episode_complete(output):
            return {"status": "complete", "file": str(output)}
        raise FileExistsError(f"Refusing to overwrite incomplete output: {output}")
    if sha256_file(source_destination(unit)) != str(unit["source_sha256"]):
        raise RuntimeError(f"Source changed after freeze: {source_destination(unit)}")
    env, _, request, reset, _, _, reference_attrs, reference = _reconstruct_intervention(
        suite, unit
    )
    try:
        anchor = int(unit["anchor"])
        noise = np.asarray(reference["flow_noise"][anchor], dtype=np.float32)
        started = time.perf_counter()
        response = client.infer(
            dict(request), noise, variants=("w4a8",), monitor_qre=False,
            monitor_signed_qdq=False,
        )
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        action = np.asarray(response["actions"]["w4a8"], dtype=np.float32)
        sim_state = np.asarray(env.get_sim_state(), dtype=np.float64).copy()
    finally:
        env.close()
    if action.shape != (10, 7):
        raise ValueError(f"Unexpected W4A8 action shape: {action.shape}")
    reset_values = np.asarray(
        [reset["sim_state_max_abs"], reset["policy_state_max_abs"], reset["render_max_abs"]],
        dtype=np.float64,
    )
    if np.max(reset_values[:2]) >= STATE_TOLERANCE or reset_values[2] > RENDER_TOLERANCE_UINT8:
        raise RuntimeError(f"A8 state reconstruction audit failed: {reset_values}")
    save_episode(
        output,
        {
            "kind": "precision_aware_rotation_w4a8_companion",
            "protocol_version": PROTOCOL_VERSION,
            "protocol_sha256": str(protocol["protocol_sha256"]),
            "task_id": int(unit["task_id"]),
            "init_index": int(unit["init_index"]),
            "anchor": int(unit["anchor"]),
            "runtime_forward_at_intervention": "one W4A8 call",
            "runtime_reads_w4a4_same_step": False,
            "runtime_reads_fp": False,
        },
        {
            "action/w4a8": action,
            "state/simulator": sim_state,
            "flow_noise": noise,
            "audit/reset": reset_values,
            "audit/inference_ms": np.asarray(elapsed_ms),
        },
        {
            "audit/input_hash": observation_sha256(request),
            "audit/flow_noise_hash": array_sha256(noise),
            "reference/prompt": str(reference_attrs["prompt"]),
        },
    )
    return {"status": "collected_a8", "file": str(output), "inference_ms": elapsed_ms}


def collect_a8(args: argparse.Namespace) -> None:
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
        if "w4a8" not in set(client.metadata.get("variants", [])):
            raise RuntimeError(f"Server must expose W4A8: {client.metadata.get('variants')}")
        for position, unit in enumerate(units, start=1):
            result = collect_a8_unit(
                client, suite, protocol, unit, companion_destination(args.output, unit)
            )
            elapsed = time.monotonic() - started
            print(json.dumps({**result, "position": position, "units": len(units), "eta_s": elapsed / position * (len(units) - position)}), flush=True)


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
    companion_path = (
        Path(str(unit["a8_companion_file"]))
        if "a8_companion_file" in unit
        else companion_destination(Path(protocol.get("output_root", OUTPUT_ROOT)), unit)
    )
    # The manifest predates output-root overrides.  Prefer the path adjacent to
    # the requested result when the canonical companion is absent.
    if not episode_complete(companion_path):
        candidate = output.parents[3] / "companions/w4a8" / output.relative_to(output.parents[3] / "data")
        companion_path = candidate
    if not episode_complete(companion_path):
        raise FileNotFoundError(companion_path)
    companion_attrs, companion = load_episode(companion_path)
    if "a8_companion_sha256" in unit and sha256_file(companion_path) != str(unit["a8_companion_sha256"]):
        raise RuntimeError(f"Frozen A8 companion changed: {companion_path}")
    if "a8_companion_sha256" not in unit and str(companion_attrs["protocol_sha256"]) != str(protocol["protocol_sha256"]):
        raise RuntimeError(f"Companion protocol mismatch: {companion_path}")
    source_attrs, source = load_episode(source_destination(unit))
    reference_attrs, reference = load_episode(Path(str(unit["reference_file"])))
    a8_action = np.asarray(companion["action/w4a8"], dtype=np.float32)
    if bool(protocol["constants"].get("current_step_a4_proxy", True)):
        debt = np.asarray(source["state/scaled_runtime_rotation_debt"], dtype=np.float64)
    else:
        debt = history_only_scaled_debt(
            source["history/runtime_q_step"],
            float(protocol["constants"]["global_scale_gamma"]),
            retention=0.967,
        )
    correct, reverse, realized, capacity = paired_history_treatments(a8_action, debt)
    interventions = {
        "a8_no_history": a8_action,
        "a8_rotation_history": correct,
        "a8_rotation_history_anti": reverse,
    }

    task_id = int(unit["task_id"])
    init_index = int(unit["init_index"])
    anchor = int(unit["anchor"])
    prompt = str(reference_attrs["prompt"])
    object_names = [str(value) for value in reference["pose/object_names"]]
    companion_state = np.asarray(companion["state/simulator"], dtype=np.float64)
    expected_input_hash = str(companion["audit/input_hash"])
    mode_pose = []
    mode_actions = []
    mode_bases = []
    mode_resets = []
    mode_hashes = []
    for mode in NEW_MODES:
        env, observation, request, reset, _, _, _, _ = _reconstruct_intervention(suite, unit)
        sim_difference = float(np.max(np.abs(np.asarray(env.get_sim_state()) - companion_state)))
        render_hash = observation_sha256(request)
        mode_resets.append([
            reset["sim_state_max_abs"], reset["policy_state_max_abs"],
            reset["render_max_abs"], sim_difference,
        ])
        poses = []
        actions = []
        bases = []
        hashes = []
        try:
            for local in range(FOLLOWUP_REPLANS):
                absolute = anchor + local
                if local == 0:
                    base = a8_action
                    action = interventions[mode]
                    # This hash audits the state on which the saved A8 action
                    # was produced.  The action itself is never recomputed.
                    hashes.append(render_hash)
                else:
                    noise = (
                        np.asarray(reference["flow_noise"][absolute], dtype=np.float32)
                        if absolute < len(reference["flow_noise"])
                        else flow_noise(
                            "libero_10", task_id, init_index, absolute,
                            int(reference_attrs["policy_seed"]),
                        )
                    )
                    live_request, base = _w4a4(client, observation, prompt, noise)
                    action = base
                    hashes.append(observation_sha256(live_request))
                observation, _ = _step_prefix(env, observation, action)
                pose = current_pose(observation, object_names=object_names)
                reference_pose = arrays_to_pose(reference, absolute + 1)
                poses.append(signed_pose_response(pose, reference_pose)[:6])
                actions.append(action)
                bases.append(base)
        finally:
            env.close()
        mode_pose.append(np.stack(poses))
        mode_actions.append(np.stack(actions))
        mode_bases.append(np.stack(bases))
        mode_hashes.append(hashes)

    reset_values = np.asarray(mode_resets, dtype=np.float64)
    if np.max(reset_values[:, :2]) >= STATE_TOLERANCE:
        raise RuntimeError(f"Recovery reset audit failed: {reset_values}")
    if np.max(reset_values[:, 2]) > RENDER_TOLERANCE_UINT8:
        raise RuntimeError(f"Recovery render reset audit failed: {reset_values}")
    if np.max(reset_values[:, 3]) >= STATE_TOLERANCE:
        raise RuntimeError(f"Companion simulator-state mismatch: {reset_values}")
    # A one-uint8 renderer difference is allowed, hence the input hash is an
    # audit rather than an equality gate.  Simulator state and saved action are exact.
    # ``paired_history_treatments`` already checks the two realized nRMSE
    # values against one another after physical controller clipping.
    realization_error = 0.0
    save_episode(
        output,
        {
            "kind": "precision_aware_rotation_recovery",
            "protocol_version": str(protocol["protocol_version"]),
            "protocol_sha256": str(protocol["protocol_sha256"]),
            "task_id": task_id,
            "init_index": init_index,
            "anchor": anchor,
            "runtime_intervention_forward": "one W4A8 only",
            "runtime_recovery_forward": "one W4A4 per replan",
            "runtime_reads_fp": False,
            "same_step_dual_precision": False,
            "intervention_step_a4_proxy_read": bool(
                protocol["constants"].get("current_step_a4_proxy", True)
            ),
        },
        {
            "state/scaled_rotation_debt": debt,
            "action/w4a8": a8_action,
            "action/base": np.asarray(mode_bases),
            "action/executed": np.asarray(mode_actions),
            "truth/eef_pose_vector": np.asarray(mode_pose),
            "treatment/realized_nrmse": np.asarray([0.0, realized, realized]),
            "treatment/common_capacity_nrmse": np.asarray(capacity),
            "audit/reset": reset_values,
            "audit/treatment_realization_error": np.asarray(realization_error),
            "audit/intervention_hash_match": np.asarray(
                [values[0] == expected_input_hash for values in mode_hashes], dtype=np.bool_
            ),
        },
        {
            "mode/names": list(NEW_MODES),
            "audit/input_hashes": ["|".join(values) for values in mode_hashes],
            "source/file": str(source_destination(unit)),
            "source/kind": str(source_attrs["kind"]),
        },
    )
    return {
        "status": "collected_recovery", "file": str(output),
        "dose": realized, "companion_hash_match": bool(mode_hashes[0][0] == expected_input_hash),
    }


def collect_recovery(args: argparse.Namespace) -> None:
    from analysis1.libero_env import make_suite
    from analysis1.protocol import DeterministicPolicyClient

    protocol = load_protocol(args.manifest)
    # Record the actual root for companion lookup without changing the frozen hash.
    protocol = {**protocol, "output_root": str(args.output)}
    units = list(protocol["units"])
    if args.task_id is not None:
        units = [unit for unit in units if int(unit["task_id"]) == args.task_id]
    if args.limit is not None:
        units = units[: args.limit]
    suite = make_suite("libero_10")
    started = time.monotonic()
    with DeterministicPolicyClient(args.host, args.port) as client:
        if "w4a4" not in set(client.metadata.get("variants", [])):
            raise RuntimeError(f"Server must expose W4A4: {client.metadata.get('variants')}")
        for position, unit in enumerate(units, start=1):
            result = collect_recovery_unit(
                client, suite, protocol, unit, result_destination(args.output, unit)
            )
            elapsed = time.monotonic() - started
            print(json.dumps({**result, "position": position, "units": len(units), "eta_s": elapsed / position * (len(units) - position)}), flush=True)


def _metric_arrays(pose: np.ndarray) -> Dict[str, np.ndarray]:
    value = np.asarray(pose, dtype=np.float64)
    return {
        "translation": np.linalg.norm(value[..., :3], axis=-1),
        "rotation": np.linalg.norm(value[..., 3:6], axis=-1),
        "eef": np.linalg.norm(value[..., :6], axis=-1),
    }


def analyze(args: argparse.Namespace) -> Dict[str, object]:
    protocol = load_protocol(args.manifest)
    new_index = {name: index for index, name in enumerate(NEW_MODES)}
    source_index = {"w4a4_no_history": 0, "w4a4_rotation_history": 2}
    units = []
    audit = {
        "maximum_reset": 0.0,
        "maximum_simulator_replay_difference": 0.0,
        "maximum_treatment_realization_error": 0.0,
        "intervention_hash_matches": 0,
        "intervention_hash_total": 0,
    }
    for unit in protocol["units"]:
        path = result_destination(args.output, unit)
        companion = (
            Path(str(unit["a8_companion_file"]))
            if "a8_companion_file" in unit
            else companion_destination(args.output, unit)
        )
        if not episode_complete(path) or not episode_complete(companion):
            raise RuntimeError(f"Missing completed unit or companion: {path}")
        _, result = load_episode(path)
        _, source = load_episode(source_destination(unit))
        if sha256_file(source_destination(unit)) != str(unit["source_sha256"]):
            raise RuntimeError(f"Frozen source changed: {source_destination(unit)}")
        new_metrics = _metric_arrays(result["truth/eef_pose_vector"])
        source_metrics = _metric_arrays(source["truth/eef_pose_vector"])
        metrics: Dict[str, Dict[str, np.ndarray]] = {}
        for metric in ("translation", "rotation", "eef"):
            metrics[metric] = {
                mode: np.asarray(source_metrics[metric][index], dtype=np.float64)
                for mode, index in source_index.items()
            }
            metrics[metric].update({
                mode: np.asarray(new_metrics[metric][index], dtype=np.float64)
                for mode, index in new_index.items()
            })
        reset = np.asarray(result["audit/reset"], dtype=np.float64)
        matches = np.asarray(result["audit/intervention_hash_match"], dtype=bool)
        units.append({
            "task_id": int(unit["task_id"]),
            "init_index": int(unit["init_index"]),
            "anchor": int(unit["anchor"]),
            "metrics": metrics,
            "dose": float(np.asarray(result["treatment/realized_nrmse"])[1]),
        })
        audit["maximum_reset"] = max(audit["maximum_reset"], float(np.max(reset[:, :3])))
        audit["maximum_simulator_replay_difference"] = max(
            audit["maximum_simulator_replay_difference"], float(np.max(reset[:, 3]))
        )
        audit["maximum_treatment_realization_error"] = max(
            audit["maximum_treatment_realization_error"],
            float(result["audit/treatment_realization_error"]),
        )
        audit["intervention_hash_matches"] += int(np.sum(matches))
        audit["intervention_hash_total"] += int(matches.size)

    late = slice(FOLLOWUP_REPLANS - 2, FOLLOWUP_REPLANS)
    comparisons = (
        ("a8_vs_w4a4", "w4a4_no_history", "a8_no_history"),
        ("history_increment", "a8_no_history", "a8_rotation_history"),
        ("correct_vs_reverse", "a8_rotation_history_anti", "a8_rotation_history"),
        ("combined_vs_w4a4", "w4a4_no_history", "a8_rotation_history"),
        ("combined_vs_w4a4_history", "w4a4_rotation_history", "a8_rotation_history"),
    )
    effects: Dict[str, object] = {}
    for label, lhs, rhs in comparisons:
        for metric in ("translation", "rotation", "eef"):
            rows = []
            for unit in units:
                lhs_value = float(np.mean(unit["metrics"][metric][lhs][late]))
                rhs_value = float(np.mean(unit["metrics"][metric][rhs][late]))
                rows.append({**unit, "effect": lhs_value - rhs_value})
            effects[f"{label}/{metric}"] = _hierarchical(
                rows, "effect", 20268000 + len(effects)
            )

    curves: Dict[str, object] = {}
    for mode in ALL_MODES:
        curves[mode] = []
        for local in range(FOLLOWUP_REPLANS):
            rows = [
                {**unit, "value": float(unit["metrics"]["eef"][mode][local])}
                for unit in units
            ]
            curves[mode].append(_hierarchical(rows, "value", 20268100 + local))

    primary = effects["history_increment/eef"]
    direction = effects["correct_vs_reverse/eef"]
    translation = effects["history_increment/translation"]
    local_translation = effects["a8_vs_w4a4/translation"]
    result: Dict[str, object] = {
        "schema": str(protocol["protocol_version"]),
        "scope": "mechanism/development; not new-initial-state validation",
        "units": len(units),
        "tasks": len({unit["task_id"] for unit in units}),
        "dose_quantiles": np.quantile([unit["dose"] for unit in units], [0.1, 0.5, 0.9]).tolist(),
        "effects": effects,
        "curves": curves,
        "audit": audit,
        "acceptance": {
            "a8_reduces_current_translation_vs_a4": bool(
                local_translation["ci95"][0] > 0.0 and local_translation["positive_tasks"] >= 8
            ),
            "rotation_history_improves_6d_after_a8": bool(
                primary["ci95"][0] > 0.0 and primary["positive_tasks"] >= 8
            ),
            "correct_history_beats_equal_reverse": bool(
                direction["ci95"][0] > 0.0 and direction["positive_tasks"] >= 8
            ),
            "translation_point_not_worse": bool(translation["estimate"] >= 0.0),
            "translation_not_significantly_worse": bool(translation["ci95"][1] >= 0.0),
        },
    }
    result["acceptance"]["open_new_initial_states"] = bool(
        result["acceptance"]["a8_reduces_current_translation_vs_a4"]
        and result["acceptance"]["rotation_history_improves_6d_after_a8"]
        and result["acceptance"]["correct_history_beats_equal_reverse"]
        and result["acceptance"]["translation_not_significantly_worse"]
    )
    write_json_exclusive(args.stats, result)
    print(json.dumps({key: value for key, value in result.items() if key != "curves"}, indent=2))
    return result


def plot(args: argparse.Namespace) -> None:
    import matplotlib.pyplot as plt

    stats = json.loads(Path(args.stats).read_text(encoding="utf-8"))
    colors = {
        "w4a4_no_history": "#718096",
        "w4a4_rotation_history": "#D69E2E",
        "a8_no_history": "#3182CE",
        "a8_rotation_history": "#2F855A",
        "a8_rotation_history_anti": "#C53030",
    }
    labels = {
        "w4a4_no_history": "A4",
        "w4a4_rotation_history": "A4 + rotation debt",
        "a8_no_history": "A8 local step",
        "a8_rotation_history": "A8 local + rotation debt",
        "a8_rotation_history_anti": "A8 local + equal reverse",
    }
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4))
    x = np.arange(1, FOLLOWUP_REPLANS + 1)
    for mode in ALL_MODES:
        values = stats["curves"][mode]
        mean = np.asarray([entry["estimate"] for entry in values])
        low = np.asarray([entry["ci95"][0] for entry in values])
        high = np.asarray([entry["ci95"][1] for entry in values])
        axes[0].plot(x, mean, color=colors[mode], linewidth=2.0, label=labels[mode])
        axes[0].fill_between(x, low, high, color=colors[mode], alpha=0.07, linewidth=0)
    axes[0].set(
        title="One A8 local step, then A4 recovery",
        xlabel="Replans after intervention",
        ylabel="Whitened 6D EEF drift",
    )
    axes[0].grid(alpha=0.22, linewidth=0.6)

    keys = (
        "a8_vs_w4a4/translation",
        "history_increment/rotation",
        "history_increment/translation",
        "history_increment/eef",
        "correct_vs_reverse/eef",
        "combined_vs_w4a4/eef",
    )
    display = (
        "A8 vs A4: translation",
        "history gain: rotation",
        "history gain: translation",
        "history gain: 6D EEF",
        "correct vs reverse: 6D",
        "combined vs A4: 6D",
    )
    entries = [stats["effects"][key] for key in keys]
    estimate = np.asarray([entry["estimate"] for entry in entries])
    low = np.asarray([entry["ci95"][0] for entry in entries])
    high = np.asarray([entry["ci95"][1] for entry in entries])
    y = np.arange(len(keys))
    axes[1].errorbar(
        estimate, y, xerr=np.vstack((estimate - low, high - estimate)),
        fmt="o", color="#2D3748", capsize=3,
    )
    axes[1].axvline(0.0, color="#718096", linestyle="--", linewidth=1)
    axes[1].set_yticks(y, display)
    axes[1].invert_yaxis()
    axes[1].set(title="Late paired causal effects", xlabel="Drift reduction (>0 is better)")
    axes[1].grid(axis="x", alpha=0.22, linewidth=0.6)
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.14, top=0.75, wspace=0.38)
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.figure, dpi=220, bbox_inches="tight")
    fig.savefig(args.figure.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(args.figure)


def _add_collection_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--output", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--task-id", type=int)
    parser.add_argument("--limit", type=int)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freeze = commands.add_parser("freeze")
    freeze.add_argument("--source-root", type=Path, default=SOURCE_ROOT)
    freeze.add_argument("--source-manifest", type=Path, default=SOURCE_MANIFEST)
    freeze.add_argument("--output", type=Path, default=MANIFEST)
    freeze.set_defaults(func=freeze_protocol)
    freeze_v2 = commands.add_parser("freeze-history-only")
    freeze_v2.add_argument("--source-protocol", type=Path, default=MANIFEST)
    freeze_v2.add_argument("--companion-root", type=Path, default=OUTPUT_ROOT)
    freeze_v2.add_argument("--output", type=Path, default=HISTORY_ONLY_MANIFEST)
    freeze_v2.set_defaults(func=freeze_history_only)
    a8 = commands.add_parser("collect-a8")
    _add_collection_args(a8)
    a8.set_defaults(func=collect_a8)
    recovery = commands.add_parser("collect-recovery")
    _add_collection_args(recovery)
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
