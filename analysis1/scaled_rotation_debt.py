"""Held-out calibration test for the cheap signed rotation-debt observer.

The development experiments established that the last-block signed-QDQ
projection has a useful direction and rank ordering, but its numeric units are
much smaller than the controlled action debt.  This experiment freezes one
global scalar on the 30 existing LIBERO-Spatial development states and tests
that scalar on result-blind LIBERO-10 initial states.

Only one intervention differs between paired branches.  Four ordinary W4A4
replans create history, the intervention repays a rotation debt, and six more
ordinary W4A4 replans expose the effect.  FP calls are paired on the same live
input solely to save offline oracle truth; no runtime candidate reads them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Dict, Mapping, Sequence

import numpy as np

from analysis1.alignment_gate_controller import _hierarchical
from analysis1.budget_projection_compensation import (
    apply_rotation_treatment,
    directional_capacity,
    equivalent_prefix_nrmse,
    exact_q_step,
    update_rotation_debt,
)
from analysis1.component_debt_controller import sha256_file, write_json_exclusive
from analysis1.constants import REPLAN_STEPS, flow_noise
from analysis1.storage import episode_complete, load_episode, save_episode
from analysis1.visual_propagation_protocol import observation_sha256


PROTOCOL_VERSION = "analysis1-scaled-rotation-debt-v1"
OUTPUT_ROOT = Path("runs/analysis1_scaled_rotation_debt_v1")
MANIFEST = OUTPUT_ROOT / "manifests/protocol.json"
STATS = OUTPUT_ROOT / "analysis/stats.json"
FIGURE = OUTPUT_ROOT / "analysis/scaled_rotation_debt.png"

REFERENCE_ROOT = Path("runs/analysis1/data/references/torch_fp/libero_10")
CALIBRATION_RUNTIME_ROOT = Path("runs/analysis1_rotation_runtime_debt_v1/data")
CALIBRATION_ORACLE_ROOT = Path("runs/analysis1_compensation_dose_v1/data")

# The highest-index successful FP reference is selected without reading any W4
# or controller outcome.  Task 0 falls back from failed init 49 to init 48;
# task 8 falls back from failed init 49/48 to init 47.
SELECTED_INITIAL_STATES = {
    0: 48,
    **{task: 49 for task in range(1, 8)},
    8: 47,
    9: 49,
}
PROGRESSES = (0.20, 0.50, 0.80)
HISTORY_REPLANS = 4
FOLLOWUP_REPLANS = 7
ROTATION_RETENTION = 0.967
ACTION_TOLERANCE = 1e-6
STATE_TOLERANCE = 1e-6
RENDER_TOLERANCE_UINT8 = 1

MODES = (
    "w4a4",
    "unscaled_max",
    "scaled_max",
    "scaled_paired",
    "scaled_paired_anti",
    "oracle_max",
)


def reference_path(task_id: int, init_index: int) -> Path:
    return (
        REFERENCE_ROOT
        / f"task_{task_id:02d}"
        / f"init_{init_index:02d}_policyseed_0.h5"
    )


def destination(root: Path, unit: Mapping[str, object]) -> Path:
    return (
        Path(root)
        / "data"
        / f"task_{int(unit['task_id']):02d}"
        / f"init_{int(unit['init_index']):02d}"
        / f"anchor_{int(unit['anchor']):03d}.h5"
    )


def _anchors(num_replans: int) -> list[int]:
    earliest = HISTORY_REPLANS
    latest = int(num_replans) - FOLLOWUP_REPLANS - 1
    if latest <= earliest:
        raise ValueError(f"Reference too short for history and followup: {num_replans}")
    values = [
        int(round(earliest + progress * (latest - earliest)))
        for progress in PROGRESSES
    ]
    if len(set(values)) != len(values):
        raise ValueError(f"Non-unique anchors for N={num_replans}: {values}")
    return values


def _calibration_pairs(
    runtime_root: Path, oracle_root: Path
) -> list[Dict[str, object]]:
    pairs: list[Dict[str, object]] = []
    for runtime_file in sorted(Path(runtime_root).glob("task_*/init_*/anchor_*.h5")):
        if not episode_complete(runtime_file):
            continue
        relative = runtime_file.relative_to(runtime_root)
        oracle_file = Path(oracle_root) / relative
        if not episode_complete(oracle_file):
            raise FileNotFoundError(oracle_file)
        runtime_attrs, runtime = load_episode(runtime_file)
        oracle_attrs, oracle = load_episode(oracle_file)
        key_runtime = tuple(
            int(runtime_attrs[name]) for name in ("task_id", "init_index", "anchor")
        )
        key_oracle = tuple(
            int(oracle_attrs[name]) for name in ("task_id", "init_index", "anchor")
        )
        if key_runtime != key_oracle:
            raise RuntimeError(f"Calibration identity mismatch: {runtime_file}")
        runtime_vector = np.asarray(
            runtime["candidate/final_rotation_state"], dtype=np.float64
        )
        oracle_vector = np.asarray(oracle["candidate/state"], dtype=np.float64)[3:6]
        if runtime_vector.shape != (3,) or oracle_vector.shape != (3,):
            raise ValueError(f"Invalid calibration vectors: {runtime_file}")
        pairs.append(
            {
                "task_id": key_runtime[0],
                "init_index": key_runtime[1],
                "anchor": key_runtime[2],
                "runtime": runtime_vector,
                "oracle": oracle_vector,
                "runtime_file": str(runtime_file.resolve()),
                "runtime_sha256": sha256_file(runtime_file),
                "oracle_file": str(oracle_file.resolve()),
                "oracle_sha256": sha256_file(oracle_file),
            }
        )
    if len(pairs) != 30 or sorted({int(v["task_id"]) for v in pairs}) != list(range(10)):
        raise RuntimeError(f"Expected 30 calibration states across 10 tasks, got {len(pairs)}")
    return pairs


def fit_global_scale(pairs: Sequence[Mapping[str, object]]) -> float:
    """One zero-intercept least-squares unit conversion, never outcome-fitted."""

    numerator = 0.0
    denominator = 0.0
    for pair in pairs:
        runtime = np.asarray(pair["runtime"], dtype=np.float64)
        oracle = np.asarray(pair["oracle"], dtype=np.float64)
        numerator += float(np.dot(runtime, oracle))
        denominator += float(np.dot(runtime, runtime))
    if denominator <= 1e-12:
        raise ValueError("Degenerate runtime calibration vectors")
    return numerator / denominator


def _cosine(lhs: np.ndarray, rhs: np.ndarray) -> float:
    x = np.asarray(lhs, dtype=np.float64)
    y = np.asarray(rhs, dtype=np.float64)
    return float(np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12))


def calibration_summary(pairs: Sequence[Mapping[str, object]]) -> Dict[str, object]:
    gamma = fit_global_scale(pairs)
    projections = []
    norm_ratios = []
    cosines = []
    relative_errors = []
    for pair in pairs:
        runtime = np.asarray(pair["runtime"], dtype=np.float64)
        oracle = np.asarray(pair["oracle"], dtype=np.float64)
        projections.append(
            float(np.dot(runtime, oracle) / (np.dot(runtime, runtime) + 1e-12))
        )
        norm_ratios.append(float(np.linalg.norm(oracle) / (np.linalg.norm(runtime) + 1e-12)))
        cosines.append(_cosine(runtime, oracle))
        relative_errors.append(
            float(np.linalg.norm(gamma * runtime - oracle) / (np.linalg.norm(oracle) + 1e-12))
        )
    quantiles = (0.1, 0.25, 0.5, 0.75, 0.9)
    return {
        "global_zero_intercept_least_squares_gamma": float(gamma),
        "states": len(pairs),
        "tasks": len({int(v["task_id"]) for v in pairs}),
        "projection_scale_quantiles": np.quantile(projections, quantiles).tolist(),
        "norm_ratio_quantiles": np.quantile(norm_ratios, quantiles).tolist(),
        "direction_cosine_quantiles": np.quantile(cosines, quantiles).tolist(),
        "scaled_relative_error_quantiles": np.quantile(relative_errors, quantiles).tolist(),
    }


def freeze_protocol(args: argparse.Namespace) -> None:
    pairs = _calibration_pairs(args.calibration_runtime, args.calibration_oracle)
    calibration = calibration_summary(pairs)
    gamma = float(calibration["global_zero_intercept_least_squares_gamma"])
    units = []
    for task_id, init_index in sorted(SELECTED_INITIAL_STATES.items()):
        reference = reference_path(task_id, init_index)
        if not episode_complete(reference):
            raise FileNotFoundError(reference)
        attrs, _ = load_episode(reference)
        if not bool(attrs.get("success")):
            raise RuntimeError(f"Selected FP reference failed: {reference}")
        for anchor in _anchors(int(attrs["num_replans"])):
            units.append(
                {
                    "task_id": task_id,
                    "init_index": init_index,
                    "anchor": anchor,
                    "reference_file": str(reference.resolve()),
                    "reference_sha256": sha256_file(reference),
                }
            )
    if len(units) != 30:
        raise RuntimeError(f"Expected 30 held-out units, got {len(units)}")
    payload: Dict[str, object] = {
        "protocol_version": PROTOCOL_VERSION,
        "selection": "highest-index successful LIBERO-10 FP reference (task 0: 48; task 8: 47; others: 49); three fixed progress anchors; no W4/controller outcome read",
        "selected_initial_states": {str(k): v for k, v in SELECTED_INITIAL_STATES.items()},
        "development_calibration": {
            **calibration,
            "definition": "sum dot(runtime,controlled_oracle) / sum norm2(runtime)",
            "outcome_access": False,
            "suite": "libero_spatial",
            "runtime_files": [
                {
                    key: pair[key]
                    for key in (
                        "task_id", "init_index", "anchor", "runtime_file",
                        "runtime_sha256", "oracle_file", "oracle_sha256",
                    )
                }
                for pair in pairs
            ],
        },
        "constants": {
            "modes": list(MODES),
            "progresses": list(PROGRESSES),
            "history_replans": HISTORY_REPLANS,
            "followup_replans": FOLLOWUP_REPLANS,
            "rotation_retention": ROTATION_RETENTION,
            "global_scale_gamma": gamma,
            "runtime_state": "z[k]=0.967*z[k-1]+sum(first5,last-block-signed-QDQ-proxy)[rotation]",
            "scaled_dose": "min(equivalent_nrmse(gamma*z), exact directional controller headroom)",
            "unscaled_control": "same rule with gamma=1",
            "direction_control": "equal magnitude along +z using common +/- headroom",
            "oracle_upper_bound": "paired same-input FP-W4A4 signed action debt; offline only",
            "intervention": "one action chunk followed by ordinary W4A4 recovery",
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
    print(json.dumps({"output": str(args.output), "units": len(units), "gamma": gamma}, indent=2))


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


def _signed_q_step(response: Mapping[str, object]) -> np.ndarray:
    signed = np.asarray(
        response["signed_qdq"]["w4a4"]["action_residual_last1"],
        dtype=np.float64,
    )
    if signed.ndim != 2 or signed.shape[0] < REPLAN_STEPS or signed.shape[1] < 6:
        raise ValueError(f"Unexpected signed-QDQ proxy shape: {signed.shape}")
    return np.sum(signed[:REPLAN_STEPS, :6], axis=0)


def _paired_monitored(client, request, noise):
    response = client.infer(
        dict(request), noise, variants=("fp", "w4a4"),
        monitor_qre=False, monitor_signed_qdq=True,
    )
    fp = np.asarray(response["actions"]["fp"], dtype=np.float32)
    w4a4 = np.asarray(response["actions"]["w4a4"], dtype=np.float32)
    return fp, w4a4, _signed_q_step(response), float(
        response["signed_qdq"]["w4a4"]["local_projection_cpu_ms"]
    )


def _w4a4(client, observation, prompt, noise):
    from analysis1.libero_env import policy_observation

    request = policy_observation(observation, prompt)
    response = client.infer(
        dict(request), noise, variants=("w4a4",),
        monitor_qre=False, monitor_signed_qdq=False,
    )
    return request, np.asarray(response["actions"]["w4a4"], dtype=np.float32)


def intervention_spec(
    mode: str,
    base_action: np.ndarray,
    runtime_debt: np.ndarray,
    oracle_debt: np.ndarray,
    gamma: float,
) -> tuple[np.ndarray, float, float, bool]:
    """Return direction debt, requested magnitude, capacity, and anti flag."""

    runtime = np.asarray(runtime_debt, dtype=np.float64)
    oracle = np.asarray(oracle_debt, dtype=np.float64)
    if runtime.shape != (3,) or oracle.shape != (3,):
        raise ValueError("Expected two rotation three-vectors")
    if mode == "w4a4":
        return runtime, 0.0, float("inf"), False
    if mode == "unscaled_max":
        debt = runtime
        capacity = directional_capacity(base_action, debt, -1.0)
        return debt, min(equivalent_prefix_nrmse(debt), capacity), capacity, False
    if mode == "scaled_max":
        debt = float(gamma) * runtime
        capacity = directional_capacity(base_action, debt, -1.0)
        return debt, min(equivalent_prefix_nrmse(debt), capacity), capacity, False
    if mode in {"scaled_paired", "scaled_paired_anti"}:
        debt = float(gamma) * runtime
        capacity = min(
            directional_capacity(base_action, debt, -1.0),
            directional_capacity(base_action, debt, 1.0),
        )
        return (
            debt,
            min(equivalent_prefix_nrmse(debt), capacity),
            capacity,
            mode == "scaled_paired_anti",
        )
    if mode == "oracle_max":
        capacity = directional_capacity(base_action, oracle, -1.0)
        return oracle, min(equivalent_prefix_nrmse(oracle), capacity), capacity, False
    raise ValueError(f"Unknown mode: {mode}")


def collect_unit(client, suite, protocol, unit, output: Path) -> Dict[str, object]:
    from analysis1.libero_env import arrays_to_pose, current_pose, policy_observation
    from analysis1.mechanism_collect import _reset_to_reference, _step_prefix
    from analysis1.mechanism_protocol import signed_pose_response

    if output.exists():
        if episode_complete(output):
            return {"status": "complete", "file": str(output)}
        raise FileExistsError(f"Refusing to overwrite incomplete output: {output}")

    reference_attrs, reference = load_episode(Path(str(unit["reference_file"])))
    task_id = int(unit["task_id"])
    init_index = int(unit["init_index"])
    anchor = int(unit["anchor"])
    start = anchor - HISTORY_REPLANS
    prompt = str(reference_attrs["prompt"])
    env_seed = int(reference_attrs["env_seed"])
    task = suite.get_task(task_id)
    initial_state = np.asarray(suite.get_task_init_states(task_id)[init_index], dtype=np.float64)
    object_names = [str(value) for value in reference["pose/object_names"]]
    gamma = float(protocol["constants"]["global_scale_gamma"])

    env, observation, history_reset = _reset_to_reference(
        task, initial_state, env_seed, reference, prompt, start
    )
    history_actions = []
    history_oracle_q = []
    history_runtime_q = []
    monitor_ms = []
    oracle_state = np.zeros(3, dtype=np.float64)
    runtime_state = np.zeros(3, dtype=np.float64)
    try:
        for absolute in range(start, anchor):
            request = policy_observation(observation, prompt)
            noise = np.asarray(reference["flow_noise"][absolute], dtype=np.float32)
            fp, w4a4, qhat, elapsed = _paired_monitored(client, request, noise)
            q = exact_q_step(w4a4, fp)
            oracle_state = update_rotation_debt(oracle_state, q)
            runtime_state = ROTATION_RETENTION * runtime_state + qhat[3:6]
            history_oracle_q.append(q)
            history_runtime_q.append(qhat)
            history_actions.append(w4a4)
            monitor_ms.append(elapsed)
            observation, _ = _step_prefix(env, observation, w4a4)
        history_final_sim = np.asarray(env.get_sim_state(), dtype=np.float64).copy()
        intervention_request = policy_observation(observation, prompt)
        intervention_hash = observation_sha256(intervention_request)
        noise = np.asarray(reference["flow_noise"][anchor], dtype=np.float32)
        fp0, w4a4_0, qhat0, elapsed = _paired_monitored(
            client, intervention_request, noise
        )
        monitor_ms.append(elapsed)
        q0 = exact_q_step(w4a4_0, fp0)
        oracle_intervention_debt = update_rotation_debt(oracle_state, q0)
        runtime_intervention_debt = (
            ROTATION_RETENTION * runtime_state + qhat0[3:6]
        )
        repeat = client.infer(
            dict(intervention_request), noise, variants=("w4a4",),
            monitor_qre=False, monitor_signed_qdq=False,
        )
        monitor_action_difference = float(
            np.max(
                np.abs(
                    w4a4_0
                    - np.asarray(repeat["actions"]["w4a4"], dtype=np.float32)
                )
            )
        )
    finally:
        env.close()

    mode_pose = []
    mode_actions = []
    mode_base = []
    mode_done = []
    mode_hashes = []
    replay_render_hash_matches = []
    mode_resets = []
    requested_magnitudes = []
    realized_magnitudes = []
    capacities = []
    mode_direction_debts = []

    for mode in MODES:
        env, observation, reset = _reset_to_reference(
            task, initial_state, env_seed, reference, prompt, start
        )
        for action in history_actions:
            observation, _ = _step_prefix(env, observation, action)
        replay_difference = float(
            np.max(
                np.abs(
                    np.asarray(env.get_sim_state(), dtype=np.float64)
                    - history_final_sim
                )
            )
        )
        current_hash = observation_sha256(policy_observation(observation, prompt))
        replay_render_hash_matches.append(current_hash == intervention_hash)
        mode_resets.append(
            [
                reset["sim_state_max_abs"],
                reset["policy_state_max_abs"],
                reset["render_max_abs"],
                replay_difference,
            ]
        )
        direction_debt, requested, capacity, anti = intervention_spec(
            mode,
            w4a4_0,
            runtime_intervention_debt,
            oracle_intervention_debt,
            gamma,
        )
        if mode == "w4a4":
            # Preserve the policy output byte-for-byte.  The environment itself
            # handles any nominal controller saturation exactly as usual.
            intervention_action = w4a4_0.copy()
            realized = 0.0
        else:
            intervention_action, realized = apply_rotation_treatment(
                w4a4_0, direction_debt, requested, anti=anti
            )
        requested_magnitudes.append(requested)
        realized_magnitudes.append(realized)
        capacities.append(capacity)
        mode_direction_debts.append(direction_debt)

        poses = []
        actions = []
        bases = []
        dones = []
        hashes = []
        try:
            for local in range(FOLLOWUP_REPLANS):
                absolute = anchor + local
                if local == 0:
                    request = intervention_request
                    base = w4a4_0
                    action = intervention_action
                else:
                    noise = (
                        np.asarray(reference["flow_noise"][absolute], dtype=np.float32)
                        if absolute < len(reference["flow_noise"])
                        else flow_noise(
                            "libero_10", task_id, init_index, absolute,
                            int(reference_attrs["policy_seed"]),
                        )
                    )
                    request, base = _w4a4(client, observation, prompt, noise)
                    action = base
                observation, done_offset = _step_prefix(env, observation, action)
                pose = current_pose(observation, object_names=object_names)
                reference_pose = arrays_to_pose(reference, absolute + 1)
                poses.append(signed_pose_response(pose, reference_pose)[:6])
                actions.append(action)
                bases.append(base)
                dones.append(done_offset)
                hashes.append(observation_sha256(request))
        finally:
            env.close()
        # Independent LIBERO renderer construction may differ by one uint8.
        # The intervention never consumes that rerender: every mode receives
        # the one captured ``intervention_request`` byte-for-byte.  Therefore
        # only the actual policy input must hash exactly; the rerender is saved
        # as an audit and governed by RENDER_TOLERANCE_UINT8.
        if hashes[0] != intervention_hash:
            raise RuntimeError("Paired intervention policy input mismatch")
        mode_pose.append(np.stack(poses))
        mode_actions.append(np.stack(actions))
        mode_base.append(np.stack(bases))
        mode_done.append(np.asarray(dones, dtype=np.int16))
        mode_hashes.append(hashes)

    reset_values = np.asarray(mode_resets, dtype=np.float64)
    realization_error = float(
        np.max(np.abs(np.asarray(realized_magnitudes) - np.asarray(requested_magnitudes)))
    )
    if np.max(reset_values[:, :2]) >= STATE_TOLERANCE:
        raise RuntimeError(f"Numeric reset audit failed: {np.max(reset_values[:, :2])}")
    if np.max(reset_values[:, 2]) > RENDER_TOLERANCE_UINT8:
        raise RuntimeError(f"Render reset audit failed: {np.max(reset_values[:, 2])}")
    if np.max(reset_values[:, 3]) > ACTION_TOLERANCE:
        raise RuntimeError(f"History replay audit failed: {np.max(reset_values[:, 3])}")
    if monitor_action_difference > ACTION_TOLERANCE:
        raise RuntimeError(f"Monitor changes action: {monitor_action_difference}")
    if realization_error > ACTION_TOLERANCE:
        raise RuntimeError(f"Treatment realization failed: {realization_error}")

    save_episode(
        output,
        {
            "kind": "scaled_rotation_debt",
            "protocol_version": PROTOCOL_VERSION,
            "protocol_sha256": str(protocol["protocol_sha256"]),
            "suite": "libero_10",
            "task_id": task_id,
            "init_index": init_index,
            "anchor": anchor,
            "global_scale_gamma": gamma,
            "runtime_candidate_reads_fp": False,
            "fp_scope": "offline paired oracle truth only",
            "training": False,
            "trajectory_bank": False,
        },
        {
            "history/action": np.stack(history_actions),
            "history/oracle_q_step": np.stack(history_oracle_q),
            "history/runtime_q_step": np.stack(history_runtime_q),
            "state/runtime_rotation_debt": runtime_intervention_debt,
            "state/scaled_runtime_rotation_debt": gamma * runtime_intervention_debt,
            "state/oracle_rotation_debt": oracle_intervention_debt,
            "state/mode_direction_debt": np.stack(mode_direction_debts),
            "state/direction_cosine": np.asarray(
                _cosine(runtime_intervention_debt, oracle_intervention_debt)
            ),
            "state/norm_ratio_oracle_to_runtime": np.asarray(
                np.linalg.norm(oracle_intervention_debt)
                / (np.linalg.norm(runtime_intervention_debt) + 1e-12)
            ),
            "treatment/requested_nrmse": np.asarray(requested_magnitudes),
            "treatment/realized_nrmse": np.asarray(realized_magnitudes),
            "treatment/capacity_nrmse": np.asarray(capacities),
            "action/base": np.asarray(mode_base),
            "action/executed": np.asarray(mode_actions),
            "truth/eef_pose_vector": np.asarray(mode_pose),
            "outcome/done_offset": np.asarray(mode_done),
            "audit/reset": reset_values,
            "audit/monitor_action_difference": np.asarray(monitor_action_difference),
            "audit/treatment_realization_error": np.asarray(realization_error),
            "audit/monitor_cpu_ms": np.asarray(monitor_ms),
            "audit/replay_render_hash_matches": np.asarray(
                replay_render_hash_matches, dtype=np.bool_
            ),
        },
        {
            "mode/names": list(MODES),
            "audit/input_hashes": ["|".join(values) for values in mode_hashes],
        },
    )
    return {
        "status": "collected",
        "task_id": task_id,
        "init_index": init_index,
        "anchor": anchor,
        "runtime_norm": float(np.linalg.norm(runtime_intervention_debt)),
        "oracle_norm": float(np.linalg.norm(oracle_intervention_debt)),
        "cosine": _cosine(runtime_intervention_debt, oracle_intervention_debt),
    }


def collect(args: argparse.Namespace) -> None:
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
        variants = set(client.metadata.get("variants", []))
        if not {"fp", "w4a4"}.issubset(variants):
            raise RuntimeError(f"Server must expose fp+w4a4, got {sorted(variants)}")
        if not bool(client.metadata.get("signed_qdq_monitor", False)):
            raise RuntimeError("Server does not expose signed-QDQ monitoring")
        for position, unit in enumerate(units, start=1):
            result = collect_unit(
                client, suite, protocol, unit, destination(args.output, unit)
            )
            elapsed = time.monotonic() - started
            print(
                json.dumps(
                    {
                        **result,
                        "position": position,
                        "units": len(units),
                        "elapsed_s": elapsed,
                        "eta_s": elapsed / position * (len(units) - position),
                    }
                ),
                flush=True,
            )


def analyze(args: argparse.Namespace) -> Dict[str, object]:
    protocol = load_protocol(args.manifest)
    index = {name: position for position, name in enumerate(MODES)}
    units = []
    missing = []
    audit = {
        "maximum_reset": 0.0,
        "maximum_render_reset": 0.0,
        "maximum_history_replay_difference": 0.0,
        "maximum_monitor_action_difference": 0.0,
        "maximum_treatment_realization_error": 0.0,
    }
    for unit in protocol["units"]:
        path = destination(args.output, unit)
        if not episode_complete(path):
            missing.append(str(path))
            continue
        attrs, arrays = load_episode(path)
        pose = np.asarray(arrays["truth/eef_pose_vector"], dtype=np.float64)
        reset = np.asarray(arrays["audit/reset"], dtype=np.float64)
        units.append(
            {
                "task_id": int(attrs["task_id"]),
                "init_index": int(attrs["init_index"]),
                "anchor": int(attrs["anchor"]),
                "rotation": np.linalg.norm(pose[..., 3:6], axis=-1),
                "translation": np.linalg.norm(pose[..., :3], axis=-1),
                "eef": np.linalg.norm(pose, axis=-1),
                "runtime": np.asarray(arrays["state/runtime_rotation_debt"], dtype=np.float64),
                "scaled": np.asarray(arrays["state/scaled_runtime_rotation_debt"], dtype=np.float64),
                "oracle": np.asarray(arrays["state/oracle_rotation_debt"], dtype=np.float64),
                "direction_cosine": float(arrays["state/direction_cosine"]),
                "norm_ratio": float(arrays["state/norm_ratio_oracle_to_runtime"]),
                "magnitude": np.asarray(arrays["treatment/realized_nrmse"], dtype=np.float64),
            }
        )
        audit["maximum_reset"] = max(audit["maximum_reset"], float(np.max(reset[:, :2])))
        audit["maximum_render_reset"] = max(audit["maximum_render_reset"], float(np.max(reset[:, 2])))
        audit["maximum_history_replay_difference"] = max(
            audit["maximum_history_replay_difference"], float(np.max(reset[:, 3]))
        )
        audit["maximum_monitor_action_difference"] = max(
            audit["maximum_monitor_action_difference"],
            float(arrays["audit/monitor_action_difference"]),
        )
        audit["maximum_treatment_realization_error"] = max(
            audit["maximum_treatment_realization_error"],
            float(arrays["audit/treatment_realization_error"]),
        )
    if missing:
        raise RuntimeError(f"Missing {len(missing)} units; first={missing[0]}")

    late = slice(FOLLOWUP_REPLANS - 2, FOLLOWUP_REPLANS)
    comparisons = (
        ("scaled_vs_w4a4", "w4a4", "scaled_max"),
        ("scaled_vs_unscaled", "unscaled_max", "scaled_max"),
        ("paired_vs_reverse", "scaled_paired_anti", "scaled_paired"),
        ("oracle_vs_w4a4", "w4a4", "oracle_max"),
        ("oracle_vs_scaled", "scaled_max", "oracle_max"),
        ("unscaled_vs_w4a4", "w4a4", "unscaled_max"),
    )
    effects: Dict[str, object] = {}
    for label, lhs, rhs in comparisons:
        for metric in ("rotation", "translation", "eef"):
            rows = []
            for unit in units:
                lhs_value = float(np.mean(unit[metric][index[lhs], late]))
                rhs_value = float(np.mean(unit[metric][index[rhs], late]))
                rows.append({**unit, "effect": lhs_value - rhs_value})
            effects[f"{label}/{metric}"] = _hierarchical(
                rows, "effect", 20263000 + len(effects)
            )

    curves: Dict[str, object] = {}
    for mode in MODES:
        values = []
        for local in range(FOLLOWUP_REPLANS):
            rows = [
                {**unit, "value": float(unit["rotation"][index[mode], local])}
                for unit in units
            ]
            values.append(_hierarchical(rows, "value", 20263100 + local))
        curves[mode] = values

    direction_cosines = np.asarray([unit["direction_cosine"] for unit in units])
    ratios = np.asarray([unit["norm_ratio"] for unit in units])
    scale_relative_errors = np.asarray(
        [
            np.linalg.norm(unit["scaled"] - unit["oracle"])
            / (np.linalg.norm(unit["oracle"]) + 1e-12)
            for unit in units
        ]
    )
    scaled = effects["scaled_vs_w4a4/rotation"]
    scale_control = effects["scaled_vs_unscaled/rotation"]
    direction = effects["paired_vs_reverse/rotation"]
    oracle = effects["oracle_vs_w4a4/rotation"]
    eef = effects["scaled_vs_w4a4/eef"]
    translation = effects["scaled_vs_w4a4/translation"]
    result: Dict[str, object] = {
        "schema": PROTOCOL_VERSION,
        "units": len(units),
        "tasks": len({unit["task_id"] for unit in units}),
        "initial_states": len({(unit["task_id"], unit["init_index"]) for unit in units}),
        "frozen_gamma": float(protocol["constants"]["global_scale_gamma"]),
        "heldout_state_reconstruction": {
            "direction_cosine_quantiles": np.quantile(direction_cosines, [0.1, 0.5, 0.9]).tolist(),
            "positive_direction_fraction": float(np.mean(direction_cosines > 0.0)),
            "oracle_to_raw_norm_ratio_quantiles": np.quantile(ratios, [0.1, 0.5, 0.9]).tolist(),
            "scaled_relative_error_quantiles": np.quantile(scale_relative_errors, [0.1, 0.5, 0.9]).tolist(),
        },
        "dose_quantiles": {
            mode: np.quantile(
                [unit["magnitude"][index[mode]] for unit in units], [0.1, 0.5, 0.9]
            ).tolist()
            for mode in MODES
        },
        "effects": effects,
        "curves": curves,
        "audit": audit,
        "acceptance": {
            "scaled_beats_no_compensation": bool(
                scaled["ci95"][0] > 0.0 and scaled["positive_tasks"] >= 8
            ),
            "scaled_beats_unscaled": bool(
                scale_control["ci95"][0] > 0.0 and scale_control["positive_tasks"] >= 8
            ),
            "correct_direction_beats_equal_reverse": bool(
                direction["ci95"][0] > 0.0 and direction["positive_tasks"] >= 8
            ),
            "oracle_upper_bound_is_effective": bool(
                oracle["ci95"][0] > 0.0 and oracle["positive_tasks"] >= 8
            ),
            "scaled_improves_whitened_6d_eef": bool(
                eef["ci95"][0] > 0.0 and eef["positive_tasks"] >= 8
            ),
            "no_significant_translation_harm": bool(translation["ci95"][1] >= 0.0),
        },
    }
    result["acceptance"]["global_scale_resolves_magnitude"] = bool(
        result["acceptance"]["scaled_beats_no_compensation"]
        and result["acceptance"]["scaled_beats_unscaled"]
        and result["acceptance"]["correct_direction_beats_equal_reverse"]
        and result["acceptance"]["oracle_upper_bound_is_effective"]
    )
    result["acceptance"]["complete_6d_controller_ready"] = bool(
        result["acceptance"]["global_scale_resolves_magnitude"]
        and result["acceptance"]["scaled_improves_whitened_6d_eef"]
        and result["acceptance"]["no_significant_translation_harm"]
    )
    write_json_exclusive(args.stats, result)
    print(json.dumps({key: value for key, value in result.items() if key != "curves"}, indent=2))
    return result


def plot(args: argparse.Namespace) -> None:
    import matplotlib.pyplot as plt

    stats = json.loads(Path(args.stats).read_text(encoding="utf-8"))
    colors = {
        "w4a4": "#4A5568",
        "unscaled_max": "#D69E2E",
        "scaled_max": "#2F855A",
        "scaled_paired": "#3182CE",
        "scaled_paired_anti": "#C53030",
        "oracle_max": "#805AD5",
    }
    labels = {
        "w4a4": "No compensation",
        "unscaled_max": "Raw debt (gamma=1)",
        "scaled_max": f"Global scale (gamma={stats['frozen_gamma']:.1f})",
        "scaled_paired": "Scaled, paired dose",
        "scaled_paired_anti": "Equal reverse",
        "oracle_max": "Oracle debt upper bound",
    }
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
    x = np.arange(1, FOLLOWUP_REPLANS + 1)
    for mode in MODES:
        values = stats["curves"][mode]
        mean = np.asarray([entry["estimate"] for entry in values])
        low = np.asarray([entry["ci95"][0] for entry in values])
        high = np.asarray([entry["ci95"][1] for entry in values])
        axes[0].plot(x, mean, color=colors[mode], linewidth=2, label=labels[mode])
        axes[0].fill_between(x, low, high, color=colors[mode], alpha=0.07, linewidth=0)
    axes[0].set(
        title="One-shot debt repayment on held-out states",
        xlabel="Replans after intervention",
        ylabel="EEF rotation drift",
    )
    axes[0].grid(alpha=0.25, linewidth=0.6)

    keys = (
        "scaled_vs_w4a4/rotation",
        "scaled_vs_unscaled/rotation",
        "paired_vs_reverse/rotation",
        "oracle_vs_w4a4/rotation",
        "oracle_vs_scaled/rotation",
    )
    display = (
        "scaled vs none",
        "scaled vs raw",
        "correct vs reverse",
        "oracle vs none",
        "oracle vs scaled",
    )
    entries = [stats["effects"][key] for key in keys]
    estimate = np.asarray([entry["estimate"] for entry in entries])
    low = np.asarray([entry["ci95"][0] for entry in entries])
    high = np.asarray([entry["ci95"][1] for entry in entries])
    y = np.arange(len(entries))
    axes[1].errorbar(
        estimate, y, xerr=np.vstack((estimate - low, high - estimate)),
        fmt="o", color="#2D3748", capsize=3,
    )
    axes[1].axvline(0.0, color="#718096", linestyle="--", linewidth=1)
    axes[1].set_yticks(y, display)
    axes[1].invert_yaxis()
    axes[1].set(title="Late paired causal effects", xlabel="Rotation drift reduction")
    axes[1].grid(axis="x", alpha=0.25, linewidth=0.6)
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, legend_labels, loc="upper center", ncol=3, frameon=False,
        bbox_to_anchor=(0.5, 1.01),
    )
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.14, top=0.76, wspace=0.34)
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.figure, dpi=220, bbox_inches="tight")
    fig.savefig(args.figure.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(args.figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freeze = commands.add_parser("freeze")
    freeze.add_argument("--calibration-runtime", type=Path, default=CALIBRATION_RUNTIME_ROOT)
    freeze.add_argument("--calibration-oracle", type=Path, default=CALIBRATION_ORACLE_ROOT)
    freeze.add_argument("--output", type=Path, default=MANIFEST)
    freeze.set_defaults(func=freeze_protocol)
    collection = commands.add_parser("collect")
    collection.add_argument("--manifest", type=Path, default=MANIFEST)
    collection.add_argument("--output", type=Path, default=OUTPUT_ROOT)
    collection.add_argument("--host", default="127.0.0.1")
    collection.add_argument("--port", type=int, default=8001)
    collection.add_argument("--task-id", type=int)
    collection.add_argument("--limit", type=int)
    collection.set_defaults(func=collect)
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
