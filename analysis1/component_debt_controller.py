"""Held-out causal validation of component-wise quantization-debt control.

This experiment tests four mechanism-motivated controller variants on the
twenty frozen ``spatial_expand`` initial states that were not used by the
rotation compensation-dose development experiment.  Every branch starts from
the same FP reference state and then runs exactly one W4A4 forward per replan.
The runtime candidate uses only the signed last-block QDQ projection returned
by that forward; FP actions are read only offline to define pose-drift truth.

The four method variants are accompanied by an uncompensated W4A4 control and
an anti-sign control for the strongest method:

* ``unified_6d_raw``: one unsigned-timescale six-dimensional accumulator;
* ``tr_split_raw``: translation is local, rotation is persistent;
* ``tr_split_retained``: rotation additionally uses independently measured
  closed-loop retention 0.967;
* ``tr_split_repaid``: the state subtracts the compensation already executed;
* ``tr_split_repaid_anti``: exact positive-sign causal control.

No coefficient is fitted from outcomes.  The history fraction 0.10 is the
largest previously frozen, clipping-free dose and is therefore conservative
only in the sense that its optimum was still right-censored.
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

from analysis1.constants import ACTION_SCALES, REPLAN_STEPS
from analysis1.storage import episode_complete, load_episode, save_episode
from analysis1.visual_propagation_protocol import array_sha256, observation_sha256


PROTOCOL_VERSION = "analysis1-component-debt-controller-v4"
SOURCE_MANIFEST = Path("runs/analysis1_mechanism_v6/manifests/protocol.json")
MIGRATION_ROOT = Path("runs/analysis1_component_debt_controller_v3")
OUTPUT_ROOT = Path("runs/analysis1_component_debt_controller_v4")
MANIFEST = OUTPUT_ROOT / "manifests" / "protocol.json"
STATS = OUTPUT_ROOT / "analysis" / "stats.json"
FIGURE = OUTPUT_ROOT / "analysis" / "component_debt_controller.png"

ROTATION_RETENTION = 0.967
COMPENSATION_FRACTION = 0.10
ROLLOUT_REPLANS = 7
CONTINUOUS_DIMS = 6
ACTION_TOLERANCE = 1e-7
STATE_TOLERANCE = 1e-6
RENDER_TOLERANCE_UINT8 = 1
BOOTSTRAP_REPLICATES = 10_000

MODES = (
    "w4a4",
    "unified_6d_raw",
    "tr_split_raw",
    "tr_split_retained",
    "tr_split_repaid",
    "tr_split_repaid_anti",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json_exclusive(path: Path, payload: Mapping[str, object]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite frozen output: {destination}")
    descriptor = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def controller_update(
    mode: str,
    previous_state: np.ndarray,
    q_step: np.ndarray,
    *,
    fraction: float = COMPENSATION_FRACTION,
    retention: float = ROTATION_RETENTION,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return collapsed normalized correction, predicted debt, and next debt.

    ``q_step`` and the returned values use normalized model-action coordinates.
    The actual controller conversion is performed only by ``apply_correction``.
    """

    state = np.asarray(previous_state, dtype=np.float64)
    q = np.asarray(q_step, dtype=np.float64)
    if state.shape != (CONTINUOUS_DIMS,) or q.shape != (CONTINUOUS_DIMS,):
        raise ValueError(f"Expected two six-vectors, got {state.shape}/{q.shape}")
    if not (0.0 <= fraction <= 1.0):
        raise ValueError("Compensation fraction must lie in [0,1]")
    if not (0.0 <= retention <= 1.0):
        raise ValueError("Retention must lie in [0,1]")

    correction = np.zeros(CONTINUOUS_DIMS, dtype=np.float64)
    predicted = np.zeros(CONTINUOUS_DIMS, dtype=np.float64)
    next_state = np.zeros(CONTINUOUS_DIMS, dtype=np.float64)

    if mode == "w4a4":
        return correction, predicted, next_state
    if mode == "unified_6d_raw":
        predicted = state + q
        correction = -fraction * predicted
        # Deliberately ignores repayment: this is the original raw baseline.
        next_state = predicted.copy()
        return correction, predicted, next_state

    if mode not in {
        "tr_split_raw",
        "tr_split_retained",
        "tr_split_repaid",
        "tr_split_repaid_anti",
    }:
        raise ValueError(f"Unknown controller mode: {mode}")

    rotation_retention = 1.0 if mode == "tr_split_raw" else retention
    predicted[:3] = q[:3]  # translation has local/one-step memory only
    predicted[3:6] = rotation_retention * state[3:6] + q[3:6]
    sign = 1.0 if mode == "tr_split_repaid_anti" else -1.0
    correction = sign * fraction * predicted

    # Translation is never carried across replans.  Only the repayment-aware
    # variants update rotation by what remains after the executed treatment.
    if mode == "tr_split_repaid":
        next_state[3:6] = (1.0 - fraction) * predicted[3:6]
    elif mode == "tr_split_repaid_anti":
        next_state[3:6] = (1.0 + fraction) * predicted[3:6]
    else:
        next_state[3:6] = predicted[3:6]
    return correction, predicted, next_state


def apply_correction(base_action: np.ndarray, collapsed_normalized: np.ndarray) -> np.ndarray:
    """Distribute a collapsed normalized six-vector over the executed prefix."""

    action = np.asarray(base_action, dtype=np.float64).copy()
    correction = np.asarray(collapsed_normalized, dtype=np.float64)
    if action.shape != (10, 7) or correction.shape != (CONTINUOUS_DIMS,):
        raise ValueError(f"Unexpected action/correction shape {action.shape}/{correction.shape}")
    per_action = correction * ACTION_SCALES / float(REPLAN_STEPS)
    action[:REPLAN_STEPS, :CONTINUOUS_DIMS] += per_action[None, :]
    # LIBERO may saturate a nominal policy action even when no compensation is
    # applied.  Reachability is therefore defined on the *increment*, not on
    # the absolute base action: clipping must preserve every requested
    # correction element exactly.
    requested = action[:REPLAN_STEPS, :CONTINUOUS_DIMS] - np.asarray(
        base_action, dtype=np.float64
    )[:REPLAN_STEPS, :CONTINUOUS_DIMS]
    realized = np.clip(
        action[:REPLAN_STEPS, :CONTINUOUS_DIMS], -1.0, 1.0
    ) - np.clip(
        np.asarray(base_action, dtype=np.float64)[:REPLAN_STEPS, :CONTINUOUS_DIMS],
        -1.0,
        1.0,
    )
    error = float(np.max(np.abs(realized - requested)))
    if error > ACTION_TOLERANCE:
        raise ValueError(f"Frozen compensation requires clipping: realization_error={error}")
    # The discrete gripper schedule must be exactly the underlying A4 schedule.
    action[:, 6] = np.asarray(base_action, dtype=np.float64)[:, 6]
    return action.astype(np.float32)


def freeze_protocol(args: argparse.Namespace) -> None:
    source = json.loads(Path(args.source_manifest).read_text(encoding="utf-8"))
    records = [
        record
        for record in source["records"]
        if record.get("suite") == "libero_spatial"
        and record.get("stage") == "spatial_expand"
        and bool(record.get("success"))
    ]
    records.sort(key=lambda item: (int(item["task_id"]), int(item["init_index"])))
    per_task: Dict[int, list[Mapping[str, object]]] = defaultdict(list)
    for record in records:
        per_task[int(record["task_id"])].append(record)
    if sorted(per_task) != list(range(10)) or any(len(value) != 2 for value in per_task.values()):
        raise RuntimeError("Expected exactly two frozen spatial_expand references per task")

    units = []
    for record in records:
        reference = Path(str(record["reference_file"]))
        if not episode_complete(reference):
            raise FileNotFoundError(reference)
        for anchor in record["anchors"]:
            anchor = int(anchor)
            if anchor + ROLLOUT_REPLANS >= int(record["num_replans"]):
                raise ValueError(f"Incomplete validation window: {reference} anchor={anchor}")
            unit = {
                    "task_id": int(record["task_id"]),
                    "init_index": int(record["init_index"]),
                    "anchor": anchor,
                    "reference_file": str(reference),
                    "reference_sha256": sha256_file(reference),
                }
            migration = destination(args.migration_root, unit)
            if not episode_complete(migration):
                raise FileNotFoundError(f"Missing completed v3 migration unit: {migration}")
            _, migration_arrays = load_episode(migration)
            reachable = np.asarray(migration_arrays["audit/mode_reachable"], dtype=bool)
            if reachable.shape != (len(MODES),):
                raise ValueError(f"Invalid v3 reachability mask: {migration}")
            unit.update(
                {
                    "migration_file": str(migration),
                    "migration_sha256": sha256_file(migration),
                    "migrated_modes": [MODES[index] for index in np.flatnonzero(reachable)],
                    "recollect_modes": [MODES[index] for index in np.flatnonzero(~reachable)],
                }
            )
            units.append(unit)
    if len(units) != 60:
        raise RuntimeError(f"Expected 60 held-out units, got {len(units)}")

    payload: Dict[str, object] = {
        "protocol_version": PROTOCOL_VERSION,
        "source_manifest": str(args.source_manifest),
        "source_manifest_sha256": sha256_file(args.source_manifest),
        "selection": "all 20 frozen spatial_expand references; all three frozen anchors",
        "result_access_audit": "selection reads source metadata plus v3 reachability masks only; pose/action outcomes are not used to choose recollection",
        "constants": {
            "modes": list(MODES),
            "rotation_closed_retention": ROTATION_RETENTION,
            "compensation_fraction": COMPENSATION_FRACTION,
            "rollout_replans": ROLLOUT_REPLANS,
            "translation_memory": "local only",
            "rotation_memory": "signed three-vector",
            "clipping": "forbidden",
            "unreachable_policy": "discard the entire mode-unit branch and save an explicit censoring mask",
            "reachability_semantics": "clip(base+delta)-clip(base) must equal delta elementwise",
            "migration": "reuse only v3 branches already proven absolute-range reachable; recollect all v3-censored branches",
            "runtime_forward_per_replan": "one W4A4 call",
            "common_first_policy_input": "exact stored FP observation; treatment-caused live renders thereafter",
            "runtime_fp": False,
            "runtime_a8": False,
            "training": False,
            "trajectory_bank": False,
        },
        "units": units,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["protocol_sha256"] = hashlib.sha256(encoded).hexdigest()
    write_json_exclusive(args.output, payload)
    print(json.dumps({"output": str(args.output), "units": len(units)}, indent=2))


def load_protocol(path: Path) -> Dict[str, object]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("protocol_version") != PROTOCOL_VERSION:
        raise RuntimeError(f"Protocol mismatch: {path}")
    copied = dict(payload)
    expected = str(copied.pop("protocol_sha256"))
    encoded = json.dumps(copied, sort_keys=True, separators=(",", ":")).encode("utf-8")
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
    protocol: Mapping[str, object],
    unit: Mapping[str, object],
    output: Path,
) -> Dict[str, object]:
    from analysis1.libero_env import (
        arrays_to_pose,
        current_pose,
        policy_observation,
        restore_observation,
    )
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
    task = suite.get_task(task_id)
    initial_state = np.asarray(suite.get_task_init_states(task_id)[init_index], dtype=np.float64)
    prompt = str(reference_attrs["prompt"])
    env_seed = int(reference_attrs["env_seed"])
    object_names = [str(value) for value in reference["pose/object_names"]]

    mode_q = []
    mode_correction = []
    mode_predicted = []
    mode_state = []
    mode_base_action = []
    mode_action = []
    mode_pose = []
    mode_done = []
    mode_input_hashes = []
    mode_reachable = []
    mode_requested_max = []
    mode_reset = []
    mode_initial_sim = []
    mode_first_base = []
    mode_first_input_hash = []
    monitor_action_difference = 0.0
    maximum_executed_abs = 0.0
    maximum_realization_error = 0.0

    migration_attrs, migration_arrays = load_episode(Path(str(unit["migration_file"])))
    if str(migration_attrs.get("protocol_version")) != "analysis1-component-debt-controller-v3":
        raise RuntimeError("Unexpected migration protocol")
    migrated_modes = set(str(value) for value in unit["migrated_modes"])
    migration_input_hashes = [
        str(value).split("|") for value in np.asarray(migration_arrays["runtime/input_hashes"])
    ]
    migration_reachable = np.asarray(migration_arrays["audit/mode_reachable"], dtype=bool)
    if migrated_modes != {MODES[index] for index in np.flatnonzero(migration_reachable)}:
        raise RuntimeError("Migration reachability differs from frozen v4 manifest")

    for mode_index, mode in enumerate(MODES):
        if mode in migrated_modes:
            mode_q.append(np.asarray(migration_arrays["runtime/q_step"][mode_index]))
            mode_correction.append(np.asarray(migration_arrays["runtime/correction"][mode_index]))
            mode_predicted.append(np.asarray(migration_arrays["runtime/predicted_debt"][mode_index]))
            mode_state.append(np.asarray(migration_arrays["runtime/remaining_debt"][mode_index]))
            mode_base_action.append(np.asarray(migration_arrays["action/base"][mode_index]))
            mode_action.append(np.asarray(migration_arrays["action/executed"][mode_index]))
            mode_pose.append(np.asarray(migration_arrays["truth/eef_pose_vector"][mode_index]))
            mode_done.append(np.asarray(migration_arrays["outcome/done_offset"][mode_index]))
            mode_input_hashes.append(migration_input_hashes[mode_index])
            mode_reachable.append(True)
            mode_requested_max.append(
                float(migration_arrays["audit/maximum_requested_abs"][mode_index])
            )
            mode_reset.append(np.asarray(migration_arrays["audit/reset"][mode_index]))
            mode_initial_sim.append(np.asarray(reference["sim_state"][anchor], dtype=np.float64))
            mode_first_base.append(np.asarray(migration_arrays["action/base"][mode_index, 0]))
            mode_first_input_hash.append(migration_input_hashes[mode_index][0])
            maximum_executed_abs = max(
                maximum_executed_abs,
                float(
                    np.max(
                        np.abs(
                            np.clip(
                                np.asarray(migration_arrays["action/executed"][mode_index]),
                                -1.0,
                                1.0,
                            )
                        )
                    )
                ),
            )
            monitor_action_difference = max(
                monitor_action_difference,
                float(migration_arrays["audit/monitor_action_difference"]),
            )
            continue

        env, observation, reset = _reset_to_reference(
            task, initial_state, env_seed, reference, prompt, anchor
        )
        mode_reset.append(
            [reset["sim_state_max_abs"], reset["policy_state_max_abs"], reset["render_max_abs"]]
        )
        mode_initial_sim.append(np.asarray(env.get_sim_state(), dtype=np.float64).copy())
        state = np.zeros(CONTINUOUS_DIMS, dtype=np.float64)
        q_values = []
        corrections = []
        predicted_values = []
        states = []
        base_actions = []
        actions = []
        pose_vectors = []
        done_offsets = []
        input_hashes = []
        reachable = True
        requested_maximum = 0.0
        first_base_value = None
        first_input_hash_value = None
        try:
            for local in range(ROLLOUT_REPLANS):
                absolute = anchor + local
                # Independent LIBERO renderer resets can differ by one uint8
                # even when simulator/policy state is exact.  All treatments
                # therefore consume the same stored FP observation at the
                # common first state; only treatment-caused future renders are
                # allowed to diverge.
                request = (
                    restore_observation(reference, absolute, prompt)
                    if local == 0
                    else policy_observation(observation, prompt)
                )
                noise = np.asarray(reference["flow_noise"][absolute], dtype=np.float32)
                response = client.infer(
                    dict(request),
                    noise,
                    variants=("w4a4",),
                    monitor_qre=False,
                    monitor_signed_qdq=True,
                )
                base = np.asarray(response["actions"]["w4a4"], dtype=np.float32)
                signed = np.asarray(
                    response["signed_qdq"]["w4a4"]["action_residual_last1"],
                    dtype=np.float64,
                )
                if signed.shape[0] < REPLAN_STEPS or signed.shape[1] < CONTINUOUS_DIMS:
                    raise ValueError(f"Unexpected signed proxy shape: {signed.shape}")
                q_step = np.sum(signed[:REPLAN_STEPS, :CONTINUOUS_DIMS], axis=0)
                correction, predicted, next_state = controller_update(mode, state, q_step)
                requested = np.asarray(base, dtype=np.float64).copy()
                requested_delta = correction * ACTION_SCALES / float(REPLAN_STEPS)
                requested[:REPLAN_STEPS, :CONTINUOUS_DIMS] += requested_delta[None, :]
                requested_maximum = max(
                    requested_maximum,
                    float(np.max(np.abs(requested[:REPLAN_STEPS, :CONTINUOUS_DIMS]))),
                )
                realized_delta = np.clip(
                    requested[:REPLAN_STEPS, :CONTINUOUS_DIMS], -1.0, 1.0
                ) - np.clip(
                    np.asarray(base, dtype=np.float64)[:REPLAN_STEPS, :CONTINUOUS_DIMS],
                    -1.0,
                    1.0,
                )
                realization_error = float(
                    np.max(np.abs(realized_delta - requested_delta[None, :]))
                )
                maximum_realization_error = max(maximum_realization_error, realization_error)
                if realization_error > ACTION_TOLERANCE:
                    reachable = False
                    break
                action = apply_correction(base, correction)

                if local == 0:
                    first_base_value = base.copy()
                    first_input_hash_value = observation_sha256(request)

                if mode_index == 0 and local == 0:
                    unmonitored = client.infer(
                        dict(request),
                        noise,
                        variants=("w4a4",),
                        monitor_qre=False,
                        monitor_signed_qdq=False,
                    )
                    monitor_action_difference = float(
                        np.max(
                            np.abs(
                                base
                                - np.asarray(unmonitored["actions"]["w4a4"], dtype=np.float32)
                            )
                        )
                    )

                observation, done_offset = _step_prefix(env, observation, action)
                reference_pose = arrays_to_pose(reference, absolute + 1)
                pose = current_pose(observation, object_names=object_names)
                pose_vector = signed_pose_response(pose, reference_pose)[:CONTINUOUS_DIMS]

                q_values.append(q_step)
                corrections.append(correction)
                predicted_values.append(predicted)
                states.append(next_state)
                base_actions.append(base)
                actions.append(action)
                pose_vectors.append(pose_vector)
                done_offsets.append(done_offset)
                input_hashes.append(observation_sha256(request))
                maximum_executed_abs = max(
                    maximum_executed_abs,
                    float(
                        np.max(
                            np.abs(
                                np.clip(
                                    action[:REPLAN_STEPS, :CONTINUOUS_DIMS], -1.0, 1.0
                                )
                            )
                        )
                    ),
                )
                state = next_state
        finally:
            env.close()

        if first_base_value is None:
            # A first-step reachability failure is still paired at the common
            # input and base action; recover those values from the partial call.
            first_base_value = base.copy()
            first_input_hash_value = observation_sha256(request)
        mode_first_base.append(first_base_value)
        mode_first_input_hash.append(first_input_hash_value)
        mode_reachable.append(reachable)
        mode_requested_max.append(requested_maximum)

        if not reachable:
            # Partial pre-clipping execution is never an outcome.  The whole
            # mode-unit branch is explicitly right-censored.
            q_values = np.full((ROLLOUT_REPLANS, CONTINUOUS_DIMS), np.nan)
            corrections = np.full_like(q_values, np.nan)
            predicted_values = np.full_like(q_values, np.nan)
            states = np.full_like(q_values, np.nan)
            base_actions = np.full((ROLLOUT_REPLANS, 10, 7), np.nan)
            actions = np.full_like(base_actions, np.nan)
            pose_vectors = np.full((ROLLOUT_REPLANS, CONTINUOUS_DIMS), np.nan)
            done_offsets = np.full(ROLLOUT_REPLANS, -2, dtype=np.int16)
            input_hashes = ["unreachable"] * ROLLOUT_REPLANS

        mode_q.append(np.stack(q_values))
        mode_correction.append(np.stack(corrections))
        mode_predicted.append(np.stack(predicted_values))
        mode_state.append(np.stack(states))
        mode_base_action.append(np.stack(base_actions))
        mode_action.append(np.stack(actions))
        mode_pose.append(np.stack(pose_vectors))
        mode_done.append(np.asarray(done_offsets, dtype=np.int16))
        mode_input_hashes.append(input_hashes)

    initial_sim = np.stack(mode_initial_sim)
    initial_state_difference = float(np.max(np.abs(initial_sim - initial_sim[0])))
    first_base = np.stack(mode_first_base)
    first_action_difference = float(np.max(np.abs(first_base - first_base[0])))
    first_input_equal = len(set(mode_first_input_hash)) == 1
    maximum_reset = float(np.max(np.asarray(mode_reset, dtype=np.float64)[:, :2]))
    maximum_render_reset = int(np.max(np.asarray(mode_reset, dtype=np.float64)[:, 2]))
    if initial_state_difference >= STATE_TOLERANCE or first_action_difference >= STATE_TOLERANCE:
        raise RuntimeError(
            f"Paired branch start mismatch: state={initial_state_difference} action={first_action_difference}"
        )
    if not first_input_equal:
        raise RuntimeError("Paired branches do not share the first policy input")
    if maximum_reset >= STATE_TOLERANCE or maximum_render_reset > RENDER_TOLERANCE_UINT8:
        raise RuntimeError(f"Reset audit failed: numeric={maximum_reset} render={maximum_render_reset}")
    if monitor_action_difference >= STATE_TOLERANCE:
        raise RuntimeError(f"Signed monitor changed W4A4 action by {monitor_action_difference}")

    flow_hashes = [
        array_sha256(np.asarray(reference["flow_noise"][anchor + local], dtype=np.float32))
        for local in range(ROLLOUT_REPLANS)
    ]
    save_episode(
        output,
        {
            "kind": "component_debt_controller",
            "protocol_version": PROTOCOL_VERSION,
            "protocol_sha256": str(protocol["protocol_sha256"]),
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
            "runtime/q_step": np.asarray(mode_q, dtype=np.float32),
            "runtime/correction": np.asarray(mode_correction, dtype=np.float32),
            "runtime/predicted_debt": np.asarray(mode_predicted, dtype=np.float32),
            "runtime/remaining_debt": np.asarray(mode_state, dtype=np.float32),
            "action/base": np.asarray(mode_base_action, dtype=np.float32),
            "action/executed": np.asarray(mode_action, dtype=np.float32),
            "truth/eef_pose_vector": np.asarray(mode_pose, dtype=np.float64),
            "outcome/done_offset": np.asarray(mode_done, dtype=np.int16),
            "audit/reset": np.asarray(mode_reset, dtype=np.float64),
            "audit/initial_state_difference": np.asarray(initial_state_difference),
            "audit/first_action_difference": np.asarray(first_action_difference),
            "audit/monitor_action_difference": np.asarray(monitor_action_difference),
            "audit/maximum_executed_abs": np.asarray(maximum_executed_abs),
            "audit/maximum_requested_abs": np.asarray(mode_requested_max, dtype=np.float64),
            "audit/mode_reachable": np.asarray(mode_reachable, dtype=np.bool_),
            "audit/maximum_realization_error": np.asarray(maximum_realization_error),
            "audit/mode_migrated": np.asarray(
                [mode in migrated_modes for mode in MODES], dtype=np.bool_
            ),
        },
        {
            "runtime/mode_names": list(MODES),
            "runtime/input_hashes": ["|".join(values) for values in mode_input_hashes],
            "runtime/flow_noise_hashes": flow_hashes,
        },
    )
    return {
        "status": "collected",
        "task_id": task_id,
        "init_index": init_index,
        "anchor": anchor,
        "max_action": maximum_executed_abs,
        "reachable_modes": int(sum(mode_reachable)),
        "recollected_modes": int(sum(mode not in migrated_modes for mode in MODES)),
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
    suite = make_suite("libero_spatial")
    started = time.monotonic()
    with DeterministicPolicyClient(args.host, args.port) as client:
        if "w4a4" not in client.metadata.get("variants", []):
            raise RuntimeError(f"Port {args.port} is not a W4A4 server")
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


def _hierarchical_effect(
    rows: Sequence[Mapping[str, object]],
    key: str,
    *,
    seed: int,
    replicates: int = BOOTSTRAP_REPLICATES,
) -> Dict[str, object]:
    by_task_init: Dict[int, Dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        by_task_init[int(row["task_id"])][int(row["init_index"])].append(float(row[key]))
    tasks = sorted(by_task_init)
    if not tasks:
        return {
            "estimate": float("nan"),
            "ci95": [float("nan"), float("nan")],
            "positive_tasks": 0,
            "task_effects": {},
            "tasks": 0,
            "initial_states": 0,
        }
    collapsed = {
        task: {init: float(np.mean(values)) for init, values in inits.items()}
        for task, inits in by_task_init.items()
    }
    task_values = {
        task: float(np.mean(list(inits.values()))) for task, inits in collapsed.items()
    }
    estimate = float(np.mean(list(task_values.values())))
    rng = np.random.default_rng(seed)
    draws = np.empty(replicates, dtype=np.float64)
    for index in range(replicates):
        selected_task_values = []
        for sampled_task in rng.choice(tasks, size=len(tasks), replace=True):
            init_values = list(collapsed[int(sampled_task)].values())
            selected = rng.choice(init_values, size=len(init_values), replace=True)
            selected_task_values.append(float(np.mean(selected)))
        draws[index] = float(np.mean(selected_task_values))
    return {
        "estimate": estimate,
        "ci95": np.quantile(draws, [0.025, 0.975]).tolist(),
        "positive_tasks": int(sum(value > 0.0 for value in task_values.values())),
        "task_effects": {str(task): value for task, value in task_values.items()},
        "tasks": len(tasks),
        "initial_states": int(sum(len(value) for value in collapsed.values())),
    }


def analyze(args: argparse.Namespace) -> Dict[str, object]:
    protocol = load_protocol(args.manifest)
    mode_index = {name: index for index, name in enumerate(MODES)}
    units = []
    missing = []
    audit = {
        "initial_state_difference": 0.0,
        "first_action_difference": 0.0,
        "monitor_action_difference": 0.0,
        "maximum_executed_abs": 0.0,
    }
    reachable_counts = np.zeros(len(MODES), dtype=np.int64)
    for unit in protocol["units"]:
        path = destination(args.output, unit)
        if not episode_complete(path):
            missing.append(str(path))
            continue
        attrs, arrays = load_episode(path)
        pose = np.asarray(arrays["truth/eef_pose_vector"], dtype=np.float64)
        reachable = np.asarray(arrays["audit/mode_reachable"], dtype=bool)
        reachable_counts += reachable.astype(np.int64)
        translation = np.linalg.norm(pose[..., :3], axis=-1)
        rotation = np.linalg.norm(pose[..., 3:6], axis=-1)
        units.append(
            {
                "task_id": int(attrs["task_id"]),
                "init_index": int(attrs["init_index"]),
                "anchor": int(attrs["anchor"]),
                "translation": translation,
                "rotation": rotation,
                "debt": np.linalg.norm(
                    np.asarray(arrays["runtime/remaining_debt"], dtype=np.float64)[..., 3:6],
                    axis=-1,
                ),
                "reachable": reachable,
            }
        )
        for key in audit:
            audit[key] = max(audit[key], float(arrays[f"audit/{key}"]))
    if missing:
        raise RuntimeError(f"Missing {len(missing)} units; first={missing[0]}")

    late = slice(ROLLOUT_REPLANS - 2, ROLLOUT_REPLANS)
    effects: Dict[str, object] = {}
    for metric in ("translation", "rotation"):
        for mode in MODES[1:]:
            rows = []
            for unit in units:
                if not (
                    bool(unit["reachable"][mode_index["w4a4"]])
                    and bool(unit["reachable"][mode_index[mode]])
                ):
                    continue
                baseline = float(np.mean(unit[metric][mode_index["w4a4"], late]))
                treated = float(np.mean(unit[metric][mode_index[mode], late]))
                rows.append({**unit, "effect": baseline - treated})
            effects[f"{mode}_vs_w4a4/{metric}"] = _hierarchical_effect(
                rows, "effect", seed=20260820 + len(effects)
            )

    for label, lhs, rhs in (
        ("tr_split_raw_vs_unified_6d_raw", "unified_6d_raw", "tr_split_raw"),
        ("retention_vs_tr_split_raw", "tr_split_raw", "tr_split_retained"),
        ("repayment_vs_retention", "tr_split_retained", "tr_split_repaid"),
        ("correct_sign_vs_anti", "tr_split_repaid_anti", "tr_split_repaid"),
    ):
        for metric in ("translation", "rotation"):
            rows = []
            for unit in units:
                if not (
                    bool(unit["reachable"][mode_index[lhs]])
                    and bool(unit["reachable"][mode_index[rhs]])
                ):
                    continue
                lhs_distance = float(np.mean(unit[metric][mode_index[lhs], late]))
                rhs_distance = float(np.mean(unit[metric][mode_index[rhs], late]))
                rows.append({**unit, "effect": lhs_distance - rhs_distance})
            effects[f"{label}/{metric}"] = _hierarchical_effect(
                rows, "effect", seed=20260920 + len(effects)
            )

    curves: Dict[str, object] = {}
    for metric in ("translation", "rotation"):
        for mode in MODES:
            values = []
            for local in range(ROLLOUT_REPLANS):
                rows = [
                    {**unit, "value": float(unit[metric][mode_index[mode], local])}
                    for unit in units
                    if bool(unit["reachable"][mode_index[mode]])
                ]
                values.append(_hierarchical_effect(rows, "value", seed=20261020 + local))
            curves[f"{mode}/{metric}"] = values

    result: Dict[str, object] = {
        "schema": PROTOCOL_VERSION,
        "units": len(units),
        "tasks": len({unit["task_id"] for unit in units}),
        "initial_states": len({(unit["task_id"], unit["init_index"]) for unit in units}),
        "anchors_per_initial_state": 3,
        "primary": "tr_split_repaid_vs_w4a4/rotation",
        "effects": effects,
        "curves": curves,
        "audit": audit,
        "reachability": {
            mode: {
                "units": int(reachable_counts[index]),
                "fraction": float(reachable_counts[index] / len(units)),
            }
            for index, mode in enumerate(MODES)
        },
        "acceptance": {
            "repayment_controller_improves_rotation": bool(
                effects["tr_split_repaid_vs_w4a4/rotation"]["ci95"][0] > 0.0
                and effects["tr_split_repaid_vs_w4a4/rotation"]["tasks"] == 10
                and effects["tr_split_repaid_vs_w4a4/rotation"]["positive_tasks"] >= 8
            ),
            "correct_sign_beats_anti": bool(
                effects["correct_sign_vs_anti/rotation"]["ci95"][0] > 0.0
                and effects["correct_sign_vs_anti/rotation"]["tasks"] == 10
                and effects["correct_sign_vs_anti/rotation"]["positive_tasks"] >= 8
            ),
            "repayment_improves_retention_only": bool(
                effects["repayment_vs_retention/rotation"]["ci95"][0] > 0.0
            ),
        },
    }
    write_json_exclusive(args.stats, result)
    print(json.dumps({key: value for key, value in result.items() if key != "curves"}, indent=2))
    return result


def plot(args: argparse.Namespace) -> None:
    import matplotlib.pyplot as plt

    stats = json.loads(Path(args.stats).read_text(encoding="utf-8"))
    colors = {
        "w4a4": "#4A5568",
        "unified_6d_raw": "#C05621",
        "tr_split_raw": "#D69E2E",
        "tr_split_retained": "#2B6CB0",
        "tr_split_repaid": "#2F855A",
        "tr_split_repaid_anti": "#C53030",
    }
    labels = {
        "w4a4": "W4A4",
        "unified_6d_raw": "Unified 6D",
        "tr_split_raw": "T/R split",
        "tr_split_retained": "+ retention",
        "tr_split_repaid": "+ repayment",
        "tr_split_repaid_anti": "Anti-sign",
    }
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.7), constrained_layout=True)
    x = np.arange(1, ROLLOUT_REPLANS + 1)
    for metric, axis in (("rotation", axes[0]), ("translation", axes[1])):
        for mode in MODES:
            entries = stats["curves"][f"{mode}/{metric}"]
            y = np.asarray([entry["estimate"] for entry in entries])
            lo = np.asarray([entry["ci95"][0] for entry in entries])
            hi = np.asarray([entry["ci95"][1] for entry in entries])
            axis.plot(x, y, color=colors[mode], label=labels[mode], linewidth=1.8)
            axis.fill_between(x, lo, hi, color=colors[mode], alpha=0.10, linewidth=0)
        axis.set_xlabel("Closed-loop replan")
        axis.set_ylabel(f"EEF {metric} drift")
        axis.grid(alpha=0.25, linewidth=0.6)
    axes[0].set_title("Rotation debt")
    axes[1].set_title("Translation (local only)")

    names = [
        "unified_6d_raw_vs_w4a4/rotation",
        "tr_split_raw_vs_w4a4/rotation",
        "tr_split_retained_vs_w4a4/rotation",
        "tr_split_repaid_vs_w4a4/rotation",
        "correct_sign_vs_anti/rotation",
    ]
    display = ["Unified", "T/R split", "+ retention", "+ repayment", "Sign control"]
    entries = [stats["effects"][name] for name in names]
    y = np.arange(len(entries))
    estimate = np.asarray([entry["estimate"] for entry in entries])
    lo = np.asarray([entry["ci95"][0] for entry in entries])
    hi = np.asarray([entry["ci95"][1] for entry in entries])
    axes[2].errorbar(
        estimate,
        y,
        xerr=np.vstack((estimate - lo, hi - estimate)),
        fmt="o",
        color="#2D3748",
        capsize=3,
    )
    axes[2].axvline(0.0, color="#718096", linestyle="--", linewidth=1)
    axes[2].set_yticks(y, display)
    axes[2].invert_yaxis()
    axes[2].set_xlabel("Late rotation drift reduction")
    axes[2].set_title("Paired causal effects")
    axes[2].grid(axis="x", alpha=0.25, linewidth=0.6)
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="upper center", ncol=6, frameon=False)
    fig.subplots_adjust(top=0.80)
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.figure, dpi=220, bbox_inches="tight")
    fig.savefig(args.figure.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(args.figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    freeze = subparsers.add_parser("freeze")
    freeze.add_argument("--source-manifest", type=Path, default=SOURCE_MANIFEST)
    freeze.add_argument("--migration-root", type=Path, default=MIGRATION_ROOT)
    freeze.add_argument("--output", type=Path, default=MANIFEST)
    freeze.set_defaults(func=freeze_protocol)

    collect_parser = subparsers.add_parser("collect")
    collect_parser.add_argument("--manifest", type=Path, default=MANIFEST)
    collect_parser.add_argument("--output", type=Path, default=OUTPUT_ROOT)
    collect_parser.add_argument("--host", default="127.0.0.1")
    collect_parser.add_argument("--port", type=int, default=8001)
    collect_parser.add_argument("--task-id", type=int)
    collect_parser.add_argument("--limit", type=int)
    collect_parser.set_defaults(func=collect)

    analyze_parser = subparsers.add_parser("analyze")
    analyze_parser.add_argument("--manifest", type=Path, default=MANIFEST)
    analyze_parser.add_argument("--output", type=Path, default=OUTPUT_ROOT)
    analyze_parser.add_argument("--stats", type=Path, default=STATS)
    analyze_parser.set_defaults(func=analyze)

    plot_parser = subparsers.add_parser("plot")
    plot_parser.add_argument("--stats", type=Path, default=STATS)
    plot_parser.add_argument("--figure", type=Path, default=FIGURE)
    plot_parser.set_defaults(func=plot)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
