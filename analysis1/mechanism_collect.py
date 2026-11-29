"""Collect the frozen Analysis-1 causal mechanism branches.

The CLI has two state-changing commands:

``freeze``
    Create an immutable, result-blind manifest after clipping reachability.

``collect``
    Collect FP repeats and the nine paired short-horizon branches for one
    manifest stage. Existing completed files are never overwritten.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import logging
import os
import time
from pathlib import Path
from typing import Dict, List, Mapping, Tuple

import numpy as np

from analysis1.constants import (
    ACTION_HORIZON,
    ACTION_SCALES,
    CONTINUOUS_ACTION_DIMS,
    NUM_WAIT_STEPS,
    REPLAN_STEPS,
)
from analysis1.geometry import decomposition_residual, pose_drift
from analysis1.libero_env import (
    LIBERO_DUMMY_ACTION,
    arrays_to_pose,
    current_pose,
    make_environment,
    make_suite,
    policy_observation,
    restore_observation,
)
from analysis1.mechanism_protocol import (
    BRANCHES,
    INJECTION_TOLERANCE,
    PROTOCOL_VERSION,
    RENDER_TOLERANCE_UINT8,
    RESPONSE_REPLANS,
    SEQUENCE_REPLANS,
    STATE_TOLERANCE,
    add_fixed_residual,
    build_manifest,
    injection_schedule,
    load_frozen_manifest,
    mechanism_branch_path,
    mechanism_record_root,
    normalized_prefix_rms,
    realized_branch_residual,
    resolve_reference_record,
    signed_pose_response,
    write_frozen_manifest,
)
from analysis1.protocol import DeterministicPolicyClient
from analysis1.storage import episode_complete, load_episode, save_episode


LOGGER = logging.getLogger(__name__)
COLLECTION_ORDER = (
    "joint_ordered",
    "impulse_0",
    "impulse_1",
    "impulse_2",
    "impulse_3",
    "joint_permuted",
    "joint_alternating",
    "observation_clamped",
    "history_cut",
)


def array_sha256(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("utf-8"))
    digest.update(str(array.shape).encode("utf-8"))
    digest.update(array.tobytes())
    return digest.hexdigest()


def observation_sha256(observation: Mapping[str, object]) -> str:
    digest = hashlib.sha256()
    for key in ("observation/image", "observation/wrist_image", "observation/state"):
        digest.update(key.encode("utf-8"))
        digest.update(array_sha256(np.asarray(observation[key])).encode("ascii"))
    digest.update(str(observation["prompt"]).encode("utf-8"))
    return digest.hexdigest()


def _record_paths(output_root: Path, record: Mapping[str, object]) -> Tuple[Path, Path]:
    base = mechanism_record_root(output_root, record)
    return base, base / "fp_repeat.h5"


def branch_path(
    output_root: Path,
    record: Mapping[str, object],
    anchor: int,
    condition: str,
) -> Path:
    return mechanism_branch_path(output_root, record, anchor, condition)


def _reset_to_reference(
    task,
    initial_state: np.ndarray,
    env_seed: int,
    reference_arrays: Mapping[str, np.ndarray],
    prompt: str,
    index: int,
):
    env = make_environment(task, env_seed)
    env.reset()
    observation = env.set_init_state(initial_state)
    for _ in range(NUM_WAIT_STEPS):
        observation, _, _, _ = env.step(LIBERO_DUMMY_ACTION)
    reference_actions = np.asarray(reference_arrays["actions/fp"], dtype=np.float32)
    for previous in range(index):
        for action in reference_actions[previous, :REPLAN_STEPS]:
            observation, _, _, _ = env.step(np.asarray(action).tolist())

    sim_delta = float(
        np.max(
            np.abs(
                np.asarray(env.get_sim_state(), dtype=np.float64)
                - np.asarray(reference_arrays["sim_state"][index], dtype=np.float64)
            )
        )
    )
    policy_obs = policy_observation(observation, prompt)
    reference_obs = restore_observation(reference_arrays, index, prompt)
    state_delta = float(
        np.max(
            np.abs(
                np.asarray(policy_obs["observation/state"])
                - np.asarray(reference_obs["observation/state"])
            )
        )
    )
    image_delta = max(
        int(
            np.max(
                np.abs(
                    np.asarray(policy_obs["observation/image"], dtype=np.int16)
                    - np.asarray(reference_obs["observation/image"], dtype=np.int16)
                )
            )
        ),
        int(
            np.max(
                np.abs(
                    np.asarray(policy_obs["observation/wrist_image"], dtype=np.int16)
                    - np.asarray(reference_obs["observation/wrist_image"], dtype=np.int16)
                )
            )
        ),
    )
    if sim_delta >= STATE_TOLERANCE:
        env.close()
        raise RuntimeError(f"Reset simulator mismatch at {index}: {sim_delta}")
    if state_delta >= STATE_TOLERANCE:
        env.close()
        raise RuntimeError(f"Reset policy-state mismatch at {index}: {state_delta}")
    if image_delta > RENDER_TOLERANCE_UINT8:
        env.close()
        raise RuntimeError(f"Reset render mismatch at {index}: {image_delta}")
    return env, observation, {
        "sim_state_max_abs": sim_delta,
        "policy_state_max_abs": state_delta,
        "render_max_abs": image_delta,
        "input_sha256": observation_sha256(policy_obs),
        "reference_input_sha256": observation_sha256(reference_obs),
    }


def _step_prefix(env, observation, chunk: np.ndarray):
    done_step = -1
    for offset, action in enumerate(
        np.asarray(chunk, dtype=np.float32)[:REPLAN_STEPS], start=1
    ):
        observation, _, done, _ = env.step(action.tolist())
        if done and done_step < 0:
            done_step = offset
    return observation, done_step


def _action_vector(chunk: np.ndarray, reference: np.ndarray) -> np.ndarray:
    return (
        (
            np.asarray(chunk, dtype=np.float64)[:REPLAN_STEPS, :CONTINUOUS_ACTION_DIMS]
            - np.asarray(reference, dtype=np.float64)[
                :REPLAN_STEPS, :CONTINUOUS_ACTION_DIMS
            ]
        )
        / ACTION_SCALES[None, :]
    ).reshape(-1)


def _reference_policy_input(condition: str, local_index: int) -> bool:
    if condition == "observation_clamped":
        return True
    if condition == "history_cut":
        return local_index < SEQUENCE_REPLANS
    if condition.startswith("impulse_"):
        active = int(condition.rsplit("_", 1)[1])
        return local_index <= active
    return local_index == 0


def _pose_scalar_arrays(length: int) -> Dict[str, np.ndarray]:
    names = (
        "pose_drift",
        "eef_pos_cm",
        "eef_rot_deg",
        "object_pos_cm_mean",
        "object_rot_deg_mean",
        "gripper_l2",
    )
    return {f"metrics/{name}": np.full(length, np.nan, dtype=np.float64) for name in names}


def collect_fp_repeat(
    client: DeterministicPolicyClient,
    reference_file: Path,
    destination: Path,
) -> Dict[str, object]:
    if destination.exists():
        if episode_complete(destination):
            existing_attrs, _ = load_episode(destination)
            if not bool(existing_attrs.get("passed", False)):
                raise RuntimeError(
                    f"Existing FP repeat audit failed: {destination}"
                )
            return {"file": str(destination), "status": "complete"}
        raise FileExistsError(f"Refusing to overwrite incomplete repeat: {destination}")
    attrs, arrays = load_episode(reference_file)
    suite_name = str(attrs["task_suite"])
    task_id = int(attrs["task_id"])
    init_index = int(attrs["init_index"])
    env_seed = int(attrs["env_seed"])
    prompt = str(attrs["prompt"])
    reference_actions = np.asarray(arrays["actions/fp"], dtype=np.float32)
    suite = make_suite(suite_name)
    task = suite.get_task(task_id)
    initial_state = suite.get_task_init_states(task_id)[init_index]
    env, observation, reset_audit = _reset_to_reference(
        task, initial_state, env_seed, arrays, prompt, 0
    )
    count = len(reference_actions)
    action_delta = np.full(count, np.nan, dtype=np.float64)
    live_action_delta = np.full(count, np.nan, dtype=np.float64)
    sim_delta = np.full(count, np.nan, dtype=np.float64)
    state_delta = np.full(count, np.nan, dtype=np.float64)
    image_delta = np.full(count, -1, dtype=np.int16)
    first_success_step = -1
    control_step = 0
    try:
        for index in range(count):
            policy_obs = policy_observation(observation, prompt)
            reference_obs = restore_observation(arrays, index, prompt)
            sim_delta[index] = float(
                np.max(
                    np.abs(
                        np.asarray(env.get_sim_state())
                        - np.asarray(arrays["sim_state"][index])
                    )
                )
            )
            state_delta[index] = float(
                np.max(
                    np.abs(
                        np.asarray(policy_obs["observation/state"])
                        - np.asarray(reference_obs["observation/state"])
                    )
                )
            )
            image_delta[index] = max(
                int(
                    np.max(
                        np.abs(
                            np.asarray(policy_obs["observation/image"], dtype=np.int16)
                            - np.asarray(reference_obs["observation/image"], dtype=np.int16)
                        )
                    )
                ),
                int(
                    np.max(
                        np.abs(
                            np.asarray(
                                policy_obs["observation/wrist_image"], dtype=np.int16
                            )
                            - np.asarray(
                                reference_obs["observation/wrist_image"], dtype=np.int16
                            )
                        )
                    )
                ),
            )
            noise = np.asarray(arrays["flow_noise"][index], dtype=np.float32)
            response = client.infer(
                reference_obs,
                noise,
                variants=("fp",),
                monitor_qre=False,
            )
            chunk = np.asarray(response["actions"]["fp"], dtype=np.float32)
            action_delta[index] = float(np.max(np.abs(chunk - reference_actions[index])))
            live_response = client.infer(
                policy_obs,
                noise,
                variants=("fp",),
                monitor_qre=False,
            )
            live_chunk = np.asarray(live_response["actions"]["fp"], dtype=np.float32)
            live_action_delta[index] = float(
                np.max(np.abs(live_chunk - reference_actions[index]))
            )
            observation, done_offset = _step_prefix(
                env, observation, reference_actions[index]
            )
            if done_offset >= 0 and first_success_step < 0:
                first_success_step = control_step + done_offset
            control_step += REPLAN_STEPS
    finally:
        env.close()
    arrays_out = {
        "audit/action_max_abs": action_delta,
        "audit/live_render_action_max_abs": live_action_delta,
        "audit/sim_state_max_abs": sim_delta,
        "audit/policy_state_max_abs": state_delta,
        "audit/render_max_abs": image_delta,
    }
    repeat_attrs = {
        "kind": "mechanism_fp_repeat",
        "protocol_version": PROTOCOL_VERSION,
        "reference_file": str(reference_file),
        "task_suite": suite_name,
        "task_id": task_id,
        "init_index": init_index,
        "first_success_step": first_success_step,
        "reset_audit": reset_audit,
        "passed": bool(
            # These are two orthogonal replay tests: the model sees the exact
            # stored input/noise, while the environment executes the exact
            # stored action. Feeding a one-uint8 render difference back into
            # the policy would test closed-loop sensitivity, not reset fidelity.
            np.max(action_delta) < INJECTION_TOLERANCE
            and np.max(sim_delta) < STATE_TOLERANCE
            and np.max(state_delta) < STATE_TOLERANCE
            and np.max(image_delta) <= RENDER_TOLERANCE_UINT8
        ),
    }
    save_episode(destination, repeat_attrs, arrays_out)
    if not repeat_attrs["passed"]:
        raise RuntimeError(f"FP repeat audit failed: {destination}")
    return dict(repeat_attrs, file=str(destination), status="collected")


def collect_branch(
    client: DeterministicPolicyClient,
    record: Mapping[str, object],
    condition: str,
    anchor: int,
    dose: float,
    destination: Path,
) -> Dict[str, object]:
    if destination.exists():
        if episode_complete(destination):
            return {"file": str(destination), "status": "complete"}
        raise FileExistsError(f"Refusing to overwrite incomplete branch: {destination}")
    reference_file = Path(str(record["reference_file"]))
    quant_file = Path(str(record["quant_file"]))
    reference_attrs, reference = load_episode(reference_file)
    quant_attrs, quant = load_episode(quant_file)
    if not str(reference_attrs.get("backend_label", "")).startswith("torch"):
        raise ValueError("Mechanism collection requires a PyTorch FP reference")
    if str(quant_attrs.get("condition")) != "w4a4":
        raise ValueError(f"Expected W4A4 residual source, got {quant_attrs.get('condition')}")
    reference_actions = np.asarray(reference["actions/fp"], dtype=np.float32)
    open_fp = np.asarray(quant["actions/open_fp"], dtype=np.float32)
    open_quant = np.asarray(quant["actions/open_corrupted"], dtype=np.float32)
    fp_source_delta = float(np.max(np.abs(open_fp - reference_actions)))
    if fp_source_delta >= INJECTION_TOLERANCE:
        raise RuntimeError(f"Quant residual FP source mismatch: {fp_source_delta}")
    raw_errors = open_quant - open_fp
    schedule, source_slots = injection_schedule(
        condition,
        reference_actions,
        raw_errors,
        anchor,
        dose,
        int(record["task_id"]),
        int(record["init_index"]),
    )
    if condition not in (
        "joint_ordered",
        "joint_permuted",
        "joint_alternating",
    ):
        joint_path = destination.with_name("joint_ordered.h5")
        if not episode_complete(joint_path):
            raise RuntimeError(
                f"Frozen joint_ordered schedule is required first: {joint_path}"
            )
        _, joint_arrays = load_episode(joint_path)
        schedule = np.asarray(
            joint_arrays["errors/injection"][:SEQUENCE_REPLANS],
            dtype=np.float32,
        )

    suite_name = str(reference_attrs["task_suite"])
    task_id = int(reference_attrs["task_id"])
    init_index = int(reference_attrs["init_index"])
    env_seed = int(reference_attrs["env_seed"])
    prompt = str(reference_attrs["prompt"])
    suite = make_suite(suite_name)
    task = suite.get_task(task_id)
    initial_state = suite.get_task_init_states(task_id)[init_index]
    env, observation, reset_audit = _reset_to_reference(
        task, initial_state, env_seed, reference, prompt, anchor
    )

    length = SEQUENCE_REPLANS + RESPONSE_REPLANS + 1
    chunks_shape = (length, ACTION_HORIZON, 7)
    arrays: Dict[str, np.ndarray] = {
        "reference/replan_index": np.arange(anchor, anchor + length, dtype=np.int32),
        "actions/reference": reference_actions[anchor : anchor + length].copy(),
        "actions/branch_fp": np.full(chunks_shape, np.nan, dtype=np.float32),
        "actions/executed": np.full(chunks_shape, np.nan, dtype=np.float32),
        "errors/injection": np.zeros(chunks_shape, dtype=np.float32),
        "errors/feedback": np.full(chunks_shape, np.nan, dtype=np.float32),
        "errors/total": np.full(chunks_shape, np.nan, dtype=np.float32),
        "response/action_vector": np.full(
            (length, REPLAN_STEPS * CONTINUOUS_ACTION_DIMS),
            np.nan,
            dtype=np.float64,
        ),
        "metrics/injection_nrms": np.zeros(length, dtype=np.float64),
        "metrics/decomposition_residual": np.full(length, np.nan, dtype=np.float64),
        "metrics/controller_limit_excess": np.zeros(length, dtype=np.float64),
        "audit/input_state_reference_max_abs": np.full(length, np.nan, dtype=np.float64),
        "audit/input_render_reference_max_abs": np.full(length, np.nan, dtype=np.float64),
    }
    arrays.update(_pose_scalar_arrays(length))
    pose_vectors: List[np.ndarray] = []
    input_hashes: List[str] = []
    reference_input_hashes: List[str] = []
    noise_hashes: List[str] = []
    first_success_local = -1
    try:
        for local_index in range(length):
            reference_index = anchor + local_index
            policy_obs = policy_observation(observation, prompt)
            reference_obs = restore_observation(reference, reference_index, prompt)
            inference_obs = (
                reference_obs
                if _reference_policy_input(condition, local_index)
                else policy_obs
            )
            input_hashes.append(observation_sha256(inference_obs))
            reference_input_hashes.append(observation_sha256(reference_obs))
            noise = np.asarray(reference["flow_noise"][reference_index], dtype=np.float32)
            noise_hashes.append(array_sha256(noise))
            arrays["audit/input_state_reference_max_abs"][local_index] = float(
                np.max(
                    np.abs(
                        np.asarray(policy_obs["observation/state"])
                        - np.asarray(reference_obs["observation/state"])
                    )
                )
            )
            arrays["audit/input_render_reference_max_abs"][local_index] = max(
                int(
                    np.max(
                        np.abs(
                            np.asarray(policy_obs["observation/image"], dtype=np.int16)
                            - np.asarray(reference_obs["observation/image"], dtype=np.int16)
                        )
                    )
                ),
                int(
                    np.max(
                        np.abs(
                            np.asarray(
                                policy_obs["observation/wrist_image"], dtype=np.int16
                            )
                            - np.asarray(
                                reference_obs["observation/wrist_image"], dtype=np.int16
                            )
                        )
                    )
                ),
            )

            response = client.infer(
                inference_obs, noise, variants=("fp",), monitor_qre=False
            )
            branch_fp = np.asarray(response["actions"]["fp"], dtype=np.float32)
            reference_action = reference_actions[reference_index]
            feedback = branch_fp - reference_action
            current = current_pose(
                observation,
                object_names=[str(name) for name in reference["pose/object_names"]],
            )
            reference_pose = arrays_to_pose(reference, reference_index)
            pose_vectors.append(signed_pose_response(current, reference_pose))
            drift = pose_drift(current, reference_pose)
            for key, value in drift.items():
                metric_key = f"metrics/{key}"
                if metric_key in arrays:
                    arrays[metric_key][local_index] = value

            if condition == "observation_clamped":
                base = reference_action
            else:
                base = branch_fp
            injection = (
                realized_branch_residual(
                    condition,
                    local_index,
                    schedule,
                    source_slots,
                    base,
                    raw_errors,
                    anchor,
                    dose,
                    reference_action,
                )
                if local_index < SEQUENCE_REPLANS
                else np.zeros((ACTION_HORIZON, 7), dtype=np.float32)
            )
            planned = add_fixed_residual(base, injection)
            actual_injection = planned - base
            injection_identity = float(np.max(np.abs(actual_injection - injection)))
            if injection_identity >= INJECTION_TOLERANCE:
                raise RuntimeError(
                    f"Applied residual identity failed at local {local_index}: "
                    f"{injection_identity}"
                )
            total = planned - reference_action
            arrays["actions/branch_fp"][local_index] = branch_fp
            arrays["actions/executed"][local_index] = planned
            arrays["errors/injection"][local_index] = injection
            arrays["errors/feedback"][local_index] = feedback
            arrays["errors/total"][local_index] = total
            arrays["response/action_vector"][local_index] = _action_vector(
                branch_fp, reference_action
            )
            arrays["metrics/injection_nrms"][local_index] = normalized_prefix_rms(
                injection
            )
            if condition != "observation_clamped":
                maximum, _ = decomposition_residual(total, injection, feedback)
                arrays["metrics/decomposition_residual"][local_index] = maximum
                if maximum >= INJECTION_TOLERANCE:
                    raise RuntimeError(
                        f"Controlled vector decomposition failed: {maximum}"
                    )

            if local_index == length - 1:
                continue
            observation, done_offset = _step_prefix(env, observation, planned)
            if done_offset >= 0 and first_success_local < 0:
                first_success_local = local_index * REPLAN_STEPS + done_offset
    finally:
        env.close()

    arrays["response/pose_vector"] = np.stack(pose_vectors)
    attrs = {
        "kind": "mechanism_branch",
        "protocol_version": PROTOCOL_VERSION,
        "stage": str(record["stage"]),
        "condition": condition,
        "task_suite": suite_name,
        "task_id": task_id,
        "init_index": init_index,
        "anchor": int(anchor),
        "target_dose": float(dose),
        "source_slots": list(source_slots),
        "reference_file": str(reference_file),
        "quant_file": str(quant_file),
        "fp_source_max_abs": fp_source_delta,
        "reset_audit": reset_audit,
        "first_success_local_step": first_success_local,
        "fixed_horizon_replans": length,
        "clamped_policy_input": condition == "observation_clamped",
        "history_cut_equivalence": (
            "only final impulse remains at common endpoint"
            if condition == "history_cut"
            else ""
        ),
        "source_signs": [
            (
                -1.0
                if condition == "joint_alternating" and slot % 2
                else (1.0 if int(source_slots[slot]) >= 0 else 0.0)
            )
            for slot in range(SEQUENCE_REPLANS)
        ],
    }
    strings = {
        "audit/policy_input_sha256": input_hashes,
        "audit/reference_input_sha256": reference_input_hashes,
        "audit/flow_noise_sha256": noise_hashes,
        "audit/injection_sha256": [
            array_sha256(value) for value in arrays["errors/injection"]
        ],
        "pose/object_names": [
            str(name) for name in reference["pose/object_names"]
        ],
    }
    save_episode(destination, attrs, arrays, strings)
    return dict(attrs, file=str(destination), status="collected")


def _records_for_stage(
    manifest: Mapping[str, object], stage: str
) -> List[Mapping[str, object]]:
    return [
        resolve_reference_record(record)
        for record in manifest["records"]
        if record["stage"] == stage
    ]


def _load_stage_stats(path: Path) -> Mapping[str, object]:
    if not path.exists():
        raise RuntimeError(f"Required frozen stage-gate statistics are missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _enforce_stage_gate(
    manifest: Mapping[str, object],
    stage: str,
) -> None:
    root = Path(str(manifest["output_root"])) / "stats"
    if stage == "spatial_discovery":
        return
    if stage == "spatial_expand":
        result = _load_stage_stats(root / "spatial_discovery.json")
        if not bool(result["gates"]["history_pass"]):
            raise RuntimeError("Spatial discovery history gate failed; expansion is forbidden")
        return
    if stage == "libero10_confirm":
        result = _load_stage_stats(
            root / "spatial_discovery_spatial_expand.json"
        )
        if not bool(result["gates"]["history_pass"]):
            raise RuntimeError("Frozen all-Spatial mechanism gate failed; confirmation is forbidden")
        return
    if stage == "libero10_expand":
        result = _load_stage_stats(root / "libero10_confirm.json")
        history = result["contrasts"]["history_pose"]
        same_direction_but_uncertain = bool(
            history["estimate"] > 0.0
            and history["ci95"][0] <= 0.0
            and history["task_positive"] >= 6
        )
        if not same_direction_but_uncertain:
            raise RuntimeError(
                "LIBERO-10 expansion is authorized only for a positive but "
                "CI-insufficient 3-reference confirmation"
            )
        return
    raise ValueError(f"Unknown stage: {stage}")


def collect_stage(args: argparse.Namespace) -> None:
    manifest = load_frozen_manifest(args.manifest)
    if not bool(manifest.get("preflight", {}).get("rollout_authorized", False)):
        raise RuntimeError(
            "Frozen preflight did not authorize rollout: "
            f"{manifest.get('preflight', {}).get('stop_reason', 'unknown reason')}"
        )
    _enforce_stage_gate(manifest, args.stage)
    output_root = Path(str(manifest["output_root"]))
    dose = float(manifest["constants"]["selected_dose"])
    records = _records_for_stage(manifest, args.stage)
    missing = [record for record in records if record["status"] != "ready"]
    if missing:
        summary = collections.Counter(str(record["status"]) for record in missing)
        raise RuntimeError(
            f"Stage {args.stage} has unmet prerequisites: {dict(summary)}. "
            "Collect the frozen PyTorch references/W4A4 branches first."
        )
    requested = set(args.conditions.split(",")) if args.conditions else set(BRANCHES)
    unknown = requested.difference(BRANCHES)
    if unknown:
        raise ValueError(f"Unknown conditions: {sorted(unknown)}")
    completed = 0
    started = time.monotonic()
    with DeterministicPolicyClient(args.host, args.port) as client:
        variants = set(str(value) for value in client.metadata.get("variants", []))
        if "fp" not in variants:
            raise RuntimeError("Mechanism collection requires an FP policy server")
        for record in records:
            base, repeat_path = _record_paths(output_root, record)
            if args.fp_repeat:
                collect_fp_repeat(
                    client, Path(str(record["reference_file"])), repeat_path
                )
            for anchor in record["anchors"]:
                for condition in COLLECTION_ORDER:
                    if condition not in requested:
                        continue
                    destination = branch_path(
                        output_root, record, int(anchor), condition
                    )
                    if episode_complete(destination):
                        continue
                    collect_branch(
                        client, record, condition, int(anchor), dose, destination
                    )
                    completed += 1
                    elapsed = time.monotonic() - started
                    LOGGER.info(
                        "collected=%d elapsed=%.1fs mean=%.2fs file=%s",
                        completed,
                        elapsed,
                        elapsed / completed,
                        destination,
                    )
                    if args.limit and completed >= args.limit:
                        return


def prerequisite_report(manifest: Mapping[str, object]) -> Dict[str, object]:
    stages: Dict[str, object] = {}
    for stage in ("spatial_discovery", "spatial_expand", "libero10_confirm", "libero10_expand"):
        records = _records_for_stage(manifest, stage)
        stages[stage] = {
            "records": len(records),
            "ready": sum(record["status"] == "ready" for record in records),
            "statuses": dict(
                collections.Counter(str(record["status"]) for record in records)
            ),
            "missing": [
                {
                    "task_id": record["task_id"],
                    "init_index": record["init_index"],
                    "status": record["status"],
                    "reference_file": record["reference_file"],
                    "quant_file": record["quant_file"],
                }
                for record in records
                if record["status"] != "ready"
            ],
        }
    return {"protocol_sha256": manifest["protocol_sha256"], "stages": stages}


def migrate_compatible_v5(args: argparse.Namespace) -> None:
    """Hard-link v5 files proven bitwise compatible with the v6 zero-dose fix."""

    manifest = load_frozen_manifest(args.manifest)
    output_root = Path(str(manifest["output_root"]))
    source_root = Path(args.source_root).resolve()
    source_manifest = load_frozen_manifest(
        source_root / "manifests" / "protocol.json"
    )
    if str(source_manifest["protocol_version"]) != "analysis1-mechanism-v5":
        raise ValueError("Compatibility migration accepts only frozen v5 data")
    existing = sorted(output_root.glob("data/**/*.h5"))
    if existing:
        raise RuntimeError(
            f"v6 migration requires empty data, found {len(existing)} files"
        )

    files = sorted(source_root.glob("data/**/*.h5"))
    rows: List[Dict[str, object]] = []
    maximum = 0.0
    for source in files:
        attrs, arrays = load_episode(source)
        if str(attrs.get("kind", "")) == "mechanism_branch":
            condition = str(attrs["condition"])
            injection = np.asarray(arrays["errors/injection"], dtype=np.float32)
            base = (
                np.asarray(arrays["actions/reference"], dtype=np.float32)
                if condition == "observation_clamped"
                else np.asarray(arrays["actions/branch_fp"], dtype=np.float32)
            )
            executed = np.asarray(arrays["actions/executed"], dtype=np.float32)
            for index in range(len(injection)):
                expected = add_fixed_residual(base[index], injection[index])
                maximum = max(
                    maximum,
                    float(np.max(np.abs(expected - executed[index]))),
                )

        relative = source.relative_to(source_root)
        destination = output_root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        os.link(source, destination)
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        rows.append(
            {
                "relative_path": str(relative),
                "sha256": digest,
                "source_inode": int(source.stat().st_ino),
                "destination_inode": int(destination.stat().st_ino),
            }
        )
    if maximum >= INJECTION_TOLERANCE:
        raise RuntimeError(f"v5/v6 compatibility audit failed: {maximum}")

    report = {
        "schema": "analysis1-mechanism-v5-v6-migration-v1",
        "source_root": str(source_root),
        "destination_root": str(output_root),
        "source_protocol_sha256": source_manifest["protocol_sha256"],
        "destination_protocol_sha256": manifest["protocol_sha256"],
        "file_count": len(rows),
        "behavior_max_abs": maximum,
        "hardlink_inode_identity": all(
            row["source_inode"] == row["destination_inode"] for row in rows
        ),
        "files": rows,
    }
    destination = output_root / "manifests" / "migration_v5.json"
    partial = destination.with_suffix(".json.partial")
    partial.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    partial.replace(destination)
    print(
        json.dumps(
            {key: value for key, value in report.items() if key != "files"},
            indent=2,
        )
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    freeze = subparsers.add_parser("freeze")
    freeze.add_argument(
        "--dyq-root", type=Path, default=Path(__file__).resolve().parents[1]
    )
    freeze.add_argument(
        "--output-root",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "runs"
        / "analysis1_mechanism_v6",
    )
    freeze.add_argument("--manifest", type=Path, default=None)
    freeze.add_argument("--checkpoint", type=Path, default=None)

    prerequisites = subparsers.add_parser("prerequisites")
    prerequisites.add_argument("--manifest", type=Path, required=True)

    migrate = subparsers.add_parser("migrate-v5")
    migrate.add_argument("--manifest", type=Path, required=True)
    migrate.add_argument("--source-root", type=Path, required=True)

    collect = subparsers.add_parser("collect")
    collect.add_argument("--manifest", type=Path, required=True)
    collect.add_argument("--stage", choices=(
        "spatial_discovery", "spatial_expand", "libero10_confirm", "libero10_expand"
    ), required=True)
    collect.add_argument("--host", default="127.0.0.1")
    collect.add_argument("--port", type=int, default=8001)
    collect.add_argument("--conditions", default="")
    collect.add_argument("--limit", type=int, default=0)
    collect.add_argument("--fp-repeat", action="store_true", default=True)
    collect.add_argument("--no-fp-repeat", dest="fp_repeat", action="store_false")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    args = parse_args()
    if args.command == "freeze":
        output_root = args.output_root.resolve()
        manifest_path = (
            args.manifest.resolve()
            if args.manifest
            else output_root / "manifests" / "protocol.json"
        )
        manifest = build_manifest(
            args.dyq_root.resolve(), output_root, args.checkpoint
        )
        write_frozen_manifest(manifest_path, manifest)
        print(json.dumps({
            "manifest": str(manifest_path),
            "protocol_sha256": manifest["protocol_sha256"],
            "selected_dose": manifest["constants"]["selected_dose"],
            "result_access_audit": manifest["result_access_audit"],
        }, indent=2))
    elif args.command == "prerequisites":
        print(
            json.dumps(
                prerequisite_report(load_frozen_manifest(args.manifest)),
                indent=2,
                sort_keys=True,
            )
        )
    elif args.command == "migrate-v5":
        migrate_compatible_v5(args)
    else:
        collect_stage(args)


if __name__ == "__main__":
    main()
