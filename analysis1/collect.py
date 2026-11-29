"""Collect deterministic reference and paired Analysis 1 LIBERO episodes."""

from __future__ import annotations

import argparse
import collections
import json
import logging
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np

from analysis1.constants import (
    ACTION_HORIZON,
    CONTINUOUS_ACTION_DIMS,
    DEFAULT_ENV_SEED,
    MAX_STEPS,
    NUM_WAIT_STEPS,
    REPLAN_STEPS,
    RUN_ROOT,
    flow_noise,
    indicator_split_indices,
    pilot_indices,
    split_indices,
)
from analysis1.geometry import decomposition_residual, normalized_action_rms, pose_drift
from analysis1.libero_env import (
    LIBERO_DUMMY_ACTION,
    arrays_to_pose,
    current_pose,
    make_environment,
    make_suite,
    policy_observation,
    pose_to_arrays,
    restore_observation,
)
from analysis1.perturbation import PerturbationState, apply_perturbation, make_perturbation
from analysis1.protocol import DeterministicPolicyClient
from analysis1.replay import prepare_replay_errors
from analysis1.storage import episode_complete, load_episode, save_episode


LOGGER = logging.getLogger(__name__)


def parse_int_set(specification: str) -> List[int]:
    result = set()
    for part in specification.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            first, last = part.split("-", 1)
            result.update(range(int(first), int(last) + 1))
        else:
            result.add(int(part))
    return sorted(result)


def selected_indices(suite_name: str, task_id: int, selection: str, explicit: str) -> List[int]:
    if explicit:
        return parse_int_set(explicit)
    if selection == "pilot":
        if suite_name != "libero_spatial":
            raise ValueError("The pilot selection is reserved for libero_spatial")
        return pilot_indices(task_id)
    if selection in ("calibration", "validation", "test") and suite_name == "libero_10":
        return split_indices(task_id)[selection]
    if selection in ("development", "validation", "conformal", "qcr_test"):
        if suite_name != "libero_spatial":
            raise ValueError("QCR development/conformal/test splits require libero_spatial")
        label = "test" if selection == "qcr_test" else selection
        return indicator_split_indices(task_id)[label]
    if selection in ("calibration", "test"):
        raise ValueError("Formal calibration/test selections require libero_10")
    if selection == "all":
        return list(range(50))
    raise ValueError(f"Unknown init selection: {selection}")


def reference_path(
    output_root: Path,
    backend_label: str,
    suite_name: str,
    task_id: int,
    init_index: int,
    policy_seed: int,
) -> Path:
    return (
        output_root
        / "data"
        / "references"
        / backend_label
        / suite_name
        / f"task_{task_id:02d}"
        / f"init_{init_index:02d}_policyseed_{policy_seed}.h5"
    )


def branch_path(
    output_root: Path,
    source: str,
    suite_name: str,
    task_id: int,
    init_index: int,
    condition: str,
    replicate_seed: int,
) -> Path:
    return (
        output_root
        / "data"
        / "branches"
        / source
        / suite_name
        / f"task_{task_id:02d}"
        / f"init_{init_index:02d}"
        / f"{condition}_replicate_{replicate_seed}.h5"
    )


def _reference_arrays(
    policy_images: Sequence[np.ndarray],
    wrist_images: Sequence[np.ndarray],
    states: Sequence[np.ndarray],
    sim_states: Sequence[np.ndarray],
    noises: Sequence[np.ndarray],
    actions: Sequence[np.ndarray],
    poses: Sequence[Mapping[str, object]],
    control_steps: Sequence[int],
) -> Tuple[Dict[str, np.ndarray], Dict[str, object]]:
    pose_arrays, object_names = pose_to_arrays(poses)
    arrays: Dict[str, np.ndarray] = {
        "control_step": np.asarray(control_steps, dtype=np.int32),
        "policy/image": np.stack(policy_images).astype(np.uint8),
        "policy/wrist_image": np.stack(wrist_images).astype(np.uint8),
        "policy/state": np.stack(states).astype(np.float32),
        "sim_state": np.stack(sim_states).astype(np.float64),
        "flow_noise": np.stack(noises).astype(np.float32),
        "actions/fp": np.stack(actions).astype(np.float32),
    }
    arrays.update(pose_arrays)
    return arrays, {"pose/object_names": object_names}


def collect_reference_episode(
    client: DeterministicPolicyClient,
    suite_name: str,
    task_id: int,
    init_index: int,
    policy_seed: int,
    env_seed: int,
    backend_label: str,
    destination: Path,
) -> Dict[str, object]:
    suite = make_suite(suite_name)
    task = suite.get_task(task_id)
    initial_states = suite.get_task_init_states(task_id)
    if init_index >= len(initial_states):
        raise IndexError(f"Task {task_id} has only {len(initial_states)} initial states")
    env = make_environment(task, env_seed)
    success = False
    success_step = -1
    try:
        env.reset()
        observation = env.set_init_state(initial_states[init_index])
        for _ in range(NUM_WAIT_STEPS):
            observation, _, _, _ = env.step(LIBERO_DUMMY_ACTION)

        policy_images: List[np.ndarray] = []
        wrist_images: List[np.ndarray] = []
        states: List[np.ndarray] = []
        sim_states: List[np.ndarray] = []
        noises: List[np.ndarray] = []
        actions: List[np.ndarray] = []
        poses: List[Mapping[str, object]] = []
        control_steps: List[int] = []

        action_queue = collections.deque()
        replan_index = 0
        control_step = 0
        while control_step < MAX_STEPS[suite_name]:
            if not action_queue:
                policy_obs = policy_observation(observation, task.language)
                noise = flow_noise(suite_name, task_id, init_index, replan_index, policy_seed)
                response = client.infer(policy_obs, noise, variants=("fp",))
                chunk = np.asarray(response["actions"]["fp"], dtype=np.float32)
                if chunk.shape != (ACTION_HORIZON, 7):
                    raise ValueError(f"Unexpected policy output shape: {chunk.shape}")

                policy_images.append(np.asarray(policy_obs["observation/image"], dtype=np.uint8))
                wrist_images.append(np.asarray(policy_obs["observation/wrist_image"], dtype=np.uint8))
                states.append(np.asarray(policy_obs["observation/state"], dtype=np.float32))
                sim_states.append(np.asarray(env.get_sim_state(), dtype=np.float64))
                noises.append(noise)
                actions.append(chunk)
                poses.append(current_pose(observation))
                control_steps.append(control_step)
                action_queue.extend(chunk[:REPLAN_STEPS])
                replan_index += 1

            action = np.asarray(action_queue.popleft(), dtype=np.float32)
            observation, _, done, _ = env.step(action.tolist())
            control_step += 1
            if done:
                success = True
                success_step = control_step
                break

        arrays, strings = _reference_arrays(
            policy_images,
            wrist_images,
            states,
            sim_states,
            noises,
            actions,
            poses,
            control_steps,
        )
        attrs = {
            "kind": "reference",
            "backend_label": backend_label,
            "task_suite": suite_name,
            "task_id": task_id,
            "init_index": init_index,
            "policy_seed": policy_seed,
            "env_seed": env_seed,
            "prompt": task.language,
            "success": success,
            "success_step": success_step,
            "num_replans": len(actions),
            "max_steps": MAX_STEPS[suite_name],
        }
        save_episode(destination, attrs, arrays, strings)
        return attrs
    finally:
        env.close()


def _precompute_open_chunks(
    client: DeterministicPolicyClient,
    reference_attrs: Mapping[str, object],
    reference_arrays: Mapping[str, np.ndarray],
    source: str,
    condition: str,
    sigma: float,
    rho: float,
    perturb_seed: int,
    replay_error_file: Path | None = None,
    replay_mode: str = "raw",
    replay_rms: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, PerturbationState, Dict[str, np.ndarray]]:
    reference = np.asarray(reference_arrays["actions/fp"], dtype=np.float32)
    count = reference.shape[0]
    open_fp = np.empty_like(reference)
    open_corrupted = np.empty_like(reference)
    perturbations = np.zeros((count, ACTION_HORIZON, CONTINUOUS_ACTION_DIMS), dtype=np.float32)
    monitor = {
        "qre_expert": np.full(count, np.nan, dtype=np.float64),
        "qre_vlm": np.full(count, np.nan, dtype=np.float64),
        "qre_expert_module_calls": np.full(count, np.nan, dtype=np.float64),
        "qre_vlm_module_calls": np.full(count, np.nan, dtype=np.float64),
        "monitor_latency_ms": np.full(count, np.nan, dtype=np.float64),
        "inference_latency_ms": np.full(count, np.nan, dtype=np.float64),
    }

    state = PerturbationState()
    if source == "injection":
        for index in range(count):
            epsilon, state = make_perturbation(
                sigma,
                str(reference_attrs["task_suite"]),
                int(reference_attrs["task_id"]),
                int(reference_attrs["init_index"]),
                index,
                perturb_seed,
                rho=rho,
                state=state,
            )
            perturbations[index] = epsilon
            open_fp[index] = reference[index]
            open_corrupted[index] = apply_perturbation(reference[index], epsilon)
    elif source == "quantization":
        if not str(reference_attrs.get("backend_label", "")).startswith("torch"):
            raise ValueError("Quantization direct error requires a PyTorch FP reference")
        for index in range(count):
            observation = restore_observation(
                reference_arrays, index, str(reference_attrs["prompt"])
            )
            response = client.infer(
                observation,
                np.asarray(reference_arrays["flow_noise"][index], dtype=np.float32),
                variants=(condition,),
            )
            # The reference HDF5 was produced by this exact PyTorch FP policy,
            # observation and flow noise. Reusing it removes a redundant FP
            # forward without changing the paired direct-error definition.
            open_fp[index] = reference[index]
            open_corrupted[index] = np.asarray(response["actions"][condition], dtype=np.float32)
            qre = response.get("qre", {}).get(condition, {})
            monitor["qre_expert"][index] = float(qre.get("expert", np.nan))
            monitor["qre_vlm"][index] = float(qre.get("vlm", np.nan))
            monitor["qre_expert_module_calls"][index] = float(
                qre.get("expert_module_calls", np.nan)
            )
            monitor["qre_vlm_module_calls"][index] = float(
                qre.get("vlm_module_calls", np.nan)
            )
            monitor["monitor_latency_ms"][index] = float(
                qre.get("monitor_latency_ms", np.nan)
            )
            monitor["inference_latency_ms"][index] = float(
                response.get("timing_ms", {}).get(condition, np.nan)
            )
    elif source == "replay":
        if replay_error_file is None:
            raise ValueError("Replay requires a quantization branch file")
        replay_attrs, replay_arrays = load_episode(replay_error_file)
        if str(replay_attrs.get("source")) != "quantization":
            raise ValueError(f"Replay source is not a quantization branch: {replay_error_file}")
        measured_fp = np.asarray(replay_arrays["actions/open_fp"], dtype=np.float32)
        measured_quant = np.asarray(replay_arrays["actions/open_corrupted"], dtype=np.float32)
        if measured_fp.shape != reference.shape or measured_quant.shape != reference.shape:
            raise ValueError("Replay source and reference action shapes differ")
        reference_delta = float(np.max(np.abs(measured_fp - reference)))
        if reference_delta > 1e-6:
            raise ValueError(f"Replay FP actions do not match reference: {reference_delta}")
        replay_errors = prepare_replay_errors(
            measured_quant - measured_fp,
            replay_mode,
            replay_rms,
        )
        open_fp[:] = reference
        open_corrupted[:] = reference + replay_errors
        perturbations[:] = replay_errors[:, :, :CONTINUOUS_ACTION_DIMS]
    else:
        raise ValueError(f"Unknown source: {source}")
    return open_fp, open_corrupted, perturbations, state, monitor


def _empty_pose_arrays(count: int, reference_arrays: Mapping[str, np.ndarray], prefix: str) -> Dict[str, np.ndarray]:
    return {
        f"{prefix}/eef_pos": np.full((count, 3), np.nan, dtype=np.float64),
        f"{prefix}/eef_quat": np.full((count, 4), np.nan, dtype=np.float64),
        f"{prefix}/gripper": np.full((count, 2), np.nan, dtype=np.float64),
        f"{prefix}/object_pos": np.full_like(reference_arrays["pose/object_pos"], np.nan, dtype=np.float64),
        f"{prefix}/object_quat": np.full_like(reference_arrays["pose/object_quat"], np.nan, dtype=np.float64),
    }


def _assign_pose(arrays: Dict[str, np.ndarray], prefix: str, index: int, pose: Mapping[str, object]) -> None:
    arrays[f"{prefix}/eef_pos"][index] = np.asarray(pose["eef_pos"])
    arrays[f"{prefix}/eef_quat"][index] = np.asarray(pose["eef_quat"])
    arrays[f"{prefix}/gripper"][index] = np.asarray(pose["gripper"])
    arrays[f"{prefix}/object_pos"][index] = np.asarray(pose["object_pos"])
    arrays[f"{prefix}/object_quat"][index] = np.asarray(pose["object_quat"])


def collect_branch_episode(
    client: DeterministicPolicyClient,
    reference_file: Path,
    destination: Path,
    source: str,
    condition: str,
    sigma: float,
    rho: float,
    perturb_seed: int,
    replay_error_file: Path | None = None,
    replay_mode: str = "raw",
    replay_rms: float = 0.0,
    collect_reset_counterfactual: bool = True,
) -> Dict[str, object]:
    reference_attrs, reference_arrays = load_episode(reference_file)
    suite_name = str(reference_attrs["task_suite"])
    task_id = int(reference_attrs["task_id"])
    init_index = int(reference_attrs["init_index"])
    policy_seed = int(reference_attrs["policy_seed"])
    env_seed = int(reference_attrs["env_seed"])
    prompt = str(reference_attrs["prompt"])
    reference_actions = np.asarray(reference_arrays["actions/fp"], dtype=np.float32)
    metric_count = reference_actions.shape[0]
    object_names = [str(name) for name in reference_arrays["pose/object_names"]]

    open_fp, open_corrupted, perturbations, perturb_state, open_monitor = _precompute_open_chunks(
        client,
        reference_attrs,
        reference_arrays,
        source,
        condition,
        sigma,
        rho,
        perturb_seed,
        replay_error_file,
        replay_mode,
        replay_rms,
    )

    suite = make_suite(suite_name)
    task = suite.get_task(task_id)
    initial_states = suite.get_task_init_states(task_id)
    env = make_environment(task, env_seed)
    closed_success = False
    closed_success_step = -1

    chunks_shape = (metric_count, ACTION_HORIZON, 7)
    arrays: Dict[str, np.ndarray] = {
        "metric_valid": np.zeros(metric_count, dtype=np.bool_),
        "actions/reference": reference_actions.copy(),
        "actions/open_fp": open_fp,
        "actions/open_corrupted": open_corrupted,
        "actions/closed_fp": np.full(chunks_shape, np.nan, dtype=np.float32),
        "actions/closed_corrupted": np.full(chunks_shape, np.nan, dtype=np.float32),
        "actions/reset_fp_shadow": np.full(chunks_shape, np.nan, dtype=np.float32),
        "errors/direct": np.full(chunks_shape, np.nan, dtype=np.float32),
        "errors/feedback": np.full(chunks_shape, np.nan, dtype=np.float32),
        "errors/total": np.full(chunks_shape, np.nan, dtype=np.float32),
        "perturbation": perturbations,
        "closed/sim_state": np.full_like(reference_arrays["sim_state"], np.nan, dtype=np.float64),
        "closed/policy_state": np.full((metric_count, 8), np.nan, dtype=np.float32),
    }
    if source == "replay":
        arrays["replay/error"] = open_corrupted - open_fp
    arrays.update(_empty_pose_arrays(metric_count, reference_arrays, "closed/pose"))

    scalar_names = (
        "open_direct",
        "closed_direct",
        "feedback",
        "total",
        "naive_cumulative",
        "decomposition_residual",
        "pose_drift",
        "eef_pos_cm",
        "eef_rot_deg",
        "object_pos_cm_mean",
        "object_rot_deg_mean",
        "gripper_l2",
        "reset_pose_drift",
        "reset_eef_pos_cm",
        "reset_eef_rot_deg",
        "reset_object_pos_cm_mean",
        "reset_object_rot_deg_mean",
        "reset_gripper_l2",
        "reset_feedback",
        "reset_render_max_abs",
        "reset_render_mae_normalized",
        "reset_render_p99_abs",
        "reset_policy_state_max_abs",
        "qre_expert_open",
        "qre_vlm_open",
        "qre_expert_module_calls_open",
        "qre_vlm_module_calls_open",
        "monitor_latency_ms_open",
        "quant_inference_latency_ms_open",
        "qre_expert",
        "qre_vlm",
        "qre_expert_module_calls",
        "qre_vlm_module_calls",
        "monitor_latency_ms",
        "quant_inference_latency_ms",
        "flow_excess_path",
        "flow_path_length_without_dt",
        "flow_displacement_without_dt",
        "flow_denoising_calls",
    )
    for name in scalar_names:
        arrays[f"metrics/{name}"] = np.full(metric_count, np.nan, dtype=np.float64)
    arrays["metrics/open_direct"] = np.asarray(
        [normalized_action_rms(open_corrupted[k], open_fp[k]) for k in range(metric_count)],
        dtype=np.float64,
    )
    arrays["metrics/qre_expert_open"] = open_monitor["qre_expert"]
    arrays["metrics/qre_vlm_open"] = open_monitor["qre_vlm"]
    arrays["metrics/qre_expert_module_calls_open"] = open_monitor[
        "qre_expert_module_calls"
    ]
    arrays["metrics/qre_vlm_module_calls_open"] = open_monitor["qre_vlm_module_calls"]
    arrays["metrics/monitor_latency_ms_open"] = open_monitor["monitor_latency_ms"]
    arrays["metrics/quant_inference_latency_ms_open"] = open_monitor[
        "inference_latency_ms"
    ]

    try:
        env.reset()
        observation = env.set_init_state(initial_states[init_index])
        for _ in range(NUM_WAIT_STEPS):
            observation, _, _, _ = env.step(LIBERO_DUMMY_ACTION)
        initial_delta = float(
            np.max(np.abs(np.asarray(env.get_sim_state()) - reference_arrays["sim_state"][0]))
        )
        if initial_delta > 1e-6:
            raise RuntimeError(f"Closed-loop initial simulator state mismatch: {initial_delta}")

        action_queue = collections.deque()
        replan_index = 0
        control_step = 0
        naive = 0.0
        while control_step < MAX_STEPS[suite_name]:
            if not action_queue:
                if source == "replay" and replan_index >= metric_count:
                    break
                if replan_index < metric_count:
                    noise = np.asarray(reference_arrays["flow_noise"][replan_index], dtype=np.float32)
                else:
                    noise = flow_noise(suite_name, task_id, init_index, replan_index, policy_seed)
                policy_obs = policy_observation(observation, prompt)
                if source == "quantization":
                    # FP is required for direct/feedback labels only over the
                    # successful reference horizon. Beyond it, the quantized
                    # policy alone is sufficient for official success/timeout.
                    variants = (
                        ("fp", condition) if replan_index < metric_count else (condition,)
                    )
                else:
                    variants = ("fp",)
                response = client.infer(
                    policy_obs,
                    noise,
                    variants=variants,
                    monitor_flow_path=(
                        source == "quantization"
                        and bool(client.metadata.get("flow_path_monitor", False))
                    ),
                )
                closed_fp = (
                    np.asarray(response["actions"]["fp"], dtype=np.float32)
                    if "fp" in response["actions"]
                    else None
                )
                if source == "injection":
                    if closed_fp is None:
                        raise RuntimeError("Injection requires an FP action chunk")
                    if replan_index < metric_count:
                        epsilon = perturbations[replan_index]
                    else:
                        epsilon, perturb_state = make_perturbation(
                            sigma,
                            suite_name,
                            task_id,
                            init_index,
                            replan_index,
                            perturb_seed,
                            rho=rho,
                            state=perturb_state,
                        )
                    corrupted = apply_perturbation(closed_fp, epsilon)
                elif source == "quantization":
                    corrupted = np.asarray(response["actions"][condition], dtype=np.float32)
                else:
                    if closed_fp is None:
                        raise RuntimeError("Replay requires an FP action chunk")
                    corrupted = closed_fp + (open_corrupted[replan_index] - open_fp[replan_index])

                if replan_index < metric_count:
                    if closed_fp is None:
                        raise RuntimeError("Matched quantization replan is missing FP shadow")
                    reference = reference_actions[replan_index]
                    direct = corrupted - closed_fp
                    feedback = closed_fp - reference
                    total = corrupted - reference
                    max_residual, _ = decomposition_residual(total, direct, feedback)
                    pose = current_pose(observation, object_names=object_names)
                    reference_pose = arrays_to_pose(reference_arrays, replan_index)
                    drift = pose_drift(pose, reference_pose)

                    arrays["metric_valid"][replan_index] = True
                    arrays["actions/closed_fp"][replan_index] = closed_fp
                    arrays["actions/closed_corrupted"][replan_index] = corrupted
                    arrays["errors/direct"][replan_index] = direct
                    arrays["errors/feedback"][replan_index] = feedback
                    arrays["errors/total"][replan_index] = total
                    arrays["closed/sim_state"][replan_index] = np.asarray(env.get_sim_state())
                    arrays["closed/policy_state"][replan_index] = np.asarray(
                        policy_obs["observation/state"], dtype=np.float32
                    )
                    _assign_pose(arrays, "closed/pose", replan_index, pose)
                    arrays["metrics/closed_direct"][replan_index] = normalized_action_rms(
                        corrupted, closed_fp
                    )
                    arrays["metrics/feedback"][replan_index] = normalized_action_rms(
                        closed_fp, reference
                    )
                    arrays["metrics/total"][replan_index] = normalized_action_rms(
                        corrupted, reference
                    )
                    naive += arrays["metrics/closed_direct"][replan_index]
                    arrays["metrics/naive_cumulative"][replan_index] = naive
                    arrays["metrics/decomposition_residual"][replan_index] = max_residual
                    for key, value in drift.items():
                        if f"metrics/{key}" in arrays:
                            arrays[f"metrics/{key}"][replan_index] = value
                    if source == "quantization":
                        qre = response.get("qre", {}).get(condition, {})
                        arrays["metrics/qre_expert"][replan_index] = float(
                            qre.get("expert", np.nan)
                        )
                        arrays["metrics/qre_vlm"][replan_index] = float(
                            qre.get("vlm", np.nan)
                        )
                        arrays["metrics/qre_expert_module_calls"][replan_index] = float(
                            qre.get("expert_module_calls", np.nan)
                        )
                        arrays["metrics/qre_vlm_module_calls"][replan_index] = float(
                            qre.get("vlm_module_calls", np.nan)
                        )
                        arrays["metrics/monitor_latency_ms"][replan_index] = float(
                            qre.get("monitor_latency_ms", np.nan)
                        )
                        arrays["metrics/quant_inference_latency_ms"][replan_index] = float(
                            response.get("timing_ms", {}).get(condition, np.nan)
                        )
                        flow_path = response.get("flow_path", {}).get(condition, {})
                        arrays["metrics/flow_excess_path"][replan_index] = float(
                            flow_path.get("excess_path", np.nan)
                        )
                        arrays["metrics/flow_path_length_without_dt"][replan_index] = float(
                            flow_path.get("path_length_without_dt", np.nan)
                        )
                        arrays["metrics/flow_displacement_without_dt"][replan_index] = float(
                            flow_path.get("displacement_without_dt", np.nan)
                        )
                        arrays["metrics/flow_denoising_calls"][replan_index] = float(
                            flow_path.get("calls", np.nan)
                        )

                action_queue.extend(corrupted[:REPLAN_STEPS])
                replan_index += 1

            action = np.asarray(action_queue.popleft(), dtype=np.float32)
            observation, _, done, _ = env.step(action.tolist())
            control_step += 1
            if done:
                closed_success = True
                closed_success_step = control_step
                break
    finally:
        env.close()

    # Reset-after-chunk is a sequence of independent one-chunk counterfactuals.
    reset_env = make_environment(task, env_seed)
    try:
        reset_indices = (
            range(max(0, metric_count - 1))
            if collect_reset_counterfactual
            else ()
        )
        for index in reset_indices:
            # LIBERO's flattened MuJoCo state omits controller/observation
            # hidden state. Replaying the successful FP history is slower than
            # regenerate_obs_from_state, but exactly reconstructs all state
            # needed for an independent one-chunk counterfactual.
            if index > 0:
                reset_env.close()
                reset_env = make_environment(task, env_seed)
            reset_env.reset()
            reset_observation = reset_env.set_init_state(initial_states[init_index])
            for _ in range(NUM_WAIT_STEPS):
                reset_observation, _, _, _ = reset_env.step(LIBERO_DUMMY_ACTION)
            for previous_index in range(index):
                for reference_action in reference_actions[previous_index, :REPLAN_STEPS]:
                    reset_observation, _, done, _ = reset_env.step(
                        np.asarray(reference_action).tolist()
                    )
                    if done:
                        raise RuntimeError(
                            f"Reference replay terminated before replan {index}"
                        )
            restored_delta = float(
                np.max(
                    np.abs(
                        np.asarray(reset_env.get_sim_state()) - reference_arrays["sim_state"][index]
                    )
                )
            )
            if restored_delta > 1e-6:
                raise RuntimeError(f"Reset state mismatch at replan {index}: {restored_delta}")
            restored_policy_obs = policy_observation(reset_observation, prompt)
            image_difference = np.abs(
                np.asarray(restored_policy_obs["observation/image"], dtype=np.int16)
                - np.asarray(reference_arrays["policy/image"][index], dtype=np.int16)
            )
            wrist_difference = np.abs(
                np.asarray(restored_policy_obs["observation/wrist_image"], dtype=np.int16)
                - np.asarray(reference_arrays["policy/wrist_image"][index], dtype=np.int16)
            )
            render_max = max(int(np.max(image_difference)), int(np.max(wrist_difference)))
            render_mae_normalized = max(
                float(np.mean(image_difference)), float(np.mean(wrist_difference))
            ) / 255.0
            render_p99 = max(
                float(np.quantile(image_difference, 0.99)),
                float(np.quantile(wrist_difference, 0.99)),
            )
            policy_state_delta = float(
                np.max(
                    np.abs(
                        np.asarray(restored_policy_obs["observation/state"], dtype=np.float32)
                        - np.asarray(reference_arrays["policy/state"][index], dtype=np.float32)
                    )
                )
            )
            arrays["metrics/reset_render_max_abs"][index] = render_max
            arrays["metrics/reset_render_mae_normalized"][index] = render_mae_normalized
            arrays["metrics/reset_render_p99_abs"][index] = render_p99
            arrays["metrics/reset_policy_state_max_abs"][index] = policy_state_delta
            if policy_state_delta >= 1e-6:
                raise RuntimeError(
                    f"Reset observation mismatch at replan {index}: max={render_max} "
                    f"normalized_mae={render_mae_normalized} p99={render_p99} "
                    f"policy_state={policy_state_delta}"
                )
            for action in open_corrupted[index, :REPLAN_STEPS]:
                reset_observation, _, _, _ = reset_env.step(np.asarray(action).tolist())
            reset_pose = current_pose(reset_observation, object_names=object_names)
            next_reference_pose = arrays_to_pose(reference_arrays, index + 1)
            drift = pose_drift(reset_pose, next_reference_pose)
            reset_policy_obs = policy_observation(reset_observation, prompt)
            reset_response = client.infer(
                reset_policy_obs,
                np.asarray(reference_arrays["flow_noise"][index + 1], dtype=np.float32),
                variants=("fp",),
                monitor_qre=False,
            )
            reset_fp = np.asarray(reset_response["actions"]["fp"], dtype=np.float32)
            arrays["actions/reset_fp_shadow"][index] = reset_fp
            arrays["metrics/reset_feedback"][index] = normalized_action_rms(
                reset_fp, reference_actions[index + 1]
            )
            for key, value in drift.items():
                reset_key = f"metrics/reset_{key}"
                if reset_key in arrays:
                    arrays[reset_key][index] = value
    finally:
        reset_env.close()

    attrs = {
        "kind": "paired_branch",
        "source": source,
        "condition": condition,
        "reference_file": str(reference_file),
        "task_suite": suite_name,
        "task_id": task_id,
        "init_index": init_index,
        "policy_seed": policy_seed,
        "env_seed": env_seed,
        "prompt": prompt,
        "sigma": sigma,
        "rho": rho,
        "perturb_seed": perturb_seed,
        "replay_error_file": str(replay_error_file) if replay_error_file else "",
        "replay_mode": replay_mode if source == "replay" else "",
        "replay_target_rms": replay_rms if source == "replay" else 0.0,
        "closed_truncated_at_reference_horizon": bool(source == "replay"),
        "reference_success": bool(reference_attrs["success"]),
        "reference_success_step": int(reference_attrs["success_step"]),
        "closed_success": closed_success,
        "closed_success_step": closed_success_step,
        "matched_replans": int(np.sum(arrays["metric_valid"])),
        "reference_replans": metric_count,
        "qre_available": bool(source == "quantization"),
        "qre_scope": str(client.metadata.get("qre_scope", "none")),
        "flow_path_available": bool(
            source == "quantization" and client.metadata.get("flow_path_monitor", False)
        ),
        "reset_fp_shadow": bool(collect_reset_counterfactual),
    }
    strings = {"pose/object_names": object_names}
    save_episode(destination, attrs, arrays, strings)
    return attrs


def _write_summary(root: Path, summary: Mapping[str, object]) -> None:
    path = root / "manifests" / "collection_summary.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(dict(summary), sort_keys=True) + "\n")


def run_reference(args: argparse.Namespace) -> None:
    suite = make_suite(args.suite)
    task_ids = parse_int_set(args.task_ids)
    with DeterministicPolicyClient(args.host, args.port) as client:
        for task_id in task_ids:
            initial_states = suite.get_task_init_states(task_id)
            indices = selected_indices(
                args.suite, task_id, args.init_selection, args.init_indices
            )
            for init_index in indices:
                if init_index >= len(initial_states):
                    raise IndexError(f"Invalid init index {init_index} for task {task_id}")
                destination = reference_path(
                    args.output_root,
                    args.backend_label,
                    args.suite,
                    task_id,
                    init_index,
                    args.policy_seed,
                )
                if episode_complete(destination) and not args.overwrite:
                    LOGGER.info("Skipping complete reference %s", destination)
                    continue
                LOGGER.info("Collecting reference task=%d init=%d", task_id, init_index)
                summary = collect_reference_episode(
                    client,
                    args.suite,
                    task_id,
                    init_index,
                    args.policy_seed,
                    args.env_seed,
                    args.backend_label,
                    destination,
                )
                summary = dict(summary, file=str(destination))
                _write_summary(args.output_root, summary)
                LOGGER.info("Reference success=%s file=%s", summary["success"], destination)


def run_branch(args: argparse.Namespace) -> None:
    task_ids = parse_int_set(args.task_ids)
    source = args.source
    if source == "injection":
        condition = f"sigma_{args.sigma:g}_rho_{args.rho:g}"
        replicate_seeds = parse_int_set(args.perturb_seeds)
    elif source == "quantization":
        condition = args.quant_variant
        replicate_seeds = [0]
    else:
        condition = (
            f"{args.replay_variant}_raw"
            if args.replay_mode == "raw"
            else f"{args.replay_variant}_equalized_r{args.replay_rms:g}"
        )
        replicate_seeds = [0]
    with DeterministicPolicyClient(args.host, args.port) as client:
        for task_id in task_ids:
            indices = selected_indices(
                args.suite, task_id, args.init_selection, args.init_indices
            )
            for init_index in indices:
                reference = reference_path(
                    args.output_root,
                    args.backend_label,
                    args.suite,
                    task_id,
                    init_index,
                    args.policy_seed,
                )
                if not episode_complete(reference):
                    raise FileNotFoundError(f"Missing complete reference: {reference}")
                ref_attrs, _ = load_episode(reference)
                if not bool(ref_attrs["success"]) and args.successful_references_only:
                    LOGGER.info("Skipping failed FP reference %s", reference)
                    continue
                for replicate_seed in replicate_seeds:
                    destination = branch_path(
                        args.output_root,
                        source,
                        args.suite,
                        task_id,
                        init_index,
                        condition,
                        replicate_seed,
                    )
                    if episode_complete(destination) and not args.overwrite:
                        LOGGER.info("Skipping complete branch %s", destination)
                        continue
                    LOGGER.info(
                        "Collecting %s task=%d init=%d condition=%s replicate=%d",
                        source,
                        task_id,
                        init_index,
                        condition,
                        replicate_seed,
                    )
                    summary = collect_branch_episode(
                        client,
                        reference,
                        destination,
                        source=source,
                        condition=condition,
                        sigma=args.sigma,
                        rho=args.rho,
                        perturb_seed=replicate_seed,
                        replay_error_file=(
                            branch_path(
                                args.output_root,
                                "quantization",
                                args.suite,
                                task_id,
                                init_index,
                                args.replay_variant,
                                0,
                            )
                            if source == "replay"
                            else None
                        ),
                        replay_mode=args.replay_mode,
                        replay_rms=args.replay_rms,
                        collect_reset_counterfactual=not args.skip_reset_counterfactual,
                    )
                    summary = dict(summary, file=str(destination))
                    _write_summary(args.output_root, summary)
                    LOGGER.info(
                        "Closed success=%s matched=%d file=%s",
                        summary["closed_success"],
                        summary["matched_replans"],
                        destination,
                    )


def shared_parser(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--suite", required=True, choices=tuple(MAX_STEPS))
    parser.add_argument("--task-ids", default="0-9")
    parser.add_argument(
        "--init-selection",
        default="pilot",
        choices=(
            "pilot",
            "calibration",
            "validation",
            "test",
            "development",
            "conformal",
            "qcr_test",
            "all",
        ),
    )
    parser.add_argument("--init-indices", default="")
    parser.add_argument("--policy-seed", type=int, default=0)
    parser.add_argument("--env-seed", type=int, default=DEFAULT_ENV_SEED)
    parser.add_argument("--backend-label", default="jax_fp")
    parser.add_argument("--output-root", type=Path, default=RUN_ROOT)
    parser.add_argument("--overwrite", action="store_true")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    reference = subparsers.add_parser("reference")
    shared_parser(reference)

    branch = subparsers.add_parser("branch")
    shared_parser(branch)
    branch.add_argument("--source", required=True, choices=("injection", "quantization", "replay"))
    branch.add_argument("--sigma", type=float, default=0.0)
    branch.add_argument("--rho", type=float, default=0.0)
    branch.add_argument("--perturb-seeds", default="0")
    branch.add_argument("--quant-variant", default="w4a8")
    branch.add_argument("--replay-variant", default="w4a4")
    branch.add_argument("--replay-mode", choices=("raw", "equalized"), default="raw")
    branch.add_argument("--replay-rms", type=float, default=0.0)
    branch.add_argument(
        "--skip-reset-counterfactual",
        action="store_true",
        help="Skip the expensive reset-after-chunk diagnostic when only the closed trajectory is needed.",
    )
    branch.add_argument("--successful-references-only", action="store_true", default=True)
    branch.add_argument(
        "--include-failed-references", dest="successful_references_only", action="store_false"
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args()
    args.output_root = args.output_root.resolve()
    if args.command == "reference":
        run_reference(args)
    else:
        run_branch(args)


if __name__ == "__main__":
    main()
