from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from analysis1.constants import (
    DEFAULT_ENV_SEED,
    MAX_STEPS,
    NUM_WAIT_STEPS,
    REPLAN_STEPS,
    flow_noise,
)
from analysis1.libero_env import (
    LIBERO_DUMMY_ACTION,
    make_environment,
    make_suite,
    official_policy_observation,
    policy_observation,
    raw_policy_observation,
)
from analysis1.protocol import DeterministicPolicyClient
from analysis1.storage import episode_complete, save_episode
from analysis2.runtime_budget_selector import (
    DirectionalDebtBudgetController,
    DirectionalPhaseLatchedGripperProbeController,
    DirectionalRecoveryCertifiedProbeController,
    FlowPhasePrecisionController,
    GRIPPER_ANCHORED_FRACTION,
    GripperAnchoredTransitionController,
    KINEMATIC_ANGULAR_ACCELERATION_THRESHOLD,
    KINEMATIC_ROTATION_REVISION_THRESHOLD,
    KINEMATIC_TRANSLATION_DEFICIT_THRESHOLD,
    KINEMATIC_TRANSLATION_REVISION_THRESHOLD,
    KinematicBudgetController,
    OneShotGripperProbeController,
    PlanEncodedBudgetController,
    PhaseLatchedGripperProbeController,
    P8_RECOVERY_REVISION_THRESHOLD,
    P8_ROTATION_RECOVERY_THRESHOLD,
    P8_TRANSLATION_RECOVERY_THRESHOLD,
    QUANTVLA_ROTATION_DEBT_RMS_THRESHOLD,
    PrecisionTransitionConfig,
    PrecisionTransitionController,
    RateMatchedPlanEncodedController,
    RateMatchedPeriodicTransitionController,
    RecoveryCertifiedProbeController,
    RuntimeAwareKinematicController,
    SignedLowBitRecoveryProbeController,
    gripper_phase_precision,
)
from dyq_method.controller import (
    DyQController,
    DyQControllerConfig,
    load_controller_config,
)
from runtime.presentation import parse_plans, schedule_name, selector_name, validate_run_label


def parse_ids(value: str, upper: int) -> tuple[int, ...]:
    if value.strip().lower() == "all":
        return tuple(range(upper))
    result = tuple(int(item) for item in value.split(","))
    if not result or any(item < 0 or item >= upper for item in result):
        raise ValueError(f"IDs must be in [0,{upper}), got {result}")
    return result


def destination(
    root: Path,
    suite: str,
    task_id: int,
    init_index: int,
    plans: tuple[tuple[int, int], ...],
    selector: str = "fixed",
    run_label: str | None = None,
) -> Path:
    return (
        root
        / "episodes"
        / suite
        / f"task_{task_id:02d}"
        / f"init_{init_index:02d}_{selector_name(plans, selector, run_label)}.h5"
    )


def request_sha256(request: dict[str, object]) -> str:
    """Hash exactly the policy-visible tensors and prompt."""
    digest = hashlib.sha256()
    digest.update(np.asarray(request["observation/image"]).tobytes())
    digest.update(np.asarray(request["observation/wrist_image"]).tobytes())
    digest.update(np.asarray(request["observation/state"]).tobytes())
    digest.update(str(request["prompt"]).encode("utf-8"))
    return digest.hexdigest()


def load_frozen_first_request(
    root: Path, suite_name: str, task_id: int, init_index: int
) -> dict[str, object]:
    path = (
        root
        / suite_name
        / f"task_{task_id:02d}"
        / f"init_{init_index:02d}.npz"
    )
    if not path.is_file():
        raise FileNotFoundError(f"missing frozen first request: {path}")
    with np.load(path, allow_pickle=False) as payload:
        request = {
            "observation/image": np.asarray(payload["image"]).copy(),
            "observation/wrist_image": np.asarray(payload["wrist_image"]).copy(),
            "observation/state": np.asarray(payload["state"]).copy(),
            "prompt": str(np.asarray(payload["prompt"]).item()),
        }
        expected = str(np.asarray(payload["sha256"]).item())
    actual = request_sha256(request)
    if actual != expected:
        raise RuntimeError(
            f"frozen first request digest mismatch for {path}: "
            f"expected {expected}, got {actual}"
        )
    return request


def collect_episode(
    client: DeterministicPolicyClient,
    suite_name: str,
    suite,
    task_id: int,
    init_index: int,
    plans: tuple[tuple[int, int], ...],
    output: Path,
    selector: str = "fixed",
    server_side_image_preprocess: bool = False,
    transition_config: PrecisionTransitionConfig | None = None,
    recovery_max_probes: int | None = None,
    dyq_config: DyQControllerConfig | None = None,
    runtime_aware_config: DyQControllerConfig | None = None,
    model_inference_only: bool = False,
    runtime_aware_budget_scale: float = 1.0,
    runtime_aware_debt_threshold: float = QUANTVLA_ROTATION_DEBT_RMS_THRESHOLD,
    runtime_aware_transition_correction: bool = False,
    runtime_aware_transition_correction_beta: float = 1.0,
    runtime_aware_directional_gain: bool = False,
    runtime_aware_directional_gain_min_observations: int = 4,
    runtime_aware_local_rotation_correction: bool = False,
    runtime_aware_translation_gain_retention: float = 1.0,
    runtime_aware_reset_translation_gain_on_release: bool = False,
    compact_eval_output: bool = False,
    frozen_first_request_root: Path | None = None,
    run_label: str | None = None,
) -> dict[str, object]:
    if run_label is not None:
        validate_run_label(run_label)
    if output.exists():
        if episode_complete(output):
            return {"status": "complete", "file": str(output)}
        raise FileExistsError(f"Refusing to overwrite incomplete output: {output}")

    task = suite.get_task(task_id)
    initial_state = np.asarray(
        suite.get_task_init_states(task_id)[init_index], dtype=np.float64
    )
    env = make_environment(task, DEFAULT_ENV_SEED)
    env.reset()
    observation = env.set_init_state(initial_state)
    for _ in range(NUM_WAIT_STEPS):
        observation, _, _, _ = env.step(LIBERO_DUMMY_ACTION.tolist())
    frozen_first_request = (
        load_frozen_first_request(
            frozen_first_request_root, suite_name, task_id, init_index
        )
        if frozen_first_request_root is not None
        else None
    )
    # Register only after a real render/readback.  Creating the EGL object does
    # not immediately publish the client in nvidia-smi's compute-process table.
    # The container PID is also not necessarily the driver-visible PID.
    client.register_benchmark_client(egl_ready=True)

    client_request_ms = []
    transport_ms = []
    env_step_ms = []
    server_total_ms = []
    input_transform_ms = []
    input_transform_host_ms = []
    input_tensor_upload_ms = []
    prefix_gpu_ms = []
    flow_gpu_ms = []
    output_transform_ms = []
    prefix_bits = []
    flow_bits = []
    control_steps = []
    input_hashes = []
    executed_action_hashes = []
    gpu_audit_clean = []
    policy_images = []
    policy_wrist_images = []
    policy_states = []
    flow_noises = []
    runtime_actions = []
    raw_runtime_actions = []
    normalized_actions = []
    rotation_residual_proxies = []
    selector_scores = []
    selector_transition = []
    rotation_probes = []
    injected_rotation_probes = []
    rotation_debts = []
    motion_translation_risks = []
    motion_rotation_risks = []
    rotation_debt_rms = []
    plan_violation_p2f4 = []
    plan_violation_p2f8 = []
    plan_violation_p4f4 = []
    plan_violation_p4f8 = []
    plan_violation_p8f4 = []
    plan_violation_p8f8 = []
    signed_repayment_work = []
    repayment_supported = []
    rotation_doses = []
    rotation_capacities = []
    local_correction_doses = []
    local_rotation_works = []
    local_rotation_gates = []
    local_rotation_doses = []
    recovery_revisions = []
    recovery_translation_revisions = []
    recovery_rotation_revisions = []
    recovery_parallel_gains = []
    recovery_translation_parallel_gains = []
    recovery_rotation_parallel_gains = []
    recovery_response_observed = []
    recovery_frozen_high = []
    recovery_certified = []
    probe_counts = []
    phase_ids = []
    phase_spent = []
    direction_translation_debts = []
    direction_rotation_debts = []
    phase_probe_counts = []
    previous_actions: np.ndarray | None = None
    previous_gripper_opening: float | None = None
    success = False
    success_step = -1
    control_step = 0
    replan = 0
    transition_controller = (
        PrecisionTransitionController(transition_config)
        if selector == "precision_transition" and transition_config is not None
        else None
    )
    if selector == "precision_transition" and transition_controller is None:
        raise ValueError("precision_transition selector requires a controller config")
    gripper_anchored_controller = (
        (
            DirectionalPhaseLatchedGripperProbeController(
                max_probes=recovery_max_probes
            )
            if selector == "directional_phase_latched_probe"
            else DirectionalDebtBudgetController(
                max_probes=recovery_max_probes
            )
            if selector == "directional_debt_budget"
            else RateMatchedPeriodicTransitionController()
            if selector == "rate_matched_periodic"
            else PhaseLatchedGripperProbeController(max_probes=recovery_max_probes)
            if selector == "phase_latched_probe"
            else (
                DirectionalRecoveryCertifiedProbeController(
                    max_probes=recovery_max_probes
                )
                if selector == "directional_recovery_probe"
                else RecoveryCertifiedProbeController(
                    max_probes=recovery_max_probes
                )
            )
            if selector in (
                "recovery_certified_probe",
                "directional_recovery_probe",
            )
            else (
                OneShotGripperProbeController()
                if selector == "gripper_one_shot_probe"
                else SignedLowBitRecoveryProbeController()
                if selector == "signed_lowbit_probe"
                else GripperAnchoredTransitionController()
            )
        )
        if selector in (
            "gripper_anchored_transition",
            "gripper_one_shot_probe",
            "recovery_certified_probe",
            "directional_recovery_probe",
            "phase_latched_probe",
            "directional_phase_latched_probe",
            "directional_debt_budget",
            "rate_matched_periodic",
            "signed_lowbit_probe",
        )
        else None
    )
    flow_phase_controller = (
        FlowPhasePrecisionController(
            a4_when_anchored=(selector == "flow_a4_anchored")
        )
        if selector in ("flow_a4_free", "flow_a4_anchored")
        else None
    )
    kinematic_budget_controller = (
        KinematicBudgetController(
            use_revision_certificate=(selector == "kinematic_budget"),
            correct_f8_to_f4_transition=(
                selector == "kinematic_compensated"
            ),
            low_plan=min(plans, key=lambda value: (sum(value), value)),
            high_plan=max(plans, key=lambda value: (sum(value), value)),
        )
        if selector in (
            "kinematic_budget",
            "kinematic_motion_only",
            "kinematic_compensated",
        )
        else None
    )
    runtime_aware_controller = (
        RuntimeAwareKinematicController(
            motion_budget_scale=runtime_aware_budget_scale,
            debt_rms_threshold=runtime_aware_debt_threshold,
            plan_profiles=(
                None
                if runtime_aware_config is None
                else runtime_aware_config.profiles
            ),
            reference_plan=(
                (8, 4)
                if runtime_aware_config is None
                else runtime_aware_config.reference_plan
            ),
            correct_f8_to_f4_transition=runtime_aware_transition_correction,
            transition_correction_beta=runtime_aware_transition_correction_beta,
            direction_conditioned_translation_gain=(
                runtime_aware_directional_gain
            ),
            direction_gain_min_observations=(
                runtime_aware_directional_gain_min_observations
            ),
            local_rotation_correction=(
                runtime_aware_local_rotation_correction
            ),
            translation_gain_retention=(
                runtime_aware_translation_gain_retention
            ),
            reset_translation_gain_on_release=(
                runtime_aware_reset_translation_gain_on_release
            ),
        )
        if selector == "dyq_runtime_aware"
        else None
    )
    plan_encoded_controller = (
        RateMatchedPlanEncodedController()
        if selector == "plan_encoded_rate_matched"
        else PlanEncodedBudgetController(
            correct_failed_rotation=(selector == "plan_encoded_corrected")
        )
        if selector in ("plan_encoded_budget", "plan_encoded_corrected")
        else None
    )
    dyq_controller = (
        DyQController(dyq_config)
        if selector == "dyq_clean" and dyq_config is not None
        else None
    )
    if selector == "dyq_clean" and dyq_controller is None:
        raise ValueError("dyq_clean selector requires a frozen controller profile")
    episode_started = time.perf_counter_ns()
    try:
        while control_step < MAX_STEPS[suite_name]:
            observation_ready = time.perf_counter_ns()
            request = (
                official_policy_observation(observation, task.language)
                if model_inference_only
                else raw_policy_observation(observation, task.language)
                if server_side_image_preprocess
                else policy_observation(observation, task.language)
            )
            if replan == 0 and frozen_first_request is not None:
                request = {
                    key: value.copy() if isinstance(value, np.ndarray) else value
                    for key, value in frozen_first_request.items()
                }
            if str(request["prompt"]) != str(task.language):
                raise RuntimeError("frozen request prompt does not match task")
            current_gripper_opening = float(
                np.asarray(request["observation/state"], dtype=np.float32)[-2]
                - np.asarray(request["observation/state"], dtype=np.float32)[-1]
            )
            selector_score = float("nan")
            if selector == "fixed":
                prefix, flow = plans[replan % len(plans)]
            elif selector == "gripper_phase":
                (prefix, flow), selector_score = gripper_phase_precision(
                    previous_actions,
                    previous_gripper_opening,
                    current_gripper_opening,
                )
            elif selector == "precision_transition":
                assert transition_controller is not None
                (prefix, flow), selector_score = (
                    transition_controller.select_before_forward()
                )
            elif selector in (
                "gripper_anchored_transition",
                "gripper_one_shot_probe",
                "recovery_certified_probe",
                "directional_recovery_probe",
                "phase_latched_probe",
                "directional_phase_latched_probe",
                "directional_debt_budget",
                "rate_matched_periodic",
                "signed_lowbit_probe",
            ):
                assert gripper_anchored_controller is not None
                (prefix, flow), selector_score = (
                    gripper_anchored_controller.select_before_forward(
                        current_gripper_opening
                    )
                )
            elif selector in ("flow_a4_free", "flow_a4_anchored"):
                assert flow_phase_controller is not None
                (prefix, flow), selector_score = (
                    flow_phase_controller.select_before_forward(
                        current_gripper_opening
                    )
                )
            elif selector in (
                "kinematic_budget",
                "kinematic_motion_only",
                "kinematic_compensated",
            ):
                assert kinematic_budget_controller is not None
                (prefix, flow), selector_score = (
                    kinematic_budget_controller.select_before_forward(
                        np.asarray(request["observation/state"], dtype=np.float32)
                    )
                )
            elif selector == "dyq_runtime_aware":
                assert runtime_aware_controller is not None
                (prefix, flow), selector_score = (
                    runtime_aware_controller.select_before_forward(
                        np.asarray(request["observation/state"], dtype=np.float32)
                    )
                )
            elif selector in (
                "plan_encoded_budget",
                "plan_encoded_corrected",
                "plan_encoded_rate_matched",
            ):
                assert plan_encoded_controller is not None
                (prefix, flow), selector_score = (
                    plan_encoded_controller.select_before_forward()
                )
            elif selector == "dyq_clean":
                assert dyq_controller is not None
                (prefix, flow), selector_score = dyq_controller.select_before_forward(
                    np.asarray(request["observation/state"], dtype=np.float32)
                )
            else:
                raise ValueError(f"Unsupported runtime selector: {selector}")
            noise = flow_noise(suite_name, task_id, init_index, replan, 0)
            transport_started = time.perf_counter_ns()
            response = client.infer(
                request,
                noise,
                variants=("runtime",),
                monitor_qre=False,
                prefix_bits=prefix,
                flow_bits=flow,
            )
            response_finished = time.perf_counter_ns()
            raw_actions = np.asarray(
                response["actions"]["runtime"], dtype=np.float32
            )
            normalized = np.asarray(
                response["normalized_actions"]["runtime"], dtype=np.float32
            )
            rotation_residual_proxy = np.asarray(
                response.get("rotation_residual", np.zeros(3, dtype=np.float32)),
                dtype=np.float32,
            )
            if raw_actions.shape != (10, 7) or not np.isfinite(raw_actions).all():
                raise RuntimeError(f"Invalid runtime actions: {raw_actions.shape}")
            if normalized.shape != (10, 32) or not np.isfinite(normalized).all():
                raise RuntimeError(f"Invalid normalized runtime actions: {normalized.shape}")
            if (
                rotation_residual_proxy.shape != (3,)
                or not np.isfinite(rotation_residual_proxy).all()
            ):
                raise RuntimeError(
                    "Invalid rotation residual proxy: "
                    f"{rotation_residual_proxy.shape}"
                )
            timing = {
                key: float(value)
                for key, value in response["runtime_timing_ms"].items()
            }
            combined_server_total_ms = float(response["server_total_ms"])
            audit_clean = bool(response["gpu_audit"]["clean"])
            if not audit_clean:
                raise RuntimeError(f"GPU audit failed: {response['gpu_audit']}")

            # The rotation budget is observable only after the current action
            # chunk exists.  For the plan-encoded selector, a failed signed
            # certificate retries the *same* request and flow noise at P8F8
            # before any P8F4 action reaches the environment.  Both forwards
            # are charged to the request latency.  This is an operational
            # utility pilot; prefix-cache reuse is a later systems optimization.
            if (
                plan_encoded_controller is not None
                and (prefix, flow) == PlanEncodedBudgetController.LOW_PLAN
            ):
                accepted, _ = plan_encoded_controller.assess_low_result(
                    raw_actions, rotation_residual_proxy
                )
                if not accepted and selector == "plan_encoded_budget":
                    retry_response = client.infer(
                        request,
                        noise,
                        variants=("runtime",),
                        monitor_qre=False,
                        prefix_bits=PlanEncodedBudgetController.HIGH_PLAN[0],
                        flow_bits=PlanEncodedBudgetController.HIGH_PLAN[1],
                    )
                    response_finished = time.perf_counter_ns()
                    if not bool(retry_response["gpu_audit"]["clean"]):
                        raise RuntimeError(
                            "GPU audit failed on high retry: "
                            f"{retry_response['gpu_audit']}"
                        )
                    retry_timing = retry_response["runtime_timing_ms"]
                    for key, value in retry_timing.items():
                        timing[key] = timing.get(key, 0.0) + float(value)
                    combined_server_total_ms += float(
                        retry_response["server_total_ms"]
                    )
                    response = retry_response
                    prefix, flow = PlanEncodedBudgetController.HIGH_PLAN
                    raw_actions = np.asarray(
                        response["actions"]["runtime"], dtype=np.float32
                    )
                    normalized = np.asarray(
                        response["normalized_actions"]["runtime"],
                        dtype=np.float32,
                    )
                    rotation_residual_proxy = np.asarray(
                        response.get(
                            "rotation_residual",
                            np.zeros(3, dtype=np.float32),
                        ),
                        dtype=np.float32,
                    )
                    if (
                        raw_actions.shape != (10, 7)
                        or not np.isfinite(raw_actions).all()
                        or normalized.shape != (10, 32)
                        or not np.isfinite(normalized).all()
                        or rotation_residual_proxy.shape != (3,)
                        or not np.isfinite(rotation_residual_proxy).all()
                    ):
                        raise RuntimeError("invalid P8F8 retry response")

            active_controller = (
                transition_controller
                if transition_controller is not None
                else gripper_anchored_controller
                if gripper_anchored_controller is not None
                else flow_phase_controller
                if flow_phase_controller is not None
                else kinematic_budget_controller
                if kinematic_budget_controller is not None
                else runtime_aware_controller
                if runtime_aware_controller is not None
                else dyq_controller
                if dyq_controller is not None
                else plan_encoded_controller
            )
            if active_controller is not None:
                if runtime_aware_controller is not None:
                    actions, controller_diagnostics = (
                        runtime_aware_controller.observe_after_forward(
                            (prefix, flow),
                            raw_actions,
                            rotation_residual_proxy,
                        )
                    )
                else:
                    actions, controller_diagnostics = (
                        active_controller.observe_after_forward(
                            (prefix, flow), raw_actions
                        )
                    )
                if np.isfinite(float(controller_diagnostics["risk"])):
                    selector_score = float(controller_diagnostics["risk"])
            else:
                actions = raw_actions
                controller_diagnostics = {
                    "transition": False,
                    "rotation_probe": np.zeros(3, dtype=np.float64),
                    "rotation_debt": np.zeros(3, dtype=np.float64),
                    "rotation_dose": 0.0,
                    "rotation_capacity": float("nan"),
                    "local_correction_dose": 0.0,
                }

            client_request_ms.append((response_finished - observation_ready) / 1e6)
            transport_ms.append((response_finished - transport_started) / 1e6)
            # The immutable episode already stores every request tensor.  Keep
            # its integrity digest for offline audits, but compute it after the
            # response so instrumentation is not charged to the online
            # observation-to-action critical path.
            server_total_ms.append(float(combined_server_total_ms))
            input_transform_ms.append(float(timing["input_transform_ms"]))
            input_transform_host_ms.append(
                float(timing.get("input_transform_host_ms", np.nan))
            )
            input_tensor_upload_ms.append(
                float(timing.get("input_tensor_upload_ms", np.nan))
            )
            prefix_gpu_ms.append(float(timing["prefix_gpu_ms"]))
            flow_gpu_ms.append(float(timing["flow_gpu_ms"]))
            output_transform_ms.append(float(timing["output_transform_ms"]))
            prefix_bits.append(prefix)
            flow_bits.append(flow)
            control_steps.append(control_step)
            input_hashes.append(request_sha256(request))
            executed_action_hashes.append(
                hashlib.sha256(
                    np.asarray(actions, dtype=np.float32).tobytes()
                ).hexdigest()
            )
            gpu_audit_clean.append(audit_clean)
            if not compact_eval_output:
                policy_images.append(
                    np.asarray(request["observation/image"], dtype=np.uint8)
                )
                policy_wrist_images.append(
                    np.asarray(request["observation/wrist_image"], dtype=np.uint8)
                )
                policy_states.append(
                    np.asarray(request["observation/state"], dtype=np.float32)
                )
                flow_noises.append(noise)
                runtime_actions.append(actions)
                raw_runtime_actions.append(raw_actions)
                normalized_actions.append(normalized)
                rotation_residual_proxies.append(rotation_residual_proxy)
            selector_scores.append(selector_score)
            selector_transition.append(bool(controller_diagnostics["transition"]))
            rotation_probes.append(controller_diagnostics["rotation_probe"])
            injected_rotation_probes.append(
                controller_diagnostics.get(
                    "injected_rotation_probe", np.zeros(3, dtype=np.float64)
                )
            )
            rotation_debts.append(controller_diagnostics["rotation_debt"])
            motion_translation_risks.append(
                float(controller_diagnostics.get("translation_risk", np.nan))
            )
            motion_rotation_risks.append(
                float(controller_diagnostics.get("rotation_risk", np.nan))
            )
            rotation_debt_rms.append(
                float(controller_diagnostics.get("rotation_debt_rms", np.nan))
            )
            plan_violations = controller_diagnostics.get("plan_violation", {})
            plan_violation_p2f4.append(float(plan_violations.get("P2F4", np.nan)))
            plan_violation_p2f8.append(float(plan_violations.get("P2F8", np.nan)))
            plan_violation_p4f4.append(float(plan_violations.get("P4F4", np.nan)))
            plan_violation_p4f8.append(float(plan_violations.get("P4F8", np.nan)))
            plan_violation_p8f4.append(float(plan_violations.get("P8F4", np.nan)))
            plan_violation_p8f8.append(float(plan_violations.get("P8F8", np.nan)))
            signed_repayment_work.append(
                float(controller_diagnostics.get("signed_repayment_work", np.nan))
            )
            repayment_supported.append(
                bool(controller_diagnostics.get("repayment_supported", False))
            )
            rotation_doses.append(controller_diagnostics["rotation_dose"])
            rotation_capacities.append(controller_diagnostics["rotation_capacity"])
            local_correction_doses.append(
                controller_diagnostics["local_correction_dose"]
            )
            local_rotation_works.append(
                float(controller_diagnostics.get("local_rotation_work", np.nan))
            )
            local_rotation_gates.append(
                bool(controller_diagnostics.get("local_rotation_gate", False))
            )
            local_rotation_doses.append(
                float(controller_diagnostics.get("local_rotation_dose", 0.0))
            )
            recovery_revisions.append(
                float(controller_diagnostics.get("recovery_revision", np.nan))
            )
            recovery_translation_revisions.append(
                float(
                    controller_diagnostics.get(
                        "recovery_translation_revision", np.nan
                    )
                )
            )
            recovery_rotation_revisions.append(
                float(
                    controller_diagnostics.get(
                        "recovery_rotation_revision", np.nan
                    )
                )
            )
            recovery_parallel_gains.append(
                float(controller_diagnostics.get("recovery_parallel_gain", np.nan))
            )
            recovery_translation_parallel_gains.append(
                float(
                    controller_diagnostics.get(
                        "recovery_translation_parallel_gain", np.nan
                    )
                )
            )
            recovery_rotation_parallel_gains.append(
                float(
                    controller_diagnostics.get(
                        "recovery_rotation_parallel_gain", np.nan
                    )
                )
            )
            recovery_response_observed.append(
                bool(controller_diagnostics.get("recovery_response_observed", False))
            )
            recovery_frozen_high.append(
                bool(controller_diagnostics.get("frozen_high", False))
            )
            recovery_certified.append(
                bool(controller_diagnostics.get("recovery_certified", False))
            )
            probe_counts.append(int(controller_diagnostics.get("probes", 0)))
            phase_ids.append(int(controller_diagnostics.get("phase_id", -1)))
            phase_spent.append(bool(controller_diagnostics.get("phase_spent", False)))
            direction_translation_debts.append(
                float(controller_diagnostics.get("direction_translation_debt", 0.0))
            )
            direction_rotation_debts.append(
                float(controller_diagnostics.get("direction_rotation_debt", 0.0))
            )
            phase_probe_counts.append(
                int(controller_diagnostics.get("phase_probes", 0))
            )
            previous_actions = actions.copy()
            previous_gripper_opening = current_gripper_opening

            step_started = time.perf_counter_ns()
            done = False
            executed = 0
            remaining = MAX_STEPS[suite_name] - control_step
            for action in actions[: min(REPLAN_STEPS, remaining)]:
                observation, _, done, _ = env.step(action.tolist())
                executed += 1
                if done:
                    break
            step_finished = time.perf_counter_ns()
            env_step_ms.append((step_finished - step_started) / 1e6)
            control_step += executed
            replan += 1
            if done:
                success = True
                success_step = control_step
                break
    finally:
        env.close()
    episode_wall_ms = (time.perf_counter_ns() - episode_started) / 1e6

    episode_arrays = {
            "timing/client_request_ms": np.asarray(client_request_ms, dtype=np.float64),
            "timing/transport_ms": np.asarray(transport_ms, dtype=np.float64),
            "timing/server_total_ms": np.asarray(server_total_ms, dtype=np.float64),
            "timing/input_transform_ms": np.asarray(input_transform_ms, dtype=np.float64),
            "timing/input_transform_host_ms": np.asarray(
                input_transform_host_ms, dtype=np.float64
            ),
            "timing/input_tensor_upload_ms": np.asarray(
                input_tensor_upload_ms, dtype=np.float64
            ),
            "timing/prefix_gpu_ms": np.asarray(prefix_gpu_ms, dtype=np.float64),
            "timing/flow_gpu_ms": np.asarray(flow_gpu_ms, dtype=np.float64),
            "timing/output_transform_ms": np.asarray(output_transform_ms, dtype=np.float64),
            "timing/env_step_ms": np.asarray(env_step_ms, dtype=np.float64),
            "schedule/prefix_bits": np.asarray(prefix_bits, dtype=np.int8),
            "schedule/flow_bits": np.asarray(flow_bits, dtype=np.int8),
            "schedule/selector_score": np.asarray(
                selector_scores, dtype=np.float64
            ),
            "schedule/precision_transition": np.asarray(
                selector_transition, dtype=np.bool_
            ),
            "control_step": np.asarray(control_steps, dtype=np.int32),
            "audit/gpu_clean": np.asarray(gpu_audit_clean, dtype=np.bool_),
            "controller/rotation_probe": np.asarray(
                rotation_probes, dtype=np.float64
            ),
            "controller/injected_rotation_probe": np.asarray(
                injected_rotation_probes, dtype=np.float64
            ),
            "controller/rotation_debt": np.asarray(
                rotation_debts, dtype=np.float64
            ),
            "controller/motion_translation_risk": np.asarray(
                motion_translation_risks, dtype=np.float64
            ),
            "controller/motion_rotation_risk": np.asarray(
                motion_rotation_risks, dtype=np.float64
            ),
            "controller/rotation_debt_rms": np.asarray(
                rotation_debt_rms, dtype=np.float64
            ),
            "controller/plan_violation_p2f4": np.asarray(
                plan_violation_p2f4, dtype=np.float64
            ),
            "controller/plan_violation_p2f8": np.asarray(
                plan_violation_p2f8, dtype=np.float64
            ),
            "controller/plan_violation_p4f4": np.asarray(
                plan_violation_p4f4, dtype=np.float64
            ),
            "controller/plan_violation_p4f8": np.asarray(
                plan_violation_p4f8, dtype=np.float64
            ),
            "controller/plan_violation_p8f4": np.asarray(
                plan_violation_p8f4, dtype=np.float64
            ),
            "controller/plan_violation_p8f8": np.asarray(
                plan_violation_p8f8, dtype=np.float64
            ),
            "controller/signed_repayment_work": np.asarray(
                signed_repayment_work, dtype=np.float64
            ),
            "controller/repayment_supported": np.asarray(
                repayment_supported, dtype=np.bool_
            ),
            "controller/rotation_dose": np.asarray(
                rotation_doses, dtype=np.float64
            ),
            "controller/rotation_capacity": np.asarray(
                rotation_capacities, dtype=np.float64
            ),
            "controller/local_correction_dose": np.asarray(
                local_correction_doses, dtype=np.float64
            ),
            "controller/local_rotation_work": np.asarray(
                local_rotation_works, dtype=np.float64
            ),
            "controller/local_rotation_gate": np.asarray(
                local_rotation_gates, dtype=np.bool_
            ),
            "controller/local_rotation_dose": np.asarray(
                local_rotation_doses, dtype=np.float64
            ),
            "controller/recovery_revision": np.asarray(
                recovery_revisions, dtype=np.float64
            ),
            "controller/recovery_translation_revision": np.asarray(
                recovery_translation_revisions, dtype=np.float64
            ),
            "controller/recovery_rotation_revision": np.asarray(
                recovery_rotation_revisions, dtype=np.float64
            ),
            "controller/recovery_parallel_gain": np.asarray(
                recovery_parallel_gains, dtype=np.float64
            ),
            "controller/recovery_translation_parallel_gain": np.asarray(
                recovery_translation_parallel_gains, dtype=np.float64
            ),
            "controller/recovery_rotation_parallel_gain": np.asarray(
                recovery_rotation_parallel_gains, dtype=np.float64
            ),
            "controller/recovery_response_observed": np.asarray(
                recovery_response_observed, dtype=np.bool_
            ),
            "controller/recovery_frozen_high": np.asarray(
                recovery_frozen_high, dtype=np.bool_
            ),
            "controller/recovery_certified": np.asarray(
                recovery_certified, dtype=np.bool_
            ),
            "controller/probe_count": np.asarray(
                probe_counts, dtype=np.int32
            ),
            "controller/phase_id": np.asarray(phase_ids, dtype=np.int32),
            "controller/phase_spent": np.asarray(phase_spent, dtype=np.bool_),
            "controller/direction_translation_debt": np.asarray(
                direction_translation_debts, dtype=np.float64
            ),
            "controller/direction_rotation_debt": np.asarray(
                direction_rotation_debts, dtype=np.float64
            ),
            "controller/phase_probe_count": np.asarray(
                phase_probe_counts, dtype=np.int32
            ),
    }
    if not compact_eval_output:
        episode_arrays.update(
            {
                "policy/image": np.asarray(policy_images, dtype=np.uint8),
                "policy/wrist_image": np.asarray(
                    policy_wrist_images, dtype=np.uint8
                ),
                "policy/state": np.asarray(policy_states, dtype=np.float32),
                "policy/flow_noise": np.asarray(flow_noises, dtype=np.float32),
                "action/runtime": np.asarray(runtime_actions, dtype=np.float32),
                "action/runtime_raw": np.asarray(
                    raw_runtime_actions, dtype=np.float32
                ),
                "action/normalized_runtime": np.asarray(
                    normalized_actions, dtype=np.float32
                ),
                "monitor/rotation_residual_proxy": np.asarray(
                    rotation_residual_proxies, dtype=np.float32
                ),
            }
        )

    save_episode(
        output,
        {
            "kind": "dyq_runtime_real_libero_closed_loop",
            "protocol_version": "dyq-libero-runtime-v1",
            "task_suite": suite_name,
            "task_id": task_id,
            "init_index": init_index,
            "schedule": selector_name(plans, selector, run_label),
            "selector": selector,
            "transition_risk_threshold": (
                float(transition_config.risk_threshold)
                if transition_config is not None
                else float("nan")
            ),
            "transition_max_p4_run": (
                int(transition_config.max_p4_run)
                if transition_config is not None
                else -1
            ),
            "transition_p8_cooldown": (
                int(transition_config.p8_cooldown)
                if transition_config is not None
                else -1
            ),
            "transition_rotation_gamma": (
                float(transition_config.rotation_gamma)
                if transition_config is not None
                else float("nan")
            ),
            "transition_rotation_debt_enabled": bool(
                transition_config is not None
                and transition_config.enable_rotation_debt
            ),
            "transition_rotation_debt_anti": bool(
                transition_config is not None
                and transition_config.anti_rotation_debt
            ),
            "transition_local_correction_enabled": bool(
                transition_config is not None
                and transition_config.enable_local_correction
            ),
            "transition_local_correction_beta": (
                float(transition_config.local_correction_beta)
                if transition_config is not None
                else float("nan")
            ),
            "transition_local_correction_anti": bool(
                transition_config is not None
                and transition_config.anti_local_correction
            ),
            "transition_local_correct_translation": bool(
                transition_config is not None
                and transition_config.local_correct_translation
            ),
            "transition_local_correct_rotation": bool(
                transition_config is not None
                and transition_config.local_correct_rotation
            ),
            "gripper_anchored_fraction": (
                GRIPPER_ANCHORED_FRACTION
                if selector in (
                    "gripper_anchored_transition",
                    "gripper_one_shot_probe",
                    "recovery_certified_probe",
                    "directional_recovery_probe",
                    "phase_latched_probe",
                    "directional_phase_latched_probe",
                    "directional_debt_budget",
                    "flow_a4_free",
                    "flow_a4_anchored",
                )
                else float("nan")
            ),
            "kinematic_translation_deficit_threshold": (
                KINEMATIC_TRANSLATION_DEFICIT_THRESHOLD
                * runtime_aware_budget_scale
                if selector in (
                    "kinematic_budget",
                    "kinematic_compensated",
                    "dyq_runtime_aware",
                )
                else float("nan")
            ),
            "kinematic_angular_acceleration_threshold": (
                KINEMATIC_ANGULAR_ACCELERATION_THRESHOLD
                * runtime_aware_budget_scale
                if selector in (
                    "kinematic_budget",
                    "kinematic_compensated",
                    "dyq_runtime_aware",
                )
                else float("nan")
            ),
            "kinematic_translation_revision_threshold": (
                KINEMATIC_TRANSLATION_REVISION_THRESHOLD
                if selector in ("kinematic_budget", "kinematic_compensated")
                else float("nan")
            ),
            "kinematic_rotation_revision_threshold": (
                KINEMATIC_ROTATION_REVISION_THRESHOLD
                if selector in ("kinematic_budget", "kinematic_compensated")
                else float("nan")
            ),
            "recovery_revision_threshold": (
                P8_RECOVERY_REVISION_THRESHOLD
                if selector == "recovery_certified_probe"
                else float("nan")
            ),
            "recovery_translation_threshold": (
                P8_TRANSLATION_RECOVERY_THRESHOLD
                if selector == "directional_recovery_probe"
                else float("nan")
            ),
            "recovery_rotation_threshold": (
                P8_ROTATION_RECOVERY_THRESHOLD
                if selector == "directional_recovery_probe"
                else float("nan")
            ),
            "recovery_max_probes": (
                -1 if recovery_max_probes is None else int(recovery_max_probes)
            ),
            "success": success,
            "success_step": success_step,
            "control_steps": control_step,
            "num_replans": replan,
            "episode_wall_ms": episode_wall_ms,
            "replan_steps": REPLAN_STEPS,
            "flow_steps": 10,
            "video_recording": False,
            "server_side_image_preprocess": server_side_image_preprocess,
            "model_inference_only": model_inference_only,
            "compact_eval_output": compact_eval_output,
            "server_pid": int(client.metadata["server_pid"]),
            "runtime_aware_budget_scale": (
                float(runtime_aware_budget_scale)
                if selector == "dyq_runtime_aware"
                else float("nan")
            ),
            "runtime_aware_debt_threshold": (
                float(runtime_aware_debt_threshold)
                if selector == "dyq_runtime_aware"
                else float("nan")
            ),
            "runtime_aware_transition_correction": bool(
                selector == "dyq_runtime_aware"
                and runtime_aware_transition_correction
            ),
            "runtime_aware_transition_correction_beta": (
                float(runtime_aware_transition_correction_beta)
                if selector == "dyq_runtime_aware"
                and runtime_aware_transition_correction
                else float("nan")
            ),
            "runtime_aware_directional_gain": bool(
                selector == "dyq_runtime_aware"
                and runtime_aware_directional_gain
            ),
            "runtime_aware_directional_gain_min_observations": (
                int(runtime_aware_directional_gain_min_observations)
                if selector == "dyq_runtime_aware"
                and runtime_aware_directional_gain
                else -1
            ),
            "prompt": str(task.language),
            "frozen_first_request": frozen_first_request is not None,
            "frozen_first_request_sha256": (
                request_sha256(frozen_first_request)
                if frozen_first_request is not None
                else ""
            ),
        },
        episode_arrays,
        {
            "audit/input_sha256": input_hashes,
            "audit/executed_action_sha256": executed_action_hashes,
        },
    )
    return {
        "status": "collected",
        "file": str(output),
        "task_id": task_id,
        "init_index": init_index,
        "schedule": selector_name(plans, selector, run_label),
        "success": success,
        "replans": replan,
        "client_request_p50_ms": float(np.median(client_request_ms)),
        "episode_wall_ms": episode_wall_ms,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8016)
    parser.add_argument("--unix-socket")
    parser.add_argument(
        "--model-inference-only",
        action="store_true",
        help=(
            "use upstream OpenPI LIBERO request construction and reject all "
            "transport/preprocess/postprocess/keepalive optimizations"
        ),
    )
    parser.add_argument("--suite", choices=("libero_spatial", "libero_object", "libero_goal", "libero_10"), default="libero_spatial")
    parser.add_argument("--task-ids", default="all")
    parser.add_argument("--init-indices", default="0")
    parser.add_argument("--plans", default="P4F4")
    parser.add_argument(
        "--run-label", type=validate_run_label,
        help="output name only; does not change precision selection or compensation",
    )
    parser.add_argument(
        "--selector",
        choices=(
            "fixed",
            "gripper_phase",
            "precision_transition",
            "gripper_anchored_transition",
            "gripper_one_shot_probe",
            "recovery_certified_probe",
            "directional_recovery_probe",
            "phase_latched_probe",
            "directional_phase_latched_probe",
            "directional_debt_budget",
            "rate_matched_periodic",
                "signed_lowbit_probe",
                "plan_encoded_budget",
                "plan_encoded_corrected",
                "plan_encoded_rate_matched",
            "flow_a4_free",
            "flow_a4_anchored",
            "kinematic_budget",
            "kinematic_motion_only",
            "kinematic_compensated",
            "dyq_runtime_aware",
            "dyq_clean",
        ),
        default="fixed",
        help=(
            "pre-forward precision selector; gripper_phase uses the frozen "
            "previous-command/current-proprio phase rule over P4F4/P8F8"
        ),
    )
    parser.add_argument("--transition-risk-threshold", type=float, default=-0.223182531090392)
    parser.add_argument(
        "--dyq-profile",
        type=Path,
        default=Path("runs/dyq_method_clean_v1/calibration/profile_v1.json"),
        help="frozen direction-error/latency profile for --selector dyq_clean",
    )
    parser.add_argument(
        "--runtime-aware-budget-scale",
        type=float,
        default=1.0,
        help=(
            "single outcome-blind safety-margin multiplier for both frozen "
            "Analysis-2 motion budgets; only used by dyq_runtime_aware"
        ),
    )
    parser.add_argument(
        "--runtime-aware-debt-threshold",
        type=float,
        default=QUANTVLA_ROTATION_DEBT_RMS_THRESHOLD,
        help=(
            "frozen Analysis-1 rotation-debt RMS trigger; only used by "
            "dyq_runtime_aware"
        ),
    )
    parser.add_argument(
        "--runtime-aware-profile",
        type=Path,
        help=(
            "frozen directional plan profile for multi-precision "
            "dyq_runtime_aware selection"
        ),
    )
    parser.add_argument(
        "--runtime-aware-transition-correction",
        action="store_true",
        help=(
            "at a genuine P8F8-to-P8F4 transition, execute the already cached "
            "high-precision chunk tail instead of the low-precision head; "
            "this adds no model forward"
        ),
    )
    parser.add_argument(
        "--runtime-aware-transition-correction-beta",
        type=float,
        default=1.0,
        help="fraction of the measured high-to-low chunk revision repaid",
    )
    parser.add_argument(
        "--runtime-aware-directional-gain",
        action="store_true",
        help=(
            "condition the existing translation realization baseline on the "
            "dominant Cartesian axis and command sign"
        ),
    )
    parser.add_argument(
        "--runtime-aware-directional-gain-min-observations",
        type=int,
        default=4,
        help=(
            "causal observations required before a direction-specific gain "
            "replaces the original global baseline"
        ),
    )
    parser.add_argument(
        "--runtime-aware-local-rotation-correction",
        action="store_true",
        help=(
            "experimentally repay the frozen half dose of the current A4 "
            "signed rotation proxy only when it reinforces retained debt"
        ),
    )
    parser.add_argument(
        "--runtime-aware-translation-gain-retention",
        type=float,
        default=1.0,
        help=(
            "experimental retention for the running free-translation-gain "
            "upper envelope; 1.0 exactly preserves production behavior"
        ),
    )
    parser.add_argument(
        "--runtime-aware-reset-translation-gain-on-release",
        action="store_true",
        help=(
            "experimentally restart the translation plant-gain envelope only "
            "when measured gripper opening crosses from contact/holding to "
            "the existing 90-percent fully-open boundary"
        ),
    )
    parser.add_argument("--transition-max-p4-run", type=int, default=2)
    parser.add_argument("--transition-p8-cooldown", type=int, default=3)
    parser.add_argument(
        "--recovery-max-probes",
        type=int,
        default=0,
        help="zero means unlimited; positive values are causal dose controls",
    )
    parser.add_argument("--transition-rotation-gamma", type=float, default=1.0)
    parser.add_argument("--transition-rotation-debt", action="store_true")
    parser.add_argument("--transition-rotation-debt-anti", action="store_true")
    parser.add_argument("--transition-local-correction", action="store_true")
    parser.add_argument("--transition-local-correction-beta", type=float, default=1.0)
    parser.add_argument("--transition-local-correction-anti", action="store_true")
    parser.add_argument(
        "--transition-local-correction-rotation-only", action="store_true"
    )
    parser.add_argument(
        "--shared-memory-transport",
        action="store_true",
        default=False,
    )
    parser.add_argument(
        "--server-side-image-preprocess",
        action="store_true",
        default=False,
        help=(
            "send registered raw 256x256 cameras and run the exact Pillow "
            "resize/rotate/normalize kernel in the policy server"
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("runs/dyq_runtime_libero_v1"),
    )
    parser.add_argument(
        "--compact-eval-output",
        action="store_true",
        help=(
            "store formal success/latency/controller audits without raw frame, "
            "noise, or action payloads; inference and closed-loop execution are unchanged"
        ),
    )
    parser.add_argument(
        "--frozen-first-request-root",
        type=Path,
        help=(
            "directory of pre-rollout task/init NPZ requests; when set, the "
            "first policy input is loaded before timing and reused exactly"
        ),
    )
    args = parser.parse_args()
    if args.server_side_image_preprocess and not args.shared_memory_transport:
        raise ValueError(
            "server-side image preprocessing requires shared-memory transport"
        )
    if args.model_inference_only and (
        args.unix_socket is not None
        or args.shared_memory_transport
        or args.server_side_image_preprocess
    ):
        raise ValueError(
            "--model-inference-only requires original WebSocket transport and "
            "upstream client-side preprocessing"
        )

    plans = parse_plans(args.plans)
    dyq_config = (
        load_controller_config(args.dyq_profile)
        if args.selector == "dyq_clean"
        else None
    )
    runtime_aware_config = (
        load_controller_config(args.runtime_aware_profile)
        if args.selector == "dyq_runtime_aware"
        and args.runtime_aware_profile is not None
        else None
    )
    if args.selector == "gripper_phase" and set(plans) != {(4, 4), (8, 8)}:
        raise ValueError(
            "gripper_phase selector requires --plans P4F4,P8F8 "
            "(order is irrelevant to selection)"
        )
    if args.selector == "precision_transition" and set(plans) != {(4, 4), (8, 4)}:
        raise ValueError(
            "precision_transition selector requires --plans P4F4,P8F4 "
            "(order is irrelevant to selection)"
        )
    if (
        args.selector in (
            "gripper_anchored_transition",
            "gripper_one_shot_probe",
            "recovery_certified_probe",
            "directional_recovery_probe",
            "phase_latched_probe",
            "directional_phase_latched_probe",
            "directional_debt_budget",
            "rate_matched_periodic",
        )
        and set(plans) != {(4, 4), (8, 8)}
    ):
        raise ValueError(
            f"{args.selector} requires --plans P4F4,P8F8 "
            "(order is irrelevant to selection)"
        )
    if (
        args.selector in ("flow_a4_free", "flow_a4_anchored")
        and set(plans) != {(8, 4), (8, 8)}
    ):
        raise ValueError(
            f"{args.selector} requires --plans P8F4,P8F8 "
            "(order is irrelevant to selection)"
        )
    if (
        args.selector == "signed_lowbit_probe"
        and set(plans) != {(8, 4), (8, 8)}
    ):
        raise ValueError(
            "signed_lowbit_probe requires --plans P8F4,P8F8 "
            "(order is irrelevant to selection)"
        )
    if (
        args.selector in (
            "plan_encoded_budget",
            "plan_encoded_corrected",
            "plan_encoded_rate_matched",
        )
        and set(plans) != {(8, 4), (8, 8)}
    ):
        raise ValueError(
            f"{args.selector} requires --plans P8F4,P8F8 "
            "(order is irrelevant to selection)"
        )
    if (
        args.selector in (
            "kinematic_budget",
            "kinematic_motion_only",
            "kinematic_compensated",
        )
        and set(plans) not in ({(8, 4), (8, 8)}, {(4, 4), (8, 4)})
    ):
        raise ValueError(
            f"{args.selector} requires --plans P8F4,P8F8 or P4F4,P8F4 "
            "(order is irrelevant to selection)"
        )
    if args.selector == "dyq_runtime_aware":
        if runtime_aware_config is None and set(plans) != {(8, 4), (8, 8)}:
            raise ValueError(
                "dyq_runtime_aware without a profile requires --plans "
                "P8F4,P8F8"
            )
        if runtime_aware_config is not None:
            profiled_plans = {
                profile.plan for profile in runtime_aware_config.profiles
            }
            if set(plans) != profiled_plans:
                expected = ",".join(
                    f"P{prefix}F{flow}"
                    for prefix, flow in sorted(profiled_plans)
                )
                raise ValueError(
                    "profiled dyq_runtime_aware requires --plans " + expected
                )
    if args.selector == "dyq_clean":
        assert dyq_config is not None
        profiled_plans = {profile.plan for profile in dyq_config.profiles}
        if set(plans) != profiled_plans:
            expected = ",".join(
                f"P{prefix}F{flow}" for prefix, flow in sorted(profiled_plans)
            )
            raise ValueError(
                f"dyq_clean requires --plans {expected} to match the frozen "
                "profile (order is irrelevant; selection is by latency)"
            )
    if args.transition_rotation_debt_anti and not args.transition_rotation_debt:
        raise ValueError("anti rotation debt requires --transition-rotation-debt")
    if (
        args.transition_local_correction_anti
        and not args.transition_local_correction
    ):
        raise ValueError("anti local correction requires --transition-local-correction")
    if args.recovery_max_probes < 0:
        raise ValueError("--recovery-max-probes must be non-negative")
    if (
        not np.isfinite(args.runtime_aware_budget_scale)
        or args.runtime_aware_budget_scale <= 0.0
    ):
        raise ValueError("--runtime-aware-budget-scale must be finite and positive")
    if (
        not np.isfinite(args.runtime_aware_debt_threshold)
        or args.runtime_aware_debt_threshold <= 0.0
    ):
        raise ValueError("--runtime-aware-debt-threshold must be finite and positive")
    if (
        not np.isfinite(args.runtime_aware_transition_correction_beta)
        or not 0.0 < args.runtime_aware_transition_correction_beta <= 1.0
    ):
        raise ValueError(
            "--runtime-aware-transition-correction-beta must be in (0,1]"
        )
    if args.runtime_aware_directional_gain_min_observations < 1:
        raise ValueError(
            "--runtime-aware-directional-gain-min-observations must be positive"
        )
    if not 0.0 < args.runtime_aware_translation_gain_retention <= 1.0:
        raise ValueError(
            "--runtime-aware-translation-gain-retention must be in (0,1]"
        )
    recovery_max_probes = (
        None if args.recovery_max_probes == 0 else args.recovery_max_probes
    )
    transition_config = (
        PrecisionTransitionConfig(
            risk_threshold=args.transition_risk_threshold,
            max_p4_run=args.transition_max_p4_run,
            p8_cooldown=args.transition_p8_cooldown,
            rotation_gamma=args.transition_rotation_gamma,
            enable_rotation_debt=args.transition_rotation_debt,
            anti_rotation_debt=args.transition_rotation_debt_anti,
            enable_local_correction=args.transition_local_correction,
            local_correction_beta=args.transition_local_correction_beta,
            anti_local_correction=args.transition_local_correction_anti,
            local_correct_translation=(
                not args.transition_local_correction_rotation_only
            ),
            local_correct_rotation=True,
        )
        if args.selector == "precision_transition"
        else None
    )
    tasks = parse_ids(args.task_ids, 10)
    inits = parse_ids(args.init_indices, 50)
    suite = make_suite(args.suite)
    with DeterministicPolicyClient(
        args.host,
        args.port,
        shared_memory_transport=(
            args.shared_memory_transport
            and not args.server_side_image_preprocess
        ),
        raw_shared_memory_transport=args.server_side_image_preprocess,
        unix_socket=args.unix_socket,
    ) as client:
        if client.metadata.get("protocol") != "dyq-libero-runtime-v1":
            raise RuntimeError(f"Wrong policy server: {client.metadata}")
        if args.model_inference_only:
            if not bool(client.metadata.get("model_inference_only", False)):
                raise RuntimeError(
                    "server did not enable the model-inference-only protocol"
                )
            forbidden_metadata = {
                "unix_socket_transport": client.metadata.get("unix_socket_transport"),
                "shared_memory_transport": client.metadata.get("shared_memory_transport"),
                "raw_shared_memory_transport": client.metadata.get("raw_shared_memory_transport"),
                "fast_input_transform": client.metadata.get("fast_input_transform"),
                "fused_image_preprocess": client.metadata.get("fused_image_preprocess"),
                "cached_tensor_upload": client.metadata.get("cached_tensor_upload"),
                "fast_output_transform": client.metadata.get("fast_output_transform"),
                "fixed_raw_input_hot_path": client.metadata.get("fixed_raw_input_hot_path"),
                "gpu_keepalive_cycles": int(
                    client.metadata.get("gpu_keepalive_cycles", 0)
                )
                != 0,
                "pinned_output_copy": client.metadata.get("pinned_output_copy"),
                "borrow_graph_input_buffers": client.metadata.get("borrow_graph_input_buffers"),
            }
            enabled = sorted(
                name for name, value in forbidden_metadata.items() if bool(value)
            )
            if enabled:
                raise RuntimeError(
                    "server advertises forbidden non-model optimizations: "
                    + ", ".join(enabled)
                )
        registered = client.register_benchmark_client()
        print(json.dumps({"registered": registered}, sort_keys=True), flush=True)
        for task_id in tasks:
            for init_index in inits:
                result = collect_episode(
                    client=client,
                    suite_name=args.suite,
                    suite=suite,
                    task_id=task_id,
                    init_index=init_index,
                    plans=plans,
                    output=destination(
                        args.output_root,
                        args.suite,
                        task_id,
                        init_index,
                        plans,
                        args.selector,
                        args.run_label,
                    ),
                    selector=args.selector,
                    server_side_image_preprocess=args.server_side_image_preprocess,
                    transition_config=transition_config,
                    recovery_max_probes=recovery_max_probes,
                    dyq_config=dyq_config,
                    runtime_aware_config=runtime_aware_config,
                    model_inference_only=args.model_inference_only,
                    runtime_aware_budget_scale=args.runtime_aware_budget_scale,
                    runtime_aware_debt_threshold=args.runtime_aware_debt_threshold,
                    runtime_aware_transition_correction=(
                        args.runtime_aware_transition_correction
                    ),
                    runtime_aware_transition_correction_beta=(
                        args.runtime_aware_transition_correction_beta
                    ),
                    runtime_aware_directional_gain=(
                        args.runtime_aware_directional_gain
                    ),
                    runtime_aware_directional_gain_min_observations=(
                        args.runtime_aware_directional_gain_min_observations
                    ),
                    runtime_aware_local_rotation_correction=(
                        args.runtime_aware_local_rotation_correction
                    ),
                    runtime_aware_translation_gain_retention=(
                        args.runtime_aware_translation_gain_retention
                    ),
                    runtime_aware_reset_translation_gain_on_release=(
                        args.runtime_aware_reset_translation_gain_on_release
                    ),
                    compact_eval_output=args.compact_eval_output,
                    frozen_first_request_root=args.frozen_first_request_root,
                    run_label=args.run_label,
                )
                print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
