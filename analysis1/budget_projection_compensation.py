"""Oracle test of budget-projected compensation magnitude.

This experiment deliberately keeps observability and control calibration apart.
The already-frozen Analysis-2 pilot supplies an FP-aligned, task-outcome error
budget at each intervention.  Four preceding W4A4 replans create signed closed-
loop history, while paired FP/W4A4 calls on the *same* live observation provide
an offline oracle action debt.  At the intervention we compare no repayment,
fixed ten-percent repayment, maximum feasible repayment, budget-projected
repayment, and an exact equal-magnitude anti-direction control.

Only the intervention action differs.  The following replans are ordinary
W4A4 recovery.  Therefore the experiment tests whether compensation magnitude
should be the amount by which accumulated debt exceeds the current step budget;
it does not claim that FP is available to the deployed method.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Dict, Mapping, Sequence

import numpy as np

from analysis1.alignment_gate_controller import _hierarchical
from analysis1.component_debt_controller import sha256_file, write_json_exclusive
from analysis1.constants import (
    ACTION_SCALES,
    CONTINUOUS_ACTION_DIMS,
    REPLAN_STEPS,
    flow_noise,
)
from analysis1.storage import episode_complete, load_episode, save_episode
from analysis1.visual_propagation_protocol import array_sha256, observation_sha256


PROTOCOL_VERSION = "analysis1-oracle-budget-projection-v3"
OUTPUT_ROOT = Path("runs/analysis1_oracle_budget_projection_v3")
MANIFEST = OUTPUT_ROOT / "manifests/protocol.json"
STATS = OUTPUT_ROOT / "analysis/stats.json"
FIGURE = OUTPUT_ROOT / "analysis/oracle_budget_projection.png"
ANALYSIS2_MANIFEST = Path("runs/analysis2/budget_v1/manifests/experiment.json")
PILOT_BUDGETS = Path("runs/analysis2/budget_v1/derived/pilot_budgets.parquet")

HISTORY_REPLANS = 4
FOLLOWUP_REPLANS = 7
ROTATION_RETENTION = 0.967
FIXED_FRACTION = 0.10
ACTION_TOLERANCE = 1e-6

MODES = (
    "w4a4",
    "fixed_0p10",
    "max_feasible",
    "budget_projection",
    "budget_projection_anti",
)


def equivalent_prefix_nrmse(rotation_debt: np.ndarray) -> float:
    """nRMSE of distributing one collapsed normalized 3-vector over 5x6."""

    value = np.asarray(rotation_debt, dtype=np.float64)
    if value.shape != (3,):
        raise ValueError(f"Expected a rotation three-vector, got {value.shape}")
    return float(np.linalg.norm(value) / (REPLAN_STEPS * math.sqrt(CONTINUOUS_ACTION_DIMS)))


def budget_excess(debt_nrmse: float, budget_lower: float) -> float:
    return max(float(debt_nrmse) - max(float(budget_lower), 0.0), 0.0)


def _rotation_per_nrmse(debt: np.ndarray, sign: float) -> np.ndarray:
    value = np.asarray(debt, dtype=np.float64)
    norm = float(np.linalg.norm(value))
    if norm <= 1e-12:
        return np.zeros(3, dtype=np.float64)
    # A correction of m nRMSE has collapsed normalized norm 5*sqrt(6)*m.
    # Dividing over five executed actions leaves sqrt(6)*m per action.
    return (
        float(sign)
        * value
        / norm
        * math.sqrt(CONTINUOUS_ACTION_DIMS)
        * ACTION_SCALES[3:6]
    )


def directional_capacity(base_action: np.ndarray, debt: np.ndarray, sign: float) -> float:
    """Largest exact correction nRMSE along one sign without controller clipping."""

    base = np.asarray(base_action, dtype=np.float64)
    if base.shape != (10, 7):
        raise ValueError(f"Expected (10,7), got {base.shape}")
    direction = _rotation_per_nrmse(debt, sign)
    if np.max(np.abs(direction)) <= 1e-15:
        return float("inf")
    # LIBERO physically clips nominal continuous commands.  Corrections are
    # applied relative to that physical baseline and must themselves remain in
    # the controller cube exactly.
    physical_base = np.clip(base[:REPLAN_STEPS, 3:6], -1.0, 1.0)
    limits = []
    for column in range(3):
        velocity = float(direction[column])
        if abs(velocity) <= 1e-15:
            continue
        if velocity > 0.0:
            available = (1.0 - physical_base[:, column]) / velocity
        else:
            available = (-1.0 - physical_base[:, column]) / velocity
        limits.extend(np.maximum(available, 0.0).tolist())
    return max(float(min(limits)), 0.0) if limits else float("inf")


def treatment_magnitudes(
    base_action: np.ndarray,
    debt: np.ndarray,
    budget_lower: float,
) -> Dict[str, float]:
    """Return exact intervention magnitudes in action nRMSE units."""

    error = equivalent_prefix_nrmse(debt)
    correct_capacity = directional_capacity(base_action, debt, sign=-1.0)
    anti_capacity = directional_capacity(base_action, debt, sign=1.0)
    paired_capacity = min(correct_capacity, anti_capacity)
    projected = min(budget_excess(error, budget_lower), paired_capacity)
    return {
        "w4a4": 0.0,
        "fixed_0p10": min(FIXED_FRACTION * error, correct_capacity),
        "max_feasible": min(error, correct_capacity),
        "budget_projection": projected,
        "budget_projection_anti": projected,
    }


def apply_rotation_treatment(
    base_action: np.ndarray,
    debt: np.ndarray,
    magnitude_nrmse: float,
    *,
    anti: bool = False,
) -> tuple[np.ndarray, float]:
    """Apply an exactly realized collapsed correction to the executed prefix."""

    base = np.asarray(base_action, dtype=np.float64)
    action = base.copy()
    sign = 1.0 if anti else -1.0
    delta = float(magnitude_nrmse) * _rotation_per_nrmse(debt, sign)
    physical_base = np.clip(base[:REPLAN_STEPS, 3:6], -1.0, 1.0)
    requested = physical_base + delta[None, :]
    if np.max(np.abs(requested)) > 1.0 + ACTION_TOLERANCE:
        raise ValueError("Treatment exceeds frozen controller headroom")
    action[:REPLAN_STEPS, 3:6] = requested
    action[:, 6] = base[:, 6]
    realized = (
        np.clip(action[:REPLAN_STEPS, 3:6], -1.0, 1.0)
        - np.clip(base[:REPLAN_STEPS, 3:6], -1.0, 1.0)
    )
    realized_nrmse = float(
        np.sqrt(
            np.sum(np.square(realized / ACTION_SCALES[None, 3:6]))
            / (REPLAN_STEPS * CONTINUOUS_ACTION_DIMS)
        )
    )
    return action.astype(np.float32), realized_nrmse


def exact_q_step(w4a4: np.ndarray, fp: np.ndarray) -> np.ndarray:
    quant = np.asarray(w4a4, dtype=np.float64)
    reference = np.asarray(fp, dtype=np.float64)
    if quant.shape != (10, 7) or reference.shape != (10, 7):
        raise ValueError(f"Unexpected action shapes {quant.shape}/{reference.shape}")
    return np.sum(
        (quant[:REPLAN_STEPS, :6] - reference[:REPLAN_STEPS, :6])
        / ACTION_SCALES[None, :],
        axis=0,
    )


def update_rotation_debt(previous: np.ndarray, q_step: np.ndarray) -> np.ndarray:
    state = np.asarray(previous, dtype=np.float64)
    q = np.asarray(q_step, dtype=np.float64)
    if state.shape != (3,) or q.shape != (6,):
        raise ValueError(f"Expected (3,)/(6,), got {state.shape}/{q.shape}")
    return ROTATION_RETENTION * state + q[3:6]


def destination(root: Path, unit: Mapping[str, object]) -> Path:
    return (
        Path(root)
        / "data"
        / f"task_{int(unit['task_id']):02d}"
        / f"init_{int(unit['init_index']):02d}"
        / f"anchor_{int(unit['anchor']):03d}.h5"
    )


def freeze_protocol(args: argparse.Namespace) -> None:
    import pandas as pd

    analysis2 = json.loads(Path(args.analysis2_manifest).read_text(encoding="utf-8"))
    budgets = pd.read_parquet(args.budgets)
    pilot = analysis2["pilot"]["references"]
    references = {(int(r["task_id"]), int(r["init_index"])): r for r in pilot}
    units = []
    for row in budgets.sort_values(["task_id", "intervention_replan"]).itertuples():
        key = (int(row.task_id), int(row.init_index))
        if key not in references:
            raise RuntimeError(f"Budget row not in frozen pilot references: {key}")
        record = references[key]
        reference = Path(str(record["file"]))
        if not episode_complete(reference):
            raise FileNotFoundError(reference)
        attrs, _ = load_episode(reference)
        anchor = int(row.intervention_replan)
        if anchor - HISTORY_REPLANS < 1 or anchor + FOLLOWUP_REPLANS >= int(attrs["num_replans"]):
            raise ValueError(f"Incomplete history/followup window: {reference} anchor={anchor}")
        units.append(
            {
                "task_id": key[0],
                "init_index": key[1],
                "anchor": anchor,
                "requested_fraction": float(row.requested_fraction),
                "actual_fraction": float(row.actual_fraction),
                "budget_lower": float(row.budget_lower),
                "budget_upper": None if not np.isfinite(row.budget_upper) else float(row.budget_upper),
                "budget_censoring": str(row.censoring),
                "reference_file": str(reference.resolve()),
                "reference_sha256": sha256_file(reference),
            }
        )
    if len(units) != 40 or sorted({u["task_id"] for u in units}) != list(range(10)):
        raise RuntimeError(f"Expected 40 units across ten tasks, got {len(units)}")
    payload: Dict[str, object] = {
        "protocol_version": PROTOCOL_VERSION,
        "selection": "all 40 frozen Analysis-2 pilot task/init/step budgets; no budget or compensation outcome used for selection",
        "evidence_level": "oracle mechanism test; FP supplies offline debt truth and is not a runtime candidate",
        "analysis2_manifest": str(Path(args.analysis2_manifest).resolve()),
        "analysis2_manifest_sha256": sha256_file(args.analysis2_manifest),
        "pilot_budget_file": str(Path(args.budgets).resolve()),
        "pilot_budget_sha256": sha256_file(args.budgets),
        "constants": {
            "modes": list(MODES),
            "history_replans": HISTORY_REPLANS,
            "followup_replans": FOLLOWUP_REPLANS,
            "rotation_retention": ROTATION_RETENTION,
            "fixed_fraction": FIXED_FRACTION,
            "budget": "8/8-direction conservative lower bound from task failure or >10% remaining-time delay",
            "error_units": "nRMSE of collapsed rotation debt redistributed over 5x6 executed continuous actions",
            "budget_projection": "min(max(E-B,0), common +/- controller headroom)",
            "intervention": "one action chunk; subsequent recovery is ordinary W4A4",
            "oracle_forward_scope": "paired FP/W4A4 only for four history replans and the intervention; six recovery replans call W4A4 only",
            "common_intervention_input": "capture the live observation after the shared W4A4 history once and reuse it for the paired intervention call; treatment-specific live rendering resumes immediately afterward",
            "clipping": "forbidden; exact feasible projection is computed before execution",
        },
        "units": units,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    payload["protocol_sha256"] = hashlib.sha256(encoded).hexdigest()
    write_json_exclusive(args.output, payload)
    print(json.dumps({"output": str(args.output), "units": len(units)}, indent=2))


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


def _request(client, observation, prompt, noise):
    from analysis1.libero_env import policy_observation

    request = policy_observation(observation, prompt)
    return _infer_request(client, request, noise)


def _infer_request(client, request, noise):
    response = client.infer(
        dict(request),
        noise,
        variants=("fp", "w4a4"),
        monitor_qre=False,
        monitor_signed_qdq=False,
    )
    fp = np.asarray(response["actions"]["fp"], dtype=np.float32)
    w4a4 = np.asarray(response["actions"]["w4a4"], dtype=np.float32)
    return request, fp, w4a4


def _request_w4a4(client, observation, prompt, noise):
    from analysis1.libero_env import policy_observation

    request = policy_observation(observation, prompt)
    response = client.infer(
        dict(request),
        noise,
        variants=("w4a4",),
        monitor_qre=False,
        monitor_signed_qdq=False,
    )
    return request, np.asarray(response["actions"]["w4a4"], dtype=np.float32)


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
    object_names = [str(v) for v in reference["pose/object_names"]]

    # Create the W4A4 history exactly once.  Every causal mode replays these
    # frozen actions, so the intervention state and oracle debt are identical.
    env, observation, history_reset = _reset_to_reference(
        task, initial_state, env_seed, reference, prompt, start
    )
    history_actions, history_q = [], []
    debt = np.zeros(3, dtype=np.float64)
    try:
        for absolute in range(start, anchor):
            noise = np.asarray(reference["flow_noise"][absolute], dtype=np.float32)
            _, fp, w4a4 = _request(client, observation, prompt, noise)
            q = exact_q_step(w4a4, fp)
            debt = update_rotation_debt(debt, q)
            history_q.append(q)
            history_actions.append(w4a4)
            observation, _ = _step_prefix(env, observation, w4a4)
        history_final_sim = np.asarray(env.get_sim_state(), dtype=np.float64).copy()
        history_request = policy_observation(observation, prompt)
        history_input_hash = observation_sha256(history_request)
    finally:
        env.close()

    mode_pose, mode_actions, mode_base, mode_q = [], [], [], []
    mode_done, mode_input_hashes, mode_resets = [], [], []
    first_sim, first_base, first_debt = [], [], []
    magnitudes, desired, capacities, realization = [], [], [], []

    for mode in MODES:
        env, observation, reset = _reset_to_reference(
            task, initial_state, env_seed, reference, prompt, start
        )
        for action in history_actions:
            observation, _ = _step_prefix(env, observation, action)
        replay_delta = float(
            np.max(np.abs(np.asarray(env.get_sim_state(), dtype=np.float64) - history_final_sim))
        )
        if replay_delta > ACTION_TOLERANCE:
            env.close()
            raise RuntimeError(f"History replay mismatch: {replay_delta}")
        mode_resets.append(
            [reset["sim_state_max_abs"], reset["policy_state_max_abs"], reset["render_max_abs"], replay_delta]
        )
        first_sim.append(np.asarray(env.get_sim_state(), dtype=np.float64).copy())
        poses, actions, bases, q_values, dones, hashes = [], [], [], [], [], []
        intervention_magnitude = 0.0
        intervention_desired = 0.0
        intervention_capacity = 0.0
        intervention_realization = 0.0
        try:
            for local in range(FOLLOWUP_REPLANS):
                absolute = anchor + local
                noise = (
                    np.asarray(reference["flow_noise"][absolute], dtype=np.float32)
                    if absolute < len(reference["flow_noise"])
                    else flow_noise("libero_10", task_id, init_index, absolute, int(reference_attrs["policy_seed"]))
                )
                if local == 0:
                    request, fp, w4a4 = _infer_request(client, history_request, noise)
                    q = exact_q_step(w4a4, fp)
                else:
                    request, w4a4 = _request_w4a4(client, observation, prompt, noise)
                    q = np.full(6, np.nan, dtype=np.float64)
                action = w4a4
                if local == 0:
                    predicted = update_rotation_debt(debt, q)
                    error = equivalent_prefix_nrmse(predicted)
                    values = treatment_magnitudes(w4a4, predicted, float(unit["budget_lower"]))
                    intervention_magnitude = float(values[mode])
                    intervention_desired = (
                        0.0 if mode == "w4a4"
                        else FIXED_FRACTION * error if mode == "fixed_0p10"
                        else error if mode == "max_feasible"
                        else budget_excess(error, float(unit["budget_lower"]))
                    )
                    correct = directional_capacity(w4a4, predicted, -1.0)
                    anti = directional_capacity(w4a4, predicted, 1.0)
                    intervention_capacity = min(correct, anti) if mode.startswith("budget_projection") else correct
                    action, actual = apply_rotation_treatment(
                        w4a4,
                        predicted,
                        intervention_magnitude,
                        anti=mode == "budget_projection_anti",
                    )
                    intervention_realization = abs(actual - intervention_magnitude)
                    first_base.append(w4a4.copy())
                    first_debt.append(predicted.copy())
                observation, done_offset = _step_prefix(env, observation, action)
                pose = current_pose(observation, object_names=object_names)
                pose_vector = signed_pose_response(pose, arrays_to_pose(reference, absolute + 1))[:6]
                poses.append(pose_vector)
                actions.append(action)
                bases.append(w4a4)
                q_values.append(q)
                dones.append(done_offset)
                hashes.append(observation_sha256(request))
        finally:
            env.close()
        mode_pose.append(np.stack(poses))
        mode_actions.append(np.stack(actions))
        mode_base.append(np.stack(bases))
        mode_q.append(np.stack(q_values))
        mode_done.append(np.asarray(dones, dtype=np.int16))
        mode_input_hashes.append(hashes)
        magnitudes.append(intervention_magnitude)
        desired.append(intervention_desired)
        capacities.append(intervention_capacity)
        realization.append(intervention_realization)

    initial_difference = float(np.max(np.abs(np.stack(first_sim) - first_sim[0])))
    base_difference = float(np.max(np.abs(np.stack(first_base) - first_base[0])))
    debt_difference = float(np.max(np.abs(np.stack(first_debt) - first_debt[0])))
    input_match = all(values[0] == mode_input_hashes[0][0] for values in mode_input_hashes)
    reset_values = np.asarray(mode_resets, dtype=np.float64)
    if initial_difference > ACTION_TOLERANCE or base_difference > ACTION_TOLERANCE or debt_difference > ACTION_TOLERANCE:
        raise RuntimeError(
            f"Paired intervention mismatch state={initial_difference} base={base_difference} debt={debt_difference}"
        )
    if not input_match or mode_input_hashes[0][0] != history_input_hash:
        raise RuntimeError("Paired intervention input hashes differ")
    if max(realization) > ACTION_TOLERANCE:
        raise RuntimeError(f"Treatment realization mismatch: {max(realization)}")

    save_episode(
        output,
        {
            "kind": "oracle_budget_projection",
            "protocol_version": PROTOCOL_VERSION,
            "protocol_sha256": str(protocol["protocol_sha256"]),
            "suite": "libero_10",
            "task_id": task_id,
            "init_index": init_index,
            "anchor": anchor,
            "budget_lower": float(unit["budget_lower"]),
            "budget_upper": "" if unit["budget_upper"] is None else float(unit["budget_upper"]),
            "budget_censoring": str(unit["budget_censoring"]),
            "runtime_candidate": False,
            "oracle_fp_debt": True,
        },
        {
            "history/action": np.stack(history_actions),
            "history/q_step": np.stack(history_q),
            "history/rotation_debt": debt,
            "runtime/intervention_debt": np.stack(first_debt),
            "runtime/intervention_error_nrmse": np.asarray([equivalent_prefix_nrmse(v) for v in first_debt]),
            "runtime/treatment_magnitude_nrmse": np.asarray(magnitudes),
            "runtime/treatment_desired_nrmse": np.asarray(desired),
            "runtime/treatment_capacity_nrmse": np.asarray(capacities),
            "runtime/q_step": np.asarray(mode_q),
            "action/base": np.asarray(mode_base),
            "action/executed": np.asarray(mode_actions),
            "truth/eef_pose_vector": np.asarray(mode_pose),
            "outcome/done_offset": np.asarray(mode_done),
            "audit/reset": reset_values,
            "audit/initial_state_difference": np.asarray(initial_difference),
            "audit/first_action_difference": np.asarray(base_difference),
            "audit/debt_difference": np.asarray(debt_difference),
            "audit/treatment_realization_error": np.asarray(max(realization)),
            "audit/input_match": np.asarray(input_match),
        },
        {
            "runtime/mode_names": list(MODES),
            "runtime/input_hashes": ["|".join(v) for v in mode_input_hashes],
        },
    )
    return {
        "status": "collected",
        "task_id": task_id,
        "init_index": init_index,
        "anchor": anchor,
        "budget": float(unit["budget_lower"]),
        "error": equivalent_prefix_nrmse(first_debt[0]),
        "projected": float(magnitudes[MODES.index("budget_projection")]),
    }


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
        variants = set(client.metadata.get("variants", []))
        if not {"fp", "w4a4"}.issubset(variants):
            raise RuntimeError(f"Server must expose fp+w4a4, got {sorted(variants)}")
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
    index = {name: i for i, name in enumerate(MODES)}
    units = []
    audits = {
        "initial_state_difference": 0.0,
        "first_action_difference": 0.0,
        "debt_difference": 0.0,
        "treatment_realization_error": 0.0,
    }
    missing = []
    for unit in protocol["units"]:
        path = destination(args.output, unit)
        if not episode_complete(path):
            missing.append(str(path))
            continue
        attrs, arrays = load_episode(path)
        pose = np.asarray(arrays["truth/eef_pose_vector"], dtype=np.float64)
        units.append(
            {
                "task_id": int(attrs["task_id"]),
                "init_index": int(attrs["init_index"]),
                "anchor": int(attrs["anchor"]),
                "budget": float(attrs["budget_lower"]),
                "error": float(arrays["runtime/intervention_error_nrmse"][0]),
                "magnitude": np.asarray(arrays["runtime/treatment_magnitude_nrmse"], dtype=np.float64),
                "desired": np.asarray(arrays["runtime/treatment_desired_nrmse"], dtype=np.float64),
                "rotation": np.linalg.norm(pose[..., 3:6], axis=-1),
                "translation": np.linalg.norm(pose[..., :3], axis=-1),
            }
        )
        for key in audits:
            audits[key] = max(audits[key], float(arrays[f"audit/{key}"]))
    if missing:
        raise RuntimeError(f"Missing {len(missing)} units; first={missing[0]}")

    late = slice(FOLLOWUP_REPLANS - 2, FOLLOWUP_REPLANS)
    comparisons = (
        ("budget_vs_w4a4", "w4a4", "budget_projection"),
        ("budget_vs_fixed", "fixed_0p10", "budget_projection"),
        ("budget_vs_max", "max_feasible", "budget_projection"),
        ("budget_vs_anti", "budget_projection_anti", "budget_projection"),
        ("fixed_vs_w4a4", "w4a4", "fixed_0p10"),
        ("max_vs_w4a4", "w4a4", "max_feasible"),
    )
    effects: Dict[str, object] = {}
    for label, lhs, rhs in comparisons:
        for metric in ("rotation", "translation"):
            rows = []
            for unit in units:
                lhs_value = float(np.mean(unit[metric][index[lhs], late]))
                rhs_value = float(np.mean(unit[metric][index[rhs], late]))
                rows.append({**unit, "effect": lhs_value - rhs_value})
            effects[f"{label}/{metric}"] = _hierarchical(
                rows, "effect", 20261800 + len(effects)
            )

    curves = {}
    for mode in MODES:
        values = []
        for local in range(FOLLOWUP_REPLANS):
            rows = [
                {**u, "value": float(u["rotation"][index[mode], local])}
                for u in units
            ]
            values.append(_hierarchical(rows, "value", 20261900 + local))
        curves[mode] = values

    active = np.asarray([u["error"] > u["budget"] for u in units], dtype=bool)
    budget_index = index["budget_projection"]
    desired_values = np.asarray([u["desired"][budget_index] for u in units])
    actual_values = np.asarray([u["magnitude"][budget_index] for u in units])
    saturation = actual_values + 1e-12 < desired_values
    primary = effects["budget_vs_fixed/rotation"]
    direction = effects["budget_vs_anti/rotation"]
    baseline = effects["budget_vs_w4a4/rotation"]
    maximum = effects["budget_vs_max/rotation"]
    result: Dict[str, object] = {
        "schema": PROTOCOL_VERSION,
        "units": len(units),
        "tasks": len({u["task_id"] for u in units}),
        "initial_states": len({(u["task_id"], u["init_index"]) for u in units}),
        "effects": effects,
        "curves": curves,
        "dose": {
            "active_fraction": float(np.mean(active)),
            "saturation_fraction": float(np.mean(saturation)),
            "error_quantiles": np.quantile([u["error"] for u in units], [0.1, 0.5, 0.9]).tolist(),
            "budget_quantiles": np.quantile([u["budget"] for u in units], [0.1, 0.5, 0.9]).tolist(),
            "projected_quantiles": np.quantile(actual_values, [0.1, 0.5, 0.9]).tolist(),
        },
        "audit": audits,
        "acceptance": {
            "budget_beats_fixed": bool(primary["ci95"][0] > 0 and primary["positive_tasks"] >= 8),
            "budget_beats_reverse": bool(direction["ci95"][0] > 0 and direction["positive_tasks"] >= 8),
            "budget_beats_no_compensation": bool(baseline["ci95"][0] > 0 and baseline["positive_tasks"] >= 8),
            "budget_beats_maximum_feasible": bool(maximum["ci95"][0] > 0 and maximum["positive_tasks"] >= 8),
            "all_primary_gates": bool(
                primary["ci95"][0] > 0
                and primary["positive_tasks"] >= 8
                and direction["ci95"][0] > 0
                and direction["positive_tasks"] >= 8
                and baseline["ci95"][0] > 0
                and baseline["positive_tasks"] >= 8
                and maximum["ci95"][0] > 0
                and maximum["positive_tasks"] >= 8
            ),
        },
    }
    write_json_exclusive(args.stats, result)
    print(json.dumps({k: v for k, v in result.items() if k != "curves"}, indent=2))
    return result


def plot(args: argparse.Namespace) -> None:
    import matplotlib.pyplot as plt

    stats = json.loads(Path(args.stats).read_text(encoding="utf-8"))
    colors = {
        "w4a4": "#4A5568",
        "fixed_0p10": "#D69E2E",
        "max_feasible": "#805AD5",
        "budget_projection": "#2F855A",
        "budget_projection_anti": "#C53030",
    }
    labels = {
        "w4a4": "No compensation",
        "fixed_0p10": "Fixed 0.10",
        "max_feasible": "Maximum feasible",
        "budget_projection": "Debt minus budget",
        "budget_projection_anti": "Reverse control",
    }
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5))
    x = np.arange(1, FOLLOWUP_REPLANS + 1)
    for mode in MODES:
        entries = stats["curves"][mode]
        mean = np.asarray([v["estimate"] for v in entries])
        lo = np.asarray([v["ci95"][0] for v in entries])
        hi = np.asarray([v["ci95"][1] for v in entries])
        axes[0].plot(x, mean, color=colors[mode], label=labels[mode], linewidth=2)
        axes[0].fill_between(x, lo, hi, color=colors[mode], alpha=0.08, linewidth=0)
    axes[0].set(
        title="Oracle budget-projected recovery",
        xlabel="Replans after one compensation",
        ylabel="EEF rotation drift",
    )
    axes[0].grid(alpha=0.25, linewidth=0.6)

    keys = [
        "budget_vs_w4a4/rotation",
        "budget_vs_fixed/rotation",
        "budget_vs_max/rotation",
        "budget_vs_anti/rotation",
    ]
    display = ["vs no compensation", "vs fixed 0.10", "vs max feasible", "vs reverse direction"]
    entries = [stats["effects"][k] for k in keys]
    estimate = np.asarray([v["estimate"] for v in entries])
    lo = np.asarray([v["ci95"][0] for v in entries])
    hi = np.asarray([v["ci95"][1] for v in entries])
    y = np.arange(len(entries))
    axes[1].errorbar(
        estimate,
        y,
        xerr=np.vstack((estimate - lo, hi - estimate)),
        fmt="o",
        color="#2D3748",
        capsize=3,
    )
    axes[1].axvline(0, color="#718096", linestyle="--", linewidth=1)
    axes[1].set_yticks(y, display)
    axes[1].invert_yaxis()
    axes[1].set(title="Late paired causal effects", xlabel="Rotation drift reduction")
    axes[1].grid(axis="x", alpha=0.25, linewidth=0.6)
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.99))
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.15, top=0.78, wspace=0.35)
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.figure, dpi=220, bbox_inches="tight")
    fig.savefig(args.figure.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(args.figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freeze = commands.add_parser("freeze")
    freeze.add_argument("--analysis2-manifest", type=Path, default=ANALYSIS2_MANIFEST)
    freeze.add_argument("--budgets", type=Path, default=PILOT_BUDGETS)
    freeze.add_argument("--output", type=Path, default=MANIFEST)
    freeze.set_defaults(func=freeze_protocol)
    collect_parser = commands.add_parser("collect")
    collect_parser.add_argument("--manifest", type=Path, default=MANIFEST)
    collect_parser.add_argument("--output", type=Path, default=OUTPUT_ROOT)
    collect_parser.add_argument("--host", default="127.0.0.1")
    collect_parser.add_argument("--port", type=int, default=8001)
    collect_parser.add_argument("--task-id", type=int)
    collect_parser.add_argument("--limit", type=int)
    collect_parser.set_defaults(func=collect)
    analyze_parser = commands.add_parser("analyze")
    analyze_parser.add_argument("--manifest", type=Path, default=MANIFEST)
    analyze_parser.add_argument("--output", type=Path, default=OUTPUT_ROOT)
    analyze_parser.add_argument("--stats", type=Path, default=STATS)
    analyze_parser.set_defaults(func=analyze)
    plot_parser = commands.add_parser("plot")
    plot_parser.add_argument("--stats", type=Path, default=STATS)
    plot_parser.add_argument("--figure", type=Path, default=FIGURE)
    plot_parser.set_defaults(func=plot)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
