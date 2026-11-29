"""Frozen protocol helpers for the Analysis-1 causal mechanism experiment.

This module is deliberately independent of LIBERO.  It owns every decision
that must be identical in collection, auditing, analysis, and tests:

* deterministic reference ordering and anchors;
* fixed residual schedules and derangements;
* clipping-aware equal-strength residual construction;
* signed action/pose response geometry;
* immutable manifest creation.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
import h5py

from analysis1.constants import (
    ACTION_HORIZON,
    ACTION_SCALES,
    CONTINUOUS_ACTION_DIMS,
    REPLAN_STEPS,
    pilot_indices,
    split_indices,
    stable_seed,
)
PROTOCOL_VERSION = "analysis1-mechanism-v6"
RANDOMIZATION_NAMESPACE = "analysis1-mechanism-v2"
MANIFEST_SCHEMA = "analysis1-mechanism-manifest-v1"
SEQUENCE_REPLANS = 4
RESPONSE_REPLANS = 6
ANCHOR_FRACTIONS = (0.15, 0.50, 0.85)
PRIMARY_DOSE = 0.574956
DOSE_FALLBACKS = (0.48, 0.32, 0.16)
MIN_REACHABLE_FRACTION = 0.95
INJECTION_TOLERANCE = 1e-6
STATE_TOLERANCE = 1e-6
RENDER_TOLERANCE_UINT8 = 1
BRANCHES = (
    "impulse_0",
    "impulse_1",
    "impulse_2",
    "impulse_3",
    "joint_ordered",
    "joint_permuted",
    "joint_alternating",
    "observation_clamped",
    "history_cut",
)
STAGES = (
    "spatial_discovery",
    "spatial_expand",
    "libero10_confirm",
    "libero10_expand",
)


def mechanism_record_root(
    output_root: Path, record: Mapping[str, object]
) -> Path:
    return (
        Path(output_root)
        / "data"
        / str(record["stage"])
        / str(record["suite"])
        / f"task_{int(record['task_id']):02d}"
        / f"init_{int(record['init_index']):02d}"
    )


def mechanism_branch_path(
    output_root: Path,
    record: Mapping[str, object],
    anchor: int,
    condition: str,
) -> Path:
    return (
        mechanism_record_root(output_root, record)
        / f"anchor_{int(anchor):03d}"
        / f"{condition}.h5"
    )


@dataclass(frozen=True)
class ReferenceRecord:
    suite: str
    task_id: int
    init_index: int
    stage: str
    reference_file: str
    quant_file: str
    status: str
    success: bool | None
    num_replans: int | None
    anchors: Tuple[int, ...]

    def to_dict(self) -> Dict[str, object]:
        return {
            "suite": self.suite,
            "task_id": self.task_id,
            "init_index": self.init_index,
            "stage": self.stage,
            "reference_file": self.reference_file,
            "quant_file": self.quant_file,
            "status": self.status,
            "success": self.success,
            "num_replans": self.num_replans,
            "anchors": list(self.anchors),
        }


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while block := handle.read(chunk_size):
            digest.update(block)
    return digest.hexdigest()


def sha256_path(path: Path) -> str:
    value = Path(path)
    if value.is_file():
        return sha256_file(value)
    if not value.is_dir():
        return ""
    digest = hashlib.sha256()
    for file in sorted(item for item in value.rglob("*") if item.is_file()):
        digest.update(str(file.relative_to(value)).encode("utf-8"))
        digest.update(sha256_file(file).encode("ascii"))
    return digest.hexdigest()


def sha256_json(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def source_tree_sha256(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(Path(root).glob("*.py")):
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def upstream_git_sha(root: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"


def deterministic_order(values: Sequence[int], *key: object) -> List[int]:
    ordered = list(int(value) for value in values)
    rng = np.random.default_rng(stable_seed(RANDOMIZATION_NAMESPACE, *key))
    return [ordered[index] for index in rng.permutation(len(ordered))]


def anchors_for_length(num_replans: int) -> Tuple[int, ...]:
    maximum = int(num_replans) - SEQUENCE_REPLANS - RESPONSE_REPLANS - 1
    if maximum < 2:
        raise ValueError(
            f"Reference with {num_replans} replans cannot contain J={SEQUENCE_REPLANS} "
            f"and H={RESPONSE_REPLANS}"
        )
    anchors = tuple(int(round(fraction * maximum)) for fraction in ANCHOR_FRACTIONS)
    if len(set(anchors)) != len(anchors):
        raise ValueError(f"Reference length {num_replans} produces duplicate anchors {anchors}")
    for anchor in anchors:
        if anchor < 0 or anchor + SEQUENCE_REPLANS + RESPONSE_REPLANS >= num_replans:
            raise AssertionError(f"Invalid anchor {anchor} for reference length {num_replans}")
    return anchors


def deterministic_derangement(length: int, *key: object) -> Tuple[int, ...]:
    if length < 2:
        raise ValueError("A derangement requires at least two items")
    offset = 1 + stable_seed(
        RANDOMIZATION_NAMESPACE, "derangement", *key
    ) % (length - 1)
    result = tuple((index + offset) % length for index in range(length))
    if sorted(result) != list(range(length)) or any(index == value for index, value in enumerate(result)):
        raise AssertionError(f"Invalid derangement: {result}")
    return result


def normalized_prefix_rms(residual: np.ndarray) -> float:
    value = np.asarray(residual, dtype=np.float64)
    if value.shape[-2:] not in ((ACTION_HORIZON, 7), (ACTION_HORIZON, 6)):
        raise ValueError(f"Expected residual ending in (10,6/7), got {value.shape}")
    continuous = value[:REPLAN_STEPS, :CONTINUOUS_ACTION_DIMS] / ACTION_SCALES[None, :]
    return float(np.sqrt(np.mean(np.square(continuous))))


def _clipped_delta(base: np.ndarray, direction: np.ndarray, scale: float) -> np.ndarray:
    result = np.zeros((ACTION_HORIZON, 7), dtype=np.float64)
    continuous = np.clip(
        np.asarray(base, dtype=np.float64)[:, :CONTINUOUS_ACTION_DIMS]
        + float(scale) * np.asarray(direction, dtype=np.float64)[:, :CONTINUOUS_ACTION_DIMS],
        -1.0,
        1.0,
    )
    result[:, :CONTINUOUS_ACTION_DIMS] = (
        continuous - np.asarray(base, dtype=np.float64)[:, :CONTINUOUS_ACTION_DIMS]
    )
    return result


def solve_equalized_residual(
    base: np.ndarray,
    raw_direction: np.ndarray,
    target_rms: float,
    sign: float = 1.0,
    tolerance: float = INJECTION_TOLERANCE,
) -> Tuple[np.ndarray, float]:
    """Return one fixed, clipping-aware action residual with exact prefix nRMSE.

    The returned vector has a zero gripper component.  It is later added
    *unchanged* to every paired branch.  Collection rejects a branch if adding
    it to the branch-specific FP action would require a second clipping step.
    """

    action = np.asarray(base, dtype=np.float64)
    raw = np.asarray(raw_direction, dtype=np.float64)
    if action.shape != (ACTION_HORIZON, 7) or raw.shape != (ACTION_HORIZON, 7):
        raise ValueError(f"Expected (10,7) base/direction, got {action.shape}/{raw.shape}")
    if target_rms <= 0.0:
        raise ValueError("target_rms must be positive")
    direction = raw.copy()
    direction[:, 6] = 0.0
    direction[:, :CONTINUOUS_ACTION_DIMS] *= float(sign)
    if normalized_prefix_rms(direction) < 1e-10:
        raise ValueError("Cannot equalize a near-zero residual direction")

    low = 0.0
    high = 1.0
    while normalized_prefix_rms(_clipped_delta(action, direction, high)) < target_rms:
        high *= 2.0
        if high > 2**20:
            maximum = normalized_prefix_rms(_clipped_delta(action, direction, high))
            raise ValueError(
                f"Target nRMSE {target_rms} is unreachable; maximum is {maximum}"
            )
    for _ in range(60):
        middle = 0.5 * (low + high)
        measured = normalized_prefix_rms(_clipped_delta(action, direction, middle))
        if measured < target_rms:
            low = middle
        else:
            high = middle
    residual = _clipped_delta(action, direction, 0.5 * (low + high)).astype(np.float32)
    realized = normalized_prefix_rms(residual)
    if abs(realized - target_rms) >= tolerance:
        raise AssertionError(
            f"Clipping solver error {abs(realized - target_rms)} exceeds {tolerance}"
        )
    return residual, realized


def solve_common_equalized_residual(
    bases: np.ndarray,
    raw_direction: np.ndarray,
    target_rms: float,
    sign: float = 1.0,
    tolerance: float = INJECTION_TOLERANCE,
) -> Tuple[np.ndarray, float]:
    """Solve one signed residual feasible for every supplied action base."""

    actions = np.asarray(bases, dtype=np.float64)
    raw = np.asarray(raw_direction, dtype=np.float64)
    if (
        actions.ndim != 3
        or actions.shape[1:] != (ACTION_HORIZON, 7)
        or raw.shape != (ACTION_HORIZON, 7)
    ):
        raise ValueError(
            f"Expected [B,10,7] bases and (10,7) direction, got "
            f"{actions.shape}/{raw.shape}"
        )
    if target_rms <= 0.0:
        raise ValueError("target_rms must be positive")
    direction = raw.copy()
    direction[:, 6] = 0.0
    direction[:, :CONTINUOUS_ACTION_DIMS] *= float(sign)
    if normalized_prefix_rms(direction) < 1e-10:
        raise ValueError("Cannot equalize a near-zero residual direction")

    positive_headroom = np.maximum(
        0.0,
        np.min(1.0 - actions[:, :, :CONTINUOUS_ACTION_DIMS], axis=0),
    )
    negative_headroom = np.maximum(
        0.0,
        np.min(actions[:, :, :CONTINUOUS_ACTION_DIMS] + 1.0, axis=0),
    )

    def residual_at(scale: float) -> np.ndarray:
        desired = direction[:, :CONTINUOUS_ACTION_DIMS] * float(scale)
        continuous = np.minimum(
            np.maximum(desired, -negative_headroom),
            positive_headroom,
        )
        result = np.zeros((ACTION_HORIZON, 7), dtype=np.float64)
        result[:, :CONTINUOUS_ACTION_DIMS] = continuous
        return result

    low = 0.0
    high = 1.0
    while normalized_prefix_rms(residual_at(high)) < target_rms:
        high *= 2.0
        if high > 2**20:
            maximum = normalized_prefix_rms(residual_at(high))
            raise ValueError(
                f"Common target nRMSE {target_rms} is unreachable; "
                f"maximum is {maximum}"
            )
    for _ in range(60):
        middle = 0.5 * (low + high)
        if normalized_prefix_rms(residual_at(middle)) < target_rms:
            low = middle
        else:
            high = middle
    residual = residual_at(0.5 * (low + high)).astype(np.float32)
    realized = normalized_prefix_rms(residual)
    if abs(realized - target_rms) >= tolerance:
        raise AssertionError(
            f"Common clipping solver error {abs(realized - target_rms)} "
            f"exceeds {tolerance}"
        )
    for action in actions:
        add_fixed_residual(action, residual, tolerance=tolerance)
    return residual, realized


def add_fixed_residual(
    base: np.ndarray,
    residual: np.ndarray,
    tolerance: float = INJECTION_TOLERANCE,
) -> np.ndarray:
    """Add a frozen residual without silently changing it through clipping."""

    action = np.asarray(base, dtype=np.float64)
    delta = np.asarray(residual, dtype=np.float64)
    if not np.any(delta[:, :CONTINUOUS_ACTION_DIMS]):
        # A zero intervention preserves the policy output verbatim. Clipping
        # the base itself would falsely turn q=0 into a nonzero intervention.
        return np.asarray(base, dtype=np.float32).copy()
    result = action.copy()
    result[:, :CONTINUOUS_ACTION_DIMS] += delta[:, :CONTINUOUS_ACTION_DIMS]
    clipped = result.copy()
    clipped[:, :CONTINUOUS_ACTION_DIMS] = np.clip(
        clipped[:, :CONTINUOUS_ACTION_DIMS], -1.0, 1.0
    )
    actual = clipped - action
    maximum = float(
        np.max(
            np.abs(
                actual[:, :CONTINUOUS_ACTION_DIMS]
                - delta[:, :CONTINUOUS_ACTION_DIMS]
            )
        )
    )
    if maximum >= tolerance:
        raise ValueError(
            "Branch-specific clipping would break paired residual identity: "
            f"max difference={maximum}"
        )
    clipped[:, 6] = action[:, 6]
    return clipped.astype(np.float32)


def injection_schedule(
    condition: str,
    reference_actions: np.ndarray,
    raw_errors: np.ndarray,
    anchor: int,
    target_rms: float,
    task_id: int,
    init_index: int,
) -> Tuple[np.ndarray, Tuple[int, ...]]:
    """Build the four-slot fixed residual schedule for one branch."""

    if condition not in BRANCHES:
        raise ValueError(f"Unknown mechanism branch: {condition}")
    reference = np.asarray(reference_actions, dtype=np.float32)
    errors = np.asarray(raw_errors, dtype=np.float32)
    permutation = deterministic_derangement(
        SEQUENCE_REPLANS, task_id, init_index, anchor
    )
    result = np.zeros((SEQUENCE_REPLANS, ACTION_HORIZON, 7), dtype=np.float32)
    canonical = np.zeros_like(result)
    for slot in range(SEQUENCE_REPLANS):
        canonical[slot], _ = solve_equalized_residual(
            reference[anchor + slot],
            errors[anchor + slot],
            target_rms,
            sign=1.0,
        )

    if condition.startswith("impulse_"):
        active = int(condition.rsplit("_", 1)[1])
        source_slots: Tuple[int, ...] = tuple(
            index if index == active else -1 for index in range(SEQUENCE_REPLANS)
        )
    elif condition == "history_cut":
        # After cutting history after every disturbed chunk, the common endpoint
        # contains only the response to the final disturbance.
        source_slots = (-1, -1, -1, SEQUENCE_REPLANS - 1)
    elif condition == "joint_permuted":
        source_slots = permutation
    else:
        source_slots = tuple(range(SEQUENCE_REPLANS))

    for target_slot, source_slot in enumerate(source_slots):
        if source_slot < 0:
            continue
        if condition in ("joint_permuted", "joint_alternating"):
            sign = (
                -1.0
                if condition == "joint_alternating" and target_slot % 2
                else 1.0
            )
            residual, _ = solve_equalized_residual(
                reference[anchor + target_slot],
                errors[anchor + source_slot],
                target_rms,
                sign=sign,
            )
        else:
            residual = canonical[source_slot].copy()
            # Ordered, impulse, clamped, and history-cut potential outcomes
            # share the exact same post-clipping vector.
            add_fixed_residual(reference[anchor + target_slot], residual)
        result[target_slot] = residual
    return result, tuple(int(value) for value in source_slots)


def realized_branch_residual(
    condition: str,
    target_slot: int,
    scheduled: np.ndarray,
    source_slots: Sequence[int],
    base_action: np.ndarray,
    raw_errors: np.ndarray,
    anchor: int,
    target_rms: float,
    reference_action: np.ndarray | None = None,
) -> np.ndarray:
    """Return the residual actually applied at one closed-loop branch step.

    The two v2 direction controls are defined at the realized target step, so
    their positive scale must be solved against the current branch action.
    All causal edge-cut branches retain their frozen elementwise residual.
    """

    source_slot = int(source_slots[target_slot])
    if source_slot < 0:
        return np.zeros((ACTION_HORIZON, 7), dtype=np.float32)
    if condition == "joint_ordered":
        if reference_action is None:
            raise ValueError("joint_ordered requires the paired reference action")
        residual, _ = solve_common_equalized_residual(
            np.stack(
                [
                    np.asarray(reference_action, dtype=np.float32),
                    np.asarray(base_action, dtype=np.float32),
                ]
            ),
            np.asarray(raw_errors, dtype=np.float32)[anchor + source_slot],
            target_rms,
        )
        return residual
    if condition not in ("joint_permuted", "joint_alternating"):
        return np.asarray(scheduled[source_slot], dtype=np.float32).copy()
    sign = (
        -1.0
        if condition == "joint_alternating" and target_slot % 2
        else 1.0
    )
    residual, _ = solve_equalized_residual(
        base_action,
        np.asarray(raw_errors, dtype=np.float32)[anchor + source_slot],
        target_rms,
        sign=sign,
    )
    return residual


def quat_conjugate(quaternion: np.ndarray) -> np.ndarray:
    value = np.asarray(quaternion, dtype=np.float64)
    return np.asarray([-value[0], -value[1], -value[2], value[3]])


def quat_multiply(lhs: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    x1, y1, z1, w1 = np.asarray(lhs, dtype=np.float64)
    x2, y2, z2, w2 = np.asarray(rhs, dtype=np.float64)
    return np.asarray(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ]
    )


def quaternion_log_delta(current: np.ndarray, reference: np.ndarray) -> np.ndarray:
    current_q = np.asarray(current, dtype=np.float64)
    reference_q = np.asarray(reference, dtype=np.float64)
    current_q /= max(float(np.linalg.norm(current_q)), 1e-12)
    reference_q /= max(float(np.linalg.norm(reference_q)), 1e-12)
    relative = quat_multiply(current_q, quat_conjugate(reference_q))
    if relative[3] < 0.0:
        relative = -relative
    vector_norm = float(np.linalg.norm(relative[:3]))
    if vector_norm < 1e-12:
        return np.zeros(3, dtype=np.float64)
    angle = 2.0 * math.atan2(vector_norm, float(np.clip(relative[3], -1.0, 1.0)))
    return relative[:3] * (angle / vector_norm)


def signed_pose_response(
    current: Mapping[str, object], reference: Mapping[str, object]
) -> np.ndarray:
    """Whitened, signed physical response vector used for superposition."""

    output: List[np.ndarray] = [
        (np.asarray(current["eef_pos"]) - np.asarray(reference["eef_pos"])) / 0.01,
        quaternion_log_delta(
            np.asarray(current["eef_quat"]), np.asarray(reference["eef_quat"])
        )
        / math.radians(5.0),
        (np.asarray(current["gripper"]) - np.asarray(reference["gripper"])) / 0.01,
    ]
    current_names = {name: index for index, name in enumerate(current["object_names"])}
    reference_names = {name: index for index, name in enumerate(reference["object_names"])}
    for name in reference["object_names"]:
        if name not in current_names:
            raise ValueError(f"Object {name} missing from current observation")
        ci = current_names[name]
        ri = reference_names[name]
        output.append(
            (
                np.asarray(current["object_pos"])[ci]
                - np.asarray(reference["object_pos"])[ri]
            )
            / 0.01
        )
        output.append(
            quaternion_log_delta(
                np.asarray(current["object_quat"])[ci],
                np.asarray(reference["object_quat"])[ri],
            )
            / math.radians(5.0)
        )
    return np.concatenate(output).astype(np.float64)


def _reference_record(
    reference_root: Path,
    quant_root: Path,
    suite: str,
    task_id: int,
    init_index: int,
    stage: str,
) -> ReferenceRecord:
    reference = (
        Path(reference_root)
        / suite
        / f"task_{task_id:02d}"
        / f"init_{init_index:02d}_policyseed_0.h5"
    )
    quant = (
        Path(quant_root)
        / suite
        / f"task_{task_id:02d}"
        / f"init_{init_index:02d}"
        / "w4a4_replicate_0.h5"
    )
    if not reference.exists():
        return ReferenceRecord(
            suite, task_id, init_index, stage, str(reference), str(quant),
            "missing_reference", None, None, ()
        )
    with h5py.File(reference, "r") as handle:
        success = bool(handle.attrs.get("success", False))
        num_replans = int(
            handle.attrs.get("num_replans", len(handle["actions/fp"]))
        )
    if not success:
        status = "failed_reference"
        anchors: Tuple[int, ...] = ()
    else:
        try:
            anchors = anchors_for_length(num_replans)
            status = "ready" if quant.exists() else "missing_quant"
        except ValueError:
            anchors = ()
            status = "short_reference"
    return ReferenceRecord(
        suite, task_id, init_index, stage, str(reference), str(quant),
        status, success, num_replans, anchors
    )


def planned_records(reference_root: Path, quant_root: Path) -> List[ReferenceRecord]:
    records: List[ReferenceRecord] = []
    for task_id in range(10):
        spatial = deterministic_order(
            pilot_indices(task_id), "spatial-reference-order", task_id
        )
        for position, init_index in enumerate(spatial):
            stage = "spatial_discovery" if position < 3 else "spatial_expand"
            records.append(
                _reference_record(
                    reference_root, quant_root, "libero_spatial",
                    task_id, init_index, stage
                )
            )
        confirmation = deterministic_order(
            split_indices(task_id)["validation"], "libero10-reference-order", task_id
        )
        selected_confirmation: List[ReferenceRecord] = []
        for init_index in confirmation:
            candidate = _reference_record(
                reference_root, quant_root, "libero_10",
                task_id, init_index, "unresolved"
            )
            if candidate.status in ("failed_reference", "short_reference"):
                continue
            if candidate.status == "missing_reference":
                jax_reference = (
                    Path(reference_root).parent
                    / "jax_fp"
                    / "libero_10"
                    / f"task_{task_id:02d}"
                    / f"init_{init_index:02d}_policyseed_0.h5"
                )
                if jax_reference.exists():
                    with h5py.File(jax_reference, "r") as handle:
                        jax_success = bool(handle.attrs.get("success", False))
                        jax_length = int(
                            handle.attrs.get(
                                "num_replans", len(handle["actions/fp"])
                            )
                        )
                    try:
                        anchors_for_length(jax_length)
                    except ValueError:
                        jax_success = False
                    if not jax_success:
                        continue
            selected_confirmation.append(candidate)
            if len(selected_confirmation) == 5:
                break
        if len(selected_confirmation) < 5:
            raise RuntimeError(
                f"Task {task_id} has fewer than five preregistered eligible "
                "LIBERO-10 validation candidates"
            )
        for position, candidate in enumerate(selected_confirmation):
            stage = "libero10_confirm" if position < 3 else "libero10_expand"
            records.append(
                ReferenceRecord(
                    suite=candidate.suite,
                    task_id=candidate.task_id,
                    init_index=candidate.init_index,
                    stage=stage,
                    reference_file=candidate.reference_file,
                    quant_file=candidate.quant_file,
                    status=candidate.status,
                    success=candidate.success,
                    num_replans=candidate.num_replans,
                    anchors=candidate.anchors,
                )
            )
    return records


def resolve_reference_record(record: Mapping[str, object]) -> Dict[str, object]:
    """Resolve prerequisites using only the frozen file paths and FP eligibility rule."""

    resolved = dict(record)
    reference = Path(str(record["reference_file"]))
    quant = Path(str(record["quant_file"]))
    if not reference.exists():
        resolved.update(
            status="missing_reference", success=None, num_replans=None, anchors=[]
        )
        return resolved
    with h5py.File(reference, "r") as handle:
        success = bool(handle.attrs.get("success", False))
        num_replans = int(
            handle.attrs.get("num_replans", len(handle["actions/fp"]))
        )
    if not success:
        resolved.update(
            status="failed_reference",
            success=False,
            num_replans=num_replans,
            anchors=[],
        )
        return resolved
    try:
        anchors = list(anchors_for_length(num_replans))
    except ValueError:
        resolved.update(
            status="short_reference",
            success=True,
            num_replans=num_replans,
            anchors=[],
        )
        return resolved
    resolved.update(
        status="ready" if quant.exists() else "missing_quant",
        success=True,
        num_replans=num_replans,
        anchors=anchors,
    )
    return resolved


def _dose_reachability(
    records: Iterable[ReferenceRecord],
    dose: float,
    action_cache: Mapping[Tuple[str, str], Tuple[np.ndarray, np.ndarray]] | None = None,
) -> Dict[str, object]:
    attempted = 0
    reachable = 0
    failures: List[Dict[str, object]] = []
    for record in records:
        if record.suite != "libero_spatial" or record.status != "ready":
            continue
        cache_key = (record.reference_file, record.quant_file)
        if action_cache is not None and cache_key in action_cache:
            actions, errors = action_cache[cache_key]
        else:
            with h5py.File(record.reference_file, "r") as handle:
                actions = np.asarray(handle["actions/fp"], dtype=np.float32)
            with h5py.File(record.quant_file, "r") as handle:
                errors = (
                    np.asarray(handle["actions/open_corrupted"], dtype=np.float32)
                    - np.asarray(handle["actions/open_fp"], dtype=np.float32)
                )
        for anchor in record.anchors:
            canonical: List[np.ndarray | None] = []
            canonical_errors: List[str] = []
            for slot in range(SEQUENCE_REPLANS):
                try:
                    residual, _ = solve_equalized_residual(
                        actions[anchor + slot],
                        errors[anchor + slot],
                        dose,
                    )
                    canonical.append(residual)
                    canonical_errors.append("")
                except ValueError as error:
                    canonical.append(None)
                    canonical_errors.append(str(error))

            permutation = deterministic_derangement(
                SEQUENCE_REPLANS, record.task_id, record.init_index, anchor
            )
            condition_counts = {
                **{f"impulse_{slot}": 1 for slot in range(SEQUENCE_REPLANS)},
                "joint_ordered": SEQUENCE_REPLANS,
                "joint_permuted": SEQUENCE_REPLANS,
                "joint_alternating": SEQUENCE_REPLANS,
                "observation_clamped": SEQUENCE_REPLANS,
                "history_cut": 1,
            }
            for condition, active_count in condition_counts.items():
                attempted += active_count
                try:
                    if condition.startswith("impulse_"):
                        required = [int(condition.rsplit("_", 1)[1])]
                    elif condition == "history_cut":
                        required = [SEQUENCE_REPLANS - 1]
                    else:
                        required = list(range(SEQUENCE_REPLANS))
                    for slot in required:
                        if canonical[slot] is None:
                            raise ValueError(canonical_errors[slot])
                    if condition == "joint_permuted":
                        for target_slot, source_slot in enumerate(permutation):
                            solve_equalized_residual(
                                actions[anchor + target_slot],
                                errors[anchor + source_slot],
                                dose,
                            )
                    elif condition == "joint_alternating":
                        for slot in range(SEQUENCE_REPLANS):
                            solve_equalized_residual(
                                actions[anchor + slot],
                                errors[anchor + slot],
                                dose,
                                sign=-1.0 if slot % 2 else 1.0,
                            )
                    reachable += active_count
                except ValueError as error:
                    if len(failures) < 50:
                        failures.append(
                            {
                                "task_id": record.task_id,
                                "init_index": record.init_index,
                                "anchor": anchor,
                                "condition": condition,
                                "active_injections": active_count,
                                "error": str(error),
                            }
                        )
    fraction = float(reachable / attempted) if attempted else 0.0
    return {
        "dose": float(dose),
        "attempted": attempted,
        "reachable": reachable,
        "fraction": fraction,
        "failures": failures,
    }


def build_manifest(
    dyq_root: Path,
    output_root: Path,
    checkpoint: Path | None = None,
) -> Dict[str, object]:
    dyq_root = Path(dyq_root).resolve()
    output_root = Path(output_root).resolve()
    legacy_root = dyq_root / "runs" / "analysis1"
    reference_root = legacy_root / "data" / "references" / "torch_fp"
    quant_root = legacy_root / "data" / "branches" / "quantization"
    records = planned_records(reference_root, quant_root)
    action_cache: Dict[Tuple[str, str], Tuple[np.ndarray, np.ndarray]] = {}
    for record in records:
        if record.suite != "libero_spatial" or record.status != "ready":
            continue
        with h5py.File(record.reference_file, "r") as handle:
            actions = np.asarray(handle["actions/fp"], dtype=np.float32)
        with h5py.File(record.quant_file, "r") as handle:
            errors = (
                np.asarray(handle["actions/open_corrupted"], dtype=np.float32)
                - np.asarray(handle["actions/open_fp"], dtype=np.float32)
            )
        action_cache[(record.reference_file, record.quant_file)] = (actions, errors)
    reachability = [
        _dose_reachability(records, dose, action_cache)
        for dose in (PRIMARY_DOSE,) + DOSE_FALLBACKS
    ]
    selected = next(
        (
            item["dose"]
            for item in reachability
            if item["attempted"] > 0
            and item["fraction"] >= MIN_REACHABLE_FRACTION
        ),
        None,
    )
    existing_results = sorted(
        str(path.relative_to(output_root))
        for path in output_root.glob("data/**/*.h5")
    ) if output_root.exists() else []
    manifest: Dict[str, object] = {
        "schema": MANIFEST_SCHEMA,
        "protocol_version": PROTOCOL_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dyq_root": str(dyq_root),
        "output_root": str(output_root),
        "reference_root": str(reference_root),
        "quant_root": str(quant_root),
        "upstream_openpi_git_sha": upstream_git_sha(dyq_root / "upstream" / "openpi"),
        "analysis1_source_sha256": source_tree_sha256(dyq_root / "analysis1"),
        "checkpoint": str(checkpoint.resolve()) if checkpoint else "",
        "checkpoint_sha256": sha256_path(checkpoint) if checkpoint else "",
        "constants": {
            "sequence_replans": SEQUENCE_REPLANS,
            "response_replans": RESPONSE_REPLANS,
            "anchor_fractions": list(ANCHOR_FRACTIONS),
            "branches": list(BRANCHES),
            "primary_dose": PRIMARY_DOSE,
            "dose_fallbacks": list(DOSE_FALLBACKS),
            "selected_dose": float(selected) if selected is not None else None,
            "minimum_reachable_fraction": MIN_REACHABLE_FRACTION,
            "injection_tolerance": INJECTION_TOLERANCE,
            "state_tolerance": STATE_TOLERANCE,
            "render_tolerance_uint8": RENDER_TOLERANCE_UINT8,
            "randomization_namespace": RANDOMIZATION_NAMESPACE,
            "bootstrap_replicates": 10_000,
            "bootstrap_hierarchy": ["task_id", "init_index"],
        },
        "dose_reachability": reachability,
        "records": [record.to_dict() for record in records],
        "selection_policy": {
            "spatial": "SHA-256 order of the five frozen pilot states; first 3 discovery, last 2 expansion",
            "libero10": "SHA-256 order of frozen validation split; first 3 confirmation, next 2 expansion",
            "replacement": "only failed/short FP references; next candidate in frozen order; never mechanism outcome",
        },
        "result_access_audit": {
            "result_h5_count_before_freeze": len(existing_results),
            "result_files_before_freeze": existing_results,
            "passed": len(existing_results) == 0,
        },
        "preflight": {
            "passed": selected is not None,
            "stop_reason": (
                ""
                if selected is not None
                else (
                    "None of the preregistered doses reaches 95% while preserving "
                    "the frozen v2 clipping-aware direction/energy controls"
                )
            ),
            "rollout_authorized": selected is not None,
        },
    }
    manifest["protocol_sha256"] = sha256_json(
        {key: value for key, value in manifest.items() if key not in ("created_at_utc", "protocol_sha256")}
    )
    return manifest


def write_frozen_manifest(path: Path, manifest: Mapping[str, object]) -> None:
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"Frozen manifest already exists: {path}")
    if not bool(manifest["result_access_audit"]["passed"]):
        raise RuntimeError("Cannot freeze a new protocol after result HDF5 files exist")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("x", encoding="utf-8") as handle:
        json.dump(dict(manifest), handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def load_frozen_manifest(path: Path) -> Dict[str, object]:
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    if manifest.get("schema") != MANIFEST_SCHEMA:
        raise ValueError(f"Unexpected manifest schema: {manifest.get('schema')}")
    expected = sha256_json(
        {
            key: value
            for key, value in manifest.items()
            if key not in ("created_at_utc", "protocol_sha256")
        }
    )
    if manifest.get("protocol_sha256") != expected:
        raise ValueError("Frozen manifest SHA-256 does not match its content")
    return manifest
