"""Action and pose geometry used by collection and offline analysis."""

from __future__ import annotations

import math
from typing import Dict, Iterable, Mapping, Tuple

import numpy as np

from analysis1.constants import ACTION_SCALES, CONTINUOUS_ACTION_DIMS, REPLAN_STEPS


def quaternion_geodesic_rad(lhs: np.ndarray, rhs: np.ndarray) -> float:
    """Sign-invariant geodesic angle between two quaternions."""

    q1 = np.asarray(lhs, dtype=np.float64)
    q2 = np.asarray(rhs, dtype=np.float64)
    q1 /= max(float(np.linalg.norm(q1)), 1e-12)
    q2 /= max(float(np.linalg.norm(q2)), 1e-12)
    dot = float(np.clip(abs(np.dot(q1, q2)), 0.0, 1.0))
    return 2.0 * math.acos(dot)


def normalized_action_rms(lhs: np.ndarray, rhs: np.ndarray, prefix_only: bool = True) -> float:
    """RMS action error over the six continuous controller dimensions."""

    a = np.asarray(lhs, dtype=np.float64)
    b = np.asarray(rhs, dtype=np.float64)
    if prefix_only:
        a = a[:REPLAN_STEPS]
        b = b[:REPLAN_STEPS]
    diff = (a[..., :CONTINUOUS_ACTION_DIMS] - b[..., :CONTINUOUS_ACTION_DIMS]) / ACTION_SCALES
    return float(np.sqrt(np.mean(np.square(diff))))


def overlap_rms(previous: np.ndarray, current: np.ndarray) -> float:
    """TCE-style RMS discrepancy of the H-R=5 overlapping actions."""

    prev = np.asarray(previous, dtype=np.float64)
    curr = np.asarray(current, dtype=np.float64)
    if prev.shape[0] < 2 * REPLAN_STEPS or curr.shape[0] < REPLAN_STEPS:
        raise ValueError("Expected action chunks with H=10 and R=5")
    diff = (
        prev[REPLAN_STEPS : 2 * REPLAN_STEPS, :CONTINUOUS_ACTION_DIMS]
        - curr[:REPLAN_STEPS, :CONTINUOUS_ACTION_DIMS]
    ) / ACTION_SCALES
    return float(np.sqrt(np.mean(np.square(diff))))


def action_speed(chunk: np.ndarray) -> float:
    """Normalized within-prefix action speed used for QTEA conditioning."""

    actions = np.asarray(chunk, dtype=np.float64)[:REPLAN_STEPS, :CONTINUOUS_ACTION_DIMS]
    if actions.shape[0] < 2:
        return 0.0
    velocity = np.diff(actions, axis=0) / ACTION_SCALES
    return float(np.sqrt(np.mean(np.square(velocity))))


def action_motion_energy(chunk: np.ndarray) -> float:
    """Joint normalized action magnitude/speed used only for three motion bins."""

    actions = np.asarray(chunk, dtype=np.float64)[:REPLAN_STEPS, :CONTINUOUS_ACTION_DIMS]
    normalized = actions / ACTION_SCALES
    magnitude = float(np.sqrt(np.mean(np.square(normalized))))
    speed = action_speed(chunk)
    return float(np.sqrt(magnitude * magnitude + speed * speed))


def extract_pose(observation: Mapping[str, np.ndarray], object_names: Iterable[str] | None = None) -> Dict[str, object]:
    """Extract EEF, gripper, and absolute object poses from a LIBERO observation."""

    if object_names is None:
        names = sorted(
            key[: -len("_pos")]
            for key in observation
            if key.endswith("_pos")
            and not key.startswith("robot0_")
            and "_to_robot" not in key
            and f"{key[:-len('_pos')]}_quat" in observation
        )
    else:
        names = list(object_names)

    positions = []
    quaternions = []
    valid_names = []
    for name in names:
        pos_key = f"{name}_pos"
        quat_key = f"{name}_quat"
        if pos_key in observation and quat_key in observation:
            valid_names.append(name)
            positions.append(np.asarray(observation[pos_key], dtype=np.float64))
            quaternions.append(np.asarray(observation[quat_key], dtype=np.float64))

    return {
        "eef_pos": np.asarray(observation["robot0_eef_pos"], dtype=np.float64),
        "eef_quat": np.asarray(observation["robot0_eef_quat"], dtype=np.float64),
        "gripper": np.asarray(observation["robot0_gripper_qpos"], dtype=np.float64),
        "object_names": valid_names,
        "object_pos": np.stack(positions) if positions else np.empty((0, 3), dtype=np.float64),
        "object_quat": np.stack(quaternions) if quaternions else np.empty((0, 4), dtype=np.float64),
    }


def pose_drift(current: Mapping[str, object], reference: Mapping[str, object]) -> Dict[str, float]:
    """Compute physically interpretable and composite pose drift."""

    eef_pos_m = float(
        np.linalg.norm(np.asarray(current["eef_pos"]) - np.asarray(reference["eef_pos"]))
    )
    eef_rot_rad = quaternion_geodesic_rad(
        np.asarray(current["eef_quat"]), np.asarray(reference["eef_quat"])
    )

    ref_names = list(reference["object_names"])
    cur_names = list(current["object_names"])
    ref_index = {name: idx for idx, name in enumerate(ref_names)}
    cur_index = {name: idx for idx, name in enumerate(cur_names)}
    common = sorted(set(ref_index).intersection(cur_index))

    object_pos_m = []
    object_rot_rad = []
    for name in common:
        ri = ref_index[name]
        ci = cur_index[name]
        object_pos_m.append(
            float(
                np.linalg.norm(
                    np.asarray(current["object_pos"])[ci] - np.asarray(reference["object_pos"])[ri]
                )
            )
        )
        object_rot_rad.append(
            quaternion_geodesic_rad(
                np.asarray(current["object_quat"])[ci], np.asarray(reference["object_quat"])[ri]
            )
        )

    normalized_components = [eef_pos_m / 0.01, eef_rot_rad / math.radians(5.0)]
    for pos, rot in zip(object_pos_m, object_rot_rad):
        normalized_components.extend([pos / 0.01, rot / math.radians(5.0)])
    composite = float(np.sqrt(np.mean(np.square(normalized_components))))
    gripper_l2 = float(
        np.linalg.norm(np.asarray(current["gripper"]) - np.asarray(reference["gripper"]))
    )
    return {
        "pose_drift": composite,
        "eef_pos_cm": eef_pos_m * 100.0,
        "eef_rot_deg": math.degrees(eef_rot_rad),
        "object_pos_cm_mean": float(np.mean(object_pos_m) * 100.0) if object_pos_m else 0.0,
        "object_rot_deg_mean": float(np.mean(np.degrees(object_rot_rad))) if object_rot_rad else 0.0,
        "gripper_l2": gripper_l2,
        "num_objects": float(len(common)),
    }


def decomposition_residual(
    total: np.ndarray, direct: np.ndarray, feedback: np.ndarray
) -> Tuple[float, np.ndarray]:
    """Return max residual for the vector identity total=direct+feedback."""

    residual = np.asarray(total) - np.asarray(direct) - np.asarray(feedback)
    return float(np.max(np.abs(residual))), residual
