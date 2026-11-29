"""Pinned LIBERO environment helpers without modifying upstream code."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np
from openpi_client import image_tools
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv, SegmentationRenderEnv

from analysis1.constants import ENV_IMAGE_SIZE, IMAGE_SIZE
from analysis1.geometry import extract_pose
from analysis1.libero_image_preprocess import resize_flipped_libero_camera


LIBERO_DUMMY_ACTION = np.asarray([0.0] * 6 + [-1.0], dtype=np.float32)


def quaternion_to_axis_angle(quaternion: np.ndarray) -> np.ndarray:
    """LIBERO/robosuite-compatible xyzw quaternion to axis-angle."""

    quat = np.asarray(quaternion, dtype=np.float64).copy()
    quat[3] = np.clip(quat[3], -1.0, 1.0)
    denominator = math.sqrt(max(0.0, 1.0 - quat[3] * quat[3]))
    if math.isclose(denominator, 0.0):
        return np.zeros(3, dtype=np.float64)
    return quat[:3] * (2.0 * math.acos(float(quat[3])) / denominator)


def make_suite(name: str):
    benchmark_dict = benchmark.get_benchmark_dict()
    if name not in benchmark_dict:
        raise ValueError(f"Unknown LIBERO task suite: {name}")
    return benchmark_dict[name]()


def make_environment(task, seed: int):
    bddl_path = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env = OffScreenRenderEnv(
        bddl_file_name=bddl_path,
        camera_heights=ENV_IMAGE_SIZE,
        camera_widths=ENV_IMAGE_SIZE,
    )
    env.seed(seed)
    return env


def make_segmentation_environment(task, seed: int):
    """Create the same RGB environment with additional instance masks.

    The caller must audit RGB equality against the ordinary reference render;
    segmentation is privileged analysis data and is never part of a policy
    request or runtime candidate.
    """

    bddl_path = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env = SegmentationRenderEnv(
        bddl_file_name=bddl_path,
        camera_heights=ENV_IMAGE_SIZE,
        camera_widths=ENV_IMAGE_SIZE,
        camera_names=["agentview", "robot0_eye_in_hand"],
        camera_segmentations="instance",
    )
    env.seed(seed)
    return env


def _policy_state(observation: Mapping[str, np.ndarray]) -> np.ndarray:
    state = np.concatenate(
        (
            np.asarray(observation["robot0_eef_pos"]),
            quaternion_to_axis_angle(np.asarray(observation["robot0_eef_quat"])),
            np.asarray(observation["robot0_gripper_qpos"]),
        )
    ).astype(np.float32)
    if state.shape != (8,):
        raise ValueError(f"Unexpected LIBERO policy state shape: {state.shape}")
    return state


def policy_observation(observation: Mapping[str, np.ndarray], prompt: str) -> Dict[str, object]:
    image = resize_flipped_libero_camera(observation["agentview_image"])
    wrist = resize_flipped_libero_camera(observation["robot0_eye_in_hand_image"])
    return {
        "observation/image": image,
        "observation/wrist_image": wrist,
        "observation/state": _policy_state(observation),
        "prompt": str(prompt),
    }


def official_policy_observation(
    observation: Mapping[str, np.ndarray], prompt: str
) -> Dict[str, object]:
    """Construct a request exactly like the upstream OpenPI LIBERO client.

    The deliberately unoptimized NumPy flips and ``image_tools`` calls make
    client preprocessing a frozen part of model-inference-only comparisons.
    """

    image = np.ascontiguousarray(observation["agentview_image"][::-1, ::-1])
    wrist = np.ascontiguousarray(
        observation["robot0_eye_in_hand_image"][::-1, ::-1]
    )
    image = image_tools.convert_to_uint8(
        image_tools.resize_with_pad(image, IMAGE_SIZE, IMAGE_SIZE)
    )
    wrist = image_tools.convert_to_uint8(
        image_tools.resize_with_pad(wrist, IMAGE_SIZE, IMAGE_SIZE)
    )
    return {
        "observation/image": image,
        "observation/wrist_image": wrist,
        "observation/state": _policy_state(observation),
        "prompt": str(prompt),
    }


def raw_policy_observation(
    observation: Mapping[str, np.ndarray], prompt: str
) -> Dict[str, object]:
    """Return unresized LIBERO cameras for server-side exact preprocessing."""

    image = np.asarray(observation["agentview_image"], dtype=np.uint8)
    wrist = np.asarray(observation["robot0_eye_in_hand_image"], dtype=np.uint8)
    expected = (ENV_IMAGE_SIZE, ENV_IMAGE_SIZE, 3)
    if image.shape != expected or wrist.shape != expected:
        raise ValueError(
            f"Unexpected raw LIBERO camera shapes: {image.shape}, {wrist.shape}"
        )
    return {
        "observation/image": image,
        "observation/wrist_image": wrist,
        "observation/state": _policy_state(observation),
        "prompt": str(prompt),
    }


def restore_observation(arrays: Mapping[str, np.ndarray], index: int, prompt: str) -> Dict[str, object]:
    return {
        "observation/image": np.asarray(arrays["policy/image"][index], dtype=np.uint8),
        "observation/wrist_image": np.asarray(arrays["policy/wrist_image"][index], dtype=np.uint8),
        "observation/state": np.asarray(arrays["policy/state"][index], dtype=np.float32),
        "prompt": str(prompt),
    }


def pose_to_arrays(poses: Sequence[Mapping[str, object]]) -> Tuple[Dict[str, np.ndarray], List[str]]:
    if not poses:
        return {}, []
    names = list(poses[0]["object_names"])
    arrays = {
        "pose/eef_pos": np.stack([np.asarray(pose["eef_pos"]) for pose in poses]),
        "pose/eef_quat": np.stack([np.asarray(pose["eef_quat"]) for pose in poses]),
        "pose/gripper": np.stack([np.asarray(pose["gripper"]) for pose in poses]),
        "pose/object_pos": np.stack([np.asarray(pose["object_pos"]) for pose in poses]),
        "pose/object_quat": np.stack([np.asarray(pose["object_quat"]) for pose in poses]),
    }
    return arrays, names


def arrays_to_pose(arrays: Mapping[str, np.ndarray], index: int, prefix: str = "pose") -> Dict[str, object]:
    names_key = f"{prefix}/object_names"
    names = [str(name) for name in arrays[names_key]]
    return {
        "eef_pos": np.asarray(arrays[f"{prefix}/eef_pos"][index]),
        "eef_quat": np.asarray(arrays[f"{prefix}/eef_quat"][index]),
        "gripper": np.asarray(arrays[f"{prefix}/gripper"][index]),
        "object_names": names,
        "object_pos": np.asarray(arrays[f"{prefix}/object_pos"][index]),
        "object_quat": np.asarray(arrays[f"{prefix}/object_quat"][index]),
    }


def current_pose(observation: Mapping[str, np.ndarray], object_names: Sequence[str] | None = None):
    return extract_pose(observation, object_names=object_names)
