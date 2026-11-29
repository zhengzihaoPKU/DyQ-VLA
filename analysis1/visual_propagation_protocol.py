"""Frozen protocol helpers for visual propagation and accumulation analysis.

The module contains no LIBERO or policy imports.  It owns the result-blind
decisions shared by collection, analysis, plotting, and tests.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Mapping, Sequence, Tuple

import numpy as np
from PIL import Image

from analysis1.constants import (
    ACTION_HORIZON,
    ACTION_SCALES,
    CONTINUOUS_ACTION_DIMS,
    MODEL_ACTION_DIM,
    REPLAN_STEPS,
    stable_seed,
)
from analysis1.mechanism_protocol import sha256_file, sha256_json


PROTOCOL_VERSION = "analysis1-visual-propagation-v1"
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "runs/analysis1_visual_propagation_v1"
DEFAULT_SOURCE_MANIFEST = (
    Path(__file__).resolve().parents[1] / "runs/analysis1_mechanism_v6/manifests/protocol.json"
)
BACKGROUND_NAMES = ("reference", "history_cut", "joint_ordered")
EVALUATION_LOCALS = (4, 7, 10)
MAIN_PULSE_NRMSE = 0.08
FALLBACK_PULSE_NRMSE = 0.03
LINEARITY_AUDIT_NRMSE = 0.03
LINEARITY_AUDIT_COUNT = 20
PULSE_TOLERANCE = 1e-6
STATE_TOLERANCE = 1e-6
RENDER_TOLERANCE_UINT8 = 1
TRANSFORM_PIXELS = 2
ZOOM_FACTORS = (0.98, 1.02)
TRANSFORM_SPECS = (
    ("base", "translate_x"),
    ("base", "translate_y"),
    ("base", "zoom"),
    ("wrist", "translate_x"),
    ("wrist", "translate_y"),
    ("wrist", "zoom"),
)
BOOTSTRAP_REPLICATES = 10_000
BOOTSTRAP_SEED = 20260731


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


def action_vector(chunk: np.ndarray) -> np.ndarray:
    value = np.asarray(chunk, dtype=np.float64)
    return (
        value[:REPLAN_STEPS, :CONTINUOUS_ACTION_DIMS]
        / ACTION_SCALES[None, :]
    ).reshape(-1)


def action_difference_vector(lhs: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    return action_vector(np.asarray(lhs) - np.asarray(rhs))


def normalized_action_l2(chunk: np.ndarray) -> float:
    return float(np.linalg.norm(action_vector(chunk)))


def normalized_action_rms(chunk: np.ndarray) -> float:
    vector = action_vector(chunk)
    return float(np.sqrt(np.mean(np.square(vector))))


def solve_symmetric_pulse(
    base: np.ndarray,
    raw_direction: np.ndarray,
    target_nrms: float,
) -> Tuple[np.ndarray, float]:
    """Construct one exact, clipping-free pulse feasible with both signs."""

    action = np.asarray(base, dtype=np.float64)
    raw = np.asarray(raw_direction, dtype=np.float64)
    if action.shape != (ACTION_HORIZON, 7) or raw.shape != (ACTION_HORIZON, 7):
        raise ValueError(f"Expected (10,7) base/direction, got {action.shape}/{raw.shape}")
    if target_nrms <= 0.0:
        raise ValueError("target_nrms must be positive")
    direction = np.zeros_like(raw)
    direction[:REPLAN_STEPS, :CONTINUOUS_ACTION_DIMS] = raw[
        :REPLAN_STEPS, :CONTINUOUS_ACTION_DIMS
    ]
    current = normalized_action_rms(direction)
    if current < 1e-10:
        raise ValueError("Cannot construct a pulse from a near-zero direction")
    pulse = direction * (float(target_nrms) / current)
    plus = action + pulse
    minus = action - pulse
    if (
        np.max(np.abs(plus[:, :CONTINUOUS_ACTION_DIMS])) > 1.0 + 1e-12
        or np.max(np.abs(minus[:, :CONTINUOUS_ACTION_DIMS])) > 1.0 + 1e-12
    ):
        raise ValueError(f"Symmetric target nRMSE {target_nrms} is infeasible")
    pulse[:, 6] = 0.0
    measured = normalized_action_rms(pulse)
    if abs(measured - target_nrms) >= PULSE_TOLERANCE:
        raise AssertionError(
            f"Symmetric pulse error {abs(measured - target_nrms)} exceeds tolerance"
        )
    return pulse.astype(np.float32), measured


def select_symmetric_pulse(
    base: np.ndarray,
    raw_direction: np.ndarray,
    doses: Sequence[float] = (MAIN_PULSE_NRMSE, FALLBACK_PULSE_NRMSE),
) -> Tuple[np.ndarray, float]:
    errors = []
    for dose in doses:
        try:
            return solve_symmetric_pulse(base, raw_direction, float(dose))
        except ValueError as error:
            errors.append(str(error))
    raise ValueError("No symmetric pulse dose is feasible: " + "; ".join(errors))


def select_symmetric_pulse_or_exclude(
    base: np.ndarray,
    raw_direction: np.ndarray,
    doses: Sequence[float] = (MAIN_PULSE_NRMSE, FALLBACK_PULSE_NRMSE),
) -> Tuple[np.ndarray, float, bool, str]:
    """Apply the frozen dose fallback, or mark this time point as excluded.

    The preregistered protocol says that a direction which cannot realize either
    sign at 0.08 nRMSE, nor at the frozen 0.03 fallback, is excluded before any
    response is observed.  Returning an explicit validity bit lets collection
    retain the pulse-independent drift and runtime candidates without silently
    changing the direction or dose.
    """

    try:
        pulse, dose = select_symmetric_pulse(base, raw_direction, doses=doses)
        return pulse, dose, True, ""
    except ValueError as error:
        return (
            np.zeros_like(np.asarray(raw_direction), dtype=np.float32),
            float("nan"),
            False,
            str(error),
        )


def fixed_diagnostic_noise(task_id: int, init_index: int, anchor: int, local: int) -> np.ndarray:
    seed = stable_seed(
        PROTOCOL_VERSION, "pulse-policy-noise", task_id, init_index, anchor, local
    )
    rng = np.random.default_rng(seed)
    return rng.standard_normal((ACTION_HORIZON, MODEL_ACTION_DIM), dtype=np.float32)


def fixed_dispersion_noises() -> np.ndarray:
    values = []
    for index in range(2):
        rng = np.random.default_rng(stable_seed(PROTOCOL_VERSION, "dispersion", index))
        value = rng.standard_normal(
            (ACTION_HORIZON, MODEL_ACTION_DIM), dtype=np.float32
        )
        values.extend((value, -value))
    return np.stack(values)


def _translate(image: np.ndarray, dx: int, dy: int) -> np.ndarray:
    value = np.asarray(image, dtype=np.uint8)
    pad_x = abs(int(dx))
    pad_y = abs(int(dy))
    padded = np.pad(
        value,
        ((pad_y, pad_y), (pad_x, pad_x), (0, 0)),
        mode="reflect",
    )
    start_y = pad_y - int(dy)
    start_x = pad_x - int(dx)
    return np.ascontiguousarray(
        padded[start_y : start_y + value.shape[0], start_x : start_x + value.shape[1]]
    )


def _zoom(image: np.ndarray, factor: float) -> np.ndarray:
    value = np.asarray(image, dtype=np.uint8)
    height, width = value.shape[:2]
    resized = np.asarray(
        Image.fromarray(value).resize(
            (max(1, int(round(width * factor))), max(1, int(round(height * factor)))),
            resample=Image.Resampling.BILINEAR,
        ),
        dtype=np.uint8,
    )
    if factor >= 1.0:
        y0 = (resized.shape[0] - height) // 2
        x0 = (resized.shape[1] - width) // 2
        return np.ascontiguousarray(resized[y0 : y0 + height, x0 : x0 + width])
    pad_y = height - resized.shape[0]
    pad_x = width - resized.shape[1]
    return np.ascontiguousarray(
        np.pad(
            resized,
            (
                (pad_y // 2, pad_y - pad_y // 2),
                (pad_x // 2, pad_x - pad_x // 2),
                (0, 0),
            ),
            mode="reflect",
        )
    )


def transform_observation(
    observation: Mapping[str, object],
    camera: str,
    transform: str,
    sign: int,
) -> Dict[str, object]:
    if camera not in ("base", "wrist"):
        raise ValueError(f"Unknown camera: {camera}")
    if transform not in ("translate_x", "translate_y", "zoom"):
        raise ValueError(f"Unknown visual transform: {transform}")
    if sign not in (-1, 1):
        raise ValueError("Transform sign must be -1 or +1")
    result: Dict[str, object] = {
        "observation/image": np.asarray(observation["observation/image"]).copy(),
        "observation/wrist_image": np.asarray(
            observation["observation/wrist_image"]
        ).copy(),
        "observation/state": np.asarray(
            observation["observation/state"], dtype=np.float32
        ).copy(),
        "prompt": str(observation["prompt"]),
    }
    key = "observation/image" if camera == "base" else "observation/wrist_image"
    image = np.asarray(result[key], dtype=np.uint8)
    if transform == "translate_x":
        result[key] = _translate(image, sign * TRANSFORM_PIXELS, 0)
    elif transform == "translate_y":
        result[key] = _translate(image, 0, sign * TRANSFORM_PIXELS)
    else:
        result[key] = _zoom(image, ZOOM_FACTORS[1 if sign > 0 else 0])
    return result


def visual_grid(payload: Mapping[str, object]) -> np.ndarray:
    if not bool(payload.get("enabled", False)):
        raise ValueError("Visual monitor payload is disabled")
    value = np.asarray(payload["grid"], dtype=np.float32)
    if value.ndim != 3 or value.shape[1] != 16:
        raise ValueError(f"Expected [image_slot,16,width] visual grid, got {value.shape}")
    # OpenPI's LIBERO adapter emits base, left-wrist, and a masked zero
    # right-wrist pad in a fixed order.  The projector precedes the attention
    # mask, so the read-only hook observes all three calls.  Keeping the
    # constant padded slot is harmless for feature differences and curvature.
    if value.shape[0] != 3:
        raise ValueError(f"Expected three OpenPI image slots, got {value.shape[0]}")
    return value


def visual_curvature(previous2: np.ndarray, previous1: np.ndarray, current: np.ndarray) -> float:
    p2 = np.asarray(previous2, dtype=np.float64)
    p1 = np.asarray(previous1, dtype=np.float64)
    now = np.asarray(current, dtype=np.float64)
    if p2.shape != p1.shape or p1.shape != now.shape:
        raise ValueError("Visual curvature inputs must have identical shapes")
    numerator = float(np.linalg.norm(now - 2.0 * p1 + p2))
    denominator = float(np.linalg.norm(now - p1) + np.linalg.norm(p1 - p2))
    return numerator / (denominator + 1e-12)


def action_dispersion(actions: np.ndarray) -> float:
    value = np.asarray(actions, dtype=np.float64)
    if value.ndim != 3 or value.shape[1:] != (ACTION_HORIZON, 7):
        raise ValueError(f"Expected [sample,10,7] actions, got {value.shape}")
    vectors = np.stack([action_vector(chunk) for chunk in value])
    centered = vectors - np.mean(vectors, axis=0, keepdims=True)
    return float(np.sqrt(np.mean(np.sum(np.square(centered), axis=1))))


def camera_shapley(
    minus: np.ndarray,
    plus_base: np.ndarray,
    plus_wrist: np.ndarray,
    plus: np.ndarray,
) -> np.ndarray:
    """Return base/wrist projections whose sum reconstructs total response."""

    mm = action_vector(minus)
    pm = action_vector(plus_base)
    mp = action_vector(plus_wrist)
    pp = action_vector(plus)
    base = 0.5 * ((pm - mm) + (pp - mp))
    wrist = 0.5 * ((mp - mm) + (pp - pm))
    total = pp - mm
    denominator = float(np.dot(total, total)) + 1e-12
    return np.asarray(
        [
            float(np.dot(total, base) / denominator),
            float(np.dot(total, wrist) / denominator),
        ],
        dtype=np.float64,
    )


def _source_records(source: Mapping[str, object], stage: str) -> list[Mapping[str, object]]:
    return [
        record
        for record in source["records"]
        if record["suite"] == "libero_spatial"
        and record["stage"] == stage
        and record["status"] == "ready"
    ]


def _record_payload(
    record: Mapping[str, object], source_root: Path, stage: str
) -> Dict[str, object]:
    base = (
        source_root
        / "data"
        / str(record["stage"])
        / "libero_spatial"
        / f"task_{int(record['task_id']):02d}"
        / f"init_{int(record['init_index']):02d}"
    )
    branch_files = {
        str(anchor): {
            condition: str(base / f"anchor_{int(anchor):03d}" / f"{condition}.h5")
            for condition in ("history_cut", "joint_ordered")
        }
        for anchor in record["anchors"]
    }
    ready = all(
        Path(path).exists()
        for by_condition in branch_files.values()
        for path in by_condition.values()
    )
    return {
        "stage": stage,
        "source_stage": str(record["stage"]),
        "suite": "libero_spatial",
        "task_id": int(record["task_id"]),
        "init_index": int(record["init_index"]),
        "anchors": [int(value) for value in record["anchors"]],
        "reference_file": str(record["reference_file"]),
        "quant_file": str(record["quant_file"]),
        "branch_files": branch_files,
        "branch_files_ready": bool(ready),
    }


def build_manifest(
    output_root: Path = DEFAULT_OUTPUT,
    source_manifest: Path = DEFAULT_SOURCE_MANIFEST,
) -> Dict[str, object]:
    source_path = Path(source_manifest).resolve()
    source = json.loads(source_path.read_text(encoding="utf-8"))
    source_root = Path(str(source["output_root"]))
    discovery = _source_records(source, "spatial_discovery")
    expansion = _source_records(source, "spatial_expand")
    if len(discovery) != 30 or len(expansion) != 20:
        raise RuntimeError(
            f"Expected 30 discovery and 20 expansion records, got "
            f"{len(discovery)}/{len(expansion)}"
        )
    first_by_task: Dict[int, Mapping[str, object]] = {}
    for record in discovery:
        first_by_task.setdefault(int(record["task_id"]), record)
    if sorted(first_by_task) != list(range(10)):
        raise RuntimeError("Mechanism pilot does not cover all ten Spatial tasks")
    records = []
    for record in discovery:
        stage = (
            "mechanism_pilot"
            if record is first_by_task[int(record["task_id"])]
            else "mechanism_development"
        )
        records.append(_record_payload(record, source_root, stage))
    records.extend(
        _record_payload(record, source_root, "spatial_validation")
        for record in expansion
    )
    units = [
        (int(record["task_id"]), int(record["init_index"]), int(anchor), int(local))
        for record in records
        if record["stage"] == "mechanism_pilot"
        for anchor in record["anchors"]
        for local in EVALUATION_LOCALS
    ]
    ordered_units = sorted(
        units,
        key=lambda unit: stable_seed(PROTOCOL_VERSION, "linearity-audit", *unit),
    )
    linearity = [list(unit) for unit in ordered_units[:LINEARITY_AUDIT_COUNT]]
    dispersion = fixed_dispersion_noises()
    manifest: Dict[str, object] = {
        "protocol_version": PROTOCOL_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "output_root": str(Path(output_root).resolve()),
        "source_manifest": str(source_path),
        "source_manifest_sha256": sha256_file(source_path),
        "source_protocol_sha256": str(source["protocol_sha256"]),
        "checkpoint": str(source["checkpoint"]),
        "checkpoint_sha256": str(source["checkpoint_sha256"]),
        "constants": {
            "backgrounds": list(BACKGROUND_NAMES),
            "evaluation_locals": list(EVALUATION_LOCALS),
            "main_pulse_nrms": MAIN_PULSE_NRMSE,
            "fallback_pulse_nrms": FALLBACK_PULSE_NRMSE,
            "linearity_audit_nrms": LINEARITY_AUDIT_NRMSE,
            "linearity_audit_count": LINEARITY_AUDIT_COUNT,
            "pulse_tolerance": PULSE_TOLERANCE,
            "transform_pixels": TRANSFORM_PIXELS,
            "zoom_factors": list(ZOOM_FACTORS),
            "transform_specs": [list(value) for value in TRANSFORM_SPECS],
            "bootstrap_hierarchy": ["task_id", "init_index"],
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "candidate_selection": "maximize min(rho_D,rho_G); within 0.02 prefer fewer forwards",
        },
        "dispersion_noise_sha256": [array_sha256(value) for value in dispersion],
        "linearity_audit_units": linearity,
        "records": records,
        "result_access_audit": {
            "source_used_for_selection": "manifest ordering and file readiness only",
            "rollout_metrics_read": False,
            "validation_results_read": False,
        },
    }
    manifest["protocol_sha256"] = sha256_json(manifest)
    return manifest


def write_frozen_manifest(path: Path, manifest: Mapping[str, object]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n"
    descriptor = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(payload)
    except Exception:
        destination.unlink(missing_ok=True)
        raise


def load_frozen_manifest(path: Path) -> Dict[str, object]:
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    expected = str(manifest.pop("protocol_sha256"))
    actual = sha256_json(manifest)
    manifest["protocol_sha256"] = expected
    if actual != expected:
        raise RuntimeError(f"Frozen visual-propagation manifest hash mismatch: {actual} != {expected}")
    if manifest.get("protocol_version") != PROTOCOL_VERSION:
        raise RuntimeError(f"Unexpected protocol version: {manifest.get('protocol_version')}")
    return manifest


def record_key(record: Mapping[str, object]) -> Tuple[int, int]:
    return int(record["task_id"]), int(record["init_index"])


def unit_path(root: Path, record: Mapping[str, object], anchor: int) -> Path:
    return (
        Path(root)
        / "data"
        / f"task_{int(record['task_id']):02d}"
        / f"init_{int(record['init_index']):02d}"
        / f"anchor_{int(anchor):03d}.h5"
    )


def is_linearity_audit(
    manifest: Mapping[str, object], record: Mapping[str, object], anchor: int, local: int
) -> bool:
    key = [int(record["task_id"]), int(record["init_index"]), int(anchor), int(local)]
    return key in manifest["linearity_audit_units"]


def pulse_l2_from_nrms(nrms: float) -> float:
    return float(nrms * math.sqrt(REPLAN_STEPS * CONTINUOUS_ACTION_DIMS))
