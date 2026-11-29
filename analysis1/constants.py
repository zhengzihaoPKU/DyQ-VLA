"""Shared constants and deterministic experiment configuration."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, List

import numpy as np


DYQ_ROOT = Path(__file__).resolve().parents[1]
OPENPI_ROOT = DYQ_ROOT / "upstream" / "openpi"
RUN_ROOT = DYQ_ROOT / "runs" / "analysis1"
MODEL_ROOT = DYQ_ROOT / "models" / "openpi"
PYTORCH_CHECKPOINT = MODEL_ROOT / "pi05_libero_pytorch"

SCHEMA_VERSION = "dyq-analysis1-v1"
ACTION_HORIZON = 10
REPLAN_STEPS = 5
CONTINUOUS_ACTION_DIMS = 6
MODEL_ACTION_DIM = 32
IMAGE_SIZE = 224
ENV_IMAGE_SIZE = 256
NUM_WAIT_STEPS = 10
GLOBAL_SPLIT_SEED = 20260718
DEFAULT_ENV_SEED = 7

# pi05_libero checkpoint quantile statistics. These are the units after the
# policy output transform, i.e. the units accepted by the LIBERO controller.
ACTION_Q01 = np.asarray(
    [-0.747375, -0.796125, -0.9375, -0.11580354, -0.16942906, -0.19450235, -1.0],
    dtype=np.float32,
)
ACTION_Q99 = np.asarray(
    [0.937125, 0.8595, 0.937125, 0.14022644, 0.18103513, 0.3115452, 0.9996],
    dtype=np.float32,
)
ACTION_SCALES = (ACTION_Q99[:CONTINUOUS_ACTION_DIMS] - ACTION_Q01[:CONTINUOUS_ACTION_DIMS]) / 2.0

PILOT_SIGMAS = (0.005, 0.01, 0.02, 0.04, 0.08)
QTEA_GAMMAS = (0.0, 0.5, 0.7, 0.9, 0.95)
ACTIVATION_BITS = (16, 8, 7, 6, 5, 4, 2)
QCR_TASK_IDS = (4, 5, 9)
QCR_KAPPAS = (1.5, 2.0, 2.5, 3.0, 4.0)

# QFA uses only previously unopened members of the frozen QCR test split.  The
# exact lists are part of the experimental protocol and must never be regenerated
# after observing QFA outcomes.
QFA_SPLITS: Dict[int, Dict[str, List[int]]] = {
    4: {
        "conformal": [25, 33, 42, 48],
        "validation": [4, 17, 31, 32],
        "test": [26, 28, 35, 36, 40, 43],
    },
    5: {
        "conformal": [7, 14, 47, 49],
        "validation": [9, 16, 39, 43],
        "test": [17, 27, 30, 48],
    },
    9: {
        "conformal": [5, 16, 32, 39],
        "validation": [4, 7, 15, 45],
        "test": [2, 17, 20, 24, 35, 37, 44],
    },
}

MAX_STEPS: Dict[str, int] = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
    "libero_90": 400,
}


def stable_seed(*parts: object) -> int:
    """Return a stable uint32 seed independent of Python's hash randomization."""

    text = "|".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(text).digest()[:4], byteorder="little", signed=False)


def split_indices(task_id: int, count: int = 50) -> Dict[str, List[int]]:
    """Create the frozen 10/10/30 LIBERO-10 split for one task."""

    if count < 50:
        raise ValueError("The formal LIBERO-10 split requires at least 50 initial states")
    rng = np.random.default_rng(stable_seed(GLOBAL_SPLIT_SEED, "libero_10", task_id))
    indices = rng.permutation(count).tolist()
    return {
        "calibration": sorted(indices[:10]),
        "validation": sorted(indices[10:20]),
        "test": sorted(indices[20:50]),
    }


def pilot_indices(task_id: int, count: int = 50) -> List[int]:
    """Return five frozen initial states for a Spatial pilot task."""

    if count < 5:
        raise ValueError("Spatial pilot requires at least five initial states")
    rng = np.random.default_rng(stable_seed(GLOBAL_SPLIT_SEED, "libero_spatial", task_id))
    return sorted(rng.permutation(count)[:5].tolist())


def indicator_split_indices(task_id: int, count: int = 50) -> Dict[str, List[int]]:
    """Frozen 10/10/10/15 split after excluding the five Spatial pilot states.

    The second permutation is deliberately independent of ``pilot_indices`` so
    future changes to presentation order cannot silently change the split.
    """

    if count < 50:
        raise ValueError("The QCR case-study split requires 50 initial states")
    pilot = set(pilot_indices(task_id, count))
    remaining = np.asarray([index for index in range(count) if index not in pilot], dtype=int)
    rng = np.random.default_rng(
        stable_seed(GLOBAL_SPLIT_SEED, "libero_spatial", "qcr", task_id)
    )
    indices = rng.permutation(remaining).tolist()
    result = {
        "development": sorted(indices[:10]),
        "validation": sorted(indices[10:20]),
        "conformal": sorted(indices[20:30]),
        "test": sorted(indices[30:45]),
    }
    flattened = [index for split in result.values() for index in split]
    if len(flattened) != 45 or len(set(flattened)) != 45 or pilot.intersection(flattened):
        raise AssertionError("QCR split construction leaked or duplicated initial states")
    return result


def qfa_split_indices(task_id: int) -> Dict[str, List[int]]:
    """Return the hand-frozen, never-before-opened QFA evaluation split."""

    if task_id not in QFA_SPLITS:
        raise ValueError(f"QFA is frozen to Spatial tasks {sorted(QFA_SPLITS)}, got {task_id}")
    result = {name: list(values) for name, values in QFA_SPLITS[task_id].items()}
    qcr_test = set(indicator_split_indices(task_id)["test"])
    flattened = [index for values in result.values() for index in values]
    if len(flattened) != len(set(flattened)) or not set(flattened).issubset(qcr_test):
        raise AssertionError("QFA split leaked outside or duplicated the frozen QCR test states")
    return result


def flow_noise(task_suite: str, task_id: int, init_index: int, replan_index: int, policy_seed: int = 0) -> np.ndarray:
    """Generate the common random flow noise for a matched policy call."""

    rng = np.random.default_rng(
        stable_seed("flow", task_suite, task_id, init_index, replan_index, policy_seed)
    )
    return rng.standard_normal((ACTION_HORIZON, MODEL_ACTION_DIM), dtype=np.float32)
