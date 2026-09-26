from __future__ import annotations
import hashlib
from pathlib import Path
from typing import Dict, List
import numpy as np
DYQ_ROOT = Path(__file__).resolve().parents[1]
OPENPI_ROOT = DYQ_ROOT / 'upstream' / 'openpi'
RUN_ROOT = DYQ_ROOT / 'runs' / 'analysis1'
MODEL_ROOT = DYQ_ROOT / 'models' / 'openpi'
PYTORCH_CHECKPOINT = MODEL_ROOT / 'pi05_libero_pytorch'
SCHEMA_VERSION = 'dyq-analysis1-v1'
ACTION_HORIZON = 10
REPLAN_STEPS = 5
CONTINUOUS_ACTION_DIMS = 6
MODEL_ACTION_DIM = 32
IMAGE_SIZE = 224
ENV_IMAGE_SIZE = 256
NUM_WAIT_STEPS = 10
DEFAULT_ENV_SEED = 7
ACTION_Q01 = np.asarray([-0.747375, -0.796125, -0.9375, -0.11580354, -0.16942906, -0.19450235, -1.0], dtype=np.float32)
ACTION_Q99 = np.asarray([0.937125, 0.8595, 0.937125, 0.14022644, 0.18103513, 0.3115452, 0.9996], dtype=np.float32)
ACTION_SCALES = (ACTION_Q99[:CONTINUOUS_ACTION_DIMS] - ACTION_Q01[:CONTINUOUS_ACTION_DIMS]) / 2.0
MAX_STEPS: Dict[str, int] = {'libero_spatial': 220, 'libero_object': 280, 'libero_goal': 300, 'libero_10': 520, 'libero_90': 400}

def stable_seed(*parts: object) -> int:
    text = '|'.join((str(part) for part in parts)).encode('utf-8')
    return int.from_bytes(hashlib.sha256(text).digest()[:4], byteorder='little', signed=False)

def flow_noise(task_suite: str, task_id: int, init_index: int, replan_index: int, policy_seed: int=0) -> np.ndarray:
    rng = np.random.default_rng(stable_seed('flow', task_suite, task_id, init_index, replan_index, policy_seed))
    return rng.standard_normal((ACTION_HORIZON, MODEL_ACTION_DIM), dtype=np.float32)
