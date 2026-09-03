"""PI0.5/LIBERO action and control constants."""

from __future__ import annotations

import numpy as np

ACTION_HORIZON = 10
MODEL_ACTION_DIM = 32
LIBERO_ACTION_DIM = 7
REPLAN_STEPS = 5
ROTATION_SLICE = slice(3, 6)

ACTION_Q01 = np.asarray(
    [-0.747375, -0.796125, -0.9375, -0.11580354, -0.16942906, -0.19450235, -1.0],
    dtype=np.float64,
)
ACTION_Q99 = np.asarray(
    [0.937125, 0.8595, 0.937125, 0.14022644, 0.18103513, 0.3115452, 0.9996],
    dtype=np.float64,
)
ACTION_SCALES = (ACTION_Q99[:6] - ACTION_Q01[:6]) / 2.0
ROTATION_ACTION_SCALES = ACTION_SCALES[ROTATION_SLICE]

MAX_STEPS = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
}
SUITES = tuple(MAX_STEPS)

DOSE_CAP_NRMSE = 0.01
REJECT_ABOVE_NRMSE = 0.015

TRANSFORM_ORDER = (
    "model normalized [10,32] output",
    "quantile unnormalize using checkpoint q01/q99",
    "slice first seven LIBERO action dimensions",
    "no experiment-side clipping before observer normalization",
    "slice actions[:5,3:6]",
    "divide each rotation axis by ActionScale_rot",
)
