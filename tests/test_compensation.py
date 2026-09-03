from __future__ import annotations

import numpy as np

from dyq_vla.compensation import CompensationState, RotationChunkObserver, nrmse
from dyq_vla.constants import ROTATION_ACTION_SCALES
from dyq_vla.controller import (
    DirectionalPlanProfile,
    DyQController,
    DyQControllerConfig,
)
from dyq_vla.dispatch import DyQRuntimeController


def test_subtract_sign_and_dose_cap() -> None:
    actions = np.zeros((10, 7), dtype=np.float32)
    actions[:5, 3:6] = np.asarray([0.03, -0.02, 0.01], dtype=np.float32)
    observer = RotationChunkObserver(
        plan="P4F4",
        matrix=np.zeros((15, 15)),
        bias=np.full(15, 0.012),
        acceptance_threshold_nrmse=0.015,
        dose_cap_nrmse=0.01,
    )
    state = CompensationState()
    corrected, diagnostics = state.apply(observer, actions)
    expected_delta = -0.01 * ROTATION_ACTION_SCALES
    np.testing.assert_allclose(
        corrected[0, 3:6] - actions[0, 3:6],
        expected_delta,
        rtol=1e-6,
        atol=1e-8,
    )
    assert diagnostics["prediction_nrmse"] == 0.012
    assert diagnostics["actual_dose_nrmse"] == 0.01
    assert not diagnostics["rejected"]


def test_rejected_prediction_is_not_applied_or_retained() -> None:
    actions = np.zeros((10, 7), dtype=np.float32)
    observer = RotationChunkObserver(
        plan="P8F4",
        matrix=np.zeros((15, 15)),
        bias=np.full(15, 0.0150001),
        acceptance_threshold_nrmse=0.015,
        dose_cap_nrmse=0.01,
    )
    debt = np.asarray([0.1, -0.2, 0.3])
    state = CompensationState(rotation_debt=debt.copy())
    corrected, diagnostics = state.apply(observer, actions)
    np.testing.assert_array_equal(corrected, actions)
    np.testing.assert_array_equal(state.rotation_debt, debt)
    assert diagnostics["rejected"]
    assert diagnostics["actual_dose_nrmse"] == 0.0
    assert diagnostics["scheduler_uncertainty"] > 0.015


def test_nrmse_uses_all_rotation_coordinates() -> None:
    value = np.zeros((5, 3))
    value[0, 0] = np.sqrt(15.0)
    assert nrmse(value) == 1.0


def test_plan_without_observer_executes_without_compensation() -> None:
    profile = DirectionalPlanProfile(
        16, 16, 160.0, 0.01, 0.01, safe_fallback=True
    )
    runtime = DyQRuntimeController(
        DyQController(
            DyQControllerConfig(profiles=(profile,), reference_plan=(16, 16))
        )
    )
    plan = runtime.select(np.zeros(8))
    raw = np.zeros((10, 7), dtype=np.float32)
    actions, diagnostics = runtime.update(plan, raw)
    np.testing.assert_array_equal(actions, raw)
    assert diagnostics["observer"] is None
