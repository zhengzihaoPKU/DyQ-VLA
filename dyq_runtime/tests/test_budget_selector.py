from __future__ import annotations

import numpy as np
import pytest

from analysis1.constants import ACTION_SCALES
from analysis2.runtime_budget_selector import (
    PrecisionTransitionConfig,
    PrecisionTransitionController,
    gripper_phase_precision,
    precision_transition_features,
)


def actions(gripper_command: float) -> np.ndarray:
    result = np.zeros((10, 7), dtype=np.float32)
    result[:, 6] = gripper_command
    return result


def test_first_replan_is_conservative() -> None:
    plan, score = gripper_phase_precision(None, None, 0.04)
    assert plan == (8, 8)
    assert np.isnan(score)


def test_positive_closing_phase_selects_low_precision() -> None:
    plan, score = gripper_phase_precision(actions(0.2), 0.06, 0.04)
    assert score > 0
    assert plan == (4, 4)


def test_nonpositive_phase_selects_high_precision() -> None:
    plan, score = gripper_phase_precision(actions(-0.2), 0.04, 0.06)
    assert score < 0
    assert plan == (8, 8)

    zero_plan, zero_score = gripper_phase_precision(actions(0.0), 0.04, 0.04)
    assert zero_score == 0.0
    assert zero_plan == (8, 8)


def test_invalid_action_shape_is_rejected() -> None:
    with pytest.raises(ValueError, match="previous_actions"):
        gripper_phase_precision(np.zeros((10, 6), dtype=np.float32), 0.04, 0.04)


def chunks(value: float = 0.0) -> np.ndarray:
    result = np.zeros((10, 7), dtype=np.float32)
    result[:, :6] = value
    return result


def test_transition_features_use_only_overlap_and_tail() -> None:
    high = chunks()
    low = chunks()
    low[:5, 0] = 0.2
    low[5:, 0] = 0.3
    low[:5, 3] = -0.1
    risk, rotation = precision_transition_features(high, low)
    expected_risk = 5 * (0.2 / ACTION_SCALES[0]) * (0.3 / ACTION_SCALES[0])
    assert risk == pytest.approx(expected_risk)
    assert rotation[0] == pytest.approx(5 * -0.1 / ACTION_SCALES[3])
    assert np.allclose(rotation[1:], 0.0)


def test_precision_transition_schedule_is_causal_and_bounded() -> None:
    controller = PrecisionTransitionController(
        PrecisionTransitionConfig(
            risk_threshold=0.0,
            max_p4_run=2,
            p8_cooldown=3,
        )
    )
    plans = []
    for _ in range(8):
        plan, _ = controller.select_before_forward()
        plans.append(plan[0])
        action = chunks()
        if plan[0] == 4:
            # Negative work is safe and may extend the P4 run.  Only a real
            # P8->P4 boundary refreshes this score.
            action[:5, 0] = -0.1
            action[5:, 0] = 0.1
        controller.observe_after_forward(plan, action)
    assert plans == [8, 8, 8, 4, 4, 8, 8, 8]


def test_high_transition_work_returns_to_p8_next_step() -> None:
    controller = PrecisionTransitionController(
        PrecisionTransitionConfig(0.0, max_p4_run=2, p8_cooldown=1)
    )
    first, _ = controller.select_before_forward()
    controller.observe_after_forward(first, chunks())
    low, _ = controller.select_before_forward()
    action = chunks()
    action[:5, 0] = 0.1
    action[5:, 0] = 0.1
    controller.observe_after_forward(low, action)
    next_plan, score = controller.select_before_forward()
    assert score > 0.0
    assert next_plan == (8, 4)


def test_controller_rejects_out_of_order_observation() -> None:
    controller = PrecisionTransitionController(
        PrecisionTransitionConfig(0.0, max_p4_run=1, p8_cooldown=1)
    )
    controller.select_before_forward()
    with pytest.raises(RuntimeError, match="does not match pending"):
        controller.observe_after_forward((4, 4), chunks())


def test_rotation_debt_changes_only_executed_rotation_prefix() -> None:
    controller = PrecisionTransitionController(
        PrecisionTransitionConfig(
            0.0,
            max_p4_run=1,
            p8_cooldown=1,
            rotation_gamma=1.0,
            enable_rotation_debt=True,
        )
    )
    high, _ = controller.select_before_forward()
    controller.observe_after_forward(high, chunks())
    low, _ = controller.select_before_forward()
    low_action = chunks()
    low_action[:5, 3] = 0.01
    controller.observe_after_forward(low, low_action)
    repay, _ = controller.select_before_forward()
    base = chunks()
    base[:, 6] = 0.25
    treated, diagnostics = controller.observe_after_forward(repay, base)
    assert diagnostics["rotation_dose"] > 0.0
    assert np.array_equal(treated[:, :3], base[:, :3])
    assert np.array_equal(treated[:, 6], base[:, 6])
    assert np.any(treated[:5, 3:6] != base[:5, 3:6])
    assert np.array_equal(treated[5:, 3:6], base[5:, 3:6])


def test_transition_local_correction_replaces_only_executed_continuous_head() -> None:
    controller = PrecisionTransitionController(
        PrecisionTransitionConfig(
            0.0,
            max_p4_run=1,
            p8_cooldown=1,
            enable_local_correction=True,
            local_correction_beta=1.0,
        )
    )
    high, _ = controller.select_before_forward()
    high_action = chunks()
    high_action[5:10, :6] = 0.2
    controller.observe_after_forward(high, high_action)
    low, _ = controller.select_before_forward()
    low_action = chunks()
    low_action[:5, :6] = 0.4
    low_action[5:, :6] = -0.3
    low_action[:, 6] = 0.7
    treated, diagnostics = controller.observe_after_forward(low, low_action)
    assert diagnostics["transition"]
    assert diagnostics["local_correction_dose"] > 0.0
    assert np.allclose(treated[:5, :6], 0.2)
    assert np.array_equal(treated[5:, :6], low_action[5:, :6])
    assert np.array_equal(treated[:, 6], low_action[:, 6])


def test_transition_local_anti_correction_has_equal_opposite_direction() -> None:
    def run(anti: bool) -> np.ndarray:
        controller = PrecisionTransitionController(
            PrecisionTransitionConfig(
                0.0,
                max_p4_run=1,
                p8_cooldown=1,
                enable_local_correction=True,
                local_correction_beta=0.5,
                anti_local_correction=anti,
            )
        )
        high, _ = controller.select_before_forward()
        high_action = chunks()
        high_action[5:, :6] = 0.2
        controller.observe_after_forward(high, high_action)
        low, _ = controller.select_before_forward()
        low_action = chunks()
        low_action[:5, :6] = 0.4
        return controller.observe_after_forward(low, low_action)[0]

    correct = run(False)
    anti = run(True)
    assert np.allclose(correct[:5, :6], 0.3)
    assert np.allclose(anti[:5, :6], 0.5)


def test_rotation_only_local_correction_preserves_translation_replan() -> None:
    controller = PrecisionTransitionController(
        PrecisionTransitionConfig(
            0.0,
            max_p4_run=1,
            p8_cooldown=1,
            enable_local_correction=True,
            local_correct_translation=False,
            local_correct_rotation=True,
        )
    )
    high, _ = controller.select_before_forward()
    high_action = chunks()
    high_action[5:, :6] = 0.2
    controller.observe_after_forward(high, high_action)
    low, _ = controller.select_before_forward()
    low_action = chunks()
    low_action[:5, :6] = 0.4
    treated, _ = controller.observe_after_forward(low, low_action)
    assert np.allclose(treated[:5, :3], 0.4)
    assert np.allclose(treated[:5, 3:6], 0.2)
