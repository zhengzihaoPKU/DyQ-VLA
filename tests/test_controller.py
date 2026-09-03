from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from dyq_vla.constants import ACTION_SCALES
from dyq_vla.controller import (
    DirectionalPlanProfile,
    DyQController,
    DyQControllerConfig,
    InitialKinematicGate,
    PlanActionChunkObserver,
    load_controller_config,
)


def profiles() -> tuple[DirectionalPlanProfile, ...]:
    return (
        DirectionalPlanProfile(2, 4, 25.3, 1.4, 0.8),
        DirectionalPlanProfile(4, 4, 25.7, 1.0, 1.0),
        DirectionalPlanProfile(8, 8, 28.8, 0.03, 0.03, safe_fallback=True),
    )


def config(**kwargs) -> DyQControllerConfig:
    return DyQControllerConfig(profiles=profiles(), **kwargs)


def flat_actions(translation: float = 0.01, rotation: float = 0.002) -> np.ndarray:
    actions = np.zeros((10, 7), dtype=np.float32)
    actions[:, :3] = translation
    actions[:, 3:6] = rotation
    return actions


def seed_history(controller: DyQController, plan=(8, 8)) -> None:
    state = np.zeros(8, dtype=np.float32)
    selected, _ = controller.select_before_forward(state)
    assert selected == plan
    rotation_residual = (
        np.zeros(3, dtype=np.float32)
        if controller.config.compensation_signal == "internal_qdq"
        else None
    )
    action_residual_chunk = (
        np.zeros((5, 3), dtype=np.float32)
        if controller.config.same_step_correction_fraction > 0.0
        else None
    )
    controller.observe_after_forward(
        selected, flat_actions(), rotation_residual, action_residual_chunk
    )


def test_first_request_uses_safe_fallback() -> None:
    controller = DyQController(config())
    plan, score = controller.select_before_forward(np.zeros(8, dtype=np.float32))
    assert plan == (8, 8)
    assert np.isinf(score)


def test_fastest_feasible_plan_is_selected_without_bit_order_assumption() -> None:
    controller = DyQController(config(repay_rotation_debt=False))
    seed_history(controller)
    state = np.zeros(8, dtype=np.float32)
    state[:3] = 0.05
    plan, _ = controller.select_before_forward(state)
    assert plan == (2, 4)


def test_infeasible_regularized_selection_respects_direction_and_latency() -> None:
    crossing = (
        DirectionalPlanProfile(4, 4, 32.5, 0.040, 0.052),
        DirectionalPlanProfile(8, 4, 33.2, 0.043, 0.048, safe_fallback=True),
        DirectionalPlanProfile(16, 16, 129.6, 0.043, 0.044),
    )
    controller = DyQController(
        DyQControllerConfig(
            profiles=crossing,
            reference_plan=(4, 4),
            repay_rotation_debt=False,
            infeasible_selection_policy="regularized_min_violation",
            infeasible_latency_weight_per_ms=0.005,
        )
    )
    controller.previous_state = np.zeros(8, dtype=np.float64)
    controller.previous_actions = flat_actions(translation=0.01, rotation=0.0)
    controller.previous_plan = (4, 4)
    controller.last_plan_violation = {
        (4, 4): 2.0,
        (8, 4): 2.2,
        (16, 16): 1.8,
    }
    assert controller._infeasible_selection().plan == (4, 4)
    controller.last_plan_violation[(8, 4)] = 1.7
    assert controller._infeasible_selection().plan == (8, 4)


def test_regularized_objective_does_not_take_barely_feasible_p2() -> None:
    controller = DyQController(
        config(
            selection_policy="regularized_objective",
            infeasible_latency_weight_per_ms=0.005,
            repay_rotation_debt=False,
        )
    )
    controller.previous_state = np.zeros(8, dtype=np.float64)
    controller.previous_actions = flat_actions(translation=0.01, rotation=0.0)
    controller.previous_plan = (4, 4)
    controller.last_plan_violation = {
        (2, 4): 0.90,
        (4, 4): 0.10,
        (8, 8): 0.20,
    }
    assert controller._regularized_selection().plan == (4, 4)


def test_regularized_objective_uses_fallback_without_causal_history() -> None:
    controller = DyQController(
        config(
            selection_policy="regularized_objective",
            infeasible_latency_weight_per_ms=0.005,
            repay_rotation_debt=False,
        )
    )
    selected, score = controller.select_before_forward(
        np.zeros(8, dtype=np.float32)
    )
    assert selected == (8, 8)
    assert np.isinf(score)


def test_directional_profile_can_reject_a2_but_admit_a4() -> None:
    custom = (
        DirectionalPlanProfile(2, 4, 25.3, 0.8, 2.0),
        DirectionalPlanProfile(4, 4, 25.7, 1.0, 1.0),
        DirectionalPlanProfile(8, 8, 28.8, 0.03, 0.03, safe_fallback=True),
    )
    controller = DyQController(
        DyQControllerConfig(profiles=custom, repay_rotation_debt=False)
    )
    seed_history(controller)
    controller.previous_actions = flat_actions(rotation=0.0)
    controller.previous_actions[5:10, 3] = np.arange(5) * 0.015
    state = np.zeros(8, dtype=np.float32)
    state[:3] = 0.05
    plan, _ = controller.select_before_forward(state)
    assert plan == (4, 4)


def test_existing_rotation_debt_consumes_the_next_rotation_budget() -> None:
    controller = DyQController(config(repay_rotation_debt=False))
    seed_history(controller)
    controller.previous_actions = flat_actions(rotation=0.0)
    controller.previous_actions[5:10, 3] = np.arange(5) * 0.01
    controller.rotation_debt = np.asarray([5.0, 0.0, 0.0])
    state = np.zeros(8, dtype=np.float32)
    state[:3] = 0.05
    plan, _ = controller.select_before_forward(state)
    assert plan == (8, 8)


def test_transition_translation_is_local_and_rotation_is_stateful() -> None:
    controller = DyQController(config())
    seed_history(controller)
    state = np.zeros(8, dtype=np.float32)
    state[:3] = 0.05
    selected, _ = controller.select_before_forward(state)
    low = flat_actions(translation=0.03, rotation=0.01)
    executed, diagnostics = controller.observe_after_forward(selected, low)
    assert diagnostics["transition"]
    np.testing.assert_allclose(executed[:5, :3], 0.01, atol=1e-7)
    assert np.linalg.norm(diagnostics["rotation_probe"]) > 0.0
    np.testing.assert_allclose(
        diagnostics["rotation_debt"],
        diagnostics["injected_rotation_probe"],
        atol=1e-8,
    )


def test_rotation_upgrade_blends_previous_p4_translation_with_current_p8() -> None:
    crossing = (
        DirectionalPlanProfile(4, 4, 31.9, 0.040, 0.052),
        DirectionalPlanProfile(8, 4, 32.7, 0.043, 0.048, safe_fallback=True),
    )
    controller = DyQController(
        DyQControllerConfig(
            profiles=crossing,
            selection_policy="periodic",
            periodic_plans=((4, 4), (8, 4)),
            repay_rotation_debt=False,
            transition_translation_fraction=0.25,
            transition_translation_gate="rotation_upgrade",
        )
    )
    state = np.zeros(8, dtype=np.float32)
    p4, _ = controller.select_before_forward(state)
    assert p4 == (4, 4)
    controller.observe_after_forward(p4, flat_actions(translation=0.01))

    p8, _ = controller.select_before_forward(state)
    assert p8 == (8, 4)
    executed, diagnostics = controller.observe_after_forward(
        p8, flat_actions(translation=0.03)
    )
    assert not diagnostics["transition"]
    assert diagnostics["translation_transition"]
    np.testing.assert_allclose(executed[:5, :3], 0.025, atol=1e-7)
    assert diagnostics["local_correction_dose"] > 0.0


def test_directionally_dominant_intermediate_plan_can_repay_debt() -> None:
    custom = (
        DirectionalPlanProfile(2, 4, 25.3, 1.4, 0.8),
        DirectionalPlanProfile(4, 4, 25.7, 1.0, 1.0),
        DirectionalPlanProfile(8, 4, 20.0, 0.2, 0.2),
        DirectionalPlanProfile(8, 8, 28.8, 0.0, 0.0, safe_fallback=True),
    )
    controller = DyQController(DyQControllerConfig(profiles=custom))
    seed_history(controller)
    state = np.zeros(8, dtype=np.float32)
    state[:3] = 0.05
    selected, _ = controller.select_before_forward(state)
    assert selected == (8, 4)
    _, diagnostics = controller.observe_after_forward(
        selected, flat_actions(rotation=0.01)
    )
    assert diagnostics["rotation_dose"] > 0.0
    assert np.linalg.norm(diagnostics["rotation_debt"]) < np.linalg.norm(
        diagnostics["injected_rotation_probe"]
    )


def test_rotation_probe_is_reused_during_a_low_precision_run() -> None:
    controller = DyQController(config(repay_rotation_debt=False))
    seed_history(controller)
    state = np.zeros(8, dtype=np.float32)
    state[:3] = 0.05
    low, _ = controller.select_before_forward(state)
    _, first = controller.observe_after_forward(low, flat_actions(rotation=0.01))
    first_debt = np.asarray(first["rotation_debt"])

    state[:3] = 0.10
    low_again, _ = controller.select_before_forward(state)
    assert low_again == low
    _, second = controller.observe_after_forward(low_again, flat_actions(rotation=0.01))
    expected = controller.config.rotation_retention * first_debt + np.asarray(
        first["injected_rotation_probe"]
    )
    np.testing.assert_allclose(second["rotation_debt"], expected, atol=1e-8)


def test_reverse_rotation_probe_reverses_later_fallback_compensation() -> None:
    corrections = []
    for rotation in (0.01, -0.01):
        controller = DyQController(config())
        seed_history(controller)
        state = np.zeros(8, dtype=np.float32)
        state[:3] = 0.05
        selected, _ = controller.select_before_forward(state)
        controller.observe_after_forward(
            selected, flat_actions(rotation=rotation)
        )
        # Force a direction-changing tail, which makes only the safe fallback
        # feasible on the next pre-forward decision.
        controller.previous_actions[5:10, 3] = np.arange(5) * 0.1
        fallback, _ = controller.select_before_forward(state)
        assert fallback == (8, 8)
        base = flat_actions(rotation=0.0)
        executed, diagnostics = controller.observe_after_forward(fallback, base)
        assert diagnostics["rotation_dose"] > 0.0
        corrections.append(executed[:5, 3:6].copy())
    assert np.sign(corrections[0].mean()) == -np.sign(corrections[1].mean())


def test_internal_qdq_rotation_debt_survives_crossing_translation_profile() -> None:
    crossing = (
        DirectionalPlanProfile(4, 4, 31.9, 0.040, 0.052),
        DirectionalPlanProfile(8, 4, 32.7, 0.043, 0.048, safe_fallback=True),
    )
    controller = DyQController(
        DyQControllerConfig(
            profiles=crossing,
            compensation_signal="internal_qdq",
            compensation_gate="rotation",
            rotation_probe_scale=34.18133143797358,
        )
    )
    seed_history(controller, plan=(8, 4))
    state = np.zeros(8, dtype=np.float32)
    state[:3] = 0.05
    low, _ = controller.select_before_forward(state)
    assert low == (4, 4)
    residual = np.asarray([0.001, -0.002, 0.003], dtype=np.float32)
    _, low_diagnostics = controller.observe_after_forward(
        low, flat_actions(rotation=0.01), residual
    )
    assert low_diagnostics["accumulating_internal_residual"]
    np.testing.assert_allclose(
        low_diagnostics["rotation_debt"],
        34.18133143797358 * residual,
        atol=1e-8,
    )

    controller.previous_actions[5:10, 3] = np.arange(5) * 0.1
    fallback, _ = controller.select_before_forward(state)
    assert fallback == (8, 4)
    base = flat_actions(rotation=0.0)
    executed, high_diagnostics = controller.observe_after_forward(
        fallback, base, np.zeros(3, dtype=np.float32)
    )
    assert high_diagnostics["rotation_dose"] > 0.0
    assert not np.array_equal(executed, base)


def test_internal_qdq_uses_frozen_residual_to_action_debt_matrix() -> None:
    crossing = (
        DirectionalPlanProfile(4, 4, 31.9, 0.040, 0.052),
        DirectionalPlanProfile(8, 4, 32.7, 0.043, 0.048, safe_fallback=True),
    )
    matrix = (
        (-2.0, 0.0, 0.0),
        (0.0, -3.0, 0.0),
        (0.0, 0.0, -4.0),
    )
    controller = DyQController(
        DyQControllerConfig(
            profiles=crossing,
            compensation_signal="internal_qdq",
            compensation_gate="rotation",
            rotation_probe_scale=0.5,
            rotation_residual_matrix=matrix,
            repay_rotation_debt=False,
        )
    )
    seed_history(controller, plan=(8, 4))
    state = np.zeros(8, dtype=np.float32)
    state[:3] = 0.05
    low, _ = controller.select_before_forward(state)
    residual = np.asarray([0.01, -0.02, 0.03], dtype=np.float32)
    _, diagnostics = controller.observe_after_forward(
        low, flat_actions(rotation=0.01), residual
    )

    expected_mapped = np.asarray(matrix) @ residual
    np.testing.assert_allclose(
        diagnostics["mapped_rotation_probe"], expected_mapped, atol=1e-8
    )
    np.testing.assert_allclose(
        diagnostics["injected_rotation_probe"],
        0.5 * expected_mapped,
        atol=1e-8,
    )
    np.testing.assert_allclose(
        diagnostics["rotation_debt"], 0.5 * expected_mapped, atol=1e-8
    )


def test_rotation_residual_matrix_must_be_finite_three_by_three() -> None:
    with pytest.raises(ValueError, match=r"finite \[3,3\]"):
        config(rotation_residual_matrix=((1.0, 0.0), (0.0, 1.0)))
    with pytest.raises(ValueError, match=r"finite \[3,3\]"):
        config(
            rotation_residual_matrix=(
                (1.0, 0.0, 0.0),
                (0.0, float("nan"), 0.0),
                (0.0, 0.0, 1.0),
            )
        )


def test_action_observer_maps_current_action_into_rotation_debt() -> None:
    matrix = (
        (1.0, 0.0, 0.0),
        (0.0, 2.0, 0.0),
        (0.0, 0.0, 3.0),
    )
    bias = (0.1, -0.2, 0.3)
    controller = DyQController(
        DyQControllerConfig(
            profiles=profiles(),
            compensation_signal="action_observer",
            rotation_action_observer_matrix=matrix,
            rotation_action_observer_bias=bias,
            repay_rotation_debt=False,
            rotation_retention=1.0,
            initial_plan=(2, 4),
        )
    )
    state = np.zeros(8, dtype=np.float32)
    selected, _ = controller.select_before_forward(state)
    actions = np.zeros((10, 7), dtype=np.float32)
    actions[:5, 3:6] = np.asarray((0.01, 0.02, 0.03), dtype=np.float32)
    _, diagnostics = controller.observe_after_forward(selected, actions)
    collapsed = np.sum(
        actions[:5, 3:6] / ACTION_SCALES[None, 3:6], axis=0
    )
    expected = np.asarray(matrix) @ collapsed + np.asarray(bias)
    np.testing.assert_allclose(diagnostics["action_observer_input"], collapsed)
    np.testing.assert_allclose(diagnostics["rotation_probe"], expected)
    np.testing.assert_allclose(diagnostics["rotation_debt"], expected)


def test_action_observer_requires_finite_matrix_and_bias() -> None:
    with pytest.raises(ValueError, match="provided together"):
        config(rotation_action_observer_bias=(0.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="requires a collapsed or chunk observer"):
        config(compensation_signal="action_observer")


def test_action_chunk_observer_applies_causal_same_step_correction() -> None:
    chunk_matrix = tuple(
        tuple(float(row == column) for column in range(15))
        for row in range(15)
    )
    controller = DyQController(
        DyQControllerConfig(
            profiles=profiles(),
            compensation_signal="action_observer",
            rotation_action_observer_matrix=(
                (0.0, 0.0, 0.0),
                (0.0, 0.0, 0.0),
                (0.0, 0.0, 0.0),
            ),
            rotation_action_observer_bias=(0.0, 0.0, 0.0),
            rotation_action_chunk_observer_matrix=chunk_matrix,
            rotation_action_chunk_observer_bias=tuple(0.0 for _ in range(15)),
            same_step_correction_fraction=1.0,
            initial_plan=(2, 4),
        )
    )
    selected, _ = controller.select_before_forward(np.zeros(8, dtype=np.float32))
    actions = flat_actions(rotation=0.01)
    executed, diagnostics = controller.observe_after_forward(selected, actions)
    np.testing.assert_allclose(executed[:5, 3:6], 0.0, atol=1e-7)
    assert diagnostics["same_step_correction_dose"] > 0.0
    np.testing.assert_allclose(diagnostics["rotation_debt"], 0.0, atol=1e-7)


def test_plan_specific_chunk_observer_only_corrects_its_calibrated_plan() -> None:
    identity = tuple(
        tuple(float(row == column) for column in range(15))
        for row in range(15)
    )
    observer = PlanActionChunkObserver(
        prefix_bits=2,
        flow_bits=4,
        matrix=identity,
        bias=tuple(0.0 for _ in range(15)),
    )
    configured = dict(
        profiles=profiles(),
        compensation_signal="action_observer",
        rotation_action_chunk_observers=(observer,),
        repay_rotation_debt=False,
        same_step_correction_fraction=1.0,
    )
    actions = flat_actions(rotation=0.01)

    calibrated = DyQController(
        DyQControllerConfig(**configured, initial_plan=(2, 4))
    )
    plan, _ = calibrated.select_before_forward(np.zeros(8, dtype=np.float32))
    corrected, diagnostics = calibrated.observe_after_forward(plan, actions)
    np.testing.assert_allclose(corrected[:5, 3:6], 0.0, atol=1e-7)
    assert diagnostics["same_step_correction_dose"] > 0.0

    uncalibrated = DyQController(
        DyQControllerConfig(**configured, initial_plan=(4, 4))
    )
    plan, _ = uncalibrated.select_before_forward(np.zeros(8, dtype=np.float32))
    unchanged, diagnostics = uncalibrated.observe_after_forward(plan, actions)
    np.testing.assert_allclose(unchanged, actions)
    assert diagnostics["same_step_correction_dose"] == 0.0

    gated = DyQController(
        DyQControllerConfig(
            **configured,
            initial_plan=(2, 4),
            same_step_correction_skip_above_nrmse=1e-9,
        )
    )
    plan, _ = gated.select_before_forward(np.zeros(8, dtype=np.float32))
    unchanged, diagnostics = gated.observe_after_forward(plan, actions)
    np.testing.assert_allclose(unchanged, actions)
    assert diagnostics["same_step_correction_requested_dose"] > 1e-9
    assert diagnostics["same_step_correction_dose"] == 0.0


def test_conservative_budget_retains_observed_debt_after_correction() -> None:
    chunk_matrix = tuple(
        tuple(float(row == column) for column in range(15))
        for row in range(15)
    )
    controller = DyQController(
        DyQControllerConfig(
            profiles=profiles(),
            compensation_signal="action_observer",
            rotation_action_observer_matrix=(
                (0.0, 0.0, 0.0),
                (0.0, 0.0, 0.0),
                (0.0, 0.0, 0.0),
            ),
            rotation_action_observer_bias=(0.0, 0.0, 0.0),
            rotation_action_chunk_observer_matrix=chunk_matrix,
            rotation_action_chunk_observer_bias=tuple(0.0 for _ in range(15)),
            same_step_correction_fraction=1.0,
            correction_reduces_history_budget=False,
            initial_plan=(2, 4),
        )
    )
    selected, _ = controller.select_before_forward(np.zeros(8, dtype=np.float32))
    _, diagnostics = controller.observe_after_forward(
        selected, flat_actions(rotation=0.01)
    )
    np.testing.assert_allclose(diagnostics["rotation_debt"], 0.0, atol=1e-7)
    assert np.linalg.norm(diagnostics["rotation_budget_debt"]) > 0.0


def test_internal_qdq_reverse_uses_equal_opposite_treatment() -> None:
    crossing = (
        DirectionalPlanProfile(4, 4, 31.9, 0.040, 0.052),
        DirectionalPlanProfile(8, 4, 32.7, 0.043, 0.048, safe_fallback=True),
    )
    corrections = []
    for reverse in (False, True):
        controller = DyQController(
            DyQControllerConfig(
                profiles=crossing,
                compensation_signal="internal_qdq",
                compensation_gate="rotation",
                rotation_probe_scale=34.18133143797358,
                reverse_rotation_compensation=reverse,
            )
        )
        seed_history(controller, plan=(8, 4))
        state = np.zeros(8, dtype=np.float32)
        state[:3] = 0.05
        low, _ = controller.select_before_forward(state)
        controller.observe_after_forward(
            low,
            flat_actions(rotation=0.01),
            np.asarray([0.001, 0.0, 0.0], dtype=np.float32),
        )
        controller.previous_actions[5:10, 3] = np.arange(5) * 0.1
        fallback, _ = controller.select_before_forward(state)
        base = flat_actions(rotation=0.0)
        executed, diagnostics = controller.observe_after_forward(
            fallback, base, np.zeros(3, dtype=np.float32)
        )
        assert diagnostics["rotation_dose"] > 0.0
        corrections.append(executed[:5, 3:6] - base[:5, 3:6])
    np.testing.assert_allclose(corrections[0], -corrections[1], atol=1e-7)


def test_periodic_selection_reuses_internal_compensation_unchanged() -> None:
    crossing = (
        DirectionalPlanProfile(4, 4, 31.9, 0.040, 0.052),
        DirectionalPlanProfile(8, 4, 32.7, 0.043, 0.048, safe_fallback=True),
    )
    controller = DyQController(
        DyQControllerConfig(
            profiles=crossing,
            compensation_signal="internal_qdq",
            compensation_gate="rotation",
            rotation_probe_scale=34.18133143797358,
            selection_policy="periodic",
            periodic_plans=((4, 4), (8, 4)),
        )
    )
    state = np.zeros(8, dtype=np.float32)
    low, _ = controller.select_before_forward(state)
    assert low == (4, 4)
    _, low_diagnostics = controller.observe_after_forward(
        low,
        flat_actions(rotation=0.01),
        np.asarray([0.001, 0.0, 0.0], dtype=np.float32),
    )
    assert low_diagnostics["selection_policy"] == "periodic"
    assert np.linalg.norm(low_diagnostics["rotation_debt"]) > 0.0

    high, _ = controller.select_before_forward(state)
    assert high == (8, 4)
    _, high_diagnostics = controller.observe_after_forward(
        high, flat_actions(rotation=0.0), np.zeros(3, dtype=np.float32)
    )
    assert high_diagnostics["rotation_dose"] > 0.0
    next_low, _ = controller.select_before_forward(state)
    assert next_low == (4, 4)


def test_periodic_selection_requires_a_known_nonempty_cycle() -> None:
    with pytest.raises(ValueError):
        config(selection_policy="periodic")
    with pytest.raises(KeyError):
        config(selection_policy="periodic", periodic_plans=((16, 16),))
    with pytest.raises(ValueError):
        config(periodic_plans=((4, 4),))


def test_periodic_risk_override_preserves_cycle_then_upgrades() -> None:
    controller = DyQController(
        config(
            repay_rotation_debt=False,
            selection_policy="periodic_risk_override",
            periodic_plans=((4, 4), (8, 8)),
        )
    )
    state = np.zeros(8, dtype=np.float32)
    first, _ = controller.select_before_forward(state)
    assert first == (4, 4)
    controller.observe_after_forward(first, flat_actions())

    state[:3] = 0.05
    second, _ = controller.select_before_forward(state)
    assert second == (8, 8)
    controller.observe_after_forward(second, flat_actions())

    controller.previous_actions = flat_actions(rotation=0.0)
    controller.previous_actions[5:10, 3] = np.arange(5) * 0.1
    third, _ = controller.select_before_forward(state)
    assert third == (8, 8)


def test_periodic_risk_override_threshold_can_preserve_moderate_risk() -> None:
    controller = DyQController(
        config(
            repay_rotation_debt=False,
            selection_policy="periodic_risk_override",
            periodic_plans=((4, 4), (8, 8)),
            periodic_override_threshold=5.0,
        )
    )
    state = np.zeros(8, dtype=np.float32)
    first, _ = controller.select_before_forward(state)
    controller.observe_after_forward(first, flat_actions())
    state[:3] = 0.05
    second, _ = controller.select_before_forward(state)
    controller.observe_after_forward(second, flat_actions())
    third, score = controller.select_before_forward(state)
    assert 1.0 < score <= 5.0
    assert third == (4, 4)


def test_periodic_override_threshold_must_be_positive() -> None:
    with pytest.raises(ValueError):
        config(periodic_override_threshold=0.0)


def test_hysteretic_selection_requires_margin_dwell_and_bounds_p4_run() -> None:
    crossing = (
        DirectionalPlanProfile(4, 4, 31.9, 1.0, 1.0),
        DirectionalPlanProfile(8, 4, 32.7, 0.03, 0.03, safe_fallback=True),
    )
    controller = DyQController(
        DyQControllerConfig(
            profiles=crossing,
            selection_policy="hysteretic_feasible",
            selection_enter_threshold=0.8,
            selection_exit_threshold=1.0,
            minimum_plan_dwell_replans=2,
            maximum_reference_run_replans=2,
            repay_rotation_debt=False,
        )
    )
    state = np.zeros(8, dtype=np.float32)
    first, _ = controller.select_before_forward(state)
    assert first == (8, 4)
    controller.observe_after_forward(first, flat_actions())

    state[:3] = 0.05
    dwell, _ = controller.select_before_forward(state)
    assert dwell == (8, 4)
    controller.observe_after_forward(dwell, flat_actions())

    state[:3] = 0.10
    low, _ = controller.select_before_forward(state)
    assert low == (4, 4)
    controller.observe_after_forward(low, flat_actions())
    state[:3] = 0.15
    low_dwell, _ = controller.select_before_forward(state)
    assert low_dwell == (4, 4)
    controller.observe_after_forward(low_dwell, flat_actions())

    state[:3] = 0.20
    bounded, _ = controller.select_before_forward(state)
    assert bounded == (8, 4)


def test_hysteretic_high_risk_exit_preempts_minimum_dwell() -> None:
    crossing = (
        DirectionalPlanProfile(4, 4, 31.9, 1.0, 1.0),
        DirectionalPlanProfile(8, 4, 32.7, 0.03, 0.03, safe_fallback=True),
    )
    controller = DyQController(
        DyQControllerConfig(
            profiles=crossing,
            selection_policy="hysteretic_feasible",
            selection_enter_threshold=0.8,
            selection_exit_threshold=1.0,
            minimum_plan_dwell_replans=5,
            initial_plan=(4, 4),
            repay_rotation_debt=False,
        )
    )
    state = np.zeros(8, dtype=np.float32)
    first, _ = controller.select_before_forward(state)
    assert first == (4, 4)
    controller.observe_after_forward(first, flat_actions(rotation=0.0))
    controller.previous_actions[5:10, 3] = np.arange(5) * 0.1
    safe, _ = controller.select_before_forward(state)
    assert safe == (8, 4)


def test_internal_rotation_debt_has_a_bounded_anti_windup_state() -> None:
    crossing = (
        DirectionalPlanProfile(4, 4, 31.9, 0.040, 0.052),
        DirectionalPlanProfile(8, 4, 32.7, 0.043, 0.048, safe_fallback=True),
    )
    controller = DyQController(
        DyQControllerConfig(
            profiles=crossing,
            compensation_signal="internal_qdq",
            compensation_gate="rotation",
            rotation_probe_scale=34.18133143797358,
            rotation_debt_nrmse_cap=0.01,
            repay_rotation_debt=False,
        )
    )
    seed_history(controller, plan=(8, 4))
    state = np.zeros(8, dtype=np.float32)
    state[:3] = 0.05
    low, _ = controller.select_before_forward(state)
    _, diagnostics = controller.observe_after_forward(
        low,
        flat_actions(rotation=0.01),
        np.asarray([1.0, 0.0, 0.0], dtype=np.float32),
    )
    assert diagnostics["rotation_debt_clipped"]
    assert diagnostics["rotation_debt_nrmse"] == pytest.approx(0.01)


def test_internal_repayment_requires_alignment_and_respects_trust_region() -> None:
    crossing = (
        DirectionalPlanProfile(4, 4, 31.9, 0.040, 0.052),
        DirectionalPlanProfile(8, 4, 32.7, 0.043, 0.048, safe_fallback=True),
    )

    def intervention(
        base_rotation: float, gain_policy: str = "constant"
    ) -> tuple[np.ndarray, dict[str, object]]:
        controller = DyQController(
            DyQControllerConfig(
                profiles=crossing,
                compensation_signal="internal_qdq",
                compensation_gate="rotation",
                rotation_probe_scale=34.18133143797358,
                repayment_fraction=0.25,
                repayment_max_nrmse=0.01,
                repayment_min_alignment=0.0,
                repayment_gain_policy=gain_policy,
            )
        )
        seed_history(controller, plan=(8, 4))
        state = np.zeros(8, dtype=np.float32)
        state[:3] = 0.05
        low, _ = controller.select_before_forward(state)
        controller.observe_after_forward(
            low,
            flat_actions(rotation=0.01),
            np.asarray([0.01, 0.0, 0.0], dtype=np.float32),
        )
        controller.previous_actions[5:10, 3] = np.arange(5) * 0.1
        fallback, _ = controller.select_before_forward(state)
        base = flat_actions(rotation=base_rotation)
        executed, diagnostics = controller.observe_after_forward(
            fallback, base, np.zeros(3, dtype=np.float32)
        )
        return executed - base, diagnostics

    blocked_delta, blocked = intervention(base_rotation=-0.01)
    assert blocked["repayment_alignment"] < 0.0
    assert not blocked["repayment_supported"]
    assert blocked["rotation_dose"] == 0.0
    np.testing.assert_allclose(blocked_delta, 0.0, atol=1e-8)

    applied_delta, applied = intervention(base_rotation=0.5)
    assert applied["repayment_alignment"] > 0.0
    assert applied["repayment_supported"]
    assert 0.0 < applied["rotation_dose"] <= 0.01
    assert np.linalg.norm(applied_delta) > 0.0

    soft_delta, soft = intervention(
        base_rotation=0.5, gain_policy="positive_alignment"
    )
    assert 0.0 < soft["repayment_gain"] < 1.0
    assert 0.0 < soft["rotation_dose"] < applied["rotation_dose"]
    assert np.linalg.norm(soft_delta) < np.linalg.norm(applied_delta)


def test_internal_repayment_requires_consistent_residual_history() -> None:
    crossing = (
        DirectionalPlanProfile(4, 4, 31.9, 0.040, 0.052),
        DirectionalPlanProfile(8, 4, 32.7, 0.043, 0.048, safe_fallback=True),
    )
    controller = DyQController(
        DyQControllerConfig(
            profiles=crossing,
            compensation_signal="internal_qdq",
            compensation_gate="rotation",
            rotation_probe_scale=10.0,
            repayment_fraction=0.125,
            repayment_max_nrmse=0.005,
            repayment_min_alignment=0.0,
            repayment_gain_policy="positive_alignment",
            history_budget_compensation=False,
            residual_consistency_min_alignment=0.0,
            repayment_min_consistent_residuals=2,
            reset_debt_on_residual_misalignment=True,
        )
    )
    seed_history(controller, plan=(8, 4))
    state = np.zeros(8, dtype=np.float32)
    state[:3] = 0.05

    low, _ = controller.select_before_forward(state)
    _, first = controller.observe_after_forward(
        low,
        flat_actions(rotation=0.01),
        np.asarray([0.01, 0.0, 0.0], dtype=np.float32),
    )
    assert first["consistent_residual_streak"] == 1

    controller.previous_actions[5:10, 3] = np.arange(5) * 0.1
    state[:3] = 0.10
    fallback, _ = controller.select_before_forward(state)
    base = flat_actions(rotation=0.5)
    executed, blocked = controller.observe_after_forward(
        fallback, base, np.zeros(3, dtype=np.float32)
    )
    assert blocked["repayment_alignment"] > 0.0
    assert not blocked["repayment_supported"]
    assert blocked["rotation_dose"] == 0.0
    np.testing.assert_allclose(executed, base, atol=1e-8)

    state[:3] = 0.15
    low, _ = controller.select_before_forward(state)
    _, second = controller.observe_after_forward(
        low,
        flat_actions(rotation=0.01),
        np.asarray([0.01, 0.0, 0.0], dtype=np.float32),
    )
    assert second["residual_history_alignment"] > 0.0
    assert second["consistent_residual_streak"] == 2


def test_internal_residual_sign_reversal_resets_stale_debt() -> None:
    crossing = (
        DirectionalPlanProfile(4, 4, 31.9, 0.040, 0.052),
        DirectionalPlanProfile(8, 4, 32.7, 0.043, 0.048, safe_fallback=True),
    )
    controller = DyQController(
        DyQControllerConfig(
            profiles=crossing,
            compensation_signal="internal_qdq",
            compensation_gate="rotation",
            rotation_probe_scale=10.0,
            repay_rotation_debt=False,
            history_budget_compensation=False,
            residual_consistency_min_alignment=0.0,
            repayment_min_consistent_residuals=2,
            reset_debt_on_residual_misalignment=True,
        )
    )
    seed_history(controller, plan=(8, 4))
    state = np.zeros(8, dtype=np.float32)
    state[:3] = 0.05

    low, _ = controller.select_before_forward(state)
    controller.observe_after_forward(
        low,
        flat_actions(rotation=0.01),
        np.asarray([0.01, 0.0, 0.0], dtype=np.float32),
    )
    state[:3] = 0.10
    low, _ = controller.select_before_forward(state)
    _, diagnostics = controller.observe_after_forward(
        low,
        flat_actions(rotation=0.01),
        np.asarray([-0.02, 0.0, 0.0], dtype=np.float32),
    )

    assert diagnostics["residual_history_alignment"] < 0.0
    assert diagnostics["residual_history_reset"]
    assert diagnostics["consistent_residual_streak"] == 1
    np.testing.assert_allclose(
        diagnostics["rotation_debt"],
        diagnostics["injected_rotation_probe"],
        atol=1e-7,
    )


def test_internal_repayment_requires_safe_motion_and_sufficient_debt() -> None:
    crossing = (
        DirectionalPlanProfile(4, 4, 31.9, 0.040, 0.052),
        DirectionalPlanProfile(8, 4, 32.7, 0.043, 0.048, safe_fallback=True),
    )
    controller = DyQController(
        DyQControllerConfig(
            profiles=crossing,
            compensation_signal="internal_qdq",
            compensation_gate="rotation",
            rotation_probe_scale=10.0,
            repayment_min_alignment=0.0,
            repayment_max_translation_risk=0.25,
            repayment_min_debt_nrmse=0.02,
        )
    )
    seed_history(controller, plan=(8, 4))
    state = np.zeros(8, dtype=np.float32)
    state[:3] = 0.05
    low, _ = controller.select_before_forward(state)
    controller.observe_after_forward(
        low,
        flat_actions(rotation=0.01),
        np.asarray([0.01, 0.0, 0.0], dtype=np.float32),
    )
    controller.previous_actions[5:10, 3] = np.arange(5) * 0.1
    fallback, _ = controller.select_before_forward(state)
    _, diagnostics = controller.observe_after_forward(
        fallback,
        flat_actions(rotation=0.5),
        np.zeros(3, dtype=np.float32),
    )
    assert diagnostics["repayment_alignment"] > 0.0
    assert not diagnostics["repayment_translation_risk_supported"]
    assert not diagnostics["repayment_supported"]
    assert diagnostics["rotation_dose"] == 0.0


def test_same_step_internal_chunk_correction_is_causal_and_reduces_debt() -> None:
    crossing = (
        DirectionalPlanProfile(4, 4, 31.9, 0.040, 0.052),
        DirectionalPlanProfile(8, 4, 32.7, 0.043, 0.048, safe_fallback=True),
    )
    controller = DyQController(
        DyQControllerConfig(
            profiles=crossing,
            compensation_signal="internal_qdq",
            compensation_gate="rotation",
            rotation_probe_scale=10.0,
            repay_rotation_debt=False,
            same_step_correction_fraction=0.5,
            same_step_correction_max_nrmse=0.01,
        )
    )
    seed_history(controller, plan=(8, 4))
    state = np.zeros(8, dtype=np.float32)
    state[:3] = 0.05
    low, _ = controller.select_before_forward(state)
    base = flat_actions(rotation=0.2)
    chunk = np.zeros((5, 3), dtype=np.float32)
    chunk[:, 0] = 0.01
    residual = chunk.sum(axis=0)
    executed, diagnostics = controller.observe_after_forward(
        low, base, residual, chunk
    )

    assert diagnostics["same_step_correction_dose"] > 0.0
    assert np.all(executed[:5, 3] < base[:5, 3])
    np.testing.assert_allclose(executed[:5, 4:6], base[:5, 4:6])
    np.testing.assert_allclose(
        diagnostics["injected_rotation_probe"],
        10.0 * 0.5 * residual,
        atol=1e-7,
    )


def test_same_step_correction_requires_internal_chunk_signal() -> None:
    with pytest.raises(ValueError):
        config(same_step_correction_fraction=0.5)

    crossing = (
        DirectionalPlanProfile(4, 4, 31.9, 0.040, 0.052),
        DirectionalPlanProfile(8, 4, 32.7, 0.043, 0.048, safe_fallback=True),
    )
    controller = DyQController(
        DyQControllerConfig(
            profiles=crossing,
            compensation_signal="internal_qdq",
            same_step_correction_fraction=0.5,
        )
    )
    state = np.zeros(8, dtype=np.float32)
    plan, _ = controller.select_before_forward(state)
    with pytest.raises(ValueError, match="action_residual_chunk"):
        controller.observe_after_forward(
            plan, flat_actions(), np.zeros(3, dtype=np.float32)
        )


def test_same_step_add_proxy_direction_preserves_legacy_and_flips_treatment() -> None:
    crossing = (
        DirectionalPlanProfile(4, 4, 31.9, 0.040, 0.052),
        DirectionalPlanProfile(8, 4, 32.7, 0.043, 0.048, safe_fallback=True),
    )
    controller = DyQController(
        DyQControllerConfig(
            profiles=crossing,
            compensation_signal="internal_qdq",
            repay_rotation_debt=False,
            same_step_correction_fraction=0.5,
            same_step_correction_direction="add_proxy",
        )
    )
    state = np.zeros(8, dtype=np.float32)
    plan, _ = controller.select_before_forward(state)
    base = flat_actions(rotation=0.2)
    chunk = np.zeros((5, 3), dtype=np.float32)
    chunk[:, 0] = 0.01
    executed, diagnostics = controller.observe_after_forward(
        plan, base, chunk.sum(axis=0), chunk
    )

    assert np.all(executed[:5, 3] > base[:5, 3])
    assert diagnostics["same_step_correction_direction"] == "add_proxy"


def test_history_budget_compensation_can_be_ablated_without_disabling_state() -> None:
    profiles = (
        DirectionalPlanProfile(4, 4, 31.9, 0.040, 0.052),
        DirectionalPlanProfile(8, 4, 32.7, 0.043, 0.048, safe_fallback=True),
    )
    with_history = DyQController(DyQControllerConfig(profiles=profiles))
    state_only = DyQController(
        DyQControllerConfig(
            profiles=profiles,
            history_budget_compensation=False,
        )
    )
    debt = np.array([0.4, 0.0, 0.0], dtype=np.float64)
    with_history.rotation_debt = debt.copy()
    state_only.rotation_debt = debt.copy()

    history_score = with_history._violation(profiles[0], 0.0, 1.0)
    state_score = state_only._violation(profiles[0], 0.0, 1.0)

    assert history_score > state_score
    np.testing.assert_array_equal(state_only.rotation_debt, debt)


def test_scalar_l2_budget_aggregation_differs_from_directional_max() -> None:
    profiles = (
        DirectionalPlanProfile(4, 4, 31.9, 0.040, 0.052),
        DirectionalPlanProfile(8, 4, 32.7, 0.043, 0.048, safe_fallback=True),
    )
    directional = DyQController(DyQControllerConfig(profiles=profiles))
    scalar = DyQController(
        DyQControllerConfig(
            profiles=profiles,
            budget_aggregation="scalar_l2",
        )
    )

    directional_value = directional._violation(profiles[0], 1.0, 0.0)
    scalar_value = scalar._violation(profiles[0], 1.0, 0.0)

    assert directional_value == pytest.approx(1.0)
    assert scalar_value == pytest.approx(1.0 / np.sqrt(2.0))


def test_same_step_history_alignment_corrects_only_persistent_direction() -> None:
    crossing = (
        DirectionalPlanProfile(4, 4, 31.9, 0.040, 0.052),
        DirectionalPlanProfile(8, 4, 32.7, 0.043, 0.048, safe_fallback=True),
    )
    controller = DyQController(
        DyQControllerConfig(
            profiles=crossing,
            compensation_signal="internal_qdq",
            compensation_gate="rotation",
            rotation_probe_scale=10.0,
            repay_rotation_debt=False,
            same_step_correction_fraction=0.25,
            same_step_correction_gain_policy="history_alignment",
        )
    )
    seed_history(controller, plan=(8, 4))
    state = np.zeros(8, dtype=np.float32)
    state[:3] = 0.05
    low, _ = controller.select_before_forward(state)
    chunk = np.zeros((5, 3), dtype=np.float32)
    chunk[:, 0] = 0.01
    residual = chunk.sum(axis=0)
    base = flat_actions(rotation=0.2)
    first, first_diag = controller.observe_after_forward(
        low, base, residual, chunk
    )
    assert first_diag["same_step_correction_gain"] == pytest.approx(0.0)
    np.testing.assert_allclose(first, base)

    low_again, _ = controller.select_before_forward(state)
    second, second_diag = controller.observe_after_forward(
        low_again, base, residual, chunk
    )
    assert second_diag["same_step_correction_gain"] == pytest.approx(1.0)
    assert second_diag["same_step_correction_dose"] > 0.0
    assert np.all(second[:5, 3] < base[:5, 3])


def test_initial_plan_overrides_only_the_cold_start_fallback() -> None:
    controller = DyQController(config(initial_plan=(4, 4)))
    state = np.zeros(8, dtype=np.float32)
    first, score = controller.select_before_forward(state)
    assert first == (4, 4)
    assert np.isinf(score)
    controller.observe_after_forward(first, flat_actions())
    state[:3] = 0.05
    second, _ = controller.select_before_forward(state)
    assert second != (4, 4)


def test_initial_plan_must_be_profiled() -> None:
    with pytest.raises(KeyError):
        config(initial_plan=(16, 16))


def test_initial_kinematic_gate_applies_only_without_history() -> None:
    gate = InitialKinematicGate(
        feature="kinematic_home_distance",
        center=(0.0,) * 6,
        scale=(1.0,) * 6,
        threshold=1.0,
        low_score_plan=(8, 8),
        high_score_plan=(4, 4),
    )
    for state, expected, expected_score in (
        (np.zeros(8, dtype=np.float32), (8, 8), 0.0),
        (
            np.asarray([2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            (4, 4),
            2.0,
        ),
    ):
        controller = DyQController(config(initial_kinematic_gate=gate))
        first, score = controller.select_before_forward(state)
        assert first == expected
        assert score == pytest.approx(expected_score)
        controller.observe_after_forward(first, flat_actions())
        next_state = state.copy()
        next_state[:3] += 0.05
        _, next_score = controller.select_before_forward(next_state)
        assert next_score != pytest.approx(expected_score)


def test_initial_gate_rejects_fixed_initial_plan_and_unknown_plan() -> None:
    gate = InitialKinematicGate(
        feature="kinematic_home_distance",
        center=(0.0,) * 6,
        scale=(1.0,) * 6,
        threshold=1.0,
        low_score_plan=(8, 8),
        high_score_plan=(4, 4),
    )
    with pytest.raises(ValueError):
        config(initial_plan=(4, 4), initial_kinematic_gate=gate)
    with pytest.raises(KeyError):
        config(
            initial_kinematic_gate=InitialKinematicGate(
                feature="kinematic_home_distance",
                center=(0.0,) * 6,
                scale=(1.0,) * 6,
                threshold=1.0,
                low_score_plan=(16, 16),
                high_score_plan=(4, 4),
            )
        )


def test_state_and_output_contracts() -> None:
    controller = DyQController(config())
    with pytest.raises(ValueError):
        controller.select_before_forward(np.zeros(7, dtype=np.float32))
    plan, _ = controller.select_before_forward(np.zeros(8, dtype=np.float32))
    with pytest.raises(RuntimeError):
        controller.select_before_forward(np.zeros(8, dtype=np.float32))
    with pytest.raises(ValueError):
        controller.observe_after_forward(plan, np.zeros((5, 7), dtype=np.float32))


def test_frozen_a2_profile_loads_and_contains_no_task_rule() -> None:
    frozen = load_controller_config(
        Path(__file__).parents[1] / "configs" / "pi05_plan_profiles.json"
    )
    assert {profile.plan for profile in frozen.profiles} == {
        (2, 4),
        (4, 4),
        (8, 4),
        (16, 16),
    }
    assert frozen.profile((2, 4)).rotation_error_q90 > frozen.profile(
        (4, 4)
    ).rotation_error_q90
