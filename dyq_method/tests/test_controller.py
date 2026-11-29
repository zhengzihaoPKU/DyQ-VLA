from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from dyq_method.controller import (
    DirectionalPlanProfile,
    DyQController,
    DyQControllerConfig,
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
    controller.observe_after_forward(selected, flat_actions())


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
        Path(__file__).parent / "fixtures" / "legacy_a2_profile_v1.json"
    )
    assert {profile.plan for profile in frozen.profiles} == {
        (2, 4),
        (4, 4),
        (8, 8),
    }
    assert frozen.profile((2, 4)).rotation_error_q90 < frozen.profile(
        (4, 4)
    ).rotation_error_q90
