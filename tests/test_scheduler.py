from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from dyq_vla.constants import ACTION_SCALES
from dyq_vla.controller import load_controller_config
from dyq_vla.scheduler import (
    PhysicalFeedbackController,
    make_controller,
    relative_rotation_vector,
)


ROOT = Path(__file__).parents[1]
PLAN_PROFILE = ROOT / "configs" / "pi05_plan_profiles.json"
CONTROLLER_PROFILE = ROOT / "configs" / "pi05_controller.json"


def test_profile_contains_all_runtime_candidates() -> None:
    config = load_controller_config(PLAN_PROFILE)
    assert {profile.plan for profile in config.profiles} == {
        (2, 4),
        (4, 4),
        (8, 4),
        (16, 16),
    }
    assert config.profile((8, 4)).safe_fallback
    assert not config.profile((2, 4)).safe_fallback
    assert not config.profile((16, 16)).safe_fallback


def test_first_request_preserves_p8_fallback() -> None:
    controller = make_controller(CONTROLLER_PROFILE, suite_name="libero_goal")
    plan, score = controller.select_before_forward(np.zeros(8))
    assert plan == (8, 4)
    assert np.isinf(score)


def test_a2_and_p16_are_not_hard_filtered() -> None:
    controller = make_controller(CONTROLLER_PROFILE, suite_name="libero_goal")
    plans = {profile.plan for profile in controller.config.profiles}
    assert (2, 4) in plans
    assert (16, 16) in plans
    assert controller.config.selection_policy == "feasible"


def test_suite_overrides_are_loaded_relative_to_controller_file() -> None:
    spatial = make_controller(CONTROLLER_PROFILE, suite_name="libero_spatial")
    goal = make_controller(CONTROLLER_PROFILE, suite_name="libero_goal")
    assert spatial.config.budget_aggregation == "scalar_l2"
    assert goal.config.budget_aggregation == "directional_max"
    assert spatial.translation_command_threshold != goal.translation_command_threshold


def test_relative_rotation_vector_known_angle() -> None:
    previous = np.zeros(3)
    current = np.asarray([0.0, 0.0, math.pi / 2.0])
    np.testing.assert_allclose(
        relative_rotation_vector(current, previous), current, atol=1e-12
    )


def test_motion_risk_uses_normalized_physical_feedback() -> None:
    config = load_controller_config(PLAN_PROFILE)
    controller = PhysicalFeedbackController(
        config,
        translation_command_threshold=2.0,
        rotation_tracking_threshold=0.5,
    )
    controller.previous_state = np.zeros(8)
    controller.previous_actions = np.zeros((10, 7), dtype=np.float64)
    controller.previous_actions[:5, 0] = ACTION_SCALES[0] / 5.0
    controller.previous_actions[:5, 5] = ACTION_SCALES[5] * 0.1 / 5.0
    state = np.zeros(8)
    state[5] = ACTION_SCALES[5] * 0.05
    translation, rotation = controller._motion_risks(state)
    assert np.isclose(translation, 0.5)
    assert np.isclose(rotation, 1.0)
