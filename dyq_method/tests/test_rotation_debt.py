import numpy as np

from analysis1.constants import ACTION_SCALES
from dyq_method.rotation_debt import RotationDebtState, signed_q_step


def residual(rotation=(0.0, 0.0, 0.0), translation=(0.0, 0.0, 0.0)) -> np.ndarray:
    value = np.zeros((10, 32), dtype=np.float32)
    value[:5, :3] = np.asarray(translation, dtype=np.float32)
    value[:5, 3:6] = np.asarray(rotation, dtype=np.float32)
    return value


def test_signed_q_step_uses_only_the_executed_head() -> None:
    value = residual(rotation=(0.1, -0.2, 0.3))
    value[5:, :6] = 99.0
    np.testing.assert_allclose(signed_q_step(value)[3:6], [0.5, -1.0, 1.5])


def test_translation_is_local_and_rotation_cancels_signed_history() -> None:
    debt = RotationDebtState(retention=1.0)
    debt.observe_a4(residual(rotation=(0.1, 0.0, 0.0), translation=(5.0, 0.0, 0.0)))
    assert debt.state[0] > 0.0
    assert np.all(debt.state[1:] == 0.0)
    debt.observe_a4(residual(rotation=(-0.1, 0.0, 0.0)))
    np.testing.assert_allclose(debt.state, 0.0, atol=1e-7)


def test_a8_repayment_has_correct_sign_and_subtracts_realized_action() -> None:
    debt = RotationDebtState(retention=1.0)
    debt.observe_a4(residual(rotation=(0.01, -0.02, 0.03)))
    before = debt.state.copy()
    base = np.zeros((10, 7), dtype=np.float32)
    treated, diagnostics = debt.repay_at_a8(base)
    realized = np.sum(
        (treated[:5, 3:6] - base[:5, 3:6]) / ACTION_SCALES[None, 3:6],
        axis=0,
    )
    assert float(np.dot(realized, diagnostics["scaled_rotation_debt"])) < 0.0
    assert diagnostics["dose_nrmse"] > 0.0
    assert np.linalg.norm(debt.state) < np.linalg.norm(before)
