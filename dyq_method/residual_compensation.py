from __future__ import annotations
import numpy as np

def compensate_rotation_error(actions, residual, *, horizon, eta):
    commands = np.asarray(actions, dtype=float)
    e_hat = np.asarray(residual, dtype=float)
    if commands.ndim != 2 or commands.shape[1] < 6 or not np.isfinite(commands).all():
        raise ValueError('commands must be finite [tokens, >=6]')
    if type(horizon) is not int or not 1 <= horizon <= len(commands):
        raise ValueError('invalid execution horizon')
    if np.any(np.abs(commands[:, :6]) > 1.):
        raise ValueError('commands must be normalized and bounded before compensation')
    if e_hat.shape != (3,) or not np.isfinite(e_hat).all():
        raise ValueError('residual must be finite [3] in rotation-command coordinates')
    if not np.isfinite(eta) or not 0 < eta <= 1:
        raise ValueError('eta must be in (0,1]')
    active = np.abs(e_hat) > 0
    alpha_max = 1.
    if np.any(active):
        capacity = horizon * (1. - np.abs(commands[:horizon, 3:6][:, active])) / np.abs(e_hat[active])
        alpha_max = float(min(1., capacity.min()))
    alpha_t = float(eta * alpha_max)
    corrected = commands.copy()
    corrected[:horizon, 3:6] -= alpha_t / horizon * e_hat
    if np.any(np.abs(corrected[:horizon, 3:6]) > 1. + 1e-12):
        raise ArithmeticError('bounded compensation exceeded action range')
    return corrected, {'alpha_t': alpha_t, 'alpha_max': alpha_max, 'eta': eta, 'h': horizon}
