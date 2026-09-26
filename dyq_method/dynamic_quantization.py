from __future__ import annotations
import numpy as np

class DynamicQuantizationStrategy:
    def __init__(self, configurations, reference_b, fallback_b):
        self.configurations = tuple(configurations)
        reference = next(c for c in configurations if c.b == reference_b)
        self.E_d = np.array([[c.E_T, c.E_R] for c in configurations], dtype=float)
        self.L = np.array([c.L_ms for c in configurations], dtype=float)
        self.tau_d = np.array([reference.E_T, reference.E_R], dtype=float)
        self.fallback_index = next(i for i, c in enumerate(configurations) if c.b == fallback_b)

    def select_activation_precision(self, s_hat_t_d, r_previous_d):
        sensitivity = np.asarray(s_hat_t_d, dtype=float)
        history = np.asarray(r_previous_d, dtype=float)
        if sensitivity.shape != (2,) or history.shape != (2,):
            raise ValueError('sensitivity and history must contain T/R components')
        if not np.isfinite(sensitivity).all() or np.any(sensitivity < 0):
            raise ValueError('sensitivity must be finite and nonnegative')
        if not np.isfinite(history).all() or np.any(history < 0) or history[0] != 0:
            raise ValueError('history must be finite nonnegative with zero translation history')
        constraints = np.max(sensitivity * (self.E_d + history) / self.tau_d, axis=1)
        feasible = np.flatnonzero(constraints <= 1.)
        index = int(feasible[np.argmin(self.L[feasible])]) if len(feasible) else self.fallback_index
        return self.configurations[index].b, float(constraints[index]), {c.b: float(v) for c, v in zip(self.configurations, constraints)}
