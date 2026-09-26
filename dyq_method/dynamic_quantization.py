from __future__ import annotations
import numpy as np

class DynamicQuantizationStrategy:

    def __init__(self, profiles, reference_plan):
        self.profiles = tuple(profiles)
        reference = next((p for p in self.profiles if p.plan == reference_plan))
        self.E_d = np.array([[p.translation_error_q90, p.rotation_error_q90] for p in self.profiles], dtype=np.float64)
        self.L = np.array([p.latency_ms for p in self.profiles], dtype=np.float64)
        self.tau_d = np.array([reference.translation_error_q90, reference.rotation_error_q90])
        self.fallback_index = next((i for i, p in enumerate(self.profiles) if p.safe_fallback))

    def select_activation_precision(self, s_hat_t_d, r_previous_d):
        s_hat_t_d = np.asarray(s_hat_t_d, dtype=np.float64)
        r_previous_d = np.asarray(r_previous_d, dtype=np.float64)
        if s_hat_t_d.shape != (2,) or r_previous_d.shape != (2,):
            raise ValueError('s_hat_t_d and r_previous_d must have T/R components')
        if np.isnan(s_hat_t_d).any() or np.any(s_hat_t_d < 0):
            raise ValueError('response sensitivity must be nonnegative and not NaN')
        if not np.isfinite(r_previous_d).all() or np.any(r_previous_d < 0) or r_previous_d[0] != 0:
            raise ValueError('r_previous_d must be finite nonnegative with zero translation history')
        if not np.isfinite(s_hat_t_d).all():
            constraints = np.full(len(self.profiles), np.inf)
        else:
            constraints = np.max(s_hat_t_d * (self.E_d + r_previous_d) / self.tau_d, axis=1)
        feasible = np.flatnonzero(constraints <= 1)
        index = int(feasible[np.argmin(self.L[feasible])]) if feasible.size else self.fallback_index
        return (self.profiles[index].plan, float(constraints[index]), {p.plan: float(v) for p, v in zip(self.profiles, constraints)})
