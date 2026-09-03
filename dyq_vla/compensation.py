"""Plan-specific, same-replan rotation compensation safety gate."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .constants import DOSE_CAP_NRMSE, REJECT_ABOVE_NRMSE, REPLAN_STEPS, ROTATION_ACTION_SCALES


def nrmse(value: np.ndarray) -> float:
    array = np.asarray(value, dtype=np.float64)
    return float(np.sqrt(np.mean(np.square(array))))


@dataclass(frozen=True)
class RotationChunkObserver:
    """One independently calibrated observer for exactly one precision plan."""

    plan: str
    matrix: np.ndarray
    bias: np.ndarray
    acceptance_threshold_nrmse: float = REJECT_ABOVE_NRMSE
    dose_cap_nrmse: float = DOSE_CAP_NRMSE

    def __post_init__(self) -> None:
        matrix = np.asarray(self.matrix, dtype=np.float64)
        bias = np.asarray(self.bias, dtype=np.float64)
        if self.plan not in {"P4F4", "P8F4", "P2F4"}:
            raise ValueError(f"unsupported observer plan: {self.plan}")
        if matrix.shape != (15, 15) or not np.isfinite(matrix).all():
            raise ValueError("observer matrix must be finite [15,15]")
        if bias.shape != (15,) or not np.isfinite(bias).all():
            raise ValueError("observer bias must be finite [15]")
        if not 0.0 < self.acceptance_threshold_nrmse <= REJECT_ABOVE_NRMSE:
            raise ValueError("observer threshold must be in (0,0.015]")
        if not 0.0 < self.dose_cap_nrmse <= DOSE_CAP_NRMSE:
            raise ValueError("observer dose cap must be in (0,0.01]")
        object.__setattr__(self, "matrix", matrix)
        object.__setattr__(self, "bias", bias)

    def predict_normalized_residual(self, rotation_chunk: np.ndarray) -> np.ndarray:
        chunk = np.asarray(rotation_chunk, dtype=np.float64)
        if chunk.shape != (REPLAN_STEPS, 3) or not np.isfinite(chunk).all():
            raise ValueError("rotation chunk must be finite [5,3]")
        normalized = chunk / ROTATION_ACTION_SCALES[None, :]
        return (self.matrix @ normalized.reshape(-1) + self.bias).reshape(5, 3)


@dataclass
class CompensationState:
    """Minimal audit state; rejected predictions never become temporal debt."""

    rotation_debt: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    current_scheduler_uncertainty: float = 0.0

    def apply(
        self,
        observer: RotationChunkObserver,
        actions: np.ndarray,
    ) -> tuple[np.ndarray, dict[str, object]]:
        raw = np.asarray(actions, dtype=np.float32)
        if raw.shape != (10, 7) or not np.isfinite(raw).all():
            raise ValueError("actions must be finite [10,7]")
        predicted = observer.predict_normalized_residual(raw[:5, 3:6])
        predicted_nrmse = nrmse(predicted)
        rejected = predicted_nrmse > observer.acceptance_threshold_nrmse
        executed = raw.copy()
        applied_normalized = np.zeros((5, 3), dtype=np.float64)
        debt_before = np.asarray(self.rotation_debt, dtype=np.float64).copy()
        if rejected:
            # A rejected estimate is usable only as current scheduling
            # uncertainty. It is neither applied nor retained for repayment.
            self.current_scheduler_uncertainty = max(
                self.current_scheduler_uncertainty, predicted_nrmse
            )
        else:
            scale = min(1.0, observer.dose_cap_nrmse / max(predicted_nrmse, 1e-15))
            # y_hat estimates low precision minus P16. Move toward P16 by
            # subtracting the estimate in the same physical action units.
            applied_normalized = -scale * predicted
            executed[:5, 3:6] = (
                raw[:5, 3:6].astype(np.float64)
                + applied_normalized * ROTATION_ACTION_SCALES[None, :]
            ).astype(np.float32)
            self.current_scheduler_uncertainty = 0.0
        if not np.array_equal(self.rotation_debt, debt_before):
            raise AssertionError("same-step observer gate mutated rotation debt")
        diagnostics: dict[str, object] = {
            "plan": observer.plan,
            "prediction_normalized": predicted.copy(),
            "prediction_nrmse": predicted_nrmse,
            "acceptance_threshold_nrmse": observer.acceptance_threshold_nrmse,
            "dose_cap_nrmse": observer.dose_cap_nrmse,
            "rejected": rejected,
            "actual_dose_nrmse": nrmse(applied_normalized),
            "applied_normalized": applied_normalized.copy(),
            "correction_direction": "subtract_predicted_low_minus_p16_residual",
            "scheduler_uncertainty": self.current_scheduler_uncertainty,
            "rotation_debt_before": debt_before,
            "rotation_debt_after": np.asarray(self.rotation_debt).copy(),
        }
        return executed, diagnostics
