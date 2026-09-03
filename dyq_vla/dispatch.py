from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping

import numpy as np

from .compensation import CompensationState, RotationChunkObserver
from .controller import DyQController
from .scheduler import make_controller


def plan_name(plan: tuple[int, int]) -> str:
    return f"P{int(plan[0])}F{int(plan[1])}"


def load_observer(path: str | Path) -> RotationChunkObserver:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return RotationChunkObserver(
        plan=str(payload["candidate_plan"]),
        matrix=np.asarray(
            payload["rotation_action_chunk_observer_matrix"], dtype=np.float64
        ),
        bias=np.asarray(
            payload["rotation_action_chunk_observer_bias"], dtype=np.float64
        ),
        acceptance_threshold_nrmse=float(payload["acceptance_threshold_nrmse"]),
        dose_cap_nrmse=float(payload["dose_cap_nrmse"]),
    )


class DyQRuntimeController:
    def __init__(
        self,
        controller: DyQController,
        observers: Mapping[str, RotationChunkObserver] | None = None,
    ) -> None:
        self.controller = controller
        self.observers = dict(observers or {})
        self.compensation = CompensationState()

    @classmethod
    def from_files(
        cls,
        controller_path: str | Path,
        *,
        suite_name: str,
        observer_paths: Mapping[str, str | Path] | None = None,
    ) -> "DyQRuntimeController":
        observers = {
            name: load_observer(path)
            for name, path in (observer_paths or {}).items()
        }
        return cls(
            make_controller(Path(controller_path), suite_name=suite_name),
            observers,
        )

    def select(self, state: np.ndarray) -> tuple[int, int]:
        selected, _ = self.controller.select_before_forward(state)
        return selected

    def update(
        self,
        plan: tuple[int, int],
        raw_actions: np.ndarray,
    ) -> tuple[np.ndarray, dict[str, object]]:
        actions, diagnostics = self.controller.observe_after_forward(
            plan, raw_actions
        )
        observer = self.observers.get(plan_name(plan))
        observer_diagnostics: dict[str, object] | None = None
        if observer is not None:
            corrected_raw, observer_diagnostics = self.compensation.apply(
                observer, raw_actions
            )
            actions[:5, 3:6] += (
                corrected_raw[:5, 3:6] - raw_actions[:5, 3:6]
            )
        rejected = bool(
            observer_diagnostics is not None
            and observer_diagnostics["rejected"]
        )
        uncertainty = float(
            0.0
            if observer_diagnostics is None
            else observer_diagnostics["scheduler_uncertainty"]
        )
        feedback = getattr(self.controller, "set_previous_observer_feedback", None)
        if feedback is not None:
            feedback(rejected=rejected, uncertainty_nrmse=uncertainty)
        diagnostics["observer"] = observer_diagnostics
        return actions, diagnostics
