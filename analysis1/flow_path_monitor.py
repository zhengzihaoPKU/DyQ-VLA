"""Read-only excess-path monitor for the existing pi0 flow solve.

Every denoising iteration already calls ``action_out_proj`` and returns a
velocity field.  With a constant Euler step, the ratio

    sum_i ||dt * v_i|| / ||sum_i dt * v_i|| - 1

is exactly the generated path length divided by its endpoint displacement,
minus one.  The constant ``dt`` cancels.  The monitor adds no model call and
does not alter the action path.
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import torch


class FlowPathMonitor:
    """Observe action velocity fields already produced during inference."""

    def __init__(self, action_out_proj: torch.nn.Module, action_dims: int = 6) -> None:
        if action_dims <= 0:
            raise ValueError("action_dims must be positive")
        self.action_dims = int(action_dims)
        self.enabled = False
        self._velocities: list[torch.Tensor] = []
        self._handle = action_out_proj.register_forward_hook(self._hook)

    def _hook(self, module: torch.nn.Module, inputs, output):
        del module, inputs
        if not self.enabled:
            return None
        if not isinstance(output, torch.Tensor) or output.ndim != 3:
            raise ValueError(
                f"Unexpected action velocity: {type(output)} "
                f"shape={getattr(output, 'shape', None)}"
            )
        if output.shape[0] != 1 or output.shape[-1] < self.action_dims:
            raise ValueError(f"Unexpected action velocity shape: {tuple(output.shape)}")
        self._velocities.append(output.detach())
        return None

    def begin(self, enabled: bool) -> None:
        self.enabled = bool(enabled)
        self._velocities = []

    def finish(self) -> Dict[str, object]:
        if not self.enabled:
            return {"enabled": False, "calls": 0}
        if not self._velocities:
            raise RuntimeError("Flow-path monitoring was enabled but no velocity was observed")
        velocity = torch.cat(self._velocities, dim=0).float()
        selected = velocity[..., : self.action_dims]
        flattened = selected.flatten(start_dim=1)
        path_length = torch.linalg.vector_norm(flattened, dim=1).sum()
        displacement = torch.linalg.vector_norm(selected.sum(dim=0))
        excess = torch.clamp(path_length / displacement.clamp_min(1e-12) - 1.0, min=0.0)
        return {
            "enabled": True,
            "calls": int(len(self._velocities)),
            "action_dims": int(self.action_dims),
            "excess_path": float(excess.detach().cpu()),
            "path_length_without_dt": float(path_length.detach().cpu()),
            "displacement_without_dt": float(displacement.detach().cpu()),
            "velocity": velocity.detach().cpu().numpy().astype(np.float32),
            "flow_action_delta": (
                -torch.sum(velocity, dim=0) / float(len(velocity))
            ).detach().cpu().numpy().astype(np.float32),
        }

    def close(self) -> None:
        self._handle.remove()
