"""Read-only π0 action-expert feature monitor.

The monitor observes the tensor immediately before ``action_out_proj``.  This
is the final action-expert hidden state before it is decoded into the velocity
field.  A forward pre-hook returns no replacement inputs, so the policy action
path is unchanged.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch


class ActionExpertLatentMonitor:
    def __init__(self, action_out_proj: torch.nn.Module) -> None:
        self.enabled = False
        self._latest: torch.Tensor | None = None
        self._calls = 0
        self._handle = action_out_proj.register_forward_pre_hook(self._hook)

    def _hook(self, module: torch.nn.Module, inputs: Tuple[torch.Tensor, ...]):
        del module
        if self.enabled and inputs and isinstance(inputs[0], torch.Tensor):
            # Keep only a detached reference to the latest denoising step on
            # device.  The single device-to-host copy happens in finish().
            self._latest = inputs[0].detach()
            self._calls += 1
        return None

    def begin(self, enabled: bool) -> None:
        self.enabled = bool(enabled)
        self._latest = None
        self._calls = 0

    def finish(self) -> Dict[str, object]:
        if not self.enabled:
            return {"enabled": False, "calls": 0}
        if self._latest is None:
            raise RuntimeError("Latent monitoring was enabled but action_out_proj was not called")
        value = self._latest.float().detach().cpu().numpy()
        if value.ndim != 3 or value.shape[0] != 1 or value.shape[1] != 10:
            raise ValueError(f"Unexpected action-expert latent shape: {value.shape}")
        return {
            "enabled": True,
            "calls": int(self._calls),
            "action_expert": np.asarray(value[0], dtype=np.float32),
        }

    def close(self) -> None:
        self._handle.remove()
