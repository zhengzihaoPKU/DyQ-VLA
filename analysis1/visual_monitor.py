"""Read-only monitor for the image tokens already computed by π0.5.

The hook observes the output of PaliGemma's multimodal projector.  To keep the
runtime payload small while retaining spatial information, the 16x16 token
grid is average-pooled to 4x4 on device.  The forward hook never returns a
replacement output, so enabling the monitor cannot change policy actions.
"""

from __future__ import annotations

import math
from typing import Dict

import numpy as np
import torch
from torch.nn import functional as F


class VisualTokenMonitor:
    def __init__(self, projector: torch.nn.Module, grid_size: int = 4) -> None:
        self.enabled = False
        self.grid_size = int(grid_size)
        self._latest: list[torch.Tensor] = []
        self._calls = 0
        self._handle = projector.register_forward_hook(self._hook)

    def _hook(self, module: torch.nn.Module, inputs, output):
        del module, inputs
        if not self.enabled:
            return None
        if not isinstance(output, torch.Tensor) or output.ndim != 3:
            raise ValueError(
                f"Unexpected multimodal-projector output: {type(output)} "
                f"shape={getattr(output, 'shape', None)}"
            )
        batch, tokens, width = output.shape
        side = int(math.isqrt(tokens))
        if batch != 1 or side * side != tokens:
            raise ValueError(f"Expected (1, square_tokens, width), got {tuple(output.shape)}")
        grid = output.detach().reshape(batch, side, side, width).permute(0, 3, 1, 2)
        pooled = F.adaptive_avg_pool2d(grid.float(), (self.grid_size, self.grid_size))
        pooled = pooled.permute(0, 2, 3, 1).reshape(
            self.grid_size * self.grid_size, width
        )
        self._latest.append(pooled.detach())
        self._calls += 1
        return None

    def begin(self, enabled: bool) -> None:
        self.enabled = bool(enabled)
        self._latest = []
        self._calls = 0

    def finish(self) -> Dict[str, object]:
        if not self.enabled:
            return {"enabled": False, "calls": 0}
        if not self._latest:
            raise RuntimeError("Visual monitoring was enabled but the projector was not called")
        widths = {int(value.shape[-1]) for value in self._latest}
        if len(widths) != 1:
            raise ValueError(f"Inconsistent visual widths: {sorted(widths)}")
        value = torch.stack(self._latest).cpu().numpy()
        return {
            "enabled": True,
            "calls": int(self._calls),
            "grid_size": int(self.grid_size),
            "grid": np.asarray(value, dtype=np.float32),
        }

    def close(self) -> None:
        self._handle.remove()
