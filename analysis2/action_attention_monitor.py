"""Read-only monitor for action-token self-attention already computed by pi0.5.

The PyTorch action expert uses eager attention during the ten flow steps.  The
softmax probabilities therefore already exist; this monitor only retains the
10x10 action-to-action block and averages over heads.  It never replaces a
module output and consequently cannot alter the policy action.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch


class ActionAttentionMonitor:
    """Observe action-to-action attention in every action-expert layer."""

    def __init__(
        self,
        layers: Sequence[torch.nn.Module],
        action_horizon: int = 10,
    ) -> None:
        if action_horizon <= 1:
            raise ValueError("action_horizon must exceed one")
        if not layers:
            raise ValueError("At least one action-expert layer is required")
        self.action_horizon = int(action_horizon)
        self.num_layers = int(len(layers))
        self.enabled = False
        self._records: list[tuple[int, torch.Tensor, torch.Tensor]] = []
        self._handles = [
            layer.self_attn.register_forward_hook(self._hook(layer_index))
            for layer_index, layer in enumerate(layers)
        ]

    def _hook(self, layer_index: int):
        def observe(module: torch.nn.Module, inputs: Any, output: Any):
            del module, inputs
            if not self.enabled:
                return None
            if not isinstance(output, tuple) or len(output) < 2:
                raise ValueError("Unexpected Gemma attention output")
            weights = output[1]
            if not isinstance(weights, torch.Tensor) or weights.ndim != 4:
                raise ValueError(
                    "Action-attention monitoring requires eager attention weights"
                )
            horizon = self.action_horizon
            if weights.shape[-2] < horizon or weights.shape[-1] < horizon:
                raise ValueError(f"Attention tensor is too short: {tuple(weights.shape)}")
            action_block = weights[..., -horizon:, -horizon:]
            prefix_block = weights[..., -horizon:, :-horizon]
            # Batch is fixed to one.  Averaging heads here reduces the retained
            # diagnostic state from 8x10x10 to 10x10 without a model forward.
            reduced = action_block.detach().float().mean(dim=(0, 1))
            # Preserve the already-computed action-to-prefix probabilities as
            # well.  They are *not* renormalized: their row mass relative to
            # the action block is itself a useful visual-grounding signal.
            reduced_prefix = prefix_block.detach().float().mean(dim=(0, 1))
            self._records.append((layer_index, reduced, reduced_prefix))
            return None

        return observe

    def begin(self, enabled: bool) -> None:
        self.enabled = bool(enabled)
        self._records = []

    def finish(self) -> dict[str, object]:
        if not self.enabled:
            return {"enabled": False, "calls": 0}
        if not self._records:
            raise RuntimeError("Action-attention monitoring was enabled but saw no calls")
        layer_indices = np.asarray(
            [layer_index for layer_index, _, _ in self._records], dtype=np.int16
        )
        expected = np.tile(
            np.arange(self.num_layers, dtype=np.int16),
            len(self._records) // self.num_layers,
        )
        if len(self._records) % self.num_layers or not np.array_equal(
            layer_indices, expected
        ):
            raise RuntimeError(
                "Unexpected action-expert layer order: "
                f"calls={len(self._records)}, layers={self.num_layers}"
            )
        values = torch.stack([value for _, value, _ in self._records])
        prefix_values = torch.stack([value for _, _, value in self._records])
        num_flow_steps = len(self._records) // self.num_layers
        values = values.reshape(
            num_flow_steps,
            self.num_layers,
            self.action_horizon,
            self.action_horizon,
        )
        # AutoHorizon averages all transformer blocks and heads, then
        # row-normalizes the extracted action-action map.
        averaged = values.mean(dim=1)
        prefix_averaged = prefix_values.reshape(
            num_flow_steps,
            self.num_layers,
            self.action_horizon,
            prefix_values.shape[-1],
        ).mean(dim=1)
        normalized = averaged / averaged.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        return {
            "enabled": True,
            "calls": int(len(self._records)),
            "num_layers": self.num_layers,
            "num_flow_steps": int(num_flow_steps),
            "action_horizon": self.action_horizon,
            "attention": normalized.detach().cpu().numpy().astype(np.float32),
            "action_to_prefix": (
                prefix_averaged.detach().cpu().numpy().astype(np.float32)
            ),
        }

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()
