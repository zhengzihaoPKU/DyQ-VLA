"""Read-only language-to-visual attention monitor for pi0.5 prefix inference.

The prefix transformer already materializes eager attention probabilities.
This monitor retains only the final-layer language-query to visual-key block;
it never replaces a module output and does not add a model forward.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch


class LanguageVisualMarginMonitor:
    """Observe final-layer language grounding over existing visual tokens."""

    def __init__(
        self,
        layer: torch.nn.Module,
        *,
        visual_tokens: int = 768,
        language_tokens: int = 200,
    ) -> None:
        if visual_tokens <= 0 or language_tokens <= 0:
            raise ValueError("visual_tokens and language_tokens must be positive")
        self.visual_tokens = int(visual_tokens)
        self.language_tokens = int(language_tokens)
        self.enabled = False
        self._records: list[torch.Tensor] = []
        self._handle = layer.self_attn.register_forward_hook(self._hook)

    def _hook(self, module: torch.nn.Module, inputs: Any, output: Any):
        del module, inputs
        if not self.enabled:
            return None
        if not isinstance(output, tuple) or len(output) < 2:
            raise ValueError("Unexpected Gemma attention output")
        weights = output[1]
        if not isinstance(weights, torch.Tensor) or weights.ndim != 4:
            raise ValueError("Language-visual monitoring requires eager attention")
        required = self.visual_tokens + self.language_tokens
        # The hooked PaliGemma layer is used for the prefix prefill.  Ignore
        # any future call whose query/key extent does not contain the complete
        # frozen prefix layout.
        if weights.shape[-2] < required or weights.shape[-1] < required:
            return None
        block = weights[
            ...,
            self.visual_tokens : self.visual_tokens + self.language_tokens,
            : self.visual_tokens,
        ]
        reduced = block.detach().float().mean(dim=(0, 1))
        self._records.append(reduced)
        return None

    def begin(self, enabled: bool) -> None:
        self.enabled = bool(enabled)
        self._records = []

    def finish(self) -> dict[str, object]:
        if not self.enabled:
            return {"enabled": False, "calls": 0}
        if len(self._records) != 1:
            raise RuntimeError(
                "Expected exactly one prefix attention call, got "
                f"{len(self._records)}"
            )
        value = self._records[0].detach().cpu().numpy().astype(np.float32)
        return {
            "enabled": True,
            "calls": 1,
            "visual_tokens": self.visual_tokens,
            "language_tokens": self.language_tokens,
            "attention": value,
        }

    def close(self) -> None:
        self._handle.remove()
