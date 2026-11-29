"""Request-scoped activation-QDQ masks and interpolation for causal analysis."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Iterable

import torch


LAYER_PATTERN = re.compile(r"\.layers\.(\d+)\.")
MASKS = (
    "full",
    "exit1_off",
    "exit4_off",
    "expert_off",
    "vlm_off",
    "vlm_scaled",
)
ACTIVATION_BITS = (16, 8, 7, 6, 5, 4, 2)


def _group(name: str) -> str:
    if ".gemma_expert.model." in name:
        return "expert"
    if ".paligemma.model.language_model." in name:
        return "vlm"
    raise ValueError(f"Unknown activation-QDQ group for {name}")


def _is_exit(name: str) -> bool:
    return name.endswith(".self_attn.o_proj") or name.endswith(".mlp.down_proj")


class ActivationQDQController:
    """Choose which registered activation QDQ sites are active for one request."""

    def __init__(self, target_names: Iterable[str], activation_bits: int) -> None:
        self.target_names = tuple(sorted(target_names))
        numeric_bits = int(activation_bits)
        if numeric_bits not in ACTIVATION_BITS:
            raise ValueError(
                f"Unsupported activation bits {numeric_bits}; expected {ACTIVATION_BITS}"
            )
        self.default_activation_bits = numeric_bits
        self.activation_bits = numeric_bits
        self.vlm_bits = numeric_bits
        self.expert_bits = numeric_bits
        expert_layers = [
            int(match.group(1))
            for name in self.target_names
            if _group(name) == "expert"
            and (match := LAYER_PATTERN.search(name)) is not None
        ]
        if not expert_layers:
            raise ValueError("Activation-QDQ controller found no expert layers")
        self.last_expert_layer = max(expert_layers)
        self.last4_cutoff = self.last_expert_layer - 3
        self.mask = "full"
        self.alpha = 1.0

    def configure(
        self,
        mask: str = "full",
        alpha: float = 1.0,
        activation_bits: int | None = None,
        *,
        prefix_bits: int | None = None,
        flow_bits: int | None = None,
    ) -> None:
        if mask not in MASKS:
            raise ValueError(f"Unknown activation mask {mask}; expected one of {MASKS}")
        numeric_alpha = float(alpha)
        if not 0.0 <= numeric_alpha <= 1.0:
            raise ValueError("activation alpha must be in [0, 1]")
        numeric_bits = (
            self.default_activation_bits
            if activation_bits is None
            else int(activation_bits)
        )
        if numeric_bits not in ACTIVATION_BITS:
            raise ValueError(
                f"Unsupported activation bits {numeric_bits}; expected {ACTIVATION_BITS}"
            )
        self.mask = mask
        self.alpha = numeric_alpha
        self.activation_bits = numeric_bits
        self.vlm_bits = numeric_bits if prefix_bits is None else int(prefix_bits)
        self.expert_bits = numeric_bits if flow_bits is None else int(flow_bits)
        for group, bits in (("vlm", self.vlm_bits), ("expert", self.expert_bits)):
            if bits not in ACTIVATION_BITS:
                raise ValueError(
                    f"Unsupported {group} activation bits {bits}; expected {ACTIVATION_BITS}"
                )

    def bits_for(self, name: str) -> int:
        """Return the request-scoped precision for one registered module."""

        return self.expert_bits if _group(name) == "expert" else self.vlm_bits

    def active(self, name: str) -> bool:
        if self.bits_for(name) >= 16:
            return False
        group = _group(name)
        if self.mask == "expert_off" and group == "expert":
            return False
        if self.mask == "vlm_off" and group == "vlm":
            return False
        match = LAYER_PATTERN.search(name)
        layer = int(match.group(1)) if match is not None else -1
        if (
            self.mask == "exit1_off"
            and group == "expert"
            and layer == self.last_expert_layer
            and _is_exit(name)
        ):
            return False
        if (
            self.mask == "exit4_off"
            and group == "expert"
            and layer >= self.last4_cutoff
            and _is_exit(name)
        ):
            return False
        return True

    def apply(
        self,
        name: str,
        original: torch.Tensor,
        quantized: torch.Tensor,
    ) -> torch.Tensor:
        if not self.active(name):
            return original
        group = _group(name)
        effective_alpha = (
            self.alpha if self.mask != "vlm_scaled" or group == "vlm" else 1.0
        )
        if effective_alpha == 0.0:
            return original
        if effective_alpha == 1.0:
            return quantized
        value = original.float() + effective_alpha * (
            quantized.float() - original.float()
        )
        return value.to(original.dtype)

    def disabled_names(self, mask: str) -> tuple[str, ...]:
        previous = (
            self.mask,
            self.alpha,
            self.activation_bits,
            self.vlm_bits,
            self.expert_bits,
        )
        self.configure(
            mask,
            1.0,
            self.activation_bits,
            prefix_bits=self.vlm_bits,
            flow_bits=self.expert_bits,
        )
        try:
            return tuple(name for name in self.target_names if not self.active(name))
        finally:
            self.configure(
                previous[0],
                previous[1],
                previous[2],
                prefix_bits=previous[3],
                flow_bits=previous[4],
            )

    def scope_hash(self) -> str:
        payload = {
            "activation_bits": self.activation_bits,
            "vlm_bits": self.vlm_bits,
            "expert_bits": self.expert_bits,
            "alpha": self.alpha,
            "disabled": self.disabled_names(self.mask),
            "mask": self.mask,
            "target_names": self.target_names,
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(encoded).hexdigest()
