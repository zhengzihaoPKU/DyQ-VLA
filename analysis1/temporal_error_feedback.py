"""Quantizer-native temporal error feedback for VLM-prefix activations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Iterable

import torch


MODES = ("off", "full", "gated", "anti")


def _is_vlm(name: str) -> bool:
    return ".paligemma.model.language_model." in name


@dataclass(frozen=True)
class PackedResidual:
    values: torch.Tensor
    scale: torch.Tensor | None
    bits: int

    def restore(self, dtype: torch.dtype) -> torch.Tensor:
        if self.scale is None:
            return self.values.to(dtype)
        return (self.values.to(torch.float32) * self.scale).to(dtype)


def _pack(value: torch.Tensor, bits: int) -> PackedResidual:
    detached = value.detach()
    if bits >= 16:
        return PackedResidual(detached.to(torch.bfloat16), None, 16)
    if bits == 1:
        scale = detached.float().abs().mean(dim=-1, keepdim=True).clamp_min(1e-12)
        signs = torch.where(detached >= 0, 1, -1).to(torch.int8)
        return PackedResidual(signs, scale, 1)
    if bits not in (4, 8):
        raise ValueError(f"Unsupported residual storage bits: {bits}")
    qmax = float((1 << (bits - 1)) - 1)
    work = detached.float()
    scale = work.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / qmax
    quantized = torch.round(work / scale).clamp(-qmax, qmax).to(torch.int8)
    return PackedResidual(quantized, scale, bits)


class TemporalErrorFeedbackController:
    """Request-scoped mode with named, copy-on-write residual states."""

    def __init__(self, target_names: Iterable[str]) -> None:
        self.target_names = tuple(sorted(name for name in target_names if _is_vlm(name)))
        self._states: Dict[str, Dict[str, PackedResidual]] = {}
        self.mode = "off"
        self.state_id = ""
        self.storage_bits = 16
        self._residual_sq: list[torch.Tensor] = []
        self._signal_sq: list[torch.Tensor] = []
        self._work: list[torch.Tensor] = []
        self._gate: list[torch.Tensor] = []
        self._calls = 0
        self._shape_resets = 0

    @property
    def state_count(self) -> int:
        return len(self._states)

    @property
    def state_storage_bytes(self) -> int:
        total = 0
        for state in self._states.values():
            for packed in state.values():
                total += packed.values.numel() * packed.values.element_size()
                if packed.scale is not None:
                    total += packed.scale.numel() * packed.scale.element_size()
        return int(total)

    def reset_state(self, state_id: str) -> None:
        self._states.pop(str(state_id), None)

    def clone_state(self, destination: str, source: str) -> None:
        if not destination or not source:
            raise ValueError("Both temporal state ids are required for clone")
        if destination in self._states:
            raise ValueError(f"Refusing to overwrite temporal state {destination}")
        if source not in self._states:
            raise KeyError(f"Unknown temporal source state {source}")
        self._states[destination] = dict(self._states[source])

    def begin(
        self,
        mode: str = "off",
        state_id: str = "",
        *,
        reset: bool = False,
        clone_from: str = "",
        storage_bits: int = 16,
    ) -> None:
        if mode not in MODES:
            raise ValueError(f"Unknown temporal feedback mode {mode}; expected {MODES}")
        if mode != "off" and not state_id:
            raise ValueError("A temporal state id is required when feedback is enabled")
        if storage_bits not in (16, 8, 4, 1):
            raise ValueError("Residual storage bits must be one of 16, 8, 4, 1")
        if reset:
            self.reset_state(state_id)
        if clone_from:
            self.clone_state(state_id, clone_from)
        if mode != "off":
            self._states.setdefault(state_id, {})
        self.mode = mode
        self.state_id = state_id
        self.storage_bits = int(storage_bits)
        self._residual_sq = []
        self._signal_sq = []
        self._work = []
        self._gate = []
        self._calls = 0
        self._shape_resets = 0

    def apply(
        self,
        name: str,
        original: torch.Tensor,
        ordinary_quantized: torch.Tensor,
        quantize: Callable[[torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        if self.mode == "off" or not _is_vlm(name):
            return ordinary_quantized
        state = self._states[self.state_id]
        current = original.detach() - ordinary_quantized.detach()
        packed = state.get(name)
        previous = None if packed is None else packed.restore(original.dtype)
        if previous is not None and previous.shape != original.shape:
            previous = None
            self._shape_resets += 1
        if previous is None:
            previous = torch.zeros_like(original)
        previous_f = previous.float()
        current_f = current.float()
        denominator = torch.sum(previous_f * previous_f).clamp_min(1e-12)
        signed_work = torch.sum(previous_f * current_f)
        if self.mode == "full":
            gate = torch.ones((), device=original.device, dtype=torch.float32)
        elif self.mode == "anti":
            gate = -torch.ones((), device=original.device, dtype=torch.float32)
        else:
            gate = torch.clamp(signed_work / denominator, 0.0, 1.0)
        adjusted = original + gate.to(original.dtype) * previous
        quantized = quantize(adjusted)
        residual = adjusted.detach() - quantized.detach()
        state[name] = _pack(residual, self.storage_bits)
        self._residual_sq.append(torch.sum(residual.float().square()))
        self._signal_sq.append(torch.sum(original.detach().float().square()))
        self._work.append(signed_work)
        self._gate.append(gate)
        self._calls += 1
        return quantized

    def finish(self, drop_state_ids: Iterable[str] = ()) -> Dict[str, object]:
        def scalar_sum(values: list[torch.Tensor]) -> float:
            if not values:
                return 0.0
            return float(torch.stack(values).sum().detach().cpu())

        residual_sq = scalar_sum(self._residual_sq)
        signal_sq = scalar_sum(self._signal_sq)
        work = scalar_sum(self._work)
        if self._gate:
            gates = torch.stack(self._gate).detach().float().cpu()
            gate_mean = float(gates.mean())
            gate_positive = float(torch.mean((gates > 0).float()))
        else:
            gate_mean = 0.0
            gate_positive = 0.0
        for state_id in drop_state_ids:
            self.reset_state(str(state_id))
        return {
            "mode": self.mode,
            "state_id": self.state_id,
            "storage_bits": self.storage_bits,
            "module_calls": self._calls,
            "shape_resets": self._shape_resets,
            "residual_sq": residual_sq,
            "signal_sq": signal_sq,
            "debt_ratio": float((residual_sq / (signal_sq + 1e-12)) ** 0.5),
            "signed_work": work,
            "gate_mean": gate_mean,
            "gate_positive_fraction": gate_positive,
            "resident_state_count": self.state_count,
            "resident_state_storage_bytes": self.state_storage_bytes,
        }
