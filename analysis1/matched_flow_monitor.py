"""Matched-flow causal edge cuts on the quantized pi0 denoising solve."""

from __future__ import annotations

import hashlib
import types
from typing import Dict, Iterable

import numpy as np
import torch

from analysis1.activation_qdq_controller import ActivationQDQController


def _tensor_hash(*values: torch.Tensor) -> str:
    digest = hashlib.sha256()
    for value in values:
        array = value.detach().float().cpu().numpy()
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


class MatchedFlowMonitor:
    """Re-evaluate scope-off velocities at the exact full-W4A4 flow state."""

    def __init__(
        self,
        model: torch.nn.Module,
        controller: ActivationQDQController,
    ) -> None:
        self._model = model
        self._controller = controller
        self._original = model.denoise_step

        def wrapped(model_self, *args, **kwargs):
            del model_self
            return self._denoise(*args, **kwargs)

        model.denoise_step = types.MethodType(wrapped, model)
        self.begin(False)

    def begin(
        self,
        enabled: bool,
        scopes: Iterable[str] = ("exit1_off", "exit4_off"),
    ) -> None:
        self.enabled = bool(enabled)
        self.scopes = tuple(scopes)
        self._full: list[torch.Tensor] = []
        self._shadow: Dict[str, list[torch.Tensor]] = {
            scope: [] for scope in self.scopes
        }
        self._input_hashes: list[str] = []
        self._cache_ids: list[int] = []

    def _denoise(
        self,
        state,
        prefix_pad_masks,
        past_key_values,
        x_t,
        timestep,
    ):
        if not self.enabled:
            return self._original(
                state,
                prefix_pad_masks,
                past_key_values,
                x_t,
                timestep,
            )
        previous = (self._controller.mask, self._controller.alpha)
        self._controller.configure("full", 1.0)
        full = self._original(
            state,
            prefix_pad_masks,
            past_key_values,
            x_t,
            timestep,
        )
        self._full.append(full.detach())
        self._input_hashes.append(_tensor_hash(x_t, timestep))
        self._cache_ids.append(id(past_key_values))
        try:
            for scope in self.scopes:
                self._controller.configure(scope, 1.0)
                shadow = self._original(
                    state,
                    prefix_pad_masks,
                    past_key_values,
                    x_t,
                    timestep,
                )
                self._shadow[scope].append(shadow.detach())
        finally:
            self._controller.configure(*previous)
        return full

    def finish(self) -> Dict[str, object]:
        if not self.enabled:
            return {"enabled": False, "calls": 0}
        calls = len(self._full)
        if calls == 0:
            raise RuntimeError("Matched-flow monitor observed no denoising calls")
        full = torch.cat(self._full, dim=0).float()
        result: Dict[str, object] = {
            "enabled": True,
            "calls": calls,
            "scopes": list(self.scopes),
            "input_hashes": list(self._input_hashes),
            "same_cache_object": len(set(self._cache_ids)) == 1,
            "full_velocity": full.detach().cpu().numpy().astype(np.float32),
        }
        dt = -1.0 / float(calls)
        for scope in self.scopes:
            if len(self._shadow[scope]) != calls:
                raise RuntimeError(f"Incomplete matched-flow shadow for {scope}")
            shadow = torch.cat(self._shadow[scope], dim=0).float()
            delta = full - shadow
            result[f"shadow_velocity_{scope}"] = (
                shadow.detach().cpu().numpy().astype(np.float32)
            )
            result[f"action_residual_{scope}"] = (
                dt
                * torch.sum(delta, dim=0)
            ).detach().cpu().numpy().astype(np.float32)
        return result

    def close(self) -> None:
        self._model.denoise_step = self._original
