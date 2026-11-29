"""Training-free signed action proxy from QDQ residuals already produced online.

The W4A4 analysis scope quantizes activation inputs of the attention and MLP
Linear layers, but it does not quantize ``action_out_proj``.  Quantizing the
action-head input merely for monitoring would therefore create a residual that
is not a source of the measured W4A4 error.

This monitor instead uses two real QDQ sites at the exits of each selected
action-expert block: ``self_attn.o_proj`` and ``mlp.down_proj``.  For a
quantized Linear input x_q and its pre-QDQ value x, the exact local output
perturbation under the resident quantized weight is

    delta_y = W_q (x_q - x).

The perturbations are multiplied by the block's actual residual gates, carried
through the final RMS normalization, and decoded with the existing
``action_out_proj``.  No FP policy, learned parameter, trajectory bank, or
additional full model forward is used.  The calculation is a local residual
flow approximation: it intentionally does not claim to include weight error or
activation errors at q/k/v/gate/up projections.
"""

from __future__ import annotations

import re
import time
from collections import defaultdict
from typing import Dict, Iterable, Mapping, Tuple

import numpy as np
import torch
import torch.nn.functional as F


EXPERT_EXIT_PATTERN = re.compile(
    r"^paligemma_with_expert\.gemma_expert\.model\.layers\.(\d+)\."
    r"(?:(self_attn)\.o_proj|(mlp)\.down_proj)$"
)


def _shadow_norm(
    module: torch.nn.Module,
    hidden: torch.Tensor,
    modulation: torch.Tensor | None,
) -> torch.Tensor:
    """Apply the already-computed final RMSNorm modulation to a shadow input."""

    normalized = module._norm(hidden)  # noqa: SLF001 - exact model implementation
    dense = getattr(module, "dense", None)
    if dense is None:
        weight = getattr(module, "weight")
        return (normalized * (1.0 + weight.float())).to(hidden.dtype)
    if modulation is None:
        raise RuntimeError("Adaptive final RMSNorm did not expose its modulation")
    scale, shift, _ = torch.chunk(modulation, 3, dim=-1)
    if hidden.ndim == 3 and scale.ndim == 2:
        scale = scale.unsqueeze(1)
        shift = shift.unsqueeze(1)
    value = normalized * (1.0 + scale.float()) + shift.float()
    return value.to(hidden.dtype)


class SignedQDQActionMonitor:
    """Project real exit-QDQ residuals into a signed action-space proxy."""

    def __init__(
        self,
        model: torch.nn.Module,
        target_names: Iterable[str],
        maximum_layers: int = 4,
        action_horizon: int = 10,
        collect_rotation_projection: bool = False,
        frozen_rotation_projection: Mapping[str, torch.Tensor] | None = None,
        projection_action_rows: Iterable[int] = (3, 4, 5),
    ) -> None:
        if maximum_layers < 1:
            raise ValueError("maximum_layers must be positive")
        self.action_horizon = int(action_horizon)
        self.projection_action_rows = tuple(int(value) for value in projection_action_rows)
        if (
            not self.projection_action_rows
            or len(self.projection_action_rows) != len(set(self.projection_action_rows))
            or min(self.projection_action_rows) < 0
        ):
            raise ValueError("projection_action_rows must be unique nonnegative rows")
        self.collect_rotation_projection = bool(collect_rotation_projection)
        self.frozen_rotation_projection = (
            None
            if frozen_rotation_projection is None
            else {
                str(kind): torch.as_tensor(value).detach().float().cpu()
                for kind, value in frozen_rotation_projection.items()
            }
        )
        parsed: Dict[int, Dict[str, str]] = defaultdict(dict)
        for name in target_names:
            match = EXPERT_EXIT_PATTERN.match(name)
            if match is None:
                continue
            layer = int(match.group(1))
            kind = "attention" if match.group(2) is not None else "mlp"
            parsed[layer][kind] = name
        complete = sorted(layer for layer, names in parsed.items() if names)
        if not complete:
            raise RuntimeError("No action-expert o_proj/down_proj QDQ site found")
        self.layers = tuple(complete[-maximum_layers:])
        self.primary_layer = self.layers[-1]
        self._layer_kinds = {
            layer: tuple(
                kind for kind in ("attention", "mlp") if kind in parsed[layer]
            )
            for layer in self.layers
        }
        self.primary_kinds = self._layer_kinds[self.primary_layer]
        if self.frozen_rotation_projection is not None and set(
            self.frozen_rotation_projection
        ) != set(self.primary_kinds):
            raise ValueError(
                "frozen rotation projection must match the primary QDQ sites"
            )
        self.selected_names = {
            name
            for layer in self.layers
            for name in parsed[layer].values()
        }
        self._name_to_key = {
            parsed[layer][kind]: (layer, kind)
            for layer in self.layers
            for kind in self._layer_kinds[layer]
        }

        expert = model.paligemma_with_expert.gemma_expert.model
        self._expert = expert
        self._final_norm = expert.norm
        self._action_out = model.action_out_proj
        self._handles = []
        for layer in self.layers:
            block = expert.layers[layer]
            self._handles.append(
                block.input_layernorm.register_forward_hook(
                    self._make_gate_hook(layer, "attention")
                )
            )
            self._handles.append(
                block.post_attention_layernorm.register_forward_hook(
                    self._make_gate_hook(layer, "mlp")
                )
            )
        dense = getattr(self._final_norm, "dense", None)
        if dense is not None:
            self._handles.append(dense.register_forward_hook(self._modulation_hook))
        self._handles.append(self._final_norm.register_forward_hook(self._final_norm_hook))
        self.enabled = False
        self.begin(False)

    def _make_gate_hook(self, layer: int, kind: str):
        def hook(module, inputs, output):
            del module, inputs
            if not self.enabled:
                return None
            if not isinstance(output, tuple) or len(output) != 2:
                raise ValueError("Expected RMSNorm to return (normalized, gate)")
            gate = output[1]
            self._gates[(layer, kind)] = (
                None if gate is None else gate.detach()
            )
            return None

        return hook

    def _modulation_hook(self, module, inputs, output):
        del module, inputs
        if self.enabled:
            if not isinstance(output, torch.Tensor):
                raise ValueError("Unexpected adaptive RMSNorm modulation")
            self._final_modulation = output.detach()
        return None

    def begin(self, enabled: bool) -> None:
        self.enabled = bool(enabled)
        self._gates: Dict[Tuple[int, str], torch.Tensor | None] = {}
        self._local: Dict[Tuple[int, str], torch.Tensor] = {}
        self._final_modulation: torch.Tensor | None = None
        self._velocity: Dict[str, list[torch.Tensor]] = {
            "last1": [],
            "last4": [],
        }
        self._local_energy: Dict[str, list[torch.Tensor]] = {
            "last1": [],
            "last4": [],
        }
        self._primary_delta_input: Dict[str, torch.Tensor] = {}
        self._rotation_velocity_linearized: list[torch.Tensor] = []
        self._rotation_projection: Dict[str, list[torch.Tensor]] = {
            kind: [] for kind in self.primary_kinds
        }
        self._cpu_ms = 0.0

    def configure_rotation_projection(
        self,
        *,
        collect: bool = False,
        frozen: Mapping[str, torch.Tensor] | None = None,
        action_rows: Iterable[int] | None = None,
    ) -> None:
        """Select offline-bank collection or frozen-bank validation mode."""

        if self.enabled:
            raise RuntimeError("finish the active monitor call before reconfiguration")
        if action_rows is not None:
            rows = tuple(int(value) for value in action_rows)
            if not rows or len(rows) != len(set(rows)) or min(rows) < 0:
                raise ValueError("projection action rows must be unique and nonnegative")
            self.projection_action_rows = rows
        self.collect_rotation_projection = bool(collect)
        if frozen is None:
            self.frozen_rotation_projection = None
            return
        if set(frozen) != set(self.primary_kinds):
            raise ValueError("frozen rotation projection must match primary QDQ sites")
        self.frozen_rotation_projection = {
            str(kind): torch.as_tensor(value).detach().float()
            for kind, value in frozen.items()
        }

    def record_activation(
        self,
        name: str,
        module: torch.nn.Linear,
        original: torch.Tensor,
        quantized: torch.Tensor,
    ) -> None:
        """Record an exact local output perturbation at a selected real QDQ site."""

        if not self.enabled or name not in self.selected_names:
            return
        started = time.perf_counter()
        delta_input = quantized.detach() - original.detach()
        delta_output = F.linear(delta_input, module.weight.detach(), bias=None)
        key = self._name_to_key[name]
        self._local[key] = delta_output
        if (
            key[0] == self.primary_layer
            and (
                self.collect_rotation_projection
                or self.frozen_rotation_projection is not None
            )
        ):
            self._primary_delta_input[key[1]] = delta_input
        self._cpu_ms += (time.perf_counter() - started) * 1000.0

    @staticmethod
    def _rotation_norm_pullback(
        module: torch.nn.Module,
        hidden: torch.Tensor,
        action_weight: torch.Tensor,
        modulation: torch.Tensor | None,
    ) -> torch.Tensor:
        """Return d(rotation velocity)/d(hidden) for each action token.

        This is evaluated only while building the offline projection bank.
        Production inference consumes the frozen three-row projection and does
        not form this Jacobian or run an additional GEMM.
        """

        if not hasattr(module, "eps"):
            # Tiny identity norms used by the unit tests deliberately expose
            # no RMS epsilon.
            return action_weight.view(1, 1, *action_weight.shape).expand(
                hidden.shape[0], hidden.shape[1], -1, -1
            )

        value = hidden.float()
        width = int(value.shape[-1])
        if modulation is None:
            scale = 1.0 + module.weight.detach().float()
            scaled_weight = action_weight.float() * scale.unsqueeze(0)
            scaled_weight = scaled_weight.view(1, 1, *scaled_weight.shape)
        else:
            scale, _, _ = torch.chunk(modulation.detach().float(), 3, dim=-1)
            if scale.ndim == 2:
                scale = scale.unsqueeze(1)
            scaled_weight = action_weight.float().view(
                1, 1, *action_weight.shape
            ) * (1.0 + scale).unsqueeze(-2)
        inverse_rms = torch.rsqrt(
            torch.mean(torch.square(value), dim=-1, keepdim=True)
            + float(module.eps)
        )
        dot = torch.sum(
            scaled_weight * value.unsqueeze(-2), dim=-1, keepdim=True
        )
        return (
            scaled_weight * inverse_rms.unsqueeze(-2)
            - value.unsqueeze(-2)
            * dot
            * inverse_rms.pow(3).unsqueeze(-2)
            / float(width)
        )

    def _rotation_projection_for_site(
        self,
        kind: str,
        pullback: torch.Tensor,
        call_index: int,
    ) -> torch.Tensor:
        delta_input = self._primary_delta_input[kind]
        horizon = min(self.action_horizon, int(delta_input.shape[-2]))
        if self.frozen_rotation_projection is not None:
            bank = self.frozen_rotation_projection[kind]
            if bank.ndim != 4 or call_index >= bank.shape[0]:
                raise ValueError(
                    f"invalid frozen {kind} rotation projection shape {tuple(bank.shape)}"
                )
            projection = bank[call_index, -horizon:].to(
                device=delta_input.device, dtype=torch.float32
            )
            if projection.shape != (
                horizon,
                len(self.projection_action_rows),
                delta_input.shape[-1],
            ):
                raise ValueError(
                    f"frozen {kind} projection/input mismatch: "
                    f"{tuple(projection.shape)} vs {tuple(delta_input.shape)}"
                )
            return projection

        primary_block = self._expert.layers[self.primary_layer]
        linear = (
            primary_block.self_attn.o_proj
            if kind == "attention"
            else primary_block.mlp.down_proj
        )
        gate = self._gates[(self.primary_layer, kind)]
        local_pullback = pullback[:, -horizon:]
        if gate is not None:
            gate_value = gate.detach().float()
            if gate_value.ndim == 2:
                gate_value = gate_value.unsqueeze(1)
            local_pullback = local_pullback * gate_value[:, -horizon:].unsqueeze(-2)
        projection = torch.einsum(
            "btok,ki->btoi", local_pullback, linear.weight.detach().float()
        )
        if projection.shape[0] != 1:
            raise ValueError("rotation projection calibration requires batch size one")
        return projection[0]

    def _hidden_delta(self, layers: Iterable[int]) -> torch.Tensor:
        result = None
        for layer in layers:
            for kind in self._layer_kinds[layer]:
                key = (layer, kind)
                if key not in self._local or key not in self._gates:
                    raise RuntimeError(f"Missing signed QDQ state for layer={layer} kind={kind}")
                value = self._local[key]
                gate = self._gates[key]
                if gate is not None:
                    value = value * gate
                result = value if result is None else result + value
        if result is None:
            raise RuntimeError("No local QDQ residual was accumulated")
        return result

    def _final_norm_hook(self, module, inputs, output):
        if not self.enabled:
            return None
        started = time.perf_counter()
        if not inputs or not isinstance(inputs[0], torch.Tensor):
            raise ValueError("Final RMSNorm did not receive a hidden tensor")
        if not isinstance(output, tuple) or not isinstance(output[0], torch.Tensor):
            raise ValueError("Final RMSNorm did not return a normalized tensor")
        hidden = inputs[0].detach()
        actual_norm = output[0].detach()
        if (
            self.collect_rotation_projection
            or self.frozen_rotation_projection is not None
        ):
            if set(self._primary_delta_input) != set(self.primary_kinds):
                raise RuntimeError("missing primary-layer inputs for rotation projection")
            if self._action_out.weight.shape[0] <= max(self.projection_action_rows):
                raise ValueError("action output does not expose requested projection rows")
            pullback = self._rotation_norm_pullback(
                module,
                hidden,
                self._action_out.weight.detach().float()[
                    list(self.projection_action_rows)
                ],
                self._final_modulation,
            )
            call_index = len(self._rotation_velocity_linearized)
            velocity = None
            for kind in self.primary_kinds:
                projection = self._rotation_projection_for_site(
                    kind, pullback, call_index
                )
                if self.collect_rotation_projection:
                    self._rotation_projection[kind].append(
                        projection.detach().cpu()
                    )
                delta = self._primary_delta_input[kind][
                    :, -projection.shape[0] :
                ].float()
                contribution = torch.einsum("bti,toi->bto", delta, projection)
                velocity = contribution if velocity is None else velocity + contribution
            assert velocity is not None
            self._rotation_velocity_linearized.append(velocity.detach())
        scopes: Mapping[str, Tuple[int, ...]] = {
            "last1": (self.primary_layer,),
            "last4": self.layers,
        }
        for scope, layers in scopes.items():
            delta_hidden = self._hidden_delta(layers)
            shadow_hidden = hidden - delta_hidden
            shadow_norm = _shadow_norm(
                module,
                shadow_hidden,
                self._final_modulation,
            )
            delta_velocity = F.linear(
                actual_norm.float() - shadow_norm.float(),
                self._action_out.weight.detach().float(),
                bias=None,
            )
            if delta_velocity.ndim != 3 or delta_velocity.shape[0] != 1:
                raise ValueError(
                    f"Unexpected action velocity proxy shape {tuple(delta_velocity.shape)}"
                )
            self._velocity[scope].append(
                delta_velocity[:, -self.action_horizon :, :].detach()
            )
            self._local_energy[scope].append(
                torch.mean(torch.square(delta_hidden.float()))
            )
        self._local = {}
        self._gates = {}
        self._primary_delta_input = {}
        self._final_modulation = None
        self._cpu_ms += (time.perf_counter() - started) * 1000.0
        return None

    def finish(self) -> Dict[str, object]:
        if not self.enabled:
            return {"enabled": False, "calls": 0}
        calls = len(self._velocity["last1"])
        if calls == 0 or len(self._velocity["last4"]) != calls:
            raise RuntimeError("Signed QDQ monitoring observed no complete denoising solve")
        result: Dict[str, object] = {
            "enabled": True,
            "calls": calls,
            "primary_scope": "last1",
            "sensitivity_scope": "last4",
            "expert_layers": np.asarray(self.layers, dtype=np.int16),
            "local_projection_cpu_ms": float(self._cpu_ms),
            "extra_full_model_forwards": 0,
            "training": False,
        }
        dt = -1.0 / float(calls)
        for scope in ("last1", "last4"):
            velocity = torch.cat(self._velocity[scope], dim=0).float()
            action_residual = dt * torch.sum(velocity, dim=0)
            energy = torch.stack(self._local_energy[scope]).mean().sqrt()
            result[f"action_residual_{scope}"] = (
                action_residual.detach().cpu().numpy().astype(np.float32)
            )
            result[f"velocity_residual_rms_{scope}"] = float(
                torch.mean(torch.square(velocity)).sqrt().detach().cpu()
            )
            result[f"hidden_residual_rms_{scope}"] = float(
                energy.detach().cpu()
            )
        if self._rotation_velocity_linearized:
            rotation_velocity = torch.cat(
                self._rotation_velocity_linearized, dim=0
            ).float()
            rotation_action = dt * torch.sum(rotation_velocity, dim=0)
            result["rotation_action_residual_linearized"] = (
                rotation_action.detach().cpu().numpy().astype(np.float32)
            )
            result["rotation_step_residual_linearized"] = (
                torch.sum(rotation_action[:5], dim=0)
                .detach()
                .cpu()
                .numpy()
                .astype(np.float32)
            )
        if self.collect_rotation_projection:
            for kind in self.primary_kinds:
                result[f"rotation_projection_{kind}"] = (
                    torch.stack(self._rotation_projection[kind], dim=0)
                    .numpy()
                    .astype(np.float32)
                )
        self.enabled = False
        return result

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles = []
