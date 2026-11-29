"""Transparent symmetric RTN quantize-dequantize for numerical analysis.

The implementation changes only an in-memory PyTorch model. It does not claim
integer-kernel speedups and never writes into the upstream openpi checkout.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import torch

from analysis1.activation_qdq_controller import ActivationQDQController
from analysis1.signed_qdq_monitor import SignedQDQActionMonitor
from analysis1.temporal_error_feedback import TemporalErrorFeedbackController


TARGET_PATTERN = re.compile(
    r"^paligemma_with_expert\."
    r"(?:paligemma\.model\.language_model|gemma_expert\.model)\.layers\.\d+\."
    r".*(?:q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"
)
LAYER_PATTERN = re.compile(r"\.layers\.(\d+)\.")


def _module_group(name: str) -> str:
    if ".gemma_expert.model." in name:
        return "expert"
    if ".paligemma.model.language_model." in name:
        return "vlm"
    raise ValueError(f"QRE target has no known group: {name}")


def _symmetric_qdq(tensor: torch.Tensor, bits: int, reduction_dim: int) -> torch.Tensor:
    if bits >= 16:
        return tensor
    if bits < 2:
        raise ValueError("Symmetric RTN requires at least two bits")
    qmax = float((1 << (bits - 1)) - 1)
    original_dtype = tensor.dtype
    work = tensor.float()
    scale = work.abs().amax(dim=reduction_dim, keepdim=True).clamp_min(1e-8) / qmax
    quantized = torch.round(work / scale).clamp(-qmax, qmax)
    return (quantized * scale).to(original_dtype)


@dataclass
class QuantizationReport:
    weight_bits: int
    activation_bits: int
    target_modules: List[str]
    target_parameters: int
    all_linear_parameters: int
    parameter_coverage: float
    target_macs: int = 0
    all_linear_macs: int = 0
    mac_coverage: float = 0.0

    def to_dict(self) -> Dict[str, object]:
        return {
            "method": "symmetric_uniform_rtn_qdq",
            "weight_bits": self.weight_bits,
            "activation_bits": self.activation_bits,
            "weight_granularity": "per_output_channel",
            "activation_granularity": "dynamic_per_token",
            "target_modules": self.target_modules,
            "target_module_count": len(self.target_modules),
            "target_parameters": self.target_parameters,
            "all_linear_parameters": self.all_linear_parameters,
            "parameter_coverage": self.parameter_coverage,
            "target_macs": self.target_macs,
            "all_linear_macs": self.all_linear_macs,
            "mac_coverage": self.mac_coverage,
        }


class MacProfiler:
    def __init__(self, model: torch.nn.Module, targets: set[str]):
        self._handles = []
        self._names = {id(module): name for name, module in model.named_modules()}
        self._targets = targets
        self.target_macs = 0
        self.all_macs = 0
        for _, module in model.named_modules():
            if isinstance(module, torch.nn.Linear):
                self._handles.append(module.register_forward_hook(self._hook))

    def _hook(self, module: torch.nn.Module, inputs: Tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        if not inputs or not isinstance(inputs[0], torch.Tensor):
            return
        tokens = int(inputs[0].numel() // max(module.in_features, 1))
        macs = tokens * int(module.in_features) * int(module.out_features)
        self.all_macs += macs
        if self._names[id(module)] in self._targets:
            self.target_macs += macs

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles = []


class QREMonitor:
    """Aggregate activation-QDQ residual energy without retaining activations.

    Monitoring can be toggled per inference. The QDQ result is computed exactly
    once by the pre-hook regardless of monitoring, so enabling statistics cannot
    alter the action path. Only scalar GPU reductions are retained until the end
    of an inference.
    """

    def __init__(self, target_names: List[str], scope: str = "all") -> None:
        if scope not in ("all", "last4"):
            raise ValueError(f"Unknown QRE scope: {scope}")
        self.scope = scope
        layers: Dict[str, List[int]] = {"expert": [], "vlm": []}
        for name in target_names:
            match = LAYER_PATTERN.search(name)
            if match:
                layers[_module_group(name)].append(int(match.group(1)))
        cutoffs = {
            group: max(indices) - 3 if indices else 10**9 for group, indices in layers.items()
        }
        self.monitored_names = {
            name
            for name in target_names
            if scope == "all"
            or (
                (match := LAYER_PATTERN.search(name)) is not None
                and int(match.group(1)) >= cutoffs[_module_group(name)]
            )
        }
        expert_exits = []
        for name in target_names:
            match = LAYER_PATTERN.search(name)
            if (
                match is not None
                and _module_group(name) == "expert"
                and (name.endswith("self_attn.o_proj") or name.endswith("mlp.down_proj"))
            ):
                expert_exits.append((int(match.group(1)), name))
        final_expert_layer = max((layer for layer, _ in expert_exits), default=-1)
        self.temporal_names = {
            name for layer, name in expert_exits if layer == final_expert_layer
        }
        self.enabled = False
        self._values: Dict[str, Dict[str, List[torch.Tensor]]] = {}
        self._calls: Dict[str, int] = {}
        self._site_values: Dict[str, Dict[str, List[torch.Tensor]]] = {}
        self._site_calls: Dict[str, int] = {}
        self._temporal_vectors: Dict[str, List[torch.Tensor]] = {}
        self._temporal_energy: Dict[str, List[torch.Tensor]] = {}
        self._temporal_tokens: Dict[str, int] = {}
        self._cpu_ms = 0.0
        self.begin(False)

    def begin(self, enabled: bool) -> None:
        self.enabled = bool(enabled)
        self._values = {
            "expert": {"residual": [], "signal": []},
            "vlm": {"residual": [], "signal": []},
        }
        self._calls = {"expert": 0, "vlm": 0}
        self._site_values = {}
        self._site_calls = {}
        self._temporal_vectors = {}
        self._temporal_energy = {}
        self._temporal_tokens = {}
        self._cpu_ms = 0.0

    def record(self, name: str, original: torch.Tensor, quantized: torch.Tensor) -> None:
        if not self.enabled or name not in self.monitored_names:
            return
        started = time.perf_counter()
        group = _module_group(name)
        # Inputs and the actual QDQ values are BF16 in π0.5. Forming their
        # difference in the runtime dtype avoids two full-size FP32 copies;
        # reductions still accumulate in FP32. This computes energy of the
        # exact tensors seen by the Linear layer and keeps the monitor cheap.
        original_value = original.detach()
        residual = original_value - quantized.detach()
        residual_sq = torch.sum(torch.square(residual), dtype=torch.float32)
        signal_sq = torch.sum(torch.square(original_value), dtype=torch.float32)
        self._values[group]["residual"].append(residual_sq)
        self._values[group]["signal"].append(signal_sq)
        self._calls[group] += 1
        site = self._site_values.setdefault(name, {"residual": [], "signal": []})
        site["residual"].append(residual_sq)
        site["signal"].append(signal_sq)
        self._site_calls[name] = self._site_calls.get(name, 0) + 1
        if name in self.temporal_names and residual.ndim >= 2:
            # Only the final action-expert exits are used.  The last ten tokens
            # are the action horizon in pi0.5.  Coherent signed residuals add
            # under physical action integration; oscillatory residuals cancel.
            token_count = min(10, int(residual.shape[-2]))
            action_residual = residual[..., -token_count:, :].float()
            vector = torch.sum(action_residual, dim=-2)
            if vector.ndim > 1:
                vector = torch.sum(vector, dim=tuple(range(vector.ndim - 1)))
            self._temporal_vectors.setdefault(name, []).append(vector)
            self._temporal_energy.setdefault(name, []).append(
                torch.sum(torch.square(action_residual))
            )
            self._temporal_tokens[name] = (
                self._temporal_tokens.get(name, 0) + token_count
            )
        self._cpu_ms += (time.perf_counter() - started) * 1000.0

    def finish(self) -> Dict[str, object]:
        started = time.perf_counter()
        scalars: List[torch.Tensor] = []
        for group in ("expert", "vlm"):
            for kind in ("residual", "signal"):
                values = self._values[group][kind]
                if values:
                    scalars.append(torch.stack(values).sum())
                else:
                    scalars.append(torch.tensor(0.0))
        site_names = sorted(self._site_values)
        site_scalars: List[torch.Tensor] = []
        for name in site_names:
            for kind in ("residual", "signal"):
                site_scalars.append(torch.stack(self._site_values[name][kind]).sum())
        all_scalars = scalars + site_scalars
        numeric = torch.stack(
            [value.to(all_scalars[0].device) for value in all_scalars]
        ).detach().cpu().numpy()
        self._cpu_ms += (time.perf_counter() - started) * 1000.0
        result: Dict[str, object] = {
            "enabled": self.enabled,
            "scope": self.scope,
            "monitored_module_count": len(self.monitored_names),
            "monitor_latency_ms": float(self._cpu_ms),
        }
        for offset, group in ((0, "expert"), (2, "vlm")):
            residual_sq = float(numeric[offset])
            signal_sq = float(numeric[offset + 1])
            result[group] = float((residual_sq / (signal_sq + 1e-12)) ** 0.5)
            result[f"{group}_residual_sq"] = residual_sq
            result[f"{group}_signal_sq"] = signal_sq
            result[f"{group}_module_calls"] = int(self._calls[group])
        sites: Dict[str, object] = {}
        coherence_numerators = []
        coherence_denominators = []
        base = len(scalars)
        for index, name in enumerate(site_names):
            residual_sq = float(numeric[base + 2 * index])
            signal_sq = float(numeric[base + 2 * index + 1])
            sites[name] = {
                "qre": float((residual_sq / (signal_sq + 1e-12)) ** 0.5),
                "residual_sq": residual_sq,
                "signal_sq": signal_sq,
                "calls": int(self._site_calls[name]),
            }
            if name in self._temporal_vectors:
                net = torch.stack(self._temporal_vectors[name]).sum(dim=0)
                numerator = torch.sum(torch.square(net)).float()
                energy = torch.stack(self._temporal_energy[name]).sum().float()
                denominator = energy * float(self._temporal_tokens[name])
                coherence = torch.sqrt(numerator / (denominator + 1e-12))
                sites[name]["temporal_coherence"] = float(coherence.detach().cpu())
                coherence_numerators.append(numerator)
                coherence_denominators.append(denominator)
        result["sites"] = sites
        if coherence_numerators:
            combined = torch.sqrt(
                torch.stack(coherence_numerators).sum()
                / (torch.stack(coherence_denominators).sum() + 1e-12)
            )
            result["expert_exit_temporal_coherence"] = float(
                combined.detach().cpu()
            )
        else:
            result["expert_exit_temporal_coherence"] = None
        return result


def apply_rtn_qdq(
    model: torch.nn.Module,
    weight_bits: int = 4,
    activation_bits: int = 8,
    qre_scope: str = "all",
) -> Tuple[
    QuantizationReport,
    MacProfiler,
    QREMonitor,
    SignedQDQActionMonitor | None,
    ActivationQDQController,
]:
    """Apply fixed-scope W4Ax QDQ and return an auditable coverage report."""

    all_linear_parameters = 0
    target_parameters = 0
    target_modules: List[str] = []
    modules = list(model.named_modules())
    target_names = [
        name
        for name, module in modules
        if isinstance(module, torch.nn.Linear) and TARGET_PATTERN.match(name)
    ]
    qre_monitor = QREMonitor(target_names, scope=qre_scope)
    controller = ActivationQDQController(target_names, activation_bits)
    controller.temporal_feedback = TemporalErrorFeedbackController(target_names)
    signed_monitor = None
    if hasattr(model, "action_out_proj") and hasattr(
        model, "paligemma_with_expert"
    ):
        signed_monitor = SignedQDQActionMonitor(model, target_names)
    for name, module in modules:
        if not isinstance(module, torch.nn.Linear):
            continue
        all_linear_parameters += int(module.weight.numel())
        if not TARGET_PATTERN.match(name):
            continue
        target_modules.append(name)
        target_parameters += int(module.weight.numel())
        with torch.no_grad():
            # Linear weights are [out_features, in_features]; reduction over the
            # input dimension gives one symmetric scale per output channel.
            module.weight.copy_(_symmetric_qdq(module.weight, weight_bits, reduction_dim=-1))

        def activation_hook(current_module, inputs, module_name=name):
            if not inputs or not isinstance(inputs[0], torch.Tensor):
                return inputs
            bits = controller.bits_for(module_name)
            raw_quantized = _symmetric_qdq(inputs[0], bits, reduction_dim=-1)
            raw_quantized = controller.temporal_feedback.apply(
                module_name,
                inputs[0],
                raw_quantized,
                lambda value: _symmetric_qdq(value, bits, reduction_dim=-1),
            )
            quantized = controller.apply(
                module_name,
                inputs[0],
                raw_quantized,
            )
            qre_monitor.record(module_name, inputs[0], quantized)
            if signed_monitor is not None:
                signed_monitor.record_activation(
                    module_name,
                    current_module,
                    inputs[0],
                    quantized,
                )
            return (quantized,) + tuple(inputs[1:])

        module.register_forward_pre_hook(activation_hook)

    if not target_modules:
        sample = [name for name, module in modules if isinstance(module, torch.nn.Linear)][:20]
        raise RuntimeError(
            "RTN target regex matched no Linear layers. First Linear modules: " + ", ".join(sample)
        )

    report = QuantizationReport(
        weight_bits=weight_bits,
        activation_bits=activation_bits,
        target_modules=target_modules,
        target_parameters=target_parameters,
        all_linear_parameters=all_linear_parameters,
        parameter_coverage=target_parameters / max(all_linear_parameters, 1),
    )
    return (
        report,
        MacProfiler(model, set(target_modules)),
        qre_monitor,
        signed_monitor,
        controller,
    )


def update_mac_report(report: QuantizationReport, profiler: MacProfiler) -> None:
    report.target_macs = profiler.target_macs
    report.all_linear_macs = profiler.all_macs
    report.mac_coverage = profiler.target_macs / max(profiler.all_macs, 1)


def write_report(path: Path, report: QuantizationReport) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(report.to_dict(), handle, indent=2, sort_keys=True)
        handle.write("\n")
