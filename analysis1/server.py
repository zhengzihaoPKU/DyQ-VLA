"""Deterministic π0.5 policy server with optional ordinary RTN-QDQ."""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import http
import logging
import time
import traceback
from pathlib import Path
from typing import Dict

import numpy as np
import torch
from openpi.policies import policy_config
from openpi.shared import download
from openpi.training import config as training_config
from openpi_client import msgpack_numpy
import websockets
import websockets.asyncio.server as websocket_server
import websockets.frames

from analysis1.constants import ACTION_HORIZON, MODEL_ACTION_DIM
from analysis1.flow_path_monitor import FlowPathMonitor
from analysis1.latent_monitor import ActionExpertLatentMonitor
from analysis1.matched_flow_monitor import MatchedFlowMonitor
from analysis1.rtn_qdq import apply_rtn_qdq, update_mac_report, write_report
from analysis1.visual_monitor import VisualTokenMonitor
from analysis2.action_attention_monitor import ActionAttentionMonitor
from analysis2.language_visual_margin_monitor import LanguageVisualMarginMonitor


LOGGER = logging.getLogger(__name__)


class PolicyRegistry:
    def __init__(self, args: argparse.Namespace):
        train_config = training_config.get_config(args.config)
        checkpoint = download.maybe_download(args.checkpoint)
        pytorch = (Path(checkpoint) / "model.safetensors").exists()
        if pytorch and not args.torch_compile:
            # Compilation only changes execution machinery, not model numerics.
            # Keeping it opt-in avoids a multi-minute max-autotune pass for each
            # independently loaded RTN configuration and preserves QDQ hooks.
            train_config = dataclasses.replace(
                train_config,
                model=dataclasses.replace(train_config.model, pytorch_compile_mode=None),
            )
        if args.activation_bits is not None and not pytorch:
            raise ValueError("RTN-QDQ requires a converted PyTorch checkpoint")

        LOGGER.info("Loading fp policy from %s", checkpoint)
        self.policies: Dict[str, object] = {
            "fp": policy_config.create_trained_policy(
                train_config, checkpoint, pytorch_device=args.device if pytorch else None
            )
        }
        self.quant_report = None
        self.quant_profiler = None
        self.quant_monitor = None
        self.activation_controller = None
        self.temporal_feedback = None
        self.signed_monitor = None
        self.matched_flow_monitor = None
        self.latent_monitor = None
        self.visual_monitor = None
        self.flow_path_monitor = None
        self.action_attention_monitor = None
        self.language_visual_margin_monitor = None
        self.quant_report_path = Path(args.quant_report) if args.quant_report else None
        if args.activation_bits is not None:
            name = f"w{args.weight_bits}a{args.activation_bits}"
            LOGGER.info("Loading independent policy copy for %s", name)
            quant_policy = policy_config.create_trained_policy(
                train_config, checkpoint, pytorch_device=args.device
            )
            (
                report,
                profiler,
                monitor,
                signed_monitor,
                controller,
            ) = apply_rtn_qdq(
                quant_policy._model,
                weight_bits=args.weight_bits,
                activation_bits=args.activation_bits,
                qre_scope=args.qre_scope,
            )
            self.policies[name] = quant_policy
            self.quant_report = report
            self.quant_profiler = profiler
            self.quant_monitor = monitor
            self.activation_controller = controller
            self.temporal_feedback = controller.temporal_feedback
            self.signed_monitor = signed_monitor
            self.matched_flow_monitor = MatchedFlowMonitor(
                quant_policy._model,
                controller,
            )
            self.latent_monitor = ActionExpertLatentMonitor(quant_policy._model.action_out_proj)
            self.visual_monitor = VisualTokenMonitor(
                quant_policy._model.paligemma_with_expert.paligemma.multi_modal_projector
            )
            self.flow_path_monitor = FlowPathMonitor(quant_policy._model.action_out_proj)
            self.action_attention_monitor = ActionAttentionMonitor(
                quant_policy._model.paligemma_with_expert.gemma_expert.model.layers,
                action_horizon=ACTION_HORIZON,
            )
            self.language_visual_margin_monitor = LanguageVisualMarginMonitor(
                quant_policy._model.paligemma_with_expert.paligemma.language_model.layers[-1],
                visual_tokens=768,
                language_tokens=200,
            )
            if self.quant_report_path:
                write_report(self.quant_report_path, report)
            LOGGER.info(
                "RTN target modules=%d parameter coverage=%.2f%%",
                len(report.target_modules),
                100.0 * report.parameter_coverage,
            )

        self.metadata = {
            "protocol": "dyq-analysis1-v1",
            "config": args.config,
            "checkpoint": str(checkpoint),
            "pytorch": pytorch,
            "torch_compile": bool(args.torch_compile and pytorch),
            "variants": list(self.policies),
            "action_shape": [10, 7],
            "flow_noise_shape": [ACTION_HORIZON, MODEL_ACTION_DIM],
            "qre_scope": args.qre_scope if args.activation_bits is not None else "none",
            "action_expert_latent": bool(self.latent_monitor is not None),
            "visual_token_monitor": bool(self.visual_monitor is not None),
            "flow_path_monitor": bool(self.flow_path_monitor is not None),
            "action_attention_monitor": bool(
                self.action_attention_monitor is not None
            ),
            "language_visual_margin_monitor": bool(
                self.language_visual_margin_monitor is not None
            ),
            "signed_qdq_monitor": bool(self.signed_monitor is not None),
            "matched_flow_monitor": bool(self.matched_flow_monitor is not None),
            "weight_bits": args.weight_bits if args.activation_bits is not None else 16,
            "activation_bits": args.activation_bits,
            "activation_masks": [
                "full",
                "exit1_off",
                "exit4_off",
                "expert_off",
                "vlm_off",
                "vlm_scaled",
            ],
            "request_activation_bits": [16, 8, 7, 6, 5, 4, 2],
            "diagnostic_num_steps": True,
            "temporal_error_feedback": bool(self.temporal_feedback is not None),
            "temporal_error_feedback_modes": ["off", "full", "gated", "anti"],
            "temporal_residual_storage_bits": [16, 8, 4, 1],
        }

    def infer(self, request: Dict[str, object]) -> Dict[str, object]:
        if request.get("op") == "temporal_state":
            if self.temporal_feedback is None:
                raise RuntimeError("Temporal feedback is unavailable on this server")
            reset_ids = [str(value) for value in request.get("reset_state_ids", [])]
            for state_id in reset_ids:
                self.temporal_feedback.reset_state(state_id)
            clone_from = str(request.get("clone_from", ""))
            clone_to = str(request.get("clone_to", ""))
            if clone_from or clone_to:
                self.temporal_feedback.clone_state(clone_to, clone_from)
            return {
                "ok": True,
                "resident_state_count": self.temporal_feedback.state_count,
                "resident_state_storage_bytes": self.temporal_feedback.state_storage_bytes,
                "cuda_memory_allocated_bytes": int(torch.cuda.memory_allocated()),
                "cuda_memory_reserved_bytes": int(torch.cuda.memory_reserved()),
            }
        if request.get("op") != "infer":
            raise ValueError(f"Unsupported operation: {request.get('op')}")
        observation = request["observation"]
        noise = np.asarray(request["flow_noise"], dtype=np.float32)
        if noise.shape != (ACTION_HORIZON, MODEL_ACTION_DIM):
            raise ValueError(f"Expected flow noise (10, 32), got {noise.shape}")
        variants = list(request.get("variants", ["fp"]))
        unknown = sorted(set(variants).difference(self.policies))
        if unknown:
            raise KeyError(f"Unavailable policy variants: {unknown}")

        actions = {}
        timing = {}
        qre = {}
        latent = {}
        visual = {}
        flow_path = {}
        signed_qdq = {}
        matched_flow = {}
        temporal_feedback = {}
        normalized_actions = {}
        activation_scopes = {}
        action_attention = {}
        language_visual_margin = {}
        monitor_qre = bool(request.get("monitor_qre", True))
        monitor_latent = bool(request.get("monitor_latent", False))
        monitor_visual = bool(request.get("monitor_visual", False))
        monitor_flow_path = bool(request.get("monitor_flow_path", False))
        monitor_signed_qdq = bool(request.get("monitor_signed_qdq", False))
        monitor_matched_flow = bool(request.get("monitor_matched_flow", False))
        monitor_action_attention = bool(
            request.get("monitor_action_attention", False)
        )
        monitor_language_visual_margin = bool(
            request.get("monitor_language_visual_margin", False)
        )
        activation_mask = str(request.get("activation_mask", "full"))
        activation_alpha = float(request.get("activation_alpha", 1.0))
        activation_bits_override = request.get("activation_bits_override")
        if activation_bits_override is not None:
            activation_bits_override = int(activation_bits_override)
        prefix_bits = request.get("prefix_bits")
        flow_bits = request.get("flow_bits")
        prefix_bits = None if prefix_bits is None else int(prefix_bits)
        flow_bits = None if flow_bits is None else int(flow_bits)
        temporal_mode = str(request.get("temporal_feedback_mode", "off"))
        temporal_state_id = str(request.get("temporal_state_id", ""))
        temporal_reset = bool(request.get("temporal_reset", False))
        temporal_clone_from = str(request.get("temporal_clone_from", ""))
        temporal_drop_state_ids = [
            str(value) for value in request.get("temporal_drop_state_ids", [])
        ]
        temporal_storage_bits = int(request.get("temporal_storage_bits", 16))
        num_steps = int(request.get("num_steps", 10))
        if not 1 <= num_steps <= 10:
            raise ValueError(f"num_steps must be in [1,10], got {num_steps}")
        if monitor_matched_flow and (monitor_flow_path or monitor_signed_qdq):
            raise ValueError(
                "matched-flow cannot share a call with flow-path or signed-QDQ "
                "monitoring because its shadow calls would contaminate those hooks"
            )
        for variant in variants:
            is_quant = variant != "fp" and self.quant_monitor is not None
            if is_quant:
                self.activation_controller.configure(
                    activation_mask,
                    activation_alpha,
                    activation_bits_override,
                    prefix_bits=prefix_bits,
                    flow_bits=flow_bits,
                )
                self.temporal_feedback.begin(
                    temporal_mode,
                    temporal_state_id,
                    reset=temporal_reset,
                    clone_from=temporal_clone_from,
                    storage_bits=temporal_storage_bits,
                )
                self.quant_monitor.begin(monitor_qre)
                self.latent_monitor.begin(monitor_latent)
                self.visual_monitor.begin(monitor_visual)
                self.flow_path_monitor.begin(monitor_flow_path)
                self.action_attention_monitor.begin(monitor_action_attention)
                self.language_visual_margin_monitor.begin(
                    monitor_language_visual_margin
                )
                if self.signed_monitor is not None:
                    self.signed_monitor.begin(monitor_signed_qdq)
                if self.matched_flow_monitor is not None:
                    self.matched_flow_monitor.begin(monitor_matched_flow)
            started = time.monotonic()
            policy = self.policies[variant]
            previous_num_steps = policy._sample_kwargs.get("num_steps")  # noqa: SLF001
            policy._sample_kwargs["num_steps"] = num_steps  # noqa: SLF001
            try:
                result = policy.infer(observation, noise=noise)
                chunk = np.asarray(result["actions"], dtype=np.float32)
                if chunk.shape != (10, 7) or not np.isfinite(chunk).all():
                    raise ValueError(f"{variant} returned invalid actions: shape={chunk.shape}")
                actions[variant] = chunk
                timing[variant] = float((time.monotonic() - started) * 1000.0)
                if not is_quant:
                    continue
                qre[variant] = self.quant_monitor.finish()
                latent[variant] = self.latent_monitor.finish()
                visual[variant] = self.visual_monitor.finish()
                flow_path[variant] = self.flow_path_monitor.finish()
                action_attention[variant] = self.action_attention_monitor.finish()
                language_visual_margin[variant] = (
                    self.language_visual_margin_monitor.finish()
                )
                if self.signed_monitor is not None:
                    signed_qdq[variant] = self.signed_monitor.finish()
                if self.matched_flow_monitor is not None:
                    matched_flow[variant] = self.matched_flow_monitor.finish()
                temporal_feedback[variant] = self.temporal_feedback.finish(
                    temporal_drop_state_ids
                )
                activation_scopes[variant] = {
                    "mask": activation_mask,
                    "alpha": activation_alpha,
                    "activation_bits": self.activation_controller.activation_bits,
                    "prefix_bits": self.activation_controller.vlm_bits,
                    "flow_bits": self.activation_controller.expert_bits,
                    "scope_hash": self.activation_controller.scope_hash(),
                }
                if monitor_flow_path:
                    normalized_actions[variant] = (
                        noise
                        + np.asarray(
                            flow_path[variant]["flow_action_delta"],
                            dtype=np.float32,
                        )
                    )
                elif monitor_matched_flow:
                    velocity = np.asarray(
                        matched_flow[variant]["full_velocity"],
                        dtype=np.float32,
                    )
                    normalized_actions[variant] = (
                        noise - np.sum(velocity, axis=0) / float(len(velocity))
                    )
            finally:
                if previous_num_steps is None:
                    policy._sample_kwargs.pop("num_steps", None)  # noqa: SLF001
                else:
                    policy._sample_kwargs["num_steps"] = previous_num_steps  # noqa: SLF001
                if is_quant:
                    self.activation_controller.configure("full", 1.0, None)

        if self.quant_profiler is not None:
            update_mac_report(self.quant_report, self.quant_profiler)
            self.quant_profiler.close()
            self.quant_profiler = None
            if self.quant_report_path:
                write_report(self.quant_report_path, self.quant_report)

        return {
            "ok": True,
            "actions": actions,
            "timing_ms": timing,
            "qre": qre,
            "latent": latent,
            "visual": visual,
            "flow_path": flow_path,
            "signed_qdq": signed_qdq,
            "matched_flow": matched_flow,
            "temporal_feedback": temporal_feedback,
            "normalized_actions": normalized_actions,
            "activation_scopes": activation_scopes,
            "action_attention": action_attention,
            "language_visual_margin": language_visual_margin,
        }


async def health_check(connection, request):
    if request.path == "/healthz":
        return connection.respond(http.HTTPStatus.OK, "OK\n")
    return None


async def serve(args: argparse.Namespace) -> None:
    registry = PolicyRegistry(args)

    async def handler(websocket):
        packer = msgpack_numpy.Packer()
        LOGGER.info("Connection from %s", websocket.remote_address)
        await websocket.send(packer.pack(registry.metadata))
        while True:
            try:
                request = msgpack_numpy.unpackb(await websocket.recv())
                response = registry.infer(request)
                await websocket.send(packer.pack(response))
            except websockets.ConnectionClosed:
                LOGGER.info("Connection closed: %s", websocket.remote_address)
                break
            except Exception:
                trace = traceback.format_exc()
                LOGGER.exception("Inference request failed")
                await websocket.send(packer.pack({"ok": False, "error": trace}))

    async with websocket_server.serve(
        handler,
        args.host,
        args.port,
        compression=None,
        max_size=None,
        process_request=health_check,
    ) as server:
        LOGGER.info("Deterministic policy server listening on %s:%d", args.host, args.port)
        await server.serve_forever()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--config", default="pi05_libero")
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Path to the prepared checkpoint; see docs/QUANTIZATION_REPRODUCTION.md",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--weight-bits", type=int, choices=(16, 4), default=4)
    parser.add_argument("--activation-bits", type=int, choices=(16, 8, 7, 6, 5, 4, 2))
    parser.add_argument("--qre-scope", choices=("all", "last4"), default="all")
    parser.add_argument("--quant-report")
    parser.add_argument(
        "--torch-compile",
        action="store_true",
        help="Opt into the upstream max-autotune torch.compile path (off for analysis runs).",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    asyncio.run(serve(parse_args()))


if __name__ == "__main__":
    main()
