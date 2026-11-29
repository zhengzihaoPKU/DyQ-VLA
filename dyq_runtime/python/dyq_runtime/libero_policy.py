from __future__ import annotations

from dataclasses import asdict, dataclass
import time
from typing import Any

import jax
import numpy as np
import torch

from openpi.models import model as model_api

from .archive import load_archive
from .manifest import RuntimeManifest
from .mlp import (
    install_batched_bf16_flow_gate_up,
    install_merged_bf16_flow_gate_up,
    install_parallel_bf16_flow_gate_up,
)
from .quantvla_quant_only import load_quant_only_transform_sidecar
from .pi05_graph import CapturedPi05DynamicInference
from .torch_adapter import (
    PackedW4MLP,
    install_packed_linears,
    set_a4_flow_gate_up_register_quant,
    set_flow_weight_prefetch,
    set_a8_prefix_down_dual_plane,
    set_a8_prefix_down_splitk,
    set_a8_prefix_gate_up_variant,
    set_a8_prefix_gate_up_expanded_oracle,
    set_a8_prefix_signed_register_quant,
    set_adarms_quant_threads,
    set_gate_up_quant_threads,
    set_quantvla_fake_qdq_compatible,
    set_quantvla_fused_flow_product_r1,
    set_quantvla_fused_flow_gate_up_r1_epilogue,
    set_quantvla_fused_flow_r2_quant,
    set_quantvla_fused_prefix_r2_quant,
    set_quantvla_fused_flow_norm_r1,
    set_quantvla_fused_flow_r1_permute,
    set_quantvla_fused_flow_norm_r1_r2_quant,
    set_quantvla_deferred_flow_down,
    set_quantvla_fused_permute_r2,
    set_quantvla_power_of_two_scales,
    set_a16_independent_qdq,
    set_a16_stable_small_m,
    set_a16_tuned_exact_tail,
)
from .types import PrecisionPlan


class _FastLiberoInputTransform:
    """Exact LIBERO transform with identity resize and prompt-token caching.

    Real LIBERO already supplies uint8 HWC 224x224 camera frames.  OpenPI's
    generic transform nevertheless invokes JAX resize for all three camera
    slots on every replan.  The same task prompt is also tokenized repeatedly.
    This wrapper only removes those two proven invariants; normalization,
    padding, and every other configured transform still execute unchanged.
    """

    def __init__(
        self, transform: Any, *, reuse_specialized_result: bool = True
    ) -> None:
        from openpi import transforms as openpi_transforms

        if not isinstance(transform, openpi_transforms.CompositeTransform):
            raise TypeError("fast LIBERO input requires OpenPI CompositeTransform")
        self.transforms = tuple(transform.transforms)
        self._token_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._state_normalizer: Any | None = None
        self._state_stats: Any | None = None
        self._state_pad_dim: int | None = None
        self._static_image: dict[str, np.ndarray] | None = None
        self._static_image_mask: dict[str, np.ndarray] | None = None
        self._specialized_result: dict[str, object] | None = None
        self._specialized_state: np.ndarray | None = None
        self._reuse_specialized_result = bool(reuse_specialized_result)
        self.identity_resize_count = 0
        self.token_cache_hits = 0
        self.specialized_hits = 0
        for item in self.transforms:
            if isinstance(item, openpi_transforms.Normalize):
                stats = item.norm_stats
                if isinstance(stats, dict) and "state" in stats:
                    self._state_normalizer = item
                    self._state_stats = stats["state"]
            elif isinstance(item, openpi_transforms.PadStatesAndActions):
                self._state_pad_dim = int(item.model_action_dim)

    @staticmethod
    def _identity_resize(data: dict[str, object], height: int, width: int) -> bool:
        images = data.get("image")
        if not isinstance(images, dict) or not images:
            return False
        return all(
            np.asarray(value).ndim == 3
            and tuple(np.asarray(value).shape[:2]) == (height, width)
            for value in images.values()
        )

    def __call__(self, observation: dict[str, object]) -> dict[str, object]:
        from openpi import transforms as openpi_transforms

        prompt = observation.get("prompt")
        prompt_key = (
            None
            if prompt is None
            else str(prompt.item() if not isinstance(prompt, str) else prompt)
        )
        cached_tokens = (
            None if prompt_key is None else self._token_cache.get(prompt_key)
        )
        if (
            cached_tokens is not None
            and self._static_image is not None
            and self._static_image_mask is not None
            and self._state_pad_dim is not None
            and "observation/image" in observation
            and "observation/wrist_image" in observation
            and "observation/state" in observation
        ):
            base = np.asarray(observation["observation/image"])
            wrist = np.asarray(observation["observation/wrist_image"])
            if (
                base.dtype == np.uint8
                and wrist.dtype == np.uint8
                and base.shape == (224, 224, 3)
                and wrist.shape == (224, 224, 3)
            ):
                state = np.asarray(observation["observation/state"])
                if self._state_normalizer is not None:
                    if self._state_normalizer.use_quantiles:
                        state = self._state_normalizer._normalize_quantile(  # noqa: SLF001
                            state, self._state_stats
                        )
                    else:
                        state = self._state_normalizer._normalize(  # noqa: SLF001
                            state, self._state_stats
                        )
                if not self._reuse_specialized_result:
                    state = openpi_transforms.pad_to_dim(
                        state, self._state_pad_dim, axis=-1
                    )
                    image = {
                        "base_0_rgb": base,
                        "left_wrist_0_rgb": wrist,
                        "right_wrist_0_rgb": self._static_image[
                            "right_wrist_0_rgb"
                        ],
                    }
                    self.identity_resize_count += 1
                    self.token_cache_hits += 1
                    self.specialized_hits += 1
                    return {
                        "state": state,
                        "image": image,
                        "image_mask": self._static_image_mask,
                        "tokenized_prompt": cached_tokens[0],
                        "tokenized_prompt_mask": cached_tokens[1],
                    }
                if self._specialized_state is None:
                    self._specialized_state = np.zeros(
                        self._state_pad_dim, dtype=state.dtype
                    )
                elif (
                    self._specialized_state.shape != (self._state_pad_dim,)
                    or self._specialized_state.dtype != state.dtype
                ):
                    raise RuntimeError(
                        "specialized LIBERO state shape or dtype changed"
                    )
                self._specialized_state[: state.shape[-1]] = state
                if self._specialized_result is None:
                    self._specialized_result = {
                        "state": self._specialized_state,
                        "image": {
                            "base_0_rgb": base,
                            "left_wrist_0_rgb": wrist,
                            "right_wrist_0_rgb": self._static_image[
                                "right_wrist_0_rgb"
                            ],
                        },
                        "image_mask": self._static_image_mask,
                        "tokenized_prompt": cached_tokens[0],
                        "tokenized_prompt_mask": cached_tokens[1],
                    }
                else:
                    images = self._specialized_result["image"]
                    if not isinstance(images, dict):
                        raise RuntimeError(
                            "specialized LIBERO image cache is invalid"
                        )
                    images["base_0_rgb"] = base
                    images["left_wrist_0_rgb"] = wrist
                    self._specialized_result["tokenized_prompt"] = cached_tokens[0]
                    self._specialized_result[
                        "tokenized_prompt_mask"
                    ] = cached_tokens[1]
                self.identity_resize_count += 1
                self.token_cache_hits += 1
                self.specialized_hits += 1
                return self._specialized_result

        data = jax.tree.map(lambda value: value, observation)
        for transform in self.transforms:
            if isinstance(transform, openpi_transforms.ResizeImages) and self._identity_resize(
                data, transform.height, transform.width
            ):
                self.identity_resize_count += 1
                continue
            if (
                isinstance(transform, openpi_transforms.TokenizePrompt)
                and not transform.discrete_state_input
            ):
                prompt = data.get("prompt")
                if prompt is None:
                    data = transform(data)
                    continue
                key = str(prompt.item() if not isinstance(prompt, str) else prompt)
                cached = self._token_cache.get(key)
                if cached is None:
                    data = transform(data)
                    self._token_cache[key] = (
                        np.asarray(data["tokenized_prompt"]).copy(),
                        np.asarray(data["tokenized_prompt_mask"]).copy(),
                    )
                else:
                    data.pop("prompt", None)
                    data = {
                        **data,
                        "tokenized_prompt": cached[0],
                        "tokenized_prompt_mask": cached[1],
                    }
                    self.token_cache_hits += 1
                continue
            data = transform(data)
        images = data.get("image")
        image_mask = data.get("image_mask")
        if (
            isinstance(images, dict)
            and tuple(images) == (
                "base_0_rgb",
                "left_wrist_0_rgb",
                "right_wrist_0_rgb",
            )
            and isinstance(image_mask, dict)
            and tuple(image_mask) == tuple(images)
        ):
            self._static_image = {
                "right_wrist_0_rgb": np.asarray(
                    images["right_wrist_0_rgb"]
                ).copy()
            }
            self._static_image_mask = {
                key: np.asarray(value).copy() for key, value in image_mask.items()
            }
        return data


class _FastLiberoOutputTransform:
    """Exact specialization of the frozen pi0.5-LIBERO output pipeline.

    The generic OpenPI composite walks a state/action pytree, unnormalizes all
    32 padded action dimensions, and then drops dimensions 7--31.  LIBERO only
    consumes the first seven dimensions.  Applying the same NumPy expression
    directly to that slice removes the generic tree traversal and temporary
    padded output without changing any visible arithmetic.
    """

    def __init__(self, transform: Any) -> None:
        from openpi import transforms as openpi_transforms

        if not isinstance(transform, openpi_transforms.CompositeTransform):
            raise TypeError(
                "fast LIBERO output requires OpenPI CompositeTransform"
            )
        items = tuple(transform.transforms)
        unnormalizers = [
            item
            for item in items
            if isinstance(item, openpi_transforms.Unnormalize)
        ]
        libero_outputs = [
            item
            for item in items
            if item.__class__.__name__ == "LiberoOutputs"
            and item.__class__.__module__ == "openpi.policies.libero_policy"
        ]
        if len(unnormalizers) != 1 or len(libero_outputs) != 1:
            raise TypeError(
                "fast LIBERO output requires one Unnormalize and one "
                "LiberoOutputs transform"
            )
        if items.index(unnormalizers[0]) > items.index(libero_outputs[0]):
            raise TypeError(
                "fast LIBERO output requires Unnormalize before LiberoOutputs"
            )
        unsupported = [
            item
            for item in items
            if item is not unnormalizers[0] and item is not libero_outputs[0]
        ]
        if unsupported:
            raise TypeError(
                "fast LIBERO output does not support additional transforms: "
                + ", ".join(type(item).__name__ for item in unsupported)
            )
        unnormalize = unnormalizers[0]
        stats = unnormalize.norm_stats
        if not isinstance(stats, dict) or "actions" not in stats:
            raise TypeError("fast LIBERO output requires action norm stats")
        action_stats = stats["actions"]
        self.use_quantiles = bool(unnormalize.use_quantiles)
        self.action_dim = 7
        if self.use_quantiles:
            if action_stats.q01 is None or action_stats.q99 is None:
                raise TypeError(
                    "fast quantile LIBERO output requires q01/q99"
                )
            self.q01 = np.asarray(action_stats.q01)[..., : self.action_dim]
            self.q99 = np.asarray(action_stats.q99)[..., : self.action_dim]
            self.mean = None
            self.std = None
        else:
            self.mean = np.asarray(action_stats.mean)[..., : self.action_dim]
            self.std = np.asarray(action_stats.std)[..., : self.action_dim]
            self.q01 = None
            self.q99 = None

    def __call__(self, normalized_actions: np.ndarray) -> np.ndarray:
        actions = np.asarray(normalized_actions)
        visible = actions[..., : self.action_dim]
        if self.use_quantiles:
            if self.q01 is None or self.q99 is None:
                raise RuntimeError("fast output quantile state is incomplete")
            return (
                (visible + 1.0)
                / 2.0
                * (self.q99 - self.q01 + 1.0e-6)
                + self.q01
            )
        if self.mean is None or self.std is None:
            raise RuntimeError("fast output normal state is incomplete")
        return visible * (self.std + 1.0e-6) + self.mean


def _assert_transform_equal(reference: object, candidate: object, path: str = "") -> None:
    if isinstance(reference, dict):
        if not isinstance(candidate, dict) or tuple(reference) != tuple(candidate):
            raise RuntimeError(f"fast input transform structure mismatch at {path}")
        for key in reference:
            _assert_transform_equal(reference[key], candidate[key], f"{path}/{key}")
        return
    expected = np.asarray(reference)
    actual = np.asarray(candidate)
    if expected.dtype != actual.dtype or expected.shape != actual.shape:
        raise RuntimeError(f"fast input transform metadata mismatch at {path}")
    if not np.array_equal(expected, actual):
        delta = (
            float(np.max(np.abs(expected.astype(np.float64) - actual.astype(np.float64))))
            if expected.size
            else 0.0
        )
        raise RuntimeError(
            f"fast input transform value mismatch at {path}: max_abs={delta}"
        )


@dataclass(frozen=True, slots=True)
class LiberoRuntimeTiming:
    """One real OpenPI policy request, split at model-visible boundaries."""

    input_transform_ms: float
    input_transform_host_ms: float
    input_tensor_upload_ms: float
    prefix_gpu_ms: float
    flow_gpu_ms: float
    output_transform_ms: float
    policy_total_ms: float

    def payload(self) -> dict[str, float]:
        return {key: float(value) for key, value in asdict(self).items()}


class DynamicLiberoPolicy:
    """OpenPI-compatible policy backed by the six captured DyQ graphs.

    The wrapper deliberately keeps OpenPI's input and output transforms on the
    real request path.  Only ``model.sample_actions`` is replaced.  Therefore
    the measured policy latency includes the same image/token/state handling
    and action unnormalization used by a normal LIBERO rollout.
    """

    def __init__(
        self,
        policy: Any,
        archive_path: str | None,
        example_observation: dict[str, object],
        example_noise: np.ndarray,
        *,
        weight_bits: int = 4,
        capture_warmup: int = 1,
        fast_input_transform: bool = True,
        fused_image_preprocess: bool = False,
        cached_tensor_upload: bool = False,
        fast_output_transform: bool = False,
        fixed_raw_input_hot_path: bool = False,
        gpu_keepalive_cycles: int = 0,
        mapped_gpu_keepalive_stop: bool = False,
        pinned_output_copy: bool = False,
        profile_input_upload: bool = False,
        parallel_vision_prefix: bool = True,
        skip_masked_vision: bool = False,
        batch_active_vision: bool = False,
        compact_masked_vision: bool = False,
        compact_masked_flow_cache: bool = False,
        compact_flow_emulated978_softmax: bool = False,
        compact_flow_aligned562_softmax: bool = False,
        compact_flow_av_active_tiles: bool = False,
        fused_flow_tiled626_softmax_value_pack: bool = False,
        restore_masked_flow_padding: bool = False,
        compact_language_tokens: int = 0,
        preserve_a16_full_prefix: bool = True,
        flow_qk_variant: int = 0,
        flow_q_variant: int = -1,
        flow_o_variant: int = 5,
        use_deferred_flow_o_gated_residual: bool = False,
        use_fused_flow_o_gated_residual_epilogue: bool = False,
        use_a4_flow_splitk_fused_down: bool = False,
        a4_flow_splitk_fused_down_splits: int = 4,
        a4_flow_splitk_fused_down_variant: int = 2,
        use_direct_siglip_attention_output_layout: bool = False,
        use_fused_siglip_residual_layernorm: bool = False,
        use_parallel_siglip_qkv: bool = False,
        prefix_gate_up_quant_threads: int = 512,
        use_a8_prefix_down_dual_plane: bool = False,
        use_a8_prefix_down_register_quant: bool = False,
        # Exact two-way Split-K is the production winner for the fixed
        # M544/K16384/N2048 Prefix Down shape. It is applied only when the
        # dual-plane path is enabled; other plans keep the ordinary kernel.
        a8_prefix_down_splitk: int = 2,
        use_a8_prefix_signed_register_quant: bool = False,
        # Variant 52 adds the exact no-fill full-tile specialization to the
        # vectorized canonical-W4 -> signed-S8 stage transform. The clean
        # 50x500 P8F4 promotion retained every output bit while reducing the
        # Prefix and complete model latency.
        a8_prefix_gate_up_variant: int = 52,
        use_a8_prefix_gate_up_expanded_oracle: bool = False,
        use_a4_flow_gate_up_register_quant: bool = False,
        use_flow_down_weight_prefetch: bool = False,
        flow_adarms_quant_threads: int = 512,
        use_fused_final_flow_norm: bool = False,
        use_quantvla_fused_permute_r2_prefix: bool = False,
        use_quantvla_fused_flow_product_r1: bool = False,
        use_quantvla_fused_flow_gate_up_r1_epilogue: bool = False,
        quantvla_flow_gate_up_r1_variant: int = 12,
        use_quantvla_fused_flow_r2_quant: bool = False,
        quantvla_fused_flow_r2_quant_scope: str = "norm",
        use_quantvla_fused_prefix_r2_quant: bool = False,
        use_quantvla_fused_flow_norm_r1: bool = False,
        use_quantvla_fused_flow_r1_permute: bool = False,
        quantvla_fused_flow_r1_permute_scope: str = "mlp",
        use_quantvla_fused_flow_norm_r1_r2_quant: bool = False,
        use_quantvla_deferred_flow_down: bool = False,
        use_fused_flow_kv: bool = False,
        use_parallel_flow_q_kv: bool = False,
        use_parallel_bf16_flow_gate_up: bool = False,
        use_batched_bf16_flow_gate_up: bool = False,
        use_merged_bf16_flow_gate_up: bool = False,
        use_fused_parallel_bf16_flow_gate_up_product: bool = False,
        use_deferred_bf16_flow_mlp_residual: bool = False,
        use_parallel_flow_rope_cache: bool = False,
        use_fused_bf16_flow_adarms: bool = False,
        use_fused_flow_down_next_adarms: bool = False,
        fused_flow_down_next_adarms_threads: int = 1024,
        use_fused_action_projection_euler: bool = False,
        use_cached_flow_rotary_embeddings: bool = False,
        borrow_graph_input_buffers: bool = False,
        activation_bits: tuple[int, ...] = (2, 4, 8, 16),
        precision_plans: tuple[PrecisionPlan, ...] | None = None,
        initial_prefix_bits: int = 4,
        initial_flow_bits: int = 4,
        runtime_flow_bf16_layers: tuple[int, ...] = (),
        runtime_flow_bf16_gate_up_layers: tuple[int, ...] | None = None,
        runtime_flow_bf16_down_layers: tuple[int, ...] | None = None,
        prefix_a2_layers: tuple[int, ...] | None = None,
        prefix_a4_module_scope: str = "all",
        prefix_a4_layers: tuple[int, ...] | None = None,
        flow_a2_layers: tuple[int, ...] | None = (),
        flow_a2_iterations: tuple[int, ...] | None = None,
        flow_a8_iterations: tuple[int, ...] | None = None,
        flow_a8_module_scope: str = "all",
        flow_a8_down_layers: tuple[int, ...] | None = None,
        rotation_projection_bank_path: str | None = None,
    ) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError("DynamicLiberoPolicy requires CUDA")
        if not getattr(policy, "_is_pytorch_model", False):
            raise TypeError("DyQ LIBERO runtime requires a PyTorch OpenPI policy")

        self.policy = policy
        self.model = policy._model  # noqa: SLF001
        if weight_bits not in (4, 16):
            raise ValueError("LIBERO runtime weight bits must be W4 or W16")
        if weight_bits == 4 and archive_path is None:
            raise ValueError("W4 LIBERO runtime requires a packed archive")
        self.weight_bits = int(weight_bits)
        self._input_tensor_cache: dict[str, object] | None = None
        self._input_host_staging_cache: dict[str, object] | None = None
        self._input_value_cache: dict[str, object] | None = None
        self._image_keys: tuple[str, ...] | None = None
        self._dynamic_image_keys: tuple[str, ...] | None = None
        self._static_image_values: dict[str, np.ndarray] = {}
        self._static_image_source_refs: dict[str, np.ndarray] = {}
        self._static_image_tensors: dict[str, torch.Tensor] = {}
        self._image_host_staging: torch.Tensor | None = None
        self._image_device_staging: torch.Tensor | None = None
        self._raw_image_device_staging: torch.Tensor | None = None
        self._image_device_normalized: torch.Tensor | None = None
        self._image_normalization_lut: torch.Tensor | None = None
        self._fused_observation_cache: model_api.Observation | None = None
        self._noise_tensor_cache: torch.Tensor | None = None
        self._noise_host_staging: torch.Tensor | None = None
        self._registered_camera_pair_tensor: torch.Tensor | None = None
        self._registered_camera_pair_array: np.ndarray | None = None
        self._registered_raw_camera_pair_tensor: torch.Tensor | None = None
        self._registered_raw_camera_pair_array: np.ndarray | None = None
        self._registered_noise_tensor: torch.Tensor | None = None
        self._registered_noise_pointer: int | None = None
        self._fused_non_image_source_refs: dict[str, object] | None = None
        self._last_input_transform_host_ms = 0.0
        self._last_input_tensor_upload_ms = 0.0
        self._last_input_upload_profile: dict[str, object] = {}
        self._exact_input_tree_def: Any | None = None
        self._exact_input_specs: tuple[tuple[tuple[int, ...], np.dtype], ...] = ()
        self._exact_host_arena: torch.Tensor | None = None
        self._exact_device_arena: torch.Tensor | None = None
        self._exact_host_views: tuple[np.ndarray, ...] = ()
        self._exact_device_input_leaves: tuple[torch.Tensor, ...] = ()
        self._exact_device_noise: torch.Tensor | None = None
        self.manifest = (
            RuntimeManifest.load(f"{archive_path}/runtime_manifest.json")
            if self.weight_bits == 4
            else None
        )
        self.quantvla_transforms = {}
        self.quantvla_transform_manifest = None
        if (
            self.weight_bits == 4
            and self.manifest is not None
            and self.manifest.metadata.get("quantization_policy")
            == "quantvla_quant_only"
        ):
            self.quantvla_transforms, self.quantvla_transform_manifest = (
                load_quant_only_transform_sidecar(str(archive_path))
            )
        self.archive = (
            load_archive(str(archive_path), device="cuda")
            if self.weight_bits == 4
            else None
        )
        self.quantvla_nonidentity_groups = sum(
            kind != "identity" for _, kind in self.quantvla_transforms.values()
        )
        self.quantvla_power_of_two = bool(
            self.manifest is not None
            and self.manifest.metadata.get("weight_scale_constraint")
            == "power_of_two"
            and self.manifest.metadata.get("activation_scale_constraint")
            == "nearest_power_of_two"
        )
        self.fast_input_transform_enabled = bool(fast_input_transform)
        self.fused_image_preprocess_enabled = bool(fused_image_preprocess)
        self.cached_tensor_upload_enabled = bool(cached_tensor_upload)
        self.fast_output_transform_enabled = bool(fast_output_transform)
        self.fixed_raw_input_hot_path_enabled = bool(
            fixed_raw_input_hot_path
        )
        self.profile_input_upload_enabled = bool(profile_input_upload)
        self.borrow_graph_input_buffers = bool(borrow_graph_input_buffers)
        if gpu_keepalive_cycles < 0:
            raise ValueError("GPU keepalive cycles must be nonnegative")
        self.gpu_keepalive_cycles = int(gpu_keepalive_cycles)
        self.mapped_gpu_keepalive_stop_enabled = bool(
            mapped_gpu_keepalive_stop
        )
        self.pinned_output_copy_enabled = bool(pinned_output_copy)
        if self.mapped_gpu_keepalive_stop_enabled and not self.gpu_keepalive_cycles:
            raise ValueError(
                "mapped keepalive stop requires a nonzero keepalive cycle budget"
            )
        if self.fused_image_preprocess_enabled and self.cached_tensor_upload_enabled:
            raise ValueError(
                "fused image preprocessing and exact cached upload are mutually exclusive"
            )
        self.parallel_vision_prefix_enabled = bool(parallel_vision_prefix)
        self.skip_masked_vision_enabled = bool(skip_masked_vision)
        self.batch_active_vision_enabled = bool(batch_active_vision)
        self.compact_masked_vision_enabled = bool(compact_masked_vision)
        self.compact_masked_flow_cache_enabled = bool(compact_masked_flow_cache)
        self.compact_flow_emulated978_softmax_enabled = bool(
            compact_flow_emulated978_softmax
        )
        self.compact_flow_aligned562_softmax_enabled = bool(
            compact_flow_aligned562_softmax
        )
        self.compact_flow_av_active_tiles_enabled = bool(
            compact_flow_av_active_tiles
        )
        self.fused_flow_tiled626_softmax_value_pack_enabled = bool(
            fused_flow_tiled626_softmax_value_pack
        )
        self.restore_masked_flow_padding_enabled = bool(restore_masked_flow_padding)
        self.compact_language_tokens = int(compact_language_tokens)
        self.preserve_a16_full_prefix = bool(preserve_a16_full_prefix)
        self.flow_qk_variant = int(flow_qk_variant)
        self.flow_q_variant = int(flow_q_variant)
        self.flow_o_variant = int(flow_o_variant)
        self.use_deferred_flow_o_gated_residual = bool(
            use_deferred_flow_o_gated_residual
        )
        self.fused_final_flow_norm_enabled = bool(
            use_fused_final_flow_norm
        )
        self.fused_action_projection_euler_enabled = bool(
            use_fused_action_projection_euler
        )
        self.cached_flow_rotary_embeddings_enabled = bool(
            use_cached_flow_rotary_embeddings
        )
        self.fast_input_transform = (
            _FastLiberoInputTransform(  # noqa: SLF001
                policy._input_transform,
                reuse_specialized_result=(
                    self.fixed_raw_input_hot_path_enabled
                ),
            )
            if self.fast_input_transform_enabled
            else None
        )
        self.fast_output_transform = (
            _FastLiberoOutputTransform(policy._output_transform)  # noqa: SLF001
            if self.fast_output_transform_enabled
            else None
        )
        self._raw_transform_placeholders = {
            "observation/image": np.asarray(
                example_observation["observation/image"], dtype=np.uint8
            ).copy(),
            "observation/wrist_image": np.asarray(
                example_observation["observation/wrist_image"], dtype=np.uint8
            ).copy(),
        }
        if self.fast_input_transform is not None:
            reference = policy._input_transform(  # noqa: SLF001
                jax.tree.map(lambda value: value, example_observation)
            )
            candidate = self.fast_input_transform(example_observation)
            _assert_transform_equal(reference, candidate)
        if self.fast_output_transform is not None:
            rng = np.random.default_rng(20260807)
            for _ in range(8):
                normalized_probe = rng.standard_normal((10, 32)).astype(
                    np.float32
                )
                reference_output = policy._output_transform(  # noqa: SLF001
                    {
                        "state": np.zeros(32, dtype=np.float32),
                        "actions": normalized_probe.copy(),
                    }
                )
                candidate_output = self.fast_output_transform(
                    normalized_probe
                )
                _assert_transform_equal(
                    np.asarray(reference_output["actions"]),
                    candidate_output,
                    "/actions",
                )
        self.install_report = (
            install_packed_linears(
                self.model,
                self.manifest,
                self.archive,
                PrecisionPlan(initial_prefix_bits, initial_flow_bits),
                # This is initially an exact graph-capturable correctness
                # path.  Nonidentity GateUp transforms must occur before
                # activation QDQ, so fused Norm producers are re-enabled only
                # after their transform-aware CUDA kernels pass the action
                # gate.
                fuse_norms=(
                    not bool(self.quantvla_nonidentity_groups)
                    or self.quantvla_power_of_two
                ),
                fuse_residuals=True,
                fuse_final_flow_norm=self.fused_final_flow_norm_enabled,
                quantvla_transforms=self.quantvla_transforms,
                flow_bf16_layers=runtime_flow_bf16_layers,
                flow_bf16_gate_up_layers=runtime_flow_bf16_gate_up_layers,
                flow_bf16_down_layers=runtime_flow_bf16_down_layers,
                prefix_a2_layers=prefix_a2_layers,
                prefix_a4_module_scope=prefix_a4_module_scope,
                prefix_a4_layers=prefix_a4_layers,
                flow_a2_layers=flow_a2_layers,
                flow_a8_module_scope=flow_a8_module_scope,
                flow_a8_down_layers=flow_a8_down_layers,
            )
            if self.weight_bits == 4
            else None
        )
        self.rotation_projection_module = None
        self._residual_host_cache = None
        if rotation_projection_bank_path is not None:
            if self.weight_bits != 4:
                raise ValueError("rotation residual projection requires W4")
            bank_file = np.load(rotation_projection_bank_path)
            if "mlp" not in bank_file.files:
                raise ValueError("rotation projection bank has no MLP site")
            bank = np.asarray(bank_file["mlp"], dtype=np.float32)
            if (
                bank.ndim != 4
                or bank.shape[1] != 10
                or bank.shape[2] not in (3, 6)
            ):
                raise ValueError(
                    f"unexpected action projection bank shape: {bank.shape}"
                )
            # The flow-averaged bank retained 0.852 debt-direction cosine and
            # 0.878 magnitude ranking while making graph-capture call order
            # irrelevant.  Only one [token,3,K] bank is resident online.
            averaged = torch.from_numpy(bank.mean(axis=0)).cuda()
            mlp = self.model.get_submodule(
                "paligemma_with_expert.gemma_expert.model.layers.17.mlp"
            )
            if not isinstance(mlp, PackedW4MLP):
                raise TypeError("final Flow MLP is not on the packed W4 path")
            mlp.down_proj.set_rotation_residual_projection(averaged)
            self.rotation_projection_module = mlp.down_proj
            self._residual_host_cache = torch.empty(
                (5, bank.shape[2]), dtype=torch.float32, pin_memory=True
            )
        if self.quantvla_transforms:
            # Production QuantVLA quant-only follows the native integer
            # execution semantics used by the packed SM80 kernels.  No
            # residual calibration, attention-temperature matching, or
            # compensation is enabled here.
            set_quantvla_fake_qdq_compatible(self.model, False)
            if self.quantvla_power_of_two:
                set_quantvla_power_of_two_scales(self.model, True)
        self.quantvla_fused_permute_r2_prefix_enabled = bool(
            use_quantvla_fused_permute_r2_prefix
        )
        self.quantvla_fused_permute_r2_prefix_modules = (
            set_quantvla_fused_permute_r2(
                self.model,
                self.quantvla_fused_permute_r2_prefix_enabled,
                scope="prefix",
            )
            if self.quantvla_transforms
            else 0
        )
        self.quantvla_fused_flow_product_r1_enabled = bool(
            use_quantvla_fused_flow_product_r1
        )
        self.quantvla_fused_flow_product_r1_modules = (
            set_quantvla_fused_flow_product_r1(
                self.model,
                self.quantvla_fused_flow_product_r1_enabled,
            )
            if self.quantvla_transforms
            else 0
        )
        self.quantvla_fused_flow_gate_up_r1_epilogue_enabled = bool(
            use_quantvla_fused_flow_gate_up_r1_epilogue
        )
        self.quantvla_flow_gate_up_r1_variant = int(
            quantvla_flow_gate_up_r1_variant
        )
        # Installed after the accepted R1 permutation and deferred-Down
        # paths below.  The fused epilogue validates both prerequisites.
        self.quantvla_fused_flow_gate_up_r1_epilogue_modules = 0
        self.quantvla_fused_flow_r2_quant_enabled = bool(
            use_quantvla_fused_flow_r2_quant
        )
        self.quantvla_fused_flow_r2_quant_modules = (
            set_quantvla_fused_flow_r2_quant(
                self.model,
                self.quantvla_fused_flow_r2_quant_enabled,
                scope=quantvla_fused_flow_r2_quant_scope,
            )
            if self.quantvla_transforms
            else 0
        )
        self.quantvla_fused_flow_r2_quant_scope = str(
            quantvla_fused_flow_r2_quant_scope
        )
        self.quantvla_fused_prefix_r2_quant_enabled = bool(
            use_quantvla_fused_prefix_r2_quant
        )
        self.quantvla_fused_prefix_r2_quant_modules = (
            set_quantvla_fused_prefix_r2_quant(
                self.model,
                self.quantvla_fused_prefix_r2_quant_enabled,
            )
            if self.quantvla_transforms
            else 0
        )
        self.quantvla_fused_flow_norm_r1_enabled = bool(
            use_quantvla_fused_flow_norm_r1
        )
        self.quantvla_fused_flow_norm_r1_modules = (
            set_quantvla_fused_flow_norm_r1(
                self.model,
                self.quantvla_fused_flow_norm_r1_enabled,
            )
            if self.quantvla_transforms
            else 0
        )
        self.quantvla_fused_flow_r1_permute_enabled = bool(
            use_quantvla_fused_flow_r1_permute
        )
        self.quantvla_fused_flow_r1_permute_modules = (
            set_quantvla_fused_flow_r1_permute(
                self.model,
                self.quantvla_fused_flow_r1_permute_enabled,
                scope=quantvla_fused_flow_r1_permute_scope,
            )
            if self.quantvla_transforms
            else 0
        )
        self.quantvla_fused_flow_r1_permute_scope = str(
            quantvla_fused_flow_r1_permute_scope
        )
        self.quantvla_fused_flow_norm_r1_r2_quant_enabled = bool(
            use_quantvla_fused_flow_norm_r1_r2_quant
        )
        self.quantvla_fused_flow_norm_r1_r2_quant_modules = (
            set_quantvla_fused_flow_norm_r1_r2_quant(
                self.model,
                self.quantvla_fused_flow_norm_r1_r2_quant_enabled,
            )
            if self.quantvla_transforms
            else 0
        )
        self.quantvla_deferred_flow_down_enabled = bool(
            use_quantvla_deferred_flow_down
        )
        self.quantvla_deferred_flow_down_modules = (
            set_quantvla_deferred_flow_down(
                self.model,
                self.quantvla_deferred_flow_down_enabled,
            )
            if self.quantvla_transforms
            else 0
        )
        self.quantvla_fused_flow_gate_up_r1_epilogue_modules = (
            set_quantvla_fused_flow_gate_up_r1_epilogue(
                self.model,
                self.quantvla_fused_flow_gate_up_r1_epilogue_enabled,
                variant=self.quantvla_flow_gate_up_r1_variant,
            )
            if self.quantvla_transforms
            else 0
        )
        # The generic Marlin partial-M path is fast but is not a valid QDQ
        # reference for the fixed M=10 flow shapes.  Production starts from
        # the deterministic compact path; legacy mode is diagnostic only.
        set_a16_stable_small_m(self.model, True)
        set_a16_independent_qdq(self.model, True)
        set_a16_tuned_exact_tail(self.model, True)
        self.prefix_gate_up_quant_threads = int(
            prefix_gate_up_quant_threads
        )
        set_gate_up_quant_threads(
            self.model,
            stage="prefix",
            threads=self.prefix_gate_up_quant_threads,
        )
        self.a8_prefix_down_dual_plane_enabled = bool(
            use_a8_prefix_down_dual_plane
        )
        self.a8_prefix_down_register_quant_enabled = bool(
            use_a8_prefix_down_register_quant
        )
        if (
            self.a8_prefix_down_register_quant_enabled
            and not self.a8_prefix_down_dual_plane_enabled
        ):
            raise ValueError(
                "register dual-plane quantization requires Prefix Down dual-plane"
            )
        set_a8_prefix_down_dual_plane(
            self.model,
            self.a8_prefix_down_dual_plane_enabled,
            pipeline_stages=3,
            register_quant=self.a8_prefix_down_register_quant_enabled,
        )
        self.a8_prefix_down_splitk = (
            int(a8_prefix_down_splitk)
            if self.a8_prefix_down_dual_plane_enabled
            else 0
        )
        self.a8_prefix_down_splitk_modules = set_a8_prefix_down_splitk(
            self.model, self.a8_prefix_down_splitk
        )
        self.a8_prefix_signed_register_quant_enabled = bool(
            use_a8_prefix_signed_register_quant
        )
        self.a8_prefix_signed_register_quant_modules = (
            set_a8_prefix_signed_register_quant(
                self.model,
                self.a8_prefix_signed_register_quant_enabled,
            )
        )
        self.a8_prefix_gate_up_variant = int(a8_prefix_gate_up_variant)
        self.a8_prefix_gate_up_variant_modules = (
            set_a8_prefix_gate_up_variant(
                self.model, self.a8_prefix_gate_up_variant
            )
        )
        self.a8_prefix_gate_up_expanded_oracle_enabled = bool(
            use_a8_prefix_gate_up_expanded_oracle
        )
        (
            self.a8_prefix_gate_up_expanded_oracle_modules,
            self.a8_prefix_gate_up_expanded_oracle_bytes,
        ) = set_a8_prefix_gate_up_expanded_oracle(
            self.model,
            self.a8_prefix_gate_up_expanded_oracle_enabled,
            variant=7,
        )
        self.a8_prefix_gate_up_expanded_oracle_variant = 7
        self.a4_flow_gate_up_register_quant_enabled = bool(
            use_a4_flow_gate_up_register_quant
        )
        self.a4_flow_gate_up_register_quant_modules = (
            set_a4_flow_gate_up_register_quant(
                self.model,
                self.a4_flow_gate_up_register_quant_enabled,
            )
        )
        self.flow_down_weight_prefetch_enabled = bool(
            use_flow_down_weight_prefetch
        )
        self.flow_down_weight_prefetch_layers = set_flow_weight_prefetch(
            self.model,
            self.flow_down_weight_prefetch_enabled,
            scope="down",
        )
        if flow_adarms_quant_threads not in (256, 512, 1024):
            raise ValueError(
                "flow AdaRMS quant threads must be 256, 512 or 1024"
            )
        self.flow_adarms_quant_threads = int(flow_adarms_quant_threads)
        self.flow_adarms_quant_modules = set_adarms_quant_threads(
            self.model,
            self.flow_adarms_quant_threads,
            dimension=1024,
        )

        # The QuantVLA accuracy manifest deliberately keeps a subset of Flow
        # MLPs in their original BF16 form.  Their Gate and Up projections are
        # independent and severely under-fill SM80 at M=10, so overlap the
        # unchanged GEMMs on two streams before capturing the precision
        # graphs.  The wrapper retains the original modules, BF16 rounding
        # boundary, activation, and Down projection; it changes scheduling
        # only.  Keep the side stream alive for the lifetime of every graph.
        self.parallel_bf16_flow_gate_up_enabled = bool(
            use_parallel_bf16_flow_gate_up
        )
        self.batched_bf16_flow_gate_up_enabled = bool(
            use_batched_bf16_flow_gate_up
        )
        self.merged_bf16_flow_gate_up_enabled = bool(
            use_merged_bf16_flow_gate_up
        )
        if sum(
            (
                self.parallel_bf16_flow_gate_up_enabled,
                self.batched_bf16_flow_gate_up_enabled,
                self.merged_bf16_flow_gate_up_enabled,
            )
        ) > 1:
            raise ValueError(
                "parallel, batched and merged BF16 Flow Gate/Up are mutually exclusive"
            )
        self.fused_parallel_bf16_flow_gate_up_product_enabled = bool(
            use_fused_parallel_bf16_flow_gate_up_product
        )
        self.deferred_bf16_flow_mlp_residual_enabled = bool(
            use_deferred_bf16_flow_mlp_residual
        )
        if (
            self.fused_parallel_bf16_flow_gate_up_product_enabled
            and not (
                self.parallel_bf16_flow_gate_up_enabled
                or self.batched_bf16_flow_gate_up_enabled
                or self.merged_bf16_flow_gate_up_enabled
            )
        ):
            raise ValueError(
                "fused parallel BF16 Gate/Up product requires parallel Gate/Up"
            )
        if (
            self.deferred_bf16_flow_mlp_residual_enabled
            and not (
                self.parallel_bf16_flow_gate_up_enabled
                or self.batched_bf16_flow_gate_up_enabled
                or self.merged_bf16_flow_gate_up_enabled
            )
        ):
            raise ValueError(
                "deferred BF16 Flow MLP residual requires parallel Gate/Up wrapper"
            )
        self.parallel_bf16_flow_gate_up_stream = (
            torch.cuda.Stream(device=torch.cuda.current_device())
            if self.parallel_bf16_flow_gate_up_enabled
            else None
        )
        parallel_gate_up_layers = tuple(
            int(value)
            for value in (
                runtime_flow_bf16_layers
                if runtime_flow_bf16_gate_up_layers is None
                else runtime_flow_bf16_gate_up_layers
            )
        )
        if self.merged_bf16_flow_gate_up_enabled:
            self.parallel_bf16_flow_gate_up_modules = install_merged_bf16_flow_gate_up(
                self.model,
                parallel_gate_up_layers,
                fuse_product=(
                    self.fused_parallel_bf16_flow_gate_up_product_enabled
                ),
                defer_residual=self.deferred_bf16_flow_mlp_residual_enabled,
            )
        elif self.batched_bf16_flow_gate_up_enabled:
            self.parallel_bf16_flow_gate_up_modules = install_batched_bf16_flow_gate_up(
                self.model,
                parallel_gate_up_layers,
                fuse_product=(
                    self.fused_parallel_bf16_flow_gate_up_product_enabled
                ),
                defer_residual=self.deferred_bf16_flow_mlp_residual_enabled,
            )
        else:
            self.parallel_bf16_flow_gate_up_modules = (
                install_parallel_bf16_flow_gate_up(
                self.model,
                self.parallel_bf16_flow_gate_up_stream,
                parallel_gate_up_layers,
                fuse_product=(
                    self.fused_parallel_bf16_flow_gate_up_product_enabled
                ),
                defer_residual=self.deferred_bf16_flow_mlp_residual_enabled,
            )
                if self.parallel_bf16_flow_gate_up_stream is not None
                else 0
            )
        if (
            (
                self.parallel_bf16_flow_gate_up_enabled
                or self.batched_bf16_flow_gate_up_enabled
                or self.merged_bf16_flow_gate_up_enabled
            )
            and self.parallel_bf16_flow_gate_up_modules
            != len(parallel_gate_up_layers)
        ):
            raise RuntimeError(
                "parallel BF16 Flow Gate/Up scope mismatch: "
                f"installed={self.parallel_bf16_flow_gate_up_modules}, "
                f"expected={len(parallel_gate_up_layers)}"
            )

        torch_observation, torch_noise, _ = self._prepare_input(
            example_observation, example_noise
        )
        self.runtime = CapturedPi05DynamicInference(
            self.model,
            torch_observation,
            torch_noise,
            num_steps=10,
            warmup=capture_warmup,
            activation_bits=activation_bits,
            precision_plans=precision_plans,
            use_parallel_vision_prefix=self.parallel_vision_prefix_enabled,
            skip_masked_vision=self.skip_masked_vision_enabled,
            batch_active_vision=self.batch_active_vision_enabled,
            compact_masked_vision=self.compact_masked_vision_enabled,
            compact_masked_flow_cache=self.compact_masked_flow_cache_enabled,
            use_compact_flow_emulated978_softmax=(
                self.compact_flow_emulated978_softmax_enabled
            ),
            use_compact_flow_aligned562_softmax=(
                self.compact_flow_aligned562_softmax_enabled
            ),
            use_compact_flow_av_active_tiles=(
                self.compact_flow_av_active_tiles_enabled
            ),
            use_fused_flow_tiled626_softmax_value_pack=(
                self.fused_flow_tiled626_softmax_value_pack_enabled
            ),
            restore_masked_flow_padding=self.restore_masked_flow_padding_enabled,
            compact_language_tokens=self.compact_language_tokens,
            preserve_a16_full_prefix=self.preserve_a16_full_prefix,
            use_broadcast_gqa_attention=self.flow_qk_variant >= 8,
            flow_qk_variant=self.flow_qk_variant,
            flow_q_variant=self.flow_q_variant,
            flow_o_variant=self.flow_o_variant,
            use_deferred_flow_o_gated_residual=(
                self.use_deferred_flow_o_gated_residual
            ),
            use_fused_flow_o_gated_residual_epilogue=(
                use_fused_flow_o_gated_residual_epilogue
            ),
            use_fused_flow_kv=use_fused_flow_kv,
            use_parallel_flow_q_kv=use_parallel_flow_q_kv,
            use_parallel_flow_rope_cache=use_parallel_flow_rope_cache,
            use_fused_bf16_flow_adarms=use_fused_bf16_flow_adarms,
            use_fused_flow_down_next_adarms=(
                use_fused_flow_down_next_adarms
            ),
            fused_flow_down_next_adarms_threads=(
                fused_flow_down_next_adarms_threads
            ),
            use_a4_flow_splitk_fused_down=(
                use_a4_flow_splitk_fused_down
            ),
            a4_flow_splitk_fused_down_splits=(
                a4_flow_splitk_fused_down_splits
            ),
            a4_flow_splitk_fused_down_variant=(
                a4_flow_splitk_fused_down_variant
            ),
            use_direct_siglip_attention_output_layout=(
                use_direct_siglip_attention_output_layout
            ),
            use_fused_siglip_residual_layernorm=(
                use_fused_siglip_residual_layernorm
            ),
            use_parallel_siglip_qkv=use_parallel_siglip_qkv,
            use_fused_action_projection_euler=(
                self.fused_action_projection_euler_enabled
            ),
            use_cached_flow_rotary_embeddings=(
                self.cached_flow_rotary_embeddings_enabled
            ),
            borrow_input_buffers=self.borrow_graph_input_buffers,
            flow_a2_iterations=flow_a2_iterations,
            flow_a8_iterations=flow_a8_iterations,
        )
        self._prefix_start = torch.cuda.Event(enable_timing=True)
        self._prefix_end = torch.cuda.Event(enable_timing=True)
        self._flow_end = torch.cuda.Event(enable_timing=True)
        self._output_copy_done = (
            torch.cuda.Event(enable_timing=False)
            if self.pinned_output_copy_enabled
            else None
        )
        self._normalized_host_cache = (
            torch.empty((10, 32), dtype=torch.float32, pin_memory=True)
            if self.pinned_output_copy_enabled
            else None
        )
        self._keepalive_stream = (
            torch.cuda.Stream(device=torch_noise.device)
            if self.gpu_keepalive_cycles
            else None
        )
        self._keepalive_control_stream = (
            torch.cuda.Stream(device=torch_noise.device, priority=-1)
            if self.gpu_keepalive_cycles
            else None
        )
        self._keepalive_done = (
            torch.cuda.Event(enable_timing=False)
            if self.gpu_keepalive_cycles
            else None
        )
        self._keepalive_device_anchor = (
            torch.zeros(1, dtype=torch.int32, device=torch_noise.device)
            if self.gpu_keepalive_cycles
            else None
        )
        if self.mapped_gpu_keepalive_stop_enabled:
            from . import _C

            if _C is None or self._keepalive_device_anchor is None:
                raise RuntimeError("mapped keepalive stop requires the native runtime")
            self._keepalive_host_flag = _C.make_mapped_keepalive_flag(
                self._keepalive_device_anchor
            )
            self._keepalive_host_array = self._keepalive_host_flag.numpy()
        else:
            self._keepalive_host_flag = None
            self._keepalive_host_array = None
        self._keepalive_pending = False
        self._launch_gpu_keepalive()

    def _launch_gpu_keepalive(self) -> None:
        """Keep clocks resident between robot replans without blocking inference.

        The native DyQ extension launches one resident warp on an independent
        stream. The production default is disabled; this is an explicit
        system-level path for the long inter-replan low-clock transition seen
        in real LIBERO requests.
        """

        if (
            self._keepalive_stream is None
            or self._keepalive_done is None
            or self._keepalive_device_anchor is None
        ):
            return
        if self._keepalive_pending and not self._keepalive_done.query():
            return
        from . import _C

        if _C is None:
            raise RuntimeError("GPU keepalive requires the DyQ native extension")
        with torch.cuda.stream(self._keepalive_stream):
            if self.mapped_gpu_keepalive_stop_enabled:
                if (
                    self._keepalive_host_flag is None
                    or self._keepalive_host_array is None
                ):
                    raise RuntimeError("mapped keepalive stop flag is absent")
                self._keepalive_host_array[0] = 0
                _C.gpu_keepalive_until_host_stopped(
                    self._keepalive_device_anchor,
                    self._keepalive_host_flag,
                    self.gpu_keepalive_cycles,
                )
            else:
                self._keepalive_device_anchor.zero_()
                _C.gpu_keepalive_until_stopped(
                    self._keepalive_device_anchor, self.gpu_keepalive_cycles
                )
            self._keepalive_done.record(self._keepalive_stream)
        self._keepalive_pending = True

    def _stop_gpu_keepalive(self) -> None:
        if (
            not self._keepalive_pending
            or self._keepalive_done is None
            or self._keepalive_device_anchor is None
        ):
            return
        if not self._keepalive_done.query():
            if self.mapped_gpu_keepalive_stop_enabled:
                if self._keepalive_host_array is None:
                    raise RuntimeError("mapped keepalive host flag is absent")
                self._keepalive_host_array[0] = 1
            else:
                if self._keepalive_control_stream is None:
                    raise RuntimeError("keepalive control stream is absent")
                with torch.cuda.stream(self._keepalive_control_stream):
                    self._keepalive_device_anchor.fill_(1)
                self._keepalive_control_stream.synchronize()
            self._keepalive_done.synchronize()
        self._keepalive_pending = False

    def prime_gpu_keepalive(self) -> None:
        """Re-prime the optional keepalive after a LIBERO client is ready."""

        self._launch_gpu_keepalive()

    def _prepare_input(
        self,
        observation: dict[str, object],
        noise: np.ndarray,
        *,
        registered_camera_pair: np.ndarray | None = None,
        registered_raw_camera_pair: np.ndarray | None = None,
        registered_noise: bool = False,
    ) -> tuple[model_api.Observation, torch.Tensor, dict[str, object]]:
        if (
            registered_camera_pair is not None
            and registered_raw_camera_pair is not None
        ):
            raise ValueError(
                "processed and raw registered LIBERO cameras are mutually exclusive"
            )
        transform_started = time.perf_counter_ns()
        transform_observation = observation
        if registered_raw_camera_pair is not None:
            if self.fast_input_transform is None:
                raise RuntimeError(
                    "raw LIBERO cameras require the exact fast input transform"
                )
            transform_observation = {
                **observation,
                **self._raw_transform_placeholders,
            }
        if self.fast_input_transform is None:
            copied = jax.tree.map(lambda value: value, transform_observation)
            transformed = self.policy._input_transform(copied)  # noqa: SLF001
        else:
            transformed = self.fast_input_transform(transform_observation)
        transform_finished = time.perf_counter_ns()

        def cpu_tensor(value: object) -> torch.Tensor:
            array = np.asarray(value)
            if not array.flags.c_contiguous or not array.flags.writeable:
                array = np.ascontiguousarray(array)
                if not array.flags.writeable:
                    array = array.copy()
            return torch.from_numpy(array)

        if (
            not self.fused_image_preprocess_enabled
            and not self.cached_tensor_upload_enabled
        ):
            # Retain the measured best real-LIBERO path as the production
            # default.  The fused pinned-staging experiment is opt-in because
            # its task-0 client latency regressed despite exact numerics.
            leaf_profiles: list[dict[str, object]] = []

            def upload_leaf(value: object) -> torch.Tensor:
                if not self.profile_input_upload_enabled:
                    return cpu_tensor(value).to("cuda")[None, ...]
                started = time.perf_counter_ns()
                source = cpu_tensor(value)
                pinned = bool(source.is_pinned())
                result = source.to("cuda")[None, ...]
                finished = time.perf_counter_ns()
                leaf_profiles.append(
                    {
                        "shape": list(source.shape),
                        "dtype": str(source.dtype),
                        "bytes": int(source.numel() * source.element_size()),
                        "pinned": pinned,
                        "host_ms": (finished - started) / 1e6,
                    }
                )
                return result

            tensors = jax.tree.map(upload_leaf, transformed)
            observation_started = time.perf_counter_ns()
            torch_observation = model_api.Observation.from_dict(tensors)
            observation_finished = time.perf_counter_ns()
            noise_array = np.asarray(noise, dtype=np.float32)
            if noise_array.ndim == 2:
                noise_array = noise_array[None, ...]
            if not noise_array.flags.writeable:
                noise_array = noise_array.copy()
            if not noise_array.flags.c_contiguous:
                noise_array = np.ascontiguousarray(noise_array)
            noise_started = time.perf_counter_ns()
            torch_noise = torch.from_numpy(noise_array).to("cuda")
            noise_finished = time.perf_counter_ns()
            if tuple(torch_noise.shape) != (1, 10, 32):
                raise ValueError(
                    f"Expected flow noise [1,10,32], got {tuple(torch_noise.shape)}"
                )
            upload_finished = time.perf_counter_ns()
            self._last_input_transform_host_ms = (
                transform_finished - transform_started
            ) / 1e6
            self._last_input_tensor_upload_ms = (
                upload_finished - transform_finished
            ) / 1e6
            self._last_input_upload_profile = (
                {
                    "leaves": leaf_profiles,
                    "observation_from_dict_host_ms": (
                        observation_finished - observation_started
                    )
                    / 1e6,
                    "noise_upload_host_ms": (noise_finished - noise_started) / 1e6,
                    "total_host_ms": self._last_input_tensor_upload_ms,
                }
                if self.profile_input_upload_enabled
                else {}
            )
            return torch_observation, torch_noise, transformed

        if self.cached_tensor_upload_enabled:
            # Preserve the exact OpenPI-transformed arrays and their dtypes.
            # All heterogeneous leaves and flow noise share one aligned byte
            # arena, so a request performs one H2D transfer rather than one
            # CUDA allocation/copy per leaf. Typed tensors are zero-copy views
            # of that arena.
            input_leaves, tree_def = jax.tree_util.tree_flatten(transformed)
            input_arrays = tuple(np.asarray(value) for value in input_leaves)
            noise_array = np.asarray(noise, dtype=np.float32)
            if noise_array.ndim == 2:
                noise_array = noise_array[None, ...]
            if not noise_array.flags.c_contiguous:
                noise_array = np.ascontiguousarray(noise_array)
            if not noise_array.flags.writeable:
                noise_array = noise_array.copy()
            arrays = (*input_arrays, noise_array)
            specs = tuple((tuple(value.shape), value.dtype) for value in arrays)
            if self._exact_host_arena is None:
                offsets: list[int] = []
                cursor = 0
                for value in arrays:
                    cursor = (cursor + 15) // 16 * 16
                    offsets.append(cursor)
                    cursor += int(value.nbytes)
                total_bytes = (cursor + 15) // 16 * 16
                self._exact_host_arena = torch.empty(
                    total_bytes, dtype=torch.uint8, device="cpu", pin_memory=True
                )
                self._exact_device_arena = torch.empty(
                    total_bytes, dtype=torch.uint8, device="cuda"
                )
                host_bytes = self._exact_host_arena.numpy()
                host_views: list[np.ndarray] = []
                device_views: list[torch.Tensor] = []
                for offset, value in zip(offsets, arrays, strict=True):
                    host_view = host_bytes[
                        offset : offset + value.nbytes
                    ].view(value.dtype).reshape(value.shape)
                    torch_dtype = torch.from_numpy(
                        np.empty((1,), dtype=value.dtype)
                    ).dtype
                    device_view = self._exact_device_arena[
                        offset : offset + value.nbytes
                    ].view(torch_dtype).reshape(value.shape)
                    host_views.append(host_view)
                    device_views.append(device_view)
                self._exact_input_tree_def = tree_def
                self._exact_input_specs = specs
                self._exact_host_views = tuple(host_views)
                self._exact_device_input_leaves = tuple(
                    value.unsqueeze(0) for value in device_views[:-1]
                )
                self._exact_device_noise = device_views[-1]
            elif (
                tree_def != self._exact_input_tree_def
                or specs != self._exact_input_specs
            ):
                raise RuntimeError(
                    "LIBERO transformed input tree changed after graph capture: "
                    f"expected={self._exact_input_specs}, actual={specs}"
                )
            if (
                self._exact_device_arena is None
                or self._exact_device_noise is None
                or len(self._exact_host_views) != len(arrays)
            ):
                raise RuntimeError("exact packed input arena is incomplete")
            for target, value in zip(self._exact_host_views, arrays, strict=True):
                np.copyto(target, value)
            self._exact_device_arena.copy_(
                self._exact_host_arena, non_blocking=True
            )
            device_tree = tree_def.unflatten(self._exact_device_input_leaves)
            # Observation.from_dict replaces uint8 image entries with their
            # normalized tensors. Give it fresh containers while retaining
            # the arena-backed leaf tensors for the next request.
            model_tensors = jax.tree.map(lambda value: value, device_tree)
            torch_observation = model_api.Observation.from_dict(model_tensors)
            torch_noise = self._exact_device_noise
            if tuple(torch_noise.shape) != (1, 10, 32):
                raise ValueError(
                    f"Expected flow noise [1,10,32], got {tuple(torch_noise.shape)}"
                )
            upload_finished = time.perf_counter_ns()
            self._last_input_transform_host_ms = (
                transform_finished - transform_started
            ) / 1e6
            self._last_input_tensor_upload_ms = (
                upload_finished - transform_finished
            ) / 1e6
            return torch_observation, torch_noise, transformed

        hot_registered_raw = (
            self.fixed_raw_input_hot_path_enabled
            and
            registered_raw_camera_pair is not None
            and self._image_keys is not None
            and self._image_host_staging is not None
        )
        if hot_registered_raw:
            image_keys = self._image_keys
            image_shape = tuple(self._image_host_staging.shape[1:])
            image_arrays: tuple[np.ndarray, ...] = ()
        else:
            images = transformed.get("image")
            if not isinstance(images, dict) or not images:
                raise RuntimeError("LIBERO transformed input has no image dictionary")
            image_keys = tuple(images)
            image_arrays = tuple(np.asarray(images[key]) for key in image_keys)
            if any(
                array.dtype != np.uint8
                or array.ndim != 3
                or array.shape[-1] != 3
                or not array.flags.c_contiguous
                for array in image_arrays
            ):
                raise RuntimeError(
                    "LIBERO fused images require contiguous uint8 HWC input"
                )
            image_shape = image_arrays[0].shape
            if any(array.shape != image_shape for array in image_arrays):
                raise RuntimeError("LIBERO camera shapes changed after transform")

        if self._image_host_staging is None:
            from . import _C

            if _C is None:
                raise RuntimeError("the DyQ native extension is not installed")
            self._image_keys = image_keys
            self._dynamic_image_keys = tuple(
                key for key, array in zip(image_keys, image_arrays, strict=True)
                if np.any(array)
            )
            self._static_image_values = {
                key: array.copy()
                for key, array in zip(image_keys, image_arrays, strict=True)
                if not np.any(array)
            }
            self._static_image_source_refs = {
                key: array
                for key, array in zip(image_keys, image_arrays, strict=True)
                if not np.any(array)
            }
            if not self._dynamic_image_keys:
                raise RuntimeError("LIBERO request has no dynamic camera image")
            self._image_host_staging = torch.empty(
                (len(self._dynamic_image_keys), *image_shape), dtype=torch.uint8,
                device="cpu", pin_memory=True
            )
            self._image_device_staging = torch.empty_like(
                self._image_host_staging, device="cuda"
            )
            self._image_device_normalized = torch.empty(
                (
                    len(self._dynamic_image_keys),
                    image_shape[0],
                    image_shape[1],
                    3,
                ),
                dtype=torch.float32,
                device="cuda",
            ).permute(0, 3, 1, 2)
            # Build through the exact eager expression once, so the fused
            # kernel is bitwise identical for every possible uint8 value.
            self._image_normalization_lut = (
                torch.arange(256, dtype=torch.float32, device="cuda")
                / 255.0 * 2.0 - 1.0
            )
            self._static_image_tensors = {
                key: (
                    cpu_tensor(array).to("cuda")[None, ...]
                    .to(torch.float32).permute(0, 3, 1, 2)
                    / 255.0 * 2.0 - 1.0
                )
                for key, array in self._static_image_values.items()
            }
        elif self._image_keys != image_keys:
            raise RuntimeError("LIBERO image keys changed after graph capture")
        if (
            self._image_host_staging is None
            or self._image_device_staging is None
            or self._image_device_normalized is None
            or self._image_normalization_lut is None
        ):
            raise RuntimeError("LIBERO fused image staging is incomplete")
        image_host_started = time.perf_counter_ns()
        image_by_key = (
            {}
            if hot_registered_raw
            else dict(zip(image_keys, image_arrays, strict=True))
        )
        if not hot_registered_raw:
            for key, expected in self._static_image_values.items():
                current = image_by_key[key]
                if current is not self._static_image_source_refs.get(key):
                    if not np.array_equal(current, expected):
                        raise RuntimeError(
                            f"formerly static LIBERO camera changed: {key}"
                        )
                    self._static_image_source_refs[key] = current
        if self._dynamic_image_keys is None:
            raise RuntimeError("LIBERO dynamic camera manifest is absent")
        direct_registered_images = registered_camera_pair is not None
        direct_registered_raw_images = registered_raw_camera_pair is not None
        if direct_registered_raw_images:
            raw_pair = np.asarray(registered_raw_camera_pair)
            if self._registered_raw_camera_pair_tensor is None:
                if (
                    raw_pair.shape != (2, 256, 256, 3)
                    or raw_pair.dtype != np.uint8
                    or not raw_pair.flags.c_contiguous
                ):
                    raise RuntimeError(
                        "registered raw LIBERO camera pair changed: "
                        f"{raw_pair.shape}/{raw_pair.dtype}/"
                        f"{raw_pair.flags.c_contiguous}"
                    )
                raw_source = torch.from_numpy(raw_pair)
                if not raw_source.is_pinned():
                    raise RuntimeError(
                        "registered raw LIBERO cameras are not CUDA page-locked"
                    )
                self._registered_raw_camera_pair_array = raw_pair
                self._registered_raw_camera_pair_tensor = raw_source
                self._raw_image_device_staging = torch.empty_like(
                    raw_source, device="cuda"
                )
            elif raw_pair is not self._registered_raw_camera_pair_array:
                raw_source = torch.from_numpy(raw_pair)
                if (
                    self._registered_raw_camera_pair_array is None
                    or raw_pair.shape
                    != self._registered_raw_camera_pair_array.shape
                    or raw_pair.dtype
                    != self._registered_raw_camera_pair_array.dtype
                    or not raw_pair.flags.c_contiguous
                    or not raw_source.is_pinned()
                ):
                    raise RuntimeError(
                        "registered raw LIBERO camera address changed"
                    )
                self._registered_raw_camera_pair_array = raw_pair
                self._registered_raw_camera_pair_tensor = raw_source
        if direct_registered_images:
            pair = np.asarray(registered_camera_pair)
            if self._registered_camera_pair_tensor is None:
                expected_shape = (
                    len(self._dynamic_image_keys),
                    image_shape[0],
                    image_shape[1],
                    image_shape[2],
                )
                if (
                    pair.shape != expected_shape
                    or pair.dtype != np.uint8
                    or not pair.flags.c_contiguous
                ):
                    raise RuntimeError(
                        "registered LIBERO camera pair changed: "
                        f"{pair.shape}/{pair.dtype}/{pair.flags.c_contiguous}"
                    )
                if any(
                    not np.shares_memory(pair[index], image_by_key[key])
                    for index, key in enumerate(self._dynamic_image_keys)
                ):
                    raise RuntimeError(
                        "registered camera pair does not alias transformed "
                        "LIBERO images"
                    )
                source = torch.from_numpy(pair)
                if not source.is_pinned():
                    raise RuntimeError(
                        "registered LIBERO camera pair is not CUDA page-locked"
                    )
                self._registered_camera_pair_array = pair
                self._registered_camera_pair_tensor = source
            elif pair is not self._registered_camera_pair_array:
                source = torch.from_numpy(pair)
                if (
                    self._registered_camera_pair_array is None
                    or pair.shape != self._registered_camera_pair_array.shape
                    or pair.dtype != self._registered_camera_pair_array.dtype
                    or not pair.flags.c_contiguous
                    or not source.is_pinned()
                ):
                    raise RuntimeError("registered LIBERO camera address changed")
                self._registered_camera_pair_array = pair
                self._registered_camera_pair_tensor = source
        elif (
            not direct_registered_raw_images
            or not self.fixed_raw_input_hot_path_enabled
        ):
            for index, key in enumerate(self._dynamic_image_keys):
                array = image_by_key[key]
                np.copyto(self._image_host_staging[index].numpy(), array)
        image_host_finished = time.perf_counter_ns()
        if direct_registered_raw_images:
            if (
                self._registered_raw_camera_pair_tensor is None
                or self._raw_image_device_staging is None
            ):
                raise RuntimeError("registered raw LIBERO camera staging is absent")
            self._raw_image_device_staging.copy_(
                self._registered_raw_camera_pair_tensor, non_blocking=True
            )
        else:
            self._image_device_staging.copy_(
                self._registered_camera_pair_tensor
                if direct_registered_images
                else self._image_host_staging,
                non_blocking=True,
            )
        image_h2d_finished = time.perf_counter_ns()
        from . import _C

        if direct_registered_raw_images:
            _C.libero_raw_images_pillow_exact_to_f32_chw_out(
                self._raw_image_device_staging,
                self._image_normalization_lut,
                self._image_device_normalized,
            )
        else:
            _C.libero_images_u8_hwc_to_f32_chw_out(
                self._image_device_staging,
                self._image_normalization_lut,
                self._image_device_normalized,
            )
        image_kernel_finished = time.perf_counter_ns()

        non_image_started = time.perf_counter_ns()
        non_image = {key: value for key, value in transformed.items() if key != "image"}
        if self._input_tensor_cache is None:
            self._input_host_staging_cache = jax.tree.map(
                lambda value: (
                    lambda source: torch.empty(
                        source.shape,
                        dtype=source.dtype,
                        device="cpu",
                        pin_memory=True,
                    )
                )(cpu_tensor(value)),
                non_image,
            )

            def initialize(
                staging: torch.Tensor, value: object
            ) -> torch.Tensor:
                array = np.asarray(value)
                np.copyto(staging.numpy(), array)
                target = torch.empty(
                    (1, *staging.shape), device="cuda", dtype=staging.dtype
                )
                target[0].copy_(staging, non_blocking=True)
                return target

            self._input_tensor_cache = jax.tree.map(
                initialize, self._input_host_staging_cache, non_image
            )
            self._input_value_cache = jax.tree.map(
                lambda value: np.asarray(value).copy(), non_image
            )
            self._fused_non_image_source_refs = {
                "image_mask": {
                    key: np.asarray(value)
                    for key, value in non_image["image_mask"].items()
                },
                "tokenized_prompt": np.asarray(non_image["tokenized_prompt"]),
                "tokenized_prompt_mask": np.asarray(
                    non_image["tokenized_prompt_mask"]
                ),
            }
        else:
            if (
                self._input_value_cache is None
                or self._input_host_staging_cache is None
                or self._fused_non_image_source_refs is None
            ):
                raise RuntimeError("LIBERO input staging cache is absent")

            if set(non_image) != {
                "state",
                "image_mask",
                "tokenized_prompt",
                "tokenized_prompt_mask",
            }:
                raise RuntimeError(
                    f"specialized LIBERO input schema changed: {tuple(non_image)}"
                )

            def upload(
                target: torch.Tensor, staging: torch.Tensor, value: object
            ) -> None:
                array = np.asarray(value)
                source = torch.from_numpy(array)
                if (
                    target.shape[1:] != source.shape
                    or target.dtype != source.dtype
                    or staging.shape != source.shape
                    or staging.dtype != source.dtype
                ):
                    raise RuntimeError(
                        "LIBERO transformed input structure changed after capture: "
                        f"target={tuple(target.shape)}/{target.dtype}, "
                        f"source={tuple(source.shape)}/{source.dtype}"
                    )
                np.copyto(staging.numpy(), array)
                target[0].copy_(staging, non_blocking=True)

            # State is the only leaf that changes at every replan. Prompt
            # arrays are stable objects within a task, and masks are stable
            # for the whole LIBERO server. Avoid a generic JAX tree walk and
            # repeated array_equal scans on this fixed request schema.
            upload(
                self._input_tensor_cache["state"],
                self._input_host_staging_cache["state"],
                non_image["state"],
            )
            for key in ("tokenized_prompt", "tokenized_prompt_mask"):
                array = np.asarray(non_image[key])
                if array is not self._fused_non_image_source_refs[key]:
                    upload(
                        self._input_tensor_cache[key],
                        self._input_host_staging_cache[key],
                        array,
                    )
                    self._fused_non_image_source_refs[key] = array
            image_mask_refs = self._fused_non_image_source_refs["image_mask"]
            if not isinstance(image_mask_refs, dict):
                raise RuntimeError("LIBERO image-mask source cache is invalid")
            image_masks = non_image["image_mask"]
            if not isinstance(image_masks, dict):
                raise RuntimeError("LIBERO image-mask input is invalid")
            for key, value in image_masks.items():
                array = np.asarray(value)
                if array is not image_mask_refs.get(key):
                    upload(
                        self._input_tensor_cache["image_mask"][key],
                        self._input_host_staging_cache["image_mask"][key],
                        array,
                    )
                    image_mask_refs[key] = array
        if self._fused_observation_cache is None:
            model_tensors = dict(self._input_tensor_cache)
            dynamic_index = {
                key: index for index, key in enumerate(self._dynamic_image_keys)
            }
            model_tensors["image"] = {
                key: (
                    self._image_device_normalized[
                        dynamic_index[key] : dynamic_index[key] + 1
                    ]
                    if key in dynamic_index
                    else self._static_image_tensors[key]
                )
                for key in image_keys
            }
            self._fused_observation_cache = model_api.Observation.from_dict(
                model_tensors
            )
        non_image_finished = time.perf_counter_ns()
        observation_started = time.perf_counter_ns()
        torch_observation = self._fused_observation_cache
        if torch_observation is None:
            raise RuntimeError("LIBERO fused observation cache is absent")
        observation_finished = time.perf_counter_ns()
        noise_started = observation_finished
        noise_array = np.asarray(noise, dtype=np.float32)
        if noise_array.ndim == 2:
            noise_array = noise_array[None, ...]
        if not noise_array.flags.c_contiguous:
            noise_array = np.ascontiguousarray(noise_array)
        if not noise_array.flags.writeable:
            noise_array = noise_array.copy()
        noise_pointer = int(noise_array.__array_interface__["data"][0])
        if (
            registered_noise
            and self.fixed_raw_input_hot_path_enabled
            and self._registered_noise_tensor is not None
            and self._registered_noise_pointer == noise_pointer
        ):
            noise_cpu = self._registered_noise_tensor
        else:
            noise_cpu = torch.from_numpy(noise_array)
        if self._noise_tensor_cache is None:
            self._noise_host_staging = torch.empty_like(
                noise_cpu, device="cpu"
            )
            self._noise_host_staging = self._noise_host_staging.pin_memory()
            np.copyto(self._noise_host_staging.numpy(), noise_array)
            self._noise_tensor_cache = torch.empty_like(noise_cpu, device="cuda")
            self._noise_tensor_cache.copy_(
                self._noise_host_staging, non_blocking=True
            )
        else:
            if (
                self._noise_tensor_cache.shape != noise_cpu.shape
                or self._noise_tensor_cache.dtype != noise_cpu.dtype
                or self._noise_host_staging is None
                or self._noise_host_staging.shape != noise_cpu.shape
                or self._noise_host_staging.dtype != noise_cpu.dtype
            ):
                raise RuntimeError("LIBERO flow noise structure changed after capture")
            if registered_noise:
                if not noise_cpu.is_pinned():
                    raise RuntimeError(
                        "registered LIBERO flow noise is not CUDA page-locked"
                    )
                if self._registered_noise_tensor is None:
                    self._registered_noise_tensor = noise_cpu
                    self._registered_noise_pointer = noise_pointer
                elif self._registered_noise_tensor.data_ptr() != noise_cpu.data_ptr():
                    self._registered_noise_tensor = noise_cpu
                    self._registered_noise_pointer = noise_pointer
                self._noise_tensor_cache.copy_(
                    self._registered_noise_tensor, non_blocking=True
                )
            else:
                np.copyto(self._noise_host_staging.numpy(), noise_array)
                self._noise_tensor_cache.copy_(
                    self._noise_host_staging, non_blocking=True
                )
        torch_noise = self._noise_tensor_cache
        if tuple(torch_noise.shape) != (1, 10, 32):
            raise ValueError(f"Expected flow noise [1,10,32], got {tuple(torch_noise.shape)}")
        upload_finished = time.perf_counter_ns()
        self._last_input_transform_host_ms = (
            transform_finished - transform_started
        ) / 1e6
        self._last_input_tensor_upload_ms = (
            upload_finished - transform_finished
        ) / 1e6
        self._last_input_upload_profile = (
            {
                "image_host_copy_ms": (
                    image_host_finished - image_host_started
                )
                / 1e6,
                "image_h2d_submit_ms": (
                    image_h2d_finished - image_host_finished
                )
                / 1e6,
                "image_kernel_submit_ms": (
                    image_kernel_finished - image_h2d_finished
                )
                / 1e6,
                "non_image_ms": (non_image_finished - non_image_started) / 1e6,
                "observation_from_dict_host_ms": (
                    observation_finished - observation_started
                )
                / 1e6,
                "noise_ms": (upload_finished - noise_started) / 1e6,
                "total_host_ms": self._last_input_tensor_upload_ms,
            }
            if self.profile_input_upload_enabled
            else {}
        )
        return torch_observation, torch_noise, transformed

    def infer(
        self,
        observation: dict[str, object],
        noise: np.ndarray,
        plan: PrecisionPlan,
        *,
        registered_camera_pair: np.ndarray | None = None,
        registered_raw_camera_pair: np.ndarray | None = None,
        registered_noise: bool = False,
    ) -> dict[str, object]:
        if plan not in self.runtime.precision_plans:
            raise ValueError(f"uncaptured precision plan: {plan}")
        total_started = time.perf_counter_ns()
        input_started = total_started
        self._stop_gpu_keepalive()
        torch_observation, torch_noise, transformed = self._prepare_input(
            observation,
            noise,
            registered_camera_pair=registered_camera_pair,
            registered_raw_camera_pair=registered_raw_camera_pair,
            registered_noise=registered_noise,
        )
        image_masks = transformed.get("image_mask")
        if not isinstance(image_masks, dict):
            raise RuntimeError("LIBERO transformed input has no image-mask dictionary")
        for name in self.runtime.masked_vision_skipped_camera_names:
            if name not in image_masks or bool(np.any(np.asarray(image_masks[name]))):
                raise RuntimeError(
                    f"graph-skipped LIBERO camera became active: {name}"
                )
        if self.compact_language_tokens:
            prompt_mask = np.asarray(transformed.get("tokenized_prompt_mask"))
            if prompt_mask.ndim != 1 or bool(
                np.any(prompt_mask[self.compact_language_tokens :])
            ):
                raise RuntimeError(
                    "LIBERO prompt exceeds the captured language-token compaction limit"
                )
        input_finished = time.perf_counter_ns()

        self._prefix_start.record()
        self.runtime.replay_prefix(plan.prefix_bits, torch_observation)
        self._prefix_end.record()
        normalized = self.runtime.replay_flow(plan.flow_bits, torch_noise)
        self._flow_end.record()
        output_started = time.perf_counter_ns()
        residual_chunk = (
            self.rotation_projection_module.action_residual_chunk()
            if self.rotation_projection_module is not None and plan.flow_bits == 4
            else None
        )
        if residual_chunk is not None:
            self._residual_host_cache.copy_(residual_chunk, non_blocking=True)
        if self.pinned_output_copy_enabled:
            if (
                self._normalized_host_cache is None
                or self._output_copy_done is None
            ):
                raise RuntimeError("pinned normalized-action output cache is absent")
            if normalized.dtype != torch.float32 or tuple(normalized.shape) != (1, 10, 32):
                raise RuntimeError(
                    "pinned output path requires normalized FP32 [1,10,32], "
                    f"got {normalized.dtype}/{tuple(normalized.shape)}"
                )
            self._normalized_host_cache.copy_(normalized[0], non_blocking=True)
            self._output_copy_done.record()
            self._output_copy_done.synchronize()
            normalized_numpy = self._normalized_host_cache.numpy()
        else:
            # The flow event precedes the residual copy. Synchronize the current
            # stream so its pinned host buffer is ready in this path too.
            torch.cuda.current_stream().synchronize()
            normalized_numpy = np.asarray(normalized[0].detach().cpu())
        prefix_ms = float(self._prefix_start.elapsed_time(self._prefix_end))
        flow_ms = float(self._prefix_end.elapsed_time(self._flow_end))

        if self.fast_output_transform is None:
            outputs = {
                "state": np.asarray(transformed["state"]),
                "actions": normalized_numpy,
            }
            outputs = self.policy._output_transform(outputs)  # noqa: SLF001
            actions_output = np.asarray(outputs["actions"])
        else:
            actions_output = self.fast_output_transform(normalized_numpy)
        output_finished = time.perf_counter_ns()

        timing = LiberoRuntimeTiming(
            input_transform_ms=(input_finished - input_started) / 1e6,
            input_transform_host_ms=self._last_input_transform_host_ms,
            input_tensor_upload_ms=self._last_input_tensor_upload_ms,
            prefix_gpu_ms=prefix_ms,
            flow_gpu_ms=flow_ms,
            output_transform_ms=(output_finished - output_started) / 1e6,
            policy_total_ms=(output_finished - total_started) / 1e6,
        )
        actions = np.asarray(actions_output, dtype=np.float32)
        if actions.shape != (10, 7) or not np.isfinite(actions).all():
            raise RuntimeError(f"Invalid DyQ LIBERO action chunk: {actions.shape}")
        # One reduction, one D2H copy, and the same completion event as actions.
        # Copy the tiny host array to keep returned results independent of reuse.
        projected_chunk = (
            np.zeros((5, 3), dtype=np.float32)
            if residual_chunk is None
            else self._residual_host_cache.numpy().copy()
        )
        projected_residual = projected_chunk.sum(axis=0)
        rotation_residual = (
            projected_residual
            if projected_residual.shape == (3,)
            else projected_residual[3:6]
        )
        action_residual_chunk = (
            projected_chunk if projected_chunk.shape[1] == 3
            else projected_chunk[:, 3:6]
        )
        self._launch_gpu_keepalive()
        return {
            "actions": actions,
            "normalized_actions": normalized_numpy.astype(np.float32, copy=False),
            "timing": timing.payload(),
            "rotation_residual": rotation_residual,
            "action_residual_direction": projected_residual,
            "action_residual_chunk": action_residual_chunk,
            "residual_monitor_active": residual_chunk is not None,
        }
