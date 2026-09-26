from __future__ import annotations
import argparse
import asyncio
import dataclasses
import http
import hashlib
import json
import os
import re
from pathlib import Path
import socket
import struct
import time
import traceback
import h5py
import numpy as np
import torch
from openpi.policies import policy_config
from openpi.training import config as training_config
from openpi_client import msgpack_numpy
import websockets
import websockets.asyncio.server as websocket_server
from dyq_runtime.gpu_guard import ForeignProcessMonitor, assert_gpu_idle, snapshot_gpu
from dyq_runtime.libero_policy import DynamicLiberoPolicy
from dyq_runtime.manifest import RuntimeManifest
from dyq_runtime.prefix_contract import PREFIX_EXECUTION_CONTRACT, validate_bf16_plans, validate_reference_prefix
from dyq_runtime.torch_adapter import parse_flow_a2_layers, parse_prefix_a2_layers, parse_prefix_a4_layers
from dyq_runtime.types import PrecisionPlan
from runtime_identity import runtime_identity
from analysis1.shared_memory_transport import LIBERO_RAW_SHM_SCHEMA, LiberoRawRequestSharedMemory, LiberoRequestSharedMemory

def validate_model_inference_only_args(args: argparse.Namespace) -> None:
    if not args.model_inference_only:
        return
    forbidden = {'unix_socket': args.unix_socket is not None, 'fast_input_transform': args.fast_input_transform, 'fused_image_preprocess': args.fused_image_preprocess, 'cached_tensor_upload': args.cached_tensor_upload, 'fast_output_transform': args.fast_output_transform, 'fixed_raw_input_hot_path': args.fixed_raw_input_hot_path, 'gpu_keepalive_cycles': args.gpu_keepalive_cycles != 0, 'mapped_gpu_keepalive_stop': args.mapped_gpu_keepalive_stop, 'pinned_output_copy': args.pinned_output_copy, 'shared_memory_transport': args.shared_memory_transport, 'raw_shared_memory_transport': args.raw_shared_memory_transport, 'shared_memory_cuda_host_register': args.shared_memory_cuda_host_register, 'borrow_graph_input_buffers': args.borrow_graph_input_buffers}
    enabled = sorted((name for name, value in forbidden.items() if value))
    if enabled:
        raise ValueError('--model-inference-only forbids non-model optimizations: ' + ', '.join(enabled))

def load_capture_request(path: Path) -> tuple[dict[str, object], np.ndarray]:
    with h5py.File(path, 'r') as handle:
        observation = {'observation/image': np.asarray(handle['policy/image'][0]), 'observation/wrist_image': np.asarray(handle['policy/wrist_image'][0]), 'observation/state': np.asarray(handle['policy/state'][0]), 'prompt': str(handle.attrs['prompt'])}
        noise_key = 'flow_noise' if 'flow_noise' in handle else 'policy/flow_noise'
        noise = np.asarray(handle[noise_key][0], dtype=np.float32)
    return (observation, noise)

async def health_check(connection, request):
    if request.path == '/healthz':
        return connection.respond(http.HTTPStatus.OK, 'OK\n')
    return None

def validate_prefix_contract_args(args: argparse.Namespace) -> None:
    validate_reference_prefix(args.weight_bits, args.preserve_a16_full_prefix, args.a16_compact_language_tokens)
    validate_bf16_plans(args.weight_bits, tuple((int(value.strip()) for value in args.activation_bits.split(','))), (args.initial_prefix_bits, args.initial_flow_bits))

async def serve(args: argparse.Namespace) -> None:
    validate_prefix_contract_args(args)
    validate_model_inference_only_args(args)
    identity = runtime_identity(args)
    if args.rotation_projection_bank is not None:
        with np.load(args.rotation_projection_bank, allow_pickle=False) as data:
            projection_metadata = json.loads(str(data['metadata'].item()))
        if projection_metadata['runtime_id'] != identity:
            raise ValueError('rotation projection was calibrated against different runtime artifacts')
    idle = assert_gpu_idle(max_temperature_gpu_c=args.max_start_temperature_c)
    config = training_config.get_config('pi05_libero')
    config = dataclasses.replace(config, model=dataclasses.replace(config.model, pytorch_compile_mode=None))
    policy = policy_config.create_trained_policy(config, str(args.checkpoint), pytorch_device='cuda')
    example_observation, example_noise = load_capture_request(args.capture_reference)
    if args.raw_shared_memory_transport and args.fused_image_preprocess and args.fixed_raw_input_hot_path:
        capture_shapes = {key: tuple(np.asarray(example_observation[key]).shape) for key in ('observation/image', 'observation/wrist_image')}
        expected_shape = (224, 224, 3)
        if any((shape != expected_shape for shape in capture_shapes.values())):
            raise ValueError(f'raw LIBERO hot-path graph capture requires a processed 224x224 request, got {capture_shapes}; raw 256x256 camera frames are supplied later through registered shared memory')
    activation_bits = tuple((int(value.strip()) for value in args.activation_bits.split(',')))
    precision_plans = tuple(PrecisionPlan(bit, bit) for bit in activation_bits)
    if args.dynamic_activation_selection:
        if args.archive is None:
            raise ValueError('dynamic activation selection requires a packed W4 archive')
        manifest = RuntimeManifest.load(args.archive / 'runtime_manifest.json')
        targets = [module for module in manifest.modules if module.group in {'prefix', 'flow'} and module.name.rsplit('.', 1)[-1] in {'q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'}]
        if not targets or any(not module.quantized for module in targets):
            raise ValueError('paper runtime requires W4 for every Prefix/Flow attention and MLP target')
        if sorted(activation_bits) != [2, 4, 8, 16]:
            raise ValueError('DyQ-VLA requires all four dynamic activation candidates: 2, 4, 8, 16')
        if args.weight_bits != 4:
            raise ValueError('dynamic activation selection requires shared W4 and numeric candidates')
        if args.runtime_flow_bf16_layers.strip() or args.runtime_flow_bf16_gate_up_layers is not None or args.runtime_flow_bf16_down_layers is not None:
            raise ValueError('dynamic candidates cannot bypass resident W4 target weights with BF16 layers')
        if any(getattr(args, name).strip().lower() != 'all' for name in ('prefix_a2_layers', 'flow_a2_layers', 'flow_a2_iterations', 'flow_a8_iterations', 'prefix_a4_layers', 'prefix_a4_module_scope', 'flow_a8_module_scope')):
            raise ValueError('each dynamic configuration must apply its activation precision to every W4 target')
        precision_plans = tuple((PrecisionPlan(bit, bit) for bit in activation_bits))
    if not activation_bits or any((value not in (2, 4, 8, 16) for value in activation_bits)):
        raise ValueError('activation bits must be a comma-separated subset of 2,4,8,16')
    if args.initial_prefix_bits not in activation_bits or args.initial_flow_bits not in activation_bits:
        raise ValueError('initial prefix/flow bits must both be present in --activation-bits')
    if args.weight_bits == 16 and activation_bits != (16,):
        raise ValueError('optimized BF16 baseline requires --activation-bits 16')
    if args.weight_bits == 4 and args.archive is None:
        raise ValueError('W4 runtime requires --archive')
    runtime_flow_bf16_layers = tuple(sorted({int(value.strip()) for value in args.runtime_flow_bf16_layers.split(',') if value.strip()}))
    if any((value < 0 or value >= 18 for value in runtime_flow_bf16_layers)):
        raise ValueError('runtime Flow BF16 layer indices must be in [0, 17]')

    def parse_optional_flow_scope(value: str | None) -> tuple[int, ...] | None:
        if value is None:
            return None
        result = tuple(sorted({int(item.strip()) for item in value.split(',') if item.strip()}))
        if any((item < 0 or item >= 18 for item in result)):
            raise ValueError('runtime Flow BF16 layer indices must be in [0, 17]')
        return result
    runtime_flow_bf16_gate_up_layers = parse_optional_flow_scope(args.runtime_flow_bf16_gate_up_layers)
    runtime_flow_bf16_down_layers = parse_optional_flow_scope(args.runtime_flow_bf16_down_layers)
    prefix_a2_layers = parse_prefix_a2_layers(args.prefix_a2_layers)
    prefix_a4_layers = parse_prefix_a4_layers(args.prefix_a4_layers)
    if args.prefix_a4_module_scope not in {'all', 'gate_up', 'down'}:
        raise ValueError('--prefix-a4-module-scope must be all, gate_up, or down')
    flow_a2_layers = parse_flow_a2_layers(args.flow_a2_layers)
    flow_a2_iterations = tuple(range(10) if args.flow_a2_iterations.strip().lower() == 'all' else sorted({int(value.strip()) for value in args.flow_a2_iterations.split(',') if value.strip()}))
    if any((value < 0 or value >= 10 for value in flow_a2_iterations)):
        raise ValueError('Flow A2 iteration indices must be in [0, 9]')
    flow_a8_iterations = tuple(range(10) if args.flow_a8_iterations.strip().lower() == 'all' else sorted({int(value.strip()) for value in args.flow_a8_iterations.split(',') if value.strip()}))
    if any((value < 0 or value >= 10 for value in flow_a8_iterations)):
        raise ValueError('Flow A8 iteration indices must be in [0, 9]')
    flow_a8_down_layers = None if args.flow_a8_down_layers.strip().lower() == 'all' else tuple(sorted({int(value.strip()) for value in args.flow_a8_down_layers.split(',') if value.strip()}))
    if flow_a8_down_layers is not None and any((value < 0 or value >= 18 for value in flow_a8_down_layers)):
        raise ValueError('Flow A8 Down layer indices must be in [0, 17]')
    if args.flow_a8_module_scope != 'down' and flow_a8_down_layers is not None:
        raise ValueError('--flow-a8-down-layers requires --flow-a8-module-scope down')
    runtime = DynamicLiberoPolicy(policy, None if args.archive is None else str(args.archive), example_observation, example_noise, weight_bits=args.weight_bits, capture_warmup=args.capture_warmup, fast_input_transform=args.fast_input_transform, fused_image_preprocess=args.fused_image_preprocess, cached_tensor_upload=args.cached_tensor_upload, fast_output_transform=args.fast_output_transform, fixed_raw_input_hot_path=args.fixed_raw_input_hot_path, gpu_keepalive_cycles=args.gpu_keepalive_cycles, mapped_gpu_keepalive_stop=args.mapped_gpu_keepalive_stop, pinned_output_copy=args.pinned_output_copy, profile_input_upload=args.profile_input_upload, parallel_vision_prefix=args.parallel_vision_prefix, skip_masked_vision=args.skip_masked_vision, batch_active_vision=args.batch_active_vision, compact_masked_vision=args.compact_masked_vision, compact_masked_flow_cache=args.compact_masked_flow_cache, compact_flow_emulated978_softmax=args.compact_flow_emulated978_softmax, compact_flow_aligned562_softmax=args.compact_flow_aligned562_softmax, compact_flow_av_active_tiles=args.compact_flow_av_active_tiles, fused_flow_tiled626_softmax_value_pack=args.fused_flow_tiled626_softmax_value_pack, restore_masked_flow_padding=args.restore_masked_flow_padding, compact_language_tokens=args.compact_language_tokens, preserve_a16_full_prefix=args.preserve_a16_full_prefix, a16_compact_language_tokens=args.a16_compact_language_tokens, use_a16_parallel_prefix_down=args.a16_parallel_prefix_down, flow_qk_variant=args.flow_qk_variant, flow_q_variant=args.flow_q_variant, flow_o_variant=args.flow_o_variant, use_deferred_flow_o_gated_residual=args.deferred_flow_o_gated_residual, use_fused_flow_o_gated_residual_epilogue=args.fused_flow_o_gated_residual_epilogue, use_a4_flow_splitk_fused_down=args.a4_flow_splitk_fused_down, a4_flow_splitk_fused_down_splits=args.a4_flow_splitk_fused_down_splits, a4_flow_splitk_fused_down_variant=args.a4_flow_splitk_fused_down_variant, use_direct_siglip_attention_output_layout=args.direct_siglip_attention_output_layout, use_fused_siglip_residual_layernorm=args.fused_siglip_residual_layernorm, use_parallel_siglip_qkv=args.parallel_siglip_qkv, prefix_gate_up_quant_threads=args.prefix_gate_up_quant_threads, use_a8_prefix_down_dual_plane=args.a8_prefix_down_dual_plane, use_a8_prefix_down_register_quant=args.a8_prefix_down_register_quant, a8_prefix_down_splitk=args.a8_prefix_down_splitk, use_a8_prefix_signed_register_quant=args.a8_prefix_signed_register_quant, a8_prefix_gate_up_variant=args.a8_prefix_gate_up_variant, use_a8_prefix_gate_up_expanded_oracle=args.a8_prefix_gate_up_expanded_oracle, use_a4_flow_gate_up_register_quant=args.a4_flow_gate_up_register_quant, use_flow_down_weight_prefetch=args.flow_down_weight_prefetch, flow_adarms_quant_threads=args.flow_adarms_quant_threads, use_fused_final_flow_norm=args.fused_final_flow_norm, use_quantvla_fused_permute_r2_prefix=args.quantvla_fused_permute_r2_prefix, use_quantvla_fused_flow_product_r1=args.quantvla_fused_flow_product_r1, use_quantvla_fused_flow_gate_up_r1_epilogue=args.quantvla_fused_flow_gate_up_r1_epilogue, quantvla_flow_gate_up_r1_variant=args.quantvla_flow_gate_up_r1_variant, use_quantvla_fused_flow_r2_quant=args.quantvla_fused_flow_r2_quant, quantvla_fused_flow_r2_quant_scope=args.quantvla_fused_flow_r2_quant_scope, use_quantvla_fused_prefix_r2_quant=args.quantvla_fused_prefix_r2_quant, use_quantvla_fused_flow_norm_r1=args.quantvla_fused_flow_norm_r1, use_quantvla_fused_flow_r1_permute=args.quantvla_fused_flow_r1_permute, quantvla_fused_flow_r1_permute_scope=args.quantvla_fused_flow_r1_permute_scope, use_quantvla_fused_flow_norm_r1_r2_quant=args.quantvla_fused_flow_norm_r1_r2_quant, use_quantvla_deferred_flow_down=args.quantvla_deferred_flow_down, use_fused_flow_kv=args.fused_flow_kv, use_parallel_flow_q_kv=args.parallel_flow_q_kv, use_parallel_bf16_flow_gate_up=args.parallel_bf16_flow_gate_up, use_batched_bf16_flow_gate_up=args.batched_bf16_flow_gate_up, use_merged_bf16_flow_gate_up=args.merged_bf16_flow_gate_up, use_fused_parallel_bf16_flow_gate_up_product=args.fused_parallel_bf16_flow_gate_up_product, use_deferred_bf16_flow_mlp_residual=args.deferred_bf16_flow_mlp_residual, use_parallel_flow_rope_cache=args.parallel_flow_rope_cache, use_fused_bf16_flow_adarms=args.fused_bf16_flow_adarms, use_fused_flow_down_next_adarms=args.fused_flow_down_next_adarms, fused_flow_down_next_adarms_threads=args.fused_flow_down_next_adarms_threads, use_fused_action_projection_euler=args.fused_action_projection_euler, use_cached_flow_rotary_embeddings=args.cached_flow_rotary_embeddings, borrow_graph_input_buffers=args.borrow_graph_input_buffers, activation_bits=activation_bits, precision_plans=precision_plans, initial_prefix_bits=args.initial_prefix_bits, initial_flow_bits=args.initial_flow_bits, runtime_flow_bf16_layers=runtime_flow_bf16_layers, runtime_flow_bf16_gate_up_layers=runtime_flow_bf16_gate_up_layers, runtime_flow_bf16_down_layers=runtime_flow_bf16_down_layers, prefix_a2_layers=prefix_a2_layers, prefix_a4_module_scope=args.prefix_a4_module_scope, prefix_a4_layers=prefix_a4_layers, flow_a2_layers=flow_a2_layers, flow_a2_iterations=flow_a2_iterations, flow_a8_iterations=flow_a8_iterations, flow_a8_module_scope=args.flow_a8_module_scope, flow_a8_down_layers=flow_a8_down_layers, rotation_projection_bank_path=None if args.rotation_projection_bank is None else str(args.rotation_projection_bank))
    metadata = {'protocol': 'dyq-libero-runtime-v1', 'model_inference_only': bool(args.model_inference_only), 'server_pid': os.getpid(), 'checkpoint': str(args.checkpoint), 'archive': None if args.archive is None else str(args.archive), 'weight_bits': int(args.weight_bits), 'activation_bits': list(activation_bits), 'captured_precision_plans': [f'A{int(p.prefix_bits)}' for p in runtime.runtime.precision_plans], 'cuda_memory_allocated_bytes': torch.cuda.memory_allocated(), 'cuda_memory_reserved_bytes': torch.cuda.memory_reserved(), 'cuda_max_memory_allocated_bytes': torch.cuda.max_memory_allocated(), 'initial_precision_plan': {'prefix_bits': int(args.initial_prefix_bits), 'flow_bits': int(args.initial_flow_bits)}, 'runtime_flow_bf16_layers': list(runtime_flow_bf16_layers), 'runtime_flow_bf16_gate_up_layers': list(runtime_flow_bf16_layers if runtime_flow_bf16_gate_up_layers is None else runtime_flow_bf16_gate_up_layers), 'runtime_flow_bf16_down_layers': list(runtime_flow_bf16_layers if runtime_flow_bf16_down_layers is None else runtime_flow_bf16_down_layers), 'flow_a8_module_scope': str(args.flow_a8_module_scope), 'flow_a8_down_layers': list(range(18)) if flow_a8_down_layers is None else list(flow_a8_down_layers), 'parallel_bf16_flow_gate_up': bool(args.parallel_bf16_flow_gate_up), 'batched_bf16_flow_gate_up': bool(args.batched_bf16_flow_gate_up), 'parallel_bf16_flow_gate_up_modules': int(runtime.parallel_bf16_flow_gate_up_modules), 'fused_parallel_bf16_flow_gate_up_product': bool(args.fused_parallel_bf16_flow_gate_up_product), 'deferred_bf16_flow_mlp_residual': bool(args.deferred_bf16_flow_mlp_residual), 'prefix_a2_layers': list(range(18)) if prefix_a2_layers is None else list(prefix_a2_layers), 'prefix_a4_module_scope': str(args.prefix_a4_module_scope), 'prefix_a4_layers': list(range(18)) if prefix_a4_layers is None else list(prefix_a4_layers), 'flow_a2_layers': list(range(18)) if flow_a2_layers is None else list(flow_a2_layers), 'flow_a2_iterations': list(flow_a2_iterations), 'flow_a8_iterations': list(flow_a8_iterations), 'rotation_projection_bank': None if args.rotation_projection_bank is None else str(args.rotation_projection_bank.resolve()), 'a2_execution_scope': 'eligible prefix/flow GateUp structured 4_of_8; all other A2-requested modules execute A4', 'action_shape': [10, 7], 'flow_noise_shape': [10, 32], 'fast_input_transform': bool(args.fast_input_transform), 'fused_image_preprocess': bool(args.fused_image_preprocess), 'cached_tensor_upload': bool(args.cached_tensor_upload), 'fast_output_transform': bool(args.fast_output_transform), 'fixed_raw_input_hot_path': bool(args.fixed_raw_input_hot_path), 'gpu_keepalive_cycles': int(args.gpu_keepalive_cycles), 'mapped_gpu_keepalive_stop': bool(args.mapped_gpu_keepalive_stop), 'pinned_output_copy': bool(args.pinned_output_copy), 'shared_memory_transport': bool(args.shared_memory_transport), 'raw_shared_memory_transport': bool(args.raw_shared_memory_transport), 'unix_socket_transport': args.unix_socket is not None, 'blocking_unix_server': bool(args.blocking_unix_server), 'shared_memory_cuda_host_register': bool(args.shared_memory_cuda_host_register), 'profile_input_upload': bool(args.profile_input_upload), 'borrow_graph_input_buffers': bool(args.borrow_graph_input_buffers), 'parallel_vision_prefix': bool(args.parallel_vision_prefix), 'skip_masked_vision': bool(args.skip_masked_vision), 'batch_active_vision': bool(args.batch_active_vision), 'compact_masked_vision': bool(args.compact_masked_vision), 'compact_masked_flow_cache': bool(args.compact_masked_flow_cache), 'compact_flow_emulated978_softmax': bool(args.compact_flow_emulated978_softmax), 'compact_flow_aligned562_softmax': bool(args.compact_flow_aligned562_softmax), 'compact_flow_av_active_tiles': bool(args.compact_flow_av_active_tiles), 'fused_flow_tiled626_softmax_value_pack': bool(args.fused_flow_tiled626_softmax_value_pack), 'restore_masked_flow_padding': bool(args.restore_masked_flow_padding), 'compact_language_tokens': int(args.compact_language_tokens), 'preserve_a16_full_prefix': bool(args.preserve_a16_full_prefix), 'prefix_execution_contract': PREFIX_EXECUTION_CONTRACT, 'prefix_execution_paths': {str(bits): 'bf16_reference_full_prefix' if args.weight_bits == 16 else f'dyq_w4a{bits}_prefix' for bits in runtime.runtime.prefix_compute_rows_by_bits}, 'a16_compact_language_tokens': int(args.a16_compact_language_tokens), 'a16_parallel_prefix_down': bool(args.a16_parallel_prefix_down), 'a16_parallel_prefix_down_modules': int(runtime.a16_parallel_prefix_down_modules), 'flow_qk_variant': int(args.flow_qk_variant), 'flow_q_variant': int(args.flow_q_variant), 'flow_o_variant': int(args.flow_o_variant), 'deferred_flow_o_gated_residual': bool(args.deferred_flow_o_gated_residual), 'fused_flow_o_gated_residual_epilogue': bool(args.fused_flow_o_gated_residual_epilogue), 'fused_flow_kv': bool(args.fused_flow_kv), 'fused_flow_kv_modules': int(runtime.runtime.fused_flow_kv_modules), 'fused_flow_kv_bytes': int(runtime.runtime.fused_flow_kv_bytes), 'parallel_flow_q_kv': bool(args.parallel_flow_q_kv), 'parallel_flow_q_kv_modules': int(runtime.runtime.parallel_flow_q_kv_modules), 'parallel_flow_rope_cache': bool(args.parallel_flow_rope_cache), 'fused_bf16_flow_adarms': bool(args.fused_bf16_flow_adarms), 'fused_bf16_flow_adarms_modules': int(runtime.runtime.fused_bf16_flow_adarms_modules), 'fused_flow_down_next_adarms': bool(args.fused_flow_down_next_adarms), 'fused_flow_down_next_adarms_threads': int(args.fused_flow_down_next_adarms_threads), 'fused_flow_down_next_adarms_modules': int(runtime.runtime.fused_flow_down_next_adarms_modules), 'a4_flow_splitk_fused_down': bool(args.a4_flow_splitk_fused_down), 'a4_flow_splitk_fused_down_splits': int(args.a4_flow_splitk_fused_down_splits), 'a4_flow_splitk_fused_down_variant': int(args.a4_flow_splitk_fused_down_variant), 'direct_siglip_attention_output_layout': bool(args.direct_siglip_attention_output_layout), 'fused_siglip_residual_layernorm': bool(args.fused_siglip_residual_layernorm), 'parallel_siglip_qkv': bool(args.parallel_siglip_qkv), 'parallel_siglip_qkv_modules': int(runtime.runtime.parallel_siglip_qkv_modules), 'prefix_gate_up_quant_threads': int(args.prefix_gate_up_quant_threads), 'a8_prefix_down_dual_plane': bool(args.a8_prefix_down_dual_plane), 'a8_prefix_down_register_quant': bool(args.a8_prefix_down_register_quant), 'a8_prefix_down_splitk': int(runtime.a8_prefix_down_splitk), 'a8_prefix_signed_register_quant': bool(args.a8_prefix_signed_register_quant), 'a8_prefix_gate_up_variant': int(runtime.a8_prefix_gate_up_variant), 'a8_prefix_gate_up_variant_modules': int(runtime.a8_prefix_gate_up_variant_modules), 'a8_prefix_gate_up_expanded_oracle': bool(args.a8_prefix_gate_up_expanded_oracle), 'a8_prefix_gate_up_expanded_oracle_modules': int(runtime.a8_prefix_gate_up_expanded_oracle_modules), 'a8_prefix_gate_up_expanded_oracle_bytes': int(runtime.a8_prefix_gate_up_expanded_oracle_bytes), 'a8_prefix_gate_up_expanded_oracle_variant': int(runtime.a8_prefix_gate_up_expanded_oracle_variant), 'a4_flow_gate_up_register_quant': bool(args.a4_flow_gate_up_register_quant), 'flow_down_weight_prefetch': bool(args.flow_down_weight_prefetch), 'flow_adarms_quant_threads': int(args.flow_adarms_quant_threads), 'fused_final_flow_norm': bool(args.fused_final_flow_norm), 'quantvla_fused_permute_r2_prefix': bool(args.quantvla_fused_permute_r2_prefix), 'quantvla_fused_permute_r2_prefix_modules': int(runtime.quantvla_fused_permute_r2_prefix_modules), 'quantvla_fused_flow_product_r1': bool(args.quantvla_fused_flow_product_r1), 'quantvla_fused_flow_product_r1_modules': int(runtime.quantvla_fused_flow_product_r1_modules), 'quantvla_fused_flow_gate_up_r1_epilogue': bool(args.quantvla_fused_flow_gate_up_r1_epilogue), 'quantvla_fused_flow_gate_up_r1_epilogue_modules': int(runtime.quantvla_fused_flow_gate_up_r1_epilogue_modules), 'quantvla_flow_gate_up_r1_variant': int(args.quantvla_flow_gate_up_r1_variant), 'quantvla_fused_flow_r2_quant': bool(args.quantvla_fused_flow_r2_quant), 'quantvla_fused_flow_r2_quant_scope': str(args.quantvla_fused_flow_r2_quant_scope), 'quantvla_fused_flow_r2_quant_modules': int(runtime.quantvla_fused_flow_r2_quant_modules), 'quantvla_fused_prefix_r2_quant': bool(args.quantvla_fused_prefix_r2_quant), 'quantvla_fused_prefix_r2_quant_modules': int(runtime.quantvla_fused_prefix_r2_quant_modules), 'quantvla_fused_flow_norm_r1': bool(args.quantvla_fused_flow_norm_r1), 'quantvla_fused_flow_norm_r1_modules': int(runtime.quantvla_fused_flow_norm_r1_modules), 'quantvla_fused_flow_r1_permute': bool(args.quantvla_fused_flow_r1_permute), 'quantvla_fused_flow_r1_permute_scope': str(args.quantvla_fused_flow_r1_permute_scope), 'quantvla_fused_flow_r1_permute_modules': int(runtime.quantvla_fused_flow_r1_permute_modules), 'quantvla_fused_flow_norm_r1_r2_quant': bool(args.quantvla_fused_flow_norm_r1_r2_quant), 'quantvla_fused_flow_norm_r1_r2_quant_modules': int(runtime.quantvla_fused_flow_norm_r1_r2_quant_modules), 'quantvla_deferred_flow_down': bool(args.quantvla_deferred_flow_down), 'quantvla_deferred_flow_down_modules': int(runtime.quantvla_deferred_flow_down_modules), 'fused_action_projection_euler': bool(args.fused_action_projection_euler), 'cached_flow_rotary_embeddings': bool(args.cached_flow_rotary_embeddings), 'prefix_compute_rows_by_bits': {str(bits): rows for bits, rows in runtime.runtime.prefix_compute_rows_by_bits.items()}, 'prefix_padding_compaction_semantics': 'drop statically masked camera/language rows during prefix and retain the compact KV cache during flow' if args.compact_masked_flow_cache else 'drop statically masked camera/language rows only during prefix; restore zero KV rows and the original attention length before flow' if args.compact_masked_vision or args.compact_language_tokens else 'disabled', 'masked_vision_skipped_cameras': int(runtime.runtime.masked_vision_skipped_cameras), 'masked_vision_skipped_camera_names': list(runtime.runtime.masked_vision_skipped_camera_names), 'idle_preflight': [value.payload() for value in idle], 'timing_semantics': {'client_request_ms': 'observation ready through decoded response', 'policy_total_ms': 'OpenPI input transform through output transform', 'prefix_gpu_ms': 'captured prefix graph including runtime input copies', 'flow_gpu_ms': 'captured complete ten-step flow graph', 'gpu_keepalive': 'one-warp interruptible clock residency runs only between replans; stopping it is included in the next policy request'}}
    metadata['runtime_id'] = identity
    metadata['rotation_projection_sha256'] = hashlib.sha256(args.rotation_projection_bank.read_bytes()).hexdigest() if args.rotation_projection_bank is not None else None
    if args.dynamic_activation_selection:
        metadata.pop('captured_precision_plans', None)
        metadata.pop('initial_precision_plan', None)
        metadata.update(precision_selection='dynamic_activation_precision', candidate_activation_bits=list(activation_bits))
    server_driver_pids = {process[0] for process in snapshot_gpu().compute_processes}
    if not server_driver_pids:
        raise RuntimeError('Policy CUDA context is absent from the driver process table')
    with ForeignProcessMonitor(owner_pids=server_driver_pids, require_clock_health=False) as monitor:
        profiled_kernel_plans: set[tuple[int, int]] = set()

        def process_request(request: dict[str, object], request_memory: LiberoRequestSharedMemory | None, decode_ms: float) -> tuple[dict[str, object], LiberoRequestSharedMemory | None]:
            if request.get('op') == 'register_shared_memory':
                schema = str(request['schema'])
                raw_memory = schema == LIBERO_RAW_SHM_SCHEMA
                if raw_memory and (not args.raw_shared_memory_transport):
                    raise RuntimeError('LIBERO raw shared-memory transport is disabled')
                if not raw_memory and (not args.shared_memory_transport):
                    raise RuntimeError('LIBERO shared-memory transport is disabled')
                if request_memory is not None:
                    request_memory.close()
                memory_type = LiberoRawRequestSharedMemory if raw_memory else LiberoRequestSharedMemory
                request_memory = memory_type.attach(str(request['name']), int(request['size']), str(request['schema']))
                if args.shared_memory_cuda_host_register:
                    request_memory.register_cuda_host()
                return ({'ok': True}, request_memory)
            if request.get('op') == 'register_benchmark_client':
                if bool(request.get('egl_ready', False)):
                    current_processes = snapshot_gpu().compute_processes
                    visible = {process[0] for process in current_processes}
                    monitor.foreign_processes = {process for process in monitor.foreign_processes if process[0] in visible}
                    new_driver_pids = visible.difference(server_driver_pids)
                    if len(new_driver_pids) > 1:
                        raise RuntimeError(f'More than one new GPU process appeared with the LIBERO EGL client: {sorted(new_driver_pids)}')
                    for pid in new_driver_pids:
                        monitor.allow_pid(pid)
                    runtime.prime_gpu_keepalive()
                return ({'ok': True, 'allowed_pids': sorted(monitor.owner_pids), 'server_driver_pids': sorted(server_driver_pids)}, request_memory)
            if request.get('op') == 'infer_shm':
                if request_memory is None:
                    raise RuntimeError('shared-memory inference requested before registration')
                observation, shared_noise = request_memory.read(int(request['generation']))
                observation['prompt'] = str(request['prompt'])
                request['observation'] = observation
                request['flow_noise'] = shared_noise
                request['op'] = 'infer'
            if request.get('op') != 'infer':
                raise ValueError(f"Unsupported operation: {request.get('op')}")
            if monitor.foreign_processes or monitor.monitor_errors:
                raise RuntimeError(f'GPU process audit failed before inference: foreign={sorted(monitor.foreign_processes)} errors={monitor.monitor_errors}')
            override = request.get('activation_bits_override')
            requested_prefix = request.get('prefix_bits')
            requested_flow = request.get('flow_bits')
            if args.dynamic_activation_selection and override is None and (requested_prefix is None):
                raise ValueError('dynamic activation selection requires the controller decision for this inference')
            prefix_bits = int(requested_prefix if requested_prefix is not None else override if override is not None else 4)
            flow_bits = int(requested_flow if requested_flow is not None else override if override is not None else prefix_bits)
            if prefix_bits != flow_bits:
                raise ValueError('one dynamic activation bit width must apply to both execution stages')
            plan = PrecisionPlan(prefix_bits, flow_bits)
            if plan not in runtime.runtime.precision_plans:
                if args.dynamic_activation_selection:
                    raise ValueError(f'uncaptured activation precision: A{prefix_bits}')
                raise ValueError(f'uncaptured precision plan: {plan}')
            server_started = time.perf_counter_ns()
            inference_arguments = {'registered_camera_pair': request_memory.camera_pair if request_memory is not None and request_memory.cuda_registered and (not bool(request.get('raw_images', False))) else None, 'registered_raw_camera_pair': request_memory.camera_pair if request_memory is not None and request_memory.cuda_registered and bool(request.get('raw_images', False)) else None, 'registered_noise': request_memory is not None and request_memory.cuda_registered}
            profile_key = (prefix_bits, flow_bits)
            if args.profile_first_plan_kernels is not None and profile_key not in profiled_kernel_plans:
                with torch.profiler.profile(activities=(torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA), record_shapes=False, profile_memory=False, with_stack=False) as profiler:
                    result = runtime.infer(dict(request['observation']), np.asarray(request['flow_noise'], dtype=np.float32), plan, **inference_arguments)
                torch.cuda.synchronize()
                profile_directory = args.profile_first_plan_kernels.resolve()
                profile_directory.mkdir(parents=True, exist_ok=True)
                profile_path = profile_directory / (f'dynamic_A{prefix_bits}_first_request.json' if args.dynamic_activation_selection else f'A{prefix_bits}_first_request.json')
                if profile_path.exists():
                    raise FileExistsError(f'refusing to overwrite CUDA kernel trace: {profile_path}')
                profiler.export_chrome_trace(str(profile_path))
                profiled_kernel_plans.add(profile_key)
                print((f'DYQ_KERNEL_PROFILE dynamic_activation_bits={prefix_bits} ' if args.dynamic_activation_selection else f'DYQ_KERNEL_PROFILE activation_bits={prefix_bits} ') + f'path={profile_path}', flush=True)
            else:
                result = runtime.infer(dict(request['observation']), np.asarray(request['flow_noise'], dtype=np.float32), plan, **inference_arguments)
            if args.profile_input_upload:
                print('DYQ_INPUT_UPLOAD_PROFILE ' + json.dumps(runtime._last_input_upload_profile, sort_keys=True), flush=True)
            server_finished = time.perf_counter_ns()
            variants = list(request.get('variants', ['runtime']))
            timing = result['timing']
            return ({'ok': True, 'actions': {name: result['actions'] for name in variants}, 'normalized_actions': {name: result['normalized_actions'] for name in variants}, 'rotation_residual': result['rotation_residual'], 'action_residual_direction': result['action_residual_direction'], 'action_residual_chunk': result['action_residual_chunk'], 'residual_monitor_active': result['residual_monitor_active'], 'timing_ms': {name: float(timing['policy_total_ms']) for name in variants}, 'runtime_timing_ms': timing, 'server_total_ms': (server_finished - server_started) / 1000000.0, 'request_decode_ms': decode_ms, 'activation_scopes': {name: {'weight_bits': int(args.weight_bits), 'prefix_bits': prefix_bits, 'flow_bits': flow_bits} for name in variants}, 'gpu_audit': {'clean': not monitor.foreign_processes and (not monitor.monitor_errors), 'foreign_processes': list(monitor.foreign_processes), 'monitor_errors': list(monitor.monitor_errors)}}, request_memory)

        async def handler(websocket):
            packer = msgpack_numpy.Packer()
            request_memory = None
            await websocket.send(packer.pack(metadata))
            while True:
                try:
                    received = await websocket.recv()
                    decode_started = time.perf_counter_ns()
                    request = msgpack_numpy.unpackb(received)
                    decode_finished = time.perf_counter_ns()
                    response, request_memory = process_request(request, request_memory, (decode_finished - decode_started) / 1000000.0)
                    await websocket.send(packer.pack(response))
                except websockets.ConnectionClosed:
                    break
                except Exception:
                    await websocket.send(packer.pack({'ok': False, 'error': traceback.format_exc()}))
            if request_memory is not None:
                request_memory.close()

        async def framed_handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            packer = msgpack_numpy.Packer()
            request_memory = None

            async def send_frame(payload: bytes) -> None:
                writer.write(struct.pack('!I', len(payload)) + payload)
                await writer.drain()
            await send_frame(packer.pack(metadata))
            try:
                while True:
                    try:
                        header = await reader.readexactly(4)
                    except asyncio.IncompleteReadError:
                        break
                    size = struct.unpack('!I', header)[0]
                    if size > 128 * 1024 * 1024:
                        raise ValueError(f'Unix policy frame is too large: {size}')
                    received = await reader.readexactly(size)
                    decode_started = time.perf_counter_ns()
                    request = msgpack_numpy.unpackb(received)
                    decode_finished = time.perf_counter_ns()
                    try:
                        response, request_memory = process_request(request, request_memory, (decode_finished - decode_started) / 1000000.0)
                    except Exception:
                        response = {'ok': False, 'error': traceback.format_exc()}
                    await send_frame(packer.pack(response))
            finally:
                if request_memory is not None:
                    request_memory.close()
                writer.close()
                await writer.wait_closed()
        if args.unix_socket is not None:
            socket_path = Path(args.unix_socket)
            if socket_path.exists():
                raise FileExistsError(f'Refusing to overwrite Unix policy socket: {socket_path}')
            socket_path.parent.mkdir(parents=True, exist_ok=True)
            if args.blocking_unix_server:
                listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)

                def receive_exact(connection: socket.socket, size: int) -> bytes | None:
                    chunks = bytearray()
                    while len(chunks) < size:
                        chunk = connection.recv(size - len(chunks))
                        if not chunk:
                            if not chunks:
                                return None
                            raise ConnectionError('Unix policy socket closed mid-frame')
                        chunks.extend(chunk)
                    return bytes(chunks)
                try:
                    listener.bind(str(socket_path))
                    listener.listen(1)
                    print(f'DYQ_LIBERO_RUNTIME_READY unix_socket={socket_path} pid={os.getpid()} blocking=1', flush=True)
                    while True:
                        connection, _ = listener.accept()
                        request_memory = None
                        packer = msgpack_numpy.Packer()
                        try:
                            with connection:
                                metadata_payload = packer.pack(metadata)
                                connection.sendall(struct.pack('!I', len(metadata_payload)) + metadata_payload)
                                while True:
                                    header = receive_exact(connection, 4)
                                    if header is None:
                                        break
                                    size = struct.unpack('!I', header)[0]
                                    if size > 128 * 1024 * 1024:
                                        raise ValueError(f'Unix policy frame is too large: {size}')
                                    received = receive_exact(connection, size)
                                    if received is None:
                                        raise ConnectionError('Unix policy socket closed before payload')
                                    decode_started = time.perf_counter_ns()
                                    request = msgpack_numpy.unpackb(received)
                                    decode_finished = time.perf_counter_ns()
                                    try:
                                        response, request_memory = process_request(request, request_memory, (decode_finished - decode_started) / 1000000.0)
                                    except Exception:
                                        response = {'ok': False, 'error': traceback.format_exc()}
                                    payload = packer.pack(response)
                                    connection.sendall(struct.pack('!I', len(payload)) + payload)
                        finally:
                            if request_memory is not None:
                                request_memory.close()
                finally:
                    listener.close()
                    socket_path.unlink(missing_ok=True)
                return
            try:
                async with await asyncio.start_unix_server(framed_handler, path=str(socket_path)) as server:
                    print(f'DYQ_LIBERO_RUNTIME_READY unix_socket={socket_path} pid={os.getpid()}', flush=True)
                    await server.serve_forever()
            finally:
                socket_path.unlink(missing_ok=True)
        else:
            async with websocket_server.serve(handler, args.host, args.port, compression=None, max_size=None, process_request=health_check) as server:
                print(f'DYQ_LIBERO_RUNTIME_READY host={args.host} port={args.port} pid={os.getpid()}', flush=True)
                await server.serve_forever()

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--archive', type=Path)
    parser.add_argument('--weight-bits', type=int, choices=(4, 16), default=4)
    parser.add_argument('--capture-reference', type=Path, required=True)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8016)
    parser.add_argument('--unix-socket')
    parser.add_argument('--model-inference-only', action='store_true')
    parser.add_argument('--blocking-unix-server', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--capture-warmup', type=int, default=1)
    parser.add_argument('--fast-input-transform', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--fused-image-preprocess', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--cached-tensor-upload', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--fast-output-transform', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--fixed-raw-input-hot-path', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--gpu-keepalive-cycles', type=int, default=5000000000)
    parser.add_argument('--mapped-gpu-keepalive-stop', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--pinned-output-copy', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--shared-memory-transport', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--raw-shared-memory-transport', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--shared-memory-cuda-host-register', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--profile-input-upload', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--profile-first-plan-kernels', type=Path)
    parser.add_argument('--borrow-graph-input-buffers', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--parallel-vision-prefix', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--skip-masked-vision', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--batch-active-vision', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--compact-masked-vision', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--compact-masked-flow-cache', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--compact-flow-emulated978-softmax', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--compact-flow-aligned562-softmax', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--compact-flow-av-active-tiles', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--fused-flow-tiled626-softmax-value-pack', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--restore-masked-flow-padding', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--compact-language-tokens', type=int, default=32)
    parser.add_argument('--preserve-a16-full-prefix', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--a16-compact-language-tokens', type=int, default=0)
    parser.add_argument('--a16-parallel-prefix-down', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--flow-qk-variant', type=int, choices=(-1, 0, 1, 2, 5, 8, 9, 10, 11), default=0)
    parser.add_argument('--flow-q-variant', type=int, choices=tuple(range(-1, 9)), default=-1)
    parser.add_argument('--flow-o-variant', type=int, choices=tuple(range(-1, 37)), default=33)
    parser.add_argument('--deferred-flow-o-gated-residual', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--fused-flow-o-gated-residual-epilogue', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--fused-flow-kv', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--parallel-flow-q-kv', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--parallel-bf16-flow-gate-up', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--batched-bf16-flow-gate-up', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--merged-bf16-flow-gate-up', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--flow-a8-module-scope', choices=('all', 'gate_up', 'down'), default='all')
    parser.add_argument('--flow-a8-down-layers', default='all')
    parser.add_argument('--fused-parallel-bf16-flow-gate-up-product', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--deferred-bf16-flow-mlp-residual', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--parallel-flow-rope-cache', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--fused-bf16-flow-adarms', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--fused-flow-down-next-adarms', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--fused-flow-down-next-adarms-threads', type=int, choices=(256, 512, 1024), default=1024)
    parser.add_argument('--a4-flow-splitk-fused-down', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--a4-flow-splitk-fused-down-splits', type=int, choices=(2, 4, 8), default=4)
    parser.add_argument('--a4-flow-splitk-fused-down-variant', type=int, choices=(0, 1, 2), default=2)
    parser.add_argument('--direct-siglip-attention-output-layout', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--fused-siglip-residual-layernorm', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--parallel-siglip-qkv', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--prefix-gate-up-quant-threads', type=int, choices=(128, 256, 512, 1024), default=512)
    parser.add_argument('--a8-prefix-down-dual-plane', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--a8-prefix-down-register-quant', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--a8-prefix-down-splitk', type=int, choices=(0, 2), default=2)
    parser.add_argument('--a8-prefix-signed-register-quant', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--a8-prefix-gate-up-variant', type=int, choices=(-1, 13, 27, 28, 31, 32, 33, 34, 36, 37, 39, 40, 42, 43, 44, 45, 46, 47, 48, 49, 50, 52, 54), default=52)
    parser.add_argument('--a8-prefix-gate-up-expanded-oracle', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--a4-flow-gate-up-register-quant', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--flow-down-weight-prefetch', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--flow-adarms-quant-threads', type=int, choices=(256, 512, 1024), default=512)
    parser.add_argument('--fused-final-flow-norm', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--quantvla-fused-permute-r2-prefix', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--quantvla-fused-flow-product-r1', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--quantvla-fused-flow-gate-up-r1-epilogue', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--quantvla-flow-gate-up-r1-variant', type=int, choices=tuple(range(17)), default=12)
    parser.add_argument('--quantvla-fused-flow-r2-quant', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--quantvla-fused-flow-r2-quant-scope', choices=('all', 'norm', 'linear'), default='norm')
    parser.add_argument('--quantvla-fused-prefix-r2-quant', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--quantvla-fused-flow-norm-r1', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--quantvla-fused-flow-r1-permute', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--quantvla-fused-flow-r1-permute-scope', choices=('all', 'norm', 'mlp'), default='mlp')
    parser.add_argument('--quantvla-fused-flow-norm-r1-r2-quant', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--quantvla-deferred-flow-down', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--fused-action-projection-euler', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--cached-flow-rotary-embeddings', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--activation-bits', default='2,4,8,16')
    parser.add_argument('--runtime-flow-bf16-layers', default='')
    parser.add_argument('--runtime-flow-bf16-gate-up-layers', default=None)
    parser.add_argument('--runtime-flow-bf16-down-layers', default=None)
    parser.add_argument('--prefix-a2-layers', default='all')
    parser.add_argument('--prefix-a4-module-scope', choices=('all', 'gate_up', 'down'), default='all')
    parser.add_argument('--prefix-a4-layers', default='all')
    parser.add_argument('--flow-a2-layers', default='none')
    parser.add_argument('--flow-a2-iterations', default='all')
    parser.add_argument('--flow-a8-iterations', default='all')
    parser.add_argument('--rotation-projection-bank', type=Path)
    parser.add_argument('--initial-prefix-bits', type=int, choices=(2, 4, 8, 16), default=4)
    parser.add_argument('--initial-flow-bits', type=int, choices=(2, 4, 8, 16), default=4)
    parser.add_argument('--max-start-temperature-c', type=int, default=65)
    parser.add_argument('--dynamic-activation-selection', action='store_true')
    args = parser.parse_args()
    try:
        validate_prefix_contract_args(args)
    except ValueError as error:
        parser.error(str(error))
    return args
if __name__ == '__main__':
    asyncio.run(serve(parse_args()))
