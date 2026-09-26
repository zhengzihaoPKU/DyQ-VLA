from __future__ import annotations
PREFIX_EXECUTION_CONTRACT = 'w16_reference_separate_from_w4_v1'

def validate_reference_prefix(weight_bits, preserve_a16_full_prefix=True, a16_compact_language_tokens=0):
    if weight_bits not in (4, 16):
        raise ValueError('weight layout must be packed W4 or reference W16')
    if weight_bits == 16 and (not preserve_a16_full_prefix or a16_compact_language_tokens != 0):
        raise ValueError('W16A16 BF16 always uses the reference full prefix; DyQ compaction is available only to packed-W4 paths (A2/A4/A8/A16). --no-preserve-a16-full-prefix and nonzero --a16-compact-language-tokens are unsupported.')

def validate_bf16_plans(weight_bits, activation_bits, initial_plan, precision_plans=None):
    if weight_bits != 16:
        return
    if tuple(map(int, activation_bits)) != (16,) or tuple(map(int, initial_plan)) != (16, 16):
        raise ValueError('BF16 reference requires W16, activation_bits=(16,), and P16F16')
    if precision_plans is not None and any(((int(p.prefix_bits), int(p.flow_bits)) != (16, 16) for p in precision_plans)):
        raise ValueError('BF16 reference can capture only P16F16')

def prefix_options_for_precision(bits, quantized_options, *, weight_bits, preserve_a16_full_prefix=True):
    bits = int(bits)
    if weight_bits not in (4, 16) or bits not in (2, 4, 8, 16):
        raise ValueError('expected W4 or W16 and A2/A4/A8/A16')
    if weight_bits == 16 and bits != 16:
        raise ValueError('W16 reference accepts only A16')
    if weight_bits == 16 or (bits == 16 and preserve_a16_full_prefix):
        return {'image_embedding_overrides': None, 'batch_active_vision': False, 'compact_masked_vision': False, 'compact_masked_flow_cache': False, 'restore_masked_flow_padding': False, 'compact_language_tokens': 0}
    return dict(quantized_options)
