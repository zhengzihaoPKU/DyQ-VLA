import torch

from dyq_runtime.scope import QuantizationPolicy, build_runtime_manifest


class ToyPi05(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.vision_tower = torch.nn.ModuleDict({"encoder": torch.nn.Linear(8, 8)})
        self.paligemma = torch.nn.Module()
        self.paligemma.model = torch.nn.Module()
        self.paligemma.model.language_model = torch.nn.ModuleDict(
            {"q_proj": torch.nn.Linear(8, 8), "down_proj": torch.nn.Linear(16, 8)}
        )
        self.gemma_expert = torch.nn.Module()
        self.gemma_expert.model = torch.nn.ModuleDict(
            {"q_proj": torch.nn.Linear(8, 8), "gate_proj": torch.nn.Linear(8, 16)}
        )


def test_rtn_scope_quantizes_prefix_and_full_expert() -> None:
    manifest = build_runtime_manifest(ToyPi05(), "a" * 64, QuantizationPolicy.RTN_ALL)
    values = {module.name: module for module in manifest.modules}
    assert not values["vision_tower.encoder"].quantized
    assert values["paligemma.model.language_model.q_proj"].quantized
    assert values["gemma_expert.model.q_proj"].quantized
    assert values["gemma_expert.model.gate_proj"].quantized
    assert manifest.metadata["layout_version"] == "shared_w4_column_major_v2_signed"
    assert "w4a8_variant1" in manifest.metadata["kernel_variants"]
    assert "w4a8_variant2" in manifest.metadata["kernel_variants"]
    assert "w4a8_variant3" in manifest.metadata["kernel_variants"]


def test_quantvla_scope_keeps_all_attention_bf16() -> None:
    manifest = build_runtime_manifest(ToyPi05(), "a" * 64, QuantizationPolicy.QUANTVLA_COMPAT)
    values = {module.name: module for module in manifest.modules}
    assert not values["paligemma.model.language_model.q_proj"].quantized
    assert not values["gemma_expert.model.q_proj"].quantized
    assert values["gemma_expert.model.gate_proj"].quantized
    assert manifest.metadata["quantization_scope_semantics"] == (
        "mlp_w4_attention_bf16_both_prefix_and_flow"
    )


def test_quantvla_quant_only_uses_the_paper_selective_scope() -> None:
    manifest = build_runtime_manifest(
        ToyPi05(), "c" * 64, QuantizationPolicy.QUANTVLA_QUANT_ONLY
    )
    values = {module.name: module for module in manifest.modules}
    assert not values["paligemma.model.language_model.q_proj"].quantized
    assert values["paligemma.model.language_model.down_proj"].quantized
    assert not values["gemma_expert.model.q_proj"].quantized
    assert values["gemma_expert.model.gate_proj"].quantized


def test_quantvla_prefix_hybrid_keeps_only_prefix_attention_bf16() -> None:
    manifest = build_runtime_manifest(
        ToyPi05(), "b" * 64, QuantizationPolicy.QUANTVLA_PREFIX_HYBRID
    )
    values = {module.name: module for module in manifest.modules}
    assert not values["paligemma.model.language_model.q_proj"].quantized
    assert values["paligemma.model.language_model.down_proj"].quantized
    assert values["gemma_expert.model.q_proj"].quantized
    assert values["gemma_expert.model.gate_proj"].quantized
    assert manifest.metadata["quantization_scope_semantics"] == (
        "prefix_mlp_w4_prefix_attention_bf16_flow_all_w4"
    )
