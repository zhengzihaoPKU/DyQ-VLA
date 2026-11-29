import torch

from dyq_runtime import QuantizationPolicy, build_packed_linear_groups, build_runtime_manifest


def _block() -> torch.nn.Module:
    block = torch.nn.Module()
    block.self_attn = torch.nn.ModuleDict(
        {
            "q_proj": torch.nn.Linear(8, 16, bias=False),
            "k_proj": torch.nn.Linear(8, 4, bias=False),
            "v_proj": torch.nn.Linear(8, 4, bias=False),
            "o_proj": torch.nn.Linear(16, 8, bias=False),
        }
    )
    block.mlp = torch.nn.ModuleDict(
        {
            "gate_proj": torch.nn.Linear(8, 16, bias=False),
            "up_proj": torch.nn.Linear(8, 16, bias=False),
            "down_proj": torch.nn.Linear(16, 8, bias=False),
        }
    )
    return block


class CompletePi05(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.paligemma = torch.nn.Module()
        self.paligemma.model = torch.nn.Module()
        self.paligemma.model.language_model = torch.nn.ModuleDict({"layer": _block()})
        self.gemma_expert = torch.nn.Module()
        self.gemma_expert.model = torch.nn.ModuleDict({"layer": _block()})


def test_rtn_plan_fuses_both_stages_and_covers_every_weight_once() -> None:
    manifest = build_runtime_manifest(CompletePi05(), "a" * 64, QuantizationPolicy.RTN_ALL)
    groups = build_packed_linear_groups(manifest)
    assert sum(group.kind == "qkv_proj" for group in groups) == 2
    assert sum(group.kind == "gate_up_proj" for group in groups) == 2
    assert all(
        group.channel_layout == "gate_up_interleaved_v1"
        for group in groups
        if group.kind == "gate_up_proj"
    )
    members = [member for group in groups for member in group.members]
    expected = [module.name for module in manifest.modules if module.quantized]
    assert len(members) == len(set(members))
    assert set(members) == set(expected)


def test_quantvla_plan_keeps_all_attention_outside_w4_groups() -> None:
    manifest = build_runtime_manifest(
        CompletePi05(), "b" * 64, QuantizationPolicy.QUANTVLA_COMPAT
    )
    groups = build_packed_linear_groups(manifest)
    qkv_groups = [group for group in groups if group.kind == "qkv_proj"]
    assert not qkv_groups
    assert all(
        not member.endswith(("q_proj", "k_proj", "v_proj", "o_proj"))
        for group in groups
        for member in group.members
    )
    assert any(group.kind == "gate_up_proj" and group.stage == "prefix" for group in groups)
    assert any(group.kind == "gate_up_proj" and group.stage == "flow" for group in groups)


def test_quantvla_prefix_hybrid_quantizes_flow_attention_only() -> None:
    manifest = build_runtime_manifest(
        CompletePi05(), "c" * 64, QuantizationPolicy.QUANTVLA_PREFIX_HYBRID
    )
    groups = build_packed_linear_groups(manifest)
    qkv_groups = [group for group in groups if group.kind == "qkv_proj"]
    assert len(qkv_groups) == 1
    assert qkv_groups[0].stage == "flow"
    assert any(group.kind == "gate_up_proj" and group.stage == "prefix" for group in groups)
    assert any(group.kind == "gate_up_proj" and group.stage == "flow" for group in groups)
