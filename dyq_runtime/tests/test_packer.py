from __future__ import annotations

import json

import pytest
import torch

from dyq_runtime import (
    QuantizationPolicy,
    load_archive,
    pack_model_linears,
    quantize_weight_w4,
    quantize_weight_w4_mse,
    validate_archive,
)


class TinyPi05(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.vision_tower = torch.nn.ModuleDict({"encoder": torch.nn.Linear(8, 8)})
        self.paligemma = torch.nn.Module()
        self.paligemma.model = torch.nn.Module()
        self.paligemma.model.language_model = torch.nn.ModuleDict(
            {"q_proj": torch.nn.Linear(8, 8, bias=False), "down_proj": torch.nn.Linear(16, 8, bias=False)}
        )
        self.gemma_expert = torch.nn.Module()
        self.gemma_expert.model = torch.nn.ModuleDict(
            {"q_proj": torch.nn.Linear(8, 8, bias=False), "gate_proj": torch.nn.Linear(8, 16, bias=False)}
        )


def test_packer_publishes_one_immutable_w4_archive(tmp_path) -> None:
    model = TinyPi05()
    destination = tmp_path / "packed"
    report = pack_model_linears(model, "a" * 64, destination)
    index = validate_archive(destination)
    assert report.quantized_module_count == 4
    assert report.packed_matrix_count == 4
    assert report.weight_copy_count == 1
    assert report.packed_weight_bytes * 2 == report.logical_weight_values
    assert index["weight_copy_count"] == 1
    assert json.loads((destination / "pack_report.json").read_text())["immutable"]
    with pytest.raises(FileExistsError, match="overwrite"):
        pack_model_linears(model, "a" * 64, destination)


def test_packer_copies_audited_sidecar(tmp_path) -> None:
    model = TinyPi05()
    source = tmp_path / "source.bin"
    source.write_bytes(b"quant-only")
    destination = tmp_path / "packed-sidecar"
    pack_model_linears(
        model,
        "e" * 64,
        destination,
        sidecar_files={"transform.bin": source},
    )
    assert (destination / "transform.bin").read_bytes() == b"quant-only"


def test_quantvla_override_is_folded_offline(tmp_path) -> None:
    model = TinyPi05()
    name = "paligemma.model.language_model.down_proj"
    override = torch.full_like(model.paligemma.model.language_model["down_proj"].weight, 0.25)
    report = pack_model_linears(
        model,
        "b" * 64,
        tmp_path / "packed",
        policy=QuantizationPolicy.QUANTVLA_COMPAT,
        weight_overrides={name: override},
        metadata={"offline_transform": "test_materialized"},
    )
    assert report.quantized_module_count == 2
    assert name in report.module_weight_sha256


def test_quantvla_quant_only_pack_uses_mse_weight_scales(tmp_path) -> None:
    model = TinyPi05()
    destination = tmp_path / "packed-quant-only"
    pack_model_linears(
        model,
        "f" * 64,
        destination,
        policy=QuantizationPolicy.QUANTVLA_QUANT_ONLY,
    )
    name = "paligemma.model.language_model.down_proj"
    expected = quantize_weight_w4_mse(
        model.get_submodule(name).weight.detach().float(), scale_dtype=torch.float32
    )
    actual = load_archive(destination).modules[name]
    assert torch.equal(actual.weight, expected.data)
    assert torch.equal(actual.scale, expected.scale)


def test_packer_rejects_runtime_or_bypass_override(tmp_path) -> None:
    model = TinyPi05()
    with pytest.raises(ValueError, match="non-quantized"):
        pack_model_linears(
            model,
            "c" * 64,
            tmp_path / "packed",
            weight_overrides={"vision_tower.encoder": model.vision_tower["encoder"].weight},
        )


class FusiblePi05(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.paligemma = torch.nn.Module()
        self.paligemma.model = torch.nn.Module()
        self.paligemma.model.language_model = torch.nn.Module()
        self.paligemma.model.language_model.layer = torch.nn.Module()
        layer = self.paligemma.model.language_model.layer
        layer.self_attn = torch.nn.ModuleDict(
            {
                "q_proj": torch.nn.Linear(8, 16, bias=False),
                "k_proj": torch.nn.Linear(8, 4, bias=False),
                "v_proj": torch.nn.Linear(8, 4, bias=False),
                "o_proj": torch.nn.Linear(16, 8, bias=False),
            }
        )
        layer.mlp = torch.nn.ModuleDict(
            {
                "gate_proj": torch.nn.Linear(8, 16, bias=False),
                "up_proj": torch.nn.Linear(8, 16, bias=False),
                "down_proj": torch.nn.Linear(16, 8, bias=False),
            }
        )


def test_packer_fuses_qkv_and_gate_up_without_weight_duplication(tmp_path) -> None:
    model = FusiblePi05()
    destination = tmp_path / "packed"
    report = pack_model_linears(model, "d" * 64, destination)
    index = validate_archive(destination)
    assert report.quantized_module_count == 7
    assert report.packed_matrix_count == 4
    groups = json.loads((destination / "runtime_manifest.json").read_text())[
        "metadata"
    ]["packed_linear_groups"]
    by_kind = {group["kind"]: group for group in groups}
    assert by_kind["qkv_proj"]["output_splits"] == [16, 4, 4]
    assert by_kind["gate_up_proj"]["output_splits"] == [16, 16]
    assert by_kind["gate_up_proj"]["channel_layout"] == "gate_up_interleaved_v1"
    gate_up_record = by_kind["gate_up_proj"]
    gate_weight = model.get_submodule(gate_up_record["members"][0]).weight.detach()
    up_weight = model.get_submodule(gate_up_record["members"][1]).weight.detach()
    expected = quantize_weight_w4(
        torch.stack((gate_weight, up_weight), dim=1).reshape(32, 8).float(),
        scale_dtype=torch.float32,
    )
    actual = load_archive(destination).modules[gate_up_record["name"]]
    assert torch.equal(actual.weight, expected.data)
    assert torch.equal(actual.scale, expected.scale)
    assert set(index["modules"]) == {group["name"] for group in groups}
    assert report.packed_weight_bytes * 2 == report.logical_weight_values
