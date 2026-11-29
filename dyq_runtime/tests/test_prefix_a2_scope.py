from __future__ import annotations

import pytest

from dyq_runtime.torch_adapter import (
    _a2_runtime_eligible,
    _layer_index,
    parse_flow_a2_layers,
    parse_prefix_a2_layers,
    parse_prefix_a4_layers,
)


def test_parse_prefix_a2_layers_supports_frozen_scopes() -> None:
    assert parse_prefix_a2_layers("all") is None
    assert parse_prefix_a2_layers("none") == ()
    assert parse_prefix_a2_layers("") == ()
    assert parse_prefix_a2_layers("7,2,7,17") == (2, 7, 17)


def test_parse_prefix_a2_layers_rejects_out_of_range() -> None:
    with pytest.raises(ValueError):
        parse_prefix_a2_layers("18")
    with pytest.raises(ValueError):
        parse_prefix_a2_layers("-1")


def test_parse_prefix_a4_layers_supports_frozen_scopes() -> None:
    assert parse_prefix_a4_layers("all") is None
    assert parse_prefix_a4_layers("none") == ()
    assert parse_prefix_a4_layers("") == ()
    assert parse_prefix_a4_layers("11,0,11,17") == (0, 11, 17)


def test_parse_prefix_a4_layers_rejects_out_of_range() -> None:
    with pytest.raises(ValueError):
        parse_prefix_a4_layers("18")
    with pytest.raises(ValueError):
        parse_prefix_a4_layers("-1")


def test_layer_index_is_strict_and_stage_agnostic() -> None:
    name = "paligemma_with_expert.paligemma.language_model.layers.12.mlp.gate_proj"
    assert _layer_index(name, stage="Prefix") == 12
    with pytest.raises(ValueError):
        _layer_index("model.mlp.gate_proj", stage="Prefix")


def test_a2_scope_changes_only_selected_prefix_gate_up_layers() -> None:
    name = "paligemma.language_model.layers.7.mlp.gate_proj"
    assert _a2_runtime_eligible("prefix", "gate_up_proj", name, None, ())
    assert _a2_runtime_eligible("prefix", "gate_up_proj", name, {2, 7}, ())
    assert not _a2_runtime_eligible(
        "prefix", "gate_up_proj", name, {2, 8}, None
    )
    assert not _a2_runtime_eligible("prefix", "qkv_proj", name, {7}, None)
    assert not _a2_runtime_eligible("flow", "gate_up_proj", name, None, ())


def test_parse_flow_a2_layers_is_opt_in_and_frozen() -> None:
    assert parse_flow_a2_layers("none") == ()
    assert parse_flow_a2_layers("all") is None
    assert parse_flow_a2_layers("17,2,17") == (2, 17)
    with pytest.raises(ValueError):
        parse_flow_a2_layers("18")


def test_a2_flow_scope_is_independent_from_prefix_scope() -> None:
    name = "gemma_expert.model.layers.5.mlp.gate_proj"
    assert _a2_runtime_eligible("flow", "gate_up_proj", name, (), {5})
    assert not _a2_runtime_eligible("flow", "gate_up_proj", name, None, {4})
