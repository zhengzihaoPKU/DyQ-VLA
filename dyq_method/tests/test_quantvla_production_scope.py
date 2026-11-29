from __future__ import annotations

import json
from pathlib import Path

from analysis2.quantvla_flow_bypass_layer_scan import PRODUCTION_BYPASS
from dyq_runtime.torch_adapter import (
    parse_flow_a2_layers,
    parse_prefix_a2_layers,
)


SCOPE = Path(__file__).parent / "fixtures" / "legacy_a2_scope_v1.json"


def test_frozen_quantvla_scope_restores_original_accelerated_a2() -> None:
    payload = json.loads(SCOPE.read_text(encoding="utf-8"))

    assert payload["a2"]["prefix_layers"] == list(range(18))
    assert payload["a2"]["flow_layers"] == []
    assert payload["a2"]["flow_iterations"] == []
    assert tuple(payload["flow_weight_scope"]["bf16_bypass_layers"]) == (
        PRODUCTION_BYPASS
    )
    assert payload["flow_weight_scope"]["promoted_w4_layers"] == []
    assert parse_prefix_a2_layers("all") is None
    assert parse_flow_a2_layers("none") == ()
    assert not any(plan.endswith("F2") for plan in payload["executable_plans"])
