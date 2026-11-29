import pytest

from dyq_runtime import ActBits, PrecisionPlan


def test_all_graph_pairs_are_explicit() -> None:
    pairs = {
        PrecisionPlan(prefix, flow).graph_pair
        for prefix in ActBits
        for flow in ActBits
    }
    assert len(pairs) == 16
    assert ("prefix_A2", "flow_A2") in pairs
    assert ("prefix_A4", "flow_A16") in pairs


def test_unknown_precision_is_rejected_from_production_plan() -> None:
    with pytest.raises(ValueError, match="2, 4, 8, 16"):
        PrecisionPlan(3, ActBits.A4)
