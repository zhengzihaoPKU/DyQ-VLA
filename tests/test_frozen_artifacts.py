import hashlib
import json
from pathlib import Path

import pytest

from runtime import frozen_artifacts as frozen
from tools.pack_weights import command


@pytest.fixture
def archive(tmp_path, monkeypatch):
    calibration = json.loads((frozen.CALIBRATION / "transform_manifest.json").read_text())
    # A fresh checkpoint conversion may change only the unused head. The
    # exporter rebinds provenance while retaining the frozen transform payload.
    calibration["checkpoint_sha256"] = "a" * 64
    (tmp_path / "transform_manifest.json").write_text(json.dumps(calibration))
    tensor = calibration["tensor_file"]
    (tmp_path / tensor).symlink_to(frozen.CALIBRATION / tensor)
    payload = b"small stand-in for the frozen packed weight payload"
    (tmp_path / "model.w4pack").write_bytes(payload)
    monkeypatch.setattr(frozen, "WEIGHT_SHA256", hashlib.sha256(payload).hexdigest())
    manifest = {
        "checkpoint_sha256": "a" * 64,
        "metadata": {
            "quantization_policy": "quantvla_quant_only",
            "quantization_method": "quantvla_quant_only_duquant",
            "quantization_scope_semantics": "mlp_w4_attention_bf16_both_prefix_and_flow",
            "block_size": 32,
            "weight_scale_constraint": "power_of_two",
            "activation_scale_constraint": "nearest_power_of_two",
            "transform_tensor_sha256": frozen.TRANSFORM_SHA256,
        },
    }
    (tmp_path / "runtime_manifest.json").write_text(json.dumps(manifest))
    return tmp_path


def test_same_frozen_payload_accepts_new_checkpoint_provenance(archive):
    result = frozen.verify_archive(archive)
    assert result["checkpoint_sha256"] == "a" * 64
    assert result["groups"] == 72
    assert result["block_size"] == 32


@pytest.mark.parametrize("field,value", [
    ("block_size", 64),
    ("weight_scale_constraint", "none"),
    ("activation_scale_constraint", "none"),
    ("quantization_policy", "rtn_all"),
    ("quantization_scope_semantics", "all_linears"),
])
def test_rejects_incompatible_quantization_recipe(archive, field, value):
    path = archive / "runtime_manifest.json"
    manifest = json.loads(path.read_text())
    manifest["metadata"][field] = value
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match=field):
        frozen.verify_archive(archive)


def test_modified_weight_payload_is_rejected(archive):
    with (archive / "model.w4pack").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="Packed W4 SHA-256"):
        frozen.verify_archive(archive)


def test_recalibrated_group_choices_are_rejected(archive):
    path = archive / "transform_manifest.json"
    manifest = json.loads(path.read_text())
    group = next(iter(manifest["groups"].values()))
    group["selection"]["selected"] = "different_calibration"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Frozen transform selections"):
        frozen.verify_archive(archive)


def test_public_pack_recipe_cannot_fall_back_to_rtn_or_nonpow2():
    args = command(Path("checkpoint"), Path("output"))
    assert Path(args[1]).name == "pack_pi05_quantvla_quant_only.py"
    assert args[args.index("--calibration") + 1] == str(frozen.CALIBRATION)
    assert "--power-of-two-scales" in args
    assert args[args.index("--quantized-stage") + 1] == "both"
    assert "--flow-bf16-layers" not in args


def test_checked_in_calibration_is_the_frozen_production_payload():
    result = frozen.verify_calibration()
    assert result["transform_sha256"] == "37561a7310a2571bb71f41bf2ba1c0a31fb95e07b65725d4c1a094ce642a9a8c"
    assert result["groups"] == 72
