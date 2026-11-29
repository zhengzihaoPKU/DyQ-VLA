import json

import pytest

from dyq_runtime import ModuleSpec, RuntimeManifest


def _manifest() -> RuntimeManifest:
    return RuntimeManifest(
        checkpoint_sha256="a" * 64,
        modules=(
            ModuleSpec("vision.encoder", 1152, 4304, False, "vision"),
            ModuleSpec("paligemma.q_proj", 2048, 2048, True, "prefix"),
            ModuleSpec("expert.gate_proj", 1024, 4096, True, "flow"),
        ),
        metadata={"weight_layout": "shared_w4_v1"},
    )


def test_manifest_round_trip_and_integrity(tmp_path) -> None:
    path = tmp_path / "runtime_manifest.json"
    original = _manifest()
    original.freeze(path)
    restored = RuntimeManifest.load(path)
    assert restored == original
    document = json.loads(path.read_text())
    document["target"] = "sm90"
    path.write_text(json.dumps(document))
    with pytest.raises((ValueError, TypeError)):
        RuntimeManifest.load(path)


def test_manifest_is_not_overwritten(tmp_path) -> None:
    path = tmp_path / "runtime_manifest.json"
    manifest = _manifest()
    manifest.freeze(path)
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        manifest.freeze(path)
    assert path.read_bytes() == before


def test_vision_quantization_is_rejected() -> None:
    with pytest.raises(ValueError, match="vision tower"):
        ModuleSpec("vision.encoder", 8, 8, True, "vision")
