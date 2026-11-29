import json

import pytest
import torch

from dyq_runtime import (
    ModuleSpec,
    PackedArchiveWriter,
    RuntimeManifest,
    load_archive,
    quantize_weight_w4,
    validate_archive,
)


def _runtime_manifest() -> RuntimeManifest:
    return RuntimeManifest(
        checkpoint_sha256="b" * 64,
        modules=(
            ModuleSpec("prefix.q_proj", 33, 17, True, "prefix"),
            ModuleSpec("flow.gate_proj", 64, 32, True, "flow"),
            ModuleSpec("vision.encoder", 8, 8, False, "vision"),
        ),
    )


def test_archive_has_one_aligned_weight_copy(tmp_path) -> None:
    manifest = _runtime_manifest()
    weights = {
        "prefix.q_proj": quantize_weight_w4(torch.randn(17, 33)),
        "flow.gate_proj": quantize_weight_w4(torch.randn(32, 64)),
    }
    binary, index_path = PackedArchiveWriter(manifest).write(tmp_path, weights)
    assert binary.exists() and index_path.exists()
    index = validate_archive(tmp_path)
    assert index["weight_copy_count"] == 1
    assert set(index["modules"]) == set(weights)
    for module in index["modules"].values():
        assert module["weight"]["offset"] % 256 == 0
        assert module["scale"]["offset"] % 256 == 0


def test_archive_refuses_overwrite_and_module_mismatch(tmp_path) -> None:
    manifest = _runtime_manifest()
    writer = PackedArchiveWriter(manifest)
    weights = {
        "prefix.q_proj": quantize_weight_w4(torch.randn(17, 33)),
        "flow.gate_proj": quantize_weight_w4(torch.randn(32, 64)),
    }
    writer.write(tmp_path, weights)
    before = (tmp_path / "model.w4pack").read_bytes()
    with pytest.raises(FileExistsError):
        writer.write(tmp_path, weights)
    assert (tmp_path / "model.w4pack").read_bytes() == before

    other = tmp_path / "other"
    with pytest.raises(ValueError, match="module mismatch"):
        writer.write(other, {"prefix.q_proj": weights["prefix.q_proj"]})


def test_archive_detects_corruption(tmp_path) -> None:
    manifest = RuntimeManifest(
        checkpoint_sha256="c" * 64,
        modules=(ModuleSpec("prefix.q_proj", 32, 16, True, "prefix"),),
    )
    PackedArchiveWriter(manifest).write(
        tmp_path, {"prefix.q_proj": quantize_weight_w4(torch.randn(16, 32))}
    )
    binary = tmp_path / "model.w4pack"
    damaged = bytearray(binary.read_bytes())
    damaged[-1] ^= 1
    binary.write_bytes(damaged)
    with pytest.raises(ValueError, match="SHA-256"):
        validate_archive(tmp_path)


def test_archive_loader_uses_one_storage_with_zero_copy_views(tmp_path) -> None:
    manifest = _runtime_manifest()
    weights = {
        "prefix.q_proj": quantize_weight_w4(torch.randn(17, 33)),
        "flow.gate_proj": quantize_weight_w4(torch.randn(32, 64)),
    }
    PackedArchiveWriter(manifest).write(tmp_path, weights)
    index = validate_archive(tmp_path)
    loaded = load_archive(tmp_path)
    assert loaded.weight_copy_count == 1
    assert loaded.storage.dtype == torch.uint8
    assert set(loaded.modules) == set(weights)
    base = loaded.storage.data_ptr()
    for name, view in loaded.modules.items():
        record = index["modules"][name]
        assert view.weight.data_ptr() == base + record["weight"]["offset"]
        assert view.scale.data_ptr() == base + record["scale"]["offset"]
        assert view.weight.untyped_storage().data_ptr() == base
        assert view.scale.untyped_storage().data_ptr() == base
        assert torch.equal(view.weight, weights[name].data)
        assert torch.equal(view.scale, weights[name].scale.half())


def test_archive_preserves_fp32_scale_metadata(tmp_path) -> None:
    manifest = _runtime_manifest()
    weights = {
        "prefix.q_proj": quantize_weight_w4(
            torch.randn(17, 33), scale_dtype=torch.float32
        ),
        "flow.gate_proj": quantize_weight_w4(
            torch.randn(32, 64), scale_dtype=torch.float32
        ),
    }
    PackedArchiveWriter(manifest).write(tmp_path, weights)
    index = validate_archive(tmp_path)
    loaded = load_archive(tmp_path)
    for name, expected in weights.items():
        assert index["modules"][name]["scale"]["dtype"] == "float32"
        assert loaded.modules[name].scale.dtype == torch.float32
        assert torch.equal(loaded.modules[name].scale, expected.scale)
