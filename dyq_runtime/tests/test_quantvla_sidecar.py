from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from dyq_runtime.manifest import RuntimeManifest
from dyq_runtime.quantvla_quant_only import (
    QuantVLAQuantOnlyConfig,
    identity_input_transform,
    load_quant_only_transform_sidecar,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_bound_sidecar(
    directory: Path, *, smooth: float = 1.0, calibration_checkpoint: str = "a" * 64
) -> RuntimeManifest:
    directory.mkdir()
    transform = replace(identity_input_transform(8, 4), smooth=torch.full((8,), smooth))
    tensor_name = "transforms.safetensors"
    save_file(
        {
            "group.smooth": transform.smooth,
            "group.rotation_1": transform.rotation_1,
            "group.permutation": transform.permutation,
            "group.rotation_2": transform.rotation_2,
        },
        str(directory / tensor_name),
    )
    manifest = {
        "checkpoint_sha256": calibration_checkpoint,
        "config": QuantVLAQuantOnlyConfig(block_size=4).manifest_payload(),
        "tensor_file": tensor_name,
        "tensor_file_sha256": _sha256(directory / tensor_name),
        "groups": {
            "prefix.down_proj": {
                "tensor_prefix": "group",
                "block_size": 4,
                "transform_sha256": transform.sha256(),
                "selection": {"selected": "smooth_full"},
            }
        },
    }
    manifest_path = directory / "transform_manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    runtime = RuntimeManifest(
        checkpoint_sha256="a" * 64,
        modules=(),
        metadata={
            "quantization_policy": "quantvla_quant_only",
            "transform_manifest_file": manifest_path.name,
            "transform_manifest_sha256": _sha256(manifest_path),
            "transform_tensor_file": tensor_name,
            "transform_tensor_sha256": _sha256(directory / tensor_name),
        },
    )
    runtime.freeze(directory / "runtime_manifest.json")
    return runtime


def test_bound_sidecar_loads_without_changing_transform(tmp_path: Path) -> None:
    directory = tmp_path / "archive"
    _write_bound_sidecar(directory, smooth=2.0)
    transforms, manifest = load_quant_only_transform_sidecar(directory)
    transform, kind = transforms["prefix.down_proj"]
    assert kind == "smooth_full"
    torch.testing.assert_close(transform.smooth, torch.full((8,), 2.0))
    assert manifest["checkpoint_sha256"] == "a" * 64


def test_valid_but_wrong_calibration_sidecar_is_rejected(tmp_path: Path) -> None:
    first, second = tmp_path / "first", tmp_path / "second"
    _write_bound_sidecar(first, smooth=1.0)
    _write_bound_sidecar(second, smooth=2.0)
    # Both are valid calibrations for the same checkpoint, group and shapes.
    load_quant_only_transform_sidecar(second)
    for filename in ("transform_manifest.json", "transforms.safetensors"):
        shutil.copyfile(second / filename, first / filename)
    with pytest.raises(RuntimeError, match="manifest does not match packed archive"):
        load_quant_only_transform_sidecar(first)


def test_bound_sidecar_from_wrong_checkpoint_is_rejected(tmp_path: Path) -> None:
    directory = tmp_path / "archive"
    _write_bound_sidecar(directory, calibration_checkpoint="b" * 64)
    with pytest.raises(RuntimeError, match="checkpoint does not match packed archive"):
        load_quant_only_transform_sidecar(directory)


def test_archive_tensor_binding_is_checked_independently(tmp_path: Path) -> None:
    directory = tmp_path / "archive"
    runtime = _write_bound_sidecar(directory)
    metadata = {**runtime.metadata, "transform_tensor_sha256": "0" * 64}
    (directory / "runtime_manifest.json").unlink()
    replace(runtime, metadata=metadata).freeze(directory / "runtime_manifest.json")
    with pytest.raises(RuntimeError, match="tensor does not match packed archive"):
        load_quant_only_transform_sidecar(directory)


@pytest.mark.parametrize("filename", ["transform_manifest.json", "transforms.safetensors"])
def test_missing_sidecar_is_not_accepted(tmp_path: Path, filename: str) -> None:
    directory = tmp_path / "archive"
    _write_bound_sidecar(directory)
    (directory / filename).unlink()
    with pytest.raises(FileNotFoundError):
        load_quant_only_transform_sidecar(directory)


def test_quant_only_archive_without_bindings_requires_rebuild(tmp_path: Path) -> None:
    directory = tmp_path / "archive"
    runtime = _write_bound_sidecar(directory)
    (directory / "runtime_manifest.json").unlink()
    replace(runtime, metadata={"quantization_policy": "quantvla_quant_only"}).freeze(
        directory / "runtime_manifest.json"
    )
    with pytest.raises(ValueError, match="pack_pi05_quantvla_quant_only.py"):
        load_quant_only_transform_sidecar(directory)
