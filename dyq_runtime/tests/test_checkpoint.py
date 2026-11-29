import hashlib
import json
from pathlib import Path
import struct

import pytest
from safetensors import SafetensorError

from dyq_runtime.checkpoint import (
    PI05_UNUSED_EXPERT_HEAD,
    pi05_checkpoint_fingerprint,
    validate_archive_checkpoint,
)
from dyq_runtime.manifest import RuntimeManifest


def _write_checkpoint(
    path: Path,
    *,
    used_value: float = 1.0,
    head_value: float = 2.0,
    head_shape: tuple[int, ...] = (2, 2),
    head_dtype: str = "F32",
    used_name: str = "action_out_proj.weight",
    reverse_order: bool = False,
    metadata: dict[str, str] | None = None,
) -> Path:
    # Construct real safetensors containers with independently controllable
    # header and data ordering, rather than relying on a writer that sorts keys.
    head_format = "f" if head_dtype == "F32" else "d"
    tensors = [
        (used_name, "F32", [2], struct.pack("<2f", used_value, 0.5)),
        (PI05_UNUSED_EXPERT_HEAD, head_dtype, list(head_shape),
         struct.pack("<4" + head_format, *([head_value] * 4))),
    ]
    if reverse_order:
        tensors.reverse()
    header: dict[str, object] = {"__metadata__": metadata or {"format": "pt", "source": "test"}}
    data = bytearray()
    for name, dtype, shape, values in tensors:
        header[name] = {
            "dtype": dtype, "shape": shape,
            "data_offsets": [len(data), len(data) + len(values)],
        }
        data.extend(values)
    encoded = json.dumps(header, indent=2 if reverse_order else None).encode()
    encoded += b" " * (-len(encoded) % 8)
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + data)
    return path


def test_fingerprint_detects_changed_used_tensor(tmp_path: Path) -> None:
    first = _write_checkpoint(tmp_path / "first.safetensors")
    second = _write_checkpoint(tmp_path / "second.safetensors", used_value=1.5)
    assert pi05_checkpoint_fingerprint(first) != pi05_checkpoint_fingerprint(second)


def test_fingerprint_ignores_only_unused_expert_head_values(tmp_path: Path) -> None:
    first = _write_checkpoint(tmp_path / "first.safetensors")
    second = _write_checkpoint(tmp_path / "second.safetensors", head_value=-12.0)
    assert first.read_bytes() != second.read_bytes()
    assert pi05_checkpoint_fingerprint(first) == pi05_checkpoint_fingerprint(second)


@pytest.mark.parametrize("change", [
    {"head_shape": (4, 1)},
    {"head_dtype": "F64"},
    {"used_name": "another.weight"},
])
def test_fingerprint_retains_all_tensor_descriptors(tmp_path: Path, change: dict) -> None:
    first = _write_checkpoint(tmp_path / "first.safetensors")
    second = _write_checkpoint(tmp_path / "second.safetensors", **change)
    assert pi05_checkpoint_fingerprint(first) != pi05_checkpoint_fingerprint(second)


def test_fingerprint_is_independent_of_storage_and_header_order(tmp_path: Path) -> None:
    first = _write_checkpoint(tmp_path / "first.safetensors")
    second = _write_checkpoint(
        tmp_path / "second.safetensors", reverse_order=True,
        metadata={"source": "test", "format": "pt"},
    )
    assert first.read_bytes() != second.read_bytes()
    assert pi05_checkpoint_fingerprint(first) == pi05_checkpoint_fingerprint(second)
    assert pi05_checkpoint_fingerprint(first) == pi05_checkpoint_fingerprint(first)


def test_fingerprint_includes_metadata_mapping(tmp_path: Path) -> None:
    first = _write_checkpoint(tmp_path / "first.safetensors")
    second = _write_checkpoint(
        tmp_path / "second.safetensors", metadata={"format": "pt", "source": "different"}
    )
    assert pi05_checkpoint_fingerprint(first) != pi05_checkpoint_fingerprint(second)


def test_fingerprint_rejects_truncated_unused_head(tmp_path: Path) -> None:
    checkpoint = _write_checkpoint(tmp_path / "truncated.safetensors")
    checkpoint.write_bytes(checkpoint.read_bytes()[:-1])
    with pytest.raises((SafetensorError, ValueError)):
        pi05_checkpoint_fingerprint(checkpoint)


def _write_runtime_checkpoint_binding(tmp_path: Path) -> tuple[Path, Path, str]:
    checkpoint_directory = tmp_path / "checkpoint"
    checkpoint_directory.mkdir()
    checkpoint_file = _write_checkpoint(checkpoint_directory / "model.safetensors")
    digest = hashlib.sha256(checkpoint_file.read_bytes()).hexdigest()
    archive_directory = tmp_path / "archive"
    RuntimeManifest(checkpoint_sha256=digest, modules=()).freeze(
        archive_directory / "runtime_manifest.json"
    )
    return checkpoint_directory, archive_directory, digest


def test_runtime_checkpoint_binding_accepts_exact_source_file(tmp_path: Path) -> None:
    checkpoint, archive, digest = _write_runtime_checkpoint_binding(tmp_path)
    assert validate_archive_checkpoint(checkpoint, archive) == digest


@pytest.mark.parametrize("change", [{"used_value": 1.5}, {"head_value": -12.0}])
def test_runtime_checkpoint_binding_requires_exact_file_even_for_unused_head(
    tmp_path: Path, change: dict
) -> None:
    checkpoint, archive, _ = _write_runtime_checkpoint_binding(tmp_path)
    _write_checkpoint(checkpoint / "model.safetensors", **change)
    with pytest.raises(RuntimeError, match="rebuild the archive"):
        validate_archive_checkpoint(checkpoint, archive)


@pytest.mark.parametrize("missing", ["checkpoint", "manifest"])
def test_runtime_checkpoint_binding_rejects_missing_input(
    tmp_path: Path, missing: str
) -> None:
    checkpoint, archive, _ = _write_runtime_checkpoint_binding(tmp_path)
    path = (
        checkpoint / "model.safetensors"
        if missing == "checkpoint"
        else archive / "runtime_manifest.json"
    )
    path.unlink()
    with pytest.raises(FileNotFoundError):
        validate_archive_checkpoint(checkpoint, archive)
