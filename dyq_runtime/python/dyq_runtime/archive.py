from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

import torch

from .manifest import RuntimeManifest
from .quantization import PackedW4


ALIGNMENT = 256


def _align(offset: int, alignment: int = ALIGNMENT) -> int:
    return (offset + alignment - 1) // alignment * alignment


@dataclass(frozen=True, slots=True)
class BufferRecord:
    offset: int
    nbytes: int
    dtype: str
    shape: tuple[int, ...]

    def payload(self) -> dict[str, object]:
        return {
            "offset": self.offset,
            "nbytes": self.nbytes,
            "dtype": self.dtype,
            "shape": list(self.shape),
        }


@dataclass(frozen=True, slots=True)
class PackedModuleView:
    weight: torch.Tensor
    scale: torch.Tensor
    logical_n: int
    logical_k: int
    layout: str


@dataclass(frozen=True, slots=True)
class LoadedPackedArchive:
    """One resident byte allocation with typed zero-copy module views."""

    storage: torch.Tensor
    modules: Mapping[str, PackedModuleView]
    binary_sha256: str
    runtime_manifest_sha256: str

    @property
    def weight_copy_count(self) -> int:
        return 1


def _tensor_bytes(tensor: torch.Tensor) -> bytes:
    value = tensor.detach().cpu().contiguous()
    return value.view(torch.uint8).numpy().tobytes()


class PackedArchiveWriter:
    """Atomically write one canonical W4 allocation and its scale metadata."""

    def __init__(self, runtime_manifest: RuntimeManifest) -> None:
        self.runtime_manifest = runtime_manifest

    def write(
        self,
        directory: str | Path,
        weights: Mapping[str, PackedW4],
    ) -> tuple[Path, Path]:
        destination = Path(directory)
        binary_path = destination / "model.w4pack"
        index_path = destination / "model.w4pack.json"
        if binary_path.exists() or index_path.exists():
            raise FileExistsError(f"refusing to overwrite packed model in {destination}")
        packed_groups = self.runtime_manifest.metadata.get("packed_linear_groups")
        expected = (
            {str(group["name"]) for group in packed_groups}
            if isinstance(packed_groups, list)
            else {module.name for module in self.runtime_manifest.modules if module.quantized}
        )
        actual = set(weights)
        if expected != actual:
            missing = sorted(expected - actual)
            extra = sorted(actual - expected)
            raise ValueError(f"packed module mismatch: missing={missing}, extra={extra}")
        destination.mkdir(parents=True, exist_ok=True)
        file_descriptor, temporary_name = tempfile.mkstemp(prefix=".model.w4pack.", dir=destination)
        records: dict[str, dict[str, object]] = {}
        digest = hashlib.sha256()
        offset = 0
        try:
            with os.fdopen(file_descriptor, "wb") as handle:
                for name in sorted(weights):
                    packed = weights[name]
                    module_records: dict[str, object] = {
                        "logical_n": packed.logical_n,
                        "logical_k": packed.logical_k,
                        "layout": "signed_int4_column_major_b",
                    }
                    # Preserve the frozen scale dtype.  Production exact-QDQ
                    # archives use FP32 because rounding the per-channel scale
                    # to FP16 is itself a different quantizer and its tiny
                    # layerwise error is amplified by the 18-layer prefix.
                    # Legacy FP16 archives remain readable.
                    for kind, tensor in (("weight", packed.data), ("scale", packed.scale)):
                        aligned = _align(offset)
                        padding = b"\0" * (aligned - offset)
                        handle.write(padding)
                        digest.update(padding)
                        offset = aligned
                        payload = _tensor_bytes(tensor)
                        handle.write(payload)
                        digest.update(payload)
                        module_records[kind] = BufferRecord(
                            offset=offset,
                            nbytes=len(payload),
                            dtype=str(tensor.dtype).removeprefix("torch."),
                            shape=tuple(tensor.shape),
                        ).payload()
                        offset += len(payload)
                    records[name] = module_records
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_name, binary_path)
        except BaseException:
            Path(temporary_name).unlink(missing_ok=True)
            raise
        index_document = {
            "schema_version": 1,
            "immutable": True,
            "runtime_manifest_sha256": self.runtime_manifest.sha256,
            "weight_copy_count": 1,
            "alignment_bytes": ALIGNMENT,
            "binary_nbytes": offset,
            "binary_sha256": digest.hexdigest(),
            "modules": records,
        }
        index_descriptor, index_temporary = tempfile.mkstemp(prefix=".model.w4pack.json.", dir=destination)
        try:
            with os.fdopen(index_descriptor, "w", encoding="utf-8") as handle:
                json.dump(index_document, handle, indent=2, sort_keys=True)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(index_temporary, index_path)
        except BaseException:
            Path(index_temporary).unlink(missing_ok=True)
            binary_path.unlink(missing_ok=True)
            raise
        return binary_path, index_path


def validate_archive(directory: str | Path) -> dict[str, object]:
    location = Path(directory)
    index = json.loads((location / "model.w4pack.json").read_text(encoding="utf-8"))
    if index["weight_copy_count"] != 1:
        raise ValueError("archive violates the single W4 copy contract")
    binary = location / "model.w4pack"
    if binary.stat().st_size != index["binary_nbytes"]:
        raise ValueError("packed model size mismatch")
    digest = hashlib.sha256()
    with binary.open("rb") as handle:
        while chunk := handle.read(8 << 20):
            digest.update(chunk)
    if digest.hexdigest() != index["binary_sha256"]:
        raise ValueError("packed model SHA-256 mismatch")
    for module in index["modules"].values():
        for kind in ("weight", "scale"):
            if module[kind]["offset"] % ALIGNMENT:
                raise ValueError(f"unaligned {kind} buffer")
    return index


def load_archive(
    directory: str | Path,
    *,
    device: str | torch.device = "cpu",
) -> LoadedPackedArchive:
    """Load an immutable pack into exactly one resident tensor allocation.

    Weight and scale tensors are views into `storage`; no per-module device
    allocations or runtime repacking are performed.
    """

    location = Path(directory)
    index = validate_archive(location)
    binary = bytearray((location / "model.w4pack").read_bytes())
    host = torch.frombuffer(binary, dtype=torch.uint8).clone()
    target = torch.device(device)
    storage = host if target.type == "cpu" else host.to(target)
    modules: dict[str, PackedModuleView] = {}
    for name, module in index["modules"].items():
        weight_record = module["weight"]
        scale_record = module["scale"]
        scale_dtype = str(scale_record["dtype"])
        if weight_record["dtype"] != "uint8" or scale_dtype not in {"float16", "float32"}:
            raise ValueError(f"unsupported packed dtypes for {name}")
        weight_begin = int(weight_record["offset"])
        weight_end = weight_begin + int(weight_record["nbytes"])
        scale_begin = int(scale_record["offset"])
        scale_end = scale_begin + int(scale_record["nbytes"])
        weight = storage[weight_begin:weight_end].view(
            tuple(int(value) for value in weight_record["shape"])
        )
        scale = storage[scale_begin:scale_end].view(
            torch.float16 if scale_dtype == "float16" else torch.float32
        ).view(
            tuple(int(value) for value in scale_record["shape"])
        )
        modules[name] = PackedModuleView(
            weight=weight,
            scale=scale,
            logical_n=int(module["logical_n"]),
            logical_k=int(module["logical_k"]),
            layout=str(module["layout"]),
        )
    return LoadedPackedArchive(
        storage=storage,
        modules=MappingProxyType(modules),
        binary_sha256=str(index["binary_sha256"]),
        runtime_manifest_sha256=str(index["runtime_manifest_sha256"]),
    )
