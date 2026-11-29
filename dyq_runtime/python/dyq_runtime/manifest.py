from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


SCHEMA_VERSION = 2


@dataclass(frozen=True, slots=True)
class ModuleSpec:
    name: str
    in_features: int
    out_features: int
    quantized: bool
    group: str
    weight_granularity: str = "per_output_channel"
    transform: str = "none"

    def __post_init__(self) -> None:
        if self.group not in {"prefix", "flow", "vision", "other"}:
            raise ValueError(f"unknown module group: {self.group}")
        if self.in_features <= 0 or self.out_features <= 0:
            raise ValueError("linear dimensions must be positive")
        if self.group == "vision" and self.quantized:
            raise ValueError("v1 keeps the vision tower in BF16")


@dataclass(frozen=True, slots=True)
class RuntimeManifest:
    checkpoint_sha256: str
    modules: tuple[ModuleSpec, ...]
    target: str = "sm80"
    supported_activation_bits: tuple[int, ...] = (2, 4, 8, 16)
    weight_bits: int = 4
    single_weight_copy: bool = True
    schema_version: int = SCHEMA_VERSION
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.target != "sm80":
            raise ValueError("v1 runtime target is frozen to sm80")
        if self.weight_bits != 4 or not self.single_weight_copy:
            raise ValueError("v1 requires one resident W4 weight copy")
        supported = tuple(self.supported_activation_bits)
        if supported not in {(4, 8, 16), (2, 4, 8, 16)}:
            raise ValueError(
                "runtime activation set must be legacy A4/A8/A16 or "
                "A2/A4/A8/A16"
            )
        if self.schema_version not in (1, 2):
            raise ValueError(f"unsupported runtime manifest schema {self.schema_version}")
        names = [module.name for module in self.modules]
        if len(names) != len(set(names)):
            raise ValueError("module names must be unique")

    def payload(self) -> dict[str, Any]:
        value = asdict(self)
        value["modules"] = [asdict(module) for module in self.modules]
        value["supported_activation_bits"] = list(self.supported_activation_bits)
        return value

    @property
    def sha256(self) -> str:
        encoded = json.dumps(self.payload(), sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(encoded).hexdigest()

    def freeze(self, path: str | Path) -> Path:
        destination = Path(path)
        if destination.exists():
            raise FileExistsError(f"refusing to overwrite frozen manifest: {destination}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        document = {"manifest_sha256": self.sha256, **self.payload()}
        descriptor, temporary = tempfile.mkstemp(prefix=f".{destination.name}.", dir=destination.parent)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                json.dump(document, handle, indent=2, sort_keys=True)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, destination)
        except BaseException:
            Path(temporary).unlink(missing_ok=True)
            raise
        return destination

    @classmethod
    def load(cls, path: str | Path) -> "RuntimeManifest":
        document = json.loads(Path(path).read_text(encoding="utf-8"))
        expected = document.pop("manifest_sha256")
        document["modules"] = tuple(ModuleSpec(**value) for value in document["modules"])
        document["supported_activation_bits"] = tuple(document["supported_activation_bits"])
        manifest = cls(**document)
        if manifest.sha256 != expected:
            raise ValueError("runtime manifest SHA-256 mismatch")
        return manifest
