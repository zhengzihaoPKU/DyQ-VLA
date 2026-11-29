"""Content fingerprints for the pinned PI0.5 safetensors checkpoint.

The pinned OpenPI converter leaves the action expert's language-model output
head randomly initialized. PI0.5 action inference calls ``gemma_expert.model``
and never uses that head. Its values therefore do not identify the converted
policy, although its name, dtype, and shape still identify the checkpoint schema.

This exception is fixed to one exact tensor name; it is not a general-purpose
checkpoint equivalence check. If inference starts using that head, this schema
must be retired. All other tensor bytes and all safetensors metadata participate
in the digest. A matching fingerprint establishes the defined checkpoint content,
not equivalence between different model implementations or inference settings.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import struct

from safetensors import safe_open

from .manifest import RuntimeManifest


PI05_FINGERPRINT_SCHEMA = "dyq-pi05-inference-tensors-v1"
PI05_UNUSED_EXPERT_HEAD = "paligemma_with_expert.gemma_expert.lm_head.weight"
_CHUNK_BYTES = 8 << 20


def validate_archive_checkpoint(
    checkpoint_directory: str | Path, archive_directory: str | Path
) -> str:
    """Require the runtime BF16 weights to match the archive's source file.

    The archive stores only quantized linears. Vision, attention, output layers,
    and runtime BF16 bypasses still use the separately supplied checkpoint.
    Exporters already bind fresh conversions to their exact file digest, so
    runtime startup deliberately does not relax this check using a fingerprint.
    """
    manifest = RuntimeManifest.load(Path(archive_directory) / "runtime_manifest.json")
    checkpoint_file = Path(checkpoint_directory) / "model.safetensors"
    digest = hashlib.sha256()
    with checkpoint_file.open("rb") as source:
        while chunk := source.read(_CHUNK_BYTES):
            digest.update(chunk)
    actual = digest.hexdigest()
    if actual != manifest.checkpoint_sha256:
        raise RuntimeError(
            "Runtime checkpoint SHA-256 does not match the packed archive: "
            f"{actual} != {manifest.checkpoint_sha256}. "
            "Use the checkpoint that produced this archive, or rebuild the archive "
            "from the supplied checkpoint with its matching exporter "
            "(DuQuant: pack_pi05_quantvla_quant_only.py --calibration ...)."
        )
    return actual


def pi05_checkpoint_fingerprint(path: str | Path) -> str:
    """Hash canonical descriptors, metadata, and used tensor bytes without a GPU.

    Tensor/header storage order and JSON whitespace are immaterial. The raw bytes
    of ``PI05_UNUSED_EXPERT_HEAD`` alone are excluded; its descriptor is retained.
    The safetensors reader validates shapes, dtypes, and contiguous byte ranges
    before hashing. Values are read in bounded chunks without creating tensors.
    The checkpoint must remain unchanged while this function is reading it.
    """
    location = Path(path)
    digest = hashlib.sha256()

    def add_record(value: object) -> None:
        encoded = json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
        ).encode("utf-8")
        digest.update(struct.pack("<Q", len(encoded)))
        digest.update(encoded)

    # Opening through safetensors validates the full container, including the
    # excluded head's byte range. No get_tensor call or tensor allocation occurs.
    with safe_open(str(location), framework="numpy") as checkpoint:
        names = sorted(checkpoint.keys())
        metadata = checkpoint.metadata() or {}
        with location.open("rb") as source:
            header_length_bytes = source.read(8)
            if len(header_length_bytes) != 8:
                raise ValueError("truncated safetensors header length")
            header_length = struct.unpack("<Q", header_length_bytes)[0]
            header_bytes = source.read(header_length)
            if len(header_bytes) != header_length:
                raise ValueError("truncated safetensors header")
            header = json.loads(header_bytes)
            data_start = 8 + header_length

            add_record({
                "schema": PI05_FINGERPRINT_SCHEMA,
                "metadata": metadata,
                "tensor_count": len(names),
            })
            for name in names:
                descriptor = header[name]
                start, stop = descriptor["data_offsets"]
                include_values = name != PI05_UNUSED_EXPERT_HEAD
                add_record({
                    "name": name,
                    "dtype": descriptor["dtype"],
                    "shape": descriptor["shape"],
                    "nbytes": stop - start,
                    "values_included": include_values,
                })
                if not include_values:
                    continue
                source.seek(data_start + start)
                remaining = stop - start
                while remaining:
                    chunk = source.read(min(_CHUNK_BYTES, remaining))
                    if not chunk:
                        raise ValueError(f"truncated safetensors tensor: {name}")
                    digest.update(chunk)
                    remaining -= len(chunk)
    return digest.hexdigest()
