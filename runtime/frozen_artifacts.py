"""Validate the frozen production artifacts without loading a model or GPU."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CALIBRATION = ROOT / "config/quantization/pi05_libero_duquant"
WEIGHT_SHA256 = "8345ea3ee180455364be9069a309c35a38e7111a35718eed7b9fb0523565c878"
TRANSFORM_SHA256 = "37561a7310a2571bb71f41bf2ba1c0a31fb95e07b65725d4c1a094ce642a9a8c"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_equal(actual: object, expected: object, description: str) -> None:
    if actual != expected:
        raise ValueError(
            f"{description} differs from the validated production configuration: "
            f"expected {expected!r}, got {actual!r}. "
            "Reconstruct the frozen archive with tools/pack_weights.py."
        )


def verify_calibration(directory: str | Path = CALIBRATION) -> dict[str, object]:
    directory = Path(directory)
    reference = json.loads((CALIBRATION / "transform_manifest.json").read_text())
    manifest = json.loads((directory / "transform_manifest.json").read_text())
    _require_equal(manifest["config"]["block_size"], 32, "DuQuant block size")
    _require_equal(manifest["config"], reference["config"], "DuQuant configuration")
    _require_equal(manifest["groups"], reference["groups"], "Frozen transform selections")
    _require_equal(manifest["tensor_file"], "quantvla_quant_only.transforms.safetensors", "Transform filename")
    actual = sha256_file(directory / manifest["tensor_file"])
    _require_equal(actual, TRANSFORM_SHA256, "Transform tensor SHA-256")
    _require_equal(manifest["tensor_file_sha256"], actual, "Transform manifest binding")
    return {"block_size": 32, "transform_sha256": actual, "groups": len(manifest["groups"])}


def verify_archive(directory: str | Path) -> dict[str, object]:
    """Reject alternate calibration, RTN, and altered scale/scope settings.

    The runtime separately checks the manifest's internal digest, binds the
    checkpoint and sidecars, and validates the archive index before inference.
    This check establishes that the public production route uses the original
    numerical weight and transform payloads, including freshly reconstructed
    copies whose provenance paths or unused checkpoint head differ.
    """
    directory = Path(directory)
    manifest = json.loads((directory / "runtime_manifest.json").read_text())
    metadata = manifest["metadata"]
    requirements = {
        "quantization_policy": "quantvla_quant_only",
        "quantization_method": "quantvla_quant_only_duquant",
        "quantization_scope_semantics": "mlp_w4_attention_bf16_both_prefix_and_flow",
        "block_size": 32,
        "weight_scale_constraint": "power_of_two",
        "activation_scale_constraint": "nearest_power_of_two",
        "transform_tensor_sha256": TRANSFORM_SHA256,
    }
    for key, expected in requirements.items():
        _require_equal(metadata.get(key), expected, key)
    transforms = verify_calibration(directory)
    weight_hash = sha256_file(directory / "model.w4pack")
    _require_equal(weight_hash, WEIGHT_SHA256, "Packed W4 SHA-256")
    return {
        "weight_sha256": weight_hash,
        "checkpoint_sha256": manifest["checkpoint_sha256"],
        "weight_scale_constraint": "power_of_two",
        "activation_scale_constraint": "nearest_power_of_two",
        **transforms,
    }
