from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
from pathlib import Path

from dyq_runtime.packer import pack_model_linears
from dyq_runtime.scope import QuantizationPolicy, build_runtime_manifest
from dyq_runtime.gpu_guard import assert_gpu_idle


def sha256_file(path: Path, chunk_bytes: int = 32 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_bytes):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Pack RTN baseline weights. For calibrated DuQuant weights, use "
            "pack_pi05_quantvla_quant_only.py with --calibration."
        )
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument(
        "--policy",
        choices=tuple(policy.value for policy in QuantizationPolicy),
        required=True,
        help="RTN scope selection; quantvla_compat selects layers, not DuQuant transforms",
    )
    args = parser.parse_args(argv)
    if args.policy == QuantizationPolicy.QUANTVLA_QUANT_ONLY.value:
        parser.error(
            "quantvla_quant_only requires calibrated DuQuant transforms; use "
            "dyq_runtime/benchmarks/pack_pi05_quantvla_quant_only.py "
            "--checkpoint ... --calibration ... --output ... instead"
        )
    return args


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite packed runtime: {args.output}")

    from openpi.policies import policy_config
    from openpi.training import config as training_config

    idle = assert_gpu_idle() if args.device == "cuda" else []
    model_file = args.checkpoint / "model.safetensors"
    checkpoint_digest = sha256_file(model_file)
    config = training_config.get_config("pi05_libero")
    config = dataclasses.replace(
        config, model=dataclasses.replace(config.model, pytorch_compile_mode=None)
    )
    policy = policy_config.create_trained_policy(
        config, str(args.checkpoint), pytorch_device=args.device
    )
    model = policy._model  # noqa: SLF001
    quantization_policy = QuantizationPolicy(args.policy)
    manifest = build_runtime_manifest(model, checkpoint_digest, quantization_policy)
    prefix_count = sum(
        spec.quantized and spec.group == "prefix" for spec in manifest.modules
    )
    flow_count = sum(
        spec.quantized and spec.group == "flow" for spec in manifest.modules
    )
    expected_counts = {
        QuantizationPolicy.RTN_ALL: (126, 126),
        QuantizationPolicy.QUANTVLA_COMPAT: (54, 54),
        QuantizationPolicy.QUANTVLA_PREFIX_HYBRID: (54, 126),
    }
    if (prefix_count, flow_count) != expected_counts[quantization_policy]:
        raise RuntimeError(
            f"unexpected pi0.5 quantization scope: prefix={prefix_count}, flow={flow_count}"
        )
    report = pack_model_linears(
        model,
        checkpoint_digest,
        args.output,
        policy=quantization_policy,
        metadata={
            "checkpoint_file": str(model_file.resolve()),
            "checkpoint_file_sha256": checkpoint_digest,
            "quantization_math": "symmetric_per_output_channel_RTN_qmin-7_qmax7",
            "quantization_execution_device": args.device,
            "gpu_idle_preflight": [sample.payload() for sample in idle],
            "purpose": "real_pi05_torch_adapter_integration_v1",
            "quantvla_reference_commit": (
                "9e435e56aac4e743526557e5d9ba6e4fddd6ccca"
                if quantization_policy
                in {
                    QuantizationPolicy.QUANTVLA_COMPAT,
                    QuantizationPolicy.QUANTVLA_PREFIX_HYBRID,
                }
                else None
            ),
        },
    )
    expected_report = {
        QuantizationPolicy.RTN_ALL: (252, 144),
        QuantizationPolicy.QUANTVLA_COMPAT: (108, 72),
        QuantizationPolicy.QUANTVLA_PREFIX_HYBRID: (180, 108),
    }
    if (report.quantized_module_count, report.packed_matrix_count) != expected_report[
        quantization_policy
    ]:
        raise RuntimeError(f"unexpected final pack report: {report.payload()}")
    print(json.dumps(report.payload(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
