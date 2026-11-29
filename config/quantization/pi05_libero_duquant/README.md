# Frozen PI0.5-LIBERO calibration

These files make the production DuQuant W4 weights reconstructible from the
public OpenPI checkpoint. They contain calibration parameters, not model weights
or calibration camera images.

- `transform_manifest.json`: per-group transform choices and calibration provenance.
- `quantvla_quant_only.transforms.safetensors`: smoothing, rotations, and permutations.
- `rotation_projection_bank.npz`: the frozen projection used by runtime compensation.
- `artifact_hashes.json`: hashes of the distributed files and the expected W4 binary.

The numerical tensors are unchanged from the original experiment. The manifest's
machine-specific reference roots were replaced with relative provenance paths,
and historical GPU telemetry was removed. Those reference paths document where
calibration observations came from; the exporter does not read them.

The manifest also records an inference-tensor fingerprint. This permits a fresh
upstream conversion whose unused, randomly initialized expert language-model
head differs, while requiring exact equality of every inference tensor. The
exported archive remains bound to the supplied checkpoint's whole-file hash.

Follow [the reconstruction instructions](../../../docs/QUANTIZATION_REPRODUCTION.md).
The generic RTN exporter is not a substitute for the dedicated DuQuant exporter.
New calibration is a separate experiment and does not reproduce these frozen
weights or establish the published closed-loop result.
