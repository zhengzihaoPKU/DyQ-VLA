from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
import math
from pathlib import Path

import torch
from safetensors.torch import load_file

from .manifest import RuntimeManifest
from .quantization import quantize_weight_w4_mse


@dataclass(frozen=True, slots=True)
class QuantVLAQuantOnlyConfig:
    """Frozen QuantVLA quantization-only configuration.

    This deliberately excludes QuantVLA's attention-temperature matching
    (ATM), output-head balancing (OHB), and every residual/error calibration.
    The only model change is an invertible DuQuant-style reparameterization
    followed by weight/activation quantization.
    """

    weight_bits: int = 4
    block_size: int = 64
    smooth_alpha: float = 0.15
    max_rotation_steps: int = 256
    permutation_rounds: int = 1

    def __post_init__(self) -> None:
        if self.weight_bits != 4:
            raise ValueError("the production runtime currently requires W4")
        if self.block_size <= 1 or self.block_size & (self.block_size - 1):
            raise ValueError("block_size must be a power of two greater than one")
        if not 0.0 <= self.smooth_alpha <= 1.0:
            raise ValueError("smooth_alpha must be in [0, 1]")
        if self.max_rotation_steps < 0:
            raise ValueError("max_rotation_steps must be non-negative")
        if self.permutation_rounds != 1:
            raise ValueError("QuantVLA-Quant-only freezes one zigzag permutation round")

    def manifest_payload(self) -> dict[str, object]:
        return {
            "quantization_method": "quantvla_quant_only_duquant",
            "weight_bits": self.weight_bits,
            "block_size": self.block_size,
            "smooth_alpha": self.smooth_alpha,
            "smooth_invariant_pair": "activation_div_scale__weight_mul_scale",
            "max_rotation_steps": self.max_rotation_steps,
            "permutation_rounds": self.permutation_rounds,
            "attention_temperature_matching": False,
            "output_head_balancing": False,
            "residual_calibration": False,
            "runtime_compensation": False,
        }


@dataclass(frozen=True, slots=True)
class DuQuantInputTransform:
    """Input-basis change shared by linears consuming the same tensor.

    For PyTorch's ``linear(x, W) = x W^T`` the transformed pair is

        x' = ((x / smooth) R1)[:, permutation] R2
        W' = ((W * smooth) R1)[:, permutation] R2

    and therefore ``x' W'^T == x W^T`` before quantization.  R1 and R2
    are shared block rotations: the same BxB matrix is applied to every
    consecutive block.  This representation is small enough to keep resident
    and can be fused into the activation quantization kernel.
    """

    smooth: torch.Tensor
    rotation_1: torch.Tensor
    permutation: torch.Tensor
    rotation_2: torch.Tensor
    block_size: int

    def __post_init__(self) -> None:
        k = int(self.smooth.numel())
        b = int(self.block_size)
        if self.smooth.ndim != 1:
            raise ValueError("smooth must be rank one")
        if k % b:
            raise ValueError(f"input dimension {k} is not divisible by block size {b}")
        if tuple(self.rotation_1.shape) != (b, b):
            raise ValueError("rotation_1 has the wrong shape")
        if tuple(self.rotation_2.shape) != (b, b):
            raise ValueError("rotation_2 has the wrong shape")
        if self.permutation.dtype != torch.long or tuple(self.permutation.shape) != (k,):
            raise ValueError("permutation must be a length-K int64 tensor")
        if not torch.equal(torch.sort(self.permutation.cpu()).values, torch.arange(k)):
            raise ValueError("permutation is not bijective")
        if not torch.isfinite(self.smooth).all() or bool((self.smooth <= 0).any()):
            raise ValueError("smooth must be finite and positive")

    @property
    def input_features(self) -> int:
        return int(self.smooth.numel())

    def sha256(self) -> str:
        digest = hashlib.sha256()
        for tensor in (self.smooth, self.rotation_1, self.permutation, self.rotation_2):
            digest.update(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
        digest.update(str(self.block_size).encode("ascii"))
        return digest.hexdigest()


def identity_input_transform(
    input_features: int, block_size: int, *, dtype: torch.dtype = torch.float32
) -> DuQuantInputTransform:
    if input_features % block_size:
        raise ValueError("input dimension must be divisible by block size")
    return DuQuantInputTransform(
        smooth=torch.ones(input_features, dtype=dtype),
        rotation_1=torch.eye(block_size, dtype=dtype),
        permutation=torch.arange(input_features, dtype=torch.long),
        rotation_2=torch.eye(block_size, dtype=dtype),
        block_size=block_size,
    )


def _with_transform_stages(
    transform: DuQuantInputTransform, *, rotation_1: bool, permutation: bool, rotation_2: bool
) -> DuQuantInputTransform:
    features = transform.input_features
    block = transform.block_size
    return DuQuantInputTransform(
        smooth=transform.smooth,
        rotation_1=(
            transform.rotation_1
            if rotation_1
            else torch.eye(block, dtype=transform.rotation_1.dtype)
        ),
        permutation=(
            transform.permutation
            if permutation
            else torch.arange(features, dtype=torch.long)
        ),
        rotation_2=(
            transform.rotation_2
            if rotation_2
            else torch.eye(block, dtype=transform.rotation_2.dtype)
        ),
        block_size=block,
    )


def materialize_transform_kind(
    transform: DuQuantInputTransform, kind: str
) -> DuQuantInputTransform:
    """Materialize the exact transform chosen by quantizer-only calibration.

    The manifest stores a fitted full transform and a compact stage selector.
    Weight packing, fake-QDQ validation, and runtime activation preprocessing
    must apply the same selector; otherwise the floating-point invariant is
    silently broken for identity and partial-transform groups.
    """

    if kind == "identity":
        return identity_input_transform(
            transform.input_features,
            transform.block_size,
            dtype=transform.smooth.dtype,
        )
    if kind == "smooth_only":
        return _with_transform_stages(
            transform, rotation_1=False, permutation=False, rotation_2=False
        )
    if kind == "smooth_rotation1":
        return _with_transform_stages(
            transform, rotation_1=True, permutation=False, rotation_2=False
        )
    if kind == "smooth_rotation1_permutation":
        return _with_transform_stages(
            transform, rotation_1=True, permutation=True, rotation_2=False
        )
    if kind == "smooth_full":
        return transform
    raise ValueError(f"unknown QuantVLA transform kind: {kind}")


def _symmetric_qdq(values: torch.Tensor, bits: int) -> torch.Tensor:
    if bits >= 16:
        return values
    qmax = float((1 << (bits - 1)) - 1)
    scale = values.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / qmax
    return torch.round(values / scale).clamp(-qmax, qmax) * scale


def quantized_linear_error(
    calibration: torch.Tensor,
    weight: torch.Tensor,
    transform: DuQuantInputTransform,
    *,
    activation_bits: tuple[int, ...] = (16, 8, 4),
    max_rows: int = 64,
    execution_semantics: str = "native_integer",
) -> dict[int, float]:
    """Measure layer-output error under the exact deployment QDQ definition.

    This is quantizer-parameter calibration only.  It never observes an FP
    policy action, residual target, task outcome, or downstream layer output.
    """

    x = calibration.detach().reshape(-1, calibration.shape[-1]).float()
    if x.shape[0] > max_rows:
        magnitude = x.abs().amax(dim=1)
        top_count = max_rows // 2
        top = magnitude.topk(top_count, sorted=True).indices
        keep_mask = torch.ones(x.shape[0], dtype=torch.bool, device=x.device)
        keep_mask[top] = False
        pool = torch.nonzero(keep_mask, as_tuple=False).flatten()
        positions = torch.linspace(
            0, pool.numel() - 1, max_rows - top_count, device=x.device
        ).round().long()
        x = x.index_select(0, torch.cat((top, pool.index_select(0, positions))))
    if execution_semantics not in {"native_integer", "fake_bf16_qdq"}:
        raise ValueError(f"unsupported execution semantics: {execution_semantics}")
    w = weight.detach().to(device=x.device, dtype=torch.float32)
    target = x @ w.T
    x_t = transform_activation(x, transform)
    w_t = transform_weight(w, transform)
    packed_weight = quantize_weight_w4_mse(w_t, scale_dtype=torch.float32)
    w_q = packed_weight.dequantized()
    integer_weight = packed_weight.integer_weight().float()
    denominator = float(torch.sum(torch.square(target)).clamp_min(1e-12).item())
    errors: dict[int, float] = {}
    for bits in activation_bits:
        if bits >= 16 or execution_semantics == "fake_bf16_qdq":
            x_q = _symmetric_qdq(x_t, bits)
            approximate = x_q @ w_q.T
        else:
            # Exact mathematical contract of the deployed W4Ax epilogue:
            # INT32 dot product followed by one FP32 row/channel rescale and
            # one BF16 output store.  Calibrating against BF16 fake-QDQ leaves
            # a small reduction-tree mismatch that π0.5 amplifies deeply.
            qmax = float((1 << (bits - 1)) - 1)
            input_scale = x_t.abs().amax(dim=-1).clamp_min(1e-8) / qmax
            integer_input = torch.round(
                x_t / input_scale[:, None]
            ).clamp(-qmax, qmax)
            accumulator = integer_input.float() @ integer_weight.T
            approximate = (
                accumulator
                * input_scale[:, None]
                * packed_weight.scale.float()[None, :]
            ).to(torch.bfloat16).float()
        errors[int(bits)] = float(
            torch.sum(torch.square(approximate - target)).item() / denominator
        )
    return errors


def select_quant_only_transform(
    calibration: torch.Tensor,
    weight: torch.Tensor,
    fitted: DuQuantInputTransform,
    *,
    activation_bits: tuple[int, ...] = (16, 8, 4),
    max_rows: int = 64,
    maximum_per_bit_regression: float = 1.01,
    execution_semantics: str = "native_integer",
) -> tuple[DuQuantInputTransform, dict[str, object]]:
    """Select the smallest safe DuQuant stage set using only local QDQ error."""

    identity = identity_input_transform(fitted.input_features, fitted.block_size)
    candidates = {
        "identity": identity,
        "smooth_only": _with_transform_stages(
            fitted, rotation_1=False, permutation=False, rotation_2=False
        ),
        "smooth_rotation1": _with_transform_stages(
            fitted, rotation_1=True, permutation=False, rotation_2=False
        ),
        "smooth_rotation1_permutation": _with_transform_stages(
            fitted, rotation_1=True, permutation=True, rotation_2=False
        ),
        "smooth_full": fitted,
    }
    errors = {
        name: quantized_linear_error(
            calibration,
            weight,
            candidate,
            activation_bits=activation_bits,
            max_rows=max_rows,
            execution_semantics=execution_semantics,
        )
        for name, candidate in candidates.items()
    }
    baseline = errors["identity"]
    accepted = []
    complexity = {
        "identity": 0,
        "smooth_only": 1,
        "smooth_rotation1": 2,
        "smooth_rotation1_permutation": 3,
        "smooth_full": 4,
    }
    for name, values in errors.items():
        ratios = {
            bits: values[bits] / max(baseline[bits], 1e-20) for bits in activation_bits
        }
        if max(ratios.values()) <= maximum_per_bit_regression:
            geometric = math.exp(
                sum(math.log(max(ratios[bits], 1e-20)) for bits in activation_bits)
                / len(activation_bits)
            )
            accepted.append((geometric, complexity[name], name, ratios))
    selected_geometric, _, selected_name, selected_ratios = min(accepted)
    # A transform must deliver a measurable aggregate gain.  Otherwise keep
    # identity and avoid paying any runtime transform cost.
    if selected_geometric >= 0.995:
        selected_name = "identity"
        selected_ratios = {bits: 1.0 for bits in activation_bits}
        selected_geometric = 1.0
    return candidates[selected_name], {
        "objective": "local_linear_output_relative_squared_error",
        "execution_semantics": execution_semantics,
        "activation_bits": list(activation_bits),
        "maximum_per_bit_regression": maximum_per_bit_regression,
        "selected": selected_name,
        "selected_geometric_error_ratio": selected_geometric,
        "selected_per_bit_error_ratio": selected_ratios,
        "candidate_errors": errors,
        "uses_task_outcome": False,
        "uses_policy_action_target": False,
        "uses_residual_target": False,
    }


def _base_spreading_rotation(size: int, *, device: torch.device) -> torch.Tensor:
    """Construct the deterministic spreading rotation used by DuQuant.

    This is the matrix produced by DuQuant's public ``get_rot.py`` before its
    optional random QR post-rotation.  Avoiding the random factor makes frozen
    packs reproducible while retaining the outlier-spreading construction.
    """

    rotation = torch.eye(size, dtype=torch.float64, device=device)
    for index in range(size - 1):
        step = torch.eye(size, dtype=torch.float64, device=device)
        cosine = 1.0 / float(index + 2) ** 0.5
        sine = float(index + 1) ** 0.5 / float(index + 2) ** 0.5
        step[index, index] = cosine
        step[index + 1, index + 1] = cosine
        step[index, index + 1] = -sine
        step[index + 1, index] = sine
        rotation = step @ rotation
    order = torch.arange(size, device=device)
    first = order[0].clone()
    order[0] = order[-1]
    order[-1] = first
    return rotation.index_select(0, order).index_select(1, order)


def _exchange_basis(rotation: torch.Tensor, left: int, right: int) -> torch.Tensor:
    if left == right:
        return rotation
    order = torch.arange(rotation.shape[0], device=rotation.device)
    saved = order[left].clone()
    order[left] = order[right]
    order[right] = saved
    return rotation.index_select(0, order).index_select(1, order)


_SPREADING_FACTORS_64: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
_SPREADING_FACTORS_32: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None


def factor_spreading_rotation32(
    rotation: torch.Tensor, *, tolerance: float = 1.0e-2
) -> tuple[torch.Tensor, tuple[int, ...]]:
    """Recover the compact one/two-generator block-32 DuQuant R2.

    The frozen pi0.5 QuantVLA pack uses the deterministic spreading basis for
    every selected K=16384 Prefix Down transform.  Retaining its generator
    sequence lets the CUDA quantizer apply the same fitted transform in O(32)
    work per block instead of materializing a dense 32x32 Tensor Core result.
    """

    global _SPREADING_FACTORS_32
    if tuple(rotation.shape) != (32, 32):
        raise ValueError("structured factorization requires a 32x32 rotation")
    if _SPREADING_FACTORS_32 is None:
        base = _base_spreading_rotation(32, device="cpu").float()
        generators = torch.stack(
            [_exchange_basis(base, 0, channel) for channel in range(32)]
        )
        products = torch.einsum(
            "aij,bjk->abik", generators, generators
        ).reshape(-1, 32, 32)
        _SPREADING_FACTORS_32 = base, generators, products
    base, generators, products = _SPREADING_FACTORS_32
    target = rotation.detach().cpu().float()
    distance_1 = (generators - target).square().sum(dim=(1, 2)).sqrt()
    best_1 = int(distance_1.argmin().item())
    if float(distance_1[best_1].item()) <= tolerance:
        return base, (best_1,)
    distance_2 = (products - target).square().sum(dim=(1, 2)).sqrt()
    best_2 = int(distance_2.argmin().item())
    if float(distance_2[best_2].item()) <= tolerance:
        return base, (best_2 // 32, best_2 % 32)
    raise ValueError(
        "rotation is not a one/two-factor block-32 DuQuant composition: "
        f"d1={float(distance_1[best_1]):.6f}, "
        f"d2={float(distance_2[best_2]):.6f}"
    )


def factor_spreading_rotation64(
    rotation: torch.Tensor, *, tolerance: float = 1.0e-2
) -> tuple[torch.Tensor, tuple[int, ...]]:
    """Recover a one/two-generator DuQuant spreading rotation.

    QuantVLA's fitted block rotations are composed from an exchanged copy of
    the same deterministic 64-wide spreading basis.  In the frozen π0.5
    archive every R2 contains one or two such factors.  Recovering the compact
    sequence is an offline/runtime-initialization operation; it never reads a
    task outcome or changes the fitted transform.
    """

    global _SPREADING_FACTORS_64
    if tuple(rotation.shape) != (64, 64):
        raise ValueError("structured factorization requires a 64x64 rotation")
    if _SPREADING_FACTORS_64 is None:
        base = _base_spreading_rotation(64, device="cpu").float()
        generators = torch.stack(
            [_exchange_basis(base, 0, channel) for channel in range(64)]
        )
        products = torch.einsum(
            "aij,bjk->abik", generators, generators
        ).reshape(-1, 64, 64)
        _SPREADING_FACTORS_64 = base, generators, products
    base, generators, products = _SPREADING_FACTORS_64
    target = rotation.detach().cpu().float()
    distance_1 = (generators - target).square().sum(dim=(1, 2)).sqrt()
    best_1 = int(distance_1.argmin().item())
    if float(distance_1[best_1].item()) <= tolerance:
        return base, (best_1,)
    distance_2 = (products - target).square().sum(dim=(1, 2)).sqrt()
    best_2 = int(distance_2.argmin().item())
    if float(distance_2[best_2].item()) <= tolerance:
        return base, (best_2 // 64, best_2 % 64)
    raise ValueError(
        "rotation is not a one/two-factor DuQuant spreading composition: "
        f"d1={float(distance_1[best_1]):.6f}, "
        f"d2={float(distance_2[best_2]):.6f}"
    )


def _apply_shared_block_rotation(values: torch.Tensor, rotation: torch.Tensor) -> torch.Tensor:
    original_shape = values.shape
    block = rotation.shape[0]
    if original_shape[-1] % block:
        raise ValueError("last dimension must be divisible by the rotation block size")
    return (values.reshape(-1, block) @ rotation).reshape(original_shape)


def _fit_rotation(
    calibration: torch.Tensor,
    *,
    block_size: int,
    max_steps: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Greedily compose rotations while the calibration peak decreases."""

    working = calibration.to(dtype=torch.float32)
    base = _base_spreading_rotation(block_size, device=working.device).to(working)
    composed = torch.eye(block_size, dtype=working.dtype, device=working.device)
    best = working
    best_peak = float(working.abs().amax().item())
    for _ in range(max_steps):
        blocks = working.reshape(-1, block_size)
        channel = int(blocks.abs().amax(dim=0).argmax().item())
        candidate_rotation = _exchange_basis(base, 0, channel)
        candidate = _apply_shared_block_rotation(working, candidate_rotation)
        candidate_peak = float(candidate.abs().amax().item())
        if candidate_peak >= best_peak - max(1e-7, best_peak * 1e-7):
            break
        working = candidate
        composed = composed @ candidate_rotation
        best = candidate
        best_peak = candidate_peak
    return composed, best


def _zigzag_permutation(calibration: torch.Tensor, block_size: int) -> torch.Tensor:
    """Distribute high-magnitude channels evenly over consecutive blocks."""

    features = calibration.shape[-1]
    if features % block_size:
        raise ValueError("features must be divisible by block_size")
    block_count = features // block_size
    magnitude = calibration.reshape(-1, features).abs().amax(dim=0)
    ranked = torch.argsort(magnitude, descending=True, stable=True).tolist()
    buckets: list[list[int]] = [[] for _ in range(block_count)]
    position = 0
    direction = 1
    for channel in ranked:
        buckets[position].append(channel)
        if block_count == 1:
            continue
        next_position = position + direction
        if next_position == block_count:
            direction = -1
            next_position = block_count - 1
        elif next_position < 0:
            direction = 1
            next_position = 0
        position = next_position
    for bucket in buckets:
        bucket.sort(key=lambda index: (-float(magnitude[index].item()), index))
        if len(bucket) != block_size:
            raise RuntimeError("zigzag construction produced an invalid block")
    return torch.tensor([item for bucket in buckets for item in bucket], dtype=torch.long)


def fit_duquant_input_transform(
    calibration: torch.Tensor,
    weight: torch.Tensor,
    config: QuantVLAQuantOnlyConfig = QuantVLAQuantOnlyConfig(),
    *,
    activation_peak: torch.Tensor | None = None,
) -> DuQuantInputTransform:
    """Fit a deterministic QuantVLA/DuQuant input transformation.

    ``calibration`` contains representative inputs with final dimension K and
    ``weight`` uses PyTorch layout [N, K].  No task outcome, teacher output,
    ATM, OHB, or residual target is used.
    """

    if calibration.ndim < 2 or weight.ndim != 2:
        raise ValueError("calibration must be [..., K] and weight must be [N, K]")
    features = int(calibration.shape[-1])
    if int(weight.shape[1]) != features:
        raise ValueError("calibration and weight input dimensions differ")
    if features % config.block_size:
        raise ValueError("input dimension must be divisible by block_size")
    x = calibration.detach().reshape(-1, features).to(dtype=torch.float32)
    w = weight.detach().to(device=x.device, dtype=torch.float32)
    act_peak = (
        x.abs().amax(dim=0)
        if activation_peak is None
        else activation_peak.detach().to(device=x.device, dtype=torch.float32)
    ).clamp_min(1e-6)
    if tuple(act_peak.shape) != (features,):
        raise ValueError("activation_peak must contain one value per input channel")
    weight_peak = w.abs().amax(dim=0).clamp_min(1e-6)
    alpha = config.smooth_alpha
    smooth = act_peak.pow(alpha) / weight_peak.pow(1.0 - alpha)
    smooth = smooth.clamp(1e-4, 1e4)
    # SmoothQuant/DuQuant balancing moves activation outliers into the
    # corresponding weight columns.  With s = max(|x|)^alpha /
    # max(|W|)^(1-alpha), the invariant pair is x/s and W*s.  Reversing this
    # pair preserves the floating-point map but *amplifies* both W4 and Ax
    # outliers; the held-out action gate explicitly caught that failure.
    smoothed = x / smooth
    rotation_1, stage_1 = _fit_rotation(
        smoothed, block_size=config.block_size, max_steps=config.max_rotation_steps
    )
    permutation = _zigzag_permutation(stage_1, config.block_size).to(stage_1.device)
    stage_2_input = stage_1.index_select(-1, permutation)
    rotation_2, _ = _fit_rotation(
        stage_2_input, block_size=config.block_size, max_steps=config.max_rotation_steps
    )
    return DuQuantInputTransform(
        smooth=smooth.cpu(),
        rotation_1=rotation_1.cpu(),
        permutation=permutation.cpu(),
        rotation_2=rotation_2.cpu(),
        block_size=config.block_size,
    )


def transform_activation(values: torch.Tensor, transform: DuQuantInputTransform) -> torch.Tensor:
    smooth = transform.smooth.to(device=values.device, dtype=values.dtype)
    rotation_1 = transform.rotation_1.to(device=values.device, dtype=values.dtype)
    rotation_2 = transform.rotation_2.to(device=values.device, dtype=values.dtype)
    permutation = transform.permutation.to(device=values.device)
    result = _apply_shared_block_rotation(values / smooth, rotation_1)
    result = result.index_select(-1, permutation)
    return _apply_shared_block_rotation(result, rotation_2)


def transform_weight(weight: torch.Tensor, transform: DuQuantInputTransform) -> torch.Tensor:
    smooth = transform.smooth.to(device=weight.device, dtype=weight.dtype)
    rotation_1 = transform.rotation_1.to(device=weight.device, dtype=weight.dtype)
    rotation_2 = transform.rotation_2.to(device=weight.device, dtype=weight.dtype)
    permutation = transform.permutation.to(device=weight.device)
    result = _apply_shared_block_rotation(weight * smooth, rotation_1)
    result = result.index_select(-1, permutation)
    return _apply_shared_block_rotation(result, rotation_2)


def audit_quant_only_manifest(metadata: dict[str, object]) -> None:
    forbidden = {
        "attention_temperature_matching": False,
        "output_head_balancing": False,
        "residual_calibration": False,
        "runtime_compensation": False,
    }
    for key, expected in forbidden.items():
        if metadata.get(key) is not expected:
            raise ValueError(f"QuantVLA-Quant-only requires {key}={expected}")


def load_quant_only_transform_sidecar(
    directory: str | Path,
) -> tuple[dict[str, tuple[DuQuantInputTransform, str]], dict[str, object]]:
    """Load transforms bound to this packed archive's frozen manifest.

    A self-consistent calibration sidecar is insufficient: another calibration
    can have identical group names and shapes while using a different basis.
    Check the archive's hashes before installing any activation transforms.
    """
    location = Path(directory)
    runtime_manifest = RuntimeManifest.load(location / "runtime_manifest.json")
    metadata = runtime_manifest.metadata
    if metadata.get("quantization_policy") != "quantvla_quant_only":
        raise ValueError("DuQuant sidecars require a quantvla_quant_only archive")
    required = (
        "transform_manifest_file",
        "transform_manifest_sha256",
        "transform_tensor_file",
        "transform_tensor_sha256",
    )
    missing = [key for key in required if not metadata.get(key)]
    if missing:
        raise ValueError(
            "DuQuant archive is missing transform bindings: "
            + ", ".join(missing)
            + "; rebuild it with pack_pi05_quantvla_quant_only.py --calibration ..."
        )
    if metadata["transform_manifest_file"] != "transform_manifest.json":
        raise ValueError("DuQuant archive must bind transform_manifest.json")
    manifest_path = location / "transform_manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    if hashlib.sha256(manifest_bytes).hexdigest() != metadata["transform_manifest_sha256"]:
        raise RuntimeError("QuantVLA transform manifest does not match packed archive SHA-256")
    manifest = json.loads(manifest_bytes)
    if manifest.get("checkpoint_sha256") != runtime_manifest.checkpoint_sha256:
        raise RuntimeError("QuantVLA transform checkpoint does not match packed archive")
    audit_quant_only_manifest(manifest["config"])
    tensor_name = str(manifest["tensor_file"])
    if (
        Path(tensor_name).name != tensor_name
        or tensor_name != metadata["transform_tensor_file"]
    ):
        raise ValueError("QuantVLA transform tensor filename does not match packed archive")
    tensor_path = location / tensor_name
    digest = hashlib.sha256()
    with tensor_path.open("rb") as handle:
        while chunk := handle.read(32 << 20):
            digest.update(chunk)
    if digest.hexdigest() != manifest["tensor_file_sha256"]:
        raise RuntimeError("QuantVLA transform tensor SHA-256 mismatch")
    if digest.hexdigest() != metadata["transform_tensor_sha256"]:
        raise RuntimeError("QuantVLA transform tensor does not match packed archive SHA-256")
    tensors = load_file(str(tensor_path), device="cpu")
    transforms: dict[str, tuple[DuQuantInputTransform, str]] = {}
    for group_name, group in manifest["groups"].items():
        prefix = group["tensor_prefix"]
        transform = DuQuantInputTransform(
            smooth=tensors[f"{prefix}.smooth"],
            rotation_1=tensors[f"{prefix}.rotation_1"],
            permutation=tensors[f"{prefix}.permutation"],
            rotation_2=tensors[f"{prefix}.rotation_2"],
            block_size=int(group["block_size"]),
        )
        if transform.sha256() != group["transform_sha256"]:
            raise RuntimeError(f"QuantVLA transform hash mismatch: {group_name}")
        selection = group.get("selection", {})
        kind = str(selection.get("selected", "smooth_full"))
        if kind not in {
            "identity",
            "smooth_only",
            "smooth_rotation1",
            "smooth_rotation1_permutation",
            "smooth_full",
        }:
            raise ValueError(f"unknown QuantVLA transform kind: {kind}")
        transforms[str(group_name)] = (transform, kind)
    return transforms, manifest
