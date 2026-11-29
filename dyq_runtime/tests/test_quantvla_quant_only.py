import torch

from dyq_runtime.quantvla_quant_only import (
    QuantVLAQuantOnlyConfig,
    audit_quant_only_manifest,
    fit_duquant_input_transform,
    materialize_transform_kind,
    quantized_linear_error,
    select_quant_only_transform,
    transform_activation,
    transform_weight,
)


def _fit(seed: int = 7):
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(96, 128, generator=generator)
    x[:, 11] *= 30
    x[:, 79] *= 18
    weight = torch.randn(80, 128, generator=generator)
    config = QuantVLAQuantOnlyConfig(block_size=64, max_rotation_steps=24)
    return x, weight, fit_duquant_input_transform(x, weight, config)


def test_unquantized_transform_preserves_linear_map() -> None:
    x, weight, transform = _fit()
    reference = torch.nn.functional.linear(x.double(), weight.double())
    actual = torch.nn.functional.linear(
        transform_activation(x.double(), transform),
        transform_weight(weight.double(), transform),
    )
    # Frozen transforms use FP32 metadata, matching the production packer.
    torch.testing.assert_close(actual, reference, atol=6e-5, rtol=1e-5)


def test_every_selected_transform_preserves_the_same_linear_map() -> None:
    x, weight, fitted = _fit()
    reference = torch.nn.functional.linear(x.double(), weight.double())
    for kind in (
        "identity",
        "smooth_only",
        "smooth_rotation1",
        "smooth_rotation1_permutation",
        "smooth_full",
    ):
        transform = materialize_transform_kind(fitted, kind)
        actual = torch.nn.functional.linear(
            transform_activation(x.double(), transform),
            transform_weight(weight.double(), transform),
        )
        torch.testing.assert_close(actual, reference, atol=6e-5, rtol=1e-5)


def test_transform_is_deterministic_and_bijective() -> None:
    x, weight, first = _fit()
    second = fit_duquant_input_transform(
        x,
        weight,
        QuantVLAQuantOnlyConfig(block_size=64, max_rotation_steps=24),
    )
    assert first.sha256() == second.sha256()
    assert torch.equal(torch.sort(first.permutation).values, torch.arange(128))
    eye = torch.eye(64)
    torch.testing.assert_close(first.rotation_1.T @ first.rotation_1, eye, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(first.rotation_2.T @ first.rotation_2, eye, atol=2e-5, rtol=2e-5)


def test_transform_reduces_synthetic_activation_peak() -> None:
    x, _, transform = _fit()
    transformed = transform_activation(x, transform)
    assert transformed.abs().amax() <= (x / transform.smooth).abs().amax() + 1e-5


def test_local_error_gate_never_selects_an_unsafe_transform() -> None:
    x, weight, fitted = _fit()
    selected, report = select_quant_only_transform(
        x, weight, fitted, max_rows=48, maximum_per_bit_regression=1.01
    )
    baseline = report["candidate_errors"]["identity"]
    actual = quantized_linear_error(x, weight, selected, max_rows=48)
    assert all(actual[bits] <= 1.01 * baseline[bits] for bits in (16, 8, 4))
    assert report["uses_task_outcome"] is False
    assert report["uses_policy_action_target"] is False
    assert report["uses_residual_target"] is False
    assert report["execution_semantics"] == "native_integer"


def test_native_integer_error_can_be_audited_against_fake_qdq() -> None:
    x, weight, fitted = _fit()
    native = quantized_linear_error(
        x,
        weight,
        fitted,
        activation_bits=(8, 4),
        execution_semantics="native_integer",
    )
    fake = quantized_linear_error(
        x,
        weight,
        fitted,
        activation_bits=(8, 4),
        execution_semantics="fake_bf16_qdq",
    )
    assert set(native) == {8, 4}
    assert set(fake) == {8, 4}
    assert all(
        torch.isfinite(torch.tensor(value))
        for value in (*native.values(), *fake.values())
    )


def test_quant_only_manifest_rejects_calibration_components() -> None:
    payload = QuantVLAQuantOnlyConfig().manifest_payload()
    audit_quant_only_manifest(payload)
    payload["attention_temperature_matching"] = True
    try:
        audit_quant_only_manifest(payload)
    except ValueError:
        pass
    else:
        raise AssertionError("ATM must be rejected")
