"""Numerical contracts for the Lorentz primitives; no model assets are needed."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch", reason="Lorentz numerical tests require PyTorch")

from geoplan_mllm.hyperbolic import (
    expmap0,
    logmap0,
    manifold_error,
    normalized_centroid,
    pairwise_distance,
    radius,
)


@pytest.fixture(params=["cpu_fp32", "cpu_bf16", "cuda_bf16"])
def precision_mode(request):
    device, precision = request.param.split("_")
    if device == "cuda" and not (
        torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    ):
        pytest.skip("CUDA BF16 is unavailable")
    return device, precision == "bf16"


def _autocast(device, enabled):
    return torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=enabled)


@pytest.mark.parametrize("curvature", [0.25, 1.0, 4.0])
def test_collinear_distance_and_gradients_match_geodesic(curvature, precision_mode):
    """A radial geodesic has distance |b-a| at every curvature.

    The points deliberately have nonzero radii: subtracting their Lorentz
    inner-product terms in BF16 can erase their 0.2 separation.
    """
    device, enabled = precision_mode

    def evaluate(use_amp):
        left = torch.tensor([[1.0, 0.0]], device=device, requires_grad=True)
        right = torch.tensor([[1.2, 0.0]], device=device, requires_grad=True)
        with _autocast(device, use_amp):
            distance = pairwise_distance(
                expmap0(left, curvature), expmap0(right, curvature), curvature
            )
        gradients = torch.autograd.grad(distance.sum(), (left, right))
        return distance, gradients

    expected, expected_gradients = evaluate(False)
    actual, gradients = evaluate(enabled)
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, torch.full_like(actual, 0.2), atol=3e-5, rtol=2e-4)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
    for gradient, reference, sign in zip(gradients, expected_gradients, (-1.0, 1.0)):
        assert bool(torch.isfinite(gradient).all())
        torch.testing.assert_close(gradient, reference, atol=3e-5, rtol=2e-4)
        torch.testing.assert_close(
            gradient,
            torch.tensor([[sign, 0.0]], device=device),
            atol=2e-4,
            rtol=2e-4,
        )


@pytest.mark.parametrize("curvature", [0.25, 1.0, 4.0])
def test_log_exp_roundtrip_and_identity_derivative(curvature, precision_mode):
    """The smooth log(exp(v)) map must retain its identity derivative at zero."""
    device, enabled = precision_mode
    tangent = torch.tensor(
        [[0.0, 0.0], [1e-6, 0.0], [-3e-7, 4e-7], [0.2, -0.1]],
        device=device,
        requires_grad=True,
    )
    with _autocast(device, enabled):
        recovered = logmap0(expmap0(tangent, curvature), curvature)
    assert recovered.dtype == torch.float32
    torch.testing.assert_close(recovered, tangent, atol=2e-8, rtol=2e-5)
    assert torch.equal(recovered[0], torch.zeros_like(recovered[0]))
    # Probe both output coordinates, rather than only the gradient of their sum.
    for coordinate in range(tangent.size(-1)):
        probe = torch.zeros_like(recovered)
        probe[:, coordinate] = 1.0
        gradient = torch.autograd.grad(
            recovered, tangent, grad_outputs=probe, retain_graph=True
        )[0]
        assert bool(torch.isfinite(gradient).all())
        torch.testing.assert_close(gradient, probe, atol=3e-6, rtol=3e-5)


@pytest.mark.parametrize("curvature", [0.25, 1.0, 4.0])
def test_radius_preserves_zero_and_small_tangent_norms(curvature, precision_mode):
    device, enabled = precision_mode
    tangent = torch.tensor(
        [[0.0, 0.0], [1e-6, 0.0], [0.3, -0.4]],
        device=device,
        requires_grad=True,
    )
    with _autocast(device, enabled):
        actual = radius(expmap0(tangent, curvature), curvature)
    expected = torch.tensor([0.0, 1e-6, 0.5], device=device)
    torch.testing.assert_close(actual, expected, atol=2e-8, rtol=2e-5)
    gradient = torch.autograd.grad(actual.sum(), tangent)[0]
    assert bool(torch.isfinite(gradient).all())
    # Radius is not differentiable at the origin; require a finite subgradient,
    # and the analytic unit-direction derivative at the two nonzero points.
    torch.testing.assert_close(
        gradient[1:],
        torch.tensor([[1.0, 0.0], [0.6, -0.8]], device=device),
        atol=3e-6,
        rtol=3e-5,
    )


@pytest.mark.parametrize("curvature", [0.25, 1.0, 4.0])
def test_coincident_and_near_coincident_distance_gradients_are_finite(
    curvature, precision_mode
):
    """The retained acosh floor need not give exact zero at coincidence."""
    device, enabled = precision_mode
    left = torch.tensor(
        [[0.0, 0.0], [1.0, 0.0], [1.0, 0.0]],
        device=device,
        requires_grad=True,
    )
    right = torch.tensor(
        [[0.0, 0.0], [1.0, 0.0], [1.000001, 0.0]],
        device=device,
        requires_grad=True,
    )
    with _autocast(device, enabled):
        distances = pairwise_distance(
            expmap0(left, curvature), expmap0(right, curvature), curvature
        )
    assert distances.dtype == torch.float32
    assert bool(torch.isfinite(distances).all())
    assert bool((distances >= 0).all())
    assert bool((distances.diagonal() < 0.01).all())
    gradients = torch.autograd.grad(distances.diagonal().sum(), (left, right))
    assert all(bool(torch.isfinite(gradient).all()) for gradient in gradients)


@pytest.mark.parametrize("curvature", [0.25, 1.0, 4.0])
def test_symmetric_centroid_at_origin_has_finite_logmap_backward(
    curvature, precision_mode
):
    """Probability mixing can reach the origin even when anchors are nonzero."""
    device, enabled = precision_mode
    tangent = torch.tensor(
        [[[0.2, -0.1], [-0.2, 0.1]]], device=device, requires_grad=True
    )
    weights = torch.tensor([[0.5, 0.5]], device=device, requires_grad=True)
    with _autocast(device, enabled):
        centroid = normalized_centroid(expmap0(tangent, curvature), weights, curvature)
        recovered = logmap0(centroid, curvature)
        error = manifold_error(centroid, curvature)
    assert centroid.dtype == torch.float32
    torch.testing.assert_close(recovered, torch.zeros_like(recovered), atol=1e-7, rtol=0)
    assert bool((error < 1e-5).all())
    gradients = torch.autograd.grad(recovered.sum(), (tangent, weights))
    assert all(bool(torch.isfinite(gradient).all()) for gradient in gradients)
