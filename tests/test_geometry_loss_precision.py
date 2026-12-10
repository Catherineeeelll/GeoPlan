"""Exercise the complete planner geometry objective under outer BF16 autocast."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch", reason="Planner geometry tests require PyTorch")

from geoplan_mllm.grounded_planner import GroundedLorentzPlanner
from geoplan_mllm.plan_schema import (
    GLOBAL_ABNORMAL,
    GROUP_ACTIVE,
    STATE_POSITIVE,
    observation_parent_indices,
)


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not (
        torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    ):
        pytest.skip("CUDA BF16 is unavailable")
    return request.param


def _planner_with_small_radial_violation(device, wrong_branch):
    planner = GroundedLorentzPlanner(
        evidence_dimension=8,
        plan_dimension=8,
        curvature=1.0,
        radial_margin=0.2,
        parent_margin=0.2,
    ).to(device)
    directions = torch.eye(8, device=device)
    parents = observation_parent_indices(device=torch.device(device))
    assert tuple(planner._abnormal_mapping.shape) == (13, 5)
    assert torch.equal(planner._abnormal_mapping.argmax(dim=1), parents)
    observation_branches = (parents + int(wrong_branch)) % 5
    # Every mapped group->observation edge violates its radial margin by 0.0011.
    # Rounding the 1.198 parent radius to BF16 gives 1.1953125 and erases it.
    group_radius = 1.198
    observation_radius = group_radius + planner.radial_margin - 0.0011
    with torch.no_grad():
        planner.global_state_anchors.zero_()
        planner.group_state_anchors.zero_()
        planner.observation_state_anchors.zero_()
        planner.global_state_anchors[GLOBAL_ABNORMAL].copy_(directions[7] * 0.25)
        planner.group_state_anchors[:, GROUP_ACTIVE].copy_(directions[:5] * group_radius)
        planner.observation_state_anchors[:13, STATE_POSITIVE].copy_(
            directions[observation_branches] * observation_radius
        )
    return planner


def _evaluate_geometry_and_gradients(planner, use_amp):
    parameters = (
        planner.global_state_anchors,
        planner.group_state_anchors,
        planner.observation_state_anchors,
    )
    with torch.autocast(
        device_type=parameters[0].device.type,
        dtype=torch.bfloat16,
        enabled=use_amp,
    ):
        # Invoke the production objective, including both mapping reductions,
        # both hinges, and the existing manifold-error contribution.
        losses = planner._geometry_loss()
    gradients = tuple(
        torch.autograd.grad(loss, parameters, allow_unused=True, retain_graph=True)
        for loss in losses
    )
    return losses, gradients


@pytest.mark.parametrize("wrong_branch", [False, True], ids=["mapped", "wrong-parent"])
def test_complete_geometry_loss_and_anchor_gradients_ignore_outer_autocast(device, wrong_branch):
    planner = _planner_with_small_radial_violation(device, wrong_branch)
    expected_losses, expected_gradients = _evaluate_geometry_and_gradients(planner, False)
    actual_losses, actual_gradients = _evaluate_geometry_and_gradients(planner, True)

    for actual, expected in zip(actual_losses, expected_losses):
        assert actual.dtype == torch.float32
        assert bool(torch.isfinite(actual))
        torch.testing.assert_close(actual, expected, atol=1e-7, rtol=1e-6)
    for actual_by_anchor, expected_by_anchor in zip(actual_gradients, expected_gradients):
        for actual, expected in zip(actual_by_anchor, expected_by_anchor):
            if expected is None:
                assert actual is None
            else:
                assert actual is not None
                assert bool(torch.isfinite(actual).all())
                torch.testing.assert_close(actual, expected, atol=1e-7, rtol=1e-6)

    radial, parent = actual_losses
    # The expected radial value is analytic; tolerate the small pre-existing
    # floating-point manifold residual, without changing its loss weight.
    torch.testing.assert_close(
        radial, torch.tensor(0.0011, device=device), atol=1e-5, rtol=0
    )
    assert float(actual_gradients[0][2][:13, STATE_POSITIVE].abs().max()) > 0.05
    if wrong_branch:
        # A nearby unrelated group makes the parent term active as well, so the
        # test cannot pass merely because every parent hinge has zero gradient.
        assert float(parent) > 0.1
        assert float(actual_gradients[1][1][:, GROUP_ACTIVE].abs().max()) > 0.01
        assert float(actual_gradients[1][2][:13, STATE_POSITIVE].abs().max()) > 0.01
    else:
        assert float(parent) == 0.0
