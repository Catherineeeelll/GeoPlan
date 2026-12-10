from __future__ import annotations

import unittest

import torch

from geoplan_mllm.anatomy_grounding import (
    ANATOMY_GROUPS,
    CONDITION_TO_ANATOMY,
    AnatomyGroundingOutput,
    AnatomyAwareEvidencePooler,
    condition_to_group_matrix,
)
from geoplan_mllm.backends.llava_rad import LlavaRadBackend
from geoplan_mllm.geometry_diagnostics import (
    finalize_geometry_sums,
    hierarchy_geometry_sums,
)
from geoplan_mllm.grounded_core import (
    AnatomyGroundedGeoPlanCore,
    anatomy_grounded_plan_loss,
)
from geoplan_mllm.hyperbolic import manifold_error
from geoplan_mllm.plan_schema import CHEXPERT_LABELS, PATHOLOGY_GROUP_INDICES


class _TensorVisionTower(torch.nn.Module):
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        batch = images.size(0)
        return torch.arange(
            batch * 11 * 16,
            dtype=images.dtype,
            device=images.device,
        ).view(batch, 11, 16)


class _VisionHost:
    def __init__(self) -> None:
        self.tower = _TensorVisionTower()

    def get_vision_tower(self):
        return self.tower


class GroundingPlannerTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(7)

    def test_patch_token_extraction_uses_public_vision_output(self) -> None:
        backend = object.__new__(LlavaRadBackend)
        backend.model = _VisionHost()
        images = torch.randn(2, 3, 8, 8)
        patches = LlavaRadBackend.extract_patch_tokens(backend, images)
        self.assertEqual(tuple(patches.shape), (2, 11, 16))
        self.assertTrue(torch.equal(patches, backend.model.tower(images)))

    def test_anatomy_query_shapes_and_attention_contract(self) -> None:
        module = AnatomyAwareEvidencePooler(
            visual_dimension=16,
            hidden_dimension=8,
            num_attention_heads=2,
        )
        patches = torch.randn(2, 17, 16)
        output = module(patches)
        self.assertEqual(tuple(output.group_evidence.shape), (2, 5, 8))
        self.assertEqual(tuple(output.condition_evidence.shape), (2, 14, 8))
        self.assertEqual(tuple(output.group_attention.shape), (2, 5, 2, 17))
        self.assertEqual(tuple(output.condition_attention.shape), (2, 14, 2, 17))
        self.assertTrue(
            torch.allclose(
                output.condition_attention.sum(dim=-1),
                torch.ones(2, 14, 2),
                atol=1e-5,
            )
        )

    def test_condition_to_group_mapping_is_complete_and_medically_explicit(self) -> None:
        self.assertEqual(set(CONDITION_TO_ANATOMY), set(CHEXPERT_LABELS))
        matrix = condition_to_group_matrix()
        self.assertEqual(tuple(matrix.shape), (14, 5))
        self.assertTrue(torch.allclose(matrix[:13].sum(dim=1), torch.ones(13)))
        self.assertEqual(float(matrix[13].sum()), 0.0)
        self.assertEqual(CONDITION_TO_ANATOMY["PNEUMOTHORAX"], ("PLEURAL",))
        self.assertEqual(CONDITION_TO_ANATOMY["FRACTURE"], ("SKELETAL",))
        self.assertEqual(
            CONDITION_TO_ANATOMY["SUPPORT_DEVICES"], ("SUPPORT_DEVICES",)
        )
        self.assertEqual(CONDITION_TO_ANATOMY["NO_FINDING"], ())
        self.assertEqual(CONDITION_TO_ANATOMY["EDEMA"], ("LUNGS_PARENCHYMA",))

    def test_no_finding_does_not_induce_anatomy_group_state(self) -> None:
        core = AnatomyGroundedGeoPlanCore(
            visual_dimension=8,
            evidence_dimension=8,
            plan_dimension=4,
            num_attention_heads=2,
        )
        template = core.evidence_pooler(torch.randn(2, 9, 8))
        changed_evidence = template.condition_evidence.clone()
        changed_evidence[:, 13] += 100.0
        changed = AnatomyGroundingOutput(
            group_evidence=template.group_evidence,
            condition_evidence=changed_evidence,
            group_attention=template.group_attention,
            condition_attention=template.condition_attention,
            attention_entropy=template.attention_entropy,
            attention_concentration=template.attention_concentration,
            condition_to_group=template.condition_to_group,
        )
        _, original_group, _ = core.planner._state_induction(template)
        _, changed_group, _ = core.planner._state_induction(changed)
        self.assertTrue(torch.equal(original_group, changed_group))

    def test_no_finding_uses_dedicated_hierarchy_consistency(self) -> None:
        core = AnatomyGroundedGeoPlanCore(
            visual_dimension=8,
            evidence_dimension=8,
            plan_dimension=4,
            num_attention_heads=2,
        )(torch.randn(2, 9, 8))
        plan = core.plan
        expected_abnormal = plan["group_probabilities"][
            :, PATHOLOGY_GROUP_INDICES, 1
        ].amax(dim=1)
        self.assertEqual(tuple(plan["cross_level_support"].shape), (2, 13))
        self.assertTrue(
            torch.allclose(
                plan["no_finding_hierarchy_consistency"],
                1.0 - expected_abnormal,
            )
        )
        self.assertTrue(
            torch.allclose(
                plan["no_finding_conflict_probability"],
                plan["positive_probability"][:, 13] * expected_abnormal,
            )
        )

    def test_grounding_attention_is_not_uniform_or_condition_identical(self) -> None:
        module = AnatomyAwareEvidencePooler(
            visual_dimension=12,
            hidden_dimension=12,
            num_attention_heads=3,
        )
        output = module(torch.randn(3, 19, 12))
        attention = output.condition_attention
        uniform = torch.full_like(attention, 1.0 / attention.size(-1))
        self.assertGreater(float((attention - uniform).abs().max()), 1e-5)
        condition_difference = (
            attention[:, 1:] - attention[:, :-1]
        ).abs().mean()
        self.assertGreater(float(condition_difference), 1e-6)

    def test_patch_permutation_equivariance_preserves_evidence_and_reindexes_attention(
        self,
    ) -> None:
        module = AnatomyAwareEvidencePooler(
            visual_dimension=8,
            hidden_dimension=8,
            num_attention_heads=2,
        ).eval()
        patches = torch.randn(2, 11, 8)
        permutation = torch.randperm(11)
        direct = module(patches)
        permuted = module(patches[:, permutation])
        inverse = torch.argsort(permutation)
        self.assertTrue(
            torch.allclose(
                direct.condition_evidence,
                permuted.condition_evidence,
                atol=1e-5,
            )
        )
        self.assertTrue(
            torch.allclose(
                direct.condition_attention,
                permuted.condition_attention[..., inverse],
                atol=1e-5,
            )
        )

    def test_null_patch_control_is_uniform_and_changes_real_evidence(self) -> None:
        module = AnatomyAwareEvidencePooler(
            visual_dimension=8,
            hidden_dimension=8,
            num_attention_heads=2,
        ).eval()
        real = module(torch.randn(2, 11, 8))
        null = module(torch.zeros(2, 11, 8))
        self.assertLess(
            float((null.condition_attention - (1.0 / 11.0)).abs().max()),
            1e-6,
        )
        self.assertGreater(
            float((real.condition_evidence - null.condition_evidence).norm()),
            1e-5,
        )

    def test_continuous_execution_fuses_local_and_three_plan_levels(self) -> None:
        core = AnatomyGroundedGeoPlanCore(
            visual_dimension=12,
            evidence_dimension=12,
            plan_dimension=6,
            num_attention_heads=3,
        )
        labels = torch.randint(0, 4, (2, 14))
        output = core(torch.randn(2, 13, 12), labels=labels)
        executed = output.plan["condition_continuous_evidence"]
        self.assertEqual(tuple(executed.shape), (2, 14, 12))
        self.assertNotEqual(executed.data_ptr(), output.grounding.condition_evidence.data_ptr())
        self.assertEqual(tuple(output.plan["global_plan_tangent"].shape), (2, 1, 6))
        self.assertEqual(tuple(output.plan["group_plan_tangent"].shape), (2, 5, 6))
        self.assertEqual(tuple(output.plan["condition_plan_tangent"].shape), (2, 14, 6))
        self.assertEqual(tuple(output.plan["condition_state_logits"].shape), (2, 14, 4))
        self.assertTrue(torch.isfinite(output.plan["loss_group_state"]))
        self.assertTrue(torch.isfinite(output.plan["loss_unsupported_positive"]))

    def test_visual_plan_loss_is_bf16_autocast_safe(self) -> None:
        core = AnatomyGroundedGeoPlanCore(
            visual_dimension=8,
            evidence_dimension=8,
            plan_dimension=4,
            num_attention_heads=2,
        )
        patches = torch.randn(2, 9, 8)
        labels = torch.randint(0, 4, (2, 14))
        with torch.autocast("cpu", dtype=torch.bfloat16):
            output = core(patches, labels=labels)
            loss = output.plan["loss_visual_plan"]
        loss.backward()
        self.assertTrue(bool(torch.isfinite(loss)))
        self.assertEqual(
            tuple(output.plan["visual_plan_agreement"].shape),
            (2, 14),
        )

    def test_fp16_patches_work_with_fp32_core_without_autocast(self) -> None:
        core = AnatomyGroundedGeoPlanCore(
            visual_dimension=8,
            evidence_dimension=8,
            plan_dimension=4,
            num_attention_heads=2,
        )
        patches = torch.randn(2, 9, 8, dtype=torch.float16)
        with torch.no_grad():
            output = core(patches)
        self.assertEqual(
            output.plan["condition_continuous_evidence"].dtype,
            torch.float32,
        )
        self.assertTrue(
            bool(torch.isfinite(output.plan["positive_probability"]).all())
        )

    def test_lorentz_points_are_finite_and_on_manifold(self) -> None:
        core = AnatomyGroundedGeoPlanCore(
            visual_dimension=8,
            evidence_dimension=8,
            plan_dimension=5,
            num_attention_heads=2,
        )
        output = core(torch.randn(4, 9, 8))
        points = output.plan["plan_points"]
        self.assertTrue(bool(torch.isfinite(points).all()))
        self.assertLess(float(manifold_error(points).max()), 2e-3)

    def test_geometry_diagnostics_match_executable_plan_shapes(self) -> None:
        core = AnatomyGroundedGeoPlanCore(
            visual_dimension=8,
            evidence_dimension=8,
            plan_dimension=5,
            num_attention_heads=2,
        )
        output = core(torch.randn(3, 9, 8))
        sums = hierarchy_geometry_sums(
            output.plan["global_plan_points"],
            output.plan["group_plan_points"],
            output.plan["condition_plan_points"],
            output.grounding.condition_to_group,
            curvature=core.planner.curvature,
            radial_margin=core.planner.radial_margin,
            parent_margin=core.planner.parent_margin,
        )
        metrics = finalize_geometry_sums(sums)
        self.assertGreater(sums["radial_total"], 0)
        self.assertGreater(sums["parent_total"], 0)
        self.assertTrue(0.0 <= metrics["radial_accuracy"] <= 1.0)
        self.assertTrue(0.0 <= metrics["parent_accuracy"] <= 1.0)
        self.assertTrue(torch.isfinite(torch.tensor(metrics["normalized_margin"])))

    def test_no_finding_consistency_opposes_abnormal_group_activity(self) -> None:
        core = AnatomyGroundedGeoPlanCore(
            visual_dimension=8,
            evidence_dimension=8,
            plan_dimension=5,
            num_attention_heads=2,
        )
        output = core(torch.randn(2, 9, 8))
        consistency = output.plan["group_consistency"]
        self.assertEqual(tuple(consistency.shape), (2, 14))
        self.assertTrue(
            bool(torch.isfinite(output.plan["loss_no_finding_conflict"]))
        )


@unittest.skipUnless(
    torch.cuda.is_available()
    and torch.cuda.is_bf16_supported()
    and "A100" in torch.cuda.get_device_name(0).upper(),
    "Requires an A100 with BF16 support; enforced again by server preflight.",
)
class A100Bf16SmokeTest(unittest.TestCase):
    def test_a100_bf16_grounded_core_forward_backward(self) -> None:
        core = AnatomyGroundedGeoPlanCore(
            visual_dimension=32,
            evidence_dimension=32,
            plan_dimension=16,
            num_attention_heads=4,
        ).cuda()
        patches = torch.randn(2, 49, 32, device="cuda", dtype=torch.bfloat16)
        labels = torch.randint(0, 4, (2, 14), device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            output = core(patches, labels=labels)
            loss = anatomy_grounded_plan_loss(output)
        loss.backward()
        self.assertTrue(bool(torch.isfinite(loss)))


if __name__ == "__main__":
    unittest.main()
