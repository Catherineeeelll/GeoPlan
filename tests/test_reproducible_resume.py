from __future__ import annotations

import random
import unittest

import numpy as np
import torch

from geoplan_mllm.protocol import semantic_config_payload
from geoplan_mllm.runtime import (
    DeterministicEpochSampler,
    capture_rng_state,
    restore_rng_state,
)


class ReproducibleResumeTests(unittest.TestCase):
    def test_sampler_resume_continues_without_replaying_prefix(self) -> None:
        dataset = list(range(11))
        sampler = DeterministicEpochSampler(dataset, seed=42)
        sampler.set_samples_seen(0)
        first_epoch = list(sampler)

        sampler.set_samples_seen(4)
        self.assertEqual(list(sampler), first_epoch[4:])

        sampler.set_samples_seen(len(dataset))
        second_epoch = list(sampler)
        expected = torch.randperm(
            len(dataset), generator=torch.Generator().manual_seed(43)
        ).tolist()
        self.assertEqual(second_epoch, expected)
        self.assertNotEqual(first_epoch, second_epoch)

    def test_rng_state_round_trip(self) -> None:
        random.seed(42)
        np.random.seed(42)
        torch.manual_seed(42)
        state = capture_rng_state()
        expected = (random.random(), float(np.random.rand()), torch.rand(3))

        random.seed(7)
        np.random.seed(7)
        torch.manual_seed(7)
        restore_rng_state(state)
        actual = (random.random(), float(np.random.rand()), torch.rand(3))

        self.assertEqual(actual[0], expected[0])
        self.assertEqual(actual[1], expected[1])
        self.assertTrue(torch.equal(actual[2], expected[2]))

    def test_config_hash_ignores_runtime_paths_only(self) -> None:
        left = {
            "project_root": "/workstation/geoplan",
            "experiment": {"seed": 42, "output_dir": "/tmp/a"},
            "data": {
                "annotation": "/data/a/annotation.json",
                "image_root": "/data/a/images",
            },
            "stage_c": {"learning_rate": 1e-4},
        }
        right = {
            "project_root": "/server/geoplan",
            "experiment": {"seed": 42, "output_dir": "/mnt/run"},
            "data": {
                "annotation": "/mnt/data/annotation.json",
                "image_root": "/mnt/data/images",
            },
            "stage_c": {"learning_rate": 1e-4},
        }
        self.assertEqual(semantic_config_payload(left), semantic_config_payload(right))
        right["stage_c"]["learning_rate"] = 2e-4
        self.assertNotEqual(semantic_config_payload(left), semantic_config_payload(right))
        self.assertNotIn("annotation", semantic_config_payload(left)["data"])


if __name__ == "__main__":
    unittest.main()
