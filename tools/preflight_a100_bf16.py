#!/usr/bin/env python
"""Fail closed unless the server can run the registered A100/BF16 smoke test."""

from __future__ import annotations

import json
import os

import torch

from geoplan_mllm.grounded_core import (
    AnatomyGroundedGeoPlanCore,
    anatomy_grounded_plan_loss,
)
from geoplan_mllm.integrity import verify_official_llava_rad


def main() -> int:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    name = torch.cuda.get_device_name(0)
    if "A100" not in name.upper():
        raise RuntimeError(f"Registered server hardware is A100; found {name}")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA device does not support BF16")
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
    if not bool(torch.isfinite(loss)):
        raise RuntimeError("BF16 grounded core produced a non-finite loss")
    source_root = os.environ.get(
        "GEOPLAN_LLAVA_SOURCE_ROOT", "third_party/llava-rad"
    )
    audit = verify_official_llava_rad(source_root)
    if not audit["untouched"]:
        raise RuntimeError(f"Third-party source mismatch: {audit['failures']}")
    print(
        json.dumps(
            {
                "schema": "geoplan_a100_bf16_preflight_v1",
                "passed": True,
                "device": name,
                "loss": float(loss.detach()),
                "llava_rad_registered_commit": audit["official_commit"],
                "llava_rad_detected_commit": audit["detected_commit"],
                "test_accessed": False,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
