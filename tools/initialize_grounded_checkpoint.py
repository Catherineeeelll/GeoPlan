#!/usr/bin/env python
"""Create a zero-update GeoPlan checkpoint from official model assets."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from geoplan_mllm.config import load_config
from geoplan_mllm.grounded_checkpoint import (
    checkpoint_payload,
    save_grounded_checkpoint,
)
from geoplan_mllm.integrity import verify_official_llava_rad
from geoplan_mllm.runtime import build_model, seed_everything


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--load-4bit", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Model initialization requires CUDA")
    config = load_config(args.config)
    seed_everything(int(config["experiment"]["seed"]))
    model = build_model(config, load_4bit=args.load_4bit)
    model.configure_trainable_stage("A")
    third_party = verify_official_llava_rad(
        config["model"]["source_root"]
    )
    if not third_party["untouched"]:
        raise RuntimeError(f"Third-party mismatch: {third_party['failures']}")
    payload = checkpoint_payload(model, config=config, stage="A", samples_seen=0)
    output = Path(args.output).resolve()
    save_grounded_checkpoint(output, payload)
    print(f"[GeoPlan] zero-update independent lineage checkpoint={output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
