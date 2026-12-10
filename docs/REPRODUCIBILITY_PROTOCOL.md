# GeoPlan-MLLM Reproducibility Protocol

## Method and evaluation contract

Training is organized into three stages:

1. Stage A adapts the report generator with rank-8 LoRA and selects a parent
   checkpoint by free-generation validation metrics.
2. Stage B freezes the report pathway and learns the global, group, and
   observation Lorentz clinical plan. The full validation script calibrates
   condition thresholds on validation data.
3. Stage C freezes state induction, anatomy grounding, Lorentz anchors, and
   authorization, then trains the condition-evidence projections and rank-4
   decoder adapters by full-report language modeling under predicted
   authorization.

Formal inference is image-only. Reference reports, reference labels, oracle
plans, prior studies, and clinical indication are not model inputs. Training,
calibration, and checkpoint selection use the training and validation splits.

The Stage C contract is explicitly locked to:

```yaml
language_objective: full_report_predicted_authorization_v1
credit_mode: all_predicted_authorization_v1
parent_preservation_weight: 0.0
```

## Preflight

Before training on the A100 server, run:

```bash
bash scripts/run_faithful_preflight.sh
```

The preflight checks the registered configuration, required asset paths,
annotation and usable-sample counts, and validation manifest, then runs unit
tests. For external LLaVA-Rad source, it checks the required module layout and
compares the Git revision when available. The full training and validation
script also runs `tools/preflight_a100_bf16.py` for an A100/BF16 smoke check.

## Resume semantics

`--max-samples` is the cumulative target for a stage. A checkpoint stores the
sampler schema and cursor, dataset size, gradient accumulation, optimizer, and
Python, NumPy, PyTorch, and CUDA random states. Resume restores the optimizer,
random states, and sampler position, and checks the configuration, dataset
size, sampler settings, gradient accumulation, and learning-rate schedule.

The corrected execution-training scope uses checkpoint schema v4. A v3
Stage-A or Stage-B checkpoint may still be loaded as parent weights because
its planner state is valid. A v3 Stage-C checkpoint must not be evaluated or
resumed: rerun Stage C so that the condition-evidence projections are learned
with the decoder adapters.

## Released optimization schedule

The YAML configurations are the authoritative machine-readable schedule for
this release. They register seed 42, AdamW, natural sampling, Stage A/B/C
budgets of `3/8/3` complete usable-training passes, and learning rates of
`2e-5/1e-4/2e-5`. Training uses micro-batch 1, 16-step accumulation, 500
optimizer-update linear warmup followed by cosine decay, weight decay 0.01,
and gradient clipping at 1.0. The planner weights global/group/observation
state CE by `1/1/1`, consistency by `0.1`, radial geometry by `0.05`, the
parent relation inside geometry by `2.0`, and visual-plan agreement by `0.1`.
Both geometry margins are `0.20`. Smoke configurations validate interfaces and numerical
stability only; they do not produce paper results.
