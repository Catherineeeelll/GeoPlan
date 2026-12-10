# GeoPlan-MLLM

Code for the paper *GeoPlan: Geometric Clinical Planning for Radiology
Report Generation*.

GeoPlan-MLLM introduces an explicit clinical plan between image
understanding and report generation through three connected components.

* **Clinical state induction.** Anatomy-group and observation queries
  retrieve spatial image evidence and predict global, group, and observation
  states. State-anchor compatibility participates directly in categorical
  prediction, allowing the admissible state anchors to be learned jointly
  with the state classifiers.
* **Lorentz clinical planning.** Patient-specific global, group, and
  observation plan points are constructed from state probabilities and
  learnable Lorentz anchors. Radial and parent-relation objectives organize
  the three-level clinical hierarchy.
* **Condition-local execution.** Validation-calibrated gates authorize
  supported findings, while lightweight decoder adapters inject local visual
  evidence for the authorized conditions during report generation.

## Installation

We use Python 3.10, PyTorch, and a CUDA-capable GPU. Set up the environment as
follows.

```
conda env create -f environment.yml
conda activate geoplan-mllm
pip install -e ".[eval]"
```

METEOR evaluation also requires a Java runtime.

## Dataset Preparation

GeoPlan-MLLM is trained and evaluated on **MIMIC-CXR** using the PromptMRG
annotation split. Two dataset artifacts are required.

1. The MIMIC-CXR-JPG images, available from
   [PhysioNet](https://physionet.org/content/mimic-cxr-jpg/2.0.0/) after
   completing its credentialed-access requirements. The pre-resized images
   distributed by [R2Gen](https://github.com/zhjohnchan/R2Gen) are also
   compatible when their paths match the annotation.
2. The PromptMRG-format annotation file
   `mimic_annotation_promptmrg.json`, available from the
   [PromptMRG release](https://drive.google.com/file/d/1qR7EJkiBdHPrskfikz2adL-p9BjMRXup/view?usp=sharing).

The annotation contains 270,790 training, 2,130 validation, and 3,858 test
image-report entries. Findings normalization excludes 45 training entries
whose target text becomes empty, leaving 270,745 training entries for
optimization. No validation or test entry is removed.

## Backbone and Evaluation Assets

The following external assets are required.

1. [LLaVA-Rad](https://huggingface.co/microsoft/llava-rad) pretrained weights.
2. [Vicuna-7B-v1.5](https://huggingface.co/lmsys/vicuna-7b-v1.5) base weights.
3. A local BioMedBERT snapshot used by the LLaVA-Rad backend.
4. The `chexbert.pth` checkpoint from the
   [CheXbert release](https://drive.google.com/file/d/1Qj5yM62FlASGRnW1hH0DDtCENuqGtt7L/view).
5. A local
   [BERT-base-uncased](https://huggingface.co/google-bert/bert-base-uncased)
   snapshot used by the CheXbert evaluator.

The LLaVA-Rad source code is also required by the backend wrapper. Register
the source revision used by this release as follows.

```
export ASSET_ROOT=/mnt/data/GeoPlan-MLLM
git clone https://github.com/microsoft/LLaVA-Rad.git \
  "${ASSET_ROOT}/third_party/llava-rad"
git -C "${ASSET_ROOT}/third_party/llava-rad" checkout \
  1fc44096cc5766c28d8a3329240c8423100ce3df
```

## Recommended Layout

The supplied scripts use the following layout by default.

```
GeoPlan-MLLM
|-- data
|   `-- mimic_cxr
|       |-- mimic_annotation_promptmrg.json
|       `-- images
|           |-- p10
|           |-- p11
|           `-- ...
|-- third_party
|   `-- llava-rad
|-- model_assets
|   |-- llava-rad
|   |-- vicuna-7b-v1.5
|   `-- biomedbert
`-- external_assets
    |-- chexbert
    |   `-- chexbert.pth
    `-- bert-base-uncased
```

For a different layout, set the corresponding paths in
`configs/paper_locked_base.yaml` or export the `GEOPLAN_*` path variables used
by the shell scripts.

## Preflight Checks

Run the source checks after installation.

```
python tools/preflight_faithful_rebuild.py
python -m pytest tests -q -rs
```

After the data and model assets are in place, run the asset and configuration
checks and unit tests.

```
bash scripts/run_faithful_preflight.sh
```

## Training

Run the three-stage training and validation script as follows.

```
ASSET_ROOT=/mnt/data/GeoPlan-MLLM \
bash scripts/run_faithful_full_validation.sh 2>&1 | \
tee faithful_validation.log
```

The script runs the stages in the following order.

1. **Stage A — Report adaptation.** Trains the report-generation LoRA on the
   frozen LLaVA-Rad backbone.
2. **Stage B — Lorentz planner learning.** Trains clinical state induction,
   anatomy grounding, Lorentz planning, and validation-based authorization
   calibration while the report pathway remains frozen.
3. **Stage C — Condition execution.** Trains the condition-local execution
   projections and decoder adapters under predicted authorization.

The YAML files under `configs/` define the optimization and decoding settings
for each stage. Outputs are written under `outputs/`.

## Evaluation

The pipeline selects checkpoints and calibrates condition thresholds on the
validation split. The final test evaluation uses the frozen Stage-C checkpoint,
threshold policy, candidate lock, and decoding configuration.

```
python main_eval_geoplan_mllm.py \
  --config configs/stage_c_condition_execution.yaml \
  --checkpoint /path/to/frozen_stage_c.pt \
  --mode stage-c-candidate \
  --split test \
  --threshold-policy /path/to/frozen_threshold_policy.json \
  --candidate-lock /path/to/locked_validation_candidate.json \
  --output /path/to/final_test_metrics.json
```

The evaluation reports BLEU, METEOR, ROUGE-L, CheXbert clinical efficacy,
report-level omission, finding precision, and report-level No Finding conflict.
Planner-side hierarchy diagnostics are reported separately under `plan_...`
metric names.

## Acknowledgment

We thank the authors of the following projects, on which this code depends.

* [LLaVA-Rad](https://github.com/microsoft/LLaVA-Rad)
* [PromptMRG](https://github.com/jhb86253817/PromptMRG)
* [R2Gen](https://github.com/zhjohnchan/R2Gen)
* [CheXbert](https://github.com/stanfordmlgroup/CheXbert)

Third-party code and model assets remain subject to their original licenses
and access conditions. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for
details. The original code in this repository is released under
[LICENSE](LICENSE).
