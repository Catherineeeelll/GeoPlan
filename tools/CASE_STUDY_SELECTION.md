# GeoPlan case-study candidate selection

`select_case_study_candidates.py` performs deterministic, study-keyed screening
of matched backbone and GeoPlan reports. It does not train, decode, change model
weights, rewrite reports, or invent missing plan fields. Every selected row has
`requires_manual_review=true`.

## Recommended: Ground-Truth-first two-case mode

When the matched prediction JSONL files already contain `study_id`, `reference`,
`prediction`, and `image_id`, no annotation or manifest is needed. The selector:

1. scans each Ground Truth `reference` for explicit positive finding phrases;
2. rejects negated, resolved, historical, and uncertain mentions such as
   `no pneumothorax`, `resolved edema`, `history of pneumonia`, and
   `cannot be excluded`;
3. corroborates each retained phrase with the saved reference CheXbert states;
4. checks that a Backbone omission is recovered in both the GeoPlan CheXbert
   states and the visible GeoPlan report wording;
5. rejects candidates whose unsupported-positive count increases; and
6. writes exactly one focused case and one multi-finding case.

The minimal command is:

```bash
python tools/select_case_study_candidates.py \
  --backbone-preds /path/to/val_full_backbone.jsonl \
  --geoplan-preds /path/to/val_full_geoplan.jsonl \
  --split val \
  --output-dir outputs/case_study_candidates
```

Each JSONL should have its same-stem `.chexbert_states.npz` beside it. Use
`--backbone-label-cache` and `--geoplan-label-cache` only when the sidecars are
stored elsewhere.

This mode writes only:

- `selected_cases.json`, containing exactly two complete audit rows;
- `selected_cases.md`, for direct manual reading; and
- `selection_audit.json`, containing alignment and exclusion counts.

The images are requested only after these two rows have been selected. They are
not used to choose the initial candidates.

## Repository schemas verified

The selector follows these release sources.

- `geoplan_mllm/data.py`
  - `load_annotations()` accepts a combined split JSON, a split-specific JSON,
    or configured split files.
  - PromptMRG rows are normalized from `image_path`/`image`/`images`,
    `report` (or assistant conversation), and `labels`.
  - `promptmrg_first14_explicit_v1` explicitly maps a 14- or 18-value
    PromptMRG label sequence to its first canonical 14 states. It is not silent
    truncation.
  - Training/evaluation obtains the reference from the annotation `report`.
    The case-study selector preserves that source string verbatim in
    `ground_truth_report_full`; it does not apply the training cleaner there.
- `geoplan_mllm/protocol.py` and `geoplan_mllm/runtime.py`
  - A locked manifest is an object with `indices`, split metadata, and
    deduplication metadata. It has no report or labels, so it must be combined
    with the source annotation using `--annotation`.
  - Protocol identity checks bind `manifest_index`, `study_id`, optional
    `report_id`, and `image_id`/image locator.
- `main_eval_geoplan_mllm.py`
  - The matched Stage-A backbone and Stage-C GeoPlan JSONL schema is currently
    `study_id`, `manifest_index`, `reference`, `prediction`,
    `formal_inference`, and `reference_plan_used`.
  - `reference` is the evaluation-normalized annotation report. The selector
    validates it against the raw annotation report using the repository's
    `promptmrg_mimic_clean_report_v1` normalizer.
- `geoplan_mllm/evaluation/chexbert.py`
  - A prediction sidecar is `*.chexbert_states.npz` with
    `reference_states[N,14]` and `prediction_states[N,14]`.
  - This repository sidecar has no identifiers. The selector permits it only
    when it is explicitly/automatically bound to its exact prediction file,
    verifies its row count and shape, attaches each state row to that
    prediction record, and then performs cross-file joins by stable IDs.
- `geoplan_mllm/plan_schema.py`
  - State order is `blank=0`, `positive=1`, `negative=2`, `uncertain=3`.
  - The canonical condition order is:
    `ENLARGED_CARDIOMEDIASTINUM`, `CARDIOMEGALY`, `LUNG_OPACITY`,
    `LUNG_LESION`, `EDEMA`, `CONSOLIDATION`, `PNEUMONIA`, `ATELECTASIS`,
    `PNEUMOTHORAX`, `PLEURAL_EFFUSION`, `PLEURAL_OTHER`, `FRACTURE`,
    `SUPPORT_DEVICES`, `NO_FINDING`.
  - The five parent groups are:
    - `CARDIOMEDIASTINAL`: enlarged cardiomediastinum, cardiomegaly
    - `PULMONARY`: lung opacity, lung lesion, edema, consolidation,
      pneumonia, atelectasis
    - `PLEURAL`: pneumothorax, pleural effusion, pleural other
    - `MUSCULOSKELETAL`: fracture
    - `DEVICES`: support devices
  - Only indices 0-12 are abnormal observation anchors. `NO_FINDING` is index
    13 and is not a child/abnormal Lorentz anchor.
- `geoplan_mllm/grounded_core.py` and
  `geoplan_mllm/grounded_planner.py`
  - `readable_audit_plan()` is the existing readable structured renderer.
  - Formal selection uses the calibrated triple AND gate:
    positive probability, grounding confidence, and execution reliability.
  - `apply_grounded_gate()` flags a hierarchy conflict when `NO_FINDING` is
    positive and a non-device group has active probability at least 0.5;
    authorization conflicts require an authorized pathology observation.
    Support Devices alone may coexist with No Finding. The separate report
    NF-C metric retains the paper's definition, including Support Devices.
- Stage-B planner export
  - Its NPZ can contain `positive_probability`, `visual_plan_agreement`,
    `cross_level_support`, `targets`, `no_finding_target`,
    `no_finding_positive`, `no_finding_hierarchy_consistency`,
    `no_finding_conflict_probability`, `no_finding_hierarchy_conflict`, and
    optional `active_mask`. `cross_level_support` contains only the thirteen
    abnormal observations and is not defined for No Finding.
  - Its companion JSON supplies `locked_manifest_indices`. The selector uses
    those explicit source indices to recover study identity; it does not join
    Stage-B arrays to reports merely by row number.

There is no findings-section parser in the release repository. Therefore
`ground_truth_findings` is populated only from an explicit input `findings`
field; otherwise it is an empty string. `--reports-root` is used only when the
manifest/annotation has no report: an explicit report path is preferred,
otherwise exactly one `s<study_id>.txt`/`<study_id>.txt` must exist under the
root.

## Current export limitations

The Stage-C JSONL export retains `audit_plan` and `image_id`. The active
decisions are represented by each abnormal observation's `execute` field in
the audit plan. It does not currently export `subject_id`, `image_path`, or a
separate top-level `gate_strength` vector.

Consequently, these optional fields remain null/empty unless supplied through
`--plan-dump`:

- subject identifier and image path;
- a separate per-condition gate-strength vector;
- explicitly saved Lorentz anchor selections.

For a complete final case figure, server inference should export, per record:
`study_id`, `subject_id`, `manifest_index`, `image_id`/`dicom_id`,
`image_path`, `audit_plan`, `active_condition_mask`, `gate_strength`,
`condition_state_ids`, `group_state_ids` if used, and any real global-state
prediction if the checkpoint exposes one. Do not derive or fill a global state
when it was not exported.

`selected_anchors` is preserved only if an input dump explicitly contains it.
An active condition is not relabeled as a saved Lorentz anchor selection.

## Alignment and clinical-label rules

The annotation is first collapsed to one study only when duplicate image rows
have equivalent reports and identical labels. All DICOM IDs and image paths are
retained. Different reports/labels under the same study are an error.

Cross-source joins try, in order:

1. unique `study_id`;
2. unique `study_id + subject_id`;
3. unique DICOM-ID tuple.

Prediction duplicates, reference mismatches, wrong split declarations, and
inconsistent `manifest_index` values fail loudly. For a combined annotation,
selected study IDs are also checked against the other train/validation/test
lists. Unmatched keys and their reasons are printed and saved.

Clinical state priority is:

1. keyed consolidated label cache;
2. the matched backbone/GeoPlan CheXbert sidecar;
3. annotation labels for ground truth only;
4. the repository CheXbert labeler, if local assets are explicitly available.

The tool never downloads a model. Missing label assets cause a clear error.
Normal-template regexes are used only as wording signals. They never determine
an abnormality, omission, recovery, unsupported finding, or No Finding
clinical state. The audit separately records label-based and wording-based
No Finding conflicts; the aggregate conflict is true if either is present
against an abnormal ground truth.

## Candidate rules and scores

Case A enforces: abnormal GT, GT No Finding not positive, 1-2 positive
abnormal observations, a backbone omission, an auditable normal-template or
No Finding signal, at least one GeoPlan recovery, zero unsupported GeoPlan
positives, and no GeoPlan No Finding conflict. If corresponding plan fields
exist, contradictory global/group/condition/No Finding states are hard
exclusions.

Its score is:

```text
10 * recovered_count
+ 4 * normal_template_match
+ 4 * backbone_no_finding_conflict
+ 3 * exactly_one_gt_positive
+ 2 * exactly_one_backbone_omission
+ 2 * preferred_real_ontology_target
+ 4 * available_plan_alignment
```

Case B enforces: abnormal GT, GT No Finding not positive, at least three
positive abnormalities across at least two groups, a backbone omission,
strictly greater GeoPlan GT recovery, and a true-positive gain larger than the
unsupported-positive increase. GeoPlan unsupported positives are additionally
capped at `max(1, floor(gt_positive_count / 2))`. Available plan data must
support at least two selected groups and the GeoPlan-only recoveries.

Its score is:

```text
8 * geoplan_only_recovery_count
+ 3 * (gt_group_count - 1)
+ 2 * max(backbone_missed_count - 1, 0)
+ 3 * zero_unsupported_geoplan
- 4 * unsupported_geoplan_count
- 2 * unsupported_increase_over_backbone
+ 3 * preferred_actual_group_combination
+ 4 * available_plan_alignment
+ 1 * backbone_no_finding_conflict
```

No report length, BLEU, or other presentation-oriented metric is used.
Ranking is deterministic: descending score, then ascending `study_id`.
`--seed` is recorded as selection provenance; no random tie break is used.

## Input formats

`--manifest`, predictions, keyed label caches, and JSON plan dumps accept
JSON, JSONL, or CSV. JSON/CSV list/dict cells may be JSON-encoded strings.
`--plan-dump` also accepts a Stage-B NPZ with its same-stem JSON companion.
When a future GeoPlan prediction JSONL embeds `audit_plan`, active masks,
states, or gates directly, the selector consumes those fields automatically
without requiring `--plan-dump`.

Additional options needed by actual release formats:

- `--annotation`: source annotation for a locked indices manifest;
- `--backbone-label-cache` and `--geoplan-label-cache`: bind the two unkeyed
  repository CheXbert sidecars explicitly;
- `--chexbert-checkpoint`, `--bert-path`, `--label-device`, and
  `--label-batch-size`: run the existing local labeler only when a cache is
  missing.

`--label-cache` is reserved for a keyed consolidated cache. A consolidated NPZ
must contain `study_ids` plus any of `ground_truth_states`,
`backbone_states`, and `geoplan_states`. A JSON/JSONL/CSV cache uses one record
per `study_id` with those fields.

## Advanced manifest-driven commands

The released clean repository contains no dataset-specific manifest. Unless a
final test manifest has separately been created and frozen on the server, pass
the combined PromptMRG annotation directly as `--manifest`. The selector reads
only its requested `test` list,
collapses equivalent multi-image rows by stable study ID, and audits overlap
against the train/validation lists.

Inspect the server test inputs without selecting cases:

```bash
python tools/select_case_study_candidates.py \
  --manifest /mnt/data/GeoPlan-MLLM/data/mimic_cxr/mimic_annotation_promptmrg.json \
  --backbone-preds outputs/final_test/backbone/test.jsonl \
  --geoplan-preds outputs/final_test/geoplan/test.jsonl \
  --split test \
  --output-dir outputs/case_study_inspect \
  --inspect-only
```

Run actual screening with matched CheXbert sidecars and an optional plan dump:

```bash
python tools/select_case_study_candidates.py \
  --manifest /mnt/data/GeoPlan-MLLM/data/mimic_cxr/mimic_annotation_promptmrg.json \
  --backbone-preds outputs/final_test/backbone/test.jsonl \
  --geoplan-preds outputs/final_test/geoplan/test.jsonl \
  --backbone-label-cache outputs/final_test/backbone/test.chexbert_states.npz \
  --geoplan-label-cache outputs/final_test/geoplan/test.chexbert_states.npz \
  --plan-dump outputs/final_test/geoplan/test.plan.jsonl \
  --images-root /mnt/data/GeoPlan-MLLM/data/mimic_cxr/images \
  --split test \
  --output-dir outputs/case_study_candidates \
  --top-k 20 \
  --seed 42
```

Omit `--plan-dump` when it does not exist; report-level selection remains
valid, while plan fields stay null/empty and plan alignment is recorded as
unavailable.

## Outputs

Normal selection writes:

- `case_a_candidates.csv`
- `case_b_candidates.csv`
- `selected_cases.json` (recommended top one from each non-empty class)
- `selected_cases_readable.txt`
- `selection_audit.json`
- `schema_report.json`

`--inspect-only` writes only the two audit JSON files and never selects a case.
The CSV files contain the full report texts, states, omissions/recoveries,
unsupported findings, plan fields, scoring components, and selection reasons.
