#!/usr/bin/env bash
# Full validation-only reconstruction. It intentionally never evaluates test.
set -euo pipefail
shopt -s nullglob

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
export PYTHONPATH="${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

PYTHON="${PYTHON:-python}"
ASSET_ROOT="${ASSET_ROOT:-/mnt/data/GeoPlan-MLLM}"
RUN_ROOT="${RUN_ROOT:-${ROOT}/outputs/faithful_rebuild_seed42}"

export GEOPLAN_DATA_ROOT="${GEOPLAN_DATA_ROOT:-${ASSET_ROOT}/data}"
export GEOPLAN_ANN_PATH="${GEOPLAN_ANN_PATH:-${GEOPLAN_DATA_ROOT}/mimic_cxr/mimic_annotation_promptmrg.json}"
export GEOPLAN_IMAGE_ROOT="${GEOPLAN_IMAGE_ROOT:-${GEOPLAN_DATA_ROOT}/mimic_cxr/images}"
export GEOPLAN_LLAVA_RAD_PATH="${GEOPLAN_LLAVA_RAD_PATH:-${ASSET_ROOT}/model_assets/llava-rad}"
export GEOPLAN_VICUNA_PATH="${GEOPLAN_VICUNA_PATH:-${ASSET_ROOT}/model_assets/vicuna-7b-v1.5}"
export GEOPLAN_BIOMEDBERT_PATH="${GEOPLAN_BIOMEDBERT_PATH:-${ASSET_ROOT}/model_assets/biomedbert}"
export GEOPLAN_CHEXBERT_PATH="${GEOPLAN_CHEXBERT_PATH:-${ASSET_ROOT}/external_assets/chexbert/chexbert.pth}"
export GEOPLAN_BERT_PATH="${GEOPLAN_BERT_PATH:-${ASSET_ROOT}/external_assets/bert-base-uncased}"
export GEOPLAN_LLAVA_SOURCE_ROOT="${GEOPLAN_LLAVA_SOURCE_ROOT:-${ASSET_ROOT}/third_party/llava-rad}"

CONFIG_A="configs/stage_a_report_adaptation.yaml"
CONFIG_B="configs/stage_b_lorentz_planner.yaml"
CONFIG_C="configs/stage_c_condition_execution.yaml"
BASE="${RUN_ROOT}/baseline"
STAGE_A="${RUN_ROOT}/stage_a"
STAGE_B="${RUN_ROOT}/stage_b"
STAGE_C="${RUN_ROOT}/stage_c"
GATES="${RUN_ROOT}/gates"
mkdir -p "${BASE}" "${STAGE_A}" "${STAGE_B}" "${STAGE_C}" "${GATES}"

echo "[GeoPlan] fail-closed source, asset, split, unit-test and BF16 preflight"
bash scripts/run_faithful_preflight.sh
"${PYTHON}" tools/preflight_a100_bf16.py

echo "[GeoPlan] matched zero-update parent"
"${PYTHON}" tools/initialize_grounded_checkpoint.py \
  --config "${CONFIG_A}" --output "${BASE}/zero_update_stage_a.pt"
"${PYTHON}" main_eval_geoplan_mllm.py \
  --config "${CONFIG_A}" --checkpoint "${BASE}/zero_update_stage_a.pt" \
  --mode stage-a-parent --split val --max-samples 128 \
  --output "${BASE}/val128.json"
"${PYTHON}" main_eval_geoplan_mllm.py \
  --config "${CONFIG_A}" --checkpoint "${BASE}/zero_update_stage_a.pt" \
  --mode stage-a-parent --split val --output "${BASE}/val_full.json"

echo "[GeoPlan] Stage A: three registered complete train passes"
"${PYTHON}" main_train_geoplan_mllm.py \
  --config "${CONFIG_A}" --stage A --output-dir "${STAGE_A}/train"

stage_a_candidates=()
stage_a_checkpoints=("${STAGE_A}/train"/checkpoint_*.pt)
[[ ${#stage_a_checkpoints[@]} -gt 0 ]] || { echo "No Stage-A checkpoints found" >&2; exit 2; }
for checkpoint in "${stage_a_checkpoints[@]}"; do
  stem="$(basename "${checkpoint}" .pt)"
  metrics="${STAGE_A}/${stem}_val128.json"
  "${PYTHON}" main_eval_geoplan_mllm.py \
    --config "${CONFIG_A}" --checkpoint "${checkpoint}" \
    --mode stage-a-parent --split val --max-samples 128 --output "${metrics}"
  stage_a_candidates+=(--candidate "${checkpoint}=${metrics}")
done
"${PYTHON}" tools/select_stage_a_checkpoint.py \
  --config "${CONFIG_A}" --baseline "${BASE}/val128.json" \
  "${stage_a_candidates[@]}" --output "${STAGE_A}/selection.json"
STAGE_A_PARENT="$(tr -d '\r\n' < "${STAGE_A}/selection.checkpoint.txt")"
"${PYTHON}" main_eval_geoplan_mllm.py \
  --config "${CONFIG_A}" --checkpoint "${STAGE_A_PARENT}" \
  --mode stage-a-parent --split val --max-samples 128 \
  --output "${STAGE_A}/selected_parent_val128.json"
"${PYTHON}" main_eval_geoplan_mllm.py \
  --config "${CONFIG_A}" --checkpoint "${STAGE_A_PARENT}" \
  --mode stage-a-parent --split val --output "${STAGE_A}/selected_parent_val_full.json"
"${PYTHON}" tools/require_stage_gate.py \
  --gate A --config "${CONFIG_A}" --baseline "${BASE}/val_full.json" \
  --metrics "${STAGE_A}/selected_parent_val_full.json" \
  --output "${GATES}/stage_a.json"

echo "[GeoPlan] Stage B: eight registered complete train passes"
"${PYTHON}" main_train_geoplan_mllm.py \
  --config "${CONFIG_B}" --stage B --parent-checkpoint "${STAGE_A_PARENT}" \
  --output-dir "${STAGE_B}/train"
stage_b_metric_args=()
stage_b_checkpoints=("${STAGE_B}/train"/checkpoint_*.pt)
[[ ${#stage_b_checkpoints[@]} -gt 0 ]] || { echo "No Stage-B checkpoints found" >&2; exit 2; }
for checkpoint in "${stage_b_checkpoints[@]}"; do
  stem="$(basename "${checkpoint}" .pt)"
  metrics="${STAGE_B}/${stem}_val_full.json"
  "${PYTHON}" main_eval_geoplan_mllm.py \
    --config "${CONFIG_B}" --checkpoint "${checkpoint}" \
    --mode stage-b-planner --split val --output "${metrics}"
  stage_b_metric_args+=(--candidate "${metrics}")
done
"${PYTHON}" tools/select_stage_b_checkpoint.py \
  "${stage_b_metric_args[@]}" --output "${STAGE_B}/selection.json"
STAGE_B_PARENT="$(tr -d '\r\n' < "${STAGE_B}/selection.checkpoint.txt")"
"${PYTHON}" main_eval_geoplan_mllm.py \
  --config "${CONFIG_B}" --checkpoint "${STAGE_B_PARENT}" \
  --mode stage-b-planner --split val --output "${STAGE_B}/val_full_for_calibration.json"
"${PYTHON}" tools/calibrate_grounded_policy.py \
  --config "${CONFIG_B}" \
  --planner-npz "${STAGE_B}/val_full_for_calibration.npz" \
  --planner-metadata "${STAGE_B}/val_full_for_calibration.json" \
  --checkpoint "${STAGE_B_PARENT}" \
  --output "${STAGE_B}/threshold_policy.json"
"${PYTHON}" main_eval_geoplan_mllm.py \
  --config "${CONFIG_B}" --checkpoint "${STAGE_B_PARENT}" \
  --mode stage-b-planner --split val \
  --threshold-policy "${STAGE_B}/threshold_policy.json" \
  --save-attention-maps --output "${STAGE_B}/val_full_planner.json"
"${PYTHON}" tools/audit_stage_b_ceiling.py \
  --parent-jsonl "${STAGE_A}/selected_parent_val_full.jsonl" \
  --parent-states "${STAGE_A}/selected_parent_val_full.chexbert_states.npz" \
  --planner-npz "${STAGE_B}/val_full_planner.npz" \
  --planner-metadata "${STAGE_B}/val_full_planner.json" \
  --threshold-policy "${STAGE_B}/threshold_policy.json" \
  --output "${STAGE_B}/val_full_ceiling.json"
"${PYTHON}" tools/require_stage_gate.py \
  --gate B --config "${CONFIG_B}" --metrics "${STAGE_B}/val_full_ceiling.json" \
  --output "${GATES}/stage_b.json"

echo "[GeoPlan] Stage C pilot through the registered 500-update warmup"
"${PYTHON}" main_train_geoplan_mllm.py \
  --config "${CONFIG_C}" --stage C \
  --parent-checkpoint "${STAGE_B_PARENT}" \
  --threshold-policy "${STAGE_B}/threshold_policy.json" \
  --max-samples 8000 --output-dir "${STAGE_C}/pilot"
"${PYTHON}" tools/probe_grounded_executor.py \
  --config "${CONFIG_C}" --checkpoint "${STAGE_C}/pilot/checkpoint_final.pt" \
  --threshold-policy "${STAGE_B}/threshold_policy.json" \
  --samples 128 --output "${STAGE_C}/pilot_probe128.json"
"${PYTHON}" tools/require_stage_gate.py \
  --gate C-probe --config "${CONFIG_C}" --metrics "${STAGE_C}/pilot_probe128.json" \
  --output "${GATES}/stage_c_pilot_probe.json"
"${PYTHON}" main_eval_geoplan_mllm.py \
  --config "${CONFIG_C}" --checkpoint "${STAGE_C}/pilot/checkpoint_final.pt" \
  --mode stage-c-candidate --split val --max-samples 128 \
  --threshold-policy "${STAGE_B}/threshold_policy.json" \
  --output "${STAGE_C}/pilot_val128.json"
"${PYTHON}" tools/require_stage_gate.py \
  --gate C-512 --config "${CONFIG_C}" \
  --baseline "${STAGE_A}/selected_parent_val128.json" \
  --metrics "${STAGE_C}/pilot_val128.json" \
  --output "${GATES}/stage_c_pilot_generation.json"

echo "[GeoPlan] Stage C: three registered complete passes; exact resume starts after warmup"
"${PYTHON}" main_train_geoplan_mllm.py \
  --config "${CONFIG_C}" --stage C \
  --resume "${STAGE_C}/pilot/checkpoint_final.pt" \
  --threshold-policy "${STAGE_B}/threshold_policy.json" \
  --output-dir "${STAGE_C}/full"

stage_c_candidates=("${STAGE_C}/pilot/checkpoint_final.pt")
stage_c_full_checkpoints=("${STAGE_C}/full"/checkpoint_*.pt)
[[ ${#stage_c_full_checkpoints[@]} -gt 0 ]] || { echo "No Stage-C full checkpoints found" >&2; exit 2; }
for checkpoint in "${stage_c_full_checkpoints[@]}"; do
  stage_c_candidates+=("${checkpoint}")
done
stage_c_metric_args=()
for checkpoint in "${stage_c_candidates[@]}"; do
  stem="$(basename "$(dirname "${checkpoint}")")_$(basename "${checkpoint}" .pt)"
  metrics="${STAGE_C}/${stem}_val128.json"
  "${PYTHON}" main_eval_geoplan_mllm.py \
    --config "${CONFIG_C}" --checkpoint "${checkpoint}" \
    --mode stage-c-candidate --split val --max-samples 128 \
    --threshold-policy "${STAGE_B}/threshold_policy.json" --output "${metrics}"
  stage_c_metric_args+=(--candidate "${metrics}")
done
"${PYTHON}" tools/select_stage_c_screen.py \
  --baseline "${STAGE_A}/selected_parent_val128.json" \
  "${stage_c_metric_args[@]}" --output "${STAGE_C}/screen_selection.json"
SELECTED_C="$("${PYTHON}" -c 'import json,sys; print(json.load(open(sys.argv[1], encoding="utf-8"))["selected_checkpoint"])' "${STAGE_C}/screen_selection.json")"
"${PYTHON}" main_eval_geoplan_mllm.py \
  --config "${CONFIG_C}" --checkpoint "${SELECTED_C}" \
  --mode stage-c-candidate --split val \
  --threshold-policy "${STAGE_B}/threshold_policy.json" \
  --output "${STAGE_C}/locked_val_full.json"
"${PYTHON}" tools/require_stage_gate.py \
  --gate C-final --config "${CONFIG_C}" \
  --baseline "${STAGE_A}/selected_parent_val_full.json" \
  --metrics "${STAGE_C}/locked_val_full.json" \
  --output "${GATES}/stage_c_final.json"
"${PYTHON}" tools/lock_validation_candidate.py \
  --config "${CONFIG_C}" --checkpoint "${SELECTED_C}" \
  --metrics "${STAGE_C}/locked_val_full.json" \
  --gate-result "${GATES}/stage_c_final.json" \
  --threshold-policy "${STAGE_B}/threshold_policy.json" \
  --output "${STAGE_C}/locked_validation_candidate.json"

echo "[GeoPlan] validation candidate accepted and frozen; test was not accessed"
