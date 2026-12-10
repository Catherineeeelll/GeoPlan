#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python}"
ASSET_ROOT="${ASSET_ROOT:-/mnt/data/GeoPlan-MLLM}"

cd "${ROOT}"
export PYTHONPATH="${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export GEOPLAN_DATA_ROOT="${GEOPLAN_DATA_ROOT:-${ASSET_ROOT}/data}"
export GEOPLAN_ANN_PATH="${GEOPLAN_ANN_PATH:-${GEOPLAN_DATA_ROOT}/mimic_cxr/mimic_annotation_promptmrg.json}"
export GEOPLAN_IMAGE_ROOT="${GEOPLAN_IMAGE_ROOT:-${GEOPLAN_DATA_ROOT}/mimic_cxr/images}"
export GEOPLAN_LLAVA_RAD_PATH="${GEOPLAN_LLAVA_RAD_PATH:-${ASSET_ROOT}/model_assets/llava-rad}"
export GEOPLAN_VICUNA_PATH="${GEOPLAN_VICUNA_PATH:-${ASSET_ROOT}/model_assets/vicuna-7b-v1.5}"
export GEOPLAN_BIOMEDBERT_PATH="${GEOPLAN_BIOMEDBERT_PATH:-${ASSET_ROOT}/model_assets/biomedbert}"
export GEOPLAN_CHEXBERT_PATH="${GEOPLAN_CHEXBERT_PATH:-${ASSET_ROOT}/external_assets/chexbert/chexbert.pth}"
export GEOPLAN_BERT_PATH="${GEOPLAN_BERT_PATH:-${ASSET_ROOT}/external_assets/bert-base-uncased}"
export GEOPLAN_LLAVA_SOURCE_ROOT="${GEOPLAN_LLAVA_SOURCE_ROOT:-${ASSET_ROOT}/third_party/llava-rad}"
"${PYTHON}" tools/preflight_faithful_rebuild.py --check-assets
"${PYTHON}" -m pytest tests -q -rs

echo "[GeoPlan] faithful preflight passed; test was not accessed"
