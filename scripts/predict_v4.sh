#!/usr/bin/env bash
# V4 单图推理：输出 JSON，可选可视化。
#   IMAGE=/path/page.png WEIGHTS=/path/last.pdparams bash scripts/predict_v4.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-/data/private/jixiang/code/paddle_train_root/envs/paddlex38/bin/python}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
exec "$PY" src/predict_v4.py \
  --weights "${WEIGHTS:-/data/private/jixiang/code/paddle_train_root/output/v4_8cls_run/last.pdparams}" \
  --image "${IMAGE:?IMAGE is required}" \
  --out "${OUT:-/tmp/v4_pred.json}" \
  ${VIS:+--vis} \
  "$@"