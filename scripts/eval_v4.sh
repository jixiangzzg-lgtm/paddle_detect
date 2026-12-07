#!/usr/bin/env bash
# V4 评估：默认在 200 张验证图上算 COCO AP。
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-/data/private/jixiang/code/paddle_train_root/envs/paddlex38/bin/python}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
exec "$PY" src/evaluate.py \
  --weights "${WEIGHTS:-/data/private/jixiang/code/paddle_train_root/output/v4_8cls_run/last.pdparams}" \
  --num-images "${NUM_IMAGES:-200}" \
  "$@"