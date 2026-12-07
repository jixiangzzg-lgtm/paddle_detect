#!/usr/bin/env bash
# V4 正式训练：默认读 configs/v4_8cls.yaml。
#   ITERS=2000 BATCH_SIZE=4 CUDA_VISIBLE_DEVICES=0 bash scripts/train_v4_full.sh
# 长跑建议设置 SAVE_EVERY=500，并关注显存增长（Paddle 动态图长时间训练会累积显存）。
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-/data/private/jixiang/code/paddle_train_root/envs/paddlex38/bin/python}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
exec "$PY" src/train_v4.py \
  --config configs/v4_8cls.yaml \
  --iters "${ITERS:-2000}" \
  --batch-size "${BATCH_SIZE:-4}" \
  --lr "${LR:-5e-5}" \
  --pool "${POOL:-1024}" \
  --save-every "${SAVE_EVERY:-500}" \
  --eval-every "${EVAL_EVERY:-0}" \
  --eval-images "${EVAL_IMAGES:-100}" \
  --save-dir "${SAVE_DIR:-/data/private/jixiang/code/paddle_train_root/output/v4_8cls_run}" \
  "$@"