#!/usr/bin/env bash
# V4 冒烟训练：约 1 分钟，验证环境/权重/数据链路。
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-/data/private/jixiang/code/paddle_train_root/envs/paddlex38/bin/python}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
exec "$PY" src/train_v4.py --iters 20 --batch-size 2 --pool 64 --eval-images 0 \
  --save-dir "${SAVE_DIR:-/tmp/v4_smoke}" "$@"