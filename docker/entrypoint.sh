#!/usr/bin/env bash
# 镜像入口：按子命令选择训练栈。
#
#   docker run --gpus all -v <data>:/data -v <out>:/workspace/output paddle-detect:latest \
#       v4-train --data-root /data/<dataset> --iters 200 --save-dir /workspace/output/v4
#
# 子命令：
#   v4-train / v4-eval / v4-predict   使用 /opt/venv-v4（paddlex 3.8）
#   l-train  / l-infer                使用系统 python + /opt/PaddleDetection
#   bash                              进入交互 shell
set -euo pipefail

cmd="${1:-help}"
shift || true

case "$cmd" in
  v4-train)
    exec /opt/venv-v4/bin/python /workspace/src/train_v4.py \
      --model-dir "${MODEL_DIR:-/opt/weights/PP-DocLayoutV4_hf}" "$@"
    ;;
  v4-eval)
    exec /opt/venv-v4/bin/python /workspace/src/evaluate.py \
      --model-dir "${MODEL_DIR:-/opt/weights/PP-DocLayoutV4_hf}" "$@"
    ;;
  v4-predict)
    exec /opt/venv-v4/bin/python /workspace/src/predict_v4.py \
      --model-dir "${MODEL_DIR:-/opt/weights/PP-DocLayoutV4_hf}" "$@"
    ;;
  l-train)
    exec bash /workspace/scripts/train_l_baseline.sh "$@"
    ;;
  l-infer)
    exec bash /workspace/scripts/infer_l_baseline.sh "$@"
    ;;
  bash|shell)
    exec bash
    ;;
  help|--help|-h)
    sed -n '2,20p' "$0"
    ;;
  *)
    exec "$cmd" "$@"
    ;;
esac