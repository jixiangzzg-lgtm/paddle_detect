#!/usr/bin/env bash
# PP-DocLayout-L 推理（PaddleDetection tools/infer.py）。
#
# 容器内：
#   docker run ... paddle-detect:latest l-infer \
#     --weights /workspace/output/l_smoke/best_model.pdparams --image /data/images/xxx.png
set -euo pipefail

WEIGHTS=""
IMAGE=""
OUT_DIR=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --weights) WEIGHTS="$2"; shift 2 ;;
    --image) IMAGE="$2"; shift 2 ;;
    --out) OUT_DIR="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 64 ;;
  esac
done
: "${WEIGHTS:?--weights required (best_model.pdparams)}"
: "${IMAGE:?--image required}"

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
PADDLE_ROOT="${PADDLE_ROOT:-/data/private/jixiang/code/paddle_train_root}"
PADDLEDET_DIR="${PADDLEDET_DIR:-}"
if [[ -z "$PADDLEDET_DIR" ]]; then
  for cand in /opt/PaddleDetection "$PADDLE_ROOT/PaddleX/PaddleDetection" "$REPO_DIR/../PaddleX/PaddleDetection"; do
    if [[ -d "$cand/ppdet" ]]; then PADDLEDET_DIR="$cand"; break; fi
  done
fi
: "${PADDLEDET_DIR:?PaddleDetection not found}"

PYTHON="${PYTHON:-}"
if [[ -z "$PYTHON" ]]; then
  if [[ -x "$PADDLE_ROOT/envs/paddle_train_paddle3/bin/python" ]]; then
    PYTHON="$PADDLE_ROOT/envs/paddle_train_paddle3/bin/python"
  else
    PYTHON=python3
  fi
fi

DATASET_DIR="${DATASET_DIR:-/data/private/jixiang/data/signet/data2/qwen35_step144986_handwritten_finepdfs_8cls_coco_20260825/coco_format/cleaned_text_handwritten_8cls_full_20260903_094433}"
CONFIG="${CONFIG:-$REPO_DIR/configs/l_8cls_fastaug.yml}"
OUT_DIR="${OUT_DIR:-$REPO_DIR/output/l_infer}"

mkdir -p "$OUT_DIR"
export PYTHONPATH="$PADDLEDET_DIR${PYTHONPATH:+:$PYTHONPATH}"
export PADDLE_PDX_PADDLEDETECTION_PATH="$PADDLEDET_DIR"
export PYTHONNOUSERSITE=1

cd "$PADDLEDET_DIR"
"$PYTHON" tools/infer.py \
  -c "$CONFIG" \
  -o \
    "weights=$WEIGHTS" \
    "save_dir=$OUT_DIR" \
    "TestDataset.dataset_dir=$DATASET_DIR" \
    "EvalDataset.dataset_dir=$DATASET_DIR" \
  --infer_img "$IMAGE" \
  --output_dir "$OUT_DIR"
echo "results -> $OUT_DIR"