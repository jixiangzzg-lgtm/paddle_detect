#!/usr/bin/env bash
# PP-DocLayout-L 8 类训练基线（PaddleDetection）。
#
# 容器内：
#   docker run ... paddle-detect:latest l-train full
# 裸机（服务 6）：
#   CUDA_VISIBLE_DEVICES=1 bash scripts/train_l_baseline.sh smoke
#
# 路径解析顺序：显式环境变量 > 容器默认(/opt) > 宿主机默认($PADDLE_ROOT)。
# 可用环境变量：
#   PADDLE_ROOT PADDLEDET_DIR PYTHON CONFIG PRETRAIN DATASET_DIR
#   BATCH_SIZE EPOCHS WORKER_NUM EVAL_BATCH_SIZE RUN_ID SAVE_DIR CUDA_VISIBLE_DEVICES
set -euo pipefail

MODE="${1:-smoke}"
REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
PADDLE_ROOT="${PADDLE_ROOT:-/data/private/jixiang/code/paddle_train_root}"

# PaddleDetection 目录
if [[ -z "${PADDLEDET_DIR:-}" ]]; then
  for cand in /opt/PaddleDetection "$PADDLE_ROOT/PaddleX/PaddleDetection" "$REPO_DIR/../PaddleX/PaddleDetection"; do
    if [[ -d "$cand/ppdet" ]]; then PADDLEDET_DIR="$cand"; break; fi
  done
fi
: "${PADDLEDET_DIR:?PaddleDetection not found; set PADDLEDET_DIR}"

# 训练解释器
if [[ -z "${PYTHON:-}" ]]; then
  if [[ -x "$PADDLE_ROOT/envs/paddle_train_paddle3/bin/python" ]]; then
    PYTHON="$PADDLE_ROOT/envs/paddle_train_paddle3/bin/python"
  else
    PYTHON=python3
  fi
fi

# 预训练权重
if [[ -z "${PRETRAIN:-}" ]]; then
  for cand in /opt/weights/PP-DocLayout-L_pretrained.pdparams \
              "$HOME/.cache/paddle/weights/PP-DocLayout-L_pretrained.pdparams"; do
    if [[ -f "$cand" ]]; then PRETRAIN="$cand"; break; fi
  done
fi
: "${PRETRAIN:?PP-DocLayout-L pretrain weights not found; set PRETRAIN}"

DATASET_DIR="${DATASET_DIR:-/data/private/jixiang/data/signet/data2/qwen35_step144986_handwritten_finepdfs_8cls_coco_20260825/coco_format/cleaned_text_handwritten_8cls_full_20260903_094433}"
CONFIG="${CONFIG:-$REPO_DIR/configs/l_8cls_fastaug.yml}"
COMPAT_DIR="${COMPAT_DIR:-$PADDLE_ROOT/tmp_debug/numpy2_imgaug_compat}"

case "$MODE" in
  smoke) BATCH_SIZE="${BATCH_SIZE:-4}";  EPOCHS="${EPOCHS:-1}";  WORKER_NUM="${WORKER_NUM:-4}"; EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-2}" ;;
  probe) BATCH_SIZE="${BATCH_SIZE:-36}"; EPOCHS="${EPOCHS:-1}";  WORKER_NUM="${WORKER_NUM:-16}"; EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-8}" ;;
  full)  BATCH_SIZE="${BATCH_SIZE:-36}"; EPOCHS="${EPOCHS:-30}"; WORKER_NUM="${WORKER_NUM:-16}"; EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-8}" ;;
  *) echo "ERROR: MODE must be smoke/probe/full, got: $MODE" >&2; exit 64 ;;
esac

RUN_ID="${RUN_ID:-l8cls_${MODE}_bs${BATCH_SIZE}_$(date +%Y%m%d_%H%M%S)}"
SAVE_DIR="${SAVE_DIR:-$REPO_DIR/output/$RUN_ID}"
LOG_FILE="$SAVE_DIR/train.log"

for f in "$CONFIG" "$PRETRAIN"; do
  [[ -e "$f" ]] || { echo "ERROR: missing $f" >&2; exit 1; }
done
if [[ "$PYTHON" == */* ]]; then
  [[ -x "$PYTHON" ]] || { echo "ERROR: python not executable: $PYTHON" >&2; exit 1; }
else
  command -v "$PYTHON" >/dev/null || { echo "ERROR: python not found: $PYTHON" >&2; exit 1; }
fi
for rel in annotations/instance_train.json annotations/instance_val.json images; do
  [[ -e "$DATASET_DIR/$rel" ]] || { echo "ERROR: missing $DATASET_DIR/$rel" >&2; exit 2; }
done

mkdir -p "$SAVE_DIR"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PADDLE_PDX_PADDLEDETECTION_PATH="$PADDLEDET_DIR"
export PYTHONNOUSERSITE=1
export PYTHONPATH="$PADDLEDET_DIR${COMPAT_DIR:+:$COMPAT_DIR}${PYTHONPATH:+:$PYTHONPATH}"

# NumPy2 + imgaug 兼容 shim 只在存在时注入（容器内 numpy 1.26 不需要）
if [[ -f "$COMPAT_DIR/sitecustomize.py" ]]; then
  export PYTHONPATH="$COMPAT_DIR:$PYTHONPATH"
fi

cd "$PADDLEDET_DIR"
{
  echo "mode=$MODE run_id=$RUN_ID config=$CONFIG"
  echo "dataset=$DATASET_DIR save_dir=$SAVE_DIR"
  echo "python=$PYTHON paddledet=$PADDLEDET_DIR"
  echo "batch=$BATCH_SIZE eval_batch=$EVAL_BATCH_SIZE epochs=$EPOCHS worker=$WORKER_NUM gpu=$CUDA_VISIBLE_DEVICES"
  "$PYTHON" tools/train.py \
    --eval \
    --config "$CONFIG" \
    --use_vdl False \
    -o \
      "TrainDataset.dataset_dir=$DATASET_DIR" \
      "EvalDataset.dataset_dir=$DATASET_DIR" \
      "TestDataset.dataset_dir=$DATASET_DIR" \
      "TrainReader.batch_size=$BATCH_SIZE" \
      "EvalReader.batch_size=$EVAL_BATCH_SIZE" \
      "epoch=$EPOCHS" \
      "worker_num=$WORKER_NUM" \
      "snapshot_epoch=1" \
      "save_dir=$SAVE_DIR" \
      "pretrain_weights=$PRETRAIN"
} 2>&1 | tee "$LOG_FILE"