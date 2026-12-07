#!/usr/bin/env bash
# Docker 冒烟：V4 训练 3 iter + 单图推理。
#
# 数据集如果是软链目录（例如 cleaned 数据集的 images -> 原始 data2 图片），
# 需要把软链的公共前缀挂到容器内的相同绝对路径：
#
#   DATA_ROOT=/data/private/jixiang/data/.../cleaned_xxx \
#   MOUNT_SRC=/data/private/jixiang/data \
#   MOUNT_DST=/data/private/jixiang/data \
#   DATA_ROOT_IN=/data/private/jixiang/data/.../cleaned_xxx \
#   GPU=2 bash scripts/docker_smoke_v4.sh
#
# 普通（图片真实存放）数据集直接：
#   DATA_ROOT=/path/to/dataset GPU=2 bash scripts/docker_smoke_v4.sh
set -euo pipefail
cd "$(dirname "$0")/.."

TAG="${TAG:-paddle-detect:latest}"
: "${DATA_ROOT:?set DATA_ROOT to a COCO dataset dir containing images/ and annotations/}"
OUT="${OUT:-$PWD/output/docker_smoke_v4}"
GPU="${GPU:-2}"
MOUNT_SRC="${MOUNT_SRC:-$DATA_ROOT}"
MOUNT_DST="${MOUNT_DST:-/data}"
DATA_ROOT_IN="${DATA_ROOT_IN:-/data}"
mkdir -p "$OUT"

if [[ -z "${DOCKER_HOST:-}" ]]; then
  if [[ -S /var/run/docker.sock ]]; then export DOCKER_HOST=unix:///var/run/docker.sock
  elif [[ -S "/run/user/$(id -u)/docker.sock" ]]; then export DOCKER_HOST="unix:///run/user/$(id -u)/docker.sock"; fi
fi

run() {
  docker run --rm --gpus "device=$GPU" --shm-size=8g \
    -v "$MOUNT_SRC":"$MOUNT_DST":ro \
    -v "$OUT":/workspace/output \
    "$TAG" "$@"
}

echo "=== V4 train smoke (3 iters) on GPU $GPU"
echo "mount: $MOUNT_SRC -> $MOUNT_DST ; data-root: $DATA_ROOT_IN"
run v4-train --data-root "$DATA_ROOT_IN" --iters 3 --batch-size 2 --pool 8 \
  --eval-images 0 --save-dir /workspace/output

IMG=$(find -L "$DATA_ROOT/images" -maxdepth 1 -type f \( -name "*.png" -o -name "*.jpg" \) -print -quit)
REL="${IMG#"$MOUNT_SRC"/}"
echo "=== V4 predict: $REL"
run v4-predict --weights /workspace/output/last.pdparams \
  --image "$MOUNT_DST/$REL" --out /workspace/output/pred.json --vis
echo "OK: $OUT/pred.json"