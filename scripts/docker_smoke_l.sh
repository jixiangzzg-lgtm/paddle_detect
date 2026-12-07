#!/usr/bin/env bash
# Docker 鍐掔儫锛歅P-DocLayout-L 璁粌 1 epoch锛堝皬鏁版嵁闆嗭級+ 鎺ㄧ悊銆?#
# 鍏堝噯澶囧皬鏁版嵁闆嗭細
#   python3 scripts/make_mini_coco.py --src <cleaned dataset> --out /data/.../paddle_detect_test/mini_coco
# 鍐嶆墽琛岋細
#   MINI_DATA=/data/.../paddle_detect_test/mini_coco GPU=5 bash scripts/docker_smoke_l.sh
set -euo pipefail
cd "$(dirname "$0")/.."

TAG="${TAG:-paddle-detect:latest}"
: "${MINI_DATA:?set MINI_DATA to the mini COCO dir}"
OUT="${OUT:-$PWD/output/docker_smoke_l}"
GPU="${GPU:-5}"
mkdir -p "$OUT"

if [[ -z "${DOCKER_HOST:-}" ]]; then
  if [[ -S /var/run/docker.sock ]]; then export DOCKER_HOST=unix:///var/run/docker.sock
  elif [[ -S "/run/user/$(id -u)/docker.sock" ]]; then export DOCKER_HOST="unix:///run/user/$(id -u)/docker.sock"; fi
fi

run() {
  docker run --rm --gpus "device=$GPU" --shm-size=8g \
    -v "$MINI_DATA":/data:ro \
    -v "$OUT":/workspace/output \
    -e DATASET_DIR=/data \
    -e SAVE_DIR=/workspace/output/l_smoke \
    -e RUN_ID=docker_smoke \
    -e EPOCHS=1 -e BATCH_SIZE=2 -e WORKER_NUM=2 -e EVAL_BATCH_SIZE=2 \
    "$TAG" "$@"
}

echo "=== L train smoke (1 epoch on mini dataset) on GPU $GPU"
run l-train smoke

IMG=$(find -L "$MINI_DATA/images" -maxdepth 1 -type f \( -name "*.png" -o -name "*.jpg" \) -print -quit)
REL="${IMG#"$MINI_DATA"/}"
echo "=== L infer: $REL"
docker run --rm --gpus "device=$GPU" --shm-size=8g \
  -v "$MINI_DATA":/data:ro \
  -v "$OUT":/workspace/output \
  -e DATASET_DIR=/data \
  "$TAG" l-infer \
    --weights /workspace/output/l_smoke/best_model/best_model.pdparams \
    --image "/data/$REL" \
    --out /workspace/output/l_infer
echo "OK: $OUT/l_infer"