#!/usr/bin/env bash
# 构建训练镜像。默认自动选择可用的 docker socket（rootless 优先）。
#
#   bash scripts/docker_build.sh                 # 构建 paddle-detect:latest
#   TAG=paddle-detect:v1 bash scripts/docker_build.sh
#   BASE_IMAGE=nvidia/cuda:11.8.0-cudnn8-runtime-ubuntu22.04 bash scripts/docker_build.sh
set -euo pipefail
cd "$(dirname "$0")/.."

TAG="${TAG:-paddle-detect:latest}"

if [[ -z "${DOCKER_HOST:-}" ]]; then
  if [[ -S /var/run/docker.sock ]]; then
    export DOCKER_HOST=unix:///var/run/docker.sock
  elif [[ -S "/run/user/$(id -u)/docker.sock" ]]; then
    export DOCKER_HOST="unix:///run/user/$(id -u)/docker.sock"
  fi
fi
echo "DOCKER_HOST=${DOCKER_HOST:-<default>} TAG=$TAG"

docker build -t "$TAG" "$@" .
echo "built: $TAG"