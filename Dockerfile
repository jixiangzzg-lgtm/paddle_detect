# PP-DocLayout 训练镜像
#
# 同时支持：
#   1) PP-DocLayoutV4 自建训练（四边形检测头，src/train_v4.py）
#   2) PP-DocLayout-L 基线训练（PaddleDetection tools/train.py）
#
# 构建（服务 6 使用 rootless docker）：
#   DOCKER_HOST=unix:///run/user/$(id -u)/docker.sock docker build -t paddle-detect:latest .
#
# 说明：
# - 基础镜像走华为 SWR 镜像站；Ubuntu 源替换为清华镜像（构建容器内直连 archive.ubuntu.com 会失败）。
# - Paddle 3.0.0 + CUDA 11.8，与现有训练环境一致。
# - PaddleDetection 固定 commit 并应用本地补丁（best/last 保存策略 + NumPy2 兼容）。
# - V4 使用独立 venv，paddlex 3.8 与 L 依赖互不影响。
ARG BASE_IMAGE=swr.cn-north-4.myhuaweicloud.com/ddn-k8s/docker.io/nvidia/cuda:11.8.0-cudnn8-runtime-ubuntu22.04
FROM ${BASE_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive \
    TZ=Asia/Shanghai \
    PIP_NO_CACHE_DIR=1 \
    PIP_DEFAULT_TIMEOUT=60 \
    PIP_RETRIES=5 \
    PYTHONUNBUFFERED=1

RUN sed -i 's@http://archive.ubuntu.com/ubuntu@https://mirrors.tuna.tsinghua.edu.cn/ubuntu@g; \
            s@http://security.ubuntu.com/ubuntu@https://mirrors.tuna.tsinghua.edu.cn/ubuntu@g' /etc/apt/sources.list \
    && apt-get -o Acquire::Retries=3 update \
    && apt-get install -y --no-install-recommends \
        python3 python3-pip python3-dev python3-venv \
        git wget curl ca-certificates \
        libgl1 libglib2.0-0 libgomp1 libsm6 libxext6 libxrender1 \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3 /usr/bin/python

# ---- PaddlePaddle 3.0.0 (CUDA 11.8) ----
RUN python3 -m pip install --upgrade pip \
    && python3 -m pip install "paddlepaddle-gpu==3.0.0" \
         -i https://www.paddlepaddle.org.cn/packages/stable/cu118/ \
    && python3 -m pip install "numpy==1.26.4" --force-reinstall --no-deps

# ---- PaddleDetection 训练依赖（L 基线用） ----
RUN python3 -m pip install \
        "opencv-python==4.10.0.84" scipy "pycocotools==2.0.8" PyYAML Pillow \
        tqdm typeguard terminaltables Cython scikit-learn packaging \
        shapely "imgaug==0.4.0" lapx motmetrics pyclipper visualdl

# ---- PaddleDetection 源码（固定 commit b25522a，vendor 快照，见 vendor/README.md） ----
COPY vendor/ppdet-b25522a.tar.gz /tmp/ppdet.tar.gz
RUN mkdir -p /opt/PaddleDetection \
    && tar -xzf /tmp/ppdet.tar.gz -C /opt/PaddleDetection \
    && rm -f /tmp/ppdet.tar.gz

COPY patches/ /opt/patches/
RUN cd /opt/PaddleDetection && git apply /opt/patches/ppdet_server6.patch

# ---- V4 环境（独立 venv） ----
RUN python3 -m venv --system-site-packages /opt/venv-v4 \
    && /opt/venv-v4/bin/pip install --upgrade pip \
    && /opt/venv-v4/bin/pip install "paddlex==3.8.0" "safetensors==0.7.0"

# ---- 预置权重（可挂载 /opt/weights 覆盖） ----
RUN mkdir -p /opt/weights/PP-DocLayoutV4_hf \
    && curl -fsSL -o /opt/weights/PP-DocLayout-L_pretrained.pdparams \
         https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/PP-DocLayout-L_pretrained.pdparams \
    && for f in config.json preprocessor_config.json inference.yml; do \
         curl -fsSL -o "/opt/weights/PP-DocLayoutV4_hf/$f" \
           "https://hf-mirror.com/PaddlePaddle/PP-DocLayoutV4_safetensors/resolve/main/$f"; \
       done \
    && curl -fsSL -o /opt/weights/PP-DocLayoutV4_hf/model.safetensors \
         https://hf-mirror.com/PaddlePaddle/PP-DocLayoutV4_safetensors/resolve/main/model.safetensors

# 注：构建期不做 "import paddle" 自检（无 GPU 驱动时 libcuda.so.1 不存在），
# 训练/推理冒烟在运行时用 --gpus 验证（见 scripts/docker_smoke_*.sh）。

WORKDIR /workspace
COPY . /workspace

ENV PYTHONPATH=/opt/PaddleDetection \
    PADDLE_PDX_PADDLEDETECTION_PATH=/opt/PaddleDetection \
    FLAGS_json_format_model=1 \
    FLAGS_enable_pir_api=1

ENTRYPOINT ["/workspace/docker/entrypoint.sh"]