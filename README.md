# paddle_detect

版面检测（layout detection）训练代码仓库，包含两条训练路径：

- **PP-DocLayoutV4 自建训练**（当前主线）：只保留四边形（quad）检测头，不使用阅读顺序（D²RO/ROOR）与页面形变（deform）头。
- **PP-DocLayout-L 基线训练**（历史）：PaddleDetection + 8 类配置，保留历史配置与本地补丁。

仓库只放代码、配置、脚本和文档，**不放**模型权重、训练输出、日志、数据集。

## 1. 背景

- 上游 PaddleX 3.8 的 `PP-DocLayoutV4` 只有推理能力（`mode: predict`），没有开放训练代码。
- HF 上公开了训练态权重 `PaddlePaddle/PP-DocLayoutV4_safetensors`（34.4M 参数），配合 PaddleX 自带动态图模型代码，可自建训练链路。
- 本仓库把这套链路整理成工程：数据、匹配、loss、训练循环、评估、推理，并提供 Docker 镜像。

已知限制（详见 `docs/V4适配记录.md` §9）：

- 自写 loss 与官方训练实现不一定一致，精度需要完整训练验证；
- 连续训练约 1500–2000 iter 后 Paddle 显存会持续增长并 OOM，建议 `--save-every 500` 分段跑；
- 业务数据是轴对齐矩形，四边形头的收益主要在拍照/倾斜/透视页面上。

## 2. 目录结构

```text
paddle_detect/
├── Dockerfile                  # 训练镜像（V4 + L 双栈）
├── .dockerignore
├── requirements.txt
├── .gitignore
├── docker/
│   └── entrypoint.sh           # v4-train / v4-eval / v4-predict / l-train / l-infer
├── patches/
│   └── ppdet_server6.patch     # PaddleDetection 本地补丁（best/last 保存 + NumPy2 兼容）
├── configs/
│   ├── v4_8cls.yaml            # V4 自建训练默认超参
│   ├── l_8cls_fastaug.yml      # L 8 类轻增强（当前默认）
│   ├── 1_PP-DocLayout-L_train_bs24_worker16.yml
│   ├── 2_PP-DocLayout-L_train_epoch30_bs24_worker16.yml
│   ├── 3_PP-DocLayout-L_train_epoch30_bs8_worker16.yml
│   └── server6_PP-DocLayout-L_data2_8cls_epoch30.yml   # data2 原始重增强
├── src/
│   ├── v4_model.py             # V4 加载、8 类头替换、分类先验
│   ├── quads.py                # 框 <-> 四边形、矩形、GIoU
│   ├── coco_dataset.py         # COCO 读取、预加载、批采样、翻转
│   ├── matcher.py              # Hungarian 匹配
│   ├── losses.py               # focal + L1(quad) + GIoU
│   ├── evaluate.py             # COCO AP 评估
│   ├── train_v4.py             # V4 训练入口（resume / 存盘 / 评估）
│   ├── predict_v4.py           # V4 单图推理
│   └── export_v4.py            # V4 导出 Paddle 推理模型 / ONNX
├── scripts/
│   ├── train_v4_smoke.sh / train_v4_full.sh / eval_v4.sh / predict_v4.sh
│   ├── train_l_baseline.sh     # L 训练（容器/裸机自适应）
│   ├── infer_l_baseline.sh     # L 推理
│   ├── docker_build.sh         # 构建镜像（自动选 docker socket）
│   ├── docker_smoke_v4.sh      # 容器内 V4 训练+推理冒烟
│   ├── docker_smoke_l.sh       # 容器内 L 训练+推理冒烟
│   ├── make_mini_coco.py       # 抽样小数据集（冒烟用）
│   └── hold_gpu.py             # 占位 GPU（防止被抢占）
└── docs/
    ├── 训练手册.md              # 镜像构建、训练/推理命令、上次最佳模型与指标
    └── V4适配记录.md            # 模型差异、可行性、问题清单
```

## 3. 环境

### 3.1 Docker（推荐，交付方式）

```bash
bash scripts/docker_build.sh          # 自动选择 /var/run/docker.sock 或 rootless socket
```

镜像包含：Paddle 3.0.0（CUDA 11.8）、PaddleDetection（固定 commit + 补丁）、
`/opt/venv-v4`（paddlex 3.8 + safetensors 0.7）、预置 L/V4 权重。
详见 [`docs/训练手册.md`](docs/训练手册.md)。

### 3.2 裸机

V4 使用隔离环境：

```text
/data/private/jixiang/code/paddle_train_root/envs/paddlex38/bin/python
```

L 基线使用历史环境：

```text
/data/private/jixiang/code/paddle_train_root/envs/paddle_train_paddle3/bin/python
/data/private/jixiang/code/paddle_train_root/PaddleX/PaddleDetection
```

## 4. 权重与数据

**V4 训练态权重**（HF safetensors，132MB）：

```text
/data/private/jixiang/models/PP-DocLayoutV4_hf/
  config.json  model.safetensors  preprocessor_config.json  inference.yml
```

**L 预训练权重**：

```text
/home/jixiang/.cache/paddle/weights/PP-DocLayout-L_pretrained.pdparams
# 或官方下载：
# https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/PP-DocLayout-L_pretrained.pdparams
```

**训练数据**（8 类清洗后 COCO）：

```text
/data/private/jixiang/data/signet/data2/qwen35_step144986_handwritten_finepdfs_8cls_coco_20260825/
  coco_format/cleaned_text_handwritten_8cls_full_20260903_094433/
    annotations/  images/
```

类别：`text / handwritten / page_number / picture / title / seal / otsl / fingerprint`。

## 5. 快速开始

### V4（容器）

```bash
docker run --rm --gpus "device=5" --shm-size=8g \
  -v <dataset>:/data:ro -v $PWD/output:/workspace/output \
  paddle-detect:latest v4-train --data-root /data --iters 3 --batch-size 2 --pool 8 \
  --eval-images 0 --save-dir /workspace/output/v4_smoke
```

### V4（裸机）

```bash
PY=/data/private/jixiang/code/paddle_train_root/envs/paddlex38/bin/python
CUDA_VISIBLE_DEVICES=5 $PY src/train_v4.py --iters 20 --batch-size 2 --pool 64
```

### L（容器）

```bash
python3 scripts/make_mini_coco.py --src <dataset> --out /data/.../paddle_detect_test/mini_coco
MINI_DATA=/data/.../paddle_detect_test/mini_coco GPU=5 bash scripts/docker_smoke_l.sh
```

### L（裸机）

```bash
CUDA_VISIBLE_DEVICES=1 bash scripts/train_l_baseline.sh full
```

## 6. 训练细节（V4）

- 输入：`800×800`，BGR，`/255`。
- 结构：`num_labels=8`、`deform_pred=False`、`deform_out=False`、`use_s2r=False`；
  backbone/encoder/decoder 与 quad 头加载 V4 权重，分类头 25→8 从零训练。
- Loss：sigmoid focal（α=0.25, γ=2）+ L1(10 维 quad) × 5 + GIoU(外包矩形) × 2。
- 匹配：Hungarian，代价 = class prob × 2 + quad L1 × 5 + (1−GIoU) × 2。
- 优化：AdamW，默认 lr 5e-5、wd 1e-4、梯度裁剪 0.1。
- 显存：`--empty-cache-every` 周期清理；长跑建议 `--save-every 500`。

## 7. 上游依赖说明

| 路径 | 需要的上游 | 是否依赖源码 checkout |
|---|---|---|
| V4（`src/train_v4.py`） | pip 包：`paddlex==3.8.0`（模型代码随包发布）、`paddlepaddle-gpu`、`safetensors==0.7.0` | 裸机否；镜像不需要 PaddleX 源码 |
| L 基线 | PaddleDetection 源码（`tools/train.py`、`ppdet`）及本地补丁 | 裸机是；**镜像已内置固定 commit + 补丁** |

镜像把两套依赖都固化，因此容器训练不依赖宿主机上的 PaddleX/PaddleDetection。裸机跑 L 仍需要
`PADDLE_ROOT/PaddleX/PaddleDetection`。

## 8. 相关文档

- [`docs/训练手册.md`](docs/训练手册.md)：镜像构建、V4/L 训练与推理命令、上次最佳模型地址与指标、配置清单、已知问题。
- [`docs/V4适配记录.md`](docs/V4适配记录.md)：V4 模型上传、推理验证、L/V4 逐模块差异、自建训练可行性。

## 9. 上次训练最佳模型

| run | 数据 | 指标 | best 模型 |
|---|---|---|---|
| `server6_cleaned_text_handwritten_..._bs36_gpu1_20260903_102704` | 清洗 8 类 | best=last AP **0.83219** | `.../best_model/best_model.pdparams` |
| `server6_data2_full_original_fastaug_epoch30_bs40_gpu5_20260825_190137` | data2 8 类 | best=last AP **0.83992** | `.../best_model/best_model.pdparams`，含 ONNX |

完整路径与 ONNX 哈希见 [`docs/训练手册.md`](docs/训练手册.md) §4。