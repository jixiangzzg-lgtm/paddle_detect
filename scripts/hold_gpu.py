#!/usr/bin/env python3
"""占位 GPU：申请指定显存并常驻，避免被其他程序抢占。

示例（后台常驻，占 24GB，保持 24 小时）：
    CUDA_VISIBLE_DEVICES=5 nohup python3 scripts/hold_gpu.py --gb 24 --hours 24 \
        > /tmp/hold_gpu5.log 2>&1 &

停止：kill 掉对应进程即可。
"""

import argparse
import math
import time

import paddle


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gb", type=float, default=24.0)
    ap.add_argument("--hours", type=float, default=24.0)
    args = ap.parse_args()

    paddle.set_device("gpu")
    # float32: 4 bytes; 按 256MB 分块申请并持有引用
    chunk = 64 * 1024 * 1024  # 64M floats = 256MB
    blocks = []
    total = 0
    target = int(args.gb * 1024 ** 3)
    while total < target:
        blocks.append(paddle.zeros([chunk], dtype="float32"))
        total += chunk * 4
    paddle.device.cuda.synchronize()
    print(f"holding {total / 1024**3:.1f} GB on gpu, sleep {args.hours}h", flush=True)
    time.sleep(args.hours * 3600)


if __name__ == "__main__":
    main()