#!/usr/bin/env python3
"""从完整 COCO 数据集抽一个小数据集，用于容器/训练冒烟。

- 训练/验证各抽 N 张图，图片实际拷贝（源数据常为软链，拷贝才能挂载进容器）；
- 标注只保留被抽中的图片与框；
- 输出结构与标准 COCO 一致：images/ + annotations/instance_{train,val}.json

用法：
    python3 scripts/make_mini_coco.py --src <cleaned dataset> --out <mini dir> \
        --train 24 --val 8
"""

import argparse
import json
import os
import random
import shutil


def build_split(src, out, split, n, rnd):
    anno_path = os.path.join(src, "annotations", f"instance_{split}.json")
    d = json.load(open(anno_path))
    by_img = {}
    for a in d["annotations"]:
        by_img.setdefault(a["image_id"], []).append(a)

    candidates = [im for im in d["images"] if im["id"] in by_img]
    picked = rnd.sample(candidates, min(n, len(candidates)))
    ids = {im["id"] for im in picked}

    os.makedirs(os.path.join(out, "images"), exist_ok=True)
    os.makedirs(os.path.join(out, "annotations"), exist_ok=True)
    for im in picked:
        src_path = os.path.join(src, "images", im["file_name"])
        dst_path = os.path.join(out, "images", im["file_name"])
        if not os.path.exists(dst_path):
            shutil.copy2(os.path.realpath(src_path), dst_path)

    mini = {
        "images": picked,
        "annotations": [a for a in d["annotations"] if a["image_id"] in ids],
        "categories": d["categories"],
    }
    with open(os.path.join(out, "annotations", f"instance_{split}.json"), "w") as f:
        json.dump(mini, f, ensure_ascii=False)
    print(f"{split}: {len(picked)} images, {len(mini['annotations'])} anns")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--train", type=int, default=24)
    ap.add_argument("--val", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rnd = random.Random(args.seed)
    os.makedirs(args.out, exist_ok=True)
    build_split(args.src, args.out, "train", args.train, rnd)
    build_split(args.src, args.out, "val", args.val, rnd)


if __name__ == "__main__":
    main()