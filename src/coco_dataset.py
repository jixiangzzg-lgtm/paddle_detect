"""COCO 版面检测数据读取。

训练时把指定数量的图片预加载到内存（resize 到 800x800 的 uint8），避免每个 iter 重复解码；
验证/评估时按需读取原图，保持原始坐标用于算 AP。
"""

import json
import os
import random

import cv2
import numpy as np


class CocoQuadDataset:
    def __init__(self, data_root, split="train", size=800, pool=0, seed=0,
                 flip_prob=0.0, distort_prob=0.0, anno_name=None):
        self.data_root = data_root
        self.size = size
        self.split = split
        self.seed = seed
        self.flip_prob = flip_prob
        self.distort_prob = distort_prob
        anno = anno_name or f"instance_{split}.json"
        anno_path = os.path.join(data_root, "annotations", anno)
        d = json.load(open(anno_path))
        self.categories = d["categories"]
        self.cat_id_to_idx = {c["id"]: i for i, c in enumerate(self.categories)}
        self.images = d["images"]
        self.by_image = {}
        for a in d["annotations"]:
            self.by_image.setdefault(a["image_id"], []).append(a)
        self.pool = pool
        self._cache = []
        if pool:
            self._preload(pool)

    def _preload(self, pool):
        rnd = random.Random(self.seed)
        imgs = list(self.images)
        rnd.shuffle(imgs)
        for im in imgs[:pool]:
            item = self._read(im, resize=True)
            if item is not None:
                self._cache.append(item)

    def _read(self, im, resize=False):
        path = os.path.join(self.data_root, "images", im["file_name"])
        img = cv2.imread(path)
        if img is None:
            return None
        h, w = img.shape[:2]
        gts = []
        for a in self.by_image.get(im["id"], []):
            x, y, bw, bh = a["bbox"]
            if bw <= 1 or bh <= 1:
                continue
            gts.append([
                x / w, y / h, (x + bw) / w, (y + bh) / h,
                self.cat_id_to_idx[a["category_id"]],
            ])
        if not gts:
            return None
        if resize:
            img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_LINEAR)
        return img, np.asarray(gts, dtype=np.float32), im["id"], (w, h)

    def __len__(self):
        return len(self._cache) if self.pool else len(self.images)

    def sample(self, batch_size, rng):
        """返回 (x[uint8 HWC], gts list)。"""
        if self.pool:
            items = [self._cache[rng.randrange(len(self._cache))] for _ in range(batch_size)]
        else:
            items = []
            for _ in range(batch_size):
                item = self._read(self.images[rng.randrange(len(self.images))], resize=True)
                if item is not None:
                    items.append(item)
        xs, gts = [], []
        for img, gt, _, _ in items:
            if self.flip_prob > 0 and rng.random() < self.flip_prob:
                img = img[:, ::-1, :]
                gt = gt.copy()
                x1, x2 = gt[:, 0].copy(), gt[:, 2].copy()
                gt[:, 0] = 1.0 - x2
                gt[:, 2] = 1.0 - x1
            if self.distort_prob > 0 and rng.random() < self.distort_prob:
                # 亮度/对比度扰动（不改框）
                alpha = rng.uniform(0.8, 1.2)
                beta = rng.uniform(-20, 20)
                img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
            xs.append(img.transpose(2, 0, 1))
            gts.append(gt)
        return np.stack(xs), gts

    def read_original(self, im):
        return self._read(im, resize=False)