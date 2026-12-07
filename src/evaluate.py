"""V4 训练的 COCO AP 评估。

用法：
    python src/evaluate.py --weights /path/last.pdparams --num-images 200
"""

import argparse
import json
import os
import random
import tempfile

import cv2
import numpy as np
import paddle
import paddle.nn.functional as F
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from v4_model import build_v4_model, load_weights
from quads import quad_to_rect


def _prepare_gt(data_root, sample_images):
    ids = {im["id"] for im in sample_images}
    anno = json.load(open(os.path.join(data_root, "annotations", "instance_val.json")))
    gt = {
        "images": sample_images,
        "annotations": [a for a in anno["annotations"] if a["image_id"] in ids],
        "categories": anno["categories"],
    }
    fd, path = tempfile.mkstemp(suffix=".json", prefix="v4_gt_")
    with os.fdopen(fd, "w") as f:
        json.dump(gt, f)
    return path


def evaluate(model, data_root, num_images=200, score_thr=0.3, size=800,
             max_dets=100, seed=1):
    """返回 COCO 指标字典（AP / AP50 / per_class）。"""
    net = model.model
    net.eval()
    anno = json.load(open(os.path.join(data_root, "annotations", "instance_val.json")))
    cats = {c["id"]: c["name"] for c in anno["categories"]}
    rnd = random.Random(seed)
    sample = rnd.sample(anno["images"], min(num_images, len(anno["images"])))
    gt_path = _prepare_gt(data_root, sample)

    dts = []
    for im in sample:
        path = os.path.join(data_root, "images", im["file_name"])
        img = cv2.imread(path)
        if img is None:
            continue
        h, w = img.shape[:2]
        x = cv2.resize(img, (size, size)).astype(np.float32) / 255.0
        out = net(paddle.to_tensor(x.transpose(2, 0, 1)[None]))
        prob = F.sigmoid(out["logits"])[0].numpy()
        rect = quad_to_rect(F.sigmoid(out["pred_boxes"])[0].numpy())
        # 每个类别取 top max_dets
        for c in range(prob.shape[1]):
            idx = np.argsort(-prob[:, c])[:max_dets]
            idx = idx[prob[idx, c] > score_thr]
            for i in idx:
                x1, y1, x2, y2 = rect[i]
                dts.append({
                    "image_id": im["id"],
                    "category_id": anno["categories"][c]["id"],
                    "bbox": [float(x1 * w), float(y1 * h),
                             float((x2 - x1) * w), float((y2 - y1) * h)],
                    "score": float(prob[i, c]),
                })
    result = {"AP": 0.0, "AP50": 0.0, "per_class": {}, "num_dt": len(dts)}
    if dts:
        coco = COCO(gt_path)
        cdt = coco.loadRes(dts)
        e = COCOeval(coco, cdt, "bbox")
        e.evaluate()
        e.accumulate()
        e.summarize()
        result["AP"] = float(e.stats[0])
        result["AP50"] = float(e.stats[1])
        prec = e.eval["precision"]  # [T,R,K,A,M]
        for k, cid in enumerate(e.params.catIds):
            vals = prec[0, :, k, 0, 2]
            vals = vals[vals > -1]
            result["per_class"][cats[cid]] = float(vals.mean()) if vals.size else None
    net.train()
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/data/private/jixiang/models/PP-DocLayoutV4_hf")
    ap.add_argument("--data-root", default=(
        "/data/private/jixiang/data/signet/data2/qwen35_step144986_handwritten_finepdfs_8cls_coco_20260825/"
        "coco_format/cleaned_text_handwritten_8cls_full_20260903_094433"))
    ap.add_argument("--num-classes", type=int, default=8)
    ap.add_argument("--num-images", type=int, default=200)
    ap.add_argument("--score-thr", type=float, default=0.3)
    ap.add_argument("--device", default="gpu")
    ap.add_argument("--weights", default=None)
    args = ap.parse_args()

    paddle.disable_static()
    paddle.set_device(args.device)
    model = build_v4_model(args.model_dir, args.num_classes)
    if args.weights:
        load_weights(model, args.weights)
    print(json.dumps(evaluate(model, args.data_root, args.num_images,
                              args.score_thr), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()