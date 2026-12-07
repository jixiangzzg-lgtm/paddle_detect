"""单图推理：V4 四边形检测，输出 JSON（可选可视化）。

用法：
    python src/predict_v4.py --weights last.pdparams --image page.png --out pred.json --vis
"""

import argparse
import json
import os

import cv2
import numpy as np
import paddle
import paddle.nn.functional as F

from v4_model import build_v4_model, load_weights
from quads import quad_to_rect


def predict(image_path, model, labels, score_thr=0.5, size=800, max_dets=100):
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(image_path)
    h, w = img.shape[:2]
    x = cv2.resize(img, (size, size)).astype(np.float32) / 255.0
    out = model.model(paddle.to_tensor(x.transpose(2, 0, 1)[None]))
    prob = F.sigmoid(out["logits"])[0].numpy()
    quad = F.sigmoid(out["pred_boxes"])[0].numpy()
    rect = quad_to_rect(quad)
    dets = []
    for c in range(prob.shape[1]):
        idx = np.argsort(-prob[:, c])[:max_dets]
        for i in idx:
            if prob[i, c] <= score_thr:
                continue
            x1, y1, x2, y2 = rect[i]
            q = quad[i]
            corners = [[float(q[0] + q[2 + 2 * k] - 0.5) * w,
                        float(q[1] + q[3 + 2 * k] - 0.5) * h] for k in range(4)]
            dets.append({
                "label": labels[c] if c < len(labels) else str(c),
                "class_id": c,
                "score": round(float(prob[i, c]), 4),
                "box": [round(float(x1 * w), 2), round(float(y1 * h), 2),
                        round(float((x2 - x1) * w), 2), round(float((y2 - y1) * h), 2)],
                "quad": [[round(v, 2) for v in pt] for pt in corners],
            })
    dets.sort(key=lambda d: -d["score"])
    return {"image": os.path.abspath(image_path), "width": w, "height": h,
            "detections": dets}


def draw(image_path, result, out_path):
    img = cv2.imread(image_path)
    colors = np.random.RandomState(42).randint(0, 255, (256, 3)).tolist()
    for d in result["detections"]:
        color = colors[d["class_id"] % 256]
        pts = np.array(d["quad"], dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(img, [pts], True, color, 2)
        x, y, _, _ = [int(v) for v in d["box"]]
        cv2.putText(img, f'{d["label"]} {d["score"]:.2f}', (x, max(12, y - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    cv2.imwrite(out_path, img)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/data/private/jixiang/models/PP-DocLayoutV4_hf")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", default="pred.json")
    ap.add_argument("--vis", action="store_true")
    ap.add_argument("--score-thr", type=float, default=0.5)
    ap.add_argument("--device", default="gpu")
    args = ap.parse_args()

    labels = ["text", "handwritten", "page_number", "picture", "title", "seal", "otsl", "fingerprint"]
    paddle.disable_static()
    paddle.set_device(args.device)
    model = build_v4_model(args.model_dir, len(labels))
    if args.weights:
        load_weights(model, args.weights)
    model.eval()
    result = predict(args.image, model, labels, args.score_thr)
    with open(args.out, "w") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    if args.vis:
        vis_path = os.path.splitext(args.out)[0] + ".vis.jpg"
        draw(args.image, result, vis_path)
        print("vis:", vis_path)
    print(json.dumps({k: result[k] for k in ("image", "width", "height")}, ensure_ascii=False))
    print("detections:", len(result["detections"]))


if __name__ == "__main__":
    main()