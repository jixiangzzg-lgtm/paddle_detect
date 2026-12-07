"""四边形（quad）与矩形框的编码/解码，以及 GIoU 计算。

V4 的回归头输出 10 维四边形，sigmoid 空间：

    [cx, cy, x_TL, y_TL, x_TR, y_TR, x_BR, y_BR, x_BL, y_BL]

其中角点偏移需要 +0.5 后才是网络输出（见 PaddleX 的 ``quad10d_to_rect``）：

    x_corner = cx + (stored_x - 0.5)
"""

import numpy as np


def box_to_quad(box):
    """[x1,y1,x2,y2]（归一化到 0-1）-> 10 维四边形目标。"""
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    q = [cx, cy]
    for px, py in ((x1, y1), (x2, y1), (x2, y2), (x1, y2)):
        q += [px - cx + 0.5, py - cy + 0.5]
    return np.asarray(q, dtype=np.float32)


def boxes_to_quads(boxes):
    """[N,4] -> [N,10]。"""
    return np.stack([box_to_quad(b) for b in np.asarray(boxes)], 0)


def quad_to_rect(q):
    """10 维四边形（sigmoid 空间，支持 [...,10]）-> 轴对齐矩形 [...,4]（归一化坐标）。"""
    q = np.asarray(q)
    cx, cy = q[..., 0], q[..., 1]
    xs = q[..., 2::2] - 0.5
    ys = q[..., 3::2] - 0.5
    w = xs.max(-1) - xs.min(-1)
    h = ys.max(-1) - ys.min(-1)
    return np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], -1).astype(np.float32)


def giou_np(a, b):
    """numpy 版 GIoU，a/b 为 [...,4] xyxy。"""
    x1 = np.maximum(a[..., 0], b[..., 0])
    y1 = np.maximum(a[..., 1], b[..., 1])
    x2 = np.minimum(a[..., 2], b[..., 2])
    y2 = np.minimum(a[..., 3], b[..., 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = np.clip(a[..., 2] - a[..., 0], 0, None) * np.clip(a[..., 3] - a[..., 1], 0, None)
    area_b = np.clip(b[..., 2] - b[..., 0], 0, None) * np.clip(b[..., 3] - b[..., 1], 0, None)
    union = area_a + area_b - inter + 1e-6
    iou = inter / union
    cw = np.maximum(a[..., 2], b[..., 2]) - np.minimum(a[..., 0], b[..., 0])
    ch = np.maximum(a[..., 3], b[..., 3]) - np.minimum(a[..., 1], b[..., 1])
    c_area = np.clip(cw, 0, None) * np.clip(ch, 0, None) + 1e-6
    return iou - (c_area - union) / c_area


def giou_paddle(a, b):
    """paddle 版 GIoU（训练 loss 用），a/b 为 [...,4] xyxy。"""
    import paddle

    x1 = paddle.maximum(a[..., 0], b[..., 0])
    y1 = paddle.maximum(a[..., 1], b[..., 1])
    x2 = paddle.minimum(a[..., 2], b[..., 2])
    y2 = paddle.minimum(a[..., 3], b[..., 3])
    inter = paddle.clip(x2 - x1, 0, None) * paddle.clip(y2 - y1, 0, None)
    area_a = paddle.clip(a[..., 2] - a[..., 0], 0, None) * paddle.clip(a[..., 3] - a[..., 1], 0, None)
    area_b = paddle.clip(b[..., 2] - b[..., 0], 0, None) * paddle.clip(b[..., 3] - b[..., 1], 0, None)
    union = area_a + area_b - inter + 1e-6
    iou = inter / union
    cw = paddle.maximum(a[..., 2], b[..., 2]) - paddle.minimum(a[..., 0], b[..., 0])
    ch = paddle.maximum(a[..., 3], b[..., 3]) - paddle.minimum(a[..., 1], b[..., 1])
    c_area = paddle.clip(cw, 0, None) * paddle.clip(ch, 0, None) + 1e-6
    return iou - (c_area - union) / c_area