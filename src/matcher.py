"""DETR 风格的 Hungarian 匹配（numpy 实现，训练时按 batch 调用）。"""

import numpy as np
from scipy.optimize import linear_sum_assignment

from quads import giou_np, quad_to_rect

MATCH_CLASS_WEIGHT = 2.0
MATCH_QUAD_WEIGHT = 5.0
MATCH_GIOU_WEIGHT = 2.0


def match_image(pred_quad, pred_prob, gt_quads, gt_rects, gt_cls):
    """单张图匹配。

    Args:
        pred_quad: [Q,10] sigmoid 空间的四边形。
        pred_prob: [Q,C] 类别概率（sigmoid）。
        gt_quads: [G,10]；gt_rects: [G,4] xyxy 归一化；gt_cls: [G]。
    Returns:
        (rows, cols) 匹配的 query / GT 下标。
    """
    pred_r = quad_to_rect(pred_quad)
    gt_r = quad_to_rect(gt_quads)
    r_l1_cost = np.abs(pred_r[:, None, :] - gt_r[None, :, :]).mean(-1) * MATCH_QUAD_WEIGHT
    r_cost = (1.0 - giou_np(pred_r[:, None, :], gt_rects[None, :, :])) * MATCH_GIOU_WEIGHT
    c_cost = -pred_prob[:, gt_cls] * MATCH_CLASS_WEIGHT
    cost = r_l1_cost + r_cost + c_cost
    cost = np.nan_to_num(cost, nan=1e6, posinf=1e6, neginf=1e6)
    rows, cols = linear_sum_assignment(cost)
    return rows, cols


def match_batch(pred_quads, pred_probs, gt_quads, gt_rects, gt_cls):
    """对 batch 内每张图做匹配。

    pred_quads/pred_probs 为 [B,...]；gt_* 为长度 B 的 list。
    返回长度为 B 的 [(rows, cols), ...]。
    """
    return [
        match_image(pred_quads[b], pred_probs[b], gt_quads[b], gt_rects[b], gt_cls[b])
        for b in range(len(gt_cls))
    ]