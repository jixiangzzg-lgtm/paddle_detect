"""V4 四边形检测头的 loss：sigmoid focal + L1(quad) + GIoU(外包矩形)。"""

import numpy as np
import paddle
import paddle.nn.functional as F

from matcher import match_batch
from quads import giou_paddle

LOSS_QUAD_WEIGHT = 5.0
LOSS_GIOU_WEIGHT = 2.0
FOCAL_ALPHA = 0.25
FOCAL_GAMMA = 2.0


def _quad_rect(quad):
    """[P,10] sigmoid 空间 -> 外包矩形 [P,4]。"""
    w = quad[:, 2::2].max(-1) - quad[:, 2::2].min(-1)
    h = quad[:, 3::2].max(-1) - quad[:, 3::2].min(-1)
    return paddle.stack([
        quad[:, 0] - w / 2, quad[:, 1] - h / 2,
        quad[:, 0] + w / 2, quad[:, 1] + h / 2,
    ], -1)


def quad_detr_loss(out, gts):
    """计算一个 batch 的总 loss。

    Args:
        out: 模型 forward 的输出 dict（logits / pred_boxes）。
        gts: 长度 B 的 list，每项 [G,5] = [x1,y1,x2,y2,cls_idx]（归一化）。
    Returns:
        (loss, stats) —— stats 为 python float 字典，便于日志。
    """
    from quads import boxes_to_quads

    logits = out["logits"]                       # [B,Q,C] raw
    pred = out["pred_boxes"]                     # [B,Q,10] 模型已输出 sigmoid 空间四边形
    B, Q, C = logits.shape
    logits_np, pred_np = logits.numpy(), pred.numpy()

    gt_quads = [boxes_to_quads(g[:, :4]) for g in gts]
    gt_rects = [g[:, :4] for g in gts]
    gt_cls = [g[:, 4].astype(np.int64) for g in gts]

    prob_np = 1.0 / (1.0 + np.exp(-logits_np))
    matches = match_batch(pred_np, prob_np, gt_quads, gt_rects, gt_cls)

    tgt = np.zeros((B, Q, C), dtype=np.float32)
    pos_b, pos_q = [], []
    for b, (rows, cols) in enumerate(matches):
        tgt[b, rows, gt_cls[b][cols]] = 1.0
        pos_b.append(np.full(len(rows), b))
        pos_q.append(rows)
    pos_b = np.concatenate(pos_b)
    pos_q = np.concatenate(pos_q)
    num_pos = max(len(pos_b), 1)

    tgt_t = paddle.to_tensor(tgt)
    p = F.sigmoid(logits)
    ce = F.binary_cross_entropy_with_logits(logits, tgt_t, reduction="none")
    pt = paddle.where(tgt_t > 0.5, p, 1.0 - p)
    alpha_t = paddle.where(tgt_t > 0.5, paddle.full_like(p, FOCAL_ALPHA),
                           paddle.full_like(p, 1.0 - FOCAL_ALPHA))
    loss_cls = (alpha_t * (1.0 - pt) ** FOCAL_GAMMA * ce).sum() / num_pos

    pred_pos = pred[paddle.to_tensor(pos_b), paddle.to_tensor(pos_q)]
    gt_pos = paddle.to_tensor(np.concatenate(
        [gt_quads[b][cols] for b, (rows, cols) in enumerate(matches) if len(rows)], 0))
    loss_l1 = paddle.abs(pred_pos - gt_pos).sum(-1).mean()

    pred_r = _quad_rect(pred_pos)
    gt_r_pos = paddle.to_tensor(np.concatenate(
        [gt_rects[b][cols] for b, (rows, cols) in enumerate(matches) if len(rows)], 0))
    loss_giou = (1.0 - giou_paddle(pred_r, gt_r_pos)).mean()

    loss = loss_cls + LOSS_QUAD_WEIGHT * loss_l1 + LOSS_GIOU_WEIGHT * loss_giou
    stats = {
        "cls": float(loss_cls.numpy()),
        "l1": float(loss_l1.numpy()),
        "giou": float(loss_giou.numpy()),
        "iou": float(giou_paddle(pred_r.detach(), gt_r_pos).mean().numpy()),
        "num_pos": int(num_pos),
    }
    return loss, stats