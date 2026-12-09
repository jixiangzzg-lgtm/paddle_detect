"""V4 四边形检测头的 loss：sigmoid focal + 矩形 L1 + GIoU。

支持 aux loss（encoder + decoder 每层），由 v4_aux.install_aux 提供额外输出。
为降低 CPU 匹配开销，aux/encoder 复用主输出的 Hungarian 匹配结果（每步只匹配一次）。
"""

import numpy as np
import paddle
import paddle.nn.functional as F

from matcher import match_batch
from quads import boxes_to_quads, giou_paddle

LOSS_QUAD_WEIGHT = 5.0
LOSS_GIOU_WEIGHT = 2.0
FOCAL_ALPHA = 0.25
FOCAL_GAMMA = 2.0
AUX_WEIGHT = 0.5
ENC_WEIGHT = 0.5


def _quad_rect(quad):
    """[P,10] sigmoid 空间 -> 外包矩形 [P,4]。"""
    w = quad[:, 2::2].max(-1) - quad[:, 2::2].min(-1)
    h = quad[:, 3::2].max(-1) - quad[:, 3::2].min(-1)
    return paddle.stack([
        quad[:, 0] - w / 2, quad[:, 1] - h / 2,
        quad[:, 0] + w / 2, quad[:, 1] + h / 2,
    ], -1)


def _gt_arrays(gts):
    gt_quads = [boxes_to_quads(g[:, :4]) for g in gts]
    gt_rects = [g[:, :4] for g in gts]
    gt_cls = [g[:, 4].astype(np.int64) for g in gts]
    return gt_quads, gt_rects, gt_cls


def _match(logits, pred, gts):
    """对主输出做一次 Hungarian 匹配，返回 matches 与 GT 数组。"""
    gt_quads, gt_rects, gt_cls = _gt_arrays(gts)
    prob_np = 1.0 / (1.0 + np.exp(-logits.numpy()))
    matches = match_batch(pred.numpy(), prob_np, gt_quads, gt_rects, gt_cls)
    return matches, gt_rects, gt_cls


def _loss_one(logits, pred, gts, matches, gt_rects, gt_cls):
    """对一组 (logits, pred_boxes) 计算 loss 与统计量（复用给定匹配）。"""
    B, Q, C = logits.shape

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
    pred_r = _quad_rect(pred_pos)
    gt_r_pos = paddle.to_tensor(np.concatenate(
        [gt_rects[b][cols] for b, (rows, cols) in enumerate(matches) if len(rows)], 0))
    # 框回归在矩形空间做 L1，避免 10 维 corner-offset 在 sigmoid 饱和区梯度病态
    loss_l1 = paddle.abs(pred_r - gt_r_pos).sum(-1).mean()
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


def quad_detr_loss(out, gts):
    """主 loss +（可选）encoder/逐层 aux loss；aux 复用主输出的匹配。"""
    matches, gt_rects, gt_cls = _match(out["logits"], out["pred_boxes"], gts)
    loss, stats = _loss_one(out["logits"], out["pred_boxes"], gts, matches, gt_rects, gt_cls)

    if out.get("aux"):
        aux_losses = []
        for i, a in enumerate(out["aux"]):
            l_i, _ = _loss_one(a["logits"], a["pred_boxes"], gts, matches, gt_rects, gt_cls)
            aux_losses.append(l_i)
            stats[f"aux{i}"] = round(float(l_i.numpy()), 4)
        aux = paddle.stack(aux_losses).mean()
        loss = loss + AUX_WEIGHT * aux
        stats["aux"] = float(aux.numpy())

    if out.get("enc_logits") is not None:
        l_e, _ = _loss_one(out["enc_logits"], out["enc_boxes"], gts, matches, gt_rects, gt_cls)
        loss = loss + ENC_WEIGHT * l_e
        stats["enc"] = float(l_e.numpy())

    return loss, stats