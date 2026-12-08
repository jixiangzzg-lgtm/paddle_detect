"""PP-DocLayoutV4 训练主入口（四边形检测头）。

示例：
    CUDA_VISIBLE_DEVICES=0 python src/train_v4.py --iters 20 --batch-size 2 --pool 64
    CUDA_VISIBLE_DEVICES=0 python src/train_v4.py --config configs/v4_8cls.yaml \
        --iters 2000 --save-dir /data/private/jixiang/code/paddle_train_root/output/v4_8cls_run
"""

import argparse
import json
import os
import random
import sys
import time

import numpy as np
import paddle
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from v4_model import build_v4_model, load_weights  # noqa: E402
from v4_aux import install_aux  # noqa: E402
from coco_dataset import CocoQuadDataset  # noqa: E402
from losses import quad_detr_loss  # noqa: E402
from evaluate import evaluate  # noqa: E402

def apply_freeze(net, mode):
    """冻结部分模块，用于 freeze-head 验证。

    mode: none | backbone | backbone_encoder | heads_only
      - backbone: 只训 backbone 以外
      - backbone_encoder: 再冻结 encoder 及其输入投影/分类头
      - heads_only: 再冻结 decoder 层，只保留 decoder 的 class/bbox 头可训
    """
    if mode == "none":
        return

    def freeze(mod):
        for p in mod.parameters():
            p.stop_gradient = True
        mod.eval()

    if mode in ("backbone", "backbone_encoder", "heads_only"):
        freeze(net.backbone)
    if mode in ("backbone_encoder", "heads_only"):
        for name in ("encoder_input_proj", "encoder", "enc_output",
                     "enc_score_head", "enc_bbox_head"):
            mod = getattr(net, name, None)
            if mod is not None:
                freeze(mod)
    if mode == "heads_only":
        for layer in net.decoder.layers:
            freeze(layer)
        freeze(net.decoder.query_pos_head)
        for name in ("decoder_input_proj", "denoising_class_embed"):
            mod = getattr(net, name, None)
            if mod is not None:
                freeze(mod)


DEFAULTS = {
    "model_dir": "/data/private/jixiang/models/PP-DocLayoutV4_hf",
    "data_root": ("/data/private/jixiang/data/signet/data2/qwen35_step144986_handwritten_finepdfs_8cls_coco_20260825/"
                  "coco_format/cleaned_text_handwritten_8cls_full_20260903_094433"),
    "num_classes": 8,
    "iters": 2000,
    "batch_size": 4,
    "accum_steps": 1,
    "lr": 5e-5,
    "weight_decay": 1e-4,
    "clip_norm": 0.1,
    "freeze": "none",
    "aux_loss": False,
    "warmup_iters": 0,
    "pool": 1024,
    "flip_prob": 0.0,
    "distort_prob": 0.0,
    "seed": 0,
    "save_dir": "/data/private/jixiang/code/paddle_train_root/output/v4_8cls_run",
    "save_every": 0,
    "eval_every": 0,
    "eval_images": 100,
    "empty_cache_every": 200,
    "log_every": 20,
    "resume": None,
    "device": "gpu",
}


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--model-dir")
    ap.add_argument("--data-root")
    ap.add_argument("--num-classes", type=int)
    ap.add_argument("--iters", type=int)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--accum-steps", type=int, help="梯度累积步数，等效 batch = batch_size * accum_steps")
    ap.add_argument("--lr", type=float)
    ap.add_argument("--weight-decay", type=float)
    ap.add_argument("--clip-norm", type=float)
    ap.add_argument("--freeze", choices=["none", "backbone", "backbone_encoder", "heads_only"])
    ap.add_argument("--warmup-iters", type=int, help="前 N iter 线性 warmup")
    ap.add_argument("--aux-loss", action="store_true", default=None,
                    help="启用 encoder/逐层 aux loss + 参考点 detach")
    ap.add_argument("--pool", type=int)
    ap.add_argument("--flip-prob", type=float)
    ap.add_argument("--distort-prob", type=float)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--save-dir")
    ap.add_argument("--save-every", type=int)
    ap.add_argument("--eval-every", type=int)
    ap.add_argument("--eval-images", type=int)
    ap.add_argument("--empty-cache-every", type=int)
    ap.add_argument("--log-every", type=int)
    ap.add_argument("--resume")
    ap.add_argument("--device")
    return ap.parse_args()


def resolve(args):
    cfg = {}
    if args.config:
        cfg = (yaml.safe_load(open(args.config)) or {}).get("train", {}) or {}
    out = dict(DEFAULTS)
    out.update(cfg)
    for k in DEFAULTS:
        v = getattr(args, k.replace("-", "_"), None)
        if v is not None:
            out[k] = v
    return out


def save_ckpt(path, net, opt, it, cfg):
    paddle.save({"model": net.state_dict(), "optimizer": opt.state_dict(),
                 "iter": it, "config": cfg}, path)
    print(f"saved {path}", flush=True)


def main():
    args = parse_args()
    cfg = resolve(args)
    os.makedirs(cfg["save_dir"], exist_ok=True)
    paddle.disable_static()
    paddle.set_device(cfg["device"])
    print("config:", json.dumps(cfg, ensure_ascii=False), flush=True)

    model = build_v4_model(cfg["model_dir"], cfg["num_classes"])
    net = model.model
    if cfg["aux_loss"]:
        install_aux(net)
    net.train()
    apply_freeze(net, cfg["freeze"])
    trainable = [p for p in net.parameters() if not p.stop_gradient]
    print(f"freeze={cfg['freeze']} trainable_params={sum(int(p.numel()) for p in trainable)}", flush=True)

    ds = CocoQuadDataset(cfg["data_root"], split="train", size=800,
                         pool=cfg["pool"], seed=cfg["seed"],
                         flip_prob=cfg["flip_prob"],
                         distort_prob=cfg["distort_prob"])
    print(f"train pool={len(ds)}", flush=True)
    if len(ds) == 0:
        raise RuntimeError("训练集为空，请检查 data_root")

    opt = paddle.optimizer.AdamW(learning_rate=cfg["lr"],
                                 weight_decay=cfg["weight_decay"],
                                 parameters=trainable)
    start_it = 0
    if cfg["resume"]:
        state = paddle.load(cfg["resume"])
        net.set_state_dict(state["model"])
        ckpt_cfg = state.get("config", {}) or {}
        prev_freeze = ckpt_cfg.get("freeze", cfg["freeze"])
        # 冻结配置变化时（如 backbone 解冻）优化器参数集合不同，不能恢复优化器状态
        if "optimizer" in state and prev_freeze == cfg["freeze"]:
            try:
                opt.set_state_dict(state["optimizer"])
            except Exception as e:  # 优化器结构变化时允许只恢复模型
                print("skip optimizer state:", e, flush=True)
        else:
            print(f"skip optimizer state: freeze changed {prev_freeze} -> {cfg['freeze']}", flush=True)
        start_it = int(state.get("iter", 0))
        print(f"resumed from {cfg['resume']} @ iter {start_it}", flush=True)

    log_path = os.path.join(cfg["save_dir"], "train_log.jsonl")
    log_f = open(log_path, "a")
    rng = random.Random(cfg["seed"] + start_it)
    t0 = time.time()
    losses = []
    for it in range(start_it + 1, cfg["iters"] + 1):
        if cfg["warmup_iters"] and it <= cfg["warmup_iters"]:
            opt.set_lr(cfg["lr"] * it / cfg["warmup_iters"])
        elif cfg["warmup_iters"] and it == cfg["warmup_iters"] + 1:
            opt.set_lr(cfg["lr"])
        accum = max(1, int(cfg["accum_steps"]))
        opt.clear_grad()
        lv = 0.0
        stats = {}
        ok = True
        for _ in range(accum):
            x_np, gts = ds.sample(cfg["batch_size"], rng)
            x = paddle.to_tensor(x_np.astype(np.float32) / 255.0)
            out = net(x)
            loss, st = quad_detr_loss(out, gts)
            part = float(loss.numpy())
            if not np.isfinite(part):
                ok = False
                break
            (loss / accum).backward()
            lv += part / accum
            stats = st
        if not ok:
            opt.clear_grad()
            print(f"iter {it} non-finite loss, skip", flush=True)
            continue
        paddle.nn.utils.clip_grad_norm_(net.parameters(), cfg["clip_norm"])
        opt.step()
        opt.clear_grad()
        losses.append(lv)

        if it % cfg["log_every"] == 0 or it == start_it + 1:
            rec = {"iter": it, "loss": round(lv, 4),
                   "eff_batch": cfg["batch_size"] * accum,
                   **{k: round(v, 4) for k, v in stats.items()},
                   "secs": round(time.time() - t0, 1)}
            print(json.dumps(rec, ensure_ascii=False), flush=True)
            log_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            log_f.flush()

        if cfg["empty_cache_every"] and it % cfg["empty_cache_every"] == 0:
            paddle.device.cuda.empty_cache()

        if cfg["eval_every"] and it % cfg["eval_every"] == 0:
            metrics = evaluate(model, cfg["data_root"], cfg["eval_images"])
            print(json.dumps({"iter": it, "eval": metrics}, ensure_ascii=False), flush=True)
            log_f.write(json.dumps({"iter": it, "eval": metrics}, ensure_ascii=False) + "\n")
            log_f.flush()

        if cfg["save_every"] and it % cfg["save_every"] == 0:
            save_ckpt(os.path.join(cfg["save_dir"], f"iter_{it:07d}.pdparams"), net, opt, it, cfg)

    last_path = os.path.join(cfg["save_dir"], "last.pdparams")
    save_ckpt(last_path, net, opt, cfg["iters"], cfg)

    summary = {"iters": cfg["iters"], "loss_first": losses[0] if losses else None,
               "loss_last": losses[-1] if losses else None,
               "loss_avg_last50": float(np.mean(losses[-50:])) if losses else None,
               "secs": round(time.time() - t0, 1),
               "last_weights": last_path}
    if cfg["eval_images"]:
        summary["eval"] = evaluate(model, cfg["data_root"], cfg["eval_images"])
    with open(os.path.join(cfg["save_dir"], "summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    log_f.close()
    print("summary:", json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()