"""PP-DocLayoutV4 自建训练用的模型加载。

只保留四边形检测所需的 backbone/encoder/decoder + class/quad 头：
- deform_pred=False / deform_out=False：不构建页面形变头；
- use_s2r=False：不启用阅读顺序的 S2R 融合（order 头仍在模型里但不参与 loss）；
- num_labels=8：分类头换成业务 8 类，25 类旧头因形状不匹配跳过加载。
"""

import numpy as np
import paddle


def build_v4_model(model_dir, num_classes=8, deform=False, use_s2r=False,
                   class_prior=0.01):
    """加载 HF safetensors 形式的 V4 训练态权重。

    Args:
        model_dir: 含 config.json / model.safetensors 的目录。
        num_classes: 业务类别数。
        deform: 是否构建页面形变头（默认关闭）。
        use_s2r: 是否启用 S2R 阅读顺序融合（默认关闭）。
        class_prior: 分类头 bias 先验概率，用于稳定 sigmoid focal。
    """
    from paddlex.inference.models.object_detection.modeling.pp_doclayout_v4 import (
        PPDocLayoutV4,
        PPDocLayoutV4Config,
    )

    cfg = PPDocLayoutV4Config.from_pretrained(model_dir)
    cfg.num_labels = num_classes
    cfg.deform_pred = deform
    cfg.deform_out = deform
    cfg.use_s2r = use_s2r
    model = PPDocLayoutV4.from_pretrained(
        model_dir,
        config=cfg,
        convert_from_hf=True,
        ignore_mismatched_sizes=True,
    )
    if class_prior is not None:
        prior = -np.log((1.0 - class_prior) / class_prior)
        heads = [model.model.enc_score_head] + list(model.model.decoder.class_embed)
        with paddle.no_grad():
            for head in heads:
                head.bias.set_value(paddle.full_like(head.bias, prior))
    return model


def load_weights(model, path):
    """加载本仓库训练产出的 state_dict（net.state_dict()）。"""
    state = paddle.load(path)
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    model.model.set_state_dict(state)
    return model