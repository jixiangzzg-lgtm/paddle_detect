"""V4 训练稳定器：encoder aux loss + 逐层 aux loss + 参考点 detach。

通过运行时 monkeypatch PaddleX 的 V4 decoder/model 实现（不改 site-packages）：
- decoder 每层都输出 class/bbox（"aux" 列表），不再只算最后一层；
- decoder 把参考点 detach 后再送入注意力/query embedding，避免 inverse_sigmoid 梯度爆炸；
- model 额外返回 encoder top-k 的类别/框（"enc_logits"/"enc_boxes"）。

启用方式：
    from v4_aux import install_aux
    install_aux(model.model)
"""

import paddle
import paddle.nn.functional as F

from paddlex.inference.models.object_detection.modeling.pp_doclayout_v4 import (
    PPDocLayoutV4Decoder,
    PPDocLayoutV4Model,
    inverse_sigmoid,
    quad10d_to_rect,
)


def _decoder_forward(
    self,
    inputs_embeds,
    encoder_hidden_states,
    reference_points,
    spatial_shapes,
    spatial_shapes_list,
    level_start_index,
    order_head,
    global_pointer,
    roor_order_head,
    roor_global_pointer,
    s2r_fusion,
):
    hidden_states = inputs_embeds
    reference_points = F.sigmoid(reference_points)
    aux = []
    last_index = len(self.layers) - 1

    for idx, decoder_layer in enumerate(self.layers):
        # 参考点 detach：只作为采样坐标/位置编码，不反传梯度
        ref_in = reference_points.detach()
        if self.num_coords > 4:
            reference_points_input = quad10d_to_rect(ref_in).unsqueeze(2)
        else:
            reference_points_input = ref_in.unsqueeze(2)

        hidden_states = decoder_layer(
            hidden_states,
            object_queries_position_embeddings=self.query_pos_head(ref_in),
            encoder_hidden_states=encoder_hidden_states,
            reference_points=reference_points_input,
            spatial_shapes=spatial_shapes,
            spatial_shapes_list=spatial_shapes_list,
            level_start_index=level_start_index,
            encoder_attention_mask=None,
        )

        reference_points = F.sigmoid(
            self.bbox_embed[idx](hidden_states) + inverse_sigmoid(reference_points)
        )
        logits_i = self.class_embed[idx](hidden_states)
        aux.append({"logits": logits_i, "pred_boxes": reference_points})

        if idx != last_index:
            continue

        valid_query = (
            hidden_states[:, -self.num_queries :]
            if self.num_queries is not None
            else hidden_states
        )
        roor_logits = roor_global_pointer(roor_order_head[idx](valid_query))
        rel_dir = global_pointer(order_head[idx](valid_query))
        rel_logits = (
            s2r_fusion(rel_dir, roor_logits) if s2r_fusion is not None else rel_dir
        )

    return {
        "pred_boxes": reference_points,
        "logits": aux[-1]["logits"],
        "rel_order_logits": rel_logits,
        "roor_order_logits": roor_logits,
        "aux": aux,
    }


def _model_forward(self, pixel_values):
    features = self.backbone(pixel_values)
    proj_feats = [
        self.encoder_input_proj[level](source)
        for level, source in enumerate(features[1:])
    ]
    encoder_outputs = self.encoder(proj_feats)

    sources = [
        self.decoder_input_proj[level](source)
        for level, source in enumerate(encoder_outputs)
    ]

    source_flatten = []
    spatial_shapes_list = []
    spatial_shapes = paddle.empty([len(sources), 2], dtype="int64")
    for level, source in enumerate(sources):
        height, width = source.shape[-2:]
        spatial_shapes[level, 0] = height
        spatial_shapes[level, 1] = width
        spatial_shapes_list.append((height, width))
        source_flatten.append(source.flatten(2).transpose([0, 2, 1]))
    source_flatten = paddle.concat(source_flatten, axis=1)
    level_start_index = paddle.concat(
        [paddle.zeros([1], dtype="int64"), spatial_shapes.prod(1).cumsum(0)[:-1]]
    )

    anchors, valid_mask = self.generate_anchors(
        tuple(spatial_shapes_list), dtype=source_flatten.dtype
    )

    memory = valid_mask.astype(source_flatten.dtype) * source_flatten
    output_memory = self.enc_output(memory)

    enc_outputs_class = self.enc_score_head(output_memory)
    enc_outputs_coord_logits = self.enc_bbox_head(output_memory) + anchors

    _, topk_ind = paddle.topk(
        enc_outputs_class.max(-1), self.config.num_queries, axis=1
    )
    gather_idx = topk_ind.unsqueeze(-1)
    reference_points_unact = paddle.take_along_axis(
        enc_outputs_coord_logits,
        gather_idx.expand([-1, -1, enc_outputs_coord_logits.shape[-1]]),
        axis=1,
    )

    if self.config.learn_initial_query:
        target = self.weight_embedding.weight.unsqueeze(0).expand(
            [source_flatten.shape[0], -1, -1]
        )
    else:
        target = paddle.take_along_axis(
            output_memory,
            gather_idx.expand([-1, -1, output_memory.shape[-1]]),
            axis=1,
        )

    outputs = self.decoder(
        inputs_embeds=target,
        encoder_hidden_states=source_flatten,
        reference_points=reference_points_unact,
        spatial_shapes=spatial_shapes,
        spatial_shapes_list=spatial_shapes_list,
        level_start_index=level_start_index,
        order_head=self.decoder_order_head,
        global_pointer=self.decoder_global_pointer,
        roor_order_head=self.decoder_roor_order_head,
        roor_global_pointer=self.decoder_roor_global_pointer,
        s2r_fusion=self.s2r_fusion,
    )

    # encoder aux：取 top-k 位置的类别分与框（框转 sigmoid 空间）
    outputs["enc_logits"] = paddle.take_along_axis(
        enc_outputs_class,
        gather_idx.expand([-1, -1, enc_outputs_class.shape[-1]]),
        axis=1,
    )
    outputs["enc_boxes"] = F.sigmoid(reference_points_unact)

    if self.config.deform_pred and self.config.deform_out:
        raw = self.deform_head(encoder_outputs[self.config.deform_level].detach())
        prob = F.softmax(raw[:, :4], axis=-1)
        quadrant = paddle.argmax(prob, axis=-1).astype(raw.dtype)
        angle = 90.0 * quadrant + 45.0 * raw[:, 4]
        angle = (
            paddle.mod(angle + 180.0, paddle.full([1], 360.0, dtype=raw.dtype))
            - 180.0
        )
        bins = self.config.deform_kbins
        centers = self.deform_bin_centers.astype(raw.dtype)
        kx = (F.softmax(raw[:, 6 : 6 + bins], axis=-1) * centers).sum(-1)
        ky = (F.softmax(raw[:, 6 + bins : 6 + 2 * bins], axis=-1) * centers).sum(-1)
        outputs["warp_params"] = paddle.stack(
            [angle, prob.max(-1), 45.0 * raw[:, 5], kx, ky], axis=-1
        )
    return outputs


def install_aux(model):
    """对已构建的 PPDocLayoutV4 模型启用 aux 输出与参考点 detach。"""
    PPDocLayoutV4Decoder.forward = _decoder_forward
    PPDocLayoutV4Model.forward = _model_forward
    return model