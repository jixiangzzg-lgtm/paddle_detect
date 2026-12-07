"""把训练好的 V4 8 类模型导出为 Paddle 推理模型，并可选转 ONNX。

用法：
    python src/export_v4.py \
      --weights output/v4_smoke800/last.pdparams \
      --out-dir output/export --onnx

依赖：paddle2onnx（仅转 ONNX 时需要，镜像内可临时 pip install）。
"""

import argparse
import os
import subprocess
import sys

import paddle

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from v4_model import build_v4_model, load_weights  # noqa: E402


class _ExportWrapper(paddle.nn.Layer):
    """把 dict 输出收敛成 (logits, boxes) 两个张量，便于静态图/ONNX 导出。"""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, image):
        out = self.net(image)
        return out["logits"], out["pred_boxes"]


def export(args):
    paddle.disable_static()
    paddle.set_device("cpu")

    model = build_v4_model(args.model_dir, args.num_classes)
    if args.weights:
        load_weights(model, args.weights)
    model.eval()

    wrapper = _ExportWrapper(model.model)
    wrapper.eval()
    batch = args.batch if args.batch > 0 else None
    spec = [paddle.static.InputSpec([batch, 3, args.size, args.size], "float32")]
    static = paddle.jit.to_static(wrapper, input_spec=spec)

    os.makedirs(args.out_dir, exist_ok=True)
    prefix = os.path.join(args.out_dir, args.prefix)
    paddle.jit.save(static, prefix)
    model_file = args.prefix + (".json" if os.path.exists(prefix + ".json") else ".pdmodel")
    params_file = args.prefix + ".pdiparams"
    print("saved:", sorted(os.listdir(args.out_dir)))

    if args.onnx:
        onnx_path = os.path.join(args.out_dir, args.prefix + ".onnx")
        p2o = os.path.join(os.path.dirname(sys.executable), "paddle2onnx")
        if not os.path.exists(p2o):
            p2o = "paddle2onnx"
        cmd = [
            p2o,
            "--model_dir", args.out_dir,
            "--model_filename", model_file,
            "--params_filename", params_file,
            "--opset_version", str(args.opset),
            "--save_file", onnx_path,
            "--enable_onnx_checker", "True",
        ]
        if args.optimize_tool:
            cmd += ["--optimize_tool", args.optimize_tool]
        print("run:", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
        import onnx

        m = onnx.load(onnx_path)
        onnx.checker.check_model(m)
        print(f"onnx ok: {onnx_path} ({os.path.getsize(onnx_path)} bytes)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/opt/weights/PP-DocLayoutV4_hf")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out-dir", default="output/export")
    ap.add_argument("--prefix", default="v4_8cls")
    ap.add_argument("--num-classes", type=int, default=8)
    ap.add_argument("--size", type=int, default=800)
    ap.add_argument("--batch", type=int, default=0, help="0 表示动态 batch；1 表示固定 batch")
    ap.add_argument("--onnx", action="store_true")
    ap.add_argument("--opset", type=int, default=16)
    ap.add_argument("--optimize-tool", default="", help="polygraphy / onnxoptimizer / 空=默认")
    export(ap.parse_args())


if __name__ == "__main__":
    main()