#!/usr/bin/env python3
"""Export the SAN ViT-B/16 CPU fast preset to a fixed-shape ONNX graph.

The official SAN recognition head uses adaptive max pooling to align the
side-adapter attention bias with the CLIP feature map.  That operator is not
exportable by torch 1.12's ONNX exporter, so this exporter switches
``MODEL.SAN.REC_DOWNSAMPLE_METHOD`` to ``bilinear``.  At the recommended
``side_scale=0.5`` the bias is already at the CLIP resolution, so this change is
an identity and ONNX matches the max-pooled PyTorch model to about 1e-5.  At
larger side scales the bilinear graph differs from max pooling.

Usage:
  PYTHONPATH=.deps_onnx:.deps_san:SAN_REPO python3 vlm_nav/export_san_onnx.py \
      --config SAN_REPO/configs/san_clip_vit_res4_coco.yaml \
      --weights .cache_san/san_vit_b_16.pth \
      --data examples/elevation_mapping/data/seealpsee_trail \
      --side-scale 0.5 --clip-scale 0.5 \
      --input-height 320 --input-width 480 \
      --output-height 427 --output-width 640 \
      --out .cache_san/san_fast_side05.onnx
"""
import argparse
import hashlib
import json
import sys
import tempfile
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vlm_nav"))

from san_cpu_seg import load_labels, load_model  # noqa: E402


class SANCoreShape(nn.Module):
    """Inference-only SAN image path with a fixed spatial shape."""

    def __init__(self, model, out_h, out_w):
        super().__init__()
        self.model = model
        self.out_h = out_h
        self.out_w = out_w

    def _forward(self, image, classifier_weight):
        model = self.model
        x = (image - model.pixel_mean) / model.pixel_std
        clip_input = F.interpolate(
            x.unsqueeze(0), scale_factor=model.clip_resolution, mode="bilinear"
        )[0]
        clip_features = model.clip_visual_extractor(clip_input.unsqueeze(0))
        mask_preds, attn_biases = model.side_adapter_network(
            x.unsqueeze(0), clip_features
        )
        mask_emb = model.clip_rec_head(
            clip_features, attn_biases[-1], normalize=True
        )
        mask_logits = torch.einsum("bqc,nc->bqn", mask_emb, classifier_weight)
        mask_pred = F.interpolate(
            mask_preds[-1],
            size=(x.shape[-2], x.shape[-1]),
            mode="bilinear",
            align_corners=False,
        )
        mask_pred = F.interpolate(
            mask_pred,
            size=(self.out_h, self.out_w),
            mode="bilinear",
            align_corners=False,
        )
        mask_cls = F.softmax(mask_logits, dim=-1)[..., :-1]
        return torch.einsum("bqc,bqhw->bchw", mask_cls, mask_pred.sigmoid())[0]


class SANFixedShape(SANCoreShape):
    """Minimal inference-only SAN wrapper with a fixed vocabulary."""

    def __init__(self, model, vocab, out_h, out_w):
        super().__init__(model, out_h, out_w)
        weight = (
            model.ov_classifier.logit_scale.exp()
            * model.ov_classifier.get_classifier_by_vocabulary(vocab)
        )
        self.register_buffer("classifier_weight", weight.detach().clone())

    def forward(self, image):
        return self._forward(image, self.classifier_weight)


class SANDynamicShape(SANCoreShape):
    """Image path with runtime classifier weights (open vocabulary)."""

    def forward(self, image, classifier_weight):
        return self._forward(image, classifier_weight)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--data", default=str(
        ROOT / "examples/elevation_mapping/data/seealpsee_trail"))
    parser.add_argument("--labels-source", choices=["current", "previous"],
                        default="previous")
    parser.add_argument("--side-scale", type=float, default=0.5)
    parser.add_argument("--clip-scale", type=float, default=0.5)
    parser.add_argument("--input-height", type=int, default=320)
    parser.add_argument("--input-width", type=int, default=480)
    parser.add_argument("--output-height", type=int, default=427)
    parser.add_argument("--output-width", type=int, default=640)
    parser.add_argument("--opset", type=int, default=15)
    parser.add_argument("--dynamic-vocab", action="store_true",
                        help="export a second input for runtime classifier "
                             "weights; output class dimension becomes dynamic")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    try:
        import onnx  # noqa: F401
    except ImportError as exc:
        raise SystemExit(
            "onnx is required only for export. Install it with:\n"
            "  pip install --target .deps_onnx --no-deps 'onnx==1.14.1'"
        ) from exc
    import onnx

    data_dir = Path(args.data)
    values, _ = load_labels(data_dir / "labels.json", args.labels_source)
    vocab = list(values) + ["other"]

    # torch 1.12 cannot export adaptive max pooling; bilinear is equivalent in
    # shape and is supported by the SAN config.
    base_cfg = Path(args.config).resolve()
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        f.write(f'_BASE_: "{base_cfg}"\n')
        f.write("MODEL:\n  SAN:\n    REC_DOWNSAMPLE_METHOD: \"bilinear\"\n")
        tmp_cfg = f.name
    try:
        model, cfg = load_model(
            tmp_cfg, args.weights, clip_pretrained=None
        )
    finally:
        Path(tmp_cfg).unlink(missing_ok=True)
    model.clip_resolution = args.clip_scale / args.side_scale
    model.eval()

    example = torch.zeros(
        3, args.input_height, args.input_width, dtype=torch.float32
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if args.dynamic_vocab:
        core = SANDynamicShape(
            model, args.output_height, args.output_width
        ).eval()
        example_weight = (
            model.ov_classifier.logit_scale.exp()
            * model.ov_classifier.get_classifier_by_vocabulary(vocab)
        ).detach()
        with torch.inference_mode():
            torch.onnx.export(
                core,
                (example, example_weight),
                str(out),
                opset_version=args.opset,
                do_constant_folding=True,
                input_names=["image", "classifier_weight"],
                output_names=["semseg"],
                dynamic_axes={
                    "classifier_weight": {0: "N"},
                    "semseg": {0: "C"},
                },
            )
    else:
        core = SANFixedShape(
            model, vocab, args.output_height, args.output_width
        ).eval()
        with torch.inference_mode():
            torch.onnx.export(
                core,
                example,
                str(out),
                opset_version=args.opset,
                do_constant_folding=True,
                input_names=["image"],
                output_names=["semseg"],
            )
    export_s = time.time() - t0

    meta = {
        "format": ("san-vit-b16-onnx-dynamic-vocab" if args.dynamic_vocab
                   else "san-vit-b16-onnx-fixed-shape"),
        "onnx": str(out),
        "onnx_bytes": out.stat().st_size,
        "onnx_sha256": sha256(out),
        "export_seconds": export_s,
        "config": str(base_cfg),
        "weights": str(Path(args.weights).resolve()),
        "weights_sha256": sha256(args.weights),
        "labels_source": args.labels_source,
        "dynamic_vocab": args.dynamic_vocab,
        "vocab": None if args.dynamic_vocab else vocab,
        "example_vocab": vocab if args.dynamic_vocab else None,
        "classifier_dim": 512 if args.dynamic_vocab else None,
        "template_set": cfg.MODEL.SAN.CLIP_TEMPLATE_SET,
        "side_scale": args.side_scale,
        "clip_scale": args.clip_scale,
        "clip_resolution": args.clip_scale / args.side_scale,
        "input_shape": [3, args.input_height, args.input_width],
        "output_shape": (["C", args.output_height, args.output_width]
                         if args.dynamic_vocab else
                         [len(vocab), args.output_height, args.output_width]),
        "classifier_input": "classifier_weight" if args.dynamic_vocab else None,
        "rec_downsample_method": "bilinear",
        "opset": args.opset,
        "torch_version": torch.__version__,
        "onnx_version": onnx.__version__,
        "note": "Export switches adaptive max pooling to bilinear. At "
                "side_scale=0.5 the rec-head bias is already 30x20, so this is "
                "an identity and ONNX matches the max-pool graph to ~1e-5. At "
                "other side scales the bilinear graph differs from max pooling.",
    }
    meta_path = out.with_suffix(".json")
    meta_path.write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    print(f"wrote {out} and {meta_path}")


if __name__ == "__main__":
    main()
