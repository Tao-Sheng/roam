#!/usr/bin/env python3
"""Repo-facing SAN ONNX Runtime model with runtime vocabulary weights.

This mirrors the ``SANModel.__call__`` contract used by
``SemanticLabelProcessor``:

    {"result": Tensor[C,H,W], "vocabulary": List[str]}

The ONNX graph is the dynamic-vocabulary fast preset (side=0.5, clip=0.5).
The heavy image path runs in ONNX Runtime; only the CLIP text tower is kept in
PyTorch to turn arbitrary terrain labels into classifier weights.
"""
import json
from pathlib import Path
from typing import List

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from san_onnx_text import TextClassifier


class SANONNXModel:
    def __init__(self, onnx_path, weights_path, threads=8):
        self.onnx_path = Path(onnx_path)
        self.meta_path = self.onnx_path.with_suffix(".json")
        if not self.onnx_path.is_file():
            raise FileNotFoundError(
                f"missing ONNX graph: {self.onnx_path}; run export_san_onnx.py"
            )
        if not self.meta_path.is_file():
            raise FileNotFoundError(f"missing ONNX metadata: {self.meta_path}")
        self.meta = json.loads(self.meta_path.read_text())
        if not self.meta.get("dynamic_vocab"):
            raise ValueError(
                "SANONNXModel requires a dynamic-vocab ONNX graph; re-export "
                "with --dynamic-vocab"
            )
        self.in_h, self.in_w = self.meta["input_shape"][1], self.meta["input_shape"][2]
        self.out_h, self.out_w = self.meta["output_shape"][1], self.meta["output_shape"][2]
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise ImportError(
                "onnxruntime is required for SAN_ONNX: pip install onnxruntime"
            ) from exc
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(self.onnx_path), sess_options=so, providers=["CPUExecutionProvider"]
        )
        names = [x.name for x in self.session.get_inputs()]
        if names[:2] != ["image", "classifier_weight"]:
            raise ValueError(f"unexpected dynamic ONNX inputs: {names}")
        self.input_name = names[0]
        self.weight_name = names[1]
        self.output_name = self.session.get_outputs()[0].name
        self.text = TextClassifier(
            weights_path,
            self.meta.get("template_set", "vild"),
            cache_dir=self.onnx_path.parent / "vocab",
        )

    def __call__(
        self,
        image: Image.Image,
        vocabulary: List[str] = [],
        augment_vocabulary=False,
        output_file: str = None,
    ):
        if augment_vocabulary:
            raise NotImplementedError(
                "SAN_ONNX does not implement augment_vocabulary; pass explicit labels"
            )
        image = image.convert("RGB")
        w, h = image.size
        vocab = [str(v).lower().strip() for v in vocabulary]
        vocab = [v for v in vocab if v]
        if "other" not in vocab:
            vocab.append("other")
        weight = self.text.weights(vocab)

        resized = image.resize((self.in_w, self.in_h), Image.Resampling.BILINEAR)
        x = np.asarray(resized).copy().astype(np.float32).transpose(2, 0, 1)
        out = self.session.run(
            [self.output_name],
            {self.input_name: x, self.weight_name: weight},
        )[0]
        expected = (len(vocab), self.out_h, self.out_w)
        if tuple(out.shape) != expected:
            raise RuntimeError(f"unexpected ONNX output {out.shape}; expected {expected}")
        result = torch.from_numpy(out)
        if (self.out_h, self.out_w) != (h, w):
            result = F.interpolate(
                result.unsqueeze(0), size=(h, w), mode="bilinear",
                align_corners=False,
            )[0]
        return {"result": result, "vocabulary": vocab}
