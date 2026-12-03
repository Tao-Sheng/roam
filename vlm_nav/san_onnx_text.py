#!/usr/bin/env python3
"""Text-only SAN/CLIP classifier for the dynamic-vocabulary ONNX graph.

The SAN checkpoint contains the CLIP text tower under ``ov_classifier.*``.
This module reconstructs only that tower (no visual encoder, no detectron2
model), which keeps the ONNX Runtime deployment to roughly 1.6 GB image graph
plus a small text classifier instead of the full 2.5-2.8 GB PyTorch model.
"""
import gc
import hashlib
import sys
import types
from pathlib import Path

import numpy as np
import torch


def _ensure_san_import():
    """The caller normally sets PYTHONPATH; give a clearer error otherwise."""
    try:
        import wandb  # noqa: F401
    except ImportError:
        stub = types.ModuleType("wandb")
        stub.init = lambda *a, **k: None
        stub.log = lambda *a, **k: None
        stub.finish = lambda *a, **k: None
        sys.modules["wandb"] = stub
    try:
        import san  # noqa: F401
    except ImportError as exc:
        raise SystemExit(
            "SAN package is required for text weights. Set PYTHONPATH to the "
            "SAN checkout, e.g. PYTHONPATH=.deps_san:/home/nical/Personal/"
            "new_journey/SAN"
        ) from exc


def load_text_classifier(weights_path, template_set="vild"):
    """Load only ``ov_classifier`` from the SAN checkpoint."""
    _ensure_san_import()
    import open_clip
    from san.model.clip_utils.classifier import LearnableBgOvClassifier
    from san.model.clip_utils.utils import get_predefined_templates

    clip_model, _, _ = open_clip.create_model_and_transforms(
        "ViT-B/16", pretrained=None
    )
    classifier = LearnableBgOvClassifier(
        clip_model, templates=get_predefined_templates(template_set)
    )
    state = torch.load(weights_path, map_location="cpu")
    state = state.get("model", state)
    prefix = "ov_classifier."
    sub = {
        key[len(prefix):]: value
        for key, value in state.items()
        if key.startswith(prefix)
    }
    missing, unexpected = classifier.load_state_dict(sub, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f"text classifier state mismatch: missing={missing[:5]} "
            f"unexpected={unexpected[:5]}"
        )
    del state, sub
    # The visual tower is now unreferenced; release its memory.
    del clip_model
    gc.collect()
    classifier.eval()
    return classifier


class TextClassifier:
    """Lazily load the text tower and cache classifier weights per vocabulary."""

    def __init__(self, weights_path, template_set="vild", cache_dir=None):
        self.weights_path = str(Path(weights_path).resolve())
        stat = Path(self.weights_path).stat()
        self.weights_key = f"{self.weights_path}|{stat.st_size}|{stat.st_mtime_ns}"
        self.template_set = template_set
        self.classifier = None
        self.cache = {}
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _cache_file(self, vocabulary):
        key = hashlib.sha1(
            ("%s|%s|%s" % (
                self.weights_key, self.template_set, "\x1f".join(vocabulary)
            )).encode("utf-8")
        ).hexdigest()[:20]
        return self.cache_dir / f"{key}.npy" if self.cache_dir else None

    def weights(self, vocabulary):
        key = tuple(vocabulary)
        if key not in self.cache:
            cache_file = self._cache_file(vocabulary)
            if cache_file is not None and cache_file.is_file():
                self.cache[key] = np.load(cache_file)
                return self.cache[key]
            if self.classifier is None:
                self.classifier = load_text_classifier(
                    self.weights_path, self.template_set
                )
            with torch.no_grad():
                weight = (
                    self.classifier.logit_scale.exp()
                    * self.classifier.get_classifier_by_vocabulary(list(vocabulary))
                )
            self.cache[key] = weight.detach().cpu().numpy()
            if cache_file is not None:
                np.save(cache_file, self.cache[key])
        return self.cache[key]
