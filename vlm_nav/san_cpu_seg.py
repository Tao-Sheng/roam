#!/usr/bin/env python3
"""Run SAN ViT-B/16 on CPU and compare with ROAM's recorded SAN layers.

The repository ships 96 Seealpsee frames with the on-board SAN semantic layers
(``clip.npz:sem``).  This script runs the actual SAN checkpoint on CPU with the
same labels, writes the three semantic layers, and reports timing, RSS and
agreement with the recorded layers.

Usage:
  PYTHONPATH=.deps_san:/home/nical/Personal/new_journey/SAN \
    python3 vlm_nav/san_cpu_seg.py
"""

import argparse
import json
import os
import re
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "examples/elevation_mapping/data/seealpsee_trail"
SAN_REPO = Path(os.environ.get("SAN_REPO", "/home/nical/Personal/new_journey/SAN"))
CHANNELS = ["risk", "steppable", "preferred_area"]
DEFAULTS = {"risk": 1.0, "steppable": 0.0, "preferred_area": 0.0}
VIS_FRAMES = {0, 24, 48, 72, 95}


def load_labels(path, source="current"):
    data = json.load(open(path))
    if source == "previous":
        # labels.json embeds the VLM's previous estimate inside the raw response.
        m = re.search(r"Previous Estimate:\s*(\{.*?\})\s*Memory:", data["response"], re.S)
        if not m:
            raise ValueError("Previous Estimate not found in labels.json response")
        return json.loads(m.group(1)), data
    return data["label_estimation"], data


def resize_for_san(image, short_side=640):
    """Official SAN preprocessing: resize short side to ``short_side``."""
    w, h = image.size
    if w < h:
        return image.resize((int(short_side), int(h * short_side / w)),
                            Image.Resampling.BILINEAR)
    return image.resize((int(w * short_side / h), int(short_side)),
                        Image.Resampling.BILINEAR)


def normalize_semantic(sem_seg, vocab, other_weight=0.3, temperature=0.3):
    seg = sem_seg.float().clone()
    if "other" in vocab:
        seg[vocab.index("other")] *= other_weight
    seg = torch.tanh(seg / 2.0) * 2.0
    return torch.softmax(seg / temperature, dim=0).clamp(0, 1)


def build_layers(normalized, vocab, values, other_values=None):
    if other_values is None:
        other_values = DEFAULTS
    layers = []
    for channel in CHANNELS:
        layer = torch.zeros_like(normalized[0])
        for i, name in enumerate(vocab):
            v = values.get(name, other_values)[channel]
            layer += normalized[i] * float(v)
        layers.append(layer)
    return torch.stack(layers, dim=0)


def corr(a, b):
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    if a.size < 2 or a.std() < 1e-8 or b.std() < 1e-8:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def channel_metrics(pred, ref):
    d = pred.astype(np.float64) - ref.astype(np.float64)
    return {
        "mae": float(np.mean(np.abs(d))),
        "rmse": float(np.sqrt(np.mean(d * d))),
        "corr": corr(pred, ref),
    }


def save_visual(out_dir, idx, image, ref, pred):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    diff = np.abs(pred[0] - ref[..., 0])
    fig, axes = plt.subplots(2, 4, figsize=(20, 8), constrained_layout=True)
    axes[0, 0].imshow(image); axes[0, 0].set_title("input")
    for j, (name, cmap) in enumerate(zip(CHANNELS, ["RdYlGn_r", "RdYlGn", "RdYlGn"])):
        im = axes[0, j + 1].imshow(ref[..., j], cmap=cmap, vmin=0, vmax=1)
        axes[0, j + 1].set_title(f"SAN recorded {name}")
        fig.colorbar(im, ax=axes[0, j + 1], fraction=0.046)
        im = axes[1, j].imshow(pred[j], cmap=cmap, vmin=0, vmax=1)
        axes[1, j].set_title(f"SAN live CPU {name}")
        fig.colorbar(im, ax=axes[1, j], fraction=0.046)
    im = axes[1, 3].imshow(diff, cmap="magma", vmin=0, vmax=1)
    axes[1, 3].set_title("|risk diff|")
    fig.colorbar(im, ax=axes[1, 3], fraction=0.046)
    for ax in axes.ravel():
        ax.axis("off")
    fig.suptitle(f"Seealpsee frame {idx:04d}: live SAN CPU vs recorded SAN")
    fig.savefig(out_dir / f"frame_{idx:04d}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def load_model(config_file, weights, clip_pretrained=None):
    # SAN imports wandb in san.utils.events, but inference never uses it.
    # Supply a tiny stub instead of installing the full wandb client.
    try:
        import wandb  # noqa: F401
    except ImportError:
        import types
        stub = types.ModuleType("wandb")
        stub.init = lambda *a, **k: None
        stub.log = lambda *a, **k: None
        stub.finish = lambda *a, **k: None
        sys.modules["wandb"] = stub

    from detectron2.checkpoint import DetectionCheckpointer
    from detectron2.config import get_cfg
    from detectron2.engine import DefaultTrainer
    from detectron2.projects.deeplab import add_deeplab_config
    from san import add_san_config

    cfg = get_cfg()
    add_deeplab_config(cfg)
    add_san_config(cfg)
    cfg.merge_from_file(config_file)
    cfg.MODEL.DEVICE = "cpu"
    # The SAN checkpoint contains the frozen CLIP weights as part of the model.
    # Avoid OpenCLIP's separate OpenAI download unless explicitly requested.
    cfg.MODEL.SAN.CLIP_PRETRAINED_NAME = clip_pretrained
    cfg.freeze()
    model = DefaultTrainer.build_model(cfg)
    DetectionCheckpointer(model, save_dir=cfg.OUTPUT_DIR).resume_or_load(
        weights, resume=False)
    model.eval()
    return model, cfg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(DATA))
    parser.add_argument("--out", default=str(ROOT / "docs/images/cpu_san"))
    parser.add_argument("--config",
                        default=str(SAN_REPO / "configs/san_clip_vit_res4_coco.yaml"))
    parser.add_argument("--weights", default=str(ROOT / ".cache_san/san_vit_b_16.pth"))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--other-weight", type=float, default=0.3)
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--labels-source", choices=["current", "previous"],
                        default="current",
                        help="current label_estimation or the VLM Previous Estimate")
    parser.add_argument("--other-steppable", type=float, default=0.0,
                        help="0.0 matches the repo/recorded layers; the paper "
                             "reports 1.0 (use --other-steppable 1.0)")
    parser.add_argument("--side-scale", type=float, default=1.0,
                        help="side-adapter input scale relative to the canonical "
                             "short side 640 (default: 1.0)")
    parser.add_argument("--clip-scale", type=float, default=0.5,
                        help="CLIP input scale relative to the canonical 640 "
                             "(default: 0.5, i.e. half of the side input)")
    parser.add_argument("--clip-pretrained", default=None,
                        help="None (SAN checkpoint carries CLIP weights) or openai")
    args = parser.parse_args()
    if args.side_scale <= 0 or args.clip_scale <= 0:
        parser.error("--side-scale and --clip-scale must be positive")

    torch.set_num_threads(args.threads)
    data_dir = Path(args.data)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    d = np.load(data_dir / "clip.npz")
    sem = d["sem"].astype(np.float32) / 255.0
    values, raw = load_labels(data_dir / "labels.json", args.labels_source)
    names = list(values)
    vocab = names + ["other"]
    num_frames = len(sem)
    if args.limit:
        num_frames = min(num_frames, args.limit)
    print(f"frames={num_frames} vocab={vocab}", flush=True)

    t0 = time.time()
    model, cfg = load_model(args.config, args.weights, args.clip_pretrained)
    # Keep the CLIP feature resolution independent of the side-adapter input.
    model.clip_resolution = args.clip_scale / args.side_scale
    load_s = time.time() - t0
    print(f"model loaded in {load_s:.1f}s; device=cpu; "
          f"side_scale={args.side_scale} clip_scale={args.clip_scale}", flush=True)

    layers_out = []
    argmax_out = []
    records = []
    h, w = sem.shape[1:3]
    for idx in range(num_frames):
        image = Image.open(data_dir / "images" / f"{idx:04d}.jpg").convert("RGB")
        t_pre = time.time()
        resized = resize_for_san(image, 640.0 * args.side_scale)
        x = torch.from_numpy(np.asarray(resized).copy()).float().permute(2, 0, 1)
        pre_s = time.time() - t_pre

        t_inf = time.time()
        with torch.inference_mode():
            result = model([{
                "image": x,
                "height": image.size[1],
                "width": image.size[0],
                "vocabulary": vocab,
            }])[0]["sem_seg"]
        fwd_s = time.time() - t_inf

        t_post = time.time()
        if isinstance(result, np.ndarray):
            result = torch.from_numpy(result)
        if result.shape[0] == len(vocab) + 1:
            # Defensive: drop the no-object channel if a checkpoint returns it.
            result = result[:len(vocab)]
        if result.shape[0] != len(vocab):
            raise RuntimeError(f"unexpected SAN output {tuple(result.shape)} for {len(vocab)} vocab")
        norm = normalize_semantic(result, vocab, args.other_weight, args.temperature)
        other_values = dict(DEFAULTS)
        other_values["steppable"] = args.other_steppable
        layers = build_layers(norm, vocab, values, other_values)
        layers = F.interpolate(layers.float().unsqueeze(0), size=(h, w),
                               mode="bilinear", align_corners=False)[0]
        norm_small = F.interpolate(norm.float().unsqueeze(0), size=(h, w),
                                   mode="bilinear", align_corners=False)[0]
        argmax = norm_small.argmax(0).to(torch.uint8)
        post_s = time.time() - t_post

        pred = layers.numpy()
        ref = sem[idx]
        rec = {"frame": idx, "preprocess_seconds": pre_s, "forward_seconds": fwd_s,
               "post_seconds": post_s, "infer_seconds": pre_s + fwd_s + post_s}
        for j, ch in enumerate(CHANNELS):
            rec[ch] = channel_metrics(pred[j], ref[..., j])
        records.append(rec)
        layers_out.append(pred.astype(np.float16))
        argmax_out.append(argmax.numpy())

        if idx in VIS_FRAMES:
            save_visual(out_dir, idx, image, ref, pred)
        print(f"{idx+1}/{num_frames} frame={idx:04d} fwd={fwd_s:.2f}s "
              f"total={pre_s+fwd_s+post_s:.2f}s", flush=True)

    layers_arr = np.stack(layers_out)
    argmax_arr = np.stack(argmax_out)
    np.savez_compressed(out_dir / "san_layers.npz", layers=layers_arr,
                        argmax=argmax_arr, vocab=np.array(vocab), frames=np.arange(num_frames))
    for ch in CHANNELS:
        for metric in ["mae", "rmse", "corr"]:
            vals = [r[ch][metric] for r in records if np.isfinite(r[ch][metric])]
            print(f"{ch}.{metric}: {np.mean(vals):.4f} +/- {np.std(vals):.4f}", flush=True)

    summary = {
        "model": "SAN ViT-B/16",
        "config": args.config,
        "weights": args.weights,
        "frames": num_frames,
        "resolution": [h, w],
        "vocab": vocab,
        "load_seconds": load_s,
        "device": "cpu",
        "threads": args.threads,
        "labels_source": args.labels_source,
        "side_scale": args.side_scale,
        "clip_scale": args.clip_scale,
        "clip_resolution": args.clip_scale / args.side_scale,
        "other_weight": args.other_weight,
        "temperature": args.temperature,
        "other_steppable": args.other_steppable,
        "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "timing": {
            "preprocess": {"mean": float(np.mean([r["preprocess_seconds"] for r in records])),
                           "std": float(np.std([r["preprocess_seconds"] for r in records]))},
            "forward": {"mean": float(np.mean([r["forward_seconds"] for r in records])),
                        "std": float(np.std([r["forward_seconds"] for r in records]))},
            "post": {"mean": float(np.mean([r["post_seconds"] for r in records])),
                     "std": float(np.std([r["post_seconds"] for r in records]))},
            "total": {"mean": float(np.mean([r["infer_seconds"] for r in records])),
                      "std": float(np.std([r["infer_seconds"] for r in records]))},
        },
        "per_channel": {
            ch: {metric: {
                "mean": float(np.mean([r[ch][metric] for r in records if np.isfinite(r[ch][metric])])),
                "std": float(np.std([r[ch][metric] for r in records if np.isfinite(r[ch][metric])])),
            } for metric in ["mae", "rmse", "corr"]}
            for ch in CHANNELS
        },
        "per_frame": records,
    }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2), flush=True)
    print(f"saved {out_dir}", flush=True)


if __name__ == "__main__":
    main()
