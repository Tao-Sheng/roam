#!/usr/bin/env python3
"""Run the exported SAN fast preset with ONNX Runtime on CPU.

The ONNX graph has a fixed input shape (default 3x320x480) and a fixed
vocabulary/classifier head.  Regenerate it with ``export_san_onnx.py`` when the
labels change.

Usage:
  PYTHONPATH=.deps_san python3 vlm_nav/san_cpu_onnx_seg.py \
      --onnx .cache_san/san_fast_side05.onnx \
      --out docs/results/san_cpu_onnx
"""
import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "examples/elevation_mapping/data/seealpsee_trail"
CHANNELS = ["risk", "steppable", "preferred_area"]
DEFAULTS = {"risk": 1.0, "steppable": 0.0, "preferred_area": 0.0}
VIS_FRAMES = {0, 24, 48, 72, 95}


def load_labels(path, source="previous"):
    from san_cpu_seg import load_labels as _load

    return _load(path, source)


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
    axes[0, 0].imshow(image)
    axes[0, 0].set_title("input")
    for j, (name, cmap) in enumerate(zip(CHANNELS, ["RdYlGn_r", "RdYlGn", "RdYlGn"])):
        im = axes[0, j + 1].imshow(ref[..., j], cmap=cmap, vmin=0, vmax=1)
        axes[0, j + 1].set_title(f"SAN recorded {name}")
        fig.colorbar(im, ax=axes[0, j + 1], fraction=0.046)
        im = axes[1, j].imshow(pred[j], cmap=cmap, vmin=0, vmax=1)
        axes[1, j].set_title(f"SAN ONNX CPU {name}")
        fig.colorbar(im, ax=axes[1, j], fraction=0.046)
    im = axes[1, 3].imshow(diff, cmap="magma", vmin=0, vmax=1)
    axes[1, 3].set_title("|risk diff|")
    fig.colorbar(im, ax=axes[1, 3], fraction=0.046)
    for ax in axes.ravel():
        ax.axis("off")
    fig.suptitle(f"Seealpsee frame {idx:04d}: ONNX CPU vs recorded SAN")
    fig.savefig(out_dir / f"frame_{idx:04d}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", default=str(ROOT / ".cache_san/san_fast_side05.onnx"))
    parser.add_argument("--data", default=str(DATA))
    parser.add_argument("--out", default=str(ROOT / "docs/results/san_cpu_onnx"))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--other-weight", type=float, default=0.3)
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--other-steppable", type=float, default=0.0)
    parser.add_argument("--visual", action="store_true")
    args = parser.parse_args()

    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise SystemExit(
            "onnxruntime is required: pip install onnxruntime"
        ) from exc

    onnx_path = Path(args.onnx)
    if not onnx_path.is_file():
        raise SystemExit(f"missing ONNX model: {onnx_path}\n"
                         "Run vlm_nav/export_san_onnx.py first.")
    meta_path = onnx_path.with_suffix(".json")
    if not meta_path.is_file():
        raise SystemExit(f"missing ONNX metadata: {meta_path}")
    meta = json.loads(meta_path.read_text())
    dynamic_vocab = bool(meta.get("dynamic_vocab", False))
    in_h, in_w = meta["input_shape"][1], meta["input_shape"][2]
    out_h, out_w = meta["output_shape"][1], meta["output_shape"][2]
    if meta.get("rec_downsample_method") != "bilinear":
        print("warning: ONNX metadata does not mark bilinear downsample", flush=True)

    data_dir = Path(args.data)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_npz = np.load(data_dir / "clip.npz") if (data_dir / "clip.npz").is_file() else None
    sem = None
    if ref_npz is not None:
        sem = ref_npz["sem"].astype(np.float32) / 255.0
    values, _ = load_labels(data_dir / "labels.json", meta.get("labels_source", "previous"))
    if dynamic_vocab:
        vocab = list(values) + ["other"]
        text_load_s = 0.0
        classifier_s = 0.0
        t0 = time.time()
        from san_onnx_text import TextClassifier
        text_classifier = TextClassifier(
            meta["weights"],
            meta.get("template_set", "vild"),
            cache_dir=onnx_path.parent / "vocab",
        )
        text_load_s = time.time() - t0
        t0 = time.time()
        classifier_weight = text_classifier.weights(vocab)
        classifier_s = time.time() - t0
    else:
        vocab = list(meta["vocab"])
        text_load_s = 0.0
        classifier_s = 0.0
        classifier_weight = None
        if list(values) + ["other"] != vocab:
            raise SystemExit(
                "vocabulary mismatch between labels.json and ONNX metadata\n"
                f"  labels: {list(values) + ['other']}\n  onnx:   {vocab}"
            )

    so = ort.SessionOptions()
    so.intra_op_num_threads = args.threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    t0 = time.time()
    session = ort.InferenceSession(
        str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"]
    )
    load_s = time.time() - t0
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    classifier_input = None
    if dynamic_vocab:
        names = [x.name for x in session.get_inputs()]
        if "classifier_weight" not in names:
            raise SystemExit(f"dynamic ONNX graph has no classifier_weight input: {names}")
        classifier_input = "classifier_weight"
    print(f"onnx loaded in {load_s:.2f}s; input={in_w}x{in_h}; "
          f"output={session.get_outputs()[0].shape}; threads={args.threads}",
          flush=True)
    if dynamic_vocab:
        print(f"text classifier loaded in {text_load_s:.2f}s; "
              f"classifier weights {classifier_s:.3f}s", flush=True)

    num_frames = len(sem) if sem is not None else len(
        list((data_dir / "images").glob("*.jpg")))
    if args.limit:
        num_frames = min(num_frames, args.limit)
    print(f"frames={num_frames} vocab={vocab}", flush=True)
    if sem is not None:
        ref_h, ref_w = sem.shape[1:3]
    else:
        ref_h, ref_w = out_h, out_w

    records = []
    layers_out = []
    argmax_out = []
    for idx in range(num_frames):
        image = Image.open(data_dir / "images" / f"{idx:04d}.jpg").convert("RGB")
        t = time.perf_counter()
        resized = image.resize((in_w, in_h), Image.Resampling.BILINEAR)
        x = np.asarray(resized).copy().astype(np.float32).transpose(2, 0, 1)
        pre_s = time.perf_counter() - t

        t = time.perf_counter()
        feed = {input_name: x}
        if classifier_input is not None:
            feed[classifier_input] = classifier_weight
        out = session.run([output_name], feed)[0]
        fwd_s = time.perf_counter() - t
        if tuple(out.shape) != (len(vocab), out_h, out_w):
            raise RuntimeError(
                f"unexpected ONNX output {out.shape}; expected "
                f"{(len(vocab), out_h, out_w)}"
            )

        t = time.perf_counter()
        seg = torch.from_numpy(out)
        if "other" in vocab:
            seg[vocab.index("other")] *= args.other_weight
        seg = torch.tanh(seg / 2.0) * 2.0
        norm = torch.softmax(seg / args.temperature, dim=0).clamp(0, 1)
        other_values = dict(DEFAULTS)
        other_values["steppable"] = args.other_steppable
        channels = []
        for channel in CHANNELS:
            layer = torch.zeros_like(norm[0])
            for i, name in enumerate(vocab):
                layer += norm[i] * float(values.get(name, other_values)[channel])
            channels.append(layer)
        layers = torch.stack(channels, dim=0)
        layers = F.interpolate(
            layers.float().unsqueeze(0), size=(ref_h, ref_w),
            mode="bilinear", align_corners=False,
        )[0]
        norm_small = F.interpolate(
            norm.float().unsqueeze(0), size=(ref_h, ref_w),
            mode="bilinear", align_corners=False,
        )[0]
        argmax = norm_small.argmax(0).to(torch.uint8)
        post_s = time.perf_counter() - t

        pred = layers.numpy()
        rec = {
            "frame": idx,
            "preprocess_seconds": pre_s,
            "forward_seconds": fwd_s,
            "post_seconds": post_s,
            "infer_seconds": pre_s + fwd_s + post_s,
        }
        if sem is not None:
            for j, channel in enumerate(CHANNELS):
                rec[channel] = channel_metrics(pred[j], sem[idx, ..., j])
        records.append(rec)
        layers_out.append(pred.astype(np.float16))
        argmax_out.append(argmax.numpy())
        if args.visual and (sem is not None) and idx in VIS_FRAMES:
            save_visual(out_dir, idx, image, sem[idx], pred)
        print(f"{idx + 1}/{num_frames} frame={idx:04d} fwd={fwd_s:.3f}s "
              f"total={pre_s + fwd_s + post_s:.3f}s", flush=True)

    np.savez_compressed(
        out_dir / "san_layers.npz",
        layers=np.stack(layers_out),
        argmax=np.stack(argmax_out),
        vocab=np.array(vocab),
        frames=np.arange(num_frames),
    )
    per_channel = {}
    if sem is not None:
        for channel in CHANNELS:
            per_channel[channel] = {}
            for metric in ["mae", "rmse", "corr"]:
                vals = [r[channel][metric] for r in records
                        if np.isfinite(r[channel][metric])]
                per_channel[channel][metric] = {
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals)),
                }
                print(f"{channel}.{metric}: {np.mean(vals):.4f} +/- "
                      f"{np.std(vals):.4f}", flush=True)

    summary = {
        "model": "SAN ViT-B/16 ONNX Runtime",
        "onnx": str(onnx_path),
        "onnx_metadata": str(meta_path),
        "frames": num_frames,
        "device": "cpu",
        "threads": args.threads,
        "input_shape": [3, in_h, in_w],
        "output_shape": [len(vocab), out_h, out_w],
        "dynamic_vocab": dynamic_vocab,
        "side_scale": meta.get("side_scale"),
        "clip_scale": meta.get("clip_scale"),
        "rec_downsample_method": meta.get("rec_downsample_method"),
        "labels_source": meta.get("labels_source"),
        "vocab": vocab,
        "other_weight": args.other_weight,
        "temperature": args.temperature,
        "other_steppable": args.other_steppable,
        "load_seconds": load_s,
        "text_load_seconds": text_load_s,
        "classifier_seconds": classifier_s,
        "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "timing": {
            "preprocess": {
                "mean": float(np.mean([r["preprocess_seconds"] for r in records])),
                "std": float(np.std([r["preprocess_seconds"] for r in records])),
            },
            "forward": {
                "mean": float(np.mean([r["forward_seconds"] for r in records])),
                "std": float(np.std([r["forward_seconds"] for r in records])),
            },
            "post": {
                "mean": float(np.mean([r["post_seconds"] for r in records])),
                "std": float(np.std([r["post_seconds"] for r in records])),
            },
            "total": {
                "mean": float(np.mean([r["infer_seconds"] for r in records])),
                "std": float(np.std([r["infer_seconds"] for r in records])),
            },
        },
        "per_channel": per_channel,
        "per_frame": records,
        "caveat": "recorded SAN is a model output, not ground truth; "
                  "metrics are agreement with the recording.",
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    (out_dir / "metadata.json").write_text(json.dumps({
        "onnx": meta,
        "weights_sha256": meta.get("weights_sha256"),
        "timing": summary["timing"],
        "peak_rss_mb": summary["peak_rss_mb"],
        "expected": {
            "risk": {"mae": 0.0516, "corr": 0.9669},
            "steppable": {"mae": 0.0839, "corr": 0.9213},
            "preferred_area": {"mae": 0.0686, "corr": 0.9832},
        },
        "caveat": summary["caveat"],
    }, indent=2))
    print(f"saved {out_dir}", flush=True)


if __name__ == "__main__":
    main()
