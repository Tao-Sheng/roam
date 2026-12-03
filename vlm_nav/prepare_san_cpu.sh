#!/usr/bin/env bash
# Download the SAN ViT-B/16 checkpoint and export the fixed 9-class ONNX graph.
#
# Usage:
#   ./vlm_nav/prepare_san_cpu.sh
#   SAN_REPO=/path/to/SAN ./vlm_nav/prepare_san_cpu.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SAN_REPO="${SAN_REPO:-/home/nical/Personal/new_journey/SAN}"
DEPS="${SAN_DEPS:-$ROOT/.deps_san}"
ONNX_DEPS="${SAN_ONNX_DEPS:-$ROOT/.deps_onnx}"
WEIGHTS="${SAN_WEIGHTS:-$ROOT/.cache_san/san_vit_b_16.pth}"
ONNX="${SAN_ONNX:-$ROOT/.cache_san/san_fast_side05.onnx}"
DATA="${SAN_DATA:-$ROOT/examples/elevation_mapping/data/seealpsee_trail}"
WEIGHTS_URL="https://huggingface.co/Mendel192/san/resolve/main/san_vit_b_16.pth"
WEIGHTS_SHA="d616d2767b206d66b70a7742398c9b818beaf9742e134894449196af11bf19da"
ONNX_SHA="c11f5fea1c483517ad6162c333a7ee35de38b3eddd4e05dd53865024c2db1e22"

mkdir -p "$(dirname "$WEIGHTS")" "$(dirname "$ONNX")"

if [[ ! -f "$WEIGHTS" ]]; then
  echo "downloading SAN ViT-B/16 weights (699 MB) ..."
  tmp="$WEIGHTS.part"
  curl -L --retry 5 --retry-all-errors --max-time 1800 -o "$tmp" "$WEIGHTS_URL"
  actual="$(sha256sum "$tmp" | awk '{print $1}')"
  if [[ "$actual" != "$WEIGHTS_SHA" ]]; then
    rm -f "$tmp"
    echo "weight SHA256 mismatch: expected $WEIGHTS_SHA, got $actual" >&2
    exit 1
  fi
  mv "$tmp" "$WEIGHTS"
fi

if command -v sha256sum >/dev/null 2>&1; then
  actual="$(sha256sum "$WEIGHTS" | awk '{print $1}')"
  if [[ "$actual" != "$WEIGHTS_SHA" ]]; then
    echo "weight SHA256 mismatch: expected $WEIGHTS_SHA, got $actual" >&2
    exit 1
  fi
fi

if [[ ! -f "$SAN_REPO/configs/san_clip_vit_res4_coco.yaml" ]]; then
  echo "missing SAN checkout: $SAN_REPO" >&2
  echo "set SAN_REPO=/path/to/SAN" >&2
  exit 1
fi
if [[ ! -f "$DATA/labels.json" ]]; then
  echo "missing labels: $DATA/labels.json" >&2
  exit 1
fi
for d in "$DEPS" "$ONNX_DEPS"; do
  if [[ ! -d "$d" ]]; then
    echo "missing dependency directory: $d" >&2
    echo "install instructions are in docs/san_cpu_onnx_fast_test_zh.md" >&2
    exit 1
  fi
done
if ! PYTHONPATH="$ONNX_DEPS:$DEPS:$SAN_REPO" python3 -c 'import onnx' >/dev/null 2>&1; then
  echo "onnx is missing in $ONNX_DEPS" >&2
  echo "python3 -m pip install --target .deps_onnx --no-deps 'onnx==1.14.1'" >&2
  exit 1
fi

if [[ ! -f "$ONNX" ]]; then
  echo "exporting fixed ONNX (about 8 s on this CPU) ..."
  PYTHONPATH="$ONNX_DEPS:$DEPS:$SAN_REPO" \
    python3 "$ROOT/vlm_nav/export_san_onnx.py" \
      --config "$SAN_REPO/configs/san_clip_vit_res4_coco.yaml" \
      --weights "$WEIGHTS" \
      --data "$DATA" \
      --side-scale 0.5 --clip-scale 0.5 \
      --input-height 320 --input-width 480 \
      --output-height 427 --output-width 640 \
      --out "$ONNX"
fi

actual="$(sha256sum "$ONNX" | awk '{print $1}')"
if [[ "$actual" != "$ONNX_SHA" ]]; then
  echo "ONNX SHA256 mismatch: expected $ONNX_SHA, got $actual" >&2
  exit 1
fi

echo "ready:"
echo "  weights: $WEIGHTS"
echo "  onnx:    $ONNX"
echo "  run:     ./vlm_nav/reproduce_san_cpu_onnx.sh"
