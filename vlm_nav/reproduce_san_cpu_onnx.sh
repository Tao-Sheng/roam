#!/usr/bin/env bash
# Reproduce the ONNX Runtime fast SAN preset on the 96-frame Seealpsee clip.
#
# Usage:
#   ./vlm_nav/reproduce_san_cpu_onnx.sh
#   SAN_OUT=/tmp/san_onnx SAN_LIMIT=4 ./vlm_nav/reproduce_san_cpu_onnx.sh
#
# If the ONNX graph is absent, the script exports it. Export needs onnx 1.14.1:
#   python3 -m pip install --target .deps_onnx --no-deps 'onnx==1.14.1'
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SAN_REPO="${SAN_REPO:-/home/nical/Personal/new_journey/SAN}"
DEPS="${SAN_DEPS:-$ROOT/.deps_san}"
ONNX_DEPS="${SAN_ONNX_DEPS:-$ROOT/.deps_onnx}"
WEIGHTS="${SAN_WEIGHTS:-$ROOT/.cache_san/san_vit_b_16.pth}"
ONNX="${SAN_ONNX:-$ROOT/.cache_san/san_fast_side05.onnx}"
OUT="${SAN_OUT:-$ROOT/docs/results/san_cpu_onnx}"
EXPECTED_WEIGHTS_SHA="d616d2767b206d66b70a7742398c9b818beaf9742e134894449196af11bf19da"
EXPECTED_ONNX_SHA="c11f5fea1c483517ad6162c333a7ee35de38b3eddd4e05dd53865024c2db1e22"

for f in "$SAN_REPO/configs/san_clip_vit_res4_coco.yaml" "$WEIGHTS" \
         "$ROOT/examples/elevation_mapping/data/seealpsee_trail/labels.json"; do
  if [[ ! -f "$f" ]]; then
    echo "missing required file: $f" >&2
    exit 1
  fi
done

if command -v sha256sum >/dev/null 2>&1; then
  ACTUAL_WEIGHTS_SHA="$(sha256sum "$WEIGHTS" | awk '{print $1}')"
  if [[ "$ACTUAL_WEIGHTS_SHA" != "$EXPECTED_WEIGHTS_SHA" ]]; then
    echo "SAN weight SHA256 mismatch" >&2
    echo "  expected: $EXPECTED_WEIGHTS_SHA" >&2
    echo "  actual:   $ACTUAL_WEIGHTS_SHA" >&2
    exit 1
  fi
fi

if [[ ! -f "$ONNX" ]]; then
  echo "ONNX graph not found; exporting to $ONNX"
  if ! PYTHONPATH="$ONNX_DEPS:$DEPS:$SAN_REPO${PYTHONPATH:+:$PYTHONPATH}" \
       python3 -c 'import onnx' >/dev/null 2>&1; then
    echo "onnx is required for export:" >&2
    echo "  python3 -m pip install --target .deps_onnx --no-deps 'onnx==1.14.1'" >&2
    exit 1
  fi
  PYTHONPATH="$ONNX_DEPS:$DEPS:$SAN_REPO${PYTHONPATH:+:$PYTHONPATH}" \
    python3 "$ROOT/vlm_nav/export_san_onnx.py" \
      --config "$SAN_REPO/configs/san_clip_vit_res4_coco.yaml" \
      --weights "$WEIGHTS" \
      --data "$ROOT/examples/elevation_mapping/data/seealpsee_trail" \
      --labels-source previous \
      --side-scale 0.5 --clip-scale 0.5 \
      --input-height 320 --input-width 480 \
      --output-height 427 --output-width 640 \
      --out "$ONNX"
fi

if [[ ! -f "${ONNX%.onnx}.json" ]]; then
  echo "missing ONNX metadata: ${ONNX%.onnx}.json" >&2
  exit 1
fi

if command -v sha256sum >/dev/null 2>&1; then
  ACTUAL_ONNX_SHA="$(sha256sum "$ONNX" | awk '{print $1}')"
  if [[ "$ACTUAL_ONNX_SHA" != "$EXPECTED_ONNX_SHA" ]]; then
    echo "warning: ONNX SHA256 differs from the frozen export" >&2
    echo "  expected: $EXPECTED_ONNX_SHA" >&2
    echo "  actual:   $ACTUAL_ONNX_SHA" >&2
  fi
fi

export PYTHONPATH="$DEPS:$SAN_REPO${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$OUT"

LIMIT_ARGS=()
if [[ -n "${SAN_LIMIT:-}" ]]; then
  LIMIT_ARGS+=(--limit "$SAN_LIMIT")
fi

python3 "$ROOT/vlm_nav/san_cpu_onnx_seg.py" \
  --onnx "$ONNX" \
  --data "$ROOT/examples/elevation_mapping/data/seealpsee_trail" \
  --out "$OUT" \
  --threads "${SAN_THREADS:-8}" \
  --other-weight 0.3 \
  --temperature 0.3 \
  --other-steppable 0.0 \
  --visual \
  "${LIMIT_ARGS[@]}"
