#!/usr/bin/env bash
# Reproduce the best CPU SAN result (96-frame Seealpsee clip).
#
# Usage:
#   ./vlm_nav/reproduce_san_cpu_best.sh
#   SAN_REPO=/path/to/SAN SAN_OUT=/tmp/san_out ./vlm_nav/reproduce_san_cpu_best.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SAN_REPO="${SAN_REPO:-/home/nical/Personal/new_journey/SAN}"
DEPS="${SAN_DEPS:-$ROOT/.deps_san}"
WEIGHTS="${SAN_WEIGHTS:-$ROOT/.cache_san/san_vit_b_16.pth}"
OUT="${SAN_OUT:-$ROOT/docs/results/san_cpu_best}"
EXPECTED_SHA="d616d2767b206d66b70a7742398c9b818beaf9742e134894449196af11bf19da"

for f in "$SAN_REPO/configs/san_clip_vit_res4_coco.yaml" "$WEIGHTS" \
         "$ROOT/examples/elevation_mapping/data/seealpsee_trail/labels.json"; do
  if [[ ! -f "$f" ]]; then
    echo "missing required file: $f" >&2
    exit 1
  fi
done

if command -v sha256sum >/dev/null 2>&1; then
  ACTUAL_SHA="$(sha256sum "$WEIGHTS" | awk '{print $1}')"
  if [[ "$ACTUAL_SHA" != "$EXPECTED_SHA" ]]; then
    echo "SAN weight SHA256 mismatch" >&2
    echo "  expected: $EXPECTED_SHA" >&2
    echo "  actual:   $ACTUAL_SHA" >&2
    exit 1
  fi
fi

export PYTHONPATH="$DEPS:$SAN_REPO${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$OUT"

python3 "$ROOT/vlm_nav/san_cpu_seg.py" \
  --data "$ROOT/examples/elevation_mapping/data/seealpsee_trail" \
  --config "$SAN_REPO/configs/san_clip_vit_res4_coco.yaml" \
  --weights "$WEIGHTS" \
  --labels-source previous \
  --other-steppable 0.0 \
  --other-weight 0.3 \
  --temperature 0.3 \
  --threads "${SAN_THREADS:-8}" \
  --out "$OUT"
