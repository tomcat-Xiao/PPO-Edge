#!/bin/bash
# NPU rows of the model-size sweep, run as the account that owns the video group.
# Read-only reuse of another account's ONNX files; every output lands in /tmp.
set -u
W=/tmp/npuwork
SRC=$HOME/edge_pilot
mkdir -p "$W"
cd "$W" || exit 1
export PYTHONPATH="$SRC/env232:$SRC/env"
ln -sf "$SRC/edge_ref.npz" "$W/edge_ref.npz" 2>/dev/null
OUT="$W/edge_full_scale_bench.csv"

for pair in scale_0.37M_h256_l2:368256 policy_edge:368256 \
            scale_1M_h768_l2:999552 scale_4M_h1320_l3:4009896 \
            scale_16M_h2256_l4:15989328 scale_64M_h7880_l2:63990536; do
  m="${pair%%:*}"
  n="${pair##*:}"
  [ -f "$SRC/$m.onnx" ] || { echo "=== $m MISSING"; continue; }
  echo "=== $m ($n MACs)"
  timeout 3000 python3 "$SRC/bench_scaled.py" --onnx "$SRC/$m.onnx" --tag "$m" \
      --macs "$n" --iters 500 --warmup 50 --out "$OUT" 2>&1 \
      | grep -E "RESULT|convert_failed|run_failed|Error|Traceback" | head -6
done

echo "=== CSV ==="
cat "$OUT" 2>/dev/null
echo "=== leftover busy loops: $(pgrep -c -f 'while :' || true)"
