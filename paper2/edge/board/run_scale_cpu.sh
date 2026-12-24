#!/bin/bash
# CPU FP32 rows of the model-size sweep (no NPU: this account lacks the video group).
cd "$HOME/edge_pilot" || exit 1
export PYTHONPATH=./env
for pair in scale_1M_h768_l2:999552 scale_4M_h1320_l3:4009896 \
            scale_16M_h2256_l4:15989328 scale_64M_h7880_l2:63990536; do
  m="${pair%%:*}"
  n="${pair##*:}"
  echo "--- $m"
  timeout 1500 python3 bench_scaled.py --onnx "$m.onnx" --macs "$n" \
      --iters 500 --warmup 50 --cpu-only \
      --out edge_full_scale_bench.csv 2>&1 | grep -E "RESULT|FAILED|Error|rror" | head -4
done
echo "=== done"
