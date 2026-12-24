#!/bin/bash
# Fire-and-forget: build INT8 + FP16 .rknn with toolkit 2.3.2 (2.5.0 segfaults without NPU access).
cd "$(dirname "$0")"
rm -f convert232.log convert232.rc
nohup setsid env PYTHONPATH=./env232:./env PYTHONUNBUFFERED=1 \
  python3 convert_rknn.py both > convert232.log 2>&1 &
echo "started pid $!"
sleep 2
echo "log head:"; head -3 convert232.log 2>/dev/null
