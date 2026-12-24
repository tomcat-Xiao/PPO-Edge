#!/bin/bash
# Does toolkit 2.3.2 avoid the on-device NPU probe that segfaults 2.5.0?
set -u
cd "$(dirname "$0")"
python3 -m pip install -q --no-index --find-links wheels --target env232 --no-deps \
  wheels/rknn_toolkit2-2.3.2-cp39-cp39-manylinux_2_17_aarch64.manylinux2014_aarch64.whl 2>&1 | tail -2
echo "--- probe with 2.3.2 ---"
PYTHONPATH=./env232:./env python3 - <<'EOF' 2>&1 | tail -12
import numpy, sys
sys.path.insert(0, "./env232")
import rknn
print("toolkit path:", rknn.__file__)
from rknn.api import RKNN
r = RKNN(verbose=False)
print("config:", r.config(target_platform="rk3588"))
print("load:", r.load_onnx(model="predictor_h.onnx"))
print("build:", r.build(do_quantization=False))
print("export:", r.export_rknn("pred_232.rknn"))
r.release()
print("PROBE232_OK")
EOF
echo "rc=$?"
ls -l pred_232.rknn 2>&1
