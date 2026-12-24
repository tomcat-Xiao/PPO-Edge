#!/bin/bash
# Offline install of rknn-toolkit2 + runtime deps into ./env (no system python changes).
set -u
cd "$(dirname "$0")"
echo "python: $(python3 --version 2>&1)"
echo "pip: $(python3 -m pip --version 2>&1)"

echo "--- toolkit wheel ---"
python3 -m pip install --no-index --find-links wheels --target env --no-deps \
  wheels/rknn_toolkit2-2.5.0-cp39-cp39-manylinux_2_17_aarch64.manylinux2014_aarch64.whl \
  2>&1 | tail -3

echo "--- runtime deps ---"
python3 -m pip install --no-index --find-links wheels --target env --upgrade \
  "numpy==1.26.4" protobuf==3.20.3 psutil ruamel.yaml scipy tqdm \
  "opencv-python-headless==4.11.0.86" fast-histogram onnx onnxruntime setuptools \
  2>&1 | tail -3

echo "--- import checks ---"
PYTHONPATH="$PWD/env" python3 - <<'EOF'
import numpy, onnx, onnxruntime
print("numpy", numpy.__version__, "onnx", onnx.__version__, "ort", onnxruntime.__version__)
try:
    from rknn.api import RKNN
    print("rknn-toolkit2 import: OK")
except Exception as e:
    print("rknn-toolkit2 import FAILED:", type(e).__name__, e)
try:
    from rknnlite.api import RKNNLite
    print("rknn-toolkit-lite2 import: OK")
except Exception as e:
    print("rknnlite import FAILED:", type(e).__name__, e)
EOF
