#!/bin/bash
# Add torch (CPU, aarch64) + its lightweight deps so rknn-toolkit2 imports, then verify.
set -u
cd "$(dirname "$0")"

python3 -m pip install --no-index --find-links wheels --target env --no-deps \
  wheels/torch-2.2.0-cp39-cp39-manylinux2014_aarch64.whl 2>&1 | tail -2

python3 -m pip install --no-index --find-links wheels --target env \
  filelock typing_extensions networkx jinja2 markupsafe fsspec 2>&1 | tail -2

PYTHONPATH="$PWD/env" python3 - <<'EOF'
import numpy
print("numpy", numpy.__version__)
try:
    import torch
    print("torch", torch.__version__)
except Exception as e:
    print("torch import FAILED:", type(e).__name__, e)
try:
    from rknn.api import RKNN
    print("rknn-toolkit2 import: OK")
except Exception as e:
    print("rknn-toolkit2 import FAILED:", type(e).__name__, e)
from rknnlite.api import RKNNLite
print("rknn-toolkit-lite2 import: OK")
EOF
