#!/bin/bash
# Can rknn-toolkit-lite2 actually execute on the NPU as this user?
set -u
cd "$(dirname "$0")"
PYTHONPATH=./env python3 - <<'EOF' 2>&1 | tail -20
import numpy as np
from rknnlite.api import RKNNLite
print("loading pred_232.rknn (built by toolkit 2.3.2)")
r = RKNNLite(verbose=True)
print("load:", r.load_rknn("pred_232.rknn"))
try:
    print("init_runtime:", r.init_runtime())
    out = r.inference(inputs=[np.zeros((1, 8, 3, 9), np.float32),
                              np.zeros((1, 48), np.float32)], data_format="numpy")
    print("inference ok:", None if out is None else [np.asarray(o).shape for o in out])
except Exception as e:
    print("LITE2_FAILED:", type(e).__name__, e)
finally:
    r.release()
EOF
echo "rc=$?"
