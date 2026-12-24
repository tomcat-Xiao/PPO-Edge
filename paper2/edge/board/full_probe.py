"""Probe the board state needed by the phase-2 matrix (run as `cat`).

Checks, in order:
  1. whether the FP16 .rknn lives next to the models and can be loaded/run here
  2. whether rknnlite exposes the multi-core masks for the core-scaling sweep
  3. whether ONNX Runtime is importable from this account (it lives in
     ~/edge_pilot/env, a --target install, so PYTHONPATH is needed)
Read-only: nothing outside ~/edge_pilot is touched, only a missing fp16 model
is copied in from the other account's home.
"""
import os
import subprocess

import numpy as np

print("uid", os.getuid(), "home", os.path.expanduser("~"), "cwd", os.getcwd())
try:
    import rknnlite
    print("rknnlite", getattr(rknnlite, "__version__", "?"), rknnlite.__file__)
except Exception as e:  # pragma: no cover
    print("rknnlite import failed", e)
    raise SystemExit(2)

for name in ("policy_edge_int8.rknn", "policy_edge_fp16.rknn"):
    if not os.path.exists(name):
        rc = subprocess.run(["cp", os.path.expanduser("~/edge_pilot/") + name, name]).returncode
        print(f"cp {name} rc={rc}")
    print(f"{name} exists={os.path.exists(name)} "
          f"size={os.path.getsize(name) if os.path.exists(name) else -1}")

try:
    import onnxruntime as ort
    print("onnxruntime ok", ort.__version__, ort.__file__)
except Exception as e:
    print("onnxruntime missing here:", e)

from rknnlite.api import RKNNLite

print("core masks:", [k for k in dir(RKNNLite) if k.startswith("NPU_CORE")])

d = np.load("edge_ref.npz")
w = np.ascontiguousarray(d["weather"][0])[None]
s = np.ascontiguousarray(d["state"][0])[None]
h = np.ascontiguousarray(d["hist"][0])[None]
print("inputs", w.shape, s.shape, h.shape)

for name in ("policy_edge_int8.rknn", "policy_edge_fp16.rknn"):
    r = RKNNLite(verbose=False)
    lr = r.load_rknn(name)
    ir = r.init_runtime()
    print(f"{name} load={lr} init={ir}")
    if lr or ir:
        continue
    try:
        out = r.inference(inputs=[w, s, h], data_format="nchw")
        print(f"  nchw shapes={[np.asarray(o).shape for o in out]} "
              f"mu={np.asarray(out[0]).ravel().round(4).tolist()}")
    except Exception as e:
        print("  nchw inference failed:", e)
    try:
        out = r.inference(inputs=[w, s, h], data_format="numpy")
        print("  numpy-format accepted (unexpected)")
    except Exception as e:
        print("  numpy-format:", str(e)[:80])
    r.release()
print("PROBE_DONE")
