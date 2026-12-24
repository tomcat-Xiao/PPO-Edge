"""Accuracy check: RKNN (INT8/FP16) vs the PyTorch reference.

Inputs and references come from edge_ref.npz, produced on the x86 host, so the
comparison is PyTorch -> ONNX Runtime -> RKNN on identical samples.

    PYTHONPATH=~/edge_pilot/env python3 eval_rknn.py policy_edge_int8.rknn
"""
import sys

import numpy as np
from rknnlite.api import RKNNLite

MODEL = sys.argv[1] if len(sys.argv) > 1 else "policy_edge_int8.rknn"
LIMIT = int(sys.argv[2]) if len(sys.argv) > 2 else 500

d = np.load("edge_ref.npz")
n = min(LIMIT, len(d["weather"]))
w, s, h = d["weather"][:n], d["state"][:n], d["hist"][:n]
mu_ref, v_ref, cv_ref = d["mu"][:n], d["value"][:n], d["cost_value"][:n]
mu_onnx = d["mu_onnx"][:n]

rknn = RKNNLite(verbose=False)
if rknn.load_rknn(MODEL) != 0:
    print("load_rknn FAILED")
    sys.exit(1)
if rknn.init_runtime() != 0:
    print("init_runtime FAILED")
    sys.exit(1)

mu, val, cost = [], [], []
for i in range(n):
    out = rknn.inference(inputs=[w[i], s[i], h[i]], data_format="numpy")
    if out is None:
        print(f"inference returned None at sample {i}")
        sys.exit(1)
    mu.append(np.asarray(out[0], dtype=np.float32).reshape(-1))
    val.append(np.asarray(out[1], dtype=np.float32).reshape(-1))
    cost.append(np.asarray(out[2], dtype=np.float32).reshape(-1))
rknn.release()

mu = np.stack(mu)
val = np.stack(val).ravel()
cost = np.stack(cost).ravel()

err = mu - mu_ref
abs_err = np.abs(err)
scale = float(np.abs(mu_ref).mean())

print(f"model={MODEL} samples={n}")
print(f"--- ONNX vs PyTorch (host) ---")
print(f"mu   max|d|={np.abs(mu_onnx-mu_ref).max():.3e}  mean|d|={np.abs(mu_onnx-mu_ref).mean():.3e}")
print(f"--- RKNN vs PyTorch ---")
print(f"mu   max|d|={abs_err.max():.6f}  mean|d|={abs_err.mean():.6f}  "
      f"p99|d|={np.percentile(abs_err, 99):.6f}")
print(f"mu   mean|ref|={scale:.6f}  max|ref|={np.abs(mu_ref).max():.6f}")
print(f"mu   rel_err(mean/mean|ref|)={abs_err.mean()/max(scale,1e-9)*100:.3f}%  "
      f"rel_err(max/max|ref|)={abs_err.max()/max(np.abs(mu_ref).max(),1e-9)*100:.3f}%")
print(f"value max|d|={np.abs(val-v_ref).max():.6f}  mean|d|={np.abs(val-v_ref).mean():.6f}")
print(f"cost  max|d|={np.abs(cost-cv_ref).max():.6f}  mean|d|={np.abs(cost-cv_ref).mean():.6f}")

agree = (np.sign(mu) == np.sign(mu_ref)).mean()
print(f"sign agreement (per component) = {agree*100:.2f}%")
comp_err = abs_err.mean(axis=0)
comp_ref = np.abs(mu_ref).mean(axis=0)
for k in range(3):
    print(f"  comp{k}: mean|d|={comp_err[k]:.6f}  mean|ref|={comp_ref[k]:.6f}  "
          f"rel={comp_err[k]/max(comp_ref[k],1e-9)*100:.2f}%")

np.savez_compressed(f"out_{MODEL.replace('.rknn','')}_mu.npz", mu=mu, value=val, cost=cost)
print(f"saved out_{MODEL.replace('.rknn','')}_mu.npz")
