"""NPU accuracy + latency: rknnlite on the RK3588S NPU vs the PyTorch reference.

Two things that had to be reverse-engineered on this board:
  * the runtime reaches the NPU through /dev/dri/card1, which is root:video 660 -
    `video` membership is what matters, not `render`;
  * rknnlite 2.5.0 rejects data_format='numpy' ("Unsupport data format: numpy"),
    so inputs must be handed over in an explicit model layout.

    python3 eval_npu.py policy_edge_int8.rknn 500 [nchw|nhwc]
"""
import os
import sys
import time

import numpy as np
from rknnlite.api import RKNNLite

MODEL = sys.argv[1] if len(sys.argv) > 1 else "policy_edge_int8.rknn"
LIMIT = int(sys.argv[2]) if len(sys.argv) > 2 else 500
FMT = sys.argv[3] if len(sys.argv) > 3 else "nchw"

d = np.load("edge_ref.npz")
n = min(LIMIT, len(d["weather"]))
w, s, h = d["weather"][:n], d["state"][:n], d["hist"][:n]
mu_ref, v_ref, cv_ref = d["mu"][:n], d["value"][:n], d["cost_value"][:n]

rknn = RKNNLite(verbose=False)
if rknn.load_rknn(MODEL) != 0:
    print("load_rknn FAILED")
    sys.exit(1)
if rknn.init_runtime() != 0:
    print("init_runtime FAILED")
    sys.exit(2)
print(f"model={MODEL} samples={n} data_format={FMT}", flush=True)


def feed(i):
    # weather: model is NCHW (1,8,3,9); hist: NCDHW (1,5,8,3,9); state: (1,27)
    if FMT == "nhwc":
        return [np.ascontiguousarray(w[i].transpose(1, 2, 0))[None],
                np.ascontiguousarray(s[i])[None],
                np.ascontiguousarray(h[i].transpose(0, 2, 3, 1))[None]]
    return [np.ascontiguousarray(w[i])[None], np.ascontiguousarray(s[i])[None],
            np.ascontiguousarray(h[i])[None]]


mu, val, cost, lat = [], [], [], []
for i in range(n):
    t = time.perf_counter()
    out = rknn.inference(inputs=feed(i), data_format=FMT)
    lat.append((time.perf_counter() - t) * 1000.0)
    if out is None:
        print(f"inference returned None at sample {i}")
        sys.exit(3)
    mu.append(np.asarray(out[0], dtype=np.float32).reshape(-1))
    val.append(np.asarray(out[1], dtype=np.float32).reshape(-1))
    cost.append(np.asarray(out[2], dtype=np.float32).reshape(-1))
    if (i + 1) % 100 == 0:
        print(f"  ..{i+1}/{n}", flush=True)
rknn.release()

mu = np.stack(mu)
val = np.stack(val).ravel()
cost = np.stack(cost).ravel()
err = np.abs(mu - mu_ref)
scale = float(np.abs(mu_ref).mean())
print(f"mu   max|d|={err.max():.6f}  mean|d|={err.mean():.6f}  p99|d|={np.percentile(err,99):.6f}")
print(f"mu   mean|ref|={scale:.6f}  max|ref|={np.abs(mu_ref).max():.6f}")
print(f"mu   rel_err(mean)={err.mean()/max(scale,1e-9)*100:.3f}%  "
      f"rel_err(max)={err.max()/max(np.abs(mu_ref).max(),1e-9)*100:.3f}%")
print(f"value max|d|={np.abs(val-v_ref).max():.6f}  mean|d|={np.abs(val-v_ref).mean():.6f}")
print(f"cost  max|d|={np.abs(cost-cv_ref).max():.6f}  mean|d|={np.abs(cost-cv_ref).mean():.6f}")
print(f"sign agreement = {(np.sign(mu)==np.sign(mu_ref)).mean()*100:.2f}%")
la = np.asarray(lat)
print(f"npu_latency_ms(incl set_inputs) p50={np.percentile(la,50):.3f} "
      f"p95={np.percentile(la,95):.3f} p99={np.percentile(la,99):.3f}")
np.savez_compressed(f"out_npu_{os.path.basename(MODEL).replace('.rknn','')}_mu.npz",
                    mu=mu, value=val, cost=cost, lat_ms=la)
print(f"saved out_npu_{os.path.basename(MODEL).replace('.rknn','')}_mu.npz")
