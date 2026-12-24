"""INT8/FP16 accuracy through the toolkit simulator (rknn-toolkit2 2.3.2, aarch64).

Two facts learned the hard way on this board:
  * the NPU device node is unreachable for this account, so RKNNLite
    init_runtime() fails - no on-device inference exists here;
  * `load_rknn()` + `init_runtime()` cannot run on the simulator at all
    ("RKNN model that loaded by 'load_rknn' not support inference on the
    simulator"), so the graph has to be rebuilt from ONNX with the same config
    as the shipped .rknn.

What this measures: the quantized graph executed by the toolkit simulator on
this board's CPU. That is real INT8 arithmetic and real quantization error, but
it is NOT NPU latency and must never be quoted as an on-device timing.

    PYTHONPATH=./env232:./env python3 sim_eval.py int8 500
    PYTHONPATH=./env232:./env python3 sim_eval.py fp16 500
"""
import sys
import time

import numpy as np
from rknn.api import RKNN

WHICH = sys.argv[1] if len(sys.argv) > 1 else "int8"
LIMIT = int(sys.argv[2]) if len(sys.argv) > 2 else 500
QUANT = WHICH == "int8"

d = np.load("edge_ref.npz")
n = min(LIMIT, len(d["weather"]))
w, s, h = d["weather"][:n], d["state"][:n], d["hist"][:n]
mu_ref, v_ref, cv_ref = d["mu"][:n], d["value"][:n], d["cost_value"][:n]
mu_onnx = d["mu_onnx"][:n]

rknn = RKNN(verbose=False)
print(f"toolkit 2.3.2 build+simulate which={WHICH} samples={n}", flush=True)
rknn.config(target_platform="rk3588", optimization_level=3)
assert rknn.load_onnx(model="policy_edge.onnx", inputs=["weather", "state", "hist"],
                      input_size_list=[[1, 8, 3, 9], [1, 27], [1, 5, 8, 3, 9]]) == 0
t0 = time.time()
rc = rknn.build(do_quantization=QUANT, dataset="dataset.txt" if QUANT else None)
print(f"build do_quantization={QUANT} rc={rc} elapsed={time.time()-t0:.1f}s", flush=True)
if rc != 0:
    print("BUILD_FAILED")
    sys.exit(1)
t0 = time.time()
rc = rknn.init_runtime()
print(f"init_runtime(simulator) rc={rc} elapsed={time.time()-t0:.1f}s", flush=True)
if rc != 0:
    print("SIMULATOR_UNAVAILABLE")
    sys.exit(2)

mu, val, cost = [], [], []
lat = []
t_wall = time.perf_counter()
for i in range(n):
    # The simulator only accepts data_format='nhwc' and insists on channel-last
    # for the 4-D input; the 5-D history input must stay in the model's own
    # (1,5,8,3,9) order. Verified on sample 0 against the torch reference.
    inp = [np.ascontiguousarray(w[i].transpose(1, 2, 0))[None],
           np.ascontiguousarray(s[i])[None], np.ascontiguousarray(h[i])[None]]
    t = time.perf_counter()
    out = rknn.inference(inputs=inp, data_format="nhwc")
    lat.append((time.perf_counter() - t) * 1000.0)
    if out is None:
        print(f"inference returned None at sample {i}", flush=True)
        sys.exit(3)
    if (i + 1) % 25 == 0:
        print(f"  ..{i+1}/{n} {time.perf_counter()-t_wall:.1f}s", flush=True)
    mu.append(np.asarray(out[0], dtype=np.float32).reshape(-1))
    val.append(np.asarray(out[1], dtype=np.float32).reshape(-1))
    cost.append(np.asarray(out[2], dtype=np.float32).reshape(-1))

mu = np.stack(mu)
val = np.stack(val).ravel()
cost = np.stack(cost).ravel()

err = np.abs(mu - mu_ref)
scale = float(np.abs(mu_ref).mean())
print("--- ONNX FP32 vs PyTorch (host) ---")
print(f"mu   max|d|={np.abs(mu_onnx-mu_ref).max():.3e}  mean|d|={np.abs(mu_onnx-mu_ref).mean():.3e}")
print(f"--- RKNN {WHICH.upper()} (simulator) vs PyTorch ---")
print(f"mu   max|d|={err.max():.6f}  mean|d|={err.mean():.6f}  p99|d|={np.percentile(err,99):.6f}")
print(f"mu   mean|ref|={scale:.6f}  max|ref|={np.abs(mu_ref).max():.6f}")
print(f"mu   rel_err(mean)={err.mean()/max(scale,1e-9)*100:.3f}%  "
      f"rel_err(max)={err.max()/max(np.abs(mu_ref).max(),1e-9)*100:.3f}%")
print(f"value max|d|={np.abs(val-v_ref).max():.6f}  mean|d|={np.abs(val-v_ref).mean():.6f}")
print(f"cost  max|d|={np.abs(cost-cv_ref).max():.6f}  mean|d|={np.abs(cost-cv_ref).mean():.6f}")
print(f"sign agreement (per component) = {(np.sign(mu)==np.sign(mu_ref)).mean()*100:.2f}%")
la = np.asarray(lat)
print(f"simulator latency_ms p50={np.percentile(la,50):.3f} p95={np.percentile(la,95):.3f} (NOT NPU timing)")

np.savez_compressed(f"out_sim_{WHICH}_mu.npz", mu=mu, value=val, cost=cost)
print(f"saved out_sim_{WHICH}_mu.npz", flush=True)
# rknn.release() corrupts the heap ("free(): invalid next size") right after a
# simulator session; everything above is already flushed and saved, so teardown
# is skipped on purpose - the process exits and the kernel reclaims the pages.
try:
    rknn.release()
except Exception as e:  # noqa: BLE001
    print(f"release raised {type(e).__name__} (ignored)")
