"""Board-side micro-benchmark cell for the phase-2 latency matrix.

One invocation = one cell of matrix A.  Everything is measured on the board:

    --backend ort    ONNX Runtime (CPU FP32, N threads), optional batch 8/16
    --backend rknn   RKNNLite on the NPU (INT8 or FP16 .rknn), optional core mask
    --backend torch  not supported here (x86 only)

`--prep 1` rebuilds the three input arrays from the raw request buffer on every
iteration (what udp_server.py does), `--prep 0` reuses the same arrays (what a
real onboard loop would do once the buffers are pinned).  The gap between the
two is the host-side overhead that phase 1 measured as ~1 ms for the NPU path.

Read-only on the system side: governor / fan / temperatures are recorded, never
changed.  Prints one `RESULT {json}` line and writes `bench_<tag>.csv`.

    python3 full_bench.py --backend rknn --model policy_edge_int8.rknn \
        --n 1000 --tag npu_int8_c0 --cores 0
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time

import numpy as np

CORES = {"auto": None, "0": "NPU_CORE_0", "1": "NPU_CORE_1", "2": "NPU_CORE_2",
         "01": "NPU_CORE_0_1", "012": "NPU_CORE_0_1_2"}


def temps():
    out = {}
    for z in sorted(glob.glob("/sys/devices/virtual/thermal/thermal_zone*")):
        try:
            with open(z + "/type") as f:
                name = f.read().strip()
            with open(z + "/temp") as f:
                out[name] = int(f.read().strip()) / 1000.0
        except OSError:
            pass
    return out


def gov():
    try:
        with open("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor") as f:
            return f.read().strip()
    except OSError:
        return "?"


def cpu_times():
    with open("/proc/stat") as f:
        parts = [int(x) for x in f.readline().split()[1:]]
    return sum(parts), parts[3] + parts[4]


def freqs():
    fs = []
    for p in sorted(glob.glob("/sys/devices/system/cpu/cpu*/cpufreq/scaling_cur_freq")):
        try:
            with open(p) as f:
                fs.append(int(f.read().strip()) // 1000)
        except OSError:
            pass
    return fs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", required=True, choices=["ort", "rknn"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--prep", type=int, default=0)
    ap.add_argument("--layout", default="nchw", choices=["nchw", "nhwc"])
    ap.add_argument("--cores", default="auto")
    ap.add_argument("--batch-dim", type=int, default=1,
                    help="1 = pass (1,...) like udp_server.py, 0 = pass the bare sample "
                         "like bench_rknn.py did in phase 1 (different rknnlite path)")
    ap.add_argument("--kind", default="policy", choices=["policy", "predictor"])
    ap.add_argument("--tag", default="cell")
    ap.add_argument("--ref", default="edge_ref.npz")
    args = ap.parse_args()

    d = np.load(args.ref)
    if args.kind == "policy":
        w0 = d["weather"][0].astype(np.float32)
        s0 = d["state"][0].astype(np.float32)
        h0 = d["hist"][0].astype(np.float32)
        n_in = w0.size + s0.size + h0.size
        raw = np.concatenate([w0.ravel(), s0.ravel(), h0.ravel()]).astype(np.float32)
    else:
        w0 = d["weather"][0].astype(np.float32)
        s0 = np.zeros(48, dtype=np.float32)
        h0 = np.zeros(1, dtype=np.float32)
        n_in = w0.size + 48
        raw = np.concatenate([w0.ravel(), s0.ravel()]).astype(np.float32)

    t_before = temps()
    f_before = freqs()

    if args.backend == "ort":
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = args.threads
        so.inter_op_num_threads = 1
        sess = ort.InferenceSession(args.model, sess_options=so,
                                    providers=["CPUExecutionProvider"])
        if args.kind == "policy":
            names = ["weather", "state", "hist"]
            shapes = [(8, 3, 9), (27,), (5, 8, 3, 9)]
        else:
            names = ["frame", "h_in"]
            shapes = [(8, 3, 9), (48,)]

        def feed_from(buf, b):
            off = 0
            out = {}
            for nm, shp in zip(names, shapes):
                cnt = int(np.prod(shp)) * b
                out[nm] = buf[off:off + cnt].reshape((b,) + shp)
                off += cnt
            return out

        buf_base = np.concatenate([np.repeat(raw, args.batch)])
        static_feed = feed_from(buf_base, args.batch)

        def call():
            if args.prep == 1:
                f = feed_from(buf_base.copy(), args.batch)
            else:
                f = static_feed
            sess.run(None, f)

        meta_extra = {"threads": args.threads, "batch": args.batch}
    else:
        from rknnlite.api import RKNNLite
        r = RKNNLite(verbose=False)
        assert r.load_rknn(args.model) == 0, "load_rknn failed"
        if args.cores == "auto":
            assert r.init_runtime() == 0, "init_runtime failed"
        else:
            assert r.init_runtime(core_mask=getattr(RKNNLite, CORES[args.cores])) == 0
        if args.kind == "policy":
            sw, ss, sh = (8, 3, 9), (27,), (5, 8, 3, 9)
        else:
            sw, ss, sh = (8, 3, 9), (48,), None
        bd = bool(args.batch_dim)
        w = np.ascontiguousarray(w0)[None] if bd else np.ascontiguousarray(w0)
        s = np.ascontiguousarray(s0)[None] if bd else np.ascontiguousarray(s0)
        h = (np.ascontiguousarray(h0)[None] if bd else np.ascontiguousarray(h0)) if sh is not None else None
        inputs = [w, s] if h is None else [w, s, h]

        def call():
            if args.prep == 1:
                xs = [np.ascontiguousarray(x[0])[None] for x in inputs]
            else:
                xs = inputs
            r.inference(inputs=xs, data_format=args.layout)

        meta_extra = {"cores": args.cores, "layout": args.layout, "batch": 1,
                      "batch_dim": int(bd)}

    for _ in range(args.warmup):
        call()

    c0, i0 = cpu_times()
    lat = np.empty(args.n, dtype=np.float64)
    t_wall0 = time.perf_counter()
    for i in range(args.n):
        t = time.perf_counter_ns()
        call()
        lat[i] = (time.perf_counter_ns() - t) / 1e6
    wall = time.perf_counter() - t_wall0
    c1, i1 = cpu_times()

    t_after = temps()
    f_after = freqs()
    tot = max(c1 - c0, 1)
    p50, p95, p99 = np.percentile(lat, [50, 95, 99])

    res = {
        "tag": args.tag,
        "backend": args.backend,
        "model": os.path.basename(args.model),
        "kind": args.kind,
        "prep": args.prep,
        "n": args.n,
        "p50_ms": round(float(p50), 4),
        "p95_ms": round(float(p95), 4),
        "p99_ms": round(float(p99), 4),
        "mean_ms": round(float(lat.mean()), 4),
        "min_ms": round(float(lat.min()), 4),
        "max_ms": round(float(lat.max()), 4),
        "throughput_per_s": round(1000.0 * args.batch / float(lat.mean()), 1),
        "cpu_busy_pct": round(100.0 * (1.0 - (i1 - i0) / tot), 1),
        "wall_s": round(wall, 3),
        "gov": gov(),
        "freq_mean_mhz_before": round(float(np.mean(f_before)), 0) if f_before else 0,
        "freq_mean_mhz_after": round(float(np.mean(f_after)), 0) if f_after else 0,
        "freq_max_mhz": int(max(f_after)) if f_after else 0,
        "temp_before_C": round(float(np.mean(list(t_before.values()))), 2) if t_before else 0,
        "temp_after_C": round(float(np.mean(list(t_after.values()))), 2) if t_after else 0,
        "temp_max_C": round(float(max(t_after.values())), 2) if t_after else 0,
        "n_inputs": int(n_in),
        **meta_extra,
    }

    with open(f"bench_{args.tag}.csv", "w") as f:
        f.write("i,latency_ms\n")
        for i, v in enumerate(lat):
            f.write(f"{i},{v:.6f}\n")
    print("RESULT " + json.dumps(res, sort_keys=True), flush=True)
    if args.backend == "rknn":
        try:
            r.release()
        except Exception:
            pass


if __name__ == "__main__":
    main()
