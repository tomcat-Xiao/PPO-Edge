"""Matrix E driver: x86 baseline, normalised by MACs.

The point is not "x86 is faster" (it obviously is); it is to put the board's
numbers on a scale that survives a different model size.  Two normalisations are
reported:

  * us per inference (raw)
  * ns per MAC, i.e. how long one multiply-accumulate costs on each machine,
    which is what transfers to a re-sized network

Measured with the same ONNX graph and the same 1000-iteration protocol as the
board so the rows can sit in one table.

    python paper2/edge/full/x86_baseline.py
"""
from __future__ import annotations

import csv
import json
import platform
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

import bssh

N = 1000
WARMUP = 50


def bench(model_path: Path, meta: dict, threads: int):
    d = np.load(bssh.ROOT / "paper2" / "raw" / "edge_ref.npz")
    w = d["weather"][0][None]
    s = d["state"][0][None]
    h = d["hist"][0][None]
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(model_path), sess_options=so,
                                providers=["CPUExecutionProvider"])
    # warm up the predictor graph too when the model has no hist input
    names = [i.name for i in sess.get_inputs()]
    feed = {"weather": w, "state": s, "hist": h}
    if "frame" in names:
        feed = {"frame": w, "h_in": np.zeros((1, 48), dtype=np.float32)}
    for _ in range(WARMUP):
        sess.run(None, feed)
    lat = np.empty(N)
    for i in range(N):
        t = time.perf_counter_ns()
        sess.run(None, feed)
        lat[i] = (time.perf_counter_ns() - t) / 1e6
    p50, p95, p99 = np.percentile(lat, [50, 95, 99])
    macs = int(meta.get("macs", 0))
    row = {
        "tag": f"x86_{model_path.stem}_t{threads}",
        "model": model_path.name,
        "threads": threads,
        "n": N,
        "p50_ms": round(float(p50), 4),
        "p95_ms": round(float(p95), 4),
        "p99_ms": round(float(p99), 4),
        "mean_ms": round(float(lat.mean()), 4),
        "throughput_per_s": round(1000.0 / float(lat.mean()), 1),
        "macs": macs,
        "ns_per_mac_p50": round(float(p50) * 1e6 / max(macs, 1), 4),
        "params": int(meta.get("params", 0)),
    }
    print(f"[{row['tag']:26s}] p50={row['p50_ms']:.4f} p99={row['p99_ms']:.4f} "
          f"ns/MAC={row['ns_per_mac_p50']:.4f}")
    return row


def main() -> None:
    # The full graph's metadata lives with the phase-1 export; the small variant
    # has its own (different MACs), so the two must not be mixed up.
    full = json.loads((bssh.ROOT / "paper2" / "edge" / "onnx_meta.json")
                      .read_text(encoding="utf-8"))["policy_edge.onnx"]
    small = json.loads((bssh.ROOT / "paper2" / "edge" / "full" / "models" / "onnx_meta.json")
                       .read_text(encoding="utf-8"))["policy_edge.onnx"]
    print(f"full: {full['params']} params, {full['macs']} MACs | "
          f"small: {small['params']} params, {small['macs']} MACs")
    # count_predictor_flops(): 5*(216*64 + 64*48) + 3*(2*48^2 + 2*48) + 48*48 + 48*108
    pred_macs = 5 * (216 * 64 + 64 * 48) + 3 * (2 * 48 * 48 + 2 * 48) + 48 * 48 + 48 * 108
    rows = [
        bench(bssh.ROOT / "paper2" / "edge" / "policy_edge.onnx", full, 1),
        bench(bssh.ROOT / "paper2" / "edge" / "policy_edge.onnx", full, 4),
        bench(bssh.ROOT / "paper2" / "edge" / "full" / "models" / "policy_small.onnx",
              small, 1),
        bench(bssh.ROOT / "paper2" / "edge" / "predictor_h.onnx",
              {"macs": pred_macs, "params": 38764}, 1),
    ]
    out = bssh.RAW / "edge_full_x86.csv"
    with out.open("w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    info = {
        "cpu": platform.processor(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "ort": ort.__version__,
        "platform": platform.platform(),
    }
    (bssh.RAW / "edge_full_x86_env.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(json.dumps(info, indent=1))
    print(f"wrote -> {out}")


if __name__ == "__main__":
    main()
