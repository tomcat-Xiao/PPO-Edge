"""Matrix A driver: board-side micro-benchmarks (backend x model x batch x layout).

One row per cell; every row is produced by one `full_bench.py` invocation on the
board and parsed from its `RESULT {...}` line, so no number in the report is
typed by hand.  Per-iteration latencies are pulled back as
`paper2/raw/edge_full_bench_<tag>.csv`; the summary lands in
`paper2/raw/edge_full_bench.csv`.

    python paper2/edge/full/bench_matrix.py            # all cells
    python paper2/edge/full/bench_matrix.py --only npu # cells whose tag matches
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import bssh

N = 1000

CPU = "--backend ort"
NPU = "--backend rknn"

CELLS = [
    # tag,                    argv
    ("cpu_full_t1", f"{CPU} --model policy_edge.onnx --threads 1"),
    ("cpu_full_t2", f"{CPU} --model policy_edge.onnx --threads 2"),
    ("cpu_full_t4", f"{CPU} --model policy_edge.onnx --threads 4"),
    ("cpu_full_t1_prep", f"{CPU} --model policy_edge.onnx --threads 1 --prep 1"),
    ("cpu_small_t1", f"{CPU} --model policy_small.onnx --threads 1"),
    ("cpu_pred_t1", f"{CPU} --model predictor_h.onnx --kind predictor --threads 1"),
    ("cpu_full_b8", f"{CPU} --model policy_b8.onnx --batch 8 --threads 1"),
    ("cpu_full_b16", f"{CPU} --model policy_b16.onnx --batch 16 --threads 1"),
    ("npu_int8_auto", f"{NPU} --model policy_edge_int8.rknn --cores auto"),
    ("npu_int8_c0", f"{NPU} --model policy_edge_int8.rknn --cores 0"),
    ("npu_int8_c0_prep", f"{NPU} --model policy_edge_int8.rknn --cores 0 --prep 1"),
    ("npu_int8_nhwc_c0", f"{NPU} --model policy_edge_int8.rknn --cores 0 --layout nhwc"),
    ("npu_fp16_auto", f"{NPU} --model policy_edge_fp16.rknn --cores auto"),
    ("npu_fp16_c0", f"{NPU} --model policy_edge_fp16.rknn --cores 0"),
    ("npu_small_int8_c0", f"{NPU} --model small_int8.rknn --cores 0"),
    ("npu_small_fp16_c0", f"{NPU} --model small_fp16.rknn --cores 0"),
    ("npu_pred_int8_c0", f"{NPU} --model pred_int8.rknn --kind predictor --cores 0"),
    # Same graphs, bare sample (no leading batch dim) - the staging path phase 1
    # used for its 0.231 ms number, kept so the two cannot be confused.
    ("npu_int8_nobd_c0", f"{NPU} --model policy_edge_int8.rknn --cores 0 --batch-dim 0"),
    ("npu_int8_nobd_auto", f"{NPU} --model policy_edge_int8.rknn --cores auto --batch-dim 0"),
    ("npu_fp16_nobd_c0", f"{NPU} --model policy_edge_fp16.rknn --cores 0 --batch-dim 0"),
]

FIELDS = ["tag", "backend", "model", "kind", "prep", "batch", "batch_dim", "threads",
          "cores", "layout", "n", "p50_ms", "p95_ms", "p99_ms", "mean_ms", "min_ms",
          "max_ms", "throughput_per_s", "cpu_busy_pct", "wall_s", "gov",
          "freq_mean_mhz_before", "freq_mean_mhz_after", "freq_max_mhz",
          "temp_before_C", "temp_after_C", "temp_max_C"]


def run_cell(cli, tag, argv, n=N):
    py = "python3"
    env = f"PYTHONPATH={bssh.ENV} " if "--backend ort" in argv else ""
    cmd = (f"cd {bssh.REMOTE} && {env}{py} full_bench.py {argv} --n {n} --tag {tag}")
    out = bssh.sh(cli, cmd, timeout=900)
    res = None
    for line in out.splitlines():
        if line.startswith("RESULT "):
            res = json.loads(line[len("RESULT "):])
    if res is None:
        print(f"[{tag}] FAILED\n{out[-1500:]}")
        return None, out
    print(f"[{tag:20s}] p50={res['p50_ms']:8.3f} p99={res['p99_ms']:8.3f} "
          f"thr={res['throughput_per_s']:8.1f}/s cpu={res['cpu_busy_pct']:5.1f}% "
          f"T={res['temp_after_C']:.2f}C")
    return res, out


def run_parallel(cli, tag, cores, n=N):
    """Three single-core streams in flight at once -> NPU core-scaling row."""
    def one(c):
        cmd = (f"cd {bssh.REMOTE} && python3 full_bench.py --backend rknn "
               f"--model policy_edge_int8.rknn --cores {c} --n {n} --tag {tag}_c{c}")
        return bssh.sh(cli, cmd, timeout=900)

    rows = []
    with ThreadPoolExecutor(max_workers=len(cores)) as pool:
        for out in pool.map(one, cores):
            res = None
            for line in out.splitlines():
                if line.startswith("RESULT "):
                    res = json.loads(line[len("RESULT "):])
            if res:
                rows.append(res)
    if len(rows) < len(cores):
        print(f"[{tag}] only {len(rows)}/{len(cores)} streams finished")
        return None
    wall = max(r["wall_s"] for r in rows)
    agg = {
        "tag": tag, "backend": "rknn", "model": "policy_edge_int8.rknn",
        "kind": "policy", "prep": 0, "batch": 1, "threads": len(rows),
        "cores": "+".join(cores), "layout": "nchw", "n": n,
        "p50_ms": round(sum(r["p50_ms"] for r in rows) / len(rows), 4),
        "p95_ms": round(sum(r["p95_ms"] for r in rows) / len(rows), 4),
        "p99_ms": round(max(r["p99_ms"] for r in rows), 4),
        "mean_ms": round(sum(r["mean_ms"] for r in rows) / len(rows), 4),
        "min_ms": round(min(r["min_ms"] for r in rows), 4),
        "max_ms": round(max(r["max_ms"] for r in rows), 4),
        "throughput_per_s": round(sum(r["n"] for r in rows) / wall, 1),
        "cpu_busy_pct": round(sum(r["cpu_busy_pct"] for r in rows) / len(rows), 1),
        "wall_s": round(wall, 3),
        "gov": rows[0]["gov"],
        "freq_mean_mhz_before": rows[0]["freq_mean_mhz_before"],
        "freq_mean_mhz_after": rows[0]["freq_mean_mhz_after"],
        "freq_max_mhz": max(r["freq_max_mhz"] for r in rows),
        "temp_before_C": rows[0]["temp_before_C"],
        "temp_after_C": round(max(r["temp_after_C"] for r in rows), 2),
        "temp_max_C": round(max(r["temp_max_C"] for r in rows), 2),
    }
    print(f"[{tag:20s}] aggregate thr={agg['throughput_per_s']:.1f}/s "
          f"wall={wall:.2f}s over {len(rows)} streams")
    return agg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--n", type=int, default=N)
    ap.add_argument("--out", default=str(bssh.RAW / "edge_full_bench.csv"))
    args = ap.parse_args()

    cli = bssh.connect()
    rows = []
    try:
        bssh.push_board(cli)
        # model files must exist before anything is measured
        names = sorted({c[1].split("--model ")[1].split()[0] for c in CELLS})
        out = bssh.sh(cli, "cd edge_pilot && ls -1 " + " ".join(names) + " 2>&1")
        print(out)
        for tag, argv in CELLS:
            if args.only and args.only not in tag:
                continue
            res, _ = run_cell(cli, tag, argv, args.n)
            if res:
                rows.append(res)
                bssh.get(cli, f"bench_{tag}.csv", bssh.RAW / f"edge_full_bench_{tag}.csv")
        if not args.only or "par3" in args.only:
            agg = run_parallel(cli, "npu_int8_par3", ["0", "1", "2"], args.n)
            if agg:
                rows.append(agg)
                for c in "012":
                    try:
                        bssh.get(cli, f"bench_npu_int8_par3_c{c}.csv",
                                 bssh.RAW / f"edge_full_bench_npu_int8_par3_c{c}.csv")
                    except OSError:
                        pass
    finally:
        cli.close()

    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    new = not p.exists()
    with p.open("a", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            wr.writeheader()
        for r in rows:
            wr.writerow({k: r.get(k, "") for k in FIELDS})
    print(f"wrote {len(rows)} rows -> {p}")


if __name__ == "__main__":
    sys.exit(main())
