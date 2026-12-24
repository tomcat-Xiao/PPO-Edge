"""Matrix C driver: 30-minute thermal soak at a fixed control rate.

Runs `udp_server.py` on the board with its own 10 s temperature/frequency sampler
and paces `udp_client.py` at the requested rate on the x86 side.  Two rates are
required (10 Hz and 20 Hz); each run is 30 minutes of continuous closed-loop
traffic with no idle gap.

Read-only on the system side: governor and fan PWM are recorded, never changed.

    python paper2/edge/full/thermal_long.py --rate 10 --minutes 30
    python paper2/edge/full/thermal_long.py --rate 20 --minutes 30 --mode npu_int8
"""
from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

import bssh


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rate", type=float, default=10.0)
    ap.add_argument("--minutes", type=float, default=30.0)
    ap.add_argument("--mode", default="cpu_fp32",
                    choices=["cpu_fp32", "npu_int8", "npu_fp16"])
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    tag = args.tag or f"{args.mode}_r{args.rate:g}hz_{args.minutes:g}min"
    steps = int(args.rate * 60 * args.minutes)
    soak_remote = f"soak_{tag}.csv"
    client_csv = bssh.RAW / f"edge_full_thermal_{tag}.csv"

    cli = bssh.connect()
    try:
        bssh.push_board(cli)
        bssh.kill_server(cli)
        ok, log = bssh.start_server(cli, args.mode, soak=soak_remote)
        print(f"server up={ok} mode={args.mode}")
        if not ok:
            print(log[-800:])
            return
        cmd = [sys.executable, str(bssh.ROOT / "paper2" / "edge" / "udp_client.py"),
               "--host", os.environ["HIL_HOST"],
               "--port", str(bssh.PORT), "--mode", args.mode,
               "--steps", str(steps), "--rate-hz", str(args.rate),
               "--timeout-ms", "500", "--out", str(client_csv),
               "--ref", str(bssh.ROOT / "paper2" / "raw" / "edge_ref.npz")]
        print(f"client: {steps} steps at {args.rate} Hz (~{args.minutes:.0f} min)")
        try:
            r = subprocess.run(cmd, capture_output=True, text=True,
                               timeout=args.minutes * 60 * 1.5 + 300)
            print(r.stdout[-1500:])
            if r.returncode != 0:
                print(r.stderr[-800:])
        except subprocess.TimeoutExpired:
            print("[watchdog] soak client exceeded its budget; stopping the run")
        logtxt = bssh.stop_server(cli, args.mode, tag)
        (bssh.RAW / f"edge_full_thermal_{tag}_server.log").write_text(logtxt, encoding="utf-8")
        bssh.get(cli, soak_remote, bssh.RAW / f"edge_full_thermal_{tag}_soak.csv")
    finally:
        bssh.kill_server(cli)
        cli.close()

    soak_p = bssh.RAW / f"edge_full_thermal_{tag}_soak.csv"
    if not soak_p.exists() or soak_p.stat().st_size == 0:
        print("no soak samples -> run failed")
        return
    soak = list(csv.DictReader(soak_p.open(encoding="utf-8")))
    cyc = list(csv.DictReader(client_csv.open(encoding="utf-8")))
    rtt = np.array([float(x["rtt_ms"]) for x in cyc])
    ok_m = rtt >= 0
    t = np.array([float(x["zone_mean_C"]) for x in soak])
    f = np.array([float(x["freq_mean_MHz"]) for x in soak])
    comp = np.array([float(x["compute_ms"]) for x in soak])
    n4 = max(1, len(t) // 4)
    row = {
        "tag": tag, "mode": args.mode, "rate_hz": args.rate,
        "minutes": args.minutes, "steps": len(cyc), "ok": int(ok_m.sum()),
        "hold_rate_pct": round(100.0 * float((~ok_m).mean()), 2),
        "rtt_p50": round(float(np.percentile(rtt[ok_m], 50)), 3),
        "rtt_p95": round(float(np.percentile(rtt[ok_m], 95)), 3),
        "rtt_p99": round(float(np.percentile(rtt[ok_m], 99)), 3),
        "rtt_max": round(float(rtt[ok_m].max()), 3),
        "temp_first_q": round(float(t[:n4].mean()), 2),
        "temp_last_q": round(float(t[-n4:].mean()), 2),
        "temp_min": round(float(t.min()), 2),
        "temp_max": round(float(t.max()), 2),
        "temp_drift_per_h": round(float((t[-n4:].mean() - t[:n4].mean())
                                        * 60.0 / max(args.minutes, 1e-9)), 3),
        "freq_mean": round(float(f.mean()), 0),
        "freq_min": int(f.min()), "freq_max": int(f.max()),
        "compute_first_q": round(float(comp[:n4].mean()), 3),
        "compute_last_q": round(float(comp[-n4:].mean()), 3),
        "compute_p50": round(float(np.percentile(comp, 50)), 3),
        "n_soak_samples": len(soak),
    }
    p = bssh.RAW / "edge_full_thermal.csv"
    new = not p.exists()
    with p.open("a", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(row))
        if new:
            wr.writeheader()
        wr.writerow(row)
    for k, v in row.items():
        print(f"  {k:16s} {v}")
    print(f"appended -> {p}")


if __name__ == "__main__":
    main()
