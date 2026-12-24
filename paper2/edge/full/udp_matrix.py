"""Matrix B driver: UDP edge-in-the-loop sweep (backend x rate x delay x loss x size).

The board runs one `udp_server.py` mode at a time; every cell is a local
`udp_client.py` run that paces itself, injects delay/loss client-side and records
per-step RTT.  Nothing on the board's network stack is touched.

The full cross product would be 4 backends x 3 rates x 6 delays x 4 losses x
3 sizes = 864 cells (many hours at 1000 steps each).  This is instead a tiered
design: every factor gets its own sweep with the others held at the deployment
default, plus the interactions that actually matter (backend x rate,
rate x delay).  The cell list is printed into the output CSV, so coverage is
auditable rather than implied.

    python paper2/edge/full/udp_matrix.py --sweep s1
    python paper2/edge/full/udp_matrix.py --sweep all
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

CLIENT = bssh.ROOT / "paper2" / "edge" / "udp_client.py"
REF = bssh.ROOT / "paper2" / "raw" / "edge_ref.npz"


def c(mode, rate=20.0, delay=0.0, loss=0.0, pad=0, steps=1000, compact=False):
    return {"mode": mode, "rate": rate, "delay": delay, "loss": loss,
            "pad": pad, "steps": steps, "compact": compact}


SWEEPS = {
    # S1: backend x control rate - the headline 5/10/20 Hz table
    "s1": [c(b, r) for r in (5.0, 10.0, 20.0)
           for b in ("echo", "cpu_fp32", "npu_int8", "npu_fp16")],
    # S2: one-way delay x rate, CPU and NPU - the link-budget table
    "s2": [c(b, r, d) for (b, r) in (("cpu_fp32", 20.0), ("cpu_fp32", 10.0),
                                     ("npu_int8", 20.0))
           for d in (0.0, 10.0, 25.0, 50.0, 100.0, 200.0)],
    # S3: loss x rate - hold behaviour
    "s3": [c(b, r, loss=l) for (b, r) in (("cpu_fp32", 10.0), ("npu_int8", 20.0))
           for l in (0.0, 1.0, 5.0, 10.0)],
    # S4: datagram size.  972 B is only reachable with the compact uplink
    # (weather+state, board keeps the history); 5304 B is the full observation;
    # 10 KB is the full observation padded to the size of a richer sensor payload.
    "s4": ([c("echo", pad=p, compact=(p == 972)) for p in (972, 5304, 10000)]
           + [c("cpu_fp32", pad=p, compact=(p == 972)) for p in (972, 5304, 10000)]
           + [c("npu_int8", pad=p, compact=(p == 972)) for p in (972, 5304)]),
}

FIELDS = ["sweep", "mode", "rate_hz", "delay_ms", "loss_pct", "pad_bytes", "compact",
          "steps", "ok", "held", "hold_rate_pct", "timeouts_est", "stale", "rtt_p50",
          "rtt_p95", "rtt_p99", "rtt_mean", "rtt_max", "cyc_p50", "cyc_p95", "cyc_p99",
          "cyc_mean", "cyc_max", "period_ms", "period_overrun_pct", "bytes_sent"]


def run_client(tag, cell):
    out_csv = bssh.RAW / f"edge_full_udp_{tag}.csv"
    cmd = [sys.executable, str(CLIENT),
           "--host", os.environ["HIL_HOST"],
           "--port", str(bssh.PORT), "--mode", cell["mode"],
           "--steps", str(cell["steps"]), "--delay-ms", str(cell["delay"]),
           "--loss-pct", str(cell["loss"]), "--rate-hz", str(cell["rate"]),
           "--timeout-ms", "500", "--pad-bytes", str(cell["pad"]),
           "--out", str(out_csv), "--ref", str(REF)]
    if cell["compact"]:
        cmd.append("--compact")
    # Watchdog: a paced cell should take steps/rate seconds; one early run hung
    # inside a recvfrom at step ~800 with no exception, so the cell is killed
    # instead of blocking the whole sweep (and the kill is recorded).
    budget = (cell["steps"] / cell["rate"] * 3 + 180) if cell["rate"] else cell["steps"] * 0.1 + 180
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=budget)
    except subprocess.TimeoutExpired:
        print(f"  [watchdog] client exceeded {budget:.0f}s -> killed")
        return out_csv, "WATCHDOG"
    sent = ""
    for line in r.stdout.splitlines():
        if "bytes_sent" in line:
            sent = line.split("bytes_sent=")[1].split()[0]
            print(f"    {line}")
        elif line.startswith(("rtt_ms:", "cycle_ms:")):
            print(f"    {line}")
    if r.returncode != 0:
        print(f"  [client rc={r.returncode}] {r.stderr[-400:]}")
    return out_csv, sent


def stats_from_csv(path: Path, cell, sweep, sent):
    if not path.exists():
        print(f"  [missing csv] {path.name}")
        return None
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    if not rows:
        return None
    rtt = np.array([float(r["rtt_ms"]) for r in rows])
    cyc = np.array([float(r["cycle_ms"]) for r in rows])
    held = np.array([int(r["held"]) for r in rows])
    ok = rtt >= 0
    period = 1000.0 / cell["rate"] if cell["rate"] else 0.0
    p = lambda v, q: float(np.percentile(v, q))  # noqa: E731
    return {
        "sweep": sweep, "mode": cell["mode"], "rate_hz": cell["rate"],
        "delay_ms": cell["delay"], "loss_pct": cell["loss"],
        "pad_bytes": cell["pad"], "compact": int(cell["compact"]),
        "steps": len(rows), "ok": int(ok.sum()), "held": int(held.sum()),
        "hold_rate_pct": round(100.0 * held.sum() / len(rows), 2),
        "timeouts_est": int((~ok).sum()), "stale": "",
        "rtt_p50": round(p(rtt[ok], 50), 3) if ok.any() else "",
        "rtt_p95": round(p(rtt[ok], 95), 3) if ok.any() else "",
        "rtt_p99": round(p(rtt[ok], 99), 3) if ok.any() else "",
        "rtt_mean": round(float(rtt[ok].mean()), 3) if ok.any() else "",
        "rtt_max": round(float(rtt[ok].max()), 3) if ok.any() else "",
        "cyc_p50": round(p(cyc[ok], 50), 3) if ok.any() else "",
        "cyc_p95": round(p(cyc[ok], 95), 3) if ok.any() else "",
        "cyc_p99": round(p(cyc[ok], 99), 3) if ok.any() else "",
        "cyc_mean": round(float(cyc[ok].mean()), 3) if ok.any() else "",
        "cyc_max": round(float(cyc[ok].max()), 3) if ok.any() else "",
        "period_ms": round(period, 2),
        "period_overrun_pct": (round(100.0 * float((cyc[ok] > period).mean()), 1)
                               if period and ok.any() else ""),
        "bytes_sent": sent,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", default="all", choices=list(SWEEPS) + ["all"])
    ap.add_argument("--out", default=str(bssh.RAW / "edge_full_udp_cells.csv"))
    args = ap.parse_args()

    names = list(SWEEPS) if args.sweep == "all" else [args.sweep]
    cells = [(n, cell) for n in names for cell in SWEEPS[n]]
    out_path = Path(args.out)
    new = not out_path.exists()

    cli = bssh.connect()
    rows_out = []
    try:
        bssh.push_board(cli)
        bssh.kill_server(cli)
        by_mode = {}
        for sweep, cell in cells:
            by_mode.setdefault((cell["mode"], cell["compact"]), []).append((sweep, cell))
        for (mode, compact), items in by_mode.items():
            ok, log = bssh.start_server(cli, mode,
                                        extra="--compact " if compact else "")
            print(f"\n=== mode={mode} compact={compact} up={ok} ===")
            if not ok:
                print(log[-800:])
                continue
            for sweep, cell in items:
                tag = (f"{sweep}_{mode}_r{cell['rate']:g}_d{cell['delay']:g}"
                       f"_l{cell['loss']:g}_p{cell['pad']}" + ("c" if cell["compact"] else ""))
                print(f"\n[{tag}]")
                p, sent = run_client(tag, cell)
                row = stats_from_csv(p, cell, sweep, sent)
                if row:
                    rows_out.append(row)
                    print(f"  -> ok={row['ok']} hold={row['hold_rate_pct']}% "
                          f"rtt p50/p99={row['rtt_p50']}/{row['rtt_p99']} "
                          f"cyc p50/p99={row['cyc_p50']}/{row['cyc_p99']} "
                          f"overrun={row['period_overrun_pct']}%")
            bssh.stop_server(cli, mode, f"{mode}{'_c' if compact else ''}")
    finally:
        bssh.kill_server(cli)
        cli.close()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            wr.writeheader()
        for r in rows_out:
            wr.writerow(r)
    print(f"\nwrote {len(rows_out)} cells -> {out_path}")


if __name__ == "__main__":
    main()
