"""Matrix C driver: CPU contention sweep for the closed-loop controller.

The board runs the closed loop (udp_server.py --mode cpu_fp32) while N busy loops
(`while :; do :; done`) are pinned to N CPU cores with taskset, one loop per core:

    N=0  no contention (the reference cell)
    N=1  cpu0
    N=2  cpu0,1
    N=4  cpu0-3   = the whole A55 cluster
    N=6  cpu0-5   = A55 + the first two A76 cores

RK3588S: cpu0-3 = 4xA55, cpu4-7 = 4xA76.  The NPU is a separate block reached
through /dev/dri, not a CPU core, so no mask here can touch it.  The server is
deliberately *not* pinned: the cell measures the closed loop the way the
scheduler actually delivers it.

Read-only on the system side: the governor is recorded, never changed.

Per cell: --hz closed loop for --minutes, then p50/p99 RTT and cycle, the share
of cycles over the deadline (one period, 50 ms at 20 Hz), the hold share from the
client's timeout counter, and the temperature/frequency range seen by the
server's own 10 s soak sampler.  Busy loops are killed even if a cell fails.

    python paper2/edge/full/contention.py
    python paper2/edge/full/contention.py --cores 0,2 --hz 20 --minutes 2
"""
from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import bssh

CLIENT = bssh.ROOT / "paper2" / "edge" / "udp_client.py"
REF = bssh.ROOT / "paper2" / "raw" / "edge_ref.npz"
BUSY = "while :; do :; done"

FIELDS = ["busy_cores", "hz", "steps", "ok", "hold_pct", "rtt_p50", "rtt_p99",
          "cycle_p50", "cycle_p99", "deadline_miss_pct", "governor", "t_min", "t_max",
          "freq_min", "freq_max", "note"]


def core_label(core: int) -> str:
    return f"cpu{core}({'A55' if core < 4 else 'A76'})"


def governor(cli) -> str:
    return bssh.sh(cli, "cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor "
                        "2>/dev/null").strip() or "?"


def start_busy(cli, cores):
    """One pinned busy loop per core; returns the list of PIDs that own them."""
    pids = []
    for core in cores:
        out = bssh.sh(cli, f"cd {bssh.REMOTE} && (nohup taskset -c {core} sh -c "
                           f"'{BUSY}' > /dev/null 2>&1 < /dev/null & echo pid=$!)")
        pid = ""
        for line in out.splitlines():
            if line.startswith("pid="):
                pid = line.split("=", 1)[1].strip()
        if not pid.isdigit():
            print(f"  [busy] cpu{core} did not start: {out.strip()[:200]}")
            continue
        pids.append(int(pid))
    return pids


def stop_busy(cli, pids) -> None:
    """Kill the loops by PID, then check /proc so none is left spinning."""
    if not pids:
        return
    alive = bssh.sh(cli, "kill -9 " + " ".join(str(p) for p in pids) + " 2>/dev/null; sleep 1; "
                         + " ".join(f"[ -d /proc/{p} ] && echo alive:{p};" for p in pids)
                         + " echo checked").strip()
    leftovers = [ln for ln in alive.splitlines() if ln.startswith("alive:")]
    print(f"  [busy] killed {len(pids)} loops, still alive={leftovers or 'none'}")


def run_client(mode: str, hz: float, steps: int, minutes: float, out_csv: Path) -> None:
    cmd = [sys.executable, str(CLIENT),
           "--host", os.environ["HIL_HOST"],
           "--port", str(bssh.PORT), "--mode", mode,
           "--steps", str(steps), "--rate-hz", str(hz), "--timeout-ms", "500",
           "--out", str(out_csv), "--ref", str(REF)]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True,
                           timeout=minutes * 60.0 * 1.5 + 300)
    except subprocess.TimeoutExpired:
        print("  [watchdog] closed-loop client exceeded its budget -> killed")
        return
    for line in r.stdout.splitlines():
        if line.startswith(("mode=", "rtt_ms:", "cycle_ms:")):
            print(f"    {line}")
    if r.returncode != 0:
        print(f"  [client rc={r.returncode}] {r.stderr[-400:]}")


def summarise(tag: str, n: int, cores, hz: float, minutes: float, mode: str,
              client_csv: Path, soak_csv: Path, gov: str) -> dict:
    row = {k: "" for k in FIELDS}
    row.update({"busy_cores": n, "hz": hz, "governor": gov})
    note = [f"busy={','.join(core_label(c) for c in cores) or 'none'}",
            f"server={mode} unpinned", "governor read-only", f"deadline={1000.0/hz:g}ms",
            f"{minutes:g}min", tag]
    if not client_csv.exists() or client_csv.stat().st_size == 0:
        row["note"] = "; ".join(note + ["no client csv"])
        return row
    rows = list(csv.DictReader(client_csv.open(encoding="utf-8")))
    if not rows:
        row["note"] = "; ".join(note + ["empty client csv"])
        return row
    rtt = np.array([float(r["rtt_ms"]) for r in rows])
    cyc = np.array([float(r["cycle_ms"]) for r in rows])
    held = np.array([int(r["held"]) for r in rows])
    ok = rtt >= 0
    p = lambda v, q: round(float(np.percentile(v, q)), 3)  # noqa: E731
    deadline = 1000.0 / hz
    row.update({
        "steps": len(rows), "ok": int(ok.sum()),
        "hold_pct": round(100.0 * float(held.sum()) / len(rows), 2),
        "rtt_p50": p(rtt[ok], 50) if ok.any() else "",
        "rtt_p99": p(rtt[ok], 99) if ok.any() else "",
        "cycle_p50": p(cyc[ok], 50) if ok.any() else "",
        "cycle_p99": p(cyc[ok], 99) if ok.any() else "",
        "deadline_miss_pct": round(100.0 * float((cyc[ok] > deadline).mean()), 2)
                             if ok.any() else "",
    })
    if soak_csv.exists() and soak_csv.stat().st_size > 0:
        soak = list(csv.DictReader(soak_csv.open(encoding="utf-8")))
        if soak:
            t = np.array([float(s["zone_mean_C"]) for s in soak])
            f = np.array([float(s["freq_mean_MHz"]) for s in soak])
            row.update({"t_min": round(float(t.min()), 2), "t_max": round(float(t.max()), 2),
                        "freq_min": int(f.min()), "freq_max": int(f.max())})
    else:
        note.append("no soak csv")
    row["note"] = "; ".join(note)
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cores", default="0,1,2,4,6",
                    help="comma-separated busy-core counts (0 = no contention)")
    ap.add_argument("--hz", type=float, default=20.0, help="closed-loop control rate")
    ap.add_argument("--minutes", type=float, default=5.0)
    ap.add_argument("--mode", default="cpu_fp32", choices=["cpu_fp32", "echo"],
                    help="server mode for the contended run")
    ap.add_argument("--out", default=str(bssh.RAW / "edge_full_contention.csv"))
    args = ap.parse_args()

    counts = [int(c) for c in args.cores.split(",") if c.strip()]
    steps = int(args.hz * 60 * args.minutes)
    out_path = Path(args.out)
    new = not out_path.exists()
    print(f"contention: cores={counts} {args.hz:g} Hz x {args.minutes:g} min "
          f"({steps} steps/cell), mode={args.mode}")

    cli = bssh.connect()
    rows = []
    try:
        bssh.push_board(cli)
        bssh.kill_server(cli)
        for n in counts:
            tag = f"busy{n}_r{args.hz:g}hz"
            cores = list(range(n))
            print(f"\n=== busy_cores={n} ({', '.join(core_label(c) for c in cores) or 'none'}) ===")
            gov = governor(cli)
            client_csv = bssh.RAW / f"edge_full_contention_{tag}.csv"
            soak_remote = f"soak_cont_{tag}.csv"
            soak_csv = bssh.RAW / f"edge_full_contention_{tag}_soak.csv"
            pids = []
            # a stale CSV from an earlier run must never be summarised as this cell
            for stale in (client_csv, soak_csv):
                if stale.exists():
                    stale.unlink()
            try:
                pids = start_busy(cli, cores) if cores else []
                if cores and len(pids) != len(cores):
                    print("  [busy] not all loops started; cell may under-report contention")
                time.sleep(2.0)          # let the scheduler settle on the pinning
                ok, log = bssh.start_server(cli, args.mode, soak=soak_remote)
                print(f"  server up={ok} governor={gov}")
                if not ok:
                    print(log[-600:])
                    row = summarise(tag, n, cores, args.hz, args.minutes, args.mode,
                                    client_csv, soak_csv, gov)
                    row["note"] = "; ".join(["server_failed", row["note"]])
                    rows.append(row)
                    continue
                run_client(args.mode, args.hz, steps, args.minutes, client_csv)
                bssh.stop_server(cli, args.mode, f"cont_{tag}")
                try:
                    bssh.get(cli, soak_remote, soak_csv)
                except OSError as exc:
                    print(f"  [soak] fetch failed: {exc}")
            finally:
                stop_busy(cli, pids)
                bssh.kill_server(cli)
            row = summarise(tag, n, cores, args.hz, args.minutes, args.mode,
                            client_csv, soak_csv, gov)
            rows.append(row)
            print(f"  -> ok={row['ok']}/{row['steps']} hold={row['hold_pct']}% "
                  f"rtt p50/p99={row['rtt_p50']}/{row['rtt_p99']} "
                  f"cycle p50/p99={row['cycle_p50']}/{row['cycle_p99']} "
                  f"miss={row['deadline_miss_pct']}% "
                  f"T={row['t_min']}-{row['t_max']}C "
                  f"f={row['freq_min']}-{row['freq_max']}MHz gov={row['governor']}")
    finally:
        bssh.kill_server(cli)
        cli.close()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            wr.writeheader()
        for r in rows:
            wr.writerow({k: r.get(k, "") for k in FIELDS})
    print(f"\nwrote {len(rows)} rows -> {out_path}")


if __name__ == "__main__":
    main()
