"""UDP edge-in-the-loop client (runs on the x86 simulator side).

Sends real calibration observations, receives actions, and reports end-to-end
percentiles. Latency and packet loss are injected locally because the board's
kernel is off-limits (no tc/netem changes).

    HIL_HOST=<board> python udp_client.py --host $HIL_HOST --port 9100 --mode npu_int8 --steps 1000 \
        --out paper2/raw/edge_udp_npu_int8.csv
"""
import argparse
import csv
import socket
import struct
import sys
import time
from pathlib import Path

import numpy as np

MAGIC = b"HIL1"
HDR = struct.Struct("<4sI")
REP = struct.Struct("<4sId")
NR = 5


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=os.environ.get("HIL_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=9100)
    ap.add_argument("--mode", default="npu_int8")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--delay-ms", type=float, default=0.0, help="injected one-way delay")
    ap.add_argument("--loss-pct", type=float, default=0.0, help="injected drop probability")
    ap.add_argument("--timeout-ms", type=float, default=500.0)
    ap.add_argument("--rate-hz", type=float, default=0.0, help="0 = as fast as possible")
    ap.add_argument("--pad-bytes", type=int, default=0,
                    help="pad the request datagram to this many bytes (network-cost sweep)")
    ap.add_argument("--compact", action="store_true",
                    help="send weather+state only (972 B); the board keeps the 5-frame history")
    ap.add_argument("--ref", default="paper2/raw/edge_ref.npz")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    d = np.load(Path(args.ref))
    n_avail = len(d["weather"])
    idx = np.arange(args.steps) % n_avail

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.settimeout(args.timeout_ms / 1000.0)
    rng = np.random.default_rng(20261223)

    rows = []
    last_action = np.zeros(3, dtype=np.float32)
    injected = 0
    timeouts = 0
    stale = 0
    resync = 0
    period = 1.0 / args.rate_hz if args.rate_hz > 0 else 0.0
    next_t = time.perf_counter()

    for step, k in enumerate(idx):
        w = np.ascontiguousarray(d["weather"][k], dtype=np.float32)
        s = np.ascontiguousarray(d["state"][k], dtype=np.float32)
        h = np.ascontiguousarray(d["hist"][k], dtype=np.float32)

        if args.loss_pct > 0 and rng.random() * 100.0 < args.loss_pct:
            injected += 1
            rows.append([step, -1.0, -1.0, -1.0, 1,
                         float(last_action[0]), float(last_action[1]), float(last_action[2])])
            if period:
                next_t += period
                time.sleep(max(0.0, next_t - time.perf_counter()))
            continue

        t_gen = time.perf_counter()
        if args.delay_ms > 0:
            time.sleep(args.delay_ms / 1000.0)
        parts = (w, s) if args.compact else (w, s, h)
        payload = HDR.pack(MAGIC, step) + b"".join(x.tobytes() for x in parts)
        if args.pad_bytes > len(payload):
            # Extra bytes are ignored by the server; they only exist to make the
            # datagram the size a richer observation (image/point cloud) would
            # have.  The board never reads past the 1323 floats it knows about.
            payload += b"\0" * (args.pad_bytes - len(payload))
        t_send = time.perf_counter()
        deadline = t_send + args.timeout_ms / 1000.0
        try:
            sock.sendto(payload, (args.host, args.port))
            # A single late reply used to poison every following step: the stale
            # datagram was read at the next step, failed the seq check, and the
            # queue stayed offset by one. Keep reading until the matching seq or
            # the deadline, so late/stale replies are dropped instead of counted.
            while True:
                left = deadline - time.perf_counter()
                if left <= 0:
                    raise socket.timeout()
                sock.settimeout(left)
                pkt, _ = sock.recvfrom(65535)
                magic, seq = struct.unpack_from("<4sI", pkt, 0)
                if magic == MAGIC and seq == step:
                    break
                stale += 1
            t_recv = time.perf_counter()
            vals = np.frombuffer(pkt, dtype=np.float32, count=NR, offset=REP.size)
            last_action = vals[:3]
            rtt = (t_recv - t_send) * 1000.0
            cycle = (t_recv - t_gen) * 1000.0
            rows.append([step, rtt, cycle, seq, 0, float(vals[0]), float(vals[1]), float(vals[2])])
        except (socket.timeout, ValueError, OSError):
            timeouts += 1
            rows.append([step, -1.0, -1.0, -1.0, 1,
                         float(last_action[0]), float(last_action[1]), float(last_action[2])])

        if period:
            # Pace on the wall clock; if we fell behind, resync instead of
            # bursting through a backlog.
            next_t += period
            now = time.perf_counter()
            if now - next_t > period:
                next_t = now + period
                resync += 1
            time.sleep(max(0.0, next_t - now))

    sock.close()
    arr = np.asarray([r for r in rows if r[4] == 0], dtype=float)
    held = sum(1 for r in rows if r[4] == 1)
    print(f"mode={args.mode} steps={len(rows)} ok={len(arr)} held={held} "
          f"hold_rate={100.0*held/max(len(rows),1):.1f}% "
          f"injected_loss={injected} timeouts={timeouts} stale_replies={stale} "
          f"pace_resync={resync} "
          f"delay_ms={args.delay_ms} loss_pct={args.loss_pct} "
          f"pad_bytes={args.pad_bytes} bytes_sent={len(payload)}")
    if len(arr) == 0:
        print("NO SUCCESSFUL ROUND TRIPS -> server unreachable")
        sys.exit(1)
    for col, name in ((1, "rtt_ms"), (2, "cycle_ms")):
        v = arr[:, col]
        print(f"{name}: p50={np.percentile(v,50):.3f} p95={np.percentile(v,95):.3f} "
              f"p99={np.percentile(v,99):.3f} mean={v.mean():.3f} "
              f"jitter_std={v.std():.3f} max={v.max():.3f}")

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", newline="", encoding="utf-8") as f:
            wr = csv.writer(f)
            wr.writerow(["step", "rtt_ms", "cycle_ms", "seq", "held", "a0", "a1", "a2"])
            wr.writerows(rows)
        print(f"saved -> {out}")


if __name__ == "__main__":
    main()
