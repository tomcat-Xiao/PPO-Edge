"""Run a long command on the board detached, poll it, and pull the log back.

Long RKNN conversions emit megabytes of DEBUG output; streaming that over one SSH
channel killed the session, so the job now runs under nohup and we poll instead.

    python paper2/edge/remote_job.py --cmd "PYTHONPATH=./env python3 convert_rknn.py both" \
        --name convert --local paper2/raw/edge_convert.log
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import paramiko

HOST = os.environ["HIL_HOST"]
USER = os.environ["HIL_USER"]
REMOTE = "edge_pilot"
ROOT = Path(__file__).resolve().parents[2]


def connect():
    cli = paramiko.SSHClient()
    cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    cli.connect(HOST, 22, username=USER, allow_agent=True,
                look_for_keys=True, timeout=15, auth_timeout=20, banner_timeout=20)
    return cli


def sh(cli, cmd, timeout=120):
    _, so, se = cli.exec_command(cmd, timeout=timeout)
    return so.read().decode("utf-8", "replace"), se.read().decode("utf-8", "replace")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cmd", required=True)
    ap.add_argument("--name", default="job")
    ap.add_argument("--local", default="")
    ap.add_argument("--poll", type=int, default=10)
    ap.add_argument("--max-wait", type=int, default=3600)
    args = ap.parse_args()

    cli = connect()
    logf = f"{args.name}.log"
    pidf = f"{args.name}.pid"
    sh(cli, f"cd {REMOTE} && rm -f {logf} {pidf}")
    start = (f"cd {REMOTE} && nohup setsid bash -c '{args.cmd} > {logf} 2>&1; "
             f"echo $? > {args.name}.rc' > /dev/null 2>&1 < /dev/null & echo started")
    print(sh(cli, start)[0].strip())

    t0 = time.time()
    last_size = -1
    while True:
        time.sleep(args.poll)
        out, _ = sh(cli, f"cd {REMOTE} && cat {args.name}.rc 2>/dev/null; "
                         f"wc -c < {logf} 2>/dev/null")
        lines = [x.strip() for x in out.split() if x.strip()]
        rc = lines[0] if len(lines) >= 2 else None
        size = int(lines[-1]) if lines else 0
        alive, _ = sh(cli, f"pgrep -f '{args.name}_cmd_marker|convert_rknn|eval_rknn|bench_rknn' "
                           f"| head -1")
        print(f"[{time.time()-t0:6.0f}s] log={size}B rc={rc} proc={alive.strip() or '-'} "
              f"growing={'yes' if size != last_size else 'no'}", flush=True)
        last_size = size
        if rc is not None:
            print(f"finished rc={rc}")
            break
        if time.time() - t0 > args.max_wait:
            print("max wait exceeded, leaving job running")
            break

    if args.local:
        sftp = cli.open_sftp()
        p = ROOT / args.local
        p.parent.mkdir(parents=True, exist_ok=True)
        sftp.get(f"{REMOTE}/{logf}", str(p))
        sftp.close()
        print(f"log -> {p} ({p.stat().st_size} B)")
    cli.close()


if __name__ == "__main__":
    main()
