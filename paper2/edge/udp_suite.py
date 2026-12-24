"""Drive the UDP edge-in-the-loop suite against the RK3588S board.

Starts one udp_server.py mode at a time under nohup on the board, runs the local
udp_client.py for each condition, then stops the server and pulls both logs.
Latency/loss injection is done client-side, the board's kernel is not touched.

    python paper2/edge/udp_suite.py --what base      # echo / cpu_fp32 / npu_int8
    python paper2/edge/udp_suite.py --what faults    # delay 50/100/200, loss 1/5
    python paper2/edge/udp_suite.py --what thermal   # 10 min @ 10 Hz + temp watcher
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import paramiko

HOST = os.environ["HIL_HOST"]
USER = os.environ["HIL_USER"]
REMOTE = "edge_pilot"
ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "paper2" / "raw"
PORT = 9100


def connect():
    cli = paramiko.SSHClient()
    cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    cli.connect(HOST, 22, username=USER, allow_agent=True,
                look_for_keys=True, timeout=15, auth_timeout=20, banner_timeout=20)
    return cli


def sh(cli, cmd, timeout=120):
    _, so, se = cli.exec_command(cmd, timeout=timeout)
    return so.read().decode("utf-8", "replace") + se.read().decode("utf-8", "replace")


def kill_server(cli):
    sh(cli, f"pkill -f 'udp_serve[r].py'; pkill -f 'thermal_watc[h].sh'; sleep 1; echo killed")


def start_server(cli, mode, soak=""):
    log = f"udp_{mode}.log"
    sh(cli, f"cd {REMOTE} && rm -f {log}")
    extra = f"--soak-csv {soak} " if soak else ""
    sh(cli, f"cd {REMOTE} && (nohup env PYTHONPATH=./env python3 udp_server.py "
            f"--mode {mode} --port {PORT} --idle-timeout 1800 {extra}> {log} 2>&1 "
            f"< /dev/null &) ; echo started")
    # Readiness must not depend on log polling: grepping the log raced with the
    # server's 30 s idle timeout and the client then talked to a dead socket.
    time.sleep(5.0)
    out = sh(cli, f"cd {REMOTE} && cat {log} 2>/dev/null")
    alive = sh(cli, f"pgrep -f 'udp_serve[r].py --mode {mode}' | head -1").strip()
    return ("listening" in out), out, alive


def stop_and_pull(cli, mode, tag):
    out = sh(cli, f"cd {REMOTE} && pkill -INT -f 'udp_serve[r].py'; sleep 2; "
                  f"pkill -f 'udp_serve[r].py'; cat udp_{mode}.log")
    p = RAW / f"edge_udp_{tag}.log"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(out, encoding="utf-8")
    print(f"server log -> {p} ({len(out)} B)")
    return out


def client(tag, mode, steps, delay_ms=0.0, loss_pct=0.0, rate_hz=0.0, timeout_ms=500.0):
    out_csv = RAW / f"edge_udp_{tag}.csv"
    cmd = [sys.executable, str(ROOT / "paper2" / "edge" / "udp_client.py"),
           "--host", HOST, "--port", str(PORT), "--mode", mode,
           "--steps", str(steps), "--delay-ms", str(delay_ms),
           "--loss-pct", str(loss_pct), "--rate-hz", str(rate_hz),
           "--timeout-ms", str(timeout_ms), "--out", str(out_csv)]
    print(f"\n$ {' '.join(cmd[1:])}")
    r = subprocess.run(cmd, capture_output=True, text=True)
    sys.stdout.write(r.stdout)
    if r.returncode != 0:
        sys.stderr.write(r.stderr[-2000:])
    print(f"[client rc={r.returncode}]")
    return r.returncode, r.stdout


def pull(cli, remote_name, local_name):
    sftp = cli.open_sftp()
    p = RAW / local_name
    try:
        sftp.get(f"{REMOTE}/{remote_name}", str(p))
        print(f"pulled {remote_name} -> {p} ({p.stat().st_size} B)")
    except OSError as e:
        print(f"pull {remote_name} failed: {e}")
    sftp.close()


def suite_base(cli):
    for mode, tag, steps in (("echo", "echo", 1000),
                             ("cpu_fp32", "cpu_fp32", 1000),
                             ("npu_int8", "npu_int8", 100)):
        ok, log, alive = start_server(cli, mode)
        print(f"\n=== mode={mode} server_up={ok} pid={alive or '-'} ===\n{log.strip()[:600]}")
        if ok:
            client(tag, mode, steps, timeout_ms=500.0)
        else:
            print(f"[{mode}] server refused to start; failure recorded from its log only")
            client(tag, mode, 5, timeout_ms=100.0)
        stop_and_pull(cli, mode, tag)


def suite_faults(cli):
    ok, log, alive = start_server(cli, "cpu_fp32")
    print(f"server_up={ok} pid={alive or '-'}")
    if not ok:
        print(log)
        return
    for d in (50, 100, 200):
        client(f"delay{d}", "cpu_fp32", 1000, delay_ms=float(d))
    for l in (1, 5):
        client(f"loss{l}", "cpu_fp32", 1000, loss_pct=float(l))
    stop_and_pull(cli, "cpu_fp32", "faults")


def suite_thermal(cli):
    # The soak CSV is written by the server itself: a separate shell watcher kept
    # the SSH channel alive and tripped sh()'s read timeout.
    ok, log, alive = start_server(cli, "cpu_fp32", soak="thermal_soak.csv")
    print(f"server_up={ok} pid={alive or '-'}")
    if not ok:
        print(log)
        return
    client("thermal", "cpu_fp32", 6000, rate_hz=10.0, timeout_ms=200.0)
    time.sleep(5)
    pull(cli, "thermal_soak.csv", "edge_udp_thermal_soak.csv")
    stop_and_pull(cli, "cpu_fp32", "thermal")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", default="base", choices=["base", "faults", "thermal"])
    args = ap.parse_args()
    if not HOST:
        raise SystemExit("HIL_HOST not set")
    cli = connect()
    try:
        kill_server(cli)
        {"base": suite_base, "faults": suite_faults, "thermal": suite_thermal}[args.what](cli)
    finally:
        kill_server(cli)
        cli.close()


if __name__ == "__main__":
    main()
