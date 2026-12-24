"""Shared SSH/SFTP helpers for the phase-2 edge drivers.

The board address and account come from HIL_HOST / HIL_USER, and authentication
is key-based (ssh-agent or ~/.ssh); nothing is written to disk.  The board
account matters: the NPU needs ``/dev/dri/card1`` (root:video), so it has to
belong to the ``video`` group, while ONNX Runtime lives in ``~/edge_pilot/env``
and is reached through PYTHONPATH.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import paramiko

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "paper2" / "raw"
BOARD = ROOT / "paper2" / "edge" / "board"
REMOTE = "edge_pilot"
PORT = 9100
ENV = os.environ.get("HIL_ENV", os.path.expanduser(f"~/{REMOTE}/env"))


def connect():
    cli = paramiko.SSHClient()
    cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    cli.connect(
        hostname=os.environ["HIL_HOST"],
        port=int(os.environ.get("HIL_PORT", "22")),
        username=os.environ["HIL_USER"],
        timeout=15,
        auth_timeout=20,
        banner_timeout=20,
        allow_agent=True,
        look_for_keys=True,
    )
    return cli


def sh(cli, cmd, timeout=300):
    _, so, se = cli.exec_command(cmd, timeout=timeout)
    return (so.read().decode("utf-8", "replace")
            + se.read().decode("utf-8", "replace"))


def push(cli, local_paths, remote_dir=REMOTE):
    sftp = cli.open_sftp()
    try:
        for local in local_paths:
            local = Path(local)
            dest = f"{remote_dir}/{local.name}"
            if local.suffix in (".py", ".sh", ".txt"):
                data = local.read_bytes().replace(b"\r\n", b"\n")
                with sftp.open(dest, "wb") as fh:
                    fh.write(data)
            else:
                sftp.put(str(local), dest)
            print(f"  put {local.name} -> {dest}")
    finally:
        sftp.close()


def push_board(cli):
    push(cli, sorted(BOARD.glob("*.py")) + sorted(BOARD.glob("*.sh")))


def get(cli, remote_name, local_path):
    sftp = cli.open_sftp()
    p = Path(local_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    try:
        sftp.get(f"{REMOTE}/{remote_name}", str(p))
        return p.stat().st_size
    finally:
        sftp.close()


def kill_server(cli):
    sh(cli, "pkill -f 'udp_serve[r].py'; sleep 1; echo killed")


def start_server(cli, mode, soak="", port=PORT, wait=6.0, extra=""):
    log = f"srv_{mode}.log"
    sh(cli, f"cd {REMOTE} && rm -f {log}")
    soak_arg = f"--soak-csv {soak} " if soak else ""
    sh(cli, f"cd {REMOTE} && (nohup env PYTHONPATH={ENV} python3 udp_server.py "
            f"--mode {mode} --port {port} --idle-timeout 3600 {soak_arg}{extra}"
            f"> {log} 2>&1 < /dev/null &) ; echo started")
    # Readiness is checked twice: once immediately (cold start ~1 s) and once
    # after the model load, instead of grepping in a loop.
    time.sleep(wait)
    out = sh(cli, f"cd {REMOTE} && cat {log} 2>/dev/null")
    return "listening" in out, out


def stop_server(cli, mode, tag):
    out = sh(cli, f"cd {REMOTE} && pkill -INT -f 'udp_serve[r].py'; sleep 2; "
                  f"pkill -f 'udp_serve[r].py'; cat srv_{mode}.log")
    p = RAW / f"edge_full_udp_{tag}_server.log"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(out, encoding="utf-8")
    return out


if __name__ == "__main__":
    import sys

    if not Path.home().joinpath(".ssh").exists():
        raise SystemExit("no ~/.ssh: configure key-based authentication first")
    cli = connect()
    try:
        if len(sys.argv) > 1 and sys.argv[1] == "push":
            push(cli, sys.argv[2:])
        elif len(sys.argv) > 1 and sys.argv[1] == "board":
            push_board(cli)
        elif len(sys.argv) > 1 and sys.argv[1] == "serve":
            mode = sys.argv[2] if len(sys.argv) > 2 else "echo"
            compact = len(sys.argv) > 3 and sys.argv[3] == "compact"
            ok, log = start_server(cli, mode, extra="--compact " if compact else "")
            print(f"up={ok}")
            print(log)
        elif len(sys.argv) > 1 and sys.argv[1] == "kill":
            kill_server(cli)
            print("killed")
        else:
            print(sh(cli, sys.argv[1] if len(sys.argv) > 1 else "ls"))
    finally:
        cli.close()

