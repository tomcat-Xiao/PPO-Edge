"""Deploy / drive the RK3588S edge pilot over SSH+SFTP.

Credentials are read from the environment only (HIL_HOST / HIL_USER);
nothing is written to disk.

    python paper2/edge/deploy.py push
    python paper2/edge/deploy.py setup          # offline pip install into ~/edge_pilot/env
    python paper2/edge/deploy.py dataset
    python paper2/edge/deploy.py convert        # both INT8 and FP16 builds
    python paper2/edge/deploy.py run -- "<cmd>"
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import paramiko

HOST = os.environ["HIL_HOST"]
USER = os.environ["HIL_USER"]
REMOTE = "edge_pilot"
ROOT = Path(__file__).resolve().parents[2]
WHEELS = Path(os.environ.get("TEMP", ".")) / "rknn_whl"


def connect():
    cli = paramiko.SSHClient()
    cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    cli.connect(HOST, 22, username=USER, allow_agent=True,
                look_for_keys=True, timeout=15, auth_timeout=20, banner_timeout=20)
    return cli


def run(cli, cmd, timeout=1800, quiet=False):
    ch = cli.get_transport().open_session()
    ch.settimeout(timeout)
    ch.exec_command(cmd)
    out = []
    t0 = time.time()
    while True:
        if ch.recv_ready():
            data = ch.recv(65536).decode("utf-8", "replace")
            out.append(data)
            if not quiet:
                sys.stdout.write(data)
                sys.stdout.flush()
        elif ch.exit_status_ready() and not ch.recv_ready():
            break
        else:
            time.sleep(0.05)
        if time.time() - t0 > timeout:
            out.append("\n[TIMEOUT]\n")
            break
    rc = ch.recv_exit_status()
    return "".join(out), rc


def push(args):
    cli = connect()
    sftp = cli.open_sftp()
    run(cli, f"mkdir -p {REMOTE}/wheels {REMOTE}/board")
    items = [
        (ROOT / "paper2/edge/policy_edge.onnx", f"{REMOTE}/policy_edge.onnx"),
        (ROOT / "paper2/edge/predictor_h.onnx", f"{REMOTE}/predictor_h.onnx"),
        (ROOT / "paper2/raw/edge_calib.npz", f"{REMOTE}/calib.npz"),
        (ROOT / "paper2/raw/edge_ref.npz", f"{REMOTE}/edge_ref.npz"),
    ]
    for p in sorted(list((ROOT / "paper2/edge/board").glob("*.py")) +
                    list((ROOT / "paper2/edge/board").glob("*.sh"))):
        items.append((p, f"{REMOTE}/{p.name}"))
    if not args.skip_wheels:
        for p in sorted(WHEELS.glob("*.whl")):
            items.append((p, f"{REMOTE}/wheels/{p.name}"))
    t0 = time.time()
    total = 0
    for local, remote in items:
        sz = local.stat().st_size
        total += sz
        print(f"put {local.name} ({sz/1e6:.1f} MB) -> {remote}")
        if local.suffix in (".sh", ".py"):
            # Windows checkouts carry CRLF; the board would choke on '#!/bin/bash\r'
            data = local.read_bytes().replace(b"\r\n", b"\n")
            with sftp.open(remote, "wb") as fh:
                fh.write(data)
        else:
            sftp.put(str(local), remote)
    sftp.close()
    cli.close()
    print(f"uploaded {len(items)} files, {total/1e6:.1f} MB in {time.time()-t0:.1f}s "
          f"({total/1e6/max(time.time()-t0,1e-9):.1f} MB/s)")


def setup(args):
    cli = connect()
    ver, _ = run(cli, "python3 -c 'import sys;print(sys.version.split()[0])'")
    print(f"board python {ver.strip()}")
    pipe = (f"cd {REMOTE} && python3 -m pip install --no-index --find-links wheels "
            f"--target env --no-deps "
            f"wheels/rknn_toolkit2-2.5.0-cp39-cp39-manylinux_2_17_aarch64.manylinux2014_aarch64.whl")
    out, rc = run(cli, pipe, timeout=1800)
    print(f"[toolkit] rc={rc}")
    deps = ("protobuf numpy onnx onnxruntime psutil ruamel.yaml scipy tqdm "
            "opencv-python-headless fast-histogram setuptools")
    out2, rc2 = run(cli, f"cd {REMOTE} && python3 -m pip install --no-index --find-links wheels "
                          f"--target env {deps}", timeout=2400)
    print(f"[deps] rc={rc2}")
    out3, rc3 = run(cli, f"cd {REMOTE} && PYTHONPATH=$PWD/env python3 -c "
                          f"'import rknn.api, numpy, onnx, onnxruntime; "
                          f"print(\"rknn ok\", numpy.__version__, onnx.__version__, onnxruntime.__version__)'",
                    timeout=600)
    print(f"[import] rc={rc3}")
    cli.close()


def simple(args):
    cli = connect()
    env = f"cd {REMOTE} && PYTHONUNBUFFERED=1 PYTHONPATH=./env"
    cmds = {
        "dataset": f"cd {REMOTE} && python3 make_dataset.py {args.n}",
        "convert": f"{env} python3 convert_rknn.py {args.which}",
        "eval": f"{env} python3 eval_rknn.py {args.which} {args.n}",
        "bench": f"{env} python3 bench_rknn.py {args.which} {args.n}",
    }
    if args.cmd == "run":
        cmd = args.remote_cmd
    else:
        cmd = cmds[args.cmd]
    out, rc = run(cli, cmd, timeout=args.timeout)
    cli.close()
    if args.log:
        p = ROOT / args.log
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(out, encoding="utf-8")
        print(f"log -> {p}")
    print(f"[rc={rc}]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["push", "setup", "dataset", "convert", "eval", "bench", "run"])
    ap.add_argument("--which", default="both")
    ap.add_argument("--n", default="500")
    ap.add_argument("--log", default="")
    ap.add_argument("--timeout", type=int, default=3600)
    ap.add_argument("--skip-wheels", action="store_true")
    ap.add_argument("--remote-cmd", default="", help="shell command for the 'run' mode")
    args = ap.parse_args()
    if not HOST:
        raise SystemExit("HIL_HOST not set")
    {"push": push, "setup": setup}.get(args.cmd, simple)(args)


if __name__ == "__main__":
    main()
