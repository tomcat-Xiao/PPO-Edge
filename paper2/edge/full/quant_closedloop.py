"""Matrix D driver: does quantization change the closed loop?

The policy's actions are produced on the board (ONNX FP32 on the CPU, RKNN INT8
and FP16 on the NPU) and pushed back over UDP; the environment, the shield and
the scoring all stay local.  Every backend replays the same 50 episodes
(5 seeds x 10 episodes on the test_id stream), so per-episode differences are
paired and attributable to the numerical path, not to scenario luck.

A local PyTorch run is the reference: it fixes what the environment does with
*exactly* the trained policy, so `cpu_fp32` also measures "ONNX over UDP vs
PyTorch in-process".

    python paper2/edge/full/quant_closedloop.py --episodes 10 --seeds 5
"""
from __future__ import annotations

import argparse
import csv
import os
import socket
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch

import bssh

ROOT = bssh.ROOT
sys.path.insert(0, str(ROOT))

from uav_rl.algorithms.ppo import VARIANTS, load_policy, make_variant_config, predict_action  # noqa: E402
from uav_rl.config import load_config  # noqa: E402
from uav_rl.env import UAVLocalCorrectionEnv  # noqa: E402
from uav_rl.evaluation import scenario_seed_for  # noqa: E402

MAGIC = b"HIL1"
HDR = struct.Struct("<4sI")
REP = struct.Struct("<4sId")

FIELDS = ["backend", "seed", "episode", "success", "safe_success", "intrusion_rate",
          "severe_rate", "min_clearance_km", "worst5_clearance_km", "energy_wh",
          "steps", "shield_rate", "action_ms_mean", "action_ms_p99",
          "dmu_mean_vs_torch", "dmu_max_vs_torch", "first_div_step",
          "steps_compared"]


class RemotePolicy:
    """Sends one observation per step, returns mu[3] (deterministic action)."""

    def __init__(self, host, port, timeout=1.0):
        self.addr = (host, port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.settimeout(timeout)
        self.seq = 0
        self.times = []
        self.holds = 0
        self.last = np.zeros(3, dtype=np.float32)

    def __call__(self, obs):
        w = np.ascontiguousarray(obs["weather"], dtype=np.float32)
        s = np.ascontiguousarray(obs["state"], dtype=np.float32)
        h = np.ascontiguousarray(obs["weather_hist"], dtype=np.float32)
        self.seq += 1
        payload = HDR.pack(MAGIC, self.seq) + w.tobytes() + s.tobytes() + h.tobytes()
        t0 = time.perf_counter()
        deadline = t0 + self.sock.gettimeout()
        try:
            self.sock.sendto(payload, self.addr)
            while True:
                left = deadline - time.perf_counter()
                if left <= 0:
                    raise socket.timeout()
                self.sock.settimeout(left)
                pkt, _ = self.sock.recvfrom(65535)
                magic, seq = struct.unpack_from("<4sI", pkt, 0)
                if magic == MAGIC and seq == self.seq:
                    break
            vals = np.frombuffer(pkt, dtype=np.float32, count=5, offset=REP.size)
            self.times.append((time.perf_counter() - t0) * 1000.0)
            self.last = vals[:3].astype(np.float32)
        except (socket.timeout, OSError):
            self.holds += 1
            self.times.append((time.perf_counter() - t0) * 1000.0)
        return self.last.copy()

    def reset_metrics(self):
        self.times = []
        self.holds = 0


def run_block(backend, vcfg, seeds, episodes, policy_fn):
    rows, actions = [], []
    for seed in seeds:
        env = UAVLocalCorrectionEnv(vcfg, split="test_id", seed=int(seed),
                                    use_shield=True, domain_randomization=False)
        for ep in range(episodes):
            if hasattr(policy_fn, "reset_metrics"):
                policy_fn.reset_metrics()
            obs, _ = env.reset(seed=int(seed),
                               scenario_seed=scenario_seed_for(seed, ep, "test_id"),
                               split="test_id")
            done = False
            acts = []
            last_info = {}
            while not done:
                a = policy_fn(obs)
                acts.append(np.asarray(a, dtype=np.float32))
                obs, _r, term, trunc, last_info = env.step(np.asarray(a, dtype=np.float32))
                done = bool(term or trunc)
            info = dict(last_info.get("episode", {}))
            times = getattr(policy_fn, "times", [])
            rows.append({
                "backend": backend, "seed": int(seed), "episode": int(ep),
                "success": info.get("success", ""), "safe_success": info.get("safe_success", ""),
                "intrusion_rate": info.get("intrusion_rate", ""),
                "severe_rate": info.get("severe_rate", ""),
                "min_clearance_km": info.get("min_clearance_km", ""),
                "worst5_clearance_km": info.get("worst5_clearance_km", ""),
                "energy_wh": info.get("energy_wh", ""),
                "steps": info.get("steps", len(acts)),
                "shield_rate": info.get("shield_rate", ""),
                "action_ms_mean": round(float(np.mean(times)), 3) if times else "",
                "action_ms_p99": round(float(np.percentile(times, 99)), 3) if times else "",
            })
            actions.append(np.stack(acts) if acts else np.zeros((0, 3), np.float32))
            print(f"  [{backend}] seed={seed} ep={ep} success={rows[-1]['success']} "
                  f"intr={rows[-1]['intrusion_rate']} steps={rows[-1]['steps']}", flush=True)
    return rows, actions


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    ap.add_argument("--checkpoint", default="outputs/checkpoints/model_ppo_shield_pred_seed101.pt")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--backends", default="torch,cpu_fp32,npu_int8,npu_fp16")
    ap.add_argument("--out", default=str(bssh.RAW / "edge_full_closedloop.csv"))
    args = ap.parse_args()

    cfg = load_config(args.config)
    variant = VARIANTS["ppo_shield_pred"]
    vcfg = make_variant_config(cfg, variant)
    model, _ = load_policy(ROOT / args.checkpoint, device=torch.device("cpu"))
    model.eval()
    seeds = [101, 202, 303, 404, 505][:args.seeds]
    backends = [b.strip() for b in args.backends.split(",") if b.strip()]

    all_rows = []
    ref_actions = None
    cli = None
    try:
        for backend in backends:
            print(f"\n=== backend={backend} ===")
            if backend == "torch":
                fn = lambda obs: predict_action(model, obs, torch.device("cpu"),  # noqa: E731
                                                deterministic=True)
            else:
                if cli is None:
                    cli = bssh.connect()
                    bssh.push_board(cli)
                bssh.kill_server(cli)
                ok, log = bssh.start_server(cli, backend)
                if not ok:
                    print(log[-600:])
                    continue
                fn = RemotePolicy(os.environ["HIL_HOST"], bssh.PORT)
            rows, actions = run_block(backend, vcfg, seeds, args.episodes, fn)
            if ref_actions is None:
                ref_actions = actions
            for i, (r, a) in enumerate(zip(rows, actions)):
                ref = ref_actions[i]
                n = min(len(a), len(ref))
                if n > 0:
                    d = np.abs(a[:n] - ref[:n])
                    r["dmu_mean_vs_torch"] = round(float(d.mean()), 5)
                    r["dmu_max_vs_torch"] = round(float(d.max()), 5)
                    step = np.where(d.max(axis=1) > 0.05)[0]
                    r["first_div_step"] = int(step[0]) if len(step) else -1
                else:
                    r["dmu_mean_vs_torch"] = r["dmu_max_vs_torch"] = ""
                    r["first_div_step"] = ""
                r["steps_compared"] = n
            all_rows.extend(rows)
            if cli is not None and backend != "torch":
                bssh.stop_server(cli, backend, backend)
    finally:
        if cli is not None:
            bssh.kill_server(cli)
            cli.close()

    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
        wr.writeheader()
        for r in all_rows:
            wr.writerow(r)
    print(f"\nwrote {len(all_rows)} episode rows -> {p}")

    print(f"\n{'backend':12s} {'n':>3s} {'succ':>6s} {'safe':>6s} {'intr':>7s} "
          f"{'minclr':>7s} {'energy':>7s} {'steps':>6s} {'|dmu|':>7s}")
    for b in backends:
        sel = [r for r in all_rows if r["backend"] == b]
        if not sel:
            continue
        f = lambda k: np.mean([float(r[k]) for r in sel if r[k] != ""])  # noqa: E731
        print(f"{b:12s} {len(sel):3d} {f('success'):6.2f} {f('safe_success'):6.2f} "
              f"{f('intrusion_rate'):7.4f} {f('min_clearance_km'):7.3f} "
              f"{f('energy_wh'):7.2f} {f('steps'):6.0f} {f('dmu_mean_vs_torch'):7.5f}")


if __name__ == "__main__":
    main()
