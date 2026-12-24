"""Collect a calibration set from the pilot observation distribution.

Runs the trained policy in the environment and dumps the three network inputs
(weather 8x3x9, state 27, weather_hist 5x8x3x9) as float32 arrays.

Usage (repo root):
    python paper2/edge/collect_calib.py --max-samples 800
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from uav_rl.algorithms.ppo import load_policy, predict_action  # noqa: E402
from uav_rl.config import load_config  # noqa: E402
from uav_rl.env import UAVLocalCorrectionEnv  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--checkpoint", default="outputs/checkpoints/model_ppo_shield_pred_seed101.pt")
    ap.add_argument("--episodes", type=int, default=6)
    ap.add_argument("--max-samples", type=int, default=800)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--out", default="paper2/raw/edge_calib.npz")
    args = ap.parse_args()

    cfg = load_config(ROOT / args.config)
    model, ckpt = load_policy(ROOT / args.checkpoint, device=torch.device("cpu"))
    print(f"checkpoint: {args.checkpoint}")
    print(f"variant: {ckpt.get('variant')}")
    print(f"predictor: {model.predictor is not None}, extra_dim={model.extra_dim}")

    env = UAVLocalCorrectionEnv(
        cfg, split="train", seed=args.seed,
        use_shield=bool(ckpt.get("variant", {}).get("use_shield", True)),
        domain_randomization=False,
    )

    weather, state, hist, acts, eps, steps = [], [], [], [], [], []
    for ep in range(args.episodes):
        obs, _info = env.reset(seed=args.seed * 1000 + ep)
        done = False
        t = 0
        while not done and len(weather) < args.max_samples:
            action = predict_action(model, obs, torch.device("cpu"), deterministic=True)
            weather.append(np.asarray(obs["weather"], dtype=np.float32))
            state.append(np.asarray(obs["state"], dtype=np.float32))
            hist.append(np.asarray(obs["weather_hist"], dtype=np.float32))
            acts.append(np.asarray(action, dtype=np.float32))
            eps.append(ep)
            steps.append(t)
            obs, _r, term, trunc, _info = env.step(action)
            done = bool(term or trunc)
            t += 1
    w = np.stack(weather)
    s = np.stack(state)
    h = np.stack(hist)
    a = np.stack(acts)
    print(f"collected: weather={w.shape} state={s.shape} hist={h.shape} action={a.shape}")
    print(f"weather range [{w.min():.4f}, {w.max():.4f}]  state range [{s.min():.4f}, {s.max():.4f}]")
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, weather=w, state=s, hist=h, action=a,
                        episode=np.asarray(eps), step=np.asarray(steps))
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
