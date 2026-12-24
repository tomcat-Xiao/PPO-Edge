"""HAC-PPO baseline for the Stage-A seeding pilot (sanity check only).

The paper-1 policy is a *safety* policy: it flies to the mission goal, not to a
seeding release point.  This adapter replays that policy on the Stage-A seeding
scenarios (same atmosphere, passed in as ``scenario=``) and releases the agent
at the point of closest approach to the target cloud -- i.e. "HAC-PPO path +
geometric release".  The dose is then evaluated with the same transport model
as the pilot.

This is deliberately *not* part of the paired pilot comparison: the paper-1
policy was never trained to optimise dose, and the seeding target is outside its
objective.  It exists to document the starting point ("only-safe" baseline) and
to justify why Stage B needs a release-aware policy.

Requires the main Python environment (torch).  Run from the repository root:
    python paper2/hac_seeding_baseline.py --episodes 3
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from uav_rl.algorithms.ppo import load_policy, predict_action  # noqa: E402
from uav_rl.config import load_config  # noqa: E402
from uav_rl.env import UAVLocalCorrectionEnv  # noqa: E402
from uav_rl.seeding import (  # noqa: E402
    TransportParams,
    sample_seeding_scenario,
    simulate_dose,
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "paper2" / "config_pilot.yaml"))
    ap.add_argument("--checkpoint", default=str(ROOT / "outputs" / "checkpoints" / "model_hac_ppo_seed101.pt"))
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--leads", default="240")
    ap.add_argument("--out", default=str(ROOT / "paper2" / "raw" / "hac_baseline.csv"))
    args = ap.parse_args()

    import yaml

    cfg = load_config()
    pcfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    params = TransportParams.from_cfg(pcfg.get("seeding", {}))
    leads = [int(v) for v in args.leads.split(",")]

    device = torch.device("cpu")
    model, ckpt = load_policy(args.checkpoint, device=device)
    print(f"[hac] loaded {args.checkpoint} (variant={ckpt.get('variant')})")

    rows: List[Dict[str, Any]] = []
    seeds = [101, 202, 303, 404, 505][: args.episodes]
    for seed in seeds:
        for lead in leads:
            scn = sample_seeding_scenario(cfg, seed, lead, params)
            env = UAVLocalCorrectionEnv(cfg, split="test_id", seed=int(seed), scenario=scn.atm)
            obs, _ = env.reset(seed=int(seed))
            traj = [env.state.p.copy()]
            done = False
            steps = 0
            while not done and steps < 900:
                action = predict_action(model, obs, device)
                obs, _, term, trunc, _ = env.step(action)
                traj.append(env.state.p.copy())
                done = bool(term or trunc)
                steps += 1
            traj = np.asarray(traj)
            d3 = np.linalg.norm(traj - scn.target.centroid[None, :], axis=1)
            idx = int(np.argmin(d3))
            dose = simulate_dose(
                [scn.atm], scn.target, traj[idx][None, :], np.array([idx * env.control_dt]),
                params, updraft=scn.updraft,
            )
            met = env._episode_metrics()
            row = {
                "method": "hac_ppo_geometric_release",
                "seed": int(seed),
                "lead_level": int(lead),
                "c_norm": float(dose["c_norm"][0]),
                "coverage": float(dose["coverage"][0]),
                "release_index": idx,
                "release_dist_km": float(d3[idx]),
                "env_success": float(met["success"]),
                "env_intrusion_rate": float(met["intrusion_rate"]),
                "env_energy_wh": float(met["energy_wh"]),
                "env_steps": int(steps),
            }
            rows.append(row)
            print(f"[hac] seed={seed} lead={lead} c_norm={row['c_norm']:.4f} "
                  f"dist={row['release_dist_km']:.2f}km success={row['env_success']:.0f} "
                  f"intr={row['env_intrusion_rate']:.3f}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "n": len(rows),
        "c_norm_mean": float(np.mean([r["c_norm"] for r in rows])),
        "env_success_mean": float(np.mean([r["env_success"] for r in rows])),
        "intrusion_mean": float(np.mean([r["env_intrusion_rate"] for r in rows])),
        "note": "sanity check only; the policy does not optimise dose",
        "checkpoint": str(args.checkpoint),
    }
    with open(out.with_suffix(".json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[hac] wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
