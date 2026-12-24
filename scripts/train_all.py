"""Train all learned variants in parallel and write a summary CSV."""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from uav_rl.algorithms.ppo import train_ppo
from uav_rl.config import load_config, PROJECT_ROOT, save_config


def _worker(args):
    variant, seed, total_timesteps, out_dir = args
    os.environ["TORCH_THREADS"] = os.environ.get("TORCH_THREADS", "2")
    cfg = load_config()
    summary = train_ppo(
        cfg,
        variant,
        seed,
        total_timesteps=total_timesteps,
        output_dir=out_dir,
        eval_interval=max(10000, total_timesteps // 6),
        verbose=True,
    )
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["hac_ppo", "ppo", "ppo_shield", "ppo_shield_pred", "no_shield", "no_smooth", "no_weather", "no_lagrangian", "small", "no_cvar", "no_predictor", "no_dr"],
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[101, 202, 303, 404, 505])
    parser.add_argument("--timesteps", type=int, default=150000)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out", type=str, default=str(PROJECT_ROOT / "outputs" / "checkpoints"))
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    save_config(cfg, out_dir / "config_snapshot.yaml")
    tasks = [(m, s, args.timesteps, str(out_dir)) for m in args.methods for s in args.seeds]
    print(f"Launching {len(tasks)} training runs with {args.workers} workers")
    summaries = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futures = {ex.submit(_worker, t): t for t in tasks}
        for fut in as_completed(futures):
            t = futures[fut]
            try:
                s = fut.result()
                summaries.append(s)
                print(f"done {t[0]} seed={t[1]}: wall={s['wall_time_s']:.0f}s success={s['last_success_rate']:.2f} cost={s['last_cost_mean']:.3f}")
            except Exception as e:
                print(f"FAILED {t}: {e}")
    df = pd.DataFrame(summaries)
    path = PROJECT_ROOT / "outputs" / "raw" / "train_summary.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(df.to_string())


if __name__ == "__main__":
    main()
