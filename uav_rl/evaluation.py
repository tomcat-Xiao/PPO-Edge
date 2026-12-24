"""Unified evaluation of learned policies and classical baselines."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import torch

from .algorithms.ppo import VARIANTS, load_policy, make_variant_config, predict_action
from .baselines.planners import APFPlanner, AStarPlanner, DWAPlanner, MPCPlanner, RRTStarPlanner
from .config import PROJECT_ROOT
from .env import UAVLocalCorrectionEnv

LEARNED = [
    "hac_ppo",
    "ppo",
    "ppo_shield",
    "ppo_shield_pred",
    "no_shield",
    "no_smooth",
    "no_weather",
    "no_lagrangian",
    "small",
    "no_cvar",
    "no_predictor",
    "no_dr",
]
BASELINES = ["apf", "dwa", "astar", "rrtstar", "mpc"]
ALL_METHODS = ["hac_ppo", "ppo", "ppo_shield", "ppo_shield_pred", "apf", "dwa", "astar", "rrtstar", "mpc"]


def make_planner(name: str, seed: int = 12345):
    if name == "apf":
        return APFPlanner()
    if name == "dwa":
        return DWAPlanner()
    if name == "astar":
        return AStarPlanner()
    if name == "rrtstar":
        return RRTStarPlanner()
    if name == "mpc":
        return MPCPlanner(seed=seed)
    raise ValueError(name)


def scenario_seed_for(seed: int, episode: int, split: str) -> int:
    """Disjoint scenario-seed streams per split.

    test_id: offset 0, validation: 555, OOD: 111/222/333.  The offsets and the
    dedicated evaluation seed ranges in ``scripts/evaluate_all.py`` guarantee
    that validation/test/OOD scenarios never share a scenario seed.
    """
    offset = {
        "test_id": 0,
        "val": 555,
        "ood_lwc": 111,
        "ood_wind": 222,
        "ood_combo": 333,
        "rob": 444,
        "realtime": 777,
    }.get(split, 888)
    return int(seed * 100000 + episode * 7919 + offset)


def run_episode(
    env: UAVLocalCorrectionEnv,
    policy_fn: Callable,
    seed: int,
    episode: int,
    split: str,
    method: str,
    collect_trajectory: bool = False,
) -> Dict[str, Any]:
    obs, info = env.reset(seed=int(seed), scenario_seed=scenario_seed_for(seed, episode, split), split=split)
    done = False
    total_r = 0.0
    action_times: List[float] = []
    t0 = time.perf_counter()
    while not done:
        ta = time.perf_counter()
        action = policy_fn(obs, env)
        action_times.append(time.perf_counter() - ta)
        obs, r, terminated, truncated, info = env.step(action)
        total_r += float(r)
        done = bool(terminated or truncated)
    ep = dict(info.get("episode", {}))
    traj = ep.pop("trajectory", None)
    ep.update(
        {
            "method": method,
            "seed": int(seed),
            "episode": int(episode),
            "return": float(total_r),
            "wall_time_s": float(time.perf_counter() - t0),
            "action_time_mean_ms": float(1000.0 * np.mean(action_times)) if action_times else np.nan,
            "action_time_p95_ms": float(1000.0 * np.percentile(action_times, 95)) if action_times else np.nan,
            "split": split,
            "scenario_summary": json.dumps(env.atm.summary(), sort_keys=True),
        }
    )
    if collect_trajectory:
        ep["trajectory"] = traj
    return ep


def evaluate_baseline(
    method: str,
    cfg: Dict[str, Any],
    seeds: List[int],
    episodes_per_seed: int,
    split: str = "test_id",
    control_dt: Optional[float] = None,
    injected_latency_ms: float = 0.0,
    sensor_noise_scale: float = 1.0,
    wind_scale: float = 1.0,
    collect_trajectory: bool = False,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    env = UAVLocalCorrectionEnv(
        cfg,
        split=split,
        seed=int(seeds[0]),
        use_shield=False,
        control_dt=control_dt,
        injected_latency_ms=injected_latency_ms,
        sensor_noise_scale=sensor_noise_scale,
        wind_scale=wind_scale,
        residual_mode=False,
        domain_randomization=False,
    )
    for seed in seeds:
        planner = make_planner(method, seed=seed)
        for ep in range(episodes_per_seed):
            planner.reset()
            row = run_episode(
                env,
                lambda obs, e, p=planner: p.act(e),
                seed,
                ep,
                split,
                method,
                collect_trajectory=collect_trajectory,
            )
            rows.append(row)
    return rows


def evaluate_learned(
    method: str,
    cfg: Dict[str, Any],
    seeds: List[int],
    episodes_per_seed: int,
    checkpoint_dir: str | os.PathLike,
    split: str = "test_id",
    control_dt: Optional[float] = None,
    injected_latency_ms: float = 0.0,
    sensor_noise_scale: float = 1.0,
    wind_scale: float = 1.0,
    collect_trajectory: bool = False,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    ckpt_dir = Path(checkpoint_dir)
    variant = VARIANTS[method]
    vcfg = make_variant_config(cfg, variant)
    for seed in seeds:
        path = ckpt_dir / f"model_{method}_seed{seed}.pt"
        if not path.exists():
            print(f"[warn] missing checkpoint {path}")
            continue
        model, _ = load_policy(path, device=torch.device("cpu"))
        env = UAVLocalCorrectionEnv(
            vcfg,
            split=split,
            seed=int(seed),
            use_shield=variant.use_shield,
            control_dt=control_dt,
            injected_latency_ms=injected_latency_ms,
            sensor_noise_scale=sensor_noise_scale,
            wind_scale=wind_scale,
            domain_randomization=False,
        )
        for ep in range(episodes_per_seed):
            row = run_episode(
                env,
                lambda obs, e, m=model: predict_action(m, obs, torch.device("cpu"), deterministic=True),
                seed,
                ep,
                split,
                method,
                collect_trajectory=collect_trajectory,
            )
            rows.append(row)
    return rows


def evaluate_method(
    method: str,
    cfg: Dict[str, Any],
    seeds: List[int],
    episodes_per_seed: int,
    checkpoint_dir: str | os.PathLike,
    split: str = "test_id",
    control_dt: Optional[float] = None,
    injected_latency_ms: float = 0.0,
    sensor_noise_scale: float = 1.0,
    wind_scale: float = 1.0,
    collect_trajectory: bool = False,
) -> List[Dict[str, Any]]:
    if method in LEARNED:
        return evaluate_learned(
            method,
            cfg,
            seeds,
            episodes_per_seed,
            checkpoint_dir,
            split=split,
            control_dt=control_dt,
            injected_latency_ms=injected_latency_ms,
            sensor_noise_scale=sensor_noise_scale,
            wind_scale=wind_scale,
            collect_trajectory=collect_trajectory,
        )
    return evaluate_baseline(
        method,
        cfg,
        seeds,
        episodes_per_seed,
        split=split,
        control_dt=control_dt,
        injected_latency_ms=injected_latency_ms,
        sensor_noise_scale=sensor_noise_scale,
        wind_scale=wind_scale,
        collect_trajectory=collect_trajectory,
    )


def evaluate_quantized(
    method: str,
    cfg: Dict[str, Any],
    seeds: List[int],
    episodes_per_seed: int,
    checkpoint_dir: str | os.PathLike,
    split: str = "test_id",
) -> List[Dict[str, Any]]:
    from .algorithms.ppo import quantize_policy

    rows: List[Dict[str, Any]] = []
    ckpt_dir = Path(checkpoint_dir)
    variant = VARIANTS[method]
    vcfg = make_variant_config(cfg, variant)
    for seed in seeds:
        path = ckpt_dir / f"model_{method}_seed{seed}.pt"
        if not path.exists():
            continue
        model, _ = load_policy(path, device=torch.device("cpu"))
        qmodel = quantize_policy(model)
        env = UAVLocalCorrectionEnv(
            vcfg,
            split=split,
            seed=int(seed),
            use_shield=variant.use_shield,
            domain_randomization=False,
        )
        for ep in range(episodes_per_seed):
            row = run_episode(
                env,
                lambda obs, e, m=qmodel: predict_action(m, obs, torch.device("cpu"), deterministic=True),
                seed,
                ep,
                split,
                method + "_int8",
            )
            rows.append(row)
    return rows


def measure_policy_latency(model, n: int = 200, batch: int = 1, threads: int = 1) -> Dict[str, float]:
    import time

    torch.set_num_threads(int(threads))
    weather = torch.randn(batch, 8, 3, 9)
    state = torch.randn(batch, 27)
    model.eval()
    times = []
    with torch.no_grad():
        for _ in range(20):
            model.forward(weather, state)
        for _ in range(n):
            t0 = time.perf_counter()
            model.forward(weather, state)
            times.append((time.perf_counter() - t0) * 1000.0)
    return {
        "batch": int(batch),
        "latency_mean_ms": float(np.mean(times)),
        "latency_p50_ms": float(np.percentile(times, 50)),
        "latency_p95_ms": float(np.percentile(times, 95)),
        "throughput_per_s": float(1000.0 * batch / max(np.mean(times), 1e-9)),
    }
