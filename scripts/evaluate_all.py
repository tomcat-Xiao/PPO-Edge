"""Run all evaluation suites and persist raw per-episode CSV data."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch

from uav_rl.algorithms.networks import count_macs, count_parameters
from uav_rl.algorithms.ppo import VARIANTS, load_policy, quantize_policy
from uav_rl.algorithms.predictor import count_predictor_flops
from uav_rl.config import PROJECT_ROOT, load_config
from uav_rl.evaluation import (
    ALL_METHODS,
    evaluate_method,
    evaluate_quantized,
    measure_policy_latency,
)

RAW = PROJECT_ROOT / "outputs" / "raw"
CKPT = PROJECT_ROOT / "outputs" / "checkpoints"
SEEDS = [101, 202, 303, 404, 505]
MAIN_SEEDS = [101, 202, 303, 404, 505, 606, 707, 808, 909, 1010]
# Dedicated, disjoint seed ranges for OOD and perturbation tests.  Together
# with the split offsets in scenario_seed_for these never coincide with the
# main test scenarios or with the in-training validation stream.
# Learned policies are evaluated with the trained policy seeds (101-505), but the
# scenario streams are made disjoint through per-split offsets in
# scenario_seed_for (validation 555, OOD 111/222/333, robustness 444, realtime 777).
OOD_SEEDS = SEEDS
ROB_SEEDS = SEEDS
RT_SEEDS = SEEDS


def _task(args: Dict[str, Any]) -> List[Dict[str, Any]]:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    torch.set_num_threads(1)
    cfg = load_config()
    method = args["method"]
    rows = evaluate_method(
        method,
        cfg,
        seeds=args.get("seeds", SEEDS),
        episodes_per_seed=args.get("episodes", 10),
        checkpoint_dir=args.get("checkpoint_dir", str(CKPT)),
        split=args.get("split", "test_id"),
        control_dt=args.get("control_dt"),
        injected_latency_ms=args.get("latency_ms", 0.0),
        sensor_noise_scale=args.get("noise", 1.0),
        wind_scale=args.get("wind", 1.0),
        collect_trajectory=args.get("collect_trajectory", False),
    )
    if args.get("axis") is not None:
        for r in rows:
            r["axis"] = args["axis"]
            r["level"] = args.get("level", np.nan)
    return rows


def _run_tasks(tasks: List[Dict[str, Any]], workers: int = 6) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(_task, t): t for t in tasks}
        for fut in as_completed(futures):
            t = futures[fut]
            try:
                r = fut.result()
                rows.extend(r)
                print(f"done {t.get('tag', t['method'])}: {len(r)} episodes")
            except Exception as e:
                print(f"FAILED {t}: {e}")
    return rows


def _save(rows: List[Dict[str, Any]], name: str) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    clean = [{k: v for k, v in r.items() if k != "trajectory"} for r in rows]
    df = pd.DataFrame(clean)
    path = RAW / name
    df.to_csv(path, index=False)
    jpath = path.with_suffix(".json")
    jpath.write_text(json.dumps(clean, indent=1, default=float), encoding="utf-8")
    print(f"saved {path} ({len(df)} rows) and {jpath}")


def stage_main(workers: int = 6, methods=None, append: bool = False):
    methods = list(methods) if methods else list(ALL_METHODS)
    tasks = [{"method": m, "episodes": 10, "seeds": MAIN_SEEDS, "tag": m} for m in methods]
    rows = _run_tasks(tasks, workers)
    if append:
        path = RAW / "main_eval.csv"
        if path.exists():
            rows = pd.read_csv(path).to_dict("records") + rows
    _save(rows, "main_eval.csv")


def _append_rows(rows, filename: str, append: bool):
    if append:
        path = RAW / filename
        if path.exists():
            rows = pd.read_csv(path).to_dict("records") + rows
    _save(rows, filename)


def stage_ablation(workers: int = 6, methods=None, append: bool = False):
    variants = list(methods) if methods else [
        "hac_ppo", "no_shield", "no_smooth", "no_weather", "no_lagrangian", "small",
        "no_cvar", "no_predictor", "no_dr",
    ]
    tasks = [{"method": m, "episodes": 10, "tag": m} for m in variants]
    _append_rows(_run_tasks(tasks, workers), "ablation_eval.csv", append)


def stage_generalization(workers: int = 6, methods=None, append: bool = False):
    methods = list(methods) if methods else ["hac_ppo", "ppo", "ppo_shield", "ppo_shield_pred", "mpc", "astar", "rrtstar"]
    tasks = []
    for split in ["ood_lwc", "ood_wind", "ood_combo"]:
        for m in methods:
            tasks.append({"method": m, "split": split, "episodes": 8, "seeds": OOD_SEEDS, "tag": f"{m}:{split}"})
    _append_rows(_run_tasks(tasks, workers), "generalization_eval.csv", append)


def stage_robustness(workers: int = 6, methods=None, append: bool = False, axis: str = "all"):
    methods = list(methods) if methods else ["hac_ppo", "ppo", "ppo_shield", "mpc"]
    tasks = []
    if axis in ("all", "sensor_noise"):
        for level in [0.0, 0.5, 1.0, 1.5, 2.0]:
            for m in methods:
                tasks.append({"method": m, "noise": level, "episodes": 4, "seeds": ROB_SEEDS, "split": "rob", "axis": "sensor_noise", "level": level, "tag": f"noise{m}:{level}"})
    if axis in ("all", "wind"):
        for level in [0.5, 1.0, 1.5, 2.0]:
            for m in methods:
                tasks.append({"method": m, "wind": level, "episodes": 4, "seeds": ROB_SEEDS, "split": "rob", "axis": "wind", "level": level, "tag": f"wind{m}:{level}"})
    if axis in ("all", "latency"):
        for level in [0.0, 50.0, 100.0, 200.0]:
            for m in methods:
                tasks.append({"method": m, "latency_ms": level, "episodes": 4, "seeds": ROB_SEEDS, "split": "rob", "axis": "latency", "level": level, "tag": f"lat{m}:{level}"})
    _append_rows(_run_tasks(tasks, workers), "robustness_eval.csv", append)


def stage_realtime(workers: int = 6, methods=None, append: bool = False):
    methods = list(methods) if methods else ["hac_ppo", "ppo", "ppo_shield"]
    tasks = []
    for hz in [5.0, 10.0, 20.0]:
        for lat in [0.0, 100.0, 200.0]:
            for m in methods:
                tasks.append(
                    {
                        "method": m,
                        "control_dt": 1.0 / hz,
                        "latency_ms": lat,
                        "episodes": 1,
                        "seeds": RT_SEEDS,
                        "split": "realtime",
                        "tag": f"rt{m}:{hz}Hz:{lat}ms",
                    }
                )
    rows = _run_tasks(tasks, workers)
    for r in rows:
        r["latency_ms"] = float(r.get("injected_latency_ms", 0.0))
        r["control_hz"] = float(r.get("control_hz", 1.0))
    _append_rows(rows, "realtime_eval.csv", append)


def stage_edge(workers: int = 6):
    # Inference latency and model complexity (single-thread CPU, no GPU available).
    rows = []
    for tag, method in [("HAC-PPO FP32", "hac_ppo"), ("HAC-PPO INT8", "hac_ppo_int8"), ("HAC-PPO small", "small")]:
        path = CKPT / f"model_{method.replace('_int8', '')}_seed101.pt"
        if not path.exists():
            continue
        model, ck = load_policy(path, device=torch.device("cpu"))
        pred_params = int(sum(p.numel() for p in model.predictor.parameters())) if getattr(model, "predictor", None) is not None else 0
        if method.endswith("_int8"):
            model = quantize_policy(model)
        for batch in [1, 32]:
            lat = measure_policy_latency(model, n=150, batch=batch, threads=1)
            rows.append(
                {
                    "model": tag,
                    "params": int(
                        (count_parameters(model) if not method.endswith("_int8") else ck.get("parameter_count", np.nan))
                        - pred_params
                    ),
                    "macs": count_macs(model) if not method.endswith("_int8") else ck.get("macs", np.nan),
                    **lat,
                    "latency_estimated_edge_3x_ms": lat["latency_mean_ms"] * 3.0,
                    "note": "measured on host CPU (i9-13900K, 1 thread); edge value is a 3x-slower scaling estimate, not a hardware measurement",
                }
            )
    # Onboard hazard predictor and the combined forecasting + policy pipeline.
    path = CKPT / "model_hac_ppo_seed101.pt"
    if path.exists():
        model, ck = load_policy(path, device=torch.device("cpu"))
        if getattr(model, "predictor", None) is not None:
            p = model.predictor
            pred_params, pred_macs = count_predictor_flops(p, history=int(load_config()["rl"].get("predictor_history", 5)))
            hist = torch.randn(1, 5, 8, 3, 9)
            weather = torch.randn(1, 8, 3, 9)
            state = torch.randn(1, 27)
            p.eval()
            with torch.no_grad():
                for _ in range(20):
                    p(hist)
                times = []
                for _ in range(150):
                    t0 = time.perf_counter()
                    p(hist)
                    times.append((time.perf_counter() - t0) * 1000.0)
            rows.append(
                {
                    "model": "Hazard predictor (GRU)",
                    "params": pred_params,
                    "macs": pred_macs,
                    "batch": 1,
                    "latency_mean_ms": float(np.mean(times)),
                    "latency_p50_ms": float(np.percentile(times, 50)),
                    "latency_p95_ms": float(np.percentile(times, 95)),
                    "throughput_per_s": float(1000.0 / max(np.mean(times), 1e-9)),
                    "latency_estimated_edge_3x_ms": float(np.mean(times)) * 3.0,
                    "note": "measured on host CPU (i9-13900K, 1 thread); edge value is a 3x-slower scaling estimate, not a hardware measurement",
                }
            )
            with torch.no_grad():
                for _ in range(20):
                    model.forward(weather, state, extra=p(hist))
                times = []
                for _ in range(150):
                    t0 = time.perf_counter()
                    model.forward(weather, state, extra=p(hist))
                    times.append((time.perf_counter() - t0) * 1000.0)
            rows.append(
                {
                    "model": "HAC-PPO total (forecast + policy)",
                    "params": count_parameters(model),
                    "macs": int(count_macs(model)) + pred_macs,
                    "batch": 1,
                    "latency_mean_ms": float(np.mean(times)),
                    "latency_p50_ms": float(np.percentile(times, 50)),
                    "latency_p95_ms": float(np.percentile(times, 95)),
                    "throughput_per_s": float(1000.0 / max(np.mean(times), 1e-9)),
                    "latency_estimated_edge_3x_ms": float(np.mean(times)) * 3.0,
                    "note": "measured on host CPU (i9-13900K, 1 thread); edge value is a 3x-slower scaling estimate, not a hardware measurement",
                }
            )
    pd.DataFrame(rows).to_csv(RAW / "edge_latency.csv", index=False)

    # Closed-loop FP32 / INT8 / small.
    cfg = load_config()
    tasks = []
    for m in ["hac_ppo", "ppo", "small"]:
        tasks.append({"method": m, "episodes": 5, "tag": f"edge{m}"})
    _save(_run_tasks(tasks, workers), "edge_closed_loop_fp32.csv")

    qrows = []
    for seed in SEEDS:
        qrows.extend(
            evaluate_quantized(
                "hac_ppo",
                cfg,
                seeds=[seed],
                episodes_per_seed=5,
                checkpoint_dir=CKPT,
            )
        )
    _save(qrows, "edge_closed_loop_int8.csv")


def stage_trajectories():
    cfg = load_config()
    out = {}
    for m in ["hac_ppo", "ppo", "mpc", "astar"]:
        rows = evaluate_method(
            m,
            cfg,
            seeds=[101],
            episodes_per_seed=1,
            checkpoint_dir=CKPT,
            split="test_id",
            collect_trajectory=True,
        )
        if rows and "trajectory" in rows[0]:
            out[m] = np.asarray(rows[0]["trajectory"], dtype=np.float64)
    np.savez(RAW / "representative_trajectories.npz", **out)
    meta = {
        "seed": 101,
        "episode": 0,
        "split": "test_id",
        "scenario_seed": int(101 * 100000 + 0 + 0),
    }
    (RAW / "representative_trajectories.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("saved representative trajectories")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stages", nargs="+", default=["main", "ablation", "generalization", "robustness", "realtime", "edge", "trajectories"])
    parser.add_argument("--methods", nargs="+", default=None)
    parser.add_argument("--axis", type=str, default="all")
    parser.add_argument("--append", action="store_true")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    for stage in args.stages:
        t0 = time.time()
        print(f"=== stage {stage} ===")
        if stage == "robustness":
            stage_robustness(args.workers, args.methods, args.append, args.axis)
        elif stage in ("main", "ablation", "generalization", "realtime"):
            globals()[f"stage_{stage}"](args.workers, args.methods, args.append)
        elif stage == "trajectories":
            stage_trajectories()
        else:
            globals()[f"stage_{stage}"](args.workers)
        print(f"=== stage {stage} done in {time.time()-t0:.0f}s ===")


if __name__ == "__main__":
    main()
