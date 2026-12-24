"""Stage-A pilot: value of transport-aware release scheduling vs wind error.

Runs the geomatric, overhead and sampling-MPC release policies on paired
seeding scenarios, sweeps the wind-forecast error level, and writes

    paper2/raw/pilot_episodes.csv     one row per episode (raw, recomputable)
    paper2/raw/pilot_summary.json     aggregates, bootstrap CIs, VoI
    paper2/raw/pilot_runtime.json     wall-clock timing
    paper2/figures/voi_pilot.png      value-of-information curve

Usage (from the repository root):
    paper2/.venv/Scripts/python.exe paper2/run_pilot.py --smoke
    paper2/.venv/Scripts/python.exe paper2/run_pilot.py
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from uav_rl.config import load_config  # noqa: E402
from uav_rl.seeding import (  # noqa: E402
    METHODS,
    SeedingScenario,
    TransportParams,
    run_seeding_episode,
    sample_seeding_scenario,
)

RAW_FIELDS = [
    "method", "sigma", "lead_level", "lead_s", "seed", "episode", "scenario_uid",
    "c_norm", "coverage", "dose_eff_g", "deposition_efficiency", "success",
    "release_time_s", "release_x_km", "release_y_km", "release_z_km",
    "arrival_time_s", "intrusion_rate", "min_clearance_km", "energy_wh",
    "route_duration_s", "plan_ms", "eval_ms",
    "wind_ref", "wind_dir_deg", "shear_amp", "shear_exp", "gust_rms",
    "target_x", "target_y", "target_z", "target_cells", "scenario_id",
]


def bootstrap_ci(values: np.ndarray, n_boot: int, rng: np.random.Generator, alpha: float = 0.05) -> Tuple[float, float]:
    if len(values) == 0:
        return float("nan"), float("nan")
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    return float(np.percentile(means, 100 * alpha / 2)), float(np.percentile(means, 100 * (1 - alpha / 2)))


def paired_delta(
    rows: Sequence[Dict[str, Any]],
    method_a: str,
    method_b: str,
    sigma: float,
    n_boot: int,
    rng: np.random.Generator,
) -> Tuple[float, float, float]:
    """Paired difference a - b on common scenarios (same seed and episode)."""
    key = lambda r: (int(r["seed"]), int(r["episode"]))
    a = {key(r): float(r["c_norm"]) for r in rows if r["method"] == method_a and abs(r["sigma"] - sigma) < 1e-9}
    b = {key(r): float(r["c_norm"]) for r in rows if r["method"] == method_b and abs(r["sigma"] - sigma) < 1e-9}
    common = sorted(set(a) & set(b))
    if not common:
        return float("nan"), float("nan"), float("nan")
    diff = np.array([a[k] - b[k] for k in common])
    lo, hi = bootstrap_ci(diff, n_boot, rng)
    return float(diff.mean()), lo, hi


def summarise(rows: List[Dict[str, Any]], n_boot: int, rng: np.random.Generator) -> Dict[str, Any]:
    out: Dict[str, Any] = {"per_method_sigma": [], "voi": [], "by_lead": [], "by_shear": []}
    methods = sorted({r["method"] for r in rows})
    sigmas = sorted({round(float(r["sigma"]), 3) for r in rows})

    # Oracle release time per scenario (from the perfect-wind MPC).
    opt_t = {
        (int(r["seed"]), int(r["episode"])): float(r["release_time_s"])
        for r in rows
        if r["method"] == "mpc_perfect"
    }
    shear_values = sorted({float(r["shear_amp"]) for r in rows})
    shear_median = float(np.median(shear_values)) if shear_values else 0.0

    for method in methods:
        for sigma in sigmas:
            sel = [r for r in rows if r["method"] == method and abs(float(r["sigma"]) - sigma) < 1e-9]
            if not sel:
                continue
            c = np.array([float(r["c_norm"]) for r in sel])
            lo, hi = bootstrap_ci(c, n_boot, rng)
            timing = [
                abs(float(r["release_time_s"]) - opt_t[(int(r["seed"]), int(r["episode"]))])
                for r in sel
                if (int(r["seed"]), int(r["episode"])) in opt_t
            ]
            out["per_method_sigma"].append(
                {
                    "method": method,
                    "sigma": sigma,
                    "n": len(sel),
                    "c_norm_mean": float(c.mean()),
                    "c_norm_sd": float(c.std(ddof=1)) if len(c) > 1 else 0.0,
                    "c_norm_ci_lo": lo,
                    "c_norm_ci_hi": hi,
                    "coverage_mean": float(np.mean([float(r["coverage"]) for r in sel])),
                    "success_mean": float(np.mean([float(r["success"]) for r in sel])),
                    "intrusion_mean": float(np.mean([float(r["intrusion_rate"]) for r in sel])),
                    "min_clearance_mean_km": float(np.mean([float(r["min_clearance_km"]) for r in sel])),
                    "energy_mean_wh": float(np.mean([float(r["energy_wh"]) for r in sel])),
                    "route_duration_mean_s": float(np.mean([float(r["route_duration_s"]) for r in sel])),
                    "timing_error_mean_s": float(np.mean(timing)) if timing else float("nan"),
                    "timing_error_median_s": float(np.median(timing)) if timing else float("nan"),
                    "plan_ms_mean": float(np.mean([float(r["plan_ms"]) for r in sel])),
                    "eval_ms_mean": float(np.mean([float(r["eval_ms"]) for r in sel])),
                }
            )
    comparisons = [
        ("mpc_perfect", "geo_nearest"),
        ("mpc_forecast", "geo_nearest"),
        ("mpc_forecast", "upwind_rule"),
        ("mpc_perfect", "upwind_rule"),
        ("mpc_forecast", "mpc_perfect"),
    ]
    for sigma in sigmas:
        for a, b in comparisons:
            if a not in methods or b not in methods:
                continue
            d, lo, hi = paired_delta(rows, a, b, sigma, n_boot, rng)
            out["voi"].append(
                {"sigma": sigma, "comparison": f"{a}-{b}", "delta_mean": d, "ci_lo": lo, "ci_hi": hi}
            )
    for lead in sorted({int(r["lead_level"]) for r in rows}):
        for method in methods:
            sel = [r for r in rows if r["method"] == method and int(r["lead_level"]) == lead]
            if not sel:
                continue
            c = np.array([float(r["c_norm"]) for r in sel])
            out["by_lead"].append(
                {
                    "lead_level": lead,
                    "method": method,
                    "n": len(sel),
                    "c_norm_mean": float(c.mean()),
                    "c_norm_sd": float(c.std(ddof=1)) if len(c) > 1 else 0.0,
                }
            )
    # Shear stratification (low / high, split at the median ambient shear).
    for label, keep in (("low_shear", lambda s: s <= shear_median), ("high_shear", lambda s: s > shear_median)):
        for method in methods:
            sel = [r for r in rows if r["method"] == method and keep(float(r["shear_amp"]))]
            if not sel:
                continue
            c = np.array([float(r["c_norm"]) for r in sel])
            out["by_shear"].append(
                {
                    "bin": label,
                    "shear_split": shear_median,
                    "method": method,
                    "n": len(sel),
                    "c_norm_mean": float(c.mean()),
                }
            )
    return out


def plot_voi(summary: Dict[str, Any], path: Path, methods: Sequence[str]) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover - optional dependency
        print(f"[warn] matplotlib unavailable ({exc}); skipping figure")
        return False

    labels = {
        "geo_nearest": "geometric nearest",
        "overhead": "overhead (in-cloud)",
        "upwind_rule": "analytic upwind rule",
        "mpc_perfect": "MPC (perfect wind)",
        "mpc_forecast": "MPC (forecast wind)",
        "analytic_trigger": "analytic trigger",
    }
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
    ax = axes[0]
    for method in methods:
        pts = [p for p in summary["per_method_sigma"] if p["method"] == method]
        if not pts:
            continue
        x = [p["sigma"] for p in pts]
        y = [p["c_norm_mean"] for p in pts]
        lo = [p["c_norm_mean"] - p["c_norm_ci_lo"] for p in pts]
        hi = [p["c_norm_ci_hi"] - p["c_norm_mean"] for p in pts]
        ax.errorbar(x, y, yerr=[lo, hi], marker="o", capsize=4, label=labels.get(method, method))
    ax.set_xlabel("wind-forecast error level $\\sigma$")
    ax.set_ylabel("receptor dose $c_{norm}$ (mean, bootstrap 95% CI)")
    ax.set_title("(a) receptor dose vs forecast error")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1]
    for comp, style in [
        ("mpc_forecast-geo_nearest", "-"),
        ("mpc_forecast-upwind_rule", "--"),
        ("mpc_forecast-mpc_perfect", ":"),
    ]:
        pts = [p for p in summary["voi"] if p["comparison"] == comp]
        if not pts:
            continue
        x = [p["sigma"] for p in pts]
        y = [p["delta_mean"] for p in pts]
        lo = [p["delta_mean"] - p["ci_lo"] for p in pts]
        hi = [p["ci_hi"] - p["delta_mean"] for p in pts]
        ax.errorbar(x, y, yerr=[lo, hi], marker="s", capsize=4, linestyle=style, label=comp)
    ax.axhline(0.0, color="k", linewidth=0.8)
    ax.set_xlabel("wind-forecast error level $\\sigma$")
    ax.set_ylabel("paired difference in $c_{norm}$")
    ax.set_title("(b) value of transport awareness / forecast information")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "paper2" / "config_pilot.yaml"))
    ap.add_argument("--out", default=str(ROOT / "paper2"))
    ap.add_argument("--smoke", action="store_true", help="1 seed x 4 episodes, for wiring checks")
    args = ap.parse_args()

    import yaml

    base_cfg = load_config()  # paper-1 physics (read-only)
    with open(args.config, "r", encoding="utf-8") as f:
        pcfg = yaml.safe_load(f)
    params = TransportParams.from_cfg(pcfg.get("seeding", {}))
    pilot = pcfg.get("pilot", {})

    out_dir = Path(args.out)
    raw_dir = out_dir / "raw"
    fig_dir = out_dir / "figures"
    raw_dir.mkdir(parents=True, exist_ok=True)

    methods = list(pilot.get("methods", ["geo_nearest", "overhead", "mpc_perfect", "mpc_forecast"]))
    seeds = list(pilot.get("seeds", [101, 202, 303, 404, 505]))
    episodes = int(pilot.get("episodes_per_seed", 20))
    leads = [int(v) for v in pilot.get("lead_levels", [60, 120, 240, 480])]
    sigmas = [float(v) for v in pilot.get("sigma_levels", [0.0, 0.2, 0.4])]
    n_boot = int(pilot.get("bootstrap", 2000))
    boot_seed = int(pilot.get("bootstrap_seed", 20261223))

    if args.smoke:
        seeds = seeds[:1]
        episodes = len(leads)
        sigmas = sigmas[:3]

    for m in methods:
        if m not in METHODS:
            raise SystemExit(f"unknown method {m}; choose from {METHODS}")

    t_start = time.perf_counter()
    # Build one scenario per (seed, episode).  Each episode is an independent
    # scenario; the lead level is balanced over the four requested values.
    scenarios: Dict[Tuple[int, int], SeedingScenario] = {}
    t_build = time.perf_counter()
    for seed in seeds:
        for ep in range(episodes):
            lead = leads[ep % len(leads)]
            scenarios[(int(seed), int(ep))] = sample_seeding_scenario(
                base_cfg, seed, lead, params, scenario_index=ep
            )
    build_s = time.perf_counter() - t_build
    print(f"[pilot] built {len(scenarios)} scenarios in {build_s:.1f}s")

    rows: List[Dict[str, Any]] = []
    csv_path = raw_dir / "pilot_episodes.csv"
    t_loop = time.perf_counter()
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RAW_FIELDS)
        writer.writeheader()
        for sigma in sigmas:
            for method in methods:
                for seed in seeds:
                    for ep in range(episodes):
                        scn = scenarios[(int(seed), int(ep))]
                        row = run_seeding_episode(scn, method, params, sigma, base_cfg, scn.uid)
                        rows.append(row)
                        writer.writerow({k: row[k] for k in RAW_FIELDS})
                        f.flush()
                sel = [r for r in rows if r["method"] == method and abs(r["sigma"] - sigma) < 1e-9]
                if sel:
                    print(
                        f"[pilot] sigma={sigma:.1f} {method:14s} "
                        f"c_norm={np.mean([r['c_norm'] for r in sel]):.3f} "
                        f"cov={np.mean([r['coverage'] for r in sel]):.3f} "
                        f"succ={np.mean([r['success'] for r in sel]):.3f} "
                        f"intr={np.mean([r['intrusion_rate'] for r in sel]):.3f}"
                    )
    loop_s = time.perf_counter() - t_loop
    total_s = time.perf_counter() - t_start

    rng = np.random.default_rng(boot_seed)
    summary = summarise(rows, n_boot, rng)
    summary["meta"] = {
        "n_episodes": len(rows),
        "seeds": seeds,
        "episodes_per_seed": episodes,
        "lead_levels": leads,
        "sigma_levels": sigmas,
        "methods": methods,
        "transport_params": params.__dict__,
        "transport_params_note": "K_h/K_z/w_s/eta are model parameters; absolute values are not calibrated to observations in Stage A.",
    }
    with open(raw_dir / "pilot_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    seen_fail = set()
    failures = []
    s_max = max(sigmas)
    for r in sorted(rows, key=lambda x: float(x["c_norm"])):
        if r["method"] != "mpc_forecast" or abs(float(r["sigma"]) - s_max) > 1e-9:
            continue
        if float(r["c_norm"]) >= 0.30 * params.eta:
            continue
        key = (int(r["seed"]), int(r["lead_level"]))
        if key in seen_fail:
            continue
        seen_fail.add(key)
        failures.append(r)
    with open(raw_dir / "pilot_failure_cases.json", "w", encoding="utf-8") as f:
        json.dump(failures, f, indent=2, ensure_ascii=False)

    runtime = {
        "total_wall_s": total_s,
        "scenario_build_s": build_s,
        "episode_loop_s": loop_s,
        "n_episodes": len(rows),
        "mean_episode_s": loop_s / max(len(rows), 1),
        "mode": "smoke" if args.smoke else "pilot",
    }
    with open(raw_dir / "pilot_runtime.json", "w", encoding="utf-8") as f:
        json.dump(runtime, f, indent=2)

    plot_voi(summary, fig_dir / "voi_pilot.png", methods)
    print(f"[pilot] {len(rows)} episodes in {total_s:.1f}s  ->  {raw_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
