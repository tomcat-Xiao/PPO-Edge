"""Stage-B pilot: closed-loop, risk-sensitive AgI release scheduling.

Compares, on paired seeding scenarios and two wind-forecast error levels,

    geo_nearest        geometric closest-approach release (no transport model)
    mpc_mean_open      ensemble-mean MPC, one forecast, no update   (Stage-A)
    mpc_cvar_open      CVaR_0.2 MPC, one forecast, no update
    mpc_mean_closed    ensemble-mean MPC re-planned every 60 s with the
                       bias-corrected wind estimate
    mpc_cvar_closed    CVaR_0.2 MPC re-planned every 60 s
    mpc_perfect        ensemble-mean MPC on the true wind (upper bound)

Writes

    paper2/raw/closedloop_episodes.csv
    paper2/raw/closedloop_summary.json
    paper2/raw/closedloop_runtime.json
    paper2/figures/closedloop_pilot.png

Usage (from the repository root):
    paper2/.venv/Scripts/python.exe paper2/run_closedloop.py --smoke
    paper2/.venv/Scripts/python.exe paper2/run_closedloop.py
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "paper2"))

from uav_rl.config import load_config  # noqa: E402
from uav_rl.seeding import (  # noqa: E402
    CL_METHODS,
    ClosedLoopParams,
    TransportParams,
    run_closedloop_episode,
    sample_seeding_scenario,
)

from run_pilot import bootstrap_ci, paired_delta, summarise  # noqa: E402

RAW_FIELDS = [
    "method", "sigma", "lead_level", "lead_s", "seed", "episode", "scenario_uid",
    "c_norm", "coverage", "deposition_efficiency", "success",
    "release_time_s", "release_x_km", "release_y_km", "release_z_km",
    "intrusion_rate", "min_clearance_km", "energy_wh", "route_duration_s",
    "n_plans", "n_updates", "plan_ms_total", "latency_ms",
    "bias_speed_err", "bias_dir_err_deg",
    "wind_ref", "wind_dir_deg", "shear_amp", "shear_exp", "gust_rms",
    "target_x", "target_y", "target_z", "target_cells", "scenario_id",
]

LABEL = {
    "geo_nearest": "几何最近点",
    "mpc_mean_open": "均值 MPC（开环预报）",
    "mpc_cvar_open": "CVaR MPC（开环预报）",
    "mpc_mean_closed": "均值 MPC（60 s 闭环）",
    "mpc_cvar_closed": "CVaR MPC（60 s 闭环）",
    "mpc_perfect": "MPC（完美风场，上界）",
}

LABEL_EN = {
    "geo_nearest": "geometric nearest",
    "mpc_mean_open": "mean MPC (open loop)",
    "mpc_cvar_open": "CVaR MPC (open loop)",
    "mpc_mean_closed": "mean MPC (60 s closed loop)",
    "mpc_cvar_closed": "CVaR MPC (60 s closed loop)",
    "mpc_perfect": "MPC (perfect wind)",
}

KEY = lambda r: (int(float(r["seed"])), int(float(r["episode"])))


def paired_values(
    rows: Sequence[Dict[str, Any]], method: str, sigma: float, field: str = "c_norm"
) -> Dict[Tuple[int, int], float]:
    return {
        KEY(r): float(r[field])
        for r in rows
        if r["method"] == method and abs(float(r["sigma"]) - sigma) < 1e-9
    }


def paired_diff(
    rows: Sequence[Dict[str, Any]], a: str, b: str, sigma: float, field: str = "c_norm"
) -> np.ndarray:
    pa = paired_values(rows, a, sigma, field)
    pb = paired_values(rows, b, sigma, field)
    common = sorted(set(pa) & set(pb))
    return np.array([pa[k] - pb[k] for k in common])


def ratio_ci(num: np.ndarray, den: np.ndarray, n_boot: int, rng: np.random.Generator) -> Dict[str, float]:
    """Bootstrap CI of mean(num)/mean(den) over the same paired scenarios."""
    n = min(len(num), len(den))
    num, den = num[:n], den[:n]
    idx = rng.integers(0, n, size=(n_boot, n))
    nums = num[idx].mean(axis=1)
    dens = den[idx].mean(axis=1)
    ok = np.abs(dens) > 1e-9
    r = nums[ok] / dens[ok]
    return {
        "ratio": float(nums.mean() / dens.mean()),
        "ci_lo": float(np.percentile(r, 2.5)),
        "ci_hi": float(np.percentile(r, 97.5)),
        "n": int(n),
    }


def recovery_block(
    rows: List[Dict[str, Any]], sigmas: Sequence[float], n_boot: int, rng: np.random.Generator
) -> Dict[str, Any]:
    """How much of the perfect-wind advantage the closed-loop policies recover."""
    out: Dict[str, Any] = {"per_sigma": []}
    for sigma in sigmas:
        d_perfect_geo = paired_diff(rows, "mpc_perfect", "geo_nearest", sigma)
        d_closed_geo = paired_diff(rows, "mpc_cvar_closed", "geo_nearest", sigma)
        d_closedmean_geo = paired_diff(rows, "mpc_mean_closed", "geo_nearest", sigma)
        d_closedopen = paired_diff(rows, "mpc_cvar_closed", "mpc_cvar_open", sigma)
        d_closedopen_mean = paired_diff(rows, "mpc_mean_closed", "mpc_mean_open", sigma)
        d_gap = paired_diff(rows, "mpc_perfect", "mpc_mean_open", sigma)
        d_cvar_vs_mean = paired_diff(rows, "mpc_cvar_closed", "mpc_mean_closed", sigma)
        succ_closed = paired_diff(rows, "mpc_cvar_closed", "mpc_mean_open", sigma, "success")
        succ_cvar_mean = paired_diff(rows, "mpc_cvar_closed", "mpc_mean_closed", sigma, "success")
        back_closed = paired_diff(rows, "mpc_cvar_closed", "mpc_perfect", sigma)
        entry = {
            "sigma": float(sigma),
            "perfect_vs_geo": float(d_perfect_geo.mean()),
            "closed_cvar_vs_geo": float(d_closed_geo.mean()),
            "closed_mean_vs_geo": float(d_closedmean_geo.mean()),
            "recovery_vs_geo": ratio_ci(d_closed_geo, d_perfect_geo, n_boot, rng),
            "recovery_vs_geo_mean_closed": ratio_ci(d_closedmean_geo, d_perfect_geo, n_boot, rng),
            "gap_perfect_vs_open_mean": float(d_gap.mean()),
            "recovery_of_forecast_gap": ratio_ci(
                paired_diff(rows, "mpc_cvar_closed", "mpc_mean_open", sigma), d_gap, n_boot, rng
            ),
            "closed_cvar_vs_open_cvar": {
                "delta": float(d_closedopen.mean()),
                "ci_lo": float(bootstrap_ci(d_closedopen, n_boot, rng)[0]),
                "ci_hi": float(bootstrap_ci(d_closedopen, n_boot, rng)[1]),
            },
            "closed_mean_vs_open_mean": {
                "delta": float(d_closedopen_mean.mean()),
                "ci_lo": float(bootstrap_ci(d_closedopen_mean, n_boot, rng)[0]),
                "ci_hi": float(bootstrap_ci(d_closedopen_mean, n_boot, rng)[1]),
            },
            "cvar_vs_mean_closed": {
                "delta": float(d_cvar_vs_mean.mean()),
                "ci_lo": float(bootstrap_ci(d_cvar_vs_mean, n_boot, rng)[0]),
                "ci_hi": float(bootstrap_ci(d_cvar_vs_mean, n_boot, rng)[1]),
            },
            "success_closed_vs_open_mean": {
                "delta": float(succ_closed.mean()),
                "ci_lo": float(bootstrap_ci(succ_closed, n_boot, rng)[0]),
                "ci_hi": float(bootstrap_ci(succ_closed, n_boot, rng)[1]),
            },
            "success_cvar_vs_mean_closed": {
                "delta": float(succ_cvar_mean.mean()),
                "ci_lo": float(bootstrap_ci(succ_cvar_mean, n_boot, rng)[0]),
                "ci_hi": float(bootstrap_ci(succ_cvar_mean, n_boot, rng)[1]),
            },
            "closed_cvar_vs_perfect": {
                "delta": float(back_closed.mean()),
                "ci_lo": float(bootstrap_ci(back_closed, n_boot, rng)[0]),
                "ci_hi": float(bootstrap_ci(back_closed, n_boot, rng)[1]),
            },
        }
        out["per_sigma"].append(entry)
    return out


def plot_closedloop(
    summary: Dict[str, Any], path: Path, methods: Sequence[str], sigmas: Sequence[float]
) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover
        print(f"[warn] matplotlib unavailable ({exc}); skipping figure")
        return False

    per = {(p["method"], round(p["sigma"], 3)): p for p in summary["per_method_sigma"]}
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.2))

    ax = axes[0]
    for m in methods:
        xs, ys, lo, hi = [], [], [], []
        for s in sigmas:
            p = per.get((m, round(s, 3)))
            if not p:
                continue
            xs.append(s)
            ys.append(p["c_norm_mean"])
            lo.append(p["c_norm_mean"] - p["c_norm_ci_lo"])
            hi.append(p["c_norm_ci_hi"] - p["c_norm_mean"])
        if xs:
            ax.errorbar(xs, ys, yerr=[lo, hi], marker="o", capsize=4, label=LABEL_EN.get(m, m))
    ax.set_xlabel("wind-forecast error level $\\sigma$")
    ax.set_ylabel("receptor dose $c_{norm}$")
    ax.set_title("(a) receptor dose vs forecast error")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)

    ax = axes[1]
    s_last = max(sigmas)
    entries = summary["recovery"]["per_sigma"]
    rec = [e for e in entries if abs(e["sigma"] - s_last) < 1e-9][0]
    names, vals, los, his = [], [], [], []
    for m in ("mpc_mean_open", "mpc_cvar_open", "mpc_mean_closed", "mpc_cvar_closed", "mpc_perfect"):
        d = paired_diff(summary["_rows"], m, "geo_nearest", s_last)
        lo_, hi_ = bootstrap_ci(d, 2000, np.random.default_rng(7))
        names.append(LABEL_EN.get(m, m))
        vals.append(float(d.mean()))
        los.append(float(d.mean() - lo_))
        his.append(float(hi_ - d.mean()))
    ax.bar(range(len(names)), vals, yerr=[los, his], capsize=4)
    ax.axhline(0.5 * rec["perfect_vs_geo"], color="k", linestyle="--", linewidth=1.0,
               label="50 % of perfect-wind advantage")
    ax.legend(fontsize=7, loc="upper left")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=20, ha="right", fontsize=7)
    ax.set_ylabel("paired $\\Delta c_{norm}$ vs geometric baseline")
    ax.set_title(f"(b) advantage over geometry, $\\sigma$={s_last:.1f}")
    ax.grid(alpha=0.3, axis="y")

    ax = axes[2]
    width = 0.8 / max(len(methods), 1)
    for i, m in enumerate(methods):
        ys = [per.get((m, round(s, 3)), {}).get("success_mean", np.nan) for s in sigmas]
        ax.bar(np.arange(len(sigmas)) + i * width, ys, width=width, label=LABEL_EN.get(m, m))
    ax.set_xticks(np.arange(len(sigmas)) + 0.4 - width)
    ax.set_xticklabels([f"$\\sigma$={s:.1f}" for s in sigmas])
    ax.set_ylabel("success rate ($c_{norm}\\geq 0.25\\eta$)")
    ax.set_ylim(0.0, 1.05)
    ax.set_title("(c) mission success")
    ax.grid(alpha=0.3, axis="y")

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return True


def _run_block(task: Tuple[float, str, int, int, Tuple[int, ...], str]) -> List[Dict[str, Any]]:
    """Run one (sigma, method, seed) block; used by the process pool."""
    sigma, method, seed, episodes, leads, cfg_path = task
    base_cfg = load_config()
    import yaml

    with open(cfg_path, "r", encoding="utf-8") as fh:
        pcfg = yaml.safe_load(fh)
    params = TransportParams.from_cfg(pcfg.get("seeding", {}))
    clp = ClosedLoopParams.from_cfg(pcfg.get("closedloop", {}))
    rows: List[Dict[str, Any]] = []
    for ep in range(int(episodes)):
        scn = sample_seeding_scenario(base_cfg, int(seed), leads[ep % len(leads)], params, scenario_index=ep)
        rows.append(
            run_closedloop_episode(scn, method, params, float(sigma), base_cfg, scn.uid, clp)
        )
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "paper2" / "config_pilot.yaml"))
    ap.add_argument("--out", default=str(ROOT / "paper2"))
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--serial", action="store_true", help="run in-process (debugging)")
    ap.add_argument("--smoke", action="store_true", help="1 seed x 4 episodes, for wiring checks")
    args = ap.parse_args()

    import yaml

    base_cfg = load_config()
    with open(args.config, "r", encoding="utf-8") as fh:
        pcfg = yaml.safe_load(fh)
    params = TransportParams.from_cfg(pcfg.get("seeding", {}))
    clp = ClosedLoopParams.from_cfg(pcfg.get("closedloop", {}))
    pilot = pcfg.get("pilot_closedloop", {})

    out_dir = Path(args.out)
    raw_dir = out_dir / "raw"
    fig_dir = out_dir / "figures"
    raw_dir.mkdir(parents=True, exist_ok=True)

    methods = list(pilot.get("methods", list(CL_METHODS)))
    seeds = [int(v) for v in pilot.get("seeds", [101, 202, 303, 404, 505])]
    episodes = int(pilot.get("episodes_per_seed", 20))
    leads = [int(v) for v in pilot.get("lead_levels", [60, 120, 240, 480])]
    sigmas = [float(v) for v in pilot.get("sigma_levels", [0.2, 0.4])]
    n_boot = int(pilot.get("bootstrap", 2000))
    boot_seed = int(pilot.get("bootstrap_seed", 20261223))

    if args.smoke:
        seeds = seeds[:1]
        episodes = len(leads)

    for m in methods:
        if m not in CL_METHODS:
            raise SystemExit(f"unknown method {m}; choose from {CL_METHODS}")

    tasks = [
        (sigma, method, seed, episodes, tuple(leads), str(Path(args.config).resolve()))
        for sigma in sigmas
        for method in methods
        for seed in seeds
    ]
    print(f"[closedloop] {len(tasks)} blocks x {episodes} episodes, workers={0 if args.serial else args.workers}")

    t_start = time.perf_counter()
    rows: List[Dict[str, Any]] = []
    if args.serial:
        for task in tasks:
            rows.extend(_run_block(task))
    else:
        from concurrent.futures import ProcessPoolExecutor, as_completed

        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(_run_block, t): t for t in tasks}
            done = 0
            for fut in as_completed(futures):
                block = fut.result()
                rows.extend(block)
                done += 1
                sel = block
                print(
                    f"[closedloop] block {done}/{len(tasks)} sigma={sel[0]['sigma']:.1f} "
                    f"{sel[0]['method']:15s} seed={sel[0]['seed']} "
                    f"c_norm={np.mean([r['c_norm'] for r in sel]):.4f} "
                    f"succ={np.mean([r['success'] for r in sel]):.3f} "
                    f"({time.perf_counter() - t_start:.0f}s elapsed)"
                )
    total_s = time.perf_counter() - t_start

    order = {m: i for i, m in enumerate(methods)}
    rows.sort(key=lambda r: (float(r["sigma"]), order[r["method"]], int(r["seed"]), int(r["episode"])))
    with open(raw_dir / "closedloop_episodes.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=RAW_FIELDS)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r[k] for k in RAW_FIELDS})

    for sigma in sigmas:
        for method in methods:
            sel = [r for r in rows if r["method"] == method and abs(r["sigma"] - sigma) < 1e-9]
            if not sel:
                continue
            print(
                f"[closedloop] sigma={sigma:.1f} {method:15s} "
                f"c_norm={np.mean([r['c_norm'] for r in sel]):.4f} "
                f"succ={np.mean([r['success'] for r in sel]):.3f} "
                f"lat={np.mean([r['latency_ms'] for r in sel]):7.1f}ms "
                f"plans={np.mean([r['n_plans'] for r in sel]):.1f}"
            )

    rng = np.random.default_rng(boot_seed)
    summary = summarise(rows, n_boot, rng)
    summary["recovery"] = recovery_block(rows, sigmas, n_boot, rng)
    summary["meta"] = {
        "n_episodes": len(rows),
        "seeds": seeds,
        "episodes_per_seed": episodes,
        "lead_levels": leads,
        "sigma_levels": sigmas,
        "methods": methods,
        "labels": {m: LABEL[m] for m in methods},
        "transport_params": params.__dict__,
        "closedloop_params": clp.__dict__,
        "n_workers": 0 if args.serial else args.workers,
        "note": (
            "The closed-loop policies update a two-state wind-bias Kalman filter every "
            "update_s seconds from an in-situ wind probe and a cloud-drift wind; no AgI "
            "is observed. The cloud is static in this reduced-order model, so the drift "
            "observation is synthesised as the true 60 s-mean wind at the cloud centroid "
            "plus noise. The planner integrates on the same 10 s grid used for evaluation."
        ),
    }
    summary["_rows"] = rows
    with open(raw_dir / "closedloop_summary.json", "w", encoding="utf-8") as fh:
        json.dump({k: v for k, v in summary.items() if k != "_rows"}, fh, indent=2, ensure_ascii=False)

    plot_closedloop(summary, fig_dir / "closedloop_pilot.png", methods, sigmas)

    runtime = {
        "total_wall_s": total_s,
        "n_episodes": len(rows),
        "mean_episode_s": total_s / max(len(rows), 1),
        "workers": 0 if args.serial else args.workers,
        "mode": "smoke" if args.smoke else "pilot",
    }
    with open(raw_dir / "closedloop_runtime.json", "w", encoding="utf-8") as fh:
        json.dump(runtime, fh, indent=2)

    print(f"[closedloop] {len(rows)} episodes in {total_s:.0f}s -> {raw_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
