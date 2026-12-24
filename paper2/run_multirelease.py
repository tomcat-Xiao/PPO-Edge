"""Stage-C pilot: multi-release seeding with a mass budget and a time-varying
wind bias (OU), comparing mean-dose and CVaR_0.2 sequential allocation.

Methods
    single_geo         all mass at the geometric closest-approach point
    equal_split        budget split equally over the three release windows
    mpc_mean           sequential allocation, ensemble-mean dose objective
    mpc_cvar           sequential allocation, CVaR_0.2 dose objective
    mpc_perfect_cvar   allocation on the true wind (upper bound)

Writes
    paper2/raw/multirelease_episodes.csv
    paper2/raw/multirelease_summary.json
    paper2/raw/multirelease_runtime.json
    paper2/figures/multirelease_pilot.png

Usage (from the repository root):
    paper2/.venv/Scripts/python.exe paper2/run_multirelease.py --smoke
    paper2/.venv/Scripts/python.exe paper2/run_multirelease.py --workers 14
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
    MULTI_METHODS,
    MultiReleaseParams,
    TransportParams,
    run_multirelease_episode,
    sample_seeding_scenario,
)

from run_pilot import bootstrap_ci  # noqa: E402

RAW_FIELDS = [
    "method", "sigma", "lead_level", "lead_s", "seed", "episode", "scenario_uid",
    "total_dose", "success", "deposition_efficiency", "coverage",
    "mass_0", "mass_1", "mass_2", "n_releases",
    "release_time_s", "last_release_time_s",
    "intrusion_rate", "min_clearance_km", "energy_wh",
    "n_plans", "plan_ms", "plan_ms_total", "ou_sd_ms",
    "wind_ref", "wind_dir_deg", "shear_amp", "gust_rms",
    "target_x", "target_y", "target_z", "scenario_id",
]

LABEL = {
    "single_geo": "几何最近点（一次释放）",
    "equal_split": "三窗口均分",
    "mpc_mean": "均值 MPC（序贯分配）",
    "mpc_cvar": "CVaR MPC（序贯分配）",
    "mpc_perfect_cvar": "完美风场 CVaR MPC（上界）",
}
LABEL_EN = {
    "single_geo": "all at geometry",
    "equal_split": "equal split",
    "mpc_mean": "mean MPC",
    "mpc_cvar": "CVaR MPC",
    "mpc_perfect_cvar": "CVaR MPC (perfect wind)",
}
KEY = lambda r: (int(float(r["seed"])), int(float(r["episode"])))


def paired_map(rows: Sequence[Dict[str, Any]], method: str, sigma: float, field: str = "total_dose"):
    return {
        KEY(r): float(r[field])
        for r in rows
        if r["method"] == method and abs(float(r["sigma"]) - sigma) < 1e-9
    }


def paired_arrays(rows, a: str, b: str, sigma: float, field: str = "total_dose") -> Tuple[np.ndarray, np.ndarray]:
    pa, pb = paired_map(rows, a, sigma, field), paired_map(rows, b, sigma, field)
    common = sorted(set(pa) & set(pb))
    return np.array([pa[k] for k in common]), np.array([pb[k] for k in common])


def quantile_diff(
    rows, a: str, b: str, sigma: float, q: float, n_boot: int, rng, field: str = "total_dose"
) -> Dict[str, float]:
    """Difference of the q-quantile of two paired policies, with a bootstrap CI."""
    A, B = paired_arrays(rows, a, b, sigma, field)
    n = len(A)
    idx = rng.integers(0, n, size=(n_boot, n))
    qa = np.percentile(A[idx], q, axis=1)
    qb = np.percentile(B[idx], q, axis=1)
    d = qa - qb
    return {
        "a": float(np.percentile(A, q)),
        "b": float(np.percentile(B, q)),
        "delta": float(np.percentile(A, q) - np.percentile(B, q)),
        "ratio": float(np.percentile(A, q) / np.percentile(B, q)) if np.percentile(B, q) > 1e-9 else float("nan"),
        "ci_lo": float(np.percentile(d, 2.5)),
        "ci_hi": float(np.percentile(d, 97.5)),
        "n": int(n),
    }


def mean_diff(rows, a: str, b: str, sigma: float, n_boot: int, rng, field: str = "total_dose"):
    A, B = paired_arrays(rows, a, b, sigma, field)
    d = A - B
    lo, hi = bootstrap_ci(d, n_boot, rng)
    return {"delta": float(d.mean()), "ci_lo": float(lo), "ci_hi": float(hi), "n": int(len(d))}


def summarise_block(rows: List[Dict[str, Any]], methods: Sequence[str], sigmas: Sequence[float], n_boot: int, rng):
    out: Dict[str, List[Dict[str, Any]]] = {"per_method_sigma": []}
    for m in methods:
        for s in sigmas:
            sel = [r for r in rows if r["method"] == m and abs(float(r["sigma"]) - s) < 1e-9]
            if not sel:
                continue
            d = np.array([float(r["total_dose"]) for r in sel])
            lo, hi = bootstrap_ci(d, n_boot, rng)
            out["per_method_sigma"].append(
                {
                    "method": m,
                    "sigma": float(s),
                    "n": len(sel),
                    "dose_mean": float(d.mean()),
                    "dose_sd": float(d.std(ddof=1)) if len(d) > 1 else 0.0,
                    "dose_ci_lo": float(lo),
                    "dose_ci_hi": float(hi),
                    "dose_q05": float(np.percentile(d, 5)),
                    "dose_med": float(np.median(d)),
                    "dose_min": float(d.min()),
                    "success": float(np.mean([float(r["success"]) for r in sel])),
                    "dep_eff": float(np.mean([float(r["deposition_efficiency"]) for r in sel])),
                    "coverage": float(np.mean([float(r["coverage"]) for r in sel])),
                    "intrusion": float(np.mean([float(r["intrusion_rate"]) for r in sel])),
                    "min_clearance_km": float(np.mean([float(r["min_clearance_km"]) for r in sel])),
                    "energy_wh": float(np.mean([float(r["energy_wh"]) for r in sel])),
                    "mass_0": float(np.mean([float(r["mass_0"]) for r in sel])),
                    "mass_1": float(np.mean([float(r["mass_1"]) for r in sel])),
                    "mass_2": float(np.mean([float(r["mass_2"]) for r in sel])),
                    "n_releases": float(np.mean([float(r["n_releases"]) for r in sel])),
                    "plan_ms": float(np.mean([float(r["plan_ms"]) for r in sel])),
                    "n_plans": float(np.mean([float(r["n_plans"]) for r in sel])),
                }
            )
    return out


def plot_pilot(summary: Dict[str, Any], path: Path, methods: Sequence[str], sigmas: Sequence[float]) -> bool:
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
            ys.append(p["dose_mean"])
            lo.append(p["dose_mean"] - p["dose_ci_lo"])
            hi.append(p["dose_ci_hi"] - p["dose_mean"])
        if xs:
            ax.errorbar(xs, ys, yerr=[lo, hi], marker="o", capsize=4, label=LABEL_EN.get(m, m))
    ax.set_xlabel("wind-error level $\\sigma$")
    ax.set_ylabel("total receptor dose $c_{norm}$")
    ax.set_title("(a) mean total dose")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)

    ax = axes[1]
    s_last = max(sigmas)
    names, vals = [], []
    for m in methods:
        p = per.get((m, round(s_last, 3)))
        if not p:
            continue
        names.append(LABEL_EN.get(m, m))
        vals.append(p["dose_med"])
    ax.bar(range(len(names)), vals)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=20, ha="right", fontsize=7)
    ax.set_ylabel("median total dose")
    ax.set_title(f"(b) median, $\\sigma$={s_last:.1f}")
    ax.grid(alpha=0.3, axis="y")

    ax = axes[2]
    alloc_methods = [m for m in methods if m != "single_geo"]
    idx = np.arange(len(alloc_methods))
    bottoms = np.zeros(len(alloc_methods))
    for k, name in enumerate(("mass_0", "mass_1", "mass_2")):
        vals_k = [per.get((m, round(s_last, 3)), {}).get(name, 0.0) for m in alloc_methods]
        ax.bar(idx, vals_k, bottom=bottoms, label=f"window {k}")
        bottoms += np.array(vals_k)
    ax.set_xticks(idx)
    ax.set_xticklabels([LABEL_EN.get(m, m) for m in alloc_methods], rotation=20, ha="right", fontsize=7)
    ax.set_ylabel("mean mass fraction")
    ax.set_title(f"(c) allocation, $\\sigma$={s_last:.1f}")
    ax.legend(fontsize=7)

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return True


def _run_block(task) -> List[Dict[str, Any]]:
    sigma, method, seed, episodes, leads, cfg_path = task
    base_cfg = load_config()
    import yaml

    with open(cfg_path, "r", encoding="utf-8") as fh:
        pcfg = yaml.safe_load(fh)
    params = TransportParams.from_cfg(pcfg.get("seeding", {}))
    mrp = MultiReleaseParams.from_cfg(pcfg.get("multirelease", {}))
    rows: List[Dict[str, Any]] = []
    for ep in range(int(episodes)):
        scn = sample_seeding_scenario(base_cfg, int(seed), leads[ep % len(leads)], params, scenario_index=ep)
        rows.append(run_multirelease_episode(scn, method, params, float(sigma), base_cfg, scn.uid, mrp))
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "paper2" / "config_pilot.yaml"))
    ap.add_argument("--out", default=str(ROOT / "paper2"))
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--serial", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    import yaml

    with open(args.config, "r", encoding="utf-8") as fh:
        pcfg = yaml.safe_load(fh)
    params = TransportParams.from_cfg(pcfg.get("seeding", {}))
    mrp = MultiReleaseParams.from_cfg(pcfg.get("multirelease", {}))
    pilot = pcfg.get("pilot_multirelease", {})

    out_dir = Path(args.out)
    raw_dir, fig_dir = out_dir / "raw", out_dir / "figures"
    raw_dir.mkdir(parents=True, exist_ok=True)

    methods = list(pilot.get("methods", list(MULTI_METHODS)))
    seeds = [int(v) for v in pilot.get("seeds", [101, 202, 303, 404, 505])]
    episodes = int(pilot.get("episodes_per_seed", 20))
    leads = tuple(int(v) for v in pilot.get("lead_levels", [60, 120, 240, 480]))
    sigmas = [float(v) for v in pilot.get("sigma_levels", [0.2, 0.4])]
    n_boot = int(pilot.get("bootstrap", 2000))
    boot_seed = int(pilot.get("bootstrap_seed", 20261223))
    if args.smoke:
        seeds = seeds[:1]
        episodes = len(leads)
    for m in methods:
        if m not in MULTI_METHODS:
            raise SystemExit(f"unknown method {m}; choose from {MULTI_METHODS}")

    tasks = [
        (sigma, method, seed, episodes, leads, str(Path(args.config).resolve()))
        for sigma in sigmas
        for method in methods
        for seed in seeds
    ]
    print(f"[multi] {len(tasks)} blocks x {episodes} episodes, workers={0 if args.serial else args.workers}")
    t0 = time.perf_counter()
    rows: List[Dict[str, Any]] = []
    if args.serial:
        for t in tasks:
            rows.extend(_run_block(t))
    else:
        from concurrent.futures import ProcessPoolExecutor, as_completed

        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(_run_block, t): t for t in tasks}
            done = 0
            for fut in as_completed(futs):
                block = fut.result()
                rows.extend(block)
                done += 1
                print(
                    f"[multi] block {done}/{len(tasks)} sigma={block[0]['sigma']:.1f} "
                    f"{block[0]['method']:16s} seed={block[0]['seed']} "
                    f"dose={np.mean([r['total_dose'] for r in block]):.4f} "
                    f"succ={np.mean([r['success'] for r in block]):.2f} "
                    f"({time.perf_counter() - t0:.0f}s)"
                )
    total_s = time.perf_counter() - t0

    order = {m: i for i, m in enumerate(methods)}
    rows.sort(key=lambda r: (float(r["sigma"]), order[r["method"]], int(r["seed"]), int(r["episode"])))
    with open(raw_dir / "multirelease_episodes.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=RAW_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in RAW_FIELDS})

    rng = np.random.default_rng(boot_seed)
    summary = summarise_block(rows, methods, sigmas, n_boot, rng)

    compar = []
    for s in sigmas:
        for a, b in (
            ("mpc_cvar", "mpc_mean"),
            ("mpc_cvar", "equal_split"),
            ("mpc_cvar", "single_geo"),
            ("mpc_mean", "single_geo"),
            ("mpc_perfect_cvar", "mpc_cvar"),
            ("mpc_perfect_cvar", "single_geo"),
        ):
            compar.append(
                {
                    "sigma": float(s),
                    "comparison": f"{a}-{b}",
                    "mean": mean_diff(rows, a, b, s, n_boot, rng),
                    "q05": quantile_diff(rows, a, b, s, 5.0, n_boot, rng),
                    "q25": quantile_diff(rows, a, b, s, 25.0, n_boot, rng),
                    "success": mean_diff(rows, a, b, s, n_boot, rng, "success"),
                }
            )
    summary["comparisons"] = compar
    summary["meta"] = {
        "n_episodes": len(rows),
        "seeds": seeds,
        "episodes_per_seed": episodes,
        "lead_levels": list(leads),
        "sigma_levels": sigmas,
        "methods": methods,
        "labels": {m: LABEL[m] for m in methods},
        "transport_params": params.__dict__,
        "multirelease_params": mrp.__dict__,
        "workers": 0 if args.serial else args.workers,
        "note": (
            "Truth carries a 3-D OU wind bias (horizontal variance, correlation time "
            "ou_tau_s); the planner re-issues its 9-member ensemble at every release "
            "window from a perfect nowcast of the current bias. Dose is linear in "
            "released mass (independent puffs), so splitting only pays off as a hedge "
            "against the time-varying error."
        ),
    }
    summary["_rows"] = rows
    with open(raw_dir / "multirelease_summary.json", "w", encoding="utf-8") as fh:
        json.dump({k: v for k, v in summary.items() if k != "_rows"}, fh, indent=2, ensure_ascii=False)
    plot_pilot(summary, fig_dir / "multirelease_pilot.png", methods, sigmas)

    with open(raw_dir / "multirelease_runtime.json", "w", encoding="utf-8") as fh:
        json.dump(
            {
                "total_wall_s": total_s,
                "n_episodes": len(rows),
                "workers": 0 if args.serial else args.workers,
                "mode": "smoke" if args.smoke else "pilot",
            },
            fh,
            indent=2,
        )
    print(f"[multi] {len(rows)} episodes in {total_s:.0f}s -> {raw_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
