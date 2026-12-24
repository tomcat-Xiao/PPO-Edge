"""Stage-D pilot: one release against a decaying / drifting target cloud.

Methods
    geo_nearest       closest-approach release, cloud assumed frozen
    mpc_static        planner optimises the frozen target (Stage-A assumption)
    mpc_dynamic       planner knows tau (survival) and the centroid drift
    oracle_dynamic    perfect wind + dynamic model (upper bound)

Grid: tau in {5,10,20} min x drift in {0,2,5} m/s x sigma in {0.2,0.4},
3 seeds x 4 episodes (one per lead level) -> 864 episodes.

Writes
    paper2/raw/survival_episodes.csv
    paper2/raw/survival_summary.json
    paper2/raw/survival_runtime.json
    paper2/figures/survival_pilot.png

Usage (repository root):
    paper2/.venv/Scripts/python.exe paper2/run_survival.py --smoke --workers 4
    paper2/.venv/Scripts/python.exe paper2/run_survival.py --workers 14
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
    SURVIVAL_METHODS,
    SurvivalParams,
    TransportParams,
    run_survival_episode,
    sample_seeding_scenario,
)

from run_pilot import bootstrap_ci  # noqa: E402

RAW_FIELDS = [
    "method", "sigma", "tau_s", "drift_ms", "lead_level", "lead_s", "seed", "episode",
    "scenario_uid", "dose", "frozen_dose", "waste", "success", "timing_err_s",
    "release_time_s", "release_x_km", "release_y_km", "release_z_km",
    "intrusion_rate", "min_clearance_km", "energy_wh", "plan_ms",
    "wind_ref", "wind_dir_deg", "shear_amp", "shear_exp", "gust_rms",
    "target_x", "target_y", "target_z", "scenario_id",
]

LABEL = {
    "geo_nearest": "几何最近点",
    "mpc_static": "静态 MPC（假设云冻结）",
    "mpc_dynamic": "动态 MPC（已知 τ、ΔU）",
    "oracle_dynamic": "完美风场动态 MPC（上界）",
}
LABEL_EN = {
    "geo_nearest": "geometry",
    "mpc_static": "static MPC",
    "mpc_dynamic": "dynamic MPC",
    "oracle_dynamic": "oracle (perfect wind)",
}
KEY = lambda r: (int(float(r["seed"])), int(float(r["episode"])))  # noqa: E731


def _cell(sigma: float, tau_s: float, drift_ms: float) -> Tuple[float, float, float]:
    return (round(float(sigma), 3), round(float(tau_s), 1), round(float(drift_ms), 3))


def paired(rows: Sequence[Dict[str, Any]], a: str, b: str, cell, field: str = "dose"):
    sel_a = {KEY(r): float(r[field]) for r in rows
             if r["method"] == a and _cell(r["sigma"], r["tau_s"], r["drift_ms"]) == cell}
    sel_b = {KEY(r): float(r[field]) for r in rows
             if r["method"] == b and _cell(r["sigma"], r["tau_s"], r["drift_ms"]) == cell}
    common = sorted(set(sel_a) & set(sel_b))
    return np.array([sel_a[k] for k in common]), np.array([sel_b[k] for k in common])


def diff(rows, a, b, cell, n_boot, rng, field="dose"):
    A, B = paired(rows, a, b, cell, field)
    if len(A) == 0:
        return {"delta": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"), "n": 0}
    d = A - B
    lo, hi = bootstrap_ci(d, n_boot, rng)
    return {"delta": float(d.mean()), "ci_lo": float(lo), "ci_hi": float(hi), "n": int(len(d))}


def summarise(rows, cells, methods, n_boot, rng) -> List[Dict[str, Any]]:
    out = []
    for cell in cells:
        for m in methods:
            sel = [r for r in rows if r["method"] == m and _cell(r["sigma"], r["tau_s"], r["drift_ms"]) == cell]
            if not sel:
                continue
            d = np.array([float(r["dose"]) for r in sel])
            lo, hi = bootstrap_ci(d, n_boot, rng)
            out.append(
                {
                    "sigma": cell[0], "tau_s": cell[1], "drift_ms": cell[2], "method": m, "n": len(sel),
                    "dose": float(d.mean()), "dose_sd": float(d.std(ddof=1)) if len(d) > 1 else 0.0,
                    "dose_ci_lo": float(lo), "dose_ci_hi": float(hi),
                    "success": float(np.mean([float(r["success"]) for r in sel])),
                    "waste": float(np.mean([float(r["waste"]) for r in sel])),
                    "timing_err_s": float(np.mean([float(r["timing_err_s"]) for r in sel])),
                    "intrusion": float(np.mean([float(r["intrusion_rate"]) for r in sel])),
                    "min_clearance_km": float(np.mean([float(r["min_clearance_km"]) for r in sel])),
                    "energy_wh": float(np.mean([float(r["energy_wh"]) for r in sel])),
                    "plan_ms": float(np.mean([float(r["plan_ms"]) for r in sel])),
                }
            )
    return out


def plot_pilot(summary, comps, path: Path, cells, methods) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover
        print(f"[warn] matplotlib unavailable ({exc})")
        return False

    per = {(p["sigma"], p["tau_s"], p["drift_ms"], p["method"]): p for p in summary["per_cell"]}
    sigma = max(p[0] for p in per)
    combos = [c for c in cells if c[0] == sigma]
    xs = np.arange(len(combos))
    wid = 0.8 / len(methods)
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.4))

    ax = axes[0]
    for i, m in enumerate(methods):
        vals = [per.get((c[0], c[1], c[2], m), {}).get("dose", 0.0) for c in combos]
        ax.bar(xs + (i - (len(methods) - 1) / 2) * wid, vals, width=wid, label=LABEL_EN[m])
    ax.set_xticks(xs)
    ax.set_xticklabels([f"τ={c[1]/60:.0f}m\nΔU={c[2]:.0f}" for c in combos], fontsize=7)
    ax.set_ylabel("receptor dose $c_{norm}$")
    ax.set_title(f"(a) dose, $\\sigma$={sigma:.1f}")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3, axis="y")

    ax = axes[1]
    vals, lo, hi = [], [], []
    for c in combos:
        d = comps.get(("mpc_dynamic", "mpc_static", c))
        vals.append(d["delta"] if d else 0.0)
        lo.append((d["delta"] - d["ci_lo"]) if d else 0.0)
        hi.append((d["ci_hi"] - d["delta"]) if d else 0.0)
    ax.bar(xs, vals, yerr=[lo, hi], capsize=3)
    ax.axhline(0.0, color="k", lw=1)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"τ={c[1]/60:.0f}m\nΔU={c[2]:.0f}" for c in combos], fontsize=7)
    ax.set_ylabel("dynamic − static dose")
    ax.set_title(f"(b) gain from knowing the cloud, $\\sigma$={sigma:.1f}")
    ax.grid(alpha=0.3, axis="y")

    ax = axes[2]
    for i, m in enumerate(methods):
        vals = [per.get((c[0], c[1], c[2], m), {}).get("waste", 0.0) for c in combos]
        ax.bar(xs + (i - (len(methods) - 1) / 2) * wid, vals, width=wid, label=LABEL_EN[m])
    ax.set_xticks(xs)
    ax.set_xticklabels([f"τ={c[1]/60:.0f}m\nΔU={c[2]:.0f}" for c in combos], fontsize=7)
    ax.set_ylabel("unused fraction of payload potential")
    ax.set_title(f"(c) waste, $\\sigma$={sigma:.1f}")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3, axis="y")

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return True


def _run_block(task) -> List[Dict[str, Any]]:
    sigma, tau_s, drift_ms, method, seed, episodes, leads, cfg_path = task
    import yaml

    base_cfg = load_config()
    with open(cfg_path, "r", encoding="utf-8") as fh:
        pcfg = yaml.safe_load(fh)
    params = TransportParams.from_cfg(pcfg.get("seeding", {}))
    sp = SurvivalParams(tau_s=float(tau_s), drift_ms=float(drift_ms))
    rows = []
    for ep in range(int(episodes)):
        scn = sample_seeding_scenario(base_cfg, int(seed), leads[ep % len(leads)], params, scenario_index=ep)
        rows.append(run_survival_episode(scn, method, params, float(sigma), base_cfg, scn.uid, sp))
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
    pilot = pcfg.get("pilot_survival", {})
    methods = list(pilot.get("methods", list(SURVIVAL_METHODS)))
    taus = [float(v) for v in pilot.get("tau_s", [300.0, 600.0, 1200.0])]
    drifts = [float(v) for v in pilot.get("drift_ms", [0.0, 2.0, 5.0])]
    sigmas = [float(v) for v in pilot.get("sigma_levels", [0.2, 0.4])]
    seeds = [int(v) for v in pilot.get("seeds", [101, 202, 303])]
    episodes = int(pilot.get("episodes_per_seed", 4))
    leads = tuple(int(v) for v in pilot.get("lead_levels", [60, 120, 240, 480]))
    n_boot = int(pilot.get("bootstrap", 2000))
    boot_seed = int(pilot.get("bootstrap_seed", 20261223))
    if args.smoke:
        seeds = seeds[:1]
        episodes = 1
        taus, drifts = taus[:1], drifts[-1:]
        sigmas = sigmas[-1:]

    raw_dir = Path(args.out) / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    tasks = [
        (s, t, d, m, seed, episodes, leads, str(Path(args.config).resolve()))
        for s in sigmas
        for t in taus
        for d in drifts
        for m in methods
        for seed in seeds
    ]
    print(f"[survival] {len(tasks)} blocks x {episodes} episodes, workers={0 if args.serial else args.workers}")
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
                if done % 6 == 0 or done == len(tasks):
                    print(
                        f"[survival] block {done}/{len(tasks)} "
                        f"σ={block[0]['sigma']:.1f} τ={block[0]['tau_s']:.0f} ΔU={block[0]['drift_ms']:.1f} "
                        f"{block[0]['method']:14s} seed={block[0]['seed']} "
                        f"dose={np.mean([r['dose'] for r in block]):.4f} "
                        f"({time.perf_counter() - t0:.0f}s)"
                    )
    total_s = time.perf_counter() - t0

    order = {m: i for i, m in enumerate(methods)}
    rows.sort(key=lambda r: (float(r["sigma"]), float(r["tau_s"]), float(r["drift_ms"]),
                             order[r["method"]], int(r["seed"]), int(r["episode"])))
    with open(raw_dir / "survival_episodes.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=RAW_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in RAW_FIELDS})

    cells = [(round(s, 3), round(t, 1), round(d, 3)) for s in sigmas for t in taus for d in drifts]
    rng = np.random.default_rng(boot_seed)
    per_cell = summarise(rows, cells, methods, n_boot, rng)
    comps: Dict[Tuple[str, str, Tuple[float, float, float]], Dict[str, float]] = {}
    for cell in cells:
        for a, b in (
            ("mpc_dynamic", "mpc_static"),
            ("mpc_static", "geo_nearest"),
            ("mpc_dynamic", "geo_nearest"),
            ("oracle_dynamic", "mpc_dynamic"),
        ):
            comps[(a, b, cell)] = diff(rows, a, b, cell, n_boot, rng)
    for cell in cells:
        a, b = "mpc_dynamic", "mpc_static"
        comps[(a, b + ":success", cell)] = diff(rows, a, b, cell, n_boot, rng, "success")
        comps[(a, b + ":waste", cell)] = diff(rows, a, b, cell, n_boot, rng, "waste")

    summary = {
        "per_cell": per_cell,
        "comparisons": {f"{a}|{b}|{c[0]}|{c[1]}|{c[2]}": v for (a, b, c), v in comps.items()},
        "meta": {
            "n_episodes": len(rows),
            "methods": methods,
            "labels": {m: LABEL[m] for m in methods},
            "tau_s": taus,
            "drift_ms": drifts,
            "sigma_levels": sigmas,
            "seeds": seeds,
            "episodes_per_seed": episodes,
            "lead_levels": list(leads),
            "survival_model": "s(t)=exp(-(t-t_ref)/tau), centroid drifts at drift_ms (cross-wind) from t_ref",
            "note": (
                "t_ref is the first feasible release time, so the cloud sits at its designed "
                "position early and decays/drifts afterwards; both policies are scored on the "
                "true evolving target and 'waste' = 1 - dose/frozen_dose at the same release."
            ),
        },
    }
    with open(raw_dir / "survival_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    plot_pilot(summary, comps, Path(args.out) / "figures" / "survival_pilot.png", cells, methods)
    with open(raw_dir / "survival_runtime.json", "w", encoding="utf-8") as fh:
        json.dump(
            {"total_wall_s": total_s, "n_episodes": len(rows),
             "workers": 0 if args.serial else args.workers,
             "mode": "smoke" if args.smoke else "pilot"},
            fh, indent=2)
    print(f"[survival] {len(rows)} episodes in {total_s:.0f}s -> {raw_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
