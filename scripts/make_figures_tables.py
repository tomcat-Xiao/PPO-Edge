"""Aggregate raw results, generate 300 dpi figures and LaTeX tables."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from uav_rl.config import PROJECT_ROOT, load_config
from uav_rl.metrics import format_mean_std, paired_tests, summarize, to_latex
from uav_rl.plotting import (
    METHOD_LABELS,
    plot_ablation,
    plot_architecture,
    plot_generalization,
    plot_latency,
    plot_main_comparison,
    plot_pareto,
    plot_realtime,
    plot_robustness,
    plot_scenario_and_trajectory,
    plot_training_curves,
)
from uav_rl.scenarios import sample_atmosphere

RAW = PROJECT_ROOT / "outputs" / "raw"
FIG = PROJECT_ROOT / "outputs" / "figures"
TAB = PROJECT_ROOT / "outputs" / "tables"
CKPT = PROJECT_ROOT / "outputs" / "checkpoints"

MAIN_METRICS = [
    "success",
    "safe_success",
    "intrusion_rate",
    "cvar_hazard",
    "cvar_clearance_km",
    "worst5_clearance_km",
    "min_clearance_km",
    "energy_wh",
    "path_length_km",
]
MAIN_METHODS = ["hac_ppo", "ppo", "ppo_shield", "ppo_shield_pred", "apf", "dwa", "astar", "rrtstar", "mpc"]
ABLATION_METHODS = [
    "hac_ppo",
    "no_shield",
    "no_smooth",
    "no_weather",
    "no_lagrangian",
    "small",
    "no_cvar",
    "no_predictor",
    "no_dr",
]


def _load(name: str) -> pd.DataFrame:
    p = RAW / name
    if not p.exists():
        print(f"[warn] missing {p}")
        return pd.DataFrame()
    return pd.read_csv(p)


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def make_static_tables(cfg: Dict[str, Any]) -> None:
    scenario_tex = r"""\begin{table*}[t]
\centering
\caption{Procedural weather-scenario parameters and their physical rationale.}
\label{tab:scenario}
\begin{tabular}{lll}
\toprule
Quantity & Sampling range / distribution & Basis \\
\midrule
LWC peak (cloud cells) & lognormal, median 1.25 g/m$^3$, $\sigma$=0.45, clipped 0.25--3.5 & Stratiform 0.1--0.5, convective 0.5--3 g/m$^3$; supercooled cores up to a few g/m$^3$ \\
Cloud cell size & $r_x,r_y\in[0.45,2.0]$ km, $r_z\in[0.28,0.95]$ km & Convective/stratiform cell scales \\
EDR turbulence & background lognormal median 0.084, cell peaks up to 0.7 m$^{2/3}$s$^{-1}$ & ICAO-style EDR: light $\sim$0.1, moderate 0.2--0.4, severe $>$0.4 \\
Wind at 2 km & lognormal, median 8.5 m/s, $\sigma$=0.28 & Lower-tropospheric flow 3--16 m/s \\
Power-law exponent & $U(0.10,0.25)$ & Open-terrain boundary-layer profiles \\
Shallow shear layer & amplitude 3.0--7.5 m/s, width 0.12--0.28 km & Strong vertical shear at cloud/inversion interfaces \\
Travelling gusts & 1--4 m/s, wavelength 1.5--4 km, period 80--240 s & Gust front / gravity-wave scales \\
Temperature & 15$\pm$3 $^\circ$C at ground, 6.5 K/km lapse, inversion 0--2.5 K & ISA-like troposphere \\
Icing & LWC and $T\in[-20,0]^\circ$C, peak near $-10^\circ$C & Supercooled-water icing envelope \\
Terrain & four Gaussian hills, 0.12--0.45 km, off-route & Low mountain ridges \\
\bottomrule
\end{tabular}
\end{table*}"""
    _write(TAB / "table_scenario.tex", scenario_tex)

    hyper = r"""\begin{table}[t]
\centering
\caption{Training and edge-deployment hyperparameters.}
\label{tab:hyper}
\begin{tabular}{ll}
\toprule
Item & Value \\
\midrule
Control period / integration step & 1.0 s / 0.25 s \\
Action delay / sensor delay & 1 step / 1 step \\
Policy & 2-layer MLP (256, 256) + CNN weather encoder + GRU forecast \\
Parameters / MACs & 127.2 k policy (with forecast input) + 38.8 k forecast = 165.9 k / 0.28 M + 0.11 M \\
CVaR / predictor / DR & $\alpha=0.9$, coef 0.5, budget 0.50 / GRU(48), 5 frames / split-mixed \\
Discount / GAE & 0.99 / 0.95 \\
PPO clip / epochs / minibatch & 0.2 / 4 / 1024 \\
Learning rate / entropy & $3\times10^{-4}$ / 0.001 \\
CMDP cost / $d$ / $\lambda$ step & $\mathbf{1}[h>0.5]$ (intrusion) / 0.015 per step / 0.25 (cap 2.0) \\
Smoothness coefficient & 0.25 \\
Command-rate limit / speed floor & 0.50 / 0.70 per step \\
Hazard shield / horizon & inflation 1.8, threshold 0.20, 3 steps \\
Training steps / seeds & 80 k (79,872) / 10 (main), 5 (ablations) \\
Scenario seeds & test/val/OOD/rob/real-time offsets 0/555/111/222/333/444/777 \\
Policy seeds & 101--1010 (10 main), 101--505 (ablations, OOD, robustness, real-time) \\
\bottomrule
\end{tabular}
\end{table}"""
    _write(TAB / "table_hyperparameters.tex", hyper)

    metrics = r"""\begin{table*}[t]
\centering
\caption{Metric definitions.}
\label{tab:metrics}
\begin{tabular}{ll}
\toprule
Metric & Definition \\
\midrule
Success & Arrival within 0.60 km horizontal and 0.15 km vertical, inside the 450--850 s window, no crash \\
Safe success & Success with no step above 0.8 hazard severity \\
Intrusion rate & Fraction of control steps with hazard severity $>0.5$ \\
Minimum clearance & Minimum signed distance to hazard-cell ellipsoids (negative inside) \\
CVaR$_{0.9}$ hazard & Mean of the worst 10\% per-step hazard severities in an episode \\
CVaR$_{0.9}$ clearance & Mean of the smallest 10\% clearance values (tail net distance) \\
Worst-5\% clearance & Mean of the smallest 5\% clearance values \\
Path length & Integrated ground-track length \\
Energy & Battery energy consumed (Wh) \\
Arrival time & Time at first arrival (successful episodes only; failed episodes excluded) \\
Smoothness & RMS jerk from finite differences and mean curvature \\
Correction events & Significant lateral/climb command onsets or reversals \\
Window retention & Fraction of missions arriving inside the time window \\
\bottomrule
\end{tabular}
\end{table*}"""
    _write(TAB / "table_metrics.tex", metrics)


def make_main(df: pd.DataFrame) -> Dict[str, Any]:
    if df.empty:
        return {}
    plot_main_comparison(df, MAIN_METHODS, FIG)
    plot_pareto(df, MAIN_METHODS, FIG)
    tex = to_latex(
        df,
        MAIN_METRICS,
        MAIN_METHODS,
        reference="hac_ppo",
        caption="Main comparison on the in-distribution test set (10 seeds $\\times$ 10 episodes).",
        label="tab:main",
        decimals=3,
        method_labels={m: METHOD_LABELS.get(m, m) for m in MAIN_METHODS},
    )
    _write(TAB / "table_main.tex", tex)
    out = {}
    for metric in MAIN_METRICS:
        out[metric] = summarize(df, metric, MAIN_METHODS)
        out[metric + "_tests"] = paired_tests(df, metric, "hac_ppo", MAIN_METHODS)
    return out


def make_ablation(df: pd.DataFrame) -> Dict[str, Any]:
    if df.empty:
        return {}
    plot_ablation(df, ABLATION_METHODS, FIG)
    metrics = ["success", "intrusion_rate", "cvar_hazard", "worst5_clearance_km", "jerk_rms", "energy_wh"]
    tex = to_latex(
        df,
        metrics,
        ABLATION_METHODS,
        reference="hac_ppo",
        caption="Ablation study (5 seeds $\\times$ 10 episodes).",
        label="tab:ablation",
        decimals=3,
        method_labels={m: METHOD_LABELS.get(m, m) for m in ABLATION_METHODS},
    )
    _write(TAB / "table_ablation.tex", tex)
    return {m: summarize(df, m, ABLATION_METHODS) for m in metrics}


def make_generalization(df: pd.DataFrame) -> Dict[str, Any]:
    if df.empty:
        return {}
    splits = ["ood_lwc", "ood_wind", "ood_combo"]
    methods = ["hac_ppo", "ppo", "ppo_shield", "ppo_shield_pred", "mpc", "astar", "rrtstar"]
    # Stack main in-distribution rows if available.
    main = _load("main_eval.csv")
    combined = df.copy()
    if not main.empty:
        sub = main[main["method"].isin(methods)].copy()
        sub["split"] = "test_id"
        combined = pd.concat([sub, df], ignore_index=True)
        plot_generalization(combined, methods, ["test_id"] + splits, FIG)
    metrics = [
        ("success", "Succ.", 3),
        ("intrusion_rate", "Intr.", 3),
        ("cvar_hazard", "CVaR", 3),
        ("min_clearance_km", "Clear. (km)", 3),
    ]
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Cross-scenario generalisation (mean $\pm$ sd over seeds; $n$ = number of seeds, 8 episodes each). The combined row first averages the three OOD splits per seed, then reports mean $\pm$ sd across seeds.}",
        r"\label{tab:generalization}",
        r"\begin{tabular}{llc" + "c" * len(metrics) + "}",
        r"\toprule",
        r"Split & Method & $n$ & " + " & ".join(lbl for _, lbl, _ in metrics) + r" \\",
        r"\midrule",
    ]
    split_titles = [("ood_lwc", "High-LWC OOD"), ("ood_wind", "Strong-wind OOD"), ("ood_combo", "Combined OOD")]
    for sp, title in split_titles:
        for m in methods:
            sub = df[(df["method"] == m) & (df["split"] == sp)]
            cells = []
            n = 0
            for key, _, dec in metrics:
                s = summarize(sub, key, [m])[m]
                n = s["n"]
                cells.append(f"{s['mean']:.{dec}f} $\\pm$ {s['std']:.{dec}f}" if n else "--")
            lines.append(f"{title} & {METHOD_LABELS.get(m, m)} & {n} & " + " & ".join(cells) + r" \\")
        lines.append(r"\midrule")
    for m in methods:
        d = (
            df[df["method"] == m]
            .groupby("seed")[["success", "intrusion_rate", "cvar_hazard", "min_clearance_km"]]
            .mean()
            .reset_index()
        )
        d["method"] = m
        cells = []
        n = 0
        for key, _, dec in metrics:
            s = summarize(d, key, [m])[m]
            n = s["n"]
            cells.append(f"{s['mean']:.{dec}f} $\\pm$ {s['std']:.{dec}f}" if n else "--")
        lines.append(f"OOD mean (all) & {METHOD_LABELS.get(m, m)} & {n} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    _write(TAB / "table_generalization.tex", "\n".join(lines))
    return {sp: {m: summarize(df[(df["method"] == m) & (df["split"] == sp)], "success", [m]) for m in methods} for sp in splits}


def make_robustness(df: pd.DataFrame) -> Dict[str, Any]:
    if df.empty:
        return {}
    plot_robustness(df, FIG)
    # LaTeX: success and intrusion at each level for HAC-PPO / PPO / MPC.
    methods = ["hac_ppo", "ppo", "ppo_shield", "mpc"]
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Robustness to sensor noise, wind/gust scaling and injected inference delay (success rate / intrusion rate). At a 1 s control period the 50/100/200 ms injections all quantise to the same one-step action delay, so those three rows are identical by construction.}",
        r"\label{tab:robustness}",
        r"\begin{tabular}{ll" + "c" * len(methods) + "}",
        r"\toprule",
        r"Axis & Level & " + " & ".join(METHOD_LABELS.get(m, m) for m in methods) + r" \\",
        r"\midrule",
    ]
    for axis, levels in [("sensor_noise", [0.0, 0.5, 1.0, 1.5, 2.0]), ("wind", [0.5, 1.0, 1.5, 2.0]), ("latency", [0.0, 50.0, 100.0, 200.0])]:
        for level in levels:
            cells = []
            for m in methods:
                sub = df[(df["axis"] == axis) & (df["method"] == m) & (np.isclose(df["level"], level))]
                if sub.empty:
                    cells.append("--")
                    continue
                s = sub.groupby("seed")["success"].mean().mean()
                h = sub.groupby("seed")["intrusion_rate"].mean().mean()
                cells.append(f"{s:.3f} / {h:.3f}")
            label = {"sensor_noise": "Noise", "wind": "Wind", "latency": "Delay (ms)"}[axis]
            lines.append(f"{label} & {level:g} & " + " & ".join(cells) + r" \\")
        if axis != "latency":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    _write(TAB / "table_robustness.tex", "\n".join(lines))
    return {
        str(axis): {
            str(level): {m: summarize(df[(df["axis"] == axis) & (df["method"] == m) & (np.isclose(df["level"], level))], "success", [m]) for m in methods}
            for level in sorted(df[df["axis"] == axis]["level"].unique())
        }
        for axis in df["axis"].unique()
    }


def make_realtime(df: pd.DataFrame) -> Dict[str, Any]:
    if df.empty:
        return {}
    plot_realtime(df, FIG)
    rt_methods = ["hac_ppo", "ppo", "ppo_shield"]
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Real-time stress test at 5/10/20 Hz with injected inference/communication delay (success / intrusion).}",
        r"\label{tab:realtime}",
        r"\begin{tabular}{ll" + "c" * len(rt_methods) + "}",
        r"\toprule",
        r"Latency & Frequency & " + " & ".join(METHOD_LABELS.get(m, m) for m in rt_methods) + r" \\",
        r"\midrule",
    ]
    for lat in sorted(df["latency_ms"].unique()):
        for hz in sorted(df["control_hz"].unique()):
            cells = []
            for m in rt_methods:
                sub = df[(df["method"] == m) & (np.isclose(df["latency_ms"], lat)) & (np.isclose(df["control_hz"], hz))]
                if sub.empty:
                    cells.append("--")
                else:
                    cells.append(f"{sub['success'].mean():.2f} / {sub['intrusion_rate'].mean():.2f}")
            lines.append(f"{lat:.0f} ms & {hz:.0f} Hz & " + " & ".join(cells) + r" \\")
        lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    _write(TAB / "table_realtime.tex", "\n".join(lines))
    return {"levels": sorted(df["latency_ms"].unique().tolist()), "freqs": sorted(df["control_hz"].unique().tolist())}


def make_latency(df: pd.DataFrame) -> Dict[str, Any]:
    if df.empty:
        return {}
    plot_latency(df[df["batch"] == 1], FIG)
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Onboard inference cost measured on the host CPU (single thread); the 3$\times$ edge estimate is an explicit scaling assumption, not hardware measurement.}",
        r"\label{tab:latency}",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Model & Params & MACs & Batch & Mean (ms) & p95 (ms) \\",
        r"\midrule",
    ]
    for _, r in df.iterrows():
        lines.append(
            f"{r['model']} & {int(r['params']) if np.isfinite(r['params']) else '--'} & "
            f"{int(r['macs']) if np.isfinite(r['macs']) else '--'} & {int(r['batch'])} & "
            f"{r['latency_mean_ms']:.3f} & {r['latency_p95_ms']:.3f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    _write(TAB / "table_latency.tex", "\n".join(lines))
    return df.to_dict(orient="records")


def make_training_curves() -> None:
    files = sorted(CKPT.glob("train_eval_*.csv"))
    if not files:
        print("[warn] no training eval files")
        return
    frames = [pd.read_csv(f) for f in files]
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(RAW / "training_eval_all.csv", index=False)
    variants = ["hac_ppo", "ppo", "ppo_shield", "no_cvar", "no_predictor", "no_dr"]
    plot_training_curves(df, variants, FIG)


def make_trajectory_figure() -> None:
    npz_path = RAW / "representative_trajectories.npz"
    meta_path = RAW / "representative_trajectories.json"
    if not npz_path.exists() or not meta_path.exists():
        return
    data = np.load(npz_path)
    trajs = {k: data[k] for k in data.files}
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    cfg = load_config()
    atm = sample_atmosphere(cfg, meta["split"], meta["scenario_seed"])
    plot_scenario_and_trajectory(atm, trajs, FIG)


def main():
    cfg = load_config()
    TAB.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    make_static_tables(cfg)
    summary: Dict[str, Any] = {}
    main_df = _load("main_eval.csv")
    ablation_df = _load("ablation_eval.csv")
    gen_df = _load("generalization_eval.csv")
    rob_df = _load("robustness_eval.csv")
    rt_df = _load("realtime_eval.csv")
    lat_df = _load("edge_latency.csv")
    summary["main"] = make_main(main_df)
    summary["ablation"] = make_ablation(ablation_df)
    summary["generalization"] = make_generalization(gen_df)
    summary["robustness"] = make_robustness(rob_df)
    summary["realtime"] = make_realtime(rt_df)
    summary["latency"] = make_latency(lat_df)
    make_training_curves()
    make_trajectory_figure()
    plot_architecture(FIG)
    _write(RAW / "summary.json", json.dumps(summary, indent=2, default=float))
    print("figures and tables written")


if __name__ == "__main__":
    main()
