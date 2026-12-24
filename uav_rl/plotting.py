"""Publication-quality figures (300 dpi, PDF + PNG)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

from .metrics import METRIC_LABELS, summarize

METHOD_LABELS = {
    "hac_ppo": "HAC-PPO",
    "ppo": "PPO",
    "apf": "APF",
    "dwa": "DWA/VO",
    "astar": "A*",
    "rrtstar": "RRT*",
    "mpc": "MPC",
    "ppo_shield": "PPO + shield",
    "ppo_shield_pred": "PPO + shield + forecast",
    "no_shield": "w/o safety",
    "no_smooth": "w/o smooth",
    "no_weather": "w/o weather enc.",
    "no_lagrangian": "w/o Lagrangian",
    "small": "HAC-PPO-small",
    "no_cvar": "w/o CVaR",
    "no_predictor": "w/o forecast",
    "no_dr": "w/o domain rand.",
}

COLORS = {
    "hac_ppo": "#C0392B",
    "ppo": "#E67E22",
    "apf": "#2E86C1",
    "dwa": "#27AE60",
    "astar": "#8E44AD",
    "rrtstar": "#A0522D",
    "mpc": "#16A085",
    "ppo_shield": "#D68910",
    "ppo_shield_pred": "#8E44AD",
    "no_shield": "#7F8C8D",
    "no_smooth": "#B7950B",
    "no_weather": "#5D6D7E",
    "no_lagrangian": "#AF7AC5",
    "small": "#EC7063",
    "no_cvar": "#6C3483",
    "no_predictor": "#B03A2E",
    "no_dr": "#1ABC9C",
}


def set_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Times New Roman"],
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.titlesize": 10,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.linewidth": 0.8,
            "grid.linewidth": 0.4,
            "grid.alpha": 0.35,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _save(fig, out_dir: Path, name: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def _seed_means(df: pd.DataFrame, metric: str, method_col: str = "method") -> Dict[str, np.ndarray]:
    out = {}
    for m, g in df.groupby(method_col):
        out[str(m)] = g.groupby("seed")[metric].mean().to_numpy(dtype=float)
    return out


def _mean_std(df: pd.DataFrame, metric: str, method: str, method_col: str = "method"):
    arr = _seed_means(df[df[method_col] == method], metric, method_col).get(method)
    if arr is None or len(arr) == 0:
        return np.nan, np.nan
    return float(np.mean(arr)), float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0


# --------------------------------------------------------------------------- #
# Training convergence
# --------------------------------------------------------------------------- #
def plot_training_curves(train_eval: pd.DataFrame, variants: Sequence[str], out_dir: Path) -> None:
    set_style()
    metrics = ["success", "intrusion_rate", "min_clearance_km", "return"]
    titles = ["Success rate", "Hazard intrusion rate", "Minimum clearance (km)", "Raw episode return"]
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.0))
    for ax, metric, title in zip(axes.ravel(), metrics, titles):
        for v in variants:
            g = train_eval[train_eval["variant"] == v]
            if g.empty:
                continue
            agg = g.groupby("step")[metric].agg(["mean", "std", "count"]).reset_index()
            x = agg["step"].to_numpy() / 1000.0
            y = agg["mean"].to_numpy()
            s = agg["std"].to_numpy(dtype=float)
            n = np.maximum(agg["count"].to_numpy(dtype=float), 1)
            ci = 1.96 * s / np.sqrt(n)
            color = COLORS.get(v, None)
            ax.plot(x, y, label=METHOD_LABELS.get(v, v), color=color, lw=1.5)
            ax.fill_between(x, y - ci, y + ci, color=color, alpha=0.13, linewidth=0)
        ax.set_xlabel("Environment steps ($\\times 10^3$)")
        ax.set_title(title)
        ax.grid(True)
    axes[0, 0].set_ylim(-0.03, 1.03)
    axes[0, 1].set_ylim(bottom=0.0)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(4, len(labels)), frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    _save(fig, out_dir, "fig_training_convergence")


# --------------------------------------------------------------------------- #
# Main comparison
# --------------------------------------------------------------------------- #
def plot_main_comparison(df: pd.DataFrame, methods: Sequence[str], out_dir: Path) -> None:
    set_style()
    metrics = ["success", "intrusion_rate", "cvar_hazard", "cvar_clearance_km", "worst5_clearance_km", "energy_wh"]
    fig, axes = plt.subplots(2, 3, figsize=(8.8, 5.0))
    x = np.arange(len(methods))
    for ax, metric in zip(axes.ravel(), metrics):
        means, stds = [], []
        for m in methods:
            mu, sd = _mean_std(df, metric, m)
            means.append(mu)
            stds.append(sd)
        colors = [COLORS.get(m, "#7F8C8D") for m in methods]
        ax.bar(x, means, yerr=stds, capsize=2.5, color=colors, edgecolor="black", linewidth=0.4, alpha=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels([METHOD_LABELS.get(m, m) for m in methods], rotation=32, ha="right")
        ax.set_title(METRIC_LABELS.get(metric, metric))
        ax.grid(True, axis="y")
    fig.tight_layout()
    _save(fig, out_dir, "fig_main_comparison")


def plot_pareto(df: pd.DataFrame, methods: Sequence[str], out_dir: Path) -> None:
    set_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0))
    pairs = [("energy_wh", "Success rate"), ("jerk_rms", "Success rate")]
    for ax, (metric, ylab) in zip(axes, pairs):
        for m in methods:
            arr = _seed_means(df[df["method"] == m], "success", "method").get(m)
            if arr is None:
                continue
            x = df[df["method"] == m][metric].mean()
            y = float(np.mean(arr))
            ax.scatter(x, y, s=45, color=COLORS.get(m, "#7F8C8D"), edgecolor="black", linewidth=0.4, label=METHOD_LABELS.get(m, m))
        ax.set_xlabel(METRIC_LABELS.get(metric, metric))
        ax.set_ylabel(ylab)
        ax.grid(True)
    axes[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    _save(fig, out_dir, "fig_pareto")


# --------------------------------------------------------------------------- #
# Ablation / generalisation / robustness
# --------------------------------------------------------------------------- #
def plot_ablation(df: pd.DataFrame, variants: Sequence[str], out_dir: Path) -> None:
    set_style()
    metrics = ["success", "intrusion_rate", "cvar_hazard", "jerk_rms"]
    fig, axes = plt.subplots(1, 4, figsize=(9.6, 2.9))
    x = np.arange(len(variants))
    for ax, metric in zip(axes, metrics):
        means, stds = [], []
        for v in variants:
            mu, sd = _mean_std(df, metric, v)
            means.append(mu)
            stds.append(sd)
        ax.bar(x, means, yerr=stds, capsize=2.5, color=[COLORS.get(v, "#7F8C8D") for v in variants], edgecolor="black", linewidth=0.4)
        ax.set_xticks(x)
        ax.set_xticklabels([METHOD_LABELS.get(v, v) for v in variants], rotation=38, ha="right")
        ax.set_title(METRIC_LABELS.get(metric, metric))
        ax.grid(True, axis="y")
    fig.tight_layout()
    _save(fig, out_dir, "fig_ablation")


def plot_generalization(df: pd.DataFrame, methods: Sequence[str], splits: Sequence[str], out_dir: Path) -> None:
    set_style()
    split_labels = {
        "test_id": "In-distribution",
        "ood_lwc": "High-LWC OOD",
        "ood_wind": "Strong-wind OOD",
        "ood_combo": "Combined OOD",
    }
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0))
    width = 0.8 / max(len(methods), 1)
    for ax, metric in zip(axes, ["success", "intrusion_rate"]):
        for i, m in enumerate(methods):
            means, stds = [], []
            for sp in splits:
                sub = df[(df["method"] == m) & (df["split"] == sp)]
                if sub.empty:
                    means.append(np.nan); stds.append(0); continue
                arr = sub.groupby("seed")[metric].mean().to_numpy(dtype=float)
                means.append(float(np.mean(arr))); stds.append(float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0)
            x = np.arange(len(splits)) + (i - (len(methods) - 1) / 2) * width
            ax.bar(x, means, width=width, yerr=stds, capsize=2, color=COLORS.get(m, "#7F8C8D"), edgecolor="black", linewidth=0.35, label=METHOD_LABELS.get(m, m))
        ax.set_xticks(np.arange(len(splits)))
        ax.set_xticklabels([split_labels.get(s, s) for s in splits], rotation=22, ha="right")
        ax.set_title(METRIC_LABELS.get(metric, metric))
        ax.grid(True, axis="y")
        if metric == "success":
            ax.set_ylim(-0.03, 1.03)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    _save(fig, out_dir, "fig_generalization")


def plot_robustness(df: pd.DataFrame, out_dir: Path) -> None:
    set_style()
    axes_labels = {
        "sensor_noise": ("Sensor noise scale", "Noise factor"),
        "wind": ("Wind / gust scale", "Wind factor"),
        "latency": ("Injected inference delay (ms)", "Delay (ms)"),
        "delay": ("Sensor delay (steps)", "Delay (steps)"),
    }
    axes_list = [a for a in ["sensor_noise", "wind", "latency"] if a in set(df["axis"])]
    fig, axs = plt.subplots(1, len(axes_list), figsize=(2.6 * len(axes_list), 2.7))
    if len(axes_list) == 1:
        axs = [axs]
    for ax, axis_name in zip(axs, axes_list):
        sub_axis = df[df["axis"] == axis_name]
        for m, g in sub_axis.groupby("method"):
            agg = g.groupby("level").agg({"success": ["mean", "std"], "intrusion_rate": ["mean", "std"]}).reset_index()
            x = agg["level"].to_numpy(dtype=float)
            y = agg[("success", "mean")].to_numpy(dtype=float)
            s = agg[("success", "std")].to_numpy(dtype=float)
            ax.plot(x, y, marker="o", ms=3.5, lw=1.4, color=COLORS.get(m, "#7F8C8D"), label=METHOD_LABELS.get(m, m))
            ax.fill_between(x, y - s, y + s, color=COLORS.get(m, "#7F8C8D"), alpha=0.12, linewidth=0)
        xlab, _ = axes_labels.get(axis_name, (axis_name, ""))
        ax.set_xlabel(xlab)
        ax.set_ylabel("Success rate")
        ax.set_ylim(-0.03, 1.03)
        ax.grid(True)
    axs[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    _save(fig, out_dir, "fig_robustness")


def plot_realtime(df: pd.DataFrame, out_dir: Path) -> None:
    set_style()
    methods = [m for m in df["method"].unique()]
    freqs = sorted(df["control_hz"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    width = 0.8 / max(len(methods), 1)
    for ax, metric in zip(axes, ["success", "intrusion_rate"]):
        for i, m in enumerate(methods):
            means, stds = [], []
            for hz in freqs:
                g = df[(df["method"] == m) & (df["control_hz"] == hz)]
                arr = g.groupby("seed")[metric].mean().to_numpy(dtype=float) if not g.empty else np.array([])
                means.append(float(np.mean(arr)) if arr.size else np.nan)
                stds.append(float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0)
            x = np.arange(len(freqs)) + (i - (len(methods) - 1) / 2) * width
            ax.bar(x, means, width=width, yerr=stds, capsize=2, color=COLORS.get(m, "#7F8C8D"),
                   edgecolor="black", linewidth=0.35, label=METHOD_LABELS.get(m, m))
        ax.set_xlabel("Control frequency (Hz)")
        ax.set_title("Success rate" if metric == "success" else "Hazard intrusion rate")
        ax.grid(True, axis="y")
        ax.set_xticks(np.arange(len(freqs)))
        ax.set_xticklabels([f"{int(h)}" for h in freqs])
    axes[0].set_ylim(-0.03, 1.03)
    axes[1].set_ylim(bottom=0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    _save(fig, out_dir, "fig_realtime")


def plot_latency(df: pd.DataFrame, out_dir: Path) -> None:
    set_style()
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    names = df["model"].tolist()
    vals = df["latency_mean_ms"].to_numpy(dtype=float)
    p95 = df["latency_p95_ms"].to_numpy(dtype=float)
    x = np.arange(len(names))
    palette = ["#C0392B", "#E67E22", "#2E86C1", "#16A085", "#8E44AD"]
    colors = [palette[i % len(palette)] for i in range(len(names))]
    ax.bar(x, vals, yerr=[np.zeros_like(vals), p95 - vals], capsize=3, color=colors, edgecolor="black", linewidth=0.4)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=18, ha="right")
    ax.set_ylabel("Inference latency (ms, log)")
    ax.grid(True, axis="y")
    for xi, v, p in zip(x, vals, p95):
        ax.text(xi, v * 1.12, f"{v:.2f}", ha="center", va="bottom", fontsize=7)
    fig.tight_layout()
    _save(fig, out_dir, "fig_latency")


# --------------------------------------------------------------------------- #
# Scenario / trajectory / architecture
# --------------------------------------------------------------------------- #
def plot_scenario_and_trajectory(
    atmosphere,
    trajectories: Dict[str, np.ndarray],
    out_dir: Path,
    z_slice: float = 2.0,
) -> None:
    set_style()
    xs = np.linspace(0, 18, 181)
    ys = np.linspace(-8, 8, 161)
    X, Y = np.meshgrid(xs, ys)
    pts = np.stack([X.ravel(), Y.ravel(), np.full(X.size, z_slice)], axis=1)
    haz = atmosphere.hazard(pts, 0).reshape(X.shape)
    terrain = atmosphere.terrain_height(np.stack([X.ravel(), Y.ravel()], axis=1)).reshape(X.shape)
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.2), gridspec_kw={"width_ratios": [1.45, 1.0]})
    ax = axes[0]
    cf = ax.contourf(X, Y, haz, levels=np.linspace(0, 1, 11), cmap="YlOrRd", alpha=0.85)
    cs = ax.contour(X, Y, terrain, levels=6, colors="k", linewidths=0.45, alpha=0.6)
    ax.clabel(cs, inline=True, fontsize=5)
    ax.plot([1, 16], [0, 0], "k--", lw=0.9, label="Nominal route")
    for name, traj in trajectories.items():
        if traj is None or len(traj) < 2:
            continue
        ax.plot(traj[:, 0], traj[:, 1], color=COLORS.get(name, None), lw=1.4, label=METHOD_LABELS.get(name, name))
    ax.set_xlabel("x (km)")
    ax.set_ylabel("y (km)")
    ax.set_title(f"Hazard field at z = {z_slice:.1f} km")
    ax.set_aspect("equal", adjustable="box")
    ax.plot([], [], color="k", lw=0.6, alpha=0.6, label="Terrain elevation (km)")
    ax.legend(frameon=False, fontsize=6.5, loc="lower left")
    cb = fig.colorbar(cf, ax=ax, fraction=0.045, pad=0.02)
    cb.set_label("Hazard severity")
    ax2 = axes[1]
    for name, traj in trajectories.items():
        if traj is None or len(traj) < 2:
            continue
        t = np.arange(len(traj))
        ax2.plot(traj[:, 0], traj[:, 2], color=COLORS.get(name, None), lw=1.3, label=METHOD_LABELS.get(name, name))
    ax2.set_xlabel("x (km)")
    ax2.set_ylabel("z (km)")
    ax2.set_title("Altitude profile")
    ax2.grid(True)
    fig.tight_layout()
    _save(fig, out_dir, "fig_scenario_trajectories")


def plot_architecture(out_dir: Path) -> None:
    set_style()
    fig, ax = plt.subplots(figsize=(8.2, 3.3))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4)
    ax.axis("off")
    boxes = [
        (0.20, 2.35, 1.45, 0.95, "Onboard sensors\nradar / lidar\nIMU / GNSS", "#D6EAF8"),
        (1.85, 2.35, 1.90, 0.95, "Edge module\nCNN + GRU forecast\nHAC-PPO + shield", "#FADBD8"),
        (3.95, 2.35, 1.30, 0.95, "Flight controller\ninner loop 50 Hz", "#D5F5E3"),
        (5.45, 2.35, 1.15, 0.95, "Actuators\nsurface / throttle", "#FCF3CF"),
        (6.80, 2.35, 1.55, 0.95, "UAV dynamics\nwind / icing / heat", "#E8DAEF"),
        (4.10, 0.65, 2.10, 0.85, "Ground station\nmission upload &\ntelemetry only", "#EAECEE"),
    ]
    for x, y, w, h, text, color in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.08", facecolor=color, edgecolor="black", linewidth=0.7))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=6.3)
    arrows = [
        (1.65, 2.82, 1.85, 2.82),
        (3.75, 2.82, 3.95, 2.82),
        (5.25, 2.82, 5.45, 2.82),
        (6.60, 2.82, 6.80, 2.82),
        (7.55, 2.35, 3.40, 1.55),
    ]
    for x1, y1, x2, y2 in arrows:
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=9, lw=0.8, color="black"))
    ax.text(5.0, 1.62, "state estimate + delayed\nsensor scan", ha="center", va="center", fontsize=6.5, style="italic")
    ax.text(4.55, 3.50, "outer local-correction loop: 1 Hz", ha="center", va="center", fontsize=6.3, style="italic")
    ax.text(4.55, 3.78, "Onboard perception–inference–correction loop", ha="center", va="center", fontsize=8.5, weight="bold")
    _save(fig, out_dir, "fig_system_architecture")
