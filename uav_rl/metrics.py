"""Aggregation, significance testing and LaTeX table helpers."""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats

# Metrics where larger is better.
HIGHER_BETTER = {
    "success": True,
    "safe_success": True,
    "window_ok": True,
    "min_clearance_km": True,
    "min_terrain_clearance_km": True,
    "energy_wh": False,
    "path_length_km": False,
    "arrival_time": False,
    "time": False,
    "hazard_mean": False,
    "intrusion_rate": False,
    "severe_rate": False,
    "jerk_rms": False,
    "curvature_mean": False,
    "corrections": False,
    "shield_rate": False,
    "action_time_mean_ms": False,
    "action_time_p95_ms": False,
    "cvar_hazard": False,
    "cvar_clearance_km": True,
    "worst5_clearance_km": True,
}

METRIC_LABELS = {
    "success": "Success rate",
    "safe_success": "Safe success rate",
    "intrusion_rate": "Hazard intrusion rate",
    "severe_rate": "Severe intrusion rate",
    "min_clearance_km": "Min. clearance (km)",
    "hazard_mean": "Mean hazard exposure",
    "path_length_km": "Path length (km)",
    "energy_wh": "Energy (Wh)",
    "arrival_time": "Arrival time (s)",
    "time": "Mission time (s)",
    "jerk_rms": "RMS jerk (m/s$^3$)",
    "curvature_mean": "Mean curvature (1/m)",
    "corrections": "Correction events",
    "window_ok": "Window retention",
    "shield_rate": "Shield intervention rate",
    "action_time_mean_ms": "Inference latency (ms)",
    "cvar_hazard": "CVaR$_{0.9}$ hazard",
    "cvar_clearance_km": "CVaR$_{0.9}$ clearance (km)",
    "worst5_clearance_km": "Worst-5\\% clearance (km)",
}


def load_rows(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def per_seed_means(df: pd.DataFrame, metric: str, method_col: str = "method") -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    for method, g in df.groupby(method_col):
        seed_means = g.groupby("seed")[metric].mean().sort_index()
        out[str(method)] = seed_means.to_numpy(dtype=float)
    return out


def summarize(
    df: pd.DataFrame,
    metric: str,
    methods: Sequence[str],
    method_col: str = "method",
) -> Dict[str, Dict[str, float]]:
    """Mean and standard deviation of per-seed means (n = number of seeds)."""
    out: Dict[str, Dict[str, float]] = {}
    seed_means = per_seed_means(df, metric, method_col)
    for m in methods:
        arr = seed_means.get(m)
        if arr is not None:
            arr = arr[np.isfinite(arr)]
        if arr is None or len(arr) == 0:
            out[m] = {"mean": float("nan"), "std": float("nan"), "n": 0}
        else:
            out[m] = {"mean": float(np.mean(arr)), "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0, "n": int(len(arr))}
    return out


def paired_tests(
    df: pd.DataFrame,
    metric: str,
    reference: str,
    methods: Sequence[str],
    method_col: str = "method",
    alpha: float = 0.05,
) -> Dict[str, Dict[str, float]]:
    """Paired Wilcoxon signed-rank and t-tests on per-seed means, Holm-corrected."""
    seed_means = per_seed_means(df, metric, method_col)
    ref = seed_means.get(reference)
    results: Dict[str, Dict[str, float]] = {}
    raw_p: List[Tuple[str, float, float]] = []
    for m in methods:
        if m == reference:
            continue
        arr = seed_means.get(m)
        if arr is None or ref is None or len(arr) != len(ref):
            results[m] = {"p_wilcoxon": float("nan"), "p_ttest": float("nan"), "cohen_dz": float("nan"), "p_holm": float("nan")}
            continue
        mask = np.isfinite(arr) & np.isfinite(ref)
        arr = arr[mask]
        ref_m = ref[mask]
        if len(arr) < 3:
            results[m] = {"p_wilcoxon": float("nan"), "p_ttest": float("nan"), "cohen_dz": float("nan"), "p_holm": float("nan")}
            continue
        diff = arr - ref_m
        if np.allclose(diff, 0.0):
            p_w = 1.0
        else:
            try:
                p_w = float(stats.wilcoxon(arr, ref_m, zero_method="zsplit").pvalue)
            except Exception:
                p_w = 1.0
        try:
            p_t = float(stats.ttest_rel(arr, ref_m).pvalue)
        except Exception:
            p_t = 1.0
        sd = float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0
        dz = float(np.mean(diff) / sd) if sd > 1e-12 else float("inf") if abs(np.mean(diff)) > 1e-12 else 0.0
        results[m] = {"p_wilcoxon": p_w, "p_ttest": p_t, "cohen_dz": dz, "p_holm": 1.0}
        raw_p.append((m, p_w, dz))
    # Holm correction over the methods tested for this metric.
    if raw_p:
        ordered = sorted(raw_p, key=lambda x: x[1])
        k = len(ordered)
        prev = 0.0
        for i, (m, p, dz) in enumerate(ordered):
            adj = min(1.0, (k - i) * p)
            adj = max(adj, prev)
            prev = adj
            results[m]["p_holm"] = float(adj)
    return results


def significance_marker(p: float) -> str:
    if not np.isfinite(p):
        return ""
    if p < 0.001:
        return "$^{***}$"
    if p < 0.01:
        return "$^{**}$"
    if p < 0.05:
        return "$^{*}$"
    return ""


def format_mean_std(mean: float, std: float, decimals: int = 3) -> str:
    if not np.isfinite(mean):
        return "--"
    return f"{mean:.{decimals}f} $\\pm$ {std:.{decimals}f}"


def to_latex(
    df: pd.DataFrame,
    metrics: Sequence[str],
    methods: Sequence[str],
    reference: str,
    caption: str,
    label: str,
    decimals: int = 3,
    method_labels: Dict[str, str] | None = None,
    alpha: float = 0.05,
) -> str:
    method_labels = method_labels or {}
    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        "\\begin{tabular}{l" + "c" * len(metrics) + "}",
        "\\toprule",
        "Method & " + " & ".join(METRIC_LABELS.get(m, m) for m in metrics) + " \\\\",
        "\\midrule",
    ]
    # Holm family = all non-reference methods in the table, so that the
    # correction factor is the number of comparisons actually reported.
    family_p = {
        metric: paired_tests(df, metric, reference, list(methods), alpha=alpha)
        for metric in metrics
    }
    for method in methods:
        name = method_labels.get(method, method.replace("_", "\\_"))
        cells = []
        for metric in metrics:
            s = summarize(df, metric, [method])[method]
            p = 1.0
            if method != reference:
                p = family_p[metric].get(method, {}).get("p_holm", 1.0)
            marker = significance_marker(p) if method != reference else ""
            cells.append(format_mean_std(s["mean"], s["std"], decimals) + marker)
        lines.append(f"{name} & " + " & ".join(cells) + " \\\\")
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\vspace{2pt}",
        "\\parbox{0.95\\textwidth}{\\footnotesize Mean $\\pm$ standard deviation over the reported seed protocol (10 seeds for the main comparison, 5 for ablations). "
        f"Significance markers refer to Holm-corrected paired Wilcoxon tests against {method_labels.get(reference, reference)} "
        f"with the family size set to all {max(1, len(methods) - 1)} non-reference methods: "
        "$^{*}p<0.05$, $^{**}p<0.01$, $^{***}p<0.001$.}",
        "\\end{table*}",
    ]
    return "\n".join(lines)


def write_csv(df: pd.DataFrame, path: str) -> None:
    df.to_csv(path, index=False)
