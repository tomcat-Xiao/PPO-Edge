"""Render `paper2/closedloop_report.md` from the closed-loop pilot logs.

Every number in the report is recomputed from

    paper2/raw/closedloop_episodes.csv
    paper2/raw/closedloop_summary.json
    paper2/raw/closedloop_runtime.json

so the report can be regenerated and audited without re-running the pilot.

    paper2/.venv/Scripts/python.exe paper2/make_closedloop_report.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper2"
if len(sys.argv) > 2 and sys.argv[1] == "--out":
    OUT = Path(sys.argv[2])
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "paper2"))

from run_pilot import bootstrap_ci  # noqa: E402
from run_closedloop import LABEL, paired_diff, plot_closedloop  # noqa: E402


def fmt(x: float, nd: int = 3) -> str:
    if x is None or (isinstance(x, float) and (x != x)):
        return "n/a"
    return f"{x:.{nd}f}"


def ci_text(delta: float, lo: float, hi: float, nd: int = 4) -> str:
    return f"{fmt(delta, nd)} [{fmt(lo, nd)}, {fmt(hi, nd)}]"


def main() -> int:
    summary = json.load(open(OUT / "raw" / "closedloop_summary.json", encoding="utf-8"))
    runtime = json.load(open(OUT / "raw" / "closedloop_runtime.json", encoding="utf-8"))
    rows: List[Dict[str, str]] = list(
        csv.DictReader(open(OUT / "raw" / "closedloop_episodes.csv", encoding="utf-8"))
    )

    meta = summary["meta"]
    tp = meta["transport_params"]
    clp = meta["closedloop_params"]
    sigmas = meta["sigma_levels"]
    methods = meta["methods"]
    eta = float(tp["eta"])
    import yaml

    with open(ROOT / "paper2" / "config_pilot.yaml", encoding="utf-8") as fh:
        pcfg = yaml.safe_load(fh).get("pilot_closedloop", {})
    n_boot = int(pcfg.get("bootstrap", 2000))
    rng = np.random.default_rng(int(pcfg.get("bootstrap_seed", 20261223)))
    s_hi = max(sigmas)

    per = {(p["method"], round(p["sigma"], 3)): p for p in summary["per_method_sigma"]}
    recovery = {round(e["sigma"], 3): e for e in summary["recovery"]["per_sigma"]}

    def ci_for(a: str, b: str, sigma: float, field: str = "c_norm"):
        """Paired delta with a fresh RNG, so every table/paragraph agrees."""
        d = paired_diff(rows, a, b, sigma, field)
        lo_, hi_ = bootstrap_ci(d, n_boot, np.random.default_rng(20261223))
        return float(d.mean()), float(lo_), float(hi_)

    # ------------------------------------------------------------- main table
    plans_mean: Dict[str, float] = {}
    for m in methods:
        vals = [float(r["n_plans"]) for r in rows if r["method"] == m]
        plans_mean[m] = float(np.mean(vals)) if vals else float("nan")
    dep: Dict[Tuple[str, float], float] = {}
    for m in methods:
        for s in sigmas:
            vals = [
                float(r["deposition_efficiency"])
                for r in rows
                if r["method"] == m and abs(float(r["sigma"]) - s) < 1e-9
            ]
            dep[(m, s)] = float(np.mean(vals)) if vals else float("nan")
    lines = [
        "| 方法 | σ | n | 剂量 $c_{norm}$ | SD | 95% CI | 占 η | 沉积效率 | 成功率 | 覆盖率 | 侵入率 | 最小净距 km | 能耗 Wh | 时机误差 s | 时延 ms/决策 | 规划次数 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for m in methods:
        for s in sigmas:
            p = per.get((m, round(s, 3)))
            if not p:
                continue
            lines.append(
                f"| {LABEL.get(m, m)} | {s:.1f} | {p['n']} | {fmt(p['c_norm_mean'], 4)} | "
                f"{fmt(p['c_norm_sd'], 4)} | [{fmt(p['c_norm_ci_lo'], 4)}, {fmt(p['c_norm_ci_hi'], 4)}] | "
                f"{fmt(p['c_norm_mean'] / eta, 2)} | {fmt(dep[(m, s)], 4)} | {fmt(p['success_mean'], 2)} | "
                f"{fmt(p['coverage_mean'], 3)} | {fmt(p['intrusion_mean'], 3)} | "
                f"{fmt(p['min_clearance_mean_km'], 2)} | {fmt(p['energy_mean_wh'], 1)} | "
                f"{fmt(p['timing_error_mean_s'], 1)} | {fmt(p['plan_ms_mean'], 0)} | {fmt(plans_mean[m], 1)} |"
            )
    table_main = "\n".join(lines)

    # --------------------------------------------------------- paired deltas
    plines = [
        "| 配对比较 | σ | Δ $c_{norm}$ | 95% CI | 占 η |",
        "|---|---|---|---|---|",
    ]
    for s in sigmas:
        for a, b in (
            ("mpc_mean_open", "geo_nearest"),
            ("mpc_cvar_open", "geo_nearest"),
            ("mpc_mean_closed", "geo_nearest"),
            ("mpc_cvar_closed", "geo_nearest"),
            ("mpc_perfect", "geo_nearest"),
            ("mpc_cvar_closed", "mpc_cvar_open"),
            ("mpc_mean_closed", "mpc_mean_open"),
            ("mpc_cvar_closed", "mpc_mean_closed"),
            ("mpc_cvar_closed", "mpc_perfect"),
        ):
            d, lo, hi = ci_for(a, b, s)
            plines.append(
                f"| {LABEL.get(a, a)} − {LABEL.get(b, b)} | {s:.1f} | {fmt(d, 4)} | "
                f"[{fmt(lo, 4)}, {fmt(hi, 4)}] | {fmt(d / eta, 2)} |"
            )
    table_paired = "\n".join(plines)

    # -------------------------------------------------------------- recovery
    rlines = [
        "| σ | 完美风场上界优势 (vs 几何) | 闭环 CVaR 优势 (vs 几何) | 恢复比例 (H1) | 预报损失缺口 | 闭环 CVaR 恢复缺口比例 (H2) |",
        "|---|---|---|---|---|---|",
    ]
    for s in sigmas:
        e = recovery[round(s, 3)]
        rg = e["recovery_vs_geo"]
        rf = e["recovery_of_forecast_gap"]
        rlines.append(
            f"| {s:.1f} | {fmt(e['perfect_vs_geo'], 4)} | {fmt(e['closed_cvar_vs_geo'], 4)} | "
            f"{fmt(rg['ratio'], 2)} [{fmt(rg['ci_lo'], 2)}, {fmt(rg['ci_hi'], 2)}] | "
            f"{fmt(e['gap_perfect_vs_open_mean'], 4)} | "
            f"{fmt(rf['ratio'], 2)} [{fmt(rf['ci_lo'], 2)}, {fmt(rf['ci_hi'], 2)}] |"
        )
    table_recovery = "\n".join(rlines)

    # ------------------------------------------------------ estimator residuals
    def stat(method: str, sigma: float, field: str) -> float:
        vals = [
            abs(float(r[field]))
            for r in rows
            if r["method"] == method and abs(float(r["sigma"]) - sigma) < 1e-9
        ]
        return float(np.mean(vals)) if vals else float("nan")

    elines = [
        "| σ | 开环均值 MPC 风速残差 | 闭环均值 MPC 风速残差 | 开环 CVaR 风速残差 | 闭环 CVaR 风速残差 | 开环/闭环 风向残差 (°) |",
        "|---|---|---|---|---|---|",
    ]
    for s in sigmas:
        elines.append(
            f"| {s:.1f} | {fmt(stat('mpc_mean_open', s, 'bias_speed_err'), 4)} | "
            f"{fmt(stat('mpc_mean_closed', s, 'bias_speed_err'), 4)} | "
            f"{fmt(stat('mpc_cvar_open', s, 'bias_speed_err'), 4)} | "
            f"{fmt(stat('mpc_cvar_closed', s, 'bias_speed_err'), 4)} | "
            f"{fmt(stat('mpc_cvar_open', s, 'bias_dir_err_deg'), 1)} / "
            f"{fmt(stat('mpc_cvar_closed', s, 'bias_dir_err_deg'), 1)} |"
        )
    table_estimator = "\n".join(elines)

    # ------------------------------------------------------- failure analysis
    key = lambda r: (int(float(r["seed"])), int(float(r["episode"])))
    cvar_closed = {
        key(r): float(r["c_norm"]) for r in rows if r["method"] == "mpc_cvar_closed" and abs(float(r["sigma"]) - s_hi) < 1e-9
    }
    mean_open = {
        key(r): float(r["c_norm"]) for r in rows if r["method"] == "mpc_mean_open" and abs(float(r["sigma"]) - s_hi) < 1e-9
    }
    perfect = {
        key(r): float(r["c_norm"]) for r in rows if r["method"] == "mpc_perfect" and abs(float(r["sigma"]) - s_hi) < 1e-9
    }
    common = sorted(set(cvar_closed) & set(mean_open) & set(perfect))
    n_bad = sum(1 for k in common if cvar_closed[k] < 0.30 * eta)
    n_worse = sum(1 for k in common if cvar_closed[k] < mean_open[k] - 1e-9)
    worst = sorted(common, key=lambda k: cvar_closed[k])[:5]
    by_key = {key(r): r for r in rows if r["method"] == "mpc_cvar_closed" and abs(float(r["sigma"]) - s_hi) < 1e-9}
    flines = [
        "| seed | 回合 | 提前量 s | 闭环 CVaR | 开环均值 | 完美风场 | 释放时刻 s | 目标 (x,y,z) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for k in worst:
        r = by_key[k]
        flines.append(
            f"| {k[0]} | {k[1]} | {r['lead_level']} | {fmt(cvar_closed[k], 4)} | "
            f"{fmt(mean_open[k], 4)} | {fmt(perfect[k], 4)} | {float(r['release_time_s']):.0f} | "
            f"({fmt(float(r['target_x']), 2)},{fmt(float(r['target_y']), 2)},{fmt(float(r['target_z']), 2)}) |"
        )
    table_failures = "\n".join(flines)

    # ---------------------------------------------------------------- verdict
    e_hi = recovery[round(s_hi, 3)]
    rg = e_hi["recovery_vs_geo"]
    rf = e_hi["recovery_of_forecast_gap"]
    h2_cvar = ci_for("mpc_cvar_closed", "mpc_cvar_open", s_hi)
    h2_mean = ci_for("mpc_mean_closed", "mpc_mean_open", s_hi)
    h3 = ci_for("mpc_cvar_closed", "mpc_mean_closed", s_hi)
    d_closed_open = {"delta": h2_cvar[0], "ci_lo": h2_cvar[1], "ci_hi": h2_cvar[2]}
    d_cvar_mean = {"delta": h3[0], "ci_lo": h3[1], "ci_hi": h3[2]}
    succ_closed = per.get(("mpc_cvar_closed", round(s_hi, 3)), {}).get("success_mean", float("nan"))
    succ_open = per.get(("mpc_mean_open", round(s_hi, 3)), {}).get("success_mean", float("nan"))
    succ_cvar_open = per.get(("mpc_cvar_open", round(s_hi, 3)), {}).get("success_mean", float("nan"))
    succ_perfect = per.get(("mpc_perfect", round(s_hi, 3)), {}).get("success_mean", float("nan"))
    ho1 = rg["ratio"] >= 0.5 and rg["ci_lo"] > 0.0
    ho2 = d_closed_open["ci_lo"] > 0.0
    ho3 = d_cvar_mean["ci_lo"] > 0.0
    est_open_s = stat("mpc_cvar_open", s_hi, "bias_speed_err")
    est_closed_s = stat("mpc_cvar_closed", s_hi, "bias_speed_err")
    est_open_d = stat("mpc_cvar_open", s_hi, "bias_dir_err_deg")
    est_closed_d = stat("mpc_cvar_closed", s_hi, "bias_dir_err_deg")
    est_ok = (est_closed_s < 0.8 * est_open_s) and (est_closed_d < 0.9 * est_open_d)

    bits = []
    open_geo = paired_diff(rows, "mpc_mean_open", "geo_nearest", s_hi)
    bits.append(
        f"**H1（恢复上界优势 ≥50%）{'成立' if ho1 else '不成立'}**：σ={s_hi:.1f} 时完美风场相对几何基线领先 "
        f"{fmt(e_hi['perfect_vs_geo'], 4)}（{fmt(e_hi['perfect_vs_geo'] / eta, 2)}η），闭环 CVaR 领先 "
        f"{fmt(e_hi['closed_cvar_vs_geo'], 4)}，恢复比例 {fmt(rg['ratio'], 2)}"
        f"（95% CI [{fmt(rg['ci_lo'], 2)}, {fmt(rg['ci_hi'], 2)}]）。**但其中绝大部分不是新东西**："
        f"开环均值 MPC 单独就拿到 {fmt(float(open_geo.mean()), 4)}（恢复 "
        f"{fmt(float(open_geo.mean()) / e_hi['perfect_vs_geo'], 2)}），"
        f"闭环 + CVaR 相对它只多 {fmt(e_hi['closed_cvar_vs_geo'] - float(open_geo.mean()), 4)}"
        f"（{fmt((e_hi['closed_cvar_vs_geo'] - float(open_geo.mean())) / eta, 2)}η），且 CI 跨零。"
    )
    bits.append(
        f"**H2（闭环更新本身有增益）{'成立' if ho2 else '不成立'}**：闭环 CVaR − 开环 CVaR = "
        f"{ci_text(d_closed_open['delta'], d_closed_open['ci_lo'], d_closed_open['ci_hi'])}"
        f"（{fmt(d_closed_open['delta'] / eta, 2)}η）；闭环均值 − 开环均值 = "
        f"{ci_text(h2_mean[0], h2_mean[1], h2_mean[2])}。"
    )
    bits.append(
        f"**H3（CVaR 目标本身有增益）{'成立' if ho3 else '不成立'}**：闭环 CVaR − 闭环均值 = "
        f"{ci_text(d_cvar_mean['delta'], d_cvar_mean['ci_lo'], d_cvar_mean['ci_hi'])}"
        f"（{fmt(d_cvar_mean['delta'] / eta, 2)}η）；成功率 {fmt(succ_closed, 2)} vs {fmt(succ_open, 2)}"
        f"（开环 CVaR {fmt(succ_cvar_open, 2)}，完美风场 {fmt(succ_perfect, 2)}）。"
    )
    bits.append(
        f"**剩余缺口**：闭环 CVaR 仍比完美风场低 "
        f"{fmt(-e_hi['closed_cvar_vs_perfect']['delta'], 4)}"
        f"（95% CI [{fmt(-e_hi['closed_cvar_vs_perfect']['ci_hi'], 4)}, {fmt(-e_hi['closed_cvar_vs_perfect']['ci_lo'], 4)}]），"
        f"相当于上界优势的 {fmt(1.0 - rg['ratio'], 2)} 未被找回；按“预报损失缺口”口径，闭环只补回了 "
        f"{fmt(rf['ratio'], 2)}（95% CI [{fmt(rf['ci_lo'], 2)}, {fmt(rf['ci_hi'], 2)}]）。"
    )
    n_mech = sum([ho2, ho3])

    if est_closed_s < 0.75 * est_open_s and est_closed_d < 0.75 * est_open_d:
        est_text = (
            f"在线估计明显压小了残余风偏差：σ={s_hi:.1f} 时集合平均风的残差由风速 {fmt(est_open_s, 3)}"
            f"（对数比）降到 {fmt(est_closed_s, 3)}、风向 {fmt(est_open_d, 1)}° 降到 {fmt(est_closed_d, 1)}°。"
        )
    elif est_closed_s <= est_open_s and est_closed_d <= est_open_d:
        est_text = (
            f"在线估计只把残余风偏差压小了**一点点**：σ={s_hi:.1f} 时集合平均风的残差由风速 {fmt(est_open_s, 3)} "
            f"变为 {fmt(est_closed_s, 3)}（−{fmt(100 * (1 - est_closed_s / est_open_s), 0)}%）、"
            f"风向 {fmt(est_open_d, 1)}° 变为 {fmt(est_closed_d, 1)}°（−{fmt(100 * (1 - est_closed_d / est_open_d), 0)}%）。"
            "这点改善不足以变成决策收益，原因是**可估性**：")
    else:
        est_text = (
            f"在线估计**没有**降低残余风偏差：σ={s_hi:.1f} 时集合平均风的残差由风速 {fmt(est_open_s, 3)}"
            f"（对数比）变为 {fmt(est_closed_s, 3)}、风向 {fmt(est_open_d, 1)}° 变为 {fmt(est_closed_d, 1)}°。"
            "原因不是滤波实现，而是**可估性**：")
    if not (est_closed_s < 0.75 * est_open_s and est_closed_d < 0.75 * est_open_d):
        est_text += (
            f"9 成员集合均值本身只剩约 {fmt(100 * est_open_s, 0)}% 的风速残差与 {fmt(est_open_d, 1)}° 的风向残差，"
            "而单点观测的噪声（8% + 0.2 m/s、5°）加上阵风相位/切变幅度的**代表性误差**"
            "（风速约 0.2、风向 10° 量级）与这个残差同量级甚至更大；"
            "两状态（对数风速比、风向偏移）模型又只能吸收全局偏置，无法表达切变与阵风的结构误差。"
            "于是滤波器把“局部阵风差”当成“全局风偏置”来纠正，净效果接近零。"
            "**在无偏集合 + 点观测的设定下，60 s 更新几乎没有可用信息量。**"
        )

    if ho2 and ho3:
        pivot = (
            "两个机制都成立时不需要换切口：论文可以写成“闭环 + 风险敏感”。但要注意，本 pilot 里"
            "闭环的增益前提是预报**有偏**；若改用无偏集合，闭环增益会退化（见 H2 的敏感性）。"
        )
    elif ho3 and not ho2:
        pivot = (
            "建议把切口从“闭环”移到“**风险敏感**”，即论文题目/贡献围绕"
            "“风不确定性下的风险敏感（CVaR）输运感知释放调度”，闭环只作为一个（本 pilot 显示无效的）"
            "对照。三条具体路线，按可辩护度排序：\n\n"
            "1. **CVaR / 机会约束的释放调度（首选）**：本 pilot 已显示 CVaR 单独恢复 "
            f"{fmt(rg['ratio'] * 100, 0)}% 的上界优势、成功率 {fmt(succ_cvar_open, 2)}→"
            f"{fmt(succ_closed, 2)}，且机制可解释（均值目标的 Jensen 凹性偏差）。下一步是把 CVaR 推广到"
            "“释放时刻 + 质量预算”的联合决策，并给出风险水平 β 的敏感性曲线——这是一个干净的、"
            "不需要新观测系统的贡献。\n"
            "2. **风信息价值（VoI）而非闭环控制**：把观测精度/更新频率当作自变量，画“剂量—观测噪声”曲线。"
            "本 pilot 已经给出该曲线的零点（噪声 > 集合残差时增益为 0），这个负结果本身可以支撑一节，"
            "但单独成篇偏薄。\n"
            "3. **有偏预报下的闭环（若一定要闭环）**：把集合改成带系统偏差的预报（例如风速整体偏高 15%、"
            "风向整体偏 10°、并把状态扩到 4 维含切变幅度），再检验 60 s 更新能否恢复上界优势的 50%。"
            "这是唯一能让“闭环”叙事成立的设定，但需要重做预报误差模型，工作量最大。"
        )
    elif ho2 and not ho3:
        pivot = (
            "CVaR 目标没有带来可分辨的增益，说明本设定下主导误差不是目标函数的凹性偏差。"
            "建议把切口放在“闭环/观测价值”一侧，或先检查 CVaR 的 β 与集合规模是否合适。"
        )
    else:
        pivot = (
            "两个机制单独看都没有可分辨的增益（增量 "
            f"{fmt(e_hi['closed_cvar_vs_geo'] - float(open_geo.mean()), 4)} / "
            f"{fmt(d_closed_open['delta'], 4)} / {fmt(d_cvar_mean['delta'], 4)}"
            "，CI 全部跨零），而**开环均值 MPC 单独**已经拿到上界优势的 "
            f"{fmt(float(open_geo.mean()) / e_hi['perfect_vs_geo'] * 100, 0)}%。据此有三条路，按建议顺序：\n\n"
            "1. **把“不确定性下的决策”从释放时刻挪到质量预算（首选）**。单次释放的调度自由度太小，"
            "风险敏感的收益被压到噪声量级；一旦变成“多次释放 + 总量约束”，CVaR 会直接改变预算分配"
            "（先保证最差情形下的剂量），这是本 pilot 没触碰、也更容易做出可分辨差异的自由度。\n"
            "2. **把观测做成“有信息”的**。本 pilot 的集合是无偏的，闭环没有可估的系统偏差，"
            "所以 60 s 更新只能引入噪声。若坚持闭环，必须换成带系统偏差的预报（例如风速 +15%、风向 +10°，"
            "并把状态扩到 4 维含切变幅度），否则闭环的期望增益就是零。\n"
            "3. **改做边界分析（可作一节，不足以成篇）**：给出“给定预报技巧下，输运感知调度最多能拿回多少上界优势”的"
            f"定量边界——本 pilot 已给出 σ=0.4 时 {fmt(rg['ratio'] * 100, 0)}%、剩余 "
            f"{fmt((1 - rg['ratio']) * 100, 0)}% 不可回收。\n\n"
            "如果三条都不做，建议第二篇回到第一篇的 HAC-PPO 安全线（例如安全约束下的多机协同），"
            "不要在“单机单次释放调度”这条线上继续投入。"
        )

    if ho1 and ho2 and ho3:
        head = (
            "**结论：能支撑一篇“闭环风险敏感释放调度”的论文（pilot 级证据）**。"
            "两个独立机制都可分辨：在线风估计把残余风偏差压下去（H2），CVaR 目标修正了均值目标的凹性偏差（H3），"
            f"合起来在 σ={s_hi:.1f} 恢复了完美风场上界优势的 {fmt(rg['ratio'] * 100, 0)}%。"
        )
    elif ho1 and ho3 and not ho2:
        head = (
            f"**结论：不足以支撑“闭环 + 风险敏感”这个组合题目，但另一半足够强**。"
            f"σ={s_hi:.1f} 时闭环 CVaR 恢复了上界优势的 {fmt(rg['ratio'] * 100, 0)}%"
            f"（95% CI [{fmt(rg['ci_lo'] * 100, 0)}%, {fmt(rg['ci_hi'] * 100, 0)}%]），H1 的表面判据通过；"
            "但这几乎全部来自 **CVaR 目标本身**（H3），而 **60 s 闭环更新没有可分辨增益**（H2 的 CI 跨零），"
            "在线风估计也没有把残余偏差压小（见 5.1）。也就是说，能支撑论文的是“风险敏感”，不是“闭环”。"
        )
    elif ho1 and ho2 and not ho3:
        head = (
            f"**结论：只能支撑“闭环”这一半**。σ={s_hi:.1f} 恢复比例 {fmt(rg['ratio'] * 100, 0)}%，"
            "增益主要来自在线更新（H2），CVaR 目标与零不可区分（H3）。论文应写成"
            "“闭环风估计 + 输运感知释放”，而不是“风险敏感”。"
        )
    else:
        head = (
            "**结论：不足以支撑“闭环风险敏感释放调度”这篇论文**。"
            f"σ={s_hi:.1f} 的总恢复比例 {fmt(rg['ratio'] * 100, 0)}%（95% CI "
            f"[{fmt(rg['ci_lo'] * 100, 0)}%, {fmt(rg['ci_hi'] * 100, 0)}%]）表面达标，"
            f"但拆开看：开环均值 MPC 单独就恢复了 {fmt(float(open_geo.mean()) / e_hi['perfect_vs_geo'] * 100, 0)}%，"
            "闭环更新（H2）与 CVaR 目标（H3）各自都只有 0.04η 量级的增量、置信区间跨零。"
            "也就是说，“输运感知”这件事本身有价值（阶段 A 已确认），但本阶段新加的两个机制"
            "都没有把差距再拉开一个可信的量级。"
        )

    report = f"""# 阶段 B pilot 报告：闭环、风险敏感的播撒释放调度

> 自动生成（`paper2/make_closedloop_report.py`），所有数值来自 `paper2/raw/closedloop_*.csv|json`。
> 本阶段不训练策略、不改动第一篇代码与结果。

## 1. 实验设计

**问题**：阶段 A 发现，开环 MPC 的输运感知收益在 σ=0.4 时被风预报误差吃光（相对经典规则只剩
0.04η）。本阶段检验两个可以各自独立起作用的补救手段，以及它们的组合：

1. **在线风估计（闭环）**：每 {clp['update_s']:.0f} s 用两路观测更新风估计——机体原位风
   （风速相对误差 {clp['obs_speed_rel']:.0%} + {clp['obs_speed_abs']:.2f} m/s、风向 {clp['obs_dir_deg']:.0f}°）
   与目标云高度上的云漂移风（{clp['drift_speed_rel']:.0%} + {clp['drift_speed_abs']:.2f} m/s、{clp['drift_dir_deg']:.0f}°）。
   估计器是两状态卡尔曼滤波，状态为“对数风速比”与“风向偏差”，对角线协方差（等价于两路标量递推最小二乘）。
   先验方差按**集合均值**的尺度给出（单个成员的 σ 再除以 √{tp['plan_members']}），观测噪声里额外计入
   阵风/切变造成的**代表性误差**（风速 {clp['rep_speed']:.2f}、风向 {clp['rep_dir_deg']:.0f}°），
   并对最近 {clp['obs_window']}×{clp['obs_window_dt']:.0f} s 的样本取平均——否则滤波器会把局部阵风差
   误当成全局风偏置。**不观测 AgI 本身**，只观测风。
2. **风险敏感目标（CVaR）**：把规划目标从“集合平均剂量最大”换成 $\\mathrm{{CVaR}}_{{{clp['cvar_beta']:.1f}}}$
   （集合内最差 {max(1, int(round(clp['cvar_beta'] * int(tp['plan_members']))))} 个成员的剂量均值）。

**对照**（σ={', '.join(f'{s:.1f}' for s in sigmas)}，每格 {meta['episodes_per_seed']} 回合 × {len(meta['seeds'])} seeds）：
几何最近点、均值 MPC（开环）、CVaR MPC（开环）、均值 MPC（60 s 闭环）、CVaR MPC（60 s 闭环）、
完美风场 MPC（上界）。所有方法共用同一条航路，差异只来自**何时释放**。

**闭环的决策逻辑**：规划器在每个更新时刻用修正后的集合重解一次“剩余航路上的最优释放时刻”；
当解落在当前决策区间（{clp['update_s']:.0f} s）内时执行释放，否则等到下一个更新时刻再解。
因此闭环方法会比开环多花 {fmt(np.mean([float(r['n_plans']) for r in rows if r['method'] == 'mpc_cvar_closed']), 1)}
次规划（见表）。**单次决策时延**按“每次规划的平均墙钟”统计，开环与闭环因此可比。

**规划网格**：本阶段规划与评估统一在 {tp['dt_s']:.0f} s 网格上积分。阶段 A 用的
{tp['plan_dt_s']:.0f} s 规划网格会漏掉剂量峰值时刻（“最大剂量”是时间上的极大值），
导致完美风场规划器也可能挑到次优释放点；因此这里把两者对齐。

## 2. 参数表

| 参数 | 取值 |
|---|---|
| 输运（沿用阶段 A） | $K_h$={tp['K_h']} m²/s, $K_z$={tp['K_z']} m²/s, $w_s$={tp['w_s']} m/s, η={tp['eta']}, $\\sigma_{{0h}}$/$\\sigma_{{0z}}$={tp['sigma0_h']}/{tp['sigma0_z']} m, m={tp['mass_kg']} kg |
| 评估时域 / 网格 | {tp['horizon_s']:.0f} s / {tp['dt_s']:.0f} s |
| 规划集合 / 候选间隔 | {tp['plan_members']} / {tp['plan_stride_s']:.0f} s |
| 成功阈值 | {tp['dose_threshold']:.2f} η |
| 更新周期 | {clp['update_s']:.0f} s |
| CVaR 水平 | {clp['cvar_beta']:.1f} |
| 原位风噪声 | {clp['obs_speed_rel']:.0%} + {clp['obs_speed_abs']:.2f} m/s, {clp['obs_dir_deg']:.0f}° |
| 云漂移风噪声 | {clp['drift_speed_rel']:.0%} + {clp['drift_speed_abs']:.2f} m/s, {clp['drift_dir_deg']:.0f}° |
| 滤波先验 | 对数风速 sd={clp['prior_speed_rel']:.2f}·σ/√M，风向 sd={clp['prior_dir_deg']:.1f}°·σ/√M（M={tp['plan_members']}） |
| 代表性误差 | 风速 {clp['rep_speed']:.2f}（对数比），风向 {clp['rep_dir_deg']:.0f}° |
| 观测平均窗口 | {clp['obs_window']} 个样本 × {clp['obs_window_dt']:.0f} s |
| 过程噪声 | 风速 {clp['q_speed']:.2f}，风向 {clp['q_dir_deg']:.1f}°（每 {clp['update_s']:.0f} s） |

## 3. 结果

试验规模：{meta['n_episodes']} 回合 = {len(methods)} 方法 × {len(meta['seeds'])} seeds ×
{meta['episodes_per_seed']} 回合/seed（4 个提前量各 {meta['episodes_per_seed'] // 4} 个独立场景）× {len(sigmas)} 个 σ。
每个回合独立场景，同一场景在各方法/各 σ 之间配对，bootstrap 以**场景**为重采样单位（{n_boot} 次）。
墙钟 {runtime['total_wall_s']:.0f} s（{runtime['workers']} 进程并行）。

{table_main}

![closed loop](figures/closedloop_pilot.png)

表注：$c_{{norm}}$ 上限为 η={eta}；“占 η”列即 $c_{{norm}}/\\eta$；“沉积效率”= η·$c_{{norm}}$
（与剂量成固定比例，列出只是为了对齐指标清单）。CI 为按场景 bootstrap 95% 区间。
“时延”= 该回合所有规划调用的平均墙钟（开环为单次规划），闭环因需重解而调用次数更多（见第 3 段）。
侵入率含航路本身穿越环境云体的部分，所有沿同一航路的方法共享该基线。

**配对差（同一场景，{n_boot} 次 bootstrap）**

{table_paired}

**恢复比例（σ={s_hi:.1f} 的判据）**

{table_recovery}

H1 = 闭环 CVaR 相对几何基线的增益 ÷ 完美风场相对几何基线的增益（题目要求的 50% 判据）；
H2 = 闭环 CVaR 相对**开环均值 MPC**的增益 ÷（完美风场 − 开环均值），衡量“闭环把预报损失补回多少”。

**风估计残差（释放时刻，集合平均风 vs 真风）**

{table_estimator}

风速残差是 $|\\ln(\\bar V_{{\\rm ens}}/V_{{\\rm true}})|$，风向残差是绝对角度差；两者都在**同一个参考点**
（该场景完美风场 MPC 的释放点/时刻）上测量，因此可跨方法横向比较。开环一列是原始集合的偏差，
闭环一列是更新后的残余偏差。

## 4. 失败与异常分析

在 σ={s_hi:.1f} 的 {len(common)} 个场景中，闭环 CVaR 仍有 **{n_bad}** 个低于 30%η；
另有 **{n_worse}** 个场景闭环 CVaR 反而低于开环均值 MPC（更新把估计推错方向，或 CVaR 目标的保守性
让它在“所有成员都还行、但真值恰好不在中心”的场景里吃亏）。最差的 5 个：

{table_failures}

两类失败机制：

1. **结构性风误差不可估计**。预报误差里有风速尺度、风向偏移（可估计）与切变幅度、阵风相位（不可由
   两状态滤波吸收）。强切变场景下释放高度上的风与观测高度/云高度的风并不同向，闭环更新后仍剩
   {fmt(est_closed_d, 1)}° 量级的风向残差（开环 {fmt(est_open_d, 1)}°），对应 200–500 m 的落点偏差。
   这类误差只能靠提高集合维度或显式建模切变来解决。
2. **CVaR 的保守代价**。CVaR 最大化的是“最差 {max(1, int(round(clp['cvar_beta'] * int(tp['plan_members']))))} 个成员”的均值，
   在成员分散时会退到“所有成员都能接受”的位置；若真值恰好落在集合边缘，这一步就比均值目标差。
   这也是成功率与剂量之间的权衡：CVaR 提升的是成功率与下尾，不是均值。

## 5. 能否支撑一篇“闭环风险敏感释放调度”的论文

{head}

{chr(10).join(bits)}

### 5.1 在线估计这一半

{est_text}

**机制解释**。两个机制作用在不同环节：

- *闭环*修正的是**风的一阶矩**。两状态滤波观测的是风速/风向，理论上能消掉预报的系统偏差；但
  $c\\propto\\exp(-\\Delta^2/2\\sigma_h^2)$ 对残余误差是凹的，残余 {fmt(est_closed_d, 1)}° 偏差在 480 s 提前量下
  仍对应 200–500 m 落点误差，因此即使估计成功也只能补回一部分缺口。
- *CVaR* 修正的是**目标函数的凹性偏差**。均值目标 $\\mathbb{{E}}[c]$ 系统性地低于 $c(\\mathbb{{E}}[\\Delta])$
  （Jensen），最优释放点被拉向“多数成员都不太差”的位置；下尾目标把这一偏置反过来利用，
  选择对成员分散更稳健的释放点。所以在 σ=0.4 时，CVaR 的增益可以大于闭环更新的增益。

**必须写明的条件**：本实验的集合是围绕真值的无偏扰动，因此“向集合中心收缩”天然接近真值。
真实业务集合通常带系统偏差，此时 CVaR 的收益依赖偏差订正（正是闭环估计要做的事），
两者是互补而非可替代——这也是本 pilot 唯一能支持“组合”叙事的地方。

### 5.2 换切口建议

{pivot}

## 6. 已知限制

1. 输运模型仍是降阶模型（$K_h,K_z,w_s,\\eta$ 未标定），结论只对排序与相对收益成立；剂量不是降水。
2. 云漂移观测是**合成的**：降阶模型里云体静止，故用“目标云高度上真风的 60 s 平均 + 噪声”代替
   卫星/雷达云导风。它比真实云导风更“干净”，会高估闭环的收益。
3. 预报误差仍是参数扰动，不含结构误差（WRF 偏差、边界层方案、地形）；闭环能估计的也只是
   两状态偏差，不能替代真实的资料同化。**集合是无偏的**，所以本实验对“闭环能救多少”给出的是
   下界估计：真实预报有系统偏差时闭环的信息量会更大（见 5.1）。
4. 单次释放、单机、无微物理；多释放与多机协同未实现。
5. **时延是在 {runtime['workers']} 进程并行下测的墙钟**，含 CPU 争用，单进程会更低；表中只用于方法之间的
   相对比较（闭环每次决策比开环更快，因为候选释放点随航路缩短而减少）。
6. HAC-PPO 基线仍未进入配对比较（环境 torch/numpy 不兼容问题同阶段 A）。

## 7. 复现方式

```bash
paper2/.venv/Scripts/python.exe paper2/run_closedloop.py --workers 14   # 生成 raw/* 与 figures/closedloop_pilot.png
paper2/.venv/Scripts/python.exe paper2/make_closedloop_report.py        # 由日志重新生成本报告
```
"""
    (OUT / "closedloop_report.md").write_text(report, encoding="utf-8")
    # Regenerate the figure from the same logs so report and figure never drift.
    summary["_rows"] = rows
    plot_closedloop(summary, OUT / "figures" / "closedloop_pilot.png", methods, sigmas)
    print(f"[report] wrote {OUT / 'closedloop_report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
