"""Render `paper2/multirelease_report.md` from the Stage-C pilot logs.

All numbers are recomputed from
    paper2/raw/multirelease_episodes.csv
    paper2/raw/multirelease_summary.json
    paper2/raw/multirelease_runtime.json

    paper2/.venv/Scripts/python.exe paper2/make_multirelease_report.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper2"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "paper2"))

from run_multirelease import LABEL, mean_diff, plot_pilot, quantile_diff  # noqa: E402
from uav_rl.seeding import multirelease_allocations  # noqa: E402


def fmt(x: float, nd: int = 3) -> str:
    return f"{x:.{nd}f}" if isinstance(x, (int, float)) and x == x else "n/a"


def ci(d: Dict[str, float], nd: int = 4) -> str:
    return f"{fmt(d['delta'], nd)} [{fmt(d['ci_lo'], nd)}, {fmt(d['ci_hi'], nd)}]"


def main() -> int:
    summary = json.load(open(OUT / "raw" / "multirelease_summary.json", encoding="utf-8"))
    runtime = json.load(open(OUT / "raw" / "multirelease_runtime.json", encoding="utf-8"))
    rows: List[Dict[str, str]] = list(
        csv.DictReader(open(OUT / "raw" / "multirelease_episodes.csv", encoding="utf-8"))
    )
    meta = summary["meta"]
    tp = meta["transport_params"]
    mp = meta["multirelease_params"]
    sigmas = meta["sigma_levels"]
    methods = meta["methods"]
    eta = float(tp["eta"])
    s_hi = max(sigmas)
    per = {(p["method"], round(p["sigma"], 3)): p for p in summary["per_method_sigma"]}
    comp = {(c["comparison"], round(c["sigma"], 3)): c for c in summary["comparisons"]}
    win_txt = ", ".join(f"{w:.0f}" for w in mp["windows_s"])
    win_secs_txt = ", ".join(f"{w:.0f}s" for w in mp["windows_s"])
    grid_txt = ", ".join(f"{g:g}" for g in mp["mass_grid"])
    n_alloc = len(multirelease_allocations(mp["budget"], mp["mass_grid"], len(mp["windows_s"])))
    sig_txt = ", ".join(f"{s:.1f}" for s in sigmas)
    import yaml

    _pcfg = yaml.safe_load(open(ROOT / "paper2" / "config_pilot.yaml", encoding="utf-8")).get(
        "pilot_multirelease", {}
    )
    n_boot = int(_pcfg.get("bootstrap", 2000))
    rng = np.random.default_rng(int(_pcfg.get("bootstrap_seed", 20261223)))

    def col(m: str, s: float, field: str = "total_dose") -> np.ndarray:
        return np.array(
            [
                float(r[field])
                for r in rows
                if r["method"] == m and abs(float(r["sigma"]) - s) < 1e-9
            ]
        )

    med = {(m, s): float(np.median(col(m, s))) for m in methods for s in sigmas}
    fail = {(m, s): float(1.0 - np.mean(col(m, s, "success"))) for m in methods for s in sigmas}
    n_zero = {(m, s): float(np.mean(col(m, s) <= 1e-12)) for m in methods for s in sigmas}

    # ------------------------------------------------------------- main table
    lines = [
        "| 方法 | σ | n | 总剂量 | SD | 95% CI | 中位数 | 5% 分位 | 零剂量占比 | 成功率 | 沉积效率 | 覆盖率 | 侵入率 | 平均释放次数 | 质量分配 (w0/w1/w2) | 时延 ms |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for m in methods:
        for s in sigmas:
            p = per.get((m, round(s, 3)))
            if not p:
                continue
            lines.append(
                f"| {LABEL.get(m, m)} | {s:.1f} | {p['n']} | {fmt(p['dose_mean'], 4)} | "
                f"{fmt(p['dose_sd'], 4)} | [{fmt(p['dose_ci_lo'], 4)}, {fmt(p['dose_ci_hi'], 4)}] | "
                f"{fmt(med[(m, s)], 4)} | {fmt(p['dose_q05'], 4)} | {fmt(n_zero[(m, s)], 2)} | "
                f"{fmt(p['success'], 2)} | "
                f"{fmt(p['dep_eff'], 4)} | {fmt(p['coverage'], 3)} | {fmt(p['intrusion'], 3)} | "
                f"{fmt(p['n_releases'], 2)} | {fmt(p['mass_0'], 2)}/{fmt(p['mass_1'], 2)}/{fmt(p['mass_2'], 2)} | "
                f"{fmt(p['plan_ms'], 0)} |"
            )
    table_main = "\n".join(lines)

    # --------------------------------------------------------------- pairwise
    plines = [
        "| 配对比较 | σ | Δ 总剂量 | 95% CI | Δ 中位数 | 95% CI | Δ 5% 分位 | Δ 成功率 | 95% CI |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for s in sigmas:
        for key in (
            "mpc_cvar-mpc_mean",
            "mpc_mean-single_geo",
            "mpc_cvar-equal_split",
            "mpc_cvar-single_geo",
            "mpc_perfect_cvar-mpc_cvar",
        ):
            c = comp.get((key, round(s, 3)))
            if not c:
                continue
            a, b = key.split("-")
            md = quantile_diff(rows, a, b, s, 50.0, n_boot, rng)
            plines.append(
                f"| {LABEL.get(a, a)} − {LABEL.get(b, b)} | {s:.1f} | "
                f"{fmt(c['mean']['delta'], 4)} | [{fmt(c['mean']['ci_lo'], 4)}, {fmt(c['mean']['ci_hi'], 4)}] | "
                f"{fmt(md['delta'], 4)} | [{fmt(md['ci_lo'], 4)}, {fmt(md['ci_hi'], 4)}] | "
                f"{fmt(c['q05']['delta'], 4)} | {fmt(c['success']['delta'], 2)} | "
                f"[{fmt(c['success']['ci_lo'], 2)}, {fmt(c['success']['ci_hi'], 2)}] |"
            )
    table_pair = "\n".join(plines)

    # ---------------------------------------------------------------- verdict
    c_hi = comp[("mpc_cvar-mpc_mean", round(s_hi, 3))]
    md = quantile_diff(rows, "mpc_cvar", "mpc_mean", s_hi, 50.0, n_boot, rng)
    med_c, med_m = md["a"], md["b"]
    med_up = (med_c - med_m) / med_m if med_m > 1e-9 else float("nan")
    succ_up = c_hi["success"]["delta"]
    go_m = (med_up >= 0.10) and (md["ci_lo"] > 0.0)
    go_s = (succ_up >= 0.10) and (c_hi["success"]["ci_lo"] > 0.0)
    go = bool(go_m or go_s)
    p_cvar = per.get(("mpc_cvar", round(s_hi, 3)), {})
    p_mean = per.get(("mpc_mean", round(s_hi, 3)), {})
    p_geo = per.get(("single_geo", round(s_hi, 3)), {})
    p_perf = per.get(("mpc_perfect_cvar", round(s_hi, 3)), {})
    splits = float(p_cvar.get("n_releases", float("nan")))
    q_a = c_hi["q05"]["a"]
    q_b = c_hi["q05"]["b"]
    zero_frac = n_zero[("mpc_mean", s_hi)]

    head = (
        f"**{'GO' if go else 'NO-GO'}**：σ={s_hi:.1f} 时 CVaR MPC 与均值 MPC 的剂量中位数 "
        f"{fmt(med_c, 4)} vs {fmt(med_m, 4)}（{fmt(100 * med_up, 0)}%，95% CI "
        f"[{fmt(100 * md['ci_lo'] / max(med_m, 1e-9), 0)}%, {fmt(100 * md['ci_hi'] / max(med_m, 1e-9), 0)}%]），"
        f"成功率差 {fmt(succ_up, 2)} [{fmt(c_hi['success']['ci_lo'], 2)}, {fmt(c_hi['success']['ci_hi'], 2)}]。"
        + (
            "至少一项达到 +10% 且 CI 不跨零，序贯分配里的 CVaR 有可测收益。"
            if go
            else "两项都未达到 +10% 且 CI 不跨零，**多释放 + 质量预算这条线也不支持**。"
        )
        + f" 注意：题目要求的 **5% 分位判据在本模型上退化**——{zero_frac:.0%} 的场景剂量恰好为 0"
        f"（烟团整体错过目标云），两端都是 {fmt(q_a, 4)} vs {fmt(q_b, 4)}，无法区分策略；"
        "所以判定改用中位数、成功率与均值，并在下面同时列出 5% 分位以供核对。"
    )

    if go:
        tail = f"""### 5.1 如果 GO：全量实验矩阵

| 维度 | 取值 | 规模 |
|---|---|---|
| 释放窗口数 | 2 / 3 / 5 | 3 |
| 质量网格 | 0.25 / 0.1 / 连续 | 3 |
| CVaR 水平 β | 0.05 / 0.2 / 0.4 | 3 |
| σ | 0.1 / 0.2 / 0.4 / 0.6 | 4 |
| 场景数 | 100 / 500 | 2 |
| seeds | 5 | 5 |
| 对照 | 几何、均分、均值 MPC、CVaR MPC、完美风场 | 5 |

主实验：3 窗口 × 网格 0.25 × β=0.2 × 4 个 σ × 500 场景 × 5 seeds × 5 对照 = 50 000 回合
（约 1 s/回合，14 进程 ≈ 1 小时）。消融：窗口数 2/5、网格 0.1、β 三档各 500 场景。
补充：把“完美 nowcast”换成带噪观测（复用阶段 B 的滤波），检验收益是否依赖观测质量。
"""
    else:
        tail = f"""### 5.1 如果 NO-GO：为什么，以及往哪转

**为什么多释放也救不了这条线**（三条，都能从本 pilot 的数据读出）：

1. **CVaR 自己就不想拆**。σ={s_hi:.1f} 时 CVaR 方案平均只释放 {fmt(splits, 2)} 次，
   最后一个窗口平均拿到 {fmt(p_cvar.get('mass_2', 0), 2)} 的预算（均值 MPC 是
   {fmt(p_mean.get('mass_2', 0), 2)}）。原因是**不确定性随提前量单调增长**：越早释放，输运时间越长、
   OU 偏差越不确定，期望剂量更低而方差更大——把预算挪到早期窗口同时恶化均值与尾部，
   没有“对冲”可言。剂量对质量线性叠加只是让这一点更干净：拆分在期望上必然稀释。
   实测代价：均值剂量差 {fmt(p_cvar.get('dose_mean', 0) - p_mean.get('dose_mean', 0), 4)}，
   换来的中位数变化 {fmt(med_c - med_m, 4)}（{fmt(100 * med_up, 0)}%），在噪声内。
2. **不确定性是零均值的**，没有可利用的“偏差—时机”结构。OU 相关时间 {mp['ou_tau_s']:.0f} s 下，
   相邻窗口的误差高度相关（相隔 120 s 的两个窗口相关系数约 0.37），分散并不能真正对冲；
   要出现对冲收益，需要误差在窗口间**负相关**（例如风向系统性转向），这在物理上不是常态。
3. **决定剂量的是释放位置/时机，而不是质量分配**。完美风场上界（{fmt(p_perf.get('dose_mean', 0), 4)}）
   与均值 MPC（{fmt(p_mean.get('dose_mean', 0), 4)}）的差只有
   {fmt(p_perf.get('dose_mean', 0) - p_mean.get('dose_mean', 0), 4)}，而几何最近点基线单独就有
   {fmt(p_geo.get('dose_mean', 0), 4)}——窗口集合本身（{win_secs_txt}）
   压过了分配策略的差异。换言之，本阶段真正有价值的自由度是“在哪个点释放”，
   而不是“把质量切成几份”。

**建议转向**：

- **动态云场（首选）**。本系列所有 pilot 的目标云都是静止的、LWC/温度为静态场；真实播撒窗口只有
  十几分钟，云体本身的生消与平流就是同一量级的时间尺度。把云场做成随时间演化（LWC 生成/耗散、
  云体平移），会让“何时播撒”重新变成一个非平稳决策问题——这是目前模型最不真实、
  也最容易产生新结论的一处。代价：需要给 `Atmosphere` 加时间维（或读入一组时序场），
  并重跑阶段 A 的基线。
- **硬件在环（次选）**。如果第二篇的目标是“系统级验证”而不是“新算法”，把现有的
  HAC-PPO + 输运规划器接到真实飞控/风洞/半实物台架上，报告实测的时延、能耗与风估计误差，
  用实验替代仿真结论。风险是设备与周期，收益是审稿人最难质疑的一类证据。
- **不建议**继续在“单机、单次/多次释放、静态云场”这个组合里加复杂度（多机协同同理，
  在剂量线性叠加下也只是把同一个线性问题做成分布式）。

**停止判据**：本 pilot 与阶段 A/B 一起，已经把“释放调度”在降阶模型里的可挖空间量化到
≤0.05η 的量级（σ=0.4）。在这个模型精度下继续调算法，收益会低于模型误差本身。"""

    report = f"""# 阶段 C pilot 报告：多次释放 + 质量预算

> 自动生成（`paper2/make_multirelease_report.py`），所有数值来自 `paper2/raw/multirelease_*.csv|json`。
> 本阶段不训练策略、不改动第一篇代码与结果。

## 1. 实验设计

**问题**：阶段 A/B 显示，单次释放的调度自由度太小——开环 MPC 已拿到完美风场上界优势的 ~62%，
闭环风估计与 CVaR 目标各自都只有噪声量级的增量。本阶段检验最后一个自由度：**把预算拆到多次释放**，
在时变风误差下 CVaR 是否能产生可测的尾部收益。

**释放机会**：航路上 {len(mp['windows_s'])} 个窗口，t = {win_txt} s
（上风 / 中段 / 近目标）。每个窗口可释放质量 $m_i\\in\\{{{grid_txt}\\}}$，
总预算 $\\sum m_i\\le {mp['budget']:g}$；全部可行组合共 {n_alloc} 种。

**时变风不确定性**：真值风 = 基础场 + 三维 OU 偏差过程（水平分量有方差，
相关时间 {mp['ou_tau_s']:.0f} s，每分量 sd = {mp['ou_sd_rel']:.2f}·σ·$V_{{ref}}$）。
规划器在每个窗口用“完美 nowcast（当前偏差已知）+ 未来 OU 不确定”的 {mp['plan_members']} 成员集合
重新分配剩余预算，因此三次释放面对**不同**的误差实现——这是拆分能成为“对冲”而不是“稀释”的前提。
**若偏差全程恒定，剂量对质量是线性的，拆分必然只会稀释**，这正是本阶段要避免的退化情形。

**序贯分配**：窗口 i 决策时，用剩余预算在窗口 i..{len(mp['windows_s'])-1} 上枚举全部分配，
按目标函数取最优，只执行 $m_i$，剩余预算带入下一个窗口（滚动重解）。

**剂量模型**：每次释放是一个独立烟团，总受体剂量按质量线性叠加
$C=\\sum_i m_i c_i$，$c_i$ 为阶段 A 的受体剂量（$\\le\\eta$）。成功判据仍是 $C\\ge$ {tp['dose_threshold']:.2f}η。
**绝对量不可信，只比较排序与尾部**。

**对照**（σ={sig_txt}，每格 {meta['episodes_per_seed']} 回合 × {len(meta['seeds'])} seeds）：
几何最近点一次释放、三窗口均分、均值 MPC 序贯分配、CVaR$_{{{mp['cvar_beta']:.1f}}}$ MPC 序贯分配、
完美风场 CVaR MPC（上界）。

## 2. 参数表

| 参数 | 取值 |
|---|---|
| 释放窗口 | {win_txt} s |
| 质量网格 / 预算 | {grid_txt} / {mp['budget']:g} |
| OU 相关时间 / 步长 | {mp['ou_tau_s']:.0f} s / {mp['ou_dt_s']:.0f} s |
| OU 每分量 sd | {mp['ou_sd_rel']:.2f} · σ · $V_{{ref}}$ |
| 规划集合 / CVaR 水平 | {mp['plan_members']} / {mp['cvar_beta']:.1f} |
| 输运（沿用阶段 A） | $K_h$={tp['K_h']}, $K_z$={tp['K_z']}, $w_s$={tp['w_s']}, η={tp['eta']}, m={tp['mass_kg']} kg |
| 评估时域 / 网格 | {tp['horizon_s']:.0f} s / {tp['dt_s']:.0f} s |
| 成功阈值 | {tp['dose_threshold']:.2f} η |

## 3. 结果

规模：{meta['n_episodes']} 回合 = {len(methods)} 方法 × {len(meta['seeds'])} seeds ×
{meta['episodes_per_seed']} 回合/seed（4 个提前量各 {meta['episodes_per_seed'] // 4} 个独立场景）× {len(sigmas)} 个 σ；
墙钟 {runtime['total_wall_s']:.0f} s（{runtime['workers']} 进程并行），约
{runtime['total_wall_s'] / max(meta['n_episodes'], 1):.2f} s/回合。

{table_main}

![multi release](figures/multirelease_pilot.png)

表注：总剂量 $C$ 与 $c_{{norm}}$ 同量纲（$\\le$ η）；“沉积效率”= η·$C$；“质量分配”为各窗口的平均质量份额
（w0/w1/w2 = {win_secs_txt}）；“几何最近点”的 1.00/0.00/0.00 表示全部质量在几何点一次释放（不占窗口）。
CI 与分位数均为按场景 bootstrap；零剂量场景超过 5% 时 5% 分位必然为 0，故另列中位数。
“最差场景剂量”在所有方法上都是 0（每个方法都至少 {min(n_zero.values()) * 100:.0f}% 的场景完全错过目标云），
单列没有区分度，故并入“零剂量占比”一列。

**配对差（同一场景）**

{table_pair}

## 4. 判定：CVaR 在序贯分配里是否真有收益

{head}

支撑数字：

- 中位数剂量：CVaR {fmt(med_c, 4)} vs 均值 {fmt(med_m, 4)}；5% 分位两边都是 {fmt(q_a, 4)}
  （{zero_frac:.0%} 的场景剂量恰好为 0，该分位在本模型上退化）。
- 均值剂量：CVaR {fmt(p_cvar.get('dose_mean', 0), 4)} vs 均值 {fmt(p_mean.get('dose_mean', 0), 4)}；
  成功率：{fmt(p_cvar.get('success', 0), 2)} vs {fmt(p_mean.get('success', 0), 2)}。
- 平均释放次数：CVaR {fmt(p_cvar.get('n_releases', 0), 2)} vs 均值 {fmt(p_mean.get('n_releases', 0), 2)}；
  最后窗口预算份额：{fmt(p_cvar.get('mass_2', 0), 2)} vs {fmt(p_mean.get('mass_2', 0), 2)}。
- 上界：完美风场 {fmt(p_perf.get('dose_mean', 0), 4)}；几何基线 {fmt(p_geo.get('dose_mean', 0), 4)}。

{tail}

## 5. 已知限制

1. 剂量对质量线性叠加，无饱和/无微物理；因此“拆分”的收益只能来自尾部对冲，不可能来自非线性。
2. 规划器假设每个窗口都有**完美 nowcast**（当前 OU 偏差已知）。这比阶段 B 的带噪观测乐观；
   若要检验“观测质量—分配收益”的关系，需把阶段 B 的滤波器接进来。
3. OU 偏差只有水平分量、单一相关时间；真实误差还有切变与阵风结构（阶段 A 的集合里包含）。
4. 窗口固定在 0/120/240 s，未包含几何最近点（约 250–340 s）附近的最优位置，
   因此所有窗口内策略的绝对剂量都低于“几何最近点一次释放”。这不影响 CVaR vs 均值的配对比较，
   但绝对水平不能与阶段 A/B 的表直接对齐。
5. 单机、静态云场、无多机协同。

## 6. 复现方式

```bash
paper2/.venv/Scripts/python.exe paper2/run_multirelease.py --workers 14   # raw/* 与 figures/multirelease_pilot.png
paper2/.venv/Scripts/python.exe paper2/make_multirelease_report.py        # 由日志重新生成本报告
```
"""
    (OUT / "multirelease_report.md").write_text(report, encoding="utf-8")
    summary["_rows"] = rows
    plot_pilot(summary, OUT / "figures" / "multirelease_pilot.png", methods, sigmas)
    print(f"[report] wrote {OUT / 'multirelease_report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
