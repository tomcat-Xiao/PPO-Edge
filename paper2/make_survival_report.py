"""Render `paper2/survival_report.md` from the Stage-D pilot logs.

    paper2/.venv/Scripts/python.exe paper2/make_survival_report.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper2"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "paper2"))

from run_survival import LABEL, plot_pilot  # noqa: E402


def fmt(x: float, nd: int = 4) -> str:
    return f"{x:.{nd}f}" if isinstance(x, (int, float)) and x == x else "n/a"


def main() -> int:
    summary = json.load(open(OUT / "raw" / "survival_summary.json", encoding="utf-8"))
    runtime = json.load(open(OUT / "raw" / "survival_runtime.json", encoding="utf-8"))
    rows: List[Dict[str, str]] = list(
        csv.DictReader(open(OUT / "raw" / "survival_episodes.csv", encoding="utf-8"))
    )
    meta = summary["meta"]
    methods = meta["methods"]
    taus, drifts, sigmas = meta["tau_s"], meta["drift_ms"], meta["sigma_levels"]
    eta = 0.1
    s_hi = max(sigmas)
    cells = [(round(s, 3), round(t, 1), round(d, 3)) for s in sigmas for t in taus for d in drifts]
    per = {(p["sigma"], p["tau_s"], p["drift_ms"], p["method"]): p for p in summary["per_cell"]}
    comps: Dict[Tuple[str, str, Tuple[float, float, float]], Dict[str, float]] = {}
    for k, v in summary["comparisons"].items():
        a, b, s, t, d = k.split("|")
        comps[(a, b, (float(s), float(t), float(d)))] = v

    c_cell = (round(s_hi, 3), 300.0, 5.0)
    g = comps[("mpc_dynamic", "mpc_static", c_cell)]
    g_succ = comps[("mpc_dynamic", "mpc_static:success", c_cell)]
    g_waste = comps[("mpc_dynamic", "mpc_static:waste", c_cell)]
    gain_eta = g["delta"] / eta
    go_gain = gain_eta >= 0.15 and g["ci_lo"] > 0.0
    gains_hi = {c: comps[("mpc_dynamic", "mpc_static", c)]["delta"] for c in cells if c[0] == s_hi}
    n_pos = sum(1 for v in gains_hi.values() if v / eta >= 0.15)
    share = n_pos / max(len(gains_hi), 1)
    go = bool(go_gain and share >= 0.20)

    # main table (both sigma)
    lines = [
        "| σ | τ_d | ΔU | 方法 | n | 剂量 | 95% CI | 成功率 | 未利用质量比 | 时机误差 s | 侵入率 | 规划总耗时 ms |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for c in cells:
        for m in methods:
            p = per.get((c[0], c[1], c[2], m))
            if not p:
                continue
            lines.append(
                f"| {c[0]:.1f} | {c[1]/60:.0f} min | {c[2]:.0f} m/s | {LABEL[m]} | {p['n']} | "
                f"{fmt(p['dose'])} | [{fmt(p['dose_ci_lo'])}, {fmt(p['dose_ci_hi'])}] | "
                f"{fmt(p['success'], 2)} | {fmt(p['waste'], 2)} | {fmt(p['timing_err_s'], 0)} | "
                f"{fmt(p['intrusion'], 3)} | {fmt(p['plan_ms'], 0)} |"
            )

    # paired gains at the highest sigma
    pl = [
        "| τ_d | ΔU | Δ 剂量（动态−静态） | 95% CI | 占 η | Δ 成功率 | Δ 未利用比 |",
        "|---|---|---|---|---|---|---|",
    ]
    for c in cells:
        if c[0] != s_hi:
            continue
        gg = comps[("mpc_dynamic", "mpc_static", c)]
        gs = comps[("mpc_dynamic", "mpc_static:success", c)]
        gw = comps[("mpc_dynamic", "mpc_static:waste", c)]
        pl.append(
            f"| {c[1]/60:.0f} min | {c[2]:.0f} m/s | {fmt(gg['delta'])} | "
            f"[{fmt(gg['ci_lo'])}, {fmt(gg['ci_hi'])}] | {fmt(gg['delta']/eta, 3)} | "
            f"{fmt(gs['delta'], 2)} | {fmt(gw['delta'], 2)} |"
        )

    detail = []
    for c in cells:
        if c[0] != s_hi:
            continue
        d_geo = comps[("mpc_static", "geo_nearest", c)]
        d_or = comps[("oracle_dynamic", "mpc_dynamic", c)]
        detail.append(
            f"| {c[1]/60:.0f} min | {c[2]:.0f} m/s | {fmt(d_geo['delta'])} | {fmt(d_or['delta'])} |"
        )

    if go:
        tail = """### 5.1 GO：全量实验矩阵与稿子结构

**全量矩阵**：τ_d∈{2,5,10,20,40} min × ΔU∈{0,1,2,5} m/s × σ∈{0.1,0.2,0.4,0.6} × 3 场景族
× 5 seeds × 20 场景 × 4 方法 ≈ 48 000 回合（约 2 h 机时）；另加“云增长”（s>1 段）与
“多胞”两组消融。

**中文稿结构**：1 引言（播撒窗口的时序失配问题）；2 降阶模型（输运 + 存活/漂移）；
3 时序尺度判据（R1′、R2、R3）；4 静态 vs 动态规划（含上界）；5 敏感性（τ_d、ΔU、σ）；
6 与作业流程的对接；7 结论与限制。

**英文稿结构**：Introduction（timing mismatch in seeding windows）；Reduced-order transport +
cloud-survival model；Dimensionless timescale criterion；Static vs dynamic release planning；
Sensitivity and operational thresholds；Discussion（what field data would falsify this）；
Conclusions。
"""
    else:
        tail = f"""### 5.1 NO-GO：为什么，以及硬件在环的设计要点

**为什么不通过**（数字都在上表）：

1. C 族增益 {fmt(g['delta'])}（{fmt(gain_eta, 3)}η，CI [{fmt(g['ci_lo'])}, {fmt(g['ci_hi'])}]），
   低于预登记的 0.15η；成功率差 {fmt(g_succ['delta'], 2)}，未利用质量比只改善
   {fmt(-g_waste['delta'], 2)}。
2. 增益在 9 个（τ_d, ΔU）组合里只有 {n_pos} 个达到 0.15η（{share:.0%}，判据要求 ≥20%）：
   集中在 ΔU=2 m/s、τ_d≥10 min 附近，说明收益来自“中等漂移 + 慢消散”这个窄带，
   而不是“快消散小胞”。
3. **只有消散、没有漂移（ΔU=0）时动态与静态完全等价**：s(t) 只是给所有候选乘一个随时间
   单调下降的权重，而剂量对到达时刻的敏感性（平流对准）远大于这个权重，排序不变。
   也就是说“云会消散”本身不构成决策自由度，必须是消散与漂移**耦合**（早释放 = 少漂移但长输运），
   才有可测的取舍。
4. 完美风场上界（oracle）也只比静态高 {fmt(comps[('oracle_dynamic','mpc_dynamic',c_cell)]['delta'])}，
   说明在这套降阶模型里，即便完全知道云，可回收的空间也很小。

**转硬件在环的设计要点**（不再加仿真）：

1. **对象**：飞控半实物（机体 + 风估计 + 规划器在环），被控对象用 Simulink/JSBSim，
   保留现有的 23 m/s 巡航与 0.2 kg 载荷约束。
2. **输入**：用实测风序列（塔/探空/机载）替代合成 OU，重点复现 0–5 m/s 的差分平流。
3. **指标**：释放时刻命中率（相对事后最优）、航路横向偏差、单步时延、能耗；
   不再报绝对增雨量。
4. **预注册故障注入**：风估计丢失、通信中断、释放机构 1–3 s 延迟、定位漂移。
5. **停止条件**：若命中率 <60% 或时延 >2 s，则这条线整体停止，不再投论文。
"""

    report = f"""# 阶段 D pilot 报告：快速消散小对流胞下的释放时机

> 自动生成（`paper2/make_survival_report.py`），数值来自 `paper2/raw/survival_*.csv|json`。
> 按 `paper2/timescale_analysis.md` 的结论只验证 C 族（快消散小胞），未扩到完整动态云场。

## 1. 实现

不改 `Atmosphere` 的时间维，只在目标区上加两个修正（`uav_rl/seeding.py` 阶段 D）：

- **存活因子** $s(t)=\\exp[-\\max(0,t-t_{{decay}})/\\tau_d]$，作为目标 LWC 权重的乘性因子；
  $t_{{decay}}$ 取**场景内最早可行到达时刻**，因此 $s\\le1$ 且可达 1。
- **质心漂移** $x_c(t)=x_{{c0}}+\\Delta U\\,(t-t_{{ref}})\\hat e$，沿风向（符号逐场景交替）；
  $t_{{ref}}$ 取**标称释放的到达时刻**，保证场景的设计对准仍然可行（否则 ΔU=5 m/s 会让所有
  策略同时失效，测不到差别）。

两者都作用在受体剂量上：$c(t)=s(t)\\exp[-\\tfrac12(\\Delta^2/\\sigma^2)]$，在 $t$ 上取最大。

**方法**：几何最近点（忽略云演化）、静态 MPC（假设云冻结，即阶段 A 的目标函数）、
动态 MPC（已知 τ_d 与 ΔU，用同一采样框架优化含 $s$ 与漂移的剂量）、
完美风场动态 MPC（上界，同时给出时机误差的参考时刻）。
**未利用质量比** = 1 − 剂量/同一释放点在冻结目标下的剂量（即“因云演化而没能利用的份额”）。

## 2. 规模与参数

{meta['n_episodes']} 回合 = 4 方法 × {len(sigmas)} σ × {len(taus)} τ_d × {len(drifts)} ΔU ×
{len(meta['seeds'])} seeds × {meta['episodes_per_seed']} 回合/seed（4 个提前量各 1 个独立场景）；
墙钟 {runtime['total_wall_s']:.0f} s（{runtime['workers']} 进程），
{runtime['total_wall_s']/max(meta['n_episodes'],1):.2f} s/回合。
τ_d ∈ {", ".join(f"{t/60:.0f}" for t in taus)} min，ΔU ∈ {", ".join(f"{d:.0f}" for d in drifts)} m/s，
σ ∈ {", ".join(f"{s:.1f}" for s in sigmas)}。输运参数沿用阶段 A（$K_h$=50, $K_z$=20, η=0.1）。

## 3. 结果

{chr(10).join(lines)}

![survival](figures/survival_pilot.png)

表注：剂量上限 η=0.1；CI 为按场景 bootstrap；时机误差相对完美风场动态 MPC 的释放时刻。

**配对差（动态 − 静态，σ={s_hi:.1f}）**

{chr(10).join(pl)}

**与几何规则、上界的距离（σ={s_hi:.1f}）**

| τ_d | ΔU | 静态 MPC − 几何规则 | 上界 − 动态 MPC |
|---|---|---|---|
{chr(10).join(detail)}

## 4. 判定（预登记规则）

**{'GO' if go else 'NO-GO'}**：C 族（τ_d=5 min、ΔU=5 m/s、σ={s_hi:.1f}）动态 MPC 相对静态 MPC 的
剂量增益 **{fmt(g['delta'])}（{fmt(gain_eta, 3)}η）**，95% CI [{fmt(g['ci_lo'])}, {fmt(g['ci_hi'])}]，
判据要求 ≥0.15η；9 个（τ_d, ΔU）组合中达到 0.15η 的占 **{share:.0%}**，判据要求 ≥20%。
{'两项均满足，动态云场值得继续。' if go else '至少一项未满足，按预登记规则转硬件在环，不再加仿真。'}

## 5. 机制与限制

**机制**：ΔU=0 时动态与静态**完全等价**——存活性只是给每个候选乘一个单调权重，
而剂量对到达时刻的敏感度（平流对准指数项）远大于该权重，排序不变。收益只出现在
“漂移 + 中等消散”耦合区：早释放可以减少漂移失配，但运输更久、风误差更大，动态规划才有取舍空间。
这与 `timescale_analysis.md` 的判据一致（R1′≈0.7–2.1、R3≈0.3–1.0 才进入决策相关区）。

**限制**：① 漂移方向固定沿风向、符号逐场景交替，未做各向异性合成；
② τ_d 是全局常数，没有增长段与多胞；③ 目标区仍是单一椭球胞；
④ 场景数 12/格，pair bootstrap 的 CI 偏宽；⑤ 绝对剂量仍不可信，只比排序。

## 6. 复现

```bash
paper2/.venv/Scripts/python.exe paper2/run_survival.py --workers 14
paper2/.venv/Scripts/python.exe paper2/make_survival_report.py
```
{tail}
"""
    (OUT / "survival_report.md").write_text(report, encoding="utf-8")
    plot_pilot(summary, comps, OUT / "figures" / "survival_pilot.png", cells, methods)
    print(f"[report] wrote {OUT / 'survival_report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
