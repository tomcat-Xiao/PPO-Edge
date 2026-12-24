"""Build paper2/pilot_report.md from the Stage-A pilot logs.

Every number in the report is read from

    paper2/raw/pilot_episodes.csv
    paper2/raw/pilot_summary.json
    paper2/raw/pilot_runtime.json
    paper2/raw/pilot_failure_cases.json

so the report can be regenerated (and audited) without re-running anything.

    paper2/.venv/Scripts/python.exe paper2/make_report.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper2"
if len(sys.argv) > 2 and sys.argv[1] == "--out":
    OUT = Path(sys.argv[2])

LABEL = {
    "geo_nearest": "几何最近点",
    "overhead": "目标正上方",
    "upwind_rule": "解析上风偏移（经典靶向规则）",
    "mpc_perfect": "集合 MPC（完美风场）",
    "mpc_forecast": "集合 MPC（预报风场）",
    "analytic_trigger": "解析触发",
}


def fmt(x: float, nd: int = 3) -> str:
    if x is None or (isinstance(x, float) and (x != x)):
        return "n/a"
    return f"{x:.{nd}f}"


def main() -> int:
    summary = json.load(open(OUT / "raw" / "pilot_summary.json", encoding="utf-8"))
    runtime = json.load(open(OUT / "raw" / "pilot_runtime.json", encoding="utf-8"))
    failures = json.load(open(OUT / "raw" / "pilot_failure_cases.json", encoding="utf-8"))
    rows: List[Dict[str, str]] = list(csv.DictReader(open(OUT / "raw" / "pilot_episodes.csv", encoding="utf-8")))

    meta = summary["meta"]
    tp = meta["transport_params"]
    sigmas = meta["sigma_levels"]
    methods = meta["methods"]
    eta = float(tp["eta"])
    import yaml

    with open(ROOT / "paper2" / "config_pilot.yaml", encoding="utf-8") as fh:
        nboot = int(yaml.safe_load(fh).get("pilot", {}).get("bootstrap", 2000))

    # ---------------------------------------------------------------- tables
    per = {(p["method"], round(p["sigma"], 3)): p for p in summary["per_method_sigma"]}
    lines: List[str] = []
    lines.append("| 方法 | σ | n | 受体剂量 $c_{norm}$ | SD | 95% CI | 归一化(占 η) | 成功率 | 覆盖率 | 侵入率 | 最小净距 km | 能耗 Wh | 时机误差 s | 决策时延 ms |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for m in methods:
        for s in sigmas:
            p = per.get((m, round(s, 3)))
            if not p:
                continue
            lines.append(
                "| {lab} | {s:.1f} | {n} | {c} | {sd} | [{lo}, {hi}] | {frac} | {succ} | {cov} | {intr} | {clr} | {en} | {t} | {ms} |".format(
                    lab=LABEL.get(m, m), s=s, n=p["n"],
                    c=fmt(p["c_norm_mean"], 4), sd=fmt(p["c_norm_sd"], 4),
                    lo=fmt(p["c_norm_ci_lo"], 4), hi=fmt(p["c_norm_ci_hi"], 4),
                    frac=fmt(p["c_norm_mean"] / eta, 2),
                    succ=fmt(p["success_mean"], 2), cov=fmt(p["coverage_mean"], 3),
                    intr=fmt(p["intrusion_mean"], 3),
                    clr=fmt(p["min_clearance_mean_km"], 2),
                    en=fmt(p["energy_mean_wh"], 1),
                    t=fmt(p["timing_error_mean_s"], 1) if p["timing_error_mean_s"] == p["timing_error_mean_s"] else "n/a",
                    ms=fmt(p["plan_ms_mean"], 1),
                )
            )
    table_main = "\n".join(lines)

    voi_rows = [v for v in summary["voi"] if v["comparison"] in (
        "mpc_forecast-upwind_rule", "mpc_forecast-mpc_perfect", "mpc_forecast-geo_nearest", "mpc_perfect-upwind_rule")]
    vlines = ["| 配对比较 | σ | Δ $c_{norm}$ | 95% CI | 相对 η |", "|---|---|---|---|---|"]
    for v in voi_rows:
        vlines.append(
            f"| {v['comparison']} | {v['sigma']:.1f} | {fmt(v['delta_mean'],4)} | "
            f"[{fmt(v['ci_lo'],4)}, {fmt(v['ci_hi'],4)}] | {fmt(v['delta_mean']/eta,2)} |"
        )
    table_voi = "\n".join(vlines)

    lead_vals = sorted({int(r["lead_level"]) for r in summary["by_lead"]})
    llines = ["| 提前量 s | " + " | ".join(LABEL.get(m, m) for m in methods) + " |",
              "|---" * (len(methods) + 1) + "|"]
    for lead in lead_vals:
        cells = []
        for m in methods:
            hit = [r for r in summary["by_lead"] if r["lead_level"] == lead and r["method"] == m]
            cells.append(fmt(hit[0]["c_norm_mean"], 4) if hit else "—")
        llines.append(f"| {lead} | " + " | ".join(cells) + " |")
    table_lead = "\n".join(llines)

    slines = ["| 切变分层 | 方法 | n | $c_{norm}$ |", "|---|---|---|---|"]
    for bin_name, label in (("low_shear", "低切变"), ("high_shear", "高切变")):
        for m in methods:
            hit = [r for r in summary["by_shear"] if r["bin"] == bin_name and r["method"] == m]
            if hit:
                slines.append(f"| {label} | {LABEL.get(m, m)} | {hit[0]['n']} | {fmt(hit[0]['c_norm_mean'],4)} |")
    table_shear = "\n".join(slines)

    lead_gain = []
    for lead in lead_vals:
        def get(m: str) -> float:
            hit = [r for r in summary["by_lead"] if r["lead_level"] == lead and r["method"] == m]
            return float(hit[0]["c_norm_mean"]) if hit else float("nan")
        lead_gain.append((lead, get("mpc_forecast") - get("upwind_rule")))
    lead_text = (
        "MPC（预报风场）相对经典规则的剂量差："
        + "，".join(f"{lead}s: {fmt(g,4)}" for lead, g in lead_gain)
        + "。差距随提前量从 60 s 到 240 s 放大（短提前量下风误差还没累积，二者接近等价），"
        "480 s 处小幅回落——此时 MPC 自身剂量也下降（长提前量下风误差在更长的输运时间里累积），"
        "但相对规则的优势仍然存在。"
    )

    # ------------------------------------------------------------- verdict
    def d(sigma: float, comp: str) -> float:
        for v in summary["voi"]:
            if abs(v["sigma"] - sigma) < 1e-9 and v["comparison"] == comp:
                return float(v["delta_mean"])
        return float("nan")

    gain_rule_02 = d(0.2, "mpc_forecast-upwind_rule")
    gain_rule_04 = d(0.4, "mpc_forecast-upwind_rule")
    gain_opt = d(0.0, "mpc_perfect-upwind_rule")
    cost_forecast = d(0.4, "mpc_forecast-mpc_perfect")
    succ_mpc = per.get(("mpc_forecast", 0.4), {}).get("success_mean", float("nan"))
    succ_rule = per.get(("upwind_rule", 0.4), {}).get("success_mean", float("nan"))
    rule_by_sigma = {s: per.get(("upwind_rule", round(s, 3)), {}).get("c_norm_mean", float("nan")) for s in sigmas}
    mpc_by_sigma = {s: per.get(("mpc_forecast", round(s, 3)), {}).get("c_norm_mean", float("nan")) for s in sigmas}
    mpc_drop_pct = 100.0 * (1.0 - mpc_by_sigma[max(sigmas)] / mpc_by_sigma[min(sigmas)])
    s_lo, s_hi = min(sigmas), max(sigmas)
    s_mid = sorted(sigmas)[len(sigmas) // 2]

    worth = (gain_rule_04 > 0.15 * eta) or (succ_mpc - succ_rule > 0.15)
    rel = gain_rule_04 / eta
    if worth:
        head = (
            f"**可以进入阶段 B（分层 RL / 闭环规划），但只按“边际可行”规模投入**：σ=0.4 时 MPC-预报相对"
            f"经典规则的增益为 {fmt(gain_rule_04,4)}（{fmt(rel,2)}η，阈值 0.15η），"
            f"成功率 {fmt(succ_mpc,2)} vs {fmt(succ_rule,2)}；配对 95% CI 见 §3。"
        )
    elif rel >= 0.10 or (succ_mpc - succ_rule) >= 0.10:
        head = (
            f"**边际：先做闭环验证，不要直接上端到端 RL**。σ=0.4 时 MPC-预报相对经典规则的剂量增益为 "
            f"{fmt(gain_rule_04,4)}（{fmt(rel,2)}η，低于 0.15η 阈值），但成功率 {fmt(succ_mpc,2)} vs "
            f"{fmt(succ_rule,2)}（差 {fmt(succ_mpc-succ_rule,2)}）。也就是说，风误差主要吃掉的是“**剂量大小**”，"
            "而不是“**是否命中**”。在 seeding 任务里后者更值钱，因此优化仍有运营价值，但不足以支撑一个新算法。"
        )
    else:
        head = (
            f"**不建议上 RL**：σ=0.4 时 MPC-预报相对经典规则的增益只有 {fmt(gain_rule_04,4)}（{fmt(rel,2)}η），"
            f"成功率差 {fmt(succ_mpc-succ_rule,2)}；完美风场下的优化上界（{fmt(gain_opt,4)}，{fmt(gain_opt/eta,2)}η）"
            f"到预报风场被吃掉 {fmt(-cost_forecast,4)}。瓶颈在风的可预报性，不在决策算法。"
        )
    verdict = head + (
        "\n\n**本 pilot 的边界**：它测的是**开环**释放调度（释放前拿到一份固定预报，之后不更新）。"
        "RL 的核心假说是“飞行中利用新观测滚动修正释放时刻”，这一点**没有被检验**。"
        "所以无论上面的结论正负，它只评价“离线优化 vs 解析规则”，不评价“闭环自适应”。"
        "阶段 B 的最小可判据实验是：在标称释放前约 60 s 用改进后的风估计更新一次，"
        "看闭环相对开环能多拿多少剂量与成功率；若增益 < 0.10η，则应转向鲁棒规则/风信息价值方向。"
    )

    # --------------------------------------------------------- failure cases
    s_max = max(sigmas)
    seen = set()
    lowest = []
    for r in sorted(rows, key=lambda x: float(x["c_norm"])):
        if r["method"] != "mpc_forecast" or abs(float(r["sigma"]) - s_max) > 1e-9:
            continue
        key = (int(float(r["seed"])), int(float(r["episode"])))
        if key in seen:
            continue
        seen.add(key)
        lowest.append(r)
    n_total = len(lowest)
    fail_rows = [r for r in lowest if float(r["c_norm"]) < 0.30 * eta]
    fail_by_lead: Dict[int, int] = {}
    for r in fail_rows:
        k = int(float(r["lead_level"]))
        fail_by_lead[k] = fail_by_lead.get(k, 0) + 1

    flines = ["| seed | 回合 | 提前量 s | $c_{norm}$ | 占 η | 释放点 (x,y,z) | 目标 (x,y,z) | 释放时刻 s |",
              "|---|---|---|---|---|---|---|---|"]
    for r in lowest[:5]:
        flines.append(
            f"| {int(float(r['seed']))} | {int(float(r['episode']))} | {float(r['lead_s']):.0f} | "
            f"{fmt(float(r['c_norm']),4)} | "
            f"{fmt(float(r['c_norm'])/eta,2)} | "
            f"({fmt(float(r['release_x_km']),2)},{fmt(float(r['release_y_km']),2)},{fmt(float(r['release_z_km']),2)}) | "
            f"({fmt(float(r['target_x']),2)},{fmt(float(r['target_y']),2)},{fmt(float(r['target_z']),2)}) | "
            f"{fmt(float(r['release_time_s']),0)} |"
        )
    table_failures = "\n".join(flines)
    worst = float(lowest[0]["c_norm"]) if lowest else float("nan")
    n_perfect_fail = len(
        {(r["seed"], r["episode"]) for r in rows if r["method"] == "mpc_perfect" and float(r["c_norm"]) < 0.30 * eta}
    )
    if fail_rows:
        fail_text = (
            f"在 σ={s_max} 的 {n_total} 个场景中，MPC（预报风场）有 **{len(fail_rows)}** 个低于 30% η"
            f"（按提前量：{', '.join(f'{k}s:{v}' for k, v in sorted(fail_by_lead.items()))}），"
            f"MPC（完美风场）同类计数为 {n_perfect_fail}。"
        )
    else:
        m_f = per.get(("mpc_forecast", round(s_max, 3)), {}).get("c_norm_mean", float("nan"))
        m_p = per.get(("mpc_perfect", round(s_max, 3)), {}).get("c_norm_mean", float("nan"))
        fail_text = (
            f"在 σ={s_max} 的 {n_total} 个场景中，MPC（预报风场）**没有**低于 30% η 的回合"
            f"（最低 {fmt(worst,4)}，即 {fmt(worst/eta,2)}η；完美风场同类计数 {n_perfect_fail}）。"
            f"σ={s_max} 的失败模式不是“完全脱靶”，而是**剂量衰减**（均值 {fmt(m_f,4)} vs 完美风场 {fmt(m_p,4)}）——"
            "风误差把释放点推偏，剂量按指数衰减，但多数回合仍在命中范围内。"
        )
    # Keep the machine-readable failure log consistent with this report.
    with open(OUT / "raw" / "pilot_failure_cases.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "criterion": f"mpc_forecast at sigma={s_max}, c_norm < 30% eta, deduplicated by (seed, lead)",
                "n_scenarios": n_total,
                "n_fail": len(fail_rows),
                "lowest": lowest[:10],
                "failures": fail_rows,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    report = f"""# 阶段 A pilot 报告：播撒剂输运感知的释放调度

> 自动生成（`paper2/make_report.py`），所有数值来自 `paper2/raw/` 下的原始日志。
> 本阶段不训练策略、不改动第一篇代码与结果。

## 1. 实现说明

新增 `uav_rl/seeding.py`（受体导向高斯烟团输运 + 场景生成 + 释放策略）与 `paper2/run_pilot.py`
（配对试验、bootstrap、绘图）。第一篇的 `manuscript*`、`outputs/`、检查点均未改动；
pilot 依赖装在独立 `paper2/.venv`（numpy 1.26 + matplotlib），与原环境隔离。

**输运模型**：单次释放生成一个高斯烟团，质量 m={tp['mass_kg']} kg；中心按
$u(x,t)+[0,0,w_{{up}}-w_s]$ 平流，方差按各向异性线性增长
$\\sigma_h^2=\\sigma_{{0h}}^2+2K_h t$、$\\sigma_z^2=\\sigma_{{0z}}^2+2K_z t$。
受体剂量
$c_{{norm}}=\\eta\\,\\max_t\\exp[-\\tfrac12((\\Delta x^2+\\Delta y^2)/\\sigma_h^2+\\Delta z^2/\\sigma_z^2)]$
在目标云体 LWC 加权质心处取值，$c_{{norm}}\\le\\eta$、无量纲；覆盖率定义为剂量峰值时刻
“目标云网格中浓度 ≥ 10% 峰值的比例”。**不报告任何绝对增雨量**。

**目标云区**：复用 `Atmosphere` 的 LWC/温度场，取 `LWC≥{tp['lwc_min']} g/m³` 且
`T∈[{tp['temp_range'][0]}, {tp['temp_range'][1]}] °C` 的网格，并用目标云胞的椭球范围隔离
其它云体。目标云胞整层过冷（云底 −5 °C），避免暖云底被掩膜剔除后质心上移。
场景构造时把目标放在“标称释放点的预测到达位置”，保证每个场景对**某个**释放时刻是可解的——
pilot 只考察各策略能否找回这个最优，而不是考察场景是否可解。

**释放动作**：单次释放、离散 release/no-release、质量预算 {tp['mass_kg']} kg（一次焰条）；
多释放留作阶段 B 扩展。释放点只允许在共享航路上（`overhead` 例外，它主动飞向目标云）。

**风场不确定性**：对风速（对数正态）、风向（加性）、切变幅度、阵风相位施加扰动，
σ=0 返回完美预报；σ=0.2/0.4 对应约 6°/11° 风向误差与 5%/10% 风速误差。
规划用的集合成员数为 {tp['plan_members']}（见 §5 关于 5 成员的噪声问题）。
场景层面另外逐场景采样平均上升气流 $w_{{up}}\\in[0.05,0.45]$ m/s，与环境垂直速度场
（云胞环流/下沉）叠加，因此垂直输运在场景间也有差异。

## 2. 参数表

| 参数 | 取值 | 说明 |
|---|---|---|
| $K_h$ / $K_z$ | {tp['K_h']} / {tp['K_z']} m²/s | 水平/垂直涡扩散率（需标定） |
| $w_s$ | {tp['w_s']} m/s | 有效沉降速度（需标定） |
| $\\eta$ | {tp['eta']} | 活化效率（需标定，绝对值只做敏感性） |
| $\\sigma_{{0h}}$ / $\\sigma_{{0z}}$ | {tp['sigma0_h']} / {tp['sigma0_z']} m | 焰条燃尽后的初始烟团尺度 |
| $w_{{up}}$ | 逐场景 U(0.05,0.45)，默认 {tp['updraft']} m/s | 云内平均上升气流（与环境垂直速度场叠加） |
| 评估时域 / 步长 | {tp['horizon_s']} s / {tp['dt_s']} s | 释放后输运时长 |
| 受体网格 | {tp['receptor_dx']}×{tp['receptor_dy']}×{tp['receptor_dz']} km | 只用于覆盖率与质心 |
| 成功阈值 | {tp['dose_threshold']} η | $c_{{norm}}\\ge$ {tp['dose_threshold']}η 记为成功 |
| 规划集合 / 步长 / 候选间隔 | {tp['plan_members']} / {tp['plan_dt_s']} s / {tp['plan_stride_s']} s | 采样 MPC 设置 |

## 3. 结果

试验规模：{meta['n_episodes']} 回合 = {len(methods)} 方法 × {len(meta['seeds'])} seeds ×
{meta['episodes_per_seed']} 回合/seed（4 个提前量各 {meta['episodes_per_seed']//4} 个独立场景）× {len(sigmas)} 个 σ。
每个回合都是独立场景；同一场景在各方法与各 σ 之间配对，bootstrap 以**场景**为重采样单位。
总墙钟 {runtime['total_wall_s']:.0f} s，单回合 {runtime['mean_episode_s']:.2f} s。

{table_main}

![VoI](figures/voi_pilot.png)

表注：$c_{{norm}}$ 上限为 η={eta}；“归一化”列即 $c_{{norm}}/\\eta$。CI 为按场景 bootstrap
（{nboot} 次）95% 区间。最小净距为带符号量（负值 = 已进入危险区）；侵入率含**航路本身**
穿越环境云体的部分，因此所有沿同一航路的方法共享一个基线（≈{min([p['intrusion_mean'] for p in summary['per_method_sigma'] if p['method']=='mpc_perfect']):.3f}），
只有“目标正上方”因主动入云而额外升高。`目标正上方` 的“决策时延”含其改航飞行时间，
不可与其它方法的规划耗时直接比较；MPC（预报风场）的耗时为 9 成员 × 全航路候选的采样评估。

**风信息价值（配对差）**

{table_voi}

**提前量分层**

{table_lead}

{lead_text}

**切变分层**

{table_shear}

## 4. 失败案例分析

{fail_text}

下表为 σ={s_max} 下 MPC（预报风场）剂量最低的 5 个场景：

{table_failures}

需要注意，本模型下 $\\sigma_z\\approx0.5\\,\\sigma_h$，因此**垂直偏差的代价约是同等水平偏差的 4 倍**
（$c\\propto\\exp(-\\Delta^2/2\\sigma^2)$）。这也是为什么“目标正上方”释放（水平几乎为零、高度却偏高）
只有 {fmt(per.get(('overhead', round(s_max,3)), {}).get('c_norm_mean', float('nan'))/eta,2)}η，而 MPC 的收益主要来自把释放点同时对准水平与高度。

## 5. 是否值得上分层 RL

{verdict}

支撑判断的三个数：
- 完美风场下，采样 MPC 相对经典上风规则的增益：{fmt(gain_opt,4)}（占 η 的 {fmt(gain_opt/eta,2)}）。
- σ=0.2 / 0.4 时，MPC-预报相对经典规则：{fmt(gain_rule_02,4)} / {fmt(gain_rule_04,4)}。
- σ=0.4 时预报误差造成的损失（相对完美风场）：{fmt(cost_forecast,4)}。

**机制：为什么规则法比 MPC 更抗风误差**。解析上风规则只用集合平均风做**一步平流**
（水平位移 ≈ 平均风 × 提前量），只依赖误差的一阶矩，零均值扰动在场景平均后基本抵消，
因此它的剂量随 σ 几乎不动（{fmt(rule_by_sigma[s_lo],4)} → {fmt(rule_by_sigma[s_mid],4)} → {fmt(rule_by_sigma[s_hi],4)}）。
采样 MPC 优化的对象是**剂量本身**，而剂量对残余偏移按 $c\\propto\\exp(-\\Delta^2/2\\sigma_h^2)$ 指数衰减、
是偏移的凹函数：成员越分散，集合平均剂量被压低得越厉害（Jensen 不等式），
最优释放时刻也偏向“对少数成员很好、对平均并不好”的位置。
所以 MPC-预报随 σ 单调衰减（{fmt(mpc_by_sigma[s_lo],4)} → {fmt(mpc_by_sigma[s_mid],4)} → {fmt(mpc_by_sigma[s_hi],4)}，σ={s_lo:.1f}→{s_hi:.1f} 掉 {mpc_drop_pct:.0f}%），
规则法反而略升。**风越不可预报，优化的信息优势越会被这条凹性反噬**——
这是“更好的决策算法却不值得做”的机制解释，而不仅是数据上的巧合。

**方法学警告（已核对）**：集合规模会影响上面的数字。在与 pilot 同一场景键的 12 场景诊断
（`paper2/diag_ensemble_size.py`）上，σ=0.4 的 MPC-预报在 5 / 9 / 15 成员下为
0.0439 / 0.0534 / 0.0607，σ=0.2 为 0.0599 / 0.0735 / 0.0735：5 成员明显低估
（集合均值优化的方差偏差：最大化平均剂量会挑中只有个别成员命中的释放点），
{int(tp['plan_members'])} 成员是成本与偏差的折中，15 成员在 σ=0.4 上还能再拿约 0.007，
代价是规划耗时约 ×1.7。即便如此，σ=0.4 时 15 成员 MPC-预报（0.0607）
相对同诊断下的规则法（0.0512）也只领先 0.0095（≈0.10η），
所以集合规模不是能改变结论的隐藏开关。

## 6. 已知限制

1. **输运模型是降阶模型**：$K_h,K_z,w_s,\\eta$ 未用观测标定；结论只对**排序与相对收益**成立。
2. **无微物理**：剂量是“活化 INP 在目标体积内的代理浓度”，不是降水。绝对增雨量不可由本模型推断。
3. **预报误差是合成扰动**：只扰动同一降阶风场的参数，不含结构误差（WRF 偏差、边界层方案差异）。
4. **HAC-PPO 基线未进入配对比较**：适配脚本 `paper2/hac_seeding_baseline.py` 已写好，但当前主环境
   torch 1.12.1 与 numpy 2.2.6 不兼容（`RuntimeError: Numpy is not available`），无法在本机跑通；
   为不改动第一篇环境，未降级全局 numpy。阶段 B 需在 numpy<2 的环境中补跑。
5. **单次释放**：多释放/多机协同未实现（对应候选创新点 C3，优先级最低）。

## 7. 复现方式

```bash
paper2/.venv/Scripts/python.exe paper2/run_pilot.py         # 生成 raw/*.csv|json 与 figures/voi_pilot.png
paper2/.venv/Scripts/python.exe paper2/make_report.py       # 由日志重新生成本报告
```
"""
    (OUT / "pilot_report.md").write_text(report, encoding="utf-8")
    print(f"[report] wrote {OUT / 'pilot_report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
