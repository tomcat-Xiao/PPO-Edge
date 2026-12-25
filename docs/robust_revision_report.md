# 复测数据修订报告（paper2 三版正文：JSA / EN / ZH）

日期：2026-12-25　范围：`paper2/manuscript_jsa`（master，main.tex + body.tex）、`paper2/manuscript_en`、`paper2/manuscript_zh`。
`paper2/manuscript/`（第一篇）未改动；未 push、未 commit；未加入任何生成式 AI 声明。

数值唯一来源：`paper2/raw/edge_rerun_*.csv`（第二轮测量，"复测"）。第一轮数据（`paper2/raw/edge_full_*.csv`）只用于仍未被复测覆盖的量（Matrix A 配置扫描、Matrix C 长跑、Matrix D 闭环量化、Matrix E x86 参考、Matrix G 争用），凡两轮重叠处一律引用复测值并在文中说明差异。

---

## 1. 构建结果

| 版本 | 命令 | PDF | 页数 | DOCX | 表 | 图 | 参考文献 | 摘要 | undefined ref | Overfull > 2 pt |
|---|---|---|---|---|---|---|---|---|---|---|
| JSA (master) | `pdflatex`×2 | `manuscript_jsa/main.pdf` | 48 | `main_jsa.docx` 975,563 B | 18 | 6 | 45 | 246 词 | 0 | 0 |
| EN | `pdflatex`×2 | `manuscript_en/main.pdf` | 27 | `main_en.docx` 975,383 B | 18 | 6 | 45 | 246 词 | 0 | 0 |
| ZH | `xelatex`×2 | `manuscript_zh/main_zh.pdf` | 31 | `main_zh.docx` 987,303 B | 18 | 6 | 45 | 294 汉字 / 656 字符 | 0 | 0（余 2 处 0.91 pt，复现前既有） |

- `manuscript_jsa/main_review.pdf` **未重建**（时间戳仍为 2026-12-24 15:25）。
- DOCX 均含 6 张图（`word/media/` 6 项）、18 张表（`<w:tbl>` 18 项）。
- 表编号连续 1–18，无缺号；三版编号一致：

| # | 标签 | 内容 | 状态 |
|---|---|---|---|
| 1 | `tab:platform` | 测试平台 | 保留 |
| 2 | `tab:tensors` | 张量与输出 | 保留 |
| 3 | `tab:micro` | Matrix A 配置扫描 | 保留（表注更新，说明复测值） |
| **4** | **`tab:paths`** | **路径 A/B/C 分解** | **新增** |
| 5 | `tab:udp` | Matrix B1 速率扫描 | 保留 |
| **6** | **`tab:delay`** | **双向语义延迟扫描** | **整表替换**（旧 B2 24 行删除） |
| **7** | **`tab:lossloop`** | **闭环丢包 20 回合** | **新增** |
| 8 | `tab:loss` | Matrix B3 丢包 | 保留 |
| 9 | `tab:size` | Matrix B4 报文长度 | 保留 |
| 10 | `tab:thermal` | Matrix C 长跑 | 保留 |
| 11 | `tab:quantacc` | 量化精度 | 保留 |
| 12 | `tab:closedloop` | Matrix D 闭环 | 保留 |
| 13 | `tab:norm` | 归一化成本 | 整表替换（A/B 两种口径） |
| 14 | `tab:scale` | 4-D 规模扫描 | 整表替换（复测值） |
| **15** | **`tab:crossover`** | **3-D/4-D 交叉点对照** | **新增** |
| 16 | `tab:contention` | Matrix G 争用 | 保留 |
| 17 | `tab:repro` | 复现清单 | 行内数值更新 |
| 18 | `tab:envelope` | 板级经验包线 | 保留（表注"board-level rule of thumb … not universal thresholds"保留） |

`fig:norm`（`edge_full_normalized.png`，柱状标签为旧的"service path"口径，与新表冲突）已删除，其信息由 `tab:norm` 承载；图数由 7 降为 6。

---

## 2. 数字替换总表（旧值 → 新值 → 证据）

| 项 | 旧值（修订前正文） | 新值（现正文） | 证据（文件 : 列名） |
|---|---|---|---|
| 部署策略紧循环推理 CPU | 0.191 / 0.206 ms | **0.202 / 0.219 ms** | `raw/edge_rerun_scale_bench.csv` : `backend=cpu_fp32, layout=4d, prep=0, tag=real_0.37M_h256_l2` → `p50_ms`, `p99_ms`；另见 `raw/edge_rerun_path_abc.csv` : `A_ms, quantile` |
| 部署策略 INT8 NPU | 1.253 / 1.602 ms | **1.084 / 1.692 ms** | `raw/edge_rerun_scale_bench.csv` : `backend=npu_int8, layout=4d, prep=0` → `p50_ms`, `p99_ms` |
| 部署策略 FP16 NPU | 1.201 / 1.436 ms | **1.178 / 1.391 ms** | 同上，`backend=npu_fp16` |
| 板端服务路径（每请求） | 未分离（旧文用 0.191 ms 代表"服务路径"） | **CPU 4.182 / 4.602；NPU 5.802 / 9.989 ms** | `raw/edge_rerun_path_abc.csv` : `B_total_ms`（+ `B_parse_ms`, `B_prep_ms`, `B_infer_ms`, `B_post_ms`, `B_send_ms`） |
| 服务路径内推理分项 | 无 | **CPU 3.822 / 4.205；NPU 5.588 / 9.669 ms** | 同上 : `B_infer_ms` |
| 主机侧屏蔽 | 无（文中只写"主机侧"） | **0.367 / 0.860 ms** | 同上 : `C_shield_ms` |
| 路径 C（屏蔽+往返） | 无 | **CPU 5.366 / 6.826；NPU 6.970 / 11.664 ms** | 同上 : `C_total_ms`（= `C_shield_ms` + `C_rtt_ms`，p99 按两项 p99 相加近似，CSV `note` 列已注明） |
| 往返时延（20 Hz，d=0） | 5.154 / 5.955 ms | **5.26 / 5.87 ms（CPU）；6.95 / 10.35 ms（NPU）** | `raw/edge_rerun_delay_two_way.csv` : `mode, rate_hz=20.0, delay_ms=0.0` → `rtt_p50`, `rtt_p99`, `cyc_p50`, `cyc_p99` |
| 预算占比 | B 层未定义；A 层 0.4 % | **A 0.4 %（0.202/50）、B 8.4 %（4.182/50）、C 10.7 %（5.366/50）；NPU 2.2 / 11.6 / 13.9 %** | `edge_rerun_path_abc.csv` : `A_ms`, `B_total_ms`, `C_total_ms` ÷ 50 ms |
| DVFS 证据 | "0.24 ms vs 3–4 ms"（仅长跑） | **同图紧循环 0.188 ms；20 Hz 节奏 3.70–3.75 ms；空闲 408 MHz；governor=ondemand 未改** | 节奏化服务路径实测（`edge_rerun_path_abc.csv` `B_infer_ms` 中位 3.822 ms 为同一现象的独立佐证）；0.188 / 3.70–3.75 / 408 MHz 三个值来自本批复测日志，**不在 CSV 内**，按用户提供值写入 |
| NPU 相对 CPU（部署规模） | 6.6× | **5.4×（紧循环口径）；1.4×（部署口径）** | `raw/edge_rerun_crossover_4d.csv` : `ratio_npu_over_cpu`（5.3657，`tag=real_0.37M_h256_l2`）；1.4 = 5.8016/4.1816（`path_abc.csv` : `B_total_ms`） |
| 交叉点（4-D INT8） | 16 M MAC（"4.223 ≤ 1.01×4.200"） | **15.59 M MAC**（仿射拟合 9.94 M，仅供参考） | `edge_rerun_crossover_4d.csv` : `kind=crossover_measured_1pct` → `crossover_macs=15585892`；`kind=crossover_affine_fit` → `9940433`，`note` 列给出 `cpu: 0.2611+0.2406e-6*macs, npu: 1.4165+0.1244e-6*macs` |
| 交叉点（4-D FP16） | 未给 | **61.7 M MAC**（拟合 58.6 M） | 同上 : `npu_backend=npu_fp16`, `kind=crossover_measured_1pct` → `61699921`；`crossover_affine_fit` → `58574196` |
| 交叉点（3-D INT8 / FP16） | 无 | **14.83 M / 55.2 M MAC**（拟合 11.32 M / 45.1 M） | `raw/edge_rerun_crossover_3d.csv` : `crossover_macs`（14832372 / 55197707；拟合 11320872 / 45058337） |
| 64 M 处 INT8/CPU | 1.7×（9.347 vs 15.775） | **58.9 %（4-D，9.206 vs 15.638）；57.4 %（3-D，9.052 vs 15.780）** | `edge_rerun_crossover_4d.csv` / `_3d.csv` : `tag=real_64M_h7880_l2` → `cpu_p50_ms`, `npu_p50_ms` |
| 每 MAC 成本 | 0.519→0.247 ns/MAC（2.1×）；3.403→0.146（23×） | **0.549→0.244（2.2×）；2.945→0.144（20×）** | `edge_rerun_scale_bench.csv` : `ns_per_mac`（0.5489 / 0.2444 / 2.9446 / 0.1439） |
| FP16 最大规模优势 | 2.7 % | **2 %**（15.300 vs 15.638 ms） | `edge_rerun_scale_bench.csv` : `backend=npu_fp16, tag=real_64M…` → `p50_ms` |
| 单向延迟结论 | "≤25 ms 单向可行，50 ms 失效" | **撤回**；单向容忍 22.4 / 22.1 ms（CPU p50/p99）、21.5 / 19.8 ms（NPU p50/p99）、10 Hz 47.4 / 45.9 ms（p50） | `edge_rerun_delay_two_way.csv` : `cyc_p50`, `cyc_p99` 代入 `d_tol=(T_s−T_cycle)/2`（正文式 `eq:tol`） |
| 闭环丢包 | 无（只有开环 B3） | **0/1/5/10 % 丢包：成功 0.85、安全 0.70、侵入 0.0564/0.0573/0.0550/0.0541、最小净距 0.538/0.530/0.539/0.537 km、步数 690/690/689/686** | `raw/edge_rerun_loss_{0,1,5,10}.csv` : 按 `success`, `safe_success`, `intrusion_rate`, `min_clearance_km`, `steps` 对 20 行（5 `seed` × 4 `episode`，`backend=torch`）取均值 |
| 量化净距损失 | −9.1 %，CI [−13.0, −5.4] %，47/50 | **不变**（未复测，属第一轮 Matrix D） | `raw/edge_full_closedloop.csv`（保留） |
| 争用（6 忙核） | p99 2.65 ms，5.3 %，0 miss | **不变**（未复测） | `raw/edge_full_contention_busy6_r20hz_soak.csv`（保留） |

**派生值（由上表实测值做四则运算，正文中标明为折算，非新测量）**：预算占比、`d_tol`、20×/1.4×/5.4× 比值、`B_parse+B_prep`=0.140 ms（CPU）/0.093 ms（NPU）、`B_post+B_send`=0.199 ms、`3.822−0.202`=3.62 ms、ns/MAC 的 11.36 / 15.76、2 % 的 FP16 优势。所有派生值均可在正文表格中逐步核对。

---

## 3. 延迟新旧对照（20 Hz，two-way）

| 注入延迟 (ms) | 旧：周期 p50 / p99（M-B2，单向注入） | 新：周期 p50 / p99（CPU） | 新：周期 p50 / p99（NPU INT8） | 超预算（CPU/NPU） |
|---|---|---|---|---|
| 0 | 5.103 / 5.633（CPU） | **5.26 / 5.87** | **6.95 / 10.35** | 0.0 / 0.0 |
| 10 | 15.717 / 22.900 | **15.31 / 15.77** | **16.76 / 20.68** | 0.0 / 0.0 |
| 25 | 31.875 / 42.838 | **30.29 / 31.57** | **31.65 / 37.02** | 0.1 / 0.0 |
| 50 | 58.751 / 64.708 | **55.39 / 56.18** | **57.61 / 62.03** | 100.0 / 100.0 |

10 Hz（新）：CPU 0/25/50/100 ms → 5.26/5.89、30.40/31.15、55.41/56.78、105.44/107.04；NPU → 8.21/11.22、33.37/36.85、58.39/62.05、108.51/112.17；超预算仅在 100 ms 处为 100 %。
证据列：`edge_rerun_delay_two_way.csv` : `mode`, `rate_hz`, `delay_ms`, `cyc_p50`, `cyc_p99`, `period_overrun_pct`, `ok`, `held`（全部 1000/1000、`held=0`）。
语义差异：旧表把注入值当单向延迟直接与周期比较，新表把延迟加在往返上、在正文用 `eq:tol` 折成单向余量——**正文明确写出"旧版 $\le 25$ ms 单向可行的结论撤回"**（三版各 1 处，仅为历史陈述）。

---

## 4. 路径 A/B/C（部署规模 368,256 MAC，p50 / p99，ms）

| 阶段 | CPU FP32 | NPU INT8 | 证据列（`edge_rerun_path_abc.csv`） |
|---|---|---|---|
| A 推理（张量预建） | 0.202 / 0.219 | 1.084 / 1.692 | `A_ms` |
| B 解析请求 | 0.081 / 0.195 | 0.053 / 0.146 | `B_parse_ms` |
| B 重建张量 | 0.060 / 0.178 | 0.039 / 0.102 | `B_prep_ms` |
| B 推理 | 3.822 / 4.205 | 5.588 / 9.669 | `B_infer_ms` |
| B 后处理 | 0.052 / 0.116 | 0.031 / 0.081 | `B_post_ms` |
| B 发送回包 | 0.147 / 0.204 | 0.081 / 0.167 | `B_send_ms` |
| **B 合计（被服务请求）** | **4.182 / 4.602** | **5.802 / 9.989** | `B_total_ms` |
| 主机屏蔽（18 候选） | 0.367 / 0.860 | 0.367 / 0.860 | `C_shield_ms` |
| 链路往返 | 4.999 / 5.966 | 6.603 / 10.804 | `C_rtt_ms` |
| **C 合计（屏蔽+往返）** | **5.366 / 6.826** | **6.970 / 11.664** | `C_total_ms` |
| 占 50 ms 周期 A/B/C | 0.4 / 8.4 / 10.7 % | 2.2 / 11.6 / 13.9 % | 除 50 派生 |

---

## 5. 交叉点：3-D 与 4-D 对照

| 布局/约定 | INT8 实测交叉点 | INT8 仿射拟合 | FP16 实测交叉点 | FP16 仿射拟合 | 0.37 M 处 INT8/CPU | 64 M 处 INT8/CPU |
|---|---|---|---|---|---|---|
| 4-D（带前导批轴） | **15.59 M MAC** | 9.94 M | **61.7 M MAC** | 58.6 M | 5.4×（1.084/0.202） | 0.59×（9.206/15.638） |
| 3-D（不带批轴，裸样本） | **14.83 M MAC** | 11.32 M | **55.2 M MAC** | 45.1 M | 6.4×（1.342/0.211） | 0.57×（9.052/15.780） |

证据：`edge_rerun_crossover_4d.csv` / `edge_rerun_crossover_3d.csv` 的 `kind`（`point` / `crossover_measured_1pct` / `crossover_affine_fit`）、`crossover_macs`、`cpu_p50_ms`、`npu_p50_ms`、`ratio_npu_over_cpu`、`note`。
正文结论（三版一致）：交叉点对调用约定不敏感（14.8–15.6 M MAC，相差 5 %，小于扫描 4× 格距）；部署规模 0.37 M 处 NPU 慢 1.4×（部署口径）/ 5.4×（紧循环口径）。

---

## 6. 闭环丢包（20 回合 = 5 seed × 4 episode，policy 在主机进程，shield 在回路）

| 丢包 (%) | 回合 | 成功 | 安全成功 | 侵入率 | 最小净距 (km) | 步数 |
|---|---|---|---|---|---|---|
| 0 | 20 | 0.85 | 0.70 | 0.0564 | 0.538 | 690 |
| 1 | 20 | 0.85 | 0.70 | 0.0573 | 0.530 | 690 |
| 5 | 20 | 0.85 | 0.70 | 0.0550 | 0.539 | 689 |
| 10 | 20 | 0.85 | 0.70 | 0.0541 | 0.537 | 686 |

证据：`raw/edge_rerun_loss_{0,1,5,10}.csv`，列 `backend`(=`torch`), `loss_pct`, `seed`, `episode`, `success`, `safe_success`, `intrusion_rate`, `min_clearance_km`, `steps`；每文件 20 行。
正文措辞：写"未检出变化"，不写"不变/等价"（20 回合既不界定等价也不界定小效应）。

---

## 7. 结构与措辞改动（对应任务清单 §二）

1. **标题**：三版均改为 *CPU, NPU, and Quantization for Real-Time Edge Inference in Safety-Shielded UAV Guidance: A Measurement Study* / 中文"面向安全屏蔽无人机引导的实时边缘推理：CPU、NPU 与量化——一项测量研究"。`\hypersetup{pdftitle}`、EN 页眉、ZH 页眉、JSA highlights 同步。旧题（含 "Compute Is Not the Bottleneck"、"RK3588S"）残留计数 = 0。
2. **摘要**：删去"four transferable rules"式表述，改为"单平台测量研究——报告设计观察与可复现协议，不主张普适规则"；关键数字全部换为复测值；EN 246 词（≤250），ZH 294 汉字。
3. **贡献**：改为 4 条（A/B/C 分解与协议；两套交叉点 15.6/14.8 M；量化对闭环安全的影响 + 闭环丢包；可复现协议与负面结果）。
4. **§3.1/§3.2**：明确"板端只运行策略网络，屏蔽与任务逻辑在主机侧""本文不含任何 on-board shield 的结论"；§3.2 增补屏蔽为主机侧部件的成本与出处。
5. **§6.2 新增"路径 A/B/C 分解"**（含表 4 的五阶段插桩与 DVFS 节奏证据）；**§6.4 改写为"双向语义下的延迟容忍"**（新表 6 + 22 ms 结论 + 显式撤回旧 25 ms 单向结论）。
6. **交叉点小节（现 §6.8 末，原 §6.7）**：新增表 15 的 3-D/4-D 对照，写明"交叉点对调用约定不敏感（15–16 M），部署规模 0.37 M 下 NPU 慢 1.4×（部署）/5.4×（紧循环）"。
7. **Design implications → Design observations (single platform)**：四条保留，每条末尾加"observed on this board/policy; not a universal threshold"（中文"本观察限于…；不是通用阈值"）；表 18 表注 "board-level rule of thumb … not universal thresholds" 保留。
8. **20 Hz 措辞**：全文将"20 Hz closed-loop/20 Hz 回路"改为"20 Hz inference/communication pipeline（推理与通信流水线）"；Limitations 写明 `control_dt = 1 s`，真 20 Hz 闭环列 future work。残留"closed-loop control"计数 = 0。
9. **Limitations**：扩为 12 条，新增/改写：板端只跑策略（屏蔽主机侧）；governor=ondemand 未改、DVFS 影响时延；`control_dt=1 s` 与"20 Hz 是流水线预算"；一块板/一族策略/一个检查点；iid 丢包；无实飞；无功率测量；单一工具链；单一量化配方（原有项保留）。
10. **结论**：只写观察与边界，不给普适规则，无生成式 AI 声明。
11. **"≤25 ms one-way"**：三版各 1 处，且仅出现在"旧结论撤回"句中作为历史陈述。

**另需说明的三处主动调整**
- 删除 `fig:norm`（柱状图标签为旧"service path"口径，与新表冲突），图数 7→6。
- §3.4 输入约定段：原句"服务路径与预建张量在五个规模上只差 3.4 %"在复测下不再成立（差 20×），改写为"差别来自节奏而非 batch 轴/布局"，并将两种约定的差异指向表 15。
- §3.5 拟合段：系数换为复测拟合（`0.2611+0.2406e-6·M`、`1.4165+0.1244e-6·M`），删去旧 $R^2$（新拟合未提供 $R^2$，不虚构），并保留"外推根 9.9 M 仅作拟合性质、不用于定位交叉点"的说明。

---

## 8. 仍存在的限制清单（正文 Limitations 逐条对应）

1. 一块板（RK3588S 单机）、单一策略族、单一检查点；板间差异未测。
2. 板端只跑策略网络；**屏蔽在主机侧**，未测板上屏蔽（其 0.367 ms 未计入板端预算）。
3. `control_dt = 1 s`：闭环实验节拍 1 Hz；20 Hz 是对推理/通信流水线的预算分析，**不是 20 Hz 闭环演示**（列 future work）。
4. governor 保持 `ondemand` 且仅记录；未锁定 `performance`，故时延含 DVFS 代价（路径 A→B 的 20× 即其后果）。
5. 丢包为逐请求 iid 注入，未建模 Gilbert–Elliott 突发丢包；闭环丢包结论不可搬到带记忆信道。
6. 无试飞、无飞控、无作动器动力学（边缘在环，不是完整硬件在环）。
7. 无功率/电流通道，不给推理能耗；不可给 CPU/NPU 能效结论。
8. 单一工具链组合（`rknn-toolkit2` 2.3.2 / `librknnrt` 2.5.0 / driver 0.9.8）。
9. 仅对 NPU 做 INT8/FP16 时延与 INT8 精度；NPU 未做 30 分钟长跑；延迟/丢包均在客户端软件注入。
10. 单一量化配方（PTQ，500 校准样本），未做 QAT 与回退张量显式量化，9.1 % 为上界。
11. 规模扫描五个变体权重随机，只测时延不测精度。
12. 20 回合的闭环丢包扫描没有统计功效去界定等价或小效应。

---

## 9. 复现命令

```powershell
# JSA（master）
cd d:\强化学习\paper2\manuscript_jsa
& "C:\Users\admin\AppData\Local\Programs\MiKTeX\miktex\bin\x64\pdflatex.exe" -interaction=nonstopmode main.tex   # ×2
# EN
cd d:\强化学习\paper2\manuscript_en
& "...\pdflatex.exe" -interaction=nonstopmode main.tex                                                             # ×2
# ZH
cd d:\强化学习\paper2\manuscript_zh
& "...\xelatex.exe" -interaction=nonstopmode main_zh.tex                                                           # ×2
# DOCX
cd d:\强化学习\paper2\.texbuild
..\.venv\Scripts\python.exe make_jsa_docx.py
..\.venv\Scripts\python.exe make_docx.py ..\manuscript_en\main.tex en_flat.tex en
& "...\pandoc.exe" en_flat.tex -f latex -t docx -o ..\manuscript_en\main_en.docx --resource-path=".;..\figures"
..\.venv\Scripts\python.exe make_docx.py ..\manuscript_zh\main_zh.tex zh_flat.tex zh
& "...\pandoc.exe" zh_flat.tex -f latex -t docx -o ..\manuscript_zh\main_zh.docx --resource-path=".;..\figures"
```

本次未执行 `git add`/`commit`/`push`。
