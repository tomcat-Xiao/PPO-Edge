# Reproducing the measurements

Every number in the paper comes from one of seven matrices. All of them are driver scripts in
`paper2/edge/full/` (host side) that drive one or more scripts in `paper2/edge/board/` (board side).
Nothing is typed by hand: each driver writes a CSV row per cell and the figures/tables are built from
those CSVs.

Environment for every command below:

```bash
export HIL_HOST=<board address>
export HIL_USER=<board account in group `video`>
# SSH keys only (ssh-agent or ~/.ssh); no password is read or stored
pip install -r requirements.txt
```

## 0. Artefacts

| File | What it is |
|---|---|
| `models/model_hac_ppo_seed101.pt` | the released checkpoint actually deployed (seed 101, PPO + shield + predictor) |
| `models/policy_edge.onnx` | that checkpoint exported with the recurrence unrolled (368,256 MACs, 165,924 parameters) |
| `models/predictor_h.onnx` | the separate hazard predictor used by the shield's risk rollout |
| `configs/config_hac_ppo_seed101.yaml` | the training config of the released checkpoint |

Re-create the ONNX file (and check it against PyTorch):

```bash
python paper2/edge/export_onnx.py --checkpoint models/model_hac_ppo_seed101.pt --out-dir paper2/edge
python paper2/edge/make_reference.py      # writes paper2/raw/edge_ref.npz, the calibration/replay set
```

## Matrix A — single-step micro-benchmarks

21 cells: backend × model variant × input convention × batch × layout × threads, 1000 iterations
after 50 warm-up iterations per cell.

```bash
python paper2/edge/full/bench_matrix.py
```

Output: `data/raw/edge_full_bench.csv` (one row per cell) and `data/raw/edge_full_bench_<tag>.csv`
(per-iteration latencies, used by the latency-distribution figure).

Reference values: CPU FP32 single thread, service path (`prep = 1`, `batch = 1`): **0.2007 ms** p50 /
0.2193 ms p99. The deployed policy is re-measured inside the size sweep at 0.191 ms.

## Matrix B — the UDP loop

Tiered sweep, not the full cross product (which would be 864 cells): backend × rate (12 cells),
one-way delay × rate (18), packet loss (8), datagram size (8); 1000 steps per cell.

```bash
python paper2/edge/remote_job.py --cmd "python3 udp_server.py --mode cpu_fp32 --port 9100"
python paper2/edge/full/udp_matrix.py --sweep all
python paper2/edge/udp_suite.py --what base        # the earlier, smaller suite
```

Output: `data/raw/edge_full_udp_cells.csv` plus per-cell CSVs such as
`edge_full_udp_s4_cpu_fp32_r20_d0_l0_p5304.csv`.

Reference values at 20 Hz: round trip 5.154 ms p50 / 5.955 ms p99 on the CPU path; a 25 ms one-way
delay meets the budget, 50 ms misses on every step; 10 % loss becomes 9.8 % held actions with zero
timeouts.

## Matrix C — thermal soaks and CPU contention

```bash
python paper2/edge/full/thermal_long.py --rates 10,20 --minutes 30
python paper2/edge/full/contention.py --cores 0,1,2,4,6 --hz 20 --minutes 5
```

Output: `data/raw/edge_full_thermal*.csv` (30-minute soaks) and
`data/raw/edge_full_contention*.csv` (five levels of external load, 6000 steps each).

Reference values: with six of eight cores held by a pinned spin loop, cycle p99 is **2.65 ms**, 5.3 %
of the 50 ms period, and `R_miss = 0` over 6000 steps. The zero-core row is a DVFS artefact and is not
the contention baseline (one busy core at 1104 MHz is).

## Matrix D — closed loop over the numerical paths

```bash
python paper2/edge/full/quant_closedloop.py     # on-board backends: ONNX FP32, RKNN INT8, RKNN FP16
python paper2/run_closedloop.py --smoke         # wiring check of the local four-backend driver
python paper2/run_closedloop.py                 # 5 seeds x 10 episodes per backend
python paper2/make_closedloop_report.py         # table, paired bootstrap, figure
```

Output: `data/raw/edge_full_closedloop.csv` (on-board) and `data/raw/closedloop_episodes.csv` +
`closedloop_summary.json` (simulator driver).

Reference values: 47/50 successes in every arm; minimum clearance 0.607 → 0.552 km for INT8
(−9.1 %, paired bootstrap over 10,000 resamples, 95 % CI [−13.0, −5.4] %, n = 50, d_z = −0.66).

## Matrix E — x86 reference

```bash
python paper2/edge/full/x86_baseline.py
```

Output: `data/raw/edge_full_x86.csv`. Used only to normalise cost per MAC (0.177 ns/MAC on one x86
core against 0.545 ns/MAC on one A76 core).

## Matrix F — model-size sweep and the crossover

```bash
python paper2/edge/full/scale_real_family.py     # 5 trunk sizes of the real graph, service path
python paper2/edge/full/scale_variants.py        # the earlier re-implemented-MLP sweep (kept for the record)
python paper2/edge/full/plot_scaling.py          # scaling figure from edge_full_scale_real_bench.csv
```

Output: `data/raw/edge_full_scale_real_bench.csv` (the five sizes used in the paper) and
`data/raw/edge_full_scale_bench.csv` (the earlier sweep).

The five variants carry **random weights**: this matrix measures latency only and makes no accuracy
claim. Reference values (p50, MAC → CPU / INT8 ms): 0.368 M → 0.191 / 1.253; 1.000 M → 0.587 / 1.408;
4.010 M → 1.222 / 1.973; 15.989 M → 4.200 / 4.223; 63.991 M → 15.775 / 9.347.

Affine fits `T(M) = a + bM` on those five points (M in M MAC, T in ms): CPU `a = 0.248`,
`b = 0.243`, `R² = 0.9998`; INT8 `a = 1.502`, `b = 0.125`, `R² = 0.9853`; the crossing is
`M* = (a_NPU − a_CPU)/(b_CPU − b_NPU) = 10.7 M MAC`. The fit is descriptive: the discrete
measurements, not the fit, bracket the crossover at 16–64 M MAC.

## Figures

```bash
python paper2/edge/full/make_figures.py     # latency, UDP delay/loss, thermal drift, closed loop, ns/MAC
python paper2/edge/full/plot_scaling.py     # model-size scaling and the crossover
```

The seven figures used by the paper are already in `figures/`. `make_figures.py` also rewrites
`data/raw/edge_full_tables.md`, the markdown tables that are inlined into the reports.

## Paper

```bash
cd paper
pdflatex main.tex && pdflatex main.tex            # clean reading copy
pdflatex main_review.tex && pdflatex main_review.tex   # line-numbered review copy
```

Both files share `body.tex`, and both resolve figures through `../figures/`.
