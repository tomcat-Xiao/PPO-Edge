# CPU, NPU, and Quantization for Real-Time Edge Inference in Safety-Shielded UAV Guidance: A Measurement Study

Code, measurement data and manuscript sources for

> **CPU, NPU, and Quantization for Real-Time Edge Inference in Safety-Shielded UAV Guidance:
> A Measurement Study**
> Qinghui Xiao, Jie Jia, Zhen Bin — submitted to *Journal of Systems Architecture*.
> Corresponding authors: 70582@nchu.edu.cn (Jie Jia), 1823373407@qq.com (Zhen Bin).

**This repository is a single-platform measurement study: design observations and a reproducible
protocol, not universal rules. It proposes no new algorithm.** The policy studied here (HAC-PPO: a
constrained PPO policy behind a candidate-set safety shield) is taken from the companion work; no
retraining, fine-tuning or architectural change was made for any measurement reported here. What the
repository contains is the deployment path, the instrumentation, the raw measurements and the scripts
that turn them into the figures and tables of the paper.

Companion repository for the training recipe, the ablations and the statistical comparison against
shield-only baselines: <https://github.com/tomcat-Xiao/HAC-PPO>.

---

## What is measured, in one table

Deployed policy: 368,256 MACs, single-threaded Cortex-A76 on the CPU; all values are p50 over the
retained samples.

| Quantity | Value |
|---|---|
| Path A — inference only, input tensors prebuilt | **CPU 0.202 ms / NPU INT8 1.084 ms** |
| Path B — on-board service path per request (parse, rebuild tensors, infer, post, send) | **CPU 4.182 ms / NPU INT8 5.802 ms** — the NPU is **1.4× slower** here |
| Path B share of the 20 Hz period (50 ms) | **8.4 %** |
| Path C — path B plus the host-side shield and the link round trip | **CPU 5.366 ms / NPU INT8 6.970 ms** |
| INT8 takeover point (measured, 1 % margin) | **4-D layout 15.59 M MAC**, **3-D layout 14.83 M MAC** |
| INT8 at 64 M MAC relative to the CPU | **58.9 %** of the CPU latency (4-D layout) |
| INT8 vs FP32 minimum clearance | 0.607 → 0.552 km, **−9.1 %**, paired bootstrap 95 % CI **[−13.0, −5.4] %** (n = 50) |
| One-way delay tolerance at 20 Hz, derived from the two-way sweep | **≈22 ms** |
| Closed loop with injected loss 0/1/5/10 % (20 episodes each) | success **0.85**, safe success **0.70** at every level — **no statistical power** at 20 episodes |
| 6 busy cores, cycle p99 | **2.65 ms** (5.3 % of the period), 0 deadline misses in 6000 steps |

Three reading rules are important and are stated in the paper. First, all of it is one board, one
policy family and one checkpoint. Second, the 1.4× is an absolute per-request latency ratio on a
single 0.37 M-MAC graph, not a per-MAC verdict; under a tight-loop convention the same graph shows
5.4×. Third, the takeover points above are the discrete measured crossings; the affine fit
(9.9 M and 11.3 M MAC) is reported next to them as a description of the measured sizes only and is
not used to locate the crossing.

The ≈20× gap between path A and path B on the CPU is **not attributed** to a single mechanism here;
candidate causes are input preparation, runtime scheduling and frequency scaling. No DVFS-based
explanation is claimed.

## Hardware

| Item | Value |
|---|---|
| Board | LubanCat-4, `embedfire,rk3588s-lubancat-4-v1` |
| SoC | Rockchip RK3588S: 4×Cortex-A76 @ 2.256 GHz + 4×Cortex-A55 @ 1.8 GHz |
| NPU | RK3588 NPU, 6 TOPS nominal at INT8 |
| Operating system | Debian 11, kernel 5.10.160 |
| NPU runtime | `librknnrt` 2.5.0, driver 0.9.8 |
| Model converter | `rknn-toolkit2` 2.3.2 (the 2.5.0 aarch64 build segfaults during graph building) |
| CPU inference runtime | ONNX Runtime 1.16.3, single thread |
| Host side | x86-64, Python 3.10, same LAN, UDP link |
| Governor / cooling | `ondemand`, recorded but never modified; passive, fan off |

Details, including the group-membership trap on `/dev/dri/card1`, are in [`docs/HARDWARE.md`](docs/HARDWARE.md).

## Layout

```
configs/                 default environment config + the training config of the released checkpoint
uav_rl/                  the minimal simulator package (atmosphere, UAV, sensor, env, shield, metrics)
scripts/                 train_all.py, evaluate_all.py, make_figures_tables.py (simulation side)
paper2/                  closed-loop, multi-release and edge drivers
  edge/                  export_onnx.py, deploy.py, udp_client.py, udp_suite.py, remote_job.py
  edge/board/            everything that runs on the board (benchmark, conversion, UDP server)
  edge/full/             the measurement matrices (bench, UDP, thermal, contention, size sweep, figures)
data/raw/                the CSV/JSON files the figures and tables are built from (no logs)
figures/                 the six figures cited by the paper, plus the superseded normalised-cost figure
models/                  policy_edge.onnx, predictor_h.onnx and the seed-101 checkpoint actually deployed
docs/                    HARDWARE.md, REPRODUCE.md, GITHUB_UPLOAD.md, robust_revision_report.md
paper/                   manuscript sources and compiled PDFs, per journal (no DOCX)
  jsa/                   main.tex, body.tex, main_review.tex, highlights.txt, cover_letter.txt, main.pdf
  en/                    main.tex, main.pdf
  zh/                    main_zh.tex, main_zh.pdf
  micpro/                main.tex, body.tex, main_review.tex, highlights.txt, main.pdf, main_review.pdf
  *.tex, *.txt           superseded flat JSA layout, kept unchanged
```

The LaTeX sources reference `../figures/`, so each per-journal directory resolves that path to
`paper/figures/`. Build them after copying `figures/` to `paper/figures/` (or from a temporary build
directory that has `figures/` one level up); the flat `paper/*.tex` files still resolve to the
repository-level `figures/`.

## Quick start

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The board-side dependencies (`rknn-toolkit2`, `rknnlite`, `librknnrt`) are **not** pip-installable
from PyPI in a portable way and are deliberately not pinned in `requirements.txt`; see
[`docs/HARDWARE.md`](docs/HARDWARE.md) for the exact combination that was used.

### 1. Simulation evaluation (no board required)

```bash
python scripts/evaluate_all.py --stages main        # task-level metrics of the released checkpoint
python scripts/make_figures_tables.py               # tables/figures from the simulation results
```

### 2. Closed-loop comparison of numerical paths (host side, ONNX Runtime)

```bash
python paper2/run_closedloop.py --smoke             # wiring check: 1 seed x 4 episodes
python paper2/run_closedloop.py                     # 5 seeds x 10 episodes, four backends
python paper2/make_closedloop_report.py             # tables, paired bootstrap, figure
```

`run_multirelease.py` and `make_multirelease_report.py` do the same for the multi-release budget.

### 3. ONNX export

```bash
python paper2/edge/export_onnx.py \
    --checkpoint models/model_hac_ppo_seed101.pt \
    --out-dir paper2/edge --opset 13
```

The export is checked against PyTorch (max component difference 4.17e-7 over 500 samples); the
recurrence is unrolled so that the deployed artefact carries no hidden state.

### 4. Conversion and bench on the board (SSH key authentication)

```bash
export HIL_HOST=<board address>        # PowerShell: $env:HIL_HOST="..."
export HIL_USER=<board account>        # must be in group `video` to open /dev/dri/card1
python paper2/edge/deploy.py push      # copy paper2/edge/board/*.py to ~/edge_pilot
python paper2/edge/deploy.py convert   # rknn-toolkit2 2.3.2, INT8 and FP16 recipes
python paper2/edge/remote_job.py --cmd "PYTHONPATH=./env python3 bench_scaled.py --onnx policy_edge.onnx"
```

No password is read from the environment and none is written to disk: authentication is key-based
(`ssh-agent` or `~/.ssh`). The board-side scripts use `$HOME/edge_pilot` and take the board address
from `HIL_HOST` / `HIL_USER`.

### 5. UDP edge-in-the-loop

```bash
python paper2/edge/remote_job.py --cmd "python3 udp_server.py --mode npu_int8 --port 9100"
python paper2/edge/udp_client.py --host $HIL_HOST --mode npu_int8 --steps 1000 \
    --out paper2/raw/edge_udp_npu_int8.csv
python paper2/edge/udp_suite.py --what base         # the layered matrix (rate, delay, loss, size)
python paper2/edge/full/udp_matrix.py --sweep all   # Matrix B, 1000 steps per cell
```

### 6. Figures from the shipped measurements

```bash
python paper2/edge/full/make_figures.py     # latency, UDP, thermal, closed-loop, normalised cost
python paper2/edge/full/plot_scaling.py     # model-size scaling and the crossover
```

## Data provenance and limitations

* **The size sweep uses random weights.** The five models of the 0.37 M–64 M MAC sweep come from the
  project's own `ActorCritic` class with only the trunk width and depth changed and with random
  weights. That sweep measures latency and nothing else; no accuracy statement is made for it.
* **One board, one policy family, one checkpoint.** All hardware numbers come from a single RK3588S
  unit, and all policy numbers from the seed-101 checkpoint of one architecture. Board-to-board
  variation (binning, thermal paste, memory speed) is unmeasured.
* **The shield runs on the host.** The board executes the policy network only. The 0.367 ms shield
  cost of path C is a host-side figure and is not part of the board budget; nothing here supports a
  claim about an on-board shield.
* **`control_dt = 1 s`.** The closed-loop experiments advance one decision per second. The 20 Hz
  budget in the tables is an inference-and-communication pipeline budget, not a 20 Hz closed-loop
  demonstration; a true 20 Hz loop is left as future work.
* **No flight test.** The closed loop is edge-in-the-loop over UDP: the simulator runs on a host, the
  policy on the board, and no flight controller is in the loop.
* **Packet loss is i.i.d.** Loss is injected on the client side by discarding the request, with no
  burst model, no traffic shaping and no kernel modification.
* **Toolkit and runtime versions differ.** Conversion used `rknn-toolkit2` 2.3.2 while execution used
  `librknnrt` 2.5.0; the 2.5.0 aarch64 converter aborts on this graph, so the pairing is not a
  preference. A different pairing may move the NPU numbers.
* **No power measurement.** The board exposes no usable power or current channel; no energy figure
  for inference appears anywhere in the paper. Watt-hours in the closed-loop tables are simulator
  energies of the vehicle.
* **Affine crossover model.** The fit `T(M) = a + bM` is descriptive inside 0.37–64 M MAC and is not
  extrapolated. Both the fit (9.9 M and 11.3 M MAC) and the discrete measured 1 % crossings
  (15.59 M and 14.83 M MAC) are reported; the discrete measurements bound the takeover point and the
  fit is not used for that.
* **The twenty-episode loss sweep has no statistical power.** Success 0.85 and safe success 0.70 are
  the same at 0, 1, 5 and 10 % loss; that is read as "no detectable change", not as equivalence.
