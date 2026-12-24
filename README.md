# HAC-PPO on the edge: deployment characterisation and reproducible benchmark

Code, measurement data and manuscript sources for

> **Real-Time Edge Deployment of Safety-Shielded Reinforcement Learning for Weather-Modification
> UAVs: CPU, NPU, and Quantization Trade-offs**
> Qinghui Xiao, Jie Jia, Zhen Bin — submitted to *Journal of Systems Architecture*.

**This repository is a deployment characterisation and a reproducible benchmark. It proposes no new
algorithm.** The policy studied here (HAC-PPO: a constrained PPO policy behind a candidate-set safety
shield) is taken from the companion work; no retraining, fine-tuning or architectural change was made
for any measurement reported here. What the repository contains is the deployment path, the
instrumentation, the raw measurements and the scripts that turn them into the figures and tables of
the paper.

Companion repository for the training recipe, the ablations and the statistical comparison against
shield-only baselines: <https://github.com/tomcat-Xiao/HAC-PPO>.

---

## What is measured, in one table

| Quantity | Value |
|---|---|
| Deployed policy (368,256 MACs), A76 single thread, service path, p50 | **0.191 ms** |
| Same cell, p99 (share of the 20 Hz period) | 0.206 ms (0.4 %) |
| INT8 on the NPU, same service path, p50 | **1.253 ms** |
| NPU / CPU ratio at 368 KMAC | **6.6× slower** on the accelerator |
| Crossover between the two devices | measured bracket **16–64 M MAC** (INT8 1.7× faster at 64 M MAC); affine fit `M* = 10.7 M MAC` |
| INT8 vs FP32 minimum clearance | 0.607 → 0.552 km, **−9.1 %**, paired bootstrap 95 % CI **[−13.0, −5.4] %** |
| 20 Hz loop, 6 busy cores, cycle p99 | **2.65 ms** (5.3 % of the period), 0 deadline misses in 6000 steps |

Two reading rules are important and are stated in the paper. First, the 6.6× is an absolute latency
ratio on one graph, not a per-MAC verdict. Second, the affine crossover fit is a description of the
five measured sizes only; the discrete measurements, not the fit, bound the crossover, and the paper
reports both.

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
figures/                 the seven figures used in the paper
models/                  policy_edge.onnx, predictor_h.onnx and the seed-101 checkpoint actually deployed
docs/                    HARDWARE.md, REPRODUCE.md, GITHUB_UPLOAD.md
paper/                   JSA LaTeX sources (body.tex, main.tex, main_review.tex) — no PDF/DOCX
```

Figures are referenced by the LaTeX sources as `../figures/`, so build the paper from `paper/` with
`figures/` one level up.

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
* **Affine crossover model.** The fit `T(M) = a + bM` is descriptive inside 0.37–64 M MAC, is not
  extrapolated, and is reported together with the discrete bracket (16–64 M MAC) rather than
  reconciled with it.

## License

To be determined by the authors. No license is granted by this repository until the authors add one;
do not redistribute until then.

## Contact

* Jie Jia (corresponding author) — 70582@nchu.edu.cn
* Zhen Bin (corresponding author) — 1823373407@qq.com
