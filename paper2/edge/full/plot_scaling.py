"""Scaling figure: service-path latency vs model size for the three backends.

Data: paper2/raw/edge_full_scale_real_bench.csv (board, 500 iters / 50 warmup,
prep=1 = the inference service path).  Output: paper2/figures/edge_full_scaling.png
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "paper2" / "raw" / "edge_full_scale_real_bench.csv"
OUT = ROOT / "paper2" / "figures" / "edge_full_scaling.png"

rows = [r for r in csv.DictReader(RAW.open(encoding="utf-8-sig"))
        if r["backend"] and r["prep"] == "1" and r["p50_ms"]]

series = {"cpu_fp32": ("CPU FP32", "o", "#1f4e79"),
          "npu_int8": ("NPU INT8", "s", "#c00000"),
          "npu_fp16": ("NPU FP16", "^", "#7f7f7f")}

fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=200)
for backend, (label, marker, color) in series.items():
    pts = sorted(((int(r["macs"]), float(r["p50_ms"]), float(r["p99_ms"]))
                  for r in rows if r["backend"] == backend))
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    hi = [p[2] - p[1] for p in pts]
    ax.errorbar(xs, ys, yerr=[[0] * len(xs), hi], marker=marker, color=color,
                label=label, capsize=3, lw=1.5, ms=5, alpha=0.9)

ax.axhline(50.0, ls="--", lw=1.0, color="k", alpha=0.6)
ax.text(3.4e5, 52, "20 Hz budget (50 ms)", fontsize=7, color="k")
ax.axvline(368256, ls=":", lw=1.0, color="#2e7d32")
ax.text(3.6e5, 1.1, "deployed\n368 K MAC", fontsize=7, color="#2e7d32")
ax.axvline(1.6e7, ls=":", lw=1.0, color="#c00000", alpha=0.7)
ax.text(1.75e7, 0.35, "crossover\n~16 M MAC", fontsize=7, color="#c00000")

ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("model size (MACs, log scale)")
ax.set_ylabel("service-path latency p50 (ms, log scale)")
ax.set_xlim(2.5e5, 1.1e8)
ax.set_ylim(0.15, 90)
ax.grid(True, which="both", ls=":", lw=0.4, alpha=0.5)
ax.legend(fontsize=7, loc="upper left")
fig.tight_layout()
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT)
print(f"wrote {OUT} ({OUT.stat().st_size//1024} KB)")
