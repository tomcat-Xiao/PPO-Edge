"""Latency / throughput benchmark for one .rknn model, plus thermal and power probes.

Read-only on the system side: the governor is recorded, never changed.

    PYTHONPATH=~/edge_pilot/env python3 bench_rknn.py policy_edge_int8.rknn 1000
"""
import glob
import os
import subprocess
import sys
import time

import numpy as np
from rknnlite.api import RKNNLite

MODEL = sys.argv[1] if len(sys.argv) > 1 else "policy_edge_int8.rknn"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
WARMUP = 50


def temps():
    out = {}
    for z in sorted(glob.glob("/sys/devices/virtual/thermal/thermal_zone*")):
        try:
            with open(os.path.join(z, "type")) as f:
                name = f.read().strip()
            with open(os.path.join(z, "temp")) as f:
                out[name] = int(f.read().strip()) / 1000.0
        except OSError:
            pass
    return out


def gov():
    try:
        with open("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor") as f:
            return f.read().strip()
    except OSError:
        return "?"


def freqs():
    fs = []
    for p in sorted(glob.glob("/sys/devices/system/cpu/cpu*/cpufreq/scaling_cur_freq")):
        try:
            with open(p) as f:
                fs.append(int(f.read().strip()) // 1000)
        except OSError:
            pass
    return (min(fs), max(fs)) if fs else (0, 0)


def fan():
    for p in ("/sys/class/hwmon/hwmon8/pwm1", "/sys/devices/pwm-fan/target_pwm"):
        if os.path.exists(p):
            try:
                with open(p) as f:
                    return int(f.read().strip())
            except OSError:
                pass
    return None


def power_probe():
    """Look for any hwmon channel that exposes power/current/voltage."""
    found = []
    for h in sorted(glob.glob("/sys/class/hwmon/hwmon*")):
        try:
            with open(os.path.join(h, "name")) as f:
                name = f.read().strip()
        except OSError:
            name = "?"
        for pat, kind in (("power*_input", "power"), ("curr*_input", "current"),
                          ("in*_input", "voltage")):
            for p in glob.glob(os.path.join(h, pat)):
                try:
                    with open(p) as f:
                        val = f.read().strip()
                except OSError:
                    val = "?"
                found.append((name, os.path.basename(p), kind, val))
    return found


def npu_load():
    for p in ("/sys/kernel/debug/rknpu/load", "/sys/kernel/debug/rknpu/load"):
        if os.path.exists(p):
            try:
                with open(p) as f:
                    return f.read().strip()
            except OSError as e:
                return f"unreadable ({e.strerror})"
    return "not present (debugfs not mounted or needs root)"


def cpu_times():
    with open("/proc/stat") as f:
        parts = [int(x) for x in f.readline().split()[1:]]
    idle = parts[3] + parts[4]
    return sum(parts), idle


d = np.load("edge_ref.npz")
w, s, h = d["weather"][0], d["state"][0], d["hist"][0]

print(f"=== bench {MODEL} n={N} ===")
print(f"governor={gov()}  freqs(MHz)={freqs()}  fan_pwm={fan()}")
print(f"npu_load: {npu_load()}")
t0 = temps()
print(f"temps_before={ {k: round(v, 2) for k, v in t0.items()} }")

pw = power_probe()
if pw:
    print("power/curr/voltage channels:")
    for name, ch, kind, val in pw:
        print(f"  {name:12s} {ch:14s} {kind:8s} {val}")
else:
    print("power/curr/voltage channels: NONE EXPOSED -> power not measurable with sysfs")

rknn = RKNNLite(verbose=False)
assert rknn.load_rknn(MODEL) == 0, "load_rknn failed"
assert rknn.init_runtime() == 0, "init_runtime failed"

for _ in range(WARMUP):
    rknn.inference(inputs=[w, s, h], data_format="nchw")

c0, i0 = cpu_times()
lat = np.empty(N, dtype=np.float64)
for i in range(N):
    t = time.perf_counter_ns()
    rknn.inference(inputs=[w, s, h], data_format="nchw")
    lat[i] = (time.perf_counter_ns() - t) / 1e6
c1, i1 = cpu_times()
rknn.release()

t1 = temps()
tot = max(c1 - c0, 1)
cpu_busy = 100.0 * (1.0 - (i1 - i0) / tot)
p50, p95, p99 = np.percentile(lat, [50, 95, 99])
print(f"latency_ms: mean={lat.mean():.3f} std={lat.std():.3f} "
      f"p50={p50:.3f} p95={p95:.3f} p99={p99:.3f} min={lat.min():.3f} max={lat.max():.3f}")
print(f"throughput={1000.0/lat.mean():.1f} inf/s (single stream)")
print(f"cpu_busy(process-visible, whole system)={cpu_busy:.1f}%")
print(f"temps_after={ {k: round(v, 2) for k, v in t1.items()} }")
for k in t1:
    if k in t0:
        print(f"  dT[{k}] = {t1[k]-t0[k]:+.2f} C")
print(f"freqs_after(MHz)={freqs()}  fan_pwm={fan()}")

with open(f"bench_{MODEL.replace('.rknn','')}.csv", "w") as f:
    f.write("i,latency_ms\n")
    for i, v in enumerate(lat):
        f.write(f"{i},{v:.6f}\n")
print(f"saved bench_{MODEL.replace('.rknn','')}.csv")
