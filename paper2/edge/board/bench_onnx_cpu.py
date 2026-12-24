"""Latency / throughput benchmark for the ONNX policy on CPU (ONNX Runtime FP32).

Same reporting shape as bench_rknn.py so the two rows can sit in one table.
The NPU is unusable on this board (ACL denies /dev/dri/renderD129 to this
account), so CPU FP32 is the only executable path and has to be measured
properly instead of guessed.

Read-only on the system side: governor / fan are recorded, never changed.

    PYTHONPATH=./env python3 bench_onnx_cpu.py policy_edge.onnx 1000 1
                                                              ^model  ^N ^threads
"""
import glob
import os
import sys
import time

import numpy as np
import onnxruntime as ort

MODEL = sys.argv[1] if len(sys.argv) > 1 else "policy_edge.onnx"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
THREADS = int(sys.argv[3]) if len(sys.argv) > 3 else 1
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
    p = "/sys/kernel/debug/rknpu/load"
    if os.path.exists(p):
        try:
            with open(p) as f:
                return f.read().strip()
        except OSError as e:
            return f"unreadable ({e.strerror})"
    return "not present (debugfs not mounted or needs root)"


def cpu_times():
    try:
        with open("/proc/stat") as f:
            parts = [int(x) for x in f.readline().split()[1:]]
    except OSError:
        return 0, 0
    idle = parts[3] + parts[4]
    return sum(parts), idle


def cpu_mhz():
    """Mean of the busy cores' current frequency, useful when only some cores run."""
    fs = []
    for p in sorted(glob.glob("/sys/devices/system/cpu/cpu*/cpufreq/scaling_cur_freq")):
        try:
            with open(p) as f:
                fs.append(int(f.read().strip()) // 1000)
        except OSError:
            pass
    return float(np.mean(fs)) if fs else 0.0


d = np.load("edge_ref.npz")
w, s, h = d["weather"][0], d["state"][0], d["hist"][0]

so = ort.SessionOptions()
so.intra_op_num_threads = THREADS
so.inter_op_num_threads = 1
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
sess = ort.InferenceSession(MODEL, sess_options=so, providers=["CPUExecutionProvider"])
feed = {"weather": w[None], "state": s[None], "hist": h[None]}

print(f"=== bench onnx-cpu {MODEL} n={N} threads={THREADS} ===")
print(f"governor={gov()}  freqs(MHz)={freqs()}  fan_pwm={fan()}")
print(f"npu_load: {npu_load()}")
print(f"ort={ort.__version__} providers={sess.get_providers()}")
t0 = temps()
print(f"temps_before={ {k: round(v, 2) for k, v in t0.items()} }")

pw = power_probe()
if pw:
    print("power/curr/voltage channels:")
    for name, ch, kind, val in pw:
        print(f"  {name:12s} {ch:14s} {kind:8s} {val}")
else:
    print("power/curr/voltage channels: NONE EXPOSED -> power not measurable with sysfs")

for _ in range(WARMUP):
    sess.run(None, feed)

c0, i0 = cpu_times()
m0 = cpu_mhz()
lat = np.empty(N, dtype=np.float64)
for i in range(N):
    t = time.perf_counter_ns()
    sess.run(None, feed)
    lat[i] = (time.perf_counter_ns() - t) / 1e6
c1, i1 = cpu_times()
m1 = cpu_mhz()

t1 = temps()
tot = c1 - c0
cpu_busy = 100.0 * (1.0 - (i1 - i0) / tot) if tot > 0 else float("nan")
p50, p95, p99 = np.percentile(lat, [50, 95, 99])
print(f"latency_ms: mean={lat.mean():.3f} std={lat.std():.3f} "
      f"p50={p50:.3f} p95={p95:.3f} p99={p99:.3f} min={lat.min():.3f} max={lat.max():.3f}")
print(f"throughput={1000.0/lat.mean():.1f} inf/s (single stream)")
print(f"cpu_busy(whole system)={cpu_busy:.1f}%  freq_mean {m0:.0f}->{m1:.0f} MHz")
print(f"temps_after={ {k: round(v, 2) for k, v in t1.items()} }")
for k in t1:
    if k in t0:
        print(f"  dT[{k}] = {t1[k]-t0[k]:+.2f} C")
print(f"freqs_after(MHz)={freqs()}  fan_pwm={fan()}")
print(f"control_period_20Hz=50ms -> headroom={50.0-p99:.3f} ms at p99")

tag = MODEL.replace(".onnx", "")
with open(f"bench_{tag}_t{THREADS}.csv", "w") as f:
    f.write("i,latency_ms\n")
    for i, v in enumerate(lat):
        f.write(f"{i},{v:.6f}\n")
print(f"saved bench_{tag}_t{THREADS}.csv")
