"""Expand the calibration npz into per-sample npy files and a RKNN dataset list.

Runs on the board with the system python3 (numpy only).

    python3 make_dataset.py 500
"""
import os
import sys

import numpy as np

n = int(sys.argv[1]) if len(sys.argv) > 1 else 500
d = np.load("calib.npz")
avail = len(d["weather"])
n = min(n, avail)
os.makedirs("calib", exist_ok=True)

lines = []
for i in range(n):
    w = np.ascontiguousarray(d["weather"][i], dtype=np.float32)
    s = np.ascontiguousarray(d["state"][i], dtype=np.float32)
    h = np.ascontiguousarray(d["hist"][i], dtype=np.float32)
    wp, sp, hp = f"calib/w_{i:04d}.npy", f"calib/s_{i:04d}.npy", f"calib/h_{i:04d}.npy"
    np.save(wp, w)
    np.save(sp, s)
    np.save(hp, h)
    lines.append(f"{wp} {sp} {hp}")

with open("dataset.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print(f"dataset.txt: {n} samples (of {avail} available), shapes "
      f"{d['weather'].shape[1:]} {d['state'].shape[1:]} {d['hist'].shape[1:]}")
