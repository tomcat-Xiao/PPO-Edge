"""Produce reference outputs (PyTorch + ONNX Runtime) for the calibration set.

The board only runs RKNN; it compares against these arrays, so the accuracy table
in the report is a genuine three-way PyTorch / ONNX / RKNN comparison.

Usage:
    python paper2/edge/make_reference.py --limit 500
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from uav_rl.algorithms.ppo import load_policy  # noqa: E402
sys.path.insert(0, str(ROOT / "paper2" / "edge"))
from export_onnx import EdgePolicy  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", default="paper2/raw/edge_calib.npz")
    ap.add_argument("--checkpoint", default="outputs/checkpoints/model_ppo_shield_pred_seed101.pt")
    ap.add_argument("--onnx", default="paper2/edge/policy_edge.onnx")
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--out", default="paper2/raw/edge_ref.npz")
    args = ap.parse_args()

    d = np.load(ROOT / args.calib)
    n = min(int(args.limit), len(d["weather"]))
    w = d["weather"][:n].astype(np.float32)
    s = d["state"][:n].astype(np.float32)
    h = d["hist"][:n].astype(np.float32)
    print(f"reference over {n} samples")

    model, _ = load_policy(ROOT / args.checkpoint, device=torch.device("cpu"))
    pol = EdgePolicy(model).eval()
    mus, vs, cvs = [], [], []
    with torch.no_grad():
        for i in range(n):
            mu, v, cv = pol(torch.from_numpy(w[i:i + 1]), torch.from_numpy(s[i:i + 1]),
                            torch.from_numpy(h[i:i + 1]))
            mus.append(mu.numpy()[0]); vs.append(v.numpy()[0]); cvs.append(cv.numpy()[0])
    mu_t = np.stack(mus); v_t = np.stack(vs); cv_t = np.stack(cvs)

    import onnxruntime as ort
    sess = ort.InferenceSession(str(ROOT / args.onnx), providers=["CPUExecutionProvider"])
    mu_o, v_o, cv_o = [], [], []
    for i in range(n):
        out = sess.run(None, {"weather": w[i:i + 1], "state": s[i:i + 1], "hist": h[i:i + 1]})
        mu_o.append(out[0][0]); v_o.append(out[1][0]); cv_o.append(out[2][0])
    mu_o = np.stack(mu_o); v_o = np.stack(v_o); cv_o = np.stack(cv_o)

    print(f"torch-vs-onnx |dmu|max={np.abs(mu_t-mu_o).max():.3e}")
    print(f"action |mu| stats: mean={np.abs(mu_t).mean():.4f} max={np.abs(mu_t).max():.4f}")
    out = ROOT / args.out
    np.savez_compressed(out, mu=mu_t, value=v_t, cost_value=cv_t,
                        mu_onnx=mu_o, value_onnx=v_o, cost_value_onnx=cv_o,
                        weather=w, state=s, hist=h, action_ref=d["action"][:n])
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
