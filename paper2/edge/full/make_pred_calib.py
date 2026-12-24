"""Build a predictor-only calibration set (frame, h_in) for the INT8 conversion.

The predictor is stateful, so a naive calibration set of all-zero hidden states
would quantise ``h_in`` over a degenerate range.  This replays the 5-frame
history through the unrolled GRU and records the hidden state that each frame is
actually seen with, so the INT8 graph is calibrated on the deployed distribution.

    python paper2/edge/full/make_pred_calib.py --limit 200
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "paper2" / "edge"))

from uav_rl.algorithms.ppo import load_policy  # noqa: E402
from export_onnx import PredStep  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", default="paper2/raw/edge_calib.npz")
    ap.add_argument("--checkpoint", default="outputs/checkpoints/model_ppo_shield_pred_seed101.pt")
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--out", default="paper2/raw/edge_full_pred_calib.npz")
    args = ap.parse_args()

    d = np.load(ROOT / args.calib)
    n = min(args.limit, len(d["weather"]))
    model, _ = load_policy(ROOT / args.checkpoint, device=torch.device("cpu"))
    step = PredStep(model.predictor).eval()

    frames, h_ins, h_outs, preds = [], [], [], []
    with torch.no_grad():
        for i in range(n):
            hist = torch.from_numpy(d["hist"][i].astype(np.float32))  # (5,8,3,9)
            h = torch.zeros(1, int(model.predictor.gru.hidden_size))
            for k in range(hist.shape[0]):
                pred, h = step(hist[k:k + 1], h)
                frames.append(hist[k].numpy())
                h_ins.append(h.numpy()[0].copy())
                h_outs.append(h.numpy()[0].copy())
                preds.append(pred.numpy()[0])
    np.savez_compressed(ROOT / args.out,
                        frame=np.stack(frames).astype(np.float32),
                        h_in=np.stack(h_ins).astype(np.float32),
                        h_ref=np.stack(h_outs).astype(np.float32),
                        pred_ref=np.stack(preds).astype(np.float32))
    print(f"predictor calibration: {len(frames)} steps -> {args.out}")
    print(f"|h| mean={np.abs(np.stack(h_ins)).mean():.4f} "
          f"max={np.abs(np.stack(h_ins)).max():.4f}")


if __name__ == "__main__":
    main()
