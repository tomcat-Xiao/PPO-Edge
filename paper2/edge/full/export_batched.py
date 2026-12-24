"""Export a dynamic-batch copy of the edge policy (CPU throughput sweeps only).

The deployment graph (``policy_edge.onnx``) is static batch=1, which is what the
board actually runs.  For the batch 8/16 rows of the micro-benchmark matrix we
need a graph that accepts a batch dimension, so the inference wrapper is
re-written here with a symbolic batch instead of touching the phase-1 exporter
(its static shuffle-free graph is what was converted to RKNN).

    python paper2/edge/full/export_batched.py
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
from export_onnx import RecCell  # noqa: E402


class BatchedPred(torch.nn.Module):
    def __init__(self, pred):
        super().__init__()
        self.encoder = pred.encoder
        self.head = pred.head
        self.cell = RecCell(pred.gru)
        self.n_steps = 5
        self.hidden = int(pred.gru.hidden_size)

    def forward(self, seq):
        b = int(seq.shape[0])
        # encoder is Linear over the flattened frame, exactly like the
        # deployment graph: (B, T, 216) -> (B, T, 48)
        x = self.encoder(seq.reshape(b, self.n_steps, -1))
        h = torch.zeros(b, self.hidden)
        for k in range(self.n_steps):
            h = self.cell(x[:, k, :], h)
        return self.head(h)


class BatchedEdge(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.weather = m.weather
        self.state = m.state
        self.trunk = m.trunk
        self.actor_mean = m.actor_mean
        self.value = m.value
        self.cost_value = m.cost_value
        self.pred = BatchedPred(m.predictor)
        self.extra_dim = int(m.extra_dim)

    def forward(self, weather, state, hist):
        parts = [self.weather(weather), self.state(state)]
        if self.extra_dim > 0:
            parts.append(self.pred(hist))
        h = self.trunk(torch.cat(parts, dim=-1))
        return (self.actor_mean(h),
                torch.reshape(self.value(h), (-1,)),
                torch.reshape(self.cost_value(h), (-1,)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="outputs/checkpoints/model_ppo_shield_pred_seed101.pt")
    ap.add_argument("--out", default="paper2/edge/full/models/policy_b{batch}.onnx")
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()

    model, _ = load_policy(ROOT / args.checkpoint, device=torch.device("cpu"))
    model.eval()
    pol = BatchedEdge(model).eval()

    b = args.batch
    w = torch.randn(b, 8, 3, 9)
    s = torch.randn(b, 27)
    h = torch.randn(b, 5, 8, 3, 9)
    with torch.no_grad():
        ref = pol(w, s, h)

    out = ROOT / args.out
    if "{batch}" in str(args.out):
        out = ROOT / args.out.format(batch=b)
    out.parent.mkdir(parents=True, exist_ok=True)
    # Static batch: the predictor initialises its hidden state with
    # torch.zeros(b, hidden), and a traced symbolic batch would freeze here, so
    # one graph per batch size is both simpler and honest (the board graph is
    # static as well).
    torch.onnx.export(pol, (w, s, h), str(out),
                      input_names=["weather", "state", "hist"],
                      output_names=["mu", "value", "cost_value"],
                      opset_version=13, do_constant_folding=True)
    print(f"exported {out} batch={b} ({out.stat().st_size/1024:.1f} KB)")

    import onnxruntime as ort
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    mu, v, cv = sess.run(None, {"weather": w.numpy(), "state": s.numpy(), "hist": h.numpy()})
    print(f"batch={b} out={mu.shape},{v.shape},{cv.shape}")
    print(f"onnx-vs-torch |dmu|max = {float(np.abs(mu - ref[0].numpy()).max()):.3e}")


if __name__ == "__main__":
    main()
