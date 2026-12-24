"""Export the trained edge policy (encoder + hazard predictor + actor) to ONNX.

Two graphs are produced:
  policy_edge.onnx : weather(1,8,3,9), state(1,27), hist(1,5,8,3,9)
                     -> mu(1,3), value(1,1), cost_value(1,1)
  predictor_h.onnx : single recurrent step with an explicit hidden state
                     frame(1,8,3,9), h_in(1,48) -> pred(1,108), h_out(1,48)

Design notes
------------
* ``ActorCritic.forward`` is re-implemented explicitly so the graph has no dynamic
  ``squeeze`` -> ``Equal``/``If`` subgraph (RKNN cannot lower ``If``).
* The GRU is unrolled into hand-written cells (MatMul/Add/Sigmoid/Tanh). RKNN has no
  native ``GRU`` op; unrolling keeps every MAC on the NPU instead of falling back to CPU.
  The unrolled form is exact - it matches ``torch.nn.GRU`` to float32 noise.
* Output shapes are pinned to static values and shape inference is re-run, because
  RKNN requires fully static tensors.

Usage (repo root, edge venv):
    python paper2/edge/export_onnx.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from uav_rl.algorithms.ppo import load_policy  # noqa: E402


class RecCell(torch.nn.Module):
    """Manual GRU cell matching torch.nn.GRU's gate order (r, z, n)."""

    def __init__(self, gru):
        super().__init__()
        self.w_ih = gru.weight_ih_l0
        self.w_hh = gru.weight_hh_l0
        self.b_ih = gru.bias_ih_l0
        self.b_hh = gru.bias_hh_l0
        self.hidden = int(gru.hidden_size)

    def forward(self, x, h):
        gi = F.linear(x, self.w_ih, self.b_ih)
        gh = F.linear(h, self.w_hh, self.b_hh)
        i_r, i_z, i_n = torch.chunk(gi, 3, dim=-1)
        h_r, h_z, h_n = torch.chunk(gh, 3, dim=-1)
        r = torch.sigmoid(i_r + h_r)
        z = torch.sigmoid(i_z + h_z)
        n = torch.tanh(i_n + r * h_n)
        return n + z * (h - n)


class ManualPredictor(torch.nn.Module):
    """HazardPredictor with the GRU unrolled over a static history window."""

    def __init__(self, pred):
        super().__init__()
        self.encoder = pred.encoder
        self.head = pred.head
        self.cell = RecCell(pred.gru)
        self.n_steps = 5
        self.hidden = int(pred.gru.hidden_size)

    def forward(self, seq):
        b = 1
        x = seq.reshape(b, self.n_steps, -1)
        x = self.encoder(x)
        h = torch.zeros(b, self.hidden)
        for k in range(self.n_steps):
            h = self.cell(x[:, k, :], h)
        return self.head(h)


class EdgePolicy(torch.nn.Module):
    """Deterministic inference wrapper: returns (mu, value, cost_value)."""

    def __init__(self, model):
        super().__init__()
        m = model
        self.weather = m.weather
        self.state = m.state
        self.trunk = m.trunk
        self.actor_mean = m.actor_mean
        self.value = m.value
        self.cost_value = m.cost_value
        self.pred = ManualPredictor(m.predictor)
        self.extra_dim = int(m.extra_dim)

    def forward(self, weather, state, hist):
        w = self.weather(weather)
        s = self.state(state)
        parts = [w, s]
        if self.extra_dim > 0:
            parts.append(self.pred(hist))
        h = self.trunk(torch.cat(parts, dim=-1))
        mu = self.actor_mean(h)
        v = torch.reshape(self.value(h), (1,))
        cv = torch.reshape(self.cost_value(h), (1,))
        return mu, v, cv


class PredStep(torch.nn.Module):
    """One recurrent step with an explicit hidden state (deployment form)."""

    def __init__(self, pred):
        super().__init__()
        self.encoder = pred.encoder
        self.head = pred.head
        self.cell = RecCell(pred.gru)

    def forward(self, frame, h_in):
        x = self.encoder(frame.reshape(1, 1, -1))[:, 0, :]
        h = self.cell(x, h_in)
        return self.head(h), h


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="outputs/checkpoints/model_ppo_shield_pred_seed101.pt")
    ap.add_argument("--out-dir", default="paper2/edge")
    ap.add_argument("--opset", type=int, default=13)
    ap.add_argument("--hist", type=int, default=5)
    args = ap.parse_args()

    model, ckpt = load_policy(ROOT / args.checkpoint, device=torch.device("cpu"))
    model.eval()
    assert model.predictor is not None, "checkpoint has no hazard predictor"

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    policy = EdgePolicy(model).eval()
    policy.pred.n_steps = int(args.hist)

    w = torch.zeros(1, 8, 3, 9)
    s = torch.zeros(1, 27)
    h = torch.zeros(1, args.hist, 8, 3, 9)
    with torch.no_grad():
        ref = policy(w, s, h)
        ref_full = model.forward(w, s, hist=h)  # original GRU path, for equivalence check

    print(f"unrolled-vs-torch-GRU |dmu|max = {float((ref[0] - ref_full[0]).abs().max()):.3e}")

    p1 = out_dir / "policy_edge.onnx"
    torch.onnx.export(
        policy, (w, s, h), str(p1),
        input_names=["weather", "state", "hist"],
        output_names=["mu", "value", "cost_value"],
        opset_version=args.opset, do_constant_folding=True,
    )
    print(f"exported {p1}")

    pred = PredStep(model.predictor).eval()
    frame = torch.zeros(1, 8, 3, 9)
    h0 = torch.zeros(1, int(model.predictor.gru.hidden_size))
    with torch.no_grad():
        pref = pred(frame, h0)
    p2 = out_dir / "predictor_h.onnx"
    torch.onnx.export(
        pred, (frame, h0), str(p2),
        input_names=["frame", "h_in"], output_names=["pred", "h_out"],
        opset_version=args.opset, do_constant_folding=True,
    )
    print(f"exported {p2}")

    import onnx
    import onnxruntime as ort

    static_out = {"policy_edge.onnx": {"mu": [1, 3], "value": [1], "cost_value": [1]},
                  "predictor_h.onnx": {"pred": [1, 108], "h_out": [1, 48]}}
    meta = {}
    for path in (p1, p2):
        m = onnx.load(str(path))
        for o in m.graph.output:
            dims = static_out[path.name].get(o.name)
            if dims:
                for d, v in zip(o.type.tensor_type.shape.dim, dims):
                    d.dim_value = v
                    d.ClearField("dim_param")
        m = onnx.shape_inference.infer_shapes(m)
        onnx.checker.check_model(m)
        onnx.save(m, str(path))
        meta[path.name] = {
            "ir_version": int(m.ir_version),
            "opset": [int(o.version) for o in m.opset_import],
            "size_kb": round(path.stat().st_size / 1024, 1),
            "inputs": [[i.name, [d.dim_value for d in i.type.tensor_type.shape.dim]]
                       for i in m.graph.input],
            "outputs": [[o.name, [d.dim_value for d in o.type.tensor_type.shape.dim]]
                        for o in m.graph.output],
            "n_nodes": len(m.graph.node),
            "op_types": sorted({n.op_type for n in m.graph.node}),
        }

    sess = ort.InferenceSession(str(p1), providers=["CPUExecutionProvider"])
    out = sess.run(None, {"weather": w.numpy(), "state": s.numpy(), "hist": h.numpy()})
    d_mu = float(np.abs(out[0] - ref[0].numpy()).max())
    print(f"onnx-vs-torch |dmu|max = {d_mu:.3e}")
    meta["policy_edge.onnx"]["onnx_vs_torch_mu_maxabs"] = d_mu
    meta["policy_edge.onnx"]["unrolled_vs_gru_mu_maxabs"] = float(
        (ref[0] - ref_full[0]).abs().max())
    meta["policy_edge.onnx"]["params"] = int(sum(p.numel() for p in model.parameters()))
    meta["policy_edge.onnx"]["predictor_params"] = int(
        sum(p.numel() for p in model.predictor.parameters()))
    meta["policy_edge.onnx"]["macs"] = int(_count_macs(policy))

    sess2 = ort.InferenceSession(str(p2), providers=["CPUExecutionProvider"])
    o2 = sess2.run(None, {"frame": frame.numpy(), "h_in": h0.numpy()})
    meta["predictor_h.onnx"]["onnx_vs_torch_pred_maxabs"] = float(
        np.abs(o2[0] - pref[0].numpy()).max())
    meta["predictor_h.onnx"]["onnx_vs_torch_h_maxabs"] = float(
        np.abs(o2[1] - pref[1].numpy()).max())
    print(f"onnx-vs-torch predictor |dh|max = {meta['predictor_h.onnx']['onnx_vs_torch_h_maxabs']:.3e}")

    with (out_dir / "onnx_meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps({k: {"op_types": v["op_types"], "n_nodes": v["n_nodes"]}
                      for k, v in meta.items()}, indent=1))


def _count_macs(module: torch.nn.Module) -> int:
    macs = 0
    hooks = []

    def conv_hook(mod, inp, out):
        nonlocal macs
        macs += int(out.numel() * mod.in_channels * mod.kernel_size[0] * mod.kernel_size[1] / mod.groups)

    def linear_hook(mod, inp, out):
        nonlocal macs
        macs += int(inp[0].numel() * mod.out_features)

    for m in module.modules():
        if isinstance(m, torch.nn.Conv2d):
            hooks.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, torch.nn.Linear):
            hooks.append(m.register_forward_hook(linear_hook))
    with torch.no_grad():
        module(torch.zeros(1, 8, 3, 9), torch.zeros(1, 27), torch.zeros(1, 5, 8, 3, 9))
    for hk in hooks:
        hk.remove()
    return macs


if __name__ == "__main__":
    main()
