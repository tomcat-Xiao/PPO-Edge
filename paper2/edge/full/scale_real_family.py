"""Matrix B.2 driver (real family): model-scale sweep of the *deployed* network class.

``scale_variants.py`` exported a re-implementation of the MLP trunk.  rknn-toolkit2
2.3.2 then failed on every one of those graphs in ``build -> fuse_ops ->
infer_shapes -> extend_op.update_model_value_info -> KeyError: ''`` while the same
toolchain converted the real ``policy_edge.onnx``.  This driver therefore exports
variants of the *actual* deployed graph:

    uav_rl.algorithms.networks.ActorCritic(state_dim=27, hidden=H,
        use_weather_encoder=True, extra_dim=108, use_predictor=True,
        predictor_hidden=48)

wrapped by the very same inference wrapper the deployed file was exported with,
``paper2.edge.export_onnx.EdgePolicy`` (unrolled GRU -> MatMul/Add/Sigmoid/Tanh,
explicit ``ActorCritic.forward`` rewrite, static output shapes).  Nothing about the
forward pass is rewritten here: the only knob is the trunk - its width ``H`` and its
depth ``L``.  Weather encoder, state head, HazardPredictor(hidden=48), the three
heads and the hidden-state handling are the deployed ones, untouched.

Weights are random (fixed seed, ``orthogonal_init`` exactly as ``ActorCritic`` does
it, nothing loaded from a checkpoint): the sweep answers "how does latency scale
with MACs", not "what does the trained policy do".

Sizing (same accounting as ``scale_variants.py``, which is why the anchor row
reproduces the deployed graph's 368,256 MACs from ``onnx_meta.json`` exactly):
  macs        forward hooks on Conv2d/Linear over an ``EdgePolicy`` forward, i.e.
              ``export_onnx._count_macs`` -- the numbering the deployed file's
              manifest used.  The unrolled GRU cell contributes MatMul nodes, which
              module hooks cannot see, so its ~70 k MACs are outside the count in
              the baseline and in every variant alike.
  params      sum(p.numel() for p in ActorCritic.parameters())
  onnx_bytes  os.stat() of the exported file
  op_set_hash first 12 hex of sha1 over the sorted ONNX op-type set
  x86 p50/p99 ONNX Runtime, CPUExecutionProvider, 1 intra-op thread, 500 iterations
              after 50 warm-up passes, perf_counter_ns() per iteration

    python paper2/edge/full/scale_real_family.py
    python paper2/edge/full/scale_real_family.py --targets 0.37M,1M --iters 100

Needs an interpreter with torch + onnx + onnxruntime; on this workstation that is
``paper2/edge/.venv/Scripts/python.exe``.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import math
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "paper2" / "edge"))

from uav_rl.algorithms.networks import ActorCritic, orthogonal_init  # noqa: E402
from export_onnx import EdgePolicy, _count_macs  # noqa: E402  (the deployed wrapper)

STATE_DIM = 27
PRED_HIDDEN = 48        # HazardPredictor(hidden=48)
EXTRA_DIM = 4 * 3 * 9   # ... whose output is the 4x3x9 hazard ring -> 108
HIST = 5
WEATHER_DIM = 32        # WeatherEncoder(8, 32)
TRUNK_IN = WEATHER_DIM + 64 + EXTRA_DIM      # 204, same as policy_edge.onnx
HEAD_MACS = 3 + 1 + 1   # actor_mean + value + cost_value, per hidden unit
SEED = 20261224
DEPLOYED_MACS = 368256  # onnx_meta.json: macs of policy_edge.onnx

# (label, target MACs); the label is what the ONNX file name carries.
TARGETS = [("0.37M", 370_000), ("1M", 1_000_000), ("4M", 4_000_000),
           ("16M", 16_000_000), ("64M", 64_000_000)]
# The deployed trunk (hidden=256, two linears) is the anchor for 0.37M.
PINNED = {"0.37M": (256, 2)}

FIELDS = ["tag", "target_macs", "macs", "params", "hidden", "layers", "onnx_bytes",
          "op_set_hash", "x86_p50_ms", "x86_p99_ms", "ns_per_mac"]


def trunk_layers(hidden: int, layers: int):
    """Trunk block with the deployed module pattern (Linear+ReLU), width ``hidden``."""
    trunk = [nn.Linear(TRUNK_IN, hidden), nn.ReLU()]
    for _ in range(int(layers) - 1):
        trunk += [nn.Linear(hidden, hidden), nn.ReLU()]
    return nn.Sequential(*trunk)


def build_model(hidden: int, layers: int, seed: int = SEED) -> ActorCritic:
    """Real ActorCritic; only the trunk width/depth departs from the deployed config."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = ActorCritic(state_dim=STATE_DIM, hidden=int(hidden), use_weather_encoder=True,
                        extra_dim=EXTRA_DIM, use_predictor=True,
                        predictor_hidden=PRED_HIDDEN)
    if int(layers) != 2:                       # L=2 is the class's own trunk
        model.trunk = trunk_layers(hidden, layers)
        model.trunk.apply(lambda m: orthogonal_init(m, math.sqrt(2)))
    return model


def wrap(model: ActorCritic) -> EdgePolicy:
    """Same wrapper (and same unrolled GRU) the deployed policy_edge.onnx used."""
    policy = EdgePolicy(model).eval()
    policy.pred.n_steps = HIST
    return policy


def measured_macs(policy: EdgePolicy) -> int:
    return int(_count_macs(policy))


def trunk_macs(hidden: int, layers: int) -> int:
    """Analytic counterpart of the hook count, trunk + heads only."""
    return TRUNK_IN * hidden + (layers - 1) * hidden * hidden + HEAD_MACS * hidden


def base_macs() -> int:
    """Everything that does not depend on (H, L), measured on the real family."""
    return measured_macs(wrap(build_model(8, 2))) - trunk_macs(8, 2)


def solve_hidden(target: int, layers: int, base: int) -> int:
    """Width for ``layers`` at ``target`` MACs, x8 aligned."""
    budget = max(target - base, 1)
    a = TRUNK_IN + HEAD_MACS                     # 149
    if layers <= 2:
        h = (-a + math.sqrt(a * a + 4 * budget)) / 2.0
    else:
        m = layers - 1
        h = (-a + math.sqrt(a * a + 4 * m * budget)) / (2.0 * m)
    return max(8, int(round(h / 8.0)) * 8)


def pick_shape(label: str, target: int, base: int):
    """(hidden, layers, measured macs) - pinned for the anchor, else best fit."""
    if label in PINNED:
        hidden, layers = PINNED[label]
        return hidden, layers, measured_macs(wrap(build_model(hidden, layers)))
    best = None
    for layers in (2, 3, 4):
        hidden = solve_hidden(target, layers, base)
        macs = measured_macs(wrap(build_model(hidden, layers)))
        err = abs(macs - target) / target
        if best is None or err < best[0] - 1e-12:
            best = (err, hidden, layers, macs)
    return best[1], best[2], best[3]


def finalize_onnx(path: Path) -> dict:
    """Pin the three static output shapes, re-run shape inference, check, hash ops.

    Identical post-processing to ``export_onnx.py``: RKNN needs fully static tensors.
    """
    import onnx

    static_out = {"mu": [1, 3], "value": [1], "cost_value": [1]}
    m = onnx.load(str(path))
    for o in m.graph.output:
        dims = static_out.get(o.name)
        if dims:
            for d, v in zip(o.type.tensor_type.shape.dim, dims):
                d.dim_value = v
                d.ClearField("dim_param")
    m = onnx.shape_inference.infer_shapes(m)
    onnx.checker.check_model(m)
    onnx.save(m, str(path))

    ops = sorted(Counter(n.op_type for n in m.graph.node).items())
    unnamed = sum(1 for n in m.graph.node if not n.name)
    return {
        "ops": dict(ops),
        "op_set": frozenset(op for op, _ in ops),
        "op_set_hash": hashlib.sha1(
            ",".join(op for op, _ in ops).encode("utf-8")).hexdigest()[:12],
        "n_nodes": len(m.graph.node),
        "unnamed_nodes": unnamed,
        "inputs": [[i.name, [d.dim_value for d in i.type.tensor_type.shape.dim]]
                   for i in m.graph.input],
        "outputs": [[o.name, [d.dim_value for d in o.type.tensor_type.shape.dim]]
                    for o in m.graph.output],
    }


def export_onnx(policy: EdgePolicy, path: Path) -> dict:
    w = torch.zeros(1, 8, 3, 9)
    s = torch.zeros(1, STATE_DIM)
    h = torch.zeros(1, HIST, 8, 3, 9)
    path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    torch.onnx.export(policy, (w, s, h), str(path),
                      input_names=["weather", "state", "hist"],
                      output_names=["mu", "value", "cost_value"],
                      opset_version=13, do_constant_folding=True)
    info = finalize_onnx(path)
    info["export_s"] = time.perf_counter() - t0
    return info


def verify_onnx(path: Path, policy: EdgePolicy, model: ActorCritic) -> dict:
    """ONNX vs the exported torch module, plus unrolled-GRU vs torch.nn.GRU."""
    import onnxruntime as ort

    g = torch.Generator().manual_seed(SEED)
    w = torch.randn(1, 8, 3, 9, generator=g)
    s = torch.randn(1, STATE_DIM, generator=g)
    h = torch.randn(1, HIST, 8, 3, 9, generator=g)
    with torch.no_grad():
        ref = policy(w, s, h)
        ref_gru = model.forward(w, s, hist=h)
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    out = sess.run(None, {"weather": w.numpy(), "state": s.numpy(), "hist": h.numpy()})
    d_onnx = max(float(np.abs(np.asarray(o) - r.numpy()).max())
                 for o, r in zip(out, ref))
    d_gru = float((ref[0] - ref_gru[0]).abs().max())
    return {"onnx_vs_torch": d_onnx, "unrolled_vs_gru": d_gru}


def bench_ort(path: Path, iters: int, warmup: int, threads: int = 1):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(path), sess_options=so,
                                providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(SEED)
    feed = {"weather": rng.standard_normal((1, 8, 3, 9), dtype=np.float32),
            "state": rng.standard_normal((1, STATE_DIM), dtype=np.float32),
            "hist": rng.standard_normal((1, HIST, 8, 3, 9), dtype=np.float32)}
    for _ in range(warmup):
        sess.run(None, feed)
    lat = np.empty(iters, dtype=np.float64)
    for i in range(iters):
        t = time.perf_counter_ns()
        sess.run(None, feed)
        lat[i] = (time.perf_counter_ns() - t) / 1e6
    p50, p99 = np.percentile(lat, [50, 99])
    return float(p50), float(p99)


def deployed_op_set():
    """Op set of the real policy_edge.onnx, or None when it is not on this machine."""
    ref = ROOT / "paper2" / "edge" / "policy_edge.onnx"
    if not ref.exists():
        return None, None
    import onnx

    m = onnx.load(str(ref))
    return frozenset(n.op_type for n in m.graph.node), ref


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--targets", default=",".join(t for t, _ in TARGETS),
                    help=f"comma-separated MAC targets, from {[t for t, _ in TARGETS]}")
    ap.add_argument("--out-dir", default=str(ROOT / "paper2" / "edge" / "full" / "models_scale"))
    ap.add_argument("--manifest",
                    default=str(ROOT / "paper2" / "raw" / "edge_full_scale_real_manifest.csv"))
    ap.add_argument("--iters", type=int, default=500)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    wanted = {t.strip() for t in args.targets.split(",") if t.strip()}
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    base = base_macs()
    print(f"real-family base MACs (no trunk) = {base:,}; "
          f"deployed anchor must measure {DEPLOYED_MACS:,}", flush=True)
    ref_ops, ref_path = deployed_op_set()
    if ref_ops is None:
        print("policy_edge.onnx not found -> printing per-variant op histograms only",
              flush=True)
    else:
        print(f"reference {ref_path.name}: {len(ref_ops)} op types "
              f"{sorted(ref_ops)}", flush=True)

    rows = []
    for label, target in TARGETS:
        if label not in wanted:
            continue
        tag = ""
        try:
            t0 = time.perf_counter()
            hidden, layers, macs = pick_shape(label, target, base)
            tag = f"real_{label}_h{hidden}_l{layers}"
            model = build_model(hidden, layers, args.seed)
            policy = wrap(model)
            params = int(sum(p.numel() for p in model.parameters()))
            onnx_path = out_dir / f"{tag}.onnx"
            info = export_onnx(policy, onnx_path)
            v = verify_onnx(onnx_path, policy, model)
            size = onnx_path.stat().st_size
            p50, p99 = bench_ort(onnx_path, args.iters, args.warmup, args.threads)
            rel = (macs - target) / target * 100.0
            row = {
                "tag": tag, "target_macs": target, "macs": macs, "params": params,
                "hidden": hidden, "layers": layers, "onnx_bytes": size,
                "op_set_hash": info["op_set_hash"],
                "x86_p50_ms": round(p50, 4), "x86_p99_ms": round(p99, 4),
                "ns_per_mac": round(p50 * 1e6 / max(macs, 1), 4),
            }
            rows.append(row)
            flag = "" if abs(rel) <= 10.0 else "  <-- OUTSIDE +/-10%"
            print(f"\n[{tag:24s}] macs={macs:>10,} ({rel:+6.1f}%) params={params:>10,} "
                  f"trunk_in={TRUNK_IN} onnx={size/1024/1024:7.2f} MB "
                  f"nodes={info['n_nodes']} unnamed={info['unnamed_nodes']}")
            print(f"  |dmu| onnx-vs-torch={v['onnx_vs_torch']:.2e}  "
                  f"unrolled-vs-GRU={v['unrolled_vs_gru']:.2e}  "
                  f"p50={p50:7.3f} ms p99={p99:7.3f} ms "
                  f"ns/MAC={row['ns_per_mac']:.4f}  export={info['export_s']:.1f}s{flag}")
            print(f"  inputs  {info['inputs']}")
            print(f"  outputs {info['outputs']}")
            print(f"  op histogram {info['ops']}")
            if ref_ops is not None:
                gone = sorted(ref_ops - info["op_set"])
                new = sorted(info["op_set"] - ref_ops)
                same = "IDENTICAL to policy_edge.onnx" if not gone and not new else ""
                print(f"  vs policy_edge: missing={gone or '[]'} extra={new or '[]'} "
                      f"hash={info['op_set_hash']} {same}")
            if label in PINNED:
                ok = "MATCHES" if macs == DEPLOYED_MACS else "MISMATCH vs"
                print(f"  anchor check: measured {macs:,} {ok} policy_edge.onnx "
                      f"{DEPLOYED_MACS:,} MACs")
        except Exception as exc:  # one bad size must not kill the sweep
            print(f"\n[{tag or label}] FAILED: {type(exc).__name__}: {exc}", flush=True)
            traceback.print_exc()
            rows.append({"tag": tag or f"real_{label}", "target_macs": target,
                         "macs": "", "params": "", "hidden": "", "layers": "",
                         "onnx_bytes": "", "op_set_hash": "", "x86_p50_ms": "",
                         "x86_p99_ms": "", "ns_per_mac": ""})

    man = Path(args.manifest)
    man.parent.mkdir(parents=True, exist_ok=True)
    with man.open("w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=FIELDS)
        wr.writeheader()
        for r in rows:
            wr.writerow({k: r.get(k, "") for k in FIELDS})
    print(f"\nwrote {len(rows)} rows -> {man}")
    print(f"onnx -> {out_dir}")


if __name__ == "__main__":
    main()
