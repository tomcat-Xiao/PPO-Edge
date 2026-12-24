"""Matrix B.2 driver: model-scale sweep of the deployed network family.

Builds the same family as ``uav_rl.algorithms.networks.ActorCritic``:

    WeatherEncoder(8 -> 16 -> 32)      conv 2-D over the 8x3x9 sensor tensor
    state head (27 -> 64) + ReLU
    HazardPredictor(hidden=48)         fixed; emits 4*3*9 = 108 features
    MLP trunk, width H, L linear layers (L=2 is the deployed trunk), 204 -> H
    heads actor_mean (3), value (1), cost_value (1)

All weights are RANDOM (fixed seed, nothing is loaded from a checkpoint): the
sweep exists to answer "how does latency scale with MACs", so the ONNX files are
valid graphs in the deployed shape, not trained policies.

Sizing: the trunk is solved from an MAC budget so the forward pass lands on the
requested MAC target (0.37M / 1M / 4M / 16M / 64M).  The 0.37M row is *pinned*
to the deployed configuration (H=256, L=2) instead of being solved, so that row
is the real baseline and everything else is comparable to it.

Every number in the manifest is measured, never assumed:
  macs        forward hooks on Conv2d/Linear, the same accounting as
              networks.count_macs() and export_onnx._count_macs() -- which is why
              the pinned 0.37M row reproduces the deployed graph's 368256 MACs
              from onnx_meta.json exactly.  The recurrent cell is not billed
              (the deployed graph unrolls it into MatMul, which module hooks
              cannot see), so the 5-step GRU's ~70 k MACs are outside these
              counts -- in the baseline and in every variant alike.
  params      sum(p.numel() for p in parameters())
  onnx_bytes  os.stat() of the exported file
  x86 p50/p99 ONNX Runtime, CPUExecutionProvider, 1 intra-op thread, --iters
              iterations after --warmup warm-up passes, perf_counter_ns() per
              iteration

    python paper2/edge/full/scale_variants.py
    python paper2/edge/full/scale_variants.py --targets 0.37M,1M --iters 200

Needs an interpreter with torch + onnxruntime; on this workstation that is
``paper2/edge/.venv/Scripts/python.exe``.
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from uav_rl.algorithms.networks import WeatherEncoder, orthogonal_init  # noqa: E402
from uav_rl.algorithms.predictor import HazardPredictor  # noqa: E402

STATE_DIM = 27
PRED_HIDDEN = 48        # HazardPredictor(hidden=48)
EXTRA_DIM = 4 * 3 * 9   # ... whose output is the 4x3x9 hazard ring -> 108
HIST = 5
WEATHER_DIM = 32        # WeatherEncoder(8, 32)
TRUNK_IN = WEATHER_DIM + 64 + EXTRA_DIM      # 204, same as policy_edge.onnx
HEAD_MACS = 3 + 1 + 1   # actor_mean + value + cost_value, per hidden unit

# (label, target MACs); the label is what the ONNX file name carries.
TARGETS = [("0.37M", 370_000), ("1M", 1_000_000), ("4M", 4_000_000),
           ("16M", 16_000_000), ("64M", 64_000_000)]
# The deployed trunk (hidden=256, two linears) is the anchor for 0.37M.
PINNED = {"0.37M": (256, 2)}

FIELDS = ["tag", "target_macs", "macs", "params", "hidden", "layers", "onnx_bytes",
          "x86_p50_ms", "x86_p99_ms", "ns_per_mac"]


class ScalePolicy(nn.Module):
    """ActorCritic-shaped forward graph with a configurable trunk (H, L)."""

    def __init__(self, hidden: int = 256, layers: int = 2, seed: int = 20261224):
        super().__init__()
        self.hidden = int(hidden)
        self.layers = int(layers)
        torch.manual_seed(seed)
        self.weather = WeatherEncoder(8, WEATHER_DIM)
        self.state = nn.Sequential(nn.Linear(STATE_DIM, 64), nn.ReLU())
        self.predictor = HazardPredictor(8, 3, 9, 4, PRED_HIDDEN)
        trunk = [nn.Linear(TRUNK_IN, hidden), nn.ReLU()]
        for _ in range(self.layers - 1):
            trunk += [nn.Linear(hidden, hidden), nn.ReLU()]
        self.trunk = nn.Sequential(*trunk)
        self.actor_mean = nn.Linear(hidden, 3)
        self.value = nn.Linear(hidden, 1)
        self.cost_value = nn.Linear(hidden, 1)
        self.apply(lambda m: orthogonal_init(m, math.sqrt(2)))

    def forward(self, weather, state, hist):
        parts = [self.weather(weather), self.state(state), self.predictor(hist)]
        h = self.trunk(torch.cat(parts, dim=-1))
        return (self.actor_mean(h),
                torch.reshape(self.value(h), (-1,)),
                torch.reshape(self.cost_value(h), (-1,)))


def hook_macs(model: nn.Module) -> int:
    """Measured MACs for one batch-1 forward pass (count_macs() style hooks)."""
    macs = 0
    hooks = []

    def conv_hook(module, inp, out):
        nonlocal macs
        k = module.kernel_size[0] * module.kernel_size[1]
        macs += int(out.numel() * module.in_channels * k / module.groups)

    def linear_hook(module, inp, out):
        nonlocal macs
        macs += int(inp[0].numel() * module.out_features)

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(linear_hook))
    was_training = model.training
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, 8, 3, 9), torch.zeros(1, STATE_DIM),
              torch.zeros(1, HIST, 8, 3, 9))
    for h in hooks:
        h.remove()
    if was_training:
        model.train()
    return int(macs)


def trunk_macs(hidden: int, layers: int) -> int:
    """Analytic counterpart of hook_macs(), trunk + heads only."""
    return TRUNK_IN * hidden + (layers - 1) * hidden * hidden + HEAD_MACS * hidden


# Everything that does not depend on (H, L): measured once on a tiny model and
# then reused as the constant term of the solver below.
_BASE_MACS = hook_macs(ScalePolicy(8, 2)) - trunk_macs(8, 2)


def solve_hidden(target: int, layers: int) -> int:
    """Largest-error-free width for ``layers`` at ``target`` MACs, x8 aligned."""
    budget = max(target - _BASE_MACS, 1)
    a = TRUNK_IN + HEAD_MACS                     # 149
    if layers <= 2:
        h = (-a + math.sqrt(a * a + 4 * budget)) / 2.0
    else:
        m = layers - 1
        h = (-a + math.sqrt(a * a + 4 * m * budget)) / (2.0 * m)
    return max(8, int(round(h / 8.0)) * 8)


def pick_shape(label: str, target: int):
    """(hidden, layers, measured macs) - pinned for the anchor, else best fit."""
    if label in PINNED:
        h, l = PINNED[label]
        return h, l, hook_macs(ScalePolicy(h, l))
    best = None
    for layers in (2, 3, 4):
        hidden = solve_hidden(target, layers)
        macs = hook_macs(ScalePolicy(hidden, layers))
        err = abs(macs - target) / target
        if best is None or err < best[0] - 1e-12:
            best = (err, hidden, layers, macs)
    return best[1], best[2], best[3]


def sanitize_onnx(path: Path) -> int:
    """Give every unnamed node/value_info a name, then re-run shape inference.

    rknn-toolkit2 2.3.2 dies in ``fuse_ops`` with ``KeyError: ''`` when the graph
    carries an empty tensor name (the deployed policy_edge.onnx never does, the
    synthetic exports do).  Renaming is a pure metadata operation: no weight,
    shape or op changes, so the MAC count is unaffected.
    """
    import onnx

    m = onnx.load(str(path))
    fixed = 0
    for i, node in enumerate(m.graph.node):
        if not node.name:
            node.name = f"n{i}"
            fixed += 1
    for vi in list(m.graph.value_info) + list(m.graph.input) + list(m.graph.output):
        if not vi.name:
            fixed += 1
    keep = [vi for vi in m.graph.value_info if vi.name]
    dropped = len(m.graph.value_info) - len(keep)
    if dropped:
        del m.graph.value_info[:]
        m.graph.value_info.extend(keep)
    m = onnx.shape_inference.infer_shapes(m)
    onnx.save(m, str(path))
    return fixed, dropped


def export_onnx(model: nn.Module, path: Path) -> None:
    w = torch.randn(1, 8, 3, 9)
    s = torch.randn(1, STATE_DIM)
    h = torch.randn(1, HIST, 8, 3, 9)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(model, (w, s, h), str(path),
                      input_names=["weather", "state", "hist"],
                      output_names=["mu", "value", "cost_value"],
                      opset_version=13, do_constant_folding=True)
    fixed, dropped = sanitize_onnx(path)
    print(f"  [sanitize] {path.name}: renamed={fixed} dropped_empty_value_info={dropped}",
          flush=True)


def verify_onnx(path: Path, model: nn.Module) -> float:
    """Load the exported graph and compare one forward against torch."""
    import onnxruntime as ort
    w = torch.randn(1, 8, 3, 9)
    s = torch.randn(1, STATE_DIM)
    h = torch.randn(1, HIST, 8, 3, 9)
    with torch.no_grad():
        ref = model(w, s, h)
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    out = sess.run(None, {"weather": w.numpy(), "state": s.numpy(), "hist": h.numpy()})
    return max(float(np.abs(np.asarray(o) - r.numpy()).max())
               for o, r in zip(out, ref))


def bench_ort(path: Path, iters: int, warmup: int, threads: int = 1):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(path), sess_options=so,
                                providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(20261224)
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--targets", default=",".join(t for t, _ in TARGETS),
                    help=f"comma-separated MAC targets, from {[t for t, _ in TARGETS]}")
    ap.add_argument("--out-dir", default=str(ROOT / "paper2" / "edge" / "full" / "models_scale"))
    ap.add_argument("--manifest",
                    default=str(ROOT / "paper2" / "raw" / "edge_full_scale_manifest.csv"))
    ap.add_argument("--iters", type=int, default=500)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    wanted = {t.strip() for t in args.targets.split(",") if t.strip()}
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for label, target in TARGETS:
        if label not in wanted:
            continue
        tag = ""
        try:
            t0 = time.perf_counter()
            hidden, layers, macs = pick_shape(label, target)
            tag = f"scale_{label}_h{hidden}_l{layers}"
            model = ScalePolicy(hidden, layers).eval()
            params = int(sum(p.numel() for p in model.parameters()))
            onnx_path = out_dir / f"{tag}.onnx"
            export_onnx(model, onnx_path)
            err = verify_onnx(onnx_path, model)
            size = onnx_path.stat().st_size
            p50, p99 = bench_ort(onnx_path, args.iters, args.warmup, args.threads)
            rel = (macs - target) / target * 100.0
            row = {
                "tag": tag, "target_macs": target, "macs": macs, "params": params,
                "hidden": hidden, "layers": layers, "onnx_bytes": size,
                "x86_p50_ms": round(p50, 4), "x86_p99_ms": round(p99, 4),
                "ns_per_mac": round(p50 * 1e6 / max(macs, 1), 4),
            }
            rows.append(row)
            flag = "" if abs(rel) <= 10.0 else "  <-- OUTSIDE +/-10%"
            print(f"[{tag:22s}] macs={macs:>10,} ({rel:+6.1f}%) params={params:>10,} "
                  f"onnx={size/1024/1024:7.2f} MB |dmu|={err:.2e} "
                  f"p50={p50:7.3f} ms p99={p99:7.3f} ms "
                  f"ns/MAC={row['ns_per_mac']:.4f} "
                  f"({time.perf_counter()-t0:.1f}s){flag}", flush=True)
        except Exception as exc:  # one bad size must not kill the sweep
            print(f"[{tag or label}] FAILED: {type(exc).__name__}: {exc}", flush=True)
            rows.append({"tag": tag or f"scale_{label}", "target_macs": target,
                         "macs": "", "params": "", "hidden": "", "layers": "",
                         "onnx_bytes": "", "x86_p50_ms": "", "x86_p99_ms": "",
                         "ns_per_mac": ""})

    man = Path(args.manifest)
    man.parent.mkdir(parents=True, exist_ok=True)
    with man.open("w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=FIELDS)
        wr.writeheader()
        for r in rows:
            wr.writerow({k: r.get(k, "") for k in FIELDS})
    print(f"\nwrote {len(rows)} rows -> {man}")
    print(f"onnx -> {out_dir}  (base MACs without trunk = {_BASE_MACS:,})")


if __name__ == "__main__":
    main()
