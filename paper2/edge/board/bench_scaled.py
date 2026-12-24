"""Board-side scale sweep: one ONNX -> INT8/FP16 RKNN -> three backends x two paths.

Random weights and random calibration data: this measures LATENCY ONLY.  The
graphs come from ``paper2/edge/full/scale_variants.py``, which builds the
deployed network family (WeatherEncoder + state head + HazardPredictor +
H-wide trunk) with random weights, so nothing here says anything about accuracy.

Backends
    cpu_fp32   ONNX Runtime, 1 intra-op thread - the same instantiation
               full_bench.py uses, reached through the board's --target env
               (PYTHONPATH=/home/<user>/edge_pilot/env, see bssh.ENV)
    npu_int8   RKNN INT8, rknn-toolkit2 2.3.2, 300 random calibration samples
    npu_fp16   RKNN FP16 (do_quantization=False)

Paths, per backend
    prep=0     bare inference: the same three tensors are reused every iteration
    prep=1     service path: the arrays are rebuilt (batch dim + NCHW contiguity)
               on every iteration, i.e. what udp_server.py does per request

Timing: --iters iterations after --warmup passes, perf_counter_ns() per
iteration, p50/p99 and inf/s reported.  Conversion or runtime failures are
recorded as a CSV row (note=convert_failed / note=run_failed) and never abort
the rest of the sweep.

    # conversion needs the toolkit in the env232 tree, runtime in the env tree
    PYTHONPATH=$HOME/edge_pilot/env232:$HOME/edge_pilot/env \
        python3 bench_scaled.py --onnx scale_4M_h1320_l3.onnx --iters 500

    python3 bench_scaled.py --onnx scale_0.37M_h256_l2.onnx --tag scale_0.37M_h256_l2
"""
from __future__ import annotations

import argparse
import csv
import importlib
import json
import os
import re
import sys
import time
import traceback
from pathlib import Path

import numpy as np

W_SHAPE = (1, 8, 3, 9)          # weather, NCHW
S_SHAPE = (1, 27)               # state
H_SHAPE = (1, 5, 8, 3, 9)       # history window
NAMES = ["weather", "state", "hist"]
SEED = 20261224
CORES = {"auto": None, "0": "NPU_CORE_0", "1": "NPU_CORE_1", "2": "NPU_CORE_2",
         "01": "NPU_CORE_0_1", "012": "NPU_CORE_0_1_2"}

# The board's Python packages live in `pip install --target` trees, so an import
# only works with PYTHONPATH set (bssh.ENV / env232).  Fall back to the default
# locations instead of failing when the caller forgot the export.
ENV_DIRS = [os.path.expanduser("~/edge_pilot/env232"),
            os.path.expanduser("~/edge_pilot/env"),
            "env232", "env"]

FIELDS = ["tag", "backend", "prep", "batch", "p50_ms", "p99_ms", "inf_per_s",
          "macs", "ns_per_mac", "note"]


def imp(name: str):
    """Import a board package, adding the --target env trees to sys.path once."""
    try:
        return importlib.import_module(name)
    except ImportError:
        for d in ENV_DIRS:
            if os.path.isdir(d) and d not in sys.path:
                sys.path.append(d)
        return importlib.import_module(name)


def samples() -> dict:
    """One fixed random observation, in the deployed (batch, NCHW) form."""
    rng = np.random.default_rng(SEED)
    return {"weather": rng.standard_normal(W_SHAPE, dtype=np.float32),
            "state": rng.standard_normal(S_SHAPE, dtype=np.float32),
            "hist": rng.standard_normal(H_SHAPE, dtype=np.float32)}


def rebuild(x: dict) -> dict:
    """prep=1 form: fresh contiguous arrays, batch dim re-applied, every call."""
    return {"weather": np.ascontiguousarray(x["weather"][0])[None],
            "state": np.ascontiguousarray(x["state"][0])[None],
            "hist": np.ascontiguousarray(x["hist"][0])[None]}


def write_calib(folder: Path, n: int) -> str:
    """Random calibration set (same file-per-sample layout as full_convert.py).

    Absolute paths only: rknn resolves dataset entries against its own working
    directory, so a relative entry silently doubles the prefix and the build
    dies with FileNotFoundError / KeyError: ''.
    """
    folder = Path(folder).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED + 1)
    lines = []
    for i in range(n):
        parts = []
        for nm, shape in (("weather", W_SHAPE[1:]), ("state", S_SHAPE[1:]),
                          ("hist", H_SHAPE[1:])):
            p = folder / f"{nm}_{i:04d}.npy"
            np.save(p, np.ascontiguousarray(rng.standard_normal(shape), dtype=np.float32))
            if not p.is_file():
                raise RuntimeError(f"calibration sample not written: {p}")
            parts.append(str(p))
        lines.append(" ".join(parts))
    path = (folder.parent / f"dataset_{folder.name}.txt").resolve()
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"  [calib] {n} samples -> {path}", flush=True)
    return str(path)


def check_calib(dataset: str) -> None:
    """Fail before build() if any entry in the dataset file is not a real file."""
    d = Path(dataset)
    entries = [e for line in d.read_text(encoding="utf-8").splitlines()
               for e in line.split() if e]
    missing = [e for e in entries if not Path(e).is_file()]
    if missing:
        raise RuntimeError(f"dataset {d}: {len(missing)}/{len(entries)} entries missing, "
                           f"first={missing[0]}")


def convert(onnx: str, out: Path, quantize: bool, dataset: str) -> None:
    """ONNX -> RKNN (raises on any failure so the caller can record it)."""
    RKNN = imp("rknn.api").RKNN
    r = RKNN(verbose=False)
    r.config(target_platform="rk3588", optimization_level=3)
    rc = r.load_onnx(model=onnx, inputs=NAMES,
                     input_size_list=[list(W_SHAPE), list(S_SHAPE), list(H_SHAPE)])
    if rc != 0:
        raise RuntimeError(f"load_onnx rc={rc}")
    t0 = time.time()
    rc = r.build(do_quantization=quantize, dataset=dataset if quantize else None)
    dt = time.time() - t0
    if rc != 0:
        raise RuntimeError(f"build rc={rc} ({dt:.0f}s)")
    if r.export_rknn(str(out)) != 0:
        raise RuntimeError("export_rknn failed")
    print(f"  [convert] {out.name} quantize={int(quantize)} {dt:.0f}s "
          f"{out.stat().st_size/1024:.0f} KB", flush=True)
    try:
        r.release()
    except Exception:
        pass


def timeit(call, iters: int, warmup: int):
    for _ in range(warmup):
        call()
    lat = np.empty(iters, dtype=np.float64)
    t_wall = time.perf_counter()
    for i in range(iters):
        t = time.perf_counter_ns()
        call()
        lat[i] = (time.perf_counter_ns() - t) / 1e6
    wall = time.perf_counter() - t_wall
    p50, p99 = np.percentile(lat, [50, 99])
    return float(p50), float(p99), float(iters / wall if wall > 0 else 0.0)


def bench_ort(onnx: str, iters: int, warmup: int, prep: int, threads: int = 1):
    ort = imp("onnxruntime")
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(onnx, sess_options=so, providers=["CPUExecutionProvider"])
    x = samples()
    static = rebuild(x)

    def call():
        sess.run(None, rebuild(x) if prep else static)

    return timeit(call, iters, warmup)


def bench_npu(rknn_path: Path, iters: int, warmup: int, prep: int, cores: str):
    RKNNLite = imp("rknnlite.api").RKNNLite
    r = RKNNLite(verbose=False)
    if r.load_rknn(str(rknn_path)) != 0:
        raise RuntimeError("load_rknn failed")
    if cores == "auto":
        if r.init_runtime() != 0:
            raise RuntimeError("init_runtime failed")
    elif r.init_runtime(core_mask=getattr(RKNNLite, CORES[cores])) != 0:
        raise RuntimeError(f"init_runtime(core_mask={cores}) failed")
    x = samples()
    static = [x["weather"], x["state"], x["hist"]]

    def call():
        if prep:
            y = rebuild(x)
            xs = [y["weather"], y["state"], y["hist"]]
        else:
            xs = static
        r.inference(inputs=xs, data_format="nchw")

    try:
        return timeit(call, iters, warmup)
    finally:
        try:
            r.release()
        except Exception:
            pass


def lookup_macs(tag: str, manifest: Path, override: int) -> float:
    """MACs for ns/MAC: --macs, else the x86 manifest row, else the file name."""
    if override:
        return float(override)
    if manifest.is_file():
        with manifest.open(encoding="utf-8") as fh:
            for row_ in csv.DictReader(fh):
                if row_.get("tag") == tag and row_.get("macs"):
                    return float(row_["macs"])
    # fallback: the nominal target encoded in scale_<target>_h<H>_l<L>.onnx
    m = re.match(r"scale_([0-9.]+)([KMG])", tag)
    if m:
        return float(m.group(1)) * {"K": 1e3, "M": 1e6, "G": 1e9}[m.group(2)]
    return 0.0


def row(tag: str, backend: str, prep, p50=None, p99=None, inf=None, macs=None, note=""):
    nsm = ""
    if p50 is not None and macs:
        nsm = round(float(p50) * 1e6 / macs, 4)
    out = {"tag": tag, "backend": backend, "prep": prep, "batch": 1,
           "p50_ms": "" if p50 is None else round(float(p50), 4),
           "p99_ms": "" if p99 is None else round(float(p99), 4),
           "inf_per_s": "" if inf is None else round(float(inf), 1),
           "macs": "" if not macs else int(macs),
           "ns_per_mac": nsm, "note": note}
    print("RESULT " + json.dumps(out, sort_keys=True), flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--onnx", required=True, help="scale_<target>_h<H>_l<L>.onnx from scale_variants.py")
    ap.add_argument("--tag", default="", help="CSV tag (default: the ONNX file stem)")
    ap.add_argument("--iters", type=int, default=500)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--rknns-dir", default="rknn_scale", help="where the .rknn + calibration set go")
    ap.add_argument("--cores", default="0", choices=list(CORES), help="NPU core mask")
    ap.add_argument("--calib-samples", type=int, default=300)
    ap.add_argument("--macs", type=int, default=0, help="override the manifest lookup")
    ap.add_argument("--manifest", default="", help="scale manifest CSV (default: paper2/raw if present)")
    ap.add_argument("--out", default="", help="summary CSV to append to")
    ap.add_argument("--cpu-only", action="store_true",
                    help="skip ONNX->RKNN conversion and the NPU rows (CPU FP32 only)")
    args = ap.parse_args()

    onnx = Path(args.onnx)
    if not onnx.is_file():
        raise SystemExit(f"no such ONNX: {onnx}")
    tag = args.tag or onnx.stem
    rknn_dir = Path(args.rknns_dir)
    rknn_dir.mkdir(parents=True, exist_ok=True)

    man = Path(args.manifest) if args.manifest else Path("paper2/raw/edge_full_scale_manifest.csv")
    if not args.manifest and not man.is_file():
        man = Path(man.name)
    macs = lookup_macs(tag, man, args.macs)
    bench_dir = Path("paper2/raw")
    out = Path(args.out) if args.out else (
        bench_dir / "edge_full_scale_bench.csv" if bench_dir.is_dir()
        else Path("edge_full_scale_bench.csv"))
    print(f"=== bench_scaled {tag} ===", flush=True)
    print(f"onnx={onnx} ({onnx.stat().st_size/1024/1024:.2f} MB) macs={int(macs)} "
          f"iters={args.iters} warmup={args.warmup} cores={args.cores}", flush=True)

    rows = []
    # (a) CPU FP32 straight from the ONNX
    for prep in (0, 1):
        try:
            p50, p99, inf = bench_ort(str(onnx), args.iters, args.warmup, prep)
            rows.append(row(tag, "cpu_fp32", prep, p50, p99, inf, macs))
            print(f"  cpu_fp32 prep={prep} p50={p50:.3f} p99={p99:.3f} ms "
                  f"{inf:.1f}/s", flush=True)
        except Exception as exc:
            rows.append(row(tag, "cpu_fp32", prep, macs=macs,
                            note=f"run_failed: {type(exc).__name__}: {exc}\n"
                                 f"{traceback.format_exc()}"))
            print(f"  cpu_fp32 prep={prep} FAILED {type(exc).__name__}: {exc}", flush=True)

    # (b)/(c) NPU: convert once per precision, then both paths
    dataset = ""
    if args.cpu_only:
        print("  --cpu-only: skipping conversion and NPU rows", flush=True)
    for backend, quantize in () if args.cpu_only else (("npu_int8", True), ("npu_fp16", False)):
        stamped = rknn_dir / f"{tag}_{backend.split('_')[1]}.rknn"
        try:
            if quantize and not dataset:
                dataset = write_calib(rknn_dir / f"calib_{tag}", args.calib_samples)
                check_calib(dataset)
                print(f"  [calib] {dataset} ({args.calib_samples} random samples; "
                      f"random weights + random calibration -> latency only)", flush=True)
            convert(str(onnx), stamped, quantize, dataset)
        except Exception as exc:
            tb = traceback.format_exc()
            rows.append(row(tag, backend, "", macs=macs,
                            note=f"convert_failed: {type(exc).__name__}: {exc}\n{tb}"))
            print(f"  {backend} CONVERT FAILED {type(exc).__name__}: {exc}", flush=True)
            print(tb, flush=True)
            continue
        for prep in (0, 1):
            try:
                p50, p99, inf = bench_npu(stamped, args.iters, args.warmup, prep, args.cores)
                rows.append(row(tag, backend, prep, p50, p99, inf, macs))
                print(f"  {backend} prep={prep} p50={p50:.3f} p99={p99:.3f} ms "
                      f"{inf:.1f}/s", flush=True)
            except Exception as exc:
                rows.append(row(tag, backend, prep, macs=macs,
                                note=f"run_failed: {type(exc).__name__}: {exc}\n"
                                     f"{traceback.format_exc()}"))
                print(f"  {backend} prep={prep} FAILED {type(exc).__name__}: {exc}",
                      flush=True)

    out.parent.mkdir(parents=True, exist_ok=True)
    new = not out.exists()
    with out.open("a", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            wr.writeheader()
        for r in rows:
            wr.writerow(r)
    print(f"appended {len(rows)} rows -> {out}", flush=True)


if __name__ == "__main__":
    main()
