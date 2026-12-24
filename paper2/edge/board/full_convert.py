"""Generalised RKNN conversion for the phase-2 matrix (toolkit 2.3.2 required).

Phase 1 proved that rknn-toolkit2 2.5.0 on aarch64 segfaults during `build` and
2.3.2 works, so every conversion here runs under
``PYTHONPATH=$HOME/edge_pilot/env232``.

    python3 full_convert.py --onnx policy_small.onnx --prefix small --kind policy --which both
    python3 full_convert.py --onnx predictor_h.onnx --prefix pred --kind predictor --which int8
"""
import argparse
import os
import sys
import time

import numpy as np
from rknn.api import RKNN

SPECS = {
    "policy": (["weather", "state", "hist"], [[1, 8, 3, 9], [1, 27], [1, 5, 8, 3, 9]], "calib.npz"),
    "predictor": (["frame", "h_in"], [[1, 8, 3, 9], [1, 48]], "edge_full_pred_calib.npz"),
}


def write_dataset(kind: str, npz: str, n_max: int) -> str:
    d = np.load(npz)
    if kind == "policy":
        keys = ["weather", "state", "hist"]
    else:
        keys = ["frame", "h_in"]
    n = min(n_max, len(d[keys[0]]))
    folder = f"calib_{kind}"
    os.makedirs(folder, exist_ok=True)
    lines = []
    for i in range(n):
        parts = []
        for k in keys:
            p = f"{folder}/{k}_{i:04d}.npy"
            np.save(p, np.ascontiguousarray(d[k][i], dtype=np.float32))
            parts.append(p)
        lines.append(" ".join(parts))
    path = f"dataset_{kind}.txt"
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[dataset] {path}: {n} samples of {len(d[keys[0]])}")
    return path


def build(onnx: str, kind: str, quantize: bool, out: str, dataset: str) -> bool:
    names, sizes, _ = SPECS[kind]
    rknn = RKNN(verbose=False)
    rknn.config(target_platform="rk3588", optimization_level=3)
    if rknn.load_onnx(model=onnx, inputs=names, input_size_list=sizes) != 0:
        print(f"[load_onnx] FAILED {onnx}")
        return False
    t0 = time.time()
    rc = rknn.build(do_quantization=quantize, dataset=dataset if quantize else None)
    print(f"[build] {out} quantize={quantize} rc={rc} {time.time()-t0:.1f}s")
    ok = False
    if rc == 0:
        ok = rknn.export_rknn(out) == 0
        print(f"[export] {out} rc={int(ok)} size={os.path.getsize(out) if ok else -1}")
    rknn.release()
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--kind", default="policy", choices=list(SPECS))
    ap.add_argument("--which", default="both", choices=["int8", "fp16", "both"])
    ap.add_argument("--samples", type=int, default=300)
    args = ap.parse_args()

    ds = write_dataset(args.kind, SPECS[args.kind][2], args.samples)
    res = {}
    if args.which in ("int8", "both"):
        res[f"{args.prefix}_int8.rknn"] = build(args.onnx, args.kind, True,
                                               f"{args.prefix}_int8.rknn", ds)
    if args.which in ("fp16", "both"):
        res[f"{args.prefix}_fp16.rknn"] = build(args.onnx, args.kind, False,
                                               f"{args.prefix}_fp16.rknn", ds)
    print("RESULT " + " ".join(f"{k}={int(v)}" for k, v in res.items()))
    sys.exit(0 if all(res.values()) else 1)
