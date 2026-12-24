"""Minimal conversion probe: isolate whether the segfault is model-specific.

    PYTHONPATH=./env python3 probe_convert.py predictor_h.onnx out_probe.rknn fp16
"""
import sys

from rknn.api import RKNN

model = sys.argv[1]
out = sys.argv[2]
mode = sys.argv[3] if len(sys.argv) > 3 else "fp16"
target = sys.argv[4] if len(sys.argv) > 4 else "rk3588"

print(f"probe {model} -> {out} mode={mode} target={target}", flush=True)
r = RKNN(verbose=False)
if target == "none":
    print("config rc:", r.config(), flush=True)
else:
    print("config rc:", r.config(target_platform=target), flush=True)
print("load rc:", r.load_onnx(model=model), flush=True)
if mode == "int8":
    rc = r.build(do_quantization=True, dataset="dataset.txt")
else:
    rc = r.build(do_quantization=False)
print("build rc:", rc, flush=True)
if rc == 0:
    print("export rc:", r.export_rknn(out), flush=True)
r.release()
print("PROBE_OK", flush=True)
