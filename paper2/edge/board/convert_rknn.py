"""Convert policy_edge.onnx to .rknn on the board (rknn-toolkit2 2.5.0, aarch64).

Builds two variants:
  policy_edge_int8.rknn  - w8a8 post-training quantization over dataset.txt
  policy_edge_fp16.rknn  - no quantization (NPU float16 path)

Every toolkit message is echoed to stdout, so the operator can grep for
unsupported-op / CPU-fallback warnings; the caller tees this to a log.

    PYTHONPATH=~/edge_pilot/env python3 convert_rknn.py
"""
import sys
import time

from rknn.api import RKNN

ONNX = "policy_edge.onnx"
DATASET = "dataset.txt"
INT8 = "policy_edge_int8.rknn"
FP16 = "policy_edge_fp16.rknn"


def make(quantize: bool, out_path: str) -> bool:
    rknn = RKNN(verbose=True)
    ok = True
    try:
        rknn.config(target_platform="rk3588", optimization_level=3)
    except TypeError as e:
        print(f"[config] retry without optimization_level: {e}")
        rknn.config(target_platform="rk3588")

    if rknn.load_onnx(model=ONNX, inputs=["weather", "state", "hist"],
                      input_size_list=[[1, 8, 3, 9], [1, 27], [1, 5, 8, 3, 9]]) != 0:
        print(f"[load_onnx] FAILED for {out_path}")
        return False

    t0 = time.time()
    if quantize:
        rc = rknn.build(do_quantization=True, dataset=DATASET)
    else:
        rc = rknn.build(do_quantization=False)
    print(f"[build] quantize={quantize} rc={rc} elapsed={time.time()-t0:.1f}s")
    if rc != 0:
        print(f"[build] FAILED for {out_path}")
        ok = False
    else:
        rc = rknn.export_rknn(out_path)
        print(f"[export] rc={rc} -> {out_path}")
        ok = ok and rc == 0
    rknn.release()
    return ok


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "both"
    results = {}
    if which in ("both", "int8"):
        results[INT8] = make(True, INT8)
    if which in ("both", "fp16"):
        results[FP16] = make(False, FP16)
    print("RESULT " + " ".join(f"{k}={v}" for k, v in results.items()))
    sys.exit(0 if all(results.values()) else 1)
