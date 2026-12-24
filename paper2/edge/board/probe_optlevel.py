import os, sys, traceback
sys.path[:0] = [os.path.expanduser("~/edge_pilot/env232"),
               os.path.expanduser("~/edge_pilot/env")]
from rknn.api import RKNN

ONNX = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/edge_pilot/scale_1M_h768_l2.onnx")
for lvl in (0, 1, 3):
    r = RKNN(verbose=False)
    try:
        r.config(target_platform="rk3588", optimization_level=lvl)
        rc = r.load_onnx(model=ONNX,
                         inputs=["weather", "state", "hist"],
                         input_size_list=[[1, 8, 3, 9], [1, 27], [1, 5, 8, 3, 9]])
        print(f"lvl={lvl} load_onnx rc={rc}", flush=True)
        if rc == 0:
            rc = r.build(do_quantization=False)
            print(f"lvl={lvl} build(fp16) rc={rc}", flush=True)
    except Exception as exc:
        print(f"lvl={lvl} EXC {type(exc).__name__}: {str(exc).splitlines()[-1][:160]}", flush=True)
    finally:
        try:
            r.release()
        except Exception:
            pass
