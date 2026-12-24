"""UDP edge-in-the-loop server (runs on the RK3588S board).

Modes
    echo       - no inference, pure network round trip
    cpu_fp32   - ONNX Runtime CPU FP32 policy
    npu_int8   - RKNN INT8 on the NPU

Wire format
    request : '<4sI' (b'HIL1', seq) + float32[216] weather + float32[27] state
              + float32[1080] hist                       (1323 floats)
    reply   : '<4sId' (b'HIL1', seq, t_done_perf_counter) + float32[5]
              (mu[3], value, cost_value)

    python3 udp_server.py --mode npu_int8 --port 9100
"""
import argparse
import glob
import socket
import struct
import time

import numpy as np

MAGIC = b"HIL1"
HDR = struct.Struct("<4sI")
REP = struct.Struct("<4sId")
NW, NS, NH = 216, 27, 1080
NR = 5


def thermal_snapshot():
    """(zone_mean, zone_max, zone_min, freq_mean_MHz) - read-only sysfs."""
    ts = []
    for z in sorted(glob.glob("/sys/devices/virtual/thermal/thermal_zone*")):
        try:
            with open(z + "/temp") as f:
                ts.append(int(f.read().strip()) / 1000.0)
        except OSError:
            pass
    fs = []
    for p in sorted(glob.glob("/sys/devices/system/cpu/cpu*/cpufreq/scaling_cur_freq")):
        try:
            with open(p) as f:
                fs.append(int(f.read().strip()) // 1000)
        except OSError:
            pass
    if not ts:
        return 0.0, 0.0, 0.0, 0.0
    return (sum(ts) / len(ts), max(ts), min(ts),
            (sum(fs) / len(fs)) if fs else 0.0)


def build_engine(mode):
    if mode == "echo":
        return lambda w, s, h: np.zeros(NR, dtype=np.float32)
    if mode == "cpu_fp32":
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        sess = ort.InferenceSession("policy_edge.onnx", sess_options=so,
                                    providers=["CPUExecutionProvider"])

        def run(w, s, h):
            out = sess.run(None, {"weather": w[None], "state": s[None], "hist": h[None]})
            return np.concatenate([np.asarray(out[0]).ravel(),
                                   [float(np.asarray(out[1]).ravel()[0]),
                                    float(np.asarray(out[2]).ravel()[0])]]
                                  ).astype(np.float32)
        return run
    if mode in ("npu_int8", "npu_fp16"):
        from rknnlite.api import RKNNLite
        model = "policy_edge_int8.rknn" if mode == "npu_int8" else "policy_edge_fp16.rknn"
        r = RKNNLite(verbose=False)
        assert r.load_rknn(model) == 0
        assert r.init_runtime() == 0

        def run(w, s, h):
            out = r.inference(inputs=[np.ascontiguousarray(w)[None], np.ascontiguousarray(s)[None], np.ascontiguousarray(h)[None]], data_format="nchw")
            return np.concatenate([np.asarray(out[0]).ravel(),
                                   [float(out[1].ravel()[0]), float(out[2].ravel()[0])]]
                                  ).astype(np.float32)
        return run
    raise SystemExit(f"unknown mode {mode}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="npu_int8",
                    choices=["echo", "cpu_fp32", "npu_int8", "npu_fp16"])
    ap.add_argument("--port", type=int, default=9100)
    ap.add_argument("--bind", default="0.0.0.0")
    ap.add_argument("--idle-timeout", type=float, default=600.0,
                    help="exit after this many seconds without a request")
    ap.add_argument("--soak-csv", default="",
                    help="if set, append temps/freqs every 10 s (thermal soak)")
    ap.add_argument("--compact", action="store_true",
                    help="request carries only weather+state (972 B); the board keeps "
                         "the 5-frame history itself, like the stateful predictor form")
    args = ap.parse_args()

    run = build_engine(args.mode)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 20)
    sock.bind((args.bind, args.port))
    sock.settimeout(args.idle_timeout)
    print(f"listening udp {args.bind}:{args.port} mode={args.mode}", flush=True)

    n = 0
    compute_ms = []
    hist_buf = []
    soak_fh = None
    last_soak = 0.0
    if args.soak_csv:
        soak_fh = open(args.soak_csv, "w")
        soak_fh.write("epoch,zone_mean_C,zone_max_C,zone_min_C,freq_mean_MHz,compute_ms\n")
        soak_fh.flush()
    try:
        while True:
            pkt, addr = sock.recvfrom(65535)
            if len(pkt) < HDR.size:
                continue
            magic, seq = HDR.unpack_from(pkt, 0)
            if magic != MAGIC:
                print(f"bad magic from {addr}: {magic!r}", flush=True)
                continue
            nfloat = NW + NS if args.compact else NW + NS + NH
            if len(pkt) < HDR.size + 4 * nfloat:
                continue
            body = np.frombuffer(pkt, dtype=np.float32, count=nfloat,
                                 offset=HDR.size)
            w = np.ascontiguousarray(body[:NW].reshape(8, 3, 9))
            s = np.ascontiguousarray(body[NW:NW + NS])
            if args.compact:
                # hist holds the 5 frames *before* the current one, which is the
                # convention the policy was trained with (weather_hist does not
                # end with the current frame), so the buffer is read first and the
                # arriving frame is appended afterwards.
                frames = [np.zeros_like(w)] * (5 - len(hist_buf)) + list(hist_buf)
                h = np.ascontiguousarray(np.stack(frames))
                hist_buf.append(w)
                del hist_buf[:-5]
            else:
                h = np.ascontiguousarray(body[NW + NS:].reshape(5, 8, 3, 9))

            t0 = time.perf_counter()
            res = run(w, s, h)
            dt = (time.perf_counter() - t0) * 1000.0
            compute_ms.append(dt)
            if len(compute_ms) > 2000:
                compute_ms = compute_ms[-2000:]

            pkt_out = REP.pack(MAGIC, seq, time.perf_counter()) + res.astype(np.float32).tobytes()
            sock.sendto(pkt_out, addr)
            n += 1
            if soak_fh is not None and time.time() - last_soak >= 10.0:
                last_soak = time.time()
                zm, zx, zn, fm = thermal_snapshot()
                soak_fh.write(f"{int(last_soak)},{zm:.2f},{zx:.2f},{zn:.2f},{fm:.0f},{dt:.3f}\n")
                soak_fh.flush()
            if n % 200 == 0:
                arr = np.asarray(compute_ms)
                print(f"n={n} compute p50={np.percentile(arr,50):.3f}ms "
                      f"p95={np.percentile(arr,95):.3f}ms last={dt:.3f}ms", flush=True)
    except KeyboardInterrupt:
        pass
    except socket.timeout:
        print(f"idle timeout after {args.idle_timeout:.0f}s, n={n}", flush=True)
    finally:
        sock.close()
        if soak_fh is not None:
            soak_fh.close()
        if compute_ms:
            arr = np.asarray(compute_ms)
            print(f"DONE n={n} compute_ms p50={np.percentile(arr,50):.3f} "
                  f"p95={np.percentile(arr,95):.3f} p99={np.percentile(arr,99):.3f}", flush=True)


if __name__ == "__main__":
    main()
