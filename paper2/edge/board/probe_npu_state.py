"""Read-only NPU reachability snapshot (no root required for any of this)."""
import glob
import os
import subprocess

NODES = ["/dev/dri/renderD128", "/dev/dri/renderD129", "/dev/rknpu",
         "/dev/rknpu0", "/dev/mpp_service"]

print("=== device nodes ===")
for p in NODES:
    if not os.path.exists(p):
        print(f"{p:24s} MISSING")
        continue
    st = os.stat(p)
    try:
        fd = os.open(p, os.O_RDWR)
        os.close(fd)
        print(f"{p:24s} mode={oct(st.st_mode)} uid={st.st_uid} gid={st.st_gid} OPEN_OK")
    except OSError as e:
        print(f"{p:24s} mode={oct(st.st_mode)} uid={st.st_uid} gid={st.st_gid} {e}")

print("\n=== drm class ===")
for p in sorted(glob.glob("/sys/class/drm/*")):
    print(" ", os.path.basename(p))

print("\n=== librknnrt ===")
libs = glob.glob("/usr/lib/librknnrt*") + glob.glob("/usr/local/lib/librknnrt*") \
    + glob.glob("/usr/lib/*/librknnrt*")
if not libs:
    print("  librknnrt.so not found in /usr/lib or /usr/local/lib")
for p in libs:
    try:
        real = os.path.realpath(p)
        out = subprocess.run(["strings", real], capture_output=True, text=True).stdout
        vers = sorted({ln for ln in out.splitlines()
                       if "librknnrt version" in ln or ln.startswith("1.") and len(ln) < 40})
        print(f"  {p} -> {real}")
        print(f"    version strings: {vers[:3]}")
    except Exception as e:  # noqa: BLE001
        print(f"  {p}: {e}")

print("\n=== rknnlite / toolkit package versions ===")
for mod in ("rknnlite", "rknn"):
    try:
        m = __import__(mod, fromlist=["__version__"])
        print(f"  {mod}: {getattr(m, '__version__', '?')} @ {getattr(m, '__file__', '?')}")
    except Exception as e:  # noqa: BLE001
        print(f"  {mod}: not importable ({type(e).__name__})")

print("\n=== dmesg rknpu (unprivileged may be restricted) ===")
try:
    out = subprocess.run(["dmesg"], capture_output=True, text=True).stdout
    hits = [ln for ln in out.splitlines() if "rknpu" in ln.lower() or "RKNPU" in ln]
    print("  " + ("\n  ".join(hits[-8:]) if hits else "no rknpu lines visible"))
except Exception as e:  # noqa: BLE001
    print(f"  dmesg unavailable: {e}")
