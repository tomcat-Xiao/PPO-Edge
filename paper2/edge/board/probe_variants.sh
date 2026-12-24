#!/bin/bash
# Isolate the toolkit2 segfault: is it device access, target_platform, or the aarch64 backend?
set -u
cd "$(dirname "$0")"
export PYTHONPATH=./env

run() {
  local tag="$1"; shift
  echo "=== $tag ==="
  "$@" > "probe_$tag.log" 2>&1
  echo "rc[$tag]=$?"
  grep -E "build rc|export rc|PROBE_OK|failed to open|Error|error" "probe_$tag.log" | tail -5
}

run target_rk3588 python3 probe_convert.py predictor_h.onnx p_a.rknn fp16 rk3588
run target_none   python3 probe_convert.py predictor_h.onnx p_b.rknn fp16 none

echo "=== sudo check ==="
sudo -n true 2>&1 && echo "SUDO_NOPASSWD=yes" || echo "SUDO_NOPASSWD=no"
echo "=== device perms ==="
ls -l /dev/dri/card1 /dev/dri/renderD129 2>&1
id
echo "=== kernel npu driver ==="
cat /sys/kernel/debug/rknpu/version 2>&1 | head -2 || echo "no debugfs rknpu"
lsmod | grep -i rknpu || echo "rknpu not a module (built into kernel)"
dmesg 2>/dev/null | grep -i rknpu | tail -3 || echo "dmesg needs root"
