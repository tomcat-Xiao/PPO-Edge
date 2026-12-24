# Hardware and software platform

Everything in this file was read from the running board, not from a datasheet. The single exception
is the nominal NPU throughput, which is the vendor figure and is labelled as such.

## Board

| Item | Value | Read from |
|---|---|---|
| Board | LubanCat-4, `embedfire,rk3588s-lubancat-4-v1` | `/proc/device-tree/model` |
| SoC | Rockchip RK3588S | — |
| CPU | 4× Cortex-A76 @ 2.256 GHz + 4× Cortex-A55 @ 1.8 GHz | `scaling_freqs` |
| Governor | `ondemand`, recorded only, never modified | `scaling_governor` |
| Memory | 7.7 GiB, no swap; 58 GB eMMC | `free -h`, `df -h` |
| Fan | passive, `pwm1 = 0` for every run | `/sys/class/hwmon/*/pwm1` |
| Power / current sensing | none usable (`curr1_input = 0`, `in0_input = 0`) | hwmon scan |
| NPU | RK3588 NPU, 6 TOPS nominal at INT8 (vendor figure) | — |
| NPU device node | `/dev/dri/card1`, group `video` | `ls -l /dev/dri/*` |
| Operating system | Debian 11, kernel 5.10.160 | `uname -a` |

## Software

| Component | Version | Note |
|---|---|---|
| `rknn-toolkit2` (converter) | 2.3.2 | the aarch64 2.5.0 build aborts with a segmentation fault (exit 139) during graph building, reproducibly, on both the INT8 and the FP16 recipe |
| `librknnrt` (runtime) | 2.5.0, driver 0.9.8 | loads the 2.3.2 artefacts without complaint |
| ONNX Runtime (CPU path) | 1.16.3 | single thread |
| Python (host) | 3.10 | PyTorch for export and for the reference policy |

The converter/runtime split is not a preference: conversion and execution are pinned to whichever
build actually works on this image. A different pairing may move the NPU latency numbers, and that
possibility is stated as a limitation in the paper.

## The group-membership trap

The NPU renders as `/dev/dri/renderD129`, but `librknnrt` opens `/dev/dri/card1` instead. Adding the
operating account to `render` therefore changes nothing, and the runtime keeps printing

```
failed to open rknpu module, need to insmod rknpu dirver!
```

even though the kernel has probed the device. What is required is membership of `video`, the group
that owns `card1`:

```bash
ls -l /dev/dri/*                 # card1 -> root:video, renderD129 -> root:render
id -nG                           # the account must list `video`
```

No group beyond the account's existing ones was changed for the measurements, and all NPU runs were
performed under an account that already belonged to `video`. `paper2/edge/board/probe_npu_access.sh`
reproduces the check.

## Two input conventions

The same artefact gives different latency depending on how the caller hands over tensors, so the two
cases must not be mixed:

* **deployment path** — a leading batch axis is fed,
  `inputs=[weather[None], state[None], hist[None]]`; this is what the UDP service executes and what
  every NPU number in the paper refers to;
* **diagnostic export** — no batch axis, called with bare samples (`inputs=[weather, state, hist]`),
  as a micro-benchmark naturally would. It is a different graph with a different input layout; its
  timing must not be compared with the deployment figure.

## Access

Board access uses SSH keys only (`ssh-agent` or `~/.ssh`), with the address and account in the
`HIL_HOST` / `HIL_USER` environment variables. No password is read from the environment and none is
written to disk by any script in this repository.
