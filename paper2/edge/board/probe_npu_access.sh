#!/bin/bash
# Can the plain user actually open the NPU DRM nodes? (decisive for the INT8 path)
set -u
cd $HOME/edge_pilot
python3 - <<'EOF'
import os
for p in ("/dev/dri/card0", "/dev/dri/card1", "/dev/dri/renderD128", "/dev/dri/renderD129"):
    try:
        fd = os.open(p, os.O_RDWR)
        os.close(fd)
        print(f"{p}: OPEN_OK")
    except OSError as e:
        print(f"{p}: OPEN_FAIL {e.strerror}")
EOF
echo "--- acl ---"
getfacl /dev/dri/card1 2>&1 | head -12
echo "--- groups ---"
id
echo "--- sudoers membership ---"
groups | tr ' ' '\n' | grep -E '^(sudo|admin|wheel)$' || echo "not in sudo/admin/wheel"
echo "--- existing rknn assets ---"
ls -l /usr/lib/librknnrt.so /usr/bin/rknn_server 2>&1
