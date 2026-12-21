#!/usr/bin/env bash
# Run one GPU job of the native engine with the desktop-safety rules applied (see docs/STATUS.md, incident 2026-12-20):
#   - pinned to the RX 9060 XT (ROCm also sees the iGPU)
#   - one GPU job at a time: refuses while a server or another engine job runs
#   - its own systemd scope with a RAM cap and no swap (an overlapping job once got VS Code OOM-killed)
#   - a wall-clock timeout, and the megakernel's own launch deadline (AE_DEADLINE_MS) left at its default
#
#   tools/gpu_run.sh <seconds> <command...>      e.g. tools/gpu_run.sh 120 engine/build/ampere-engine -m M.gguf -p 1,2 -n 64
set -euo pipefail
cd "$(dirname "$0")/.."
secs=${1:?usage: tools/gpu_run.sh <seconds> <command...>}; shift
[ $# -gt 0 ] || { echo "usage: tools/gpu_run.sh <seconds> <command...>" >&2; exit 2; }
# a GPU compute job is a process holding /dev/kfd open (matching command lines also matched this script's own)
busy=$({ find /proc/[0-9]*/fd -lname /dev/kfd 2>/dev/null || true; } | cut -d/ -f3 | sort -u)
if [ -n "$busy" ]; then
    echo "gpu_run: another GPU compute job is running; stop it first:" >&2
    for p in $busy; do echo "  $p $(tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null | cut -c1-160)" >&2; done
    exit 3
fi
export HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0
exec timeout --kill-after=10 "$secs" systemd-run --user --scope -q -p MemoryMax=22G -p MemorySwapMax=0 "$@"
