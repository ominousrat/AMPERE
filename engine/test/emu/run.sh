#!/usr/bin/env bash
# Runs the prompt kernels (engine/src/pattn.hpp, pgemm.hpp, pgdn.hpp) and the expert step and rotary positions (mega.hip, mega8.hip, batch.hip) on the CPU emulator
# in hip/hip_runtime.h, no GPU involved: against f64 references and the production kernels, in three thread orders, with unmapped pages around
# the buffers and undefined-behaviour checks.
#   engine/test/emu/run.sh            about 45 s on 8 threads
set -euo pipefail
cd "$(dirname "$0")/../../.."
B=engine/build/emu; mkdir -p "$B"; rm -f "$B"/*.log
python3 engine/test/emu/ref.py "$B"
CXX="${ROCM_PATH:-/opt/rocm}/llvm/bin/clang++ -x c++ -std=c++20 -O1 -g -march=native -ffp-contract=off -DAE_EMU -D__GFX12__=1 -w"
CXX="$CXX -fsanitize=undefined -fno-sanitize=float-divide-by-zero,vptr -fsanitize-trap=undefined -I engine/test/emu -I $B -I engine/src"
pids=(); for t in mattn pattn pgemm pgdn phc; do $CXX "engine/test/emu/t_$t.cpp" -o "$B/t_$t" & pids+=($!); done
for t in prompt_test route_test moe_test rope_test; do $CXX "engine/test/$t.hip" -o "$B/$t" & pids+=($!); done
for p in "${pids[@]}"; do wait "$p"; done
jobs() {   # one line per job: log name, command
    for o in 0 1 2; do echo "prompt_test.$o $B/prompt_test 40 $o"; echo "route_test.$o $B/route_test $o"; echo "rope_test.$o $B/rope_test $o"; done
    for p in 0 1 2 3 4 5 6 7; do echo "moe_test.$p $B/moe_test $((p % 3)) $p 8"; done
    echo "t_mattn.0 $B/t_mattn"
    for t in pattn pgemm pgdn phc; do for p in 0 1 2 3 4 5 6 7; do echo "t_$t.$p $B/t_$t $p 8"; done; done
}
fail=0
jobs | xargs -P "$(nproc)" -I{} bash -c 'set -- {}; log=$1; shift; "$@" > "'"$B"'/$log.log" 2>&1 || { echo "FAILED: $*"; tail -5 "'"$B"'/$log.log"; exit 1; }' || fail=1
[ $fail = 0 ] && echo "emulator tests: all $(jobs | wc -l) parts ok"
exit $fail
