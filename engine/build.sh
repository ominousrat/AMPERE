#!/usr/bin/env bash
# Builds the AMPERE engine (libampere_engine.so + ampere-engine) for the RX 9060 XT (gfx1200).
set -euo pipefail
cd "$(dirname "$0")"
ROCM=${ROCM_PATH:-/opt/rocm}
ARCH=${AE_ARCH:-gfx1200}
mkdir -p build
FLAGS="-O3 -std=c++20 --offload-arch=$ARCH -fPIC -Wall -Wno-unused-result ${AE_CFLAGS:-}"
pids=()   # the units compile side by side (five hipcc runs, ~3 GB of RAM at the peak); AE_JOBS=1: one after the other
for u in mega mega8 batch engine kernels; do
    "$ROCM/bin/hipcc" $FLAGS -c "src/$u.hip" -o "build/$u.o" & pids+=($!)
    [ "${AE_JOBS:-}" != 1 ] || wait "$!"
done
for p in "${pids[@]}"; do wait "$p"; done
LINK="--offload-arch=$ARCH -fPIC"
"$ROCM/bin/hipcc" $LINK -shared build/kernels.o build/engine.o build/mega.o build/mega8.o build/batch.o -o build/libampere_engine.so
"$ROCM/bin/hipcc" -O2 -std=c++20 -fPIC -x c++ -c src/main.cpp -o build/main.o
"$ROCM/bin/hipcc" $LINK build/main.o build/kernels.o build/engine.o build/mega.o build/mega8.o build/batch.o -o build/ampere-engine
echo "built engine/build/ampere-engine and engine/build/libampere_engine.so"
