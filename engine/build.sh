#!/usr/bin/env bash
# Builds the AMPERE engine (libampere_engine.so + ampere-engine) for the RX 9060 XT (gfx1200).
set -euo pipefail
cd "$(dirname "$0")"
ROCM=${ROCM_PATH:-/opt/rocm}
ARCH=${AE_ARCH:-gfx1200}
mkdir -p build
FLAGS="-O3 -std=c++20 --offload-arch=$ARCH -fPIC -Wall -Wno-unused-result ${AE_CFLAGS:-}"
"$ROCM/bin/hipcc" $FLAGS -c src/kernels.hip -o build/kernels.o
"$ROCM/bin/hipcc" $FLAGS -c src/engine.hip -o build/engine.o
"$ROCM/bin/hipcc" $FLAGS -c src/mega.hip -o build/mega.o
"$ROCM/bin/hipcc" $FLAGS -c src/mega8.hip -o build/mega8.o
"$ROCM/bin/hipcc" $FLAGS -c src/batch.hip -o build/batch.o
LINK="--offload-arch=$ARCH -fPIC"
"$ROCM/bin/hipcc" $LINK -shared build/kernels.o build/engine.o build/mega.o build/mega8.o build/batch.o -o build/libampere_engine.so
"$ROCM/bin/hipcc" -O2 -std=c++20 -fPIC -x c++ -c src/main.cpp -o build/main.o
"$ROCM/bin/hipcc" $LINK build/main.o build/kernels.o build/engine.o build/mega.o build/mega8.o build/batch.o -o build/ampere-engine
echo "built engine/build/ampere-engine and engine/build/libampere_engine.so"
