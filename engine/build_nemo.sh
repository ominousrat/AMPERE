#!/usr/bin/env bash
# Builds the NemoChonk engine (libampere_nemo.so, same C API as the Qwen4 engine). Shares batch.hip and kernels.hip with it.
#   engine/build_nemo.sh          the library
#   engine/build_nemo.sh test     engine/build/nemo_test: the kernels against f64 references on the GPU (tools/gpu_run.sh 60 engine/build/nemo_test)
#   engine/build_nemo.sh emu      the same test on the CPU emulator, in three thread orders; no GPU involved
set -euo pipefail
cd "$(dirname "$0")"
ROCM=${ROCM_PATH:-/opt/rocm}; ARCH=${AE_ARCH:-gfx1200}; mkdir -p build/emu
FLAGS="-O3 -std=c++20 --offload-arch=$ARCH -fPIC -Wall -Wno-unused-result ${AE_CFLAGS:-}"
case ${1:-lib} in
    test) exec "$ROCM/bin/hipcc" $FLAGS -Isrc -Itest test/nemo_test.hip -o build/nemo_test ;;
    bench) exec "$ROCM/bin/hipcc" $FLAGS -Isrc test/nemo_bench.hip src/nemo_kernels.hip src/batch.hip -o build/nemo_bench ;;
    emu)
        "$ROCM/llvm/bin/clang++" -x c++ -std=c++20 -O2 -g -march=native -ffp-contract=off -DAE_EMU -D__GFX12__=1 -w -fsanitize=undefined \
            -fno-sanitize=float-divide-by-zero,vptr,alignment -fsanitize-trap=undefined -Itest/emu -Isrc -Itest test/nemo_test.hip -o build/emu/nemo_test
        pids=(); for o in 0 1 2; do for p in 0 1 2 3; do build/emu/nemo_test $p $o > build/emu/nemo_test.$p.$o.log 2>&1 & pids+=($!); done; done
        bad=0; for p in "${pids[@]}"; do wait "$p" || bad=1; done
        cat build/emu/nemo_test.?.0.log; grep -h FAIL build/emu/nemo_test.?.[12].log || true
        [ $bad = 0 ] && echo "emulator: all parts ok" || { tail -n 3 build/emu/nemo_test.*.log; exit 1; } ;;
    lib)
        pids=()
        for u in batch kernels nemo nemo_kernels; do
            if [ ! -f "build/nemo_$u.o" ] || [ -n "$(find src build_nemo.sh -newer "build/nemo_$u.o" \( -name "$u.hip" -o -name '*.hpp' -o -name '*.sh' \) -print -quit)" ]; then
                "$ROCM/bin/hipcc" $FLAGS -c "src/$u.hip" -o "build/nemo_$u.o" & pids+=($!); fi
        done
        for p in "${pids[@]}"; do wait "$p"; done
        "$ROCM/bin/hipcc" --offload-arch="$ARCH" -fPIC -shared build/nemo_batch.o build/nemo_kernels.o build/nemo_nemo.o build/nemo_nemo_kernels.o -o build/libampere_nemo.so.tmp
        mv build/libampere_nemo.so.tmp build/libampere_nemo.so; echo "built engine/build/libampere_nemo.so" ;;
    *) sed -n 2,6p "$0"; exit 2 ;;
esac
