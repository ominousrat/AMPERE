#!/usr/bin/env bash
# Usage: scripts/build.sh cpu|hip|vulkan   (builds third_party/llama.cpp -> build/<flavour>)
set -euo pipefail
cd "$(dirname "$0")/.."
f=${1:?cpu|hip|vulkan}
case $f in
  cpu)    args=();;
  hip)    args=(-DGGML_HIP=ON -DGPU_TARGETS=gfx1200 -DCMAKE_PREFIX_PATH="/opt/rocm");;  # needs: rocblas hipblas hipblaslt rocwmma
  vulkan) args=(-DGGML_VULKAN=ON);;                                                      # needs: vulkan-headers spirv-headers shaderc
  *) echo bad flavour; exit 2;;
esac
[ -d third_party/llama.cpp ] || scripts/setup_llama.sh
cmake -S third_party/llama.cpp -B build/$f -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_CURL=OFF "${args[@]}"
cmake --build build/$f -j"$(nproc)" --target llama-server llama-bench llama-cli
