#!/usr/bin/env bash
# Recreate third_party/llama.cpp: upstream at the pinned SHA + the AMPERE patch series.
# Usage: scripts/setup_llama.sh   (then: scripts/build.sh vulkan)
set -euo pipefail
cd "$(dirname "$0")/.."
sha=$(cat third_party/llama.cpp.pin)
dir=third_party/llama.cpp
if [ -d "$dir/.git" ]; then
  echo "$dir exists; remove it first to recreate it" >&2; exit 1
fi
git init -q "$dir"
git -C "$dir" remote add origin https://github.com/ggml-org/llama.cpp.git
git -C "$dir" fetch -q --depth 1 origin "$sha"
git -C "$dir" checkout -q FETCH_HEAD
# 0002 is cumulative (includes 0001)
git -C "$dir" apply ../../patches/0002-gpu-resident-moe-cache.patch
echo "llama.cpp $sha + patches/0002 ready in $dir"
