#!/usr/bin/env bash
# Save all edits in third_party/llama.cpp (incl. new files) into patches/0002-gpu-resident-moe-cache.patch.
# Run after changing llama.cpp, then commit the patch.
set -euo pipefail
cd "$(dirname "$0")/.."
dir=third_party/llama.cpp
git -C "$dir" add -A -N            # new files show up in the diff, nothing is staged
git -C "$dir" diff --binary > patches/0002-gpu-resident-moe-cache.patch
echo "saved: $(git -C "$dir" diff --stat | tail -1)"
git status --short patches/
