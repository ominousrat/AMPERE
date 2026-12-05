#!/usr/bin/env bash
# AMPERE: one entry point for everything.
#
#   ./ampere.sh [run] [model.gguf] [options]   build if needed, then start the server + web UI (default command)
#   ./ampere.sh plan  [model.gguf] [options]   print the planned settings and command, start nothing
#   ./ampere.sh build [vulkan|hip|cpu]         sync llama.cpp with patches/, then build (default vulkan)
#   ./ampere.sh sync                           only the llama.cpp <-> patches/ sync (no build)
#   ./ampere.sh save                           store edits made in third_party/llama.cpp into patches/
#   ./ampere.sh test                           unit tests
#   ./ampere.sh bench [cache_mib] [depths]     6-prompt decode benchmark (default 9000 "0,2")
#   ./ampere.sh clean                          delete build/ (llama.cpp edits are kept)
#
# Options for run/plan (see README): --ctx N  --mtp-depth N  --no-mtp  --no-gpu-mode  --effort off|low|high|xhigh
#                                    --backend vulkan|hip|cpu  --vram-reserve GiB  --port N
# Model: the first argument ending in .gguf, else $AMPERE_MODEL, else the first model found in ~/models.
#
# llama.cpp is not committed: it is fetched at the SHA in third_party/llama.cpp.pin and patched with
# patches/0002-*.patch. The sync is two-way and runs before every build:
#   - you edited llama.cpp           -> the edits are saved into the patch (commit it)
#   - the patch changed (git pull)   -> llama.cpp is reset to the pin and the new patch is applied
#   - both changed                   -> stop and ask you to resolve
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

LLAMA=third_party/llama.cpp
PIN=$(cat third_party/llama.cpp.pin)
PATCH=patches/0002-gpu-resident-moe-cache.patch   # cumulative, includes 0001
MARK=third_party/.llama.cpp.applied               # sha256 of the patch the tree was last synced with

say()  { printf '\033[1;36m[ampere]\033[0m %s\n' "$*"; }
die()  { printf '\033[1;31m[ampere]\033[0m %s\n' "$*" >&2; exit 1; }
sha()  { sha256sum | cut -d' ' -f1; }

need() {  # need <command> <arch package> <reason>
    command -v "$1" >/dev/null 2>&1 || die "missing '$1' ($3). Install: sudo pacman -S $2"
}

check_deps() {
    need git git "fetching llama.cpp"; need cmake cmake "building"; need python3 python "control plane"
    need c++ gcc "building"
    case $1 in
        vulkan) need glslc shaderc "Vulkan shaders"
                [ -f /usr/include/vulkan/vulkan.h ] || die "missing Vulkan headers. Install: sudo pacman -S vulkan-headers spirv-headers";;
        hip)    [ -d /opt/rocm ] || die "missing ROCm. Install: sudo pacman -S rocm-hip-sdk rocblas hipblas hipblaslt rocwmma";;
    esac
}

tree_diff() {  # the patch the current llama.cpp tree corresponds to (new files included, nothing staged)
    git -C "$LLAMA" add -A -N
    git -C "$LLAMA" diff --binary
}

fetch_llama() {
    say "fetching llama.cpp $PIN"
    git init -q "$LLAMA"
    git -C "$LLAMA" remote add origin https://github.com/ggml-org/llama.cpp.git
    git -C "$LLAMA" fetch -q --depth 1 origin "$PIN"
    git -C "$LLAMA" checkout -q FETCH_HEAD
}

apply_patch() {
    git -C "$LLAMA" apply --whitespace=nowarn "../../$PATCH" || die "$PATCH does not apply to llama.cpp $PIN"
    sha < "$PATCH" > "$MARK"
    say "applied $PATCH"
}

sync_llama() {
    if [ ! -d "$LLAMA/.git" ]; then
        fetch_llama; apply_patch; return
    fi
    local head; head=$(git -C "$LLAMA" rev-parse HEAD)
    if [ "$head" != "$PIN" ]; then
        die "$LLAMA is at $head but the pin is $PIN. Run './ampere.sh save', then move $LLAMA away to refetch"
    fi
    local p cur applied
    p=$(sha < "$PATCH"); cur=$(tree_diff | sha); applied=$(cat "$MARK" 2>/dev/null || echo none)
    if [ "$cur" = "$p" ]; then
        echo "$p" > "$MARK"                                     # in sync
    elif [ "$applied" = "$p" ] || [ "$applied" = none ]; then
        tree_diff > "$PATCH"; sha < "$PATCH" > "$MARK"          # local llama.cpp edits -> patch
        say "saved your llama.cpp edits into $PATCH ($(git -C "$LLAMA" diff --shortstat)) - commit it"
    elif [ "$cur" = "$applied" ]; then
        say "$PATCH changed (pull?); re-applying it to a clean llama.cpp"
        git -C "$LLAMA" reset -q --hard; git -C "$LLAMA" clean -fdq
        apply_patch
    else
        die "both $PATCH and $LLAMA changed since the last sync. Keep one: 'git checkout $PATCH' (use your tree) or move $LLAMA away (use the patch)"
    fi
}

build() {
    local f=${1:-vulkan} args=()
    case $f in
        cpu)    ;;
        hip)    args=(-DGGML_HIP=ON -DGPU_TARGETS=gfx1200 -DCMAKE_PREFIX_PATH=/opt/rocm);;
        vulkan) args=(-DGGML_VULKAN=ON);;
        *) die "unknown backend '$f' (vulkan|hip|cpu)";;
    esac
    check_deps "$f"
    sync_llama
    if [ ! -f "build/$f/CMakeCache.txt" ]; then
        say "configuring build/$f"
        cmake -S "$LLAMA" -B "build/$f" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_CURL=OFF "${args[@]}" >/dev/null
    fi
    say "building $f (incremental)"
    cmake --build "build/$f" -j"$(nproc)" --target llama-server llama-cli 2>&1 | grep -E "error|warning: unused|Built target llama-server" || true
    [ -x "build/$f/bin/llama-server" ] || die "build failed, see: cmake --build build/$f"
}

find_model() {
    for a in "$@"; do [[ $a == *.gguf ]] && { echo "$a"; return; }; done
    [ -n "${AMPERE_MODEL:-}" ] && { echo "$AMPERE_MODEL"; return; }
    local m
    m=$(ls "$HOME"/models/*-00001-of-*.gguf 2>/dev/null | head -1)
    [ -z "$m" ] && m=$(ls "$HOME"/models/*.gguf 2>/dev/null | head -1)
    [ -n "$m" ] || die "no model given and none found in ~/models (pass a .gguf path or set AMPERE_MODEL)"
    echo "$m"
}

backend_of() {  # value of --backend in the run options, default vulkan
    local prev=""
    for a in "$@"; do [ "$prev" = --backend ] && { echo "$a"; return; }; prev=$a; done
    echo vulkan
}

cmd=${1:-run}; [ $# -gt 0 ] && shift
case $cmd in
    run|plan)
        model=$(find_model "$@")
        opts=(); for a in "$@"; do [ "$a" = "$model" ] || opts+=("$a"); done
        [ "$cmd" = run ] && build "$(backend_of "${opts[@]+"${opts[@]}"}")"
        if [ "$cmd" = run ] && pgrep -x llama-server >/dev/null; then
            die "a llama-server is already running (one at a time: GPU memory). Stop it first: pkill -x llama-server"
        fi
        exec python3 -m ampere "$cmd" "$model" "${opts[@]+"${opts[@]}"}" ;;
    build) build "${1:-vulkan}" ;;
    sync)  sync_llama; say "llama.cpp and $PATCH are in sync" ;;
    save)  [ -d "$LLAMA/.git" ] || die "no $LLAMA checkout"
           tree_diff > "$PATCH"; sha < "$PATCH" > "$MARK"; say "saved: $(git -C "$LLAMA" diff --shortstat)"; git status --short patches/ ;;
    test)  python3 -m unittest discover -s tests -t . ;;
    bench) build vulkan
           LLAMA_MOE_CACHE_GPU=1 LLAMA_MTP_DRAFT_VOCAB=65536 LLAMA_MOE_CACHE_LOAD="$PWD/profiles/qwen4_35b_a3b/hot_seed.bin" \
               python3 -m ampere.bench.mtp vulkan "${1:-9000}" "${2:-0,2}" ;;
    clean) rm -rf build; say "removed build/" ;;
    -h|--help|help) sed -n '2,23p' "$0" | sed 's/^# \{0,1\}//' ;;
    *) die "unknown command '$cmd' (run|plan|build|sync|save|test|bench|clean|help)" ;;
esac
