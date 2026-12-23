#!/usr/bin/env bash
# AMPERE: one entry point for everything.
#
#   ./ampere.sh [run] [model.gguf] [options]   build if needed, then start the server + web UI (default command)
#   ./ampere.sh plan  [model.gguf] [options]   print the planned settings and command, start nothing
#   ./ampere.sh build [native|vulkan|cuda|hip|cpu]  default: what `run` uses on this GPU. native: the ground-up HIP engine in engine/
#                                              (no llama.cpp); the others sync llama.cpp with patches/ and build it (legacy path)
#   ./ampere.sh engine-build                   build only the native engine (incremental)
#   ./ampere.sh build vulkan-plain             unpatched llama.cpp at the same pin (third_party/llama.cpp-plain -> build/vulkan-plain),
#                                              the baseline for `bench --plain` (any backend + "-plain")
#   ./ampere.sh sync                           only the llama.cpp <-> patches/ sync (no build)
#   ./ampere.sh save                           store edits made in third_party/llama.cpp into patches/
#   ./ampere.sh test                           unit tests
#   ./ampere.sh bench [options]                A/B decode benchmark with the planner's exact settings (python3 -m ampere.bench.ab -h)
#                                              --plain: same flags on unpatched llama.cpp (builds <backend>-plain)
#   ./ampere.sh quantize <model.gguf> [--to q4_K|iq4_xs|iq4_nl|q4_0] [--groups dense,output,experts,mtp] [--imatrix F] [--dry-run]
#                                              re-quantize chosen weight groups to 4 bit (lossy; new file in ~/models-ampere)
#   ./ampere.sh dflash2                         download + convert the DFlash2 draft for Qwen4-35B-A3B (~0.4 GB, ~/models-ampere)
#   ./ampere.sh vision                          image input: download the vision file for Qwen4-35B-A3B (~0.9 GB, ~/models-ampere)
#                                              and build the image encoder (CPU); later starts use it by themselves
#   ./ampere.sh vision-build                   only build the image encoder
#   ./ampere.sh imatrix <model.gguf> [text]    importance matrix for quantize, written to ~/models-ampere (GPU; default text: llama.cpp's docs)
#   ./ampere.sh ppl <model.gguf> [text]        perplexity on a text file (default: AMPERE's docs), to compare a quant with its original
#   ./ampere.sh clean                          delete build/ (llama.cpp edits are kept)
#
# Options for run/plan (see README): --experts-per-token N  --ngram/--experts vram|ram|ssd  --force-ngram  --force-experts  --ctx N  --kv-type-k/--kv-type-v f16|q8_0|q4_0  --mtp-depth N  --no-mtp  --dflash2 [DRAFT.gguf]  --dflash2-n-max N  --spec-ngram MODE  --ubatch N  --no-gpu-mode  --no-unified  --effort off|low|high|xhigh  --mmproj FILE|auto|off  --image-max-tokens N
#                                    --backend native|vulkan|cuda|hip|cpu (default: native on an AMD dGPU if it runs the model, cuda on NVIDIA, vulkan on an APU or unsupported model)  --vram-reserve GiB  --port N  --host ADDR (default 0.0.0.0 = LAN; 127.0.0.1 = this PC only)
# Model: the first argument ending in .gguf (or a folder holding one), else $AMPERE_MODEL, else the first model found in ~/models or ~/Documents/model/*/.
#
# llama.cpp is not committed: it is fetched at the SHA in third_party/llama.cpp.pin and patched with
# patches/0002-*.patch. The sync is two-way and runs before every build:
#   - you edited llama.cpp           -> the edits are saved into the patch (commit it)
#   - the patch changed (git pull)   -> llama.cpp is reset to the pin and the new patch is applied
#   - both changed                   -> stop and ask you to resolve
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

LLAMA=third_party/llama.cpp
PLAIN=third_party/llama.cpp-plain                 # unpatched checkout of the pin (baseline for bench --plain); never edited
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
        cuda)   [ -x /opt/cuda/bin/nvcc ] || command -v nvcc >/dev/null || die "missing CUDA. Install: sudo pacman -S cuda";;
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
    git -C "$LLAMA" remote get-url origin >/dev/null 2>&1 ||
        git -C "$LLAMA" remote add origin https://github.com/ggml-org/llama.cpp.git
    git -C "$LLAMA" fetch -q --depth 1 origin "$PIN" || die "could not fetch llama.cpp $PIN (network?); rerun to retry"
    git -C "$LLAMA" checkout -q FETCH_HEAD
}

apply_patch() {
    git -C "$LLAMA" apply --whitespace=nowarn "../../$PATCH" || die "$PATCH does not apply to llama.cpp $PIN"
    sha < "$PATCH" > "$MARK"
    say "applied $PATCH"
}

sync_llama() {
    if [ ! -d "$LLAMA/.git" ] || ! git -C "$LLAMA" rev-parse -q --verify HEAD >/dev/null; then
        fetch_llama; apply_patch; return   # also resumes a fetch that was interrupted after 'git init'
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

fetch_plain() {  # third_party/llama.cpp-plain at the pin, no patches; from the local clone if there is one (no network)
    if [ ! -d "$PLAIN/.git" ] || ! git -C "$PLAIN" rev-parse -q --verify HEAD >/dev/null; then
        say "creating unpatched llama.cpp $PIN in $PLAIN"
        git init -q "$PLAIN"
        if [ -d "$LLAMA/.git" ]; then git -C "$PLAIN" fetch -q --depth 1 "$(readlink -f "$LLAMA")" "$PIN"
        else git -C "$PLAIN" fetch -q --depth 1 https://github.com/ggml-org/llama.cpp.git "$PIN"; fi
        git -C "$PLAIN" checkout -q FETCH_HEAD
    fi
    [ "$(git -C "$PLAIN" rev-parse HEAD)" = "$PIN" ] || die "$PLAIN is not at the pin $PIN; delete it to recreate"
    [ -z "$(git -C "$PLAIN" status --porcelain)" ] || die "$PLAIN has local changes; it must stay unpatched (delete it to recreate)"
}

build_engine() {   # the native engine (engine/: HIP, no llama.cpp); rebuilt when a source is newer than the library. $1: build (Qwen4) or build_nemo (NemoChonk)
    local script=${1:-build} lib=engine/build/libampere_engine.so own=(! -name 'nemo*')
    [ "$script" = build_nemo ] && { lib=engine/build/libampere_nemo.so; own=(! -name 'mega*' ! -name 'engine.hip'); }
    if [ ! -f "$lib" ] || [ -n "$(find engine/src "engine/$script.sh" -type f "${own[@]}" -newer "$lib" -print -quit)" ]; then
        command -v "${ROCM_PATH:-/opt/rocm}/bin/hipcc" >/dev/null || die "the native engine needs ROCm (hipcc in ${ROCM_PATH:-/opt/rocm}/bin)"
        say "building the native engine (engine/$script.sh)"
        "engine/$script.sh" >/dev/null || die "engine build failed: run engine/$script.sh"
    fi
}

build_vision() {   # the image encoder of the native engine: llama.cpp's libmtmd on the CPU + engine/vision/vision.cpp
    local out=build/cpu lib=build/cpu/bin/libampere_vision.so
    if [ -f "$lib" ] && [ -f "$out/bin/libmtmd.so" ] && [ ! engine/vision/vision.cpp -nt "$lib" ] && [ ! "$out/bin/libmtmd.so" -nt "$lib" ]; then return; fi
    check_deps cpu; sync_llama
    [ -f "$out/CMakeCache.txt" ] || cmake -S "$LLAMA" -B "$out" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_CURL=OFF >/dev/null
    say "building the image encoder ($lib)"
    cmake --build "$out" -j"$(nproc)" --target mtmd 2>&1 | grep -E "error" || true
    c++ -O2 -std=c++17 -fPIC -shared -I"$LLAMA/include" -I"$LLAMA/ggml/include" -I"$LLAMA/tools/mtmd" engine/vision/vision.cpp -o "$lib" \
        -L"$out/bin" -lmtmd -lllama -lggml -lggml-base -Wl,-rpath,'$ORIGIN' || die "the image encoder did not build, see: cmake --build $out --target mtmd"
}

build() {
    local f=${1:-vulkan} args=() src=$LLAMA out
    [ "$f" = native ] && { build_engine "${2:-build}"; return; }
    if [[ $f == *-plain ]]; then f=${f%-plain}; src=$PLAIN; out=build/$f-plain; else out=build/$f; fi
    case $f in
        cpu)    ;;
        hip)    args=(-DGGML_HIP=ON -DGPU_TARGETS="${AMPERE_GPU_TARGETS:-gfx1200}" -DCMAKE_PREFIX_PATH=/opt/rocm);;   # gfx1151 on Strix Halo
        vulkan) args=(-DGGML_VULKAN=ON);;
        cuda)   args=(-DGGML_CUDA=ON); [ -x /opt/cuda/bin/nvcc ] && args+=(-DCMAKE_CUDA_COMPILER=/opt/cuda/bin/nvcc);;
        *) die "unknown backend '$f' (vulkan|cuda|hip|cpu, or one of them + -plain)";;
    esac
    check_deps "$f"
    if [ "$src" = "$PLAIN" ]; then fetch_plain; else sync_llama; fi
    if [ ! -f "$out/CMakeCache.txt" ]; then
        say "configuring $out"
        cmake -S "$src" -B "$out" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_CURL=OFF "${args[@]}" >/dev/null
    fi
    say "building $out (incremental)"
    cmake --build "$out" -j"$(nproc)" --target llama-server llama-cli llama-quantize llama-imatrix llama-perplexity 2>&1 | grep -E "error|warning: unused|Built target llama-server" || true
    [ -x "$out/bin/llama-server" ] || die "build failed, see: cmake --build $out"
}

find_model() {
    local prev=""
    for a in "$@"; do [[ ($a == *.gguf || ( -d $a && -n $(ls "$a"/*.gguf 2>/dev/null) )) && $prev != --dflash2 ]] && { echo "$a"; return; }; prev=$a; done
    [ -n "${AMPERE_MODEL:-}" ] && { echo "$AMPERE_MODEL"; return; }
    local m
    m=$(ls "$HOME"/models/*-00001-of-*.gguf "$HOME"/Documents/model/*/*-00001-of-*.gguf 2>/dev/null | head -1 || true)
    [ -z "$m" ] && m=$(ls "$HOME"/models/*.gguf 2>/dev/null | head -1)
    [ -n "$m" ] || die "no model given and none found in ~/models or ~/Documents/model (pass a .gguf path or set AMPERE_MODEL)"
    echo "$m"
}

backend_of() {  # value of --backend in the options, else the one for this GPU (default_run_backend, ampere/planner/plan.py)
    local prev=""
    for a in "$@"; do [ "$prev" = --backend ] && { echo "$a"; return; }; prev=$a; done
    python3 -c 'from ampere.hw.detect import detect; from ampere.planner.plan import default_run_backend; print(default_run_backend(detect()))'
}

cmd=${1:-run}; [ $# -gt 0 ] && shift
case $cmd in
    run|plan)
        model=$(find_model "$@")
        opts=(); for a in "$@"; do [ "$a" = "$model" ] || opts+=("$a"); done
        if [ "$cmd" = run ]; then
            picked=$(python3 -m ampere backend "$model"); engine=${picked#* }   # not named: native on an AMD dGPU for supported models, else llama.cpp
            if [[ " ${opts[*]-} " == *" --backend "* ]]; then backend=$(backend_of "${opts[@]}"); else backend=${picked% *}; fi
            build "$backend" "$engine"
        fi
        if [ "$cmd" = run ] && [ "$backend" = native ] && [[ " ${opts[*]-} " != *" --mmproj off "* ]] &&
           { [[ " ${opts[*]-} " == *" --mmproj "* ]] || [ -n "$(python3 -m ampere.vision find --model "$model")" ]; }; then build_vision; fi
        if [ "$cmd" = run ] && { pgrep -x llama-server >/dev/null || pgrep -f "ampere.native serve" >/dev/null; }; then
            die "a server is already running (one at a time: GPU memory). Stop it first"
        fi
        exec python3 -m ampere "$cmd" "$model" "${opts[@]+"${opts[@]}"}" ;;
    build) build "${1:-$(backend_of)}" ;;
    engine-build) build_engine build; build_engine build_nemo; say "engine/build/libampere_engine.so (Qwen4) and libampere_nemo.so (NemoChonk) are up to date" ;;
    dflash2) sync_llama; exec python3 -m ampere.dflash2 setup "$@" ;;
    vision) build_vision; exec python3 -m ampere.vision setup "$@" ;;
    vision-build) build_vision; say "build/cpu/bin/libampere_vision.so is up to date" ;;
    sync)  sync_llama; say "llama.cpp and $PATCH are in sync" ;;
    save)  git -C "$LLAMA" rev-parse -q --verify HEAD >/dev/null 2>&1 || die "no complete $LLAMA checkout (run './ampere.sh sync')"
           tree_diff > "$PATCH"; sha < "$PATCH" > "$MARK"; say "saved: $(git -C "$LLAMA" diff --shortstat)"; git status --short patches/ ;;
    test)  python3 -m unittest discover -s tests -t . ;;
    bench) b=$(backend_of "$@"); build "$b"
           for a in "$@"; do [ "$a" = --plain ] && build "$b-plain"; done
           pgrep -x llama-server >/dev/null && die "stop the running llama-server first (GPU memory)"
           exec python3 -m ampere.bench.ab "$@" ;;
    quantize)
        [ $# -ge 1 ] || die "usage: ./ampere.sh quantize <model.gguf> [options] (see --help of: python3 -m ampere quantize -h)"
        build "$(backend_of)"; exec python3 -m ampere quantize "$@" ;;
    imatrix|ppl)
        model=$(find_model "$@"); text=${2:-}
        if [ -z "$text" ]; then   # calibration (imatrix) and evaluation (ppl) use different texts
            text=$(mktemp --suffix=.txt)
            if [ "$cmd" = imatrix ]; then cat "$LLAMA"/docs/*.md "$LLAMA"/docs/*/*.md "$LLAMA"/tools/*/README.md > "$text"
            else cat docs/*.md docs/research/*.md README.md > "$text"; fi
        fi
        outdir=${AMPERE_QUANT_DIR:-$HOME/models-ampere}; mkdir -p "$outdir"   # never write next to the original model
        imat="$outdir/$(basename "${model%.gguf}" | sed -E 's/-[0-9]{5}-of-[0-9]{5}$//').imatrix.gguf"
        { pgrep -x llama-server || pgrep -f -- "-m ampere run|ampere\.native serve"; } >/dev/null && die "stop the running server first (GPU memory)"
        backend=${AMPERE_BACKEND:-vulkan}; build "$backend"   # llama.cpp's tools: the native engine has none for this
        model=$(python3 -c "import sys; from ampere.splits import resolve_split; print(resolve_split(sys.argv[1]))" "$model")
        # the planner's GPU settings (expert cache, VRAM reserve), without MTP, at a 512-token context
        mapfile -t gpu < <(python3 -c "
import sys; from ampere.hw.detect import detect; from ampere.profiles.registry import read_gguf_kv, resolve; from ampere.planner.plan import make_plan, UserConfig, default_vram_reserve, DEVICES
hw = detect(); b = sys.argv[2]
p = make_plan(resolve(read_gguf_kv(sys.argv[1])), hw, UserConfig(ctx=512, mtp=False, spec_ngram='off', backend=b, vram_reserve_gib=default_vram_reserve(hw)), sys.argv[1])
i = p.flags.index('-ngl'); print('\n'.join(p.flags[i:i+5] if '--moe-cache-mib' in p.flags else p.flags[i:i+3])); print('-dev'); print(DEVICES[b])" "$model" "$backend")
        env HIP_VISIBLE_DEVICES=0 CUDA_VISIBLE_DEVICES=0 "build/$backend/bin/llama-$([ "$cmd" = ppl ] && echo perplexity || echo imatrix)" -m "$model" -f "$text" -c 512 -b 512 \
            -fa on "${gpu[@]}" $([ "$cmd" = imatrix ] && echo "-o $imat --output-frequency 1000") ;;
    clean) rm -rf build; say "removed build/" ;;
    -h|--help|help) sed -n '2,32p' "$0" | sed 's/^# \{0,1\}//' ;;
    *) die "unknown command '$cmd' (run|plan|build|engine-build|vision|vision-build|sync|save|test|bench|quantize|imatrix|ppl|clean|help)" ;;
esac
