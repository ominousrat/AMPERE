# AMPERE

AMPERE is a local inference engine for large MoE models on AMD GPUs. It is built on [llama.cpp](https://github.com/ggml-org/llama.cpp) (Vulkan, with HIP as an option) plus a patch series. Model profile #1 is **Qwen4-35B-A3B** (UD-Q4_K_M, 32.8 GiB) running on a 16 GB RX 9060 XT.

The main idea is a **GPU-resident expert cache**:
- The hot experts live in VRAM, and the GPU reads the rest from pinned system RAM over PCIe.
- A decode step runs as one GPU graph, with no CPU round trips.
- Repeatedly used experts are promoted into VRAM between steps, and the learned hot set is kept across runs.

| Qwen4-35B-A3B UD-Q4_K_M, RX 9060 XT, Vulkan | Upstream llama.cpp | AMPERE |
|---|---|---|
| Decode, MTP depth 2 (6-prompt mean, temp 0.7) | 48.3 t/s | 61.0 t/s (about 70 when warm) |
| Decode, no MTP | 40.4 t/s | 51.2 t/s |
| Prefill, 3k-token prompt | 648 t/s | 977 t/s |

Greedy output is byte-identical to upstream's expert cache. Full measurements are in [docs/research/bench-phase2-baseline.md](docs/research/bench-phase2-baseline.md).

## Setup

Everything goes through one script, `ampere.sh`:

```bash
./ampere.sh                      # checks deps, fetches + patches llama.cpp, builds, starts the server (model from ~/models)
./ampere.sh run /path/to/model-00001-of-00002.gguf --ctx 16384     # then open http://localhost:8080
./ampere.sh plan                 # show settings and command only
./ampere.sh help                 # all commands: run plan build sync save test bench clean
```

llama.cpp edits are saved into `patches/` automatically before each build (or with `./ampere.sh save`). After a `git pull` that changed the patch, the next run re-applies it.

Requirements: Vulkan headers, SPIR-V headers and shaderc (RADV is fine), Python 3.10 or newer, and about 32 GB of RAM. Model files are not included.

`ampere run` options:
- `--ctx N` sets the context length.
- `--mtp-depth N` (1–8) or `--no-mtp` controls MTP.
- `--spec-ngram off|ngram-simple|ngram-mod|ngram-map-k` turns on n-gram self-speculation (default `off`). Each step tries the n-gram drafter first and falls back to MTP when nothing matches. This helps when the reply repeats the prompt, as in code edits, refactors or quoting a document. In a code-edit benchmark on IQ4_XS, `ngram-simple` gave 96.9 t/s and `ngram-mod` gave 92.5, against 84.2 with MTP alone. Not yet measured on ordinary chat.
- `--ngram ssd|ram` chooses where the model's 10.7 GiB n-gram table lives: read from SSD through the page cache (default), or held in RAM.
- `--no-gpu-mode` switches to upstream's dynamic cache.
- `--effort off|low|high|xhigh` sets the thinking effort.
- `--vram-reserve GiB` sets the VRAM left free for the desktop (default 2.5).

Use `plan` instead of `run` to print the command without starting it.

## Layout

| Path | What |
|---|---|
| `ampere/` | Python control plane: hardware detection, model profiles, memory planner, CLI, benchmarks |
| `profiles/` | Model profiles (`qwen4_35b_a3b`, `generic`) |
| `patches/` | llama.cpp patch series, explained in [patches/README.md](patches/README.md) |
| `ampere.sh` | Single entry point: deps, llama.cpp fetch and patch sync, build, run, tests, bench |
| `third_party/llama.cpp.pin` | Upstream SHA; the checkout itself is not committed |
| `docs/` | Status, architecture, research, ADRs |
| `tools/`, `tests/` | Helper scripts and unit tests (`python3 -m unittest discover -s tests -t .`) |

## Safety notes

GPU mode pins about 11 GiB of system RAM in amdgpu GTT. The planner checks the GTT size and RAM margins and falls back to the dynamic cache if they are too small.
