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

```bash
scripts/build.sh vulkan    # fetches llama.cpp at the pinned SHA, applies patches/, builds into build/vulkan
python3 -m ampere profile check /path/to/model-00001-of-00002.gguf
python3 -m ampere run /path/to/model-00001-of-00002.gguf     # then open http://localhost:8080
```

Requirements: Vulkan headers, SPIR-V headers and shaderc (RADV is fine), Python 3.10 or newer, and about 32 GB of RAM. Model files are not included.

`ampere run` options:
- `--ctx N` sets the context length.
- `--mtp-depth N` (1–8) or `--no-mtp` controls MTP.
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
| `third_party/llama.cpp.pin` | Upstream SHA; the checkout itself is not committed |
| `docs/` | Status, architecture, research, ADRs |
| `tools/`, `tests/` | Helper scripts and unit tests (`python3 -m unittest discover -s tests -t .`) |

## Safety notes

GPU mode pins about 11 GiB of system RAM in amdgpu GTT. The planner checks the GTT size and RAM margins and falls back to the dynamic cache if they are too small.
