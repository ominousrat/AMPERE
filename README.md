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

**UD-IQ4_XS** (same card, `ampere run` settings, 12 chat prompts × 256 tokens): 68.6 t/s decode, about 730 t/s prompt processing
(7.3k tokens). Re-quantized with `./ampere.sh quantize` (dense weights and lm_head to q4_K, with an importance matrix): **79–82 t/s**
at +1.5% perplexity.

Greedy output is byte-identical to upstream's expert cache. Full measurements are in [docs/research/bench-phase2-baseline.md](docs/research/bench-phase2-baseline.md).

## Setup

Everything goes through one script, `ampere.sh`:

```bash
./ampere.sh                      # checks deps, fetches + patches llama.cpp, builds, starts the server (model from ~/models)
./ampere.sh run /path/to/model-00001-of-00002.gguf --ctx 16384     # then open http://localhost:8080
./ampere.sh plan                 # show settings and command only
./ampere.sh help                 # all commands: run plan build sync save test bench quantize imatrix ppl clean
```

llama.cpp edits are saved into `patches/` automatically before each build (or with `./ampere.sh save`). After a `git pull` that changed the patch, the next run re-applies it.

Requirements: Vulkan headers, SPIR-V headers and shaderc (RADV is fine), Python 3.10 or newer, and about 32 GB of RAM. Model files are not included.

`ampere run` options:
- `--ctx N` sets the context length.
- `--mtp-depth N` (1–8) or `--no-mtp` controls MTP.
- `--dflash2` uses DFlash2 block drafts instead of MTP (see below). `--dflash2-n-max N` (1–7, default 4) sets the draft length.
- `--spec-ngram off|ngram-simple|ngram-mod|ngram-map-k` sets n-gram self-speculation (profile default `ngram-simple`). Each step tries the n-gram drafter first and falls back to MTP when nothing matches. This helps when the reply repeats the prompt, as in code edits, refactors or quoting a document: on IQ4_XS code edits `ngram-simple` gave 96.9 t/s and `ngram-mod` 92.5, against 84.2 with MTP alone. On ordinary chat `ngram-simple` is neutral (68.0 vs 68.2, same output) and `ngram-mod` is 2% slower.
- `--ubatch N` sets the prompt-processing batch (default 1024). Prompt speed on a 7.3k-token prompt: 568 / 723 / 928 t/s at 512 / 1024 / 2048; the extra VRAM comes out of the expert cache.
- `--ngram ssd|ram` chooses where the model's 10.7 GiB n-gram table lives: read from SSD through the page cache (default), or held in RAM.
- `--no-gpu-mode` switches to upstream's dynamic cache.
- `--backend vulkan|hip` picks the GPU backend (default `vulkan`; see the ROCm section).
- `--effort off|low|high|xhigh` sets the thinking effort.
- `--vram-reserve GiB` sets the VRAM left free for the desktop (default 2.5).

Use `plan` instead of `run` to print the command without starting it.

## DFlash2 speculative decoding

DFlash2 is a separate 395M-parameter draft model ([RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)). It reads hidden states from five of the target's layers and proposes up to 7 tokens per step; the target verifies them, so the output is unchanged.

```bash
./ampere.sh dflash2                                   # once: downloads the draft (~0.8 GB) + Qwen4 tokenizer, converts to Q8_0 in ~/models-ampere
./ampere.sh run ~/models-ampere/<model>-00001-of-00002.gguf --dflash2
```

- The draft is converted with the pinned llama.cpp converter (in a private venv, `~/.cache/ampere/convert-venv`), so it always matches the engine. Don't use downloaded DFlash2 GGUFs: several were made with converters that don't match.
- Speed on the IQ4_XS + q4_K-dense file (6 prompts, 400 tokens): through `ampere run` with thinking on, **94–96 t/s vs 89–92 for MTP**. Without thinking it's a tie on average (89.6 vs 88.7 t/s), with a big split by task: code and math 105–115 t/s (MTP 87–99), prose 66–90 (MTP 81–93).
- It needs 0.66 GiB of VRAM against MTP's 0.41, so the expert bank is about 256 MiB smaller. It replaces MTP; n-gram drafting still runs first.
- It only works on Vulkan/HIP builds with patch 0002, which carries the Qwen4 attention-mix capture (upstream PR #33695, not merged yet). Without that capture, acceptance drops to ~15% and it's slower than no drafting.

## ROCm (HIP) backend

```bash
./ampere.sh run ~/models-ampere/<model>-00001-of-00002.gguf --backend hip      # ROCm 10.2 (newest stable), RX 9060 XT = gfx1200
```

- GPU mode (the VRAM expert bank plus cold experts read in place from pinned RAM), MTP, DFlash2 and n-gram drafting all work on HIP, with output identical to HIP's dynamic cache.
- **Vulkan is still faster on this card**, and stays the default.

  | | Vulkan | ROCm 10.2 |
  |---|---|---|
  | Decode, chat, MTP d2 | 87.5 t/s | 54 t/s |
  | Prompt processing (7.3k tokens) | 833 t/s | 722 t/s |

  A decode step of this model is about 6,100 small ops (hyper-connections, the indexer). The HIP backend pays more per op than Vulkan, and its RDNA4 matvec kernels are 1.2–1.6× slower in isolation.
- HIP uses about 0.4 GiB more VRAM, and the planner shrinks the expert bank to match.
- `ampere.sh` warns when ROCm is older than 10.2.

## Re-quantizing to 4 bit

```bash
./ampere.sh imatrix ~/models/model-00001-of-00002.gguf          # importance matrix (about 25 min on the GPU), into ~/models-ampere
./ampere.sh quantize ~/models/model-00001-of-00002.gguf --dry-run   # what would change, sizes
./ampere.sh quantize ~/models/model-00001-of-00002.gguf         # default: dense weights + lm_head -> q4_K, uses the imatrix
./ampere.sh ppl ~/models-ampere/<new>-00001-of-00002.gguf        # compare with: ./ampere.sh ppl <original>
```

- `--to q4_K|iq4_xs|iq4_nl|q4_0` picks the type, and `--groups dense,output,experts,mtp` picks which weights change.
- Only tensors heavier than the target are converted. Everything else, including the n-gram table, embeddings, norms and routers, is copied byte for byte. The original model is never modified; the output goes to `~/models-ampere`.
- This is lossy. On UD-IQ4_XS, dense+output to q4_K changed perplexity by +1.5% with the imatrix and by +7.3% without one (dense alone: +0.3% / +6.0%). Always use the imatrix.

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
