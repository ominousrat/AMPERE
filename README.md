# AMPERE

AMPERE is a local inference engine for large MoE models, tuned for **Qwen4-35B-A3B** on a 16 GB AMD **RX 9060 XT**.

It has two execution paths:
- **Native HIP engine (`--backend native`, default for Qwen4-35B-A3B):** custom ground-up RDNA4 megakernel in [`engine/`](engine/) with an OpenAI-compatible Python server in [`ampere/native/`](ampere/native/). No llama.cpp at runtime.
- **Patched llama.cpp backends (`--backend vulkan|cuda|hip|cpu`):** GPU-resident expert cache on AMD Vulkan, unified-memory mode on AMD APUs (Strix Halo), and CUDA on NVIDIA GPUs, plus support for other models.

## Headline Performance (RX 9060 XT, 16 GB)

### Native HIP engine (`UD-IQ4_XS`, single user)

Owner-reported live server speeds with `--dflash2 --dflash2-n-max 3 --kv-type-k q8_0 --kv-type-v q4_0 --ctx 8192 --vram-reserve 1.5` (HQ3-LDLQ routed experts + Q4_K dense/lm_head + Q5_K DFlash2 draft, 2026-12-21):

| Workload | Decode |
|---|---|
| German prose | **110 t/s** |
| Normal chat | **126 t/s** |
| Code | **181 t/s** |

Agent-measured after wide verify, prompt checkpoints and matrix-core decode attention (`2026-12-21`, `--dflash2 --dflash2-n-max 3 --spec-ngram ngram-mod --wide-verify 16 --temp 0 --kv-type-k q8_0 --kv-type-v q4_0`, greedy, desktop load so ±3%):

| Workload | Short context | ~10.4k context |
|---|---|---|
| Code | **189 t/s** | **184 t/s** (was 160) |
| Prose | **137 t/s** | **132 t/s** (was 123) |
| Code edit (copies the prompt) | **280–309 t/s** | **265–279 t/s** |

Additional agent-measured native numbers (RX 9060 XT, `UD-IQ4_XS`, `ctx 8192`, DFlash2 `n_max 3`, KV `K=q8_0 / V=q4_0`):
- **Prefill (`ubatch 2048–4096`):** ~980–1,170 t/s (`2026-12-21`).
- **8-prompt greedy DFlash2 bench (before HQ3-LDLQ):** 131.4 t/s at `ubatch 2048`, 132.6 t/s at `ubatch 4096` (`2026-12-21`, see [ADR-0004](docs/decisions/ADR-0004-native-decode-optimizations.md)).

### Legacy Vulkan comparison (llama.cpp + patch series)

| Qwen4-35B-A3B, RX 9060 XT, Vulkan (`2026-12-05`) | Upstream llama.cpp | AMPERE Vulkan |
|---|---|---|
| `UD-Q4_K_M`, MTP d2 (6-prompt mean, temp 0.7) | 48.3 t/s | 61.0 t/s (~70 warm) |
| `UD-Q4_K_M`, no MTP | 40.4 t/s | 51.2 t/s |
| `UD-Q4_K_M`, prefill (3k tokens) | 648 t/s | 977 t/s |
| `UD-IQ4_XS`, MTP d2 (12 chat prompts × 256 tok) | — | 68.6 t/s (prefill ~730 t/s) |
| `UD-IQ4_XS` + q4_K dense/lm_head (`./ampere.sh quantize`) | — | 79–82 t/s (+1.5% ppl) |

Full Vulkan baseline details are in [docs/research/bench-phase2-baseline.md](docs/research/bench-phase2-baseline.md).

### How the native engine hits these speeds on 16 GB VRAM
- **Persistent RDNA4 megakernel** (`engine/src/mega.hip`): one launch per decode/verify step (up to 4 tokens), zero per-op dispatch overhead.
- **HQ3-LDLQ routed experts** (`AE_EXP_QUANT=hq3`, default): orthonormal `H32` Walsh–Hadamard rotation + 3-bit Lloyd–Max + per-expert imatrix LDLQ (3.25 bpw), shrinking routed experts from `16.25` → `12.19 GiB` (cached in `~/.cache/ampere`).
- **Load-time requantization** (lossy, cached in `~/.cache/ampere`): dense projections + `lm_head` to `Q4_K` (`AE_REQUANT=auto`), DFlash2 draft to `Q5_K` (`AE_DF_REQUANT=q5_K`).
- **Overlay expert cache** (`AE_OV_CACHE=1`): reuses idle prefill batch buffers during decode to hold extra hot experts with zero D2H eviction cost.
- **Wide verify** (`--wide-verify 16`, default): n-gram drafts of up to 16 tokens are verified in one batched pass instead of 4-token megakernel steps, so code edits and text that copies the prompt run at 250–300 t/s ([ADR-0005](docs/decisions/ADR-0005-wide-verify-and-prompt-checkpoints.md)).
- **Prompt checkpoint pool** (`--prompt-ckpts 4`, default): recurrent-state snapshots per conversation, so an edited message or a shared system prompt reuses the cached prefix instead of re-prefilling.
- **Matrix-core decode attention** (`v_wmma_f32_16x16x16_f16`): from 1,024 cached positions the megakernel's attention runs on the WMMA units (2× faster at 10k context; short-context output is bit-identical to the old path) ([ADR-0006](docs/decisions/ADR-0006-decode-attention-on-matrix-cores.md)).
- **Batched-pass attention & GDN:** GQA-grouped attention (one block serves all 8 query heads of a KV head), split-KV for long contexts, and a column-split DeltaNet recurrence speed up prefill and wide verify.
- **Overlapped DFlash2 drafting:** deferred expert-cache bookkeeping and anchor embedding/PLE gather run while `draft_kernel` executes.
- **Adaptive expert cache:** hot experts live in VRAM; cold misses stream from pinned RAM over PCIe and are promoted between steps.

## Quick Start

```bash
# Once: build the native HIP engine and download/convert the Qwen4 DFlash2 draft (~0.8 GB)
./ampere.sh engine-build
./ampere.sh dflash2

# Single-user recommended run (native HIP engine)
./ampere.sh run /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --ubatch 2048 --vram-reserve 1.5 --ctx 8192 \
  --dflash2 --dflash2-n-max 3 --kv-type-k q8_0 --kv-type-v q4_0

# Fastest for coding / editing (long context, greedy, n-gram + wide verify, learned expert bank)
./ampere.sh run /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --ubatch 4096 --vram-reserve 1.2 --ctx 65536 \
  --dflash2 --dflash2-n-max 3 --kv-type-k q8_0 --kv-type-v q4_0 \
  --spec-ngram ngram-mod --temp 0 --wide-verify 16 --learn --effort off

# Multi-user run (4 concurrent slots, ~0.59 GiB extra VRAM at ctx 8192)
./ampere.sh run /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --users 4 --ubatch 1024 --vram-reserve 1.5 --ctx 8192 \
  --dflash2 --dflash2-n-max 3 --kv-type-k q8_0 --kv-type-v q4_0
```

Open `http://localhost:8080` on this PC (or `http://<LAN-IP>:8080` from your local network; pass `--host 127.0.0.1` for localhost only).

Useful commands:
```bash
./ampere.sh plan [model.gguf] [options]   # print planned settings without starting
./ampere.sh test                          # run unit tests
./ampere.sh help                          # list all commands
```

Requirements: Python 3.10+, ROCm (`rocm-hip-sdk`) for the native HIP engine; Vulkan headers + `shaderc` for legacy Vulkan; CUDA toolkit for legacy NVIDIA. Model files are not included.

## Several Users at Once (`--users N`)

### Native HIP engine (`1..16` slots)
- **Memory:** each slot has its own VRAM KV cache (`65 MiB` at `ctx 8192`, `K=q8_0 / V=q4_0`), DFlash2 KV/feature ring (`22.5 MiB`), and a 1-slice VRAM recurrent backup (`63 MiB`, only allocated when `users > 1`). Total for 4 slots: **`0.59 GiB`** (~`150 MiB/slot`), deducted *before* sizing the expert bank so `--vram-reserve` is always respected.
- **Scheduling:** a dedicated scheduler thread round-robins turns across active slots (`AE_QUANTUM=4` decode launches per turn, `AE_PREFILL_CHUNK=512` tokens while other users decode). Idle slot assignment prefers the longest matching prefix so multi-turn conversations retain their cached prompts. Cancellations are isolated per user.
- **Aggregate logging:** while `>1` users are active, the server logs rolling throughput every 5s and a burst summary when idle:
  `slot        total: 4 users (peak 2 concurrent) | 109 tokens in 1.16s, 94.10 tokens per second`
  `/stats` also exposes `slots`, `active_slots`, `queued`, and `aggregate`.
- **Measured live (`2026-12-21`, RX 9060 XT, `--users 4 --ctx 8192 --vram-reserve 1.5 --ubatch 2048 --dflash2 --kv-type-k q8_0 --kv-type-v q4_0`):**
  - 2 simultaneous streams: **94.1 t/s** aggregate (109 tok in 1.16s, 17 interleaves).
  - 4 simultaneous streams: **69.1 t/s** aggregate (255 tok in 3.69s, 29 interleaves, 19.3–27.1 t/s per user).
  - Tip: use `--ubatch 1024` with `--users 4` to keep ~0.45 GiB more VRAM for hot experts.

### Legacy Vulkan (Strix Halo, Ryzen AI Max+ 395)
On unified-memory APUs with `--backend vulkan`, `--users N` starts `llama-server` with `-np N -c N×ctx` (each extra user costs ~`0.72 GiB` at `ctx 32k`). Measured on `GSQ-RCO IQ3_XXS`, MTP d2, math prompts, temp 0.7, 256-token replies (`2026-12-12`):

| Users | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| Total t/s | 92 | 115 | 133 | 166 | 193 |
| Per user t/s | 92 | ~58 | ~33 | ~21 | ~12 |

Patch 0002's multi-user switches (`LLAMA_AMPERE_SPEC_TOKENS=8`, `LLAMA_VK_MMV_ID_MAX_TOKENS=64`, `LLAMA_VK_MMV_SPLIT_COLS=16`, `LLAMA_VK_HC_MAX_NT=16`, `LLAMA_AMPERE_PREFILL_CHUNK=512`, `LLAMA_AMPERE_PREFILL_SHARE=0.5`) control batching and chunked prefill on Vulkan.

## CLI Options & Native Env Switches

Common `ampere run` flags:
- `--backend native|vulkan|cuda|hip|cpu` — default `native` (falls back to llama.cpp backends for non-Qwen4 models or other GPUs).
- `--ctx N` — context length per user slot (default `32768`; `16384` on ≤8 GiB cards).
- `--vram-reserve GiB` — VRAM left free for the desktop (default `2.5`; `0.5` on ≤8 GiB cards). Use `1.5` on a multi-monitor desktop running Electron/browser apps.
- `--users N` — concurrent conversations (default `1`; up to `16` on native).
- `--kv-type-k`, `--kv-type-v` (`f16|q8_0|q4_0`) — KV cache types (setting only one sets both). Mixed `K=q8_0 / V=q4_0` keeps most of `q8_0` quality at smaller VRAM.
- `--ubatch N` — prefill batch size (default `1024`; larger = faster long prompts, smaller expert bank).
- `--dflash2 [DRAFT_GGUF]` / `--dflash2-n-max N` — DFlash2 speculative decoding (native supports `1..3`, default `3`; legacy Vulkan/CUDA supports `1..7`).
- `--spec-ngram off|ngram-simple|ngram-mod|ngram-map-k` — prompt-lookup self-speculation (on by default in native when `--dflash2` is not used; combine with `--dflash2` for code edits).
- `--wide-verify N` — native: verify n-gram drafts of up to `N` tokens in one batched pass (default `16`; `0` = off).
- `--prompt-ckpts N` — native: prompt-cache checkpoints per conversation (~63 MiB RAM each, default `4`).
- `--learn` — native: record which experts your prompts use and save them at exit; later starts fill the VRAM expert bank by them.
- `--temp T`, `--top-k K`, `--top-p P` — default sampling (requests can override). `--temp 0` = greedy, which gets the most out of drafts.
- `--requant auto|off|q5_K|q4_K` — native load-time dense/lm_head requantization.
- `--effort off|low|high|xhigh` — default reasoning effort (`off` disables `<think>`).
- `--host ADDR` / `--port N` — default `0.0.0.0:8080`.

Native engine environment variables:

| Variable | Default | Effect |
|---|---|---|
| `AE_EXP_QUANT` | `hq3` | Routed expert compression (`hq3` = 3.25 bpw HQ3-LDLQ; `off` disables) |
| `AE_REQUANT` | `auto` | Dense + `lm_head` load-time requant (`auto` / `dense,output` / `off`) |
| `AE_DF_REQUANT` | `q5_K` | DFlash2 draft load-time requant (`q5_K` / `off`) |
| `AE_OV_CACHE` | `1` | Reuse idle batch buffers as an extra decode expert cache tier (`0` disables) |
| `AE_DF_CONF` | `0.3` | DFlash2 walk confidence cutoff |
| `AE_QUANTUM` | `4` | Decode launches per round-robin turn when `>1` users are active |
| `AE_PREFILL_CHUNK` | `512` | Prefill chunk size when `>1` users are active |
| `AE_DEADLINE_MS` | `2000` | Megakernel watchdog deadline before aborting a stalled launch |
| `AE_WIDE_VERIFY` | `16` | Wide verify width (set by `--wide-verify`) |
| `AE_WIDE_REPLAY` | `mega` | `batch` replays accepted wide-verify tokens with the batch path instead of the megakernel |
| `AE_LEARN` | unset | Same as `--learn` |
| `AE_ATTN_GROUP` | `1` | GQA-grouped batch attention (`0` = per-head kernel) |
| `AE_GDN_SPLIT` | `1` | Column-split DeltaNet recurrence in batched passes (`0` = old kernel) |
| `AE_TRACE`, `AE_LOOPT`, `AE_BPROF` | unset | Profiling: megakernel phase trace, batch-pass timing, synced per-phase batch profile |

Build-time switch (`AE_CFLAGS=... ./ampere.sh engine-build`): `-DAE_MATT_WMMA=0` restores the FMA decode-attention path everywhere, and `-DAE_MATT_MIN=N` moves the matrix-core threshold (default `1024` positions).

## Other Backends & Models (llama.cpp path)

### AMD APUs with unified memory (Strix Halo)
On APUs like the **Ryzen AI Max+ 395** (Radeon 8060S, `gfx1151`), unified mode loads all weights onto the iGPU (`-ngl 99`, no `-cmoe` or PCIe expert cache). `AMPERE_UNIFIED=1|0` overrides detection; `--no-unified` forces the dGPU plan.
- **Default plan (`2026-12-10`, GSQ-RCO IQ3_XXS, Vulkan, MTP d2, temp 0):** **82.8 t/s** (61.3 t/s without MTP), ~1,000 t/s prefill at 7.2k tokens.
- **Owner's context-copying run (`2026-12-11`, DFlash2 `n_max 3` + `ngram-mod`, `-ub 4096`, `ctx 262144`, `--ngram vram`, `--effort off`):** **167–196 t/s** decode (peaks 254–275 t/s) on tasks copying context (draft acceptance 0.80–0.86, mean draft length 15–21).

### NVIDIA (CUDA)
Tested on an **RTX 3050 6 GB** laptop (16 GB RAM, `GSQ-RCO IQ3_XXS`, `ctx 16384`):
- `2026-12-07` (6 chat prompts, temp 0.7): **21.0 t/s** with MTP d2 (18.2 t/s with DFlash2), VRAM peak 5.18 GiB.
- `2026-12-08` (temp 0, parallel expert copy enabled): **28.4 t/s** warmed (+13% vs 25.2 t/s).

```bash
sudo pacman -S cuda
./ampere.sh run /path/to/model-00001-of-00002.gguf    # auto-selects --backend cuda
```

Cards ≤8 GiB automatically default to `--vram-reserve 0.5`, `--ctx 16384`, and `-ub 512`.

### Other supported models (Vulkan)
- **Qwen3.5-0.8B** (`./ampere.sh run ~/models/Qwen3.5-0.8B-Q4_K_M --users 4 --ctx 65536`): ~**330 t/s** single-user on RX 9060 XT; 4×64k users fit in ~2.6 GiB VRAM (`2026-12-20`).
- **Muse-Glimmer-1.5-30B** (dense, `./ampere.sh run ~/models/Muse-Glimmer-1.5-30B-UD-Q4_K_XL --dflash2`): **15.1 t/s** with DFlash2 `n_max 4` on RX 9060 XT (10.2 t/s without draft, `2026-12-19`).

### DFlash2 & Offline Re-quantizing
```bash
./ampere.sh dflash2                                            # download + convert Qwen4 DFlash2 draft to ~/models-ampere
./ampere.sh imatrix ~/models/model-00001-of-00002.gguf         # generate importance matrix (~25 min on GPU)
./ampere.sh quantize ~/models/model-00001-of-00002.gguf        # dense + lm_head -> q4_K into ~/models-ampere (never edits originals)
./ampere.sh ppl ~/models-ampere/<new>-00001-of-00002.gguf      # compare perplexity against original
```

Legacy llama.cpp-only flags: `--ngram vram|ram|ssd`, `--experts vram|ram|ssd`, `--force-ngram`, `--force-experts`, `--mtp-depth N`, `--no-mtp`, `--no-gpu-mode`, `--moe-cache-cpu-share [F]`.

## Repository Layout

| Path | What |
|---|---|
| [`engine/`](engine/) | Native RDNA4 HIP engine (`mega.hip`, `batch.hip`, `engine.hip`, `hostquant.hpp`) |
| [`ampere/native/`](ampere/native/) | Native engine Python bindings, tokenizer, sampler, scheduler, OpenAI-compatible HTTP server + web UI |
| `ampere/` | Control plane: hardware detection, model profiles, memory planner, CLI, benchmarks |
| `profiles/` | Model profiles (`qwen4_35b_a3b`, `muse_glimmer_30b`, `qwen35_0_8b`, `nemochonk_95b_a7b`, `generic`) |
| [`patches/`](patches/) | llama.cpp patch series (see [patches/README.md](patches/README.md)) |
| `ampere.sh` | Single entry point: build, sync, run, plan, test, bench, quantize, dflash2, imatrix, ppl |
| [`docs/`](docs/) | Status log ([STATUS.md](docs/STATUS.md)), architecture, research, ADRs |
| `tools/`, `tests/` | Helper scripts, benchmarks, and unit tests |

## Operational Notes
- **Desktop VRAM reserve:** if a running desktop (multi-monitor, browsers, Discord/Electron) pushes total VRAM near 16 GiB, Linux `amdgpu` TTM evicts allocations to GTT and decode drops sharply. Raising `--vram-reserve 1.5` prevents thrashing (and HQ3-LDLQ leaves plenty of room for experts).
- **Network access:** `ampere run` listens on `0.0.0.0:8080` with no API key by default; pass `--host 127.0.0.1` to restrict to localhost.
- **Legacy Vulkan GPU mode:** pins ~11 GiB of system RAM in amdgpu GTT (the planner checks GTT/RAM margins and falls back safely if too small).
