# AMPERE

AMPERE is a local inference engine for large MoE models, tuned for **Qwen4-35B-A3B** on a 16 GB AMD **RX 9060 XT**.

It has two execution paths:
- **Native HIP engine (`--backend native`, default on an AMD dGPU for Qwen4-35B-A3B and NemoChonk):** custom ground-up RDNA4 megakernel in [`engine/`](engine/) with an OpenAI-compatible Python server in [`ampere/native/`](ampere/native/). No llama.cpp at runtime. NemoChonk-Nano-95B-A7B has its own native engine too ([ADR-0013](docs/decisions/ADR-0013-native-nemochonk-engine.md)).
- **Patched llama.cpp backends (`--backend vulkan|cuda|hip|cpu`):** GPU-resident expert cache on AMD Vulkan, unified-memory mode on AMD APUs (Strix Halo), and CUDA on NVIDIA GPUs, plus support for other models.

## Headline Performance (RX 9060 XT, 16 GB)

### Native HIP engine (`UD-IQ4_XS`, single user)

Owner-reported live multi-turn server run (`2026-12-21`, `--ubatch 4096 --vram-reserve 1.3 --ctx 8192 --dflash2 --dflash2-n-max 7 --kv-type-k q8_0 --kv-type-v q4_0 --spec-ngram ngram-mod --temp 0 --wide-verify 16 --learn --effort off`):

| Live server turn (~2.2–2.5k generated tokens) | Before (`n_max=3` cap, old wide-verify) | After (`decode8` + `TreeWY/DDTree` + `wmma_q8` + `SamDraft` + `QSA`) |
|---|---|---|
| Initial long code generation (2.2–2.4k tok) | 203.1 t/s (`n_past` 374 → 2821) | **210.8 t/s** (`n_past` 446 → 2684; 214.9 t/s steady) |
| Follow-up edit/continuation (2.2–2.5k tok, >2.7k ctx) | 210.8 t/s (`15 tok` wide = 55.4 ms) | **323.1 t/s** (**+53%**, 328.6 t/s steady; `15 tok` wide = **33.0 ms**, 88.1% accept) |

Earlier owner-reported live speeds at `--dflash2-n-max 3 --vram-reserve 1.5` (`2026-12-21`): German prose **110 t/s**, normal chat **126 t/s**, code **181 t/s**.

Agent-measured benchmark suite (`2026-12-21`, `--ctx 65536 --ubatch 4096 --vram-reserve 1.2 --kv-type-k q8_0 --kv-type-v q4_0 --spec-ngram ngram-mod --temp 0 --wide-verify 32`, desktop load ±3%):

| Workload | Short context | ~10.5–10.9k context |
|---|---|---|
| Greenfield Code (`--dflash2-n-max 7`, lossless) | **201.8 t/s** (`AL = 4.65`) | **180.4–181.0 t/s** (`AL = 5.13–5.47`) |
| Prose (`--dflash2-n-max 3` / `7` DDTree) | **148.3 t/s** / 139.5 t/s | **133.7 t/s** |
| Code edit (copies the prompt, 100% byte-identical) | **493.0 cold / 578.3 t/s warm** (was 300) | **389.3 cold / 430.0 t/s warm** (was 265–279) |

Additional agent-measured native numbers (RX 9060 XT, `UD-IQ4_XS`):
- **QSA Lightning Indexer @ 16.6k context (`AE_QSA=1` vs `0`):** `wide24` **52.8 → 40.5 ms (−12.3 ms)**, `decode<4>` **18.3 → 16.5 ms**, `verify_tree` **22.9 → 21.8 ms**, `KL = 0.00024–0.00075`, 4/4 top-1 match (standalone `qsa_test`: **21.8×** attention speedup at 63k ctx).
- **Opt-in SERE + MoE-Spec (`AE_SERE_COLD=1 AE_MOE_BUDGET=16`, exact anchor):** lifts short-ctx Tree code `182.1 → 193.3 t/s`, warm edit **503.4 t/s**, `decode8` `24.2 → 20.1–21.2 ms` (`med_kl = 0.012`).
- **Prefill:** ~1,700–1,800 t/s with `ubatch 4096` (two users, 5–6k-token prompts, ctx 16384, `2026-12-21`, [ADR-0008](docs/decisions/ADR-0008-prompt-throughput.md)); ~920–1,170 t/s in earlier runs with `ubatch 2048–4096`.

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
- **Persistent RDNA4 megakernels** (`engine/src/mega.hip` for 1–4 tokens, `engine/src/mega8.hip` `decode8` for 5–8 tokens): one launch per decode/verify step, zero per-op dispatch overhead, automatic block step-down retry on desktop GPU co-residency bursts.
- **DFlash2 Block-8 + `DDTree` + `TreeWY`** (`--dflash2-n-max 7`): `draft_kernel8` drafts up to 7 tokens/step with exact Viterbi DP or best-first Diffusion Draft Trees (`DDTree`), verified in one `decode8` launch via exact division-free **TreeWY** Gated DeltaNet recurrence and ancestor-mask WMMA attention (`0.57 ms` `accept_tree` compaction).
- **HQ3-LDLQ routed experts** (`AE_EXP_QUANT=hq3`, default): orthonormal `H32` Walsh–Hadamard rotation + 3-bit Lloyd–Max + per-expert imatrix LDLQ (3.25 bpw), shrinking routed experts from `16.25` → `12.19 GiB` (cached in `~/.cache/ampere`).
- **Load-time requantization** (lossy, cached in `~/.cache/ampere`): dense projections + `lm_head` to `Q4_K` (`AE_REQUANT=auto`), DFlash2 draft to `Q5_K` (`AE_DF_REQUANT=q5_K`).
- **Overlay expert cache** (`AE_OV_CACHE=1`): reuses idle prefill batch buffers during decode to hold extra hot experts with zero D2H eviction cost.
- **Fast wide verify + SAM-Decoding + zero-replay rollback** (`--wide-verify 32`, default): online $O(1)$ Suffix Automaton (`SamDraft`) drafts up to 31 verbatim tokens verified in one batched pass using hybrid `dot4` + `v_wmma_i32_16x16x16_iu8` MoE GEMMs (`wmma_q8.hpp`) and `0.5–0.9 ms` zero-replay GDN/PLE rollback (`AE_WIDE_REPLAY=fast`), pushing code edits to **323–578 t/s** ([ADR-0005](docs/decisions/ADR-0005-wide-verify-and-prompt-checkpoints.md)).
- **QSA Lightning Indexer** (`AE_QSA=1`, default): loads Qwen4's trained `indexer` weights (`kpool=4`, zero-LDS WMMA ReLU scorer + 2-stage radix top-512 pools = 2,048 KV positions) above 2,048 tokens so long coding contexts stay fast without scanning the full KV cache.
- **Prompt checkpoint pool** (`--prompt-ckpts 4`, default): recurrent-state snapshots per conversation, so an edited message or a shared system prompt reuses the cached prefix instead of re-prefilling.
- **Matrix-core decode attention** (`v_wmma_f32_16x16x16_f16`): from 1,024 cached positions the megakernel's attention runs on the WMMA units ([ADR-0006](docs/decisions/ADR-0006-decode-attention-on-matrix-cores.md)).
- **Opt-in SERE + MoE-Spec** (`AE_SERE_COLD=1|2`, `AE_MOE_BUDGET=B`, off by default): functional expert sketching reroutes cold PCIe misses and caps unique routed experts per layer during `decode8`.
- **Overlapped DFlash2 drafting & adaptive expert cache:** deferred cache bookkeeping and anchor PLE gather overlap with `draft_kernel`; hot experts live in VRAM and cold misses promote between steps.

### NemoChonk-Nano-95B-A7B (native engine)

49.7 GiB, more than VRAM and RAM together: the experts used most stay in VRAM and pinned RAM, the rest is read from the model file.

```bash
./ampere.sh run /path/to/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
  --ubatch 4096 --vram-reserve 1.2 --ctx 131072 --temp 0 --experts-per-token 8
```

Measured `2026-12-22` with `--experts-per-token 8`: answers 23 to 37 t/s (llama.cpp Vulkan 5 to 6), a 5k-token prompt at 357 t/s (Vulkan 115). The first start converts the dense weights
(about 26 s, 2.7 GB in `~/.cache/ampere`). 8 instead of the model's 10 experts is lossy; quality numbers are in [ADR-0013](docs/decisions/ADR-0013-native-nemochonk-engine.md).

## Quick Start

```bash
# Once: build the native HIP engine and download/convert the Qwen4 DFlash2 draft (~0.8 GB)
./ampere.sh engine-build
./ampere.sh dflash2
./ampere.sh vision      # optional: image input (~0.9 GB, runs on the CPU, no VRAM)

# Single-user recommended run (native HIP engine)
./ampere.sh run /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --ubatch 2048 --vram-reserve 1.5 --ctx 8192 \
  --dflash2 --kv-type-k q8_0 --kv-type-v q4_0

# Fastest for coding / editing (Block-8 DFlash2 + DDTree + SAM + wide verify 32 + QSA)
./ampere.sh run /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --ubatch 4096 --vram-reserve 1.3 --ctx 65536 \
  --dflash2 --dflash2-n-max 7 --kv-type-k q8_0 --kv-type-v q4_0 \
  --spec-ngram ngram-mod --temp 0 --wide-verify 32 --learn --effort off

# Multi-user run (4 concurrent slots, ~0.59 GiB extra VRAM at ctx 8192)
./ampere.sh run /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --users 4 --ubatch 1024 --vram-reserve 1.5 --ctx 8192 \
  --dflash2 --kv-type-k q8_0 --kv-type-v q4_0
```

Open `http://localhost:8080` on this PC (or `http://<LAN-IP>:8080` from your local network; pass `--host 127.0.0.1` for localhost only).

Useful commands:
```bash
./ampere.sh plan [model.gguf] [options]   # print planned settings without starting
./ampere.sh test                          # run unit tests
./ampere.sh help                          # list all commands
```

Requirements: Python 3.10+, ROCm (`rocm-hip-sdk`) for the native HIP engine; Vulkan headers + `shaderc` for legacy Vulkan; CUDA toolkit for legacy NVIDIA. Model files are not included.

## Images

After `./ampere.sh vision`, Qwen4-35B-A3B accepts pictures (JPEG, PNG, BMP, GIF):
- **Web UI:** the Image button, paste, or drag & drop.
- **API:** the usual OpenAI format, with the picture inside the request: `{"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}`. Links to pictures are refused.
- **Terminal:** `python3 -m ampere.native chat MODEL.gguf "question" --mmproj VISION.gguf --image FILE`.

A new picture takes about 2 s (960x640) to 4 s (1 megapixel and more) on the CPU before the answer starts. Follow-up questions reuse it. Works on the native engine and
on Vulkan. The native engine's default compression sometimes makes the model "read" text that is not in the picture; `AE_EXP_QUANT=off` avoided this in our test, but keeps fewer
experts in VRAM ([ADR-0011](docs/decisions/ADR-0011-image-input.md)).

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
- `--backend native|vulkan|cuda|hip|cpu` — default by GPU and model: `native` on an AMD dGPU for models it runs (Qwen4-35B-A3B, NemoChonk), `cuda` on NVIDIA, `vulkan` on an AMD APU or for models the native engine does not run. Options that model or backend cannot use are named and left out.
- `--ctx N` — context length per user slot (default `32768`; `16384` on ≤8 GiB cards).
- `--vram-reserve GiB` — VRAM left free for the desktop (default `2.5`; `0.5` on ≤8 GiB cards). Use `1.5` on a multi-monitor desktop running Electron/browser apps.
- `--users N` — concurrent conversations (default `1`; up to `16` on native).
- `--kv-type-k`, `--kv-type-v` (`f16|q8_0|q4_0`) — KV cache types (setting only one sets both). Mixed `K=q8_0 / V=q4_0` keeps most of `q8_0` quality at smaller VRAM.
- `--ubatch N` — prefill batch size (default `1024`; larger = faster long prompts, smaller expert bank).
- `--experts-per-token N` — MoE models: run the best `N` experts per token, `1` to `16` (default: the model's own number, `8` for Qwen4, `10` for NemoChonk). More = slower for little gain: Qwen4 with `10` / `12` / `16` answers 5 / 11 / 20% slower on the native engine, perplexity -3.0 / -2.9 / -0.4% ([ADR-0010](docs/decisions/ADR-0010-more-experts-per-token.md)). Fewer = faster, lossy. Qwen4 with `7` / `6` / `5` / `4`: perplexity +0.5 / +1.5 / +4 / +10%, answers +1 / +4.5 / +7 / +8% faster on the native engine (prompts +5 / +8 / +11 / +15%), +5 / +9 / +14 / +20% on llama.cpp. NemoChonk with `6`: 10–11 t/s instead of 2–7, quality not measured ([ADR-0009](docs/decisions/ADR-0009-experts-per-token.md)).
- `--dflash2 [DRAFT_GGUF]` / `--dflash2-n-max N` — DFlash2 speculative decoding (native supports `1..7`, default `7`; `4..7` automatically activates `decode8` + `DDTree` + `TreeWY`). `3` is 1–2% faster on prose and slower on code.
- `--spec-ngram off|ngram-simple|ngram-mod|ngram-map-k` — prompt-lookup self-speculation (uses online $O(1)$ `SamDraft` suffix automaton in native; combine with `--dflash2` for code edits).
- `--wide-verify N` — native: verify n-gram/SAM drafts of up to `N` tokens in one batched pass (default `32`; `0` = off; NemoChonk: default `8`, at most `16`).
- `--loop-guard on|off` — native: when an agent sends the same reply again and gets the same result, the server adds a short note to the last message so the model tries something else (default `on`; the log says when it happens).
- `--mmproj auto|off|FILE` — image input: `auto` (default) uses the vision file from `./ampere.sh vision` if it is there.
- `--image-max-tokens N` — largest size of a picture in tokens (default `1024`, about 1 megapixel); larger pictures are scaled down.
- `--prompt-ckpts N` — native: prompt-cache checkpoints per conversation (~63 MiB RAM each, default `4`).
- `--learn` — native: record which experts your prompts use and save them at exit; later starts fill the VRAM expert bank by them.
- `--temp T`, `--top-k K`, `--top-p P` — default sampling (requests can override). `--temp 0` = greedy, which gets the most out of drafts.
- `--requant auto|off|q5_K|q4_K` — native load-time dense/lm_head requantization. NemoChonk: `auto` = `q5_K` (KL 0.011 from the file's weights, `off` 0.002).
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
| `AE_PP_STREAM` | `896` | Prompt batches from this many tokens copy RAM experts into VRAM ahead of their layer ([ADR-0008](docs/decisions/ADR-0008-prompt-throughput.md); `0` = read them over PCIe) |
| `AE_DEADLINE_MS` | `2000` | Megakernel watchdog deadline before aborting a stalled launch |
| `AE_WIDE_VERIFY` | `32` | Wide verify width (set by `--wide-verify`, up to `32`) |
| `AE_WIDE_REPLAY` | `fast` | Partial-accept rollback: `fast` (0.5–0.9 ms zero-replay GDN/PLE advance), `mega`, or `batch` |
| `AE_WIDE_Q8` | `1` | Hybrid `dot4` + `iu8` WMMA MoE GEMM in wide verify (`0` = fp32 tile fallback) |
| `AE_MEGA8` | `1` | Persistent 5–8 token megakernel `decode8` (`0` = disable, `force` = also use for 1–4 tok) |
| `AE_DDTREE` | `1` | Best-first Diffusion Draft Trees + TreeWY verification when `n_max >= 4` (`0` = linear Viterbi) |
| `AE_DF_CALIB` | `1` | Self-adjusting calibration of the draft-tree probabilities ([ADR-0007](docs/decisions/ADR-0007-draft-policy-and-host-path.md); `0` = raw) |
| `AE_QSA` | `1` | Native Qwen4 QSA Lightning Indexer (top-2048 sparse attention above 2k ctx; `0` = dense) |
| `AE_SERE_COLD` | `0` | Opt-in SERE cold-expert rerouting in `decode8` (`1`: draft tokens only / exact anchor; `2`: all tokens) |
| `AE_MOE_BUDGET` | `0` | Opt-in MoE-Spec unique expert cap/layer in `decode8` (e.g. `16`, keeps anchor token 0 exact) |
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
| [`engine/`](engine/) | Native RDNA4 HIP engine (`mega.hip`, `mega8.hip`, `batch.hip`, `wmma_q8.hpp`, `mattn.hpp`, `engine.hip`, `hostquant.hpp`); NemoChonk: `nemo.hip`, `nemo_kernels.hip` |
| [`ampere/native/`](ampere/native/) | Native engine Python bindings, tokenizer, sampler, scheduler, OpenAI-compatible HTTP server + web UI |
| `ampere/` | Control plane: hardware detection, model profiles, memory planner, CLI, benchmarks |
| `profiles/` | Model profiles (`qwen4_35b_a3b`, `muse_glimmer_30b`, `qwen35_0_8b`, `nemochonk_95b_a7b`, `generic`) |
| [`patches/`](patches/) | llama.cpp patch series (see [patches/README.md](patches/README.md)) |
| `ampere.sh` | Single entry point: build, sync, run, plan, test, bench, quantize, dflash2, imatrix, ppl |
| [`docs/`](docs/) | Engine overview & roadmap ([ENGINE_OVERVIEW.md](docs/ENGINE_OVERVIEW.md)), status log ([STATUS.md](docs/STATUS.md)), architecture, research, ADRs |
| `tools/`, `tests/` | Helper scripts, benchmarks, and unit tests |

## Operational Notes
- **Desktop VRAM reserve:** if a running desktop (multi-monitor, browsers, Discord/Electron) pushes total VRAM near 16 GiB, Linux `amdgpu` TTM evicts allocations to GTT and decode drops sharply. Raising `--vram-reserve 1.5` prevents thrashing (and HQ3-LDLQ leaves plenty of room for experts).
- **Network access:** `ampere run` listens on `0.0.0.0:8080` with no API key by default; pass `--host 127.0.0.1` to restrict to localhost.
- **Legacy Vulkan GPU mode:** pins ~11 GiB of system RAM in amdgpu GTT (the planner checks GTT/RAM margins and falls back safely if too small).
