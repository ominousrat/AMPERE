# AMPERE

AMPERE is a local inference engine for large MoE models on AMD and NVIDIA GPUs. It is built on [llama.cpp](https://github.com/ggml-org/llama.cpp) (Vulkan or HIP on AMD, CUDA on NVIDIA) plus a patch series. Model profile #1 is **Qwen4-35B-A3B** (UD-Q4_K_M, 32.8 GiB) running on a 16 GB RX 9060 XT.

The main idea, on AMD with Vulkan, is a **GPU-resident expert cache** (NVIDIA uses llama.cpp's expert cache, see [NVIDIA](#nvidia-cuda)):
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
at +1.5% perplexity. In real chat use the owner reports 90–95 t/s with that file (not re-measured).

Greedy output is byte-identical to upstream's expert cache. Full measurements are in [docs/research/bench-phase2-baseline.md](docs/research/bench-phase2-baseline.md).

AMPERE can also serve **several users at once** (`--users N`). On a Ryzen AI Max+ 395, 16 users get 193 t/s in total, against 92 t/s for one user;
see [Several users at once](#several-users-at-once).

## NVIDIA (CUDA)

AMPERE also runs on NVIDIA cards. It was tested on one laptop: **RTX 3050 6 GB**, 16 GB RAM, Ryzen 5 7235HS, with Qwen4-35B-A3B [GSQ-RCO IQ3_XXS](https://huggingface.co/alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF).

| CUDA, ctx 16384, 6 chat prompts, temp 0.7 | Decode | Draft acceptance | VRAM peak |
|---|---|---|---|
| MTP depth 2 (default) | 21.0 t/s | 0.54 | 5.18 GiB |
| DFlash2 (`--dflash2`) | 18.2 t/s | 0.37 | 5.10 GiB |

These were measured on 2026-12-07, before the two laptop optimizations below. Speed varies a lot between prompts (7–30 t/s). A 7.3k-token prompt with DFlash2 processed at 148 t/s on the first pass and 345 t/s on the second. These numbers are not comparable with the AMD ones above: the card, model file and settings all differ.

Two changes in patch 0002 target this setup (measured 2026-12-08, temp 0, so not comparable with the table):

- **Parallel expert copy:** missed experts are copied to pinned staging memory on 4 threads. Warmed-up decode went from 25.2 to 28.4 t/s (+13%, mean of 3 runs each). `LLAMA_MOE_CACHE_COPY_THREADS=1` turns it off.
- **Own CUDA kernel for short Q8_0 matvecs** (up to 512 columns): those operations are up to 1.55× faster, but the whole model gains only an estimated 1–2%. Its output is not bit-identical to ggml's kernel. `GGML_CUDA_Q8_FAST=0` turns it off.

- **Optional re-quantized file:** `./ampere.sh imatrix` then `./ampere.sh quantize` on the laptop model (dense weights and lm_head to q4_K) gave +1.5% perplexity and a plausible +5–15% decode speed (the expert cache grows by about 256 MiB; a noisy measurement). Without an imatrix the loss was +3.7%. See STATUS.

Details and the other things tried (Vulkan, GPU mode, CPU miss share) are in [docs/STATUS.md](docs/STATUS.md).

```bash
sudo pacman -S cuda                                   # once
./ampere.sh run /path/to/model-00001-of-00002.gguf    # picks CUDA on an NVIDIA-only machine; or pass --backend cuda
```

- On cards up to 8 GiB the defaults change: 0.5 GiB VRAM reserve (instead of 2.5), context 16384, `-ub` at most 512.
- The GPU-resident expert cache (patch 0002's GPU mode) is Vulkan-only and tested only on AMD. CUDA uses llama.cpp's expert cache.
- A second shard published under its own name (`*ngram*.gguf`) is linked under the expected split name in `~/models-ampere`. The originals are not touched.
- `bench`, `quantize`, `imatrix` and `ppl` also use the CUDA build on NVIDIA.

## AMD APUs with unified memory (Strix Halo)

On an AMD APU such as the Ryzen AI Max+ 395 (Radeon 8060S, gfx1151), the iGPU and the CPU share one pool of RAM. AMPERE's expert
cache exists to work around PCIe, and an APU has no PCIe link to work around. So in **unified mode** every weight goes on the iGPU: `-ngl 99`,
with no `-cmoe`, no expert cache, no GPU-mode pinning and no PCIe split. Only `token_embd` and the n-gram table stay on the host, as in llama.cpp.

- **Detection:** an AMD card whose graphics IP (amdgpu `ip_discovery`, or the PCI ID as a fallback) is a known APU. A dGPU always wins over an
  APU, and an NVIDIA GPU wins over an AMD APU. `AMPERE_UNIFIED=1|0` overrides the classification. `--no-unified` keeps the dGPU plan on an APU.
- **Budget:** the BIOS carve-out (sysfs "VRAM", not part of MemTotal) is used first, the rest from GTT. GTT is a cap on how much system RAM
  the GPU may map, not extra memory: the GTT share, the host-side weights, the 2.5 GiB reserve and 4 GiB for the OS must all fit in MemAvailable.
  `ampere plan` prints the split, and warns if the model does not fit (raise `amdgpu.gttsize`/`ttm.pages_limit` or the carve-out, or lower `--ctx`).
- **Defaults:** as on the 9060 XT (ctx 32768, `-ub` 1024, MTP depth 2, Vulkan), not the small-card ones, even with a 512 MB carve-out.
- **Measured on a Ryzen AI Max+ 395 (2026-12-10)**, GSQ-RCO IQ3_XXS model, Vulkan (RADV), default plan, temp 0, 3 rounds alternating:
  **82.8 t/s** with MTP d2 (78.6 before the gfx1151 kernels below, +5.3%), 61.3 t/s without MTP (58.1, +5.5%). Prefill about 1000 t/s
  at 7.2k tokens (unchanged). `tools/bench/unified_vs_plain.sh` compares against unpatched llama.cpp at the same pin (not run yet).
- **Owner's run, with DFlash2 and n-gram drafts (2026-12-11):** **167–196 t/s decode**, with 3-second peaks of 254–275 t/s. Same machine and model:
  `./ampere.sh run --ubatch 4096 --no-mtp --dflash2 --dflash2-n-max 3 --ngram vram --effort off --spec-ngram ngram-mod --ctx 262144`

  | Request | Prompt | Decode | Draft acceptance |
  |---|---|---|---|
  | 1st | 10,258 tokens at 1,093 t/s | 3,169 tokens at **167.4 t/s** | 0.80 (mean draft length 15.3) |
  | 2nd | 13,426 tokens reused from the cache, 3,025 new at 1,002 t/s | 3,342 tokens at **195.7 t/s** | 0.86 (mean draft length 21.2) |

  Reading these numbers:
  - **The output copies its context.** Drafts this long come from `ngram-mod` matching text that is already in the context, as in code edits
    and agent loops. On ordinary chat, expect the 82.8 t/s above.
  - **Single session.** It was not run through `./ampere.sh bench`, and it does not change the defaults.
  - **Long context:** the 262k context fits in unified memory (30.9 GiB on the iGPU).
- **gfx1151 kernels** (patch 0002, Vulkan; on by default on RDNA3-class AMD iGPUs): a per-shape mat-vec table (large workgroups for bf16 and for
  q5_K/q6_K with k ≥ 4096, 2 rows per workgroup for the iq3_s/iq4_xs expert mat-vecs) and two fusions that remove 160 of about 2250 dispatches per
  token: the hyper-connection `MUL_MAT → SCALE` (scale in the mat-vec epilogue) and `SIGMOID → SCALE → DSV4_HC_POST` (one kernel). The fusions give
  byte-identical output; the table changes the summation order (decode perplexity 8.498 vs 8.475 ± 0.50). `LLAMA_VK_NO_IGPU_TUNING=1` and
  `LLAMA_VK_NO_AMPERE_FUSION=1` turn them off; `LLAMA_VK_DMMV_{WG,SG,RM_STDQ,RM_KQ,RM_IQ,RM_IQ_ID,LARGE_M}` override the table for sweeps.

## Setup

Everything goes through one script, `ampere.sh`:

```bash
./ampere.sh                      # checks deps, fetches + patches llama.cpp, builds, starts the server (model from ~/models or ~/Documents/model/*/)
./ampere.sh run /path/to/model-00001-of-00002.gguf --ctx 16384     # then open http://localhost:8080 (or http://<this-PC-IP>:8080 from another device; --host 127.0.0.1 = this PC only)
./ampere.sh plan                 # show settings and command only
./ampere.sh help                 # all commands: run plan build sync save test bench quantize dflash2 imatrix ppl clean
```

llama.cpp edits are saved into `patches/` automatically before each build (or with `./ampere.sh save`). After a `git pull` that changed the patch, the next run re-applies it.

Requirements: Python 3.10 or newer, plus Vulkan headers, SPIR-V headers and shaderc on AMD (RADV is fine) or CUDA on NVIDIA. The AMD setup above needs about 32 GB of RAM; the NVIDIA laptop ran a smaller quant in 16 GB. Model files are not included.

`ampere run` options:
- `--backend vulkan|cuda|hip|cpu` picks the build (default: CUDA on NVIDIA, else Vulkan).
- `--ctx N` sets the context length.
- `--kv-type-k` and `--kv-type-v` (`f16|q8_0|q4_0`, default `q8_0`) set the K and V cache types. Give only one and it sets both. `f16` doubles the KV memory, `q4_0` halves it at some quality cost; the planner sizes VRAM for the chosen types. To save memory, quantize V before K: `--kv-type-k q8_0 --kv-type-v q4_0` keeps most of q8_0's quality, because K errors are amplified by the softmax and V errors average out. Only the attention layers have a KV cache; the recurrent state of linear-attention layers is not affected.
- `--users N` (default 1) serves N conversations at once, each with its own `--ctx` of context. Each extra user costs about 0.72 GiB at ctx 32k.
  See [Several users at once](#several-users-at-once).
- `--mtp-depth N` (1–8) or `--no-mtp` controls MTP.
- `--dflash2` uses DFlash2 block drafts instead of MTP (see below). `--dflash2-n-max N` (1–7, default 4) sets the draft length.
- `--spec-ngram off|ngram-simple|ngram-mod|ngram-map-k` sets n-gram self-speculation (profile default `ngram-simple`). Each step tries the n-gram drafter first and falls back to MTP when nothing matches. This helps when the reply repeats the prompt, as in code edits, refactors or quoting a document: on IQ4_XS code edits `ngram-simple` gave 96.9 t/s and `ngram-mod` 92.5, against 84.2 with MTP alone. On ordinary chat `ngram-simple` is neutral (68.0 vs 68.2, same output) and `ngram-mod` is 2% slower.
- `--ubatch N` sets the prompt-processing batch (default 1024, 512 on cards up to 8 GiB). Prompt speed on a 7.3k-token prompt: 568 / 723 / 928 t/s at 512 / 1024 / 2048; the extra VRAM comes out of the expert cache.
- `--ngram vram|ram|ssd` and `--experts vram|ram|ssd` choose where the n-gram table (10.7 GiB) and the routed experts live (default `auto`:
  n-gram `ssd`; experts `vram` on an APU, `ram` + VRAM expert cache on a dGPU):
  - `vram`: in GPU memory (on an APU: GPU-mapped RAM). The n-gram table goes there with `-ot`; on Vulkan it is split into ≤ 4000 MiB row chunks,
    because RADV binds at most 4 GiB per buffer. Experts: no `-cmoe`. An explicit `vram` that does not fit is refused unless forced.
  - `ram`: resident in system RAM. n-gram: `--lazy-mode off`. Experts: `-cmoe` (computed on the CPU on an APU; on a dGPU the VRAM cache and GPU mode stay).
  - `ssd`: left in the model file and read on demand through the page cache. n-gram: `--lazy-mode on`. Experts: `-cmoe` without GPU-mode pinning.
  - `--force-ngram` / `--force-experts` make it strict: `vram` loads even when the planner says it does not fit, and drops the file's page-cache
    copy; `ram` faults the pages in at load and mlocks them (pinning needs a memlock limit above the size, else they are only faulted in);
    `ssd` drops the pages from the page cache at load and reads them with random access, so they really come from disk (the kernel may cache them
    again later).
  - Strix Halo, MTP d2, 128 tokens: n-gram vram 83.1 / ram (forced) 82.4 / ssd (forced) 76.3 t/s; experts in RAM or SSD about 31 t/s (CPU-computed).
- `--no-gpu-mode` switches to upstream's dynamic cache.
- `--moe-cache-cpu-share [F]` computes this share (0–1, 0.5 if no value) of expert-cache misses on the CPU. It was slower in every test so far.
- `--port N` sets the server port (default 8080).
- `--effort off|low|high|xhigh` sets the thinking effort (`off` turns reasoning off; any other value is also passed as the server's default `reasoning_effort` template argument).
- `--vram-reserve GiB` sets the VRAM left free for the desktop (default 2.5, 0.5 on cards up to 8 GiB).

Use `plan` instead of `run` to print the command without starting it.

## Several users at once

```bash
./ampere.sh run --users 4          # 4 conversations at once, each with the full --ctx (default 32768)
```

- **How it works:** `--users N` starts llama-server with N slots (`-np N -c N×ctx`). Each slot has its own context and model state, so a user's
  next turn still reuses their cached conversation. More requests than slots wait in a queue.
- **Memory:** each extra user costs about 0.72 GiB at ctx 32k (KV cache and recurrent state). The planner counts it. On a dGPU it comes out of
  the expert cache, so a single user gets a little slower.
- **Speed** (Ryzen AI Max+ 395, GSQ-RCO IQ3_XXS, MTP d2, math prompts, temp 0.7, 256-token replies, one run each):

  | Users | 1 | 2 | 4 | 8 | 16 |
  |---|---|---|---|---|---|
  | Total t/s | 92 | 115 | 133 | 166 | 193 |
  | Per user t/s | 92 | about 58 | about 33 | about 21 | about 12 |

  Only math was re-measured with the newest kernels; in the earlier per-task runs, prose and code were within about 10% of math. Long
  prompts are limited by prompt processing (about 750–800 t/s in total, whatever the number of users).
- **Long prompts no longer stall the others:** while any user is generating, other users' prompts are processed in 512-token pieces that get
  half of the GPU time. With 4 users, half of them sending 6k-token prompts, chat replies ran at 37 t/s instead of 13; the long prompts waited
  about 50% longer.
- **Watching it:** the server log prints `total (all slots): … tg = … t/s, tg_3s = … t/s` every 3 s while busy, and a `busy period done … t/s`
  summary when all users are idle.
- **Measuring it:** `./ampere.sh bench --users N --prompts prose|code|math|edit|long|mixed`. `agg_ts` is the total for all users, `latency_s`
  the mean time per request, and `mixed` reports chat and long-prompt requests separately.

What makes several users fast (all in patch 0002; each has an environment switch, and the upstream value turns it off):

| Setting | Default | Upstream | What it does |
|---|---|---|---|
| `LLAMA_AMPERE_SPEC_TOKENS` | 8 | 0 | With 3–4 users generating, MTP drafts 1 token instead of 2, so a step stays within 8 tokens (4 users: 99 → 133 t/s) |
| `LLAMA_VK_MMV_ID_MAX_TOKENS` | 64 | 8 | Expert matmuls use the per-token kernel up to 64 tokens (8 users: 133 → 166, 16 users: 161 → 193) |
| `LLAMA_VK_MMV_SPLIT_COLS` | 16 | 8 | Small dense matmuls with 9–16 tokens run as mat-vecs of at most 8 tokens each |
| `LLAMA_VK_HC_MAX_NT` | 16 | 8 | The fused hyper-connection kernel handles up to 16 tokens |
| `LLAMA_AMPERE_PREFILL_CHUNK` | 512 | 0 | Prompt piece size while others generate |
| `LLAMA_AMPERE_PREFILL_SHARE` | 0.5 | – | GPU-time share of those pieces; raise it to favour long prompts |

Limits:
- Measured on the Strix Halo only. The Vulkan kernel settings are not tried on the 9060 XT, and CUDA gets none of them.
- On CUDA, MTP with several users hits open upstream bugs (#30368, #33673). Use `--no-mtp` there if output breaks.
- DFlash2 has no equivalent of the MTP depth cap; with 3–4 users MTP is 20–50% faster.

## DFlash2 speculative decoding

DFlash2 is a separate 395M-parameter draft model ([RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)). It reads hidden states from five of the target's layers and proposes up to 7 tokens per step; the target verifies them, so the output is unchanged.

```bash
./ampere.sh dflash2                                   # once: downloads the draft (~0.8 GB) + Qwen4 tokenizer, converts to Q8_0 in ~/models-ampere
./ampere.sh run ~/models-ampere/<model>-00001-of-00002.gguf --dflash2
```

- The draft is converted with the pinned llama.cpp converter (in a private venv, `~/.cache/ampere/convert-venv`), so it always matches the engine. Don't use downloaded DFlash2 GGUFs: several were made with converters that don't match.
- Speed on the IQ4_XS + q4_K-dense file (6 prompts, 400 tokens): through `ampere run` with thinking on, **94–96 t/s vs 89–92 for MTP**. Without thinking it's a tie on average (89.6 vs 88.7 t/s), with a big split by task: code and math 105–115 t/s (MTP 87–99), prose 66–90 (MTP 81–93).
- It needs 0.66 GiB of VRAM against MTP's 0.41, so the expert bank is about 256 MiB smaller. It replaces MTP; n-gram drafting still runs first.
- It needs a build with patch 0002 (`ampere.sh` always applies it; run on Vulkan and CUDA, not tested on HIP), which carries the Qwen4 attention-mix capture (upstream PR #33695, not merged yet). Without that capture, acceptance drops to ~15% and it's slower than no drafting.

## Qwen3.5-0.8B (small dense, hybrid attention)

```bash
./ampere.sh run ~/models/Qwen3.5-0.8B-Q4_K_M --users 4 --ctx 65536
```

- The whole model (0.5 GiB) runs on the GPU: no expert cache and no CPU offload. Its 18 linear-attention layers need no KV cache, so even
  4 users with 64k tokens each fit in about 2.6 GiB of VRAM (measured).
- About 330 t/s decode on the RX 9060 XT (Vulkan, 1 user, 2026-12-20).
- Use the sampler Qwen recommends (for example temperature 0.6, top_p 0.95, top_k 20). At temperature 0 the model can think in a loop and never answer.
  `"chat_template_kwargs": {"enable_thinking": false}` in a request turns thinking off.
- Any dense GGUF without its own profile now also gets the dense plan (all layers that fit on the GPU, no `-cmoe`), instead of the MoE
  flags that llama.cpp rejects ("MoE cache requires a MoE model").

## Muse-Glimmer-1.5-30B (dense)

Muse-Glimmer-1.5-30B is a dense 28B model with no experts, so the expert cache does not apply. Point `run` at the model folder:

```bash
./ampere.sh run ~/models/Muse-Glimmer-1.5-30B-UD-Q4_K_XL --dflash2     # DFlash2 draft (dflash-Muse-Glimmer-*.gguf) found in the same folder
./ampere.sh run ~/models/Muse-Glimmer-1.5-30B-UD-Q4_K_XL               # without the draft
```

- **Placement:** the Q4_K_XL file (14.6 GiB) does not fit in VRAM next to the 2.5 GiB reserve. The planner keeps the attention weights, the output head,
  the KV cache and the draft on the GPU. It also puts as many whole FFN blocks (214 MiB each) there as fit, and runs the rest on the CPU (`-ot ...=CPU`).
  On the RX 9060 XT that is 38 of 52 layers without the draft and 28 with it. `plan` prints the split.
- **Speed** (RX 9060 XT, Vulkan, 6 chat prompts × 256 tokens, temp 0, 1 run each, 2026-12-19):

  | | no draft | DFlash2 n2 | n3 | **n4 (default)** | n7 | n15 |
  |---|---|---|---|---|---|---|
  | t/s | 10.2 | 14.2 | 15.1 | **15.1** | 13.4 | 11.8 |
  | draft acceptance | – | 0.63 | 0.52 | 0.45 | 0.29 | 0.14 |

  The draft's block is 16, so `--dflash2-n-max` takes 1–15. VRAM peak 12.8–13.0 GiB of 15.9.
- **Thinking:** the template always reasons, and has no "off". `--effort low|medium|high|xhigh` sets the server's default reasoning strength
  (default xhigh).
- There is no download recipe for this draft (`./ampere.sh dflash2` is for Qwen4); keep the draft GGUF next to the model.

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
| `third_party/llama.cpp-plain` | Unpatched checkout of the pin, the baseline for `bench --plain` (created by `./ampere.sh build vulkan-plain`) |

## Safety notes

GPU mode (AMD, Vulkan) pins about 11 GiB of system RAM in amdgpu GTT. The planner checks the GTT size and RAM margins and falls back to the dynamic cache if they are too small.
