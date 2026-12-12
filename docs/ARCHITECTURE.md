# AMPERE architecture

**Status (2026-12-08):** §0–8 are the original Phase 1 proposal, kept as written. §9 onward records what was measured and built, and wins where they differ. Of the proposed control plane, hardware detection, profiles, planner, CLI and benchmarks exist; the web UI, FastAPI service, engine supervisor, telemetry, model downloader and `ADD_A_PROFILE.md` do not (Phase 4).

Facts behind this are in [docs/research/](research/). Claims tagged `[estimate]` are not measured yet.

## 0. The finding that reshapes the plan

Upstream llama.cpp already ships `qwen4exp`, a lazy-mmap n-gram table, a CRF/LRU **GPU MoE expert cache** (`--moe-cache-mib`), CPU-side misses (`--moe-cache-cpu-share`), op-offload for prefill, and `draft-mtp` (broken for this arch, #30860). The brief's "build a 3-tier scheduler" is therefore **~60% a configuration and tuning problem and ~40% a small set of C++ patches**. Rebuilding that from scratch would be slower, would drift from upstream, and would not beat it.

**Proposal:** AMPERE = (1) a thin **patch series on pinned upstream llama.cpp** for the real gaps, (2) a **Python control plane** that owns profiles, planning, process lifecycle, telemetry and the UI, (3) a **profile plugin system**. No custom GEMM kernels.

## 1. Stack

```
┌──────────────── Web UI (Phase 4) — static SPA (htmx/Alpine or Svelte), SSE telemetry ─────────────┐
│ FastAPI control plane (Python 3.12+, uv)                                                            │
│  ├─ hw/        detect GPU/RAM/PCIe/ROCm/hipBLASLt tables; hardware profiles (split | unified)       │
│  ├─ profiles/  plugin registry + matcher (GGUF metadata → profile)                                  │
│  ├─ planner/   memory planner: profile + hardware + user config → EnginePlan (flags, env, budgets)  │
│  ├─ engine/    supervisor: launches/monitors `ampere-server` (llama-server fork), restarts, logs    │
│  ├─ telemetry/ scrapes engine /ampere/stats + sysfs (VRAM) + /proc (RAM) → SSE                      │
│  ├─ models/    scan /home/rat/models, HF downloader (resume via Range requests)                     │
│  └─ bench/     repeatable CLI benchmark (Phase 2)                                                   │
└──────────────┬──────────────────────────────────────────────────────────────────────────────────────┘
               │ OpenAI-compatible HTTP + /ampere/* (stats, cache control)   ← the only coupling
┌──────────────▼──────────────────────────────────────────────────────────────────────────────────────┐
│ ampere-server = llama.cpp @ pinned commit + patches/ (C++17, builds with ROCm HIP *or* Vulkan)       │
└──────────────────────────────────────────────────────────────────────────────────────────────────────┘
```

**Why a subprocess and not Python bindings:** crash isolation (a GPU hang kills the engine, not the UI), identical behaviour to upstream CLI so every result is reproducible with plain `llama-server` flags, and no ABI coupling. The cost is a few hundred µs of HTTP per request, which is negligible.

**Why not a hard fork:** a fork means every upstream qwen4exp fix (and there are many open ones) gets re-merged by hand. We keep `patches/NNNN-*.patch` (`git format-patch` series, each independently justified and each upstreamable) on top of a pinned SHA in `third_party/llama.cpp.pin`. `scripts/rebase-patches.sh` moves the pin.

### Backend policy
- `ampere-server` is built in **two flavours** from the same tree: `hip` (`-DGGML_HIP=ON -DGPU_TARGETS=gfx1200`) and `vulkan` (`-DGGML_VULKAN=ON`). The benchmark harness chooses the default per (hardware profile, model profile) by measurement (Phase 2), not by assumption. See [rocm-rdna4-and-prior-art.md](research/rocm-rdna4-and-prior-art.md): ROCm and Vulkan trade wins on this card.
- ROCm env is always set explicitly: `HIP_VISIBLE_DEVICES`, `ROCR_VISIBLE_DEVICES`, `HSA_OVERRIDE_GFX_VERSION` **unset**, `ROCBLAS_USE_HIPBLASLT` as a benchmarked axis.
- Prerequisite: `pacman -S rocblas hipblas hipblaslt rocwmma` (not installed today).

## 2. Memory tiers: what is config and what is a patch

| Tier / mechanism | Mechanism | Source |
|---|---|---|
| **VRAM always-hot** (attn, DeltaNet, HC, router, shexp, lm_head, MTP, KV) | `-ngl all` with `-ot "exps=CPU"` (i.e. `--cpu-moe`). The planner emits it. | config |
| **VRAM expert cache** | `--moe-cache-mib` sized by the planner = 16 GiB − reserve − dense − KV − compute buffers | config + **patch P3** (dynamic sizing) |
| **RAM cold experts** | upstream host copy, pinned | config + **P2** (exclusive tiering) |
| **Decode: CPU in place** | `--moe-cache-cpu-share` | **patch P1** (see §3) |
| **Prefill: stream to GPU** | op-offload, ubatch ≥ 512 | config (tune `-ub`) |
| **N-gram RAM vs SSD** | SSD = `--lazy-mode on`; RAM = `--lazy-mode off --load-mode mmap+mlock` | config + **P4** (prefetch) |
| **KV/recurrent state** | `-ctk q8_0 -ctv q8_0 -fa on`; the 30 DeltaNet layers have fixed state | config |
| **MTP** | `--spec-type draft-mtp --spec-draft-n-max 2` | **P5** (#30860 fix) |
| **Telemetry** | `/ampere/stats` JSON | **P6** |

### 2.1 Per-box defaults (RX 9060 XT, 32 GB RAM) `[estimate]`
VRAM: 2.5 reserve, 3.3 dense, ~0.5 KV @ 32k, ~0.7 compute → **~9 GiB expert cache (≈46% of expert slots)**. With top-8 of 256 and skewed routing, hit rates in the reports are good, but **we have no measured hit rate for this model yet**; Phase 2 will record it via `LLAMA_MOE_CACHE_TRACE`.
RAM: n-gram table in **SSD/lazy mode by default** (10.7 GiB would otherwise squeeze a 31.9 GB box that already uses ~9 GB). RAM-pinned mode is offered and the planner refuses it when `free_after_plan < 3 GiB`.

## 3. How CPU-in-place decode and adaptive swapping will work (patches P1, P2)

**Gap in upstream:** `--moe-cache-cpu-share` only kicks in once the cache is full, and it's a fixed *share* (`share_q` carry accumulator), so at 1.0 nothing is promoted and the cache freezes, and at 0.0 every miss blocks a decode step on a PCIe upload (small per expert, ~40 µs `[estimate]` at 1.88 MB / ~50 GB/s, but 8 experts × 40 layers adds up and serializes with compute).

**Design (P1 — "CPU-first misses with background promotion"):**
1. `plan()` in `llama-moe-cache.cpp` already computes hits, misses, and fills per layer per ubatch. Change the decode path (`n_tokens ≤ 8`) so that **all misses are routed to the CPU map** (`cpu_map[e] = e`) and **none are uploaded inline**.
2. Record each missed expert's CRF (the existing decayed-use counter, which is "retained across evictions"). Push `(layer, expert, crf)` candidates to a lock-free MPSC queue.
3. A **promoter thread** with its own HIP stream and a pinned staging buffer drains the queue: pick the candidate whose CRF exceeds the coldest victim's by a hysteresis margin, `hipMemcpyAsync` the 3 tensor slices into the victim slot, record an event, and publish the slot-map update **at the next step boundary** (`llama_moe_cache_step()`-style), so a graph in flight never sees a torn slot. This is the pattern the markldn fork uses (`--moe-expert-cache-inserts`, default 2 per layer per step), which we reuse as a rate limit.
4. The CPU workers (`ggml` threadpool, 6 threads on this box, pinned via `--cpu-range`/`--threads`) compute the missed experts **concurrently with the GPU's cached experts** because the graph already splits the MUL_MAT_ID into a GPU part and a CPU part joined before the weighted sum.
5. **Budgeted promotion rate** (bytes/s) so background DMA doesn't compete with the desktop compositor. It's a config knob, defaulting to ≤ 2 GB/s.

**Prefill (unchanged semantic, tuned):** for `n_tokens > 32` the scheduler already uploads or copies experts layer by layer. Large batches **read** the cache and never evict (a deliberate upstream choice, kept). Tune `-ub 1024–2048` and check overlap with `rocprof`.

**P2 — exclusive tiering:** after an expert is resident in VRAM, `madvise(MADV_DONTNEED)` its pages in the host file mapping (and `MADV_WILLNEED` on demotion). Optional (`--moe-exclusive`), because it changes the cost of a CPU-miss from a RAM read to a possible NVMe fault. It's only worth it if the RAM budget can't hold a full copy (here 19.3 GiB of experts + 9 GiB desktop leaves ~3 GiB, which is why it's on the list).

**P3 — dynamic budget:** read `mem_info_vram_used/total`; target `reserve` free; shrink the cache (by freeing slot banks) if the compositor grows. Re-evaluates every N s.

**P4 — n-gram prefetch:** at sample time compute the 16 row indices (`hash(tokens[-n:], multipliers) % head_vocab[h] + head_offset[h]`) and `posix_fadvise/madvise(WILLNEED)` + a tiny io_uring read for the 16 × 72-byte rows. Upstream marks the tensor `can_prefetch`; the **first task of Phase 3 is to measure how early that prefetch fires** relative to layer 1, since the brief's "prefetch during layer 1" may already be partly done upstream. For MTP draft tokens, prefetch their rows as well.

## 4. Model Profile plugin interface

A profile is a **directory** (`profiles/<id>/`) with a declarative manifest and optional hooks. Declarative first, so adding a model is data, not code.

```
profiles/qwen4_35b_a3b/
  profile.toml      # the contract below
  hooks.py          # optional: match(), plan_overrides(), chat_kwargs(), validate()
  README.md         # provenance, measured numbers, known issues
  bench.toml        # profile-specific benchmark presets
```

```toml
# profile.toml (schema_version = 1)
[identity]
id          = "qwen4_35b_a3b"
display     = "Qwen4-35B-A3B"
tier        = "optimized"            # optimized | generic
requires_llama_cpp = ">= pin"        # arch support check

[match]                               # matcher reads GGUF header only (no tensor data)
architecture = "qwen4exp"
min_experts  = 256
expert_used  = 8

[layers]                              # everything derived from GGUF where possible; this block *asserts* it
count            = 40                 # trunk layers
total_blocks     = 41                 # includes MTP block
recurrent_key    = "qwen4exp.attention.recurrent_layers"   # true = DeltaNet (no KV)
kv_layers        = "auto"             # derived: where recurrent == false and not the MTP block
mtp_blocks       = [40]

[moe]
experts          = 256
used             = 8
shared           = 1
expert_tensors   = ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"]   # regex-matched
router_tensors   = ["ffn_gate_inp"]
always_hot       = ["ffn_*_shexp", "ffn_gate_inp*"]

[ngram]                               # PLE / engram
tensor           = "per_layer_token_embd.weight"
layers           = "qwen4exp.ple.layers"
row_bytes        = "auto"
rows_per_token   = 16
modes            = ["ram", "ssd"]
default_mode     = "ssd"
prefetch         = "on_sample"

[mtp]
supported        = true
flag             = "draft-mtp"
depth_default    = 2
depth_max        = 3                  # depth 3+ measured slower than 2 upstream; allowed but warns
requires_patch   = ["P5"]             # until #30860 is merged

[looping]
supported        = false              # UI hides the control

[thinking]
kind             = "chat_template_kwargs"
reasoning_effort = ["xhigh", "high", "low", "off"]    # no "medium"; the template raises
preserve_thinking = true
sampling = { thinking = {temp=1.0, top_p=0.95, top_k=20, min_p=0.0}, off = {temp=0.7, top_p=0.8, top_k=20, presence_penalty=1.5} }

[memory.hot_pin]                      # → always in VRAM
patterns = ["attn_*", "ssm_*", "attn_qkv_gate", "hc_*", "output*", "token_embd", "ffn_*_shexp", "ffn_gate_inp*", "nextn.*", "indexer.*", "ple_*"]
[memory.kv]
default_type = "q8_0"
```

**Python hook interface** (`hooks.py`, all optional, pure functions so they're testable without a GPU):

```python
def match(gguf: GGUFInfo) -> float: ...                     # 0..1 override of declarative match
def plan_overrides(plan: EnginePlan, hw: Hardware) -> EnginePlan: ...
def chat_kwargs(reasoning_effort: str|None, preserve_thinking: bool) -> dict: ...
def validate(gguf: GGUFInfo) -> list[str]: ...              # warnings shown in Model Manager
```

**Resolution:** `registry.resolve(gguf)` → best `match` score ≥ 0.8 → that profile; else `generic` (llama.cpp defaults, `-ngl auto`, labelled "Unoptimized / Generic Mode").

**The contract for a new model ("How to add a profile")** is [docs/ADD_A_PROFILE.md](ADD_A_PROFILE.md) (written in Phase 4 with the template profile; its checklist is: dump GGUF with `tools/gguf_dump.py` → fill `profile.toml` → `ampere profile check <gguf>` verifies every asserted layer/tensor/key against the file → run `ampere bench --profile <id> --quick` → commit measured numbers to the profile README).

`ampere profile check` is the safety net that would have caught this brief's 40-vs-41 layer discrepancy.

## 5. Hardware profiles

| | `split` (RX 9060 XT) | `unified` (Strix Halo) |
|---|---|---|
| Experts | VRAM cache + pinned RAM | all in GTT-visible memory, no cache, no PCIe copy |
| Env | VRAM reserve, `HIP_VISIBLE_DEVICES` | `GGML_CUDA_ENABLE_UNIFIED_MEMORY=1`, `--no-mmap`, kernel `ttm.pages_limit`/`gttsize` check |
| Libs | detect hipBLASLt tables for gfx1200 | detect hipBLASLt tables for gfx1151, log fallbacks, **refuse HIP until the async-correctness bug (§6) is checked** |
| Planner | solves cache MiB | solves context length and KV size, with max parallel slots |

## 6. Brutally honest risks (ranked)

1. **The same GPU runs the desktop.** A fault, a hang or VRAM exhaustion takes down the session, and there are reports of hard system hangs on the 9060 XT (#6397; it likely isn't ROCm-specific). *Mitigation:* reserve, a bench watchdog, short first runs, save work before benchmarking.
2. **MTP is broken upstream for this arch** (#30860, #30368, #33673). We carry a patch, and we may find MTP gains are small given the ~0.68 acceptance at depth 2 (≈1.3× in Unsloth's numbers) and the extra cost of verifying drafts through the cache.
3. **ROCm on gfx1200 is second-class** (CU-count bug in hipBLASLt, nondeterministic solution selection, thin tuning tables) and Vulkan is competitive for MoE decode. We may ship Vulkan as the default. That isn't a failure, it's the purpose of the benchmark axis.
4. **RAM is tight:** 31.9 GB total, ~9 GB used by the desktop. Everything in §2.1 hinges on not paging. memlock is capped at 8 MiB and must be raised.
5. **Strata exists** and already targets this exact model and card (reports ~101 t/s on a 16 GB card vs llama.cpp's ~48–63 with the cache). We're betting that ggml-based + tunable + profile-driven is the better long-term base. The performance gap may not close. We'll know after Phase 2's head-to-head. The owner should decide whether to keep going if it doesn't.
6. **Hit rate is unmeasured.** The reports repeat one prompt, so hot experts stay hot. Varied chat will miss more. Our design assumes the CRF cache plus CPU-miss path degrades gracefully.
7. **Upstream churn**: qwen4exp is days-to-weeks old and has ≥ 3 open MTP bugs. A pinned SHA plus a patch queue is the control.
8. **Strix Halo (gfx1151) is unverified from here**: no hardware to test on. Everything there is `[from sources]`.

## 7. Repo layout (Phase 2 will create it)

```
third_party/llama.cpp.pin   patches/0001-…  scripts/{build.sh,rebase-patches.sh}
ampere/{hw,profiles,planner,engine,telemetry,models,bench,api}/    (Python package)
profiles/{generic,qwen4_35b_a3b,_template}/
ui/        tests/   tools/gguf_dump.py
```

## 8. Phase plan (re-scoped)

- **Phase 2:** prereqs (rocblas/hipblas/hipblaslt/rocwmma, memlock) → build `hip` + `vulkan` flavours at the pin → run the 35B model unmodified → `ampere bench` (pp/tg at 512/4k/16k, with `ROCBLAS_USE_HIPBLASLT` ∈ {0,1}, backend ∈ {hip, vulkan}, `--moe-cache-mib` sweep, `LLAMA_MOE_CACHE_TRACE` hit rates) → profile #1 working end-to-end through the planner. **Exit:** a table of measured tok/s and a chosen default backend.
- **Phase 3:** P1–P6 as measured wins justify them (each patch must beat the Phase 2 baseline or it's dropped).
- **Phase 4:** UI, HF downloader, telemetry, template profile and the `ADD_A_PROFILE.md` walkthrough.

## 9. Revision after Phase 2 measurements (2026-12-05)
- **P1 (CPU-first misses + background promotion): DROPPED.** Measured: hit rate is already 94.5% at 9.5 GiB, misses cost ~1 ms of a 24 ms token, and CPU-computed misses make decode ~20% slower.
- **New Phase 3 priority 0: find where the other ~14 ms/token go.** Profile decode (Vulkan: `GGML_VK_PERF_LOGGER`/RGP; HIP: `rocprofv3`), starting with the per-layer id readback sync in the cache plan() path, then k-quant MMVQ, HC/indexer ops. The roofline says ~2.5x is available.
- Still valid: P2 (exclusive tiering, RAM pressure), P3 (dynamic VRAM budget), P4 (n-gram prefetch timing, not yet measured), P5 (MTP fix), P6 (stats endpoint; note the server never logs cache stats, so this is more important than it looked).
- Default backend: **Vulkan for decode/chat, HIP for long-prompt prefill**; `ampere plan --backend` selects. Revisit after the Phase 3 profile.

## 10. Path to the 60 tok/s target (2026-12-05, after MTP + decode profile)
Status: **48.3 t/s** (Vulkan, MTP depth 2, 9 GiB cache). Needs +24%. No single known lever gets there; the plan is a stack, each step measured:
1. **Pinned host memory for expert uploads** (P2b). Misses upload at ~8 GB/s vs ~50 GB/s possible. Expected: -3 ms/token => ~+15% (estimate; the markldn fork reports +41% prefill from pinning). First experiment: register the mmap'd expert region (HIP `hipHostRegister`; Vulkan `VK_EXT_external_memory_host` import) and re-measure miss cost.
2. **Remove the per-layer id readback/sync** in the cache plan path (~40 syncs/token, estimated up to ~5-7 ms of the unexplained time). Needs an on-GPU slot lookup or one-layer-ahead prediction. Larger change; measure the sync cost first with a no-op build.
3. **Hit rate**: raise from 94.5% via exclusive tiering (P2) and frequency-aware warm start (persisted CRF). Each 1% of misses is ~0.2 ms.
4. **Quant**: the lm_head (Q8_0, 0.5 GiB, ~1.8 ms/token, 11% of dense time) and the q8_0 DeltaNet/attn weights dominate dense bandwidth. A requant to Q6_K/Q5_K for those tensors could save ~1-2 ms/token (quality must be checked). UD-IQ4_XS is reported at ~63 t/s on other hardware but is not downloaded.
5. HIP vs Vulkan: HIP+MTP matches Vulkan+MTP (47.1 vs 48.3) and prefills faster, so **HIP+MTP may be the better default for mixed use**; re-test after steps 1-2, where HIP's fixed per-step cost matters less.
Dropped/irrelevant: CPU-miss routing, thread count, KV type, flash-attention toggle (all measured, no effect or worse).
Caveat: the 60 t/s goal is likely only reachable on short/medium contexts; at ~13k tokens depth Vulkan was 37 t/s without MTP.

## 11. Optimization round 1 result (2026-12-05)
Step 1 of §10 done and bigger than estimated: **55.6 t/s mean (Vulkan, MTP depth 2)**, up from 48.3 (+15%); the hidden cost was a full backend sync per upload call, including one per layer for the slot map. Remaining gap to 60: ~8%. Per-step budget now (MTP, ~40 ms/step of ~2.2 tokens): per-layer ids sync+enqueue ~4 ms, memcpy ~2 ms of it; the rest is GPU work + MTP draft passes (each draft step reads the 0.5 GiB lm_head, ~1.8 ms).
Next candidates, in order of expected value: (a) avoid the per-layer ids readback by predicting/looking up on-GPU (large change); (b) skip the memcpy by importing the mmap'd expert region as pinned host memory (`VK_EXT_external_memory_host`; ~2 ms/step); (c) cheaper MTP drafts (shared lm_head matmul / smaller draft head quant); (d) requant lm_head/attn Q8_0 -> Q6_K (quality check required).

## 12. The 100 t/s question (2026-12-05)
Measured at 55.6 t/s (MTP). Time per layer is dominated by 40 serialized GPU->CPU->GPU round trips (~9 ms/token of latency + cache code, out of 22 ms without MTP). **Incremental tuning of the current design tops out around 60-65 t/s** (memcpy skip ~+5%, cheaper drafts ~+5%).
**100 t/s needs a different execution model: no per-layer CPU sync.** Sketch (not started, needs owner go-ahead):
1. GPU-resident slot map (device tensor); hit/miss decided on the GPU (`get_rows(slot_map, ids)` already exists in the graph).
2. Misses read straight from **pinned host memory over PCIe by the GPU** (second MUL_MAT_ID dispatch on the host-resident experts, ids masked: needs a Vulkan shader change to skip negative ids, plus a scheduler/buffer-type change so the op runs on the GPU).
3. The whole token becomes one GPU graph (like a fully-resident model). Promotion becomes asynchronous: ids are logged to a pinned ring and a CPU thread uploads hot experts on a transfer queue and publishes slot-map updates between steps.
Estimated step time with MTP: dense ~11 ms + experts ~3 ms + 2 drafts ~4.5 ms = ~19 ms per ~2.2 tokens => ~110 t/s in theory. **Assumptions not yet verified:** GPU read rate from pinned host memory on RADV (needs a microbenchmark), kernel launch overhead of one big graph, and RAM: all 19.3 GiB of experts would be pinned on a 31.9 GiB machine whose desktop uses ~9 GiB (leaves ~3 GiB headroom). Risks: system freeze on pin-exhaustion; the same GPU drives the desktop.

## 13. GPU-resident expert cache: implemented (2026-12-05)
The §12 design is built and measured in `patches/0002`. Numbers are in the bench doc under "GPU mode".

**Data path.**
- `build_lookup` maps each selected expert through two device-resident I32 tables per layer:
  - `g_slots`: the slot in the VRAM bank, or −1.
  - `g_cpu`: the entry in a compact pinned "cold" tensor, or −1.
- Two `MUL_MAT_ID`s run per projection, both on Vulkan: one on the bank and one on the cold tensor (in the new `Vulkan_HostW` buffer type, read over PCIe). The shader skips the loop for id −1.
- There is no copy callback and no host sync inside the graph.

**Adaptation between steps.**
- The graph exports `moe_ids-<il>` (the selected experts) as outputs.
- `llama_moe_cache::after_compute()` runs after each graph in the main context. It:
  1. updates the decayed-frequency (CRF) scores of hits and misses;
  2. picks victims with a lower score than the missed expert;
  3. moves each victim to a cold entry of its layer (no copy if its old copy is still valid; otherwise a VRAM→pinned DMA, then a sync);
  4. uploads the promoted expert (pinned→VRAM DMA);
  5. rewrites the changed maps from pinned mirrors.

**Memory.** Each expert is in VRAM, in pinned RAM, or in both (a promoted expert keeps its cold copy until the entry is needed). Pinned memory ≈ trunk experts − bank + 6 spare entries per layer, about 10.3–11.2 GiB here. It has to stay below GTT (15.2 GiB) minus a margin; the planner enforces this and falls back to the dynamic cache.

**Persistence.** `LLAMA_MOE_CACHE_DUMP` writes the current slot maps at exit (temporary file, then rename). `ampere run` loads `~/.cache/ampere/<profile>-hot.bin`, or the profile's `hot_seed.bin` if there is none. Without any map, the bank starts filled evenly across layers, so pinned memory stays bounded.

**MTP.** The draft context has no expert cache (upstream sets `moe_cache_size=0`). Its blk.40 experts can be placed with `-ot blk\.40\.ffn_.*_exps=Vulkan_HostW`, but that gave no measurable gain. The draft lm_head over 248k tokens was the cost, so `LLAMA_MTP_DRAFT_VOCAB=65536` cuts it to the first 64k tokens, for +3–6%.

**What bounds it now.**
- No-MTP decode is GPU-bound at 18.8 ms per token; 9.3 ms of that is Q8_0 dense weights at roofline.
- The MTP verify spends 7 ms on cold misses, which are limited by PCIe at 26.6 GB/s.

**Remaining levers, roughly by size.**
1. Fewer dense bytes. Re-quantizing the Q8_0 attention/DeltaNet/lm_head weights to Q6_K or Q5_K saves about 2–3 ms per token. This is lossy, so it needs an owner decision.
2. Fusing the about 3,000 tiny dispatches (about 5 ms per graph).
3. A larger bank, but VRAM is capped by the 2.5 GiB reserve.
4. A better verify-step hit rate.

## 14. Round 4 conclusions (2026-12-05)
- **PCIe is fixed at about 28 GB/s for GPU reads of system RAM** on this AM5 + RX 9060 XT box, by every path: shaders, matvec, and copy-engine DMA, at PCIe 5.0 x16 with the IOMMU in passthrough. Cold-expert reads and promotions share that budget, so moving promotions to a background queue saves CPU time but not wall time; it was built, measured and reverted.
- What still moves decode speed is **fewer bytes on PCIe or in VRAM per token**: a bigger bank (planner accuracy, smaller dense weights) or a smaller quant. On IQ4_XS, the opt-in `ampere quantize` (dense + lm_head → q4_K with an imatrix) gives +15% for +1.5% perplexity.
- The host side is now small: `after_compute` takes about 1 ms per step, of which about 0.6 ms waits for VRAM→host writebacks of evicted experts that have no pinned copy.

## 15. NVIDIA / CUDA backend (2026-12-07)
`cuda` is a third GPU flavour next to `vulkan` and `hip`, and the default on NVIDIA-only machines. It uses llama.cpp's expert cache; GPU mode (§13) is not available there. The planner detects the card through nvidia-smi and adjusts defaults for cards up to 8 GiB. `[verified 2026-12-07]` on one RTX 3050 6 GB laptop; results in [STATUS.md](STATUS.md), "NVIDIA laptop".

## 16. DFlash2 drafting (2026-12-06)
Opt-in with `--dflash2`, replacing MTP. The draft is converted locally by `ampere/dflash2.py`; patch 0002 carries upstream PR #33695 for the correct Qwen4 hidden-state capture. Numbers in the [bench doc](research/bench-phase2-baseline.md), "DFlash2".

## 17. CUDA-specific additions in patch 0002 (2026-12-08)
- `src/llama-moe-copy.h`: multi-threaded copy of missed experts into pinned staging (used by the dynamic cache, not by Vulkan GPU mode).
- `ggml/src/ggml-cuda/mmvq-q8-fast.cu`: Q8_0 matvec kernel for up to 512 columns and 1–4 vectors; test with `tools/bench_q8_kernel.cpp`. This is the first hand-written compute kernel here (the brief's ban covered Phases 1–2).
- GPU mode (§13) was not ported: its pinned expert set does not fit in the laptop's 16 GB of RAM.

## 18. Unified memory mode for AMD APUs (2026-12-10, not run on hardware)
Owner request: Strix Halo (Ryzen AI Max+ 395), all weights on the iGPU, no change on dGPUs. See [ADR-0002](decisions/ADR-0002-unified-memory-apu.md).
- `ampere/hw/detect.py`: an AMD card is an APU if its GC IP version (`device/ip_discovery/die/*/GC/*/{major,minor,revision}`) or PCI ID is in
  a table of APUs (Strix Halo = GC 11.5.1 / 0x1586) `[unverified: from the amdgpu/ROCm target tables, no APU sysfs read yet]`. Selection order:
  AMD dGPU (most VRAM) > NVIDIA > AMD APU. `Hardware.unified`, `gtt_used_gib` and `gfx` are filled in.
- `ampere/planner/plan.py`: `plan_unified` / `unified_budget`. GPU need = every weight except `token_embd` and the n-gram table, from the GGUF
  headers + KV + compute + MTP/DFlash2. It comes from the carve-out first, then from GTT; the GTT part is checked against free GTT **and**, with the host-side
  weights, the reserve and `UNIFIED_OS_GIB` (4), against MemAvailable. The carve-out is never counted as RAM and GTT is never added on top of RAM.
  Flags: `-ngl 99` without `-cmoe`/`--moe-cache-mib`, no `LLAMA_MOE_CACHE_*` env. `small_card()` excludes APUs, so a 512 MB carve-out does not
  trigger the 8 GiB-card defaults.
- dGPU plans are unchanged: 72 planner outputs (3 machines x 6 configs x 2 profiles x 2 model paths) compared byte-for-byte before and after.
- `[unverified]` What RADV exposes as the device-local heap on gfx1151 with a small carve-out, and whether ggml-vulkan's UMA path can allocate the
  whole model beyond the carve-out. Check this first on the machine (see STATUS).


## 19. gfx1151 kernels and weight placement (2026-12-10, measured on a Ryzen AI Max+ 395)
- Decode profile (no MTP, GSQ-RCO IQ3_XXS, `GGML_VK_PERF_LOGGER`) `[verified 2026-12-10]`: about 2.25 GB read per token, 17.0 ms per token, so
  about 132 GB/s effective, while the q6_K lm_head mat-vec reaches 232 GB/s. The gap is about 2250 dispatches per token at about 1.3 us each
  (measured by disabling fusion: +745 dispatches, +1.0 ms), plus small mat-vecs that do not fill the GPU. bf16 mat-vecs ran at 83-155 GB/s.
- Kernel work, in patch 0002 (details in patches/README): an RDNA3-iGPU mat-vec table and two fusions (-160 dispatches per token).
  No MTP: 58.1 → 61.3 t/s; MTP d2: 78.6 → 82.8 t/s (+5.3%); prefill unchanged.
- Placement: `--ngram`/`--experts` `vram|ram|ssd` and `--force-*` (planner `PLACEMENT` comment in `ampere/planner/plan.py`). The engine parts
  are the n-gram row chunks (Vulkan 4 GiB binding limit) and `LLAMA_AMPERE_PLACE_LOCK/_EVICT`.
- Not done: a full fusion of the hyper-connection chain (RMS_NORM_MUL → mat-vec → SILU → mat-vec → HC_PRE) or cross-dispatch overlap, which is
  where most of the remaining gap to the bandwidth roofline lies (the dispatch floor is about 2.6 ms of 16.3 ms).

## 20. Several users at once (2026-12-12, measured on a Ryzen AI Max+ 395)
Owner request: several users at once, then a better kernel for 3-8 users, then no stalls from other users' long prompts. Numbers and A/B runs
are in STATUS ("Several users at once" and the sections after it).
- **Slots, not a shared pool.** `--users N` plans `-np N -c N*ctx` without `-kvu`: each slot owns `--ctx` of KV and its own recurrent state.
  With llama.cpp's unified KV pool the server saves idle slots to the RAM prompt cache and clears them when a new task starts. With this
  model's recurrent layers that means reprocessing the conversation, which would undo the next-turn reuse checked on 12-11. A returning
  user is matched to their slot by prompt similarity. The planner counts KV and MTP KV for N*ctx plus `slot_extra_mib` (235 MiB, from GTT
  peaks at 1-16 users) per extra slot.
- **Engine: no structural change.** Upstream MTP, DFlash2 and n-gram speculation keep per-sequence state; patch 0002 only touched the DFlash2
  capture.
- **Why 3-8 users were slow:** a verify step carries users x (1 + draft depth) tokens. Vulkan switches from mat-vec to mat-mat kernels above
  8 tokens. Profiled at 12 tokens vs 6: GPU time 78.8 vs 33.7 ms per step. Routed experts were 4-5x slower, because the mat-mat tiles are
  mostly empty when nearly every expert gets one token. Dense mat-mats were about 3x slower, and the fused hyper-connection kernel only
  existed up to 8 tokens.
- **Fixes, in order of gain:**
  1. mat-vec-id for MUL_MAT_ID up to 64 tokens;
  2. an MTP depth cap per server step when 3-4 slots generate (depth 1 keeps the step within 8 tokens);
  3. dense MUL_MAT with 9-16 tokens split into <= 8-column mat-vec dispatches (aligned offsets only; not the lm_head, which is
     bandwidth-bound and would be read twice);
  4. hyper-connection kernels for 1-16 tokens.

  Tried and dropped: mat-vec pipelines with 9-16 columns (register pressure; 40% slower than mat-mat, 13% slower with one row per
  workgroup).
- **Long prompts:** upstream fills each step's batch with decode tokens plus up to `n_batch` prompt tokens, so every generating user waits
  2-5 s per token while someone else's long prompt is processed. While any slot generates, AMPERE caps prompt tokens per step at 512 and
  runs decode-only steps for as long as the last prompt step took (a 50% GPU-time share). This trades total throughput and long-prompt
  latency for responsiveness; both knobs are environment variables.
- **Not done:** the same for DFlash2 (no depth cap); the 9060 XT (dGPU GPU mode, where the bank shrinks per user) and CUDA; a real 9-16
  column dense kernel (the split reads each weight twice).
