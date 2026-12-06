# STATUS (update at the end of every session)

**Current phase:** 3 (optimization), started on owner request "optimize as much as possible, try to get to 100t/s" / "if u need to redesign, do so". See the latest section at the bottom.
**Last updated:** 2026-12-06 (ROCm branch)

## Done in Phase 1
- Agent scaffolding: [CLAUDE.md](../CLAUDE.md), [AGENTS.md](../AGENTS.md), this file, `docs/{research,decisions}/`, `tools/gguf_dump.py`.
- Machine and model inspection (no installs, no system changes, no GPU workload run): [hardware](research/hardware-ratstation.md), [model](research/model-qwen4-35b-a3b.md).
- Upstream llama.cpp source review: [llamacpp-upstream.md](research/llamacpp-upstream.md). Scratch clone was in the session scratchpad (re-clone the pin when needed).
- ROCm/RDNA4/Strix Halo/Strata research: [rocm-rdna4-and-prior-art.md](research/rocm-rdna4-and-prior-art.md).
- Proposal: [ARCHITECTURE.md](ARCHITECTURE.md), [ADR-0001](decisions/ADR-0001-build-on-upstream-llamacpp.md).

## Key findings the owner should know
1. **AGENT.md's model description is slightly off:** the file has 41 blocks (40 + a MTP block), plus **hyper-connections** (4× residual, 0.34 GiB read every token) and a **KV-compressed sparse-attention indexer**. There's **no layer-looping support** in this model.
2. **Upstream llama.cpp already has most of the machinery** (expert cache with a CRF policy, CPU-miss share, lazy n-gram mmap). Scope shrinks to tuning + ~6 patches.
3. **Strata (Niko1221/Strata, MIT, 51k★) already does what the brief describes**, supports this model and RX 9060, and is reported at ~101 t/s on 16 GB vs ~48–63 for llama.cpp. The brief's "Strata-style" is that project.
4. **Machine constraints:** 31.9 GB RAM (the binding limit), 3 monitors on the dev GPU, `ulimit -l` 8 MiB, **hipBLAS/rocBLAS/hipBLASLt/rocWMMA aren't installed**.
5. **MTP is broken upstream for qwen4exp** (#30860 etc.).
6. ROCm vs Vulkan on gfx1200 is a toss-up, so we'll measure.

## Open questions for the owner (blocking Phase 2)
1. **Approve ADR-0001** (patch series on upstream, Python control plane)? Or do you want a different stack?
2. **Strata overlap:** do you want AMPERE to beat/replace Strata on your box, or are you OK using Strata as the speed baseline and AMPERE as the ggml-based tunable engine? (This changes how hard we push Phase 3.)
3. **OK to install** `rocblas hipblas hipblaslt rocwmma` (pacman, sudo) and to raise `memlock` in `/etc/security/limits.d/`? Neither was done.
4. **Quant:** stay on UD-Q4_K_M (32.8 GiB) or also test a smaller one (e.g. UD-IQ4_XS ≈ 63 t/s reported, 12.9 GB VRAM)?
5. OK to run GPU benchmarks on the desktop GPU (risk: a hang kills the session; see ARCHITECTURE §6.1)? Suggest saving work first.

## Next (Phase 2, after approval)
See ARCHITECTURE §8.

## Phase 2 progress (started 2026-12-05 on "keep going")
- Pin: `third_party/llama.cpp.pin` = 4066b9d (shallow clone in `third_party/llama.cpp`, untracked build in `build/`).
- `scripts/build.sh cpu|hip|vulkan` written.
- **Blocked on sudo (open question 3 unanswered):** Vulkan needs `vulkan-headers spirv-headers`; HIP needs `rocblas hipblas hipblaslt rocwmma`; memlock limit unchanged. Only the CPU flavour can be built until approved.
- CPU build used to verify the split GGUF loads on the pin (result below once known).
- **[verified 2026-12-05]** CPU build of pin 4066b9d loads `/home/rat/models` split GGUF (auto-detects shard 2, `--lazy-mode on`) and generates coherent output ("The capital of France is **Paris**…"). No speed numbers recorded yet; RAM stayed within budget (~6 GB used + reclaimable page cache).
- **Waiting on owner:** sudo approval for packages (see open question 3) before HIP/Vulkan builds and the benchmark harness can proceed.
- bench harness: ampere/bench/run.py (dry-run verified); waiting on user to run the sudo pacman command
- **[2026-12-05] Done:** packages installed + memlock file written (log out/in for it to apply); `hip` and `vulkan` flavours built at the pin; harness rewritten around llama-server (llama-bench lacks `--moe-cache-mib`); 14-config sweep run, no crashes. Results: [bench-phase2-baseline.md](research/bench-phase2-baseline.md). Best decode: Vulkan 41.9 t/s; best prefill: HIP 641 t/s.
- **Still open for Phase 2:** profile #1 not yet wired through a planner (`ampere/` has only bench), long-context runs, cache hit-rate trace, MTP test, Strata head-to-head. Phase 3 should start with the hit-rate trace.

## Phase 2 status: COMPLETE (2026-12-05), awaiting approval to start Phase 3
Delivered: `profiles/{qwen4_35b_a3b,generic}`, `ampere/{hw,profiles,planner,cli}` (`python3 -m ampere profile list|check <gguf>`, `plan|run <gguf> --backend vulkan|hip|cpu`), 6 unit tests (`python3 -m unittest discover -s tests -t .`), benchmark harness, baselines + hit rates in [bench-phase2-baseline.md](research/bench-phase2-baseline.md), ARCHITECTURE §9 revision.
Not done / honest gaps: no MTP test (broken upstream), no Strata head-to-head, no n-gram prefetch-timing measurement, only the 35B model checked, `ampere run` not actually launched end-to-end (plan output only), single-run noise.
**Headline:** Vulkan 41.9 t/s decode (hit rate 94.5%), HIP 641 t/s prefill / 1376 at long context; decode is ~40% of the bandwidth roofline, so the next win is profiling, not a smarter cache.
- chat_kwargs helper + tests added; `ampere run` verified end-to-end on Vulkan (chat works, ~32-37 t/s short replies).

## MTP result (2026-12-05)
MTP works on the pin (Vulkan+HIP). **Best: Vulkan depth 2 = 48.3 t/s (+19.5%); HIP depth 2 = 47.1 (+43%).** Target 60 t/s is 24% away. Plan in ARCHITECTURE §10: pinned expert uploads first (misses upload at ~8 GB/s vs ~50), then the per-layer sync. `ampere plan --mtp` still gates MTP off via `requires_patch=["P5"]`; **TODO: lift that gate (P5 not needed on this pin) and default depth 2.**

## Optimization round 1 (2026-12-05): 48.3 -> **55.6 t/s** mean (Vulkan + MTP depth 2); target 60
Patch `patches/0001-*` (pinned staging + pinned slot maps) applied to the working tree in `third_party/llama.cpp` and built for `build/vulkan` (HIP build not rebuilt with the latest edit; HIP is unaffected). `ampere plan` now enables MTP depth 2 by default (`--no-mtp` to disable). Details: bench doc "Optimization round 1" and ARCHITECTURE §11. Not rebuilt/re-measured: long context, HIP prefill.

## 100 t/s investigation (2026-12-05) -- DECISION NEEDED
Current best 55.6 t/s. Profiling shows 40 per-layer GPU<->CPU round trips cost ~9 of 22 ms/token. Zero-copy-by-config does not work (scheduler keeps CPU-buffer experts on the CPU). 100 t/s requires the sync-free redesign in ARCHITECTURE §12 (multi-day, risky: shader + scheduler changes, 19 GiB pinned RAM). Cheaper steps (~+10%) could reach ~60-62.

## Optimization round 2 (2026-12-05): GPU-resident expert cache (the §12 redesign) — **61.0 t/s mean** (MTP d2, temp 0.7, reserve-compliant 9000 MiB)
- **Built:** `patches/0002-gpu-resident-moe-cache.patch` (cumulative, includes 0001; see patches/README.md). Enabled by the planner by default on Vulkan.
  - `ampere run <gguf>` sets `LLAMA_MOE_CACHE_GPU=1`, LOAD/DUMP of `~/.cache/ampere/qwen4_35b_a3b-hot.bin`, and `LLAMA_MTP_DRAFT_VOCAB=65536`.
  - `--no-gpu-mode` falls back to the dynamic cache.
  - 8 unit tests pass.
- **Results** (details in the bench doc, "GPU mode"):
  - no MTP: 46.8 → 51.2
  - MTP d2: 55.6 → 61.0
  - warm, repeated chat prompt through `ampere run`: 71.7
  - Greedy output is byte-identical to the dynamic cache.
- **Safety:** GPU mode pins about 11 GiB of RAM in GTT (15.2 GiB total).
  - Going over the limit kills the server with device-lost (seen twice; the desktop survived).
  - The planner checks GTT and RAM margins.
  - VRAM peak is 13.7 GiB, within the 2.5 GiB reserve.
- **100 t/s is not reached.** Decode is now GPU-bound:
  - dense Q8_0 weights at roofline take 9.3 of 18.8 ms per token;
  - MTP verify spends 7 ms on cold misses, capped by PCIe at 26.6 GB/s.
  - Remaining levers are in ARCHITECTURE §13. The biggest is re-quantizing the Q8_0 dense weights (lossy) and **needs an owner decision**.
- **Not done:** the HIP build doesn't have 0002 (GPU mode is Vulkan-only); long-context and prefill re-measure with 0002; prefill in GPU mode for batches of 33+ tokens falls back to host weights (prompt speed unchanged from the dynamic cache, untested at long context).
- **Follow-ups the same day:**
  - Prefill in GPU mode now reads the bank plus cold experts in place: 977 vs 648 t/s at 3k tokens, 570 vs 356 at 7k, output identical.
  - The planner passes `-np 1` and checks GTT and RAM.
  - `ampere run` was verified end-to-end (chat, MTP, GPU mode, state file written at exit).
- **Owner decisions needed to go further** (100 t/s is not reachable with the current weights on this card):
  1. Re-quantize the Q8_0 dense weights (2.4 GiB read per token) to Q6_K or Q5_K. Estimated +6–15%, lossy. Needs a derived GGUF, about 33 GB on disk.
  2. A smaller expert quant (for example UD-IQ4_XS). A larger share of experts fits in VRAM, which means fewer PCIe misses; this is the main reason other engines report about 100 t/s on 16 GB.
  3. Accept 61 t/s mean (72 on warm, repeated prompts) as the result for UD-Q4_K_M.
- **Owner-reported head-to-head (2026-12-05):** AMPERE (`ampere run`, GPU mode + MTP) about **70 t/s** vs **Strata about 55 t/s** on the same machine, in real chat use. `[owner-reported, not re-measured by the agent; Strata's quant/settings not recorded]`

## Lossless round 3 (2026-12-05): nothing kept; the remaining lossless headroom is small
The owner said "then lets go". Each of the lossless ideas was implemented or tested, verified for output identity, and benchmarked. Details and numbers are in the bench doc, "Lossless round 3".
- **Expert-read dedup kernel:** correct (backend tests pass, greedy output identical) but **no speedup**. Duplicate expert reads within a verify batch were already cache hits.
- **Deferred MTP catch-up:** output identical, **+0.5%**. Reverted as not worth the code.
- **GPU target sampling, MTP expert placement, MMVQ force/disable, smaller draft vocab:** no gain or slower.
- **The patch is unchanged (0002).** Current numbers stand: 61.0 mean with MTP d2, 51.2 without, about 70 warm.
- **Next steps need an owner decision**, unchanged from above:
  - a lossy dense re-quant;
  - a smaller expert quant;
  - freeing VRAM by moving the monitors to the iGPU (then raise `--moe-cache-mib`);
  - multi-week custom fusion kernels for an estimated ≤ 5% each.

## UD-IQ4_XS (2026-12-05)
- **Owner-reported:** Qwen4-35B-A3B-UD-IQ4_XS gives **80–85 t/s** through `ampere run`, versus about 70 with UD-Q4_K_M. `[owner-reported, not re-measured]`
  - The trunk routed experts are 16.25 GiB (Q4_K_M: 18.77), so more of them fit in the VRAM bank.
- **Planner changes:**
  - Expert bytes are now read from the GGUF headers (`routed_experts_gib_from_gguf`), so the pinned estimate is right for any quant: 8.2 GiB for IQ4_XS, 10.7 for Q4_K_M.
  - The learned hot set is stored per model file (`~/.cache/ampere/<profile>-<model>-hot.bin`). The old shared file was copied to the IQ4_XS name.


## Round 4 (2026-12-05): review findings implemented; 4-bit re-quantization tool
The owner asked to "implement/fix all" items of the optimization review and for a tool to quantize weights to 4 bit. Numbers are in the bench doc, "Round 4".
- **Kept, lossless, IQ4_XS chat decode 64.1 → about 68 t/s (steady state 70), prefill 555 → 730 t/s:**
  - expert IDs read in one pinned copy (+3%);
  - 16 spare cold entries per layer (+2.5%);
  - planner VRAM model read from the GGUF and measured logs (bank +256 MiB);
  - `-ub 1024` default (prefill +30%);
  - `ngram-simple` by default (neutral on chat, +15% on code edits);
  - restored the Q4_K_M learned map under its per-model name.
- **Bug fixed:** a hot map that doesn't fit the model's banks (the seed on an IQ4_XS file) pinned 12.8 GiB of GTT. The engine now repairs it at load (8.65 GiB).
- **New harness:** `./ampere.sh bench` (= `python3 -m ampere.bench.ab`) runs the planner's exact settings with repetitions, output md5, and VRAM/GTT peaks.
- **New tool:** `./ampere.sh quantize|imatrix|ppl`. Measured on IQ4_XS, dense + lm_head to q4_K with an imatrix gives **79–82 t/s at +1.5% perplexity**. Without an imatrix the cost is +7.3%.
  - A ready file is in `~/models-ampere/Qwen4-35B-A3B-UD-IQ4_XS-AMPERE-q4_K-dense+output-0000{1,2}-of-00002.gguf`, with the imatrix next to it.
  - It is **not** a default (lossy, owner's choice).
- **Measured dead ends (not kept):**
  - PCIe: about 28 GB/s is the platform limit for every read path (shader, matvec, DMA), on Gen5 x16 with the IOMMU in passthrough.
  - Background promotion copies: CPU time −0.6 ms per step, decode unchanged; reverted.
  - `LLAMA_MOE_CACHE_PROMOTE` 3/4: slower.
- **Next ideas:**
  - Cut promotion traffic, which is PCIe-bound: about 10 per step today.
  - Learn the hot map per quant from the first session (now automatic through the state file).
  - Test the q4 file's quality on real tasks, beyond perplexity.
- **Owner-reported (2026-12-05):** the q4 file (IQ4_XS, dense + lm_head → q4_K with an imatrix) gives **90–95 t/s** in real use through `ampere run`, versus 79–82 in the 12-prompt bench, which starts from a frozen map and uses temp 0.7. `[owner-reported, not re-measured]`
- **Owner-reported (2026-12-05):** a peak of **126.12 t/s** with the q4 file (IQ4_XS + q4_K dense/lm_head) through `ampere run`. A single reading; prompt, length and whether n-gram/MTP drafts hit heavily were not recorded, so treat it as a best case next to the typical 90–95. `[owner-reported, not re-measured]`
- **Owner-reported (2026-12-05):** UD-IQ1_S gives **110–115 t/s** through `ampere run`. All of its trunk experts (6.89 GiB) fit the VRAM bank (9472 MiB planned), so there are no PCIe cold reads; only about 0.4 GiB of spares is pinned. Quality not measured yet (1-bit experts; compare with `./ampere.sh ppl`, IQ4_XS = 8.753). `[owner-reported, not re-measured]`

## DFlash2 (2026-12-06): runnable, opt-in (`--dflash2`)
The owner asked to make the engine run with DFlash2 and to find the right draft model.
- **Draft:** RadixArk/Qwen4-35B-A3B-Dflash2, the official SGLang release, pinned at revision cb9d9b2. `./ampere.sh dflash2` downloads it and converts it to `~/models-ampere/Qwen4-35B-A3B-DFlash2-Q8_0.gguf` with the pinned converter, using a private CPU-torch venv in `~/.cache/ampere/convert-venv`. The community GGUFs weren't used, because they come from other converters or forks.
- **Engine:** the pin already had DFlash2. It also had a Qwen4 capture, but it was the wrong one: the mean of the hyper-connection streams, which gave 0.14–0.22 acceptance and 57 t/s. Upstream PR #33695, still open, captures the attention-mix input instead and fixes the converter's vocab borrowing. It is folded into patch 0002.
- **Planner:** `--dflash2 [draft]` and `--dflash2-n-max N` (default 4).
  - DFlash2 replaces MTP; n-gram still runs first.
  - The draft is checked (architecture, selector, target layers).
  - VRAM is budgeted from the draft's file size plus 0.24 GiB. With a draft ubatch of 128, compute is 123 MiB instead of 979.
- **Results**, in [bench doc "DFlash2"](research/bench-phase2-baseline.md):
  - Through `ampere run` with thinking on: 94–96 t/s against 89–92 for MTP.
  - Without thinking: a tie on average. Code and math run at 105–115 t/s against MTP's 87–99; prose at 66–90 against 81–93.
  - 16 unit tests pass.
- **Not done:**
  - Not the default yet. The gain is +4–6% on 2×6 prompts, and prose loses. This is the owner's call; flipping it is one line in cli/plan.
  - The HIP build was not rebuilt or tested with DFlash2.
  - No long-context test. Acceptance is reported to fall with context, since the draft sees a sliding window of 2048 tokens.
  - No adaptive MTP↔DFlash2 switch. That is a possible next step: pick the drafter per request from recent acceptance.
  - PR #33695 is unmerged. Drop its hunks from 0002 when the pin passes it.

## ROCm support (2026-12-06, branch `rocm`)
The owner asked for ROCm support with the newest ROCm in a new branch. ROCm 10.2.0 is the newest stable release and was already installed, so no system change was needed.
- **Done:**
  - GPU mode on HIP: `ROCm_HostW` pinned buffer type and the host-weights hook.
  - MUL_MAT_ID id −1 = skip implemented in the CUDA/HIP backend. This was upstream's known gap (TAG_MUL_MAT_ID_SKIP); without it, GPU mode faulted the GPU. Upstream's skip tests now run on ROCm and pass: MUL_MAT_ID 1307/1307, ADD_ID 73/73.
  - Planner: `--backend hip` gets GPU mode and 0.4 GiB of extra VRAM headroom.
  - `ampere.sh bench --backend hip --dflash2`.
  - ROCm version check (≥ 10.2).
- **Result:** every feature works on HIP. Output is identical to HIP's dynamic cache, and MTP, DFlash2 and n-gram drafting run. Vulkan stays faster on this card, so it remains the default:
  - decode: 87.5 vs 54 t/s;
  - prefill: 833 vs 722 t/s.
  - The cause is per-op overhead on a graph of about 6,100 ops, plus slower RDNA4 matvec kernels in the HIP backend. Details are in the bench doc, "ROCm 10.2 / HIP".
- **Not done:**
  - A per-kernel profile: rocprofiler isn't installed and needs sudo.
  - Tuning the RDNA4 MMVQ table for the 32-CU Navi 44.
  - rocWMMA flash attention, untested.
- **Housekeeping:** HIP GPU faults write `gpucore.*` dumps of up to 13 GB into the working directory. Three from this session were deleted, and `gpucore.*` was added to `.gitignore`.
- **Pre-existing, not ours:** `test-backend-ops` MUL_MAT f16 with n=2105344 fails on ROCm (ERR 0.0043) on the untouched `main` build too.

## Own HIP engine (2026-12-06, branch `engine`)
The owner asked for "a more model and hardware focused ground up implementation that is faster than llama.cpp ... an own backend". The decision is recorded in [ADR-0002](decisions/ADR-0002-custom-hip-engine.md); it supersedes ADR-0001 on this branch only. Code, design and usage: [engine/README.md](../engine/README.md).
- **Done:**
  - A standalone HIP decoder (`engine/`), with no ggml or llama.cpp at runtime. Each token is one persistent megakernel launch.
  - An adaptive expert cache: a VRAM bank in front of a pinned host bank.
  - A Python front end, `engine/ampere_engine.py`: tokenizer, chat prompt, streaming, `--bench`.
- **Results** on the IQ4_XS + q4_K file: greedy, the 6 bench prompts given raw, n=256, 2 reps, same hot map. `[verified 2026-12-06]`
  - Engine **88.7 t/s** mean (89.9 on the 2nd rep), against llama.cpp Vulkan without MTP or n-gram at **78.8** (80.1): **+12%**.
  - Logits match an fp32 numpy reference: KL ≈ 0, relative RMS 5e-5.
- **The speed came from:**
  - barrier polling backoff;
  - PLE page-fault prefetch;
  - constant, LDS and global address spaces;
  - removing spills with a 192 VGPR budget;
  - LDS-staged inputs;
  - the IQ4_XS +128 lookup table;
  - 40 blocks.
  - Each is measured in the engine README.
- **Not done:**
  - batched prefill (prompt runs at about 80 t/s);
  - sampling;
  - MTP and DFlash2 speculation, needed to beat llama.cpp's speculative modes (87.5 with MTP, about 95 with DFlash2 and thinking on);
  - overlapping the host work with the kernel;
  - a server or API.
- **Next step proposed:** multi-token verify (a small-N matmul through the megakernel) plus the MTP head (blk.40). This is the path to more than 100 t/s.
