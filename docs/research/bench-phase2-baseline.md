# Phase 2 baseline: stock llama.cpp 4066b9d on RX 9060 XT `[measured 2026-12-05]`

Harness: `python3 ampere/bench/run.py` (raw: `bench/results.jsonl`). Model UD-Q4_K_M, `-cmoe` (all experts host-resident) + `--moe-cache-mib N`,
`-fa on`, KV q8_0, ctx 8192, 6 threads, n-gram table lazy/SSD, ~500-token prompt, 64 generated tokens, 3 varied prompts after 1 warmup.
**Caveats:** one server launch per row, no stddev recorded, short generations, only 3 prompts, so treat differences under ~10% as noise.
Wall-clock cache hit rates were not collected yet.

| Backend | cache MiB | VRAM used GiB | prefill t/s | decode t/s |
|---|---|---|---|---|
| CPU only (6 thr) | – | 1.0 | 118 | 14.2 |
| HIP (hipBLASLt off) | 0 | 4.2 | 507 | 26.8 |
| HIP (off) | 4096 | 8.2 | 518 | 28.5 |
| HIP (off) | 8192 | 12.2 | 593 | 32.4 |
| HIP (off) | 9500 | 13.5 | 641 | 33.1 |
| HIP (hipBLASLt on) | 0 / 4096 / 8192 / 9500 | same | 494 / 516 / 608 / 626 | 28.0 / 28.8 / 32.3 / 32.7 |
| Vulkan (RADV) | 0 | 4.0 | 326 | 28.8 |
| Vulkan | 4096 | 8.0 | 333 | 30.7 |
| Vulkan | 8192 | 12.0 | 377 | 39.3 |
| Vulkan | 9500 | 13.3 | 431 | **41.9** |

## Takeaways
1. **Vulkan wins decode (+27% at 9500 MiB); HIP wins prefill (+49%).** Neither is a clear default. Candidate: Vulkan for chat/decode-heavy use, HIP for long prompts. Needs a measurement at long context (16k+) before choosing.
2. **hipBLASLt on/off made no measurable difference** here (all within noise), consistent with decode being memory-bound and prefill using the custom MMQ kernels more than BLAS.
3. **Cache scaling is modest**: 0 → 9500 MiB gives only +24% (HIP) / +45% (Vulkan) decode, far less than the 2×+ in other reports on other cards. Either the hit rate is low for this model, or CPU-computed experts on the 9800X3D are already competitive. **Hit-rate data (LLAMA_MOE_CACHE_TRACE) is the first Phase 3 task**, before writing any promotion patch.
4. CPU-only decode is 14 t/s, so the CPU path is solid. The `--moe-cache-cpu-share` gap (ARCHITECTURE §3) is worth testing next, but is unproven.
5. 9500 MiB uses 13.3-13.5 GiB, leaving ~2.7 GiB free: right at the intended desktop reserve; don't go higher.
6. MTP, VRAM-only dense baseline, and long-context runs are not yet measured. No hangs or crashes in 14 configs.

## Long context (Vulkan/HIP, cache 9500, ~13.3k-token prompt, 2 runs) `[measured]`
| Backend | prefill t/s | decode t/s |
|---|---|---|
| HIP | 1376 | 21.2 (18.8, 23.7) |
| Vulkan | 1110 | 36.9 (34.9, 38.9) |

Prefill is 2.1-2.7x faster at long context than at ~500 tokens (large batches amortise expert streaming). HIP keeps its prefill lead (+24%); HIP decode falls hard at depth, Vulkan decode degrades ~11%.

## Expert-cache hit rate (Vulkan, llama-cli, one 5-topic prompt, 400 generated tokens) `[measured, single run each]`
Logs only show with `llama-cli -v` (server never prints the stats; `-lv 3` is not enough).

| cache MiB (share of expert slots) | decode hit rate | decode t/s | cpu-share |
|---|---|---|---|
| 4096 (~21%) | 87.4% | 33.8 | 0 |
| 9500 (~49%) | **94.5%** | 41.4 | 0 |
| 9500 | 94.5% | 33.2 | 0.5 |
| 9500 | 91.2% | 33.7 | 1.0 |

### What this means
1. **Routing is strongly skewed.** Half the experts in VRAM serve 94.5% of lookups, so a hot-set cache works. (Caveat: one prompt, 400 tokens, includes warm-up. Long varied chats may be lower.)
2. **Misses are not the decode bottleneck.** At 94.5% hit, ~18 misses/token x 1.9 MiB = ~34 MiB/token = ~1 ms at PCIe 5.0. Decode is 24 ms/token. The bandwidth floor for the GPU-resident part (~2.9 GiB/token at ~320 GB/s) is ~9-10 ms, i.e. ~100 t/s. **We're at ~40% of that ceiling, so the loss is elsewhere** (suspects: the per-layer GPU->CPU sync that reads the selected expert ids in `llama-moe-cache.cpp` `ggml_backend_synchronize`, 40x per token; Vulkan/RADV MMVQ efficiency for k-quants; hyper-connection and indexer ops; launch overhead). Needs a profile, not a guess.
3. **CPU-miss routing (patch P1 as written) is refuted:** it lowers decode by ~20%. Don't build it. Promotion/eviction policy is already good (CRF); async promotion would at best remove ~1 ms of 24.

## MTP (draft-mtp) on pin 4066b9d `[measured 2026-12-05; 6 varied prompts x 200 tokens, temp 0.7, cache 9000 MiB]`
**#30860 does not reproduce here** (Vulkan and HIP both load the draft context and run; ctx 4096, single slot). Harness: `ampere/bench/mtp.py`.

| Backend | MTP depth | decode t/s | acceptance |
|---|---|---|---|
| Vulkan | off | 40.4 | - |
| Vulkan | 1 | 46.9 | 80% |
| Vulkan | **2** | **48.3** (+19.5%) | 62% |
| Vulkan | 3 | 44.0 | 46% |
| HIP | off | 32.9 | - |
| HIP | 2 | 47.1 (+43%) | 63% |
Greedy sampling did not raise acceptance (48.0). Threads 4/6/8 = 47.5/48.3/42.2; KV f16 and FA off = 47.5 / 48.4. **None of these settings matter.** Depth 2 is the best setting, as Unsloth reports.

## Where decode time goes (Vulkan) `[measured + derived; some figures are estimates]`
- GPU busy ~79% (sysfs `gpu_busy_percent`) during decode; CPU threads are idle. The GPU is not starved.
- `GGML_VK_PERF_LOGGER` **asserts when the MoE cache is on** (`ggml-vulkan.cpp:16465`), so per-op timings were taken with `-cmoe` and no cache (dense GPU ops only, ~11 ms/token). Dense MUL_MAT_VEC kernels run at ~275-290 GB/s, i.e. **near the 320 GB/s bandwidth limit: kernels are fine.** Top costs: attn_qkv_gate q8_0 13%, lm_head q8_0 11% (0.5 GiB read each token), MoE router top-k 12%, hyper-connection post 9%.
- Cache misses cost: going from 9500 to 4096 MiB adds ~22.7 x 1.9 MiB misses/token and costs ~5.4 ms/token => **effective miss-upload speed ~8 GB/s, not the ~50 GB/s PCIe 5.0 allows** (host memory is pageable mmap, not pinned). At the 9500 MiB hit rate (94.5%, ~18 misses/token) that is ~4 ms of the 24 ms token.
- Rough budget per token at 41 t/s (24 ms): dense GPU ~11 ms + expert compute from VRAM ~2 ms + miss uploads ~4 ms + unexplained ~7 ms (per-layer id readback + sync, graph/launch overhead, cache bookkeeping). The unexplained part is an estimate by subtraction, not measured.

## Optimization round 1: pinned uploads (patches/0001) `[measured 2026-12-05; same 6-prompt harness, Vulkan]`
Root cause found in `ggml-vulkan.cpp` `ggml_backend_vk_set_tensor_2d_async`: when the source is not pinned host memory, each call stages through a buffer **and calls `ggml_vk_synchronize`**. The cache did this (a) once per missed-expert tensor (sources are the mmap'd model file) and (b) once per layer for the slot map (a pageable CPU buffer), even with zero misses.
Fix: copy missed experts into a pinned staging buffer first; allocate the slot maps in the device's pinned host buffer type.

| Config (cache 9000-9500 MiB) | before | after |
|---|---|---|
| Vulkan, no MTP | 40.4-40.8 | 46.8 |
| Vulkan, MTP depth 2 | 48.3-48.5 | **55.6** (per-prompt 52-60) |
| HIP, MTP depth 2 | 47.1-50.5 | 50.5 (no change; HIP has a different bottleneck) |
`LLAMA_MOE_CACHE_PROF=1` per layer-copy: upload enqueue 214 -> 64 us (memcpy 55 us of that); ids readback sync 37 us; plan 1 us. Greedy output is byte-identical with/without the patch (MTP off and depth 2).
Also measured, no gain: MTP depth 1/3 (52.8/51.5), `--spec-draft-p-min` 0.5/0.7 (47.7-52.1). Cache 10200 MiB gives 56.9 but leaves ~2.3 GiB VRAM free (< 2.5 GiB reserve), so not used.
A single easy prompt in `llama-cli` hit 60.3 t/s; the honest mean across varied prompts is 55.6. Not re-measured: long-context decode, HIP prefill, quality on thinking-mode outputs.

## Where a decode token goes now (Vulkan, no MTP, 45 t/s = 22 ms/token) `[measured with LLAMA_MOE_CACHE_PROF=1]`
12119 layer-copies over ~296 tokens (41 per token):
- gap between consecutive cache lookups (GPU compute + submit + wait for ids): **480 us/layer** = 19.7 ms/token
- cache code per layer: ids readback sync 34 us + upload enqueue 31 us (memcpy 28 us) = **65 us/layer** = 2.7 ms/token
- Expected pure GPU time per layer (dense ~270 us + VRAM experts ~50 us) is ~320 us, so **~160 us/layer (~6.5 ms/token) is round-trip latency**: 40 sequential GPU->CPU->GPU dependencies per token. Bandwidth tuning cannot remove it.

## Zero-copy experiment (experts of layers 20-40 in pinned host memory, `--load-mode none -ot ...=CPU`) `[measured]`
Result: 35 t/s, process CPU 66%, GPU busy 12%. **The scheduler runs CPU-buffer experts on the CPU even when the memory is pinned**, so this is not GPU zero-copy. (GPU reads of host memory would need a scheduler/buffer-type change; Vulkan `buffer_from_host_ptr` is also false, so the mmap'd file can't be imported as-is.)

## GPU mode (patches/0002) `[measured 2026-12-05; Vulkan, RX 9060 XT; 6-prompt harness, 200 tokens, temp 0.7 unless noted]`

What it is: a decode graph runs as **one GPU split** (it was 82 splits). Cold experts are read in place from pinned RAM over PCIe, and repeated misses are promoted into VRAM between steps. Details are in patches/README.md and ARCHITECTURE §13.

| Config (cache MiB) | no MTP | MTP d2 | MTP d3 | Notes |
|---|---|---|---|---|
| Dynamic cache + 0001 (9000–9500) | 46.8 | 55.6 | – | previous best |
| GPU mode, static hot map, no promotion (9500) | 44.5 | 51.2 | – | misses cost 23 µs per matmul at PCIe rate |
| GPU mode + promotion, LRU region of 768, duplicate copies (9500) | 53.5 | 62.2 | – | **VRAM 14.26 GiB used: over the 2.5 GiB reserve. GTT 15.18 of 15.2 GiB: unsafe** |
| GPU mode + promotion, swap/CRF (9500) | 51.8–52.0 | 58.9–59.7 | – | GTT 10.3 GiB |
| **GPU mode + CRF + draft vocab 64k (9000, reserve-compliant)** | **51.2** | **61.0** | 54.4 | VRAM peak 13.76 GiB, GTT 11.2 GiB |

- **Correctness:** greedy output is byte-identical to the dynamic cache (France/transistor/French Revolution prompts, with and without MTP). The draft-vocab cut changes the acceptance rate (0.616 → 0.604), not the output.
- **Warm hot set** (`LLAMA_MOE_CACHE_DUMP` → `LOAD`, saved at exit), same prompt with no MTP: 48.4 t/s cold, 55.9 t/s warm. Through `ampere run` (chat, MTP, default sampling): 54 t/s on the first request, **71.7 t/s** on the repeated request.
- **Per-token GPU time** (no MTP, perf logger) is 18.8 ms:
  - dense Q8_0 matvecs 9.3 ms. These run at the bandwidth roofline: lm_head 540 MB in 1.77 ms ≈ 306 GB/s.
  - hot experts 2.5 ms, cold experts 1.4 ms, small ops about 5 ms.
  - Decode is now GPU-bound (wall time 19.3 ms).
- **MTP cycle** (LLAMA_TIMELINE, 2.42 tokens per cycle) ≈ 37–39 ms:
  - verify (3 tokens) 24 ms GPU: dense 10, cold experts 7.2, hot 2.7.
  - draft context 3 calls, 8.6 ms total. The vocab cut takes about 1.3 ms of the 1.8 ms lm_head cost out of each call.
- **PCIe:** GPU reads of pinned memory top out at **26.6 GB/s** on PCIe 5.0 x16, for any quant type and for cached vs uncached (write-combined) memory. So the cost of a cold miss is fixed by the platform.
- **GTT failure mode:** pinned memory above about 14 GiB (GTT total 15.2) gives "Not enough memory for command submission" and the device is lost. This happened twice: once with 0.5 GiB of extra VRAM experts on the 15.2 GiB layout, and once with the cache at 9000 on the duplicate layout. The desktop survived both times. The swap layout plus the planner's GTT check prevent it.

### GPU mode follow-ups `[measured 2026-12-05]`
- **Prefill.** Batches of 33+ tokens now also read the bank plus the pinned cold experts in place. Before, they used upstream's offload, which copies 19 GiB of mmapped experts per ubatch; with about 11 GiB of RAM pinned, the page cache can't hold those.
  - 3,160-token prompt: dynamic 648 t/s, GPU mode before the fix 401, after **977**.
  - 6,909-token real document: dynamic 356, GPU mode **570**, output byte-identical.
  - Prompt batches don't trigger promotions.
- **Cold misses through the matrix path** (`mul_mm_id` instead of `mul_mat_vec_id` for verify batches): no faster, and the numerics differ. Reverted.
- **`-np 1`:** VRAM peak 13.58 GiB at a 9200 MiB cache (the default 4 slots used about 200 MiB more). Speed unchanged: 51.5 without MTP / 60.9 with MTP d2. The planner now passes `-np 1`.
- **No map file:** GPU mode starts with the bank filled evenly across layers and adapts. Same prompt three times: 43 → 56 → 61 t/s (no MTP). Pinned memory 10.7 GiB.

## Lossless round 3: all measured, none kept `[measured 2026-12-05; Vulkan, GPU mode, cache 9000, MTP d2 unless noted]`
Baseline for this round: 6-prompt harness (temp 0.7) **60.2–60.7 t/s with MTP d2, 50.9–51.2 without**. The greedy checks use 3 prompts × 500 tokens and compare output md5 sums.

**Where an MTP cycle goes** (perf logger, `LLAMA_TIMELINE`, about 42 ms per cycle, 2.34 tokens per cycle):
- **Target verify, 3 tokens: about 31 ms.**
  - Cold experts about 11 ms. This is PCIe-bound. Three tokens read about 2.8× the bytes of one token, because they mostly route to different experts.
  - Hot experts about 4.5 ms, dense matvecs about 10 ms, lm_head 1.85 ms.
  - Small ops about 1641 Vulkan barriers per graph at about 2 µs each. The hyper-connection chain alone has 7 barriers per sublayer.
- **Draft side: about 8.8 ms.** It is 3 decodes: the catch-up over the 3 verify tokens, then draft steps 0 and 1.
- **CPU gaps: about 0.7 ms before each decode.**

Measured negatives, so they are not tried again:

| Idea | Result | Kept? |
|---|---|---|
| Target sampling on the GPU (`-bs`) | output identical; speed unchanged (62.2 → 62.4 greedy) | no; CPU sampling isn't the gap |
| MTP layer experts (blk.40) in `Vulkan_HostW` | draft timings unchanged; slightly slower | no; they were not a CPU split |
| **Dedup of shared experts in multi-token `mul_mat_vec_id`** (new mmvq ID pipelines with NUM_COLS = tokens; the workgroup that first uses an expert computes all its tokens from one weight read) | `test-backend-ops` MUL_MAT_ID all pass and greedy output is byte-identical. But cold-expert time is unchanged (460 vs 434–519 ms per perf window) and hot is slightly slower. 25% of verify cold pairs are duplicates (43,945 pairs, 32,836 unique), so the duplicate reads must already have been served from cache. | no (reverted) |
| **Deferred MTP catch-up** (`process()` records the verify batch; `draft()` decodes the accepted rows plus the first draft token in one decode, and rejected rows are never decoded) | Greedy output and acceptance identical; draft side 8.8 → 7.6 ms per cycle; 6-prompt bench **+0.3–0.5 t/s** (60.7/60.9 vs 60.2/60.7) | no; under 1%, not worth about 100 lines (reverted) |
| `LLAMA_MTP_DRAFT_VOCAB` 32768 / 49152 | 58.4 / 60.4 (65536: 60.7) | 65536 stays |
| `GGML_VK_FORCE_MMVQ=1` (q8_1 activations for 1-token matvecs too; not bit-identical) | 58.6/58.4 MTP, 49.4/48.9 no MTP: **slower** (a greedy-test +4% was noise) | no |
| `GGML_VK_DISABLE_MMVQ=1` | 61.2 mean greedy (vs 62.2) | no |

**Left on the table** (lossless, each needs new kernels, estimated ≤ 5% each):
- Fusing the hyper-connection elementwise chains. About 150 of the 1641 barriers per graph could go, for example `scale → sigmoid → scale → hc_post` with the merged `down_inject` layout.
- Trimming host gaps between decodes (about 0.7 ms each).

**Conclusion:** at 60–61 t/s mean (about 70 warm) the remaining lossless headroom on this card is small. Larger steps need fewer bytes per token: re-quantized dense weights, a smaller expert quant, or more VRAM for the bank (for example by moving the monitors to the iGPU).


## Round 4: planner-exact A/B bench, IQ4_XS `[measured 2026-12-05; Vulkan, GPU mode, MTP d2, ctx 32768, -np 1]`
Harness: `python3 -m ampere.bench.ab` (`./ampere.sh bench`), raw data in `bench/ab.jsonl`. It runs the planner's flags and env
exactly, starts every run from a frozen copy of the hot map (`bench/snap-*.bin`, never dumped), runs 6 chat prompts × 256 tokens
× 2 repetitions with fixed seeds, and records an md5 of all outputs plus the VRAM and GTT peaks. Run-to-run noise is about ±1 t/s;
`tg_last` (second repetition) is the steady state.

Result of the kept changes: **64.1 → 68.6 t/s mean (66.2 → 70.7 in the second repetition)**, prefill 555 → about 730 t/s, same output.
UD-Q4_K_M under the new planner: 55.0 t/s (1 repetition, cache 8448, GTT 11.5 GiB). Spares stay at 6 there, because 16 would pin
11.7 GiB, beyond the 11.2 measured stable.

Starting point (UD-IQ4_XS, cache 8704): **64.1 t/s**, hit rate 88%, **10 promotions per step**, prefill 555 t/s at 7.3k tokens.

| Change | Result | Kept |
|---|---|---|
| Expert IDs: one pinned copy queued behind the graph instead of 40 blocking reads | after_compute 2225 → 1108 µs; 63.8 → 65.7 t/s; md5 identical | yes |
| `LLAMA_MOE_CACHE_SPARE` 6 / 16 / 32 | 66.1 / **67.8** / 67.5 t/s; GTT 8.65 / 9.3 / 10.3 GiB | 16 |
| `LLAMA_MOE_CACHE_PROMOTE` 3 / 4 (default 2) | 66.9 / 65.3 | no |
| Planner VRAM model from the GGUF (dense 2.05 GiB for IQ4_XS, not 3.3; KV 13 KiB/token; desktop use subtracted) | cache 8704 → 8960; peak 13.15 GiB (2.77 free); hit 90.4%; steady state +0.9% | yes |
| Overhead allowance 0.45 → 0.30 GiB (peaks were 0.3–0.45 GiB below the prediction) | cache 9216; VRAM peak 13.29 of 15.92 (2.63 free); **68.6 t/s mean, 70.7 steady**, md5 identical | yes |
| `-ub` 512 / 1024 / 2048 | prefill 568 / **723** / 928 t/s; VRAM peak +0 / +0.26 / +0.8 GiB; decode unchanged at 1024 | 1024 |
| n-gram self-speculation on chat: off / ngram-simple / ngram-mod | 68.2 / 68.0 / 67.0 (output identical) | ngram-simple (+15% on code edits) |
| Background promotions (own transfer-queue batches the graphs don't wait for; staged writeback → upload → publish) | after_compute 970 → 380 µs, but decode 66.3 → 66.6 (noise); hit rate −1 point | no (reverted) |

**PCIe microbenchmark** (`pinned host → VRAM`, 1 GiB): shader copy 25.5 GB/s, `mul_mat_vec` Q4_K reading host weights 26.8,
DMA (transfer queue) 28.4 host→VRAM and 28.6 VRAM→host, DMA in 0.5 MiB pieces 19.2; VRAM `mul_mat_vec` 292 GB/s. The link is
PCIe 5.0 x16 and the IOMMU is in passthrough mode, so about 28 GB/s is this platform's limit for GPU reads of system RAM. No
kernel or copy engine gets cold experts in faster, and background promotions only move the same bytes over the same link.

**Re-quantized dense weights** (`./ampere.sh quantize`, perplexity on AMPERE's docs with 512-token chunks; imatrix from llama.cpp's docs):

| UD-IQ4_XS variant | PPL | Δ | decode t/s (mean / steady) |
|---|---|---|---|
| original | 8.753 | – | 68.6 / 70.6 |
| dense → q4_K, imatrix | 8.783 | +0.3% | (same types as below: 77.8 / 78.4) |
| dense + output → q4_K, imatrix | 8.884 | +1.5% | 79.1 / 81.7 (cache 9728); 73.5 / 79.0 with the map repair (cache 9472) |
| dense → q4_K, no imatrix | 9.276 | +6.0% | 77.8 / 78.4 |
| dense + output → q4_K, no imatrix | 9.388 | +7.3% | 78.7 / 77.3 |

The speedup has two parts: fewer dense bytes per token, and 0.4–0.5 GiB more VRAM for the expert bank (hit rate 89 → 92–93%).
MTP acceptance drops a little (0.579 → 0.55–0.56). The first perplexity runs (6.33 / 6.95) used a different text and are not comparable.

**Bug found:** a model without its own hot map loaded the profile's Q4_K_M seed. That seed's slots don't fit the IQ4_XS banks,
which left about 2,600 slots empty and pinned 12.8 GiB of GTT (device-lost happens near 14). The engine now repairs such maps
(GTT 8.65 GiB).

## DFlash2 (2026-12-06)

Draft: RadixArk/Qwen4-35B-A3B-Dflash2 @ cb9d9b2 [from source: https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2]. It is a 5-layer, 395M-parameter DFlash2 model with block 8 that taps target layers [20,24,28,32,36] (converter ids). It was converted with the pinned converter plus PR #33695: `./ampere.sh dflash2`.
Setup: IQ4_XS + q4_K dense/output file, Vulkan, GPU mode, ctx 32k, `-ub 1024`, 6 prompts × 400 tokens (q.py: code, explainer, math, story, C code, list), reasoning off unless noted. Each run is a single pass, so expect about ±3% noise. [verified 2026-12-06]

| config | bank MiB | temp 0 | temp 0.7 | notes |
|---|---|---|---|---|
| MTP d2 + ngram-simple (default) | 10496 | 88.7 | 92.8 | VRAM 13.64 GiB |
| DFlash2 BF16 n7, **stream-mean capture (pin as-is)** | 9000 | 57.0 | – | acceptance 0.14–0.22: wrong tap |
| DFlash2 BF16 n7, attn-mix capture (PR #33695) | 9000 | 75.5 | 77.4 | code/math 107–114; prose 49–63 |
| DFlash2 BF16 n4 | 9000 | 87.6 | 89.9 | |
| DFlash2 BF16 n7 p-min 0.5 | 9000 | 87.7 | 90.2 | |
| DFlash2 BF16 n4 p-min 0.3 | 9000 | 87.9 | 87.6 | |
| DFlash2 **Q8_0** n4 | 9000 | 89.6 | 92.0 | same text as BF16; VRAM −0.35 GiB |
| DFlash2 Q8_0 n4 + ngram-simple | 9000 | 87.2 | 92.0 | n-gram rarely hits on these prompts |
| DFlash2 Q8_0 n4, draft `-ub` 128 | 9000 | 89.8 | 92.0 | draft compute 979 → 123 MiB, VRAM 13.21 → 12.36; prefill 872 t/s both |

Through `./ampere.sh run` (planner settings, thinking on, temp 0.7, two passes each):
- MTP: 89.0 and 92.1 t/s.
- `--dflash2`: 94.4 and 95.8 t/s, with a bank of 9728 MiB, VRAM 13.10 GiB and prefill 911 t/s.

Findings:
- The tap matters most. Upstream's qwen4exp hands DFlash drafts the mean of the 4 hyper-connection streams, but this draft was trained on the attention-mix input. PR #33695 fixes that.
- Wide drafts lose on prose (acceptance of about 0.2 at n7), and each verified token on this machine can pull cold experts over PCIe. n4 is the best average.
- By task, DFlash2 is +20–30% on code and math and −15–25% on prose against MTP. With thinking on (the default in `ampere run`) it is +4–6% overall.
- Draft VRAM: weights 401 MiB (Q8_0) + KV 11 + compute 123 (at draft ubatch 128) + feature buffer 80 + target capture 33 = 0.64 GiB.
- Greedy outputs differ between some configs, for example after about 100 tokens in the n7 p-min 0.5 run. This is batch-shape numerics (a different verify width changes the matmul reduction order), which MTP configs show as well. It is not a draft correctness bug, but it means the md5 identity check is only meaningful at a fixed verify width.

## ROCm 10.2 / HIP (2026-12-06, branch `rocm`)

ROCm 10.2.0 (HIP 7.17, AMD clang 24) is the newest stable release [from source: https://rocm.docs.amd.com/en/latest/about/release-notes.html] and was already installed. Setup: IQ4_XS + q4_K dense file, planner settings, `./ampere.sh bench` (2 reps × 6 chat prompts, 256 tokens, temp 0.7), bank 9984 MiB on both backends. [verified 2026-12-06]

| | Vulkan | HIP |
|---|---|---|
| decode, MTP d2 + ngram-simple | **87.5 t/s** (VRAM 13.32) | 54.0 t/s (VRAM 13.69) |
| decode, DFlash2 n4 | – | 44.3 t/s (acceptance 0.40) |
| prefill, 7.3k tokens | **833 t/s** | 722 t/s |
| hit rate | 93.0% | 93.0% |

- HIP GPU mode with no drafting reaches 36–38 t/s, the same as HIP's dynamic cache (39–41). The cache isn't the limit: after_compute is 0.45 ms per step, and the cold reads are about 2 ms per token.
- HIP graphs are on and reused (3 graphs per step). The graph splits are the same on both backends (2 per decode step).
- Decode is about 6,100 nodes per step. The HIP backend's per-op cost and its slower RDNA4 matvec kernels explain the gap. `test-backend-ops perf`, 4096×14336, 1 token, cache-resident: q4_K 64 vs 40 µs, q6_K 119 vs 91, IQ4_XS 48 vs 39, q8_0 173 vs 168 (ROCm vs Vulkan).
- `rocprofiler` isn't installed (it needs sudo), so there's no per-kernel breakdown.
