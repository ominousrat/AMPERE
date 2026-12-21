# ADR-0008: Prompt processing: streamed experts, larger tiles, matrix-core kernels

- **Date:** 2026-12-21
- **Status:** decisions 1 to 3 and 6 accepted, measured on the RX 9060 XT. Decision 4 **proposed**: compiled and checked on
  a CPU emulator, never run on the GPU. Decision 5 accepted (test tool).
- **Scope:** prompt batches (`ae_engine::batch`, `engine/src/batch.hip`). Decode kernels are unchanged.

Setup unless stated `[verified 2026-12-21]`: `UD-IQ4_XS` + `HQ3-LDLQ`, `Q4_K` dense, `Q5_K` DFlash2, ctx 16384, ubatch 4096,
KV `q8_0`/`q4_0`, reserve 1.3 GiB.

## Decisions

1. **Experts that live in RAM are streamed into VRAM ahead of their layer** (`ps_begin`, `ps_pump` in `engine.hip`;
   `AE_PP_STREAM=N` sets the smallest batch, default 896, 0 disables). The expert GEMMs read an expert once per 64 tokens,
   over PCIe at about 10 GB/s: ~470 of the ~860 ms the experts of a 4096-token batch took. The copies go into batch buffers
   that are idle at that point (`b_emb`, the tail of `b_ple`, `b_plekv`), so they cost no VRAM. Each layer's copy starts
   with a long kernel (recurrence or attention), because short launches beside a running copy can take 50 us longer.
2. **64-token expert tiles from 288 tokens** (was 544). The 16-token tiles decode the weights four times as often.
3. **No launches of 128 k or 128 k - 1 blocks** (`pad1`, `pad_x`). The card notices the end of such a launch only at the
   next ~14 us poll, or after ~60 us beside a running host copy, whatever the kernel does. One extra block that returns at
   once avoids it. A 32-token batch had about 120 such launches (stream mixing and expert sum of every layer) `[from source]`.
4. **Proposed: prompt kernels on the matrix cores.** Ordinary launches with bounded loops: no block waits for another one.

   | File | Replaces | Idea |
   |---|---|---|
   | `pattn.hpp` | `attn_g_k` | K Qᵀ and P V as 16x16x16 products, 16 tokens x 8 heads per block; the old kernel is scalar |
   | `pgemm.hpp` | `gemm_k`, `gemm_moe_k` with 64-token tiles | 128 rows x 256 tokens per block: weights are decoded 4x and activations loaded 2x less often |
   | `pgemm.hpp`, `hc_up_mix_k` | GEMM + `hc_mix_k` | one kernel; the gates (32 KB per token) never go through memory |
   | `pgdn.hpp` | `gdn_rec_cs_k` | per-token factors computed once per head, all column sums in one butterfly, the next token loaded early |

   The headers are not included by the engine yet. `engine/test/prompt_test.hip` compares them with the production kernels
   on small shapes, stops at the first mismatch, and then times them at 4096 tokens.
5. **A CPU emulator for kernel tests** (`engine/test/emu/run.sh`, ~45 s, no GPU). It compiles the kernel headers as C++ and
   runs every thread of a block as a fiber: barriers, lane exchange, WMMA, LDS filled with NaN patterns, unmapped pages behind
   every buffer, three thread orders, undefined-behaviour checks. It reports a missing barrier as a wrong result or a deadlock
   instead of hanging the desktop. It says nothing about speed, and it does not test the GPU compiler. `t_mattn` runs the
   GPU-proven decode attention to validate the emulator itself.
6. **`engine/build.sh` compiles its five units side by side**: 143 -> 68 s, ~3 GB of RAM at the peak, byte-identical library.
   `AE_JOBS=1` restores one after the other.

## Results of decisions 1 to 3 `[verified 2026-12-21]`

Two users end to end, prompts of 6,100 and 5,200 tokens: **1,480-1,560 -> 1,700-1,800 t/s (+13 to +17%)**.

| Change | Batch | Speed |
|---|---|---:|
| Streaming | ubatch 4096: 4096 tokens | +16.2% |
| | ubatch 4096: 1024 / 896 / 768 tokens | +4.3 / +2.6 / +0.7% |
| | ubatch 4096: 640 / 512 tokens (off by default) | -2.5 / -6.4% |
| | ubatch 2048: 2048 / 1500 tokens | +8.4 / +3.6% |
| | ubatch 1024: 1024 / 800 tokens (800: off by default) | +2.2 / -2.7% |
| | no draft model: 4096 / 1000 tokens | +12.4 / +3.4% |
| | `AE_CACHE=0`: 4096 / 1000 tokens | +13.3 / +5.0% |
| 64-token expert tiles | 288 to 512 tokens / 256 tokens (off) | +19 to +28% / -1.4% |
| Block counts | wide verify of 32 tokens | 51.98 -> 49.61 ms |
| | wide verify of 28 to 31 tokens | unchanged |

- Streaming and block counts do not change a bit of the logits. The larger tiles change the order of additions for 288 to 543
  tokens: KL 0.020, top-1 93.1% over 144 positions. That is this model's usual noise (ADR-0004): splitting the same prompt
  differently in the old engine gives KL 0.016 to 0.025 and top-1 94 to 95%.
- With `AE_QSA=0`, logits, both users' replies and the wide verify are identical between the old and the new build.
- Unit tests: 100 of 100.

## Expected from decision 4 `[estimate]`

Time per 4096-token batch today `[verified 2026-12-21]`, against instruction and bandwidth counts of the new kernels:

| Part | Now | Estimate |
|---|---:|---:|
| Dense GEMMs | 608 ms | 250-300 |
| Experts | ~505 ms | 200-250 |
| Recurrence | 321 ms | 80-110 |
| Hyper-connections, norms | 311 ms | 150-200 |
| Attention with 0 / 4k / 8k tokens before the batch | 291 / 851 / 1,419 ms | 120-200 at 8k |

Together about 2x on short prompts and 2.5x at 8 to 12k tokens. Treat these as targets until `prompt_test` has run.

Checked on the emulator `[verified 2026-12-21]`: GEMMs (340 comparisons), recurrence (72) and hyper-connections (20) bit-identical
to the production kernels; attention against an f64 reference in 56 shapes x 4 cache formats, worst error 1.1e-3. The test program
passes there with tiny sizes in all three thread orders. All kernels fit their registers without spills, except `Q6_KR` weights
with 256-token tiles, which therefore use 128.

## Open

- **First GPU run of `prompt_test`: ask the owner** (rule in STATUS.md). After it: pick tile sizes by the timings, wire the
  kernels into `bk::attn`, `bk::gemm`, `bk::gemm_moe`, `bk::gdn_rec` with a size threshold and an off-switch, compare logits.
- **Temperature 0 is not repeatable beyond ~2,000 tokens of context** `[verified 2026-12-21]`. At 5,200 tokens every repeat of the
  same decode step differs (largest logit difference 0.48 to 0.72); at 1,000 tokens, or with `AE_QSA=0`, 24 of 24 steps are
  identical in 5 repeats. Cause `[from source]`: `qsa_select` fills its 512 pools with atomic counters, so near-ties at the cut are taken
  in arrival order. A prefix sum over per-thread counts would fix it. It is a megakernel change: standalone test and owner OK first.
- **Stalled draft launches** (ADR-0007): unchanged. The test that provokes them still needs the owner's OK.

## Rejected

- **Streaming batches below 896 tokens:** the copies cost more than the repeated reads.
- **Prefetching cold experts during decode:** RAM reads cost about 0.5 of 22.8 ms per launch.
