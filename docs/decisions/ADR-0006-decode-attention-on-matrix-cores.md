# ADR-0006: Decode attention on the matrix cores, one-kernel expert-table updates

Status: ACCEPTED (2026-12-21). Extends ADR-0004 / ADR-0005. Measured on RX 9060 XT with the owner's settings
(`--ctx 65536 --ubatch 4096 --vram-reserve 1.2`, KV `q8_0`/`q4_0`, DFlash2 n_max 3, wide verify 16) `[verified 2026-12-21]`.

## Context: where the time goes (profile, 2026-12-21)
Owner request: "make it even faster, check what eats into tokens/s".

**Decode step (megakernel, `AE_TRACE=1 AE_TRACE_NT=4`), 4 tokens:**

| Phase | 400 ctx | 10.4k ctx |
|---|---|---|
| Whole step | 14.6 ms | 17.0 ms |
| MoE `topk+gate_up` + `down` | 5.8 ms | 5.7 ms |
| hc mixer (4 phases per layer) | 3.0 ms | 3.0 ms |
| GDN (qkvz / core / out) | 3.4 ms | 3.4 ms |
| **Attention `attn_split`** | **0.34 ms** | **2.75 ms** |
| `output` | 0.97 ms | 0.98 ms |

- The MoE phases read ~240 GB/s, close to the card's bandwidth.
- The hc phases run at ~2.5× their weight-read time; they are latency- and barrier-bound and already split-K.
- Attention was the only phase that grows with context. It ran at ~31 GB/s against ~8.6 MB of KV per layer.
- It was bound by instruction issue, not memory. Taking out the 32-lane reductions saved 26% of it; taking out the PV FMAs saved 22%. Tile size U 4 → 8 changed nothing.
- About 145 VALU instructions per (position, wave): consistent with 5 waves per SIMD at 1 IPC.

**Wide verify pass (15 tokens, 10.4k ctx), `AE_LOOPT=1`:**
- ~6 ms before the layer loop on every pass after a decode step. `apply_table_updates()` did 3 copies and a stream sync per staged expert-table move, and there were 64 moves after a decode step's promotions.
- ~41 ms in the loop, ~1.4 ms in the head.
- Dense GEMMs at n = 15 are 12.3 ms against a 3.9 ms bandwidth floor (standalone `engine/test/gemm_bench.hip`).
- The MoE GEMM is ~2.2× off its floor, partly bound by the HQ3 dequant ALU.
- Every kernel costs ~4 µs on the GPU even when empty; a pass issues ~1450 of them.

## Decision

### 1. Decode attention on WMMA (`engine/src/mattn.hpp`, used by `attn_unit` in `mega.hip`)
- One block (8 waves) per (kv head, split), as before. It handles the kv head's 8 query heads × up to 4 tokens as WMMA rows: R = 8 N rows, 1–2 row tiles.
- Per tile of 16 cache positions:
  1. **Decode.** K/V rows become f16 LDS tiles. The next tile's raw loads are issued before this tile's math.
  2. **QK.** WMMA, with the 16 head-dim steps split over the waves; partial tiles go to LDS.
  3. **Softmax.** 8 threads per row sum the partials, mask, and update the online max/sum.
  4. **PV.** WMMA into f32 accumulators, rescaled per row.
- 4 block barriers per 16 positions; the old loop had 8.
- Output is the same partial as before (unnormalised acc, max, sum), so `attn_merge` is unchanged.
- LDS: `mattn::Scratch` is 26.1 KiB in the `Smem` union. The block grows from 25,984 to 29,712 B and still fits 4 blocks/CU (40 blocks).
- **Gated at 1024 cache positions (`AE_MATT_MIN`).** Below that, both paths take ~30 µs a layer, and short contexts keep the FMA loop's exact results. Short-context benchmark output is byte-identical to before.
- **Opt-out:** build with `AE_CFLAGS=-DAE_MATT_WMMA=0`.
- **Numerics:** q, K, V and P enter as f16, with f32 accumulation. Teacher-forced logits at 10.4k ctx, 160 tokens:

| Comparison | Top-1 agree | KL mean | KL max |
|---|---|---|---|
| Old megakernel vs WMMA | 100% | 1.7e-5 | 5.1e-4 |
| Old megakernel vs batched path (existing gap) | 100% | 1.8e-5 | 1.3e-3 |
| WMMA vs batched path | 100% | 1.5e-5 | 4.7e-4 |

  The WMMA path is closer to the batched path than the old loop was. Greedy text can differ at near-ties beyond 1024 positions.
- **Tested standalone first.** `engine/test/mattn_test.hip` covers 792 cases against an f64 reference:
  - N 1–4 and nt ≤ N;
  - KV types q8/q4, q8/q8, f16/f16, q4/q4;
  - ragged tails, 1-position ranges, splits a token cannot see, q amplitudes 0.5 and 3.

  Worst relative error is 9.7e-4. Standalone timing at 10.4k positions, 4 tokens, 40 blocks: 67 µs a layer.

### 2. Expert-table moves in one kernel (`apply_table_updates`, `engine.hip`)
- `tab_upd_k` applies the staged list straight from the mapped input block, as the megakernel's phase 0 does.
- **Measured** (4 alternating runs, 10.4k ctx):
  - "pre" segment: 5.8 → 0.25 ms;
  - wide15 pass: 48.4 → 46.0 ms.
  - The loop gets ~3 ms slower, because the promotions' expert copies now overlap it instead of finishing during the sync.
- Batch logits are identical to before (repeated runs).

### 3. Diagnostics kept
- `AE_LOOPT=1` prints a batch's wait / pre / loop / post times.
- `AE_GRAPHTEST=1` now times capture, exec update and replay, with scratch reserved up front (`bk::gemm_reserve`, `bk::attn_reserve`).
- `engine/test/gemm_bench.hip` times the dense and MoE GEMMs at verify widths.

## Results (A/B against `main`, alternating runs, `tools/bench_wide.py`)

| Run | Code | Prose | Edit |
|---|---|---|---|
| Long ctx (10.4k-token history), main | 159 / 161 | 122 / 125 | 250 / 262 / 249 / 276 |
| Long ctx, this change | 183 / 184 / 186 | 131 / 132 / 133 | 277 / 262 / 276 / 263 / 279 / 265 |
| Short ctx, main | 189 | 137 | 273 / 279 |
| Short ctx, this change | 189 | 137 | 277 / 282 (output identical) |

- Megakernel step at 10.4k ctx: 4 tokens 17.35 → 15.8–16.1 ms; 1 token 10.5 → 10.3 ms.
- Attention per layer: 274 → 122–163 µs (4 tokens) and 110 → 84 µs (1 token).
- The code row at long ctx also includes a near-tie text change: 93 vs 99 tokens, different docstring examples.
- Benchmark data: `bench/wide_user_long_mattn.json`, `bench/wide_user_long_tabupd.json`.

## Rejected (measured, not kept)
- **Deeper staged loads in the small-batch GEMM tile** (S = 2 or 4 K-steps per barrier, bit-identical). Dense shapes got no faster: 12.4 / 12.25 / 14.9 ms for S = 1 / 2 / 4. The MoE GEMM got 2× slower at S = 4, because more LDS means fewer resident blocks.
- **HIP graph for the wide pass.** Re-capturing plus `hipGraphExecUpdate` costs ~0.75 ms of host time per pass. Replay saved only 1–3 ms of the ~35–41 ms loop: ROCm still dispatches each node separately.
- **Split-K partials added in the GEMM's last block**, replacing the separate `split_sum` kernel.
  - It was bit-identical in every standalone test, including 300 mixed back-to-back GEMMs, and saved ~0.6 ms per wide pass.
  - Inside the engine it gave intermittent NaN / wrong logits on 4-token batches after a checkpoint load: 5 of 6 runs bad. Turning it off was clean in every run. Agent-scope loads of the partials did not fix it.
  - The cause was not found; it was backed out. Do not retry without finding it.
- **Megakernel attention tile U = 8 (FMA loop):** no change, 277 vs 275 µs.

## Next candidates
- **Wide-pass GEMMs.** Dense GEMMs are 3× and MoE GEMMs 2× off the bandwidth floor at n ≤ 16. One option is an int8-WMMA path on the raw HQ3/Q8 codes, with scales applied to the accumulators. That is a numerics change and needs its own ADR.
- **Batched prefill attention** (`attn_g_k`) can use the same WMMA tile; it was 788 ms per 4096-token chunk at 10k.
- **Kernel count in the wide pass** (~1450 × ~4 µs).
