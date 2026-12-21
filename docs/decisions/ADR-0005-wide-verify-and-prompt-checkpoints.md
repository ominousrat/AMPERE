# ADR-0005: Wide draft verification on the batched path, HybridDraft recovery, prompt checkpoint pool

Status: ACCEPTED (2026-12-21). Extends ADR-0004. Measured on RX 9060 XT `[verified 2026-12-21]`, see Results.

## Context
- Code edits were not faster than normal code with `HybridDraft` (DFlash2 + n-gram). Two causes:
  - **No recovery in `HybridDraft`.** With `prior=0.85`, `alpha=0.20`, `min_p=0.70`, one rejected n-gram draft drops `p[4]` to 0.68. Nothing ever raised it again, so n-gram drafts of that length stayed off for the session. An edit benchmark showed 52 draft launches with HybridDraft against 51 for pure DFlash2 `[from owner's analysis]`.
  - **Narrow verification.** The megakernel verifies at most `mk::TMAX = 4` tokens per launch. Skipping the 1.5 ms draft launch on a verbatim span saves only about 9%. Big edit speedups in llama.cpp come from verifying 8–16 copied tokens in one pass.
- The prompt cache kept one recurrent-state checkpoint per slot (the previous prompt minus its last token). The 30 GDN layers cannot rewind. So editing an earlier message, or starting another chat with the same system prompt, re-prefilled from token 0.

## Decision

### 1. HybridDraft recovery (`ampere/native/draft.py`)
- Below `min_p`, an n-gram match is passed over but counted, and every `probe`-th one (default 6) is still tried. One fully accepted probe lifts 0.68 to 0.744, back over `min_p`.
- Matches of length 3 are allowed with their own prior (0.6, below `min_p`), so they are only probed until they prove themselves.
- Draft length: the DFlash2 block length (3), or longer when the engine verifies wide and the measured launch costs make it pay (`best_draft_len` over `LaunchCost`).

### 2. Wide verification on the batched path (`engine/src/engine.hip`, `AE_WIDE_VERIFY`, default 16)
- Verifies of 5..16 tokens go through `batch()` on a **separate 16-row arena** (`BatchArena wa`, swapped into the batch members for the call).
- `ov_revert()` is skipped, so the idle-arena overlay expert cache (ADR-0004 §2) in the big arena stays live. Reusing the prefill arena would evict 574–1148 overlay experts on every verify.
- **Rollback.** `batch()` reads ring slot `s` and writes `s+1`, leaving `s` intact. When only `m < n` tokens stand, `accept(m)` rewinds history and slot to `s` and replays the kept prefix:
  - `AE_WIDE_REPLAY=mega` (default): megakernel launches of up to 4 tokens, no head.
  - `AE_WIDE_REPLAY=batch`: one batched pass.
  - Replaying costs one extra pass. Storing per-token recurrent snapshots would avoid that, but costs about 63 MiB of VRAM per token for 16 tokens.
- **DFlash2.** `df_catch_up()` first injects the feature-ring positions that n-gram steps left out of the draft KV. Then the batched pass injects its own positions, with no hole between them.
- **No new device code**: the batch kernels already run at small n in prefill tails, and the replay is the ordinary decode launch.
- **Cost**: about 25 MiB of VRAM for the second arena and its 16 logit rows, roughly 15 experts.
- **Numerics**: batched rows use f16 operands (KL 1e-4..2e-3 against the megakernel, accepted in ADR-0003). Greedy output can differ from the megakernel path on near-ties.
- `ae_verify_max` now reports 16, and `ae_wide_stats` adds counters. `AE_WIDE_VERIFY=0` restores the old engine. CLI: `--wide-verify N`.

### 3. Prompt checkpoint pool (`ampere/native/gen.py`, engine `ae_state_save/load/drop` ids 0..4095)
- Each generator keeps up to `n_ckpt` (default 4, `--prompt-ckpts`) recurrent-state checkpoints in host RAM (about 63 MiB each), with LRU eviction.
- **Where checkpoints are saved**:
  - before each prompt's last token, as before;
  - during prefill, before message starts (`<|im_start|>`): the first one after the system prompt and the last two. Each must be at least 32 tokens after the reuse point.
- **Validity.** Attention KV is positional and not copied. `Generator.kv` tracks which token each KV position holds; it is truncated where a write diverges. A checkpoint is used only while `kv` starts with its tokens, and stale ones are dropped.
- Slot selection for `--users N` (`reusable_prefix`) sees the whole pool.
- An older engine library (fixed table of 8) falls back to one checkpoint per slot.

## Not done
- **Prompt cache on disk across restarts.** It would need the attention KV too (up to GiBs at long context).
- **Draft KV after deep rewinds.** After a rewind more than about 2048 positions back, the DFlash2 draft KV window may hold later positions. This lowers draft acceptance only, never output.

## Verification plan (owner or an unblocked agent run)
1. `python3 -m unittest discover -s tests -t .` (89 pass `[verified 2026-12-21]`).
2. Run `bench_wide.py` (session scratchpad, copied to `tools/bench_wide.py`) once per configuration, each in its own `systemd-run --user --scope -p MemoryMax=22G -p MemorySwapMax=0`:
   - `AE_WIDE_VERIFY=0`
   - `AE_WIDE_VERIFY=16`
   - `AE_WIDE_VERIFY=16 AE_WIDE_REPLAY=batch`

   Compare edit t/s, normal-prompt t/s (no regression against 131 t/s class), `launch cost ms by n`, and the cache runs' `cached` counts.
3. Set `WIDE_COST_GUESS` in `draft.py` to the measured relative cost.

## Results `[verified 2026-12-21]`
Setup: `tools/bench_wide.py`, RX 9060 XT, IQ4_XS + DFlash2 Q8_0, ctx 8192, ubatch 2048, K q8_0 / V q4_0, reserve 0.5, greedy, reasoning off. Logs and JSON are in `bench/wide_*`.

| Prompt | `AE_WIDE_VERIFY=0` | `=16` (replay mega, default) | `=16`, `AE_WIDE_REPLAY=batch` |
|---|---|---|---|
| Code edit (410 tokens, mostly copied), 1st / 2nd run | 248.0 / 234.9 t/s | **308.7 / 297.2 t/s** | 299.9 / 269.1 t/s |
| Normal code (256 tokens) | 164.2 | 188.0 | 193.6 |
| Prose (192 tokens) | 143.7 | 143.8 | 143.9 |

- **Output is identical** in all three configurations, for all four texts.
- Normal prompts made no wide verifies once the cost guess was right, so the normal-code spread is run-to-run noise in the 4-token launch (14.6–16.3 ms). The first wide16 run, with the old 2.6 guess, made 2 wasted wide verifies on normal code.
- **Wide launch cost**: 41 ms for 14 tokens, 46 ms for 15, 50 ms for 16, against 9.2 ms for 1 and 14.8 ms for 4. `WIDE_COST_GUESS` was set to 4.8 from these.
- **Replay**: mega replay (the default) beat batch replay, 31–67 ms per replay against 48–78 ms.
- **Prompt cache.**
  - A new chat with the same system prompt reused 299 tokens.
  - In the "edited last message" case the benchmark ran chat B on the same single slot first, which overwrote the KV after position 299, so only 299 was reusable. The validity check correctly refused the stale 364 checkpoint.
  - Bug found and fixed: boundary spacing was counted from the live history (which cannot rewind) instead of the last checkpoint.
- **Measurement caveat.** `ae_draft_stats` launches include the injection-only catch-up launches (at most 4 positions each) after n-gram steps. On the megakernel-only path, a sync after 48 n-gram tokens costs about 12 such launches, which eats most of the skipped draft launches. Follow-up: inject more positions per catch-up launch.

## Long context: split-KV batch attention `[verified 2026-12-21]`
- **Owner report:** code edits ran at about 200 t/s with `--ctx 65536 --ubatch 4096 --vram-reserve 1.2 --temp 0 --effort off`.
- **Reproduced with those settings** (`bench/wide_user_*`):
  - short prompt: edit at 301 / 300 t/s;
  - about 10.6k tokens of earlier conversation (`--pad-file`): edit at 185 / 214 t/s.
- **Cause.** At 10.6k tokens a 15-token wide pass cost 103 ms, against 43 ms at short context, so the drafter mostly stopped going wide. The 4-token megakernel launch barely moves (15.2 → 17.5 ms).
  - `bk::attn` gives each (head, token) pair one wave that walks every cache position serially.
  - A 16-token pass therefore runs 32 blocks on the whole GPU.
- **Fix: `attn_split_k` + `attn_combine_k`** (flash-decoding).
  - Applies to at most 16 tokens over at least 1024 cache positions.
  - Up to 32 splits of at least 256 positions each; scratch 8.4 MB, allocated once.
  - Prefill and short contexts keep the old kernel.
  - Checked with the standalone test `engine/test/attn_split_test.hip`: 36 cases (f16 / q8_0 / q4_0, pos0 0..2999, n 1..16), max |diff| 2e-6 against the serial kernel.
- **Results at 10.6k context:**
  - Edit: 185 / 214 → **219 / 236 t/s**.
  - 15-token wide pass: 103 → 65 ms.
  - Normal code and prose: 161 / 120 → 165 / 124.
  - Output byte-identical in all 4 runs.
  - 64 splits of at least 128 positions was no faster (209 / 216 t/s), so kept at 32.
- **Remaining gap:** a wide pass at 10k is still about 15–20 ms slower than at short context. Split attention parallelism is not the limit any more; next suspects are the GEMM path at n=13–16 and expert-cache misses (98.7% against 99.1%).

## GQA-grouped attention kernel `[verified 2026-12-21]` (branch `wide-longctx`)
- **Profile** (`AE_BPROF`, ~10.3k context): the wide pass's remaining long-context cost was attention, 17.5 ms against 2.6 ms at short context.
  - Prefill attention at 4–8k context took 2.5 s per 4096-token chunk, against 0.6–0.9 s for each other phase.
- **Cause.** The per-head loop costs ~70 instructions per lane per (head, position): K and V dequantization, a 5-step reduction, 2 exponentials and the rescale. Only 16 of them are useful multiply-adds, which is about 6% of the fp32 peak.
  - Processing 4 positions per step (overlapping the loads) did not help (2,428 ms against 2,515 ms), so the loop is throughput-bound, not latency-bound. Reverted.
- **`attn_g_k<8>`.** One wave handles one token's 8 query heads, which share a kv head (Qwen4: 16 heads, 2 kv heads).
  - K and V are dequantized once per position instead of 8 times.
  - The 8 dot products are reduced by one butterfly (9 cross-lane steps instead of 40) and broadcast with `readlane`.
  - The rescale runs only when a head's max rises (a uniform branch).
  - 163 VGPRs, no spills, 9 waves per SIMD.
  - Splits start at 256 positions (at least 128 each); without a split the kernel would launch only `nkv` blocks per 8 tokens.
  - Opt-out: `AE_ATTN_GROUP=0`.
- **Tests:** `engine/test/attn_split_test.hip` now compares every path against a verbatim copy of the original kernel: 300 cases (per-head and grouped, serial and split, f16 / q8_0 / q4_0, pos0 0..2999, n 1..40). Max |diff| 1e-6.
- **Results:**

| | Split only (`f32072d`) | Grouped |
|---|---|---|
| 15-token wide pass at 552 / 10.3k context | 46.6 / 60.2 ms | **44.5 / 47.8 ms** |
| Prefill attention per 4096 chunk (first / at 4–8k) | 848 / 2,515 ms | 267 / 788 ms |
| Prefill of a 10.2k-token prompt (owner settings) | 11.6 s | **8.05 s** |
| Code edit at 10.6k context | 219 / 236 t/s | **248 / 255 t/s** |

- **Output.** Code and edit text is byte-identical. One prose reply took a different near-tie ("about 10 times" against "about 5–10×") from the changed summation order (~1e-6 relative).

## Column-split GDN recurrence `[verified 2026-12-21]` (branch `faster-gdn`)
- **Before.** `gdn_rec_k` ran one block per v head: 32 blocks for the whole GPU, 16 state columns per wave, and two block barriers per token for the head's output norm. 616 ms per 4096-token prefill chunk (~19% of prefill), 3.3 ms per wide pass (`AE_BPROF`).
- **`gdn_rec_cs_k<4>` + `gdn_norm_k`.** The delta rule updates each value column independently given the token's q, k, v.
  - Block (head, column quarter), 4 columns per wave, no barriers: each wave runs its token loop on its own.
  - The head norm and gate run afterwards in a small kernel.
  - 53 VGPRs, no spills. Opt-out: `AE_GDN_SPLIT=0`.
- **Test.** `engine/test/gdn_split_test.hip` checks outputs and the final state against the original kernel for n = 1..300: **bit-identical** (same operation order per column).
- **Measured** with the desktop using the GPU heavily (26–83% busy before the runs), so as alternating A/B pairs in one sitting:
  - GDN phase per 4096 chunk: 616 → 361 ms (profiled).
  - Prefill of 10,400 tokens: 9.17 / 8.71 → **8.00 / 8.08 s**.
  - 15-token wide pass: ~1–2 ms faster at short and long context, within noise under that load.
