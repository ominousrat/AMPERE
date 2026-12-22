# ADR-0007: Draft policy corrections and host-path fixes

- **Date:** 2026-12-21
- **Status:** accepted, measured on the RX 9060 XT. The size rule of the draft tree is superseded by [ADR-0012](ADR-0012-draft-size-and-vocabulary.md)
- **Scope:** host code only (`engine/src/engine.hip` host functions, `ampere/native/`). No device code changed.

Setup for all numbers `[verified 2026-12-21]`: `UD-IQ4_XS` + `HQ3-LDLQ`, `Q4_K` dense, `Q5_K` DFlash2, `n_max` 7, ctx 16384,
ubatch 4096, KV `q8_0`/`q4_0`, reserve 1.3 GiB. GPU kernels take about 95% of a decode step, so the gains left on the
host are in *what* is launched, not in host time.

## Decisions

1. **No forced DFlash2 call after a wide verify** (`HybridDraft`). After 48 n-gram tokens a DFlash2 launch was forced to
   keep the draft's KV in step. The batched path (more than 8 tokens) injects its own positions (`df_done = pos0 + n`),
   so in code edits every second wide verify was followed by a useless 8-token step. Only megakernel-sized n-gram
   launches count towards the limit now.
2. **Longer match-length buckets** (16-31, 32+). A 60-token verbatim match shared its acceptance estimate with 8-token
   ones, so false short matches in earlier chats made later edits creep along 8 tokens at a time. In the long buckets a
   miss is weighed by the tokens it tested.
3. **Wide launch cost is a line fitted to the measured lengths** (`LaunchCost`). Read length by length, one lucky sample
   made drafts stick to that length (27 of 31).
4. **Adaptive calibration of the draft tree** (`draft_tree`; `AE_DF_CALIB=0` disables). The DFlash2 selector is
   overconfident (predicted 0.55 -> 0.40 stand, 0.75 -> 0.53), so trees were too large. Each edge gets
   `logit' = c1 * logit + c0 + ct * depth`, applied at a strength that follows predicted minus observed acceptances. The
   outcome is settled in `accept()`, where it is known, and the strength is kept per user slot. The engine prints it at
   exit.
5. **Top-k of up to 8 verify rows at once** (`ae_topk`), written to pinned memory by the existing kernels: one
   synchronisation per launch instead of one per sampled token. Only matters at temperature > 0.
6. **`/stats` no longer enters the engine.** `ae_stats` runs the pending cache bookkeeping before it reads the counters,
   and the web UI polls `/stats` from another thread: a data race with the generation. The scheduler thread now keeps the
   last counters and `/stats` returns those. The scheduler's own call stays where it was (with one user:
   around every launch), so the server still queues its expert copies *before* the draft kernel starts. Leaving them for
   `draft_kernel` to overlap would save about 0.1 ms per launch, but see the stalls under Open.
7. **No history copies per sampled token** (0.2 ms each at 60k tokens, about 10 per launch).
8. **`--dflash2-n-max` defaults to 7** on the native engine (was 3; the llama.cpp backends keep their profile default of
   4). Owner decision, for code. Against 3, over 39 paired runs on 36 texts: code +1.6%, edits +2.7%, prose -1.6%,
   German -0.6%, all +0.2%. This is a preference for code, not a general speedup.

## Results

Old and new build forced through **identical tokens** (`tools/bench_forced.py` method):

| Test | Before | After |
|---|---:|---:|
| 5 code edits after unrelated chats, short ctx | 363.4 t/s | **395.8 t/s** (+9%) |
| the same edits again | 375.2 | **403.7** (+8%) |
| 3 code edits at 10.6k ctx, two rounds | 394.0 / 408.2 | **412.3 / 432.9** (+5% / +6%) |
| 3 replies written at temperature 1 (code, chat, story) | 125.0 | **127.2** (+2%) |
| Calibration alone, 12 held-out texts, final code | 145.4 | **149.4** (+2.8%) |
| the same on an earlier build | 148.2 | 151.5 (+2.2%) |
| of which the two German texts, final code | 109.6 / 102.7 | **118.3 / 110.1** (+8% / +7%) |

- Edits that copy most of the file gain 8 to 27%. Edits that touch every method (type hints, docstrings) gain -2 to +5%.
- Calibration is not a win everywhere: the Kotlin text got slower both times (227.1 -> 216.9 t/s on the final code). The
  other 11 were equal or faster on the final code; on the earlier build two of them were 2 to 3% slower.
- The uncalibrated baseline moved by 2% between those two rounds, with the same tokens and the same settings. Differences
  of 1 to 2% on a single run are not evidence.
- Batched top-k matches the full logits on 84 of 84 rows (single step, megakernel, `decode8`, tree, wide 32).
- Unit tests: 100 of 100. Two concurrent users with `/stats` polled over HTTP during generation: clean.

## Method notes

- **An ordinary A/B is too noisy for draft policies.** Launch widths change the last bits of the logits, so greedy
  replies differ after a sentence and two runs time two texts. The edits above read +8 to +14% that way.
  `tools/bench_forced.py` forces a stored reply.
- **Do not score a policy on states another policy visited.** That estimate promised +2 to +6% on prose and German for a
  fixed calibration that measured about 0 on the first held-out texts. Replaying each policy along its own path, from a
  lattice at every position, was closer, but still about 2% too kind to `n_max` 7.
- **Simulate the whole policy.** The +30% first estimated for `n_max` 7 on edits scored the DFlash2 launches only. 75 to
  84% of the tokens in those edits come from n-gram copies, where `n_max` plays no part; measured on the GPU: +2.7%.

## Rejected

- **Fixed calibration strength:** 150.6 t/s against 151.5 adaptive and 148.2 without (same session). It helps German as
  much, but code and mail got up to 4% slower than without calibration.
- **Falling back to the 4-token draft block after short trees:** about +1% in replay, not worth a second mode.
- **Fixed tree sizes** (3, 4, 6, 8): 6-13% slower than the rate rule in replay.

## Open

- **Stalled draft launches.** In 2 of 9 logged runs at the default 40 blocks, one draft launch stopped at its first
  barrier with 39 of 40 blocks there. It gives up after about 1 s (`err=1`) and is retried with 32 blocks. The kernel log
  stays clean. One more run lost the same second, but its log was not kept. At 32 blocks: 0 of 4 runs.
  `[verified 2026-12-21]`
- **The step-down is permanent.** `launch()`, `launch8()`, `verify_tree()` and `draft_launch()` never go back up until the
  engine restarts `[from source]`. At 32 blocks the engine is 3% slower than at 40 (199.1 against 205.2 t/s on identical
  tokens; launches of 1 to 4 tokens 3 to 5%) `[verified 2026-12-21]`. 24 and 16 blocks are not measured.
- **Suspected cause** `[unverified]`: both logged stalls came from runs that call the generator directly. There,
  `draft_launch()` queues expert copies on a second GPU queue right after it starts the draft kernel. With one user, the
  server queues them before (decision 6). Not tested, because the test provokes stalls on the card that drives the desktop: ask the
  owner first.
- **Possible fixes**, host code only: queue the copies once every block has reported in (`in->prog`); give up on a stuck
  first barrier after a few ms and retry with the same number of blocks; go back up after a while.
