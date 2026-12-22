# ADR-0012: DFlash2 draft size by average speed, draft vocabulary 98,304

- **Date:** 2026-12-22
- **Status:** accepted, measured on the RX 9060 XT. Replaces the size rule of the draft tree in [ADR-0007](ADR-0007-draft-policy-and-host-path.md); its calibration stays.
- **Scope:** host code in `engine/src/engine.hip` (`draft_tree`, `load_draft`). No device code changed. Output stays lossless. Owner request: "optimize the acceptance rate for dflash2".

## Decision

1. **Draft size:** a step of `k` tokens is worth its expected tokens minus its time at the current average speed (DFlash2 steps of this slot, the last ~32).
   Before, each step maximized its own tokens per ms. That does not maximize the total: it buys tokens that do not pay where the draft is unsure, and too few where
   it is sure. `AE_DF_SIZE=step` brings the old rule back.
2. **Draft vocabulary:** the draft head scores the first 98,304 token ids (was 65,536). A token beyond them always ends the accepted draft. 65,536 miss 2 to 3% of
   the tokens of English and code and 20% of German; 98,304 miss under 0.5% and 14%. A draft launch takes 2.07 instead of 1.94 ms. No extra VRAM.

## Measured `[verified 2026-12-22]`

Old library against new, forced through identical stored replies (method of `tools/bench_forced.py`), greedy, `n_max` 7, KV `q8_0`/`q4_0`, two rounds each.

| Texts | Drafts accepted | Tokens per step | t/s |
|---|---|---|---|
| 36 texts (rules were developed on these) | 62 -> 68% | 2.65 -> 2.65 | 156.8, 157.1 -> 159.9, 160.6 (**+2.1%**) |
| 12 new texts | 56 -> 60% | 2.17 -> 2.17 | 136.4, 138.5 -> 139.4, 139.6 (**+1.5%**) |
| 5 replies at 9.4k context | 56 -> 65% | 2.70 -> 2.72 | 143.6, 143.1 -> 148.9, 148.3 (**+3.7%**) |

- **Code gains most:** +3 to +7%, acceptance 67 -> 74%; at 9.4k context +3 to +5%, 60 -> 70%. German +2 to +3%, prose -2 to +1%.
- **French got 3% slower** in both rounds (one text).
- Most of the higher rate comes from no longer proposing drafts that do not pay, not from longer accepted runs.

## Rejected

- **8-bit instead of 5-bit draft weights** and **an uncompressed target model:** same acceptance (2.75 and 2.72 tokens stand per draft, against 2.74).
- **Ranking the candidates by what followed the same words earlier in the chat:** top-1 on held-out texts 72.2 -> 72.3%. The draft model already sees that.
- **The whole vocabulary:** German drafts 39% longer, but 0.8 ms more per launch; no faster in the end. **Choosing the size per step** by the recent text: not faster than
  98,304 fixed (156.6, 158.2 against 158.0, 159.4 t/s on the 36 texts; 140.2 against 140.8 on the new ones).
- **Another calibration** with a "none of the candidates" class: equal in simulation.

## Open

- A draft head over a chosen set of ids (ids beyond 131,072 hold 49k Latin-script tokens) would give German the full gain for less time, but needs its own copy of the head
  in VRAM (about 0.16 GiB).
- What is left is the draft model itself: at the first position its best candidate is right in 48 to 58% of the cases for German, 70% for prose, 89% for code. Only training would change that.
