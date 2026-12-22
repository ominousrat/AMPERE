# ADR-0009: `--experts-per-token N` for MoE models

- **Date:** 2026-12-22
- **Status:** accepted, measured on the llama.cpp backends and on the native engine. **Values above the model's own number are allowed since [ADR-0010](ADR-0010-more-experts-per-token.md)**, which supersedes the limit described here.
- **Scope:** `ampere run|plan`, `engine/src` (`route`, `route8`, `topk_k`), `patches/0002` (`build_moe_ffn`). Owner request: "add the command option to let the
  user set the amount of experts for MoE models".

## Decision

`--experts-per-token N` runs only the best N experts of every token, N from 1 to the model's own number (8 for Qwen4-35B-A3B, 10 for NemoChonk). The default is
the model's own number, with unchanged results. It is lossy. Other values, and models without experts, are refused with a message. (`--experts` was taken: it
sets where the experts are stored.)

**The kept experts keep the weights they have in the full model**: `w_i = p_i / sum of p over the model's own number`. The share of the dropped experts is left
out. The usual way, softmax over the kept ones only, is what `--override-kv <arch>.expert_used_count` does, and it is much worse (6/6 against 6/8 below). The rule
is from [arXiv 2609.04575](https://arxiv.org/html/2609.04575v1), which measured it on Qwen3.6-35B-A3B.

## Quality `[verified 2026-12-22]`

Qwen4-35B-A3B `UD-IQ4_XS`, llama.cpp Vulkan, 28 x 512 tokens each of English and German Wikipedia and of this repo's code, against the same model with 8 experts.
"6/8" = 6 experts run, weights normalized over the best 8. A second 8/8 run gives KL 0.0000 and top-1 100%.

| Experts / normalized over | Perplexity: English / German / code / all | KL: English / German / code / all | Same top token |
|---|---|---|---:|
| 7/8 | +0.7 / +0.3 / +0.6 / **+0.5%** | 0.052 / 0.064 / 0.030 / 0.049 | 92.0% |
| 6/8 | +1.6 / +1.2 / +1.7 / **+1.5%** | 0.093 / 0.115 / 0.054 / 0.087 | 89.4% |
| 5/8 | +4.8 / +4.1 / +3.7 / **+4.2%** | 0.149 / 0.204 / 0.086 / 0.146 | 86.2% |
| 4/8 | +10.0 / +14.2 / +6.8 / **+10.3%** | 0.238 / 0.343 / 0.135 / 0.238 | 82.7% |
| 3/8 | +19 / +29 / +11 / **+19%** | 0.376 / 0.585 / 0.205 / 0.389 | 77.7% |
| 2/8 | +43 / +74 / +26 / **+46%** | 0.625 / 1.062 / 0.365 / 0.684 | 70.5% |
| 6/6 (usual way) | +8.1 / +11.4 / +5.7 / **+8.4%** | 0.144 / 0.187 / 0.084 / 0.138 | 86.7% |
| 4/4 (usual way) | +37 / +58 / +22 / **+38%** | 0.472 / 0.714 / 0.271 / 0.486 | 74.8% |

**The native engine agrees** `[verified 2026-12-22]` (HQ3 experts, Q4_K dense weights, against its own 8-expert run; every second window of the same text, 10,752
positions. The first half of a window goes through the prompt path, then come checks of 4 and tree checks of 8, which give the same picture. A second 8-expert run
gives KL 0.0000; +- is one standard error):

| Experts | Perplexity: English / German / code / all | KL: English / German / code / all | Same top token |
|---|---|---|---:|
| 7 | +0.7 / +0.6 / -0.6 / **+0.2% +- 0.4** | 0.055 / 0.066 / 0.027 / 0.049 | 91.7% |
| 6 | +2.9 / +2.5 / +1.0 / **+2.1% +- 0.5** | 0.095 / 0.115 / 0.045 / 0.085 | 89.3% |
| 5 | +5.1 / +7.4 / +1.9 / **+4.8% +- 0.8** | 0.159 / 0.198 / 0.072 / 0.143 | 86.2% |
| 4 | +9.3 / +15.3 / +5.0 / **+9.8% +- 1.2** | 0.244 / 0.322 / 0.112 / 0.226 | 82.7% |

- For scale: the default load-time requantization of the dense weights measured KL 0.073 / 0.089 / 0.048 (prose / German / code, other texts, ADR-0004). 6/8 is a bit above that.
- **Normalizing over more than 8** (the paper's 4/16) takes Qwen4 further from its own 8-expert output, KL grows in every case (6/12 0.143, 6/16 0.237, 4/12 0.287,
  4/16 0.380). KL cannot show whether the predictions get better, though, and perplexity does gain a little (6/12 +0.7% instead of +1.5%, all of it from German; 8/12
  below). The option keeps the model's own weights, so N is the only setting. The llama.cpp patch has `LLAMA_AMPERE_MOE_EXPERTS_NORM` for tests.
- Not measured: answers on real tasks. The paper reports for 6/8 on its model: MMLU -1.1 points, GSM8K unchanged.

## More experts than the model's own number `[verified 2026-12-22]`

Owner question: does quality improve with more than 8? **On plain text a little, on questions hardly, and it costs speed.** `--experts-per-token` therefore keeps
refusing more than the model's own number. llama.cpp can run it (`--override-kv qwen4exp.expert_used_count=int:N`, how it was measured here); the native engine's
tables hold 8 experts per token.

**Plain text:** same text and setup as the first table (llama.cpp Vulkan, 84 windows, 21,420 scored words), against 8/8. "Best temperature" fits one temperature per
setting, so that only better predictions count and not less overconfidence (8/8 itself is best at 1.12, not at 1). +- is one standard error.

| Experts / normalized over | Perplexity | at the best temperature | Right top guess (8/8: 64.47%) |
|---|---:|---:|---:|
| 9/9 | -1.8% +- 0.3 | | |
| 10/10 | -2.9% +- 0.4 | -3.1% +- 0.4 | +0.53 +- 0.12 points |
| 12/12 | -3.6% +- 0.5 | -3.9% +- 0.5 | +0.47 +- 0.16 |
| 16/16 | -1.9% +- 0.7 | | |
| **8/12** (8 run, smaller weights) | -2.1% +- 0.5 | -2.2% +- 0.4 | +0.39 +- 0.13 |
| 12/8 (4 extra experts, full weights) | -0.6% +- 0.4 | -0.9% +- 0.3 | +0.13 +- 0.14 |

- By text, 12/12: German -6.9%, English -2.5%, code -1.2% (and no more right guesses in code). 16 is worse than 8 in English and code.
- Most of the gain comes from the smaller weights of the best 8 (8/12). The extra experts alone (12/8) bring almost nothing.

**Questions:** the 1,548 questions of the MMLU validation set, chat format, thinking off, answer started with "The right answer is **", so that the next word is the
letter. Same batches for every setting, compared question by question.

| Experts / normalized over | Right answers | Difference to 8/8 | Loss on the right letter, best temperature |
|---|---:|---:|---:|
| 8/8 | 80.81% | | 0.5249 |
| 10/10 | 82.17% | +1.36 +- 0.63 points (58 better, 37 worse) | -0.017 +- 0.008 |
| 12/12 | 81.20% | +0.39 +- 0.70 points (62 better, 56 worse) | +0.003 +- 0.011 |
| 8/12 | 80.88% | +0.06 +- 0.68 points (56 better, 55 worse) | +0.003 +- 0.009 |

- 10 experts are just beyond chance (p = 0.04), 12 are not (p = 0.65). Any real gain is around one point.
- The smaller weights alone (8/12) change nothing here.

**8/12 on the native engine:** perplexity -0.9% +- 0.6 (German -4.5% +- 1.0, English +1.4% +- 1.4, code +0.7% +- 0.8), answers as fast as with 8/8 (150.1
against 150.9 t/s on the fixed text), prompts 4% slower. Too little to change the default; it stays a test (not in the engine).- Repeating the 8-expert run gives the same bits for all 1,548 questions. Other batch sizes change single answers (4 of 120), so compare equal batches only.

**Speed of more experts** (llama.cpp Vulkan, set-up of the next section, no download running, 8 ran first and last):

| Experts | Decode t/s | Prompt t/s |
|---|---:|---:|
| 8 (two runs) | 66.4, 66.3 | 934, 944 |
| 10 | 61.4 (-7.5%) | 863 (-8%) |
| 12 | 56.9 (-14%) | 810 (-14%) |

**Open: one invalid batch.** In the first 12-expert question run, 4 neighbouring questions of one batch came back as NaN. Replaying the run twice (once only up to that
batch) was clean, and all other 1,544 answers had the same bits. That is one batch in about 700, in the mode that uploads the experts
for every prompt batch (`LLAMA_MOE_CACHE_GPU` not set; `ampere` uses it for experts on the SSD, on HIP/CUDA and with `--no-gpu-mode`, not for Qwen4 on Vulkan).
Cause unknown: nothing found by reading the upload code, nothing in the kernel log. The card ran at +120 MHz core, -20 mV and a 198 W limit (LACT), which can cause
such single errors `[unverified]`; many runs at stock clocks would tell.

## Speed

llama.cpp Vulkan, RX 9060 XT, IQ4_XS, ctx 8192, no drafts, temperature 0, 6 chat prompts x 2, and a 7,182-token prompt x 2. 8 ran first and last. A download of
about 12 MB/s to the SSD ran the whole time `[verified 2026-12-22]`:

| Experts | Decode t/s | Prompt t/s |
|---|---:|---:|
| 8 (two runs) | 64.2, 65.5 | 910, 923 |
| 7 | 68.2 (+5%) | 983 (+7%) |
| 6 | 70.6 (+9%) | 1,046 (+14%) |
| 5 | 73.7 (+14%) | 1,192 (+30%) |
| 4 | 77.8 (+20%) | 1,338 (+46%) |

NemoChonk (95B, Q4_K_XL, llama.cpp Vulkan, experts read from the SSD through the file cache, `--effort low`, two short questions per run, same download running)
`[verified 2026-12-22]`: **6 of 10 experts 10.1 to 11.3 t/s (3 runs), all 10 experts 2.3 to 7.4 t/s (4 runs)**, the last four in turn. The gain is much
larger than on Qwen4, and the speed swings much less. Likely reason `[unverified]`: fewer experts have to come from the SSD. NemoChonk's quality with fewer experts is not
measured, the table above is for Qwen4 only.

**Native engine, RX 9060 XT** `[verified 2026-12-22]`: HQ3 experts, ctx 16384, ubatch 4096, KV `q8_0`/`q4_0`, reserve 1.3 GiB, DFlash2 with 7 drafts plus n-gram
drafts, temperature 0. 12 answers of 200 tokens (code, English, German), five 4,096-token prompts. "Fixed text" forces every setting through the 8-expert model's
answers, so only the speed differs (three 8-expert runs: 152.5 to 152.8); "own text" is what the setting writes itself, +-5% because the texts differ.

| Experts | Fixed text t/s | Drafts accepted | Own text t/s | Prompt t/s | ms per launch: 1 / 4 / 8 tokens |
|---|---:|---:|---:|---:|---:|
| 8 (two runs) | 152.6 | 58.0% | 149.6 | 1,901 | 9.8 / 14.9 / 22.4 |
| 7 | 154.4 (+1%) | 58.7% | 151.2 | 1,994 (+5%) | 9.8 / 14.7 / 21.8 |
| 6 | 159.4 (+4.5%) | 57.2% | 153.9 | 2,052 (+8%) | 9.2 / 14.2 / 20.9 |
| 5 | 162.9 (+7%) | 56.9% | 164.3 | 2,106 (+11%) | 9.0 / 13.6 / 20.0 |
| 4 | 164.3 (+8%) | 54.5% | 166.4 | 2,178 (+15%) | 8.8 / 13.2 / 19.2 |

The gain is about half of what llama.cpp gets, and of the estimate made before measuring. Likely reason `[unverified]`: the experts are already compressed to 3.25
bits here, so they are a smaller part of a launch. The DFlash2 draft, trained on the full model, keeps working; with 4 experts it loses 3.5 points. The library before this change runs 8
experts at the same speed (152.8 t/s, prompts 1,932).

## Implementation

- **Native engine:** `AE_EXPERTS_PER_TOKEN` (checked in `set_experts_per_token`) lowers `n_used`; the new `Glob::n_norm` keeps the model's own number. The three
  routing kernels rank and sum `n_norm` experts and store the first `n_used`. Everything after them already works with `n_used` (scratch sizes, the shared expert's
  slot, the expert cache). `AE_MOE_BUDGET` used to scale a token's weights back to 1 after dropping experts; it now restores the sum the token had before.
- **llama.cpp:** `LLAMA_AMPERE_MOE_EXPERTS`, a cut with two views after the unchanged selection, for every architecture that uses `build_moe_ffn`
  (`patches/README.md`). Run on Vulkan and CPU. The CUDA/HIP backend reads the expert ids with their row stride everywhere, which the cut list needs (from
  reading `ggml-cuda.cu` and `mmvq.cu`; not rebuilt, not run).
- `/stats` shows `placement.experts_per_token` on the native engine.
- The native engine saves which experts were used for the next start's ranking. With fewer experts per token only those are counted.

## Checks

- `engine/test/route_test.hip` runs the routing code, copied from the engine's sources, against a plain sort: 512 cases (1 to 8 tokens, 1 to 8 experts, ties, the
  `AE_SERE_COLD` / `AE_MOE_BUDGET` modes), all pass on the emulator in three thread orders, also with the less exact `exp` of the GPU imitated. Twelve deliberate errors were all found.
  The emulator now fills unset local memory differently in every second block, as leftovers do on the GPU: that exposed a comparison in the test itself that
  would have reported 288 false errors there.
- With the default the new routing gives the same bits as the old one (4,160 cases, emulator).
- Compiled code: registers, spills and LDS of all 234 kernels unchanged; instructions differ only inside the three routing kernels.
- llama.cpp: `test-llama-archs --moe-experts`: with n experts the layer's output is the sum of the first n weighted experts of the unmodified run, 74 architectures.
- **On the GPU** (RX 9060 XT, owner's OK for the first run) `[verified 2026-12-22]`: `route_test` passes all 512 cases in 0.2 s. With 8 experts the engine gives the
  same bits as the library before this change: 166 rows of logits from prompts of 3 to 1,000 tokens, single steps, checks of 2 to 4 (`route`), of 5 to 8 and a
  branched tree (`route8`) and a wide check of 16 (`topk_k`). Nothing in the kernel log.
