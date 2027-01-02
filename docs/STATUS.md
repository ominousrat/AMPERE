# STATUS (update at the end of every session)

**Current phase:** 3 (optimization), started on owner request "optimize as much as possible, try to get to 100t/s" / "if u need to redesign, do so", now executing the **500 tok/s code route** ([docs/ENGINE_OVERVIEW.md](ENGINE_OVERVIEW.md)). Phase 4 (web UI, downloader, telemetry, profile template) is not started.
**Native engine overview & 500 t/s code roadmap:** [docs/ENGINE_OVERVIEW.md](ENGINE_OVERVIEW.md) (diagrams, host↔GPU communication, optimization ledger, rejected dead ends, SOTA research, and phased plan).
**Last updated:** 2027-01-02 (Agnes-3.1-Pro-67G custom exact-F32 Vulkan & HIP kernels on Strix Halo `gfx1151` — **28.98 t/s** avg / **29.79** warm chat, **479.4 t/s** 7.2k prefill, **106.19 t/s** `edit` with `ngram-simple`, beating Custom HIP 25.15 / 395.8 t/s; before that, Agnes-3.1-Pro-67G support on llama.cpp Vulkan with automatic native fallback; before that, Agnes-3.1-Flash support on native + llama.cpp; before that, `ampere run` works again on the NVIDIA laptop; before that, native NemoChonk engine, ADR-0013; before that, GSQ-RCO files on the native engine; before that, DFlash2 draft size and vocabulary, ADR-0012; before that, image input, ADR-0011, verified on the native engine and on llama.cpp Vulkan; before that, `--experts-per-token` up to 16, ADR-0010; before that, `--experts-per-token`, ADR-0009, measured on llama.cpp and on the native engine; before that, prompt processing +13 to +17%, ADR-0008; before that, draft policy corrections: code edits +5 to +9%, `--dflash2-n-max` 7 by default, ADR-0007; before that, 500 tok/s route Stages 0–3 verified on RX 9060 XT: **owner live server multi-turn chat 203.1 → 210.8 t/s (turn 1/2) and 210.8 → 323.1 t/s (+53%, turn 3, `15 tok` wide 55.4 → 33.0 ms)**; bench **Code Edit 300 → 578.3 t/s warm / 493.0 t/s cold** [short ctx, 100% byte-identical] and **265–279 → 389–430 t/s** [10.9k ctx]; **Greenfield Code 189.4 → 201.8 t/s** lossless; **QSA Lightning Indexer** top-2048 sparse attention [16.6k ctx: `wide24` 52.8 → 40.5 ms, `KL = 0.00024–0.00075`, 4/4 top-1]; desktop co-residency block step-down retry on `err=1`; unit tests: **134 of 134 pass**)
**Backends that run:** Vulkan and HIP (AMD RX 9060 XT), CUDA and Vulkan (NVIDIA RTX 3050 6 GB laptop). HIP lacks GPU mode and has not been rebuilt with the later patch changes.

## Agnes-3.1-Pro support (2027-01-02)

Owner request: get `/home/rat/models/Agnes-3.1-Pro-67G` running (3-shard 198B `qwen4exp` MoE: 56 trunk layers [42 GDN + 14 full attention, no MTP], `embedding_length = 2560`, 512 routed experts [10 used, 1 shared, FFN 640], 58.57 GiB routed experts + 4.22 GiB dense + 26.82 GiB `IQ4_NL` n-gram table, companion `mmproj-Agnes-3.1-Pro-BF16.gguf`).
- **Backend fallback (`ampere/native/__main__.py`, `ampere/cli.py`):** added `native_supports(kv)` so 2560-dim / 512-expert `qwen4exp` models no longer select `libampere_engine.so` (which is compiled for 2048-dim / <=256-expert `qwen4exp`) and automatically fall back to `llama.cpp` (`vulkan` on the RX 9060 XT).
- **Profile & metadata (`profiles/agnes_3_1_pro/profile.toml`, `ampere/profiles/registry.py`, `ampere/planner/plan.py`):** added `agnes_3_1_pro` profile (`experts_dgpu = "ssd"` since 58.57 GiB routed experts exceed 30 GiB RAM, `kv_elems_per_token = 17920`, `reasoning_effort = ["xhigh", "medium", "low", "off"]`, `vision.supported = true`, `mtp.supported = false`, `dflash2.supported = false`). Fixed `check()` to default absent `nextn_predict_layers` to `0`, and fixed `gguf_sizes()` to read `block_count`/`nextn_predict_layers`/`expert_count` from shard 0 only (shard 3's header had a stale `block_count = 57`).
- **Verified on RX 9060 XT** `[verified 2027-01-02]`: unit tests **134 of 134 pass**, `profile check` OK, `./ampere.sh run /home/rat/models/Agnes-3.1-Pro-67G` runs live on Vulkan (`ctx 32768`, `6656 MiB` dynamic VRAM expert cache, `mmproj` on CPU, `13.08/15.92 GiB` VRAM with `2.84 GiB` free), verified coherent completion (`3.17 t/s` cold prompt, `1.34 t/s` cold decode from SSD).
- **Custom Vulkan & HIP kernels on Strix Halo `gfx1151`** `[verified 2027-01-02, unified memory]`:
  - Built 4 custom exact-F32 Vulkan kernels in `patches/0002-gpu-resident-moe-cache.patch`: `ampere_hc_down/up_pre_2560.comp` (112×/tok, 6.15 → 4.79 ms), `ampere_moe_down_iq4_nl.comp` (56×/tok, 3.45 → 2.91 ms), `ampere_moe_gate_up_iq3_xxs.comp` (54×/tok, 4.35 → 3.89 ms), and `ampere_shexp_gate_up_q6_k.comp` (56×/tok, 1.33 → 1.00 ms).
  - Built custom HIP kernels (`ggml/src/ggml-cuda/ampere-kernels.{cuh,cu}`, fixed HIP build in `mmvq-q8-fast.cu`) and auto-disabled HIP graphs on `qwen4exp` in `ampere/planner/plan.py` (`GGML_CUDA_DISABLE_GRAPHS=1`, avoids 6–25 ms inter-token graph stall). Added `--backend hip` to `ampere/bench/ab.py`.
  - **Accuracy (`llama-perplexity -c 64 -b 1 -ub 1 --chunks 2`):** Baseline Vulkan PPL `1.5854` vs Custom Vulkan `1.5875` (`ln(PPL/base) = +0.0013 ± 0.0066`, KL = `0.00016` / `0.00118`, **100.0% top-1 agreement**); `test-backend-ops -b Vulkan0 -o GLU -o RMS_NORM` 121/121 pass.
  - **Head-to-head `ampere.bench.ab` (6×256 chat, temp 0, 7,183-tok PP, `--ngram ssd`, 65.3 GiB GTT / ~53 GiB RAM free):**
    - Custom HIP (`gfx1151`, `spec=off`): `25.15 t/s` avg (`25.90` warm), `381.5 / 395.8 t/s` prefill.
    - Baseline Vulkan (4 Agnes kernels OFF, `spec=off`): `28.40 t/s` avg (`29.05` warm), `462.4 / 480.9 t/s` prefill.
    - **Tuned Custom Vulkan** (4 exact-F32 kernels ON, `spec=off`): **`28.98 t/s`** avg (**`29.79`** warm), `452.2 / 479.4 t/s` prefill (**+15.2% decode / +21.1% prefill over HIP**).
    - **Tuned Custom Vulkan** + `--spec-ngram ngram-simple` (`edit` prompts): **`106.19 t/s`** avg (**`136.84`** peak, 91% accept).

## Agnes-3.1-Flash support (2027-01-01)

Owner request: enable `/home/rat/models/Agnes-3.1-Flash-Q4_K_M/` (`Agnes-3.1-Flash-IQ4_XS.gguf`, 49-block `qwen4exp`: 48 trunk layers [36 GDN + 12 full attention] + 1 MTP, 256 experts, `Q4_0` 20B n-gram table, companion `mmproj-Agnes-3.1-Flash-{BF16,F16}.gguf`). Host code only, no GPU kernel changed.
- **`Q4_0` host decoder:** added `deq_q4_0` to `engine/src/hostquant.hpp` for `per_layer_token_embd.weight` (type 2). Bit-identical to ggml's `dequantize_row_q4_0` in `TestHostDequant` `[verified 2027-01-01]`.
- **Profile & matching:** added `profiles/agnes_3_1_flash/profile.toml` (49 blocks, `dflash2.supported = false`, `reasoning_effort` includes `medium`, 12-layer KV sizing) and added `block_count` matching to `profiles/qwen4_35b_a3b/profile.toml` and `ampere/profiles/registry.py` so `Agnes-3.1-Flash` no longer matches `Qwen4-35B-A3B`.
- **Vision & hot map:** `ampere/vision.py` resolves the profile from `--model` and never falls back to Qwen4's mmproj; both companion mmproj files encode cleanly on CPU via `libampere_vision.so` (~0.55 s) `[verified 2027-01-01]`. `ampere/native/__main__.py` uses the resolved profile ID for `hot_map_for`.
- **Verified on RX 9060 XT** `[verified 2027-01-01]`: rebuilt `engine/build/libampere_engine.so`, unit tests **131 of 131 pass**, `profile check` OK, native and Vulkan `plan` OK, live native server running `Agnes-3.1-Flash-IQ4_XS` at `ctx 131072` (6,541 hot + 5,747 cold HQ3 experts, 91.6% cache hits, 374 t/s prompt, 49.5 t/s decode).

## `ampere run` on the NVIDIA laptop (2026-12-26)

Owner report: on the laptop `./ampere.sh run ... --dflash2` stopped with "the native engine needs ROCm". Since ADR-0003 `--backend` had defaulted to `native` on every GPU.
- **Fix:** without `--backend`, `default_run_backend` (`ampere/planner/plan.py`) picks `native` on an AMD dGPU (as before), `cuda` on NVIDIA and `vulkan` on an APU. `ampere.sh` and the CLI both use it. Unit tests: 125 pass (10 skipped).
- **RTX 3050 laptop** `[verified 2026-12-26]`: CUDA llama.cpp rebuilt with the current patch 0002, and the owner's command runs (`--ubatch 1024 --no-mtp --dflash2 --dflash2-n-max 7 --vram-reserve 0.3`, GSQ-RCO Uncensored IQ3_XXS; tested with `--host 127.0.0.1`). A 10.5k-token prompt did not run out of VRAM (at least 504 MiB stayed free).
- **Speed** (one comparison, desktop apps open, temp 0, thinking off):

| Prompts | Owner's flags | Defaults (MTP d2, `-ub` 512, reserve 0.5) |
|---|---|---|
| 3 fresh chat / short code | 7.0 / 11.0 / 10.7 t/s | 10.0 / 13.8 / 13.9 t/s |
| Code edit (copies the input) | 41.8 t/s | 41.5, 34.3 t/s |

- **RAM is tight** (16 GB): the experts (11.3 GiB) are read through the page cache. Beside the desktop apps, 6 GiB went to zram and one 250-token reply read 1.35 GiB from the SSD. The first replies after a start are slower still (1.6 to 6 t/s).
- **Not run** on the RX 9060 XT. Its default is unchanged.

## NemoChonk on its own native engine (2026-12-22, [ADR-0013](decisions/ADR-0013-native-nemochonk-engine.md))

Owner request: a custom kernel for NemoChonk, set up like Qwen4. `./ampere.sh run` now uses it without `--backend`; `--backend vulkan` still runs llama.cpp.
- **Owner's command, ctx 131072, 8 of 10 experts** `[verified 2026-12-22]`: answers 23 to 37 t/s (Vulkan 5 to 6), a 5,147-token prompt at 357 t/s (Vulkan 115, similar prompt), up in 14 s.
  VRAM peak 14.39 GiB.
- **Lossy by default:** dense weights Q5_K (KL 0.011 against the file's; `--requant off` 0.002). With the owner's 8 experts 0.026 in total.
- **First start** converts the dense weights (about 26 s, 2.7 GB in `~/.cache/ampere`).
- **Checks:** `engine/build_nemo.sh emu` (kernels on the CPU), `engine/build_nemo.sh test` + `engine/build/nemo_test` (GPU), `tools/check_nemo.py` (real model).
- **Options left out with a note:** `--dflash2` (no draft), KV types (always f16), `--effort off` (becomes `low`), `--wide-verify` above 16.
- **Vulkan estimate corrected:** compute buffer 1160 / 2488 / 4080 MiB at `--ubatch` 512 / 2048 / 4096. Other models the native engine does not run start on llama.cpp by themselves.
- **Open:** several users through the server not tested.

## Long re-reads of the prompt in `pi` (2026-12-22)

Owner report: a short message re-reads tens of thousands of tokens. From the `pi` session logs; no AMPERE code changed.
- **Main cause, client side:** the `ponytail` extension adds or removes its section of the system prompt depending on the words of each message. `pi` rewrote the start of the chat for that,
  so only the 2,601 tokens of tool definitions were reused (28k to 74k tokens read again each time).
- **Fix:** `supportsMidConvoSystemMessages: true` in the owner's `~/.pi/agent` (`models.json`, `extensions/ampere-context.ts`): `pi` then appends the change. Checked with real `pi` against a fake
  server and the Qwen4 template: every prompt fully extends the previous one `[verified 2026-12-22]`. Not yet run on the GPU, effect on answers not measured.
- **Open:** with one slot, a second chat overwrites the attention KV of the first, which is then read again (seen once, 42k tokens). Idea: park an idle chat's KV in RAM.
- Compaction and a server restart also cause a full read; that is expected.

## GSQ-RCO files on the native engine (2026-12-22)

Owner report: `Qwen4-35B-A3B-GSQ-RCO-TH-IQ3_S` did not start. Host code only, no kernel changed.
- **Missing second shard:** it holds only the n-gram table. `ampere/splits.py` now takes the table of another quantization of the same model (same name, tensor count and
  n-gram settings) and links both into `~/models-ampere`. The table was equal in all 4 local files, 400 samples of 64 KiB each `[verified 2026-12-22]`.
- **Formats:** the loader now decodes IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S experts (then compressed to HQ3 as usual) and takes a BF16 `ple_conv1d`.
  Bit-identical to ggml's decoders on random blocks (unit test) and on rows of the real file `[verified 2026-12-22]`.
- **Importance matrix and hot map:** a file without its own uses the ones of another quantization of the same model, with a note in the log.
- **No gain over UD-IQ4_XS on this engine:** the experts become HQ3 (12.19 GiB) either way, here from a source that is already 1.6 to 3.4 bits. `AE_EXP_QUANT=off` cannot run these formats.
- **Run on the GPU with the owner's options** (ctx 131072, reserve 1.2, without `--learn`) `[verified 2026-12-22]`: 6 of 6 answers correct, 85 to 238 t/s, a 9,762-token prompt at
  1,425 t/s. First start about 4 minutes (compression, cached: 13.9 GB in `~/.cache/ampere`), later starts 8 s. Quality against UD-IQ4_XS not measured.
- **Own importance matrix** made on owner request (499 chunks, about 15 minutes) `[verified 2026-12-22]`: nearly the same as the borrowed UD-IQ4_XS one (cosine per tensor: median 0.9998,
  lowest 0.9935). 75 of 10,240 experts got no data (66 in the other) and are compressed without weights. `./ampere.sh imatrix` / `ppl` picked the native engine, which has no such
  tools; they now use Vulkan (`AMPERE_BACKEND` overrides) and refuse to start next to a running server. Speed and quality with the new matrix not measured.
- **The reserve is still not kept** (known, see below): about 0.25 GiB of VRAM free instead of 1.2 with these options.

## Live speeds: `/live` and `/live/stream` (2026-12-22)

Owner request: prompt and decode speed over the API every 0.5 s, in the console only every 10 s. **Not yet run on the GPU.**
- `GET /live` returns the newest sample, `GET /live/stream` pushes every sample (server-sent events). Fields: `state` (`idle`, `prompt`, `decode`), `prompt_per_second`,
  `predicted_per_second` (both for the last 0.5 s, 0 if that kind of work did not run), `active` (per request: `prompt_done` of `prompt_n`, `prompt_cached`, `predicted_n`, times),
  `queued`, `last` (averages of the last finished request, as in `/stats`).
- A speed is tokens over the time spent on that kind of work, without cached tokens. Inside a prompt batch (up to 4096 tokens, about 3 s) progress is the share of layers the GPU
  has finished: one event per layer (`ae_progress`), no kernel changed.
- Console: a running request logs one line per 10 s (was 5), now also while it reads a prompt.
- Unit tests 124 of 124, one with a simulated 1.6 s batch. Open: accuracy and any slowdown on the GPU.

## Prompt cache shown in clients (2026-12-22)

Owner report: cache read / write looked unused. The cache worked (a 44,506-token prompt answered in 0.8 s in the owner's `pi` session), but the API only reported it in `timings.cache_n`.
`usage.prompt_tokens_details` now has `cached_tokens` (read) and `cache_write_tokens` (computed now and kept). Unit test over HTTP; not yet seen in `pi` itself.

## DFlash2 acceptance (2026-12-22, [ADR-0012](decisions/ADR-0012-draft-size-and-vocabulary.md))

Owner request. Two host-code changes, lossless, built and installed: the draft size is weighed against the average speed, and the draft head scores 98,304 tokens instead of 65,536.
- **Drafts accepted 56-62% -> 60-68%, speed +1.5 to +3.7%** `[verified 2026-12-22]`; code +3 to +7%, 9.4k context +3.7%, one French text 3% slower. Unit tests 118 of 118.
- No use: 8-bit draft weights, uncompressed target, ranking by the chat's own text, the whole vocabulary. The rest is the draft model itself.

## Image input (2026-12-22, [ADR-0011](decisions/ADR-0011-image-input.md))

Owner request: "please add image capability". Pictures in chat, for both engines. The encoder runs on the CPU and takes no VRAM. Branch `image-input`.
- **Use:** `./ampere.sh vision` once (0.9 GB, already done on this PC), then start as usual. Web UI: button, paste, drag & drop. API: `image_url` with a `data:` URL.
  Terminal: `python3 -m ampere.native chat MODEL.gguf "question" --mmproj VISION.gguf --image FILE`. `--mmproj off` turns it off.
- **llama.cpp, Vulkan: works** `[verified 2026-12-22]`: five requests (one or two pictures, large picture, follow-up, no picture), all answered correctly.
- **Native engine: works, run on the GPU with the owner's OK** `[verified 2026-12-22]`. Text results are bit-identical to before (274 rows, `AE_QSA=0`) and just as fast.
  Same picture questions answered correctly at 145 to 216 t/s. Compared with llama.cpp token by token, the picture path adds no error of its own.
- **Known weakness:** with the default compression (3-bit experts + Q4_K dense) one question about a picture without text got an invented caption in 3 of 4 tries. Not seen with
  llama.cpp or with `AE_EXP_QUANT=off`. Numbers in the ADR.
- Unit tests 118 of 118, emulator suite 50 of 50, `rope_test` 162 of 162 on the GPU.
- **llama.cpp's web UI** (Brave still opens it from its offline cache for `localhost:8080`) takes pictures too, reported by the owner 2026-12-22. It reads the server's abilities only
  when the page loads: after a restart with other options, reload the page.
- **Open:** AMPERE's own web UI not tried in a browser; photos and small print not measured. The reserve is still not kept (see below): 1.67 GiB free instead of 2.5 at ctx 16384.

## `--experts-per-token` up to 16 (2026-12-22, [ADR-0010](decisions/ADR-0010-more-experts-per-token.md))

Owner request: "make sure i can select more than the default". Both engines now take 1 to 16; the default is unchanged. Built, installed and run on the GPU with the owner's OK.

| Experts, native engine `[verified 2026-12-22]` | Perplexity | Answers t/s (fixed text) | Prompt t/s |
|---|---:|---:|---:|
| 8 (two runs) | | 150.0, 152.4 | 1,863, 1,920 |
| 10 | -3.0% +- 0.6 | 143.1 (-5%) | 1,822 (-4%) |
| 12 | -2.9% +- 0.8 | 135.1 (-11%) | 1,740 (-8%) |
| 16 | -0.4% +- 1.0 | 121.2 (-20%) | 1,587 (-16%) |

- With 8 experts the results are bit-identical to the version before. Unit tests 108 of 108, emulator 47 of 47 parts, `route_test` and the new `moe_test` pass on the GPU.
- **Open: the VRAM reserve is not fully kept.** The owner's command (reserve 1.3 GiB, ctx 131072) leaves about 0.52 GiB free instead of 1.3, with 8 experts just as with 12 `[verified 2026-12-22]`. Some buffers are probably allocated after the expert bank is sized `[unverified]`. Not changed.

## Agent loops: `--loop-guard` (2026-12-22)

Owner report: "sometimes the AI gets stuck on a prompt". The log shows a loop, not a hang: the same 597-token reply for about 15 turns, 95 to 100% of the drafts accepted. Host code only. Unit tests: **108 of 108 pass**.
- **Reproduced** `[verified 2026-12-22]`: an agent whose tool always returns the same error, temperature 0, effort off. The same 601-token call came 8 times in a row until the test ended.
- **Cause:** at temperature 0, repeated exchanges in the context make the same reply ever more likely `[inferred]`. Temperature 1 is no reliable way out (1 of 8 tries still repeated).
- **QSA is not cleared:** with `AE_QSA=0` the one run did not lock up, but it returned to an earlier reply. One run each, and QSA is not repeatable, so this proves nothing either way.
- **Fix:** `break_loop` in `ampere/native/chat.py`. If the same reply got the same result twice in a row (or 3 times in 12 exchanges; 3 in a row if the results are user messages), the server adds a note to the last message of that request and logs `loop guard: ...`. `--loop-guard off` disables it.
- **With the guard** `[verified 2026-12-22]`: same test, it fired once and the model then told the user what blocks it. A second error text never triggered it.
- **Limits:** results that differ in any character (a time stamp, a counter) count as new. Native engine only. The content of the owner's own session was not in the log, so that exact case is not tested.

## Owner's own runs (2026-12-22)

Reported by the owner, not measured by the agent; prompts, context length and settings not recorded.
- **Code edit: 527.75 t/s** (2,798 tokens in 5.3 s, screenshot). Bench: 493 cold, 578 warm.
- **New code: 275 t/s** (token count not given). Bench: 201.8.

## `--experts-per-token N` (2026-12-22, [ADR-0009](decisions/ADR-0009-experts-per-token.md))

Owner request. Runs only the best N experts per token, 1 to the model's own number (Qwen4 8, NemoChonk 10; default, unchanged). Lossy. Unit tests: **105 of 105 pass**. Merged into `main` 2026-12-22.
- **llama.cpp backends: done and measured** `[verified 2026-12-22]` (Qwen4 IQ4_XS, Vulkan, no drafts):

| Experts | Perplexity | KL | Decode t/s | Prompt t/s |
|---|---:|---:|---:|---:|
| 8 | | | 64.8 | 916 |
| 7 | +0.5% | 0.049 | 68.2 (+5%) | 983 (+7%) |
| 6 | +1.5% | 0.087 | 70.6 (+9%) | 1,046 (+14%) |
| 5 | +4.2% | 0.146 | 73.7 (+14%) | 1,192 (+30%) |
| 4 | +10.3% | 0.238 | 77.8 (+20%) | 1,338 (+46%) |

- NemoChonk (experts from the SSD), 6 of 10: 10.1 to 11.3 t/s instead of 2.3 to 7.4 `[verified 2026-12-22]`. Its quality with fewer experts is not measured.
- The kept experts keep their weights from the full model. Renormalizing them, as `--override-kv ...expert_used_count` does, costs far more: 6 of 8 +8.4%.
- **Native engine: run on the GPU with the owner's OK, all good** `[verified 2026-12-22]`. `route_test` passes; with 8 experts the results are bit-identical to the library before the change and just as fast; quality with 7 to 4 matches the table (KL 0.049 / 0.085 / 0.143 / 0.226). The library is built and installed.

| Experts, native engine | Answers t/s (fixed text) | Drafts accepted | Prompt t/s |
|---|---:|---:|---:|
| 8 | 152.6 | 58.0% | 1,901 |
| 7 | 154.4 (+1%) | 58.7% | 1,994 (+5%) |
| 6 | 159.4 (+4.5%) | 57.2% | 2,052 (+8%) |
| 5 | 162.9 (+7%) | 56.9% | 2,106 (+11%) |
| 4 | 164.3 (+8%) | 54.5% | 2,178 (+15%) |

- **More than 8 experts** (owner question, measured on llama.cpp, ADR-0009) `[verified 2026-12-22]`: a small gain that costs speed, so the option refused it at first (allowed since ADR-0010).

| Experts, llama.cpp Vulkan | Perplexity, plain text | Right top guess | MMLU, 1,548 questions | Decode t/s | Prompt t/s |
|---|---:|---:|---:|---:|---:|
| 8 | | 64.5% | 80.8% | 66.4 | 939 |
| 10 | -2.9% +- 0.4 | +0.5 +- 0.1 points | 82.2% (+1.4 +- 0.6) | 61.4 (-7.5%) | 863 (-8%) |
| 12 | -3.6% +- 0.5 | +0.5 +- 0.2 points | 81.2% (+0.4 +- 0.7) | 56.9 (-14%) | 810 (-14%) |
| 16 | -1.9% +- 0.7 | | | | |

- Most of the text gain is in German, hardly any in code, and it comes mostly from smaller weights for the best 8. That variant alone (8 experts, weights normalized over the best 12) changes nothing on the questions (+0.1 +- 0.7) and little on the native engine (perplexity -0.9% +- 0.6, only German better), so the default stays as it is.
- **Open: one invalid batch on llama.cpp.** 4 neighbouring questions of one 12-expert run came back as NaN, about one batch in 700; two replays were clean and every other answer had the same bits (8 experts too). It was the mode that uploads the experts for every prompt batch (`LLAMA_MOE_CACHE_GPU` not set): `ampere` uses it for experts on the SSD (NemoChonk), on HIP/CUDA and with `--no-gpu-mode`, not for Qwen4 on Vulkan. Cause unknown. The card runs at +120 MHz, -20 mV, 198 W (LACT), which can cause such errors `[unverified]`. Next: repeat at stock clocks (owner).
- `patches/0002`: `LLAMA_AMPERE_MOE_EXPERTS`, and a test over 74 MoE architectures (`test-llama-archs --moe-experts`). The HIP and CUDA builds of llama.cpp were not rebuilt; `./ampere.sh run --backend ...` does that.

## 3-bit experts from the original weights (2026-12-22, measured on samples only, nothing built)

Owner question: do the original `.safetensors` help? For quality yes, for speed hardly. No engine code changed.
- **Today's experts are compressed twice**: original BF16 -> IQ4_XS/Q4_K file -> HQ3 (3.25 bits). The importance data comes from llama.cpp docs and contains no German.
- **Output error of single experts on text the quantizer has not seen** `[verified 2026-12-22]`: 16 experts in layers 6, 18, 25 and 32; 32k tokens of German, English and code to calibrate, 16k held out; mean of ||y - y_BF16||² / ||y_BF16||².

| 3-bit experts made from | Relative error | Against today |
|---|---:|---:|
| IQ4_XS file, today's method | 0.087 | |
| IQ4_XS file, error feedback over the full input correlations | 0.079 | -9% |
| BF16 original, today's method | 0.075 | -14% |
| BF16 original, error feedback over the full input correlations | 0.066 | -24% (German -24%, English -20%, code -30%) |
| for comparison: the IQ4_XS file itself | 0.013 | |

- Experts with little calibration text gain less (under 500 tokens: -21%), layer 32 gains least (-16%).
- **Not measured: perplexity, KL, speed.** If the known loss (prose +1.3%, code +2.0%, German +4.1% perplexity) shrinks by the same share, German ends near +3% `[estimate]`. Spending the gain on size instead would allow about 3.0 bits, 2 to 3% faster decoding `[estimate]`, but that needs a new GPU format.
- **Needed:** shards 11 to 33 of the BF16 release, 75.2 GB `[from source: https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/main]`. Shards 1 to 10 hold only the n-gram table. They go outside `/home/rat/models`.
- Same format and same kernels, so the new experts would be a second cache file with an off-switch. The quantizer takes about 0.4 s per expert (4 at once), about 20 minutes for all 10,240.
- Owner on 2026-12-22: not worth the download.
- **Speed ideas around it, theory only** (owner question 2026-12-22, nothing built). Gains are for decode and `[estimate]`: expert reads at 240 GB/s, 25 ms per 8-token step with its draft; `AE_MOE_BUDGET=16` was measured at 24.2 -> 21.0 ms.
  - **Fewer experts per token:** 6 of 8 about +7%, 4 of 8 about +14% (estimates). Built and measured since, only +4.5% and +8%: `--experts-per-token`, section above.
  - **Training the model to skip half its experts** (ZEDA): Qwen3-30B-A3B about 20% faster, average score 74.9 -> 74.2, 30 hours on 8 H200 `[from source: https://arxiv.org/html/2605.18643]`. Needs the originals and rented GPUs.
  - **Training the draft further** (Draft-OPD): about +5% in chat, +8 to +16% in code and math on Qwen3-4B/8B `[from source: https://arxiv.org/html/2605.29343v2]`. Its BF16 original is already on disk, the 75 GB are not needed.
- **Compression without training** (owner question 2026-12-22, theory and CPU checks only, nothing built). The experts are nearly used up as a target: reading them is about 6.4 of 25 ms per 8-token step. Decode gains `[estimate]`:
  - **Lossless packing: not worth it.** The 3-bit codes hold 2.84 bits of information, so a perfect packer would make the experts 6% smaller, xz manages 3% `[verified 2026-12-22]`.
  - **Hyper-connection mixers to 4 bits: +2 to +3%** (128 MB less per step). `--requant q4_K` does it, but its numbers (0.7 ms per step, KL 0.074 / 0.050 / 0.090 -> 0.096 / 0.060 / 0.105) are older than HQ3 and `decode8`. With HQ3 the shared experts are stored as Q8_0R whatever the switch says (`mat_wht32`), so it now converts them twice for nothing `[from source]`; `AE_REQUANT_SKIP=shexp` would avoid that. The Q4_K mixer code of `decode8` has no logged GPU run: ask the owner first.
  - **Output head without other scripts: +2 to +3%.** 106,435 of 248,320 tokens (43%) contain letters outside the Latin script `[verified 2026-12-22]`. No loss for German, English and code, but the model can't write the others any more.
  - **Mixed bits inside an expert** (hidden units and inputs sorted by importance): about 2.9 instead of 3.25 bits at equal weighted error, +3%. The weakest 25% of the hidden units carry 10% of the output energy, so dropping them costs more than today's 3-bit error. Needs new GPU code.
  - **Weights recreated by formulas: +4% at best at today's quality.** The original weights of 28 experts look like noise: correlation of neighbours 0.0001, wave transforms (DCT) save 0.000 bits, cosine between experts of a layer about 0.001, a low-rank product needs 94% of the plain size at today's error (random numbers: 98%) `[verified 2026-12-22]`. For such data theory allows no less than 2.4 bits at today's error (3 now, plus 0.25 for the scales).
    - A trellis generator (CPTC, `[from source: https://arxiv.org/pdf/2611.22019]`) comes close: 2.5 bits reach today's error on Gaussian values (MSE 0.0356 against 0.0351, 16,384 states). It costs about 5 operations per weight, and the card has about 10 per weight at memory speed `[estimate]`.
    - One multiply-add per seed (PRQ, `[from source: https://arxiv.org/html/2612.11878]`) is far cheaper, but on our weights it only matches today's error at 3 bits (0.97 to 1.06x). At 2 bits the error is 3.1x `[verified 2026-12-22]`, for about +10%.

## Prompt processing (2026-12-21, [ADR-0008](decisions/ADR-0008-prompt-throughput.md))

Branch `draft-policy`, merged into `main` 2026-12-22. Verified on the RX 9060 XT 2026-12-21, host code only; unit tests: **100 of 100 pass**.
- **Prompts +13 to +17%**: two users with 6,100 and 5,200 tokens 1,480-1,560 -> 1,700-1,800 t/s (ubatch 4096). Experts that live in RAM are now copied into idle batch buffers ahead of their layer instead of being read over PCIe again for every 64 tokens. `AE_PP_STREAM=0` disables; it starts at 896-token batches, because smaller ones lose.
- **288 to 512 tokens: +19 to +28%** (64-token expert tiles). **Wide verify of 32 tokens: 51.98 -> 49.61 ms** (the card is slow to notice the end of launches with 128 k blocks).
- **`engine/build.sh` 143 -> 68 s** (units compile side by side), byte-identical library.
- **New, never run on the GPU:** prompt kernels on the matrix cores (`engine/src/pattn.hpp`, `pgemm.hpp`, `pgdn.hpp`) for attention, GEMMs, hyper-connections and the recurrence. The engine does not include them yet. Estimate: prompts about 2x faster, 2.5x at 8 to 12k tokens `[estimate]`. They pass on a CPU emulator (`engine/test/emu/run.sh`, ~45 s, no GPU).
- **Next: `engine/test/prompt_test.hip` on the GPU. Ask the owner first** (`tools/gpu_run.sh 60 engine/build/prompt_test`). If it passes, wire the kernels into `batch.hip` behind an off-switch and compare logits.
- **Found: temperature 0 is not repeatable beyond ~2,000 tokens of context.** QSA picks its 512 pools with atomic counters, so near-ties fall either way (logits differ by up to 0.7). `AE_QSA=0` is repeatable. The fix is a megakernel change (ADR-0008, Open).

## Draft policy corrections and host-path fixes (2026-12-21, [ADR-0007](decisions/ADR-0007-draft-policy-and-host-path.md))

Branch `draft-policy` (commits `ca86df9`, `d66d1e9`), merged into `main` 2026-12-22. Host code only, no device code changed. Verified on the RX 9060 XT 2026-12-21 with identical tokens on both builds; unit tests: **100 of 100 pass**.
- **Code edits +5 to +9%**: short ctx 363 → 396 t/s (first pass) and 375 → 404 t/s (again); 10.6k ctx 394 → 412 and 408 → 433 t/s. Edits that copy most of the file gain 8 to 27%, edits that touch every method about nothing. `HybridDraft` forced a useless DFlash2 launch after every second wide verify, and long verbatim matches shared the acceptance estimate of short ones.
- **Draft tree calibration** (`AE_DF_CALIB=0` disables): the DFlash2 selector is overconfident; the correction adapts to the text, per user slot. +2.8% on 12 held-out texts, German +7 to +8%, one Kotlin text 4% slower.
- **Temperature > 0**: one top-k synchronisation per launch instead of one per token. **Long ctx**: no history copies.
- **Fixed a data race**: `/stats` (polled by the web UI) ran the expert-cache bookkeeping from a second thread. It now returns the scheduler's last copy of the counters.
- **`--dflash2-n-max` defaults to 7** on the native engine (owner decision, for code). Against 3: code +1.6%, edits +2.7%, prose −1.6%.
- New tool `tools/bench_forced.py`: times a fixed output text. Use it for draft-policy changes; ordinary A/Bs compare different texts (±5%).
- **Open: stalled draft launches.** At the default 40 blocks a draft launch sometimes waits about 1 s for its last block (2 of 9 logged runs), then the engine drops to 32 blocks until it restarts, which costs 3%. Suspected cause: expert copies queued on a second GPU queue right after the draft kernel starts `[unverified]`. Testing that provokes stalls on the desktop GPU, so ask the owner first (ADR-0007, Open).
- **Next**: those stalls. After that GPU kernels are about 95% of a step, so further gains need kernel work: wide verify (~45 ms at 31 tokens) and HC mixer barrier fusion.

## 500 tok/s Route — Stages 0, 1, and 2a/2b (`decode8`, zero-replay rollback, `wmma_q8`, SAM-Decoding, DFlash2 Block-8) (2026-12-21)

Verified on the RX 9060 XT 2026-12-21 (`--ctx 65536 --ubatch 4096 --vram-reserve 1.2 --kv-type-k q8_0 --kv-type-v q4_0`, `UD-IQ4_XS` + `HQ3-LDLQ` + `Q4_K` dense + `Q5_K` DFlash2). Unit tests: **92 of 92 pass** (`./ampere.sh test`).

- **Stage 0 — Hygiene, Viterbi DP, batched `df_catch_up()` (`engine/src/engine.hip`):**
  - Fixed `ae_free()` sync race (`hipDeviceSynchronize` -> `flush_cache_step` -> second `hipDeviceSynchronize` before `hipFree`/`hipHostFree`), tracked `in` in `host_allocs`, and fixed a latent overlay-cache pointer bug where `x_ov_ptr(slot)` used swapped `b_arena` (`wa.arena`) instead of a fixed `x_ov_base` (could fault when `ov_kick` ran during `verify_wide()`).
  - Exact Viterbi DP over DFlash2's `16×16` lattice (default on; opt-out `AE_DF_VITERBI=0`), with rate-optimal length selection (`argmax_k E[acc(k)] / cost(k)`) for Block-8 (`AE_DF_RATE=0` disables).
  - Batched `df_inject_batch()` on `wa` so `df_catch_up()` injects `> TMAX` feature-ring positions in one shot without touching `b_arena` overlay cache; polite `__builtin_ia32_pause()` (optional `AE_WAIT_US`) in `wait_kernel()`.
- **Stage 1a — Zero-replay wide rollback (`engine/src/batch.hpp`, `engine/src/batch.hip`, `engine/src/engine.hip`, `engine/test/rollback_test.hip`):**
  - Saves compact per-token GDN `(x, ba)` and PLE `xn` during wide verify and `decode8`; on partial accept `m < n` (`AE_WIDE_REPLAY=fast` default; `mega|batch` kept as opt-outs), advances only GDN/PLE recurrent state from untouched slot `w_sslot0` to `(w_sslot0 + 1) % NSL` in **0.53–0.87 ms** (vs 14–92 ms full-model replay).
  - Standalone `engine/test/rollback_test.hip` verified **100% bit-identical** to full `gdn_conv + gdn_rec + ple` across `m={1,3,4,7,9,12,15}`.
- **Stage 1b — Fast wide-verify GEMMs & fusion (`engine/src/wmma_q8.hpp`, `engine/src/batch.hip`, `engine/src/quant.hpp`, `engine/src/q8.hpp`, `engine/test/wmma_q8_test.hip`, `engine/test/gemm_bench.hip`):**
  - Vectorized `Deq<Q4_K|Q5_K|Q8_0R|Q6_KR>` with 128-bit loads and fixed `Deq<HQ3>` to unpack 16 values instead of 32 (`moe n=15`: `28.47 → 24.90 ms`).
  - Hybrid `dot4` (`cnt <= 4` experts) + coalesced `v_wmma_i32_16x16x16_iu8_w32_gfx12` (`cnt > 4`) MoE GEMM (`wmma_q8.hpp`, opt-out `AE_WIDE_Q8=0`): standalone `wmma_q8_test` passed all 6 quant types (`rel_l2 0.0036–0.0081`), **`moe n=15` cut `28.47 → 14.68 ms`** (88% of 300 GB/s floor), **`moe n=4` `11.45 → 5.88 ms`**.
  - Added `gemm_dot4_xq_k` for dense `n <= 8` (`12.64 → 11.00 ms`), `TN=32` tile in `tile_gemm` for `n = 17..32`, fused `swiglu_wht32_gemm_moe`, and raised default `AE_WIDE_VERIFY` from `16` to `32` (`wide31 = 42.3 ms` short / `59.9 ms` at 10.9k ctx).
- **Stage 1c — SAM-Decoding (`ampere/native/draft.py`, `ampere/native/server.py`, `tests/test_native.py`):**
  - Online $O(1)$ Suffix Automaton (`SamDraft`) matching arbitrarily long verbatim suffixes (replaces `NgramDraft` as `HybridDraft` default; `NgramDraft` kept intact). Updated `LaunchCost` wide prior and gated unconfirmed `<= 7`-token matches to base length first.
- **Stage 2a/2b — DFlash2 Block-8 (`draft_kernel8`) + Persistent `decode8` Megakernel (`engine/src/mega8.hip`, `engine/src/mattn.hpp`, `engine/src/mega.hip`, `engine/src/mega.hpp`, `engine/test/mattn_test.hip`):**
  - Extended `mattn::attn` to `N=8` (`Scratch8`, 2-pass softmax; `mattn_test`: **1,432/1,432 cases passed**, worst rel err `0.00102`; 10k ctx `8 tok = 136.3 µs/layer`).
  - Built `draft_kernel8` (`R=2` batched-row LDS matvec, `143 VGPRs`, `0 spills`, `4 blocks/CU`) unlocking `--dflash2-n-max 7` (with fused `n_inj <= 8` KV injection).
  - Built separate-TU persistent megakernel `decode8` (`engine/src/mega8.hip`, `32` blocks = 1/CU, desktop-safe, `AE_DEADLINE_MS=1` verified, opt-out `AE_MEGA8=0`): `R=4` batched-row LDS matvecs, 2-half `K=4096` dense & `K=512` MoE down, single-slot GDN/PLE state write (cuts 8-token `gdn_core` to **0.87 ms** vs 3.4 ms in `decode<4>`!) + zero-replay partial rollback. Cuts `n=5..8` verification to **17.6 / 18.5 / 19.4 / 20.4 ms** warm (vs 22.6–28.1 ms before).
- **Verified Benchmarks** (`bench/r500_d3_short.json`, `bench/r500_d7_short.json`, `bench/r500_d3_long10k.json`, `bench/r500_d7_long10k.json`):
  - **Short ctx (`n_max=3` default):** Code Edit **493.0 t/s cold / 578.3 t/s warm** (vs 301.5 / 299.5, **100% byte-identical**, `replay_ms` 1.4–1.9 ms vs 62.8 ms); Prose **148.3 t/s** (vs 140.1); Code 170.1 t/s.
  - **Short ctx (`--dflash2-n-max 7`):** Greenfield Code **201.8 t/s** (`AL = 4.65 tok/step`, 53 draft launches vs 83–87); Code Edit **462.1 / 554.6 t/s** (100% byte-identical); Prose 131.3 t/s.
  - **Long ctx (~10.5–10.9k, `--pad-file engine/src/kernels.hip`):** `n_max=3`: Code 161.3, Prose **133.7**, Code Edit **389.3 / 430.0 t/s** (vs 278.9 / 265.4, `replay_ms` 2.1–2.5 ms vs 92.0 ms). `n_max=7`: Code **180.4 t/s** (`AL = 5.13 tok/step`, +11.8% vs `n_max=3` on identical prompt!), Prose 120.9, Code Edit **398.9 / 351.2 t/s**.
- **Stage 2c — TreeWY GDN + Ancestor-Mask `mattn<8>` + `DDTree` (`N <= 8`) (`engine/src/mega8.hip`, `engine/src/mattn.hpp`, `engine/src/batch.hip`, `engine/src/engine.hip`, `ampere/native/draft.py`, `ampere/native/gen.py`, `engine/test/treewy_test.hip`, `tests/test_native.py`):**
  - Exact division-free TreeWY GDN recurrence over arbitrary tree topologies (`treewy_test`: 16 trees, `worst max|diff| = 9.54e-7` vs branch-by-branch f64 reference) + ancestor-mask `mattn::attn<8>` (18 cases, `worst rel err = 5.83e-4`), integrated into `decode8` with zero extra LDS (`31,088 B`).
  - Best-first `DDTree` (`ae_draft_tree` / `ae_verify_tree` / `ae_accept_tree`, opt-out `AE_DDTREE=0`), auto-enabled in `DFlash2Draft` for `n_max >= 4`, with in-place `kv_compact`, `feat_compact`, `ple_rollback_path`, and `gdn_rollback_path` (`accept_tree = 0.57 ms`).
  - Oracle simulation on real Qwen4-35B-A3B Block-8 lattices proved `DDTree N=8` is the optimal tree size for Block-8 (`code` AL `4.78` vs linear `4.34`; `prose` AL `3.02` vs `2.65`). Live `DDTree` hit **5.47–5.67 tok/step** on code (`10.5k code = 181.0 t/s`, 15 draft launches; short `prose` recovered from `131.3 → 139.5 t/s` under `n_max=7`).
- **Stage 3a — SERE + MoE-Spec Opt-In Expert Rerouting & Budgeting (`engine/src/batch.hip`, `engine/src/mega8.hip`, `engine/src/engine.hip`):**
  - Functional Rademacher expert fingerprinting (`bk::sere_sketch`, cached in `~/.cache/ampere/<model>-sere-v1.bin`), parallel 256-thread top-`B` selection in `route8`, opt-in via `AE_SERE_COLD=1|2` (`1`: draft tokens `w>0` only, preserving anchor token 0 exact; `2`: all tokens) and `AE_MOE_BUDGET=B` (default `0` = completely off/bit-identical).
  - Verified on 40 coherent code tokens (`5 × decode8`, `--ctx 65536 --reserve 1.2`): `exact` `24.20 ms` (`KL 0.0000`, `40/40`), `B=16` `20.98 ms` (`mean_kl 0.0379, med_kl 0.0020`, `37/40`), `cold=1 + B=16` `21.25 ms` (`mean_kl 0.0705, med_kl 0.0121`, `37/40`, `anc 5/5`), `cold=2 + B=12` `19.23 ms` (`mean_kl 0.1491`, `38/40`, `99.9%` cache hits).
  - End-to-end `bench_wide.py --dflash2-n-max 7` (`bench/r500_s3_c1b16_short.json`): `AE_SERE_COLD=1 AE_MOE_BUDGET=16` lifts short-ctx Tree code from `182.1 → 193.3 t/s` (`n=8 = 19.4–20.8 ms`) and warm edit to **503.4 t/s** (`prose 136.9 t/s`).
- **Stage 3c — QSA Lightning Indexer (Native Top-2048 Block-Sparse Attention) (`engine/src/mattn.hpp`, `engine/src/mega.hpp`, `engine/src/batch.hip`, `engine/src/mega.hip`, `engine/src/mega8.hip`, `engine/src/engine.hip`, `engine/test/qsa_test.hip`):**
  - Loads Qwen4's trained `indexer.{q_proj,k_proj,q_norm,k_norm}` across the 10 full-attention layers (`[640, 2048]` `Q8_0R` = `13.3 MiB` weights + `40 MiB` FP16 pooled keys at 64k ctx; fused into `wqkv` activation staging with zero extra barrier; opt-out `AE_QSA=0`), exact `kpool = 4` pooling + RMSNorm + RoPE + zero-LDS RDNA4 WMMA ReLU scoring + 2-stage radix top-512 pool (`2,048` KV positions) selection + sparse `mattn` / `attn_g_k` + `qsa_compact` on `accept_tree` and `idx_kraw` checkpointing. Active above 2,048 tokens (zero overhead below 2k).
  - Standalone `engine/test/qsa_test.hip` passed linear and TreeWY sparse `mattn<8>` at 63k context (`worst rel err = 0.000e+00`, `below_kth = 0`, **`21.8×` attention speedup** vs dense).
  - Live Qwen4-35B-A3B verification at **16,637 tokens** (`AE_QSA=1` vs `AE_QSA=0`): `step1` `10.80 → 10.07 ms`, `decode<4>` `18.34 → 16.48 ms`, `decode8` `23.14 → 22.41 ms`, `verify_tree` `22.93 → 21.78 ms`, **`wide24` `52.78 → 40.48 ms` (−12.3 ms)**, `KL = 0.00024` (`wide24`) / `0.00075` (`decode8`), **4/4 (100%) top-1 match**.
  - Verified `AE_DEADLINE_MS=1` watchdog passes cleanly on `QSA + TreeWY`, and **93 of 93 unit tests pass** (`./ampere.sh test`).
- **Owner live server A/B (2026-12-21, `--ubatch 4096 --vram-reserve 1.3 --ctx 8192 --dflash2 --dflash2-n-max 7 --kv-type-k q8_0 --kv-type-v q4_0 --spec-ngram ngram-mod --temp 0 --wide-verify 16 --learn --effort off`):**
  - Before (`n_max=3` cap, old wide-verify): Turn 1 (2,447 tok) **203.1 t/s**, Turn 2 (2,486 tok, `n_past` 2840 → 5326) **210.8 t/s** (`15 tok` wide = `55.4 ms`, `16 tok` = `53.7 ms`).
  - After (Stages 0–3): Turn 2 (2,238 tok, `n_past` 446 → 2684) **210.8 t/s** (214.9 steady, `8 tok` = `23.2 ms`, 99.8% VRAM hits); Turn 3 (2,227 tok, `n_past` 2702 → 4929) **323.1 t/s** (**+53%**, 328.6 steady, `15 tok` wide = **`33.0 ms`** [1.68× faster], 88.1% draft acceptance, 99.8% VRAM hits).
- **Desktop co-residency hardening (`engine/src/mega.hip`, `engine/src/mega8.hip`, `engine/src/engine.hip`):**
  - Fixed `gsync` to stop overwriting `in->prog[]` once `in->err != 0` and use CAS (`0 → 1`) so `err=2` (deadline) is never masked by `err=1` (barrier timeout); zeroed `in->prog[]` before launch.
  - Added automatic block step-down & retry (`40 → 32 → 24 → 16` blocks) on transient `err=1` desktop/browser GPU co-residency contention in `launch()`, `launch8()`, `verify_tree()`, and `draft_launch()` (deadline `err=2` still fails immediately).
- **Negative findings (documented, not kept as default):**
  - `AE_DF_REQUANT=q4_K` + `AE_DF_VOCAB=32768` hurt Block-8 DFlash2 acceptance (10.5k code `181 → 141.8 t/s`); kept `Q5_K` + `65536`.
  - `hc_up` `R=4` + `down_t8` `U=2` in `mega8.hip` bloated VGPR spills `152 → 464 B/lane` (`19.87 → 21.07 ms`); reverted (kept `__launch_bounds__(NT, 6)` which cut spills `184 → 152 B/lane` and raised occupancy `5 → 6 waves/SIMD` with `0.000000` logit diff).
- **Next (remaining levers toward 500 t/s greenfield code):**
  1. **HC mixer barrier fusion** (`hc_up` fused into downstream consumer) and/or **Block-16 DFlash2 / multi-block lookahead** (Block-8 caps theoretical tree depth at 7 -> `AL ~ 5.5`; getting `AL > 8` requires >8-token drafting or asynchronous PEARL/SSD overlap).

## Decode attention on the matrix cores, one-kernel expert-table updates (2026-12-21, [ADR-0006](decisions/ADR-0006-decode-attention-on-matrix-cores.md))

Branch `mega-attn` (on top of `staged-gemm`), merged into `main`. Verified on the GPU 2026-12-21; unit tests: 90 of 90 pass.
- **Profile** ("what eats tokens/s"): the decode step at 10.4k ctx is 17 ms.
  - MoE 5.7 ms, near bandwidth.
  - hc mixer 3 ms and GDN 3.4 ms, both latency-bound.
  - **Attention 2.75 ms**, growing with context; it was instruction-bound at ~31 GB/s.
  - The wide pass lost ~6 ms per call to per-move syncs in `apply_table_updates`.
- **WMMA decode attention** (`engine/src/mattn.hpp`, from 1024 cache positions):
  - attention 274 → 122–163 µs a layer;
  - long ctx: code 160 → 184 t/s, prose 124 → 132 t/s, edit ~259 → ~270 t/s;
  - short ctx: output byte-identical, same speed;
  - logits: top-1 100%, KL 1.7e-5 (within the existing megakernel/batched gap).
  - Standalone test `engine/test/mattn_test.hip`: 792 cases.
- **Expert-table moves in one kernel**: wide15 at 10.4k ctx 48.4 → 46.0 ms.
- **Rejected**: staged GEMM tiles, a HIP graph for the wide pass, and an in-GEMM split-K reduction. The last one gave intermittent NaN in the engine and was backed out; see ADR-0006.
- **Next**: wide-pass GEMMs (3× / 2× off the bandwidth floor at n ≤ 16), WMMA for batched prefill attention, and the kernel count per wide pass.

## Wide verify, HybridDraft recovery, prompt checkpoint pool (2026-12-21, [ADR-0005](decisions/ADR-0005-wide-verify-and-prompt-checkpoints.md))

Verified on the GPU 2026-12-21. Unit tests: 90 of 90 pass. **Code edit: 248 → 309 t/s** with byte-identical output. Normal code and prose: no regression (188 / 144 t/s). Details: ADR-0005 Results.
- **HybridDraft**: one rejected n-gram draft no longer turns n-gram drafting off for the session. Passed-over matches are probed every 6th time. Length-3 matches are allowed (probe-only until proven). Drafts go past 3 tokens when wide verification pays.
- **Wide verify** (`AE_WIDE_VERIFY`, default 16; `--wide-verify`): verifies of 5..16 tokens run on the batched path, on its own 16-row arena, so the overlay expert cache stays live. A partial accept rewinds to the untouched ring slot and replays the kept prefix (`AE_WIDE_REPLAY=mega|batch`). No new device code.
- **Prompt checkpoint pool** (`--prompt-ckpts`, default 4 per slot, about 63 MiB of RAM each): checkpoints are saved at `<|im_start|>` boundaries (after the system prompt, and the last two messages) as well as at each prompt's end. This covers edited earlier messages and new chats that share a system prompt. KV validity is tracked per position (`Generator.kv`).
- **Long context** (owner setup, ~10.6k-token prompt): wide passes were 2.4× slower because the batch attention was serial over positions. Split-KV attention for <= 16 tokens: edit 185/214 → 219/236 t/s (ADR-0005).
- **GQA-grouped batch attention** (branch `wide-longctx`): prefill attention 3.2× faster (a 10.2k-token prompt prefills in 8.05 s instead of 11.6 s); edit at 10.6k context 219/236 → 248/255 t/s. ADR-0005.
- **Column-split GDN recurrence** (branch `faster-gdn`): bit-identical, prefill of 10.4k tokens ~10% faster (8.7–9.2 → 8.0–8.1 s, measured under heavy desktop GPU load). ADR-0005.
- **Next**: DFlash2 catch-up injection is at most 4 positions per launch, and it eats the draft launches n-gram steps skip. Also look at wide-pass launch overhead (about 1,000 kernels: HIP graph for 8/16 tokens) and at decode attention.

## Native engine decode optimizations (2026-12-21, [ADR-0004](decisions/ADR-0004-native-decode-optimizations.md))

Target: >= 130 t/s decode at `ubatch` 2048 or 4096, `ctx` 8192, DFlash2 `n_max` 3, KV `k=q8_0`, `v=q4_0`, `--vram-reserve 0.5` on RX 9060 XT (`UD-IQ4_XS`).

**Kept changes** (all opt-out via env/CLI):
- Load-time `Q4_K` requant for `lm_head` + projections (`hc_,shexp` skipped; `--requant {auto,off,q5_K,q4_K}`, commit `7f160d8`).
- Idle batch-buffer expert overlay cache (`AE_OV_CACHE=1` default): packs transient batch buffers into `b_arena`, reuses 0.91 GiB (574 experts) at `ubatch 2048` and 1.82 GiB (1148 experts) at `ubatch 4096` with zero D2H eviction (`x_cold_h` stays valid). Verified `max|diff| = 0.0` vs `AE_OV_CACHE=0`.
- Load-time DFlash2 draft `Q5_K` requant (`AE_DF_REQUANT=q5_K` default): 47 tensors, 0.27 → 0.17 GiB (+91 VRAM experts), `draft_ms` 2.06 → 1.66 ms.
- Host overlap with `draft_kernel`: deferred `cache_step` + 1-token anchor embedding/PLE pre-gather inside `draft_launch()`.
- DFlash2 confidence cut tuned `0.4 → 0.3` (`AE_DF_CONF`).
- Megakernel (`mega.hip`): 1-pointer `s.ug[u]` lookup in `gate_up`, coalesced 8-thread `down_t` activation staging (`stage8`, bit-exact `int8`/scales verified on `gfx1200`, −0.3 to −0.4 ms/launch). `decode` = 192 VGPRs / 8 waves/SIMD / 16 VGPR spills; `draft_kernel` = 160 VGPRs / 0 spills.

**Verified numbers** `[verified 2026-12-21, RX 9060 XT, ctx 8192, DFlash2 n_max 3, k=q8_0, v=q4_0, reserve=0.5]`:
- 8-prompt greedy bench (`df_conf.py`, aggregate = `tok / (ver_ms + dr_ms)`):
  - `ubatch 2048`: **131.38 t/s** (up from 122.23 on `7f160d8`; `draft_ms` 1.68, hits 98.1%, `launch_ms[4]` 16.45 ms).
  - `ubatch 4096`: **132.55 t/s** (up from 118.39 on `7f160d8`; `draft_ms` 1.66, hits 97.8%, `launch_ms[4]` 16.18 ms).
- Long-context decode (`df_long.py`, 200 tok):
  - `ubatch 2048`: ctx 1036 **141.3 t/s** (pp 982), ctx 3536 **135.6 t/s** (pp 1169), ctx 7036 **114.7 t/s** (pp 990), 98.7% hits.
  - `ubatch 4096`: ctx 1036 **140.9 t/s** (pp 767), ctx 3536 **128.7 t/s** (pp 1151), ctx 7036 **118.7 t/s** (pp 985), 98.8% hits.
- Live server smoke test (owner's exact command, `ubatch 4096`, 200 tok palindrome prompt, `reasoning_effort=off`): **158.83 t/s** (`134/171` drafts accepted), clean `SIGTERM` exit 0.
- Teacher-forced quality (`ppl_eval.py`, N=4 vs `ppl_off.npz`): `AE_REQUANT=off` matches exact-build noise floor (`KL 0.0256/0.0163/0.0274` vs `0.0244/0.0165/0.0328`); default `Q4_K` `KL 0.0728/0.0483/0.0891` (prose/code/German).
- `AE_DEADLINE_MS=1`: fails cleanly (`megakernel launch passed its deadline`, exit 1).
- Unit tests: 69 of 69 pass (8 skipped).

## Branch `custom-engine`: native engine, no llama.cpp at runtime (2026-12-20, ADR-0003)

Owner request: "write a custom setup with a custom kernel from scratch … do NOT use llama.cpp … keep all features". `ampere run` defaults to `--backend native` (engine/ plus ampere/native/). The llama.cpp backends remain available as legacy fallbacks.

**Measurements** [verified 2026-12-20, RX 9060 XT, all agent-measured]:

| Test | File | Result |
|---|---|---|
| Decode | AMPERE q4_K re-quant | 71.5 t/s greedy, 94% expert-cache hits |
| Decode | stock UD-IQ4_XS | 57–61 t/s |
| Decode | stock UD-Q4_K_M | 58 t/s (38 before the per-layer expert-size fix) |
| Decode at about 3.6k context | stock UD-IQ4_XS | 45–52 t/s |
| Prefill, batched WMMA, ubatch 1024 (the new default) | stock UD-IQ4_XS | about 1000 t/s at 1–4k tokens; 802 t/s for a cold 3.5k chat prompt |
| Prefill, old token-by-token path | stock UD-IQ4_XS | 67 t/s |
| Prefill, ubatch 512 | stock UD-IQ4_XS | about 650 t/s |
| Prefill, ubatch 2048 | stock UD-IQ4_XS | about 1030 t/s, but costs 0.7 GiB of expert bank |

- **Accuracy:**
  - Decode megakernel against the fp32 reference (`tools/engine_ref.py`): max |Δlogit| 7e-4.
  - Batched prefill against token-by-token: identical arg-max, top-8 and 16-token greedy continuation. KL 1e-4 to 2e-3 (f16 operands), which the owner accepted.
- **Front end:** tokenizer matches the HF tokenizer on 5,000 fuzz strings. Chat template, reasoning split, tool calls, streaming, /completion, /tokenize and /stats were all tested.
- **Unit tests:** 56 of 56 pass.

**Since then** [verified 2026-12-20 unless marked]:
- **Multi-token megakernel launches (draft verification, up to 4 tokens).**
  - Recurrent state sits in a 5-slot ring, so a rollback is just a slot index.
  - Verify logits equal step-by-step decode (max |Δ| 1e-4).
  - Verify costs 19.7 / 25.3 / 29.5 ms for 2 / 3 / 4 tokens, against 15.0 ms for one step.
- **N-gram (prompt lookup) speculative decoding in the generator** (`ampere/native/draft.py`). Output is identical with and without it.
  - Code-edit prompt: 63–68 → 125 t/s.
  - Chat: no change.
  - Switched on in the server and CLI on 2026-12-20 (adaptive draft length, see below).
- **Prefill is deterministic** (split-K sums in a fixed order).
- **Retired:** the per-op graph path (`AE_MODE=graph`, per-layer dumps).
- **Incident:** an experimental multi-row output head (`mv_output_multi`, reverted) hung the desktop GPU and crashed the PC twice. Rules since then:
  - test new device code in a standalone kernel first;
  - stop after the first hang;
  - ask the owner before the first run of untested kernel code.
- **Megakernel launch deadline** (`AE_DEADLINE_MS`, default 2000): long loops and the barrier spin give up, and the launch fails with an error instead of hanging the GPU. **Committed untested [unverified]**: auto mode blocked GPU runs after the crashes. The first run after this commit should be a plain decode, then a run with `AE_DEADLINE_MS=1`, which must fail cleanly.

**2026-12-21 session** (owner runs the server; agent GPU runs still blocked by auto mode):
- **Owner-reported speed:** 45–68 t/s generation in the server with n-gram drafts on by default (`AdaptiveDraft(NgramDraft())`, `--spec-ngram off` disables), latest "about 40" [owner logs]. Their first run's exit line said 46 ms kernel wait per launch against 15 ms in the agent benchmark; that average likely includes the slow first launch [unverified].
- **Crash at 00:53 (`gpucore.7418.gpu`) diagnosed:** a shutdown race, not a decode kernel. Ctrl-C ran `ae_free` (hipFree of every buffer) on the main thread while the request thread was still launching. The kernel read freed VRAM, which gave GPU page faults on addresses outside every live allocation in the dump, a hung launch, then the 5 s watchdog abort [verified from the kernel log and the host core stacks: main thread in `ae_free → hipFree`, request thread in `ae_step → launch → abort`].
  - Fix: shutdown stops generation at the next token, waits for the request lock, then frees and keeps the lock. A closed `Engine` raises. `ae_free` synchronizes the device first (expert copies). Unit-tested; not GPU-run.
- **Per-request `perf` log lines:** launches by token count (wall time with sampling, and kernel alone); host ms per launch; expert reads from RAM; GPU core/memory clock and load (sysfs, 4 reads/s while generating). Purpose: find where the owner's runs lose time. Same numbers in `/stats` → `last.perf` and the web UI telemetry. [unverified on GPU]
- **Draft length** now weighs measured launch costs (`LaunchCost`), not the fixed table.
- **Web UI** repaints at most every ~120 ms (it laid out the whole reply on every token, on the GPU the engine runs on).
- **Machine note** [verified 2026-12-21, read-only]: LACT runs the 9060 XT in manual mode with +100 MHz core offset, −20 mV and power profile BOOTUP_DEFAULT; mclk sits at 1258 MHz (three monitors). Not changed.
- **Next kernel target, decode attention** [estimate, unverified]:
  - The phase uses `NS = VG / n_head` splits: 2 for one token, 1 inside a 2–4 token verify.
  - Each wave walks positions one at a time, waiting a full memory latency per position, and each of the 8 query heads of a KV group re-reads that group's K/V.
  - Roughly 1.3 ms/token at 2k context and 5 ms at 8k, and worse in verify launches.
  - Plan: one unit per KV group for a position range (K/V loaded once for 8 heads), several positions in flight per wave. Standalone test first.
- **Unit tests:** 69 of 69 pass.

**Missing compared with the llama.cpp path (the work list, in order):**
1. **Speculation, rest of it.**
   - ~~Switch n-gram drafts on in the server and CLI.~~ Done 2026-12-20.
   - MTP drafts: plan is the nextn layer fused into the verify launch, with input (h_j, argmax_j) per row and a reduced draft vocabulary.
   - DFlash2.
   - A multi-row output head; the first attempt hung, see the incident above.
2. QSA sparse attention. The engine uses full attention, so it is exact only below 2048 tokens of context [unverified how much quality changes above that].
3. Further prefill gains.
   - At ubatch 1024: MoE about 520 ms, partly PCIe streaming of the pinned experts; dense 190–290 ms; GDN 158 ms (sequential per token); hc 78 ms.
   - Options: chunked GDN, and keeping hot experts resident for prefill.
4. KV quantization; multiple users.
5. PLE n-gram host page faults: about 0.3–2.3 ms per decode step.
6. IQ1/IQ2/IQ3 quant types. Other models: qwen35 0.8B, Muse Glimmer, NemoChonk.
7. Vulkan, CUDA and gfx1151 ports.

## Current state (read this first; the sections below are a chronological log)

| Machine | Default | Speed | Source |
|---|---|---|---|
| RX 9060 XT, UD-Q4_K_M | Vulkan, GPU mode, MTP d2 | 61.0 t/s mean, about 70 warm | agent-measured 12-05 |
| RX 9060 XT, UD-IQ4_XS | same | 68.6 t/s | agent-measured 12-05 |
| RX 9060 XT, IQ4_XS + q4_K dense/lm_head (opt-in, lossy) | same | 79-82 bench; 90-95 owner-reported | 12-05 |
| Ryzen AI Max+ 395 (Strix Halo), GSQ-RCO IQ3_XXS | Vulkan, unified, MTP d2 | 82.8 t/s at temp 0 (78.6 before the gfx1151 kernels); 61.3 without MTP | agent-measured 12-10 |
| Strix Halo, same file, DFlash2 n3 + ngram-mod, `-ub 4096`, ctx 262144 | Vulkan, unified, n-gram in VRAM, no MTP, thinking off | 167-196 t/s decode, peaks of 254-275; prefill about 1000-1100 t/s at 10k tokens; output copies its context (draft acceptance 0.80-0.86) | owner-run 12-11, single session |
| RTX 3050 laptop, GSQ-RCO IQ3_XXS | CUDA, MTP d2 | 21.0 t/s at temp 0.7 (12-07); 28-30 warmed at temp 0 (12-08, different settings) | agent-measured, noisy |
| Strix Halo, GSQ-RCO IQ3_XXS, `--users N` | Vulkan, unified, MTP d2 | total 92 / 115 / 133 / 166 / 193 t/s at 1 / 2 / 4 / 8 / 16 users (math, temp 0.7) | agent-measured 12-12, single runs |

**Laptop re-quant (2026-12-09):** q4_K dense + lm_head (imatrix) is built and measured, opt-in, see the last section.

**LAN access (2026-12-20):** `ampere run` now passes `--host 0.0.0.0` (new `--host` option; `--host 127.0.0.1` = this PC only) and prints the LAN URL. ufw is active on the 9060 XT PC, so port 8080 must be allowed there (`sudo ufw allow from 192.168.178.0/24 to any port 8080 proto tcp`). No API key is set: anyone on the LAN can use the server.

**Open (owner's call):**
- Using the expert-pruned file (224 of 256 experts, -1.57 GiB, opt-in), and on which machine. It is not measured on a dGPU; on the Strix Halo it is 3% slower.
- A CUDA kernel for the IQ3_S expert weights (63% of the laptop model's expert data). Offered 12-08, not answered. Experts are about 20% of measured GPU time, and beating ggml's kernel is not certain.
- Making the re-quantized laptop file the recommended one (see the last section).
- "Skip the staging copy" (resident experts read directly): not started.
- DFlash2 as the default on AMD.
- Prompt chunking while others generate (`LLAMA_AMPERE_PREFILL_CHUNK` 512, `_SHARE` 0.5): chat users get 2-4x faster replies, long prompts
  wait 20-50% longer and total throughput drops 5-13%. The default favours chat users; 1024 / 0.5 is the measured middle ground.

**Not verified:**
- The Strix Halo vs plain llama.cpp benchmark (`tools/bench/unified_vs_plain.sh`) has not been run. Unified mode itself now runs (see the last section).
- The gfx1151 kernel changes are not re-measured on the 9060 XT or the laptop. The table is gated to RDNA3-class AMD iGPUs; the fusions are not, so the 9060 XT (RDNA4) also gets them.
- Nothing since 12-06 has been run on the 9060 XT: the NVIDIA planner changes, the parallel expert copy (it also applies to the dynamic cache on AMD) and the patch rebuild.
- On the laptop: `imatrix`, a full `quantize`, `--dflash2-n-max 7`, and the cause of the roughly 30% run-to-run spread.
- Several users on the 9060 XT (the expert bank shrinks by about 0.72 GiB per extra user) and on CUDA (open upstream MTP bugs with more than
  one slot). The Vulkan multi-user kernels and their thresholds were tuned on gfx1151 only; DFlash2 with several users was measured without
  a depth cap.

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

## Phase 1 open questions (closed)
The project moved on to Phase 2 and 3 on the patch-series stack of ADR-0001. Packages were installed, GPU benchmarks run, and a Strata comparison reported by the owner (below).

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

## NVIDIA laptop (2026-12-07): runs on CUDA
Owner request: run on a laptop with an RTX 3050 6 GB, 16 GB RAM, Ryzen 5 7235HS (4C/8T), with `alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF` IQ3_XXS in `~/Documents/model/`.
- **Model** `[verified 2026-12-07]`: qwen4exp, profile assertions match. Dense VRAM set 1.81 GiB, trunk experts 11.28 GiB, n-gram table 10.73 GiB. The repo targets the alesha-pro Strata fork `[from source: https://huggingface.co/alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF]`, but the GGUF loads in our pin. The n-gram shard has a non-standard name; `ampere/splits.py` links both under split names in `~/models-ampere/` (originals untouched).
- **Changes:** `cuda` backend in `ampere.sh`/planner/bench (default on NVIDIA-only machines); NVIDIA detection through nvidia-smi; on cards up to 8 GiB: VRAM reserve 0.5 GiB on top of current use (deliberate exception to the 2.5 GiB rule, which is about the 9060 XT), ctx 16384, `-ub` 512; 0.5 GiB extra CUDA headroom; threads = physical cores (max 6).
- **Results** `[verified 2026-12-07, but with a game and Discord/Steam running, so a lower bound]`: CUDA + MTP d2 decodes at about 5-12 t/s (varies by prompt). A 7.3k-token prompt completed at 13 t/s. With `-ub 1024` and no extra headroom the same prompt ran out of VRAM.
- Docs (README, ARCHITECTURE §15, patches/README, CLAUDE.md) now cover NVIDIA.
- **Not done:** `bench`/`quantize`/`imatrix`/`ppl` now pick the build from the detected GPU; on CUDA `ppl` and `quantize --dry-run` ran `[verified 2026-12-07]`, `imatrix`, a full `quantize` and `./ampere.sh bench` were not run. CUDA without MTP, Vulkan on this laptop (benchmarked later the same day, see below), a clean run on an idle machine, the slow long-prompt path (to try: `--no-op-offload`, `--moe-cache-cpu-share`, smaller `-ub`). GPU mode (patch 0002) stays off here: Vulkan-only, and its pinned experts don't fit 16 GB of RAM.
- The AMD machine's behaviour should be unchanged (unit tests pass) `[not re-run on the 9060 XT]`.

### DFlash2 on the laptop, and idle-machine numbers (2026-12-07)
`[verified 2026-12-07]`, game closed, CUDA, ctx 16384, 6 chat prompts x 2 reps, 96 tokens, temp 0.7, second-rep mean:
- DFlash2 (`--dflash2`, Q8_0 draft converted on this machine): works, **18.2 t/s**, acceptance 0.37, VRAM peak 5.10 GiB, expert cache 1536 MiB.
- MTP d2 (default): **21.0 t/s**, acceptance 0.54, VRAM peak 5.18 GiB, cache 1792 MiB. MTP stays the default. Per-prompt spread is large (7-30 t/s); code-only prompts not compared.
- Long prompt (7.3k tokens) with DFlash2: no OOM, 148 t/s first pass, 345 t/s second. This replaces the 13 t/s above, which was measured with the game running.
- `ampere.bench.ab` has a `--dflash2` option.

### Custom-kernel request for the laptop (2026-12-07): no CUDA port
The owner asked for the AMD-style custom path (patch 0002 GPU mode) on the 3050. `[verified 2026-12-07]`, same bench settings as above, second-rep means:
- Vulkan plain: 17.0 t/s. Vulkan + GPU mode forced (`LLAMA_MOE_CACHE_GPU=1`, spare 4): about 19.4 t/s (from the server log), VRAM-bank hit rate 51%. About 10 GiB pinned; MemAvailable fell below 0.9 GiB and a watchdog killed the server before the bench finished. **Not usable on 16 GB; keep it off.**
- A CUDA port of 0002 would need the same pinned set, so it was not written.
- CUDA `--moe-cache-cpu-share` 0.25 / 0.5 / 1.0: 12.8 / 9.1 / 8.6 t/s. Keep the default 0.
- **Noise:** a repeat of the CUDA default gave 15.3 t/s against 21.0 earlier. Single runs here vary by about 30% (cause not investigated), so CUDA vs Vulkan vs GPU mode is not settled.

### Parallel expert copy, the laptop's "custom kernel" (2026-12-08)
Owner asked again for a custom kernel for the laptop. Profiled first (temporary instrumentation, removed) `[verified 2026-12-08]`:
- GPU time per op: dense quantized matvecs about 35%, expert `mul_mat_id` about 20%, the rest small ops; together only about half of wall time.
- The MoE cache's `copy()` spent 67 s of the run in a single-threaded memcpy from the mmapped experts to pinned staging (about 3.5 GB/s once warm), with the GPU idle. Hit rate 67%.
- So the work went into that copy (`src/llama-moe-copy.h` in patch 0002), not a GPU kernel.
- Result, temp 0, 3 reps, order alternated, warmed (last rep) means of 3 runs each: 1 thread 25.2 t/s, **4 threads 28.4 (+13%)**, 8 threads 26.3. 4 beat 1 in each of the 3 rounds. Whole-run means differ less (18.7 / 19.3 / 20.4); run-to-run noise stays large.
- Output: same md5 across thread counts in all runs but one (the first 1-thread run of the series differed; later 1-thread runs matched).
- Possible next steps: skip the staging copy for experts already resident (registered/mapped memory), then the dense matvec kernels (q8_0/q6_K/q5_K).
- Long prompt (7.3k tokens, MTP), 1 vs 4 copy threads, first / second pass t/s: 1 thread 157/269 and 112/239; 4 threads 108/275 and 111/289. No clear difference either way `[verified 2026-12-08]`.

### Own CUDA kernel for the short Q8_0 matvecs (2026-12-08)
Owner insisted on a custom GPU kernel for this laptop and model. `mmvq-q8-fast.cu` (in patch 0002) `[verified 2026-12-08]`, `tools/bench_q8_kernel.cpp`, RTX 3050 laptop:
- Matches the CPU backend on all tested shapes (nmse < 1e-13). Not bit-identical to ggml's CUDA kernel (summation order).
- Faster: 256x8192 (hc up) 30.2 -> 19.4 us and 512x2048 10.2 -> 6.5 us at 3 vectors; about 5-10% at 1 vector.
- Not used above 512 columns: 2048x512 was equal, 8192x260 up to 1.2x slower (memory-bandwidth bound).
- End to end (1 run each, temp 0, last rep): 30.5 t/s on, 28.8 off. Within this laptop's noise; the microbenchmark suggests the true gain is only about 1-2%.
- The large dense matvecs are close to memory bandwidth, so a bigger gain needs fewer bytes (re-quantizing the Q8_0 dense weights, lossy, `./ampere.sh quantize`), not another kernel.

### Follow-ups from the laptop sessions (2026-12-07/08)
- `--moe-cache-cpu-share [F]` is now an `ampere run`/`plan` option (no value: 0.5), added on owner request. It was slower on this laptop (see above).
- Expert data of the laptop model by tensor type, counted from the file `[verified 2026-12-08]`: IQ3_S 63%, IQ2_S 16%, IQ3_XXS 8%, IQ2_XXS 6%, IQ2_XS 6%, IQ1_M 1%. "IQ3_XXS" in the file name is not what most experts use. The shared-expert and hyper-connection matrices are Q8_0.
- GPU time in the 12-08 profile: Q8_0 matvecs about 4.5 s, IQ3_S about 3.8 s (the two largest).
- Owner preference: expose engine options even when they measured slower; report the numbers and let the owner choose.

### Laptop re-quant: dense + lm_head to q4_K (2026-12-09)
Owner asked for the smaller-bytes-per-token option on the 3050 model. `./ampere.sh imatrix` (28 min on the laptop, 220k tokens of llama.cpp docs) then `quantize`. Files in `~/models-ampere/`: `...-AMPERE-q4_K-imat-0000{1,2}-of-00002.gguf` (and a no-imatrix variant `...-q4_K-dense+output-...`). Shard 2 (the n-gram table) is a symlink to the original, which was checked byte-identical first. `[verified 2026-12-09]`
- **Size:** 25.3 vs 25.8 GiB. Only 0.46 GiB changes (Q8_0 0.46 -> 0.24, Q5_K, lm_head), so the gain is small compared with AMD.
- **Perplexity** (AMPERE's docs, 1 run, +/-0.2): original 9.2124; no imatrix 9.5506 (+3.7%); **imatrix 9.3494 (+1.5%)**.
- **Decode** (ctx 16384, temp 0, 3 reps x 6 prompts x 96 tokens, mean / last rep, t/s; sd about 9 per run):

| run | expert cache | mean | last rep |
|---|---|---|---|
| original 1 | 1792 MiB | 20.0 | 26.3 |
| original 2 | 2048 MiB | 27.9 | 30.9 |
| imatrix 1 | 2304 MiB | 29.8 | 36.2 |
| imatrix 2 | 2304 MiB | 28.7 | 35.7 |
| no imatrix | 2304 MiB | 26.9 | 33.9 |

- **Reading:** the cache grows by 256-512 MiB. The planner sizes it from the VRAM in use at start, so the two original runs got different caches (1792 vs 2048), which confounds run 1. Like for like (original 2 vs both imatrix runs): about +3% mean and +15% on the last rep. That is plausibly a gain of 5-15%, but not established against this laptop's noise. The no-imatrix file sits between, with worse quality.
- **Not default.** Lossy (+1.5% perplexity); outputs differ from the original.
- **Tool fix:** `llama-quantize` aborted on any file containing IQ2/IQ1 tensors without an imatrix, even for tensors it only copies. Patch 0002 now requires the imatrix only for tensors whose type changes (`src/llama-quant.cpp`). Without it, `quantize` could not run on this model at all.
- **Not done:** pipeline quality on real tasks, long-prompt speed, DFlash2 with this file.

## Unified memory mode for Strix Halo (2026-12-10): code done, benchmark pending (no machine yet)
Owner request: on Strix Halo (Ryzen AI Max+ 395), detect the APU, budget from GTT + carve-out without counting RAM twice, put every weight
(experts included) on the iGPU with no `-cmoe`, expert cache or PCIe split, keep dGPUs unchanged, then benchmark against plain llama.cpp
Vulkan with and without MTP. The owner is not on that machine yet, so this session (on the NVIDIA laptop) wrote and tested the code only.
Design: [ADR-0002](decisions/ADR-0002-unified-memory-apu.md), [ARCHITECTURE §18](ARCHITECTURE.md).
- **Code:** APU detection (`ampere/hw/detect.py`), `plan_unified`/`unified_budget` (`ampere/planner/plan.py`), `--no-unified` (run/plan/bench),
  `./ampere.sh build vulkan-plain` (unpatched checkout of the pin in `third_party/llama.cpp-plain`, from the local clone), `bench --plain`
  (same flags, AMPERE env vars removed), `bench` now records MemAvailable's minimum, and `tools/bench/unified_vs_plain.sh` (4 arms x 3 rounds,
  engine order alternated per round, summary table). The HIP build target can be set with `AMPERE_GPU_TARGETS` (gfx1151; HIP not tried).
- **Verified here** `[verified 2026-12-10, NVIDIA laptop]`:
  - 20 unit tests pass (4 new: unified flags/budget, RAM counted once, opt-out and dGPU unchanged, APU detection on a fake sysfs).
  - 72 dGPU planner outputs are identical to before the change.
  - `./ampere.sh plan` on the laptop is unchanged (CUDA, `-cmoe`, 1792 MiB).
  - Simulated Strix Halo hardware with the laptop's GGUF: 15.7 GiB on the iGPU, with the split and the warnings as intended.
  - `./ampere.sh build vulkan-plain` builds unpatched llama.cpp at the pin. `bench --plain` started it with the planner's full command line (MTP + ngram-simple, `--lazy-mode`, `--load-mode`) and it generated with MTP acceptance 0.55. This was a smoke test only (1 rep, 32 tokens, dGPU plan with `-cmoe`), not a speed result.
- **Not verified:** everything on real APU hardware, in particular:
  1. **Detection:** `python3 -c "from ampere.hw.detect import detect; print(detect())"` should show `unified=True, gfx='gfx1151'`, carve-out
     and GTT sizes matching `/sys/class/drm/card*/device/mem_info_{vram,gtt}_total`. If not, `AMPERE_UNIFIED=1` and fix the table.
  2. **Vulkan heap:** `vulkaninfo --summary` / the llama-server log. Does RADV report GTT as device-local with a small carve-out, and does the
     whole model load (log "Vulkan0 model buffer size" ≈ the planned weights)? Watch `mem_info_gtt_used` and MemAvailable while it loads.
  3. **Benchmark:** `tools/bench/unified_vs_plain.sh <model>` (add `EXTRA=--pp` for prefill). Report both arms with the spread across rounds,
     including a tie or a loss. Expected `[estimate, not measured]`: parity without MTP (same kernels, same flags), and with MTP at most the
     draft-vocab trim's +3–6% measured on the 9060 XT.
- **Rough ceiling** `[estimate]`: about 256 GB/s theoretical LPDDR5X-8000 on 256 bit `[unverified spec]`. About 3 GiB of weights are read per token
  (UD-Q4_K_M: 2.4 GiB dense + about 0.6 GiB of experts), which bounds decode near 70–80 t/s before MTP. Measured bandwidth will be lower.


## Strix Halo session (2026-12-10): kernels for gfx1151, weight placement options
First run on the Ryzen AI Max+ 395 (Radeon 8060S, 512 MiB carve-out, 117 GiB GTT, 125 GiB RAM, memlock 8 MiB). Model: the laptop's GSQ-RCO IQ3_XXS
(`~/models-ampere/...GSQ-RCO-IQ3_XXS/`, links to `~/Documents/model/`); `/home/rat/models` does not exist on this machine.
Owner request: "an optimized custom hardware-fit kernel for this device, faster than the current config", and a choice of vram/ram/ssd for the
n-gram table and for the experts, with options to force the placement.
- **Unified mode works on the hardware** `[verified 2026-12-10]`: detection gives `unified=True, gfx1151`; the plan put 15.7 GiB on the iGPU from GTT; the
  baseline was 80.3 t/s (MTP d2, temp 0, 12 prompts x 256 tokens).
- **Profile** (no MTP, `GGML_VK_PERF_LOGGER`): 132 GB/s effective vs 232 GB/s for the lm_head mat-vec; about 2250 dispatches per token at about 1.3 us;
  bf16 mat-vecs at 83-155 GB/s. The GPU is the bottleneck (main thread about 47% busy).
- **Kernels (patch 0002, Vulkan):** an RDNA3-iGPU mat-vec table (bf16 large workgroups: 21.9 → 13.0 us for 512x2048), and two fusions
  (`MUL_MAT→SCALE` epilogue, `SIGMOID→SCALE→DSV4_HC_POST`). Details are in patches/README and ARCHITECTURE §19.
  - No MTP (3 prompts x 200 tokens, temp 0): 58.1 → 59.7 (fusions only, byte-identical output) → 61.3 t/s (with the table).
  - MTP d2, `./ampere.sh bench`, temp 0, 3 rounds, order alternated, A/B in the same binary (old = `LLAMA_VK_NO_IGPU_TUNING=1 LLAMA_VK_NO_AMPERE_FUSION=1`):
    old 78.2 / 78.6 / 79.0, new 81.8 / 83.9 / 82.6 → **+5.3%**, acceptance unchanged (0.63). At temp 0.7 the means tie (74.5 vs 74.5) because
    acceptance varies 0.54-0.57 between runs; the last-rep means are 73.9 vs 70.1.
  - Quality: decode-path perplexity (`-ub 1`, 8x512 tokens of AMPERE docs): 8.498 new vs 8.475 old, ±0.50. The table changes summation order, so greedy
    outputs differ from the old kernels after some tokens.
  - Prefill unchanged: about 1000 t/s at 7.2k tokens in both arms.
  - Tried and not kept: wave32 for all mat-vecs, large workgroups for every shape (-15%), more rows for k-quants, forced/disabled MMVQ.
- **Placement:** `--ngram` / `--experts` `auto|vram|ram|ssd`, `--force-ngram`, `--force-experts` (run, plan, bench). Engine support in patch 0002:
  n-gram row chunks for Vulkan (4 GiB binding limit), `LLAMA_AMPERE_PLACE_LOCK/_EVICT`. 28 unit tests pass (8 new). 80 of 84 earlier
  planner outputs are identical; the other 4 (`--ngram ram`) now take the table size from the GGUF (10.73) instead of 10.8.
  - Strix Halo, MTP d2, 128 tokens, 1 rep: n-gram vram 83.1, ram forced 82.4, ssd forced 76.3 t/s; experts ram forced 30.8, experts ssd 31.7 t/s
    (CPU-computed); no MTP, n-gram in vram: 60.9 vs 61.3 for ssd (output identical).
  - Not run on the 9060 XT or the laptop (placement on a dGPU is tested by unit tests only).
- **Next ideas:** fuse more of the hyper-connection chain (SILU into the following mat-vec, RMS_NORM_MUL into the first). The dispatch floor is about
  2.6 ms of 16.3 ms per token. Also: run `unified_vs_plain.sh`; try HIP on gfx1151; raise memlock so `--force-* ram` can pin.

### Custom fused hyper-connection kernel (2026-12-11)
Owner: the custom kernel was the main target. Written: `ampere_hc_down` + `ampere_hc_up_pre` (Vulkan, patch 0002, details in patches/README),
replacing the 5-kernel hyper-connection chain that runs 80 times per token. `[verified 2026-12-11, Strix Halo]`
- Correct: decode-path perplexity, kernel on/off: 7.694 / 7.726 (1 token per step), 7.681 / 7.614 (3 tokens per step), ±0.62.
- Kernel time per hyper-connection: 28.4 us vs ~37 us (1 token), 35.8 vs ~41.6 us (3 tokens); total GPU time with MTP -2.4%.
- End to end, same binary, `LLAMA_VK_NO_HC_KERNEL=1` as the off arm:
  - no MTP, 3 prompts x 400 tokens, 3 rounds: on wins every round, about **+2%** (59.4 vs 58.2 t/s mean).
  - MTP d2 (the default), `bench`, temp 0, 4 rounds alternating: **tie**, on 79.3 vs off 79.4 t/s (acceptance 0.61-0.64 moves runs by more).
  The GPU-time saving does not fully reach wall clock with MTP; likely cause: the fused chain must stay contiguous, so the graph optimizer can no
  longer overlap independent nodes (recurrent-state copies) with it. Not proven.
- Kept on by default (correct, not slower within noise). Not yet measured on the 9060 XT (same Vulkan path; the gfx1151 subgroup defaults apply).

### Output reuse on the next turn (prompt cache), 2026-12-11
Owner: "make sure the output is cached and can be reused from the model". Checked on the Strix Halo against the owner's running server
(DFlash2 + ngram-mod, `--reasoning off`, server defaults `--ctx-checkpoints 32`, `--cache-ram 8192`). `[verified 2026-12-11]`
- **It already works; no engine change was needed.** Each turn reuses the previous prompt plus the whole reply. The reply's last token is
  sampled but never decoded, so it is processed with the new message. Only the new message is processed:
  - plain chat: cache_n 680 = 503 + 177 of 178 generated, prompt_n 17. The same holds after a reply cut off by `max_tokens`.
  - tool calls: cache_n 698 = 660 + 38 of 39, prompt_n 15. The template re-renders the tool-call arguments token-identically.
  - thinking mode (template round trip, token IDs): the history rendered with `reasoning_content` matches the generated tokens exactly
    (247/247 and 503/503).
  - The idle slot is kept in the RAM prompt cache: a new conversation with the same system prompt reused 499 of 503 tokens.
- **Why it matters here:** the model has recurrent layers. Any token mismatch inside the reply rolls back to the checkpoint at the end of
  the previous prompt and reprocesses the whole reply. Checkpoints are only taken during prompt processing, not during generation.
- **Client caveat:** with thinking on, the client must send `reasoning_content` back with the assistant message. The template keeps
  reasoning by default (`preserve_thinking`). A client that drops it makes the history differ right after `<think>`, so every reply is
  reprocessed. Clients that edit or trim earlier replies have the same effect.
- Regression check: `python3 tools/check_cache_reuse.py [--port 8080]` against a running server (it replaces the slot's cache).
- Not checked: `--reasoning auto` set on the server (thinking was tested through `chat_template_kwargs`), and DFlash2 off or MTP. Only one
  server fits in GTT, so a second one with other flags could not be started.

### Owner-run: DFlash2 + ngram-mod on Strix Halo, 167-196 t/s (2026-12-11)
`[owner-run, from the server log; single session, workload not recorded]`
`./ampere.sh run --ubatch 4096 --no-mtp --dflash2 --dflash2-n-max 3 --ngram vram --effort off --spec-ngram ngram-mod --ctx 262144`
on the GSQ-RCO IQ3_XXS file. Unified plan: 30.9 GiB on the iGPU, 80.4 GiB RAM left.
- Request 1: 10,258-token prompt at 1,093 t/s; 3,169 tokens decoded at **167.4 t/s**. Draft acceptance 0.80, mean draft length 15.3.
- Request 2: 13,426 tokens reused from the cache (`f_keep = 1.000`, which confirms the reuse check above in real use). The 3,025 new
  tokens ran at 1,002 t/s, then 3,342 tokens decoded at **195.7 t/s**. Draft acceptance 0.86, mean draft length 21.2.
- 3-second windows ranged from 108 to 275 t/s.
- **Reading:** draft lengths of 15-21 tokens mean `ngram-mod` was matching long runs already in the context (code edits or agent loops).
  This is a best case for that workload; it is not comparable to the 82.8 t/s chat benchmark (MTP d2, 12 prompts x 256 tokens, temp 0).
- **Not done:** an A/B of these flags against the default plan on the same workload through `./ampere.sh bench`. Without it, the share of
  the gain from DFlash2 n3, from ngram-mod and from `-ub 4096` is unknown, and the defaults are unchanged.

### Expert pruning of the GSQ-RCO IQ3_XXS (2026-12-12)
Owner: "prune the model without losing too much quality". Details and every number: [expert-pruning.md](research/expert-pruning.md). `[verified 2026-12-12, Strix Halo]`
- New tools: `tools/expert_stats.cpp` collects router statistics per expert, including REAP's g·‖out‖, for trunk and MTP blocks.
  `tools/prune_experts.py` writes the pruned GGUF by copying byte slices, with no requantisation; the n-gram shard is a symlink.
  `tools/gen_calib_chat.py` generates chat calibration text from the model itself.
- The planner and profile accept pruned files: matching uses `ampere.prune.expert_count_orig`, and in GPU mode the hot seed is renumbered (`plan.pruned_seed`). 29 tests pass.
- Results against the original (KLD on held-out wiki, code, chat and German text):
  - 192 experts costs too much: wiki +4-12% perplexity, top-1 agreement 81-86%.
  - **224 is close.** Wiki +0.3-1.4%, code +0.3%, chat top-1 about 92%.
  - The paper's mean REAP score was the worst ranking.
- The plain 224 file once answered a German question in English. With German chat calibration added (x3): 20/20 answers in German, German perplexity 1.836 vs 1.861 (original 1.772).
- **Recommended file (opt-in):** `~/models-ampere/pruned/...-AMPERE-prune224-de-0000{1,2}-of-00002.gguf`, 13.65 GiB model shard (was 15.22).
- Bench on the Strix Halo: 84.7 / 86.1 t/s vs 87.9 / 88.1. MTP acceptance 0.55 vs 0.58, because the MTP block is pruned too. GTT -1.6 GiB.
- `~/models-ampere/pruned/` holds 8 variants (103 GB); only `prune224-de` is needed. Calibration inputs, stats and logs: `~/models-ampere/pruned/calib/`.
- Not done: the 9060 XT and the laptop (where the smaller expert set should matter), expert merging, task benchmarks.

### Several users at once: `--users N` (2026-12-12)
Owner: "add the ability to have multiple users at once". `[verified 2026-12-12, Strix Halo]`
- **What it does:** `ampere run|plan|bench --users N` starts llama-server with `-np N -c N*ctx`: N slots, each with its own `--ctx` of KV and
  its own recurrent state. Default 1, and the 1-user plan is unchanged (unit test).
  - Not llama.cpp's shared KV pool (`-kvu`): with that, the server saves idle slots to the RAM prompt cache and clears them when a new task starts,
    which would undo the next-turn reuse checked on 12-11. With separate slots, a returning user is matched to their slot by prompt similarity.
- **Engine:** no change needed. Upstream MTP, DFlash2 and n-gram speculation are per-sequence; patch 0002 touches only the DFlash2 capture.
- **Planner:** KV and MTP KV are counted for N x ctx, plus `slot_extra_mib` = 160 MiB per extra slot (profile, calibrated from the GTT peaks
  below). On a dGPU this comes out of the expert bank. CUDA + MTP + N > 1 warns: upstream #30368 / #33673 are open.
- **Measured** (GSQ-RCO IQ3_XXS, unified, MTP d2 + ngram-simple, ctx 32k, temp 0, 6 chat prompts x 256 tokens, 1 rep):

| users | total t/s | per request t/s | acceptance | GTT peak |
|---|---|---|---|---|
| 1 | 86.9 | 89.7 (84-96) | 0.61 | 16.13 GiB |
| 4 | 103.8 | 26-27 with 4 in flight, 57-59 with 2 | 0.62 | 18.09 GiB |

  - 4 users at once get about 1.2x the throughput of one: decode is bandwidth-bound and MTP already batches 3 tokens, so more sequences add
    little. Each user sees about 30% of the single-user speed while all 4 are generating.
  - Correctness: 3 concurrent chats (French capital, Python, a German question) answered correctly in separate slots (0, 1, 2).
    Greedy outputs differ from a 1-user run (different batch shapes change the summation order); that is expected in llama.cpp.
- **Total t/s in the server log** (patch 0002, `tools/server/server-context.cpp`, only with `--users` > 1): every 3 s while busy,
  `total (all slots): generating = K, n_gen = …, tg = … t/s, tg_3s = … t/s`, and when all slots go idle,
  `total (all slots): busy period done, N tokens generated in T s = X t/s (wall clock, incl. prompts), up to K slots generating at once`.
  `./ampere.sh bench` copies the busy-period values into `server_total_ts`. Builds `[verified 2026-12-12]`; the log lines are **not yet seen
  in a run** (the owner's `-np 16` server was running on the old binary, so no second server was started).
- **Not done:** the 9060 XT (the expert bank shrinks by about 0.65 GiB per extra user at 32k, so single-user speed drops) and the laptop
  (CUDA bug warning above); DFlash2 with N > 1; RAM used by per-slot context checkpoints (`--ctx-checkpoints 32` per slot, host RAM; not
  measured, matters on the 32 GB machine); bench with more prompts than 6 for a cleaner 4-wide number.

#### Users x task type matrix (2026-12-12)
Owner: "run tests with different amounts of users and different task types". `[verified 2026-12-12, Strix Halo]` GSQ-RCO IQ3_XXS, unified,
MTP d2 + ngram-simple, ctx 32k per user, temp 0.7, 256 tokens per reply, 1 rep (single runs, no spread). New in the bench: `--prompts
prose|code|math|edit|long` (`ampere/bench/tasks.py`, 8 prompts each; `edit` now has 8 prompts over 4 files, so it is not comparable with
earlier `edit` numbers) and closed-loop users (each sends its next request when its last one returns, max(8, 2N) requests).
Total generated t/s (all users together; the server's own `busy period done` line agreed within 0.1 t/s in every run):

| task | 1 | 2 | 4 | 8 | 16 users |
|---|---|---|---|---|---|
| prose | 81.5 | 104.8 | 91.9 | 121.5 | 146.5 |
| code | 86.8 | 114.6 | 100.9 | 128.8 | 152.3 |
| math | 91.7 | 116.9 | 99.3 | 141.5 | 168.6 |
| edit (about 1k-token prompts) | 95.3 | 106.4 | 107.7 | 105.8 | 104.8 |
| long (about 6k-token prompts) | 24.1 | 24.7 | 26.8 | 25.9 | 27.2 |

Per user (mean request t/s), short tasks: about 85-95 alone, 55-60 at 2, 25-27 at 4, 17-19 at 8, 10-11 at 16. Mean latency per 256-token
reply: about 2.8 s alone, 24 s at 16 users. MTP acceptance does not change with users (prose 0.52-0.55, code 0.62-0.64, math 0.61-0.70).
- **Short tasks scale to 1.8x at 16 users**, but **4 users is slower than 2** in all three. Likely cause `[unverified]`: Vulkan uses the
  mat-vec kernels up to 8 columns (`mul_mat_vec_max_cols`); 2 users x 3 tokens (MTP d2) = 6 fit, 4 x 3 = 12 fall to the mat-mat path,
  which costs more per token until the batch is large. Worth a profile before tuning (e.g. a mat-vec path for 9-16 columns on gfx1151).
- **edit and long are prompt-bound:** prompt processing stays at about 390 (edit) and 750 (long) t/s in total for any number of users, so
  generation totals stay flat and latency grows with users (long: 9 s alone, 141 s mean / 266 s max at 16). Several users sending long
  prompts at once queue behind each other's prefill.
- edit at 1 user decodes at 181 t/s per request (n-gram drafts, acceptance 0.80); with more users a slow request can drop to 4 t/s while
  others prefill.
- Memory (GTT peak): 16.2 / 16.9 / 18.1 / 21.1 / 27.0 GiB for 1 / 2 / 4 / 8 / 16 users; RAM never went below 86 GiB available. The planner
  was 1.6 GiB low at 16 users; `slot_extra_mib` is recalibrated from this range (160 -> 235).
- One `long` request at 2 users reported 0.0 t/s (probably an immediate end of text; not investigated).

#### Dynamic MTP depth for 3-4 users (2026-12-12)
Owner: "anything more u can optimize?". `[verified 2026-12-12, Strix Halo]` The 4-user dip above was the Vulkan mat-vec column limit:
with `--mtp-depth 1` 4 users ran math at 131 t/s vs 99 at depth 2 (2 users: 119 vs 117, tie; 8 users: 129 vs 141, depth 2 better).
- **Change (patch 0002):** each server step counts the generating slots; when slots x (1 + depth) would exceed `LLAMA_AMPERE_SPEC_TOKENS`
  (default 8, 0 = off) and depth 1 fits, the MTP depth for that step is capped (3-4 slots -> depth 1). n-gram drafts are not capped.
  `common_speculative_draft_params.n_max_mtp`; the MTP drafter stops at the cap instead of drafting the full depth. Logged as
  `AMPERE: N slots generating, MTP depth capped to 1` / `back to 2`.
- **A/B in the same binary** (`--env LLAMA_AMPERE_SPEC_TOKENS=0` = off), total t/s, temp 0.7, 1 run each unless noted:

| case | off | on |
|---|---|---|
| math, 3 users | 94.9 | **113.3** |
| math, 4 users | 102.1 | **135.3** |
| prose, 4 users | 91.9 (matrix) | **129.5** |
| code, 4 users | 100.9 (matrix) | **128.1** |
| math, 8 users (2 runs) | 137.2 / 141.6 | 133.9 / 138.2 |
| code, 8 users | 126.8 | 126.9 |
| math, 1 / 2 users | 91.7 / 116.9 (matrix) | 91.8 / 117.7 |

  3-4 users +19-41%; 1-2 users unchanged (the cap never triggers); 8 users about -2.5% on math in both paired runs, tie on code (the cap only
  acts in the tail, when 3-4 requests are left; not understood, possibly noise).
- **Next ideas, not done:** a mat-vec path for 9-16 columns on gfx1151 (would help 3-5 users at full depth and 8 users at depth 1);
  limiting prefill chunk size while other slots decode (long prompts stall the other users, see the matrix); the 9060 XT and CUDA untested.

#### DFlash2 n3 / n7, `-ub 4096`, ngram-mod, by users and task (2026-12-12)
Owner: "try with batch size 4096, dflash2 at 3 and with 7", then also with ngram-mod. `[verified 2026-12-12, Strix Halo]` Same setup as the
matrix above (IQ3_XXS, ctx 32k per user, temp 0.7, 256 tokens, 1 run per cell, no errors in 125 runs), all with `--ubatch 4096`.
Arms: MTP d2 (with the 3-4 user cap); DFlash2 n3 / n7 with ngram-simple; the same with `--spec-ngram ngram-mod`. Raw data: bench/ab.jsonl
(labels `ub4096-matrix`, `ub4096-ngrammod-matrix`). Total t/s at 1 / 2 / 4 / 8 / 16 users:

| task | MTP d2 | DFlash2 n3 | DFlash2 n7 | n3 + ngram-mod | n7 + ngram-mod |
|---|---|---|---|---|---|
| prose | 82 / 106 / 134 / 122 / 153 | 75 / 89 / 88 / 117 / 143 | 53 / 55 / 76 / 92 / 97 | 79 / 89 / 89 / 123 / 144 | 55 / 55 / 77 / 92 / 92 |
| code | 87 / 111 / 133 / 128 / 157 | 92 / 116 / 106 / 133 / 150 | 70 / 67 / 106 / 112 / 114 | 93 / 116 / 101 / 120 / 152 | 70 / 67 / 101 / 123 / 122 |
| math | 93 / 117 / 134 / 136 / 168 | 91 / 107 / 110 / 137 / 176 | 77 / 80 / 104 / 138 / 149 | 97 / 113 / 111 / 145 / 164 | 81 / 82 / 107 / 132 / 143 |
| edit | 95 / 109 / 104 / 111 / 112 | 103 / 115 / 112 / 115 / 117 | 90 / 88 / 102 / 110 / 104 | 99 / 114 / 102 / 112 / 119 | 92 / 88 / 100 / 108 / 91 |
| long | 27 / 30 / 30 / 29 / 29 | 27 / 29 / 28 / 29 / 30 | 24 / 24 / 26 / 27 / 27 | 26 / 28 / 30 / 29 / 31 | 24 / 24 / 27 / 28 / 27 |

- **`-ub 4096` vs 1024 (MTP):** short tasks unchanged (the 4-user column differs because of the MTP cap, not the ubatch). Long prompts:
  prompt processing 800-815 vs 730-765 t/s at 2+ users, total +10-20%, latency -5 to -10%. Costs about 3 GiB more compute buffer (planner).
- **DFlash2 n3 vs MTP:** better on edit (+3 to +8%) and code at 1-2 users (+5%); worse on prose (-8 to -34%); about even on math and long.
  DFlash2 gets no 3-4 user cap (it is MTP-only), so at 4 users MTP wins by 20-50% on prose, code and math.
- **DFlash2 n7 is worse than n3 everywhere** (acceptance 0.21-0.45 vs 0.40-0.67), 15-40% slower at 1-2 users.
- **ngram-mod vs ngram-simple:** no consistent difference on these tasks (within single-run noise, either direction). The owner's 167-196 t/s
  run had outputs that copied long runs of a 10k+ context; none of these prompt sets reproduce that.
- **Reading:** keep MTP d2 as the default, and for multi-user use; `-ub 4096` is worth it where long prompts matter and memory allows.
  DFlash2 n3 fits code-edit and agent workloads at 1-2 users. Next ideas: a DFlash2 equivalent of the 3-4 user cap; an agent-style prompt set
  (long context, copied output) to measure the owner's workload.

#### Kernels for 9-64 token steps, and long prompts no longer stall other users (2026-12-12)
Owner: "try to create a better kernel for 3-8 users and try to make other users long prompts not stall others". `[verified 2026-12-12, Strix Halo]`
All in patch 0002, all with env switches for A/B; math prompts, temp 0.7, 256 tokens, 1 run per cell.

**Profile first** (`GGML_VK_PERF_LOGGER`, 4 users with the MTP cap off = 12-token steps vs 2 users = 6): GPU time per step 78.8 vs 33.7 ms.
Routed experts (MUL_MAT_ID) 4-5x (mat-mat tiles mostly empty: nearly every expert gets one token), dense mat-mats about 3x, and the fused
hyper-connection kernel (`ampere_hc_*`) only covered up to 8 tokens.

**Changes** (`ggml-vulkan.cpp`):
1. `LLAMA_VK_MMV_ID_MAX_TOKENS` (default 64, upstream 8): MUL_MAT_ID uses the mat-vec-id kernel up to 64 tokens. The largest gain.
2. `LLAMA_VK_MMV_SPLIT_COLS` (default 16): dense MUL_MAT with 9-16 tokens runs as mat-vec dispatches of at most 8 columns
   (`ggml_vk_mmv_cols_ok`, only where chunk offsets stay aligned and the matrix is <= 64 MiB: the lm_head is bandwidth-bound and splitting
   reads it twice). Tried and dropped: mat-vec pipelines for 9-16 columns (80 t/s vs 133; 116 with one row per workgroup).
3. `LLAMA_VK_HC_MAX_NT` (default 16, was 8): the fused hyper-connection kernels have pipelines for 1-16 tokens.
- Correctness: `test-backend-ops -o MUL_MAT` 40/40 against CPU (new cases: 9/12/16/17/24 tokens, k 2048, the model's weight types);
  decode-path KLD at `-ub 12` vs the upstream paths: 0.0263, top-1 93.1%. Upstream's own 6-token path vs its 12-token path: 0.0270, 92.5%.
  Perplexity 8.52 vs 8.42 (+/-0.49).

| users | old kernels | new kernels | new, MTP cap off |
|---|---|---|---|
| 1 | 92.2 | 92.3 | 91.9 |
| 2 | 116.4 | 115.1 | 116.8 |
| 3 | 126.1 | 122.7 | 122.0 |
| 4 | 132.9 | 132.7 | 125.7 |
| 8 | 132.8 | **165.9** | 167.1 |
| 16 | 161.4 | **192.8** | 188.7 |

- 8 users +25%, 16 users +19%. 1-4 users unchanged: the MTP cap already keeps those steps at <= 8 tokens. The cap stays on (4 users
  133 vs 126 without it). Split up to 24 columns at 8 users: 161-164 (no gain). Long prompts at 1 user: 723 vs 742 t/s prompt (noise level).

**Long prompts stalling other users** (`server-context.cpp`): while any slot generates, prompts are processed in chunks of
`LLAMA_AMPERE_PREFILL_CHUNK` (default 512) tokens, and after each chunk decode-only steps run for (1-share)/share of its time
(`LLAMA_AMPERE_PREFILL_SHARE`, default 0.5). `0` for either = upstream. New bench task `--prompts mixed` (prose and about 6k-token prompts
alternating; reports `short` and `long` separately). Before the kernel changes:

| users | short replies t/s (off -> on) | short wait s | long wait mean / max s | total gen t/s |
|---|---|---|---|---|
| 2 | 29 -> 54 | 10.4 -> 8.3 | 12.4 / 17.8 -> 14.9 / 18.5 | 41.5 -> 40.6 |
| 4 | 13 -> 37 | 21.0 -> 11.2 | 20.2 / 27.8 -> 31.2 / 76.5 | 46.7 -> 40.8 |
| 8 | 6.4 -> 22.8 | 41.4 -> 20.7 | 45.9 / 67.7 -> 55.4 / 99.7 | 41.5 -> 39.1 |

4 users, other settings: chunk 1024 / share 0.5: short 30 t/s, long 24 / 36 s; 512 / 0.67: 24 t/s, 27 / 59 s; 1024 / 0.67: 20 t/s, 27 / 49 s.
With everything on (kernels too), 4 users mixed: short 39 t/s, wait 16 s; long 27 / 66 s; total 42.4.
- Trade-off: generating users get 2-4x faster replies; long prompts wait about 20-50% longer and total throughput drops 5-13% (smaller
  prompt chunks). Default chosen for the stated goal; raise the chunk or share to favour long prompts.
- Not done: the 9060 XT and CUDA (the kernel changes are Vulkan-only; the split and mat-vec-id thresholds were tuned on gfx1151 only);
  a DFlash2 version of the MTP cap; repeat runs (all single).

### Muse-Glimmer-1.5-30B (dense) + its DFlash2 draft (2026-12-19)
Owner: "make sure i can use muse 1.5 from /home/rat/models/Muse-Glimmer-1.5-30B-UD-Q4_K_XL too, i also have the dflash2 there". `[verified 2026-12-19, RX 9060 XT]`
- **The files** (`tools/gguf_dump.py`): `muse-glimmer`, a dense 28B model (52 blocks, n_embd 6656, 2 kv heads, iSWA with 13 full-attention
  layers, vocab 202k), 14.60 GiB (FFN 10.86, attention 2.33, output 0.70, token_embd 0.70). The draft `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`
  is architecture `dflash` with the DFlash2 candidate selector (block 16, taps layers 2/14/26/38/50, 1.74 GiB). Pin 4066b9d supports both
  without engine changes.
- **Before:** the generic profile planned `-ngl 99 -cmoe`, which would put all 14.6 GiB on the card, breaking the 2.5 GiB reserve, and `--dflash2` was refused.
- **Changes:** profile `profiles/muse_glimmer_30b` (tier `supported`, matched on arch + 52 blocks); planner `plan_dense` for `[dense]` profiles
  on a dGPU: `-ngl 99` plus `-ot blk.(0..K-1).ffn_(up|gate|down).weight=CPU`, K from the real tensor sizes, so the output head stays on the GPU;
  DFlash2 n_max limit from the profile's `block_size` (Qwen keeps 8); `run|plan <folder>` picks the model GGUF in a folder (ampere.sh too);
  `--effort` other than off is passed as `--chat-template-kwargs {"reasoning_effort": ...}` (this also applies to Qwen now);
  `ampere.dflash2 setup` refuses profiles with no download recipe. 4 new tests (41 pass).
- **Measured** (`ampere.bench.ab`, 6 chat prompts x 256, temp 0, 1 rep): no draft 10.2 t/s (38/52 FFN layers on the GPU, VRAM peak 12.81 GiB);
  DFlash2 (28/52 on the GPU) n2 14.2 / n3 15.1 / **n4 15.1 (default)** / n7 13.4 / n15 11.8 t/s, acceptance 0.63 / 0.52 / 0.45 / 0.29 / 0.14.
  VRAM peaks 12.8-13.0 GiB, plus one at 13.8 GiB during the n2 run. Planned use was about 0.4 GiB above actual, so `overhead_gib` 0.8 is conservative. The 13.8 peak was most likely the desktop growing; that is what the reserve is for.
- Greedy outputs differ between configs (different batch shapes), as with Qwen. Chat answers checked by hand: correct.
- **Not done:** long context / prefill, ubatch > 512, ngram-simple, HIP, the CPU thread count (`-t 6`), lowering `overhead_gib` to fit one more layer.

## Qwen3.5-0.8B (2026-12-20): dense hybrid model, plus a generic dense fix
- Bug: a model without its own profile got the generic profile, and the planner gave every non-`[dense]` profile `-cmoe --moe-cache-mib`.
  llama.cpp then refused to load a dense file: "MoE cache requires a MoE model". Fix: `is_dense(profile, sizes)` is also true when the file
  has dense FFN matrices and no routed experts, so such a file takes `plan_dense`. The CLI prints the placement line only for MoE plans.
  Test: `TestDenseWithoutProfile`.
- New profile `profiles/qwen35_0_8b` (arch `qwen35`, 24 blocks). [verified 2026-12-20, gguf_dump] 6 full-attention layers (interval 4,
  2 kv heads x 256), so KV = 6144 elements per token; 18 gated-DeltaNet layers; vocab 248320. Other Qwen3.5 dense sizes still fall back to the
  generic dense plan (the KV estimate there is the conservative default).
- Measured on the RX 9060 XT, Vulkan, with the owner's command (`--ubatch 2048 --vram-reserve 0.5 --ctx 65536 --users 4`): loads; about
  330 t/s decode at 1 user; 2.6 GiB of VRAM in use (planner estimate about 3.5: conservative). `slot_extra_mib`/`overhead_gib` are estimates,
  not calibrated (the server does not log buffer sizes at this verbosity). At temperature 0 it thinks in a loop (3000 tokens, no answer);
  with temperature 0.6 it answers correctly.
