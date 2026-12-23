# ADR-0013: native engine for NemoChonk-Nano-95B-A7B

- **Date:** 2026-12-22
- **Status:** accepted, measured on the RX 9060 XT.
- **Scope:** new library `libampere_nemo.so` (`engine/src/nemo.hip`, `nemo_kernels.hip`, `engine/build_nemo.sh`) behind the server, API and `./ampere.sh run` that Qwen4 uses. Owner request:
  "create a custom kernel for it", "just make the setup like u did for Qwen4 35B". `--backend vulkan` still runs the model on llama.cpp.

## Decision

1. **A library of its own**, chosen by the file's architecture. The Qwen4 megakernel does not fit: 32 recurrent and 8 attention layers, 3 hyper-connection streams, 512 experts in a 768-wide latent.
2. **Experts live in three places:** VRAM, pinned RAM, model file (44.6 GiB of experts, more than VRAM and RAM together). The score that decides what stays halves every 30 tokens
   (`AE_HALF_LIFE`). Long-term counts are saved at exit (always on, no `--learn` needed) and decide what is loaded at the next start.
3. **Read ahead:** before a layer's attention, the next MoE layer's router runs on the unfinished streams and names 74% of the experts it will need; their reads and copies start then.
4. **Experts are computed with int8 dot products** straight from the file's MXFP4 values (107 instead of 442 us per 8 experts). `AE_EXPERTS_F32=1` is the float path.
5. **Dense weights become Q5_K at load**, with an importance matrix from `profiles/nemochonk_95b_a7b/importance.bin`. `--requant off` keeps the file's Q8_0, `q4_K` is smaller.
6. **Copies back to RAM start only after the launch is done.** Queued behind the GPU they blocked the copy engine for the reads as well (21.0 -> 24.5 t/s without that).

Fixed limits: KV cache always f16 (10 MiB per 1,024 tokens), n-gram drafts up to 15 tokens (`--wide-verify` 16; default 8), no DFlash2 or MTP (no draft exists).

## Measured `[verified 2026-12-22]`

Speed with 8 of 10 experts per token, reserve 1.2 GiB, greedy:

| | Native | llama.cpp Vulkan |
|---|---|---|
| Answers, ctx 131072 | 23.1 to 37.2 t/s | 5 to 6 t/s |
| Long prompt, ctx 131072 | 357 t/s (5,147 tokens) | 115 t/s (5,070 tokens) |
| Answers, ctx 8192 | 25.1 to 38.7 t/s | not measured with 8 experts |
| Long prompt, ctx 8192 | 375 t/s | not measured with 8 experts |

Single runs through the server. The texts and prompts of the two columns are not the same. Short prompts read at 21 to 100 t/s, because their experts come from the file.
VRAM peak 14.39 of 15.92 GiB, at least 10.5 GiB of RAM left available.

Quality against the file's own weights with 10 experts (1,296 positions in 4 texts):

| | KL |
|---|---|
| Same settings again | 0.0000 |
| Router Q8_0 | 0.0020 |
| + int8 experts (`--requant off`) | 0.0021 |
| + Q5_K dense weights (**default**) | 0.0105 to 0.0113 |
| Q4_K dense weights | 0.032 |
| 8 instead of 10 experts, dense weights as in the file | 0.019 |
| 8 experts and Q5_K (`--experts-per-token 8`) | 0.026 |

- **Against llama.cpp Vulkan** (file's weights, 10 experts, 4 prompts): the most likely token is the same at 167 of 168 positions, mean KL 0.0002 to 0.0031.
- Tokenizer (18 texts, 12,721 tokens) and chat template (21 cases) give the same ids as llama.cpp.

## Rejected

- **Q4_K dense weights as the default:** three times the KL of Q5_K.
- **Reading more candidates ahead** (`AE_PREFETCH_EXTRA`): no gain, the extra reads compete with the needed ones.
- **A slow score** (half-life 1,000 tokens): 71% instead of 83% of the experts found in VRAM, simulated on recorded traces.

## Open

- Most of the time per token that is left is file reads (about 11 ms) and the GPU (about 15 ms; memory bandwidth alone needs about 11.5 ms).
- Several users at once: two conversations are checked against each other in the engine, but not through the server.
- NVIDIA and other AMD cards: not tried.
