# ADR-0011: image input (vision)

- **Date:** 2026-12-22
- **Status:** accepted, run on the GPU with the owner's OK (native engine and llama.cpp Vulkan). Owner request: "please add image capability".
- **Scope:** `ampere run|plan`, `ampere/vision.py`, `ampere/native` (server, chat, web UI), `engine/src`, `engine/vision`.

## Decision

- **Encoder on the CPU, for every backend:** llama.cpp's `libmtmd` with Qwen's vision file (`mmproj`, 0.9 GB). VRAM is what limits this card, and every GiB
  goes to the expert bank. The price is a few seconds per new picture; the server keeps recent results, so follow-up questions do not encode again.
- **Native engine:** `engine/vision/vision.cpp` is a small C wrapper around `libmtmd` (`build/cpu/bin/libampere_vision.so`). `libmtmd` needs a vocabulary, so the
  wrapper opens the text model with `vocab_only`. This is the only llama.cpp code the native engine uses at runtime, and only once a picture arrives.
- **On by itself:** `--mmproj auto` (default) uses the vision file if it exists. `./ampere.sh vision` downloads it (pinned revision, SHA-256 checked) and builds the encoder.
- **Size:** at most 1,024 tokens per picture (`--image-max-tokens`), about 1 megapixel; larger ones are scaled down.
- **Only pictures inside the request** (`data:` URLs or base64). The server never fetches a link: it listens on the local network, and a link would let others make it open
  addresses for them.

## How pictures enter the model

- A picture of `gw x gh` tokens is `gw * gh` image tokens. Their embeddings come from the encoder, their n-gram rows from the image token's id, as in llama.cpp.
- **Rotary positions (interleaved M-RoPE):** token `k` is at (time, row, column) = `(t, t + k / gw, t + k % gw)`, the text after it goes on at `t + max(gw, gh)`.
  Frequency `i` turns by component `i % 3`. So text behind a picture has a rotary position smaller than its cache position.
- **Prompt kernels** (`batch.hip`) take a table with three positions per token. No picture: no table, the old path.
- **Megakernels** (`mega.hip`, `mega8.hip`) only ever see text, so they need one number, `rope_off`. The indexer places 4 tokens at the position of their first, so a picture
  and the 3 tokens after it must go through the prompt kernels. The engine refuses anything else, and `gen.py` keeps to it.
- The server's token lists hold an id made from the picture's content, so the prompt cache never takes one picture for another.

## Checks `[verified 2026-12-22]`

- New `engine/test/rope_test.hip`: queries, keys and indexer keys of all three kernel families, copied from the engine's sources, against a double-precision reference.
  162 cases pass on the CPU emulator in three thread orders; a table that says "text" gives the same bits as no table. Five planted errors are all found.
- Emulator suite: 50 of 50 parts. Unit tests: 118 of 118.
- llama.cpp, Vulkan (`UD-IQ4_XS`, ctx 8192): shapes, colours, positions, printed text and a count all correct, also at 1920x1280, with two pictures in one message, and in a
  follow-up question.
- Encoding on the CPU, 8 threads: 600 tokens (960x640) 2.2 s, 1,014 tokens (1920x1280) 4.3 s; a model was loading at the same time.

## Native engine on the GPU `[verified 2026-12-22]`

- `rope_test`: 162 cases pass. Nothing in the kernel log in any run.
- **Text is unchanged:** 274 rows of logits (prompts of 3 to 2,500 tokens, single steps, checks of 2 to 15 tokens, draft trees) have the same bits as with the library before
  the change, with `AE_QSA=0`. With QSA on, everything up to 2,048 tokens is identical; above, two runs of the *old* library already differ, by about as much
  (KL 0.012 old / old, 0.015 old / new). Launch times are the same.
- **Pictures:** the five requests above are answered correctly, as is a picture followed by 5,000 tokens of text. Links and broken files get a clear error 400.
  Answers 145 to 216 t/s, prompts with a new picture 1,080 to 1,660 t/s (without the CPU encoding).
- **Against llama.cpp**, whose greedy answer (up to 60 tokens) is forced through the native engine. Mean KL per token over llama.cpp's 20 best:

| Native engine | 4 picture prompts | 3 text prompts |
|---|---|---|
| no recompression (`AE_EXP_QUANT=off AE_REQUANT=off`) | 0.010 to 0.045 | 0.020 to 0.025 |
| the same, picture grid turned (planted error) | 0.022 to 0.059 | |
| the same, picture as one line (planted error) | 0.029 to 0.065 | |
| dense weights recompressed, V cache q4_0 | 0.044 to 0.085 | 0.067 to 0.182 |
| 3-bit experts (HQ3) | 0.048 to 0.213 | 0.099 to 0.211 |
| default (both) | 0.089 to 0.193 | 0.153 to 0.381 |

  So the picture path adds no error of its own, and both planted errors make every picture prompt worse.
- **Known weakness: invented text.** With the default settings, "List the shapes ... Is there any text?" about a picture *without* text got an invented caption in 3 of 4 tries;
  three other questions about it were answered correctly. llama.cpp never did this (6 of 6 correct), nor did the native engine without recompression or with either half
  of it alone (one try each). The cause is the default compression, not the picture path. `AE_EXP_QUANT=off` avoided it, at the price of far fewer experts in VRAM (its speed was not measured).

## Open

- AMPERE's own web UI: the picture button, paste and drag & drop were not tried in a browser.
- Quality on photos and small print, and `--image-max-tokens` above 1,024, are not measured.
- The imatrix of the 3-bit experts comes from text only `[unverified]`; pictures in it might reduce the invented text.
