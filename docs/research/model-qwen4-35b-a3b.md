# Model: Qwen4-35B-A3B (Unsloth UD-Q4_K_M) `[verified 2026-12-05 from GGUF metadata]`

Files: `/home/rat/models/Qwen4-35B-A3B-UD-Q4_K_M-0000{1,2}-of-00002.gguf` (23.7 GB + 11.5 GB).
Re-derive with: `python3 tools/gguf_dump.py /home/rat/models/Qwen4-35B-A3B-UD-Q4_K_M-0000*.gguf`

## Where the brief (AGENT.md) differs from the file

| Brief says | File says |
|---|---|
| 40 layers | `block_count = 41`. 40 trunk layers, and **blk.40 is the MTP (NextN) block** (`nextn_predict_layers = 1`). |
| "Gated DeltaNet + Qwen Sparse Attention" | Correct: `recurrent_layers` gives 30 DeltaNet and 10 attention layers (every 4th: 3,7,…,39). The attention is **DSA-like**: a lightning indexer (`indexer.head_count=4`, `key_length=128`, `top_k=2048`) plus **KV compression ratio 4** on the attention layers. |
| (not mentioned) | **Hyper-connections**: `hyper_connection.count = 4`, `low_rank = 256`. The residual stream is 4×2048 = 8192 wide (`hc_*` tensors on every layer, `output_hc_*`). This adds 0.34 GiB of dense weights that are read every token. |
| "N-gram table at layer 2" | `ple.layers = [1]` (0-indexed, so the 2nd layer). The tensor is `per_layer_token_embd.weight` `[128, 160,003,584]` in IQ4_NL = **10.73 GiB**, alone in split file 2. |
| "each token reads ~16 rows" | Correct: `ngram_size=3` gives (3−1) orders × `heads_per_ngram=8` = **16 heads**. Each head hashes the bi/trigram (`layer_multipliers`, prime `head_vocab_sizes` ≈ 10M) into its own row range (`head_offsets`). A row is 128 values in IQ4_NL = **72 bytes**, so **~1.1 KB of reads per token**. **Row ids depend only on token ids**, so they can be computed and prefetched as soon as the token is sampled, before layer 0 runs. |
| "MTP head 2B params" | blk.40: dense 0.05B params plus its own 256 routed experts (0.81B params, 0.52 GiB). Unsloth: acceptance 0.89 / 0.68 / ~0.5 at depth 1/2/3. **Depth 2 is optimal; 3–4 is slower.** |
| MoE 256 + top-8 + 1 shared | Correct. `expert_feed_forward_length = 512`, shared FFN 512. |
| — | Context 1,048,576. `rope.dimension_sections` means M-RoPE (multimodal). Vision needs a separate mmproj file; `./ampere.sh vision` downloads it ([ADR-0011](../decisions/ADR-0011-image-input.md)). |

## Sizes by component (this quant)

| Component | GiB | Params |
|---|---|---|
| Routed experts, trunk (40 layers × 256) | 18.77 | 32.2B |
| N-gram (PLE) table | 10.73 | 20.5B |
| DeltaNet (qkv_gate, ssm_out, …) | 1.00 | 1.0B |
| MTP routed experts (blk.40) | 0.52 | 0.8B |
| lm_head (`output.weight`, Q8_0) | 0.50 | 0.5B |
| Hyper-connections | 0.34 | 0.3B |
| token_embd (Q5_K) | 0.33 | 0.5B |
| Sparse attention + indexer | 0.29 | 0.3B |
| Shared experts + routers | 0.20 | 0.15B |
| PLE module (key/value/conv/norms) | 0.04 | 0.02B |
| MTP dense | 0.04 | 0.05B |
| **Total** | **32.76** | 56.4B |

One expert in one layer (gate+up+down, mixed Q4_K/Q5_K/Q6_K/IQ4_XS) ≈ **1.88 MB**. 41 × 256 = 10,496 expert-slots.

Active bytes per decoded token ≈ 2.3 GiB dense (on GPU) + 8 × 40 × 1.88 MB ≈ 600 MB experts + 1.1 KB n-gram.

## Thinking controls (chat template) `[verified]`

The Jinja template reads `enable_thinking` (bool/none), `reasoning_effort` ∈ {`xhigh`,`high`,`low`,`off`} (it raises on anything else, **including `medium`**), and `preserve_thinking`. Pass them via llama-server `chat_template_kwargs`.

Sampling defaults (GGUF + Unsloth): thinking temp 1.0 / top_p 0.95 / top_k 20 / min_p 0. Non-thinking temp 0.7 / top_p 0.8 / presence_penalty 1.5.

## Not supported by this model

- **Layer looping**: there's no metadata or training for looped depth. The profile must report `looping: unsupported`.

Sources: [Unsloth Qwen4 guide](https://unsloth.ai/docs/models/qwen4), [engram README](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/main/engram/README.md).

## Verified live against llama-server (2026-12-05)
- `reasoning_effort=off` **must** be sent with `enable_thinking=false`; the server's default (`--reasoning auto`) injects `enable_thinking=true` and the template raises "Conflicting thinking settings". See `ampere/profiles/chat.py`.
- `reasoning_effort=medium` is rejected by the template ("Supported efforts are xhigh, high, low and off").
- `low` still emits a reasoning block; with small `max_tokens` the answer can be empty because thinking consumed the budget.
