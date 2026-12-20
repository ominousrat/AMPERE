# AMPERE engine: a decoder for Qwen4-35B-A3B on the RX 9060 XT, written from scratch

This is a standalone HIP decoder. It does not use ggml or llama.cpp at runtime. Each token runs as **one persistent megakernel launch**: 40 blocks walk all 40 layers, with grid barriers between the phases. See [ADR-0002](../docs/decisions/ADR-0002-custom-hip-engine.md).

## Build and run

```
engine/build.sh                                   # needs ROCm (hipcc), gfx1200
M=~/models-ampere/Qwen4-35B-A3B-UD-IQ4_XS-AMPERE-q4_K-dense+output-00001-of-00002.gguf
HOT=~/.cache/ampere/qwen4_35b_a3b-Qwen4-35B-A3B-UD-IQ4_XS-AMPERE-q4_K-dense+output-hot.bin
# chat (thinking off); the tokenizer comes from the convert venv
AE_HOT_MAP=$HOT ~/.cache/ampere/convert-venv/bin/python engine/ampere_engine.py -m $M "Explain RDNA4 briefly."
# token-level CLI
HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0 engine/build/ampere-engine -m $M -p 760,6511,314,9338,369 -n 256
```

Run it in its own scope, for example `systemd-run --user --scope -p MemoryMax=22G -p MemorySwapMax=0 ...`, with one GPU job at a time. The engine leaves `--reserve` GiB of VRAM free; the default is 2.5.

## Results (2026-12-06)

Setup for both: IQ4_XS experts with q4_K dense layers and lm_head, greedy decoding, the 6 `ampere/bench/mtp.py` prompts given raw, 256 tokens, 2 repetitions, the same hot map.

| Engine | Decode, mean | Decode, 2nd rep |
|---|---|---|
| llama.cpp Vulkan, GPU mode, no MTP or n-gram | 78.8 t/s | 80.1 t/s |
| **AMPERE engine** | **88.7 t/s** | **89.9 t/s** |

- **Correctness:** the logits after "The capital of France is" match an fp32 numpy reference ([tools/engine_ref.py](../tools/engine_ref.py)): identical top-8, KL ≈ 0, max |Δlogit| 7e-4.
- **Speculation:** llama.cpp with MTP reaches 87.5 t/s, and with DFlash2 about 95 t/s with thinking on. The engine has no speculation yet.

## Design

**Phases per layer:**
- hc_down: residual combine, stream RMS norm and the W_down·x matvec; it also produces silu(li) for hc_up.
- hc_up: gate and stream mix.
- The block:
  - GDN: qkvz matvec → recurrent core with the gated norm fused → ssm_out;
  - attention: qkv → rope/norm → split-K attention, merged by the last block → wo.
- hc_down and hc_up again for the FFN.
- router → top-k (bitonic per wave, then rank of the 64 candidates) with gate/up of 8 experts plus the shared expert → down.

**Hardware details that mattered** (measured with `AE_TRACE=1`):

| Change | Effect |
|---|---|
| Barrier polling with `s_sleep 8` instead of 1 | 75 → 81 t/s (the spinning counter congested its L2 channel) |
| PLE row gathers from the 11.5 GiB mmap'd table: `MADV_RANDOM` plus `WILLNEED` on all 16 rows first | removed 0.1–1.8 ms/token of serial page faults and the bimodal run-to-run spread |
| `Glob` in `__constant__`, `Smem` as a file-scope `__shared__`, address-space-1 weight pointers | phases stopped reading the parameter block from scratch and stopped issuing flat instead of LDS/global ops |
| 192 VGPR budget (`AE_WPE=8`) | hot-loop spills gone (12 waves/EU spilled about 300 B/thread) |
| Matvec inputs staged in LDS once per block | instead of every thread fetching its x-slice from L2 |
| IQ4_XS lookup table shifted by +128 | bytes convert with `v_cvt_f32_ubyte`; exact, and 225 → 300 GB/s in isolation |
| 40 blocks (2.5 per WGP) | best grid size; 56 or more cannot all be co-resident next to the desktop |

**Expert cache:**
- VRAM bank (about 6,950 of 10,240 experts) plus a pinned host bank for the rest.
- Decayed usage scores; promotions are staged on a copy stream, and table switches are applied by block 0 at the start of the next step.
- 97.6% hits on the bench.

## Environment knobs

`AE_BLOCKS`, `AE_HOT_MAP`, `AE_CACHE=0`, `AE_CACHE_SPARE`, `AE_PREFETCH=0`, `AE_TRACE=1` (per-phase, per-block and in-phase timing), `AE_MODE=graph` (the older per-op path), `AE_LEARN=1`.
Compile-time options: `AE_WPE`, `AE_SLEEP`, `AE_DR`.

## Not done yet

- batched prefill;
- sampling (temperature and top-p);
- MTP and DFlash2 speculation, needed to beat llama.cpp's speculative modes;
- overlapping the host work (inputs and cache bookkeeping, about 0.15 ms/token) with the kernel;
- a server or API front end.
