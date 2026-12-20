# ADR-0003: Native HIP engine replaces llama.cpp at runtime

Status: ACCEPTED (2026-12-20, written on branch `custom-engine`; merged into `main` on 2026-12-21 at the owner's request). It supersedes ADR-0001: the native engine is the default runtime, and llama.cpp + patches remain only as the legacy `--backend vulkan|cuda|hip|cpu` path.

Owner request of 2026-12-20: "please write a custom setup with a custom kernel from scratch. for this project, do not and i repeat do NOT use llama.cpp, but a custom kernel, test it for speed etc. make sure to keep all features." A follow-up the same day: "u dont need the exact same output if the performance makes up for it".

This builds on the `engine` branch experiment (its ADR-0002, commits 1a7ee58 and cb7858d), which had a decode-only engine.

## Context
- `ampere run` served Qwen4-35B-A3B through a patched llama-server.
- The `engine` branch had shown that a persistent decode megakernel beats llama.cpp's per-op graph without speculation: 88.7 against 78.8 t/s [verified 2026-12-06].
- That engine lacked everything around decoding: tokenizer, chat template, sampling, server, batched prefill and speculation.

## Decision
- **Engine.** `engine/` is the default runtime compute path: HIP/C++ with its own GGUF reader and no ggml or llama.cpp code.
  - **Decode:** one persistent megakernel per token (`mega.hip`).
  - **Prefill and verification:** batched kernels (`batch.hip`). Dequantizing GEMM tiles on the RDNA4 WMMA units, with f16 operands and f32 accumulation.
- **Front end.** `ampere/native/` is pure Python: GGUF tokenizer, Jinja chat template, sampler, generator with prompt-cache checkpoints, and an OpenAI-compatible server plus web UI. `ampere run` defaults to it (`--backend native`).
- **Legacy path.** The llama.cpp path remains available as `--backend vulkan|cuda|hip|cpu` for models and machines the native engine does not cover yet. The native path never loads it.
- **Owner constraints.**
  - The ADR-0001 rule against hand-written GEMM kernels is waived, by the owner's explicit request.
  - Bit-exact parity with token-by-token decode is not required where speed gains justify it, per the owner. The batched path matches decode to f16 rounding: KL ≈ 1e-3, with identical arg-max and greedy continuation in tests.
- **llama.cpp as a test oracle only.** `tools/engine_ref.py` uses llama.cpp's gguf-py to dequantize for an fp32 numpy reference forward pass. It is a test oracle only and never runs in the engine.

## Consequences
- The engine is model-specific to `qwen4exp` and gfx1200. Other architectures, and Vulkan, CUDA and Strix Halo, still go through the legacy backend until ported.
- Features missing from the native path are listed in docs/STATUS.md. `ampere run` warns about every option the native path ignores.
