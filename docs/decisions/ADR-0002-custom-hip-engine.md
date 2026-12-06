# ADR-0002: Own HIP decode engine for Qwen4-35B-A3B (branch `engine`)

Status: ACCEPTED for branch `engine` (2026-12-06). Owner request of the same day: "a more model and hardware focused ground up implementation that is faster than llama.cpp, so do not just reuse llama.cpp, but create an own backend". It supersedes ADR-0001 **on this branch only**; `main` stays on llama.cpp + patches.

**Context.**
- In GPU mode, llama.cpp decodes this model at 78.8 t/s on the RX 9060 XT without speculation (greedy, 6 prompts, IQ4_XS + q4_K dense). That is about 40% of the bandwidth roofline.
- The remaining cost is per-op overhead: about 6,100 graph ops per token, each with its own launch, barrier and global round trip. The decode step itself is a fixed sequence of matrix-vector products over known shapes.

**Decision.**
- A standalone engine in `engine/` (HIP/C++, about 3k lines). It has no ggml or llama.cpp at runtime, and reads the same GGUF files through its own mmap reader.
- It specialises in the qwen4exp architecture, including hc streams, GDN, gated attention, 256-expert MoE and PLE, and in gfx1200.
- **One persistent megakernel per token.** 40 blocks of 256 threads run all 40 layers, with about 11 grid barriers per layer instead of thousands of launches.
- Expert placement uses an adaptive VRAM cache in front of a pinned host bank, and is updated by the kernel at step start.
- The ADR-0001 constraint against hand-written GEMM kernels is waived here at the owner's request. Every kernel is a matrix-vector product; there are no GEMMs yet.

**Alternatives rejected.**
- *More patches to the llama.cpp HIP backend:* the per-op structure stays.
- *A Vulkan megakernel:* it is harder to profile, and its grid-barrier semantics are less clear.

**Consequences.**
- About +12% decode over llama.cpp without speculation, with logits equal to an fp32 numpy reference (relative RMS 5e-5).
- Not yet supported:
  - batched prefill (about 80 t/s, one token per step);
  - sampling;
  - MTP and DFlash2 speculation;
  - quant types beyond Q4_K, Q5_K, Q8_0, IQ4_XS, BF16 and F32;
  - the server or OpenAI API.
- Model-specific: another architecture needs new phase code.
