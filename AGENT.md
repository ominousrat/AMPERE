# Project: Modular High-Speed AMD Local LLM Inference Engine & Web UI

## Goal
Build a fast, usable local LLM inference engine and web UI specifically optimized for AMD hardware, prioritizing maximum tokens/second (tok/s).

Instead of trying to optimize generically for every model in existence, design this as a **specialized engine for a curated set of models** with a clean **Model Profile plugin system** so I can add and tune new models step by step without rewriting the core engine.

Do NOT write raw GPU matrix-multiplication kernels from scratch in Phase 1. Build the core compute layer on top of `llama.cpp` / `ggml` (ROCm/HIP backend first, with Vulkan fallback) and focus custom C++/Python engineering on the 3-tier memory scheduler, MoE expert caching, N-gram streaming, and UI.

## Target Hardware Profiles (Must Support Both)
1. **Active Dev Machine (Primary target right now):** AMD Radeon RX 9060 XT 16GB OC (`gfx1200`, RDNA 4, 16GB GDDR6, PCIe 5.0) + System RAM on Linux.
   - Must include a configurable **VRAM reserve** (e.g., 2–3 GB default) so the Linux desktop compositor does not crash or stall when the expert cache fills VRAM.
   - Needs aggressive 3-tier splitting, quantized KV cache, and split decode/prefill scheduling.
2. **Secondary Server:** AMD Ryzen AI Max+ 395 (Strix Halo, Radeon 8060S iGPU `gfx1151`, 128GB LPDDR5x unified memory).
   - Needs zero-copy unified memory mode (skip PCIe splitting overhead).
   - Must check for and support `hipBLASLt` tuning tables where available so prefill GEMMs do not silently fall back to slower plain `hipBLAS`.

## Modular Model Support (Add Step by Step)
Design a `profiles/` (or `models/`) architecture where each optimized model has its own isolated profile definition + loader hooks:
- **Profile #1 (Build and optimize first):** **Qwen4-35B-A3B**
  - Local test files: 2 split GGUF files already stored at `/home/rat/models` (must auto-detect and load split GGUFs).
  - Architecture specifics to exploit:
    - 40 layers arranged as `10 x (3 x Gated DeltaNet -> MoE, 1 x Qwen Sparse Attention -> MoE)`. Only 10 of the 40 layers need a KV cache; the DeltaNet layers use fixed-size recurrent state.
    - MoE: 256 routed experts (top-8 active) + 1 shared expert.
    - N-gram table: 20B-parameter bigram/trigram table at layer 2 (each token only reads ~16 rows).
    - Built-in 1-layer MTP head (2B params, trained for multi-step drafting up to 3 tokens).
    - Thinking controls: `reasoning_effort` (`xhigh`, `high`, `low`, `off` — no `medium`) and `preserve_thinking`.
- **Profile #2 (Template / next step):** Other Qwen MoE & dense models (e.g., Qwen3.6/3.8 MoE or dense variants).
- **Generic Fallback Profile:** Basic `llama.cpp` execution for unsupported GGUFs so they still run, clearly marked as "Unoptimized / Generic Mode" in the UI.
- **Extensibility Requirement:** Document a clear, repeatable "How to Add a New Model Profile" contract (exact interface for declaring layer layout, KV-cache layers, MoE expert layout, N-gram/PLE tables, MTP support, and layer-looping support).

## Core Speed & Memory Tricks (Strata-Style Scheduling)
1. **Three-Tier Memory Placement (VRAM / RAM / SSD):**
   - **VRAM (Always-Hot):** Pin attention/DeltaNet layers, routers, shared experts, output head, MTP draft layer, and KV cache. Fill remaining VRAM (minus desktop reserve) with hot routed experts.
   - **System RAM (Cold Experts):** Store remaining routed experts.
   - **RAM or SSD (N-gram Table):** Let the user toggle between pinning the N-gram table in RAM or streaming/mmapping from SSD. Prefetch required bigram/trigram rows asynchronously during Layer 1 so they are ready before Layer 2.
2. **Split Decode vs. Prefill Execution (Critical for Speed):**
   - **During Decode (bandwidth-bound):** Do NOT copy VRAM-missed experts over PCIe for a single token. Execute missed experts **in place on the CPU in parallel** with GPU execution.
   - **During Prefill (compute-bound):** Process long prompts in large chunks and stream the next layer's experts over PCIe to the GPU so the transfer cost is amortized.
3. **Adaptive Expert Cache:**
   - Track expert hit frequency during generation and periodically swap hot/cold experts between RAM and VRAM (instead of a purely static split) to maximize VRAM hit rate for the active conversation.
   - Support contiguous expert layout / repacking or aligned mmap reads if streaming cold weights from SSD.
4. **Architecture-Specific Speedups (Enabled per Model Profile):**
   - **MTP (Multi-Token Prediction):** Exact speculative drafting using the model's built-in MTP head (configurable draft depth, default 2–3).
   - **Layer Looping:** Configurable middle-layer looping for model profiles that support looped/recurrent depth; cleanly hidden or disabled for models that do not.
   - **Standard Optimizations:** Flash Attention, quantized KV cache (FP8/Q8/Q4), and CPU thread/NUMA pinning for the CPU-in-place workers.

## Web UI Requirements
- Lightweight local web UI (FastAPI backend + clean frontend).
- **Model Manager:** Scan `/home/rat/models`, show which Optimization Profile matches each file, and include a built-in Hugging Face GGUF downloader (with resume support).
- **Live Configuration:** Hardware profile toggle (RX 9060 XT Split Mode vs. Ryzen AI Max+ Unified Mode), VRAM reserve slider, N-gram mode (RAM vs. SSD), adaptive cache toggle, MTP toggle + draft depth, looping toggle (when supported by profile), and Qwen4 `reasoning_effort` selector.
- **Live Telemetry:** Prompt eval tok/s, generation tok/s, VRAM/RAM usage, MoE VRAM cache hit rate, and MTP acceptance rate.

## Execution Plan (Follow Strictly)
Do not dump the whole project in one response. Work in phases and stop after each phase for my approval:
- **Phase 1:** Propose the exact architecture (C++/Python stack, how we hook into or fork `llama.cpp`, the Model Profile plugin interface, and how CPU-in-place decode + adaptive expert swapping will be implemented). Be brutally honest about ROCm/HIP limitations on RDNA 4 (`gfx1200`).
- **Phase 2:** Build the core engine + **Profile #1 (Qwen4-35B-A3B)**, load `/home/rat/models` on my RX 9060 XT, and give me a repeatable CLI benchmark script.
- **Phase 3:** Add the adaptive expert cache, N-gram RAM/SSD toggle with async prefetch, MTP, and looping hooks.
- **Phase 4:** Build the Web UI, Hugging Face downloader, telemetry dashboard, and add a second model profile template to prove the step-by-step plugin workflow works.

Start with **Phase 1** now.