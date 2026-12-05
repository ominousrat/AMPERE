# ADR-0001: Build on pinned upstream llama.cpp + patch series; Python control plane

Status: PROPOSED (2026-12-05) — needs owner approval.

**Context.** The brief asks for a 3-tier scheduler, expert caching, N-gram streaming and MTP on llama.cpp/ggml. Upstream master (4066b9d) already has the qwen4exp arch, a CRF/LRU GPU expert cache, CPU-miss sharing, lazy-mmap for the n-gram table, op-offload for prefill, and draft-mtp (buggy for qwen4exp).

**Decision.** Don't fork-and-diverge. Keep a pinned upstream SHA + `patches/` series for the real gaps (CPU-first misses with background promotion, exclusive tiering, dynamic VRAM budget, n-gram prefetch timing, MTP fix, stats endpoint). Run it as a `llama-server` subprocess controlled by a FastAPI Python app.

**Alternatives rejected.**
- *Own engine with own kernels (Strata-style):* violates the brief's constraint, and Strata already occupies that space.
- *Hard fork:* we'd have to re-merge qwen4exp fixes by hand.
- *Python bindings:* ABI coupling and no crash isolation on a GPU that also drives the desktop.

**Consequences.** Fast path to a working baseline; every patch is measurable against stock; we inherit upstream bugs; Python overhead is off the token path.
