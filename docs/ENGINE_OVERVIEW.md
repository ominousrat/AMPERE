# AMPERE Native Engine — Architecture, Communication, Optimization Ledger & 500 tok/s Code Roadmap

> **Audience:** Project owner and AI coding agents working on AMPERE.
> **Scope:** The ground-up native HIP engine (`engine/` + `ampere/native/`) targeting **Qwen4-35B-A3B** on **AMD RX 9060 XT (`gfx1200`, RDNA4, 16 GiB GDDR6, ~320 GB/s)**, plus its relationship to the legacy patched `llama.cpp` backends.
> **Last verified against codebase & logs:** `2026-12-21` (commit `fc04926`). Claims tagged `[verified <date>]`, `[from source]`, or `[estimate]`.

---

## 1. Agent Quick-Reference Card

| Item | Verified Fact |
|---|---|
| **Target GPU** | AMD RX 9060 XT 16 GiB (`gfx1200`, RDNA4, 32 CUs / 16 WGPs, 128-bit GDDR6 ≈ 320 GB/s theoretical / ~300 GB/s practical, PCIe 5.0 x16 ≈ 28 GB/s measured host read, ReBAR on) `[verified 2026-12-05]` |
| **Host Machine** | Ryzen 7 9800X3D (8C/8T, 96 MB L3), **31.9 GiB RAM** (binding limit; desktop uses ~9 GiB), 15.2 GiB amdgpu GTT, **all 3 monitors on the 9060 XT** `[verified 2026-12-05]` |
| **Model (`qwen4exp`)** | **Qwen4-35B-A3B** (`UD-IQ4_XS`): 40 trunk layers = 10 × (3 × Gated DeltaNet + 1 × Attention) + blk.40 MTP (unused in native). `E=2048`, `HC=4` (4× residual stream = 8192), `HD=256`, `n_head=16`, `n_kv=2` (GQA 8:1), `nv=32`, `dk=128`, MoE 256 experts (top-8 + 1 shared, `NFF=512`), Layer 1 PLE n-gram table (10.73 GiB IQ4_NL mmap, 16 rows/tok = 1.1 KB), `n_vocab=248320` `[verified 2026-12-21]` |
| **Draft Model** | `RadixArk/Qwen4-35B-A3B-Dflash2` (converted to `~/models-ampere/Qwen4-35B-A3B-DFlash2-Q8_0.gguf`, load-time requanted to `Q5_K` = 0.17 GiB): 5 non-causal layers, 5 feature taps (layers `20,24,28,32,36`), sliding window `WIN=2048`, `df_vocab=65536`, 16×16 selector lattice `[verified 2026-12-21]` |
| **Current Speeds** | RX 9060 XT greedy (`--ctx 65536 --ubatch 4096 --vram-reserve 1.2 --kv-type-k q8_0 --kv-type-v q4_0 --dflash2 --wide-verify 32`): **Code Edit 493–578 t/s** (short, byte-identical) / **389–430 t/s** (10.9k ctx), **Greenfield Code 201.8 t/s** (`--dflash2-n-max 7`, `AL=4.65–5.13`), **Prose 134–148 t/s**, **Prefill ~980–1,410 t/s** `[verified 2026-12-21]` |
| **Build & Test** | `./ampere.sh engine-build` (runs `engine/build.sh`, `hipcc -O3 -std=c++20 --offload-arch=gfx1200`), `./ampere.sh test` (100 unit tests), `engine/test/emu/run.sh` (prompt kernels on a CPU emulator, no GPU), GPU jobs via `tools/gpu_run.sh <secs> <cmd>` (always pins `HIP_VISIBLE_DEVICES=0`, RAM-capped scope) |
| **GPU Safety Rules** | Desktop shares the 9060 XT: (1) always honor `--vram-reserve`; (2) test new device kernels standalone (`engine/test/`) before merging into `mega.hip`/`mega8.hip`; (3) keep `AE_DEADLINE_MS` watchdog working; (4) stop after any hang and ask owner before running untested kernel changes |
| **Resolved Bugs** | **`ae_free()` sync race** (`engine.hip`) fixed (sync -> `flush_cache_step` -> second sync + track `in` in `host_allocs`); **`x_ov_ptr()` swapped-arena fault** fixed via immutable `x_ov_base` `[verified 2026-12-21]` |

### Key Source Files

| Layer | Path | Responsibility |
|---|---|---|
| **CLI / Control** | [ampere.sh](../ampere.sh), [ampere/cli.py](../ampere/cli.py), [ampere/native/__main__.py](../ampere/native/__main__.py) | Entry point, env wiring, native vs. legacy llama.cpp dispatch |
| **HTTP / Scheduler** | [ampere/native/server.py](../ampere/native/server.py), [ampere/native/webui.html](../ampere/native/webui.html), [ampere/native/gpumon.py](../ampere/native/gpumon.py) | OpenAI-compatible API, multi-user round-robin `Scheduler` (`1..16` slots), prefix-affinity slot selection, sysfs GPU clock/load monitor |
| **Generation & Spec** | [ampere/native/gen.py](../ampere/native/gen.py), [ampere/native/draft.py](../ampere/native/draft.py), [ampere/native/sampling.py](../ampere/native/sampling.py) | `GenSession`, prompt checkpoint pool (`--prompt-ckpts`), `HybridDraft` (`NgramDraft` + `DFlash2Draft`), adaptive `LaunchCost`, exact top-64+LSE sampling |
| **C ABI Binding** | [ampere/native/engine.py](../ampere/native/engine.py), [engine/src/engine.hpp](../engine/src/engine.hpp) | `ctypes` wrapper around `engine/build/libampere_engine.so` |
| **Runtime & Cache** | [engine/src/engine.hip](../engine/src/engine.hip), [engine/src/gguf.hpp](../engine/src/gguf.hpp), [engine/src/hostquant.hpp](../engine/src/hostquant.hpp) | GGUF mmap loader, load-time `Q4_K`/`Q5_K`/`HQ3-LDLQ` requant + cache, 4-tier expert placement, overlay cache, async `x_cs` promotions, wide verify & replay |
| **Decode Megakernel** | [engine/src/mega.hip](../engine/src/mega.hip), [engine/src/mega8.hip](../engine/src/mega8.hip), [engine/src/mega.hpp](../engine/src/mega.hpp), [engine/src/mattn.hpp](../engine/src/mattn.hpp) | Persistent 40-layer decode (`decode` `nt=1..4` @ 40 blocks; `decode8` `nt=5..8` @ 32 blocks) + `draft_kernel`/`draft_kernel8` (5-layer DFlash2 `nb<=8`) + RDNA4 WMMA decode attention (`N=1..4, 8`) |
| **Batched Kernels** | [engine/src/batch.hip](../engine/src/batch.hip), [engine/src/batch.hpp](../engine/src/batch.hpp), [engine/src/wmma_q8.hpp](../engine/src/wmma_q8.hpp) | Prefill & wide-verify (`n=9..32`) WMMA/`dot4`+`iu8`-WMMA MoE GEMMs, `TN=32` dense tile, fused `swiglu_wht32_gemm_moe`, GQA-grouped & split-KV attention, column-split GDN, zero-replay GDN/PLE rollback, DFlash2 KV store |
| **Quant & Primitives** | [engine/src/q8.hpp](../engine/src/q8.hpp), [engine/src/quant.hpp](../engine/src/quant.hpp), [engine/src/kv.hpp](../engine/src/kv.hpp), [engine/src/kernels.hip](../engine/src/kernels.hip) | `v_dot4_i32_iu8` int8-activation dots, `HQ3` (H32 + 3-bit Lloyd-Max), `Q8_0R`/`Q6_KR`, KV `f16`/`q8_0`/`q4_0`, `launch_topk` (only live op in `kernels.hip`) |

---

## 2. End-to-End Architecture & Component Communication

### 2.1 High-Level Stack & Inter-Component Interfaces

```mermaid
flowchart TD
    Client["HTTP Client / Coding Agent / Web UI"] -->|"OpenAI REST + SSE"| Server["ampere/native/server.py (ThreadingHTTPServer)"]
    Server -->|"submit(_Job) -> Queue"| Sched["Scheduler Thread (Single-Thread GPU Owner, Round-Robin)"]
    Sched -->|"step(prefill_chunk, max_launches)"| Gen["GenSession + Generator (Per-Slot hist, kv[], Ckpt Pool)"]
    Gen -->|"propose(hist + tok)"| Draft["HybridDraft (NgramDraft n=3..6 + DFlash2Draft + LaunchCost)"]
    Gen -->|"sample(greedy, hist)"| Samp["Sampler (Top-64 + LSE fast path or full logits)"]
    Gen -->|"ctypes C ABI (engine.hpp)"| Bind["ampere/native/engine.py -> libampere_engine.so"]
    Draft -->|"ae_draft()"| Bind
    Samp -->|"ae_topk() / ae_logits()"| Bind

    subgraph NativeCPP["Native C++/HIP Runtime (engine/src/engine.hip)"]
        Bind --> API["C API: ae_step / ae_verify / ae_accept / ae_batch / ae_draft / ae_state_*"]
        API --> Gather["Host Gather: token_embd + 16 PLE rows (MADV_WILLNEED + CPU deq)"]
        API --> Cache["Expert Cache Manager (cache_step, ov_revert, ov_kick, tab_upd_k)"]
        API --> CkptPool["Host RAM Checkpoint Pool (<=4096 slots, ~63 MiB GDN+PLE each)"]
        Gather -->|"Pinned Mapped Structs"| Mapped["mk::Inputs / mk::DInputs (Zero-Copy Host <-> GPU)"]
        Cache -->|"Async H2D/D2H"| CopyStream["HIP Stream x_cs (Non-Blocking Expert Promotions)"]
        API -->|"Kernel Launches"| CompStream["HIP Stream st (Primary Compute Stream)"]
    end

    subgraph GPU["RX 9060 XT (gfx1200, 16 WGPs / 32 CUs, 16 GiB VRAM)"]
        CompStream -->|"Decode / Verify (nt = 1..4)"| Mega["mega.hip: decode() Persistent Megakernel (40 blocks x 256 thr, 415 barriers)"]
        CompStream -->|"DFlash2 Draft (nb <= 4)"| DF["mega.hip: draft_kernel() Persistent Megakernel (40 blocks, 51 barriers)"]
        CompStream -->|"Prefill (b_arena) / Wide Verify (wa, n=5..16)"| Batch["batch.hip: ~1,466 Kernel Launches (WMMA GEMM, GQA Attn, Split GDN)"]
        Mapped <--> Mega
        Mapped <--> DF
        CopyStream -->|"DMA into x_spare / b_arena overlay"| VRAM["VRAM Expert Bank + Overlay Cache"]
        VRAM <--> Mega
        VRAM <--> Batch
    end
```

### 2.2 Per-Cycle Decode, Speculation & Host-Overlap Protocol

This sequence diagram shows the exact communication and overlap during a normal decode/verify cycle (both `nt <= 4` megakernel verify and `n = 5..16` wide verify):

```mermaid
sequenceDiagram
    participant PY as Python GenSession + HybridDraft
    participant HOST as engine.hip (Host Thread)
    participant ST as GPU Stream st (Compute)
    participant XCS as GPU Stream x_cs (Expert DMA)

    Note over PY,XCS: Phase 1 — Draft Proposal
    alt High-confidence N-gram match (p >= 0.70, since_sync < 48)
        PY->>PY: NgramDraft proposes k = 3..15 tokens (0 GPU cost)
    else Fallback / Periodic Sync -> DFlash2 Draft
        PY->>HOST: ae_draft(anchor, n_max=3)
        HOST->>HOST: Write mk::DInputs (anchor + 3 mask embeddings)
        HOST->>ST: Launch draft_kernel() [~1.46 ms, 51 barriers]
        par Host Overlapped With draft_kernel
            HOST->>HOST: flush_cache_step(): score in->ids, pick victims
            HOST->>XCS: hipMemcpyAsync (promote hot experts into x_spare / overlay)
            HOST->>HOST: Pre-gather anchor token emb + 16 PLE rows (MADV_WILLNEED)
        end
        ST-->>HOST: wait_kernel("draft") busy-spin done; read din->lat[3][16+256]
        HOST->>HOST: Greedy lattice walk (cutoff AE_DF_CONF=0.3) -> 0..3 drafts
        HOST-->>PY: Return draft token IDs
    end

    Note over PY,XCS: Phase 2 — Target Verification
    alt Verify Width n = 1..4 (Megakernel Path)
        PY->>HOST: ae_verify([tok] + drafts)
        HOST->>HOST: flush_cache_step(); gather_inputs (slot 0 hits pre_emb/pre_ple!)
        HOST->>HOST: Write mk::Inputs (emb, ple, pos, nt, sslot, staged upd[])
        HOST->>ST: Launch decode<nt>() [1 launch, 40 blocks, 415 barriers, ~9.5-16.1 ms]
        Note over ST: Phase 0: block 0 applies upd[] pointer swaps from mapped in->upd
        ST-->>HOST: wait_kernel("step") done; in->tok[0..nt-1] + in->ids ready
        HOST-->>PY: Return argmax[] (logits stay in VRAM; pending_cache_nt = nt)
        PY->>PY: Sample rows 0..acc (greedy = 0 extra calls; top-p = ae_topk)
        PY->>HOST: ae_accept(1 + acc) -> sslot = (sslot + m) % 5 [O(1), 0 copies]
    else Verify Width n = 5..16 (Wide Batched Path)
        PY->>HOST: ae_verify([tok] + drafts)
        HOST->>ST: df_catch_up() [chunks of <=4 via draft_kernel]
        HOST->>HOST: swap_arena(wa) [keeps b_arena overlay cache untouched!]
        HOST->>ST: tab_upd_k<<<1,256>>> + ~1,466 batch.hip kernels [~44-48 ms]
        ST-->>HOST: Sync; copy 16 argmaxes; swap_arena back
        HOST-->>PY: Return argmax[]
        PY->>PY: Sample rows 0..acc
        PY->>HOST: ae_accept(1 + acc)
        opt Partial Accept (m < n)
            HOST->>ST: Rewind sslot & Replay m tokens via megakernel [14-67 ms penalty!]
        end
    end
```

### 2.3 Four-Tier Memory & Arena Layout (RX 9060 XT, 16 GiB VRAM / 32 GiB RAM)

Numbers below are `[verified 2026-12-21]` from `bench/wide_user_long_mattn.log` (`UD-IQ4_XS` + `HQ3-LDLQ` + `Q4_K` dense + `Q5_K` DFlash2, `--ctx 65536 --ubatch 4096 --vram-reserve 1.2 --kv-type-k q8_0 --kv-type-v q4_0`):

```mermaid
flowchart LR
    subgraph VRAM["Tier 1: GPU VRAM (16.0 GiB GDDR6, ~300 GB/s)"]
        Res["Desktop Reserve\n~1.2-2.5 GiB\n(3 Monitors / Compositor)"]
        Dense["Dense + Head + DFlash2 + KV + Ring\n~4.43 GiB total\n- Dense+lm_head Q4_K: ~1.3 GiB\n- GDN+PLE 5-slot ring: 0.32 GiB\n- KV 64k (q8/q4): 0.52 GiB\n- DFlash2 Q5_K+rings: 0.20 GiB\n- Mega scratch + wa (16-row): ~0.15 GiB"]
        Bank["Primary Expert Bank (x_bank)\n~9.42 GiB\n7,789 / 10,240 HQ3 experts\n+ 128 x_spare slots"]
        Overlay["Idle Batch Arena (b_arena)\n1.82 GiB @ ub=4096 (0.91 @ ub=2048)\nPrefill: activation scratch\nDecode: 1,530 Overlay Experts\n(Zero D2H eviction via ov_revert)"]
    end

    subgraph GTT["Tier 2: Pinned Non-Coherent Host RAM (GTT <= 15.2 GiB, ~28 GB/s PCIe)"]
        Cold["Cold Expert Bank (x_cold_h / x_cold_d)\n2.92 GiB pinned\n2,451 cold HQ3 experts\n(GPU reads directly on miss;\nx_cs promotes to VRAM)"]
        MappedIO["Pinned Mapped IO\nmk::Inputs + mk::DInputs\n+ hb_in batch staging"]
    end

    subgraph RAM["Tier 3: Pageable Host RAM (31.9 GiB Total)"]
        Ckpts["Prompt Checkpoint Pool\n4 slots x 63 MiB = 252 MiB\n(GDN state + conv + PLE hist)"]
        Mirrors["Host Table Mirrors\nh_gtab / h_utab / h_dtab\n+ Expert Scores"]
        PageCache["OS Page Cache\nHot pages of token_embd\n& PLE table"]
    end

    subgraph SSD["Tier 4: NVMe SSD (mmap PROT_READ)"]
        GGUF1["Model Shard 1 + Cached Requant\n~/.cache/ampere/*-{q4k,hq3,df-q5k}.bin"]
        PLE["Model Shard 2: PLE N-gram Table\n10.73 GiB IQ4_NL (MADV_RANDOM)\n16 rows/tok = 1.1 KB via MADV_WILLNEED"]
    end

    Cold -->|"Direct PCIe read on miss\n+ async x_cs DMA promote"| Bank
    Cold -->|"Copy-only promote\n(zero D2H on revert)"| Overlay
    PLE -->|"16 row gathers / tok"| MappedIO
    MappedIO <-->|"Zero-copy PCIe"| Dense
    Ckpts <-->|"ae_state_save/load\n63 MiB H2D/D2H"| Dense
```

> **Note on Expert Residency with HQ3-LDLQ:** At `--ctx 8192 --vram-reserve 0.5`, **99.5%–100%** of all 10,240 routed experts (12.19 GiB total) fit inside `x_bank + b_arena overlay`, dropping PCIe misses close to zero. At `--ctx 65536 --vram-reserve 1.2`, **9,319 / 10,240 (91.0%)** sit in VRAM + overlay, yielding **98.4%–99.1% VRAM hit rate** during decode `[verified 2026-12-21]`.

### 2.4 Inside the Decode Megakernel (`engine/src/mega.hip`)

One persistent kernel launch (`40` blocks × `256` threads = 8 wave32s/block, `192` VGPRs, `8` waves/SIMD, `29.7 KiB` LDS) executes all 40 layers + output head for `nt = 1..4` tokens, separated by **415 agent-scope grid barriers (`gsync`)** with `s_sleep 8` polling and in-barrier L2 prefetching:

```mermaid
flowchart LR
    P0["Phase 0 (1 bar)\nBlock 0: apply in->upd[]\nZero amax/attn_cnt\nLoad emb & ple"] --> LLoop

    subgraph LLoop["40-Layer Loop (il = 0..39)"]
        direction LR
        PLE["Layer 1 Only (+1 bar)\nple_apply (dilated conv\nover 5-slot ple_hist)"]
        HCA["HC Attn (2 bars)\nhc_down (split-K=8)\n-> hc_up (silu+mix+DF tap)"]
        GDN["GDN Layers x30 (3 bars)\nqkvz_ba -> gdn core (32 blks,\nS in regs) -> ssm_out"]
        ATTN["Attn Layers x10 (4 bars)\nwqkv -> qk-norm+RoPE+kv_store\n-> WMMA attn (>=1024) + merge -> wo"]
        HCF["HC FFN (2 bars)\nhc_down (fold blk_out)\n-> hc_up"]
        MOE["MoE Block (3 bars)\nrouter -> stage8(_wht)+route+gate_up\n(fm token mask) -> down_t (stage8)"]

        PLE --> HCA
        HCA -->|"3 of 4 layers"| GDN
        HCA -->|"every 4th layer"| ATTN
        GDN --> HCF
        ATTN --> HCF
        HCF --> MOE
    end

    LLoop --> Head["Output Head (3 bars)\nhc_down -> hc_up ->\noutput (lm_head + atomicMax)"]
    Head --> Done["Write in->tok[0..nt-1]\n+ in->ids[nt][40x8]"]
```

### 2.5 How Communication & Synchronization Actually Work

1. **Python ↔ C++ (`ctypes`):** Every call is synchronous on the single `Scheduler` thread (`self.lock`). No IPC/HTTP serialization between scheduler and engine. Python overhead is negligible (<0.1 ms/launch).
2. **Host ↔ GPU Control (`mk::Inputs`, `mk::DInputs`):** Allocated with `hipHostMallocMapped`. Before launching `decode` or `draft_kernel`, the host fills embeddings, PLE vectors, token count, ring slot, and staged expert pointer updates (`upd[256]`). The GPU writes argmax tokens, routed expert IDs (`in->ids`), and DFlash2 lattice scores (`din->lat`) straight back into host-visible pinned memory.
3. **Stream Concurrency (`st` vs `x_cs`):**
   - `st` runs compute (`decode`, `draft_kernel`, `batch` kernels).
   - `x_cs` (non-blocking stream) runs background expert promotions (`hipMemcpyAsync` H2D into `x_spare` / overlay, and D2H of evicted victims).
   - Synchronization is event-polled (`hipEventQuery`) inside `cache_step()` with zero global stalls: completed moves are staged into `in->upd[]` and atomically committed by Block 0 in Phase 0 of the next megakernel launch (or by `tab_upd_k<<<1,256>>>` before a batch pass).
4. **Watchdogs & Desktop Safety:**
   - Device-side `wall_clock64()` deadline (`AE_DEADLINE_MS=2000`) polled every 64 inner iterations (`dead_every`) and every 1024 barrier spins sets `in->err = 2` and exits cleanly instead of triggering the 5 s amdgpu reset.
   - Host-side `wait_kernel()` polls `hipStreamQuery(st)` with a 5 s timeout (`abort()` + prints `in->prog[]` showing which barrier stalled).
5. **Multi-User Serving (`--users 1..16`):**
   - Each slot gets its own VRAM KV cache (`65 MiB` @ 8k ctx `q8/q4`), DFlash2 rings (`22.5 MiB`), device `LayerD[40]` table (`Ld_slots[s]`), and a 63 MiB VRAM recurrent backup (`rec_buf`).
   - `Scheduler` round-robins turns (`AE_QUANTUM=4` launches, `AE_PREFILL_CHUNK=512` tokens) and prefers idle slots with the longest reusable prompt prefix. Switching slots does an async D2D copy of `rec_buf` (sequential interleaving, **not** cross-user batched decode).

---

## 3. Complete Optimization Ledger

### 3.1 Implemented & Kept Optimizations

| Optimization | Where | Mechanism | Measured Impact `[verified]` | Quality / Opt-Out |
|---|---|---|---|---|
| **Persistent Decode Megakernel** | `mega.hip` (ADR-0003) | 1 launch / step (40 blocks × 256 thr, 415 `gsync` barriers w/ `s_sleep 8`, `AE_GL`/`AE_CN` address spaces, 192 VGPR budget) | 78.8 → **88.7 t/s** raw decode (pre-spec, vs patched llama.cpp Vulkan) | Lossless (`max\|Δlogit\| 7e-4` vs fp32 ref) |
| **Multi-Token Int8-Act Verify (`nt=1..4`)** | `mega.hip`, `q8.hpp` (commit `cfc2917`) | 1 weight read serves all `nt` tokens via `v_dot4_i32_iu8`; 5-slot recurrent state ring (`NSL=5`) gives O(1) rollback; `fm` wave-uniform token bitmask skips unused tokens per expert | 1/2/3/4 tok launch: `10.1 / 12.8 / 14.4 / 16.1 ms` (4 tok = 1.6× 1-tok cost!) | Lossless vs `nt=1` (`max\|Δ\| 1e-4`) |
| **HQ3-LDLQ Routed Experts (3.25 bpw)** | `hostquant.hpp`, `q8.hpp`, `mega.hip` (commit `abfaa2f`) | Orthonormal H32 Walsh-Hadamard transform on activations + 3-bit Gaussian Lloyd-Max centroids (`v_perm_b32`) + per-expert imatrix LDLQ + 1 CD polish | Experts `16.25 → 12.19 GiB` (99.5–100% VRAM hits); `launch[4]`: `16.2 → 14.5 ms` (**−1.7 ms/launch**) | Lossy (code ppl +0.51% vs Q4_K base; opt-out `AE_EXP_QUANT=off`) |
| **Load-Time Dense + `lm_head` `Q4_K` Requant** | `engine.hip`, `hostquant.hpp` (ADR-0004) | Imatrix-weighted `Q4_K` for projections + `lm_head` (skips `hc_,shexp` by default), cached in `~/.cache/ampere/` | 131 tensors `1.39 → 0.94 GiB`, major bandwidth drop | Lossy (code KL 0.048, top-1 92.5%; opt-out `--requant off`) |
| **Idle Batch-Buffer Expert Overlay Cache** | `engine.hip` (ADR-0004) | Packs transient prefill buffers into `b_arena`, fills with 574 (`ub=2048`) to 1,530 (`ub=4096`) hot cold-experts during decode; zero D2H eviction via `ov_revert()` | Eliminated `ub=4096` decode penalty (`118.4 → 122.6+ t/s`); `max\|diff\| = 0.0` | Lossless (opt-out `AE_OV_CACHE=0`) |
| **DFlash2 Block Drafter + `Q5_K` Requant + Host Overlap** | `mega.hip`, `engine.hip` (ADR-0004, `1a6bbc4`) | 5-layer persistent `draft_kernel` in `Q5_K` (0.27 → 0.17 GiB), coalesced `float4` staging, confidence cutoff `0.3`, deferred `cache_step` + anchor emb/PLE pre-gather overlapped with `draft_kernel` | `draft_ms`: `2.18 → 1.46 ms`; 8-prompt agg `118.4 → 132.6 t/s`, code `181–189 t/s` | Lossless target output (draft `AE_DF_REQUANT=off`, `AE_DF_CONF=0`) |
| **Coalesced Staging & LDS Attention** | `mega.hip` (ADR-0004, `1a6bbc4`) | 8-thread coalesced `stage8` (`float4` + DPP `dmax/dsum`) across dense/router/head/`down_t`, 1-ptr `s.ug[u]`, SoA LDS KV decoding | `launch[4]` −1.6 to −2.3 ms, `draft` −0.7 ms | Bit-exact int8/scales (`stage8`) |
| **WMMA Decode Attention (`mattn.hpp`)** | `mattn.hpp`, `mega.hip` (ADR-0006) | `v_wmma_f32_16x16x16_f16_w32_gfx12` over 16-pos tiles for `npos >= 1024` (8 query heads × `nt` tokens as WMMA rows, double-buffered KV loads) | Attn `274 → 122–163 µs/layer` at 10.4k ctx; long-ctx code `160 → 184 t/s`, prose `124 → 132 t/s` | Near-lossless (100% top-1, KL 1.7e-5; opt-out `-DAE_MATT_WMMA=0`) |
| **HybridDraft Recovery + Wide Verify (`n=5..16`)** | `draft.py`, `engine.hip` (ADR-0005) | N-gram probe recovery (every 6th pass-over), length-3 probing, separate 16-row arena `wa` (preserves `b_arena` overlay), `LaunchCost`-guided draft length | Code edit `248 → 309 t/s` (short ctx), `185 → 279 t/s` (10.6k ctx) | Target f16 batch numerics (KL ~1e-3; opt-out `--wide-verify 0`) |
| **Split-KV + GQA-Grouped Batch Attention** | `batch.hip` (ADR-0005) | `attn_g_k<8>`: 1 wave handles all 8 query heads of a KV head (dequants K/V once), split-KV from 256 pos for `n<=16` | Prefill 10.2k ctx `11.6 → 8.05 s` (attn 3.2× faster); 15-tok wide pass `103 → 47.8 ms` | Near-lossless (~1e-6 sum order; opt-out `AE_ATTN_GROUP=0`) |
| **Column-Split GDN Recurrence** | `batch.hip` (ADR-0005) | `gdn_rec_cs_k<4>` + `gdn_norm_k`: 128 blocks (4 col quarters/head), eliminates 2 block barriers/token | Prefill GDN `616 → 361 ms/4k chunk`; 10.4k prefill ~10% faster | Bit-identical (opt-out `AE_GDN_SPLIT=0`) |
| **One-Kernel Expert-Table Updates** | `engine.hip` (ADR-0006) | `tab_upd_k<<<1,256>>>` reads `in_d->upd` directly instead of 64× (3 H2D copies + sync) | Pre-batch `5.8 → 0.25 ms`; wide15 `48.4 → 46.0 ms` | Bit-identical |
| **Prompt Checkpoint Pool** | `gen.py`, `engine.hip` (ADR-0005) | Up to 4 host-RAM recurrent checkpoints/slot (~63 MiB each) saved at `<\|im_start\|>` boundaries + prompt end; `Generator.kv` tracks KV validity | Instant prefix reuse across edited turns & shared system prompts | Exact (`--prompt-ckpts N`) |
| **PLE Readahead + `MADV_RANDOM`** | `engine.hip` (ADR-0003) | `MADV_RANDOM` on 10.7 GiB table + batch `MADV_WILLNEED` on all 16 row pages before CPU dequant | Eliminated 0.1–1.8 ms serial page-fault stalls | Exact |
| **KV Cache Quantization (`q8_0`/`q4_0`)** | `kv.hpp`, `mega.hip`, `batch.hip` | 16B-aligned per-32-val `q8_0` (272 B) & `q4_0` (144 B) rows, whole-dword scale loads | Cuts KV VRAM & bandwidth ~2.5× (`512 → 208 B` avg for K=q8/V=q4) | Minimal loss (`--kv-type-k/v`) |
| **Zero-Replay Wide Rollback** | `batch.hip`, `mega8.hip`, `engine.hip` | Saves per-token GDN `(x, ba)` + PLE `xn`; partial accept advances only recurrent states from untouched slot `w_sslot0` | Partial rollback `14–92 ms → 0.53–0.87 ms` (**~35–100× faster**; `rollback_test` bit-identical) | Bit-identical (opt-out `AE_WIDE_REPLAY=mega\|batch`) |
| **Fast Wide-Verify GEMMs & `N=32`** | `wmma_q8.hpp`, `batch.hip`, `quant.hpp` | Hybrid `dot4` (`cnt<=4`) + coalesced `iu8` WMMA (`cnt>4`) MoE, `dot4` dense (`n<=8`), `TN=32` tile (`n=17..32`), fused `swiglu_wht32_gemm_moe`, vectorized `Deq<T>`, `AE_WIDE_VERIFY=32` | `moe n=15`: `28.47 → 14.68 ms` (88% floor); `wide31 = 42.3 ms` (short) / `59.9 ms` (10.9k ctx) | Near-lossless (`rel_l2 0.004–0.008`; opt-out `AE_WIDE_Q8=0`) |
| **SAM-Decoding (`SamDraft`)** | `draft.py`, `server.py` | Online $O(1)$ Suffix Automaton matching arbitrarily long verbatim suffixes up to 31 tokens | Code Edit **301/300 → 493/578 t/s** (short, byte-identical), **279/265 → 389/430 t/s** (10.9k ctx) | 100% Lossless |
| **DFlash2 Block-8 + Viterbi DP + `decode8`** | `mega8.hip`, `mega.hip`, `mattn.hpp`, `engine.hip` | Exact Viterbi DP + rate-optimal length selection, `draft_kernel8` (`R=2`, 143 VGPRs, 0 spills), batched `df_inject_batch`, separate-TU persistent `decode8` (`32` blocks, `R=4`, single-slot GDN write `0.87 ms`, `mattn<8>`) | `n=5..8` verify `22.6–28.1 → 17.6–20.4 ms`; greenfield code **201.8 t/s** (`AL=4.65–5.13` with `--dflash2-n-max 7`) | Lossless target (opt-out `AE_MEGA8=0`, `AE_DF_VITERBI=0`, `AE_DF_RATE=0`) |
| **Streamed RAM Experts in Prompt Batches** | `engine.hip` (ADR-0008) | `ps_pump` copies a layer's RAM experts into idle batch buffers during an earlier layer's long kernel; before, they were read over PCIe once per 64 tokens | 4096-token batch +16%; two users with 5–6k-token prompts `1,480–1,560 → 1,700–1,800 t/s` together with 64-token expert tiles | Bit-identical (opt-out `AE_PP_STREAM=0`) |

### 3.2 Tried & Rejected (Do Not Retry Without a Fundamentally New Mechanism)

| Experiment | Outcome & Measured Cause | Reference |
|---|---|---|
| **Staged loads (`S=2, 4`) in `batch.hip` `tile_gemm`** | Dense tied/slower (`12.4 / 12.25 / 14.9 ms`); MoE **2× slower** at `S=4` (extra LDS cut occupancy) | ADR-0006 |
| **HIP Graph capture for wide verify** | Re-capture + `hipGraphExecUpdate` cost ~0.75 ms host; replay saved only 1–3 ms of 35–41 ms (ROCm still dispatches each node individually) | ADR-0006 |
| **In-GEMM split-K reduction (drop `split_sum_k`)** | Saved ~0.6 ms standalone, but caused **intermittent NaNs / corrupt logits** in 5/6 engine runs after checkpoint load (root cause unknown; agent-scope loads didn't fix) | ADR-0006 |
| **Software pipelining `mv8_t` (`IQ4_XS` / `Q4_K`) & `down_t`** | Standalone `IQ4_XS` won (`85.6 → 75.0 µs`), but regressed inside 192-VGPR `decode` (`gate_up` `120.5 → 131.5 µs` from register spills); `Q4_K`/`down_t` tied cold | ADR-0004 |
| **TLB-miss mitigation hypothesis for scattered experts** | Disproven: standalone 20-expert scattered reads got `75.4 µs` in 3.3 GiB vs `75.5 µs` in 9.6 GiB (gap was PCIe misses, not TLB) | ADR-0004 |
| **Dedicated prefetch blocks (`AE_PFB > 0`)** | Slower (`21.3 vs 18.6 ms`): extra DRAM queueing hurt latency-bound phases | ADR-0004 |
| **Disabling in-barrier L2 prefetch (`AE_PREFETCH=0`)** | Slightly slower (`126.7 vs 127.3 t/s`); kept default `1` | ADR-0004 |
| **QKVZ barrier state prefetch & `s_prefetch_data`** | Cost more than saved / unreliable Infinity Cache warming | ADR-0004 |
| **`R=4` rows/wave for `N>1` & `U=8` FMA attention tile** | No speedup (`277 vs 275 µs` for `U=8`) | ADR-0004/0006 |
| **Multi-row output head (`mv_output_multi`)** | **Hung desktop GPU & crashed PC twice** (reverted; led to standalone test & watchdog rules) | STATUS.md |
| **Naive top-k expert dropping (e.g. top-6 instead of top-8)** | Never the default: measured routing weights are flat (`0.216, 0.160, 0.133, 0.116, 0.104, 0.096, 0.090, 0.086`), so ranks 7–8 hold ~17% of mass. Renormalizing over the 6 kept costs +8.4% perplexity; leaving their weights as they are costs +1.5% and is the opt-in `--experts-per-token N` (2026-12-22) | HANDOFF, ADR-0009 |
| **Static whole-expert pruning (256 → 224 / 192)** | 192 lost too much quality (top-1 ~86%); 224 saved 1.57 GiB at ~92% top-1, 3% slower on APU (untested on 9060 XT, superseded by HQ3-LDLQ fitting all 256) | `expert-pruning.md` |
| **Legacy llama.cpp PCIe / expert-read dedup / CPU-miss share** | Measured PCIe ceiling ~28 GB/s across all read paths; expert dedup gave 0% (already cache hits); CPU-miss share slowed down laptop CUDA (`21 → 9 t/s`) | STATUS.md |

### 3.3 Not Yet Implemented in Native Engine (and Why)

| Missing Feature / Optimization | Current Code Limitation | Why It Matters for Speed / Quality |
|---|---|---|
| **DFlash2 Block > 3 (`n_max = 7..15`)** | `mega.hpp:23` hardcodes `TMAX = 4` (`NSL = 5`) and `cli.py:37` clamps `--dflash2-n-max <= 3` | **`RadixArk/Qwen4-35B-A3B-Dflash2` is trained for block size 8** (gets 4.5–5.5 tok/step on code in SGLang, vs capped 3.05 here!) |
| **Fast Wide-Verify GEMMs & Fused Wide Path** | `batch.hip` launches ~1,466 kernels (~5.8 ms overhead); `tile_gemm` dequants `HQ3/Q4K → fp32 → fp16 → LDS` with 2 barriers/K-step; `gemm_moe_k` wastes 14–15 of 16 WMMA cols at `n=15` | Wide15 takes **44–48 ms** against a **~14 ms** bandwidth floor (3× dense / 2.2× MoE gap!) |
| **Zero-Replay Partial Wide-Verify Rollback** | `batch()` only writes final recurrent state to `(sslot+1)%5`; `accept(m < n)` rewinds and runs full-model `replay()` (`14–92 ms`) | Saving per-token GDN/PLE inputs (~5.7 MB) or WY state advance eliminates full-model replay (<0.3 ms) |
| **DFlash2 Viterbi DP + Diffusion Draft Trees (DDTree)** | `engine.hip:1975` walks `din->lat` greedily even though GPU computes full `16×16` transition scores; no tree attention mask or GDN tree recurrence | Tree verification (12–16 nodes) raises expected accepted tokens/step significantly without another draft pass |
| **Multi-Position `df_catch_up()`** | `engine.hip:1686` injects at most `TMAX = 4` positions per full `draft_kernel` launch (`df::FR = 64`) | N-gram/wide bursts trigger 4–12 catch-up draft launches, eating skipped draft savings |
| **Qwen4 QSA Sparse Attention (Lightning Indexer)** | `engine.hip:561` skips `indexer` tensors; attention is always full dense over `0..pos` | Exact only below 2048 ctx; above 16k–64k ctx, QSA top-2048 caps KV bandwidth at 17 MB/step permanently |
| **Prompt Kernels on the Matrix Cores** (attention, 128 × 256 GEMM tiles, recurrence) | Written and emulator-tested (`pattn.hpp`, `pgemm.hpp`, `pgdn.hpp`), never run on the GPU, not wired in (ADR-0008) | A 4096-token batch takes ~2.0 s at an empty context and ~3.2 s at 8k (attention alone 0.29 / 1.42 s) `[verified 2026-12-21]` |
| **MTP (`blk.40`, NextN)** | Ignored at load (`engine.hip:972`) | Superseded by DFlash2 on code, though could serve as an ultra-cheap fallback when DFlash2 isn't loaded |
| **PLE Prefetch for Draft Tokens `1..nt-1`** | Only slot 0 (anchor) is pre-gathered during `draft_launch()`; `1..nt-1` stall synchronously in `gather_inputs()` (~0.69 ms/call cold) | Overlap draft tokens' `MADV_WILLNEED` + dequant with sampling or kernel tail |
| **Non-Spinning `wait_kernel()`** | `engine.hip:1596` busy-spins 100% of one CPU core for 10–20 ms/launch | Frees CPU core for async suffix automaton, repo indexing, PLE prefetch, or desktop |
| **IQ1/IQ2/IQ3, Other Models, Vulkan/CUDA/Strix Halo** | Hardcoded `qwen4exp` dimensions (`engine.hip:984`) and `gfx1200` intrinsics | Legacy `llama.cpp` backends still serve non-Qwen4 models and non-RDNA4 GPUs |

---

## 4. Current Bottleneck Profile & The Physics of 500 tok/s on Code

### 4.1 Where Time Goes Today (`[verified 2026-12-21]`, RX 9060 XT, 10.4k ctx, `HQ3-LDLQ` + `Q4_K`)

| Path | Measured Wall Time | Component Breakdown | Bandwidth Floor (at 300 GB/s) | Efficiency Gap |
|---|---:|---|---:|---:|
| **Decode Megakernel `N=1`** | `9.2–10.1 ms` | MoE + HC + GDN + Attn + Output | **~6.7 ms** (~2.02 GB) | ~1.45× off floor |
| **Decode Megakernel `N=4`** | `14.5–16.1 ms` | MoE **5.7 ms**, GDN **3.4 ms**, HC **3.0 ms**, WMMA Attn **~1.4 ms**, Output **1.0 ms**, Misc **~1.2 ms** | **~9.0 ms** (~2.70 GB: 1.61 GB dense/state + 1.09 GB MoE) | ~1.7× off floor (HC & GDN latency/barrier-bound) |
| **DFlash2 `draft_kernel`** | `1.46 ms` | 5 layers (`Q5_K`) + 65k vocab head + 16×16 lattice (51 barriers) | **~0.65 ms** (~195 MB) | ~2.2× off floor |
| **Wide Verify `N=15` (`batch.hip`)** | `44.3–48.5 ms` | Dense GEMMs **12.3 ms** (floor 3.9), MoE GEMMs **~15 ms** (floor ~7), Kernel dispatch ~1,466×4 µs **~5.8 ms**, GDN/HC/Attn/Head **~12 ms** | **~13–15 ms** (~4.0–4.5 GB) | **~3.1× off floor!** |
| **Wide Replay (on partial accept)** | `14–92 ms` | Re-runs entire 40-layer forward pass for kept prefix `m < n` | **<0.3 ms** (state-only advance) | **~100× avoidable!** |

### 4.2 Why 500 tok/s on Code Is Physically Reachable on RX 9060 XT

To hit **500 tok/s**, average time per accepted token must reach **2.00 ms/token**:

$$\text{tok/s} = \frac{\mathbb{E}[\text{accepted tokens per cycle}]}{T_{\text{verify}}(N) + T_{\text{draft}} + T_{\text{replay}} + T_{\text{host}}}$$

Look at how **memory traffic per token** scales with verification width $N$ on `Qwen4-35B-A3B` (`HQ3-LDLQ` 3.25 bpw experts = 1.278 MB/expert; `Q4_K` dense + state ≈ 1.61 GB, or 1.38 GB if `hc_`+`shexp` also compressed):

| Verify Width $N$ | Dense+State (GB) | Distinct Experts/Layer (Code) | MoE Traffic (GB) | Total Bytes (GB) | **300 GB/s Floor** | Realistic Target Time | Needed Accepted Tokens for **500 t/s** |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `1` | 1.61 | 8.0 | 0.41 | 2.02 | 6.7 ms | 8.5 ms | impossible (max 1) |
| `4` (today) | 1.61 | 21.3 | 1.09 | 2.70 | 9.0 ms | 12.5 ms | impossible (max 4) |
| `8` (linear / small tree) | 1.61 | ~30 (24 w/ MoE-Spec) | 1.53 (1.23) | 3.14 (2.84) | **10.5 ms** (9.5) | **13–15 ms** | **6.5–7.5 tok** |
| `16` (DDTree / wide edit) | 1.61 | ~48 (28 w/ MoE-Spec) | 2.45 (1.43) | 4.06 (3.04) | **13.5 ms** (10.1) | **15–20 ms** | **7.5–10.0 tok** |
| `32` (code edit / suffix) | 1.61 | ~72 (36 w/ MoE-Spec) | 3.68 (1.84) | 5.29 (3.45) | **17.6 ms** (11.5) | **22–28 ms** | **11–14 tok** (edit accepts 25–30 → **900+ t/s!**) |

**The Key Insight:** Dense weights (1.61 GB) are read **once per verify pass** regardless of $N$, so amortizing them across $N = 8..32$ tokens drops dense bandwidth per token from **5.4 ms/tok → 0.17–0.67 ms/tok**! Reaching 500 t/s on code therefore requires **two coupled breakthroughs**:
1. **System side:** Bring `N=8..16` verification down from **46 ms → 14–19 ms** (and eliminate 14–92 ms replays).
2. **Speculation side:** Raise mean accepted tokens per cycle on code from **~3.05** (greenfield) / **~11** (edits) up to **~7.5–10** (greenfield) / **~20–28** (edits).

---

## 5. External Research: SOTA Optimizations from Papers & Other Engines (2025–2026)

Every technique below was surveyed against current literature and inference engines (SGLang, vLLM, Mirage MPK, FlashDMoE, Strata, KTransformers, `hipfire`/`rocWMMA`) and mapped specifically to AMPERE's `qwen4exp` + `gfx1200` architecture.

### 5.1 Speculation & Acceptance-Length Accelerators (Critical for Code)

| Technique & Source | Core Mechanism | Fit for AMPERE (`qwen4exp`) | Expected Impact on Code | Lossless? |
|---|---|---|---|---|
| **1. DFlash2 Full Block-8 / Block-16 + Viterbi DP** `[from source: RadixArk / SGLang]` | `RadixArk/Qwen4-35B-A3B-Dflash2` natively uses **block size 8** (anchor + 7 drafts; achieves **4.5–4.9 AL** on HumanEval/MBPP, **5.0–5.8 AL** on MATH/GSM8K in SGLang). Currently AMPERE caps `n_max=3` (`TMAX=4`) AND walks the already-computed `16×16` lattice greedily instead of Viterbi DP. | **Immediate high-leverage win.** Extend `DInputs`/`draft_kernel` to `nb=8..16` (5 layers, tiny scratch) and run exact Viterbi DP on `din->lat` on host (<5 µs). | Raises greenfield code AL from **~3.05 → ~4.8–5.5** (+60–80% accepted tokens/step). | **100% Lossless** |
| **2. DDTree — Diffusion Draft Trees** `[from source: arXiv DDTree 2026]` | Vanilla DFlash2 verifies only 1 linear trajectory; a single mid-block mismatch discards the tail. **DDTree** uses a best-first priority queue over DFlash2's per-position top-16 probabilities + transition lattice to pack a **12–16 node draft tree** verified in a single pass with an ancestor-only attention mask. | **Perfect synergy with DFlash2's existing top-16 lattice!** Requires ancestor-mask attention in `mattn.hpp` + tree-capable GDN verification (see **TreeWY** below). | Typical **+25–45% acceptance length** over linear DFlash2 (greenfield code AL **~5.0 → ~6.8–7.8**). | **100% Lossless** |
| **3. TreeWY / Twig — Chunkwise Tree Recurrence for Gated DeltaNet** `[from source: arXiv TreeWY / Twig 2025–2026]` | Solves the exact bottleneck blocking tree verification (and wide rollback) on hybrid GDN models: instead of snapshotting 63 MiB recurrent states per tree node, rewrites the non-commuting Gated DeltaNet update into a **tree-structured closed-form WY/UT representation** using a single triangular solve over strict ancestors + lightweight pseudo-values, then reconstructs **only the single accepted state** after verification! | **Breakthrough for AMPERE.** Even the linear special case (saving per-token `(q,k,v,β,g)` ≈ **5.7 MB** for 16 tokens across 30 layers) **eliminates full-model `wide_replay` (14–92 ms → <0.3 ms)** immediately; full TreeWY unlocks **DDTree** & **Suffix Tree** verification! | Eliminates 100% of replay penalty + unlocks tree speculation on all 30 GDN layers. | **100% Lossless** |
| **4. SAM-Decoding (Suffix Automaton) & SuffixDecoding** `[from source: ACL / NeurIPS Spotlight 2025–2026]` | Replaces fixed `n=3..6` hash-table prompt lookup (`NgramDraft`) with an $O(1)$-per-token **Suffix Automaton / Suffix Tree** over: (a) current prompt + generation history, (b) prior session outputs, and (c) an optional **static workspace/repository code index**! Finds arbitrarily long exact suffix matches and builds **frequency-weighted multi-branch draft trees** when multiple continuations exist. | Pure C++/Python host work (<50 µs/step; zero GPU VRAM!). Especially devastating for **coding agents** editing files across a repository where imports, types, helper signatures, and idioms repeat constantly. | Code edits: extends verbatim runs to **16–32+ tokens**; greenfield code in a repo: catches boilerplate/identifiers/API calls DFlash2 misses. | **100% Lossless** |
| **5. Token Recycling** `[from source: ACL / arXiv 2024–2025]` | Caches previously generated AND rejected draft top-k continuations in a tiny (<2 MB) adjacency matrix and expands a BFS draft tree without a neural draft call. | Can be merged directly into `HybridDraft` alongside SAM-Decoding to supply backup tree branches whenever DFlash2 is uncertain on repeated symbols/syntax. | Modest (+5–15% on repetitive code/JSON) at nearly zero cost (<2 MB RAM). | **100% Lossless** |
| **6. PEARL / Speculative Speculative Decoding (SSD / Saguaro)** `[from source: ICLR 2025 / arXiv 2026]` | Breaks the sequential "Draft → Wait → Verify → Wait" bubble by overlapping draft execution with verification (e.g., pre-speculating next blocks for the most likely acceptance points while the target verifies, or running the draft on unused CUs / concurrent stream during the target's output head). | Currently `draft_kernel` takes 1.46 ms sequentially after every verify (~9% of step time). On a single GPU, launching `draft_kernel` **concurrently** with the target's tail/output head or pipelining with CPU SAM/PLE prep can hide ~0.5–1.0 ms/cycle. | **+5–10% wall-clock speedup** by hiding draft latency. | **100% Lossless** |

### 5.2 GPU Kernel, RDNA4 Hardware & MoE Accelerators

| Technique & Source | Core Mechanism | Fit for AMPERE (`gfx1200`) | Expected Impact | Lossless? |
|---|---|---|---|---|
| **7. Wider Persistent Megakernel (`TMAX=8` / Fused `TMAX=16`)** `[from source: Mirage Persistent Kernel (MPK) / FlashDMoE 2025–2026]` | AMPERE already proved persistent megakernels beat kernel-per-op (`batch.hip` launches ~1,466 kernels = **5.8 ms pure dispatch** + `split_sum_k` DRAM traffic + 90%-empty MoE WMMA tiles). Extending `mega.hip` to `N=8` (and `N=16` via WMMA tiles inside the megakernel!) eliminates launch overhead and lets `gate_up`/`down` dispatch per-expert dynamically (`dot4` for 1–3 tok experts, WMMA for ≥4 tok experts). | **Highest-ROI kernel engineering item.** Keeps `N=1..4` untouched; compiles a separate `decode_wide<8|16>` kernel (so `decode<4>` stays at 192 VGPRs) using `wa` scratch and TreeWY state-save. | Cuts `N=15..16` verify from **46 ms → ~18–22 ms** (**2.2× faster wide verify!**); `N=8` verify in **~15–17 ms**. | **Lossless** (matches batch/mega) |
| **8. Native RDNA4 `int8` / `iu4` / `fp8` WMMA + Marlin-Style Dequant** `[from source: AMD ROCm Blogs / hipfire / Marlin 2025–2026]` | `gfx1200` has native **`v_wmma_i32_16x16x16_iu8`**, **`v_wmma_i32_16x16x32_iu4`**, and **`v_wmma_f32_16x16x16_fp8_fp8`**! Today `batch.hip` unpacks `HQ3`/`Q4_K`/`Q8_0R` → `float32` → `float16` → LDS → `v_wmma_f32_16x16x16_f16` (3× dense / 2.2× MoE off floor). Operating directly on **int8 activations × int8 unpacked weights (`v_wmma_i32_16x16x16_iu8`)** or **native `iu4` nibbles (`Q4_K` → `iu4` WMMA)** + 128-bit double-buffered loads eliminates fp32/fp16 conversion & halves LDS traffic! | Directly fixes ADR-0006's #1 bottleneck (`gemm_bench.hip` dense 12.3 vs 3.9 ms floor, MoE 2.2× off floor). Also fixes `Deq<HQ3>` unpacking 32 values to discard 16! | Dense wide GEMMs `12.3 → ~5.0 ms`; MoE wide GEMMs `~15 → ~7.5 ms`; also speeds up prefill! | Near-lossless (matches megakernel's int8-act numerics) |
| **9. MoE-Spec (Expert Budgeting) & SERE (Similarity Expert Re-Routing)** `[from source: arXiv MoE-Spec 2026; ICLR 2026 SERE; SC'26 Spec-K/RASP]` | At `N=16` tokens, MoE activates ~48–60 unique experts/layer (many requested by just 1 token at rank 7–8, or cold in RAM!). **MoE-Spec** enforces a per-layer unique-expert budget $B$ across the speculative batch (keeping top-$B$ by aggregate routing mass). **SERE** goes further: instead of dropping a tail/cold expert, **re-routes that token to the cosine-most-similar already-active VRAM expert** (precomputed offline similarity matrix `[40][256]`)! | **Massive win for `N=8..16` wide/tree verification!** Unlike naive per-token top-6 dropping (which dropped 17% mass uniformly), SERE/MoE-Spec keeps full top-8 on single tokens and only trims/reroutes long-tail single-hit experts in wide batches — and **eliminates PCIe cold misses completely** during wide verify! | Caps MoE bandwidth at `N=16` to ~`N=4..6` levels (**−3 to −5 ms per wide verify**, zero PCIe stalls!). | **Lossy** (opt-in; measure KL/HumanEval; SERE retains ~98–99% quality) |
| **10. HC Mixer Fusion & Grid-Barrier Compression** `[from source: AMPERE ADR-0006 + MPK]` | Hyper-connections cost **3.0 ms/step** (~18% of `N=4` decode!) despite reading only 322 MB of weights (1.07 ms floor) because `hc_down` + `hc_up` take **4 grid barriers/layer (160 of 415 total barriers!)**. Fusing `hc_up` directly into the consumer phase's prologue (`qkvz_ba`, `wqkv`, `router`) or replacing `Q8_0R`/`Q6_KR` HC weights with `Q4_K`/`HQ3` cuts both barriers and bytes. | Notice `hc_up` outputs `xm` (`2048` floats = 8 KB/tok) which is immediately staged by `qkvz_ba`/`wqkv`/`router`! Even fusing `hc_up` + `router` (or keeping `li` in L2/register-split) removes **40–80 grid barriers** and ~0.8–1.2 ms/step. | **−1.0 to −1.5 ms** on every megakernel step (all `N`). | **Lossless** (fusion) / Lossy (if HC requanted) |
| **11. QSA Sparse Attention (Lightning Indexer, Top-2048)** `[from source: DeepSeek-V3.2 DSA / Qwen4]` | Qwen4 ships trained **Lightning Indexer** weights (`indexer.head_count=4`, `key_length=128`, `top_k=2048`) that AMPERE currently ignores. At 32k–128k code contexts, scoring with the tiny indexer and running `mattn` only over the top-2048 positions keeps attention flat forever. | Only matters above ~8k context, where full attention grows linearly (1.4 ms @ 10k, ~8 ms @ 64k). Implementing the indexer makes **64k–128k codebase editing just as fast as 2k context**! | Essential for **500 t/s on long-context coding sessions** (16k–128k ctx). | **Exact to Qwen4's trained spec** (fixes >2k ctx quality too!) |
| **12. Fast DFlash2 Draft Compression & Batch Injection** `[from source: AMPERE ADR-0004/0005]` | Shrink `draft_kernel` (`1.46 ms → ~0.8–0.9 ms`) by: (a) `AE_DF_VOCAB` 65536 → 16384–32768 (draft output head is 30%+ of draft time!), (b) `HQ3` or `Q4_K` for draft FFN/attn weights, (c) multi-position `df_catch_up` (use `batch.hip`'s `df_kv_store` instead of looping 4-token `draft_kernel` launches!). | Purely local to `draft_kernel` & `df_catch_up()`. | Saves **~0.5–0.6 ms every DFlash2 cycle** + eliminates multi-launch catch-up waste after n-gram bursts. | **100% Lossless** target output |

---

## 6. Phased Engineering Plan Toward 500 tok/s Decode on Code

```mermaid
flowchart LR
    Now["TODAY\nCode: 184-189 t/s\nEdit: 265-309 t/s"] --> S0["Stage 0: Hygiene & Free Wins\n- Fix ae_free() sync bug\n- Batch df_catch_up()\n- Viterbi DP on DFlash2 lattice\n- Non-spinning wait + PLE overlap\n(~200-210 code / ~320 edit)"]
    S0 --> S1["Stage 1: Fast Wide Verify + Zero Replay\n- Zero-replay GDN/PLE state advance\n- Fused wide megakernel (N=8,16) + int8/iu4 WMMA\n- SAM-Decoding (Suffix Automaton + repo index)\n- Wide verify up to N=24..32\n(~230-260 code / 550-750+ t/s EDIT!)"]
    S1 --> S2["Stage 2: DFlash2 Block-8 + DDTree + TreeWY\n- Unlock DFlash2 block size 8..16\n- TreeWY for Gated DeltaNet\n- DDTree (12-16 node tree) + ancestor WMMA attn\n- Smaller/faster draft head (<0.9 ms)\n(~380-460 t/s greenfield code!)"]
    S2 --> S3["Stage 3: Crossing 500+ t/s Greenfield Code\n- MoE-Spec / SERE (opt-in wide expert budget)\n- HC mixer barrier fusion + QSA Lightning Indexer\n- PEARL / draft-head overlap\n(500+ t/s greenfield code & 600-800+ t/s edits!)"]
```

### Detailed Stage Breakdown (Ordered by ROI & Risk)

#### Stage 0 — Immediate Bugfixes & Low-Risk Wins **[DONE 2026-12-21]**
1. ~~Fix `ae_free()` shutdown sync race~~ (`engine.hip`: sync -> `flush_cache_step` -> second sync + track `in` in `host_allocs` + fixed `x_ov_base`).
2. ~~Exact Viterbi DP over DFlash2's `16×16` lattice~~ (`engine.hip`, default on, plus rate-optimal length selection for Block-8).
3. ~~One-shot `df_catch_up()`~~ (`df_inject_batch` on `wa`, plus fused `n_inj <= 8` in `draft_kernel8`).
4. ~~Polite `wait_kernel()` spin~~ (`__builtin_ia32_pause` + optional `AE_WAIT_US`). Remaining optional micro-win: PLE prefetch for draft tokens `1..nt-1` + `AE_DF_VOCAB` sweep.

#### Stage 1 — Smash 500+ tok/s on Code Edits & Fix the Wide-Verify Engine **[DONE 2026-12-21 — 578.3 t/s achieved!]**
1. ~~Zero-Replay Wide Rollback~~ (`ple_rollback` + `gdn_rollback`, **0.53–0.87 ms** vs 14–92 ms, bit-identical).
2. ~~Fast Wide-Verify GEMMs & Persistent `N=5..8` Megakernel (`decode8`)~~ (`wmma_q8.hpp` hybrid `dot4` + `iu8` WMMA MoE `28.5 → 14.7 ms`, `TN=32` dense tile, fused `swiglu_wht32_gemm_moe`, `AE_WIDE_VERIFY=32`, and separate-TU `mega8.hip` `decode8` at **17.6–20.4 ms** for `n=5..8`).
3. ~~SAM-Decoding (`SamDraft` Suffix Automaton)~~ (`ampere/native/draft.py`).
   - **Verified milestone:** Code edits hit **493.0 t/s cold / 578.3 t/s warm** (short ctx, 100% byte-identical) and **389.3 / 430.0 t/s** (10.9k ctx).

#### Stage 2 — DFlash2 Block-8 + DDTree + TreeWY **[DONE 2026-12-21]**
1. ~~Unblock DFlash2 to Block Size 8~~ (`draft_kernel8` + `decode8` + `mattn<8>` + rate-optimal Viterbi): **verified 201.8 t/s on greenfield code** (`AL = 4.65–5.13 tok/step`). (Note: `Q4_K` draft + `32768` vocab degraded Block-8 acceptance; `Q5_K` + `65536` kept.)
2. ~~TreeWY + DDTree (Diffusion Draft Trees)~~:
   - Implemented exact division-free **TreeWY** (`treewy_test`: `< 1e-6` vs f64) + ancestor-mask `mattn::attn<8>` (`< 6e-4`) in `decode8`, best-first `DDTree` (`ae_draft_tree`/`ae_verify_tree`/`ae_accept_tree`, opt-out `AE_DDTREE=0`), and `0.57 ms` `accept_tree` compaction (`kv_compact`, `feat_compact`, `gdn_rollback_path`, `ple_rollback_path`).
   - Oracle simulation proved `DDTree N=8` is the optimal tree size for Block-8 (`AL = 4.78` vs linear `4.34`; `N=12/16` gives only `5.03/5.31` at higher verify cost). Live `DDTree` hit `AL = 5.47–5.67` on code (`10.5k code = 181.0 t/s`) and recovered short prose (`131.3 → 139.5 t/s`).

#### Stage 3 — SERE/MoE-Spec + QSA Lightning Indexer **[3a & 3c DONE 2026-12-21; 3b HC fusion remaining]**
1. ~~MoE-Spec / SERE for `decode8` (opt-in)~~:
   - Offline Rademacher functional expert fingerprinting (`bk::sere_sketch`, cached in `~/.cache/ampere/<model>-sere-v1.bin`) + parallel 256-thread top-`B` selection (`AE_SERE_COLD=1|2`, `AE_MOE_BUDGET=B`, default off).
   - Cuts `decode8` from `24.2 → 19.2–21.2 ms` (`cold=1 + B=16`: exact anchor, `mean_kl = 0.0705`, `med_kl = 0.0121`, short-ctx code `182.1 → 193.3 t/s`, warm edit **503.4 t/s**).
2. ~~QSA Lightning Indexer (Top-2048 Sparse Attention, default on above 2k ctx; `AE_QSA=0` disables)~~:
   - Loads Qwen4's trained `indexer` weights (`Q8_0R`, `13.3 MiB` + `40 MiB` FP16 pooled keys at 64k ctx), fused into `wqkv` staging, zero-LDS RDNA4 WMMA ReLU scoring + 2-stage radix top-512 selection (`qsa_test`: `0.000e+00` err, `21.8×` attention speedup at 63k ctx).
   - Live 16.6k ctx check: `wide24` `52.8 → 40.5 ms` (**−12.3 ms**), `decode<4>` `18.3 → 16.5 ms`, `verify_tree` `22.9 → 21.8 ms`, `KL = 0.00024–0.00075`, 4/4 top-1 match.
- **Owner live multi-turn chat A/B (`2026-12-21`, `--ctx 8192 --ubatch 4096 --vram-reserve 1.3 --dflash2-n-max 7 --wide-verify 16 --temp 0 --effort off`):**
  - Initial long code turn (2.2–2.4k tok): `203.1 → 210.8 t/s` (`214.9 t/s` steady).
  - Follow-up edit/continuation turn (2.2–2.5k tok, `n_past` > 2.7k): **`210.8 → 323.1 t/s`** (**+53%**, `328.6 t/s` steady; `15 tok` wide verify **`55.4 → 33.0 ms`**, `88.1%` draft acceptance).
3. **Remaining levers to push greenfield code past 300–500 t/s:**
   - **HC mixer barrier fusion** (`hc_up` fused into downstream consumers to cut 80–160 barriers / ~1.5 ms lossless).
   - **Block-16 DFlash2 or multi-block / PEARL async draft overlap** (to push `AL` beyond Block-8's depth-7 ceiling of ~5.5 tok/step).

---

## 7. Key References

- **Internal Docs:** [CLAUDE.md](../CLAUDE.md), [docs/STATUS.md](STATUS.md), [ADR-0003](decisions/ADR-0003-custom-hip-engine.md), [ADR-0004](decisions/ADR-0004-native-decode-optimizations.md), [ADR-0005](decisions/ADR-0005-wide-verify-and-prompt-checkpoints.md), [ADR-0006](decisions/ADR-0006-decode-attention-on-matrix-cores.md), [docs/HANDOFF-native-speed.md](HANDOFF-native-speed.md), [docs/research/hardware-ratstation.md](research/hardware-ratstation.md), [docs/research/model-qwen4-35b-a3b.md](research/model-qwen4-35b-a3b.md).
- **External Papers & Systems (2025–2026):**
  - *DFlash / DFlash2* (RadixArk / SGLang block-diffusion speculative decoding, block size 8–16) & *DDTree* (Diffusion Draft Trees, best-first tree construction + ancestor-mask verification)
  - *TreeWY* / *Twig* (chunkwise tree-structured WY transform for Gated DeltaNet speculative tree verification without per-node state snapshots)
  - *SAM-Decoding* (Hu et al., ACL — $O(1)$ Suffix Automaton speculative decoding) & *SuffixDecoding* (NeurIPS Spotlight — suffix trees for agentic/coding workloads)
  - *Token Recycling* (training-free <2 MB adjacency-matrix tree drafting)
  - *PEARL* (ICLR 2025) & *Speculative Speculative Decoding (SSD / Saguaro)* (asynchronous draft/verify overlap)
  - *MoE-Spec* (2026 — per-layer expert budgeting for MoE speculative verification), *SERE* (ICLR 2026 — similarity-based dynamic expert re-routing), *Spec-K / RASP* (SC '26)
  - *Mirage Persistent Kernel (MPK)* & *FlashDMoE* (SM-level persistent megakernels eliminating launch overhead)
  - *DeepSeek-V3.2 DSA / Qwen4 QSA Lightning Indexer* (top-2048 sparse attention)
  - *AMD RDNA4 (`gfx1200`) WMMA Optimization Guides* (`v_wmma_i32_16x16x16_iu8`, `v_wmma_i32_16x16x32_iu4`, `v_wmma_f32_16x16x16_fp8_fp8`, 128-bit coalesced loads, Marlin-style register dequantization)
