# What upstream llama.cpp already provides `[verified 2026-12-05 against master 4066b9d]`

Inspected by shallow clone. Key files: `src/models/qwen4exp.cpp` (1518 lines), `src/llama-moe-cache.{h,cpp}`, `src/llama-mmap.cpp`, `common/arg.cpp`.

## Already there (do not rebuild)

| Brief requirement | Upstream feature | Notes |
|---|---|---|
| Qwen4 arch | `LLM_ARCH_QWEN4EXP`: DeltaNet, QSA with indexer + kpool compression, hyper-connections, PLE/engram | Merged late Aug 2026. Qwen4-35B-A3B needs ≥ #33626. |
| Split GGUF auto-load | Standard `-00001-of-0000N` handling; `--ple/--shard` for tables stored elsewhere | |
| Experts in RAM, computed on CPU | `-ot`, `--cpu-moe`, `--n-cpu-moe N` | CPU MUL_MAT_ID runs in the ggml scheduler. |
| **Adaptive expert cache** | `--moe-cache-mib N`. Policy: **CRF** (combined recency+frequency, half-life decay, kept across evictions), `floor(log2(CRF))` classes with an LRU each, victim = max age/2^class | Pretty much the "adaptive hot/cold swap" from the brief. Trace with `LLAMA_MOE_CACHE_TRACE=path`. |
| CPU computes misses in decode | `--moe-cache-cpu-share F` (default **0.0**, so every miss is *uploaded*) | Only applies **once the cache is full**. At F=1.0 every miss runs on the CPU, but then **nothing new gets promoted**, so the cache freezes. **This is a gap.** |
| Prefill: stream experts to GPU | Op offload (default on; `--no-op-offload`). Batches > 32 tokens upload host weights; cached experts are copied from the cache (`copy_experts`). Large batches only *read* the cache, so decode's hot set isn't evicted. | Already "split decode/prefill". |
| N-gram table on SSD | `--lazy-mode on\|auto\|off` (auto = lazy if the tensor > 4 GiB). Lazy rows read on demand via mmap with `MADV_RANDOM`. `can_prefetch` is set for `per_layer_token_embd`. | Need to check *when* prefetch fires relative to layer 0. |
| N-gram table in RAM | `--lazy-mode off` + `--load-mode mmap+mlock` | Needs memlock raised. |
| MTP | `--spec-type draft-mtp --spec-draft-n-max 2` | **Broken for qwen4exp in llama-server**: [#30860](https://github.com/ggml-org/llama.cpp/issues/30860) (abort in `llm_graph_input_kpool::set_input` during the load-time draft probe; fix proposed, not merged). Also #30368 (parallel > 1), #33673 (depth ≥ 2, CUDA). |
| Flash attention / quant KV | `-fa`, `-ctk/-ctv q8_0/q4_0` | |
| Unified memory (Strix Halo) | `GGML_CUDA_ENABLE_UNIFIED_MEMORY=1` → `hipMallocManaged` | |

## Real gaps that AMPERE should own

1. **Async promotion with CPU-computed misses.** In decode, all misses go to the CPU (never block on PCIe), *and* a background DMA stream promotes experts whose CRF beats the coldest slot, published at a step boundary. Prior art: markldn fork `--moe-expert-cache-inserts` (2 per layer per step).
2. **Exclusive tiering.** Upstream keeps a full host copy of every expert (19.3 GiB). On 32 GB RAM we want VRAM-resident experts dropped from the page cache (`madvise(MADV_DONTNEED)` on the file-backed mmap; re-fault from NVMe on demotion).
3. **VRAM-reserve-aware sizing.** Size the cache from live `mem_info_vram_used` + reserve, not a fixed MiB.
4. **Cache pre-warm and persistence.** Save the CRF table per model and per workload; warm VRAM at load instead of starting cold.
5. **Telemetry API.** Hit rate, CPU-miss share, promotions/s, MTP acceptance, per-tier bytes. Today they're only log lines at exit (`log("ubatch <= 8", ...)`).
6. **MTP fix for qwen4exp** (#30860 patch) until upstream merges it.
7. **N-gram prefetch at sample time.** Hash the 16 row ids the moment a token is sampled (including MTP draft tokens) and issue `readahead`/`MADV_WILLNEED`/io_uring, so rows are hot well before layer 1.

## Forks worth mining (MIT)

- [markldn/llama.cpp-qwen4exp-rdnaport-latest](https://github.com/markldn/llama.cpp-qwen4exp-rdnaport-latest): RDNA4 kernel boosts, an async LRU expert cache, the MTP head, pinned host memory (+41% prefill). 0 stars, single maintainer, tested on gfx1201.
- stew675/kapojko `llama-cpp-rdna-boosts`: RDNA4 WMMA FA, fused MoE gate+up, k-quant MMVQ, HC_MIX fusion, a fused indexer top-k.
