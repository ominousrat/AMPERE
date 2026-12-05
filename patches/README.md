# AMPERE patch series (apply on third_party/llama.cpp at the SHA in third_party/llama.cpp.pin)

Apply **one** of the patches below. 0002 is cumulative and already includes 0001.

`./ampere.sh build` does this automatically (fetch at the pin, apply 0002, build). By hand:
```
cd third_party/llama.cpp && git apply ../../patches/0002-gpu-resident-moe-cache.patch
```

| Patch | What | Evidence |
|---|---|---|
| 0001 moe-cache-pinned-staging-uploads | (a) Expert uploads go through a pinned host staging buffer. (b) The per-layer slot maps live in pinned host memory. Before, both forced a staging copy plus a full backend synchronize on every call on Vulkan. Also adds `LLAMA_MOE_CACHE_PROF=1` phase timers and `LLAMA_MOE_CACHE_NOPIN=1` to turn it off for A/B runs. | Vulkan, MTP depth 2, 9000–9500 MiB: 48.5 → 55.6 t/s mean; no MTP 40.8 → 46.8. Greedy output byte-identical. No effect on HIP. |
| 0002 gpu-resident-moe-cache (includes 0001) | **GPU mode** (`LLAMA_MOE_CACHE_GPU=1`, Vulkan only). Details below the table. | Vulkan, 9000 MiB (inside the VRAM reserve), 6-prompt mean at temp 0.7: no MTP 51.2 t/s; MTP depth 2 61.0 t/s with `LLAMA_MTP_DRAFT_VOCAB=65536`. Greedy output byte-identical to the dynamic cache. See docs/research/bench-phase2-baseline.md "GPU mode". |

## What 0002 does

GPU mode removes the 40 per-layer GPU↔CPU round trips per token:

- **Single-split graph.** A decode graph runs as one GPU split. The slot maps are device tensors.
- **Cold experts read in place.** Experts that aren't in the VRAM bank sit in compact pinned host tensors of a new buffer type, `Vulkan_HostW`. The GPU reads them over PCIe in place.
- **Promotion between steps.** After each graph, the host reads the selected experts (`moe_ids-<il>` graph outputs). It promotes repeated misses into VRAM using a decayed-frequency (CRF) victim choice. Uploads are async DMA from pinned memory.
- **Memory layout.** Pinned memory holds roughly the complement of the bank plus a few spare entries per layer, which keeps it well under the GTT limit.

Other pieces:

- `LLAMA_MOE_CACHE_LOAD` / `LLAMA_MOE_CACHE_DUMP=<file>` persist the hot set. The same path is fine, because the write is atomic.
- Vulkan: `ggml_backend_host_weights_buffer_type` (proc address) and `-ot <re>=Vulkan_HostW` let any weight live in GPU-readable pinned memory. Host tensors are handled in `ggml_vk_tensor_subbuffer` and in the overlap checks.
- Vulkan shaders: `mul_mat_vec*` skip the loop body for `expert_id == -1` (`ncols_eff`).
- `LLAMA_MTP_DRAFT_VOCAB=N` (qwen4exp MTP graph): the draft head scores only the first N tokens. The verify step is unchanged, so the output is unchanged.
- `LLAMA_TIMELINE=1`: prints per-ubatch phase timings to stderr.

Tunables: `LLAMA_MOE_CACHE_PROMOTE` (decayed misses before a promotion; default 2, 0 = static), `LLAMA_MOE_CACHE_HALF_LIFE` (steps; default 128), `LLAMA_MOE_CACHE_SPARE` (free cold entries per layer; default 6), `LLAMA_VK_HOSTW_UNCACHED` (no measurable effect).

**Memory rule:** pinned memory is about (all routed experts − bank) + spares. It must stay well below `mem_info_gtt_total` (15.2 GiB here). Going over it gives "Not enough memory for command submission" and a device-lost error. The desktop survived this every time, but it kills the server.
