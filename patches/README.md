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

Later additions (2026-12-05, round 4):

- **Expert IDs read in one go.** The 40 `moe_ids-<il>` outputs are copied into one pinned buffer, queued behind the graph before its synchronize (`before_sync`). Before, `after_compute` did 40 blocking reads, each its own submit and wait. `after_compute` went from 2.2 to 1.1 ms per step and decode rose 63.8 → 65.7 t/s, with identical output. `LLAMA_MOE_CACHE_IDS_SYNC=1` restores the old path for A/B runs.
- **Maps that don't fit are repaired at load.** Invalid or duplicate slots in a loaded map are dropped, and empty slots are filled. A map from another quant, such as the Q4_K_M seed used for an IQ4_XS model, left about 2,600 slots empty, which pinned 12.8 GiB of GTT, close to the device-lost limit. Now it's 8.7 GiB.
- `LLAMA_MOE_CACHE_PROF=1` also prints the `after_compute` time and its writeback-sync part.

DFlash2 (2026-12-06):

- **Upstream PR #33695 is folded into 0002** (from its head bd04360, unmerged at the time). For DFlash2 drafts on Qwen4-35B-A3B, the target hands the draft the attention-mix input of each tapped layer, not the mean of the hyper-connection streams. With the stream mean, acceptance was 0.14–0.22 and decode was 57 t/s, slower than MTP. With the attention mix, code and math reach 105–115 t/s. It also fixes the converter: Qwen4's `set_vocab` failed when a draft borrowed it (`super(type, obj)` TypeError).
- When the pin moves past the merged PR, drop these hunks from 0002.

ROCm / HIP (2026-12-06, branch `rocm`):

- **`ROCm_HostW` buffer type.** Pinned memory from `hipHostMalloc` (mapped, coherent; `LLAMA_CUDA_HOSTW_NONCOHERENT=1` measured no faster), exported through the same `ggml_backend_host_weights_buffer_type` hook as Vulkan. A discrete device accepts it in `supports_buft`. Kernels read it through the host pointer; the allocation fails if the device maps it at a different address. GPU mode on HIP gives greedy output byte-identical to the dynamic cache.
- **MUL_MAT_ID with id −1 = skip** (the `ggml.h` semantics: the row is zeroed) is now implemented in the CUDA/HIP backend. Upstream had exempted CUDA/ROCm from these tests (`TAG_MUL_MAT_ID_SKIP`):
  - in-kernel skip in `mul_mat_vec_q`, `mul_mat_vec_q_moe` and `mul_mat_vec_f`. Before, the id was cast to `uint32` and the GPU faulted;
  - the MMQ/MMF compaction (`mmid.cu`) gives skipped slots no column, and the last expert marks the uncovered seam tiles empty;
  - `ids_src1` is pre-filled (0 for the forward map, −1 for the inverse map), and the dedup scatter skips −1;
  - a zeroing pass after the batched paths, and the host fallback handles skipped slots;
  - the per-tensor scale epilogue leaves skipped rows at 0 (0·inf would be NaN);
  - ADD_ID with id −1 adds nothing.
- `tests/test-backend-ops.cpp` no longer exempts CUDA/ROCm from the skip cases. On ROCm0: MUL_MAT_ID 1307/1307, of which 203 are skip cases; ADD_ID 73/73. MUL_MAT is 2874/2875: the one failure (f16, n=2105344, ERR 0.0043) happens identically on an untouched build of `main`, with rocBLAS and hipBLASLt alike. It is pre-existing.

Tunables: `LLAMA_MOE_CACHE_PROMOTE` (decayed misses before a promotion; default 2, 0 = static), `LLAMA_MOE_CACHE_HALF_LIFE` (steps; default 128), `LLAMA_MOE_CACHE_SPARE` (free cold entries per layer; default 6, the planner passes the profile's 16), `LLAMA_VK_HOSTW_UNCACHED` (no measurable effect).

**Memory rule:** pinned memory is about (all routed experts − bank) + spares. It must stay well below `mem_info_gtt_total` (15.2 GiB here). Going over it gives "Not enough memory for command submission" and a device-lost error. The desktop survived this every time, but it kills the server.
