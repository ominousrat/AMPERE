# AMPERE patch series (apply on third_party/llama.cpp at the SHA in third_party/llama.cpp.pin)

Apply **one** of the patches below. 0002 is cumulative and already includes 0001.

`./ampere.sh build` does this automatically (fetch at the pin, apply 0002, build). The patched tree also builds and runs with CUDA, where GPU mode stays off (it is Vulkan-only). By hand:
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

Tunables: `LLAMA_MOE_CACHE_PROMOTE` (decayed misses before a promotion; default 2, 0 = static), `LLAMA_MOE_CACHE_HALF_LIFE` (steps; default 128), `LLAMA_MOE_CACHE_SPARE` (free cold entries per layer; default 6, the planner passes the profile's 16), `LLAMA_VK_HOSTW_UNCACHED` (no measurable effect).

**Memory rule:** pinned memory is about (all routed experts − bank) + spares. It must stay well below `mem_info_gtt_total` (15.2 GiB here). Going over it gives "Not enough memory for command submission" and a device-lost error. The desktop survived this every time, but it kills the server.

Parallel expert copy (2026-12-08, `src/llama-moe-copy.h`):

- The dynamic cache copies each missed expert from the mmapped model into pinned staging memory before the upload, with the GPU waiting. It now does this on 4 threads in 256 KiB chunks. `LLAMA_MOE_CACHE_COPY_THREADS=1` restores the single-threaded copy. Not used by Vulkan GPU mode. Numbers in docs/STATUS.md (RTX 3050 laptop; not measured on the 9060 XT).

Q8_0 matrix x vector kernel (2026-12-08, `ggml/src/ggml-cuda/mmvq-q8-fast.cu`, CUDA only):

- Used for plain or SwiGLU-gated Q8_0 matvecs with up to 512 columns and 1..4 vectors; everything else keeps ggml's kernel. `GGML_CUDA_Q8_FAST=0` turns it off. Check with `tools/bench_q8_kernel.cpp` (build line in its header).

`llama-quantize` (2026-12-09, `src/llama-quant.cpp`): the "requires an importance matrix" error is raised only for tensors whose type changes. Before, any file with IQ2/IQ1 tensors needed an imatrix even if they were copied unchanged.

gfx1151 / Strix Halo (2026-12-10, Vulkan + loader):

- **Mat-vec table for RDNA3-class AMD iGPUs** (`dmmv_wg_mode` 3, `ggml-vulkan.cpp`): large workgroups for bf16 (512x2048: 21.9 → 13.0 us) and
  for q5_K/q6_K with k >= 4096 and m <= 4096; 2 rows per workgroup for the iq3_s/iq4_xs `MUL_MAT_ID` mat-vecs (about -10%). Measured per shape with
  `GGML_VK_PERF_LOGGER` on the Qwen4 decode graph. `LLAMA_VK_NO_IGPU_TUNING=1` disables it. Sweep knobs: `LLAMA_VK_DMMV_WG` (0 upstream, 1 always
  large, 2 large for m <= `LLAMA_VK_DMMV_LARGE_M` and k >= 1024, 3 the table), `LLAMA_VK_DMMV_SG` (32/64), `LLAMA_VK_DMMV_RM_{STDQ,KQ,IQ,IQ_ID}`.
- **Fusions** (`LLAMA_VK_NO_AMPERE_FUSION=1` disables): `MUL_MAT → SCALE` for the mat-vec path (new epilogue flag `MAT_VEC_FUSION_FLAGS_OUT_SCALE`,
  `out_scale` push constant) and `SIGMOID → SCALE → DSV4_HC_POST` (the existing gated HC_POST shader with input scale 1). The upstream
  `SCALE → SIGMOID → SCALE → HC_POST` pattern never matched this model, whose down+inject matmul is fused, so its scale has two users. Both are
  kept together by the graph optimizer. Output is byte-identical with and without them.
- **n-gram table in row chunks** (`LLAMA_AMPERE_NGRAM_CHUNK_MIB=N`, qwen4exp): `llama_model_loader::split_rows` registers `<name>_c<k>` meta tensors
  over the same file bytes; the graph sums `mask_k * get_rows(chunk_k, idx_k)`, which equals the plain gather. With `-ot` this places the table on a
  Vulkan device despite the 4 GiB binding limit.
- **Placement enforcement** (`llama_model_base::ampere_apply_placement`, Linux): `LLAMA_AMPERE_PLACE_LOCK=<regex>` faults in and mlocks the mmapped
  pages of matching tensors; `LLAMA_AMPERE_PLACE_EVICT=<regex>` drops them from the page cache (`MADV_DONTNEED` + `POSIX_FADV_DONTNEED`, random
  access). Only pages still mapped by a host tensor are touched.
- **Custom fused hyper-connection kernel** (`vulkan-shaders/ampere_hc_down.comp`, `ampere_hc_up_pre.comp`, `ggml_vk_ampere_hc_mix`): the
  11-node qwen4exp `build_hc_mix` chain (RMS_NORM, MUL, MUL_MAT q8_0 260x8192, SCALE, SILU, MUL_MAT q8_0 8192x256, DSV4_HC_PRE) runs as two
  dispatches instead of five, 80 times per token. `hc_down`: whole rows of the down/inject matrix per workgroup (4 rows, wave32), with the RMS
  norm folded in through linearity (`W . xn = sum_s rms_s * W_s . (x w_norm)`), so x is read once and no barrier sits between the weight loads and
  the math. `hc_up_pre`: the up projection with 8-lane clustered reductions, then the gated 4-stream mix in HC_PRE's exact order. One pipeline per
  token count 1..16 (spec constant, 9-16 added for several users; `LLAMA_VK_HC_MAX_NT`), so per-token accumulators stay in registers. Decode graphs only (<= 16 tokens, the exact shapes of this model);
  prompt batches keep ggml's kernels. Graph optimizer keeps the chain contiguous and keeps xn/lo out of the output's memory (alloc deps).
  `LLAMA_VK_NO_HC_KERNEL=1` disables it; `LLAMA_VK_HC_ROWS`, `LLAMA_VK_HC_OUTS`, `LLAMA_VK_HC_SG_DOWN/UP` tune it.
  Measured on gfx1151 (perf logger, per hyper-connection): 28.4 us vs ~37 us for the replaced ops at 1 token, 35.8 vs ~41.6 us at 3 tokens.
  Tried and dropped: LDS staging with 128-bit loads (slower), split-K with a last-workgroup reduction (30 us), decode hoisted for 8 tokens
  (register spill, 45 us).
- **Several users at once** (2026-12-12; details in ARCHITECTURE §20):
  - `tools/server/server-context.cpp`:
    - Total t/s over all slots: every 3 s while busy, plus a summary per busy period; only with `-np` > 1.
    - MTP depth cap per step: when slots x (1 + depth) > `LLAMA_AMPERE_SPEC_TOKENS` (8) and depth 1 fits. It reaches the drafter through the
      new `common_speculative_draft_params.n_max_mtp`, and the MTP draft loop in `common/speculative.cpp` stops there.
    - Prompt chunking while other slots generate (`LLAMA_AMPERE_PREFILL_CHUNK` 512, `LLAMA_AMPERE_PREFILL_SHARE` 0.5).
  - `ggml-vulkan.cpp`:
    - mat-vec-id up to `LLAMA_VK_MMV_ID_MAX_TOKENS` (64) tokens.
    - Dense MUL_MAT with 9..`LLAMA_VK_MMV_SPLIT_COLS` (16) tokens dispatched as <= 8-column mat-vecs (`ggml_vk_mmv_cols_ok`, which the
      MUL_MAT -> SCALE fusion check uses too).
    - Hyper-connection kernels for 1-16 tokens.
  - `tests/test-backend-ops.cpp`: MUL_MAT cases for 9/12/16/17/24 tokens at k 2048 (40/40 pass on gfx1151).
- **NemoChonk backport** (2026-12-19): upstream commit 80ca635 ("model : add Mistral NemoChonk Nano and Flash support", #35028), `src/` part
  only (no converter, mtmd or tests), applied by hand on the pin. New: `src/models/nemochonk.cpp`, the arch/KV/tensor names, hparams
  `ssm_householder_count`, `ssm_decay_min`, `router_bias_on_logits`, `relu_clamp` (`build_relu_clamp` in the relu² FFN paths),
  an optional mask argument to `build_attn`, and nemochonk in the hybrid-memory filters (with an indexer cache). One hunk did not apply:
  `auto_fkvr` in `llama-context.cpp` is `kv_unified` on the pin, so it became `kv_unified && arch != NEMOCHONK`. The later MTP commit
  (3ea58b1) is not included (the unsloth file has no MTP block). Drop this part when the pin moves past 80ca635.
- **Fewer experts per token** (2026-12-22, [ADR-0009](../docs/decisions/ADR-0009-experts-per-token.md)): `LLAMA_AMPERE_MOE_EXPERTS=N`, set by
  `--experts-per-token N`, for every model that uses `build_moe_ffn`. The router selects and weighs the model's own number of experts as before; the
  best N are then cut out of ids and weights with two views, so the fused top-k steps of the backends stay as they are. `LLAMA_AMPERE_MOE_EXPERTS_NORM=K`
  weighs over the K best experts instead (K above the model's own number). `--override-kv <arch>.expert_used_count` is not the same: it gives the
  dropped experts' share to the kept ones, and some models derive tensor shapes from that key. Not cut: selections that are not sorted by score (the
  hash layers of DeepSeek V4). Test: `test-llama-archs --moe-experts` (74 MoE architectures, CPU). It needed a NemoChonk fixture, so the plain
  `test-llama-archs` run now gets past that model too.
- **Agnes-3.1-Pro custom Vulkan & HIP kernels** (2027-01-02, Strix Halo `gfx1151`):
  - **Vulkan (`ggml-vulkan.cpp`, 4 exact-F32 custom kernels):**
    - `ampere_hc_down_2560.comp` + `ampere_hc_up_pre_2560.comp`: `n_embd=2560, n_lo=320` hyper-connection mix with branchless aligned 32-bit `Q8_0` loads and exact F32 accumulation (112×/tok, 6.15 → 4.79 ms/tok; `LLAMA_VK_NO_HC_KERNEL=1`, `LLAMA_VK_HC_SG_UP_2560`).
    - `ampere_moe_down_iq4_nl.comp`: fused `MUL_MAT_ID(IQ4_NL) + MUL(probs) + E VIEWs + (E-1) ADDs` with branchless aligned 32-bit loads + exact F32 FMA (56×/tok, 3.45 → 2.91 ms/tok; `LLAMA_VK_NO_AMPERE_MOE_DOWN=1`, `LLAMA_VK_MOE_DOWN_RPL`, `LLAMA_VK_MOE_DOWN_SG`).
    - `ampere_moe_gate_up_iq3_xxs.comp`: fused `2× MUL_MAT_ID(IQ3_XXS) + GLU(SWIGLU)` with branchless packed-int8 sign negation + exact F32 dot product (54×/tok, 4.35 → 3.89 ms/tok; `LLAMA_VK_NO_AMPERE_MOE_GU=1`, `LLAMA_VK_MOE_GU_ROWS`, `LLAMA_VK_MOE_GU_SG`).
    - `ampere_shexp_gate_up_q6_k.comp`: fused `2× MUL_MAT(Q6_K) + GLU(SWIGLU)` for decode (`nt <= 4`) with zero-redundancy 3-word `Q6_K` loads and exact F32 accumulation (56×/tok, 1.33 → 1.00 ms/tok; `LLAMA_VK_NO_AMPERE_SHEXP_Q6K=1`, `LLAMA_VK_SHEXP_Q6K_ROWS`, `LLAMA_VK_SHEXP_Q6K_SG`).
  - **HIP (`ggml/src/ggml-cuda/ampere-kernels.{cuh,cu}`, `dsv4-hc.cu`, `fusion.cu`, `mmvq-q8-fast.cu`):**
    - Fixed HIP build in `mmvq-q8-fast.cu` (`warp_reduce_sum` + HIP bit-shift for `__funnelshift_r`).
    - Added custom HIP fused `HC_MIX` (`2560/320` & `2048/256`, `GGML_HIP_NO_HC_KERNEL=1`), fused `MOE_DOWN_IQ4_NL` (`GGML_HIP_NO_MOE_DOWN=1`), 3-op `HC_POST_SIG`, and opt-in `MOE_GATE_UP_IQ3_XXS` (`GGML_HIP_USE_MOE_GU=1`).
