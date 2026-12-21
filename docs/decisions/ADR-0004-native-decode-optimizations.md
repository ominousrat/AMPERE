# ADR-0004: Native HIP engine decode optimizations (requant, overlay cache, draft overlap, MoE staging)

Status: ACCEPTED (2026-12-21, extending ADR-0003). Verified on RX 9060 XT (gfx1200, 16 GiB VRAM, 3 monitors) with `Qwen4-35B-A3B-UD-IQ4_XS` and `Qwen4-35B-A3B-DFlash2-Q8_0.gguf` `[verified 2026-12-21]`.

Owner target (from `docs/HANDOFF-native-speed.md`): reach >= 130 t/s decode on `ubatch` 2048 or 4096, `ctx` 8192, DFlash2 `n_max` 3, KV cache `k=q8_0`, `v=q4_0`, `--vram-reserve 0.5`. Lossy optimizations were explicitly permitted if measured against a noise floor and kept opt-out.

## Context
- On commit `7f160d8` (after load-time Q4_K requant, draft confidence cut `0.4`, and GDN/HC speedups), the 8-prompt greedy benchmark (`df_conf.py`, `ctx 8192`, `n_max 3`, `k=q8_0`, `v=q4_0`, `reserve=0.5`) ran at **122.23 t/s** aggregate at `ubatch 2048` and **118.39 t/s** at `ubatch 4096` (`ver_ms + dr_ms` aggregate; `draft_ms` 2.06 ms) `[verified 2026-12-21]`.
- At `ubatch 4096`, transient batch buffers consumed ~1.82 GiB of VRAM even while idle during decode, costing ~4% decode speed from fewer cached experts.
- The DFlash2 draft model ran in Q8_0R (0.27 GiB, 2.06 ms/launch).
- Host `cache_step` (~0.15 ms/launch) and anchor embedding/PLE gather ran serially outside the draft kernel launch.
- Tracing `down_t` in `mega.hip` showed its activation staging loop (`stage8`) spent ~9.07 µs/layer due to 128B-strided loads across lanes.

## Decision (kept changes)
All changes below are enabled by default with environment/CLI opt-outs.

### 1. Load-time `Q4_K` dense requantization (from `7f160d8`, quality re-verified)
- `ae_engine::requant` re-quantizes `lm_head` and attention/DeltaNet projections to imatrix-weighted `Q4_K` (131 tensors, 1.39 → 0.94 GiB), cached in `~/.cache/ampere/`. `hc_` mixers and `shexp` are skipped by default (`AE_REQUANT_SKIP`). CLI: `--requant {auto,off,q5_K,q4_K}`.
- Teacher-forced quality (`ppl_eval.py`, N=4 verify launches vs unconverted `ppl_off.npz`) `[verified 2026-12-21]`:

| Variant | Prose ppl / KL / top-1 | Code ppl / KL / top-1 | German ppl / KL / top-1 |
|---|---|---|---|
| Exact-build noise floor (`ppl_old` vs `ppl_off`) | 6.5875 vs 6.4793 / 0.0244 / 92.5% | 3.0110 vs 3.0292 / 0.0165 / 94.6% | 4.9966 vs 4.9376 / 0.0328 / 92.3% |
| Current build `AE_REQUANT=off` vs `ppl_off` | 6.4922 vs 6.4793 / 0.0256 / 91.9% | 3.0151 vs 3.0292 / 0.0163 / 95.2% | 4.9403 vs 4.9376 / 0.0274 / 93.2% |
| Default `Q4_K` (skip `hc_,shexp`), `7f160d8` | 6.6461 / 0.0737 / 86.7% | 3.1193 / 0.0495 / 91.7% | 4.9422 / 0.0901 / 87.7% |
| Default `Q4_K` (skip `hc_,shexp`), final | 6.6247 / 0.0728 / 86.4% | 3.1004 / 0.0483 / 92.5% | 4.8691 / 0.0891 / 88.5% |
| Full `Q4_K` (no skip, from `HANDOFF`) | — / 0.096 / — | — / 0.060 / — | — / 0.105 / — |
| `Q5_K` (from `HANDOFF`) | — / 0.075 / — | — / 0.057 / — | — / 0.079 / — |

### 2. Idle batch-buffer expert overlay cache (`AE_OV_CACHE`, default `1`)
- All transient batch buffers (excluding `b_logits` and `b_amax`) are packed into a single 256B-aligned `b_arena`.
- During decode, `b_arena` holds hot cold-expert copies: **574 experts** (0.91 GiB) at `ubatch 2048` and **1148 experts** (1.82 GiB) at `ubatch 4096` `[verified 2026-12-21]`.
- Pinned copies in `x_cold_h` stay untouched, so eviction requires zero D2H copy. Before writing `b_arena`, `batch()` runs `ov_revert()` to restore overwritten table pointers via host mirrors (`h_gtab`, `h_utab`, `h_dtab`), and calls `ov_kick(64)` after sync.
- `cache_step()` uses single-pass min/max-heap victim selection, `mk::Inputs::upd` is expanded from 64 to 256 entries, and `just_ov` prevents step 3 from evicting slots promoted in step 1 of the same call (which previously caused duplicate `in->upd` entries racing in `phase 0`).
- Verified exact parity: `AE_OV_CACHE=1` vs `0` gave `max|diff| = 0.0` across `batch`, `step`, and `batch → step` `[verified 2026-12-21]`.
- Eliminated the `ubatch 4096` decode penalty (`118.39 → 122.63 t/s` on step 2 alone; final `4096` slightly edges `2048`: `132.55` vs `131.38 t/s`).

### 3. Load-time DFlash2 draft `Q5_K` requantization (`AE_DF_REQUANT`, default `q5_K`)
- Re-quantizes 47 draft matrices (excluding `selector_predecessor.weight`, `selector_successor.weight`, `_norm`, `_base`) to `Q5_K` (or `Q4_K`, or `off`) and caches them in `~/.cache/ampere/<draft_stem>-df-<q4k|q5k>-<hash>.bin` (`AERQ` format).
- Shrinks draft weights 0.27 → 0.17 GiB (+91 VRAM experts) and cuts `draft_ms` 2.01 → 1.69 ms (clean A/B at `ubatch 4096`) `[verified 2026-12-21]`.
- `q5_K` beat `q4_K` on end-to-end throughput and acceptance: `off` 121.72 t/s (66.6% acc), **`q5_K` 127.61 t/s (68.2% acc)**, `q4_K` 125.22 t/s (65.0% acc).

### 4. Host-side overlap with `draft_kernel`
- `cache_step(nt)` is deferred via `pending_cache_nt` / `flush_cache_step()`, running inside `draft_launch()` right after launching `draft_kernel` and before `wait_kernel("draft")` (flushed before `launch()`, `batch()`, `ae_reset()`, `ae_stats()`, and `ae_free()`).
- Added a 1-token pre-gathered anchor cache (`pre_tok`, `pre_tail`, `pre_emb`, `pre_ple`) populated in `draft_launch()` while the draft kernel runs and consumed in `gather_inputs()` for slot 0 when token and history tail match.
- Clean gain at exact acceptance match (`883/1295`): `ubatch 2048` 127.61 → **130.50 t/s**, `ubatch 4096` 127.61 → **129.80 t/s**, `draft_ms` 1.69 → 1.66 ms `[verified 2026-12-21]`.

### 5. DFlash2 draft confidence cutoff (`AE_DF_CONF`, `0.4` → `0.3`)
- Lower marginal verify/draft cost shifted the optimal draft cutoff downward. Sweep at `ubatch 4096` (`s6`/`s6b`): `0.00` 127.75, `0.15` 136.08, `0.20` 134.63, `0.25` 131.72, **`0.30` 138.33 / 138.09**, `0.35` 130.92, `0.40` 129.12, `0.45` 126.87 t/s `[verified 2026-12-21]`.

### 6. Megakernel changes (`engine/src/mega.hip`)
- Kept from `7f160d8`: restructured GDN phase (state load after prologue), split-K `hc_down`, `Q4_K` shared-expert down, token-masked `gate_up` (`fm`).
- Added in this change:
  - Removed redundant `s.uu[MAXU]` pointer array from `Smem`/`route()`; `gate_up()` indexes `s.ug[u] + (size_t) (r & 1023) * rbe` directly (contiguity invariant holds in `place_experts`, `x_upd`, `ov_revert`, and `phase 0`).
  - Coalesced `down_t()`'s activation staging (`stage8`): 8 threads cooperate per 32-value block (`float4` coalesced load, `dmax<8>`/`dsum<8>` DPP reductions) instead of 128B-strided loads across lanes. Verified bit-exact on `int8` values and scales on `gfx1200` (`nt=1..4`: `qdiff=0`, `maxd=0`, `maxs=1.5e-5` from sum order). Lowered launch latency by ~0.3–0.4 ms (`lm[4]`: 16.57 → 16.18 ms; `lm[1]`: 10.16 → 9.87 ms) `[verified 2026-12-21]`.
  - Removed temporary `AE_XEXP` experiment plumbing and `s.xexp`.
- Kernel resource usage (`-Rpass-analysis=kernel-resource-usage`, `gfx1200`) `[verified 2026-12-21]`:
  - `decode`: **192 VGPRs**, 107 SGPRs, 8 waves/SIMD, 56 B/lane scratch (16 VGPR spills, 76 SGPR spills).
  - `draft_kernel`: **160 VGPRs**, 64 SGPRs, 8 waves/SIMD, 0 spills.

## Verified Results (`df_conf.py`, `ctx 8192`, `n_max 3`, `k=q8_0`, `v=q4_0`, `reserve=0.5`) `[verified 2026-12-21]`

Aggregate speed = `1000 * tok / (ver_ms + dr_ms)`.

| Run | ubatch | tok | acc | launch_ms `{1,2,3,4}` | draft_ms | Hits | Agg t/s |
|---|---:|---:|---|---|---:|---:|---:|
| Baseline (`7f160d8`, `conf_po`) | 2048 | 1566 | 904/1346 (67.2%) | `10.38, 13.21, 14.83, 17.56` | 2.06 | ~96.5% | 122.23 |
| Baseline (`7f160d8`, `conf_def4096`) | 4096 | 1566 | 904/1346 (67.2%) | `10.52, 13.43, 15.21, 18.62` | 2.06 | ~95.4% | 118.39 |
| Final (`final_2k`) | 2048 | 1643 | 920/1570 (58.6%) | `9.82, 12.73, 14.21, 16.45` | 1.68 | 98.1% | **131.38** |
| Final (`final_4k`) | 4096 | 1643 | 920/1570 (58.6%) | `9.87, 12.62, 14.24, 16.18` | 1.66 | 97.8% | **132.55** |

Per-prompt decode speeds in `final_4k`: code 162.4 / 153.4, math 189.5, list 153.6, chat 126.5, prose 124.2 / 116.0, german 104.3 t/s. (Before `stage8` sum-order change, `s6_c0.30`/`s6b_c0.30` hit 138.33/138.09 t/s at 63.2% acceptance on these 8 prompts; `stage8` is faster per launch across all N and matches exact-build noise floor on `ppl_eval`.)

**Long-context decode (`df_long.py`, 200 tok)** `[verified 2026-12-21]`:
- `ubatch 2048`: ctx 1036 prompt 982 / decode **141.3 t/s** (`116/188`); ctx 3536 prompt 1169 / decode **135.6 t/s** (`115/175`); ctx 7036 prompt 990 / decode **114.7 t/s** (`103/180`); 98.7% hits.
- `ubatch 4096`: ctx 1036 prompt 767 / decode **140.9 t/s** (`116/188`); ctx 3536 prompt 1151 / decode **128.7 t/s** (`111/194`); ctx 7036 prompt 985 / decode **118.7 t/s** (`105/168`); 98.8% hits.

**Live server smoke test** (owner's exact flags: `--ubatch 4096 --vram-reserve 0.5 --ctx 8192 --dflash2 --dflash2-n-max 3 --kv-type-k q8_0 --kv-type-v q4_0`, 200 tok palindrome prompt, `reasoning_effort=off`) `[verified 2026-12-21]`:
- **158.83 t/s** decode (`1259.2 ms`, draft acceptance `134/171 = 78.4%`), coherent output, `1148/1148` overlay experts, clean `SIGTERM` shutdown (exit 0).

## Discarded / Negative Results `[verified 2026-12-21]`
- **TLB penalty hypothesis disproven:** standalone `mvb2`/`mvb3` `IQ4_XS` 20-expert scattered reads gave `75.4 µs` (295.4 GB/s) in 3.3 GiB vs `75.5 µs` (295.2 GB/s) in 9.6 GiB. The megakernel gap vs standalone was PCIe cold-expert misses (~0.70/layer at N=4), not TLB misses.
- **`mv8_t` software pipelining for `IQ4_XS`:** faster standalone (85.6 → 75.0 µs) but regressed inside the 192-VGPR `decode` kernel (0-miss `gate_up` 120.5 → 131.5 µs, `kernel_ms[4]` 16.23 → 16.37 ms); reverted from `mega.hip` and `q8.hpp`.
- **`Q4_K` `mv8_t` and `IQ4_XS`/`Q4_K` `down_t` pipelining:** tied cold standalone (`Q4_K` `mv`: 78.8 vs 79.1 µs +25 VGPRs; `down_t`: 38.8 vs 38.6 µs).
- **Removing `fm` token-masking (`AllTok`):** slightly slower standalone (75.5 vs 74.2 µs for `fm`); kept `fm`.
- **Prefetch blocks (`AE_PFB > 0`):** slower (21.3 vs 18.6 ms); default stays `0`.
- **Disabling in-barrier prefetch (`AE_PREFETCH=0`):** slightly slower (126.72 vs 127.32 t/s); kept default `1`.
- **QKVZ-barrier state prefetch and `__builtin_amdgcn_s_prefetch_data`:** cost more than saved / unreliable.
- **`R=4` rows/wave for `N>1`:** no change.
- **Dynamic expert skipping (top-k reduction):** not implemented; routing weights are too flat (~17% mass in the two weakest slots).

## Consequences
- Target >= 130 t/s decode is met on both `ubatch 2048` (131.4 t/s) and `ubatch 4096` (132.6 t/s) on the 8-prompt greedy benchmark, and 158.8 t/s on the live server palindrome test.
- Opt-outs remain available for exact comparisons: `--requant off`, `AE_OV_CACHE=0`, `AE_DF_REQUANT=off`, `AE_DF_CONF=0`.
- Note on `engine/src/mega.hpp` ABI: changing `mk::Inputs` layout requires rebuilding both `mega.o` and `engine.o` (`./ampere.sh engine-build`).
