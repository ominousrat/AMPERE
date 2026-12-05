# ROCm on RDNA4 (gfx1200), Strix Halo (gfx1151), and prior art

## gfx1200: the honest picture `[from sources, 2026]`

- **Supported, no override needed.** gfx1200 is in AMD's ROCm 10.1+ support list and is a native llama.cpp HIP target (`-DGPU_TARGETS=gfx1200`). Don't use `HSA_OVERRIDE_GFX_VERSION`, because gfx1200 and gfx1201 tuning tables reject each other under it.
- **ROCm isn't clearly faster than Vulkan on this card.** Measurements disagree. On ROCm 7.2, Vulkan won decode (70.5 vs 67.6) and prefill. A recent test shows ROCm +20% pp512 / +14% tg128 at short context, shrinking to parity at 16K. For MoE models, Vulkan often wins token generation. **Decision: keep both backends buildable and pick per benchmark, not on faith.**
- **hipBLASLt on gfx1200 is fragile:**
  - rocm-libraries#11714: hipBLASLt reads the CU count as 16 WGPs instead of 32 CUs, which caused VM faults on some GEMM tiles (ROCm 10.0).
  - Solution selection is non-deterministic between process starts (fixed in rocm-libraries c50ea60, TheRock nightlies 2026-10-06; unknown whether that's in Arch's 10.2 build).
  - Strata saw "Lt fallback; no calibration" for many gfx1200 prefill shapes with the shipped 32-row table, and tables are tied to the exact hipBLASLt version (`file=100202 runtime=100500` rejected).
  - Some users need `ROCBLAS_USE_HIPBLASLT=0` to avoid crashes. Disabling it costs up to −15% decode in one report.
  - **Consequence:** benchmark with `ROCBLAS_USE_HIPBLASLT` both 0 and 1, and log which one is active. Treat hipBLASLt as an optimization, never a requirement.
- **Whole-system hangs:** ROCm/legacy-rocm-build#6397 reports hard hangs on a 9060 XT under GEMM load. The reporter later reproduced it on Vulkan, so it's likely amdgpu/kernel or hardware. This is especially dangerous here because the **same GPU drives the desktop**. Mitigation: VRAM reserve, run long benchmarks with a watchdog, keep the kernel current.
- **Idle 100% GPU usage** after HIP workloads on RDNA4 (ROCm#5706): cosmetic or power issue.
- **Most decode time is spent in MMVQ kernels** (Strata profiling on gfx1200: `mmvq` ~25% of decode GPU time). llama.cpp's gfx12 MMVQ path is less tuned than CUDA's. The RDNA-boosts forks claim +6% decode and +18% prefill.
- **Most of ROCm's polish and testing goes to CDNA (MI300/MI350).** Consumer RDNA4 gets library support later and with less testing. Expect to find bugs, not just performance gaps.

## Strix Halo (gfx1151, 128 GB unified)

- Kernel params: `amdgpu.gttsize=131072 ttm.pages_limit=31457280` (plus a small BIOS UMA carve-out). The GPU then allocates from GTT, so there's no PCIe split; the "expert cache" concept goes away (everything is "VRAM").
- **HIP async correctness bug** on gfx1151 (halo-box/strix-llama.cpp): batched inference gives wrong output (ppl ~88 vs 9.4) unless `HIP_LAUNCH_BLOCKING=1`. Needs verification on current ROCm before trusting HIP there.
- Vulkan often wins MoE decode on Strix Halo (+14%). `--no-mmap` gives +22% pp. Real bandwidth is about 215 GB/s.
- hipBLASLt on gfx1151: no solid data found. The brief asks us to check for tuning tables, so the engine must **detect** them (look for `hipblaslt/library/*gfx1151*`, log fallbacks) rather than assume.

## Prior art: Strata (Niko1221/Strata, MIT, ~51k★, v0.2.28)

**This is the "Strata-style" engine the brief refers to.** It already does VRAM/RAM/SSD tiering, CPU-in-place misses in parallel with the GPU, chunked prefill streaming (≤8192 tok), a mmapped n-gram reader (16 rows/token), MTP with a cost model, hipBLASLt tuning tables per arch, and **it lists Qwen4-35B-A3B and RX 9060 as supported.** It uses its own kernels (not ggml).

Reference numbers on 16 GB cards (Strata #7953, GPU not named): llama.cpp `--n-cpu-moe 40` alone gives 21 t/s, `+ --moe-cache-mib 8192` gives ~48 t/s, UD-IQ4_XS ~63 t/s. Strata's claim: 101 t/s. Unsloth reports 127 vs 70 t/s with and without the cache at 16 GB (unnamed GPU, possibly a simulated cap). The RX 9060 XT has 320 GB/s, much less than those cards, so expect lower.

**Implication:** Strata is the bar to beat and the obvious baseline. AMPERE's reason to exist is (a) staying on ggml/llama.cpp so it gets upstream model support for free, (b) being AMD-first and tunable, and (c) the profile system. That's a product question for the owner (see STATUS.md open questions).

## Sources
- https://github.com/ggml-org/llama.cpp/issues/30860
- https://github.com/ROCm/rocm-libraries/issues/11714
- https://github.com/ROCm/legacy-rocm-build/issues/6397
- https://github.com/Niko1221/Strata , https://github.com/Niko1221/Strata/issues/6526 , https://github.com/Niko1221/Strata/issues/7953
- https://github.com/kapojko/llama-cpp-rdna-boosts
- https://github.com/halo-box/strix-llama.cpp
- https://runaihome.com/blog/rdna4-vulkan-vs-rocm-local-llm-benchmark-2026/
- https://howquant.dev/guides/llama-cpp-strix-halo/
