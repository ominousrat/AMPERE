# Hardware: dev machine "ratstation" `[verified 2026-12-05]`

| Item | Value | Consequence |
|---|---|---|
| CPU | Ryzen 7 9800X3D, 8C/8T (SMT off), 96 MB L3, 1 NUMA node | CPU expert workers: 6–7 threads max (leave 1–2 for the GPU driver thread + UI). NUMA pinning is irrelevant here. |
| RAM | 31.9 GB total (`MemTotal 31969248 kB`); ~9 GB used by desktop/apps at idle; 30 GB zram swap | **The binding constraint.** The expert host copy (19.3 GiB) and the n-gram table (10.7 GiB) can't both stay resident. |
| Hugepages | 1280 × 2 MiB preallocated (2.5 GiB), THP `always` | We can use them for pinned expert arenas. |
| memlock | `ulimit -l` = 8192 KiB | **Must be raised** (limits.d) before mlock or large pinned host buffers work. |
| dGPU | RX 9060 XT 16 GB, `gfx1200` (RDNA4, Navi 44), 32 CU, 128-bit GDDR6 ≈ 320 GB/s | Decode ceiling is set by GPU memory bandwidth for the dense part. |
| dGPU link | card1: PCIe **5.0 x16** (32 GT/s) | ~50 GB/s practical H2D. Expert upload ≈ 1.88 MB → ~40 µs. |
| BAR | Resizable BAR on (visible VRAM = 17.1 GB) | Good for host↔device mapped access. |
| Displays | **All 3 monitors are on the 9060 XT** (card1 DP-1, DP-2, HDMI-A-1) | VRAM reserve is mandatory. About 1 GB is used at idle; keep the 2.5 GiB default. |
| iGPU | Radeon 610M (`gfx1036`), visible to ROCm | Pin `HIP_VISIBLE_DEVICES`/`ROCR_VISIBLE_DEVICES` to the dGPU, or HIP may pick or crash on the iGPU. |
| NVMe | nvme0 KIOXIA EXCERIA PLUS G3, nvme1 EDILOCA EN705 (both 1 TB). `/home` is on LUKS. | n-gram SSD mode works through the page cache. LUKS adds some CPU cost per random read (small: 16 rows/token). |
| OS | CachyOS, kernel 7.3.7, Mesa 26.3.1 (RADV, Vulkan 1.4.363) | Vulkan fallback is available out of the box. |
| ROCm | 10.2 runtime only (`hip-runtime-amd`, `rocm-llvm`, `rocminfo`) | **hipBLAS / rocBLAS / hipBLASLt / rocWMMA are NOT installed.** They're available in the repos as 10.2 (`pacman -S rocblas hipblas hipblaslt rocwmma`). |
| Toolchain | cmake, gcc, clang, hipcc, python 3.14, uv | Fine. |

## Memory budget (Qwen4-35B-A3B UD-Q4_K_M)

```
VRAM 16.0 GiB
 - desktop reserve         2.5
 - dense hot set           3.3  (DeltaNet 1.0, lm_head 0.5, HC 0.34, embd 0.33, attn 0.29, shexp+router 0.2, MTP-dense+PLE-module 0.1)
 - KV + recurrent state    ~0.5 (10 QSA layers, compressed 4x, q8; 30 DeltaNet layers fixed state) @ 32k ctx [estimate]
 - compute buffers         ~0.7 [estimate]
 = expert cache           ~9.0 GiB  ≈ 4,800 of 10,496 expert-slots (~46%)

RAM 31.9 GiB
 - desktop/apps            ~9
 - cold experts            ~10.3 if exclusive tiering, 19.3 if the host keeps a full copy (upstream default)
 - n-gram table            10.7 if RAM-pinned, ~0.5–2 hot pages if SSD/lazy mode
```

Conclusion: on this box, **SSD/lazy n-gram mode is the default**, and RAM-pinned mode only works with exclusive expert tiering.
