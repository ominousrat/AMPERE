# ADR-0002: Unified memory mode on AMD APUs: all weights on the iGPU, no expert cache

Status: ACCEPTED on owner request (2026-12-10). Implemented in the planner; not yet run on Strix Halo hardware.

**Context.** The owner will run AMPERE on a Strix Halo machine (Ryzen AI Max+ 395, Radeon 8060S iGPU, gfx1151, up to 128 GB shared LPDDR5X).
AMPERE's main work so far (the expert cache, GPU mode, pinned staging, the parallel expert copy) exists because experts that don't fit in VRAM have to
cross PCIe (about 28 GB/s on the 9060 XT box, see ARCHITECTURE §14). On an APU the "VRAM" is the same DRAM as system RAM, so there is no
second tier to manage: copying experts between two views of the same memory only costs bandwidth.

**Decision.** On a detected APU, the planner puts every weight on the iGPU (`-ngl 99`, no `-cmoe`, no `--moe-cache-mib`, no GPU-mode pinning),
like plain llama.cpp would with a single big GPU, and budgets that from carve-out + GTT, counting each byte of RAM once:
- The BIOS carve-out is firmware-reserved and absent from MemTotal, so it is pure extra.
- GTT is a limit on how much of MemTotal the GPU may map, not extra memory. Its use also has to fit in MemAvailable, together with the host-side
  weights, the desktop reserve and an OS margin.
dGPU behaviour does not change. The only selection change is that an AMD APU no longer outranks an NVIDIA dGPU, which could only happen on a hybrid
laptop with the iGPU enabled, and would have planned for the wrong GPU.

**Alternatives rejected.**
- *Keep the expert cache on the APU* (`--no-unified` still allows it): it splits one memory into two copies and adds copies per step.
- *Budget from MemTotal + GTT* (or + carve-out + GTT as independent pools): it counts the GTT share twice and lets the planner overcommit RAM.

**Consequences.** On an APU, AMPERE's speed advantage over plain llama.cpp shrinks to what the patch does outside the expert cache. For this model
that is the MTP draft-vocab trim and the DFlash2 capture fix, plus the planner's settings. The comparison script (`tools/bench/unified_vs_plain.sh`)
measures this against unpatched llama.cpp at the same pin, so the result can be reported honestly, including "no difference".
