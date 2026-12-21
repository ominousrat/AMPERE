# Handoff: native engine decode speed work (2026-12-21)

> **Completed (2026-12-21, [ADR-0004](decisions/ADR-0004-native-decode-optimizations.md)) `[verified 2026-12-21]`:**
> Target >= 130 t/s is **met** on both ubatch sizes (`ctx 8192`, DFlash2 `n_max 3`, `k=q8_0`, `v=q4_0`, `reserve=0.5`, RX 9060 XT):
> - `df_conf.py` aggregate: **131.38 t/s** (`ubatch 2048`, up from 122.23) and **132.55 t/s** (`ubatch 4096`, up from 118.39).
> - `df_long.py`: `ubatch 2048` 141.3 / 135.6 / 114.7 t/s and `ubatch 4096` 140.9 / 128.7 / 118.7 t/s at 1036 / 3536 / 7036 context.
> - Live server smoke test (owner's exact command, `ubatch 4096`, palindrome prompt): **158.83 t/s** (`134/171` accepted), clean `SIGTERM` exit 0.
> - Kept on top of `7f160d8`: idle batch-buffer expert overlay cache (`AE_OV_CACHE=1`), DFlash2 draft `Q5_K` requant (`AE_DF_REQUANT=q5_K`), deferred `cache_step` + anchor pre-gather overlapped with `draft_kernel`, `AE_DF_CONF=0.3`, 1-pointer `s.ug[u]` in `gate_up`, coalesced 8-thread `down_t` `stage8`, `AE_XEXP` removed. `decode` = 192 VGPRs / 8 waves/SIMD / 16 spills; `draft_kernel` = 160 VGPRs / 0 spills.
> - Details and negative results (`mv8_t`/`down_t`/`q4k_mv` pipelining, TLB hypothesis disproven, `AllTok`, `AE_PREFETCH=0`) are recorded in [ADR-0004](decisions/ADR-0004-native-decode-optimizations.md).

Written for the next agent continuing the native HIP engine speed work. Read CLAUDE.md, docs/STATUS.md and the
memory notes first (GPU safety rules matter: this machine's desktop runs on the same GPU, and untested megakernel code
crashed it twice).

## Goal and test config (owner's words)
"Run tests etc urself, only stop if u achieve like 130tk/s decode or even more if u see more room. The test should be
done using batch size 2048 or 4096, ctx 8192, dflash2 at 3 cache k at q8 and v at q4". Lossy speedups are allowed if
measured (KL / top-1 / perplexity against a noise floor, with an opt-out). The owner's own command:

```
./ampere.sh run /home/rat/models/Qwen4-35B-A3B-UD-Q4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --ubatch 4096 \
  --vram-reserve 0.5 --ctx 8192 --dflash2 --dflash2-n-max 3 --kv-type-k q8_0 --kv-type-v q4_0
```

## Where things stand
- Greedy, 8-prompt benchmark (scratchpad df_conf.py), current default config: **~129.5 t/s aggregate at ubatch 2048,
  ~125 t/s at ubatch 4096**. Per prompt: code 137-151, math 175-183, list 131-134, chat 129-131, prose 110-123,
  German 102-106. Target (130+ on every config) is **not yet met**; prose and German are the weak ones.
- With every dense weight at Q4_K (`--requant q4_K`) the aggregate is ~134 t/s at 2048, at a higher quality cost.
- **Nothing from this session or the previous one is committed** (last commit cfc2917). No pushes. `git status`
  shows the modified files; docs/STATUS.md and an ADR (ADR-0004) still need writing (see "To do").

## Measured cost breakdown (current default, 4-token verify launch ~17.6 ms, 1-token step ~10.2 ms)
- Per decode cycle at N=4: verify kernel ~17.6 ms (85%), DFlash2 draft kernel ~2.06 ms (10%), host ~0.6-1 ms.
  Python overhead is negligible (measured: verify + draft calls account for all the wall time).
- Host inputs (PLE n-gram table rows, 10.7 GiB IQ4_NL table read through mmap): 0.05 ms per launch with a warm page
  cache, 0.35-0.5 ms when cold (tests run in a 22G-capped systemd scope evict it). cache_step ~0.15 ms per launch.
- Kernel phases at N=4 (µs per layer): topk+gate_up 144, down 84, hc mixers 72 total (4 phases), gdn_qkvz 57,
  gdn_out 29, gdn_core 25; attention layers ~102; lm_head 0.96 ms per step. **MoE = 51% of the step.**
- Distinct experts per layer by launch size: 1: 8.0, 2: 11.8, 3: 15.4, 4: 19.7.
- MoE phases at N=4 reach only 54-62% of DRAM bandwidth (gate_up ~200 GB/s, down ~175 GB/s); dense projections ~78%,
  lm_head 98%. Host-memory expert misses cost ~1 ms per step (96.5% hit rate at ubatch 2048, 95.4% at 4096).
- Routing weights are flat (mean by rank 0.216 0.160 0.133 0.116 0.104 0.096 0.090 0.086; two weakest ~17% of mass
  in every layer).

## Tested and KEPT (in the working tree)
1. **Load-time requantization** (engine.hip `ae_engine::requant`, hostquant.hpp `quant_q4_k_row/quant_q5_k_row`):
   imatrix-weighted Q4_K/Q5_K, cached in ~/.cache/ampere. **New default (set this session):** Q4_K for lm_head +
   projections, hc mixers and shared expert skipped (`AE_REQUANT_SKIP` defaults to `hc_,shexp` with Q4_K).
   CLI `--requant {auto,off,q5_K,q4_K}` in ampere/native/__main__.py and ampere/cli.py (q4_K/q5_K = every dense
   weight, sets AE_REQUANT_SKIP=""). Quality vs unconverted (prose / code / German KL): default 0.074/0.050/0.090,
   full Q4_K 0.096/0.060/0.105, Q5_K 0.075/0.057/0.079. Noise floor (two exact builds) 0.024/0.017/0.033.
   Per-group sensitivity: lm_head nearly free (KL ~0.008); hc and shexp cost most per byte saved.
2. DFlash2 draft confidence cut (`AE_DF_CONF`, default 0.4): +3.6% aggregate, German +24%.
3. GDN phase restructure (state load after prologue) and split-K hc_down: ~0.5 ms per step.
4. Statistics (cheap, kept for now): "distinct experts per layer by launch tokens" line in cache_print (engine.hip
   cache_step), and `AE_WSTAT=1` routing-weight histogram in the batched path (debug only).

## Tested and THROWN AWAY (do not retry without a new idea)
- Prefetch blocks (AE_PFB>0, code kept, default 0): slower (21.3 vs 18.6 ms), DRAM queueing hurts latency-bound phases.
- QKVZ-barrier state prefetch: cost more than it saved.
- `__builtin_amdgcn_s_prefetch_data`: only partly warms the Infinity Cache; unreliable.
- 4 rows per wave (R=4) in mv8_r for N>1: no change (tried, reverted).
- Token-masked dots in gate_up (skip dot products for tokens not routed to the expert): no change (119.8 vs 121.5 µs).
  **Still in the tree** (mega.hip `AllTok`, `d8_row`, `mv8_t/mv8_r` TM parameter, q8.hpp `D8f::fm`); results are
  identical, so it can stay or be reverted.
- Dynamic expert skipping (top-k reduction): not implemented. The routing weights above are too flat; it would drop real mass.
- ubatch 4096 vs 2048: 4096 costs ~4% decode (batch buffers take 0.9 GiB more VRAM, i.e. fewer cached experts).

## Experiments still in the code (remove before committing, or keep behind env flags)
- `AE_XEXP` bits in mega.hip: 1 = qkvz matvec twice, 2 = ssm_out twice, 4 = gate_up routed rows twice (valid timing
  experiment), 8 = down expert loop twice (**invalid: the compiler deletes the discarded first pass**; needs a side
  effect if reused).
- Backups of pre-session-step sources: scratchpad mega.hip.bak5 / engine.hip.bak5 (before R=4/mask/xexp 4,8).

## Current investigation (unfinished): why the MoE phases are slow
The standalone micro-benchmark `scratchpad/mvb/mvb.hip` copies the gate_up row loop (IQ4_XS, C=32, 40x256 blocks):
- streaming read 21.8 MB cold: 70.5 µs (316 GB/s)
- N=4 R=2 (megakernel's structure): cold 82.7 µs (270 GB/s), warm 77 µs, so latency/compute-bound at N=4
- N=4 pipelined (next pass's raw loads issued before expanding the current one): cold 75.7 µs (294 GB/s), warm 43 µs
- N=1 R=4: cold 29.2 µs (306 GB/s), so N=1 is fine standalone

In the megakernel the same N=4 work takes ~120 µs (+shared expert), so **~30 µs per layer (~1.2 ms per step) is
lost outside the row loop**. Candidate causes, not yet tested:
(a) TLB misses: experts are scattered over an 11 GiB bank (the benchmark reads one contiguous buffer). Test: put 20
    experts at random 1.67 MB slots in a ~10 GiB allocation, with pointer indirection through LDS like `s.ug[u]`;
(b) `route()` top-k + union, done redundantly by every block before any expert load;
(c) the shared-expert matvec as a second pass with its own ramp-up and tail;
(d) tail imbalance and the barrier.
Next: (1) add the scattered-expert and down-loop variants to mvb.hip; the down loop is one expert at a time,
~3.5 µs per expert iteration, so it is likely latency-bound and should gain from loading the next expert's rows while
computing the current one; (2) port whatever wins into mega.hip (gate_up via `mv8_t` pipelining, which needs raw-load
/ expand splits per quant type; `down_t` expert-loop pipelining). Potential: ~1-2 ms per N=4 step (6-11%).

## Other ideas not started (rough value)
- **Expert cache tier over the idle batch buffers** (they take 472 KB per ubatch token, 0.92 GiB at 2048 and 1.84 GiB
  at 4096, and are unused during decode): fill them with copies of hot cold experts (pinned copies stay valid), and
  revert those table entries before every `batch()`. Expected +3% at ubatch 2048, +6% at 4096. Needs care: table
  reverts must land before the region is overwritten, and in-flight copies on `x_cs` must be synced first.
- cache_step on the host: O(n_expert) scans (`victim()`, decay loop) about 0.15 ms per launch; could run while the
  draft kernel runs.
- PLE gather: overlap the anchor token's rows with the draft kernel; parallel row reads.
- Draft kernel 2.06 ms per launch: 4-bit draft weights (blocked: draft kernels require Q8_0R chunks).
- hc mixer phases (~2.9 ms per step at N=4, ~30% of bandwidth): fusion or fewer barriers.

## To do before handing back to the owner
1. Rerun `python3 -m unittest discover tests` (69 passed before this session's changes; not rerun since).
2. Decide whether to keep or revert the mask and XEXP experiment code, then rebuild (`bash scratchpad/qb.sh mega engine`,
   or `./ampere.sh engine-build`).
3. End-to-end check with the owner's exact command (server + web UI, live t/s).
4. Not run yet: `scratchpad/df_long.py` for long-context decode (1k / 3.5k / 7k-token prompts).
5. Write docs/STATUS.md and ADR-0004 (requant default with the quality table above, draft confidence cut, gdn/hc
   changes, negative results, Infinity Cache measurements), tagging claims `[verified 2026-12-21]`.
6. Commit (message ends with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`); never push without asking.

## Tools and scripts (scratchpad = /tmp/claude-1000/-home-rat-Documents-AMPERE/748f8774-62f5-49cc-ab8b-121806e37896/scratchpad, may be wiped)
- `tools/gpu_run.sh <secs> <cmd>`: the only way to run GPU jobs (one at a time, pinned device, RAM-capped scope).
- `df_conf.py [--ubatch N] --out X.json`: the 8-prompt speed test; prints t/s, launch_ms and kernel_ms by N.
- `ovh.py`: per-call wall time split (verify / draft / step).
- `df_test.py` with `AE_TRACE=1 AE_TRACE_NT=1|4`: per-phase megakernel trace.
- `ppl_eval.py --out X.npz` / `--cmp A B`: teacher-forced quality; reference `ppl_off.npz` = unconverted weights.
- `wstat.py`: routing-weight statistics. `mvb/mvb.hip`: the MoE loop micro-benchmark. `qb.sh`: incremental build;
  `AE_CFLAGS=-Rpass-analysis=kernel-resource-usage` prints VGPR and spill counts.
  The decode kernel must stay at 192 VGPRs with no new spills in hot paths.
