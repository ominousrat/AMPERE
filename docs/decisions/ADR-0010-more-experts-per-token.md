# ADR-0010: `--experts-per-token` above the model's own number, up to 16

- **Date:** 2026-12-22
- **Status:** accepted, run on the GPU. Supersedes the part of [ADR-0009](ADR-0009-experts-per-token.md) that refuses more experts than the model was trained with;
  everything else there stays.
- **Scope:** `ampere run|plan`, `engine/src` (`mega.hpp`, `mega.hip`, `mega8.hip`, `engine.hip`). Owner request: "make sure i can select more than the default".

## Decision

`--experts-per-token N` takes 1 to 16 on both engines (never more than the experts a layer has). The default stays the model's own number.

- **N above the model's own number:** the weights are normalized over all N, the usual way. This is what ADR-0009 measured as 10/10, 12/12 and 16/16.
- **N below it:** unchanged, the kept experts keep their weights from the full model.
- **Why 16:** the routing already ranks up to 16, and 16 is worse than 12 in every test, so a larger limit has no use.

## Measured on the native engine `[verified 2026-12-22]`

Same set-up as in ADR-0009 (HQ3 experts, reserve 1.3 GiB, ubatch 4096, DFlash2 with 7 drafts). Perplexity against the 8-expert run, 42 windows, +- one standard
error. Speed against the mean of two 8-expert runs (first and last).

| Experts | Perplexity: English / German / code / all | Answers t/s (fixed text) | Prompt t/s |
|---|---|---:|---:|
| 8 (two runs) | | 150.0, 152.4 | 1,863, 1,920 |
| 10 | -2.3 / -5.7 / -0.9 / **-3.0% +- 0.6** | 143.1 (-5%) | 1,822 (-4%) |
| 12 | -2.0 / -6.2 / -0.5 / **-2.9% +- 0.8** | 135.1 (-11%) | 1,740 (-8%) |
| 16 | +2.2 / -4.9 / +1.5 / **-0.4% +- 1.0** | 121.2 (-20%) | 1,587 (-16%) |

- Agrees with llama.cpp (-2.9 / -3.6 / -1.9%). The gain is mostly German. 10 gets all of it at half the cost of 12. On questions only 10 was (just) beyond chance (ADR-0009).
- The prompt buffers grow by 57 KB per token of `--ubatch` with 12 experts: 0.22 GiB at 4096, taken from the expert bank.

## Implementation

- `MAXK = 16` sizes the routing tables, `Inputs::ids` has a stride of `MAXK`.
- **Shared memory (LDS):** the tables moved behind the staged inputs in the union, where only the expert step uses them. `decode` uses 28,256 bytes (was 29,712),
  `decode8` 29,040 (was 31,088). Registers and spills practically unchanged.
- **Down step:** the inputs of `XSL = 9` slots per token (8 routed, 1 shared) fit at once. More are done in groups, one after the other, summed in the same registers.
  Up to 8 experts it is one group, as before.
- `AE_MOE_BUDGET` is raised to N if it is lower, so the first token keeps all its experts.
- **llama.cpp:** `--override-kv <arch>.expert_used_count=int:N` for more, the patch's `LLAMA_AMPERE_MOE_EXPERTS` for fewer.

## Checks `[verified 2026-12-22]`

- New `engine/test/moe_test.hip`: the whole expert step, copied from the engine's sources. N experts at once must equal the best 8 plus the other N - 8.
  120 cases pass on the GPU, 104 on the emulator. `route_test` now goes to 16 experts: 800 cases pass on both. Emulator suite: 47 of 47 parts. Unit tests: 108 of 108.
- 8 experts: the engine gives the same bits as the library before the change, 166 rows of logits over every path; on the emulator the old and new kernels agree as well.
- A planted index error is found. A missing barrier between two groups is **not** found by the emulator (its threads wait for each other there anyway); the barrier was
  checked by reading and in the compiled code.
- The owner's command with 12 experts (ctx 131072) runs. Nothing in the kernel log.
- Not measured: NemoChonk with more than 10.
