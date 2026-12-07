# AMPERE — agent entry point

Read these, in order, before doing anything:

1. [AGENT.md](AGENT.md) — the original project brief from the owner. **Source of truth for goals.** Do not edit it.
2. [docs/STATUS.md](docs/STATUS.md) — current phase, what's done, what's next, open questions. **Update it at the end of every work session.**
3. [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — the approved/proposed architecture (Phase 1 output).
4. [docs/research/](docs/research/) — verified facts (hardware, model, ROCm, llama.cpp). Cite these instead of re-deriving.
5. [docs/decisions/](docs/decisions/) — ADRs. One file per decision; never silently reverse one — write a new ADR that supersedes it.

## Working rules

- **Phased execution.** Work only on the current phase in STATUS.md. Stop for owner approval at each phase boundary.
- **Facts over assumptions.** The brief's description of the model was partly wrong vs. the actual GGUF (see `docs/research/model-qwen4-35b-a3b.md`). Always check the real file metadata (`tools/gguf_dump.py`) before relying on an architectural claim.
- **Mark uncertainty.** In docs, tag claims as `[verified <date>]`, `[from source: <url>]`, or `[unverified]`.
- **Do not hand-write GEMM kernels** in Phase 1–2 (owner constraint). Compute goes through ggml (HIP first, Vulkan fallback; CUDA on NVIDIA).
- **Model files** live in `/home/rat/models` (~33 GiB, read-only for us). Never modify or move them.
- **Desktop safety.** The RX 9060 XT drives all three monitors. Any test that fills VRAM must honor the VRAM reserve (default 2.5 GiB; the planner uses 0.5 GiB on cards up to 8 GiB, e.g. the NVIDIA test laptop).
- **Hardware isolation.** ROCm also enumerates the iGPU (gfx1036). Always run with `HIP_VISIBLE_DEVICES`/`ROCR_VISIBLE_DEVICES` pinned to the 9060 XT.

## Layout

```
AGENT.md                 owner brief (do not edit)
CLAUDE.md / AGENTS.md    this file (AGENTS.md is a pointer for non-Claude agents)
docs/STATUS.md           living progress log + next steps
docs/ARCHITECTURE.md     architecture proposal / spec
docs/research/           hardware, model, ROCm, llama.cpp findings
docs/decisions/          ADR-NNNN-*.md
ampere.sh                single entry point (deps, llama.cpp fetch + patch sync, build, run, test, bench)
tools/                   standalone helper scripts (gguf_dump.py, ...)
```

## Upstream etiquette
`third_party/llama.cpp` is pinned (not committed; `./ampere.sh` recreates it from the pin + patches); our changes live in `patches/` — after editing llama.cpp run `./ampere.sh save` (or any `./ampere.sh build/run`, which syncs both ways) and commit the patch (a fork is exempt from upstream's AGENTS.md, but do NOT open upstream PRs/issues/comments or push anything without the owner's explicit confirmation, and never batch-submit).
