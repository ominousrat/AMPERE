"""Memory planner: profile + hardware + user config -> llama-server flags/env + warnings."""
import glob, os, re, struct
from dataclasses import dataclass, field

PROFILES_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "profiles")

@dataclass
class UserConfig:
    vram_reserve_gib: float = 2.5
    ngram_mode: str = "ssd"          # ssd | ram
    ctx: int = 32768
    kv_type: str = "q8_0"
    mtp: bool = True
    mtp_depth: int = 2
    ubatch: int = 0                  # -ub; 0 = the profile's default. Bigger = faster prompt processing, more VRAM for compute
    spec_ngram: str = "off"          # off | ngram-mod | ngram-simple | ngram-map-k: n-gram self-speculation, tried before MTP/DFlash2 each step
    dflash2: str | None = None       # path of a DFlash2 draft GGUF: block-draft speculation instead of MTP (profile [dflash2])
    dflash2_n_max: int = 0           # draft tokens per step; 0 = the profile's default
    backend: str = "vulkan"          # vulkan | cuda | hip | cpu   (Phase 2 baseline: vulkan decodes faster, hip prefills faster)
    threads: int = 6
    reasoning_effort: str | None = None
    gpu_mode: bool = True            # Vulkan: GPU-resident expert cache (patch 0002), cold experts read from pinned RAM over PCIe
    unified: bool = True             # APU (hw.unified): every weight on the iGPU, no -cmoe/expert cache; False = the dGPU plan
    state_dir: str = "~/.cache/ampere"

@dataclass
class EnginePlan:
    flags: list[str] = field(default_factory=list); env: dict[str, str] = field(default_factory=dict)
    cache_mib: int = 0; warnings: list[str] = field(default_factory=list); pinned_gib: float = 0.0
    unified: dict | None = None      # unified-memory budget (GiB), set only on an APU

DEVICES = {"cuda": "CUDA0", "hip": "ROCm0", "vulkan": "Vulkan0"}
KV_BYTES = {"f16": 2.0, "q8_0": 1.0625, "q4_0": 0.5625}

def kv_gib(profile, ctx, kv_type):
    """KV of the main context. The profile gives the cached elements per token over all attention layers (qwen4exp, measured
    2026-12-05: 10 layers x (1024 compressed K/V + 256 indexer) = 12800; llama-server logged 340 + 85 MiB at 32k, q8_0).
    Without that, the old conservative estimate (10 layers x 2 x 2 heads x 256, no compression credit)."""
    per_tok = profile.get("memory", {}).get("kv_elems_per_token", 10 * 2 * 2 * 256)
    return per_tok * ctx * KV_BYTES[kv_type] / 2**30

def dflash2_gib(profile, draft_path):
    """DFlash2 draft: its weights (file size) + KV, compute, the target feature buffer and the capture outputs (profile ctx_gib)."""
    return os.path.getsize(draft_path) / 2**30 + profile.get("dflash2", {}).get("ctx_gib", 0.25)

def mtp_gib(profile, ctx):
    """MTP draft context: compute + hidden-state buffers, plus its own KV (f16) for the MTP layer."""
    mem = profile.get("memory", {})
    return mem.get("mtp_ctx_gib", 0.0) + mem.get("mtp_kv_elems_per_token", 0) * ctx * 2 / 2**30

SPEC_NGRAM = ("ngram-mod", "ngram-simple", "ngram-map-k")
GTT_MARGIN_GIB = 2.5     # GTT also holds the desktop, staging buffers and evicted VRAM; 15.2 - 11.2 GiB ran stable, 15.2 - 0.0x crashed
RAM_MARGIN_GIB = 6.0     # pinned experts are locked RAM; keep this much for the OS, page cache of the n-gram table and the desktop
PINNED_PROVEN_GIB = 11.2 # largest pinned set measured stable (UD-Q4_K_M, 2026-12-05); spares above the default stay below it
SPARE_DEFAULT = 6        # GPU mode: free pinned cold entries per layer (engine default; the profile can raise it)

def model_shards(model_path):
    """All split files of a model, given any of them (or the single file)."""
    m = re.match(r"(.*)-\d{5}-of-(\d{5})\.gguf$", model_path)
    if not m: return [model_path]
    shards = sorted(glob.glob(glob.escape(m.group(1)) + "-?????-of-" + m.group(2) + ".gguf"))
    return shards or [model_path]

def gguf_sizes(model_path, ngram_tensor="per_layer_token_embd.weight"):
    """Byte sizes from the GGUF headers (tensor offsets, so no quant-type table is needed), None if the files can't be read:
    trunk_experts (blk.i.ffn_*_exps, i < block_count - nextn layers), all_experts, ngram (the n-gram table, streamed from disk),
    token_embd (host-resident), total, n_trunk (layers), n_expert."""
    T = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}
    n_block, n_nextn, n_expert, sizes = None, 0, 0, []
    try:
        for path in model_shards(model_path):
            with open(path, "rb") as f:
                rd = lambda fmt: struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]
                rs = lambda: f.read(rd("Q")).decode("utf-8", "replace")
                def rv(t):
                    if t in T: return rd(T[t])
                    if t == 8: return rs()
                    et, n = rd("I"), rd("Q"); return [rv(et) for _ in range(n)]
                if f.read(4) != b"GGUF": return None
                rd("I"); nt, nk = rd("Q"), rd("Q"); align = 32
                for _ in range(nk):
                    k = rs(); v = rv(rd("I"))
                    if k == "general.alignment": align = v
                    elif k.endswith(".block_count"): n_block = v
                    elif k.endswith(".nextn_predict_layers"): n_nextn = v
                    elif k.endswith(".expert_count"): n_expert = v
                tensors = []
                for _ in range(nt):
                    name = rs(); nd = rd("I"); [rd("Q") for _ in range(nd)]; rd("I"); tensors.append((rd("Q"), name))
                data = -(-f.tell() // align) * align
                end = os.path.getsize(path) - data
                tensors.sort()
                for i, (off, name) in enumerate(tensors):
                    sizes.append((name, (tensors[i + 1][0] if i + 1 < len(tensors) else end) - off))
    except (OSError, struct.error, UnicodeDecodeError):
        return None
    if n_block is None: return None
    r = dict(trunk_experts=0, all_experts=0, ngram=0, token_embd=0, total=0, n_trunk=n_block - n_nextn, n_expert=n_expert)
    for name, size in sizes:
        r["total"] += size
        m = re.match(r"blk\.(\d+)\.ffn_\w+_exps\.weight$", name)
        if m:
            r["all_experts"] += size
            if int(m.group(1)) < r["n_trunk"]: r["trunk_experts"] += size
        elif name == ngram_tensor: r["ngram"] += size
        elif name == "token_embd.weight": r["token_embd"] += size
    return r

def routed_experts_gib_from_gguf(model_path):
    """Trunk routed experts in GiB (see gguf_sizes), None if unknown."""
    g = gguf_sizes(model_path)
    return g["trunk_experts"] / 2**30 if g and g["trunk_experts"] else None

def dense_vram_gib(profile, sizes):
    """Weights that stay in VRAM with -cmoe: everything but the routed experts (all layers, MTP included), the n-gram table and
    token_embd (host). Matches the 'Vulkan0 model buffer size' log line (IQ4_XS: 2052 vs 2054 MiB). Else the profile's value."""
    if sizes: return (sizes["total"] - sizes["all_experts"] - sizes["ngram"] - sizes["token_embd"]) / 2**30
    return profile.get("memory", {}).get("hot_dense_gib", 0.0)

def gpu_mode_pinned_gib(profile, cache_mib, experts_gib=None, spare=SPARE_DEFAULT, sizes=None):
    """Pinned host memory of GPU mode: the routed experts of the trunk that are not in the VRAM bank, plus `spare` free entries per layer.
    experts_gib: measured from the model file; else the profile's value (its reference quant)."""
    if experts_gib is None: experts_gib = profile.get("memory", {}).get("routed_experts_gib", 0.0)
    n_layers = sizes["n_trunk"] if sizes else profile.get("layers", {}).get("count", 40)
    n_expert = (sizes or {}).get("n_expert") or profile.get("moe", {}).get("experts", 256)
    return max(0.0, experts_gib - cache_mib / 1024) + spare * n_layers * experts_gib / (n_layers * n_expert)

def state_file(state_dir, profile, model_path):
    """The learned hot set of one model file (quants differ in which experts fit the bank)."""
    stem = re.sub(r"(-\d{5}-of-\d{5})?\.gguf$", "", os.path.basename(model_path))
    return os.path.join(os.path.expanduser(state_dir), f"{profile['identity']['id']}-{stem}-hot.bin")

def small_card(hw):
    """A dGPU with at most 8 GiB (the NVIDIA laptop): smaller reserve, context and ubatch. Never an APU, whose 'VRAM' is only
    the BIOS carve-out (often 0.5 GiB) and says nothing about the memory the iGPU can use."""
    return not hw.unified and 0 < hw.vram_total_gib <= 8.5

def default_backend(hw):
    """The one place that picks the build for the detected GPU (cli, bench, quantize and ampere.sh all use it)."""
    return "cuda" if hw.vendor == "nvidia" else "vulkan"

def default_vram_reserve(hw):
    """VRAM left free on top of what is in use now: 2.5 GiB, but 0.5 on cards up to 8 GiB (2.5 would leave no expert cache)."""
    return 0.5 if small_card(hw) else 2.5

CUDA_EXTRA_GIB = 0.5     # CUDA context + temporary buffers outside ggml's logged ones (RTX 3050: OOM on a long prompt without it)

def default_ubatch(profile, hw):
    """The profile's -ub, at most 512 on cards up to 8 GiB (the bigger compute buffers don't fit)."""
    ub = profile.get("prefill", {}).get("ubatch_default", 512)
    return min(ub, 512) if small_card(hw) else ub

def default_ctx(hw):
    return 16384 if small_card(hw) else 32768

UNIFIED_OS_GIB = 4.0     # APU: system RAM kept for the OS, the server process and the page cache of the n-gram table

def gpu_weights_gib(profile, sizes):
    """Weights on the GPU without -cmoe: all of them (routed experts of every layer, MTP included) but the n-gram table and
    token_embd, which llama.cpp keeps on the host. Else the profile's dense set + trunk experts + one more layer's (MTP)."""
    if sizes: return (sizes["total"] - sizes["ngram"] - sizes["token_embd"]) / 2**30
    mem, n = profile.get("memory", {}), profile.get("layers", {}).get("count", 40)
    return mem.get("hot_dense_gib", 0.0) + mem.get("routed_experts_gib", 0.0) * (n + 1) / n

def unified_budget(hw, gpu_need, host_need, reserve):
    """Where the iGPU's allocations come from, counting each byte of RAM once.
    The carve-out (vram_*) is firmware-reserved and not in MemTotal; GTT is a cap on how much of MemTotal the GPU may map, not
    extra memory. So: carve-out first, the rest from GTT, and that rest plus the host-side weights, the reserve (desktop growth)
    and UNIFIED_OS_GIB must fit in MemAvailable (which already excludes the GTT in use now)."""
    carve_free = max(0.0, hw.vram_total_gib - hw.vram_used_gib)
    gtt_free = max(0.0, hw.gtt_total_gib - hw.gtt_used_gib)
    from_carve = min(gpu_need, carve_free); from_sys = gpu_need - from_carve
    ram_left = hw.ram_avail_gib - host_need - reserve - UNIFIED_OS_GIB - from_sys
    return dict(need=round(gpu_need, 2), host=round(host_need, 2), carve_free=round(carve_free, 2), from_carve=round(from_carve, 2),
                from_sys=round(from_sys, 2), gtt_free=round(gtt_free, 2), gtt_left=round(gtt_free - from_sys, 2), ram_left=round(ram_left, 2))

def plan_unified(profile, hw, cfg, sizes, p):
    """APU: every weight in GPU-visible memory (-ngl 99, no -cmoe, no expert cache, no GPU-mode pinning)."""
    mem = profile.get("memory", {})
    ub = cfg.ubatch or default_ubatch(profile, hw)
    ub_extra = profile.get("prefill", {}).get("ubatch_extra_gib", {}).get(str(ub), 0.0 if ub <= 512 else 0.8 * ub / 2048)
    spec = dflash2_gib(profile, cfg.dflash2) if cfg.dflash2 else mtp_gib(profile, cfg.ctx) if cfg.mtp else 0.0
    need = gpu_weights_gib(profile, sizes) + kv_gib(profile, cfg.ctx, cfg.kv_type) + mem.get("overhead_gib", 0.7) + ub_extra + spec
    host = (sizes["token_embd"] / 2**30 if sizes else 0.0) + (10.8 if cfg.ngram_mode == "ram" else 0.0)
    b = p.unified = unified_budget(hw, need, host, cfg.vram_reserve_gib)
    if b["gtt_left"] < 0:
        p.warnings.append(f"unified memory: {b['from_sys']:.1f} GiB must come from GTT but only {b['gtt_free']:.1f} GiB is free "
                          f"(carve-out free {b['carve_free']:.1f} GiB); raise the GTT limit (amdgpu.gttsize / ttm.pages_limit) or the BIOS carve-out, or reduce context")
    if b["ram_left"] < 0:
        p.warnings.append(f"unified memory: weights + KV need {need:.1f} GiB ({b['from_sys']:.1f} from system RAM) and leave "
                          f"{b['ram_left']:.1f} GiB of RAM after the {cfg.vram_reserve_gib} GiB reserve and {UNIFIED_OS_GIB} GiB for the OS; reduce context or close apps")

def make_plan(profile, hw, cfg: UserConfig, model_path: str) -> EnginePlan:
    p = EnginePlan(); mem = profile.get("memory", {})
    sizes = gguf_sizes(model_path, profile.get("ngram", {}).get("tensor", "per_layer_token_embd.weight"))
    unified = hw.unified and cfg.unified and cfg.backend != "cpu"
    if unified: plan_unified(profile, hw, cfg, sizes, p)
    elif cfg.backend != "cpu":
        # VRAM: what the desktop uses now + the reserve stay free; the rest minus weights, KV, compute and MTP is the expert bank
        dense = dense_vram_gib(profile, sizes); kv = kv_gib(profile, cfg.ctx, cfg.kv_type)
        ub = cfg.ubatch or default_ubatch(profile, hw)
        ub_extra = profile.get("prefill", {}).get("ubatch_extra_gib", {}).get(str(ub), 0.0 if ub <= 512 else 0.8 * ub / 2048)
        spec = dflash2_gib(profile, cfg.dflash2) if cfg.dflash2 else mtp_gib(profile, cfg.ctx) if cfg.mtp else 0.0
        other = mem.get("overhead_gib", 0.7) + ub_extra + spec + (CUDA_EXTRA_GIB if cfg.backend == "cuda" else 0.0)
        budget = hw.vram_total_gib - hw.vram_used_gib - cfg.vram_reserve_gib - dense - kv - other
        p.cache_mib = max(0, int(budget * 1024) // 256 * 256)
        if budget < 0: p.warnings.append(f"VRAM too small for dense set + KV at ctx={cfg.ctx}; reduce context")
        if hw.vram_used_gib > 3.0: p.warnings.append(f"other processes use {hw.vram_used_gib:.1f} GiB of VRAM: the expert cache is smaller (start AMPERE before heavy GPU apps)")
    # -np 1: one local user; the recurrent state of 4 slots costs ~200 MiB of VRAM that the expert cache can use
    ub = cfg.ubatch or default_ubatch(profile, hw)
    f = ["-m", model_path, "-np", "1", "-t", str(cfg.threads), "-c", str(cfg.ctx), "-b", str(max(2048, ub)), "-ub", str(ub), "-fa", "on", "-ctk", cfg.kv_type, "-ctv", cfg.kv_type, "--load-mode", "mmap"]
    f += ["--lazy-mode", "on" if cfg.ngram_mode == "ssd" else "off"]
    if cfg.ngram_mode == "ram":
        ngram_gib = 10.8
        if hw.ram_avail_gib - ngram_gib < 3: p.warnings.append(f"n-gram RAM mode leaves only {hw.ram_avail_gib - ngram_gib:.1f} GiB free RAM; use ssd")
        if hw.memlock_kib is not None and hw.memlock_kib < ngram_gib * 2**20: p.warnings.append("memlock limit too low for mlock; run without mmap+mlock or raise limits (re-login needed)")
        f[f.index("mmap")] = "mmap+mlock" if hw.memlock_kib is None else "mmap"
    if cfg.backend == "cpu": f += ["-ngl", "0"]
    else:
        f += ["-ngl", "99"] if unified else ["-ngl", "99", "-cmoe"] + (["--moe-cache-mib", str(p.cache_mib)] if p.cache_mib else [])
        if cfg.backend == "cuda": p.env["CUDA_VISIBLE_DEVICES"] = "0"
        else: p.env.update(HIP_VISIBLE_DEVICES="0", ROCR_VISIBLE_DEVICES="0", ROCBLAS_USE_HIPBLASLT="1" if hw.hipblaslt_tables else "0")
    if cfg.backend == "vulkan" and cfg.gpu_mode and p.cache_mib and mem.get("routed_experts_gib") and not unified:
        spare = profile.get("moe_cache", {}).get("spare", SPARE_DEFAULT)
        exp_gib = sizes["trunk_experts"] / 2**30 if sizes and sizes["trunk_experts"] else None
        pinned = gpu_mode_pinned_gib(profile, p.cache_mib, exp_gib, spare, sizes)
        if spare > SPARE_DEFAULT and pinned > PINNED_PROVEN_GIB:   # extra spares only inside the GTT use measured stable
            spare = SPARE_DEFAULT; pinned = gpu_mode_pinned_gib(profile, p.cache_mib, exp_gib, spare, sizes)
        why = None
        if hw.gtt_total_gib and pinned > hw.gtt_total_gib - GTT_MARGIN_GIB:
            why = f"{pinned:.1f} GiB of pinned experts exceed GTT {hw.gtt_total_gib:.1f} GiB - {GTT_MARGIN_GIB} margin (device-lost risk)"
        elif hw.ram_total_gib - pinned < RAM_MARGIN_GIB:
            why = f"{pinned:.1f} GiB of pinned experts leave less than {RAM_MARGIN_GIB} GiB of RAM"
        if why:
            p.warnings.append("GPU mode disabled: " + why + "; using the dynamic cache")
        else:
            state = state_file(cfg.state_dir, profile, model_path)
            seed = os.path.join(PROFILES_DIR, profile["identity"]["id"], "hot_seed.bin")
            p.env.update(LLAMA_MOE_CACHE_GPU="1", LLAMA_MOE_CACHE_DUMP=state, LLAMA_MOE_CACHE_SPARE=str(spare))
            load = state if os.path.exists(state) else seed if os.path.exists(seed) else None
            if load: p.env["LLAMA_MOE_CACHE_LOAD"] = load
            p.pinned_gib = pinned
    if cfg.dflash2:
        d2 = profile.get("dflash2", {})
        if not d2.get("supported"): raise ValueError(f"profile {profile['identity']['id']} has no DFlash2 draft")
        n_max = cfg.dflash2_n_max or d2.get("n_max_default", 4)
        if not 1 <= n_max <= 7: raise ValueError("DFlash2 n_max must be 1..7 (block size 8)")
        f += ["-md", cfg.dflash2, "--spec-type", "draft-dflash2", "--spec-draft-n-max", str(n_max),
              "--spec-draft-n-ubatch", str(d2.get("n_ubatch", 128))]
        if cfg.backend != "cpu": f += ["-ngld", "99", "-devd", DEVICES[cfg.backend]]
    elif cfg.mtp:
        mtp = profile.get("mtp", {})
        if "P5" in mtp.get("requires_patch", []):
            p.warnings.append("MTP requested but disabled: upstream draft-mtp aborts on qwen4exp (#30860); needs patch P5")
        elif mtp.get("supported"):
            if not 1 <= cfg.mtp_depth <= mtp.get("depth_max", cfg.mtp_depth):
                raise ValueError(f"MTP depth must be 1..{mtp.get('depth_max')} for this profile")
            f += ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(cfg.mtp_depth)]
            if mtp.get("draft_vocab") and cfg.backend != "cpu": p.env["LLAMA_MTP_DRAFT_VOCAB"] = str(mtp["draft_vocab"])
    if cfg.spec_ngram != "off":
        if cfg.spec_ngram not in SPEC_NGRAM: raise ValueError(f"spec n-gram must be one of off, {', '.join(SPEC_NGRAM)}")
        f += ["--spec-type", cfg.spec_ngram]   # upstream tries n-gram drafters first and falls back to MTP when none matches
    if cfg.reasoning_effort:
        allowed = profile.get("thinking", {}).get("reasoning_effort")
        if allowed is None: p.warnings.append("profile has no reasoning_effort control; ignored")
        elif cfg.reasoning_effort not in allowed: raise ValueError(f"reasoning_effort must be one of {allowed} (no 'medium')")
    p.flags = f
    return p
