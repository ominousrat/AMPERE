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
    spec_ngram: str = "off"          # off | ngram-mod | ngram-simple | ngram-map-k: n-gram self-speculation, tried before MTP each step
    backend: str = "vulkan"          # vulkan | hip | cpu   (Phase 2 baseline: vulkan decodes faster, hip prefills faster)
    threads: int = 6
    reasoning_effort: str | None = None
    gpu_mode: bool = True            # Vulkan: GPU-resident expert cache (patch 0002), cold experts read from pinned RAM over PCIe
    state_dir: str = "~/.cache/ampere"

@dataclass
class EnginePlan:
    flags: list[str] = field(default_factory=list); env: dict[str, str] = field(default_factory=dict)
    cache_mib: int = 0; warnings: list[str] = field(default_factory=list); pinned_gib: float = 0.0

KV_BYTES = {"f16": 2.0, "q8_0": 1.0625, "q4_0": 0.5625}

def kv_gib(profile, ctx, kv_type):
    """KV for the profile's attention layers only (DeltaNet layers have fixed state, ~small). ESTIMATE:
    10 layers x 2 (K,V) x 2 kv_heads x 256 dim; compression ratio 4 is not credited, so this is conservative."""
    return 10 * 2 * 2 * 256 * ctx * KV_BYTES[kv_type] / 2**30 + 0.15

SPEC_NGRAM = ("ngram-mod", "ngram-simple", "ngram-map-k")
GTT_MARGIN_GIB = 2.5     # GTT also holds the desktop, staging buffers and evicted VRAM; 15.2 - 11.2 GiB ran stable, 15.2 - 0.0x crashed
RAM_MARGIN_GIB = 6.0     # pinned experts are locked RAM; keep this much for the OS, page cache of the n-gram table and the desktop
EXPERT_SPARE_GIB = 0.45  # GPU mode: 6 spare cold entries per layer

def model_shards(model_path):
    """All split files of a model, given any of them (or the single file)."""
    m = re.match(r"(.*)-\d{5}-of-(\d{5})\.gguf$", model_path)
    if not m: return [model_path]
    shards = sorted(glob.glob(glob.escape(m.group(1)) + "-?????-of-" + m.group(2) + ".gguf"))
    return shards or [model_path]

def routed_experts_gib_from_gguf(model_path):
    """Bytes of the trunk routed experts (blk.i.ffn_*_exps for i < block_count - nextn layers), read from the GGUF headers.
    None if the files can't be read. Sizes come from the tensor offsets, so no quant-type table is needed."""
    T = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}
    total, n_block, n_nextn, exps = 0, None, 0, []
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
                tensors = []
                for _ in range(nt):
                    name = rs(); nd = rd("I"); [rd("Q") for _ in range(nd)]; rd("I"); tensors.append((rd("Q"), name))
                data = -(-f.tell() // align) * align
                end = os.path.getsize(path) - data
                tensors.sort()
                for i, (off, name) in enumerate(tensors):
                    exps.append((name, (tensors[i + 1][0] if i + 1 < len(tensors) else end) - off))
    except (OSError, struct.error, UnicodeDecodeError):
        return None
    if n_block is None: return None
    n_trunk = n_block - n_nextn
    for name, size in exps:
        m = re.match(r"blk\.(\d+)\.ffn_\w+_exps\.weight$", name)
        if m and int(m.group(1)) < n_trunk: total += size
    return total / 2**30 if total else None

def gpu_mode_pinned_gib(profile, cache_mib, experts_gib=None):
    """Pinned host memory of GPU mode: the routed experts of the trunk that are not in the VRAM bank, plus spares.
    experts_gib: measured from the model file; else the profile's value (its reference quant)."""
    if experts_gib is None: experts_gib = profile.get("memory", {}).get("routed_experts_gib", 0.0)
    return max(0.0, experts_gib - cache_mib / 1024) + EXPERT_SPARE_GIB

def state_file(state_dir, profile, model_path):
    """The learned hot set of one model file (quants differ in which experts fit the bank)."""
    stem = re.sub(r"(-\d{5}-of-\d{5})?\.gguf$", "", os.path.basename(model_path))
    return os.path.join(os.path.expanduser(state_dir), f"{profile['identity']['id']}-{stem}-hot.bin")

def make_plan(profile, hw, cfg: UserConfig, model_path: str) -> EnginePlan:
    p = EnginePlan(); mem = profile.get("memory", {})
    if cfg.backend != "cpu":
        dense = mem.get("hot_dense_gib", 0.0); kv = kv_gib(profile, cfg.ctx, cfg.kv_type)
        compute = 0.7 + (mem.get("mtp_ctx_gib", 0.0) if cfg.mtp else 0.0)
        budget = hw.vram_total_gib - cfg.vram_reserve_gib - dense - kv - compute
        p.cache_mib = max(0, int(budget * 1024) // 256 * 256)
        if budget < 0: p.warnings.append(f"VRAM too small for dense set + KV at ctx={cfg.ctx}; reduce context")
        if hw.vram_used_gib > 1.5: p.warnings.append(f"GPU already has {hw.vram_used_gib:.1f} GiB in use by other processes; cache sized from total, not free")
    # -np 1: one local user; the recurrent state of 4 slots costs ~200 MiB of VRAM that the expert cache can use
    f = ["-m", model_path, "-np", "1", "-t", str(cfg.threads), "-c", str(cfg.ctx), "-fa", "on", "-ctk", cfg.kv_type, "-ctv", cfg.kv_type, "--load-mode", "mmap"]
    f += ["--lazy-mode", "on" if cfg.ngram_mode == "ssd" else "off"]
    if cfg.ngram_mode == "ram":
        ngram_gib = 10.8
        if hw.ram_avail_gib - ngram_gib < 3: p.warnings.append(f"n-gram RAM mode leaves only {hw.ram_avail_gib - ngram_gib:.1f} GiB free RAM; use ssd")
        if hw.memlock_kib is not None and hw.memlock_kib < ngram_gib * 2**20: p.warnings.append("memlock limit too low for mlock; run without mmap+mlock or raise limits (re-login needed)")
        f[f.index("mmap")] = "mmap+mlock" if hw.memlock_kib is None else "mmap"
    if cfg.backend == "cpu": f += ["-ngl", "0"]
    else:
        f += ["-ngl", "99", "-cmoe"] + (["--moe-cache-mib", str(p.cache_mib)] if p.cache_mib else [])
        p.env.update(HIP_VISIBLE_DEVICES="0", ROCR_VISIBLE_DEVICES="0", ROCBLAS_USE_HIPBLASLT="1" if hw.hipblaslt_tables else "0")
    if cfg.backend == "vulkan" and cfg.gpu_mode and p.cache_mib and mem.get("routed_experts_gib"):
        pinned = gpu_mode_pinned_gib(profile, p.cache_mib, routed_experts_gib_from_gguf(model_path))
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
            p.env.update(LLAMA_MOE_CACHE_GPU="1", LLAMA_MOE_CACHE_DUMP=state)
            load = state if os.path.exists(state) else seed if os.path.exists(seed) else None
            if load: p.env["LLAMA_MOE_CACHE_LOAD"] = load
            p.pinned_gib = pinned
    if cfg.mtp:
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
