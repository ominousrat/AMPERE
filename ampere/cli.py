"""ampere CLI:  python3 -m ampere profile list | profile check <gguf> | plan <gguf> [--backend ..] | run <gguf> ..."""
import argparse, json, os, shlex, subprocess, sys
from ampere.hw.detect import detect, physical_cores
from ampere.splits import resolve_split, model_in_dir
from ampere.profiles.registry import load_profiles, read_gguf_kv, resolve, check, check_experts_per_token
from ampere.planner.plan import make_plan, UserConfig, default_vram_reserve, default_backend, default_run_backend, default_ctx, DEVICES

def pick_backend(kv, hw=None):
    """The backend when --backend is not given: native on an AMD dGPU for the models it runs, else llama.cpp for this GPU."""
    from ampere.native.__main__ import native_supports
    hw = hw or detect()
    b = default_run_backend(hw)
    if b == "native" and not native_supports(kv):
        return default_backend(hw)
    return b

def fit_options(o, prof):
    """Options this model or backend cannot use: changes o where the run can go on without them, returns the notes to print."""
    notes = []
    if o.dflash2 == "auto" and not prof.get("dflash2", {}).get("supported"):
        notes.append("--dflash2 ignored: there is no DFlash2 draft for this model"); o.dflash2 = None; o.dflash2_n_max = 0
    levels = prof.get("thinking", {}).get("reasoning_effort")
    if o.effort == "off" and levels and "off" not in levels:
        o.effort = "low" if "low" in levels else levels[-1]
        notes.append(f"--effort off: this model cannot switch thinking off, using its lowest level, {o.effort!r}")
    if o.backend != "native":
        native_only = {"--wide-verify": o.wide_verify is not None, "--learn": o.learn, "--prompt-ckpts": o.prompt_ckpts is not None, "--requant": o.requant != "auto"}
        ignored = [k for k, v in native_only.items() if v]
        if ignored: notes.append("only in the native engine, ignored: " + ", ".join(ignored))
    elif prof["match"].get("architecture") == "nemochonk":   # its own engine (engine/src/nemo.hip), without these
        if (o.kv_type_k or "f16") != "f16" or (o.kv_type_v or "f16") != "f16":
            notes.append("--kv-type-k/-v ignored: the 8 attention layers keep an f16 KV cache (10 MiB per 1024 tokens)"); o.kv_type_k = o.kv_type_v = None
        if (o.wide_verify or 0) > 16: notes.append(f"--wide-verify {o.wide_verify}: this model's engine verifies at most 16 tokens in one pass, using 16"); o.wide_verify = 16
    return notes

def run_native(o, prof, kv, experts=None):
    """plan/run on the native engine (engine/, no llama.cpp); experts: "6 instead of 8 (lossy)" with --experts-per-token 6"""
    from ampere.native.__main__ import SUPPORTED_ARCH, native_supports, main as native_main
    from ampere.native.draft import DFLASH2_N_MAX
    from ampere.native.engine import LIB, LIBS, ROOT
    arch = kv.get("general.architecture")
    if not native_supports(kv):
        print(f"ampere: the native engine does not run {prof['identity']['display']} ({arch!r}) yet. "
              f"Supported: {', '.join(sorted(SUPPORTED_ARCH))} (qwen4exp 2048-dim / <=256 experts). Leave out --backend native to run it with llama.cpp", file=sys.stderr)
        return 1
    pending = {"--no-mtp": o.no_mtp, "--mtp-depth": o.mtp_depth,
               "--ngram": o.ngram != "auto", "--experts": o.experts != "auto",
               "--no-gpu-mode": o.no_gpu_mode, "--moe-cache-cpu-share": o.moe_cache_cpu_share is not None}
    users = o.users
    if users < 1:
        print("ampere: --users must be >= 1", file=sys.stderr); return 1
    if users > 16:
        print(f"WARNING: the native engine supports at most 16 concurrent users (--users {users} -> 16)"); users = 16
    draft = None
    if o.dflash2:
        from ampere.dflash2 import find_draft, check_draft
        draft = find_draft(prof, o.gguf) if o.dflash2 == "auto" else o.dflash2
        if not draft:
            print("no DFlash2 draft found for this model: run ./ampere.sh dflash2 first", file=sys.stderr); return 1
        bad = check_draft(prof, draft)
        if bad:
            print("DFlash2 draft unusable: " + "; ".join(bad), file=sys.stderr); return 1
    n_max = o.dflash2_n_max or DFLASH2_N_MAX
    if draft and not 1 <= n_max <= 7:
        print(f"WARNING: the native engine drafts at most 7 tokens per step (--dflash2-n-max {n_max} -> 7)"); n_max = min(max(n_max, 1), 7)
    from ampere.vision import choose
    try: mmproj = choose(prof, o.gguf, o.mmproj)
    except ValueError as e: print(f"ampere: {e}", file=sys.stderr); return 1
    img_max = o.image_max_tokens or prof.get("vision", {}).get("image_max_tokens", 1024)
    kv_k = o.kv_type_k or o.kv_type_v; kv_v = o.kv_type_v or o.kv_type_k
    ignored = [k for k, v in pending.items() if v]
    reserve = 2.5 if o.vram_reserve is None else o.vram_reserve
    ctx = o.ctx or 32768
    print(f"profile: {prof['identity']['display']}  engine: native ({os.path.relpath(LIBS.get(arch, LIB), ROOT)})")
    print(f"ctx {ctx}, VRAM reserve {reserve} GiB, listen {o.host}:{o.port}" + (f", {users} users" if users > 1 else "") + (f", effort {o.effort}" if o.effort else "")
          + (f", KV K {kv_k} / V {kv_v}" if kv_k else "") + (f", ubatch {o.ubatch}" if o.ubatch else "") + (f", experts per token {experts}" if experts else "")
          + (f", DFlash2 n_max {n_max}" if draft else "") + (f", temp {o.temp}" if o.temp is not None else "")
          + (f", wide verify {o.wide_verify}" if o.wide_verify is not None else "") + (f", {o.prompt_ckpts} prompt checkpoints" if o.prompt_ckpts is not None else ""))
    if mmproj: print(f"images: {mmproj} (on the CPU, up to {img_max} tokens per image)")
    elif prof.get("vision", {}).get("supported") and o.mmproj == "auto": print("images: off, no vision file (./ampere.sh vision fetches it, 0.9 GB)")
    if ignored:
        print("WARNING: not implemented in the native engine yet, ignored: " + ", ".join(ignored))
    if o.host in ("0.0.0.0", "::"):
        try:
            import socket; sk = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); sk.connect(("10.255.255.255", 1)); lan = sk.getsockname()[0]; sk.close()
            print(f"web UI: http://localhost:{o.port} on this PC, http://{lan}:{o.port} from the local network")
        except OSError: pass
    if o.cmd == "plan":
        return 0
    sys.stdout.flush()
    argv = ["serve", o.gguf, "--ctx", str(ctx), "--vram-reserve", str(reserve), "--host", o.host, "--port", str(o.port)]
    if users > 1: argv += ["--users", str(users)]
    if o.effort: argv += ["--effort", o.effort]
    # the native engine's n-gram drafts are on unless switched off (any llama.cpp ngram mode name means on)
    if o.spec_ngram == "off": argv += ["--spec-ngram", "off"]
    if kv_k: argv += ["--kv-type-k", kv_k, "--kv-type-v", kv_v]
    if o.ubatch: argv += ["--ubatch", str(o.ubatch)]
    if experts: argv += ["--experts-per-token", str(o.experts_per_token)]
    if draft: argv += ["--dflash2", draft, "--dflash2-n-max", str(n_max)]
    if o.requant != "auto": argv += ["--requant", o.requant]
    for flag, v in (("--temp", o.temp), ("--top-k", o.top_k), ("--top-p", o.top_p), ("--presence-penalty", o.presence_penalty)):
        if v is not None: argv += [flag, str(v)]
    if mmproj: argv += ["--mmproj", mmproj, "--image-max-tokens", str(img_max)]
    if o.learn: argv += ["--learn"]
    if o.loop_guard == "off": argv += ["--loop-guard", "off"]
    if o.wide_verify is not None: argv += ["--wide-verify", str(o.wide_verify)]
    if o.prompt_ckpts is not None: argv += ["--prompt-ckpts", str(o.prompt_ckpts)]
    return native_main(argv)

def main():
    if len(sys.argv) > 1 and sys.argv[1] == "quantize":
        from ampere.quantize import main as quantize_main
        return quantize_main(sys.argv[2:])
    a = argparse.ArgumentParser(prog="ampere"); sub = a.add_subparsers(dest="cmd", required=True)
    pl = sub.add_parser("profile"); pl.add_argument("action", choices=["list", "check"]); pl.add_argument("gguf", nargs="?")
    b = sub.add_parser("backend", help="for ampere.sh: the backend `run` picks for this model, and the build script of its native engine"); b.add_argument("gguf")
    for n in ("plan", "run"):
        s = sub.add_parser(n); s.add_argument("gguf"); s.add_argument("--backend", default=None, choices=["native", "vulkan", "cuda", "hip", "cpu"],
                                                       help="native: the ground-up HIP engine, no llama.cpp; vulkan|cuda|hip|cpu: the legacy llama.cpp path. "
                                                            "Default: native on an AMD dGPU for models it runs (Qwen4, NemoChonk), cuda on NVIDIA, vulkan on an APU or other models")
        s.add_argument("--vram-reserve", type=float, default=None, help="GiB; default 2.5, 0.5 on cards up to 8 GiB")
        s.add_argument("--ngram", default="auto", choices=["auto", "vram", "ram", "ssd"],
                       help="where the n-gram table lives: vram (GPU memory), ram (resident), ssd (read from the file on demand); auto = profile default (ssd)")
        s.add_argument("--experts", default="auto", choices=["auto", "vram", "ram", "ssd"],
                       help="where the routed experts live: vram (all on the GPU), ram (-cmoe; dGPU adds the VRAM expert cache), ssd (-cmoe, read "
                            "from the file on demand); auto = vram on an APU, ram on a dGPU")
        s.add_argument("--experts-per-token", type=int, default=None, metavar="N",
                       help="MoE models: run the best N experts per token, 1 to 16 (default: the model's own number, 8 for Qwen4, 10 for "
                            "NemoChonk); fewer = faster, lossy; more = slower, little or no gain in quality")
        s.add_argument("--force-ngram", action="store_true", help="enforce --ngram: vram loads even if the planner says it does not fit, ram faults "
                       "the table in and mlocks it, ssd drops it from the page cache so it is read from disk")
        s.add_argument("--force-experts", action="store_true", help="enforce --experts (same rules as --force-ngram)")
        s.add_argument("--ctx", type=int, default=None, help="default 32768, 16384 on cards up to 8 GiB"); s.add_argument("--no-mtp", action="store_true"); s.add_argument("--effort")
        s.add_argument("--port", type=int, default=8080); s.add_argument("--no-gpu-mode", action="store_true")
        s.add_argument("--host", default="0.0.0.0", help="address to listen on; default 0.0.0.0 = reachable from the local network, 127.0.0.1 = this PC only")
        s.add_argument("--no-unified", action="store_true", help="on an APU: plan as for a dGPU (-cmoe + expert cache) instead of all weights on the iGPU")
        s.add_argument("--mtp-depth", type=int, default=None, help="MTP draft tokens per step (profile default 2; 3 measured slower)")
        s.add_argument("--ubatch", type=int, default=0, help="prompt-processing batch (-ub); profile default 1024; 2048 = faster prompts, smaller expert cache")
        s.add_argument("--requant", default="auto", choices=["auto", "off", "q5_K", "q4_K"],
                       help="native engine: re-quantize dense weights at load (lossy; needs the imatrix): auto = Q4_K lm_head + projections, q4_K = all (fastest), q5_K = all at 5.5 bits, off = exact")
        s.add_argument("--spec-ngram", default=None, choices=["off", "ngram-mod", "ngram-simple", "ngram-map-k"],
                       help="n-gram self-speculation tried before MTP (profile default; helps when output copies the prompt)")
        s.add_argument("--dflash2", nargs="?", const="auto", default=None, metavar="DRAFT_GGUF",
                       help="DFlash2 block drafts instead of MTP (faster on code/math, slower on prose); draft from ./ampere.sh dflash2")
        s.add_argument("--dflash2-n-max", type=int, default=0, help="DFlash2 draft tokens per step (native engine: 1..7, default 7; llama.cpp backends: the profile's default, 4)")
        s.add_argument("--kv-type-k", default=None, choices=["f16", "q8_0", "q4_0"],
                       help="K cache type (-ctk, default q8_0); given alone, it sets V too")
        s.add_argument("--kv-type-v", default=None, choices=["f16", "q8_0", "q4_0"],
                       help="V cache type (-ctv, default q8_0); given alone, it sets K too. Mixed: K q8_0 + V q4_0")
        s.add_argument("--users", type=int, default=1, metavar="N",
                       help="concurrent conversations (llama-server slots, default 1); each gets its own --ctx of KV, so VRAM/RAM for KV grows N-fold")
        s.add_argument("--wide-verify", type=int, default=None, metavar="N",
                       help="native engine: verify n-gram drafts of up to N tokens in one batched pass (default 16; 0 = off). Speeds up code edits / text that copies the prompt")
        s.add_argument("--prompt-ckpts", type=int, default=None, metavar="N",
                       help="native engine: prompt-cache checkpoints per conversation (~63 MiB RAM each, default 4); reuse after edited messages / shared system prompts")
        s.add_argument("--loop-guard", default="on", choices=["on", "off"],
                       help="native engine: when an agent repeats the same reply and gets the same result, add a note to the last message so it "
                            "tries something else (default on)")
        s.add_argument("--mmproj", default="auto", metavar="FILE|auto|off",
                       help="vision file for images in chat messages; auto (default): the one ./ampere.sh vision fetched, if there is one")
        s.add_argument("--image-max-tokens", type=int, default=0, metavar="N",
                       help="scale larger images down to N tokens (default 1024, about 1 megapixel); more = finer detail, slower")
        s.add_argument("--learn", action="store_true",
                       help="native engine: record which experts your prompts use and save them at exit; later starts fill the VRAM expert bank by them")
        s.add_argument("--temp", type=float, default=None, metavar="T",
                       help="default sampling temperature (requests can override it; default: the model's recommendation). 0 = greedy, fastest with drafts")
        s.add_argument("--top-k", type=int, default=None, metavar="K", help="default top-k (requests can override it)")
        s.add_argument("--top-p", type=float, default=None, metavar="P", help="default top-p (requests can override it)")
        s.add_argument("--presence-penalty", type=float, default=None, metavar="P", help="default presence penalty (requests can override it)")
        s.add_argument("--moe-cache-cpu-share", type=float, nargs="?", const=0.5, default=None, metavar="F",
                       help="share of expert-cache misses computed on the CPU, 0..1 (no value: 0.5)")
    o = a.parse_args()
    if o.cmd == "profile" and o.action == "list":
        for i, p in load_profiles().items(): print(f"{i:20s} {p['identity']['tier']:10s} {p['identity']['display']}")
        return 0
    if o.gguf and os.path.isdir(o.gguf): o.gguf = model_in_dir(o.gguf)
    if o.cmd == "backend": kv = read_gguf_kv(o.gguf); print(pick_backend(kv), "build_nemo" if kv.get("general.architecture") == "nemochonk" else "build"); return 0
    if o.cmd != "profile": o.gguf = resolve_split(o.gguf)
    kv = read_gguf_kv(o.gguf); prof = resolve(kv)
    if o.cmd == "profile":
        bad = check(prof, kv); print(f"matched: {prof['identity']['display']} ({prof['identity']['tier']})")
        print("OK: profile assertions match the file" if not bad else "MISMATCH:\n  " + "\n  ".join(bad)); return 1 if bad else 0
    hw = detect()
    if o.backend is None:
        o.backend = pick_backend(kv, hw)
        if default_run_backend(hw) == "native" and o.backend != "native":
            print(f"the native engine does not run {prof['identity']['display']} ({kv.get('general.architecture')}) yet: using llama.cpp ({o.backend})")
    for note in fit_options(o, prof): print("NOTE:", note)
    experts = None   # set if N is not the model's own number
    if o.experts_per_token is not None:
        try: own = check_experts_per_token(kv, o.experts_per_token)
        except ValueError as e: print(f"ampere: {e}", file=sys.stderr); return 1
        if o.experts_per_token != own: experts = f"{o.experts_per_token} instead of {own}" + (" (lossy)" if o.experts_per_token < own else "")
    if o.backend == "native":
        return run_native(o, prof, kv, experts)
    if o.dflash2:
        from ampere.dflash2 import find_draft, check_draft
        if o.dflash2 == "auto":
            o.dflash2 = find_draft(prof, o.gguf)
            if not o.dflash2: print("no DFlash2 draft found for this model: run ./ampere.sh dflash2 first", file=sys.stderr); return 1
        bad = check_draft(prof, o.dflash2)
        if bad: print("DFlash2 draft unusable: " + "; ".join(bad), file=sys.stderr); return 1
    if o.vram_reserve is None: o.vram_reserve = default_vram_reserve(hw)
    o.ctx = o.ctx or default_ctx(hw)
    o.kv_type_k = o.kv_type_k or o.kv_type_v or "q8_0"; o.kv_type_v = o.kv_type_v or o.kv_type_k
    try:
        plan = make_plan(prof, hw, UserConfig(o.vram_reserve, o.ngram, o.ctx, backend=o.backend, threads=min(6, physical_cores()), mtp=not o.no_mtp, reasoning_effort=o.effort, gpu_mode=not o.no_gpu_mode, unified=not o.no_unified,
            mtp_depth=o.mtp_depth or prof.get("mtp", {}).get("depth_default", 2),
            ubatch=o.ubatch, dflash2=o.dflash2, dflash2_n_max=o.dflash2_n_max, spec_ngram=o.spec_ngram or prof.get("spec", {}).get("ngram_default", "off"),
            experts_mode=o.experts, ngram_force=o.force_ngram, experts_force=o.force_experts, users=o.users, kv_type_k=o.kv_type_k, kv_type_v=o.kv_type_v), o.gguf)
    except ValueError as e:
        print(f"ampere: {e}", file=sys.stderr); return 1
    from ampere.vision import choose
    try: mmproj = choose(prof, o.gguf, o.mmproj)
    except ValueError as e: print(f"ampere: {e}", file=sys.stderr); return 1
    if mmproj: plan.flags += ["--mmproj", mmproj, "--no-mmproj-offload", "--image-max-tokens", str(o.image_max_tokens or prof["vision"].get("image_max_tokens", 1024))]
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if o.moe_cache_cpu_share is not None:
        if not 0 <= o.moe_cache_cpu_share <= 1: print("--moe-cache-cpu-share must be 0..1", file=sys.stderr); return 1
        if "--moe-cache-mib" not in plan.flags: print("--moe-cache-cpu-share needs the expert cache, which this plan does not use (unified mode or --experts vram)", file=sys.stderr); return 1
        plan.flags += ["--moe-cache-cpu-share", str(o.moe_cache_cpu_share)]
    if experts and o.experts_per_token < own: plan.env["LLAMA_AMPERE_MOE_EXPERTS"] = str(o.experts_per_token)   # read by our llama.cpp patch (build_moe_ffn)
    elif experts: plan.flags += ["--override-kv", f"{kv['general.architecture']}.expert_used_count=int:{o.experts_per_token}"]   # weights normalized over all N
    cmd = [f"{root}/build/{o.backend}/bin/llama-server"] + plan.flags + (["-dev", DEVICES[o.backend]] if o.backend != "cpu" else []) + ["--host", o.host, "--port", str(o.port), "--reasoning", "off" if o.effort == "off" else "auto"]
    if o.effort and o.effort != "off" and o.effort in prof.get("thinking", {}).get("reasoning_effort", []):
        cmd += ["--chat-template-kwargs", json.dumps({"reasoning_effort": o.effort})]   # server default; requests can still override it
    for flag, v in (("--temp", o.temp), ("--top-k", o.top_k), ("--top-p", o.top_p), ("--presence-penalty", o.presence_penalty)):
        if v is not None: cmd += [flag, str(v)]   # llama-server sampling defaults; requests can still override them
    mode = "  [Unoptimized / Generic Mode]" if prof["identity"]["tier"] == "generic" else ""
    print(f"profile: {prof['identity']['display']}{mode}")
    if plan.unified:
        u = plan.unified
        print(f"gpu: {hw.gpu_name}\nunified memory: {u['need']:.1f} GiB on the iGPU ({u['from_carve']:.1f} carve-out + {u['from_sys']:.1f} GTT of {u['gtt_free']:.1f} free), "
              f"{u['host']:.1f} GiB host-side; RAM left {u['ram_left']:.1f} GiB after reserve + OS   env: {plan.env}")
    elif plan.dense:
        d = plan.dense; n = d["gpu_layers"] + len(d["cpu_layers"])
        print(f"dense model: FFN of {d['gpu_layers']}/{n} layers on the GPU ({d['gpu_gib']:.1f} GiB of weights in VRAM), "
              f"{len(d['cpu_layers'])} in RAM on the CPU ({d['cpu_gib']:.1f} GiB)   env: {plan.env}")
    else: print(f"cache: {plan.cache_mib} MiB   env: {plan.env}")
    pl = plan.placement
    if not plan.dense:
        print(f"placement: n-gram -> {pl['ngram']}{' (forced)' if pl['ngram_force'] else ''}, experts -> {pl['experts']}{' (forced)' if pl['experts_force'] else ''}")
    if experts: print(f"experts per token: {experts}")
    if o.users > 1: print(f"users: {o.users} concurrent conversations, {o.ctx} tokens of context each")
    for w in plan.warnings: print("WARNING:", w)
    print("cmd:", shlex.join(cmd))
    if o.host in ("0.0.0.0", "::"):
        try:
            import socket; sk = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); sk.connect(("10.255.255.255", 1)); lan = sk.getsockname()[0]; sk.close()
            print(f"web UI: http://localhost:{o.port} on this PC, http://{lan}:{o.port} from the local network")
        except OSError: pass
    if plan.pinned_gib: print(f"GPU mode: {plan.pinned_gib:.1f} GiB of cold experts pinned in RAM (GTT {hw.gtt_total_gib:.1f} GiB)")
    if o.cmd == "run":
        if "LLAMA_MOE_CACHE_DUMP" in plan.env: os.makedirs(os.path.dirname(plan.env["LLAMA_MOE_CACHE_DUMP"]), exist_ok=True)
        sys.stdout.flush()
        if os.name == "nt":
            return subprocess.call(cmd, env=dict(os.environ, **plan.env))
        os.execvpe(cmd[0], cmd, dict(os.environ, **plan.env))

if __name__ == "__main__":
    sys.exit(main())
