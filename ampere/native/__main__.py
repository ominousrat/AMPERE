"""python3 -m ampere.native serve MODEL.gguf [options]   OpenAI-compatible server on the native engine
   python3 -m ampere.native chat  MODEL.gguf "prompt"     one chat turn on the terminal (streams)"""
import argparse, glob, json, os, sys

from ampere.native.draft import DFLASH2_N_MAX
from ampere.native.engine import ROOT
from ampere.splits import resolve_split, model_in_dir

SUPPORTED_ARCH = {"qwen4exp", "nemochonk"}


def native_supports(kv):
    """Whether the native HIP engine can run this model.
    libampere_engine.so is compiled for 2048-dim / <=256-expert qwen4exp (Qwen4-35B-A3B, Agnes-3.1-Flash);
    larger qwen4exp models (e.g. Agnes-3.1-Pro: 2560-dim, 512 experts) fall back to llama.cpp."""
    arch = kv.get("general.architecture")
    if arch == "nemochonk":
        return True
    if arch == "qwen4exp":
        return kv.get("qwen4exp.embedding_length", 2048) == 2048 and kv.get("qwen4exp.expert_count", 256) <= 256
    return False


def _stem(path):
    return os.path.basename(path).replace("-00001-of-00002", "").removesuffix(".gguf")


def _of_model(folder, prefix, stem, suffix, base):
    """folder/<prefix><stem><suffix>, else that file of another quantization of the same model (its name starts with the model's name,
    `base`; the newest one), else None. Only for files that describe the model's activations, not its weights."""
    folder = os.path.expanduser(folder); own = os.path.join(folder, prefix + stem + suffix)
    if os.path.exists(own):
        return own
    others = glob.glob(os.path.join(glob.escape(folder), glob.escape(f"{prefix}{base}-") + "*" + suffix)) if base and stem.startswith(base) else []
    return max(others, key=os.path.getmtime) if others else None


def hot_map_for(path, base=None, profile_id="qwen4_35b_a3b"):
    """the expert ranking learned by the earlier llama.cpp GPU mode, as a seed for the engine's VRAM bank"""
    return _of_model("~/.cache/ampere", f"{profile_id}-", _stem(path), "-hot.bin", base)


def imatrix_for(path, base=None):
    """the importance matrix for the compression at load (./ampere.sh imatrix)"""
    return _of_model("~/models-ampere", "", _stem(path), ".imatrix.gguf", base)


def add_args(s):
    s.add_argument("gguf")
    s.add_argument("--ctx", type=int, default=32768)
    s.add_argument("--vram-reserve", type=float, default=2.5, help="GiB of VRAM left free for the desktop (default 2.5)")
    s.add_argument("--host", default="0.0.0.0"); s.add_argument("--port", type=int, default=8080)
    s.add_argument("--effort", default=None, help="default reasoning effort (xhigh, high, low, off); requests can override it")
    s.add_argument("--temp", type=float, default=None); s.add_argument("--top-k", type=int, default=None); s.add_argument("--top-p", type=float, default=None)
    s.add_argument("--min-p", type=float, default=None); s.add_argument("--presence-penalty", type=float, default=None)
    s.add_argument("--alias", default=None, help="model name reported by the API")
    s.add_argument("--learn", action="store_true", help="save expert usage at exit to rank the VRAM bank next time (AE_LEARN)")
    s.add_argument("--spec-ngram", default="on", choices=["on", "off"],
                   help="speculative decoding with prompt-lookup drafts (default on; output is unchanged, only faster on repetitive text)")
    s.add_argument("--dflash2", default=None, metavar="DRAFT_GGUF", help="DFlash2 block drafts from this draft model (replaces the n-gram drafts)")
    s.add_argument("--dflash2-n-max", type=int, default=DFLASH2_N_MAX, help=f"DFlash2 draft tokens per step (1..7, default {DFLASH2_N_MAX})")
    s.add_argument("--kv-type-k", default=None, choices=["f16", "q8_0", "q4_0"], help="K cache type (default f16)")
    s.add_argument("--kv-type-v", default=None, choices=["f16", "q8_0", "q4_0"], help="V cache type (default f16)")
    s.add_argument("--ubatch", type=int, default=0, help="prompt tokens per batched pass (default 1024); larger = faster long prompts, less expert VRAM")
    s.add_argument("--users", type=int, default=1, help="concurrent conversations (default 1, up to 16)")
    s.add_argument("--wide-verify", type=int, default=None, metavar="N",
                   help="verify n-gram drafts of up to N tokens in one batched pass (default 16; 0 or <= 4: off, megakernel only)")
    s.add_argument("--prompt-ckpts", type=int, default=4, metavar="N",
                   help="prompt-cache checkpoints per conversation slot (recurrent state, ~63 MiB of RAM each; default 4)")
    s.add_argument("--loop-guard", default="on", choices=["on", "off"],
                   help="when an agent repeats the same reply and gets the same result, add a note to the last message so it "
                        "tries something else (default on)")
    s.add_argument("--mmproj", default=None, metavar="FILE", help="vision file of the model: enables images in chat messages (encoded on the CPU)")
    s.add_argument("--image-max-tokens", type=int, default=1024, metavar="N", help="scale larger images down to N tokens (default 1024, about 1 megapixel)")
    s.add_argument("--experts-per-token", type=int, default=None, metavar="N",
                   help="run the best N experts per token, 1 to 16 (default: the model's own number, 8 for Qwen4); fewer = faster, lossy; "
                        "more = slower, little or no gain in quality")
    s.add_argument("--requant", default="auto", choices=["auto", "off", "q5_K", "q4_K"],
                   help="re-quantize dense weights at load (lossy, cached in ~/.cache/ampere; needs the model's imatrix in "
                        "~/models-ampere): auto = Q4_K for the lm_head and the projections, q4_K = every dense weight "
                        "(fastest), q5_K = every dense weight at 5.5 bits, off = the file's weights. NemoChonk: auto = q5_K, no imatrix needed")


def open_model(o):
    from ampere.native.gguf_meta import read_kv
    from ampere.native.server import Model
    path = model_in_dir(o.gguf) if os.path.isdir(o.gguf) else o.gguf
    path = resolve_split(path)
    kv = read_kv(path); arch = kv.get("general.architecture")
    if not native_supports(kv):
        sys.exit(f"ampere-native: this {arch!r} model is not supported by the native engine yet (supported: {', '.join(sorted(SUPPORTED_ARCH))}, qwen4exp 2048-dim / <=256 experts)")
    env = {}
    base = kv.get("general.basename") or kv.get("general.name")
    qwen = arch == "qwen4exp"
    if qwen:
        from ampere.profiles.registry import resolve
        prof_id = resolve(kv)["identity"]["id"]
    hot = hot_map_for(path, base, prof_id) if qwen else None
    if hot:
        env["AE_HOT_MAP"] = hot
    im = imatrix_for(path, base) if qwen else None
    if im and "AE_IMATRIX" not in os.environ:
        env["AE_IMATRIX"] = im
        if not os.path.basename(im).startswith(_stem(path) + "."):
            print(f"note: no importance matrix for this file, using {im} (same model)", file=sys.stderr)
    if o.learn:
        env["AE_LEARN"] = "1"
    if o.kv_type_k:
        env["AE_KV_K"] = o.kv_type_k
    if o.kv_type_v:
        env["AE_KV_V"] = o.kv_type_v
    if o.ubatch:
        env["AE_UBATCH"] = str(o.ubatch)
    if o.wide_verify is not None:
        env["AE_WIDE_VERIFY"] = str(max(0, o.wide_verify))
    if o.experts_per_token is not None:
        from ampere.profiles.registry import check_experts_per_token
        try:
            check_experts_per_token(kv, o.experts_per_token)
        except ValueError as e:
            sys.exit(f"ampere-native: {e}")
        env["AE_EXPERTS_PER_TOKEN"] = str(o.experts_per_token)
    if not qwen:      # NemoChonk: Q5_K for the dense weights (KL 0.011 from the file's, ADR-0013), usage counts always kept: they decide what is loaded first
        env["AE_LEARN"] = "1"
        if o.requant != "off":
            env["AE_REQUANT_TYPE"] = "q5_K" if o.requant == "auto" else o.requant
            env.setdefault("AE_IMATRIX", os.path.join(ROOT, "profiles", "nemochonk_95b_a7b", "importance.bin"))
    elif o.requant == "off":
        env["AE_REQUANT"] = "off"
    elif o.requant != "auto":   # every dense weight at that type (auto leaves the hc mixers and the shared expert)
        env["AE_REQUANT_TYPE"] = o.requant
        env["AE_REQUANT_SKIP"] = ""
    kw = {}
    if o.effort:
        kw["reasoning_effort"] = o.effort
    d = {"temperature": o.temp, "top_k": o.top_k, "top_p": o.top_p, "min_p": o.min_p, "presence_penalty": o.presence_penalty}
    return Model(path, o.ctx, o.vram_reserve, alias=o.alias, defaults=d, chat_kwargs=kw, env=env, spec_ngram=o.spec_ngram != "off",
                 dflash2=o.dflash2, dflash2_n_max=o.dflash2_n_max, users=max(1, o.users),
                 n_ckpt=max(1, o.prompt_ckpts), loop_guard=o.loop_guard != "off", mmproj=o.mmproj,
                 image_max_tokens=o.image_max_tokens)


def main(argv=None):
    a = argparse.ArgumentParser(prog="ampere.native"); sub = a.add_subparsers(dest="cmd", required=True)
    add_args(sub.add_parser("serve"))
    c = sub.add_parser("chat"); add_args(c); c.add_argument("prompt"); c.add_argument("-n", type=int, default=1024)
    c.add_argument("--image", action="append", default=[], metavar="FILE", help="add an image to the prompt (needs --mmproj; repeatable)")
    o = a.parse_args(argv)
    if o.cmd == "serve":
        from ampere.native.server import serve_loading
        name = o.alias or _stem(o.gguf)
        serve_loading(lambda: open_model(o), name, o.host, o.port)
        return 0
    M = open_model(o)
    import base64
    parts = [{"type": "image_url", "image_url": {"url": "data:;base64," + base64.b64encode(open(f, "rb").read()).decode()}} for f in o.image]
    ids, images, thinking, _ = M.chat_ids({"messages": [{"role": "user", "content": parts + [{"type": "text", "text": o.prompt}]}]})
    from ampere.native.chat import StreamSplitter
    sp = StreamSplitter(thinking, M.fmt)
    shown = {"reasoning": False}

    def out(kind, s):
        if kind == "reasoning" and not shown["reasoning"]:
            sys.stdout.write("\x1b[2m"); shown["reasoning"] = True
        if kind == "content" and shown["reasoning"] is True:
            sys.stdout.write("\x1b[0m\n\n"); shown["reasoning"] = "done"
        sys.stdout.write(s); sys.stdout.flush()

    def on(t, s):
        for k, p in sp.push(s):
            out(k, p)
        if t is None:
            for k, p in sp.finish():
                out(k, p)
    r = M.gen.generate(ids, M.params({}), max_tokens=o.n, on_token=on, images=images)
    print("\x1b[0m")
    print(json.dumps(r.timings()), file=sys.stderr)
    M.eng.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
