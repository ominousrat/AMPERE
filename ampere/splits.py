"""Some repos publish the n-gram table as a second shard under its own name (e.g. alesha-pro's GSQ-RCO: name-00001-of-00002.gguf
+ Qwen4-35B-A3B-ngram-IQ4_NL.gguf). llama.cpp only finds name-00002-of-00002.gguf, so link both into ~/models-ampere."""
import glob, os, re
from ampere.profiles.registry import read_gguf_kv

def resolve_split(path, out_root="~/models-ampere"):
    """The path to load: `path` itself, or a link to it next to a correctly named link of its second shard."""
    m = re.match(r"(.*)-00001-of-00002\.gguf$", os.path.basename(path))
    if not m: return path
    folder = os.path.dirname(os.path.abspath(path))
    second = f"{m.group(1)}-00002-of-00002.gguf"
    if os.path.exists(os.path.join(folder, second)): return path
    found = [c for c in sorted(glob.glob(os.path.join(glob.escape(folder), "*ngram*.gguf")) + glob.glob(os.path.join(glob.escape(folder), "ngram", "*.gguf")))
             if read_gguf_kv(c).get("split.no") == 1 and read_gguf_kv(c).get("split.count") == 2]
    if len(found) != 1: return path   # llama.cpp reports the missing shard
    out = os.path.join(os.path.expanduser(out_root), m.group(1))
    os.makedirs(out, exist_ok=True)
    for target, name in ((os.path.abspath(path), os.path.basename(path)), (found[0], second)):
        link = os.path.join(out, name)
        if os.path.islink(link): os.remove(link)
        os.symlink(target, link)
    return os.path.join(out, os.path.basename(path))

def model_in_dir(d):
    """A model folder (e.g. ~/models/Muse-Glimmer-1.5-30B-UD-Q4_K_XL): its first shard or largest GGUF that is not a draft (dflash)."""
    files = [f for f in glob.glob(os.path.join(glob.escape(d), "*.gguf")) if not os.path.islink(f) or os.path.exists(f)]
    models = [f for f in files if read_gguf_kv(f).get("general.architecture") != "dflash"]
    firsts = [f for f in models if "-00001-of-" in f]
    if not (firsts or models): raise SystemExit(f"error: no model GGUF in {d}")
    return sorted(firsts)[0] if firsts else max(models, key=os.path.getsize)
