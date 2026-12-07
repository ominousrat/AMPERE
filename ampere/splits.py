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
