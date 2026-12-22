"""Some repos publish the n-gram table as a second shard under its own name (e.g. alesha-pro's GSQ-RCO: name-00001-of-00002.gguf
+ Qwen4-35B-A3B-ngram-IQ4_NL.gguf). llama.cpp only finds name-00002-of-00002.gguf, so link both into ~/models-ampere.
If the table is missing altogether, the one of another quantization of the same model is used: it is the same data in all of them."""
import glob, os, re, struct, sys
from ampere.profiles.registry import read_gguf_kv

TABLE = b"per_layer_token_embd.weight"

def _tensor_count(path):
    with open(path, "rb") as f: return struct.unpack("<4sIQ", f.read(16))[2]

def _table_id(kv):
    """What must agree for two files to share an n-gram table: the model and every n-gram setting (hash constants, table sizes)."""
    arch = kv.get("general.architecture")
    ple = {k: v for k, v in kv.items() if k.startswith(f"{arch}.ple.") or k == f"{arch}.embedding_length_per_layer_input"}
    return (arch, kv.get("general.basename") or kv.get("general.name"), kv.get("split.tensors.count"), ple) if ple else None

def borrowed_table(path):
    """The second shard of another quantization of this model, in the same folder, its subfolders or the folders beside it; None if there is none."""
    kv = read_gguf_kv(path); want = _table_id(kv)
    if not want or _tensor_count(path) + 1 != kv.get("split.tensors.count"): return None   # more than the table is missing
    folder = os.path.dirname(os.path.abspath(path)); up = os.path.dirname(folder)
    for d in (glob.escape(folder), os.path.join(glob.escape(folder), "*"), glob.escape(up), os.path.join(glob.escape(up), "*")):
        for second in sorted(glob.glob(os.path.join(d, "*-00002-of-00002.gguf"))):
            first = second.replace("-00002-of-00002.gguf", "-00001-of-00002.gguf")
            if not (os.path.exists(first) and os.path.exists(second)): continue
            try:
                if _tensor_count(second) != 1 or _table_id(read_gguf_kv(first)) != want: continue
                with open(second, "rb") as f:
                    if TABLE in f.read(4096): return second
            except (SystemExit, OSError, struct.error): continue   # an incomplete download
    return None

def resolve_split(path, out_root="~/models-ampere"):
    """The path to load: `path` itself, or a link to it next to a correctly named link of its second shard."""
    m = re.match(r"(.*)-00001-of-00002\.gguf$", os.path.basename(path))
    if not m: return path
    folder = os.path.dirname(os.path.abspath(path))
    second = f"{m.group(1)}-00002-of-00002.gguf"
    if os.path.exists(os.path.join(folder, second)): return path
    found = [c for c in sorted(glob.glob(os.path.join(glob.escape(folder), "*ngram*.gguf")) + glob.glob(os.path.join(glob.escape(folder), "ngram", "*.gguf")))
             if read_gguf_kv(c).get("split.no") == 1 and read_gguf_kv(c).get("split.count") == 2]
    if len(found) != 1:
        table = borrowed_table(path) if os.path.exists(path) else None
        if not table:   # the engine reports the missing shard
            print(f"note: {second} is missing: download it, or put the model's *ngram*.gguf next to the first shard", file=sys.stderr); return path
        print(f"note: {second} is missing, using the n-gram table of {table} (same model, same table settings)", file=sys.stderr)
        found = [table]
    out = os.path.join(os.path.expanduser(out_root), m.group(1))
    os.makedirs(out, exist_ok=True)
    for target, name in ((os.path.abspath(path), os.path.basename(path)), (os.path.abspath(found[0]), second)):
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
