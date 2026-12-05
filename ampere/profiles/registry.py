"""Profile loader + GGUF header reader + matcher + `check` (asserts profile claims against the real file)."""
import glob, pathlib, struct, tomllib
ROOT = pathlib.Path(__file__).resolve().parents[2]
_T = {0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}

def read_gguf_kv(path):
    """Header-only read of GGUF key/values (arrays > 64 elements are summarised, not stored)."""
    f = open(path, "rb"); rd = lambda fmt: struct.unpack('<'+fmt, f.read(struct.calcsize('<'+fmt)))[0]
    rs = lambda: f.read(rd('Q')).decode('utf-8', 'replace')
    def rv(t):
        if t in _T: return rd(_T[t])
        if t == 8: return rs()
        et, n = rd('I'), rd('Q'); vals = [rv(et) for _ in range(n)]
        return vals if n <= 64 else {"_array_len": n}
    size = pathlib.Path(path).stat().st_size
    if size == 0: raise SystemExit(f"error: {path} is empty (0 bytes) — incomplete download?")
    if f.read(4) != b"GGUF": raise SystemExit(f"error: {path} is not a GGUF file (bad magic, {size} bytes)")
    rd('I'); rd('Q'); nk = rd('Q'); kv = {}
    for _ in range(nk):
        k = rs(); t = rd('I'); v = rv(t)
        if k != "tokenizer.chat_template": kv[k] = v
    return kv

def load_profiles():
    out = {}
    for p in sorted(glob.glob(str(ROOT / "profiles" / "*" / "profile.toml"))):
        d = tomllib.load(open(p, "rb")); out[d["identity"]["id"]] = d
    return out

def score(profile, kv):
    m = profile.get("match", {}); arch = kv.get("general.architecture")
    if m.get("architecture") == "*": return 0.1
    if m.get("architecture") != arch: return 0.0
    s = 0.5
    if m.get("min_experts") and kv.get(f"{arch}.expert_count", 0) >= m["min_experts"]: s += 0.25
    if m.get("expert_used") and kv.get(f"{arch}.expert_used_count") == m["expert_used"]: s += 0.25
    return s

def resolve(kv):
    ps = load_profiles(); best = max(ps.values(), key=lambda p: score(p, kv))
    return best if score(best, kv) >= 0.8 else ps["generic"]

def check(profile, kv):
    """Return list of discrepancies between profile assertions and the GGUF header."""
    arch = kv.get("general.architecture"); bad = []
    def eq(name, want, got):
        if want is not None and want != got: bad.append(f"{name}: profile={want} gguf={got}")
    L = profile.get("layers", {})
    if L:
        eq("total_blocks", L.get("total_blocks"), kv.get(f"{arch}.block_count"))
        rec = kv.get(L.get("recurrent_key", ""), [])
        eq("trunk layers", L.get("count"), len(rec) - len(L.get("mtp_blocks", [])) if rec else None)
        eq("mtp blocks", len(L.get("mtp_blocks", [])), kv.get(f"{arch}.nextn_predict_layers"))
    M = profile.get("moe", {})
    eq("experts", M.get("experts"), kv.get(f"{arch}.expert_count")); eq("experts used", M.get("used"), kv.get(f"{arch}.expert_used_count"))
    N = profile.get("ngram")
    if N: eq("ngram rows/token", N.get("rows_per_token"), (kv.get(f"{arch}.ple.ngram_size", 0) - 1) * kv.get(f"{arch}.ple.heads_per_ngram", 0))
    return bad
