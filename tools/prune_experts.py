#!/usr/bin/env python3
"""Expert pruning of a MoE GGUF: keep the K most salient routed experts in every MoE layer, drop the rest.

  python3 tools/prune_experts.py <model-00001-of-0000N.gguf> <stats.json[:weight]>... --keep K [--score reap|freq|gate|reap_sum]
                                 [--out DIR] [--name STEM] [--dry-run]

stats.json comes from tools/expert_stats.cpp (per layer and expert: cnt, sw = sum g, sn = sum ||out||, swn = sum g*||out||).
Several files are summed, each times its weight (default 1), e.g. all.json chat.json:2 to give one domain more say.
Scores (higher = keep):
  reap      swn / cnt   mean gate-weighted output norm over the tokens routed to the expert (REAP, Lasby et al. 2025)
  reap_sum  swn         the same summed: frequency x REAP
  gate      sw          summed router weight
  freq      cnt         routed-token count
No weight is re-quantized: the routed-expert tensors (blk.N.ffn_*_exps.*) and the router (blk.N.ffn_gate_inp.weight) have the expert
as their outermost dimension, so the kept experts' byte slices are copied and <arch>.expert_count becomes K. The router renormalises
over the chosen top-k (softmax gating, norm_w), so a token whose top-k experts are all kept gets exactly the original output.
Shards without expert tensors (the n-gram table) are symlinked, never copied. The original files are only read.
The kept expert ids are stored in the GGUF (ampere.prune.kept, flat n_layer x K) with the method and calibration size.
"""
import argparse, json, math, os, re, shutil, struct, sys
import importlib.util
_spec = importlib.util.spec_from_file_location("gguf_constants", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                                               "third_party", "llama.cpp", "gguf-py", "gguf", "constants.py"))
_c = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_c)   # stdlib only (the gguf package itself needs numpy)
GGML_QUANT_SIZES, GGMLQuantizationType = _c.GGML_QUANT_SIZES, _c.GGMLQuantizationType   # block size, bytes per block

GGUF_UINT32, GGUF_INT32, GGUF_STRING, GGUF_ARRAY = 4, 5, 8, 9
SCALAR = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}

class Reader:
    def __init__(self, path):
        self.f = open(path, "rb"); self.path = path
    def rd(self, fmt):
        return struct.unpack("<" + fmt, self.f.read(struct.calcsize("<" + fmt)))[0]
    def rs(self):
        return self.f.read(self.rd("Q"))
    def rv(self, t):
        if t in SCALAR: return self.rd(SCALAR[t])
        if t == GGUF_STRING: return self.rs()
        et, n = self.rd("I"), self.rd("Q"); return [self.rv(et) for _ in range(n)]

def parse(path):
    """(version, [(key, raw_kv_bytes, type, value)], [tensor dicts], data_start, alignment)"""
    r = Reader(path); f = r.f
    if f.read(4) != b"GGUF": raise ValueError(f"{path}: not GGUF")
    ver = r.rd("I"); nt, nk = r.rd("Q"), r.rd("Q")
    kvs, align = [], 32
    for _ in range(nk):
        p0 = f.tell(); k = r.rs().decode(); t = r.rd("I"); v = r.rv(t); p1 = f.tell()
        f.seek(p0); raw = f.read(p1 - p0)
        kvs.append((k, raw, t, v))
        if k == "general.alignment": align = v
    ts = []
    for _ in range(nt):
        name = r.rs().decode(); nd = r.rd("I"); dims = [r.rd("Q") for _ in range(nd)]; tt = r.rd("I"); off = r.rd("Q")
        ts.append(dict(name=name, dims=dims, type=tt, off=off))
    data = -(-f.tell() // align) * align
    end = os.path.getsize(path) - data
    by_off = sorted(ts, key=lambda t: t["off"])
    for i, t in enumerate(by_off):   # stored size incl. padding; the exact size is a multiple of the expert slice anyway
        t["span"] = (by_off[i + 1]["off"] if i + 1 < len(by_off) else end) - t["off"]
    f.close()
    return ver, kvs, ts, data, align

def wstr(b):
    return struct.pack("<Q", len(b)) + b

def kv_bytes(key, t, v):
    out = wstr(key.encode()) + struct.pack("<I", t)
    if t == GGUF_ARRAY:
        et = GGUF_INT32
        return out + struct.pack("<IQ", et, len(v)) + struct.pack(f"<{len(v)}i", *v)
    if t == GGUF_STRING: return out + wstr(v.encode())
    return out + struct.pack("<" + SCALAR[t], v)

EXPERT_T = re.compile(r"blk\.(\d+)\.(ffn_(?:gate|up|down|gate_up)_exps\.(?:weight|bias|scale)|ffn_gate_inp\.weight|exp_probs_b\.bias)$")

def exact_nbytes(t):
    bs, ts = GGML_QUANT_SIZES[GGMLQuantizationType(t["type"])]
    n = math.prod(t["dims"]); assert t["dims"][0] % bs == 0, t["name"]
    nb = n // bs * ts; assert nb <= t["span"], (t["name"], nb, t["span"])
    return nb

def scores(L, method):
    cnt, sw, swn = L["cnt"], L["sw"], L["swn"]
    if method == "reap": return [swn[e] / cnt[e] if cnt[e] else 0.0 for e in range(len(cnt))]
    if method == "reap_sum": return list(swn)
    if method == "gate": return list(sw)
    if method == "freq": return list(cnt)
    raise ValueError(method)

def shards_of(first):
    m = re.match(r"(.*)-00001-of-(\d{5})\.gguf$", first)
    if not m: return [first]
    n = int(m.group(2)); return [f"{m.group(1)}-{i:05d}-of-{n:05d}.gguf" for i in range(1, n + 1)]

def copy_range(src, dst, off, n, bufsize=64 << 20):
    src.seek(off)
    while n > 0:
        b = src.read(min(bufsize, n)); dst.write(b); n -= len(b)

def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    a.add_argument("gguf"); a.add_argument("stats", nargs="+", help="stats.json[:weight] from tools/expert_stats.cpp")
    a.add_argument("--keep", type=int, required=True, help="experts kept per layer")
    a.add_argument("--score", default="reap", choices=["reap", "reap_sum", "gate", "freq"])
    a.add_argument("--out", default=os.path.expanduser("~/models-ampere")); a.add_argument("--name")
    a.add_argument("--dry-run", action="store_true")
    o = a.parse_args(argv)

    shards = shards_of(o.gguf)
    st = None
    for spec in o.stats:
        path, w = (spec.rsplit(":", 1)[0], float(spec.rsplit(":", 1)[1])) if re.search(r":[\d.]+$", spec) else (spec, 1.0)
        d = json.load(open(path))
        if st is None:
            st = {"n_expert": d["n_expert"], "n_tokens": 0, "layers": {}}
        if d["n_expert"] != st["n_expert"]: sys.exit(f"{path}: {d['n_expert']} experts, others have {st['n_expert']}")
        st["n_tokens"] += int(d["n_tokens"] * w)
        for il, L in d["layers"].items():
            acc = st["layers"].setdefault(il, {k: [0.0] * d["n_expert"] for k in ("cnt", "sw", "sn", "swn")})
            for k in acc: acc[k] = [x + w * y for x, y in zip(acc[k], L[k])]
    parsed = [parse(s) for s in shards]
    kv0 = {k: v for k, _, _, v in parsed[0][1]}
    arch = kv0["general.architecture"].decode()
    n_expert = kv0[f"{arch}.expert_count"]; n_used = kv0[f"{arch}.expert_used_count"]
    if st["n_expert"] != n_expert: sys.exit(f"stats are for {st['n_expert']} experts, the model has {n_expert}")
    if not n_used <= o.keep < n_expert: sys.exit(f"--keep must be in [{n_used}, {n_expert - 1}]")

    moe_layers = sorted({int(EXPERT_T.match(t["name"]).group(1)) for _, _, ts, _, _ in parsed for t in ts if EXPERT_T.match(t["name"])})
    missing = [il for il in moe_layers if str(il) not in st["layers"]]
    if missing: sys.exit(f"no statistics for MoE layer(s) {missing} (MTP layers need --spec-type draft-mtp in expert_stats)")
    keep, lost = {}, []
    for il in moe_layers:
        L = st["layers"][str(il)]
        s = scores(L, o.score)
        order = sorted(range(n_expert), key=lambda e: (-s[e], e))
        keep[il] = sorted(order[:o.keep])
        tot = sum(L["cnt"]); dropped = sum(L["cnt"][e] for e in order[o.keep:])
        tot_w = sum(L["sw"]); dropped_w = sum(L["sw"][e] for e in order[o.keep:])
        lost.append((il, dropped / tot if tot else 0, dropped_w / tot_w if tot_w else 0))

    stem = o.name or re.sub(r"(-\d{5}-of-\d{5})?\.gguf$", "", os.path.basename(shards[0])) + f"-AMPERE-prune{o.keep}-{o.score}"
    n = len(shards)
    outs = [os.path.join(o.out, f"{stem}-{i + 1:05d}-of-{n:05d}.gguf" if n > 1 else stem + ".gguf") for i in range(n)]
    print(f"{arch}: {n_expert} -> {o.keep} experts in {len(moe_layers)} MoE layers (score {o.score}, calibration {st['n_tokens']} tokens)")
    print("routed (token, expert) pairs that hit a dropped expert, per layer [count share / gate-weight share]:")
    for i in range(0, len(lost), 8):
        print("  " + "  ".join(f"{il:2d}:{c * 100:4.1f}/{w * 100:4.1f}%" for il, c, w in lost[i:i + 8]))
    print(f"  mean {sum(c for _, c, _ in lost) / len(lost) * 100:.2f}% / {sum(w for _, _, w in lost) / len(lost) * 100:.2f}%")

    before = sum(os.path.getsize(s) for s in shards)
    after = 0
    for (ver, kvs, ts, data, align), s in zip(parsed, shards):
        sz = os.path.getsize(s)
        for t in ts:
            if EXPERT_T.match(t["name"]): sz -= exact_nbytes(t) // n_expert * (n_expert - o.keep)
        after += sz
    print(f"size: {before / 2**30:.2f} GiB -> {after / 2**30:.2f} GiB")
    if o.dry_run:
        print("would write", outs[0]); return 0

    out_dir = os.path.realpath(os.path.expanduser(o.out))
    if out_dir in {os.path.dirname(os.path.realpath(s)) for s in shards}: sys.exit("refusing to write next to the original model")
    os.makedirs(out_dir, exist_ok=True)
    if shutil.disk_usage(out_dir).free < after * 1.05: sys.exit("not enough disk space")
    kept_flat = [e for il in moe_layers for e in keep[il]]

    for idx, ((ver, kvs, ts, data, align), src_path, dst_path) in enumerate(zip(parsed, shards, outs)):
        has_exp = any(EXPERT_T.match(t["name"]) for t in ts)
        if os.path.lexists(dst_path): os.remove(dst_path)
        if not has_exp and idx > 0:
            os.symlink(os.path.realpath(src_path), dst_path); print(f"linked {dst_path} -> {os.path.realpath(src_path)}"); continue
        # header + kv
        extra = []
        if idx == 0:
            extra = [kv_bytes("ampere.prune.method", GGUF_STRING, o.score),
                     kv_bytes("ampere.prune.calib_tokens", GGUF_UINT32, min(st["n_tokens"], 2**32 - 1)),
                     kv_bytes("ampere.prune.expert_count_orig", GGUF_UINT32, n_expert),
                     kv_bytes("ampere.prune.kept", GGUF_ARRAY, kept_flat)]
        kv_out = []
        for k, raw, t, v in kvs:
            if k == f"{arch}.expert_count":
                kv_out.append(kv_bytes(k, t, o.keep))
            elif k.startswith("ampere.prune."):
                continue
            else:
                kv_out.append(raw)
        kv_out += extra
        # new tensor table, data laid out in file order of the source
        new = []
        for t in ts:
            m = EXPERT_T.match(t["name"])
            if m:
                full = exact_nbytes(t); slc = full // n_expert; assert slc * n_expert == full
                dims = list(t["dims"]); assert dims[-1] == n_expert, (t["name"], dims)
                dims[-1] = o.keep
                new.append((t, dims, slc * o.keep, (slc, keep[int(m.group(1))])))
            else:
                new.append((t, t["dims"], exact_nbytes(t), None))
        order = sorted(range(len(new)), key=lambda i: new[i][0]["off"])
        offs, cur = {}, 0
        for i in order:
            offs[i] = cur; cur += -(-new[i][2] // align) * align
        tmp = dst_path + ".part"
        with open(src_path, "rb") as src, open(tmp, "wb") as dst:
            dst.write(b"GGUF" + struct.pack("<IQQ", ver, len(ts), len(kv_out)))
            for b in kv_out: dst.write(b)
            for i, (t, dims, nb, sl) in enumerate(new):
                dst.write(wstr(t["name"].encode()) + struct.pack("<I", len(dims)) + struct.pack(f"<{len(dims)}Q", *dims)
                          + struct.pack("<IQ", t["type"], offs[i]))
            dst.write(b"\0" * (-dst.tell() % align))
            d0 = dst.tell()
            for i in order:
                t, dims, nb, sl = new[i]
                assert dst.tell() - d0 == offs[i]
                if sl is None:
                    copy_range(src, dst, data + t["off"], nb)
                else:
                    slc, ids = sl
                    for e in ids: copy_range(src, dst, data + t["off"] + e * slc, slc)
                dst.write(b"\0" * (-dst.tell() % align))
        os.replace(tmp, dst_path)
        print(f"wrote {dst_path} ({os.path.getsize(dst_path) / 2**30:.2f} GiB)")
    with open(os.path.join(out_dir, stem + ".prune.json"), "w") as f:
        json.dump({"source": [os.path.realpath(s) for s in shards], "stats": o.stats, "score": o.score, "keep": o.keep,
                   "n_expert": n_expert, "calib_tokens": st["n_tokens"], "kept": {str(k): v for k, v in keep.items()},
                   "dropped_share": {str(il): [c, w] for il, c, w in lost}}, f)
    print(f"done: {outs[0]}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
