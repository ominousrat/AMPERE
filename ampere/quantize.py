"""Re-quantize chosen weight groups of a GGUF to a 4-bit type; every other tensor is copied byte for byte.

  python3 -m ampere quantize <model.gguf> [--to q4_K|iq4_xs|iq4_nl|q4_0] [--groups dense,output,experts,mtp]
                             [--imatrix FILE] [--out DIR] [--dry-run] [--threads N]
  ./ampere.sh quantize <model.gguf> [same options]

Only tensors whose current type has MORE bits per weight than the target are converted (a tensor is never "upgraded" or
re-quantized to an equal size), so running it twice is a no-op. Groups (tensor names of qwen4exp-style models):
  dense    attention / DeltaNet / shared-expert / hyper-connection projections of the trunk (blk.N.*, not the routed experts)
  output   the lm_head (output.weight)
  experts  the routed experts of the trunk (blk.N.ffn_*_exps)
  mtp      every quantizable tensor of the MTP block(s)
Never touched: the n-gram table (per_layer_token_embd), token_embd, norms, routers and indexer weights (llama-quantize keeps those
in their type anyway).

This is lossy. Use an importance matrix: `./ampere.sh imatrix <model>` writes ~/models-ampere/<model>.imatrix.gguf, which this tool
then picks up by itself. Measured on UD-IQ4_XS (perplexity on AMPERE's docs; the imatrix was computed on llama.cpp's docs):
  original 8.753 | dense->q4_K: 8.783 (+0.3%) with imatrix, 9.276 (+6.0%) without | dense+output: 8.884 (+1.5%) / 9.388 (+7.3%)
Decode (chat, MTP): 68.6 -> ~78 t/s, because fewer bytes are read per token and the freed VRAM grows the expert cache.
Check quality with `./ampere.sh ppl <new model>` against the original before switching.
The output keeps the shard layout of the input and goes to --out (default ~/models-ampere), never next to the original model.
"""
import argparse, os, re, shutil, struct, subprocess, sys, tempfile

# ggml_type ids (ggml.h at the pin) -> name, bits per weight
TYPES = {0: ("f32", 32), 1: ("f16", 16), 2: ("q4_0", 4.5), 3: ("q4_1", 5), 6: ("q5_0", 5.5), 7: ("q5_1", 6), 8: ("q8_0", 8.5),
         10: ("q2_K", 2.625), 11: ("q3_K", 3.4375), 12: ("q4_K", 4.5), 13: ("q5_K", 5.5), 14: ("q6_K", 6.5625), 15: ("q8_K", 9.125),
         16: ("iq2_xxs", 2.0625), 17: ("iq2_xs", 2.3125), 18: ("iq3_xxs", 3.0625), 19: ("iq1_s", 1.5625), 20: ("iq4_nl", 4.5),
         21: ("iq3_s", 3.4375), 22: ("iq2_s", 2.5), 23: ("iq4_xs", 4.25), 24: ("i8", 8), 25: ("i16", 16), 26: ("i32", 32), 27: ("i64", 64),
         28: ("f64", 64), 29: ("iq1_m", 1.75), 30: ("bf16", 16), 34: ("tq1_0", 1.6875), 35: ("tq2_0", 2.0625), 39: ("mxfp4", 4.25)}
TARGETS = {"q4_k": ("q4_K", 4.5), "iq4_xs": ("iq4_xs", 4.25), "iq4_nl": ("iq4_nl", 4.5), "q4_0": ("q4_0", 4.5)}
GROUPS = ("dense", "output", "experts", "mtp")
NEVER = ("per_layer_token_embd", "token_embd", "_norm", "ffn_gate_inp", "indexer", "ssm_conv1d", "ple_")

def read_tensors(path):
    """[(name, type_id, dims, n_bytes)] of one GGUF file, and its key/values of interest."""
    T = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}
    kv, out = {}, []
    with open(path, "rb") as f:
        rd = lambda fmt: struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]
        rs = lambda: f.read(rd("Q")).decode("utf-8", "replace")
        def rv(t):
            if t in T: return rd(T[t])
            if t == 8: return rs()
            et, n = rd("I"), rd("Q"); return [rv(et) for _ in range(n)]
        if f.read(4) != b"GGUF": raise ValueError(f"{path}: not a GGUF file")
        rd("I"); nt, nk = rd("Q"), rd("Q"); align = 32
        for _ in range(nk):
            k = rs(); v = rv(rd("I"))
            if k == "general.alignment": align = v
            if k.endswith((".block_count", ".nextn_predict_layers", "general.architecture")): kv[k] = v
        ts = []
        for _ in range(nt):
            name = rs(); nd = rd("I"); dims = [rd("Q") for _ in range(nd)]; tt = rd("I"); ts.append((rd("Q"), name, tt, dims))
        data = -(-f.tell() // align) * align; end = os.path.getsize(path) - data; ts.sort()
        for i, (off, name, tt, dims) in enumerate(ts):
            out.append((name, tt, dims, (ts[i + 1][0] if i + 1 < len(ts) else end) - off))
    return out, kv

def group_of(name, n_trunk):
    if any(x in name for x in NEVER): return None
    if name == "output.weight": return "output"
    m = re.match(r"blk\.(\d+)\.(.+)$", name)
    if not m: return None
    if int(m.group(1)) >= n_trunk: return "mtp"
    return "experts" if re.match(r"ffn_\w+_exps\.weight$", m.group(2)) else "dense"

def plan(shards, target, groups):
    """[(name, current type name, new type name)] for every tensor, and the byte totals before/after."""
    tensors, kv = [], {}
    for s in shards:
        t, k = read_tensors(s); tensors += t; kv.update(k)
    n_block = next((v for k, v in kv.items() if k.endswith(".block_count")), None)
    n_nextn = next((v for k, v in kv.items() if k.endswith(".nextn_predict_layers")), 0)
    if n_block is None: raise ValueError("no block_count in the GGUF")
    tname, tbpw = TARGETS[target]
    rows, before, after = [], 0, 0
    for name, tt, dims, nbytes in tensors:
        cur, bpw = TYPES.get(tt, (None, 0))
        if cur is None: raise ValueError(f"{name}: unknown ggml type id {tt} (update TYPES)")
        g = group_of(name, n_block - n_nextn)
        new = cur
        # 2-D+ weights only, row length a multiple of 256 (k-quant / iq4_xs block) or 32 (q4_0 / iq4_nl)
        blk = 32 if tname in ("q4_0", "iq4_nl") else 256
        if g in groups and len([d for d in dims if d > 1]) >= 2 and dims[0] % blk == 0 and bpw > tbpw:
            new = tname
        rows.append((name, cur, new, nbytes, g))
        before += nbytes; after += nbytes if new == cur else int(nbytes * TARGETS[target][1] / bpw)
    return rows, before, after

def main(argv=None):
    a = argparse.ArgumentParser(prog="ampere quantize", description=__doc__.split("\n\n")[0])
    a.add_argument("gguf"); a.add_argument("--to", default="q4_k", type=str.lower, choices=sorted(TARGETS))
    a.add_argument("--groups", default="dense,output", help=f"comma list of {', '.join(GROUPS)} (default dense,output)")
    a.add_argument("--imatrix", help="default: ~/models-ampere/<model>.imatrix.gguf if it exists; 'none' to skip")
    a.add_argument("--imatrix-exclude", default="", help="comma list of name substrings that do not use the imatrix")
    a.add_argument("--out", default=os.path.expanduser("~/models-ampere")); a.add_argument("--dry-run", action="store_true")
    a.add_argument("--threads", type=int, default=os.cpu_count() or 8); a.add_argument("--name", help="output stem (default: <input stem>-AMPERE-<to>-<groups>)")
    a.add_argument("--bin", help="llama-quantize to use (default: the build for the detected GPU)")
    o = a.parse_args(argv)
    groups = [g.strip() for g in o.groups.split(",") if g.strip()]
    bad = [g for g in groups if g not in GROUPS]
    if bad: a.error(f"unknown group(s) {bad}; choose from {GROUPS}")
    from ampere.hw.detect import detect
    from ampere.planner.plan import model_shards, default_backend
    from ampere.splits import resolve_split
    o.bin = o.bin or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), f"build/{default_backend(detect())}/bin/llama-quantize")
    shards = model_shards(resolve_split(o.gguf))
    rows, before, after = plan(shards, o.to, groups)
    conv = [r for r in rows if r[1] != r[2]]
    by = {}
    for name, cur, new, nbytes, g in conv: by.setdefault((g, cur), [0, 0]); by[(g, cur)][0] += 1; by[(g, cur)][1] += nbytes
    print(f"input: {len(shards)} shard(s), {before / 2**30:.2f} GiB; target {TARGETS[o.to][0]}, groups {','.join(groups)}")
    for (g, cur), (n, b) in sorted(by.items()):
        print(f"  {g:8s} {cur:>7s} -> {TARGETS[o.to][0]:7s} {n:4d} tensors  {b / 2**30:6.2f} GiB -> {b * TARGETS[o.to][1] / TYPES[[k for k, v in TYPES.items() if v[0] == cur][0]][1] / 2**30:6.2f} GiB")
    print(f"output: about {after / 2**30:.2f} GiB ({(after - before) / 2**30:+.2f})")
    if not conv:
        print("nothing to convert: every selected tensor is already at or below the target size"); return 0
    if o.imatrix is None:
        auto = os.path.join(os.path.expanduser(o.out), re.sub(r"(-\d{5}-of-\d{5})?\.gguf$", "", os.path.basename(shards[0])) + ".imatrix.gguf")
        o.imatrix = auto if os.path.exists(auto) else "none"
        print(f"imatrix: {o.imatrix}" if o.imatrix != "none" else
              "WARNING: no importance matrix (run ./ampere.sh imatrix <model> first): measured 5-20x more quality loss without one")
    if o.imatrix == "none": o.imatrix = None
    stem = o.name or re.sub(r"(-\d{5}-of-\d{5})?\.gguf$", "", os.path.basename(shards[0])) + f"-AMPERE-{TARGETS[o.to][0]}-{'+'.join(groups)}"
    if o.dry_run:
        print(f"would write {os.path.join(o.out, stem)}{'-0000N-of-%05d' % len(shards) if len(shards) > 1 else ''}.gguf"); return 0
    if not os.path.exists(o.bin): sys.exit(f"{o.bin} missing: run ./ampere.sh build (it builds llama-quantize too)")
    models_dir = os.path.dirname(os.path.realpath(shards[0]))
    out_dir = os.path.realpath(os.path.expanduser(o.out))
    if out_dir == models_dir: sys.exit("refusing to write next to the original model (--out must be another folder)")
    os.makedirs(out_dir, exist_ok=True)
    need = after * 1.05
    if shutil.disk_usage(out_dir).free < need: sys.exit(f"not enough disk space in {out_dir}: need about {need / 2**30:.1f} GiB")
    # every tensor gets an explicit type: the converted ones the target, all others their own type (= byte copy in llama-quantize)
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, prefix="ampere-tt-") as tf:
        for name, cur, new, _, _ in rows: tf.write(f"^{re.escape(name)}$={new}\n")
    prefix = os.path.join(out_dir, stem)
    cmd = [o.bin, "--allow-requantize", "--tensor-type-file", tf.name]
    if len(shards) > 1: cmd.append("--keep-split")
    if o.imatrix:
        cmd += ["--imatrix", o.imatrix]
        for x in filter(None, o.imatrix_exclude.split(",")): cmd += ["--exclude-weights", x]
    cmd += [shards[0], prefix if len(shards) > 1 else prefix + ".gguf", "Q4_K_M", str(o.threads)]
    print("running:", " ".join(cmd), flush=True)
    try:
        r = subprocess.run(cmd)
    finally:
        os.unlink(tf.name)
    if r.returncode: return r.returncode
    first = prefix + ("-00001-of-%05d.gguf" % len(shards) if len(shards) > 1 else ".gguf")
    # verify: the written file has the planned types
    got = {}
    for s in model_shards(first):
        for name, tt, _, _ in read_tensors(s)[0]: got[name] = TYPES[tt][0]
    wrong = [(n, new, got.get(n)) for n, _, new, _, _ in rows if got.get(n, "").lower() != new.lower()]
    if wrong:
        print(f"WARNING: {len(wrong)} tensors differ from the plan, e.g. {wrong[:3]}")
    print(f"done: {first}\nrun it with: ./ampere.sh run {first}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
