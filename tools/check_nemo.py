#!/usr/bin/env python3
"""Checks the native NemoChonk engine against itself on the real model (GPU, about a minute): the same tokens must give the same
logits however they are fed. tools/gpu_run.sh 150 python3 tools/check_nemo.py [MODEL.gguf]"""
import glob, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from ampere.native.engine import LIBS, Engine
from ampere.native.gguf_meta import read_kv
from ampere.native.tokenizer import Tokenizer

M = sys.argv[1] if len(sys.argv) > 1 else glob.glob(os.path.expanduser("~/models/NemoChonk*/*-00001-of-*.gguf"))[0]
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
e = Engine(M, ctx=4096, reserve_gib=2.5, lib=LIBS["nemochonk"], env={"AE_USERS": 2})
T = Tokenizer(read_kv(M)); bad = 0
ids = T.encode(open(os.path.join(ROOT, "docs", "ARCHITECTURE.md")).read())


def lp():
    x = e.logits().astype(np.float64); m = x.max(); return x - m - np.log(np.exp(x - m).sum())


def kl(p, q):
    return float((np.exp(p) * (p - q)).sum())


def check(name, k, tol):
    global bad
    ok = k <= tol; bad += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name:58s} KL {k:.5f} (at most {tol})", flush=True)


# 1. verify + accept of every length = the same tokens one by one (all of it runs the same kernels: equal but for the summation of the experts' parts)
P = ids[:200]; tail = ids[200:216]
e.reset(); e.batch(P, 0); one = []
for t in tail: e.step(t); one.append(lp())
for n, keep in ((8, 8), (8, 3), (5, 1), (2, 2), (4, 2)):
    e.reset(); e.batch(P, 0); wrong = [t + 1 for t in tail]
    e.verify(tail[:keep] + wrong[keep:n]); worst = 0
    for i in range(keep): e.verify_select(i); worst = max(worst, kl(one[i], lp()))
    e.accept(keep)
    for i in range(keep, 12): e.step(tail[i]); worst = max(worst, kl(one[i], lp()))
    check(f"verify {n}, keep {keep}, then one by one", worst, 1e-3)
# 2. the prompt in other pieces
def last16():      # the 16 positions after 684 tokens
    e.batch(ids[684:700], 16); r = []
    for i in range(16): e.select(i); r.append(lp())
    return r


def mean_kl(a, b): return float(np.mean([kl(p, q) for p, q in zip(a, b)]))


e.reset(); e.batch(ids[:684], 0); whole = last16()
for size in (7, 64, 333):
    e.reset()
    for i in range(0, 684, size): e.batch(ids[i:min(i + size, 684)], 0)
    check(f"700 tokens in pieces of {size} (mean of 16 positions)", mean_kl(whole, last16()), 0.03)
e.reset(); e.batch(ids[:684], 0); r = []
for t in ids[684:700]: e.step(t); r.append(lp())
check("700 tokens, the last 16 singly (mean of 16 positions)", mean_kl(whole, r), 0.03)
# 3. past 2048 tokens, where the indexer picks the keys
e.reset(); e.batch(ids[:2300], 1); whole = lp(); e.reset(); e.batch(ids[:2030], 0)
for i in range(2030, 2300, 90): e.batch(ids[i:min(i + 90, 2300)], 1)
check("2300 tokens, across the 2048-key limit in pieces of 90", kl(whole, lp()), 0.02)
# 4. checkpoints and conversation slots
e.reset(); e.batch(ids[:300], 0); e.save(5); e.step(ids[300]); a = lp(); e.batch(ids[500:600], 0); e.load(5); assert e.n_past() == 300
e.step(ids[300]); check("checkpoint restored", kl(a, lp()), 1e-9)
e.select_slot(1); e.batch(ids[1000:1200], 0); e.select_slot(0); e.step(ids[301]); b = lp(); e.select_slot(1); e.reset(); e.select_slot(0); e.load(5); e.step(ids[300]); e.step(ids[301])
check("two conversations side by side", kl(b, lp()), 1e-9)
# 5. the sampler's candidates
i, lg, lse = e.topk(64, 0.7); x = e.logits().astype(np.float64); o = np.argsort(-x, kind="stable")[:64]
ok = list(o) == i and abs(lse - (x.max() / 0.7 + np.log(np.exp((x - x.max()) / 0.7).sum()))) < 1e-3; bad += not ok; print("ok  " if ok else "FAIL", "top 64 and log-sum-exp")
e.close(); print("all ok" if not bad else f"{bad} FAILED"); sys.exit(bad > 0)
