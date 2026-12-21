"""Wide verification + HybridDraft + checkpoint pool bench. One configuration per process (env AE_WIDE_VERIFY etc.)."""
import argparse, json, os, sys, time

sys.path.insert(0, "/home/rat/Documents/AMPERE")
from ampere.native.server import Model  # noqa: E402
from ampere.native.sampling import SamplingParams  # noqa: E402

MODEL = "/home/rat/models/Qwen4-35B-A3B-UD-Q4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
DRAFT = os.path.expanduser("~/models-ampere/Qwen4-35B-A3B-DFlash2-Q8_0.gguf")
HOT = os.path.expanduser("~/.cache/ampere/qwen4_35b_a3b-Qwen4-35B-A3B-UD-IQ4_XS-hot.bin")

CODE = '''import json
import os
from dataclasses import dataclass, field


@dataclass
class Item:
    name: str
    price: float
    qty: int = 1
    tags: list = field(default_factory=list)

    def total(self):
        return self.price * self.qty


class Inventory:
    def __init__(self, path):
        self.path = path
        self.items = {}

    def load(self):
        if not os.path.exists(self.path):
            return
        with open(self.path) as f:
            raw = json.load(f)
        for name, d in raw.items():
            self.items[name] = Item(name, d["price"], d.get("qty", 1), d.get("tags", []))

    def save(self):
        raw = {n: {"price": i.price, "qty": i.qty, "tags": i.tags} for n, i in self.items.items()}
        with open(self.path, "w") as f:
            json.dump(raw, f, indent=2)

    def add(self, name, price, qty=1, tags=None):
        if name in self.items:
            self.items[name].qty += qty
        else:
            self.items[name] = Item(name, price, qty, tags or [])

    def remove(self, name, qty=1):
        it = self.items.get(name)
        if it is None:
            raise KeyError(name)
        it.qty -= qty
        if it.qty <= 0:
            del self.items[name]

    def value(self):
        return sum(i.total() for i in self.items.values())

    def by_tag(self, tag):
        return [i for i in self.items.values() if tag in i.tags]
'''
EDIT = ("Here is a Python module:\n\n```python\n" + CODE + "```\n\nAdd a `__len__` method to Inventory that returns the "
        "number of items, placed right after `__init__`. Reply with the complete updated module in one code block and "
        "nothing else.")
NORMAL = [("code", "Write a Python function that checks whether a string is a palindrome, with a short docstring and two examples."),
          ("prose", "Explain in three short paragraphs why the sky is blue.")]

ap = argparse.ArgumentParser()
ap.add_argument("--tag", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("-n", type=int, default=700)
ap.add_argument("--no-ngram", action="store_true")
ap.add_argument("--cache-test", action="store_true")
ap.add_argument("--ctx", type=int, default=8192)
ap.add_argument("--ubatch", default="2048")
ap.add_argument("--reserve", type=float, default=0.5)
ap.add_argument("--pad-file", default=None, help="an earlier turn with this file's text (a long editing session)")
ap.add_argument("--dflash2-n-max", type=int, default=3)
a = ap.parse_args()

env = {"AE_KV_K": "q8_0", "AE_KV_V": "q4_0", "AE_UBATCH": a.ubatch}
if os.path.exists(HOT):
    env["AE_HOT_MAP"] = HOT
M = Model(MODEL, a.ctx, a.reserve, env=env, dflash2=DRAFT, dflash2_n_max=a.dflash2_n_max, chat_kwargs={"reasoning_effort": "off"},
          spec_ngram=not a.no_ngram)
e = M.eng
p = SamplingParams(temperature=0.0)
res = {"tag": a.tag, "verify_max": e.verify_max, "runs": []}


PAD = []
if a.pad_file:
    PAD = [{"role": "user", "content": "For reference, another file of the project:\n\n```\n" + open(a.pad_file).read() + "```"},
           {"role": "assistant", "content": "Got it. What would you like me to change?"}]


def run(cat, msgs, n):
    if PAD and not cat.startswith("cache"):
        msgs = PAD + msgs
    text, _, _ = M.chat_prompt({"messages": msgs})
    ids = M.tok.encode(text, special=True)
    w0 = e.wide_stats(); d0 = e.draft_stats()
    r = M.gen.generate(ids, p, max_tokens=n)
    w1 = e.wide_stats(); d1 = e.draft_stats()
    tm = r.timings()
    rec = {"cat": cat, "tok": tm["predicted_n"], "tps": tm["predicted_per_second"], "pp_n": tm["prompt_n"], "cached": r.cached,
           "prompt_ms": tm["prompt_ms"], "draft": [tm["draft_n_accepted"], tm["draft_n"]],
           "launches": {k: [v[0], round(v[1] / max(v[0], 1), 2)] for k, v in sorted(r.launches.items())},
           "df_launches": d1["launches"] - d0["launches"], "text": r.text}
    if w0:
        rec["wide"] = {k: w1[k] - w0[k] for k in w1}
    spec = M.gen.spec
    if hasattr(spec, "p"):
        rec["ngram_p"] = {str(k): round(v, 3) for k, v in spec.p.items()}; rec["probes"] = getattr(spec, "probes", 0)
    res["runs"].append(rec)
    print(f"--- {a.tag} {cat}: {rec['tok']} tok {rec['tps']:.1f} t/s draft {rec['draft']} df_launches {rec['df_launches']} "
          f"wide {rec.get('wide')} launches {rec['launches']} pp {rec['pp_n']} cached {rec['cached']} {rec['prompt_ms']:.0f} ms", flush=True)
    return r


# warm-up (expert cache, page cache), not recorded
M.gen.generate(M.tok.encode(M.chat_prompt({"messages": [{"role": "user", "content": "Hi"}]})[0], special=True), p, max_tokens=16)
res["runs"].clear()
for cat, q in NORMAL:
    run(cat, [{"role": "user", "content": q}], 256)
run("edit", [{"role": "user", "content": EDIT}], a.n)
run("edit", [{"role": "user", "content": EDIT}], a.n)   # again: regenerate (end checkpoint), session n-gram state warm

if a.cache_test:
    sys_ = {"role": "system", "content": "You are a careful senior engineer. " * 40}
    A1 = [sys_, {"role": "user", "content": "Name three sorting algorithms."}]
    rA = run("cacheA1", A1, 48)
    A2 = A1 + [{"role": "assistant", "content": rA.text}, {"role": "user", "content": "Which is fastest on average?"}]
    rA2 = run("cacheA2", A2, 48)
    B1 = [sys_, {"role": "user", "content": "What is a mutex?"}]          # another chat, same system prompt
    run("cacheB1-same-system", B1, 48)
    A2e = A1 + [{"role": "assistant", "content": rA.text}, {"role": "user", "content": "Which one is stable?"}]   # edited last msg
    run("cacheA2-edited", A2e, 48)
    res["pool"] = [len(c.toks) for c in M.gen.pool]
    print("pool", res["pool"], flush=True)

lc = M.gen.cost
res["cost_ms"] = {i + 1: round(m, 2) for i, m in enumerate(lc.ms) if m is not None}
print("launch cost ms by n:", res["cost_ms"], flush=True)
json.dump(res, open(a.out, "w"), indent=1)
e.close()
