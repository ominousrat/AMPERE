"""Decode speed on a FIXED output text, for comparing builds and draft policies.

Two builds (or draft settings) verify in different launch widths, whose logits differ in the last bits, so even greedy
replies drift apart after a sentence and an ordinary A/B times two different texts: +-5% of noise. Here the reply is
generated once and stored; every later run is forced through the same tokens and only its speed differs.

  tools/gpu_run.sh 110 python3 tools/bench_forced.py /tmp/texts.json                 first run: generates the texts
  AE_DF_CALIB=0 tools/gpu_run.sh 110 python3 tools/bench_forced.py /tmp/texts.json   same texts, another setting
  AE_LIB=/path/to/other/libampere_engine.so ...                                      same texts, another build
"""
import collections, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ampere.native.gen as G  # noqa: E402
from ampere.native.sampling import Sampler, SamplingParams  # noqa: E402
from ampere.native.server import Model  # noqa: E402

MODEL = "/home/rat/models/Qwen4-35B-A3B-UD-Q4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
DRAFT = os.path.expanduser("~/models-ampere/Qwen4-35B-A3B-DFlash2-Q8_0.gguf")
HOT = os.path.expanduser("~/.cache/ampere/qwen4_35b_a3b-Qwen4-35B-A3B-UD-IQ4_XS-hot.bin")
PROMPTS = {
    "kotlin": "Write a Kotlin data class for an invoice with line items and a function that computes totals with tax.",
    "bash": "Write a bash script that backs up a directory with rotation, with comments.",
    "react": "Write a React component for a searchable dropdown with keyboard navigation.",
    "dijkstra": "Implement Dijkstra's algorithm in Python with a heap and explain its complexity.",
    "parser": "Write a Python tokenizer for arithmetic expressions and a recursive descent parser.",
    "economy": "Explain inflation and its effects on savings.", "mail": "Write a polite email declining a job offer.",
    "travel": "Plan a three-day trip to Lisbon.", "history": "Summarize the history of the printing press.",
    "advice": "How can I sleep better at night?", "german": "Erkläre mir den Unterschied zwischen Wetter und Klima.",
    "german2": "Schreibe einen Brief an meinen Vermieter wegen einer defekten Heizung."}


class Forced(Sampler):
    """returns the stored tokens; rows are sampled in order up to the first miss, so a running index is the position"""
    toks, i = [], 0

    def sample(self, eng, greedy_tok, history):
        t = Forced.toks[Forced.i] if Forced.i < len(Forced.toks) else 0
        Forced.i += 1
        return t


def main():
    path = sys.argv[1]
    env = {"AE_KV_K": "q8_0", "AE_KV_V": "q4_0", "AE_UBATCH": "4096"}
    if os.path.exists(HOT):
        env["AE_HOT_MAP"] = HOT
    M = Model(MODEL, 16384, 1.3, env=env, dflash2=DRAFT, dflash2_n_max=int(os.environ.get("N_MAX", "7")),
              chat_kwargs={"reasoning_effort": "off"})
    p = SamplingParams(temperature=0.0)
    ids = {c: M.tok.encode(M.chat_prompt({"messages": [{"role": "user", "content": q}]})[0], special=True) for c, q in PROMPTS.items()}
    if not os.path.exists(path):
        with open(path, "w") as f:
            json.dump({c: M.gen.generate(ids[c], p, max_tokens=280).tokens for c in PROMPTS}, f)
    with open(path) as f:
        texts = json.load(f)
    G.Sampler = Forced
    n = ms = 0
    sizes = collections.defaultdict(lambda: [0, 0.0])
    warm = next(iter(PROMPTS))
    for c in [warm] + list(PROMPTS):   # the first one fills the expert cache and is not counted
        Forced.toks, Forced.i = texts[c], 0
        r = M.gen.generate(ids[c], p, max_tokens=len(texts[c]))
        assert r.tokens == texts[c], c
        if warm is not None:
            warm = None
            continue
        n += len(r.tokens); ms += r.predicted_ms
        for k, (cnt, t) in r.launches.items():
            sizes[k][0] += cnt; sizes[k][1] += t
        print(f"{c:9s} {1000 * len(r.tokens) / r.predicted_ms:6.1f} t/s  {len(r.tokens) / sum(v[0] for v in r.launches.values()):.2f} tokens per launch", flush=True)
    print(f"total     {1000 * n / ms:6.1f} t/s; launches by token count (count, ms):", {k: (c, round(t / c, 1)) for k, (c, t) in sorted(sizes.items())}, flush=True)
    M.stopping.set(); M.sched.stop(); M.eng.close()


if __name__ == "__main__":
    main()
