#!/usr/bin/env python3
"""Python front end for the AMPERE engine (libampere_engine.so): tokenizer, chat prompt, streaming greedy decode.

    python engine/ampere_engine.py -m MODEL.gguf "Explain RDNA4 in two sentences."        # chat, thinking off
    python engine/ampere_engine.py -m MODEL.gguf --think "..."                            # chat, thinking on
    python engine/ampere_engine.py -m MODEL.gguf --raw "The capital of France is"         # plain completion
    python engine/ampere_engine.py -m MODEL.gguf --bench PROMPTS.txt -n 512               # one prompt per line

Needs the `tokenizers` package (the convert venv in ~/.cache/ampere has it). Greedy decoding only.
"""
import argparse, ctypes, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
DEF_TOK = os.path.expanduser("~/models-ampere/src/Qwen4-35B-A3B-DFlash2-target/tokenizer-compat/tokenizer.json")
IM_START, IM_END, EOT = "<|im_start|>", "<|im_end|>", "<|endoftext|>"


class Engine:
    def __init__(self, model, ctx=4096, reserve=2.5, lib=None):
        # the RX 9060 XT only: ROCm also enumerates the iGPU
        os.environ.setdefault("HIP_VISIBLE_DEVICES", "0")
        os.environ.setdefault("ROCR_VISIBLE_DEVICES", "0")
        self.lib = ctypes.CDLL(lib or os.path.join(HERE, "build", "libampere_engine.so"))
        L = self.lib
        L.ae_load.restype = ctypes.c_void_p
        L.ae_load.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_double]
        L.ae_step.restype = ctypes.c_int
        L.ae_step.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        L.ae_reset.argtypes = [ctypes.c_void_p]
        L.ae_free.argtypes = [ctypes.c_void_p]
        L.ae_n_past.restype = ctypes.c_int
        L.ae_n_past.argtypes = [ctypes.c_void_p]
        self.e = L.ae_load(model.encode(), ctx, reserve)
        if not self.e:
            raise RuntimeError("ae_load failed (see stderr)")

    def step(self, tok, want=True):
        r = self.lib.ae_step(self.e, tok, 1 if want else 0)
        if r < -1:
            raise RuntimeError("ae_step failed (see stderr)")
        return r

    def reset(self):
        self.lib.ae_reset(self.e)

    def close(self):
        if self.e:
            self.lib.ae_free(self.e)
            self.e = None


def chat_prompt(user, think):
    return f"{IM_START}user\n{user}{IM_END}\n{IM_START}assistant\n<think>" + ("" if think else "</think>")


def generate(eng, tok, ids, n, stop_ids, out=sys.stdout):
    """Feeds ids (one token per step: no batched prefill yet), then decodes up to n tokens greedily, streaming text."""
    t0 = time.perf_counter()
    nxt = -1
    for i, t in enumerate(ids):
        nxt = eng.step(t, i + 1 == len(ids))
    t1 = time.perf_counter()
    gen, text = [], ""
    while len(gen) < n and nxt not in stop_ids:
        gen.append(nxt)
        if out is not None:
            s = tok.decode(gen, skip_special_tokens=False)
            out.write(s[len(text):]); out.flush(); text = s
        if len(gen) == n:
            break
        nxt = eng.step(nxt, True)
    t2 = time.perf_counter()
    return gen, len(ids) / max(t1 - t0, 1e-9), max(len(gen) - 1, 0) / max(t2 - t1, 1e-9)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-m", "--model", required=True)
    ap.add_argument("prompt", nargs="?", default="")
    ap.add_argument("-n", type=int, default=512, help="max new tokens")
    ap.add_argument("-c", "--ctx", type=int, default=4096)
    ap.add_argument("--reserve", type=float, default=2.5, help="VRAM left free for the desktop (GiB)")
    ap.add_argument("--tokenizer", default=DEF_TOK)
    ap.add_argument("--raw", action="store_true", help="plain completion, no chat template")
    ap.add_argument("--think", action="store_true", help="chat with thinking on")
    ap.add_argument("--bench", help="file with one prompt per line: report t/s per prompt and the mean")
    a = ap.parse_args()

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(a.tokenizer)
    stop = {tok.token_to_id(IM_END), tok.token_to_id(EOT)}
    eng = Engine(a.model, a.ctx, a.reserve)
    try:
        prompts = [l.strip() for l in open(a.bench)] if a.bench else [a.prompt]
        prompts = [p for p in prompts if p]
        res = []
        for p in prompts:
            text = p if a.raw else chat_prompt(p, a.think)
            ids = tok.encode(text, add_special_tokens=False).ids
            eng.reset()
            gen, pp, tg = generate(eng, tok, ids, a.n, stop, None if a.bench else sys.stdout)
            res.append((len(ids), len(gen), pp, tg))
            if a.bench:
                print(f"{len(ids):5d} prompt tok {pp:7.1f} t/s | {len(gen):5d} gen tok {tg:7.2f} t/s | {p[:60]}", flush=True)
            else:
                print(f"\n\n[prompt {len(ids)} tok {pp:.1f} t/s, gen {len(gen)} tok {tg:.2f} t/s]", file=sys.stderr)
        if a.bench and res:
            tot_g = sum(r[1] for r in res); tot_t = sum(r[1] / r[3] for r in res if r[3] > 0)
            print(f"mean decode {sum(r[3] for r in res) / len(res):.2f} t/s (token-weighted {tot_g / tot_t:.2f}), "
                  f"mean prompt {sum(r[2] for r in res) / len(res):.1f} t/s, {len(res)} prompts")
    finally:
        eng.close()


if __name__ == "__main__":
    main()
