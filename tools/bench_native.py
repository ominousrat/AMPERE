"""Native engine micro-benchmark: one-token decode steps and multi-token verify launches, at a few context lengths,
from one model load. Run it through tools/gpu_run.sh (desktop-safety wrapper):

  tools/gpu_run.sh 600 python3 tools/bench_native.py --ctx-at 512,4096 [--reserve 0.5] [--steps 48]

Reports wall ms per launch (what the generator pays) and the kernel alone (ae_timing) for 1..TMAX tokens.
"""
import argparse, os, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from ampere.native.engine import Engine  # noqa: E402

MODEL = "/home/rat/models/Qwen4-35B-A3B-UD-Q4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
HOT = os.path.expanduser("~/.cache/ampere/qwen4_35b_a3b-Qwen4-35B-A3B-UD-IQ4_XS-hot.bin")
# "The capital of France is" and some more ordinary text ids, repeated to the wanted length
PROMPT = [760, 6511, 314, 9338, 369, 11751, 13, 561, 6511, 314, 9338, 369, 524, 6924, 13, 14833, 11, 279, 6511, 314]


def kernel_ms(t0, t1, n):
    c0, m0 = t0["by_nt"].get(n, (0, 0.0)); c1, m1 = t1["by_nt"].get(n, (0, 0.0))
    return (m1 - m0) / (c1 - c0) if c1 > c0 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--reserve", type=float, default=0.5)
    ap.add_argument("--steps", type=int, default=48)
    ap.add_argument("--ctx-at", default="512", help="context lengths to measure at (comma separated)")
    ap.add_argument("--tmax", type=int, default=0, help="largest verify size (default: the engine's)")
    a = ap.parse_args()
    env = {"AE_HOT_MAP": HOT} if os.path.exists(HOT) and "AE_HOT_MAP" not in os.environ else {}
    e = Engine(a.model, ctx=a.ctx, reserve_gib=a.reserve, env=env)
    tmax = a.tmax or e.verify_max
    done = 0
    tok = None
    for target in [int(x) for x in a.ctx_at.split(",")]:
        need = target - done
        if need > 1:
            ids = (PROMPT * (need // len(PROMPT) + 1))[:need]
            t = time.perf_counter()
            e.batch(ids[:-1], n_out=0)
            tok = e.step(ids[-1], True)
            done += need
            print(f"prefill to {done}: {need} tokens in {1000 * (time.perf_counter() - t):.0f} ms", flush=True)
        for _ in range(8):   # warm-up
            tok = e.step(tok, True); done += 1
        rows = []
        t0 = e.timing(); w = time.perf_counter()
        for _ in range(a.steps):
            tok = e.step(tok, True); done += 1
        wall1 = 1000 * (time.perf_counter() - w) / a.steps
        t1 = e.timing()
        rows.append((1, wall1, kernel_ms(t0, t1, 1)))
        for n in range(2, tmax + 1):
            t0 = e.timing(); w = time.perf_counter()
            for _ in range(a.steps):
                out = e.verify([tok] * n)   # timing only: the drafts are the same token, one is kept
                e.accept(1); tok = out[0]; done += 1
            wall = 1000 * (time.perf_counter() - w) / a.steps
            rows.append((n, wall, kernel_ms(t0, e.timing(), n)))
        print(f"context {done}:")
        for n, wall, k in rows:
            print(f"  {n} tok: {wall:6.2f} ms/launch (kernel {k:6.2f}), {wall / rows[0][1]:.2f}x a step", flush=True)
    st = e.stats()
    tot = st["expert_hits"] + st["expert_misses"]
    print(f"experts: {100.0 * st['expert_hits'] / max(tot, 1):.1f}% from VRAM, {st['promotions']} promotions")
    e.close()


if __name__ == "__main__":
    main()
