"""Native engine front end: tokenizer pre-split, reply parsing, streaming splitter, chat template, sampler (no GPU needed)."""
import glob, os, unittest

from ampere.native.chat import ChatTemplate, StreamSplitter, parse_tool_calls, split_reply
from ampere.native.gen import Generator
from ampere.native.sampling import Sampler, SamplingParams
from ampere.native.tokenizer import pretokenize

MODEL = (glob.glob("/home/rat/models/Qwen4-35B-A3B-UD-Q4_XS/*-00001-of-*.gguf") + glob.glob("/home/rat/models/*Qwen4*-00001-of-*.gguf") + [None])[0]


class TestPretokenize(unittest.TestCase):
    # expected splits of the Qwen 3.5 / 4 regex (checked against the HF tokenizer, see engine/README.md)
    CASES = {
        "Hello world": ["Hello", " world"],
        "I'm here": ["I", "'m", " here"],
        "x  y": ["x", " ", " y"],
        "a\n\nb": ["a", "\n\n", "b"],
        "  \n  hi": ["  \n", " ", " hi"],
        "1234": ["1", "2", "3", "4"],
        "!!! ok": ["!!!", " ok"],
        "end ": ["end", " "],
        "def f():\n    return": ["def", " f", "():\n", "   ", " return"],
    }

    def test_cases(self):
        for s, want in self.CASES.items():
            self.assertEqual(pretokenize(s), want, s)

    def test_roundtrip_concat(self):
        s = "Mixed: Ünïcödé, 日本語, emoji 😀, tabs\t\tand\r\nnewlines  "
        self.assertEqual("".join(pretokenize(s)), s)


@unittest.skipUnless(MODEL, "no Qwen4 GGUF in /home/rat/models")
class TestTokenizerGGUF(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from ampere.native.gguf_meta import read_kv
        from ampere.native.tokenizer import Tokenizer
        cls.kv = read_kv(MODEL); cls.tok = Tokenizer(cls.kv)

    def test_known_ids(self):   # ids the engine was verified with (engine/README.md): "The capital of France is"
        self.assertEqual(self.tok.encode("The capital of France is"), [760, 6511, 314, 9338, 369])

    def test_specials(self):
        ids = self.tok.encode("<|im_start|>user\nhi<|im_end|>")
        self.assertEqual(ids[0], self.tok.id("<|im_start|>")); self.assertEqual(ids[-1], self.tok.id("<|im_end|>"))
        self.assertEqual(self.tok.decode(ids), "<|im_start|>user\nhi<|im_end|>")

    def test_template(self):
        t = ChatTemplate(self.kv["tokenizer.chat_template"])
        s = t.render([{"role": "user", "content": "Hi"}], reasoning_effort="off")
        self.assertTrue(s.endswith("<|im_start|>assistant\n<think></think>"), s)
        s = t.render([{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Yo", "reasoning_content": "r"},
                      {"role": "user", "content": "Again"}], add_generation_prompt=True)
        self.assertIn("<think>r</think>Yo<|im_end|>", s)
        self.assertTrue(s.endswith("<think>"))


class TestReplyParsing(unittest.TestCase):
    def test_split(self):
        self.assertEqual(split_reply("\nthink a bit\n</think>\n\nAnswer.", True), ("think a bit", "Answer.", ""))
        self.assertEqual(split_reply("Answer only", False), ("", "Answer only", ""))
        r, c, tc = split_reply("x</think>Let me call.\n<tool_call>\n<function=f>\n</function>\n</tool_call>", True)
        self.assertEqual((r, c), ("x", "Let me call.")); self.assertTrue(tc.startswith("<tool_call>"))

    def test_tool_calls(self):
        tools = [{"type": "function", "function": {"name": "get", "parameters": {"properties": {"city": {"type": "string"}, "n": {"type": "integer"}}}}}]
        calls = parse_tool_calls("<tool_call>\n<function=get>\n<parameter=city>\n42\n</parameter>\n<parameter=n>\n3\n</parameter>\n</function>\n</tool_call>", tools)
        self.assertEqual(calls[0]["function"]["name"], "get")
        self.assertEqual(calls[0]["function"]["arguments"], '{"city": "42", "n": 3}')

    def test_stream_splitter(self):
        sp = StreamSplitter(True)
        out = []
        for piece in ["\nI think", " hard</th", "ink>\n\nThe ", "answer", " <tool", "_call>\n<function=x>"]:
            out += sp.push(piece)
        out += sp.finish()
        self.assertEqual("".join(p for k, p in out if k == "reasoning"), "I think hard")
        self.assertEqual("".join(p for k, p in out if k == "content"), "The answer ")
        self.assertTrue(sp.tool.startswith("<tool_call>"))


class FakeEngine:
    """greedy token = 7 always; top-k: tokens 0..k-1 with descending logits"""
    n_ctx = 1000; n_vocab = 100

    def __init__(self):
        self.fed = []

    def step(self, t, want=True):
        self.fed.append(t); return 7 if want else -1

    def topk(self, k, temp):
        import math
        lg = [-(i * 0.5) for i in range(k)]
        lse = math.log(sum(math.exp(l / temp) for l in [-(i * 0.5) for i in range(100)]))
        return list(range(k)), lg, lse

    def logits(self):
        import numpy as np
        return -0.5 * np.arange(100, dtype=np.float32)

    def reset(self): self.fed = []
    def save(self, s=0): return 0
    def load(self, s=0): return 0


class FakeTok:
    def token_bytes(self, t): return {7: b"x", 1: b"STOP"}.get(t, b"y")


class TestSamplingAndGen(unittest.TestCase):
    def test_greedy(self):
        self.assertEqual(Sampler(SamplingParams(temperature=0)).sample(FakeEngine(), 7, []), 7)

    def test_topk_seeded(self):
        p = SamplingParams(temperature=1.0, top_k=5, top_p=1.0, seed=3)
        a = [Sampler(p).sample(FakeEngine(), 7, []) for _ in range(3)]
        self.assertEqual(len(set(a)), 1)
        self.assertTrue(0 <= a[0] < 5)

    def test_full_path_penalty(self):
        p = SamplingParams(temperature=0, presence_penalty=10.0)
        self.assertEqual(Sampler(p).sample(FakeEngine(), 0, [0]), 1)   # token 0 penalised away

    def test_generate_stop_string(self):
        g = Generator(FakeEngine(), FakeTok(), stop_ids={99})
        r = g.generate([1, 2, 3], SamplingParams(temperature=0), max_tokens=10, stop=["xxx"])
        self.assertEqual(r.text, ""); self.assertEqual(r.finish_reason, "stop")
        r = g.generate([1, 2, 3], SamplingParams(temperature=0), max_tokens=4)
        self.assertEqual((r.text, r.finish_reason), ("xxxx", "length"))

    def test_prompt_reuse(self):
        e = FakeEngine(); g = Generator(e, FakeTok(), stop_ids={99})
        g.generate([1, 2, 3], SamplingParams(temperature=0), max_tokens=2)
        n = len(e.fed)
        r = g.generate([1, 2, 3, 7, 7, 5], SamplingParams(temperature=0), max_tokens=1)
        self.assertEqual(r.cached, 4)   # history 1 2 3 7 (+7 not fed yet) is a prefix
        self.assertEqual(e.fed[n:], [7, 5])


if __name__ == "__main__":
    unittest.main()


class TestNgramDraft(unittest.TestCase):
    def test_lookup_and_incremental(self):
        from ampere.native.draft import NgramDraft
        d = NgramDraft(max_draft=3)
        h = [1, 2, 3, 4, 5, 6, 9, 9, 1, 2, 3]
        self.assertEqual(d(h), [4, 5, 6])          # "1 2 3" seen before -> what followed
        h += [4]
        self.assertEqual(d(h), [5, 6, 9])          # incremental call, longer match
        self.assertEqual(d([7, 8, 9, 7, 8]), [9, 7, 8])   # a new conversation rebuilds the index
        self.assertEqual(d([5, 6, 7]), [])         # no earlier occurrence

    def test_latest_occurrence_wins(self):
        from ampere.native.draft import NgramDraft
        d = NgramDraft(n_min=2, max_draft=1)
        self.assertEqual(d([1, 2, 3, 1, 2, 4, 1, 2]), [4])


class TestToolHistory(unittest.TestCase):
    def test_string_arguments_render(self):
        from ampere.native.chat import normalize_messages
        msgs = [{"role": "user", "content": "weather?"},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function",
                 "function": {"name": "get_weather", "arguments": "{\"city\": \"Berlin\"}"}}]},
                {"role": "tool", "tool_call_id": "c1", "content": "3 C"}]
        n = normalize_messages(msgs)
        self.assertEqual(n[1]["tool_calls"][0]["function"]["arguments"], {"city": "Berlin"})
        self.assertEqual(msgs[1]["tool_calls"][0]["function"]["arguments"], "{\"city\": \"Berlin\"}")   # input untouched
        self.assertEqual(normalize_messages([{"role": "assistant", "tool_calls": [{"function": {"name": "f", "arguments": ""}}]}])[0]
                         ["tool_calls"][0]["function"]["arguments"], {})
        self.assertEqual(normalize_messages([{"role": "assistant", "tool_calls": [{"function": {"name": "f", "arguments": "oops"}}]}])[0]
                         ["tool_calls"][0]["function"]["arguments"], {"arguments": "oops"})


class TestAdaptiveDraft(unittest.TestCase):
    def test_draft_length_from_acceptance(self):
        from ampere.native.draft import best_draft_len
        self.assertEqual(best_draft_len(0.15, 3), 0)   # chat-like: verification costs more than it saves
        self.assertEqual(best_draft_len(0.38, 3), 1)
        self.assertEqual(best_draft_len(0.9, 3), 3)    # repetitive text: long drafts
        self.assertEqual(best_draft_len(0.9, 1), 1)

    def test_backs_off_and_probes(self):
        from ampere.native.draft import AdaptiveDraft

        class Always:
            last_n = 2
            def __call__(self, hist): return [1, 2, 3]
        a = AdaptiveDraft(Always(), probe=4)
        self.assertEqual(len(a([0])), 1)               # prior 0.5 -> one token
        for _ in range(20):                            # nothing ever stands
            d = a([0])
            if d: a.feedback(len(d), 0)
        self.assertLess(a.p[2], 0.25)                 # below the break-even point: no drafts but probes
        calls = [len(a([0])) for _ in range(8)]
        self.assertEqual(calls.count(1), 2)            # only the probes draft
        for _ in range(30):                            # text turns repetitive
            d = a([0])
            if d: a.feedback(len(d), len(d))
        self.assertEqual(len(a([0])), 3)


class TestLiveTimings(unittest.TestCase):
    def test_live_counts_while_streaming(self):
        from ampere.native.gen import Generator
        from ampere.native.sampling import SamplingParams
        g = Generator(FakeEngine(), FakeTok(), stop_ids=[1])
        seen = []
        p = SamplingParams(); p.temperature = 0
        g.generate([3, 4], p, max_tokens=5, on_token=lambda t, s: seen.append(g.live.timings()["predicted_n"]) or True)
        self.assertTrue(seen and seen[0] >= 1 and seen == sorted(seen))   # counts grow during the stream
        self.assertIn("predicted_per_second", g.live.timings())


class TestLaunchCost(unittest.TestCase):
    def test_relative_cost(self):
        from ampere.native.draft import LaunchCost, VERIFY_COST
        c = LaunchCost(4)
        self.assertEqual(c.relative(), VERIFY_COST)       # nothing measured: the table
        c.add(1, 10.0); c.add(2, 30.0)
        r = c.relative()
        self.assertEqual(r[0], 1.0); self.assertAlmostEqual(r[1], 3.0)
        self.assertEqual(r[2], VERIFY_COST[2])            # not measured yet: the table
        c.add(1, 20.0)                                    # exponential average
        self.assertAlmostEqual(c.ms[0], 11.0)

    def test_expensive_verify_stops_drafting(self):
        from ampere.native.draft import AdaptiveDraft

        class Always:
            last_n = 3
            def __call__(self, hist): return [1, 2, 3]
        a = AdaptiveDraft(Always(), prior=0.6, probe=100)
        self.assertGreater(len(a([0])), 0)                # the default table: drafting pays at 60 %
        a.set_cost((1.0, 2.5, 3.5, 4.5))                  # a machine where 2 tokens cost 2.5 steps
        self.assertEqual(a([0]), [])


class FakeVerifyEngine(FakeEngine):
    verify_max = 4

    def verify(self, toks):
        self.fed += toks; return [7] * len(toks)

    def verify_select(self, i): pass
    def accept(self, m): pass


class TestGeneratorLaunches(unittest.TestCase):
    def test_records_launches_and_feeds_cost(self):
        class Spec:
            def __init__(self): self.costs = []
            def __call__(self, hist): return [7, 7]
            def set_cost(self, c): self.costs.append(c)
            def feedback(self, n, a): pass
        spec = Spec()
        g = Generator(FakeVerifyEngine(), FakeTok(), stop_ids={99}, spec=spec)
        p = SamplingParams(); p.temperature = 0
        r = g.generate([3, 4], p, max_tokens=9)
        self.assertIn(3, r.launches)                      # token + 2 drafts per launch
        self.assertEqual(r.draft_n_accepted, r.draft_n)   # the fake's greedy token is the draft
        self.assertTrue(spec.costs)
        self.assertGreater(g.cost.n[2], 0)


class TestPerfSummary(unittest.TestCase):
    def test_breakdown(self):
        import contextlib, io
        from ampere.native.gen import Result
        from ampere.native.server import log_perf, perf_summary
        r = Result(); r.predicted_ms = 1000.0; r.launches = {1: [40, 640.0], 2: [10, 240.0]}
        t0 = {"launches": 5, "kernel_ms": 50.0, "inputs_ms": 1.0, "cache_ms": 1.0, "by_nt": {1: (5, 50.0), 2: (0, 0.0)}}
        t1 = {"launches": 55, "kernel_ms": 850.0, "inputs_ms": 11.0, "cache_ms": 6.0, "by_nt": {1: (45, 600.0), 2: (10, 250.0)}}
        s0 = {"expert_hits": 0, "expert_misses": 0, "promotions": 0}
        s1 = {"expert_hits": 980, "expert_misses": 20, "promotions": 3}
        clk = {"samples": 4, "sclk_avg": 2700.0, "sclk_min": 2500, "sclk_max": 2800, "mclk_avg": 1258.0, "mclk_min": 1258, "busy_avg": 99.0}
        p = perf_summary(r, t0, t1, s0, s1, clk)
        self.assertAlmostEqual(p["kernel_ms"], 16.0)       # 800 ms over 50 launches
        self.assertAlmostEqual(p["host_ms"], 4.0)          # (1000 - 800) / 50
        self.assertAlmostEqual(p["launches"][1]["kernel_ms"], 13.75)
        self.assertAlmostEqual(p["launches"][2]["kernel_ms"], 25.0)
        self.assertAlmostEqual(p["experts_vram_pct"], 98.0)
        self.assertAlmostEqual(p["experts_ram_per_launch"], 0.4)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            log_perf(7, p)
        self.assertIn("kernel 16.0 ms", out.getvalue()); self.assertIn("GPU clock 2700 MHz", out.getvalue())
        self.assertIsNone(perf_summary(Result(), None, None, None, None, None).get("kernel_ms"))   # an old library


class TestGpuMonitor(unittest.TestCase):
    def test_reads_current_clock(self):
        import tempfile, time
        from ampere.native.gpumon import GpuMonitor
        with tempfile.TemporaryDirectory() as d:
            for name, text in (("pp_dpm_sclk", "0: 500Mhz \n1: 2650Mhz *\n2: 2780Mhz \n"),
                               ("pp_dpm_mclk", "0: 96Mhz \n5: 1258Mhz *\n"), ("gpu_busy_percent", "97\n")):
                with open(os.path.join(d, name), "w") as f:
                    f.write(text)
            m = GpuMonitor(None, period=0.01); m.dir, m.ok = d, True
            m.start(); time.sleep(0.15); s = m.stop()
            self.assertEqual((s["sclk_min"], s["sclk_max"], s["mclk_min"], s["busy_avg"]), (2650, 2650, 1258, 97))
        self.assertIsNone(GpuMonitor(None).stop())        # no GPU found: nothing sampled


class TestShutdown(unittest.TestCase):
    def test_waits_for_running_request(self):
        import signal, threading, time
        from ampere.native.server import shutdown_engine
        events = []

        class Eng:
            def close(self): events.append("close")

        class M:
            lock = threading.Lock(); stopping = threading.Event(); eng = Eng()

        def request():
            with M.lock:
                while not M.stopping.is_set():       # generating
                    time.sleep(0.01)
                time.sleep(0.05); events.append("launch done")   # its last launch ends after the stop request
        th = threading.Thread(target=request); th.start(); time.sleep(0.05)
        saved = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)}
        try:
            self.assertTrue(shutdown_engine(M, timeout=5))
        finally:
            for s, h in saved.items():
                signal.signal(s, h)
        th.join()
        self.assertEqual(events, ["launch done", "close"])
        self.assertFalse(M.lock.acquire(blocking=False))   # kept: no queued request starts on a closed engine

    def test_closed_engine_raises(self):
        from ampere.native.engine import Engine, EngineError
        e = object.__new__(Engine); e.e = None
        for call in (lambda: e.step(1), lambda: e.stats(), lambda: e.verify([1, 2]), lambda: e.timing()):
            with self.assertRaises(EngineError):
                call()
