"""Native engine front end: tokenizer pre-split, reply parsing, streaming splitter, chat template, sampler (no GPU needed)."""
import glob, json, os, unittest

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


class TestMistralFormat(unittest.TestCase):
    """NemoChonk: its pre-tokenizer and its reply format"""
    MODEL = "/home/rat/models/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf"

    def test_pretokenizer(self):
        from ampere.native.tokenizer import pretokenize_tekken as f
        self.assertEqual(f("HelloWorld XMLHttp"), ["Hello", "World", " XMLHttp"])
        self.assertEqual(f("1234567 12"), ["1", "234", "567", " ", "12"])
        self.assertEqual(f("a/b //x\n"), ["a", "/b", " //", "x", "\n"])
        self.assertEqual(f("  a\n\n  b"), [" ", " a", "\n\n", " ", " b"])
        for t in ("", " ", "\u00c9AB \u00e9x", "x\u0301! \u0301", "a\r\n\t b  "):
            self.assertEqual("".join(f(t)), t)

    @unittest.skipUnless(os.path.exists(MODEL), "NemoChonk not present")
    def test_ids_match_llama_cpp(self):   # ids from llama-server's /tokenize, 2026-12-22
        from ampere.native.gguf_meta import read_kv
        from ampere.native.tokenizer import Tokenizer
        t = Tokenizer(read_kv(self.MODEL))
        for text, ids in (("a/b/c //comment\n/* x */\n\n  }\n}\n", [1097, 7102, 5554, 1923, 21759, 1010, 9759, 1875, 15004, 1032, 1865, 1869]),
                          ("  leading\n\n\n   indented\t\ttabs \r\n crlf\r\n\r\nend   ", [1032, 15784, 2733, 1256, 2648, 59215, 1009, 1009, 92463, 1032, 1013, 1010, 3529, 24407, 1013, 1010, 1013, 1010, 1459, 1284]),
                          ("\u00bc \u00b2 \u2167 \u0663\u0664\u0665 12345678901", [3555, 1032, 2983, 1032, 54106, 1167, 1032, 11081, 141839, 1032, 1690, 20500, 26331, 22389]),
                          ("_under_score __init__ $var @user #tag", [1095, 12317, 30371, 6044, 4555, 2075, 1380, 3308, 2238, 2837, 2391, 16416])):
            self.assertEqual(t.encode(text, special=False, add_bos=False), ids)
        self.assertEqual(t.encode("hi [INST]x[/INST]"), [1, 4420, 1032, 3, 1120, 4])

    def test_replies(self):
        from ampere.native.chat import MISTRAL, QWEN, reply_format
        self.assertIs(reply_format("{{ '[THINK]' }}{{ '[TOOL_CALLS]' }}"), MISTRAL); self.assertIs(reply_format("<think>"), QWEN); self.assertIs(reply_format(None), QWEN)
        text = '[THINK]hm[/THINK]Reading.[TOOL_CALLS]read[ARGS]{"path": "a.txt"}[TOOL_CALLS]ls[ARGS]{}'
        r, c, tc = split_reply(text, False, MISTRAL); self.assertEqual((r, c), ("hm", "Reading."))
        self.assertEqual([(x["function"]["name"], x["function"]["arguments"]) for x in parse_tool_calls(tc)], [("read", '{"path": "a.txt"}'), ("ls", "{}")])
        self.assertEqual(parse_tool_calls('[TOOL_CALLS]read[ARGS]{"path": "a'), [])      # cut off
        self.assertEqual(split_reply("[THINK]still going", False, MISTRAL), ("still going", "", ""))
        self.assertEqual(split_reply("plain", False, MISTRAL), ("", "plain", ""))
        for size in (1, 3, 100):
            sp = StreamSplitter(False, MISTRAL); out = []
            for i in range(0, len(text), size): out += sp.push(text[i:i + size])
            out += sp.finish()
            self.assertEqual(["".join(p for k, p in out if k == kind) for kind in ("reasoning", "content")], ["hm", "Reading."]); self.assertEqual(sp.tool, tc)
        sp = StreamSplitter(False, MISTRAL); self.assertEqual("".join(p for _, p in sp.push("[TH") + sp.push("e] x") + sp.finish()), "[THe] x")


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


class TestHostDequant(unittest.TestCase):
    """engine/src/hostquant.hpp against ggml's own decoders, bit by bit."""
    TYPES = {2: ("q4_0", 18, 32), 16: ("iq2_xxs", 66, 256), 17: ("iq2_xs", 74, 256), 18: ("iq3_xxs", 98, 256),
             21: ("iq3_s", 110, 256), 22: ("iq2_s", 82, 256), 29: ("iq1_m", 56, 256),
             12: ("q4_K", 144, 256), 13: ("q5_K", 176, 256), 14: ("q6_K", 210, 256), 23: ("iq4_xs", 136, 256)}

    def test_matches_ggml(self):
        import ctypes, glob, os, random, shutil, struct, subprocess, tempfile
        root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
        libs = sorted(glob.glob(os.path.join(root, "build", "*", "bin", "libggml-base.so")))
        if not libs or not shutil.which("c++"): self.skipTest("needs c++ and a llama.cpp build")
        ggml = ctypes.CDLL(libs[0]); rng = random.Random(1); nb = 512
        with tempfile.TemporaryDirectory() as d:
            src, lib = os.path.join(d, "d.cpp"), os.path.join(d, "d.so")
            with open(src, "w") as f: f.write('#include "hostquant.hpp"\nextern "C" void deq(uint32_t t, const uint8_t * s, float * y, int n) { hq::deq_row(t, s, y, n); }\n')
            subprocess.run(["c++", "-O1", "-std=c++20", "-shared", "-fPIC", "-I", os.path.join(root, "engine", "src"), src, "-o", lib], check=True)
            ours = ctypes.CDLL(lib)
            for t, (name, size, qk) in self.TYPES.items():
                data = bytearray(rng.randbytes(nb * size))
                for b in range(nb):   # a finite scale; q6_K keeps it at the end, iq1_m spreads it over 4 nibbles
                    if t == 29: data[b * size + 55] = data[b * size + 55] & 0x0f | 0x20
                    else: struct.pack_into("<e", data, b * size + (208 if t == 14 else 0), rng.uniform(-2, 2))
                    if t in (12, 13): struct.pack_into("<e", data, b * size + 2, rng.uniform(-2, 2))
                n = nb * qk; a, r = (ctypes.c_float * n)(), (ctypes.c_float * n)(); raw = bytes(data)
                ours.deq(ctypes.c_uint32(t), raw, a, ctypes.c_int(n))
                getattr(ggml, "dequantize_row_" + name)(raw, r, ctypes.c_int64(n))
                self.assertTrue(any(r)); self.assertEqual(list(a), list(r), name)


class TestSameModelFiles(unittest.TestCase):
    def test_lookup(self):
        import os, tempfile
        from ampere.native.__main__ import _of_model
        with tempfile.TemporaryDirectory() as d:
            for n in ("Q-35B-A.imatrix.gguf", "Other-B.imatrix.gguf"): open(os.path.join(d, n), "w").close()
            look = lambda stem, base: _of_model(d, "", stem, ".imatrix.gguf", base)
            self.assertEqual(look("Q-35B-A", "Q-35B"), os.path.join(d, "Q-35B-A.imatrix.gguf"))   # its own
            self.assertEqual(look("Q-35B-B", "Q-35B"), os.path.join(d, "Q-35B-A.imatrix.gguf"))   # another quantization
            self.assertIsNone(look("Q-3-B", "Q-3")); self.assertIsNone(look("Q-35B-B", None))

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


class TestLoopGuard(unittest.TestCase):
    @staticmethod
    def ex(arg, result, i=0, role="tool"):
        a = {"role": "assistant", "content": "", "tool_calls": [{"id": f"c{i}", "function": {"name": "f", "arguments": json.dumps({"x": arg})}}]}
        return [a, {"role": role, "tool_call_id": f"c{i}", "content": result}]

    def n(self, *exs):
        from ampere.native.chat import repeated_exchange
        return repeated_exchange([{"role": "user", "content": "go"}] + [m for e in exs for m in e])

    def test_detects(self):
        a, b = self.ex(1, "err", 1), self.ex(1, "err", 2)
        self.assertEqual(self.n(a), 0)
        self.assertEqual(self.n(a, b), 2)                                   # call ids differ, still the same
        o = self.ex(2, "ok")
        self.assertEqual(self.n(a, o, b), 0)                                # test, edit, test: normal work
        self.assertEqual(self.n(a, o, a, o, a), 3)                          # going in circles
        self.assertEqual(self.n(a, a, o), 0)                                # got out by itself

    def test_leaves_normal_chats_alone(self):
        self.assertEqual(self.n(self.ex(1, "10%"), self.ex(1, "20%"), self.ex(1, "30%")), 0)   # polling
        u = self.ex(1, "again", role="user")
        self.assertEqual(self.n(u, u), 0); self.assertEqual(self.n(u, u, u), 3)
        from ampere.native.chat import break_loop
        for m in ([], [{"role": "user", "content": "hi"}]):
            self.assertIs(break_loop(m)[0], m)

    def test_note(self):
        from ampere.native.chat import break_loop
        for c in ("err", [{"type": "text", "text": "err"}], None):
            msgs = self.ex(1, c) * 2; before = json.dumps(msgs)
            out, n = break_loop(msgs)
            self.assertEqual(n, 2); self.assertEqual(json.dumps(msgs), before)   # the request is not changed
            self.assertIn("Do not send it again", json.dumps(out[-1])); self.assertEqual(out[:-1], msgs[:-1])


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


class TestExpertsPerToken(unittest.TestCase):
    def _env(self, *args):
        """what `python3 -m ampere.native serve MODEL args` hands to the engine's environment"""
        import argparse
        from unittest import mock
        from ampere.native import __main__ as cli
        a = argparse.ArgumentParser(); cli.add_args(a)
        kv = {"general.architecture": "qwen4exp", "qwen4exp.expert_count": 256, "qwen4exp.expert_used_count": 8}
        with mock.patch("ampere.native.server.Model") as model, mock.patch("ampere.native.gguf_meta.read_kv", return_value=kv):
            cli.open_model(a.parse_args(["m.gguf", *args]))
        return model.call_args.kwargs["env"]

    def test_handed_to_the_engine(self):
        self.assertEqual(self._env("--experts-per-token", "6")["AE_EXPERTS_PER_TOKEN"], "6")
        self.assertNotIn("AE_EXPERTS_PER_TOKEN", self._env())
        self.assertEqual(self._env("--experts-per-token", "12")["AE_EXPERTS_PER_TOKEN"], "12")
        with self.assertRaisesRegex(SystemExit, "choose 1 to 16"):
            self._env("--experts-per-token", "17")

    def test_info_reads_new_and_old_libraries(self):
        from types import SimpleNamespace
        from ampere.native.engine import Engine
        for n in (5, 6):   # an older library writes 5 values
            def ae_info(_, a, n=n):
                for i in range(n): a[i] = i + 1
            e = object.__new__(Engine); e.e = 1; e.lib = SimpleNamespace(ae_info=ae_info, ae_free=lambda _: None)
            self.assertEqual(e.info().get("experts_per_token"), 6 if n == 6 else None)
            self.assertEqual(e.info()["cold_experts"], 5)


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


class FakeMultiSlotEngine:
    """Deterministic multi-slot engine: each sequence produces tokens derived solely from its own fed history."""
    n_ctx = 512
    n_vocab = 64
    verify_max = 1

    def __init__(self, n_slots=4, delay=0.0):
        self.n_slots = n_slots
        self.active_slot = 0
        self.delay = delay
        self.seqs = [[] for _ in range(n_slots)]
        self.ckpts = {}
        self.switch_log = []
        self._launches = 0

    def select_slot(self, slot):
        assert 0 <= slot < self.n_slots
        if slot != self.active_slot:
            self.active_slot = slot
            self.switch_log.append(slot)

    def _next_tok(self):
        seq = self.seqs[self.active_slot]
        # Deterministic function of the slot's full token sequence (catches any cross-slot leakage).
        h = 0
        for i, t in enumerate(seq):
            h = (h * 31 + t + i) % 50
        return 10 + h

    def step(self, t, want=True):
        if self.delay:
            import time
            time.sleep(self.delay)
        self.seqs[self.active_slot].append(int(t))
        self._launches += 1
        return self._next_tok() if want else -1

    def batch(self, toks, n_out=0):
        for t in toks:
            self.seqs[self.active_slot].append(int(t))
        return []

    def reset(self):
        self.seqs[self.active_slot] = []

    def save(self, slot=0):
        self.ckpts[slot] = list(self.seqs[self.active_slot])
        return 0

    def load(self, slot=0):
        if slot not in self.ckpts:
            return -1
        self.seqs[self.active_slot] = list(self.ckpts[slot])
        return len(self.seqs[self.active_slot])

    def logits(self):
        import numpy as np
        arr = np.full(self.n_vocab, -10.0, dtype=np.float32)
        arr[self._next_tok()] = 10.0
        return arr

    def timing(self):
        return {"launches": self._launches, "kernel_ms": float(self._launches), "inputs_ms": 0.0, "cache_ms": 0.0,
                "by_nt": {1: (self._launches, float(self._launches))}}

    def stats(self):
        return {"expert_hits": self._launches * 10, "expert_misses": 0, "promotions": 0, "steps": self._launches}

    def close(self):
        pass


class FakeAlphaTok:
    def token_bytes(self, t):
        return chr(65 + (t % 26)).encode()


def _ref_tokens(prompt, max_tokens):
    e = FakeMultiSlotEngine(n_slots=1)
    g = Generator(e, FakeAlphaTok(), stop_ids={99})
    r = g.generate(prompt, SamplingParams(temperature=0), max_tokens=max_tokens)
    return r.tokens


class TestMultiUserScheduler(unittest.TestCase):
    def _make_sched(self, n_slots=2, delay=0.002):
        import threading
        from ampere.native.server import Scheduler
        eng = FakeMultiSlotEngine(n_slots=n_slots, delay=delay)
        gens = [Generator(eng, FakeAlphaTok(), stop_ids={99}, slot_id=s) for s in range(n_slots)]
        lock = threading.Lock()
        stopping = threading.Event()
        return eng, gens, lock, stopping, Scheduler(None, eng, gens, lock, stopping, gpumon=None, quantum=2, prefill_chunk=4)

    def _run_job(self, sched, prompt, max_tokens=16, on_token=None, cache=True):
        job = sched.submit(prompt, SamplingParams(temperature=0), max_tokens=max_tokens, stop=(), cache=cache)
        seen = []
        while True:
            item = job.out_q.get(timeout=5.0)
            if item[0] == "token":
                seen.append(item[1])
                if on_token and on_token(item[1], item[2]) is False:
                    job.cancelled.set()
                    sched.wake()
                    return None, seen
            elif item[0] == "done":
                return item[1], seen
            elif item[0] == "error":
                raise item[1]

    def test_concurrent_users_match_single_and_interleave(self):
        import threading
        eng, gens, lock, stopping, sched = self._make_sched(n_slots=2, delay=0.002)
        prompts = [[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11]]
        refs = [_ref_tokens(p, 14) for p in prompts]
        results = [None, None]
        def worker(i):
            results[i], _ = self._run_job(sched, prompts[i], max_tokens=14)
        try:
            ths = [threading.Thread(target=worker, args=(i,)) for i in range(2)]
            for t in ths: t.start()
            for t in ths: t.join(timeout=5.0)
        finally:
            sched.stop(timeout=5.0)
        self.assertEqual([r.tokens for r in results], refs)
        self.assertGreaterEqual(len(eng.switch_log), 2)   # actually interleaved across slots

    def test_queuing_more_requests_than_slots(self):
        import threading
        eng, gens, lock, stopping, sched = self._make_sched(n_slots=2, delay=0.001)
        prompts = [[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]]
        refs = [_ref_tokens(p, 8) for p in prompts]
        results = [None] * 4
        def worker(i):
            results[i], _ = self._run_job(sched, prompts[i], max_tokens=8)
        try:
            ths = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
            for t in ths: t.start()
            for t in ths: t.join(timeout=5.0)
        finally:
            sched.stop(timeout=5.0)
        self.assertEqual([r.tokens for r in results], refs)

    def test_prefix_cache_slot_affinity(self):
        eng, gens, lock, stopping, sched = self._make_sched(n_slots=2, delay=0.0)
        try:
            pA1 = [1, 2, 3, 4, 5]
            pB1 = [20, 21, 22, 23, 24]
            rA1, _ = self._run_job(sched, pA1, max_tokens=4)
            rB1, _ = self._run_job(sched, pB1, max_tokens=4)
            pA2 = pA1 + rA1.tokens + [30, 31]
            pB2 = pB1 + rB1.tokens + [40, 41]
            rA2, _ = self._run_job(sched, pA2, max_tokens=4)
            rB2, _ = self._run_job(sched, pB2, max_tokens=4)
        finally:
            sched.stop(timeout=5.0)
        self.assertGreater(rA2.cached, 0)
        self.assertGreater(rB2.cached, 0)
        self.assertEqual(rA2.tokens, _ref_tokens(pA2, 4))
        self.assertEqual(rB2.tokens, _ref_tokens(pB2, 4))

    def test_http_stats_does_not_enter_the_engine(self):
        # reading the counters makes the engine run its cache bookkeeping: a race when an HTTP thread does it mid-launch
        import json, threading, types, urllib.request
        from http.server import ThreadingHTTPServer
        from ampere.native.server import Scheduler, make_handler
        eng, gens, lock, stopping, _ = self._make_sched(n_slots=1, delay=0.002)
        callers = []
        def stats():
            callers.append(threading.current_thread().name)
            return {"expert_hits": 3 * len(callers), "expert_misses": len(callers), "promotions": 0}
        eng.stats, eng.info = stats, lambda: {}
        sched = Scheduler(None, eng, gens, lock, stopping, gpumon=None, quantum=2, prefill_chunk=4)
        self.assertEqual(len(callers), 1)                # read once before the first request, so /stats always has an answer
        M = types.SimpleNamespace(eng=eng, sched=sched, lock=lock, name="m", requests=0, n_slots=1, last={})
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(M))
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        try:
            job = threading.Thread(target=self._run_job, args=(sched, [1, 2, 3, 4, 5]), kwargs={"max_tokens": 14}); job.start()
            seen = []
            while job.is_alive() or not seen:
                with urllib.request.urlopen(f"http://127.0.0.1:{httpd.server_address[1]}/stats", timeout=5) as r:
                    seen.append(json.load(r))
            job.join(timeout=5.0)
        finally:
            sched.stop(timeout=5.0); httpd.shutdown(); httpd.server_close()
        self.assertGreater(len(callers), 1)
        self.assertEqual(set(callers[1:]), {"ae-sched"})
        self.assertEqual({s["expert_cache_hit_rate"] for s in seen}, {0.75})

    def test_http_usage_reports_the_prompt_cache(self):
        # agents (pi, OpenAI clients) read usage.prompt_tokens_details, not our timings.cache_n
        import json, threading, types, urllib.request
        from http.server import ThreadingHTTPServer
        from ampere.native.server import make_handler
        eng, gens, lock, stopping, sched = self._make_sched(n_slots=1, delay=0.0)
        M = types.SimpleNamespace(eng=eng, sched=sched, lock=lock, name="m", requests=0, n_slots=1, last={}, tok=gens[0].tok,
                                  params=lambda body: SamplingParams(temperature=0))
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(M))
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        def ask(ids, **kw):
            r = urllib.request.Request(f"http://127.0.0.1:{httpd.server_address[1]}/v1/completions",
                                       json.dumps({"prompt": ids, "max_tokens": 1, **kw}).encode(), {"Content-Type": "application/json"})
            with urllib.request.urlopen(r, timeout=5) as f: return json.load(f)["usage"]
        try:
            first, second, off = ask([1, 2, 3, 4, 5]), ask([1, 2, 3, 4, 5, 6, 7, 8]), ask([1, 2, 3, 4, 5, 6, 7, 8, 9], cache_prompt=False)
        finally:
            sched.stop(timeout=5.0); httpd.shutdown(); httpd.server_close()
        self.assertEqual(first["prompt_tokens_details"], {"cached_tokens": 0, "cache_write_tokens": 5})
        d = second["prompt_tokens_details"]
        self.assertGreater(d["cached_tokens"], 0); self.assertEqual(d["cached_tokens"] + d["cache_write_tokens"], 8)
        self.assertEqual((second["prompt_tokens"], second["total_tokens"]), (8, 9))
        self.assertEqual(off["prompt_tokens_details"], {"cached_tokens": 0, "cache_write_tokens": 0})

    def test_live_speed_inside_a_long_prompt(self):
        # one 1.6 s batch at 1,000 tokens/s: /live/stream must show it moving every half second, not only when it ends
        import json, threading, time, types, urllib.request
        from http.server import ThreadingHTTPServer
        from ampere.native.server import make_handler
        eng, gens, lock, stopping, sched = self._make_sched(n_slots=1, delay=0.0)
        eng.n_ctx, state, batch = 4096, {"t": None, "done": 0}, eng.batch
        def slow_batch(toks, n_out=1):
            state["t"] = time.perf_counter(); time.sleep(len(toks) / 1000); state["t"] = None; state["done"] += len(toks)
            return batch(toks, n_out)
        eng.batch = slow_batch
        eng.progress = lambda: state["done"] + (1000 * (time.perf_counter() - state["t"]) if state["t"] else 0)
        M = types.SimpleNamespace(eng=eng, sched=sched, lock=lock, name="m", requests=0, n_slots=1, last={})
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(M)); url = f"http://127.0.0.1:{httpd.server_address[1]}/live"
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        seen = []
        try:
            job = threading.Thread(target=self._run_job, args=(sched, [1 + i % 9 for i in range(1601)]), kwargs={"max_tokens": 4}); job.start()
            with urllib.request.urlopen(url + "/stream", timeout=5) as f:
                while len(seen) < 6:
                    l = f.readline()
                    if l.startswith(b"data: "): seen.append((time.perf_counter(), json.loads(l[6:])))
            job.join(timeout=5.0)
            # done: the sample after the one with the last tokens is all zero, and so are the ones after it (panels reset)
            n = sched.live.wait(-1)[0]
            for k in (1, 2, 3):
                n, d = sched.live.wait(n)
                if k > 1:
                    self.assertEqual((d["state"], d["prompt_per_second"], d["predicted_per_second"], d["active"]), ("idle", 0.0, 0.0, []))
            with urllib.request.urlopen(url, timeout=5) as f: self.assertEqual(json.load(f)["predicted_per_second"], 0.0)
        finally:
            sched.stop(timeout=5.0); httpd.shutdown(); httpd.server_close()
        self.assertFalse(sched.live.thread.is_alive())
        during = [d for _, d in seen if d["state"] == "prompt" and d["prompt_per_second"]]
        self.assertGreaterEqual(len(during), 2)
        for d in during: self.assertAlmostEqual(d["prompt_per_second"], 1000, delta=60)
        done = [d["active"][0]["prompt_done"] for d in during]
        self.assertEqual(done, sorted(set(done))); self.assertLess(done[-1], 1601)
        gaps = [b[0] - a[0] for a, b in zip(seen[1:], seen[2:])]
        self.assertTrue(all(0.3 < g < 0.8 for g in gaps), gaps)

    def test_cancel_one_user_keeps_other_alive(self):
        import threading
        eng, gens, lock, stopping, sched = self._make_sched(n_slots=2, delay=0.002)
        p1 = [1, 2, 3, 4, 5, 6]
        p2 = [15, 16, 17, 18, 19, 20]
        ref2 = _ref_tokens(p2, 16)
        out = {}
        def user1():
            count = 0
            def stop_after_3(_t, _s):
                nonlocal count
                count += 1
                return count < 3
            out["u1"] = self._run_job(sched, p1, max_tokens=16, on_token=stop_after_3)
        def user2():
            out["u2"] = self._run_job(sched, p2, max_tokens=16)
        try:
            t1 = threading.Thread(target=user1); t2 = threading.Thread(target=user2)
            t1.start(); t2.start()
            t1.join(timeout=5.0); t2.join(timeout=5.0)
        finally:
            sched.stop(timeout=5.0)
        self.assertIsNone(out["u1"][0])
        self.assertEqual(out["u2"][0].tokens, ref2)
        self.assertEqual(out["u2"][0].finish_reason, "length")

    def test_shutdown_with_active_scheduler(self):
        import signal, threading
        from ampere.native.server import shutdown_engine
        eng, gens, lock, stopping, sched = self._make_sched(n_slots=2, delay=0.005)
        closed = []
        eng.close = lambda: closed.append(True)
        class M:
            pass
        m = M(); m.eng = eng; m.lock = lock; m.stopping = stopping; m.sched = sched
        job = sched.submit([1, 2, 3, 4], SamplingParams(temperature=0), max_tokens=200, stop=(), cache=True)
        # Wait until at least one token is produced before shutting down.
        item = job.out_q.get(timeout=5.0)
        self.assertEqual(item[0], "token")
        saved = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)}
        try:
            self.assertTrue(shutdown_engine(m, timeout=5.0))
        finally:
            for s, h in saved.items():
                signal.signal(s, h)
        self.assertEqual(closed, [True])
        self.assertFalse(m.lock.acquire(blocking=False))

    def test_logs_aggregate_tokens_per_second(self):
        import contextlib, io, threading
        eng, gens, lock, stopping, sched = self._make_sched(n_slots=2, delay=0.002)
        buf = io.StringIO()
        results = [None, None]
        def worker(i, p):
            results[i], _ = self._run_job(sched, p, max_tokens=12)
        try:
            with contextlib.redirect_stdout(buf):
                t1 = threading.Thread(target=worker, args=(0, [1, 2, 3, 4]))
                t2 = threading.Thread(target=worker, args=(1, [5, 6, 7, 8]))
                t1.start(); t2.start()
                t1.join(timeout=5.0); t2.join(timeout=5.0)
        finally:
            sched.stop(timeout=5.0)
        out = buf.getvalue()
        self.assertIn("slot        total:", out)
        self.assertIn("tokens per second", out)
        self.assertIsNotNone(sched.last_agg)
        self.assertEqual(sched.last_agg["tokens"], results[0].predicted_n + results[1].predicted_n)
        self.assertEqual(sched.last_agg["peak_concurrent"], 2)

        # Single-user run must not emit the multi-user aggregate line.
        buf2 = io.StringIO()
        eng2, gens2, lock2, stopping2, sched2 = self._make_sched(n_slots=2, delay=0.0)
        try:
            with contextlib.redirect_stdout(buf2):
                self._run_job(sched2, [1, 2, 3], max_tokens=6)
        finally:
            sched2.stop(timeout=5.0)
        self.assertNotIn("slot        total:", buf2.getvalue())


class TestHybridDraft(unittest.TestCase):
    def _make(self, **kw):
        from ampere.native.draft import HybridDraft
        calls = []
        class FakeDF:
            n_max = 3
            def __init__(self): self.fb = []
            def __call__(self, hist):
                calls.append(len(hist))
                return [42, 43]
            def feedback(self, prop, acc):
                self.fb.append((prop, acc))
        df = FakeDF()
        return HybridDraft(df, **kw), df, calls

    def test_uses_ngram_and_skips_dflash2_on_match(self):
        h, df, calls = self._make()
        seq = [1, 2, 3, 4, 10, 11, 12, 99, 1, 2, 3, 4]
        d = h(seq)
        self.assertEqual(d, [10, 11, 12])
        self.assertEqual(calls, [])
        h.feedback(3, 3)
        self.assertEqual(df.fb, [])

    def test_falls_back_to_dflash2_without_match(self):
        h, df, calls = self._make()
        d = h([1, 2, 3, 4, 5, 6])
        self.assertEqual(d, [42, 43])
        self.assertEqual(calls, [6])
        h.feedback(2, 1)
        self.assertEqual(df.fb, [(2, 1)])

    def test_backs_off_after_rejections(self):
        h, df, calls = self._make(min_p=0.70, alpha=0.25, prior=0.85)
        seq = [1, 2, 3, 4, 10, 11, 12, 99, 1, 2, 3, 4]
        for _ in range(5):
            d = h(seq)
            if h.last_src == "ngram":
                h.feedback(len(d), 0)
        self.assertGreater(len(calls), 0)
        d = h(seq)
        self.assertEqual(d, [42, 43])

    def test_forces_dflash2_sync_at_max_skip(self):
        h, df, calls = self._make(max_skip=4)
        seq = [1, 2, 3, 4, 10, 11, 12, 99, 1, 2, 3, 4]
        self.assertEqual(h(seq), [10, 11, 12])
        h.feedback(3, 3)   # since_sync = 4
        self.assertEqual(h(seq), [42, 43])
        self.assertEqual(len(calls), 1)
        h.feedback(2, 2)
        self.assertEqual(h.since_sync, 0)


class FakePoolEngine:
    """One slot with a real engine's cache semantics: the recurrent state is the token sequence (`seq`), checkpoints copy
    it (ids up to 4096), the attention KV is a positional array the state does not own. A load whose prefix KV was
    overwritten since the save gives wrong tokens (the hazard Generator.kv guards against)."""
    n_ctx = 512; n_vocab = 64; verify_max = 1; ckpt_ids = 4096

    def __init__(self):
        self.seq, self.kvm, self.ckpts, self.dropped, self.corrupt = [], [], {}, [], False
        self.saves = self.loads = 0

    def _feed(self, t):
        pos = len(self.seq)
        del self.kvm[pos:pos + 1]; self.kvm.insert(pos, int(t))
        self.seq.append(int(t))

    def _next(self):
        h = 0
        for i, t in enumerate(self.seq):
            h = (h * 31 + t + i) % 50
        return 10 + h + (1 if self.corrupt else 0)

    def step(self, t, want=True):
        self._feed(t); return self._next() if want else -1

    def batch(self, toks, n_out=0):
        for t in toks:
            self._feed(t)
        return []

    def reset(self): self.seq = []; self.corrupt = False
    def save(self, i): self.saves += 1; self.ckpts[i] = list(self.seq); return 0
    def drop(self, i): self.dropped.append(i); self.ckpts.pop(i, None)

    def load(self, i):
        if i not in self.ckpts:
            return -1
        self.loads += 1
        self.seq = list(self.ckpts[i])
        self.corrupt = self.kvm[:len(self.seq)] != self.seq
        return len(self.seq)

    def logits(self):
        import numpy as np
        a = np.full(self.n_vocab, -10.0, dtype=np.float32); a[self._next()] = 10.0
        return a


class TestPromptCachePool(unittest.TestCase):
    B = 60   # the boundary token (<|im_start|>)

    def _gen(self, n_ckpt=4):
        e = FakePoolEngine()
        return e, Generator(e, FakeAlphaTok(), stop_ids={99}, n_ckpt=n_ckpt, boundary_ids={self.B}, ckpt_gap=4)

    def _chat(self, *msgs):
        out = []
        for m in msgs:
            out += [self.B] + list(m)
        return out

    def test_edit_earlier_message_reuses_boundary(self):
        e, g = self._gen()
        sys_ = list(range(1, 20)); u1 = [21] * 10; u2 = [22] * 10
        p = SamplingParams(temperature=0)
        g.generate(self._chat(sys_, u1, u2), p, max_tokens=4)
        # the user edits their first message: the prompt leaves the live history after the system prompt
        p2 = self._chat(sys_, [23] * 12)
        r = g.generate(p2, p, max_tokens=4)
        self.assertEqual(r.cached, len(sys_) + 1)             # restarted at the system prompt's end, not at 0
        self.assertEqual(r.tokens, _ref_tokens(p2, 4))
        self.assertFalse(e.corrupt)

    def test_overwritten_kv_is_not_reused(self):
        e, g = self._gen()
        p = SamplingParams(temperature=0)
        a = self._chat(list(range(1, 20)), [21] * 10, [22] * 10)
        g.generate(a, p, max_tokens=4)
        b = [5] * 40                                          # another conversation overwrites the KV from position 0
        g.generate(b, p, max_tokens=4)
        a2 = a[:-1] + [33]                                    # back to the first chat: its checkpoints are stale now
        r = g.generate(a2, p, max_tokens=4)
        self.assertEqual(r.tokens, _ref_tokens(a2, 4))
        self.assertFalse(e.corrupt)
        self.assertTrue(e.dropped)                            # stale checkpoints were freed

    def test_pool_is_bounded_lru(self):
        e, g = self._gen(n_ckpt=3)
        p = SamplingParams(temperature=0)
        hist = list(range(1, 10))
        for i in range(6):                                    # a growing conversation
            hist = hist + [self.B] + [30 + i] * 8
            r = g.generate(hist, p, max_tokens=2)
            hist = hist + r.tokens
        self.assertLessEqual(len(g.pool), 3)
        self.assertLessEqual(len(e.ckpts), 3)
        self.assertEqual({c.id for c in g.pool}, set(e.ckpts))

    def test_regenerate_uses_end_checkpoint(self):
        e, g = self._gen()
        p = SamplingParams(temperature=0)
        a = self._chat(list(range(1, 20)), [21] * 10)
        g.generate(a, p, max_tokens=4)
        r = g.generate(a, p, max_tokens=4)                    # the same prompt again
        self.assertEqual(r.cached, len(a) - 1)
        self.assertEqual(r.tokens, _ref_tokens(a, 4))

    def test_old_library_keeps_one_checkpoint(self):
        e, g = self._gen()
        e.ckpt_ids = 8
        g = Generator(e, FakeAlphaTok(), stop_ids={99}, n_ckpt=4, boundary_ids={self.B}, slot_id=2)
        g.generate(self._chat(list(range(1, 20)), [21] * 10), SamplingParams(temperature=0), max_tokens=2)
        self.assertEqual(set(e.ckpts), {2})


class FakeWideEngine(FakeEngine):
    """verify_max 16; the greedy token after every position is 7"""
    verify_max = 16

    def __init__(self):
        super().__init__(); self.widths = []

    def verify(self, toks):
        self.widths.append(len(toks)); self.fed += toks; return [7] * len(toks)

    def verify_select(self, i): pass
    def accept(self, m): pass


class TestWideDrafts(unittest.TestCase):
    def test_generator_verifies_long_drafts(self):
        class Spec:
            def __call__(self, hist): return [7] * 12
        e = FakeWideEngine()
        g = Generator(e, FakeTok(), stop_ids={99}, spec=Spec())
        r = g.generate([3, 4], SamplingParams(temperature=0), max_tokens=40)
        self.assertIn(13, e.widths)
        self.assertEqual(r.draft_n_accepted, r.draft_n)
        self.assertEqual(len(r.tokens), 40)

    def test_hybrid_goes_wide_when_it_pays(self):
        from ampere.native.draft import HybridDraft, default_cost

        class DF:
            n_max = 3
            def __call__(self, hist): return [42]
            def feedback(self, p, a): pass
        h = HybridDraft(DF(), max_draft=15)
        seq = list(range(1, 30)) + [99] + list(range(1, 8))   # a verbatim copy in progress
        self.assertEqual(len(h(seq)), 3)                        # no cost table yet: the DFlash2 block length
        h.feedback(3, 3)
        h.set_cost(tuple(list(default_cost(4)) + [2.6] * 12))
        self.assertGreater(len(h(seq)), 3)                      # a cheap wide launch: long draft
        h.feedback(3, 3)
        h.set_cost(tuple([1.0, 1.31, 1.69, 1.97] + [9.0] * 12))
        self.assertEqual(len(h(seq)), 3)                        # an expensive one: not


class TestHybridDraftRecovery(unittest.TestCase):
    def test_one_rejection_does_not_disable_ngram(self):
        from ampere.native.draft import HybridDraft

        class DF:
            n_max = 3
            def __call__(self, hist): return [42]
            def feedback(self, p, a): pass
        h = HybridDraft(DF(), probe=4)
        seq = [1, 2, 3, 4, 10, 11, 12, 99, 1, 2, 3, 4]
        self.assertEqual(h(seq), [10, 11, 12])
        h.feedback(3, 0)                                        # the renamed variable: 0.85 -> 0.68 < min_p
        self.assertLess(h.p[4], h.min_p)
        srcs = []
        for _ in range(4):
            d = h(seq); srcs.append(h.last_src)
            if h.last_src == "ngram":
                h.feedback(len(d), len(d))                      # the copy goes on
        self.assertEqual(srcs, ["dflash2"] * 3 + ["ngram"])    # the 4th match is probed
        self.assertGreaterEqual(h.p[4], h.min_p)               # and one standing probe restores it
        h(seq); self.assertEqual(h.last_src, "ngram")


class TestHybridDraftWideSync(unittest.TestCase):
    """a wide verify updates the DFlash2 KV itself: no forced DFlash2 call after it"""
    def _hybrid(self, **kw):
        from ampere.native.draft import HybridDraft

        class DF:
            n_max = 7
            def __call__(self, hist): return [42]
            def feedback(self, p, a): pass
        h = HybridDraft(DF(), max_draft=31, **kw)
        h.set_cost(tuple([1.0, 1.3, 1.45, 1.6, 1.9, 2.1, 2.2, 2.35] + [3.0 + 0.05 * i for i in range(24)]))
        return h

    def test_wide_launches_run_back_to_back(self):
        h = self._hybrid()
        text = list(range(1, 400))
        L = 20
        for _ in range(8):                       # 8 full wide verifies = 256 tokens, far beyond max_skip
            d = h(text + [999] + text[:L])
            self.assertEqual(h.last_src, "ngram"); self.assertGreater(len(d), h.WIDE)
            h.feedback(len(d), len(d)); L += len(d) + 1
            self.assertEqual(h.since_sync, 0)

    def test_small_launches_still_sync(self):
        h = self._hybrid(max_skip=16)
        h.max_draft = h.n_max                    # megakernel-sized drafts only: these skip the draft KV
        text = list(range(1, 200)); L = 20; srcs = []
        for _ in range(4):
            d = h(text + [999] + text[:L]); srcs.append(h.last_src); h.feedback(len(d), len(d)); L += len(d) + 1
        self.assertEqual(srcs, ["ngram", "ngram", "dflash2", "ngram"])

    def test_long_match_survives_one_miss(self):
        h = self._hybrid()
        h.last_src, h.last_n = "ngram", 32
        h.feedback(31, 0)                        # the copy ends right at the edit
        self.assertGreater(h.p[32], 0.9)
        h.last_src, h.last_n = "ngram", 5        # a short match that fails says more about short matches
        h.feedback(7, 0)
        self.assertLess(h.p[5], h.min_p)


class TestWideCostFit(unittest.TestCase):
    def test_noisy_lengths_are_smoothed(self):
        from ampere.native.draft import LaunchCost
        c = LaunchCost(32); c.add(1, 10.0)
        for n, noise in ((12, 1.5), (18, -1.5), (24, 1.0), (27, -3.0), (32, 1.0)):
            c.add(n, 28 + 0.5 * n + noise)
        r = c.relative()
        self.assertTrue(all(b >= a for a, b in zip(r[8:], r[9:])))        # no cheapest-looking length to stick to
        self.assertAlmostEqual(r[31], 4.4, delta=0.25)
        c2 = LaunchCost(32); c2.add(1, 10.0); c2.add(31, 45.0); c2.add(32, 90.0)
        self.assertAlmostEqual(c2.relative()[30], 4.5)                      # too close together for a slope: as measured


class TestSamplerHistory(unittest.TestCase):
    def test_history_only_when_penalised(self):
        self.assertFalse(Sampler(SamplingParams(temperature=1.0)).needs_history)
        self.assertTrue(Sampler(SamplingParams(repeat_penalty=1.1)).needs_history)
        self.assertTrue(Sampler(SamplingParams(frequency_penalty=0.2)).needs_history)


class TestDFlash2Default(unittest.TestCase):
    def test_default_is_the_whole_block_within_what_the_engine_verifies(self):
        from ampere.native.draft import DFLASH2_N_MAX, DFlash2Draft

        class Eng:
            _tree = True
            def __init__(self, m): self.draft_max = m
        self.assertEqual(DFLASH2_N_MAX, 7)
        d = DFlash2Draft(Eng(7)); self.assertEqual((d.n_max, d.use_tree), (7, True))
        d = DFlash2Draft(Eng(3)); self.assertEqual((d.n_max, d.use_tree), (3, False))   # no decode8 (AE_MEGA8=0) and no wide verify


class TestLaunchCostNoSingle(unittest.TestCase):
    def test_scales_without_single_token_launches(self):
        from ampere.native.draft import LaunchCost, default_cost
        c = LaunchCost(16)
        self.assertEqual(c.relative(), default_cost(16))
        c.add(4, 19.7); c.add(13, 60.0)                  # only drafted launches so far
        r = c.relative()
        self.assertAlmostEqual(r[3] / r[12], 19.7 / 60.0)
        self.assertGreater(r[12], 2.6)                    # the measured wide cost replaced the guess


class TestPoolKeepsSystemCheckpoint(unittest.TestCase):
    def test_system_prompt_survives_turns(self):
        B = TestPromptCachePool.B
        e = FakePoolEngine()
        g = Generator(e, FakeAlphaTok(), stop_ids={99}, n_ckpt=3, boundary_ids={B}, ckpt_gap=4)
        p = SamplingParams(temperature=0)
        sys_ = [B] + list(range(1, 20))
        hist = sys_ + [B] + [21] * 8
        for i in range(5):
            r = g.generate(hist, p, max_tokens=2)
            hist = hist + r.tokens + [B] + [30 + i] * 8
        r = g.generate(sys_ + [B] + [40] * 8, p, max_tokens=2)   # a new chat with the same system prompt
        self.assertEqual(r.cached, len(sys_))
        self.assertFalse(e.corrupt)


class TestSamDraft(unittest.TestCase):
    def test_long_suffix_match_and_latest_occurrence(self):
        from ampere.native.draft import SamDraft
        d = SamDraft(n_min=3, max_draft=24)
        # First occurrence followed by 100..115, second occurrence followed by 200..215
        pat = list(range(10, 22))   # 12 tokens (longer than NgramDraft's n_max=6)
        hist = pat + list(range(100, 116)) + [999] + pat + list(range(200, 216)) + [888] + pat
        out = d(hist)
        self.assertEqual(out, list(range(200, 216)) + [888] + pat[:7])
        self.assertEqual(d.last_len, 12)
        self.assertEqual(d.last_n, 8)   # bucketed at bucket_max=8
        self.assertEqual([SamDraft.bucket(n) for n in (3, 8, 15, 16, 31, 32, 90)], [3, 8, 8, 16, 16, 32, 32])
        # Incremental extension continues matching into 200..215
        out2 = d(hist + [200, 201])
        self.assertEqual(out2[:4], [202, 203, 204, 205])
        self.assertEqual(d.last_len, 14)

    def test_reset_on_new_conversation(self):
        from ampere.native.draft import SamDraft
        d = SamDraft(n_min=3, max_draft=8)
        self.assertEqual(d([1, 2, 3, 4, 5, 9, 1, 2, 3]), [4, 5, 9, 1, 2, 3])
        self.assertEqual(d([50, 51, 52, 53]), [])
        self.assertEqual(d([50, 51, 52, 53, 60, 61, 50, 51, 52]), [53, 60, 61, 50, 51, 52])


class TestPoolEditLastMessage(unittest.TestCase):
    def test_boundary_close_to_live_history_is_saved(self):
        B = TestPromptCachePool.B
        e = FakePoolEngine()
        g = Generator(e, FakeAlphaTok(), stop_ids={99}, n_ckpt=4, boundary_ids={B}, ckpt_gap=4)
        p = SamplingParams(temperature=0)
        a1 = [B] + list(range(1, 40)) + [B] + [21] * 10
        r = g.generate(a1, p, max_tokens=6)
        a2 = a1 + r.tokens + [B] + [22] * 8            # the next turn: few new tokens past the live history
        g.generate(a2, p, max_tokens=4)
        a2e = a1 + r.tokens + [B] + [23] * 9           # the user edits that last message
        r2 = g.generate(a2e, p, max_tokens=4)
        self.assertEqual(r2.cached, len(a1) + len(r.tokens))
        self.assertEqual(r2.tokens, _ref_tokens(a2e, 4))


class TestTreeDraftVerify(unittest.TestCase):
    def test_generator_walks_non_linear_branch_and_accepts_path(self):
        from ampere.native.draft import DraftTree

        class FakeTreeEngine(FakeEngine):
            verify_max = 8
            def __init__(self):
                super().__init__()
                self.accepted_paths = []
            def verify_tree(self, toks, parents):
                # Root 0 predicts 20 (matches branch node 2, NOT node 1=10); node 2 predicts 30 (matches node 4); node 4 predicts 40 (no child -> bonus 40)
                out = [0] * len(toks)
                for i, t in enumerate(toks):
                    out[i] = {toks[0]: 20, 20: 30, 30: 40}.get(t, 99)
                return out
            def verify_select(self, i): pass
            def accept_tree(self, path):
                self.accepted_paths.append(list(path))

        class TreeSpec:
            def __call__(self, hist):
                # Tree: 0(anchor) -> 1(10) -> 3(11); 0 -> 2(20) -> 4(30)
                return DraftTree([hist[-1], 10, 20, 11, 30], [-1, 0, 0, 1, 2])
            def feedback(self, p, a): pass

        e = FakeTreeEngine()
        g = Generator(e, FakeTok(), stop_ids={99}, spec=TreeSpec())
        r = g.generate([3, 4], SamplingParams(temperature=0), max_tokens=6)
        self.assertTrue(e.accepted_paths)
        self.assertEqual(e.accepted_paths[0], [0, 2, 4])
        self.assertEqual(r.tokens[1:4], [20, 30, 40])


class FakeImageEngine(FakePoolEngine):
    """checks what the real engine demands: images registered before their positions are fed, only by batch, with the image token"""
    IMG = 63; n_embd = 4

    def __init__(self):
        super().__init__(); self.imgs, self.bad, self.saved = [], [], {}

    def image(self, pos, gw=0, gh=0, emb=None):
        self.imgs = [i for i in self.imgs if i[0] < pos]
        if emb is not None:
            self.imgs.append((pos, gw * gh, float(emb[0, 0])))

    def _feed(self, t):
        p = len(self.seq)
        im = next((i for i in self.imgs if i[0] <= p < i[0] + i[1]), None)
        if (im is not None) != (t == self.IMG):
            self.bad.append((p, t))
        super()._feed(t if im is None else 1000 + im[2])   # the state depends on the image's content

    def step(self, t, want=True):
        if self.imgs and len(self.seq) // 4 * 4 < self.imgs[-1][0] + self.imgs[-1][1]:
            self.bad.append(("step", len(self.seq)))
        return super().step(t, want)

    def reset(self): super().reset(); self.imgs = []
    def save(self, i): self.saved[i] = list(self.imgs); return super().save(i)
    def load(self, i): self.imgs = list(self.saved.get(i, [])); return super().load(i)


class TestImages(unittest.TestCase):
    PNG = b"\x89PNG\r\n\x1a\n"

    def _image(self, v, gw=3, gh=2):
        import hashlib, numpy as np
        from ampere.native.vision import Image
        return Image(hashlib.sha256(bytes([v])).hexdigest(), gw, gh, np.full((gw * gh, 4), v, dtype=np.float32))

    def _msg(self, data):
        import base64
        return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(data).decode()}}

    def test_reads_images_from_messages(self):
        from ampere.native.vision import message_images
        a, b = self.PNG + b"a", self.PNG + b"b"
        msgs = [{"role": "system", "content": "x"}, {"role": "user", "content": [self._msg(a), {"type": "text", "text": "and"}, self._msg(b)]}]
        self.assertEqual(message_images(msgs), [a, b])
        for url in ("http://10.0.0.1/x.png", "file:///etc/passwd", "data:image/png;base64,@@", "data:image/png;base64,aGFsbG8=", ""):
            with self.assertRaises(ValueError, msg=url):
                message_images([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}]}])

    def test_place(self):
        from ampere.native.vision import IMG_BASE, place
        a, b = self._image(1), self._image(2, 2, 2)
        ids, spans = place([5, 63, 6, 63, 7], [a, b], 63)
        self.assertEqual([p for p, _ in spans], [1, 8]); self.assertEqual(len(ids), 13)
        self.assertTrue(all(t >= IMG_BASE for t in ids[1:7] + ids[8:12])); self.assertNotEqual(ids[1:5], ids[8:12])
        with self.assertRaises(ValueError):
            place([5, 63, 63], [a], 63)

    def _gen(self):
        e = FakeImageEngine()
        return e, Generator(e, FakeAlphaTok(), stop_ids={99}, boundary_ids={60}, ckpt_gap=2, image_token=63)

    def _prompt(self, image, tail=(1, 2, 3, 4, 5)):
        from ampere.native.vision import place
        return place([60, 8, 9, 63] + list(tail), [image], 63)

    def test_feeds_images_and_reuses_only_the_same_one(self):
        P = SamplingParams(temperature=0)
        def fresh(ids, im):
            e, g = self._gen(); r = g.generate(ids, P, max_tokens=4, images=im); self.assertEqual(e.bad, []); return r.tokens
        e, g = self._gen()
        ids1, im1 = self._prompt(self._image(1)); ids2, im2 = self._prompt(self._image(2))
        r1 = g.generate(ids1, P, max_tokens=4, images=im1)
        more = ids1 + r1.tokens + [60, 11, 12, 13, 14]          # the same chat goes on: the image is not fed again
        r = g.generate(more, P, max_tokens=4, images=im1)
        self.assertGreaterEqual(r.cached, len(ids1) - 1); self.assertEqual(r.tokens, fresh(more, im1))
        r = g.generate(ids2, P, max_tokens=4, images=im2)       # another image of the same size
        self.assertLessEqual(r.cached, 3); self.assertEqual(r.tokens, fresh(ids2, im2)); self.assertNotEqual(r.tokens, r1.tokens)
        r = g.generate([60, 1, 2, 3, 4, 5, 6, 7], P, max_tokens=4)   # text after an image chat
        self.assertEqual(r.tokens, fresh([60, 1, 2, 3, 4, 5, 6, 7], [])); self.assertEqual(e.bad, [])

    def test_small_prefill_chunks(self):
        P = SamplingParams(temperature=0); ids, im = self._prompt(self._image(1))
        a, g = self._gen(); want = g.generate(ids, P, max_tokens=4, images=im).tokens
        for k in (1, 2, 5):
            e, g = self._gen(); s = g.start(ids, P, max_tokens=4, images=im)
            while s.step(prefill_chunk=k):
                pass
            self.assertEqual(s.result.tokens, want); self.assertEqual(e.bad, [])

    def test_cancelled_image_prompt_leaves_nothing_behind(self):
        P = SamplingParams(temperature=0); e, g = self._gen()
        ids, im = self._prompt(self._image(1)); s = g.start(ids, P, max_tokens=4, images=im)
        s.step(prefill_chunk=2); s.should_stop = lambda: True; s.step()
        text = ids[:2] + [20, 21, 22, 23, 24, 25, 26]
        g.generate(text, P, max_tokens=4); self.assertEqual(e.bad, []); self.assertEqual(e.imgs, [])

    def test_text_must_follow(self):
        ids, im = self._prompt(self._image(1), tail=(1, 2))
        with self.assertRaises(ValueError):
            self._gen()[1].start(ids, SamplingParams(), images=im)

    def test_drafts_stop_before_an_image(self):
        e, _ = self._gen(); e.verify_max = 8; seen = []
        g = Generator(e, FakeAlphaTok(), stop_ids={99}, image_token=63, spec=lambda h: h[1:7])
        e.verify = lambda t: (seen.append(t), [e.step(x) for x in t])[1]
        e.verify_select = lambda i: None; e.accept = lambda m: e.seq.__delitem__(slice(len(e.seq) - len(seen[-1]) + m, None))
        ids, im = self._prompt(self._image(1)); g.generate(ids, SamplingParams(temperature=0), max_tokens=8, images=im)
        self.assertTrue(seen); self.assertTrue(all(len(t) == 3 for t in seen[:1])); self.assertEqual(e.bad, [])

    def test_penalties_skip_image_ids(self):
        p = SamplingParams(temperature=0, repeat_penalty=2.0, presence_penalty=5)
        self.assertEqual(Sampler(p).sample(FakeEngine(), 0, [0] + self._image(1).ids()), 1)

    @unittest.skipUnless(MODEL, "no Qwen4 GGUF in /home/rat/models")
    def test_real_template_places_images_in_order(self):
        from ampere.native.gguf_meta import read_kv
        from ampere.native.tokenizer import Tokenizer
        from ampere.native.vision import place
        kv = read_kv(MODEL); tok = Tokenizer(kv)
        s = ChatTemplate(kv["tokenizer.chat_template"]).render([{"role": "user", "content": [self._msg(b"a"), {"type": "text", "text": "x"}, self._msg(b"b")]}])
        ids, im = place(tok.encode(s, special=True), [self._image(1), self._image(2)], tok.id("<|image_pad|>"))
        self.assertEqual(kv["qwen4exp.ple.image_token_id"], tok.id("<|image_pad|>"))
        self.assertEqual([i.emb[0, 0] for _, i in im], [1, 2])
        for p, i in im:
            self.assertEqual((ids[p - 1], ids[p + i.n]), (tok.id("<|vision_start|>"), tok.id("<|vision_end|>")))
        self.assertGreaterEqual(len(ids) - im[-1][0] - im[-1][1].n, 4)


class TestVisionFile(unittest.TestCase):
    def test_choose(self):
        from ampere.profiles.registry import load_profiles
        from ampere.vision import choose
        ps = load_profiles(); q = ps["qwen4_35b_a3b"]
        self.assertIsNone(choose(q, "/nowhere/m.gguf", "off")); self.assertIsNone(choose(ps["generic"], "/nowhere/m.gguf", "auto"))
        for prof, f in ((q, "/nowhere/mmproj.gguf"), (ps["generic"], __file__)):
            with self.assertRaises(ValueError):
                choose(prof, "/nowhere/m.gguf", f)
        self.assertEqual(choose(q, "/nowhere/m.gguf", __file__), __file__)
