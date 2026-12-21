"""OpenAI-compatible HTTP server for the native engine (no llama.cpp).

Endpoints: POST /v1/chat/completions, /v1/completions, /completion (llama-server style, used by ampere.bench),
/tokenize, /detokenize; GET /v1/models, /health, /stats (telemetry), / (web UI).
One engine sequence: requests are served one at a time (others wait).
"""
import sys, json, os, threading, time, traceback, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from ampere.native.chat import ChatTemplate, StreamSplitter, parse_tool_calls, split_reply
from ampere.native.draft import AdaptiveDraft, DFlash2Draft, NgramDraft
from ampere.native.engine import Engine
from ampere.native.gen import Generator
from ampere.native.gpumon import GpuMonitor
from ampere.native.gguf_meta import read_kv
from ampere.native.sampling import SamplingParams
from ampere.native.tokenizer import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
EFFORT_MAP = {"none": "off", "minimal": "low", "medium": "high"}   # OpenAI names -> Qwen4 levels


def _sysfs_mem():
    out = {}
    try:
        import glob
        for d in glob.glob("/sys/class/drm/card*/device"):
            try:
                tot = int(open(d + "/mem_info_vram_total").read())
            except OSError:
                continue
            if tot < 4 << 30:
                continue   # skip the iGPU
            out = {"vram_used_gib": int(open(d + "/mem_info_vram_used").read()) / 2**30, "vram_total_gib": tot / 2**30}
            try:
                out["gtt_used_gib"] = int(open(d + "/mem_info_gtt_used").read()) / 2**30
                out["gtt_total_gib"] = int(open(d + "/mem_info_gtt_total").read()) / 2**30
            except OSError:
                pass
            break
    except Exception:
        pass
    try:
        m = {l.split(":")[0]: int(l.split()[1]) for l in open("/proc/meminfo")}
        out["ram_used_gib"] = (m["MemTotal"] - m["MemAvailable"]) / 2**20
        out["ram_total_gib"] = m["MemTotal"] / 2**20
    except Exception:
        pass
    return out


class Model:
    def __init__(self, path, ctx, reserve_gib, alias=None, defaults=None, chat_kwargs=None, env=None, spec_ngram=True, dflash2=None,
                 dflash2_n_max=3):
        self.path = path
        self.kv = read_kv(path)
        self.tok = Tokenizer(self.kv)
        tmpl = self.kv.get("tokenizer.chat_template")
        self.template = ChatTemplate(tmpl) if tmpl else None
        self.name = alias or os.path.basename(path).replace("-00001-of-00002", "").removesuffix(".gguf")
        stop = {self.kv.get("tokenizer.ggml.eos_token_id")}
        for s in ("<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|end|>"):
            t = self.tok.id(s)
            if t is not None:
                stop.add(t)
        stop.discard(None)
        env = dict(env or {})
        if dflash2:
            env["AE_DFLASH2"] = dflash2
        self.eng = Engine(path, ctx=ctx, reserve_gib=reserve_gib, env=env)
        self.gpumon = GpuMonitor(self.eng.pci_bus_id())
        if dflash2:   # DFlash2 block drafts (n-gram lookup is not combined with them)
            spec = DFlash2Draft(self.eng, dflash2_n_max)
            print(f"speculative decoding: DFlash2, {spec.n_max} draft tokens per step ({os.path.basename(dflash2)})", flush=True)
        else:
            spec = AdaptiveDraft(NgramDraft()) if spec_ngram else None
        self.gen = Generator(self.eng, self.tok, stop, spec=spec)
        d = SamplingParams()
        d.temperature = float(self.kv.get("general.sampling.temp", d.temperature))
        d.top_k = int(self.kv.get("general.sampling.top_k", d.top_k))
        d.top_p = float(self.kv.get("general.sampling.top_p", d.top_p))
        for k, v in (defaults or {}).items():
            if v is not None:
                setattr(d, k, v)
        self.defaults = d
        self.chat_kwargs = dict(chat_kwargs or {})
        self.lock = threading.Lock()
        self.stopping = threading.Event()   # shutdown: generation ends at its next token (see serve)
        self.started = time.time()
        self.requests = 0
        self.last = {}

    def params(self, body):
        d = self.defaults
        p = SamplingParams(temperature=d.temperature, top_k=d.top_k, top_p=d.top_p, min_p=d.min_p, presence_penalty=d.presence_penalty,
                           frequency_penalty=d.frequency_penalty, repeat_penalty=d.repeat_penalty, repeat_last_n=d.repeat_last_n)
        for k in ("temperature", "top_k", "top_p", "min_p", "presence_penalty", "frequency_penalty", "repeat_penalty", "repeat_last_n", "seed"):
            if body.get(k) is not None:
                setattr(p, k, type(getattr(d, k) if getattr(d, k) is not None else 0)(body[k]) if k != "seed" else int(body[k]))
        if body.get("logit_bias"):
            p.logit_bias = {int(k): float(v) for k, v in body["logit_bias"].items()}
        if p.seed is None or p.seed < 0:
            p.seed = int.from_bytes(os.urandom(4), "little")
        return p

    def chat_prompt(self, body):
        if not self.template:
            raise ValueError("the model has no chat template: use /v1/completions")
        kw = dict(self.chat_kwargs)
        kw.update(body.get("chat_template_kwargs") or {})
        eff = body.get("reasoning_effort")
        if eff is not None:
            kw["reasoning_effort"] = EFFORT_MAP.get(eff, eff)
            kw.pop("enable_thinking", None)
        if kw.get("reasoning_effort") == "off":
            kw.pop("enable_thinking", None)
        tools = body.get("tools") if body.get("tool_choice") != "none" else None
        text = self.template.render(body.get("messages") or [], tools=tools, add_generation_prompt=True, **kw)
        thinking = text.rstrip().endswith("<think>")
        return text, thinking, tools


# llama-server style log lines (slot 0: the native server runs one sequence)
def _log(task, msg):
    print(f"slot {msg[0]:>12}: id  0 | task {task} | {msg[1]}", flush=True)


def log_event(task, kind, r, n_ctx):
    t = r.timings()
    if kind == "start":
        _log(task, ("launch_slot_", "processing task"))
    elif kind == "prefill":
        if r.cached:
            _log(task, ("update_slots", f"n_past = {r.cached}, prompt cache reused"))
        _log(task, ("update_slots", f"new prompt, n_ctx_slot = {n_ctx}, n_prompt_tokens = {r.prompt_total}, n_tokens evaluated = {r.prompt_n}"))
        _log(task, ("update_slots", f"prompt done, n_past = {r.prompt_total}, {t['prompt_ms']:.2f} ms, {t['prompt_per_second']:.2f} tokens per second"))
    elif kind == "progress":
        d = f", draft acceptance {t['draft_n_accepted']}/{t['draft_n']}" if t["draft_n"] else ""
        _log(task, ("update_slots", f"generating, n_decoded = {t['predicted_n']}, {t['predicted_per_second']:.2f} tokens per second{d}"))
    elif kind == "end":
        _log(task, ("print_timing", ""))
        pn, pm, gn, gm = t["prompt_n"], t["prompt_ms"], t["predicted_n"], t["predicted_ms"]
        print(f"prompt eval time = {pm:10.2f} ms / {pn:5d} tokens ({pm / max(pn, 1):8.2f} ms per token, {t['prompt_per_second']:8.2f} tokens per second)")
        print(f"       eval time = {gm:10.2f} ms / {gn:5d} tokens ({gm / max(gn, 1):8.2f} ms per token, {t['predicted_per_second']:8.2f} tokens per second)")
        print(f"      total time = {pm + gm:10.2f} ms / {pn + gn:5d} tokens")
        if t["draft_n"]:
            print(f"draft acceptance rate = {t['draft_n_accepted'] / t['draft_n']:.5f} ({t['draft_n_accepted']:5d} accepted / {t['draft_n']:5d} generated)")
        _log(task, ("release", f"stop processing: n_past = {r.prompt_total + gn}, finish reason = {r.finish_reason}"))
        sys.stdout.flush()


def perf_summary(r, t0, t1, s0, s1, clk):
    """where the generation time of one request went: decode launches by token count (wall time with sampling, and
    the kernel alone), host time per launch, expert reads from RAM, GPU clocks while generating"""
    out = {"launches": {n: {"count": c, "ms": ms / c} for n, (c, ms) in sorted(r.launches.items()) if c}}
    if t0 and t1:
        nl = t1["launches"] - t0["launches"]
        for n, v in out["launches"].items():
            c0, m0 = t0["by_nt"].get(n, (0, 0.0)); c1, m1 = t1["by_nt"].get(n, (0, 0.0))
            if c1 > c0:
                v["kernel_ms"] = (m1 - m0) / (c1 - c0)
        if nl > 0:
            kern = t1["kernel_ms"] - t0["kernel_ms"]
            out["kernel_ms"] = kern / nl
            out["inputs_ms"] = (t1["inputs_ms"] - t0["inputs_ms"]) / nl
            out["cache_ms"] = (t1["cache_ms"] - t0["cache_ms"]) / nl
            out["host_ms"] = max(0.0, r.predicted_ms - kern) / nl   # sampling, Python, streaming, inputs, cache
            out["n_launch"] = nl
    if s0 and s1:
        h = s1["expert_hits"] - s0["expert_hits"]; m = s1["expert_misses"] - s0["expert_misses"]
        if h + m:
            out["experts_vram_pct"] = 100.0 * h / (h + m)
            out["experts_ram_per_launch"] = m / max(out.get("n_launch", 1), 1)
            out["promotions"] = s1["promotions"] - s0["promotions"]
    if clk:
        out["gpu"] = clk
    return out


def log_perf(task, p):
    parts = []
    for n, v in p["launches"].items():
        k = f", kernel {v['kernel_ms']:.1f}" if "kernel_ms" in v else ""
        parts.append(f"{n} tok {v['count']} x {v['ms']:.1f} ms{k}")
    if parts:
        line = "launches " + " | ".join(parts)
        if "host_ms" in p:
            line += f"; per launch: kernel {p['kernel_ms']:.1f} ms, host {p['host_ms']:.2f} ms (inputs {p['inputs_ms']:.2f}, cache {p['cache_ms']:.2f})"
        _log(task, ("perf", line))
    x = []
    if "experts_vram_pct" in p:
        x.append(f"experts {p['experts_vram_pct']:.1f}% from VRAM, {p['experts_ram_per_launch']:.1f} from RAM per launch, {p['promotions']} promoted")
    g = p.get("gpu")
    if g:
        m = f", memory {g['mclk_avg']:.0f} MHz (min {g['mclk_min']})" if g.get("mclk_avg") else ""
        b = f", busy {g['busy_avg']:.0f}%" if g.get("busy_avg") is not None else ""
        x.append(f"GPU clock {g['sclk_avg']:.0f} MHz (min {g['sclk_min']}, max {g['sclk_max']}){m}{b}")
    if x:
        _log(task, ("perf", "; ".join(x)))
    sys.stdout.flush()


def _sse(h, obj):
    h.wfile.write(b"data: " + json.dumps(obj, ensure_ascii=False).encode() + b"\n\n")
    h.wfile.flush()


def make_handler(M: Model):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *a):
            pass

        def _cors(self):
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

        def _json(self, code, obj):
            b = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code); self._cors()
            self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b)))
            self.end_headers(); self.wfile.write(b)

        def _err(self, code, msg, typ="invalid_request_error"):
            self._json(code, {"error": {"code": code, "message": msg, "type": typ}})

        def do_OPTIONS(self):
            self.send_response(204); self._cors(); self.send_header("Content-Length", "0"); self.end_headers()

        def do_GET(self):
            p = self.path.split("?")[0]
            if p in ("/health", "/v1/health"):
                return self._json(200, {"status": "ok"})
            if p in ("/v1/models", "/models"):
                return self._json(200, {"object": "list", "data": [{"id": M.name, "object": "model", "created": int(M.started), "owned_by": "ampere",
                                                                    "meta": {"n_ctx": M.eng.n_ctx, "n_vocab": M.eng.n_vocab, "engine": "ampere-native"}}]})
            if p in ("/stats", "/metrics"):
                s = M.eng.stats(); tot = s["expert_hits"] + s["expert_misses"]
                return self._json(200, {"model": M.name, "engine": "ampere-native", "n_ctx": M.eng.n_ctx, "requests": M.requests,
                                        "busy": M.lock.locked(), "last": M.last,
                                        "expert_cache_hit_rate": s["expert_hits"] / tot if tot else None, "expert_stats": s,
                                        "placement": M.eng.info(), "memory": _sysfs_mem()})
            if p in ("/props",):
                return self._json(200, {"default_generation_settings": {"n_ctx": M.eng.n_ctx}, "total_slots": 1, "model_path": M.path,
                                        "chat_template": M.kv.get("tokenizer.chat_template", "")})
            if p in ("/", "/index.html"):
                b = open(os.path.join(HERE, "webui.html"), "rb").read()
                self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(b))); self.end_headers(); return self.wfile.write(b)
            return self._err(404, f"no route {p}", "not_found_error")

        def do_POST(self):
            p = self.path.split("?")[0]
            try:
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n) or b"{}")
            except ValueError:
                return self._err(400, "invalid JSON body")
            try:
                if p in ("/v1/chat/completions", "/chat/completions"):
                    return self.chat(body)
                if p in ("/v1/completions", "/completions", "/completion"):
                    return self.complete(body, native=p == "/completion")
                if p == "/tokenize":
                    return self._json(200, {"tokens": M.tok.encode(body.get("content", ""), special=bool(body.get("add_special", True)) or bool(body.get("parse_special", True)))})
                if p == "/detokenize":
                    return self._json(200, {"content": M.tok.decode(body.get("tokens", []))})
                return self._err(404, f"no route {p}", "not_found_error")
            except (ValueError, KeyError, TypeError) as ex:
                traceback.print_exc()
                return self._err(400, str(ex))
            except BrokenPipeError:
                return
            except Exception as ex:
                traceback.print_exc()
                try:
                    return self._err(500, f"{type(ex).__name__}: {ex}", "server_error")
                except Exception:
                    return

        # ------------------------------------------------------------ generation
        def _run(self, ids, params, max_tokens, stop, cache, on_piece):
            with M.lock:
                M.requests += 1
                task = M.requests
                _log(task, ("launch_slot_", "processing task"))
                snap = {}

                def on_event(kind, res):
                    if kind == "prefill":   # decode accounting starts after the prompt
                        snap["t"], snap["s"] = M.eng.timing(), M.eng.stats()
                        M.gpumon.start()
                    log_event(task, kind, res, M.eng.n_ctx)

                try:
                    r = M.gen.generate(ids, params, max_tokens=max_tokens, stop=stop, on_token=on_piece, cache=cache,
                                       on_event=on_event, should_stop=M.stopping.is_set)
                finally:
                    clk = M.gpumon.stop()
                perf = perf_summary(r, snap.get("t"), M.eng.timing(), snap.get("s"), M.eng.stats(), clk)
                M.last = dict(r.timings(), finish_reason=r.finish_reason, perf=perf)
                log_event(task, "end", r, M.eng.n_ctx)
                log_perf(task, perf)
                return r

        def _stream_head(self):
            self.send_response(200); self._cors()
            self.send_header("Content-Type", "text/event-stream"); self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close"); self.end_headers()
            self.close_connection = True

        def chat(self, body):
            text, thinking, tools = M.chat_prompt(body)
            ids = M.tok.encode(text, special=True)
            params = M.params(body)
            max_tokens = int(body.get("max_completion_tokens") or body.get("max_tokens") or body.get("n_predict") or (M.eng.n_ctx - len(ids) - 1))
            stop = body.get("stop") or []
            stop = [stop] if isinstance(stop, str) else list(stop)
            cid, created = "chatcmpl-" + uuid.uuid4().hex[:24], int(time.time())
            cache = body.get("cache_prompt", True)
            if not body.get("stream"):
                r = self._run(ids, params, max_tokens, stop, cache, None)
                reasoning, content, tc = split_reply(r.text, thinking)
                calls = parse_tool_calls(tc, tools) if tc and tools else []
                if tc and not calls:
                    content = (content + tc).strip()
                msg = {"role": "assistant", "content": content}
                if reasoning:
                    msg["reasoning_content"] = reasoning
                if calls:
                    msg["tool_calls"] = calls
                fin = "tool_calls" if calls else r.finish_reason if r.finish_reason in ("stop", "length") else "stop"
                return self._json(200, {"id": cid, "object": "chat.completion", "created": created, "model": M.name,
                                        "choices": [{"index": 0, "message": msg, "finish_reason": fin}],
                                        "usage": {"prompt_tokens": len(ids), "completion_tokens": r.predicted_n, "total_tokens": len(ids) + r.predicted_n},
                                        "timings": r.timings()})
            self._stream_head()
            sp = StreamSplitter(thinking)

            def chunk(delta, fin=None, extra=None):
                o = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": M.name,
                     "choices": [{"index": 0, "delta": delta, "finish_reason": fin}]}
                if extra:
                    o.update(extra)
                elif M.gen.live is not None:
                    o["timings"] = M.gen.live.timings()   # live speed in every chunk (the final one carries the totals)
                _sse(self, o)

            chunk({"role": "assistant", "content": None})

            def on_piece(_t, s):
                try:
                    for kind, piece in sp.push(s) if _t is not None or s else []:
                        chunk({"reasoning_content": piece} if kind == "reasoning" else {"content": piece})
                    if _t is None:
                        for kind, piece in sp.finish():
                            chunk({"reasoning_content": piece} if kind == "reasoning" else {"content": piece})
                except (BrokenPipeError, ConnectionResetError):
                    return False
                return True
            r = self._run(ids, params, max_tokens, stop, cache, on_piece)
            if r.finish_reason == "cancelled":
                return
            for kind, piece in sp.finish():
                chunk({"reasoning_content": piece} if kind == "reasoning" else {"content": piece})
            calls = parse_tool_calls(sp.tool, tools) if sp.tool and tools else []
            if sp.tool and not calls:
                chunk({"content": sp.tool})
            for i, c in enumerate(calls):
                chunk({"tool_calls": [dict(c, index=i)]})
            fin = "tool_calls" if calls else r.finish_reason
            usage = {"prompt_tokens": len(ids), "completion_tokens": r.predicted_n, "total_tokens": len(ids) + r.predicted_n}
            chunk({}, fin, {"timings": r.timings(), "usage": usage})
            self.wfile.write(b"data: [DONE]\n\n"); self.wfile.flush()

        def complete(self, body, native):
            prompt = body.get("prompt", "")
            if isinstance(prompt, list) and prompt and isinstance(prompt[0], str):
                prompt = prompt[0]
            ids = list(prompt) if isinstance(prompt, list) else M.tok.encode(prompt, special=True)
            params = M.params(body)
            max_tokens = int(body.get("n_predict") or body.get("max_tokens") or 256)
            if max_tokens < 0:
                max_tokens = M.eng.n_ctx - len(ids) - 1
            stop = body.get("stop") or []
            stop = [stop] if isinstance(stop, str) else list(stop)
            cache = body.get("cache_prompt", True)
            cid, created = "cmpl-" + uuid.uuid4().hex[:24], int(time.time())
            if not body.get("stream"):
                r = self._run(ids, params, max_tokens, stop, cache, None)
                if native:
                    return self._json(200, {"content": r.text, "tokens_predicted": r.predicted_n, "tokens_evaluated": len(ids), "stop": True,
                                            "stop_type": "limit" if r.finish_reason == "length" else "eos", "model": M.name, "timings": r.timings(),
                                            "tokens_cached": r.cached})
                return self._json(200, {"id": cid, "object": "text_completion", "created": created, "model": M.name,
                                        "choices": [{"index": 0, "text": r.text, "finish_reason": r.finish_reason, "logprobs": None}],
                                        "usage": {"prompt_tokens": len(ids), "completion_tokens": r.predicted_n, "total_tokens": len(ids) + r.predicted_n},
                                        "timings": r.timings()})
            self._stream_head()

            def on_piece(_t, s):
                try:
                    if s:
                        o = ({"content": s, "stop": False} if native else
                             {"id": cid, "object": "text_completion", "created": created, "model": M.name,
                              "choices": [{"index": 0, "text": s, "finish_reason": None}]})
                        if M.gen.live is not None:
                            o["timings"] = M.gen.live.timings()
                        _sse(self, o)
                except (BrokenPipeError, ConnectionResetError):
                    return False
                return True
            r = self._run(ids, params, max_tokens, stop, cache, on_piece)
            if r.finish_reason == "cancelled":
                return
            _sse(self, {"content": "", "stop": True, "timings": r.timings()} if native else
                 {"id": cid, "object": "text_completion", "created": created, "model": M.name,
                  "choices": [{"index": 0, "text": "", "finish_reason": r.finish_reason}], "timings": r.timings()})
            if not native:
                self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
    return H


def serve(model: Model, host="0.0.0.0", port=8080):
    import signal
    httpd = ThreadingHTTPServer((host, port), make_handler(model))
    httpd.daemon_threads = True

    def term(*_):   # systemctl stop / kill: shut down like Ctrl-C (the engine saves its expert statistics on close)
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, term)
    print(f"ampere-native: serving {model.name} on http://{host}:{port}", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        shutdown_engine(model)


def shutdown_engine(model, timeout=60.0):
    """Free the engine only once no request uses it. A request runs on its own thread: freeing the GPU memory while
    its next launch runs makes the kernel read freed memory (GPU page faults, a hung launch, abort; 2026-12-21).
    The lock is kept, so a queued request cannot start afterwards."""
    import signal
    model.stopping.set()
    def again(*_):
        print("ampere-native: still stopping (waiting for the running launch to end)", flush=True)
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, again)
        except ValueError:   # not the main thread
            pass
    if model.lock.acquire(timeout=timeout):
        model.eng.close()
        return True
    # a launch that does not end: leave the teardown to the kernel driver, which stops the GPU queues before it
    # frees their memory (an ordinary interpreter exit would run the HIP runtime's destructors under the launch)
    print("ampere-native: a request is still running on the GPU; exiting without freeing the engine", flush=True)
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(1)
