"""OpenAI-compatible HTTP server for the native engine (no llama.cpp).

Endpoints: POST /v1/chat/completions, /v1/completions, /completion (llama-server style, used by ampere.bench),
/tokenize, /detokenize; GET /v1/models, /health, /stats (telemetry), /live and /live/stream (speeds,
every 0.5 s), / (web UI).
Supports multiple concurrent users (--users N): one dedicated scheduler thread interleaves turns across N slots.
"""
import sys, collections, json, os, queue, threading, time, traceback, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from ampere.native.chat import ChatTemplate, StreamSplitter, break_loop, parse_tool_calls, reply_format, split_reply
from ampere.native.draft import DFLASH2_N_MAX, AdaptiveDraft, DFlash2Draft, HybridDraft, LaunchCost, NgramDraft, SamDraft
from ampere.native.engine import LIBS, Engine
from ampere.native.gen import PROGRESS_LOG_S, Generator, Result
from ampere.native.gpumon import GpuMonitor
from ampere.native.gguf_meta import read_kv
from ampere.native.sampling import SamplingParams
from ampere.native.tokenizer import Tokenizer
from ampere.native.vision import VisionEncoder, message_images, place

HERE = os.path.dirname(os.path.abspath(__file__))
EFFORT_MAP = {"none": "off", "minimal": "low", "medium": "high"}   # OpenAI names -> Qwen4 levels
EFFORT_MISTRAL = {"none": "low", "off": "low", "minimal": "low", "medium": "high", "xhigh": "max"}   # its template knows low, high, max only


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


def _zero_timing():
    return {"launches": 0, "kernel_ms": 0.0, "inputs_ms": 0.0, "cache_ms": 0.0, "by_nt": {}}


def _zero_stats():
    return {"expert_hits": 0, "expert_misses": 0, "promotions": 0}


def _accum_timing(acc, t0, t1):
    if not t0 or not t1:
        return
    acc["launches"] += t1["launches"] - t0["launches"]
    acc["kernel_ms"] += t1["kernel_ms"] - t0["kernel_ms"]
    acc["inputs_ms"] += t1["inputs_ms"] - t0["inputs_ms"]
    acc["cache_ms"] += t1["cache_ms"] - t0["cache_ms"]
    by = acc["by_nt"]
    for n, (c1, m1) in t1["by_nt"].items():
        c0, m0 = t0["by_nt"].get(n, (0, 0.0))
        if c1 > c0 or m1 > m0:
            oc, om = by.get(n, (0, 0.0))
            by[n] = (oc + (c1 - c0), om + (m1 - m0))


def _accum_stats(acc, s0, s1):
    if not s0 or not s1:
        return
    acc["expert_hits"] += s1["expert_hits"] - s0["expert_hits"]
    acc["expert_misses"] += s1["expert_misses"] - s0["expert_misses"]
    acc["promotions"] += s1["promotions"] - s0["promotions"]


class _Job:
    def __init__(self, task, ids, params, max_tokens, stop, cache, images=()):
        self.images = images
        self.task = task
        self.ids = ids
        self.params = params
        self.max_tokens = max_tokens
        self.stop = stop
        self.cache = cache
        self.out_q = queue.Queue()
        self.cancelled = threading.Event()
        self.slot_id = None
        self.session = None
        self.gpumon_mark = None
        self.t_acc = None
        self.s_acc = None


class LiveSpeed:
    """Speeds of the last half second, for dashboards (GET /live, /live/stream). A speed is tokens over the time the engine spent on that kind
    of work, so a 100 ms prompt inside a 500 ms window is not reported at a fifth of its speed. Several users: their sum."""
    INTERVAL = 0.5

    def __init__(self, sched):
        self.sched = sched
        self.lock = threading.Lock()
        self.busy = {"prompt": 0.0, "decode": 0.0}
        self.kind, self.t = None, time.perf_counter()
        self.closed = {"prompt": 0, "decode": 0}   # tokens of finished requests
        self.jobs = {}
        self.prev = dict(self._totals(self.t)[0])
        self.cv = threading.Condition(); self.seq = 0
        self.data = self._sample()
        self.thread = None

    def work(self, kind):
        """the engine turns to "prompt", "decode" or None (idle)"""
        with self.lock:
            now = time.perf_counter()
            if self.kind:
                self.busy[self.kind] += now - self.t
            self.kind, self.t = kind, now

    def add(self, job):
        with self.lock:
            self.jobs[job.task] = job

    def remove(self, job):
        with self.lock:
            if self.jobs.pop(job.task, None) is not None:
                self.closed["prompt"] += job.session.prompt_done()
                self.closed["decode"] += job.session.result.predicted_n

    def _totals(self, now):
        n, busy, rows = dict(self.closed), dict(self.busy), []
        if self.kind:
            busy[self.kind] += now - self.t
        for j in self.jobs.values():
            s, r = j.session, j.session.result
            p, g, dec = s.prompt_done(), r.predicted_n, s.t1 > 0.0
            n["prompt"] += p; n["decode"] += g
            rows.append({"task": j.task, "slot": j.slot_id, "state": "decode" if dec else "prompt", "prompt_total": r.prompt_total,
                         "prompt_cached": r.cached, "prompt_n": r.prompt_n, "prompt_done": p,
                         "prompt_ms": r.prompt_ms if dec else 1000 * (now - s.t0) if s.t0 else 0.0,
                         "predicted_n": g, "predicted_ms": 1000 * (now - s.t1) if dec else 0.0})
        return {"n": n, "busy": busy}, rows

    def _sample(self):
        with self.lock:
            now = time.perf_counter()
            cur, rows = self._totals(now); prev, self.prev = self.prev, cur; kind = self.kind
        def speed(k):
            dn, dt = cur["n"][k] - prev["n"][k], cur["busy"][k] - prev["busy"][k]
            return round(dn / dt, 2) if dn > 0 and dt > 1e-4 else 0.0
        m = self.sched.model
        return {"time": time.time(), "interval_ms": int(1000 * self.INTERVAL), "state": kind or "idle",
                "prompt_per_second": speed("prompt"), "predicted_per_second": speed("decode"),
                "active": rows, "queued": self.sched.queued_count(), "last": getattr(m, "last", None) or None}

    def _run(self):
        note = {}
        while not self.sched.stopping.wait(self.INTERVAL):
            d = self._sample()
            with self.cv:
                self.data = d; self.seq += 1; self.cv.notify_all()
            for r in d["active"]:   # decoding requests log themselves (GenSession)
                if r["state"] == "prompt" and r["prompt_ms"] - note.get(r["task"], 0.0) >= 1000 * PROGRESS_LOG_S:
                    note[r["task"]] = r["prompt_ms"]
                    _log(r["task"], ("update_slots", f"reading the prompt, {r['prompt_done']} of {r['prompt_n']} tokens, "
                                                     f"{d['prompt_per_second']:.2f} tokens per second"), slot=r["slot"])
            note = {k: v for k, v in note.items() if any(r["task"] == k for r in d["active"])}
        with self.cv:
            self.seq += 1; self.cv.notify_all()

    def start(self):
        if self.thread is None:
            self.thread = threading.Thread(target=self._run, name="ae-live", daemon=True); self.thread.start()

    def wait(self, seq, timeout=5.0):
        """the next sample after number seq -> (number, sample)"""
        with self.cv:
            self.cv.wait_for(lambda: self.seq > seq, timeout)
            return self.seq, self.data


class Scheduler:
    """Dedicated single-thread GPU scheduler: interleaves turns across N sequence slots with prefix-cache affinity."""

    def __init__(self, model, eng, gens, lock, stopping, gpumon=None, quantum=None, prefill_chunk=None):
        self.model = model
        self.eng = eng
        self.gens = list(gens)
        self.lock = lock
        self.stopping = stopping
        self.gpumon = gpumon
        self.quantum = int(quantum if quantum is not None else os.environ.get("AE_QUANTUM", "4"))
        self.prefill_chunk = int(prefill_chunk if prefill_chunk is not None else os.environ.get("AE_PREFILL_CHUNK", "512"))
        self.cv = threading.Condition()
        self.idle_slots = list(range(len(self.gens)))
        self.slot_last_used = {s: 0 for s in range(len(self.gens))}
        self.use_seq = 0
        self.active = collections.deque()
        self.waiting = collections.deque()
        self._worker = None
        self._next_task = 0
        self.burst_t0 = None
        self.burst_tokens = 0
        self.burst_reqs = 0
        self.burst_peak = 0
        self.win_t0 = None
        self.win_tokens = 0
        self.last_agg = None
        self.eng_stats = None
        self._read_stats()
        self.live = LiveSpeed(self)
        self.live.start()

    def _read_stats(self):
        """Expert-cache counters. Reading them makes the engine run its pending cache bookkeeping, so only the thread that
        drives the engine may do it. /stats is answered on other threads, from the copy kept here."""
        if hasattr(self.eng, "stats"):
            self.eng_stats = self.eng.stats()
        return self.eng_stats

    def _ensure_worker(self):
        if self._worker is None:
            self._worker = threading.Thread(target=self._loop, name="ae-sched", daemon=True)
            self._worker.start()

    def submit(self, ids, params, max_tokens, stop, cache, images=()):
        if not ids:
            raise ValueError("empty prompt")
        if len(ids) + 1 >= self.eng.n_ctx:
            raise ValueError(f"prompt of {len(ids)} tokens does not fit the context of {self.eng.n_ctx}")
        with self.cv:
            self._next_task += 1
            if self.model is not None:
                self.model.requests = self._next_task
            job = _Job(self._next_task, ids, params, max_tokens, stop, cache, images)
            if self.stopping.is_set():
                r = Result(prompt_total=len(ids), finish_reason="cancelled")
                job.out_q.put(("done", r))
                return job
            self._ensure_worker()
            self.waiting.append(job)
            self.cv.notify_all()
            return job

    def wake(self):
        with self.cv:
            self.cv.notify_all()

    def active_count(self):
        with self.cv:
            return len(self.active)

    def queued_count(self):
        with self.cv:
            return len(self.waiting)

    def _pick_slot(self, job):
        # Prefer longest reusable prefix match, then empty unused slot (preserve warm caches), then LRU idle slot.
        best = max(
            self.idle_slots,
            key=lambda s: (
                self.gens[s].reusable_prefix(job.ids, job.cache),
                1 if not self.gens[s].hist else 0,
                -self.slot_last_used[s],
            ),
        )
        self.idle_slots.remove(best)
        return best

    def _release_job(self, job, err=None):
        clk = None
        self.live.remove(job)
        if job.gpumon_mark is not None and self.gpumon is not None:
            clk = self.gpumon.release(job.gpumon_mark)
            job.gpumon_mark = None
        if err is not None:
            job.out_q.put(("error", err))
        else:
            r = job.session.result if job.session is not None else Result(prompt_total=len(job.ids), finish_reason="cancelled")
            if job.session is not None:
                t0 = _zero_timing() if job.t_acc is not None else None
                s0 = _zero_stats() if job.s_acc is not None else None
                perf = perf_summary(r, t0, job.t_acc, s0, job.s_acc, clk)
                if self.model is not None:
                    self.model.last = dict(r.timings(), finish_reason=r.finish_reason, perf=perf)
                log_event(job.task, "end", r, self.eng.n_ctx, slot=job.slot_id)
                log_perf(job.task, perf, slot=job.slot_id)
            job.out_q.put(("done", r))
        with self.cv:
            if job.slot_id is not None:
                self.use_seq += 1
                self.slot_last_used[job.slot_id] = self.use_seq
                self.idle_slots.append(job.slot_id)
            idle = not self.active and not self.waiting
            if idle:
                if self.burst_peak > 1 and self.burst_t0 is not None and self.burst_tokens > 0:
                    dt = max(time.perf_counter() - self.burst_t0, 1e-6)
                    tps = self.burst_tokens / dt
                    self.last_agg = {
                        "tokens": self.burst_tokens,
                        "users": self.burst_reqs,
                        "peak_concurrent": self.burst_peak,
                        "seconds": dt,
                        "tokens_per_second": tps,
                    }
                    print(f"slot        total: {self.burst_reqs} users (peak {self.burst_peak} concurrent) | "
                          f"{self.burst_tokens} tokens in {dt:.2f}s, {tps:.2f} tokens per second", flush=True)
                self.burst_t0 = None
                self.burst_tokens = 0
                self.burst_reqs = 0
                self.burst_peak = 0
                self.win_t0 = None
                self.win_tokens = 0
            elif len(self.active) <= 1:
                self.win_t0 = None
                self.win_tokens = 0
            self.cv.notify_all()

    def _admit_locked(self):
        # Drop cancelled jobs still in the wait queue before assigning slots.
        kept = collections.deque()
        while self.waiting:
            job = self.waiting.popleft()
            if job.cancelled.is_set() or self.stopping.is_set():
                r = Result(prompt_total=len(job.ids), finish_reason="cancelled")
                job.out_q.put(("done", r))
            else:
                kept.append(job)
        self.waiting = kept
        while self.waiting and self.idle_slots:
            job = self.waiting.popleft()
            s = self._pick_slot(job)
            job.slot_id = s
            _log(job.task, ("launch_slot_", "processing task"), slot=s)

            def make_on_token(j):
                def _on(tok, piece):
                    if j.cancelled.is_set():
                        return False
                    timings = j.session.result.timings() if j.session is not None else None
                    j.out_q.put(("token", tok, piece, timings))
                    return True
                return _on

            def make_on_event(j, slot):
                def _ev(kind, res):
                    if kind == "prefill":
                        j.t_acc = _zero_timing() if hasattr(self.eng, "timing") else None
                        j.s_acc = _zero_stats() if hasattr(self.eng, "stats") else None
                        if self.gpumon is not None:
                            j.gpumon_mark = self.gpumon.acquire()
                    log_event(j.task, kind, res, self.eng.n_ctx, slot=slot)
                return _ev

            job.session = self.gens[s].start(
                job.ids, job.params, max_tokens=job.max_tokens, stop=job.stop,
                on_token=make_on_token(job), cache=job.cache,
                should_stop=lambda j=job: j.cancelled.is_set() or self.stopping.is_set(),
                on_event=make_on_event(job, s), images=job.images,
            )
            self.active.append(job)
            self.live.add(job)
            self.burst_reqs += 1
            self.burst_peak = max(self.burst_peak, len(self.active))
            if len(self.active) > 1 and self.win_t0 is None:
                self.win_t0 = time.perf_counter()
                self.win_tokens = 0

    def _loop(self):
        while not self.stopping.is_set():
            with self.cv:
                self._admit_locked()
                if not self.active:
                    self.live.work(None)
                    self.cv.wait(timeout=0.5)
                    continue
                job = self.active.popleft()
                n_active = len(self.active) + 1
            if n_active == 1:
                pchunk, mlaunches = None, 1
            else:
                pchunk, mlaunches = self.prefill_chunk, self.quantum
            err = None
            more = False
            with self.lock:
                if self.stopping.is_set():
                    if job.session is not None:
                        job.session.result.finish_reason = "cancelled"
                        job.session._finish()
                    more = False
                else:
                    was_decode = job.session.phase == "decode"
                    prev_n = job.session.result.predicted_n
                    self.live.work("decode" if was_decode else "prompt")
                    t0 = self.eng.timing() if was_decode and hasattr(self.eng, "timing") else None
                    s0 = self._read_stats() if was_decode else None
                    try:
                        more = job.session.step(prefill_chunk=pchunk, max_launches=mlaunches)
                    except Exception as ex:
                        err = ex
                        more = False
                    if err is None:
                        delta_n = job.session.result.predicted_n - prev_n
                        if delta_n > 0:
                            if self.burst_t0 is None:
                                self.burst_t0 = job.session.t1 or time.perf_counter()
                            self.burst_tokens += delta_n
                            if self.win_t0 is not None:
                                self.win_tokens += delta_n
                        if n_active > 1 and self.win_t0 is not None:
                            now = time.perf_counter()
                            dt = now - self.win_t0
                            if dt >= PROGRESS_LOG_S and self.win_tokens > 0:
                                tps = self.win_tokens / dt
                                self.last_agg = {
                                    "tokens": self.win_tokens,
                                    "users": n_active,
                                    "peak_concurrent": self.burst_peak,
                                    "seconds": dt,
                                    "tokens_per_second": tps,
                                }
                                print(f"slot        total: {n_active} active users | {self.win_tokens} tokens in {dt:.2f}s, {tps:.2f} tokens per second", flush=True)
                                self.win_t0 = now
                                self.win_tokens = 0
                        if was_decode and job.t_acc is not None:
                            _accum_timing(job.t_acc, t0, self.eng.timing())
                            _accum_stats(job.s_acc, s0, self._read_stats())
            if more and not self.stopping.is_set():
                with self.cv:
                    self.active.append(job)
            else:
                self._release_job(job, err=err)
        # Drain any remaining active/queued jobs cleanly so HTTP handler threads wake up.
        with self.cv:
            rem_active = list(self.active); self.active.clear()
            rem_wait = list(self.waiting); self.waiting.clear()
        for job in rem_active:
            if job.session is not None and job.session.phase != "done":
                job.session.result.finish_reason = "cancelled"
                job.session._finish()
            self._release_job(job)
        for job in rem_wait:
            job.out_q.put(("done", Result(prompt_total=len(job.ids), finish_reason="cancelled")))

    def stop(self, timeout=60.0):
        self.stopping.set()
        with self.cv:
            self.cv.notify_all()
        if self._worker is not None and self._worker is not threading.current_thread():
            self._worker.join(timeout=timeout)
        if self.live.thread is not threading.current_thread():   # it reads the engine's progress: gone before the engine is
            self.live.thread.join(timeout=5.0)


class Model:
    def __init__(self, path, ctx, reserve_gib, alias=None, defaults=None, chat_kwargs=None, env=None, spec_ngram=True, dflash2=None,
                 dflash2_n_max=DFLASH2_N_MAX, users=1, n_ckpt=4, loop_guard=True, mmproj=None, image_max_tokens=1024):
        self.loop_guard = loop_guard
        self.path = path
        self.kv = read_kv(path)
        self.tok = Tokenizer(self.kv)
        tmpl = self.kv.get("tokenizer.chat_template")
        eos = self.kv.get("tokenizer.ggml.eos_token_id")
        self.fmt = reply_format(tmpl)
        # the tokenizer adds the BOS; Mistral's template closes earlier replies with the EOS
        self.template = ChatTemplate(tmpl, eos=self.tok.tokens[eos] if self.fmt.opens and eos is not None else "") if tmpl else None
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
        if int(users) > 1:
            env["AE_USERS"] = str(int(users))
        self.eng = Engine(path, ctx=ctx, reserve_gib=reserve_gib, env=env, lib=None if os.environ.get("AE_LIB") else LIBS.get(self.kv.get("general.architecture")))
        self.gpumon = GpuMonitor(self.eng.pci_bus_id())
        self.image_token = self.tok.id("<|image_pad|>")
        self.vision = None
        if mmproj:
            if not getattr(self.eng, "has_images", False):
                raise SystemExit("ampere-native: this engine library has no image input, run ./ampere.sh engine-build")
            try:
                self.vision = VisionEncoder(mmproj, path, self.eng.n_embd, max_tokens=image_max_tokens)
            except ValueError as ex:
                print(f"WARNING: {ex}; images are refused", flush=True)
            else:
                print(f"image input: {os.path.basename(mmproj)} on the CPU, up to {self.vision.max_tokens} tokens per image", flush=True)
        if dflash2:   # DFlash2 block drafts (optionally preceded by high-confidence n-gram lookup)
            extra = " + n-gram" if spec_ngram else ""
            print(f"speculative decoding: DFlash2{extra}, {max(1, min(int(dflash2_n_max), self.eng.draft_max))} draft tokens per step ({os.path.basename(dflash2)})", flush=True)
        vmax = max(1, int(getattr(self.eng, "verify_max", 1)))
        if vmax > 4:
            print(f"wide verification: n-gram drafts up to {vmax - 1} tokens in one batched pass", flush=True)
        def make_spec():
            if dflash2:
                df = DFlash2Draft(self.eng, dflash2_n_max)
                return HybridDraft(df, max_draft=vmax - 1) if spec_ngram else df
            return AdaptiveDraft(SamDraft(n_min=2, max_draft=max(3, vmax - 1)), k_max=max(3, vmax - 1)) if spec_ngram else None
        self.n_slots = max(1, int(getattr(self.eng, "n_slots", 1)))
        shared_cost = LaunchCost(vmax)
        bounds = [t for t in map(self.tok.id, ("[INST]", "[TOOL_RESULTS]") if self.fmt.opens else ("<|im_start|>",)) if t is not None]
        self.gens = [Generator(self.eng, self.tok, stop, spec=make_spec(), slot_id=s, cost=shared_cost, n_ckpt=n_ckpt, boundary_ids=bounds,
                               image_token=self.image_token)
                     for s in range(self.n_slots)]
        self.gen = self.gens[0]
        d = SamplingParams()
        d.temperature = float(self.kv.get("general.sampling.temp", d.temperature))
        d.top_k = int(self.kv.get("general.sampling.top_k", d.top_k))
        d.top_p = float(self.kv.get("general.sampling.top_p", d.top_p))
        d.min_p = float(self.kv.get("general.sampling.min_p", d.min_p))
        for k, v in (defaults or {}).items():
            if v is not None:
                setattr(d, k, v)
        self.defaults = d
        self.chat_kwargs = dict(chat_kwargs or {})
        self.lock = threading.Lock()
        self.stopping = threading.Event()   # shutdown: generation ends at its next token (see serve)
        self.sched = Scheduler(self, self.eng, self.gens, self.lock, self.stopping, self.gpumon)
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
        if self.fmt.opens and kw.get("reasoning_effort"):
            kw["reasoning_effort"] = EFFORT_MISTRAL.get(kw["reasoning_effort"], kw["reasoning_effort"])
        tools = body.get("tools") if body.get("tool_choice") != "none" else None
        msgs = body.get("messages") or []
        if self.loop_guard:
            msgs, n = break_loop(msgs)
            if n:
                print(f"loop guard: the same reply got the same result {n} times, adding a note to the last message (--loop-guard off disables)", flush=True)
        text = self.template.render(msgs, tools=tools, add_generation_prompt=True, **kw)
        thinking = text.rstrip().endswith(self.fmt.think_open)
        return text, thinking, tools

    def chat_ids(self, body):
        """-> (token ids, images as [(position, Image)], prompt ends in an open <think>, tools)"""
        files = message_images(body.get("messages"))
        if files and self.vision is None:
            raise ValueError("this server has no image input: run ./ampere.sh vision once, then start it again (without --mmproj off)")
        text, thinking, tools = self.chat_prompt(body)
        ids = self.tok.encode(text, special=True); images = []
        if files:
            ids, images = place(ids, [self.vision.encode(b) for b in files], self.image_token)
        return ids, images, thinking, tools


# llama-server style log lines
def _log(task, msg, slot=0):
    print(f"slot {msg[0]:>12}: id {slot:2d} | task {task} | {msg[1]}", flush=True)


def log_event(task, kind, r, n_ctx, slot=0):
    t = r.timings()
    if kind == "start":
        _log(task, ("launch_slot_", "processing task"), slot=slot)
    elif kind == "prefill":
        if r.cached:
            _log(task, ("update_slots", f"n_past = {r.cached}, prompt cache reused"), slot=slot)
        _log(task, ("update_slots", f"new prompt, n_ctx_slot = {n_ctx}, n_prompt_tokens = {r.prompt_total}, n_tokens evaluated = {r.prompt_n}"), slot=slot)
        _log(task, ("update_slots", f"prompt done, n_past = {r.prompt_total}, {t['prompt_ms']:.2f} ms, {t['prompt_per_second']:.2f} tokens per second"), slot=slot)
    elif kind == "progress":
        d = f", draft acceptance {t['draft_n_accepted']}/{t['draft_n']}" if t["draft_n"] else ""
        _log(task, ("update_slots", f"generating, n_decoded = {t['predicted_n']}, {t['predicted_per_second']:.2f} tokens per second{d}"), slot=slot)
    elif kind == "end":
        _log(task, ("print_timing", ""), slot=slot)
        pn, pm, gn, gm = t["prompt_n"], t["prompt_ms"], t["predicted_n"], t["predicted_ms"]
        print(f"prompt eval time = {pm:10.2f} ms / {pn:5d} tokens ({pm / max(pn, 1):8.2f} ms per token, {t['prompt_per_second']:8.2f} tokens per second)")
        print(f"       eval time = {gm:10.2f} ms / {gn:5d} tokens ({gm / max(gn, 1):8.2f} ms per token, {t['predicted_per_second']:8.2f} tokens per second)")
        print(f"      total time = {pm + gm:10.2f} ms / {pn + gn:5d} tokens")
        if t["draft_n"]:
            print(f"draft acceptance rate = {t['draft_n_accepted'] / t['draft_n']:.5f} ({t['draft_n_accepted']:5d} accepted / {t['draft_n']:5d} generated)")
        _log(task, ("release", f"stop processing: n_past = {r.prompt_total + gn}, finish reason = {r.finish_reason}"), slot=slot)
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


def log_perf(task, p, slot=0):
    parts = []
    for n, v in p["launches"].items():
        k = f", kernel {v['kernel_ms']:.1f}" if "kernel_ms" in v else ""
        parts.append(f"{n} tok {v['count']} x {v['ms']:.1f} ms{k}")
    if parts:
        line = "launches " + " | ".join(parts)
        if "host_ms" in p:
            line += f"; per launch: kernel {p['kernel_ms']:.1f} ms, host {p['host_ms']:.2f} ms (inputs {p['inputs_ms']:.2f}, cache {p['cache_ms']:.2f})"
        _log(task, ("perf", line), slot=slot)
    x = []
    if "experts_vram_pct" in p:
        x.append(f"experts {p['experts_vram_pct']:.1f}% from VRAM, {p['experts_ram_per_launch']:.1f} from RAM per launch, {p['promotions']} promoted")
    g = p.get("gpu")
    if g:
        m = f", memory {g['mclk_avg']:.0f} MHz (min {g['mclk_min']})" if g.get("mclk_avg") else ""
        b = f", busy {g['busy_avg']:.0f}%" if g.get("busy_avg") is not None else ""
        x.append(f"GPU clock {g['sclk_avg']:.0f} MHz (min {g['sclk_min']}, max {g['sclk_max']}){m}{b}")
    if x:
        _log(task, ("perf", "; ".join(x)), slot=slot)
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
            self.send_header("Content-Type", "application/json")
            self.send_header("Connection", "close")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers(); self.wfile.write(b)
            self.close_connection = True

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
                s = M.sched.eng_stats; tot = s["expert_hits"] + s["expert_misses"]
                active = M.sched.active_count()
                return self._json(200, {"model": M.name, "engine": "ampere-native", "n_ctx": M.eng.n_ctx, "requests": M.requests,
                                        "slots": M.n_slots, "active_slots": active, "queued": M.sched.queued_count(),
                                        "busy": active > 0 or M.lock.locked(), "last": M.last, "aggregate": M.sched.last_agg,
                                        "expert_cache_hit_rate": s["expert_hits"] / tot if tot else None, "expert_stats": s,
                                        "placement": M.eng.info(), "memory": _sysfs_mem()})
            if p == "/live":
                return self._json(200, M.sched.live.data)
            if p == "/live/stream":   # server-sent events, one per sample
                self._stream_head(); seq = -1
                try:
                    while not M.sched.stopping.is_set():
                        seq, d = M.sched.live.wait(seq); _sse(self, d)
                except OSError:
                    pass
                return
            if p in ("/props",):
                return self._json(200, {"default_generation_settings": {"n_ctx": M.eng.n_ctx}, "total_slots": M.n_slots, "model_path": M.path,
                                        "modalities": {"vision": M.vision is not None, "audio": False},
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
        def _run(self, ids, params, max_tokens, stop, cache, on_piece, images=()):
            job = M.sched.submit(ids, params, max_tokens=max_tokens, stop=stop, cache=cache, images=images)
            while True:
                item = job.out_q.get()
                kind = item[0]
                if kind == "token":
                    _, tok, piece, timings = item
                    try:
                        keep = (on_piece(tok, piece, timings) is not False) if on_piece else True
                    except OSError:
                        keep = False
                    if not keep:
                        job.cancelled.set()
                        M.sched.wake()
                        return Result(prompt_total=len(ids), finish_reason="cancelled")
                elif kind == "done":
                    return item[1]
                elif kind == "error":
                    raise item[1]

        def _stream_head(self):
            self.send_response(200); self._cors()
            self.send_header("Content-Type", "text/event-stream"); self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close"); self.end_headers()
            self.close_connection = True

        def chat(self, body):
            ids, images, thinking, tools = M.chat_ids(body)
            params = M.params(body)
            max_tokens = int(body.get("max_completion_tokens") or body.get("max_tokens") or body.get("n_predict") or (M.eng.n_ctx - len(ids) - 1))
            stop = body.get("stop") or []
            stop = [stop] if isinstance(stop, str) else list(stop)
            cid, created = "chatcmpl-" + uuid.uuid4().hex[:24], int(time.time())
            cache = body.get("cache_prompt", True)
            if not body.get("stream"):
                r = self._run(ids, params, max_tokens, stop, cache, None, images)
                reasoning, content, tc = split_reply(r.text, thinking, M.fmt)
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
                                        "usage": r.usage(cache),
                                        "timings": r.timings()})
            self._stream_head()
            sp = StreamSplitter(thinking, M.fmt)

            def chunk(delta, fin=None, extra=None, timings=None):
                o = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": M.name,
                     "choices": [{"index": 0, "delta": delta, "finish_reason": fin}]}
                if extra:
                    o.update(extra)
                elif timings is not None:
                    o["timings"] = timings   # live speed in every chunk (the final one carries the totals)
                _sse(self, o)

            chunk({"role": "assistant", "content": None})

            def on_piece(_t, s, timings=None):
                try:
                    for kind, piece in sp.push(s) if _t is not None or s else []:
                        chunk({"reasoning_content": piece} if kind == "reasoning" else {"content": piece}, timings=timings)
                    if _t is None:
                        for kind, piece in sp.finish():
                            chunk({"reasoning_content": piece} if kind == "reasoning" else {"content": piece}, timings=timings)
                except (BrokenPipeError, ConnectionResetError):
                    return False
                return True
            r = self._run(ids, params, max_tokens, stop, cache, on_piece, images)
            if r.finish_reason == "cancelled":
                return
            for kind, piece in sp.finish():
                chunk({"reasoning_content": piece} if kind == "reasoning" else {"content": piece}, timings=r.timings())
            calls = parse_tool_calls(sp.tool, tools) if sp.tool and tools else []
            if sp.tool and not calls:
                chunk({"content": sp.tool}, timings=r.timings())
            for i, c in enumerate(calls):
                chunk({"tool_calls": [dict(c, index=i)]}, timings=r.timings())
            fin = "tool_calls" if calls else r.finish_reason
            usage = r.usage(cache)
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
                                        "usage": r.usage(cache),
                                        "timings": r.timings()})
            self._stream_head()

            def on_piece(_t, s, timings=None):
                try:
                    if s:
                        o = ({"content": s, "stop": False} if native else
                             {"id": cid, "object": "text_completion", "created": created, "model": M.name,
                              "choices": [{"index": 0, "text": s, "finish_reason": None}]})
                        if timings is not None:
                            o["timings"] = timings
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


_LOADING_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>AMPERE - Loading model</title>
<style>
  body { margin: 0; background: #141414; color: #e8e8e8; font: 15px/1.5 system-ui, -apple-system, sans-serif;
         display: flex; align-items: center; justify-content: center; height: 100vh; }
  .card { text-align: center; padding: 32px 40px; border: 1px solid #2c2c2c; border-radius: 12px; background: #1b1b1b; max-width: 520px; }
  .spin { width: 32px; height: 32px; margin: 0 auto 18px; border: 3px solid #333; border-top-color: #7ee7b7;
          border-radius: 50%; animation: r 0.9s linear infinite; }
  @keyframes r { to { transform: rotate(360deg); } }
  h1 { font-size: 18px; margin: 0 0 8px; font-weight: 600; }
  p { margin: 0; color: #9a9a9a; font-size: 14px; }
  .err { color: #ff8a8a; margin-top: 14px; white-space: pre-wrap; text-align: left; font-family: monospace; font-size: 12px; }
</style>
</head>
<body>
<div class="card">
  <div class="spin" id="spin"></div>
  <h1 id="title">Loading model&hellip;</h1>
  <p id="sub">%MODEL% &mdash; this page reloads automatically when ready.</p>
  <div class="err" id="err"></div>
</div>
<script>
async function poll() {
  try {
    const r = await fetch('/health', { cache: 'no-store' });
    if (r.ok) { location.reload(); return; }
    if (r.status === 500) {
      const d = await r.json().catch(() => ({}));
      document.getElementById('spin').style.display = 'none';
      document.getElementById('title').textContent = 'Model load failed';
      document.getElementById('err').textContent = (d.error && d.error.message) || 'Unknown error';
      return;
    }
  } catch (e) {}
  setTimeout(poll, 1500);
}
poll();
</script>
</body>
</html>
"""


def serve_loading(loader, name="model", host="0.0.0.0", port=8080):
    """Listen immediately on host:port and report 503 'Loading model' (like llama-server) until loader() returns."""
    import html, signal
    state = {"model": None, "handler": None, "error": None, "ready": threading.Event()}

    class LoadingH(BaseHTTPRequestHandler):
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
            self.send_header("Content-Type", "application/json")
            self.send_header("Connection", "close")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers(); self.wfile.write(b)
            self.close_connection = True

        def do_OPTIONS(self):
            self.send_response(204); self._cors(); self.send_header("Content-Length", "0"); self.end_headers()

        def _reply_loading(self):
            if state["error"] is not None:
                return self._json(500, {"error": {"code": 500, "message": state["error"], "type": "server_error"}})
            p = self.path.split("?")[0]
            if self.command == "GET" and p in ("/", "/index.html"):
                b = _LOADING_HTML.replace("%MODEL%", html.escape(name)).encode("utf-8")
                self.send_response(503); self._cors()
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Retry-After", "2")
                self.send_header("Connection", "close")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers(); self.close_connection = True; return self.wfile.write(b)
            return self._json(503, {"error": {"code": 503, "message": "Loading model", "type": "unavailable_error"}})

        def do_GET(self):
            return self._reply_loading()

        def do_POST(self):
            try:
                n = int(self.headers.get("Content-Length") or 0)
                if n > 0:
                    self.rfile.read(n)
            except ValueError:
                pass
            return self._reply_loading()

    httpd = ThreadingHTTPServer((host, port), LoadingH)
    httpd.daemon_threads = True

    def term(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, term)

    def _load():
        try:
            m = loader()
        except Exception as e:
            traceback.print_exc()
            state["error"] = f"{type(e).__name__}: {e}"
            print(f"ampere-native: failed to load {name}: {state['error']}", flush=True)
            return
        state["model"] = m
        httpd.RequestHandlerClass = make_handler(m)
        state["ready"].set()
        slots = f" ({m.n_slots} slots)" if getattr(m, "n_slots", 1) > 1 else ""
        print(f"ampere-native: serving {m.name} on http://{host}:{port}{slots}", flush=True)

    th = threading.Thread(target=_load, name="ae-loader", daemon=True)
    th.start()
    print(f"ampere-native: listening on http://{host}:{port} (loading {name}...)", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        if state["model"] is not None:
            shutdown_engine(state["model"])


def serve(model: Model, host="0.0.0.0", port=8080):
    import signal
    httpd = ThreadingHTTPServer((host, port), make_handler(model))
    httpd.daemon_threads = True

    def term(*_):   # systemctl stop / kill: shut down like Ctrl-C (the engine saves its expert statistics on close)
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, term)
    slots = f" ({model.n_slots} slots)" if getattr(model, "n_slots", 1) > 1 else ""
    print(f"ampere-native: serving {model.name} on http://{host}:{port}{slots}", flush=True)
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
    if getattr(model, "sched", None) is not None:
        model.sched.stop(timeout=timeout)
    if model.lock.acquire(timeout=timeout):
        model.eng.close()
        return True
    # a launch that does not end: leave the teardown to the kernel driver, which stops the GPU queues before it
    # frees their memory (an ordinary interpreter exit would run the HIP runtime's destructors under the launch)
    print("ampere-native: a request is still running on the GPU; exiting without freeing the engine", flush=True)
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(1)
