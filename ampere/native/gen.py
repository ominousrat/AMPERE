"""Generation loop of the native engine: prompt reuse, sampling, stop conditions, timings."""
import time
from dataclasses import dataclass, field

from ampere.native.draft import LaunchCost
from ampere.native.sampling import Sampler, SamplingParams
from ampere.native.tokenizer import StreamDecoder


def lcp(a, b):
    n = min(len(a), len(b)); i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


@dataclass
class Result:
    tokens: list = field(default_factory=list)
    text: str = ""
    finish_reason: str = "stop"
    prompt_n: int = 0          # prompt tokens evaluated (after cache reuse)
    prompt_total: int = 0
    prompt_ms: float = 0.0
    predicted_n: int = 0
    predicted_ms: float = 0.0
    draft_n: int = 0
    draft_n_accepted: int = 0
    cached: int = 0
    launches: dict = field(default_factory=dict)   # decode launches by token count: n -> [count, wall ms incl. sampling]

    def timings(self):
        return {"prompt_n": self.prompt_n, "prompt_ms": self.prompt_ms,
                "prompt_per_token_ms": self.prompt_ms / max(self.prompt_n, 1),
                "prompt_per_second": 1000.0 * self.prompt_n / self.prompt_ms if self.prompt_ms > 0 else 0.0,
                "predicted_n": self.predicted_n, "predicted_ms": self.predicted_ms,
                "predicted_per_token_ms": self.predicted_ms / max(self.predicted_n, 1),
                "predicted_per_second": 1000.0 * self.predicted_n / self.predicted_ms if self.predicted_ms > 0 else 0.0,
                "draft_n": self.draft_n, "draft_n_accepted": self.draft_n_accepted, "cache_n": self.cached}


class GenSession:
    """One in-flight generation on a Generator slot. step() advances one quantum and returns True while more work remains."""

    def __init__(self, gen, ids, params: SamplingParams, max_tokens=512, stop=(), on_token=None, cache=True,
                 should_stop=None, on_event=None):
        self.gen = gen
        self.ids = list(ids)
        self.params = params
        self.max_tokens = max_tokens
        self.stop = [s for s in stop if s]
        self.hold = max((len(s) for s in self.stop), default=0)
        self.on_token = on_token
        self.cache = cache
        self.should_stop = should_stop
        self.on_event = on_event
        self.result = Result(prompt_total=len(self.ids))
        self.sampler = Sampler(params)
        self.dec = StreamDecoder(gen.tok)
        self.text = ""
        self.emitted = 0
        self.hit = -1
        self.phase = "prepare"
        self.pending_head = []
        self.last_prompt_tok = None
        self.pending_tok = None
        self.t0 = 0.0
        self.t1 = 0.0
        self.t_note = 0.0

    def _finish(self):
        if self.phase == "done":
            return
        r = self.result
        self.text += self.dec.flush() if r.finish_reason != "stop" or self.hit < 0 else ""
        if self.on_token and len(self.text) > self.emitted and r.finish_reason != "cancelled":
            self.on_token(None, self.text[self.emitted:])
        r.text = self.text
        r.predicted_n = len(r.tokens)
        if self.t1 > 0.0:
            r.predicted_ms = 1000 * (time.perf_counter() - self.t1)
        self.gen.last = r.timings()
        self.phase = "done"

    def _emit_tokens(self, queue):
        r = self.result
        gen = self.gen
        for tok in queue:
            if tok in gen.stop_ids:
                r.finish_reason = "stop"; self._finish(); return False
            r.tokens.append(tok)
            r.predicted_n = len(r.tokens); r.predicted_ms = 1000 * (time.perf_counter() - self.t1)
            self.text += self.dec.push(tok)
            self.hit = -1
            for s in self.stop:
                j = self.text.find(s, max(0, self.emitted - len(s)))
                if j >= 0 and (self.hit < 0 or j < self.hit):
                    self.hit = j
            if self.hit >= 0:
                self.text = self.text[:self.hit]
                if self.on_token and len(self.text) > self.emitted:
                    self.on_token(tok, self.text[self.emitted:])
                self.emitted = len(self.text); r.finish_reason = "stop"; self._finish(); return False
            safe = len(self.text) - self.hold if self.stop else len(self.text)
            if self.on_token and safe > self.emitted:
                if self.on_token(tok, self.text[self.emitted:safe]) is False:
                    r.finish_reason = "cancelled"; self._finish(); return False
                self.emitted = safe
            if self.on_event and time.perf_counter() - self.t_note > 5.0:
                self.t_note = time.perf_counter()
                r.predicted_ms = 1000 * (self.t_note - self.t1); r.predicted_n = len(r.tokens)
                self.on_event("progress", r)
            if self.should_stop and self.should_stop():
                r.finish_reason = "cancelled"; self._finish(); return False
            if len(r.tokens) >= self.max_tokens:
                r.finish_reason = "length"; self._finish(); return False
            if len(gen.hist) + 1 >= gen.eng.n_ctx:
                r.finish_reason = "length"; self._finish(); return False
        return True

    def step(self, prefill_chunk=None, max_launches=1):
        """Advance the session. prefill_chunk=None prefills all remaining prompt tokens in one turn."""
        if self.phase == "done":
            return False
        gen = self.gen
        e = gen.eng
        r = self.result
        if hasattr(e, "select_slot"):
            e.select_slot(gen.slot_id)
        if self.phase == "prepare":
            if self.should_stop and self.should_stop():
                r.finish_reason = "cancelled"; self._finish(); return False
            self.t0 = time.perf_counter()
            reuse = 0
            if self.cache:
                c = lcp(gen.hist, self.ids)
                if c == len(gen.hist) and c < len(self.ids):
                    reuse = c
                elif gen.ckpt is not None and lcp(gen.ckpt, self.ids) == len(gen.ckpt) and len(gen.ckpt) < len(self.ids):
                    if e.load(gen.slot_id) >= 0:
                        gen.hist = list(gen.ckpt); reuse = len(gen.hist)
            if reuse == 0 and gen.hist:
                e.reset(); gen.hist = []
            todo = self.ids[reuse:]
            self.pending_head = todo[:-1]
            self.last_prompt_tok = todo[-1]
            r.cached = reuse
            r.prompt_n = len(todo)
            self.phase = "prefill"
        if self.phase == "prefill":
            if self.should_stop and self.should_stop():
                r.finish_reason = "cancelled"; self._finish(); return False
            if self.pending_head:
                k = len(self.pending_head) if prefill_chunk is None else min(len(self.pending_head), prefill_chunk)
                chunk = self.pending_head[:k]
                self.pending_head = self.pending_head[k:]
                if len(chunk) >= 4 and hasattr(e, "batch"):
                    e.batch(chunk, n_out=0)
                    gen.hist.extend(chunk)
                else:
                    for t in chunk:
                        e.step(t, False); gen.hist.append(t)
                if self.pending_head:
                    return True
            # checkpoint just before the last prompt token: the next turn's prompt usually extends at least this far
            if self.cache and len(self.ids) > 1:
                e.save(gen.slot_id); gen.ckpt = list(gen.hist)
            greedy = e.step(self.last_prompt_tok, True); gen.hist.append(self.last_prompt_tok)
            self.t1 = time.perf_counter(); r.prompt_ms = 1000 * (self.t1 - self.t0); self.t_note = self.t1
            if self.on_event:
                self.on_event("prefill", r)
            first = self.sampler.sample(e, greedy, gen.hist)
            if not self._emit_tokens([first]):
                return False
            self.pending_tok = first
            self.phase = "decode"
            return True
        vmax = getattr(e, "verify_max", 1)
        set_cost = getattr(gen.spec, "set_cost", None)
        for _ in range(max(1, max_launches)):
            if self.should_stop and self.should_stop():
                r.finish_reason = "cancelled"; self._finish(); return False
            tok = self.pending_tok
            drafts = []
            if gen.spec is not None and vmax > 1:
                room = min(vmax - 1, self.max_tokens - len(r.tokens) - 1, e.n_ctx - len(gen.hist) - 2)
                if room > 0:
                    if set_cost:
                        set_cost(gen.cost.relative())
                    drafts = list(gen.spec(gen.hist + [tok]))[:room]
            tl = time.perf_counter()
            if not drafts:
                greedy = e.step(tok, True); gen.hist.append(tok)
                y = self.sampler.sample(e, greedy, gen.hist)
                gen._launched(r, 1, tl)
                emitted_queue = [y]
            else:
                # one launch over tok + drafts; position i is sampled from the target model, a draft stands while it
                # equals that sample (exact for any sampler, the drafts being deterministic)
                out = e.verify([tok] + drafts)
                acc = []
                for i in range(len(drafts) + 1):
                    e.verify_select(i)
                    y = self.sampler.sample(e, out[i], gen.hist + [tok] + acc)
                    if i < len(drafts) and y == drafts[i]:
                        acc.append(y); continue
                    break
                e.accept(1 + len(acc))
                gen._launched(r, 1 + len(drafts), tl)
                gen.hist += [tok] + acc
                r.draft_n += len(drafts); r.draft_n_accepted += len(acc)
                fb = getattr(gen.spec, "feedback", None)
                if fb:
                    fb(len(drafts), len(acc))
                emitted_queue = acc + [y]
            if not self._emit_tokens(emitted_queue):
                return False
            self.pending_tok = emitted_queue[-1]
        return True


class Generator:
    """Owns one engine sequence slot. Not thread safe: the server / Scheduler serialises engine calls."""

    def __init__(self, eng, tok, stop_ids=(), spec=None, slot_id=0, cost=None):
        self.eng, self.tok = eng, tok
        self.slot_id = int(slot_id)
        # speculative decoding: drafter(history) -> list of proposed next tokens (verified in one engine launch)
        self.spec = spec
        self.hist = []          # tokens the engine has consumed in this slot
        self.ckpt = None        # tokens covered by the checkpoint
        self.stop_ids = set(stop_ids)
        self.last = {}          # telemetry of the last request
        self.live = None        # the Result of the request in progress
        self.cost = cost if cost is not None else LaunchCost(max(1, getattr(eng, "verify_max", 1)))

    def reusable_prefix(self, ids, cache=True):
        """Exact prompt prefix length reusable from this slot's live history or checkpoint."""
        if not cache or not ids:
            return 0
        c = lcp(self.hist, ids)
        if c == len(self.hist) and c < len(ids):
            return c
        if self.ckpt is not None and lcp(self.ckpt, ids) == len(self.ckpt) and len(self.ckpt) < len(ids):
            return len(self.ckpt)
        return 0

    def _launched(self, r, n, t_start):
        ms = 1000 * (time.perf_counter() - t_start)
        self.cost.add(n, ms)
        c = r.launches.setdefault(n, [0, 0.0]); c[0] += 1; c[1] += ms

    def start(self, ids, params: SamplingParams, max_tokens=512, stop=(), on_token=None, cache=True, should_stop=None,
              on_event=None):
        """Create a steppable GenSession; validates prompt length immediately."""
        if not ids:
            raise ValueError("empty prompt")
        if len(ids) + 1 >= self.eng.n_ctx:
            raise ValueError(f"prompt of {len(ids)} tokens does not fit the context of {self.eng.n_ctx}")
        sess = GenSession(self, ids, params, max_tokens=max_tokens, stop=stop, on_token=on_token, cache=cache,
                          should_stop=should_stop, on_event=on_event)
        self.live = sess.result
        return sess

    def generate(self, ids, params: SamplingParams, max_tokens=512, stop=(), on_token=None, cache=True, should_stop=None,
                 on_event=None):
        """on_event(kind, result) for logs: 'prefill' after the prompt, 'progress' every few seconds while generating"""
        """on_token(token_id, text_piece) -> False to cancel; stop: strings that end generation (not included)"""
        sess = self.start(ids, params, max_tokens=max_tokens, stop=stop, on_token=on_token, cache=cache,
                          should_stop=should_stop, on_event=on_event)
        while sess.step(prefill_chunk=None, max_launches=64):
            pass
        return sess.result
