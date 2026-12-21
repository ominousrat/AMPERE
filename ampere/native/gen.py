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


class Generator:
    """Owns one engine sequence. Not thread safe: the server serialises requests."""
    CKPT = 0   # checkpoint slot: state before the last token of the previous prompt

    def __init__(self, eng, tok, stop_ids=(), spec=None):
        self.eng, self.tok = eng, tok
        # speculative decoding: drafter(history) -> list of proposed next tokens (verified in one engine launch)
        self.spec = spec
        self.hist = []          # tokens the engine has consumed
        self.ckpt = None        # tokens covered by the checkpoint
        self.stop_ids = set(stop_ids)
        self.last = {}          # telemetry of the last request
        self.live = None        # the Result of the request in progress
        self.cost = LaunchCost(max(1, getattr(eng, "verify_max", 1)))   # measured launch cost (drafter, perf log)

    # bring the engine to: all of ids[:-1] consumed; returns logits-ready greedy token after feeding ids[-1]
    def _prefill(self, ids, cache=True):
        e = self.eng
        reuse = 0
        if cache:
            c = lcp(self.hist, ids)
            if c == len(self.hist) and c < len(ids):
                reuse = c
            elif self.ckpt is not None and lcp(self.ckpt, ids) == len(self.ckpt) and len(self.ckpt) < len(ids):
                if e.load(self.CKPT) >= 0:
                    self.hist = list(self.ckpt); reuse = len(self.hist)
        if reuse == 0 and self.hist:
            e.reset(); self.hist = []
        todo = ids[reuse:]
        head = todo[:-1]
        if len(head) >= 4 and hasattr(e, "batch"):
            e.batch(head, n_out=0)   # batched prefill (several hundred t/s against ~70 token by token)
            self.hist.extend(head)
        else:
            for t in head:
                e.step(t, False); self.hist.append(t)
        # checkpoint just before the last prompt token: the next turn's prompt usually extends at least this far
        if cache and len(ids) > 1:
            e.save(self.CKPT); self.ckpt = list(self.hist)
        g = e.step(todo[-1], True); self.hist.append(todo[-1])
        return g, reuse, len(todo)

    def _launched(self, r, n, t_start):
        ms = 1000 * (time.perf_counter() - t_start)
        self.cost.add(n, ms)
        c = r.launches.setdefault(n, [0, 0.0]); c[0] += 1; c[1] += ms

    def generate(self, ids, params: SamplingParams, max_tokens=512, stop=(), on_token=None, cache=True, should_stop=None,
                 on_event=None):
        """on_event(kind, result) for logs: 'prefill' after the prompt, 'progress' every few seconds while generating"""
        """on_token(token_id, text_piece) -> False to cancel; stop: strings that end generation (not included)"""
        if not ids:
            raise ValueError("empty prompt")
        if len(ids) + 1 >= self.eng.n_ctx:
            raise ValueError(f"prompt of {len(ids)} tokens does not fit the context of {self.eng.n_ctx}")
        r = Result(prompt_total=len(ids))
        self.live = r   # read by the server while streaming (live tokens/s); predicted_* kept current below
        t0 = time.perf_counter()
        greedy, r.cached, r.prompt_n = self._prefill(ids, cache)
        t1 = time.perf_counter(); r.prompt_ms = 1000 * (t1 - t0)
        if on_event:
            on_event("prefill", r)
        t_note = t1
        sampler = Sampler(params)
        dec = StreamDecoder(self.tok)
        text = ""; stop = [s for s in stop if s]
        hold = max((len(s) for s in stop), default=0)
        emitted = 0; hit = -1
        e = self.eng
        vmax = getattr(e, "verify_max", 1)
        set_cost = getattr(self.spec, "set_cost", None)
        queue = [sampler.sample(e, greedy, self.hist)]   # sampled, not yet emitted; all but the last already consumed
        while True:
            tok = queue.pop(0)
            if tok in self.stop_ids:
                r.finish_reason = "stop"; break
            r.tokens.append(tok)
            r.predicted_n = len(r.tokens); r.predicted_ms = 1000 * (time.perf_counter() - t1)
            text += dec.push(tok)
            hit = -1
            for s in stop:
                j = text.find(s, max(0, emitted - len(s)))
                if j >= 0 and (hit < 0 or j < hit):
                    hit = j
            if hit >= 0:
                text = text[:hit]
                if on_token and len(text) > emitted:
                    on_token(tok, text[emitted:])
                emitted = len(text); r.finish_reason = "stop"; break
            safe = len(text) - hold if stop else len(text)
            if on_token and safe > emitted:
                if on_token(tok, text[emitted:safe]) is False:
                    r.finish_reason = "cancelled"; break
                emitted = safe
            if on_event and time.perf_counter() - t_note > 5.0:
                t_note = time.perf_counter()
                r.predicted_ms = 1000 * (t_note - t1); r.predicted_n = len(r.tokens)
                on_event("progress", r)
            if should_stop and should_stop():
                r.finish_reason = "cancelled"; break
            if len(r.tokens) >= max_tokens:
                r.finish_reason = "length"; break
            if len(self.hist) + 1 >= e.n_ctx:
                r.finish_reason = "length"; break
            if queue:
                continue   # an accepted draft: the engine has consumed it already
            drafts = []
            if self.spec is not None and vmax > 1:
                room = min(vmax - 1, max_tokens - len(r.tokens) - 1, e.n_ctx - len(self.hist) - 2)
                if room > 0:
                    if set_cost:
                        set_cost(self.cost.relative())
                    drafts = list(self.spec(self.hist + [tok]))[:room]
            tl = time.perf_counter()
            if not drafts:
                greedy = e.step(tok, True); self.hist.append(tok)
                queue.append(sampler.sample(e, greedy, self.hist))
                self._launched(r, 1, tl)
                continue
            # one launch over tok + drafts; position i is sampled from the target model, a draft stands while it
            # equals that sample (exact for any sampler, the drafts being deterministic)
            out = e.verify([tok] + drafts)
            acc = []
            for i in range(len(drafts) + 1):
                e.verify_select(i)
                y = sampler.sample(e, out[i], self.hist + [tok] + acc)
                if i < len(drafts) and y == drafts[i]:
                    acc.append(y); continue
                break
            e.accept(1 + len(acc))
            self._launched(r, 1 + len(drafts), tl)
            self.hist += [tok] + acc
            r.draft_n += len(drafts); r.draft_n_accepted += len(acc)
            fb = getattr(self.spec, "feedback", None)
            if fb:
                fb(len(drafts), len(acc))
            queue = acc + [y]
        text += dec.flush() if r.finish_reason != "stop" or hit < 0 else ""
        if on_token and len(text) > emitted and r.finish_reason != "cancelled":
            on_token(None, text[emitted:])
        r.text = text
        r.predicted_n = len(r.tokens)
        r.predicted_ms = 1000 * (time.perf_counter() - t1)
        self.last = r.timings()
        return r
