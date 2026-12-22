"""Generation loop of the native engine: prompt reuse, sampling, stop conditions, timings."""
import time
from dataclasses import dataclass, field

from ampere.native.draft import LaunchCost
from ampere.native.sampling import Sampler, SamplingParams
from ampere.native.tokenizer import StreamDecoder
from ampere.native.vision import IMG_BASE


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

    def usage(self, cache=True):
        """the API's usage object. OpenAI's prompt_tokens includes the cached ones; cache_write_tokens (OpenRouter's name, read by agents such as
        pi) are the prompt tokens computed now, which the slot keeps for the next request"""
        n = self.cached + self.prompt_n
        return {"prompt_tokens": n, "completion_tokens": self.predicted_n, "total_tokens": n + self.predicted_n,
                "prompt_tokens_details": {"cached_tokens": self.cached, "cache_write_tokens": self.prompt_n if cache else 0}}


PROGRESS_LOG_S = 10.0   # console: one line per this many seconds of a running request


class GenSession:
    """One in-flight generation on a Generator slot. step() advances one quantum and returns True while more work remains."""

    def __init__(self, gen, ids, params: SamplingParams, max_tokens=512, stop=(), on_token=None, cache=True,
                 should_stop=None, on_event=None, images=()):
        self.gen = gen
        self.images = list(images)   # [(position in ids, vision.Image)]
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
        self.fed = (0, 0, None)   # prompt tokens done, tokens of the running batch, engine progress when it started

    def prompt_done(self):
        """prompt tokens processed so far, without the cached ones; read by other threads while a batch runs"""
        if self.t1 > 0.0:
            return self.result.prompt_n
        done, n, p0 = self.fed
        if p0 is not None:
            done += min(n, max(0, int((self.gen.eng.progress() or 0) - p0)))
        return done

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
            if self.on_event and time.perf_counter() - self.t_note > PROGRESS_LOG_S:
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
                reuse, src = gen._best_reuse(self.ids)
                if src is not None and src is not gen.LIVE:
                    if e.load(src.id) >= 0:
                        gen.hist = list(src.toks); gen._touch(src)
                    else:
                        gen._forget(src); reuse = 0
            if reuse == 0 and gen.hist:
                e.reset(); gen.hist = []
            if self.images or gen.had_images:
                e.image(reuse)   # forget images of an abandoned prompt beyond the reused part
                for pos, im in self.images:
                    if pos + im.n > reuse:
                        e.image(pos, im.gw, im.gh, im.emb)
                gen.had_images = True
            todo = self.ids[reuse:]
            self.pending_head = todo[:-1]
            self.last_prompt_tok = todo[-1]
            self.save_at = gen._plan_ckpts(self.ids, reuse) if self.cache else []
            r.cached = reuse
            r.prompt_n = len(todo)
            self.phase = "prefill"
        if self.phase == "prefill":
            if self.should_stop and self.should_stop():
                r.finish_reason = "cancelled"; self._finish(); return False
            if self.pending_head:
                k = len(self.pending_head) if prefill_chunk is None else min(len(self.pending_head), prefill_chunk)
                # stop at the next checkpoint boundary (message starts, see Generator._plan_ckpts)
                while self.save_at and self.save_at[0] <= len(gen.hist):
                    self.save_at.pop(0)
                if self.save_at:
                    k = min(k, self.save_at[0] - len(gen.hist))
                chunk = self.pending_head[:k]
                self.pending_head = self.pending_head[k:]
                pos = len(gen.hist)
                fed, prog = self.fed[0], getattr(e, "progress", None)
                self.fed = (fed, len(chunk), prog() if prog else None)
                # images only go through the batched path, as do the few tokens after them
                if self.images or (len(chunk) >= 4 and hasattr(e, "batch")):
                    e.batch([t if t < IMG_BASE else gen.image_token for t in chunk] if self.images else chunk, n_out=0)
                    gen.hist.extend(chunk)
                else:
                    for t in chunk:
                        e.step(t, False); gen.hist.append(t)
                self.fed = (fed + len(chunk), 0, None)
                gen._wrote(pos, chunk)
                if self.save_at and self.save_at[0] == len(gen.hist):
                    gen._save()
                    self.save_at.pop(0)
                if self.pending_head:
                    return True
            # checkpoint just before the last prompt token: the next turn's prompt usually extends at least this far
            # (regenerate, and templates that drop the reasoning of earlier replies)
            if self.cache and len(self.ids) > 1:
                gen._save()
            gen._wrote(len(gen.hist), [self.last_prompt_tok])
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
        # tokens before a sampled position: only built when the sampler reads them
        past = (lambda *new: gen.hist + [t for part in new for t in part]) if self.sampler.needs_history else (lambda *new: ())
        for _ in range(max(1, max_launches)):
            if self.should_stop and self.should_stop():
                r.finish_reason = "cancelled"; self._finish(); return False
            tok = self.pending_tok
            drafts = []
            tree = None
            if gen.spec is not None and vmax > 1:
                room = min(vmax - 1, self.max_tokens - len(r.tokens) - 1, e.n_ctx - len(gen.hist) - 2)
                if room > 0:
                    if set_cost:
                        set_cost(gen.cost.relative())
                    gen.hist.append(tok)   # lent to the drafter, not copied
                    try:
                        prop = gen.spec(gen.hist)
                    finally:
                        gen.hist.pop()
                    if hasattr(prop, "parents") and hasattr(prop, "toks"):
                        if len(prop.toks) > 1:
                            lim = min(len(prop.toks), room + 1)
                            tree = (list(prop.toks[:lim]), list(prop.parents[:lim]))
                    else:
                        drafts = list(prop)[:room]
                        if gen.had_images:   # a prompt-lookup draft may run into an image of the history
                            drafts = drafts[:next((i for i, t in enumerate(drafts) if t >= IMG_BASE), len(drafts))]
            tl = time.perf_counter()
            if tree is not None:
                ttoks, tpars = tree
                pos0 = len(gen.hist)
                out = e.verify_tree(ttoks, tpars)
                path = [0]; acc = []
                cur = 0
                while True:
                    e.verify_select(cur)
                    y = self.sampler.sample(e, out[cur], past([ttoks[0]], acc))
                    nxt = -1
                    for i in range(cur + 1, len(ttoks)):
                        if tpars[i] == cur and ttoks[i] == y:
                            nxt = i; break
                    if nxt < 0:
                        break
                    path.append(nxt); acc.append(y); cur = nxt
                e.accept_tree(path)
                # KV positions pos0..pos0+len(path)-1 hold the compacted accepted branch; positions beyond were overwritten
                gen._wrote(pos0, [ttoks[p] for p in path] + [-1] * (len(ttoks) - len(path)))
                gen._launched(r, len(ttoks), tl)
                gen.hist += [tok] + acc
                r.draft_n += len(ttoks) - 1; r.draft_n_accepted += len(acc)
                fb = getattr(gen.spec, "feedback", None)
                if fb:
                    fb(len(ttoks) - 1, len(acc))
                emitted_queue = acc + [y]
            elif not drafts:
                gen._wrote(len(gen.hist), [tok])
                greedy = e.step(tok, True); gen.hist.append(tok)
                y = self.sampler.sample(e, greedy, gen.hist)
                gen._launched(r, 1, tl)
                emitted_queue = [y]
            else:
                # one launch over tok + drafts; position i is sampled from the target model, a draft stands while it
                # equals that sample (exact for any sampler, the drafts being deterministic)
                gen._wrote(len(gen.hist), [tok] + drafts)   # every verified position's K/V is written
                out = e.verify([tok] + drafts)
                acc = []
                for i in range(len(drafts) + 1):
                    e.verify_select(i)
                    y = self.sampler.sample(e, out[i], past([tok], acc))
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


class Ckpt:
    __slots__ = ("toks", "id", "used")

    def __init__(self, toks, id_, used):
        self.toks, self.id, self.used = toks, id_, used


class Generator:
    """Owns one engine sequence slot. Not thread safe: the server / Scheduler serialises engine calls.

    Prompt cache: the slot's live history, plus a pool of up to n_ckpt checkpoints of the recurrent state (LRU, host
    memory, ~63 MiB each for Qwen4-35B-A3B). The 30 recurrent layers cannot rewind, so a prompt that leaves the live
    history (an edited earlier message, a regenerated reply, another chat with the same system prompt) restarts at the
    longest checkpoint it extends. Checkpoints are saved just before a prompt's last token, and during prefill at
    message starts (tokens in boundary_ids, e.g. <|im_start|>): the first one after the system prompt and the last two.
    The attention KV is positional and not copied: self.kv tracks the tokens it holds, and a checkpoint is usable
    while kv starts with its tokens."""

    LIVE = object()
    ID_STRIDE = 64          # engine checkpoint ids slot_id * 64 + j

    def __init__(self, eng, tok, stop_ids=(), spec=None, slot_id=0, cost=None, n_ckpt=4, boundary_ids=(), ckpt_gap=32,
                 image_token=None):
        self.eng, self.tok = eng, tok
        self.image_token = image_token
        self.had_images = False   # this slot's engine state may hold images
        self.slot_id = int(slot_id)
        # speculative decoding: drafter(history) -> list of proposed next tokens (verified in one engine launch)
        self.spec = spec
        self.hist = []          # tokens the engine has consumed in this slot
        self.kv = []            # tokens whose attention K/V the slot holds, by position (hist is a prefix of it)
        # an engine library without the checkpoint pool has a fixed table of 8: one checkpoint per slot, id = slot
        self.pooled = getattr(eng, "ckpt_ids", 8) >= 4096
        self.n_ckpt = max(1, min(int(n_ckpt), self.ID_STRIDE)) if self.pooled else 1
        self.pool = []          # Ckpt
        self.boundary_ids = frozenset(boundary_ids)
        self.ckpt_gap = int(ckpt_gap)
        self._seq = 0
        self.stop_ids = set(stop_ids)
        self.last = {}          # telemetry of the last request
        self.live = None        # the Result of the request in progress
        self.cost = cost if cost is not None else LaunchCost(max(1, getattr(eng, "verify_max", 1)))

    @property
    def ckpt(self):
        """tokens of the most recently used checkpoint (None: none)"""
        return max(self.pool, key=lambda c: c.used).toks if self.pool else None

    # --- prompt cache -------------------------------------------------------------------------------------------------
    def _wrote(self, pos, toks):
        """the slot's KV now holds toks at positions pos.. (computed from the prefix kv[:pos])"""
        toks = list(toks)
        if self.kv[pos:pos + len(toks)] != toks:
            del self.kv[pos:]   # later positions were computed from another prefix
            self.kv.extend(toks)

    def _valid(self, c):
        n = len(c.toks)
        return n <= len(self.kv) and self.kv[:n] == c.toks

    def _best_reuse(self, ids):
        """(prefix length, source): source LIVE (the slot as it is), a Ckpt to load, or None (nothing reusable)"""
        best, src = 0, None
        c = lcp(self.hist, ids)
        if c == len(self.hist) and 0 < c < len(ids):
            best, src = c, self.LIVE
        for ck in self.pool:
            n = len(ck.toks)
            if best < n < len(ids) and ids[:n] == ck.toks and self._valid(ck):
                best, src = n, ck
        return best, src

    def _touch(self, c):
        self._seq += 1; c.used = self._seq

    def _forget(self, c):
        self.pool.remove(c)
        drop = getattr(self.eng, "drop", None)
        if drop and self.pooled:
            drop(c.id)

    def _plan_ckpts(self, ids, reuse):
        """absolute positions, inside this prompt's prefill, where a checkpoint is saved (before a message start)"""
        if self.n_ckpt < 2 or not self.boundary_ids:
            return []
        end = len(ids) - 1      # the end checkpoint
        bs = [q for q in range(1, end) if ids[q] in self.boundary_ids]
        if not bs:
            return []
        pick = sorted(set([bs[0]] + bs[-2:]))
        have = {len(c.toks): c for c in self.pool if self._valid(c) and ids[:len(c.toks)] == c.toks}
        # spacing counts from the last rewindable point (a checkpoint), not from the live history: that cannot rewind
        out, last = [], max(have, default=0)
        for q in pick:
            if q in have:
                self._touch(have[q])   # still wanted: not the one this prompt's new saves evict
        for q in pick:
            if q > reuse and q - last >= self.ckpt_gap and q not in have:
                out.append(q); last = q
        return out[-(self.n_ckpt - 1):]

    def _save(self):
        """checkpoint the slot as it is now (hist); the least recently used one is evicted beyond n_ckpt"""
        n = len(self.hist)
        if n == 0:
            return
        for c in list(self.pool):
            if not self._valid(c):
                self._forget(c)
            elif c.toks == self.hist:
                self._touch(c); return
        if self.pooled:
            used = {c.id for c in self.pool}
            while len(self.pool) >= self.n_ckpt:
                self._forget(min(self.pool, key=lambda c: c.used))
                used = {c.id for c in self.pool}
            base = self.slot_id * self.ID_STRIDE
            cid = next(base + j for j in range(self.ID_STRIDE) if base + j not in used)
        else:
            self.pool.clear(); cid = self.slot_id
        if self.eng.save(cid) < 0:
            return
        c = Ckpt(list(self.hist), cid, 0); self._touch(c)
        self.pool.append(c)

    def reusable_prefix(self, ids, cache=True):
        """Exact prompt prefix length reusable from this slot's live history or a checkpoint."""
        if not cache or not ids:
            return 0
        return self._best_reuse(ids)[0]

    def _launched(self, r, n, t_start):
        ms = 1000 * (time.perf_counter() - t_start)
        self.cost.add(n, ms)
        c = r.launches.setdefault(n, [0, 0.0]); c[0] += 1; c[1] += ms

    def start(self, ids, params: SamplingParams, max_tokens=512, stop=(), on_token=None, cache=True, should_stop=None,
              on_event=None, images=()):
        """Create a steppable GenSession; validates prompt length immediately."""
        if not ids:
            raise ValueError("empty prompt")
        if len(ids) + 1 >= self.eng.n_ctx:
            raise ValueError(f"prompt of {len(ids)} tokens does not fit the context of {self.eng.n_ctx}")
        if images and images[-1][0] + images[-1][1].n + 4 > len(ids):
            raise ValueError("at least 4 tokens of text must follow an image")
        sess = GenSession(self, ids, params, max_tokens=max_tokens, stop=stop, on_token=on_token, cache=cache,
                          should_stop=should_stop, on_event=on_event, images=images)
        self.live = sess.result
        return sess

    def generate(self, ids, params: SamplingParams, max_tokens=512, stop=(), on_token=None, cache=True, should_stop=None,
                 on_event=None, images=()):
        """on_event(kind, result) for logs: 'prefill' after the prompt, 'progress' every few seconds while generating"""
        """on_token(token_id, text_piece) -> False to cancel; stop: strings that end generation (not included)"""
        sess = self.start(ids, params, max_tokens=max_tokens, stop=stop, on_token=on_token, cache=cache,
                          should_stop=should_stop, on_event=on_event, images=images)
        while sess.step(prefill_chunk=None, max_launches=64):
            pass
        return sess.result
