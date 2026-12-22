"""Token sampling for the native engine.

Fast path: the engine returns the 64 largest logits and log-sum-exp(logits / T) over the whole vocabulary, so the
probabilities of those candidates are exact. top-k <= 64 and a top-p nucleus that fits in them need nothing else.
Otherwise (top-k 0 or > 64, a nucleus wider than the candidates, or penalties) the full logits are read.
"""
import math, random
from dataclasses import dataclass, field

import numpy as np


@dataclass
class SamplingParams:
    temperature: float = 1.0
    top_k: int = 20
    top_p: float = 0.95
    min_p: float = 0.0
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    repeat_penalty: float = 1.0
    repeat_last_n: int = 64
    seed: int = None
    logit_bias: dict = field(default_factory=dict)

    @property
    def greedy(self):
        return self.temperature <= 0.0 or self.top_k == 1


class Sampler:
    def __init__(self, params: SamplingParams):
        self.p = params
        self.rng = random.Random(params.seed)

    @property
    def needs_history(self):
        """only penalties read the history; callers skip building it otherwise (a copy costs 0.2 ms at 60k tokens)"""
        return self._penalised(None)

    def _penalised(self, history):
        p = self.p
        return p.presence_penalty != 0 or p.frequency_penalty != 0 or (p.repeat_penalty != 1.0 and p.repeat_last_n != 0) or bool(p.logit_bias)

    def sample(self, eng, greedy_tok, history):
        """greedy_tok: the engine's arg-max for this step; history: tokens so far (for penalties)"""
        p = self.p
        if p.greedy and not self._penalised(history):
            return greedy_tok
        if not self._penalised(history) and 0 < p.top_k <= 64:
            ids, lg, lse = eng.topk(p.top_k, max(p.temperature, 1e-6))
            probs = [math.exp(l / p.temperature - lse) for l in lg]
            tot = sum(probs)   # top-p after top-k works on the renormalised top-k distribution (HF, vLLM, llama.cpp)
            return self._pick(ids, [q / tot for q in probs], exact_mass=True)
        if not self._penalised(history) and p.top_k == 0:
            # the nucleus usually fits in the 64 largest logits; their mass is exact, so this is no approximation
            ids, lg, lse = eng.topk(64, max(p.temperature, 1e-6))
            probs = [math.exp(l / p.temperature - lse) for l in lg]
            if sum(probs) >= p.top_p:
                return self._pick(ids, probs, exact_mass=True)
        return self._full(eng, history)

    def _pick(self, ids, probs, exact_mass):
        p = self.p
        # min-p relative to the most likely token
        if p.min_p > 0:
            lim = probs[0] * p.min_p
            keep = [i for i, q in enumerate(probs) if q >= lim]
            ids = [ids[i] for i in keep]; probs = [probs[i] for i in keep]
        # top-p nucleus over the (sorted) candidates, measured in true probability mass
        if p.top_p < 1.0:
            acc = 0.0; cut = len(probs)
            for i, q in enumerate(probs):
                acc += q
                if acc >= p.top_p:
                    cut = i + 1; break
            ids = ids[:cut]; probs = probs[:cut]
        tot = sum(probs)
        r = self.rng.random() * tot
        for t, q in zip(ids, probs):
            r -= q
            if r <= 0:
                return t
        return ids[-1]

    def _full(self, eng, history):
        p = self.p
        x = eng.logits().astype(np.float64)
        if p.logit_bias:
            for t, b in p.logit_bias.items():
                if 0 <= int(t) < x.size:
                    x[int(t)] += float(b)
        if len(history):
            history = np.asarray(history, dtype=np.int64); history = history[history < x.size]   # without images (vision.IMG_BASE)
            h = history[-p.repeat_last_n:] if p.repeat_last_n > 0 else history
            if p.repeat_penalty != 1.0 and h.size:
                u = np.unique(h)
                v = x[u]; x[u] = np.where(v > 0, v / p.repeat_penalty, v * p.repeat_penalty)
            if p.presence_penalty or p.frequency_penalty:
                u, c = np.unique(history, return_counts=True)
                x[u] -= p.presence_penalty + p.frequency_penalty * c
        if p.greedy:
            return int(np.argmax(x))
        x /= p.temperature
        k = p.top_k if 0 < p.top_k < x.size else x.size
        idx = np.argpartition(-x, k - 1)[:k] if k < x.size else np.arange(x.size)
        idx = idx[np.argsort(-x[idx], kind="stable")]
        m = x[idx[0]]
        probs = np.exp(x[idx] - m); probs /= probs.sum()   # renormalised over the top-k (all tokens when top-k is off)
        return self._pick([int(i) for i in idx], [float(q) for q in probs], exact_mass=True)
