"""Draft sources for speculative decoding (verified by the engine in one launch, see gen.Generator)."""


class NgramDraft:
    """Prompt lookup: find the latest earlier occurrence of the history's last n tokens (n from n_max down to n_min)
    and propose the tokens that followed it. Pays off on text that repeats its context (code edits, quoting,
    structured output); costs nothing when there is no match.

    The n-grams are indexed incrementally (n-gram -> latest end position), so a call costs O(new tokens), not a scan
    of the context; the index is rebuilt when the history is not an extension of the last one (new conversation)."""

    def __init__(self, n_max=4, n_min=2, max_draft=3):
        self.n_max, self.n_min, self.max_draft = n_max, n_min, max_draft
        self.last_n = 0   # length of the n-gram match behind the last proposal (acceptance is tracked per length)
        self._reset([])

    def _reset(self, hist):
        self.seq = []
        self.idx = {n: {} for n in range(self.n_min, self.n_max + 1)}
        self.done = 0      # n-grams ending before this position are indexed

    def _extends(self, hist):
        s = self.seq
        if len(hist) < len(s):
            return False
        k = min(len(s), 16)   # a cheap check of the tail; a different conversation differs there
        return hist[len(s) - k:len(s)] == s[len(s) - k:]

    def __call__(self, hist):
        if not self._extends(hist):
            self._reset(hist)
        L = len(hist)
        self.seq = list(hist)
        # index the n-grams ending at positions done .. L-2 (the one ending at L-1 is the query itself)
        for end in range(self.done, L - 1):
            for n, d in self.idx.items():
                if end + 1 >= n:
                    d[tuple(hist[end + 1 - n:end + 1])] = end
        self.done = max(self.done, L - 1)
        for n in range(self.n_max, self.n_min - 1, -1):
            if L <= n:
                continue
            end = self.idx[n].get(tuple(hist[L - n:]))
            if end is not None:
                follow = hist[end + 1:end + 1 + self.max_draft]
                if follow:
                    self.last_n = n
                    return follow
        self.last_n = 0
        return []


# cost of verifying 1 + k tokens in one launch, in single steps (RX 9060 XT, stock IQ4_XS, 2026-12-20:
# 15.0 / 19.7 / 25.3 / 29.5 ms for 1 / 2 / 3 / 4 tokens)
VERIFY_COST = (1.0, 1.31, 1.69, 1.97)


class LaunchCost:
    """Measured cost of one decode launch over n tokens: kernel, sampling of the rows, host work (milliseconds,
    exponential average). The table above is one machine on one day; this is the machine at hand, with its context
    length, expert cache and desktop load. relative() is what the drafter weighs: cost of n tokens / cost of one, the
    default table where a length has not been measured yet."""

    def __init__(self, n_max=4, alpha=0.1, default=VERIFY_COST):
        self.ms = [None] * n_max
        self.n = [0] * n_max
        self.alpha, self.default = alpha, default

    def add(self, n, ms):
        i = n - 1
        if not 0 <= i < len(self.ms) or ms <= 0:
            return
        self.n[i] += 1
        self.ms[i] = ms if self.ms[i] is None else self.ms[i] + self.alpha * (ms - self.ms[i])

    def relative(self):
        b = self.ms[0]
        if not b:
            return self.default
        out = [1.0]
        for i in range(1, len(self.ms)):
            if self.ms[i] is not None:
                out.append(self.ms[i] / b)
            else:
                out.append(self.default[min(i, len(self.default) - 1)])
        return tuple(out)


def best_draft_len(p, k_max, cost=VERIFY_COST):
    """draft length that maximises expected tokens per unit of time, a draft token standing with probability p
    (given the ones before it stood); 0 = do not draft"""
    best, best_rate = 0, 1.0
    gain, pk = 1.0, 1.0
    for k in range(1, min(k_max, len(cost) - 1) + 1):
        pk *= p; gain += pk
        rate = gain / cost[k]
        if rate > best_rate * 1.02:   # demand a small margin: the estimate is noisy
            best, best_rate = k, rate
    return best


class AdaptiveDraft:
    """Wraps a drafter: tracks how often its tokens stand (per n-gram match length, exponential average) and proposes
    only as many as pay for their verification. While drafting does not pay, it still probes one token every
    `probe` calls, so a turn to repetitive text (code, quotes) is noticed."""

    def __init__(self, inner, k_max=3, alpha=0.15, prior=0.5, probe=8):
        self.inner, self.k_max, self.alpha, self.probe = inner, k_max, alpha, probe
        self.cost = VERIFY_COST   # relative launch cost by token count (set_cost: measured, see LaunchCost)
        self.p = {}            # match length -> estimated per-token acceptance
        self.prior = prior
        self.skipped = 0
        self.pending = None    # (match length, tokens proposed) awaiting feedback

    def __call__(self, hist):
        d = self.inner(hist)
        n = getattr(self.inner, "last_n", 0)
        if not d:
            return []
        k = best_draft_len(self.p.get(n, self.prior), min(self.k_max, len(d)), self.cost)
        if k == 0:
            self.skipped += 1
            if self.skipped < self.probe:
                return []
            k = 1
        self.skipped = 0
        self.pending = (n, k)
        return d[:k]

    def set_cost(self, cost):
        self.cost = cost

    def feedback(self, proposed, accepted):
        """called by the generator after verification: accepted of proposed draft tokens stood"""
        if not self.pending or proposed <= 0:
            return
        n, _ = self.pending; self.pending = None
        # a draft token is only tested if all before it stood: accepted successes in min(proposed, accepted + 1) tries
        tries = min(proposed, accepted + 1)
        obs = accepted / tries
        p = self.p.get(n, self.prior)
        self.p[n] = p + self.alpha * (obs - p)


class DFlash2Draft:
    """DFlash2 block drafts computed by the engine (engine/src/mega.hip, draft kernel): each call injects the target
    features of the positions consumed since the last call into the draft's KV, runs the block [anchor, mask x n_max]
    through the 5 draft layers and walks the selector lattice greedily. The drafts are verified like any other, so the
    output is the target's; acceptance is only tracked for the logs."""

    def __init__(self, eng, n_max=3):
        if not getattr(eng, "draft_max", 0):
            raise ValueError("the engine has no DFlash2 draft loaded (AE_DFLASH2)")
        self.eng = eng
        self.n_max = max(1, min(int(n_max), eng.draft_max))
        self.proposed = self.accepted = 0

    def __call__(self, hist):
        # hist: the tokens the engine has consumed, then the sampled anchor
        return self.eng.draft(hist[-1], self.n_max)

    def feedback(self, proposed, accepted):
        self.proposed += proposed; self.accepted += accepted


class HybridDraft:
    """High-confidence prompt-lookup n-gram drafts first (skipping DFlash2's draft_kernel launch on repetitive text),
    falling back to DFlash2 whenever there is no match, acceptance drops, or max_skip tokens pass without a draft sync."""

    def __init__(self, dflash2, ngram=None, min_p=0.70, alpha=0.20, prior=0.85, max_skip=48):
        self.dflash2 = dflash2
        self.ngram = ngram if ngram is not None else NgramDraft(n_max=6, n_min=4, max_draft=dflash2.n_max)
        self.min_p, self.alpha, self.prior, self.max_skip = min_p, alpha, prior, max_skip
        self.p = {}
        self.last_src = None
        self.last_n = 0
        self.since_sync = 0
        self.n_max = dflash2.n_max

    def __call__(self, hist):
        # Always advance the incremental n-gram index so future repetitive turns are caught immediately.
        d = self.ngram(hist)
        n = getattr(self.ngram, "last_n", 0)
        if d and self.since_sync < self.max_skip and self.p.get(n, self.prior) >= self.min_p:
            self.last_src = "ngram"
            self.last_n = n
            return d[:self.n_max]
        self.last_src = "dflash2"
        self.since_sync = 0
        return self.dflash2(hist)

    def feedback(self, proposed, accepted):
        if self.last_src == "ngram" and proposed > 0:
            tries = min(proposed, accepted + 1)
            obs = accepted / tries
            p = self.p.get(self.last_n, self.prior)
            self.p[self.last_n] = p + self.alpha * (obs - p)
            self.since_sync += 1 + accepted
        elif self.last_src == "dflash2":
            self.dflash2.feedback(proposed, accepted)
        self.last_src = None
