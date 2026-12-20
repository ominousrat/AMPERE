"""Draft sources for speculative decoding (verified by the engine in one launch, see gen.Generator)."""


class NgramDraft:
    """Prompt lookup: find the latest earlier occurrence of the history's last n tokens (n from n_max down to n_min)
    and propose the tokens that followed it. Pays off on text that repeats its context (code edits, quoting,
    structured output); costs nothing when there is no match.

    The n-grams are indexed incrementally (n-gram -> latest end position), so a call costs O(new tokens), not a scan
    of the context; the index is rebuilt when the history is not an extension of the last one (new conversation)."""

    def __init__(self, n_max=4, n_min=2, max_draft=3):
        self.n_max, self.n_min, self.max_draft = n_max, n_min, max_draft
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
                    return follow
        return []
