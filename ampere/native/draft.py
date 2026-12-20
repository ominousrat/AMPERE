"""Draft sources for speculative decoding (verified by the engine in one launch, see gen.Generator)."""


class NgramDraft:
    """Prompt lookup: find the latest earlier occurrence of the history's last n tokens (n from n_max down to n_min)
    and propose the tokens that followed it. Free to compute; pays off on text that repeats its context (code edits,
    quoting, structured output)."""

    def __init__(self, n_max=4, n_min=2, max_draft=3, window=8192):
        self.n_max, self.n_min, self.max_draft, self.window = n_max, n_min, max_draft, window

    def __call__(self, hist):
        h = hist[-self.window:]
        L = len(h)
        for n in range(self.n_max, self.n_min - 1, -1):
            if L <= n:
                continue
            key = h[L - n:]
            first = key[0]
            # newest match first: recent context predicts best
            for i in range(L - n - 1, -1, -1):
                if h[i] == first and h[i:i + n] == key:
                    follow = h[i + n:i + n + self.max_draft]
                    if follow:
                        return follow
        return []
