"""Byte-level BPE tokenizer built from a GGUF's tokenizer.ggml.* keys (GPT-2 style vocab + merges).

The pre-tokenizer reproduces the Qwen 3.5 / Qwen 4 split regex by hand (Python's `re` has no \\p{L}):
    (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+
and the one of Mistral's tekken-num3 (NemoChonk, pretokenize_tekken).
Merges are applied with ignore_merges semantics (a word that is itself a vocab entry is one token), as the
Qwen tokenizer.json specifies. Checked against the reference tokenizer: tests/test_native.py.
"""
import unicodedata
from functools import lru_cache

# token types (GGUF tokenizer.ggml.token_type)
NORMAL, UNKNOWN, CONTROL, USER_DEFINED, UNUSED, BYTE = 1, 2, 3, 4, 5, 6


def _bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("\xa1"), ord("\xac") + 1)) + list(range(ord("\xae"), ord("\xff") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


_B2U = _bytes_to_unicode()
_U2B = {v: k for k, v in _B2U.items()}


@lru_cache(maxsize=65536)
def _cls(ch):
    """L (letter), M (mark), N (number), S (whitespace), O (other)"""
    if ch in "\r\n":
        return "S"
    c = unicodedata.category(ch)[0]
    if c in "LMN":
        return c
    if ch.isspace() and ch not in "\x1c\x1d\x1e\x1f":
        return "S"
    return "O"


_CONTRACTIONS = ("s", "t", "re", "ve", "m", "ll", "d")


def pretokenize(text):
    out = []
    n = len(text); i = 0
    cls = _cls
    while i < n:
        c = text[i]
        # 1) contractions (case-insensitive)
        if c == "'" and i + 1 < n:
            m = None
            for suf in _CONTRACTIONS:
                if text[i + 1:i + 1 + len(suf)].lower() == suf:
                    m = suf; break
            if m:
                out.append(text[i:i + 1 + len(m)]); i += 1 + len(m); continue
        k = cls(c)
        # 2) [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        j = i
        if c not in "\r\n" and k not in "LN" and i + 1 < n and cls(text[i + 1]) in "LM":
            j = i + 1
        if cls(text[j]) in "LM":
            j += 1
            while j < n and cls(text[j]) in "LM":
                j += 1
            out.append(text[i:j]); i = j; continue
        # 3) \p{N}
        if k == "N":
            out.append(c); i += 1; continue
        # 4) ' ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*'
        j = i + 1 if (c == " " and i + 1 < n and cls(text[i + 1]) == "O") else i
        if j < n and cls(text[j]) == "O":
            j += 1
            while j < n and cls(text[j]) == "O":
                j += 1
            while j < n and text[j] in "\r\n":
                j += 1
            out.append(text[i:j]); i = j; continue
        # whitespace alternatives
        j = i
        while j < n and cls(text[j]) == "S":
            j += 1
        # 5) \s*[\r\n]+ : up to and including the last newline of the run
        last_nl = -1
        for q in range(i, j):
            if text[q] in "\r\n":
                last_nl = q
        if last_nl >= 0:
            out.append(text[i:last_nl + 1]); i = last_nl + 1; continue
        # 6) \s+(?!\S) / 7) \s+
        if j == n or j - i == 1:
            out.append(text[i:j]); i = j
        else:
            out.append(text[i:j - 1]); i = j - 1
    return out


def pretokenize_tekken(text):
    """tekken-num3: words split at lower -> UPPER case, digits in groups of three from the right, '/' joins the symbols before it:
    [^\\r\\n\\p{L}\\p{N}]?U*W+ | [^\\r\\n\\p{L}\\p{N}]?U+W* | \\p{N}{1,3}(?=(?:\\p{N}{3})*(?!\\p{N})) | ' '?[^\\s\\p{L}\\p{N}]+[\\r\\n/]* | \\s*[\\r\\n]+ | \\s+(?!\\S) | \\s+
    U: letters and marks but a-z, W: letters and marks but A-Z (both hold every letter outside ASCII)"""
    out = []; n = len(text); i = 0; cls = _cls

    def word(s):   # end of U*W+ at s, else the end of U+ negated (no W follows and the run is all A-Z), else 0
        j = s
        while j < n and cls(text[j]) in "LM" and not "a" <= text[j] <= "z":
            j += 1
        for k in range(j, s - 1, -1):   # the regex backtracks U* until a W can follow
            if k < n and cls(text[k]) in "LM" and not "A" <= text[k] <= "Z":
                while k < n and cls(text[k]) in "LM" and not "A" <= text[k] <= "Z":
                    k += 1
                return k
        return -j if j > s else 0
    while i < n:
        c = text[i]; k = cls(c)
        a = word(i + 1) if c not in "\r\n" and k not in "LN" else 0
        b = word(i) if a <= 0 and k in "LM" else 0
        j = a if a > 0 else b if b > 0 else -a or -b
        if j:
            out.append(text[i:j]); i = j; continue
        if k == "N":
            j = i
            while j < n and cls(text[j]) == "N":
                j += 1
            q = i + ((j - i) % 3 or 3)
            while i < j:
                out.append(text[i:q]); i = q; q += 3
            continue
        j = i + 1 if c == " " and i + 1 < n and cls(text[i + 1]) in "OM" else i
        if cls(text[j]) in "OM":
            while j < n and cls(text[j]) in "OM":
                j += 1
            while j < n and text[j] in "\r\n/":
                j += 1
            out.append(text[i:j]); i = j; continue
        j = i
        while j < n and cls(text[j]) == "S":
            j += 1
        nl = max(text.rfind("\n", i, j), text.rfind("\r", i, j))
        j = nl + 1 if nl >= 0 else j if j == n or j - i == 1 else j - 1
        out.append(text[i:j]); i = j
    return out


class Tokenizer:
    def __init__(self, kv):
        if kv.get("tokenizer.ggml.model") != "gpt2":
            raise ValueError(f"tokenizer model {kv.get('tokenizer.ggml.model')!r} is not supported (byte-level BPE only)")
        self.tokens = kv["tokenizer.ggml.tokens"]
        self.types = kv.get("tokenizer.ggml.token_type") or [NORMAL] * len(self.tokens)
        self.vocab = {t: i for i, t in enumerate(self.tokens)}
        self.ranks = {}
        for r, m in enumerate(kv.get("tokenizer.ggml.merges", [])):
            a, _, b = m.partition(" ")
            self.ranks[(a, b)] = r
        self.eos = kv.get("tokenizer.ggml.eos_token_id")
        self.bos = kv.get("tokenizer.ggml.bos_token_id")
        self.add_bos = bool(kv.get("tokenizer.ggml.add_bos_token", False))
        self.specials = sorted((t for i, t in enumerate(self.tokens) if self.types[i] in (CONTROL, USER_DEFINED) and t), key=len, reverse=True)
        self._first = {}
        for t in self.specials:
            self._first.setdefault(t[0], []).append(t)
        self.pre = kv.get("tokenizer.ggml.pre", "")
        self._split = pretokenize_tekken if self.pre.startswith("tekken") else pretokenize
        self._cache = {}
        # token id -> bytes (control / user-defined tokens decode to their text)
        self._bytes = [None] * len(self.tokens)

    # ------------------------------------------------------------ encode
    def _bpe(self, word):
        ids = self._cache.get(word)
        if ids is not None:
            return ids
        if word in self.vocab:   # ignore_merges
            ids = [self.vocab[word]]
        else:
            sym = list(word)
            ranks = self.ranks
            while len(sym) > 1:
                best, bi = None, -1
                for i in range(len(sym) - 1):
                    r = ranks.get((sym[i], sym[i + 1]))
                    if r is not None and (best is None or r < best):
                        best, bi = r, i
                if bi < 0:
                    break
                a, b = sym[bi], sym[bi + 1]
                # merge every occurrence of the pair, left to right
                out = []; i = 0
                while i < len(sym):
                    if i < len(sym) - 1 and sym[i] == a and sym[i + 1] == b:
                        out.append(a + b); i += 2
                    else:
                        out.append(sym[i]); i += 1
                sym = out
            ids = []
            for s in sym:
                t = self.vocab.get(s)
                if t is None:   # cannot happen with a complete byte-level vocab; fall back to single bytes
                    ids.extend(self.vocab[ch] for ch in s)
                else:
                    ids.append(t)
        if len(self._cache) < 200000:
            self._cache[word] = ids
        return ids

    def _encode_plain(self, text, out):
        for w in self._split(text):
            out.extend(self._bpe("".join(_B2U[b] for b in w.encode("utf-8"))))

    def encode(self, text, special=True, add_bos=None):
        """special: match control / user-defined tokens written in the text (as for a rendered chat template)"""
        out = []
        if add_bos if add_bos is not None else self.add_bos:
            if self.bos is not None:
                out.append(self.bos)
        if not special or not self.specials:
            self._encode_plain(text, out)
            return out
        i = 0; start = 0; n = len(text)
        while i < n:
            cands = self._first.get(text[i])
            hit = None
            if cands:
                for t in cands:   # longest first
                    if text.startswith(t, i):
                        hit = t; break
            if hit:
                if start < i:
                    self._encode_plain(text[start:i], out)
                out.append(self.vocab[hit]); i += len(hit); start = i
            else:
                i += 1
        if start < n:
            self._encode_plain(text[start:], out)
        return out

    # ------------------------------------------------------------ decode
    def token_bytes(self, t):
        b = self._bytes[t]
        if b is None:
            s = self.tokens[t]
            if self.types[t] in (CONTROL, USER_DEFINED):
                b = s.encode("utf-8")
            else:
                try:
                    b = bytes(_U2B[ch] for ch in s)
                except KeyError:
                    b = s.encode("utf-8")
            self._bytes[t] = b
        return b

    def decode(self, ids):
        return b"".join(self.token_bytes(t) for t in ids).decode("utf-8", "replace")

    def is_control(self, t):
        return self.types[t] == CONTROL

    def id(self, text):
        return self.vocab.get(text)


class StreamDecoder:
    """Incremental detokenizer: feeds token ids, returns only complete UTF-8 text."""
    def __init__(self, tok):
        self.tok = tok; self.buf = b""

    def push(self, t):
        self.buf += self.tok.token_bytes(t)
        # emit the longest valid UTF-8 prefix (keep up to 3 trailing bytes of an unfinished sequence)
        for cut in range(len(self.buf), max(-1, len(self.buf) - 4), -1):
            try:
                s = self.buf[:cut].decode("utf-8")
            except UnicodeDecodeError:
                continue
            self.buf = self.buf[cut:]
            return s
        s = self.buf.decode("utf-8", "replace"); self.buf = b""
        return s

    def flush(self):
        s = self.buf.decode("utf-8", "replace"); self.buf = b""
        return s
