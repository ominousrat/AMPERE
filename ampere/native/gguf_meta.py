"""GGUF key/value reader for the native engine's front end (tokenizer, chat template, hparams).

Reads every key, including the big string arrays (tokenizer.ggml.tokens / merges), straight from an mmap.
Tensors are not read here (the C++ engine maps them itself).
"""
import mmap, struct

_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def read_kv(path):
    with open(path, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    try:
        if mm[:4] != b"GGUF":
            raise ValueError(f"{path}: not a GGUF file")
        o = 8
        n_t, n_kv = struct.unpack_from("<QQ", mm, o); o += 16
        kv = {}

        def rstr(o):
            n = struct.unpack_from("<Q", mm, o)[0]
            return mm[o + 8:o + 8 + n].decode("utf-8", "replace"), o + 8 + n

        def rval(t, o):
            if t in _SCALAR:
                fmt = _SCALAR[t]
                return struct.unpack_from(fmt, mm, o)[0], o + struct.calcsize(fmt)
            if t == 8:
                return rstr(o)
            if t == 9:
                et, n = struct.unpack_from("<IQ", mm, o); o += 12
                if et == 8:
                    out = [None] * n
                    for i in range(n):
                        ln = struct.unpack_from("<Q", mm, o)[0]
                        out[i] = mm[o + 8:o + 8 + ln].decode("utf-8", "replace"); o += 8 + ln
                    return out, o
                if et in _SCALAR:
                    fmt = _SCALAR[et]; sz = struct.calcsize(fmt)
                    return list(struct.unpack_from("<" + fmt[1] * n, mm, o)), o + sz * n
                out = []
                for _ in range(n):
                    v, o = rval(et, o); out.append(v)
                return out, o
            raise ValueError(f"bad GGUF value type {t}")

        for _ in range(n_kv):
            k, o = rstr(o)
            t = struct.unpack_from("<I", mm, o)[0]; o += 4
            kv[k], o = rval(t, o)
        return kv
    finally:
        mm.close()
