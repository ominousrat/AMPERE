"""ctypes binding of the native engine (engine/build/libampere_engine.so, NemoChonk: libampere_nemo.so). No llama.cpp involved."""
import ctypes, os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LIB = os.path.join(ROOT, "engine", "build", "ampere_engine.dll" if os.name == "nt" else "libampere_engine.so")
LIBS = {"nemochonk": os.path.join(ROOT, "engine", "build", "ampere_nemo.dll" if os.name == "nt" else "libampere_nemo.so")}   # by general.architecture; LIB for the others


class EngineError(RuntimeError):
    pass


class Engine:
    _CALLS = frozenset(("step", "batch", "verify", "verify_tree", "accept", "accept_tree", "verify_select", "select", "select_slot",
                        "logits", "topk", "n_past", "reset", "save", "load", "drop", "stats", "info", "timing", "pci_bus_id",
                        "draft", "draft_tree", "draft_stats", "image"))
    def __init__(self, model, ctx=32768, reserve_gib=2.5, lib=None, env=None):
        # the RX 9060 XT only: ROCm also enumerates the iGPU (callers may pin another device first)
        os.environ.setdefault("HIP_VISIBLE_DEVICES", "0")
        os.environ.setdefault("ROCR_VISIBLE_DEVICES", "0")
        for k, v in (env or {}).items():
            os.environ[k] = str(v)
        path = lib or os.environ.get("AE_LIB") or LIB   # AE_LIB: another build of the library (A/B timing)
        if not os.path.exists(path):
            raise EngineError(f"{path} is missing: build it with {'engine/build_win.ps1' if os.name == 'nt' else './ampere.sh engine-build'}")
        if os.name == "nt":
            import glob
            dll_dirs = [
                os.path.dirname(path),
                os.path.join(os.environ.get("ROCM_PATH", ""), "bin"),
                os.path.join(os.environ.get("HIP_PATH", ""), "bin"),
            ] + sorted(glob.glob(r"C:\Program Files\AMD\ROCm\*\bin"), reverse=True)
            for d in dll_dirs:
                if d and os.path.isdir(d):
                    try:
                        os.add_dll_directory(d)
                    except OSError:
                        pass
        L = self.lib = ctypes.CDLL(path)
        vp, c_int, c_float, c_double = ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_double
        L.ae_load.restype = vp; L.ae_load.argtypes = [ctypes.c_char_p, c_int, c_double]
        L.ae_step.restype = c_int; L.ae_step.argtypes = [vp, c_int, c_int]
        L.ae_logits.restype = ctypes.POINTER(c_float); L.ae_logits.argtypes = [vp]
        L.ae_n_vocab.restype = c_int; L.ae_n_vocab.argtypes = [vp]
        L.ae_n_past.restype = c_int; L.ae_n_past.argtypes = [vp]
        L.ae_n_ctx.restype = c_int; L.ae_n_ctx.argtypes = [vp]
        L.ae_reset.argtypes = [vp]; L.ae_free.argtypes = [vp]
        L.ae_topk.restype = c_int
        L.ae_topk.argtypes = [vp, c_int, c_float, ctypes.POINTER(c_int), ctypes.POINTER(c_float), ctypes.POINTER(c_float)]
        L.ae_state_save.restype = c_int; L.ae_state_save.argtypes = [vp, c_int]
        L.ae_state_load.restype = c_int; L.ae_state_load.argtypes = [vp, c_int]
        L.ae_stats.argtypes = [vp, ctypes.POINTER(c_double)]
        L.ae_batch.restype = c_int; L.ae_batch.argtypes = [vp, ctypes.POINTER(c_int), c_int, c_int]
        L.ae_batch_max.restype = c_int; L.ae_batch_max.argtypes = [vp]
        L.ae_batch_argmax.restype = c_int; L.ae_batch_argmax.argtypes = [vp, ctypes.POINTER(c_int)]
        L.ae_batch_select.restype = c_int; L.ae_batch_select.argtypes = [vp, c_int]
        L.ae_verify.restype = c_int; L.ae_verify.argtypes = [vp, ctypes.POINTER(c_int), c_int, ctypes.POINTER(c_int)]
        L.ae_accept.restype = c_int; L.ae_accept.argtypes = [vp, c_int]
        L.ae_verify_max.restype = c_int; L.ae_verify_max.argtypes = [vp]
        L.ae_verify_select.restype = c_int; L.ae_verify_select.argtypes = [vp, c_int]
        L.ae_info.argtypes = [vp, ctypes.POINTER(c_double)]
        try:   # newer entry points (an older library still loads without them)
            L.ae_timing.restype = c_int; L.ae_timing.argtypes = [vp, ctypes.POINTER(c_double), c_int]
            L.ae_pci_bus_id.restype = c_int; L.ae_pci_bus_id.argtypes = [vp, ctypes.c_char_p, c_int]
            self._timing = True
        except AttributeError:
            self._timing = False
        try:   # DFlash2 drafts (env AE_DFLASH2 = the draft GGUF)
            L.ae_draft.restype = c_int; L.ae_draft.argtypes = [vp, c_int, c_int, ctypes.POINTER(c_int)]
            L.ae_draft_max.restype = c_int; L.ae_draft_max.argtypes = [vp]
            L.ae_draft_stats.argtypes = [vp, ctypes.POINTER(c_double)]
            L.ae_draft_lattice.restype = c_int; L.ae_draft_lattice.argtypes = [vp, ctypes.POINTER(c_float), c_int]
            self._draft = True
        except AttributeError:
            self._draft = False
        try:   # DDTree + TreeWY verification (up to WMAX = 8 nodes)
            L.ae_draft_tree.restype = c_int; L.ae_draft_tree.argtypes = [vp, c_int, c_int, ctypes.POINTER(c_int), ctypes.POINTER(c_int)]
            L.ae_verify_tree.restype = c_int; L.ae_verify_tree.argtypes = [vp, ctypes.POINTER(c_int), ctypes.POINTER(c_int), c_int, ctypes.POINTER(c_int)]
            L.ae_accept_tree.restype = c_int; L.ae_accept_tree.argtypes = [vp, ctypes.POINTER(c_int), c_int]
            self._tree = True
        except AttributeError:
            self._tree = False
        try:   # checkpoint pool (ids 0..4095) and wide verification counters
            L.ae_state_drop.restype = c_int; L.ae_state_drop.argtypes = [vp, c_int]
            L.ae_wide_stats.argtypes = [vp, ctypes.POINTER(c_double)]
            self._pool = True
        except AttributeError:
            self._pool = False
        try:   # multi-user sequence slots (env AE_USERS at load)
            L.ae_n_slots.restype = c_int; L.ae_n_slots.argtypes = [vp]
            L.ae_slot_select.restype = c_int; L.ae_slot_select.argtypes = [vp, c_int]
            self._slots = True
        except AttributeError:
            self._slots = False
        try:   # image input
            L.ae_image.restype = c_int; L.ae_image.argtypes = [vp, c_int, c_int, c_int, vp]
            L.ae_n_embd.restype = c_int; L.ae_n_embd.argtypes = [vp]
            self.has_images = True
        except AttributeError:
            self.has_images = False
        try:   # prompt progress while a batch runs
            L.ae_progress.restype = c_double; L.ae_progress.argtypes = [vp]
            self._progress = True
        except AttributeError:
            self._progress = False
        self._tiers = hasattr(L, "ae_tier_stats")
        if self._tiers:
            L.ae_tier_stats.argtypes = [vp, ctypes.POINTER(c_double)]
        self.e = L.ae_load(os.fsencode(model), int(ctx), float(reserve_gib))
        if not self.e:
            raise EngineError("ae_load failed (see the log above)")
        self.n_vocab = L.ae_n_vocab(self.e)
        self.n_ctx = L.ae_n_ctx(self.e)
        self.n_embd = L.ae_n_embd(self.e) if self.has_images else 0
        self.n_slots = L.ae_n_slots(self.e) if self._slots else 1
        self.active_slot = 0
        self.batch_max = L.ae_batch_max(self.e)
        self.verify_max = L.ae_verify_max(self.e)
        self.draft_max = L.ae_draft_max(self.e) if self._draft else 0   # 0: no DFlash2 draft loaded
        self._dout = (c_int * 16)()
        self._pout = (c_int * 16)()
        self._ids = (c_int * 64)(); self._lg = (c_float * 64)(); self._lse = c_float()

    # one token; returns the greedy next token when want_logits, else -1
    def step(self, tok, want_logits=True):
        r = self.lib.ae_step(self.e, int(tok), 1 if want_logits else 0)
        if r < -1:
            raise EngineError("ae_step failed (see the log above)")
        return r

    # several tokens in one pass (prefill, draft verification). Logits for the last n_out tokens; afterwards
    # logits()/topk() read the last of them (select(i) switches). Returns the arg-max of each output row.
    def batch(self, toks, n_out=1):
        toks = list(toks)
        out = []
        for i in range(0, len(toks), self.batch_max):
            part = toks[i:i + self.batch_max]
            last = i + self.batch_max >= len(toks)
            k = min(n_out, len(part), 16) if last else 0
            arr = (ctypes.c_int * len(part))(*part)
            if self.lib.ae_batch(self.e, arr, len(part), k) < -1:
                raise EngineError("ae_batch failed (see the log above)")
            if k:
                am = (ctypes.c_int * 16)()
                m = self.lib.ae_batch_argmax(self.e, am)
                out = list(am[:m])
        return out

    def progress(self):
        """prompt tokens batch() has processed so far, fractional while one runs (safe on another thread); None: older library"""
        return self.lib.ae_progress(self.e) if self._progress and self.e else None

    # the prompt about to be fed has an image at positions pos .. pos + gw * gh - 1 (emb: float32 [gw * gh][n_embd], copied);
    # images from pos on are forgotten first, and emb None does only that. See ae_image in engine/src/engine.hpp
    def image(self, pos, gw=0, gh=0, emb=None):
        if emb is not None and (emb.shape != (gw * gh, self.n_embd) or emb.dtype.name != "float32" or not emb.flags["C_CONTIGUOUS"]):
            raise EngineError("image: embeddings of the wrong shape or type")
        if self.lib.ae_image(self.e, int(pos), int(gw), int(gh), None if emb is None else emb.ctypes.data) != 0:
            raise EngineError("ae_image failed (see the log above)")

    # draft verification: one launch over toks (<= verify_max: the megakernel up to 4 tokens, the batched path on its
    # own arena beyond, AE_WIDE_VERIFY); returns the arg-max after each token. Every row's
    # logits stay readable via verify_select(i). Must be followed by accept(m): keep toks[:m] (1 <= m <= len(toks)).
    def verify(self, toks):
        n = len(toks)
        arr = (ctypes.c_int * n)(*toks); out = (ctypes.c_int * n)()
        if self.lib.ae_verify(self.e, arr, n, out) < 0:
            raise EngineError("ae_verify failed (see the log above)")
        return list(out)

    # DFlash2: up to n_max draft tokens after anchor (the sampled token not consumed yet); also injects the positions
    # consumed since the last call into the draft's KV (n_max = 0: only that)
    def draft(self, anchor, n_max):
        n = self.lib.ae_draft(self.e, int(anchor), int(n_max), self._dout)
        if n < 0:
            raise EngineError("ae_draft failed (see the log above)")
        return list(self._dout[:n])

    def draft_tree(self, anchor, max_nodes):
        if not getattr(self, "_tree", False):
            d = self.draft(anchor, max_nodes - 1)
            toks = [int(anchor)] + d
            return toks, list(range(-1, len(toks) - 1))
        n = self.lib.ae_draft_tree(self.e, int(anchor), int(max_nodes), self._dout, self._pout)
        if n < 0:
            raise EngineError("ae_draft_tree failed (see the log above)")
        return list(self._dout[:n]), list(self._pout[:n])

    def verify_tree(self, toks, parents):
        n = len(toks)
        ta = (ctypes.c_int * n)(*toks); pa = (ctypes.c_int * n)(*parents); out = (ctypes.c_int * n)()
        if self.lib.ae_verify_tree(self.e, ta, pa, n, out) < 0:
            raise EngineError("ae_verify_tree failed (see the log above)")
        return list(out)

    def accept_tree(self, path):
        m = len(path)
        pa = (ctypes.c_int * m)(*path)
        if self.lib.ae_accept_tree(self.e, pa, m) != 0:
            raise EngineError("ae_accept_tree failed")

    def draft_stats(self):
        a = (ctypes.c_double * 2)()
        self.lib.ae_draft_stats(self.e, a)
        return {"launches": int(a[0]), "ms": a[1]}

    def draft_lattice(self, n=4):
        import numpy as np
        out = np.zeros((n, 16 + 256), dtype=np.float32)
        m = self.lib.ae_draft_lattice(self.e, out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), n)
        return out[:max(m, 0)]

    def accept(self, m):
        if self.lib.ae_accept(self.e, int(m)) != 0:
            raise EngineError("ae_accept failed")

    def verify_select(self, i):
        if self.lib.ae_verify_select(self.e, int(i)) != 0:
            raise EngineError("ae_verify_select: no such row")

    def select(self, i):
        if self.lib.ae_batch_select(self.e, int(i)) != 0:
            raise EngineError("ae_batch_select: no such row")

    def logits(self):
        import numpy as np
        p = self.lib.ae_logits(self.e)
        return np.ctypeslib.as_array(p, shape=(self.n_vocab,)).copy()

    def topk(self, k, temp):
        n = self.lib.ae_topk(self.e, int(k), float(temp), self._ids, self._lg, ctypes.byref(self._lse))
        if n < 0:
            raise EngineError("ae_topk failed")
        return list(self._ids[:n]), list(self._lg[:n]), self._lse.value

    def select_slot(self, slot):
        slot = int(slot)
        if slot == self.active_slot:
            return
        if not self._slots:
            if slot != 0:
                raise EngineError("ae_slot_select not supported by this engine build")
            return
        if self.lib.ae_slot_select(self.e, slot) != 0:
            raise EngineError(f"ae_slot_select({slot}) failed")
        self.active_slot = slot

    def n_past(self):
        return self.lib.ae_n_past(self.e)

    def reset(self):
        self.lib.ae_reset(self.e)

    def save(self, slot=0):
        return self.lib.ae_state_save(self.e, slot)

    def load(self, slot=0):
        return self.lib.ae_state_load(self.e, slot)

    def drop(self, slot):
        """free checkpoint `slot` (an older library keeps it: the fixed table of 8 is reused)"""
        if self._pool:
            self.lib.ae_state_drop(self.e, int(slot))

    @property
    def ckpt_ids(self):
        """checkpoint ids the library accepts: 4096 with the pool, else its fixed table of 8"""
        return 4096 if self._pool else 8

    def wide_stats(self):
        if not self._pool:
            return None
        a = (ctypes.c_double * 4)()
        self.lib.ae_wide_stats(self.e, a)
        return {"verifies": int(a[0]), "ms": a[1], "replays": int(a[2]), "replay_ms": a[3]}

    def stats(self):
        a = (ctypes.c_double * 6)()
        self.lib.ae_stats(self.e, a)
        r = {"expert_hits": int(a[0]), "expert_misses": int(a[1]), "promotions": int(a[2]), "steps": int(a[3]),
             "bank_experts": int(a[4]), "cold_experts": int(a[5])}
        if self._tiers:   # experts in three places: VRAM, RAM, the model file
            self.lib.ae_tier_stats(self.e, a); r["expert_file_reads"] = int(a[2])
        return r

    def timing(self):
        """cumulative launch timing: launches, kernel/inputs/cache ms, and per token count n: by_nt[n] = (launches, ms)"""
        if not self._timing:
            return None
        a = (ctypes.c_double * 32)()
        m = self.lib.ae_timing(self.e, a, 32)
        v = list(a[:min(m, 32)])
        by_nt = {i + 1: (int(v[4 + 2 * i]), v[5 + 2 * i]) for i in range((len(v) - 4) // 2)}
        return {"launches": int(v[0]), "kernel_ms": v[1], "inputs_ms": v[2], "cache_ms": v[3], "by_nt": by_nt}

    def pci_bus_id(self):
        if not self._timing:
            return None
        b = ctypes.create_string_buffer(64)
        return b.value.decode() if self.lib.ae_pci_bus_id(self.e, b, 64) == 0 and b.value else None

    def info(self):
        a = (ctypes.c_double * 8)()   # the library writes 6 (5 before --experts-per-token)
        self.lib.ae_info(self.e, a)
        r = {"dense_gib": a[0], "bank_gib": a[1], "cold_gib": a[2], "hot_experts": int(a[3]), "cold_experts": int(a[4])}
        if a[5]:
            r["experts_per_token"] = int(a[5])
        return r

    def close(self):
        if getattr(self, "e", None):
            e, self.e = self.e, None   # later calls fail cleanly (EngineError) instead of passing NULL to the library
            self.lib.ae_free(e)

    def __getattribute__(self, name):
        # every engine call goes through self.e; after close() it is None
        if name in Engine._CALLS and object.__getattribute__(self, "e") is None:
            raise EngineError(f"{name}: the engine is closed")
        return object.__getattribute__(self, name)
