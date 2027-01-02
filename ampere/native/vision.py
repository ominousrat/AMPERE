"""Images for the native engine: takes them out of chat messages, encodes them on the CPU (llama.cpp's libmtmd behind
engine/vision/vision.cpp) and places them in the token list of a prompt.

In the token lists an image is a run of pseudo ids >= IMG_BASE that depend on its content. Prompt reuse compares token
lists, and with the model's own image token two different images of the same size would look the same."""
import base64, binascii, collections, ctypes, hashlib, os, threading, time

from ampere.hw.detect import physical_cores

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LIB = os.path.join(ROOT, "build", "cpu", "bin", "ampere_vision.dll" if os.name == "nt" else "libampere_vision.so")
IMG_BASE = 1 << 32
MAX_TOKENS = 16384              # ids per image: 14 bits
KINDS = ("image", "image_url")  # content types the chat template turns into one image placeholder
_MAGIC = (b"\xff\xd8\xff", b"\x89PNG\r\n\x1a\n", b"BM", b"GIF8")


class Image:
    """an encoded image: gw x gh tokens, emb [gw * gh][n_embd] (float32)"""
    __slots__ = ("key", "gw", "gh", "emb")

    def __init__(self, key, gw, gh, emb):
        self.key, self.gw, self.gh, self.emb = key, gw, gh, emb

    @property
    def n(self):
        return self.gw * self.gh

    def ids(self):
        b = IMG_BASE + (int(self.key[:10], 16) << 14)
        return list(range(b, b + self.n))


def _data(part):
    """bytes of one image content part: a data: URL or bare base64"""
    v = part.get("image_url", part.get("image", part.get("url")))
    if isinstance(v, dict):
        v = v.get("url")
    if not isinstance(v, str) or not v:
        raise ValueError("image without data: send {\"type\": \"image_url\", \"image_url\": {\"url\": \"data:image/png;base64,...\"}}")
    if v.startswith("data:"):
        head, _, v = v.partition(",")
        if not head.endswith(";base64"):
            raise ValueError("image data: URLs must be base64")
    elif "://" in v[:12]:   # not fetched: the server listens on the local network, a request must not make it load addresses
        raise ValueError("image links are not fetched: send the image itself as a data: URL")
    try:
        b = base64.b64decode("".join(v.split()), validate=True)
    except (binascii.Error, ValueError):
        raise ValueError("image data is not valid base64") from None
    if not b.startswith(_MAGIC):
        raise ValueError("unsupported image format: use JPEG, PNG, BMP or GIF")
    return b


def message_images(messages):
    """the image files in the messages, in the order the chat template places them"""
    return [_data(p) for m in messages or [] if isinstance(m, dict) and isinstance(m.get("content"), list)
            for p in m["content"] if isinstance(p, dict) and p.get("type") in KINDS]


def place(ids, images, image_token):
    """-> (ids with every image placeholder replaced by its image's pseudo ids, [(start, Image)])"""
    if ids.count(image_token) != len(images):
        raise ValueError(f"the prompt has {ids.count(image_token)} image placeholders for {len(images)} images "
                         "(does a message contain the text <|image_pad|>?)")
    out, spans, it = [], [], iter(images)
    for t in ids:
        if t == image_token:
            im = next(it); spans.append((len(out), im)); out.extend(im.ids())
        else:
            out.append(t)
    return out, spans


class VisionEncoder:
    """Loaded at the first image (0.9 GB of RAM). Chat clients send the whole conversation every turn, so encoded images
    are kept, least recently used out first, up to cache_tokens (8 KiB each)."""

    def __init__(self, mmproj, model, n_embd, max_tokens=1024, threads=None, cache_tokens=32768, lib=LIB):
        for p, how in ((mmproj, "./ampere.sh vision"), (lib, "./ampere.sh vision-build")):
            if not os.path.exists(p):
                raise ValueError(f"image input: {p} is missing, run {how}")
        self.mmproj, self.model, self.n_embd, self.lib = mmproj, model, int(n_embd), lib
        self.max_tokens = max(4, min(int(max_tokens), MAX_TOKENS))
        self.threads = int(threads or physical_cores())
        self.cache_tokens = cache_tokens
        self.cache = collections.OrderedDict()
        self.mu = threading.Lock()
        self.h = None

    def _open(self):
        if os.name == "nt":
            try:
                os.add_dll_directory(os.path.dirname(os.path.abspath(self.lib)))
            except OSError:
                pass
        L = self.L = ctypes.CDLL(self.lib)
        vp, ci = ctypes.c_void_p, ctypes.c_int
        L.av_load.restype = vp; L.av_load.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ci, ci]
        L.av_free.argtypes = [vp]
        L.av_encode.restype = ci
        L.av_encode.argtypes = [vp, ctypes.c_char_p, ctypes.c_size_t, vp, ctypes.c_size_t, ctypes.POINTER(ci), ctypes.POINTER(ci), ci, ctypes.c_char_p, ci]
        self.h = L.av_load(os.fsencode(self.mmproj), os.fsencode(self.model), self.threads, self.max_tokens)
        if not self.h:
            raise RuntimeError(f"image input: could not load {self.mmproj} (does it belong to this model?)")

    def _run(self, data):
        import numpy as np
        if self.h is None:
            self._open()
        # the size limit is not exact for extreme aspect ratios; 2x leaves room
        out = np.empty((2 * self.max_tokens + 64, self.n_embd), dtype=np.float32)
        gw, gh, err = ctypes.c_int(), ctypes.c_int(), ctypes.create_string_buffer(256)
        n = self.L.av_encode(self.h, data, len(data), out.ctypes.data, out.size, ctypes.byref(gw), ctypes.byref(gh), self.n_embd, err, 256)
        if n < 0:
            raise ValueError("image: " + err.value.decode("utf-8", "replace"))
        return gw.value, gh.value, out[:n].copy()

    def encode(self, data):
        key = hashlib.sha256(data).hexdigest()
        with self.mu:
            im = self.cache.pop(key, None)
            if im is None:
                t = time.perf_counter()
                im = Image(key, *self._run(data))
                print(f"image: {im.gw} x {im.gh} = {im.n} tokens, encoded in {time.perf_counter() - t:.2f} s", flush=True)
            self.cache[key] = im
            while len(self.cache) > 1 and sum(i.n for i in self.cache.values()) > self.cache_tokens:
                self.cache.popitem(last=False)
            return im

    def close(self):
        with self.mu:
            if self.h:
                self.L.av_free(self.h); self.h = None
