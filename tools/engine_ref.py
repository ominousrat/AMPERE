#!/usr/bin/env python3
"""fp32 numpy reference forward for Qwen4-35B-A3B (qwen4exp), written from llama.cpp's src/models/qwen4exp.cpp.

Checks the AMPERE engine (engine/) layer by layer: the engine dumps the hc residual after every layer
(ampere-engine --dump-dir DIR writes DIR/t<token>_l<layer>.f32), this script recomputes it for the same prompt.

    python3 tools/engine_ref.py MODEL-00001-of-00002.gguf 760,6511,314 [--dump DIR] [--layers 40]

Slow (dequantizes every dense matrix; ~1 min for a few tokens), CPU only. Full causal attention (the QSA selection
is exact for short prompts).
"""
import argparse, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "third_party", "llama.cpp", "gguf-py"))
import gguf  # noqa: E402
from gguf.quants import dequantize  # noqa: E402


class Model:
    def __init__(self, path):
        self.readers = [gguf.GGUFReader(path)]
        n = int(self.kv("split.count", 1))
        for i in range(2, n + 1):
            self.readers.append(gguf.GGUFReader(path.replace("-00001-of-", f"-{i:05d}-of-")))
        self.t = {}
        for r in self.readers:
            for t in r.tensors:
                self.t[t.name] = t

    def kv(self, key, default=None):
        f = self.readers[0].fields.get(key)
        if f is None:
            return default
        v = f.contents()
        return v

    def w(self, name):
        """dequantized, numpy shape (rows, K) i.e. reversed ggml ne"""
        t = self.t[name]
        a = dequantize(t.data, t.tensor_type)
        return np.asarray(a, dtype=np.float32).reshape([int(x) for x in reversed(t.shape)] if a.ndim == 1 else a.shape)

    def rows(self, name, idx):
        """dequantize selected rows of a 2-D tensor (e.g. an embedding table)"""
        t = self.t[name]
        raw = t.data  # (rows, bytes)
        return np.stack([np.asarray(dequantize(raw[i:i + 1], t.tensor_type), dtype=np.float32).reshape(-1) for i in idx])

    def expert(self, name, e):
        t = self.t[name]
        raw = t.data[e]  # (rows, row_bytes) for quantized; ggml ne = [K, rows, n_expert]
        return np.asarray(dequantize(raw, t.tensor_type), dtype=np.float32)


def rms(x, eps):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)


def sigm(x):
    return 1.0 / (1.0 + np.exp(-x))


def silu(x):
    return x * sigm(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model"); ap.add_argument("tokens")
    ap.add_argument("--dump"); ap.add_argument("--layers", type=int, default=40); ap.add_argument("--logits")
    a = ap.parse_args()
    m = Model(a.model)
    A = "qwen4exp."
    E = int(m.kv(A + "embedding_length")); HC = int(m.kv(A + "hyper_connection.count")); eps = float(m.kv(A + "attention.layer_norm_rms_epsilon"))
    recr = list(m.kv(A + "attention.recurrent_layers"))
    nh = int(m.kv(A + "attention.head_count")); nkv = int(m.kv(A + "attention.head_count_kv")); hd = int(m.kv(A + "attention.key_length"))
    nrot = int(m.kv(A + "rope.dimension_count")); base = float(m.kv(A + "rope.freq_base"))
    dk = int(m.kv(A + "ssm.state_size")); nk = int(m.kv(A + "ssm.group_count")); nv = int(m.kv(A + "ssm.time_step_rank"))
    n_used = int(m.kv(A + "expert_used_count"))
    ple_layer = int(list(m.kv(A + "ple.layers"))[0]); ngram = int(m.kv(A + "ple.ngram_size")); per_gram = int(m.kv(A + "ple.heads_per_ngram"))
    mult = [int(x) for x in m.kv(A + "ple.layer_multipliers")]; offs = [int(x) for x in m.kv(A + "ple.head_offsets")]
    voc = [int(x) for x in m.kv(A + "ple.head_vocab_sizes")]; eos = int(m.kv(A + "ple.eos_token_id")); pkern = int(m.kv(A + "ple.conv_kernel"))
    toks = [int(x) for x in a.tokens.split(",")]
    T = len(toks)

    emb = m.rows("token_embd.weight", toks)                          # (T, E)
    res = np.repeat(emb[:, None, :], HC, axis=1).astype(np.float32)   # (T, HC, E)

    def hc_mix(res, wn, wdi, wup, has_inject=True):
        xn = rms(res, eps) * wn.reshape(HC, E)                        # (T, HC, E)
        xf = xn.reshape(T, HC * E)
        li = (xf @ wdi.T) / HC
        lo, inj = (li[:, :-HC], li[:, -HC:]) if has_inject else (li, None)
        g = silu(lo) @ wup.T                                           # (T, HC*E)
        mixed = (xn * sigm(g.reshape(T, HC, E))).mean(axis=1)
        return mixed, inj

    def combine(res, out, inj):
        return res + out[:, None, :] * (2.0 * sigm(inj))[:, :, None]

    pos = np.arange(T)
    for il in range(min(a.layers, 40)):
        p = f"blk.{il}."
        if il == ple_layer:
            idx = []
            for i in range(T):
                c = [toks[i]]; cut = False
                for s in range(1, ngram):
                    j = i - s
                    t = -1 if (cut or j < 0) else toks[j]
                    cut = cut or t < 0 or t == eos
                    c.append(eos if cut else t)
                row = []
                for n in range(2, ngram + 1):
                    mixed = (c[0] * mult[0]) & 0xFFFFFFFFFFFFFFFF
                    for j in range(1, n):
                        mixed ^= (c[j] * mult[j]) & 0xFFFFFFFFFFFFFFFF
                    for g in range(per_gram):
                        h = (n - 2) * per_gram + g
                        row.append(mixed % voc[h] + offs[h])
                idx.append(row)
            pe = np.stack([m.rows("per_layer_token_embd.weight", r).reshape(-1) for r in idx])  # (T, 2048)
            key = pe @ m.w(p + "ple_key.weight").T; val = pe @ m.w(p + "ple_value.weight").T
            wk = m.w(p + "ple_norm_key.weight").reshape(HC, E); wq = m.w(p + "ple_norm_query.weight").reshape(HC, E)
            wc = m.w(p + "ple_norm_conv.weight").reshape(HC, E)
            kn = rms(key.reshape(T, HC, E), eps) * wk; qn = rms(res, eps) * wq
            s = (kn * qn).sum(-1) / np.sqrt(E)                                  # (T, HC)
            gate = sigm(np.sign(s) * np.sqrt(np.clip(np.abs(s), 1e-6, None)))
            gated = val[:, None, :] * gate[:, :, None]                          # (T, HC, E)
            normed = (rms(gated, eps) * wc).reshape(T, HC * E)
            cw = m.w(p + "ple_conv1d.weight").reshape(HC * E, pkern)            # [ch, k]
            hist = (pkern - 1) * ngram
            padded = np.concatenate([np.zeros((hist, HC * E), np.float32), normed])
            conv = np.zeros((T, HC * E), np.float32)
            for k in range(pkern):
                sh = (pkern - 1 - k) * ngram
                conv += cw[:, k][None, :] * padded[hist - sh: hist - sh + T]
            res = res + gated + silu(conv).reshape(T, HC, E)

        x, inj = hc_mix(res, m.w(p + "hc_attn_norm.weight"), m.w(p + "hc_attn_down_inject.weight"), m.w(p + "hc_attn_up.weight"))
        if recr[il]:
            qkvz = x @ m.w(p + "attn_qkv_gate.weight").T
            ba = x @ m.w(p + "ssm_beta_alpha.weight").T
            nch = 2 * nk * dk + nv * dk
            qkv, z = qkvz[:, :nch], qkvz[:, nch:]
            beta = sigm(ba[:, :nv]); alpha = ba[:, nv:]
            ap_ = alpha + m.w(p + "ssm_dt.bias").reshape(-1)
            sp = np.where(ap_ > 20, ap_, np.log1p(np.exp(ap_)))
            g = sp * m.w(p + "ssm_a").reshape(-1)                                # (T, nv)
            cw = m.w(p + "ssm_conv1d.weight").reshape(nch, -1)                  # [ch, 4]
            K = cw.shape[1]
            padded = np.concatenate([np.zeros((K - 1, nch), np.float32), qkv])
            conv = sum(cw[:, k][None, :] * padded[k:k + T] for k in range(K))
            conv = silu(conv)
            q = conv[:, :nk * dk].reshape(T, nk, dk); kk = conv[:, nk * dk:2 * nk * dk].reshape(T, nk, dk)
            v = conv[:, 2 * nk * dk:].reshape(T, nv, dk)
            q = q / np.sqrt((q * q).sum(-1, keepdims=True) + eps); kk = kk / np.sqrt((kk * kk).sum(-1, keepdims=True) + eps)
            S = np.zeros((nv, dk, dk), np.float32)   # S[h][i][j]
            out = np.zeros((T, nv, dk), np.float32)
            for t in range(T):
                for h in range(nv):
                    kh = h % nk
                    S[h] *= np.exp(g[t, h])
                    sk = kk[t, kh] @ S[h]                     # sum_i S[i][j] k[i]
                    d = (v[t, h] - sk) * beta[t, h]
                    S[h] += np.outer(kk[t, kh], d)
                    out[t, h] = (q[t, kh] @ S[h]) / np.sqrt(dk)
            o = rms(out, eps) * m.w(p + "ssm_norm.weight").reshape(-1) * sigm(z.reshape(T, nv, dk))
            blk = o.reshape(T, -1) @ m.w(p + "ssm_out.weight").T
        else:
            qf = (x @ m.w(p + "attn_q.weight").T).reshape(T, nh, 2 * hd)
            q, qg = qf[:, :, :hd], qf[:, :, hd:]
            kx = (x @ m.w(p + "attn_k.weight").T).reshape(T, nkv, hd)
            vx = (x @ m.w(p + "attn_v.weight").T).reshape(T, nkv, hd)
            q = rms(q, eps) * m.w(p + "attn_q_norm.weight").reshape(-1)
            kx = rms(kx, eps) * m.w(p + "attn_k_norm.weight").reshape(-1)

            def rope(y):
                y = y.copy(); half = nrot // 2
                th = pos[:, None] * base ** (-2.0 * np.arange(half) / nrot)        # (T, half)
                c, s_ = np.cos(th)[:, None, :], np.sin(th)[:, None, :]
                x0, x1 = y[..., :half].copy(), y[..., half:nrot].copy()
                y[..., :half] = x0 * c - x1 * s_; y[..., half:nrot] = x0 * s_ + x1 * c
                return y
            q = rope(q); kx = rope(kx)
            att = np.zeros((T, nh, hd), np.float32)
            for h in range(nh):
                gq = h // (nh // nkv)
                sc = (q[:, h] @ kx[:, gq].T) / np.sqrt(hd)
                sc = np.where(np.tril(np.ones((T, T), bool)), sc, -np.inf)
                pr = np.exp(sc - sc.max(-1, keepdims=True)); pr /= pr.sum(-1, keepdims=True)
                att[:, h] = pr @ vx[:, gq]
            att = att * sigm(qg)
            blk = att.reshape(T, -1) @ m.w(p + "attn_output.weight").T
        res = combine(res, blk, inj)

        x, inj = hc_mix(res, m.w(p + "hc_ffn_norm.weight"), m.w(p + "hc_ffn_down_inject.weight"), m.w(p + "hc_ffn_up.weight"))
        logits = x @ m.w(p + "ffn_gate_inp.weight").T
        pr = np.exp(logits - logits.max(-1, keepdims=True)); pr /= pr.sum(-1, keepdims=True)
        out = np.zeros((T, E), np.float32)
        for t in range(T):
            sel = np.argsort(-pr[t], kind="stable")[:n_used]
            w = pr[t, sel] / pr[t, sel].sum()
            for e, we in zip(sel, w):
                gt = m.expert(p + "ffn_gate_exps.weight", e); up = m.expert(p + "ffn_up_exps.weight", e)
                dn = m.expert(p + "ffn_down_exps.weight", e)
                out[t] += we * (dn @ (silu(gt @ x[t]) * (up @ x[t])))
        sh = (silu(x @ m.w(p + "ffn_gate_shexp.weight").T) * (x @ m.w(p + "ffn_up_shexp.weight").T)) @ m.w(p + "ffn_down_shexp.weight").T
        sg = sigm(x @ m.w(p + "ffn_gate_inp_shexp.weight").reshape(-1))
        out += sh * sg[:, None]
        res = combine(res, out, inj)

        msg = f"layer {il:2d} {'gdn ' if recr[il] else 'attn'} |res| {np.abs(res).mean():.4f}"
        if a.dump:
            for t in range(T):
                fn = os.path.join(a.dump, f"t{t}_l{il:02d}.f32")
                if os.path.exists(fn):
                    e_ = np.fromfile(fn, dtype=np.float32).reshape(HC, E)
                    r_ = res[t]
                    msg += f"  t{t} rel {np.linalg.norm(e_ - r_) / np.linalg.norm(r_):.2e}"
        print(msg, flush=True)

    if a.layers >= 40:
        x, _ = hc_mix(res, m.w("output_hc_norm.weight"), m.w("output_hc_down.weight"), m.w("output_hc_up.weight"), has_inject=False)
        lg = x[-1] @ m.w("output.weight").T
        lp = lg - lg.max(); lp -= np.log(np.exp(lp).sum())
        top = np.argsort(-lp)[:8]
        print("top:", [(int(i), round(float(lp[i]), 4)) for i in top])
        if a.logits:
            lg.astype(np.float32).tofile(a.logits)


if __name__ == "__main__":
    main()
