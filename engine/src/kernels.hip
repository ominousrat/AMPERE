// AMPERE engine kernels: Qwen4-35B-A3B decode on RDNA4 (gfx1200, wave32).
// Every matvec thread owns one 64-element chunk of the input row (kept in registers) and walks rows.
#include "quant.hpp"

namespace k {

// ---------------------------------------------------------------- matvec
// y[r] = alpha * dot(W[r], f(x)) (+ y[r] if accum), rows [blockIdx.x*rpb, +rpb)

template <int T, int C, int XF>
__global__ __launch_bounds__(256) void matvec(const uint8_t * __restrict__ W, size_t rb, const float * __restrict__ x,
                                               float * __restrict__ y, int nrows, int rpb, float alpha, int accum) {
    constexpr int RPI = 256 / C;
    __shared__ float red[8];
    const int c = threadIdx.x % C, g = threadIdx.x / C;
    float xr[64], xs0, xs1;
    load_x<XF>(x, c, xr, xs0, xs1);
    const int r0 = blockIdx.x * rpb, r1 = min(r0 + rpb, nrows);
    for (int rbase = r0; rbase < r1; rbase += RPI) {
        const int r = rbase + g;
        float v = r < r1 ? Dot<T>::f(W + (size_t) r * rb, c, xr, xs0, xs1) : 0.f;
        v = group_sum<C>(v, red);
        if (c == 0 && r < r1) y[r] = accum ? y[r] + alpha * v : alpha * v;
    }
}

template <int T, int XF> static void matvec_k(hipStream_t s, const uint8_t * W, size_t rb, int K, const float * x, float * y,
                                             int nrows, float alpha, int accum) {
    const int C = K / 64;
    const int rpi = 256 / C;
    // aim for ~4 blocks per CU, at least one row iteration per block
    int rpb = (nrows + 127) / 128; rpb = (rpb + rpi - 1) / rpi * rpi; if (rpb < rpi) rpb = rpi;
    const int nb = (nrows + rpb - 1) / rpb;
    switch (C) {
#define CASE(CC) case CC: matvec<T, CC, XF><<<nb, 256, 0, s>>>(W, rb, x, y, nrows, rpb, alpha, accum); break;
        CASE(4) CASE(8) CASE(16) CASE(32) CASE(64) CASE(128)
#undef CASE
        default: abort();
    }
}

void launch_matvec(hipStream_t s, int type, const uint8_t * W, size_t rb, int K, const float * x, float * y, int nrows,
                   float alpha, int accum, int silu_x) {
#define T(TT) case TT: if (silu_x) matvec_k<TT, 1>(s, W, rb, K, x, y, nrows, alpha, accum); else matvec_k<TT, 0>(s, W, rb, K, x, y, nrows, alpha, accum); break;
    switch (type) { T(Q4_K) T(Q5_K) T(Q6_K) T(IQ4_XS) T(Q8_0) T(BF16) T(F32) default: abort(); }
#undef T
}

// ---------------------------------------------------------------- hyper-connections

// res[s] += add * 2*sigmoid(inj[s]) (if add), then xn[s*n+d] = rmsnorm(res[s])[d] * w[s*n+d]; one block per stream
__global__ __launch_bounds__(256) void hc_pre(float * __restrict__ res, const float * __restrict__ add, const float * __restrict__ inj,
                                              const float * __restrict__ w, float * __restrict__ xn, int n, float eps) {
    __shared__ float red[32];
    const int s = blockIdx.x;
    float * r = res + (size_t) s * n;
    const float sc = add ? 2.0f * sigm(inj[s]) : 0.f;
    float ss = 0.f;
    for (int d = threadIdx.x; d < n; d += blockDim.x) {
        float v = r[d];
        if (add) { v += add[d] * sc; r[d] = v; }
        ss += v * v;
    }
    const float inv = rsqrtf(bsum(ss, red) / n + eps);
    for (int d = threadIdx.x; d < n; d += blockDim.x) xn[s * n + d] = r[d] * inv * w[s * n + d];
}

// mixed[d] = 1/hc * sum_s xn[s][d] * sigmoid(gate[s][d])
__global__ void hc_mix_out(const float * __restrict__ xn, const float * __restrict__ gate, float * __restrict__ out, int n, int hc) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= n) return;
    float a = 0.f;
    for (int s = 0; s < hc; ++s) a += xn[s * n + d] * sigm(gate[s * n + d]);
    out[d] = a / hc;
}

__global__ void hc_init(float * __restrict__ res, const float * __restrict__ emb, int n, int hc) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= n) return;
    const float v = emb[d];
    for (int s = 0; s < hc; ++s) res[s * n + d] = v;
}

void launch_hc_pre(hipStream_t st, float * res, const float * add, const float * inj, const float * w, float * xn, int n, int hc, float eps) {
    hc_pre<<<hc, 256, 0, st>>>(res, add, inj, w, xn, n, eps);
}
void launch_hc_mix_out(hipStream_t st, const float * xn, const float * gate, float * out, int n, int hc) {
    hc_mix_out<<<(n + 255) / 256, 256, 0, st>>>(xn, gate, out, n, hc);
}
void launch_hc_init(hipStream_t st, float * res, const float * emb, int n, int hc) {
    hc_init<<<(n + 255) / 256, 256, 0, st>>>(res, emb, n, hc);
}

// ---------------------------------------------------------------- MoE

// logits[0..ne) router, logits[ne] shared-expert gate -> ids[k], wts[k] (normalised softmax top-k), wts[k] = sigmoid(shared)
__global__ __launch_bounds__(256) void moe_topk(const float * __restrict__ logits, int ne, int k, int * __restrict__ ids,
                                                float * __restrict__ wts, unsigned * __restrict__ counts) {
    __shared__ float red[32];
    __shared__ float sv[32]; __shared__ int si[32];
    __shared__ float selw[16];
    const int t = threadIdx.x;
    float v = t < ne ? logits[t] : -FLT_MAX;
    // softmax over all experts (the top-k weights are renormalised, so only the ratios matter, but keep the reference order)
    float m = wmax(v);
    if ((t & 31) == 0) red[t >> 5] = m;
    __syncthreads();
    m = red[0]; for (int i = 1; i < (int) (blockDim.x >> 5); ++i) m = fmaxf(m, red[i]);
    __syncthreads();
    float p = t < ne ? __expf(v - m) : 0.f;
    const float tot = bsum(p, red);
    p /= tot;
    float cur = t < ne ? p : -1.0f;
    float sum = 0.f;
    for (int j = 0; j < k; ++j) {
        // block argmax (ties: lower index)
        float bv = cur; int bi = t;
#pragma unroll
        for (int msk = 16; msk > 0; msk >>= 1) {
            const float ov = __shfl_xor(bv, msk, 32); const int oi = __shfl_xor(bi, msk, 32);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if ((t & 31) == 0) { sv[t >> 5] = bv; si[t >> 5] = bi; }
        __syncthreads();
        if (t == 0) {
            float b = sv[0]; int bi2 = si[0];
            for (int i = 1; i < (int) (blockDim.x >> 5); ++i) if (sv[i] > b || (sv[i] == b && si[i] < bi2)) { b = sv[i]; bi2 = si[i]; }
            si[31] = bi2; sv[31] = b;
        }
        __syncthreads();
        const int win = si[31];
        if (t == 0) { ids[j] = win; selw[j] = sv[31]; if (counts) counts[win]++; }
        sum += sv[31];
        if (t == win) cur = -1.0f;
        __syncthreads();
    }
    if (t < k) wts[t] = selw[t] / sum;
    if (t == 0) wts[k] = sigm(logits[ne]);
}

void launch_moe_topk(hipStream_t st, const float * logits, int ne, int k, int * ids, float * wts, unsigned * counts) {
    moe_topk<<<1, 256, 0, st>>>(logits, ne, k, ids, wts, counts);
}

// h[slot][r] = silu(gate_slot[r] . x) * (up_slot[r] . x); slots 0..k-1 routed (tables), slot k the shared expert
template <int TE, int TS>
__global__ __launch_bounds__(256) void moe_gate_up(const uint8_t * const * __restrict__ gtab, const uint8_t * const * __restrict__ utab,
                                                   const uint8_t * __restrict__ sg, const uint8_t * __restrict__ su,
                                                   const int * __restrict__ ids, const float * __restrict__ x, float * __restrict__ h,
                                                   int nff, size_t rbe, size_t rbs, int k, int rpb) {
    constexpr int C = 32, RPI = 256 / C;  // K = 2048
    const int slot = blockIdx.y;
    const int c = threadIdx.x % C, g = threadIdx.x / C;
    float xr[64], xs0, xs1;
    load_x<0>(x, c, xr, xs0, xs1);
    const bool shared = slot == k;
    const uint8_t * G = shared ? sg : gtab[ids[slot]];
    const uint8_t * U = shared ? su : utab[ids[slot]];
    const size_t rb = shared ? rbs : rbe;
    const int r0 = blockIdx.x * rpb, r1 = min(r0 + rpb, nff);
    for (int r = r0 + g; r < r1; r += RPI) {
        float a, b;
        if (shared) { a = Dot<TS>::f(G + r * rb, c, xr, xs0, xs1); b = Dot<TS>::f(U + r * rb, c, xr, xs0, xs1); }
        else        { a = Dot<TE>::f(G + r * rb, c, xr, xs0, xs1); b = Dot<TE>::f(U + r * rb, c, xr, xs0, xs1); }
        a = wsum<C>(a); b = wsum<C>(b);
        if (c == 0) h[slot * nff + r] = silu(a) * b;
    }
}

// out[r] = sum_slot wts[slot] * (down_slot[r] . h[slot]); K = nff = 512 -> 8 threads per row
template <int TE, int TS>
__global__ __launch_bounds__(256) void moe_down(const uint8_t * const * __restrict__ dtab, const uint8_t * __restrict__ sd,
                                                const int * __restrict__ ids, const float * __restrict__ wts, const float * __restrict__ h,
                                                float * __restrict__ out, int nff, int n, size_t rbe, size_t rbs, int k) {
    constexpr int C = 8;
    const int c = threadIdx.x % C, g = threadIdx.x / C;
    const int r = blockIdx.x * (256 / C) + g;
    float acc = 0.f;
    for (int slot = 0; slot <= k; ++slot) {
        float xr[64], xs0, xs1;
        load_x<0>(h + slot * nff, c, xr, xs0, xs1);
        const float w = wts[slot];
        if (r < n) {
            if (slot == k) acc += w * Dot<TS>::f(sd + r * rbs, c, xr, xs0, xs1);
            else           acc += w * Dot<TE>::f(dtab[ids[slot]] + r * rbe, c, xr, xs0, xs1);
        }
    }
    acc = wsum<C>(acc);
    if (c == 0 && r < n) out[r] = acc;
}

void launch_moe_gate_up(hipStream_t st, int te, int ts, const uint8_t * const * gtab, const uint8_t * const * utab, const uint8_t * sg,
                        const uint8_t * su, const int * ids, const float * x, float * h, int nff, size_t rbe, size_t rbs, int k) {
    const int rpb = 32;
    dim3 grid(nff / rpb, k + 1);
    if (te == IQ4_XS && ts == Q4_K) moe_gate_up<IQ4_XS, Q4_K><<<grid, 256, 0, st>>>(gtab, utab, sg, su, ids, x, h, nff, rbe, rbs, k, rpb);
    else if (te == Q4_K && ts == Q4_K) moe_gate_up<Q4_K, Q4_K><<<grid, 256, 0, st>>>(gtab, utab, sg, su, ids, x, h, nff, rbe, rbs, k, rpb);
    else if (te == Q5_K && ts == Q5_K) moe_gate_up<Q5_K, Q5_K><<<grid, 256, 0, st>>>(gtab, utab, sg, su, ids, x, h, nff, rbe, rbs, k, rpb);
    else abort();
}
void launch_moe_down(hipStream_t st, int te, int ts, const uint8_t * const * dtab, const uint8_t * sd, const int * ids, const float * wts,
                     const float * h, float * out, int nff, int n, size_t rbe, size_t rbs, int k) {
    if (nff != 512) abort();
    const int nb = (n + 31) / 32;
    if (te == Q4_K && ts == Q4_K) moe_down<Q4_K, Q4_K><<<nb, 256, 0, st>>>(dtab, sd, ids, wts, h, out, nff, n, rbe, rbs, k);
    else if (te == Q5_K && ts == Q5_K) moe_down<Q5_K, Q5_K><<<nb, 256, 0, st>>>(dtab, sd, ids, wts, h, out, nff, n, rbe, rbs, k);
    else abort();
}

// ---------------------------------------------------------------- gated delta net (decode, one token)

// causal conv over the last 4 inputs per channel (state: 3 older inputs, oldest first), then silu
__global__ void ssm_conv(const float * __restrict__ x, float * __restrict__ state, const float * __restrict__ w,
                         float * __restrict__ out, int nch) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nch) return;
    const float s0 = state[c], s1 = state[nch + c], s2 = state[2 * nch + c], xv = x[c];
    const float4 ww = *(const float4 *) (w + 4 * c);
    const float o = ww.x * s0 + ww.y * s1 + ww.z * s2 + ww.w * xv;
    state[c] = s1; state[nch + c] = s2; state[2 * nch + c] = xv;
    out[c] = silu(o);
}

// one wave per state column j (128 columns per head, 8 per block); M[j][i] = S[i][j], i over lanes x4
// conv: q [nk*128] | k [nk*128] | v [nv*128]; ba: beta [nv] | alpha [nv]
__global__ __launch_bounds__(256) void gdn_step(const float * __restrict__ conv, const float * __restrict__ ba,
                                                const float * __restrict__ dt_bias, const float * __restrict__ ssm_a,
                                                float * __restrict__ state, float * __restrict__ out, int nk, int nv, float eps) {
    const int h = blockIdx.y, kh = h % nk;
    const int lane = threadIdx.x & 31, j = blockIdx.x * 8 + (threadIdx.x >> 5);
    const float4 q = ((const float4 *) (conv + kh * 128))[lane];
    const float4 kk = ((const float4 *) (conv + nk * 128 + kh * 128))[lane];
    const float qn = rsqrtf(wsum<32>(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w) + eps);
    const float kn = rsqrtf(wsum<32>(kk.x * kk.x + kk.y * kk.y + kk.z * kk.z + kk.w * kk.w) + eps);
    const float v = conv[2 * nk * 128 + h * 128 + j];
    const float beta = sigm(ba[h]);
    float a = ba[nv + h] + dt_bias[h];
    a = a > 20.0f ? a : log1pf(__expf(a));
    const float decay = __expf(a * ssm_a[h]);
    float4 * sp = (float4 *) (state + ((size_t) h * 128 + j) * 128) + lane;
    float4 s = *sp;
    s.x *= decay; s.y *= decay; s.z *= decay; s.w *= decay;
    const float sk = wsum<32>(s.x * kk.x + s.y * kk.y + s.z * kk.z + s.w * kk.w) * kn;
    const float dl = (v - sk) * beta * kn;   // k is normalised: k_n = k * kn
    s.x += kk.x * dl; s.y += kk.y * dl; s.z += kk.z * dl; s.w += kk.w * dl;
    const float o = wsum<32>(s.x * q.x + s.y * q.y + s.z * q.z + s.w * q.w) * qn;
    *sp = s;
    if (lane == 0) out[h * 128 + j] = o * rsqrtf(128.0f);
}

// out = rmsnorm(o per head) * w * sigmoid(z); 128 threads per head
__global__ void gdn_norm(const float * __restrict__ o, const float * __restrict__ z, const float * __restrict__ w,
                         float * __restrict__ out, float eps) {
    __shared__ float red[32];
    const int h = blockIdx.x, t = threadIdx.x;
    const float v = o[h * 128 + t];
    const float inv = rsqrtf(bsum(v * v, red) / 128.0f + eps);
    out[h * 128 + t] = v * inv * w[t] * sigm(z[h * 128 + t]);
}

void launch_ssm_conv(hipStream_t st, const float * x, float * state, const float * w, float * out, int nch) {
    ssm_conv<<<(nch + 255) / 256, 256, 0, st>>>(x, state, w, out, nch);
}
void launch_gdn(hipStream_t st, const float * conv, const float * ba, const float * dt, const float * a, float * state, float * o,
                const float * z, const float * nw, float * out, int nk, int nv, float eps) {
    gdn_step<<<dim3(16, nv), 256, 0, st>>>(conv, ba, dt, a, state, o, nk, nv, eps);
    gdn_norm<<<nv, 128, 0, st>>>(o, z, nw, out, eps);
}

// ---------------------------------------------------------------- attention (decode)

// qkv: [nh*(2*hd)] q|gate interleaved per head, then k [nkv*hd], v [nkv*hd]
// q-> qout [nh*hd] (normed, roped); k,v -> cache at pos (f16)
__global__ __launch_bounds__(256) void attn_prep(const float * __restrict__ qkv, const float * __restrict__ qnw, const float * __restrict__ knw,
                                                 float * __restrict__ qout, __half * __restrict__ kc, __half * __restrict__ vc,
                                                 const int * __restrict__ pos_p, int nh, int nkv, int hd, int nrot, float base, float eps) {
    __shared__ float red[32]; __shared__ float buf[512];
    const int b = blockIdx.x, t = threadIdx.x;
    const int pos = *pos_p;
    float v;
    const bool isq = b < nh;
    if (isq) v = qkv[b * 2 * hd + t];
    else if (b < nh + nkv) v = qkv[nh * 2 * hd + (b - nh) * hd + t];
    else {  // v
        const int g = b - nh - nkv;
        vc[((size_t) pos * nkv + g) * hd + t] = __float2half(qkv[nh * 2 * hd + nkv * hd + g * hd + t]);
        return;
    }
    const float inv = rsqrtf(bsum(v * v, red) / hd + eps);
    v = v * inv * (isq ? qnw[t] : knw[t]);
    buf[t] = v;
    __syncthreads();
    if (t < nrot) {
        const int i = t % (nrot / 2);
        const float th = pos * powf(base, -2.0f * i / nrot);
        float sn, cs; sincosf(th, &sn, &cs);
        const float x0 = buf[i], x1 = buf[i + nrot / 2];
        v = t < nrot / 2 ? x0 * cs - x1 * sn : x0 * sn + x1 * cs;
    }
    if (isq) qout[b * hd + t] = v;
    else kc[((size_t) pos * nkv + (b - nh)) * hd + t] = __float2half(v);
}

// split-k decode attention: grid (nh, NS); each wave walks positions; partials: m, l, acc[hd]
template <int HD>
__global__ __launch_bounds__(256) void attn_split(const float * __restrict__ q, const __half * __restrict__ kc, const __half * __restrict__ vc,
                                                  const int * __restrict__ pos_p, float * __restrict__ part, int nh, int nkv, float scale) {
    constexpr int PL = HD / 32;  // dims per lane
    __shared__ float sm[8], sl[8]; __shared__ float sacc[8][HD];
    const int h = blockIdx.x, sp = blockIdx.y, NS = gridDim.y;
    const int g = h / (nh / nkv);
    const int nkvp = *pos_p + 1;
    const int per = (nkvp + NS - 1) / NS;
    const int p0 = sp * per, p1 = min(nkvp, p0 + per);
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    float qr[PL];
#pragma unroll
    for (int i = 0; i < PL; ++i) qr[i] = q[h * HD + lane * PL + i] * scale;
    float m = -FLT_MAX, l = 0.f, acc[PL];
#pragma unroll
    for (int i = 0; i < PL; ++i) acc[i] = 0.f;
    for (int p = p0 + w; p < p1; p += 8) {
        const __half * kp = kc + ((size_t) p * nkv + g) * HD + lane * PL;
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < PL; ++i) s += qr[i] * __half2float(kp[i]);
        s = wsum<32>(s);
        const float mn = fmaxf(m, s), c0 = __expf(m - mn), e = __expf(s - mn);
        l = l * c0 + e;
        const __half * vp = vc + ((size_t) p * nkv + g) * HD + lane * PL;
#pragma unroll
        for (int i = 0; i < PL; ++i) acc[i] = acc[i] * c0 + e * __half2float(vp[i]);
        m = mn;
    }
    if (lane == 0) { sm[w] = m; sl[w] = l; }
#pragma unroll
    for (int i = 0; i < PL; ++i) sacc[w][lane * PL + i] = acc[i];
    __syncthreads();
    float M = -FLT_MAX;
    for (int i = 0; i < 8; ++i) M = fmaxf(M, sm[i]);
    float * o = part + ((size_t) h * NS + sp) * (HD + 2);
    for (int d = threadIdx.x; d < HD; d += 256) {
        float a = 0.f;
        for (int i = 0; i < 8; ++i) if (sm[i] > -FLT_MAX) a += __expf(sm[i] - M) * sacc[i][d];
        o[2 + d] = a;
    }
    if (threadIdx.x == 0) {
        float L = 0.f;
        for (int i = 0; i < 8; ++i) if (sm[i] > -FLT_MAX) L += __expf(sm[i] - M) * sl[i];
        o[0] = M; o[1] = L;
    }
}

// out[h*hd+d] = (combined attention) * sigmoid(gate)
__global__ void attn_combine(const float * __restrict__ part, const float * __restrict__ qkv, float * __restrict__ out, int NS, int hd) {
    const int h = blockIdx.x, d = threadIdx.x;
    const float * p = part + (size_t) h * NS * (hd + 2);
    float M = -FLT_MAX;
    for (int s = 0; s < NS; ++s) if (p[s * (hd + 2) + 1] > 0.f) M = fmaxf(M, p[s * (hd + 2)]);
    float L = 0.f, a = 0.f;
    for (int s = 0; s < NS; ++s) {
        const float * ps = p + s * (hd + 2);
        if (ps[1] > 0.f) { const float c = __expf(ps[0] - M); L += c * ps[1]; a += c * ps[2 + d]; }
    }
    out[h * hd + d] = a / L * sigm(qkv[h * 2 * hd + hd + d]);
}

void launch_attn(hipStream_t st, const float * qkv, const float * qnw, const float * knw, float * qbuf, __half * kc, __half * vc,
                 const int * pos, float * part, float * out, int nh, int nkv, int hd, int nrot, float base, float eps, int NS) {
    attn_prep<<<nh + 2 * nkv, hd, 0, st>>>(qkv, qnw, knw, qbuf, kc, vc, pos, nh, nkv, hd, nrot, base, eps);
    if (hd != 256) abort();
    attn_split<256><<<dim3(nh, NS), 256, 0, st>>>(qbuf, kc, vc, pos, part, nh, nkv, 1.0f / sqrtf((float) hd));
    attn_combine<<<nh, hd, 0, st>>>(part, qkv, out, NS, hd);
}

// ---------------------------------------------------------------- PLE (layer 1)

// one block per stream: gate from the key/query norms, conv over the (dilated) history, res += gated + silu(conv)
// kv: key [hc*n] | value [n]; hist: [kern-1)*dil][hc*n] (oldest first)
__global__ __launch_bounds__(256) void ple(float * __restrict__ res, const float * __restrict__ kv, const float * __restrict__ wk,
                                           const float * __restrict__ wq, const float * __restrict__ wc, const __half * __restrict__ cw,
                                           float * __restrict__ hist, int n, int hc, int kern, int dil, float eps) {
    __shared__ float red[32];
    const int s = blockIdx.x;
    float * r = res + (size_t) s * n;
    const float * key = kv + (size_t) s * n;
    const float * val = kv + (size_t) hc * n;
    float sk = 0.f, sq = 0.f;
    for (int d = threadIdx.x; d < n; d += blockDim.x) { sk += key[d] * key[d]; sq += r[d] * r[d]; }
    const float ik = rsqrtf(bsum(sk, red) / n + eps);
    const float iq = rsqrtf(bsum(sq, red) / n + eps);
    float dot = 0.f;
    for (int d = threadIdx.x; d < n; d += blockDim.x) dot += key[d] * ik * wk[s * n + d] * r[d] * iq * wq[s * n + d];
    float sc = bsum(dot, red) / sqrtf((float) n);
    const float mag = sqrtf(fmaxf(fabsf(sc), 1e-6f));
    const float gate = sigm(sc > 0.f ? mag : (sc < 0.f ? -mag : 0.f));
    float sg = 0.f;
    for (int d = threadIdx.x; d < n; d += blockDim.x) { const float g = val[d] * gate; sg += g * g; }
    const float ig = rsqrtf(bsum(sg, red) / n + eps);
    const int hl = (kern - 1) * dil, nch = hc * n;
    for (int d = threadIdx.x; d < n; d += blockDim.x) {
        const int ch = s * n + d;
        const float g = val[d] * gate;
        const float xn = g * ig * wc[ch];
        // out = sum_k w[k] * x[t - (kern-1-k)*dil]; k = kern-1 is the current input
        float o = __half2float(cw[ch * kern + kern - 1]) * xn;
        for (int kk = 0; kk < kern - 1; ++kk) o += __half2float(cw[ch * kern + kk]) * hist[(size_t) (kk * dil) * nch + ch];
        for (int i = 0; i < hl - 1; ++i) hist[(size_t) i * nch + ch] = hist[(size_t) (i + 1) * nch + ch];
        hist[(size_t) (hl - 1) * nch + ch] = xn;
        r[d] += g + silu(o);
    }
}

void launch_ple(hipStream_t st, float * res, const float * kv, const float * wk, const float * wq, const float * wc, const __half * cw,
                float * hist, int n, int hc, int kern, int dil, float eps) {
    ple<<<hc, 256, 0, st>>>(res, kv, wk, wq, wc, cw, hist, n, hc, kern, dil, eps);
}

// ---------------------------------------------------------------- misc

__global__ void add_scaled(float * __restrict__ res, const float * __restrict__ add, const float * __restrict__ inj, int n, int hc) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= n) return;
    for (int s = 0; s < hc; ++s) res[s * n + d] += add[d] * 2.0f * sigm(inj[s]);
}
void launch_hc_post(hipStream_t st, float * res, const float * add, const float * inj, int n, int hc) {
    add_scaled<<<(n + 255) / 256, 256, 0, st>>>(res, add, inj, n, hc);
}

__global__ __launch_bounds__(1024) void argmax(const float * __restrict__ x, int n, int * __restrict__ out) {
    __shared__ float sv[32]; __shared__ int si[32];
    float bv = -FLT_MAX; int bi = 0;
    for (int i = threadIdx.x; i < n; i += 1024) if (x[i] > bv) { bv = x[i]; bi = i; }
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        const float ov = __shfl_xor(bv, m, 32); const int oi = __shfl_xor(bi, m, 32);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if ((threadIdx.x & 31) == 0) { sv[threadIdx.x >> 5] = bv; si[threadIdx.x >> 5] = bi; }
    __syncthreads();
    if (threadIdx.x == 0) {
        bv = sv[0]; bi = si[0];
        for (int i = 1; i < 32; ++i) if (sv[i] > bv || (sv[i] == bv && si[i] < bi)) { bv = sv[i]; bi = si[i]; }
        *out = bi;
    }
}
void launch_argmax(hipStream_t st, const float * x, int n, int * out) { argmax<<<1, 1024, 0, st>>>(x, n, out); }

}  // namespace k

// ---------------------------------------------------------------- sampling support: top-K + log-sum-exp
// keys: order-preserving float bits << 32 | (~index) (ties -> lower index first); sorted descending
namespace k {
__device__ __forceinline__ unsigned long long fkey(float v, unsigned i) {
    unsigned u = __float_as_uint(v); u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return ((unsigned long long) u << 32) | (0xffffffffu - i);
}
// bitonic sort of 1024 keys in LDS (descending), 256 threads
__device__ void sort1024(unsigned long long * a) {
    for (int k = 2; k <= 1024; k <<= 1)
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int t = threadIdx.x; t < 512; t += 256) {
                const int i = 2 * t - (t & (j - 1)), p = i + j;   // pairs (i, i+j) with bit j of i clear
                const bool desc = (i & k) == 0;
                const unsigned long long x = a[i], y = a[p];
                if (desc ? x < y : x > y) { a[i] = y; a[p] = x; }
            }
            __syncthreads();
        }
}
// stage 1: block b takes logits [1024b, 1024b+1024): its top K keys and (max, sum exp((x - max) / temp))
__global__ __launch_bounds__(256) void topk_stage1(const float * __restrict__ x, int n, int K, float itemp,
                                                    unsigned long long * __restrict__ keys, float2 * __restrict__ ms) {
    __shared__ unsigned long long a[1024]; __shared__ float red[32];
    const int base = blockIdx.x * 1024;
    float mx = -FLT_MAX;
    for (int i = threadIdx.x; i < 1024; i += 256) {
        const int g = base + i;
        const float v = g < n ? x[g] : -FLT_MAX;
        a[i] = g < n ? fkey(v, g) : 0ull;
        mx = fmaxf(mx, v);
    }
    mx = wmax(mx);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = mx;
    __syncthreads();
    mx = red[0]; for (int i = 1; i < 8; ++i) mx = fmaxf(mx, red[i]);
    float s = 0.f;
    for (int i = threadIdx.x; i < 1024; i += 256) { const int g = base + i; if (g < n) s += __expf((x[g] - mx) * itemp); }
    __syncthreads();
    s = bsum(s, red);
    sort1024(a);
    for (int i = threadIdx.x; i < K; i += 256) keys[(size_t) blockIdx.x * K + i] = a[i];
    if (threadIdx.x == 0) ms[blockIdx.x] = make_float2(mx, s);
}
// stage 2: blocks merge 1024 / K candidate lists each
__global__ __launch_bounds__(256) void topk_merge(const unsigned long long * __restrict__ in, int m, int K, unsigned long long * __restrict__ out) {
    __shared__ unsigned long long a[1024];
    const int base = blockIdx.x * 1024;
    for (int i = threadIdx.x; i < 1024; i += 256) a[i] = base + i < m ? in[base + i] : 0ull;
    __syncthreads();
    sort1024(a);
    for (int i = threadIdx.x; i < K; i += 256) out[(size_t) blockIdx.x * K + i] = a[i];
}
// log-sum-exp of all logits / temp from the per-block (max, sum) pairs
__global__ void topk_lse(const float2 * __restrict__ ms, int nb, float itemp, float * __restrict__ out) {
    __shared__ float red[32];
    float m = -FLT_MAX;
    for (int i = threadIdx.x; i < nb; i += 256) m = fmaxf(m, ms[i].x);
    m = wmax(m);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = m;
    __syncthreads();
    m = red[0]; for (int i = 1; i < 8; ++i) m = fmaxf(m, red[i]);
    __syncthreads();
    float s = 0.f;
    for (int i = threadIdx.x; i < nb; i += 256) s += ms[i].y * __expf((ms[i].x - m) * itemp);
    s = bsum(s, red);
    if (threadIdx.x == 0) *out = m * itemp + logf(s);
}

// top K (K <= 64) of x[0..n) -> keys[0..K) (sorted), lse = log sum exp(x / temp); scratch: >= (n/1024 + 2) * K * 8 + n/1024 * 8 bytes
void launch_topk(hipStream_t st, const float * x, int n, int K, float temp, unsigned long long * keys, float * lse, void * scratch) {
    const int nb = (n + 1023) / 1024;
    unsigned long long * a = (unsigned long long *) scratch, * b = a + (size_t) nb * K;
    float2 * ms = (float2 *) (b + (size_t) nb * K);
    const float itemp = 1.0f / temp;
    topk_stage1<<<nb, 256, 0, st>>>(x, n, K, itemp, a, ms);
    int m = nb * K;
    while (m > K) {
        const int blocks = (m + 1023) / 1024;
        unsigned long long * dst = blocks == 1 ? keys : b;
        topk_merge<<<blocks, 256, 0, st>>>(a, m, K, dst);
        m = blocks * K;
        std::swap(a, b);
        if (blocks == 1) break;
    }
    if (m <= K && nb == 1) (void) hipMemcpyAsync(keys, a, K * 8, hipMemcpyDeviceToDevice, st);
    topk_lse<<<1, 256, 0, st>>>(ms, nb, itemp, lse);
}
}  // namespace k
