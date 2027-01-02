// int8-activation dot products: the matvec core of the decode megakernel, for 1..4 tokens at once.
// The input vector is quantized per 32 values (scale d = max|x| / 127, plus the exact float sum s for the K-quant
// minimums), the weights are expanded to int8 lanes, and v_dot4_i32_iu8 does 4 products per instruction. One weight
// load serves every token of a launch (draft verification reads each matrix once, not once per token).
// The same activation quantization as llama.cpp's MMVQ path on HIP/CUDA (q8_1), written for this engine.
#pragma once
#include "quant.hpp"

namespace k {

// engine-internal repacked layouts (never in a GGUF file; built at load time, same bytes per row as the source):
//   Q8_0R: per 256 values: 8 f16 scales (16 B), then the 256 int8 values (16-byte aligned, 272 B like 8 Q8_0 blocks)
//   Q6_KR: per row: ql[K/2] | qh[K/4] | sc[K/16] (int8, per 16 values) | d[K/256] (f16), padded to 16 bytes.
//          chunk c (values 64c .. 64c+63, u = 6-bit value + 32 offset as in Q6_K):
//          ql byte i (i < 32) = u[i] & 15 | (u[32 + i] & 15) << 4;  qh byte i (i < 16) = sum_g (u[16g + i] >> 4) << 2g
enum { Q8_0R = 108, Q6_KR = 114, HQ3 = 123 };

__host__ __device__ inline size_t q6kr_row_bytes(int K) { return ((size_t) K / 256 * 210 + 15) / 16 * 16; }

// ---------------------------------------------------------------- lane exchange without LDS (wave32)
// DPP row_xmask inside 16-lane rows, v_permlanex16 across them (__shfl_xor goes through ds_bpermute)
template <int M> __device__ __forceinline__ float xsh(float v) {
    static_assert(M == 1 || M == 2 || M == 4 || M == 8 || M == 16, "xor mask");
#if defined(__GFX11__)
    return __shfl_xor(v, M, 32);
#else
    if constexpr (M == 16)
        return __int_as_float(__builtin_amdgcn_permlanex16(__float_as_int(v), __float_as_int(v), 0x76543210u, 0xfedcba98u, false, false));
    else
        return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x160 + M, 0xF, 0xF, false));
#endif
}
template <int M> __device__ __forceinline__ int xsh_i(int v) {
#if defined(__GFX11__)
    return __shfl_xor(v, M, 32);
#else
    if constexpr (M == 16) return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, false, false);
    else return __builtin_amdgcn_mov_dpp(v, 0x160 + M, 0xF, 0xF, false);
#endif
}
// sum over aligned groups of W lanes; every lane of the group gets it
template <int W> __device__ __forceinline__ float dsum(float v) {
    if constexpr (W >= 2) v += xsh<1>(v);
    if constexpr (W >= 4) v += xsh<2>(v);
    if constexpr (W >= 8) v += xsh<4>(v);
    if constexpr (W >= 16) v += xsh<8>(v);
    if constexpr (W >= 32) v += xsh<16>(v);
    return v;
}
template <int W> __device__ __forceinline__ float dmax(float v) {
    if constexpr (W >= 2) v = fmaxf(v, xsh<1>(v));
    if constexpr (W >= 4) v = fmaxf(v, xsh<2>(v));
    if constexpr (W >= 8) v = fmaxf(v, xsh<4>(v));
    if constexpr (W >= 16) v = fmaxf(v, xsh<8>(v));
    if constexpr (W >= 32) v = fmaxf(v, xsh<16>(v));
    return v;
}

// Transposing reduction of V partial sums over aligned groups of W lanes (V, W powers of two): each halving step
// sends the half of the values a lane does not keep, so V sums cost ~V + log W exchanges instead of V log W.
// After xp_run<V, W>(v): v[0 .. XP<V,W>::OUT) hold complete sums of the value indices XP<V,W>::base(lane) + j.
template <int M, int V> __device__ __forceinline__ void xp_step(float * v) {
    const bool up = (threadIdx.x & M) != 0;
#pragma unroll
    for (int i = 0; i < V / 2; ++i) {
        const float a = v[i], b = v[V / 2 + i];
        const float send = up ? a : b, keep = up ? b : a;
        v[i] = keep + xsh<M>(send);
    }
}
template <int V, int W> __device__ __forceinline__ void xp_run(float * v) {
    if constexpr (W == 1) return;
    else if constexpr (V == 1) v[0] = dsum<W>(v[0]);
    else { xp_step<W / 2, V>(v); xp_run<V / 2, W / 2>(v); }
}
template <int V, int W> struct XP {
    static constexpr int OUT = V >= W ? V / W : 1;
    static __device__ __forceinline__ int base(int lane) { const int g = lane % W; return V >= W ? g * (V / W) : g / (W / V); }
    static __device__ __forceinline__ bool writer(int lane) { return V >= W ? true : (lane % (W / V)) == 0; }
};

// ---------------------------------------------------------------- quantized activations
struct XQ { int q[16]; float d0, d1, s0, s1; };   // 64 values; scale and float sum of values 0..31 and 32..63

__device__ __forceinline__ int pack4(float a, float b, float c, float d) {
    const int ia = (int) rintf(a), ib = (int) rintf(b), ic = (int) rintf(c), id = (int) rintf(d);
    return (ia & 0xff) | ((ib & 0xff) << 8) | ((ic & 0xff) << 16) | ((int) ((unsigned) id << 24));
}
// 32 floats -> 8 packed int8 dwords, scale, float sum
__device__ __forceinline__ void quant32(const float * v, int * q, float & d, float & s) {
    float am = 0.f, sm = 0.f;
#pragma unroll
    for (int i = 0; i < 32; ++i) { am = fmaxf(am, fabsf(v[i])); sm += v[i]; }
    d = am * (1.0f / 127.0f);
    const float id = am > 0.f ? 127.0f / am : 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) q[i] = pack4(v[4 * i] * id, v[4 * i + 1] * id, v[4 * i + 2] * id, v[4 * i + 3] * id);
    s = sm;
}
__device__ __forceinline__ void quant64(const float * v, XQ & x) {
    quant32(v, x.q, x.d0, x.s0);
    quant32(v + 32, x.q + 8, x.d1, x.s1);
}
__device__ __forceinline__ void xq_zero(XQ & x) {
#pragma unroll
    for (int i = 0; i < 16; ++i) x.q[i] = 0;
    x.d0 = x.d1 = x.s0 = x.s1 = 0.f;
}

__device__ __forceinline__ int dot4(int w, int x, int acc) { return __builtin_amdgcn_sudot4(true, w, true, x, acc, false); }
__device__ __forceinline__ int dot4u(int w, int x, int acc) { return __builtin_amdgcn_sudot4(false, w, true, x, acc, false); }

typedef const AE_AS1 uint32_t G32;
// the whole dword as loaded: stops the backend from narrowing a load whose bytes are used separately into byte / half
// loads, which write half a register and so wait for every load issued before them
__device__ __forceinline__ uint32_t keep(uint32_t v) { asm("" : "+v"(v)); return v; }
__device__ __forceinline__ float lo_h(uint32_t v) { return __half2float(__ushort_as_half((unsigned short) (v & 0xffff))); }
__device__ __forceinline__ float hi_h(uint32_t v) { return __half2float(__ushort_as_half((unsigned short) (v >> 16))); }

// 6-bit scales / mins of sub-blocks 2p, 2p+1 of a Q4_K / Q5_K block (S0..S2: the 12 scale bytes)
__device__ __forceinline__ void k4_scales(int p, uint32_t S0, uint32_t S1, uint32_t S2, float & sc0, float & sc1, float & m0, float & m1) {
    const int sh = 16 * (p & 1);
    const uint32_t a = S0 >> sh, bm = S1 >> sh, cc = S2 >> sh;
    const uint32_t lsc0 = a & 63, lsc1 = (a >> 8) & 63, lm0 = bm & 63, lm1 = (bm >> 8) & 63;
    const uint32_t hsc0 = (cc & 0xF) | ((a >> 2) & 0x30), hsc1 = ((cc >> 8) & 0xF) | ((a >> 10) & 0x30);
    const uint32_t hm0 = ((cc >> 4) & 0xF) | ((bm >> 2) & 0x30), hm1 = ((cc >> 12) & 0xF) | ((bm >> 10) & 0x30);
    const bool hi = p >= 2;
    sc0 = (float) (hi ? hsc0 : lsc0); sc1 = (float) (hi ? hsc1 : lsc1);
    m0 = (float) (hi ? hm0 : lm0); m1 = (float) (hi ? hm1 : lm1);
}

// 32-element Walsh-Hadamard Transform across 8 aligned lanes (4 values/lane), unnormalized (caller folds 1/sqrt(32))
template <int M> __device__ __forceinline__ void wht_b(float & v, bool up) {
    const float o = xsh<M>(v);
    v = up ? (o - v) : (v + o);
}
__device__ __forceinline__ void wht32_8(float & v0, float & v1, float & v2, float & v3, int sub) {
    const float t0 = v0 + v1, t1 = v0 - v1, t2 = v2 + v3, t3 = v2 - v3;
    v0 = t0 + t2; v1 = t1 + t3; v2 = t0 - t2; v3 = t1 - t3;
    const bool u1 = (sub & 1) != 0, u2 = (sub & 2) != 0, u4 = (sub & 4) != 0;
    wht_b<1>(v0, u1); wht_b<1>(v1, u1); wht_b<1>(v2, u1); wht_b<1>(v3, u1);
    wht_b<2>(v0, u2); wht_b<2>(v1, u2); wht_b<2>(v2, u2); wht_b<2>(v3, u2);
    wht_b<4>(v0, u4); wht_b<4>(v1, u4); wht_b<4>(v2, u4); wht_b<4>(v3, u4);
}
// HQ3: 32 3-bit Lloyd-Max centroids {-127,-79,-45,-14,14,45,79,127} from 3 packed uint32_t -> 8 int8x4 words
__device__ __forceinline__ void hq3_unpack32(uint32_t a, uint32_t b, uint32_t c, int * o) {
    constexpr uint32_t T0 = 0xf2d3b181u, T1 = 0x7f4f2d0eu;
    o[0] = (int) __builtin_amdgcn_perm(T1, T0, a & 0x07070707u);
    o[1] = (int) __builtin_amdgcn_perm(T1, T0, (a >> 3) & 0x07070707u);
    o[2] = (int) __builtin_amdgcn_perm(T1, T0, b & 0x07070707u);
    o[3] = (int) __builtin_amdgcn_perm(T1, T0, (b >> 3) & 0x07070707u);
    o[4] = (int) __builtin_amdgcn_perm(T1, T0, c & 0x07070707u);
    o[5] = (int) __builtin_amdgcn_perm(T1, T0, (c >> 3) & 0x07070707u);
    o[6] = (int) __builtin_amdgcn_perm(T1, T0, ((a >> 6) & 0x03030303u) | ((c >> 4) & 0x04040404u));
    o[7] = (int) __builtin_amdgcn_perm(T1, T0, ((b >> 6) & 0x03030303u) | ((c >> 5) & 0x04040404u));
}

// iq4_nl table lookup of 8 nibbles (llama.cpp's get_int_from_table_16 idea: two 8-entry perms + a perm select)
__device__ __forceinline__ void iq4_lut8(uint32_t q, int & lo, int & hi) {
    constexpr uint32_t t0 = 0xbfad9881u, t1 = 0xf6eaddcfu, t2 = 0x26190d01u, t3 = 0x71594535u;
    const uint32_t qe = q & 0x0f0f0f0fu, qo = (q >> 4) & 0x0f0f0f0fu;
    const uint32_t el = __builtin_amdgcn_perm(t1, t0, qe & 0x07070707u), eh = __builtin_amdgcn_perm(t3, t2, qe & 0x07070707u);
    const uint32_t ol = __builtin_amdgcn_perm(t1, t0, qo & 0x07070707u), oh = __builtin_amdgcn_perm(t3, t2, qo & 0x07070707u);
    lo = (int) __builtin_amdgcn_perm(eh, el, 0x03020100u | ((qe & 0x08080808u) >> 1));
    hi = (int) __builtin_amdgcn_perm(oh, ol, 0x03020100u | ((qo & 0x08080808u) >> 1));
}

// ---------------------------------------------------------------- weight chunk . x (64 values, N tokens)
// D8<T>::ld expands chunk c (values 64c .. 64c+63) of a row into int8 lanes w[16] (w[i] pairs with x dword i) and its
// scales; dot() is one token's sum. Q4_K / Q5_K: value = a0|a1 * q - a2|a3 per 32 (w unsigned, mins use the exact x
// sums); IQ4_XS, Q8_0R: a0|a1 per 32; Q6_KR: a0..a3 per 16 values. K = values per row (only Q6_KR reads it).
// f<N> = ld + N dots: acc[n] += row . x[n]
struct WC { int w[16]; float a0, a1, a2, a3; };

template <int T> struct D8;

template <int T> struct D8f {
    template <int N> static __device__ __forceinline__ void f(const uint8_t * row, int K, int c, const XQ * x, float * acc) {
        WC w; D8<T>::ld(row, K, c, w);
#pragma unroll
        for (int n = 0; n < N; ++n) acc[n] += D8<T>::dot(w, x[n]);
    }
    // only the tokens in m (wave-uniform: an expert's rows serve just the tokens routed to it)
    template <int N> static __device__ __forceinline__ void fm(const uint8_t * row, int K, int c, const XQ * x, float * acc, unsigned m) {
        WC w; D8<T>::ld(row, K, c, w);
#pragma unroll
        for (int n = 0; n < N; ++n) if ((m >> n) & 1u) acc[n] += D8<T>::dot(w, x[n]);
    }
};

// 32-value halves, signed or unsigned weight lanes
template <bool U> __device__ __forceinline__ void dot2(const WC & w, const XQ & x, int & a0, int & a1) {
    a0 = 0; a1 = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        if constexpr (U) { a0 = dot4u(w.w[i], x.q[i], a0); a1 = dot4u(w.w[8 + i], x.q[8 + i], a1); }
        else { a0 = dot4(w.w[i], x.q[i], a0); a1 = dot4(w.w[8 + i], x.q[8 + i], a1); }
    }
}

template <> struct D8<Q4_K> : D8f<Q4_K> {
    static __device__ __forceinline__ void ld(const uint8_t * row, int, int c, WC & o) {
        G8 * b = (G8 *) row + (c >> 2) * 144; const int p = c & 3;
        const uint32_t dm = *(G32 *) b, S0 = *(G32 *) (b + 4), S1 = *(G32 *) (b + 8), S2 = *(G32 *) (b + 12);
        const uint4 q0 = *(G4 *) (b + 16 + 32 * p), q1 = *(G4 *) (b + 32 + 32 * p);
        float sc0, sc1, m0, m1; k4_scales(p, S0, S1, S2, sc0, sc1, m0, m1);
        const float d = lo_h(dm), dmin = hi_h(dm);
        o.a0 = d * sc0; o.a1 = d * sc1; o.a2 = dmin * m0; o.a3 = dmin * m1;
        const uint32_t q[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) { o.w[i] = (int) (q[i] & 0x0f0f0f0fu); o.w[8 + i] = (int) ((q[i] >> 4) & 0x0f0f0f0fu); }
    }
    static __device__ __forceinline__ float dot(const WC & w, const XQ & x) {
        int a0, a1; dot2<true>(w, x, a0, a1);
        return w.a0 * x.d0 * (float) a0 + w.a1 * x.d1 * (float) a1 - w.a2 * x.s0 - w.a3 * x.s1;
    }
};

template <> struct D8<Q5_K> : D8f<Q5_K> {
    static __device__ __forceinline__ void ld(const uint8_t * row, int, int c, WC & o) {
        G8 * b = (G8 *) row + (c >> 2) * 176; const int p = c & 3;
        const uint32_t dm = *(G32 *) b, S0 = *(G32 *) (b + 4), S1 = *(G32 *) (b + 8), S2 = *(G32 *) (b + 12);
        const uint4 h0 = *(G4 *) (b + 16), h1 = *(G4 *) (b + 32);
        const uint4 q0 = *(G4 *) (b + 48 + 32 * p), q1 = *(G4 *) (b + 64 + 32 * p);
        float sc0, sc1, m0, m1; k4_scales(p, S0, S1, S2, sc0, sc1, m0, m1);
        const float d = lo_h(dm), dmin = hi_h(dm);
        o.a0 = d * sc0; o.a1 = d * sc1; o.a2 = dmin * m0; o.a3 = dmin * m1;
        const uint32_t q[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
        const uint32_t qh[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t hb = qh[i] >> (2 * p);
            o.w[i] = (int) ((q[i] & 0x0f0f0f0fu) | ((hb & 0x01010101u) << 4));
            o.w[8 + i] = (int) (((q[i] >> 4) & 0x0f0f0f0fu) | ((hb & 0x02020202u) << 3));
        }
    }
    static __device__ __forceinline__ float dot(const WC & w, const XQ & x) {
        int a0, a1; dot2<true>(w, x, a0, a1);
        return w.a0 * x.d0 * (float) a0 + w.a1 * x.d1 * (float) a1 - w.a2 * x.s0 - w.a3 * x.s1;
    }
};

template <> struct D8<IQ4_XS> : D8f<IQ4_XS> {
    static __device__ __forceinline__ void ld(const uint8_t * row, int, int c, WC & o) {
        G8 * b = (G8 *) row + (c >> 2) * 136; const int p = c & 3;
        const uint32_t dsh = *(G32 *) b, sl = *(G32 *) (b + 4);
        G2 * qp = (G2 *) (b + 8 + 32 * p);
        const uint2 u0 = qp[0], u1 = qp[1], u2 = qp[2], u3 = qp[3];
        const uint32_t q[8] = {u0.x, u0.y, u1.x, u1.y, u2.x, u2.y, u3.x, u3.y};
        const uint32_t sh = dsh >> 16, slb = sl >> (8 * p);
        const int ls0 = (int) ((slb & 0xF) | (((sh >> (4 * p)) & 3) << 4)) - 32;
        const int ls1 = (int) (((slb >> 4) & 0xF) | (((sh >> (4 * p + 2)) & 3) << 4)) - 32;
        const float d = lo_h(dsh);
        o.a0 = d * (float) ls0; o.a1 = d * (float) ls1; o.a2 = o.a3 = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) { iq4_lut8(q[i], o.w[i], o.w[4 + i]); iq4_lut8(q[4 + i], o.w[8 + i], o.w[12 + i]); }
    }
    static __device__ __forceinline__ float dot(const WC & w, const XQ & x) {
        int a0, a1; dot2<false>(w, x, a0, a1);
        return w.a0 * x.d0 * (float) a0 + w.a1 * x.d1 * (float) a1;
    }
};

template <> struct D8<HQ3> : D8f<HQ3> {
    static __device__ __forceinline__ void ld(const uint8_t * row, int, int c, WC & o) {
        G8 * b = (G8 *) row + (c >> 2) * 104; const int p = c & 3;
        const uint32_t dsh = *(G32 *) b, sl = *(G32 *) (b + 4);
        G2 * qp = (G2 *) (b + 8 + 24 * p);
        const uint2 u0 = qp[0], u1 = qp[1], u2 = qp[2];
        const uint32_t sh = dsh >> 16, slb = sl >> (8 * p);
        const int ls0 = (int) ((slb & 0xFu) | (((sh >> (4 * p)) & 3u) << 4));
        const int ls1 = (int) (((slb >> 4) & 0xFu) | (((sh >> (4 * p + 2)) & 3u) << 4));
        const float d = lo_h(dsh);
        o.a0 = d * (float) ls0; o.a1 = d * (float) ls1; o.a2 = o.a3 = 0.f;
        hq3_unpack32(u0.x, u0.y, u1.x, o.w);
        hq3_unpack32(u1.y, u2.x, u2.y, o.w + 8);
    }
    static __device__ __forceinline__ float dot(const WC & w, const XQ & x) {
        int a0, a1; dot2<false>(w, x, a0, a1);
        return w.a0 * x.d0 * (float) a0 + w.a1 * x.d1 * (float) a1;
    }
};

template <> struct D8<Q8_0R> : D8f<Q8_0R> {
    static __device__ __forceinline__ void ld(const uint8_t * row, int, int c, WC & o) {
        G8 * sb = (G8 *) row + (c >> 2) * 272; const int p = c & 3;
        const uint32_t dd = *(G32 *) (sb + 4 * p);
        G4 * qp = (G4 *) (sb + 16 + 64 * p);
        const uint4 a = qp[0], bq = qp[1], cq = qp[2], dq = qp[3];
        o.w[0] = (int) a.x; o.w[1] = (int) a.y; o.w[2] = (int) a.z; o.w[3] = (int) a.w;
        o.w[4] = (int) bq.x; o.w[5] = (int) bq.y; o.w[6] = (int) bq.z; o.w[7] = (int) bq.w;
        o.w[8] = (int) cq.x; o.w[9] = (int) cq.y; o.w[10] = (int) cq.z; o.w[11] = (int) cq.w;
        o.w[12] = (int) dq.x; o.w[13] = (int) dq.y; o.w[14] = (int) dq.z; o.w[15] = (int) dq.w;
        o.a0 = lo_h(dd); o.a1 = hi_h(dd); o.a2 = o.a3 = 0.f;
    }
    static __device__ __forceinline__ float dot(const WC & w, const XQ & x) {
        int a0, a1; dot2<false>(w, x, a0, a1);
        return w.a0 * x.d0 * (float) a0 + w.a1 * x.d1 * (float) a1;
    }
};

template <> struct D8<Q6_KR> : D8f<Q6_KR> {
    static __device__ __forceinline__ void ld(const uint8_t * row, int K, int c, WC & o) {
        G8 * rg = (G8 *) row;
        const uint4 l0 = *(G4 *) (rg + 32 * c), l1 = *(G4 *) (rg + 32 * c + 16);
        const uint4 hh = *(G4 *) (rg + (K >> 1) + 16 * c);
        const uint32_t scw = keep(*(G32 *) (rg + (K >> 1) + (K >> 2) + 4 * c));
        const uint32_t dw = keep(*(G32 *) (rg + (K >> 1) + (K >> 2) + (K >> 4) + 4 * (c >> 3)));   // f16 scale of super-block c / 4
        const float d = (c & 4) ? hi_h(dw) : lo_h(dw);
        const uint32_t ql[8] = {l0.x, l0.y, l0.z, l0.w, l1.x, l1.y, l1.z, l1.w};
        const uint32_t qh[4] = {hh.x, hh.y, hh.z, hh.w};
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int g = j >> 2;
            const uint32_t low = j < 8 ? (ql[j] & 0x0f0f0f0fu) : ((ql[j - 8] >> 4) & 0x0f0f0f0fu);
            const uint32_t h2 = (qh[j & 3] >> (2 * g)) & 0x03030303u;
            // high two bits 0..3 -> signed high nibble of (u - 32): 0xE0, 0xF0, 0x00, 0x10
            o.w[j] = (int) (low | __builtin_amdgcn_perm(0u, 0x1000f0e0u, h2));
        }
        o.a0 = d * (float) (int8_t) (scw & 0xff); o.a1 = d * (float) (int8_t) ((scw >> 8) & 0xff);
        o.a2 = d * (float) (int8_t) ((scw >> 16) & 0xff); o.a3 = d * (float) (int8_t) (scw >> 24);
    }
    static __device__ __forceinline__ float dot(const WC & w, const XQ & x) {
        int a0 = 0, a1 = 0, a2 = 0, a3 = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            a0 = dot4(w.w[i], x.q[i], a0); a1 = dot4(w.w[4 + i], x.q[4 + i], a1);
            a2 = dot4(w.w[8 + i], x.q[8 + i], a2); a3 = dot4(w.w[12 + i], x.q[12 + i], a3);
        }
        return x.d0 * (w.a0 * (float) a0 + w.a1 * (float) a1) + x.d1 * (w.a2 * (float) a2 + w.a3 * (float) a3);
    }
};

// ---------------------------------------------------------------- batched-path dequantization of the repacked layouts
// (16 values from e0, e0 % 16 == 0; K = row length)
template <> struct Deq<HQ3> { static __device__ __forceinline__ void f(const uint8_t * row, int e0, float * o, int = 0) {
    constexpr uint32_t T0 = 0xf2d3b181u, T1 = 0x7f4f2d0eu;
    G8 * b = (G8 *) row + (e0 >> 8) * 104;
    const int sub = (e0 >> 5) & 7, hi16 = (e0 >> 4) & 1;
    const uint32_t dsh = *(G32 *) b, sl = *(G32 *) (b + 4);
    const uint32_t ls = ((sl >> (4 * sub)) & 0xfu) | ((((dsh >> 16) >> (2 * sub)) & 3u) << 4);
    const float sc = lo_h(dsh) * (float) ls;
    G32 * qp = (G32 *) (b + 8 + 12 * sub);
    uint32_t w[4];
    const uint32_t qa = qp[0], qb = qp[1];
    if (!hi16) {
        w[0] = __builtin_amdgcn_perm(T1, T0, qa & 0x07070707u);
        w[1] = __builtin_amdgcn_perm(T1, T0, (qa >> 3) & 0x07070707u);
        w[2] = __builtin_amdgcn_perm(T1, T0, qb & 0x07070707u);
        w[3] = __builtin_amdgcn_perm(T1, T0, (qb >> 3) & 0x07070707u);
    } else {
        const uint32_t qc = qp[2];
        w[0] = __builtin_amdgcn_perm(T1, T0, qc & 0x07070707u);
        w[1] = __builtin_amdgcn_perm(T1, T0, (qc >> 3) & 0x07070707u);
        w[2] = __builtin_amdgcn_perm(T1, T0, ((qa >> 6) & 0x03030303u) | ((qc >> 4) & 0x04040404u));
        w[3] = __builtin_amdgcn_perm(T1, T0, ((qb >> 6) & 0x03030303u) | ((qc >> 5) & 0x04040404u));
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t v = w[i];
        o[4 * i + 0] = sc * (float) (int8_t) (v & 0xffu);
        o[4 * i + 1] = sc * (float) (int8_t) ((v >> 8) & 0xffu);
        o[4 * i + 2] = sc * (float) (int8_t) ((v >> 16) & 0xffu);
        o[4 * i + 3] = sc * (float) (int8_t) (v >> 24);
    } } };
template <> struct Deq<Q8_0R> { static __device__ __forceinline__ void f(const uint8_t * row, int e0, float * o, int = 0) {
    G8 * sb = (G8 *) row + (e0 >> 8) * 272; const int r = e0 & 255;
    const float d = h2f(sb + 2 * (r >> 5));
    const uint4 qv = *(G4 *) (sb + 16 + r);
    const uint32_t w[4] = {qv.x, qv.y, qv.z, qv.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        o[4 * i + 0] = d * (float) (int8_t) (w[i] & 0xffu);
        o[4 * i + 1] = d * (float) (int8_t) ((w[i] >> 8) & 0xffu);
        o[4 * i + 2] = d * (float) (int8_t) ((w[i] >> 16) & 0xffu);
        o[4 * i + 3] = d * (float) (int8_t) (w[i] >> 24);
    } } };
template <> struct Deq<Q6_KR> { static __device__ __forceinline__ void f(const uint8_t * row, int e0, float * o, int K) {
    G8 * rg = (G8 *) row;
    const int c = e0 >> 6, g = (e0 & 63) >> 4;
    const uint4 qlv = *(G4 *) (rg + 32 * c + 16 * (g & 1));
    const uint4 qhv = *(G4 *) (rg + (K >> 1) + 16 * c);
    const float d = h2f(rg + (K >> 1) + (K >> 2) + (K >> 4) + 2 * (c >> 2));
    const float sc = d * (float) (int8_t) rg[(K >> 1) + (K >> 2) + 4 * c + g];
    const uint32_t ql[4] = {qlv.x, qlv.y, qlv.z, qlv.w}, qh[4] = {qhv.x, qhv.y, qhv.z, qhv.w};
    const int sh = 2 * g, hi = g >= 2;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t lo = hi ? ((ql[i] >> 4) & 0x0f0f0f0fu) : (ql[i] & 0x0f0f0f0fu);
        const uint32_t h2 = (qh[i] >> sh) & 0x03030303u;
        const uint32_t v = lo | __builtin_amdgcn_perm(0u, 0x1000f0e0u, h2);
        o[4 * i + 0] = sc * (float) (int8_t) (v & 0xffu);
        o[4 * i + 1] = sc * (float) (int8_t) ((v >> 8) & 0xffu);
        o[4 * i + 2] = sc * (float) (int8_t) ((v >> 16) & 0xffu);
        o[4 * i + 3] = sc * (float) (int8_t) (v >> 24);
    } } };

}  // namespace k
