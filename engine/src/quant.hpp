// Device-side quant formats and 64-element dot products (shared by the kernels and the megakernel).
#pragma once
#include "kernels.hpp"
#include <hip/hip_fp16.h>
#include <cfloat>

namespace k {

// ---------------------------------------------------------------- helpers

__device__ __forceinline__ float h2f(const uint8_t * p) { return __half2float(*(const __half *) p); }
__device__ __forceinline__ float bf2f(uint16_t b) { return __uint_as_float(((uint32_t) b) << 16); }
__device__ __forceinline__ float silu(float x) { return x / (1.0f + __expf(-x)); }
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }

template <int W> __device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int m = W / 2; m > 0; m >>= 1) v += __shfl_xor(v, m, 32);
    return v;
}
__device__ __forceinline__ float wmax(float v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) v = fmaxf(v, __shfl_xor(v, m, 32));
    return v;
}
// block-wide sum, any blockDim multiple of 32 (<= 1024); every thread gets the result
__device__ inline float bsum(float v, float * red) {
    v = wsum<32>(v);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = blockDim.x >> 5;
    __syncthreads();
    if (l == 0) red[w] = v;
    __syncthreads();
    float t = l < nw ? red[l] : 0.0f;
    return wsum<32>(t);
}

// iq4_nl values, 4 int8 per register
__device__ __forceinline__ uint32_t iq4_lookup4(uint32_t idx) {  // idx: 4 byte lanes with values 0..15
    const uint32_t t0 = 0xbfad9881u, t1 = 0xf6eaddcfu, t2 = 0x26190d01u, t3 = 0x71594535u;
    // kvalues -127,-104,-83,-65 | -49,-35,-22,-10 | 1,13,25,38 | 53,69,89,113
    const uint32_t sel = idx & 0x07070707u;
    const uint32_t lo = __builtin_amdgcn_perm(t1, t0, sel);
    const uint32_t hi = __builtin_amdgcn_perm(t3, t2, sel);
    const uint32_t m = ((idx & 0x08080808u) >> 3) * 0xffu;
    return (hi & m) | (lo & ~m);
}
// the same table + 128 (all values fit a uint8): bytes convert with one v_cvt_f32_ubyteN, the offset is taken out with the x sums
__device__ __forceinline__ uint32_t iq4u_lookup4(uint32_t idx) {
    const uint32_t sel = idx & 0x07070707u;
    const uint32_t lo = __builtin_amdgcn_perm(0x766a5d4fu, 0x3f2d1801u, sel);
    const uint32_t hi = __builtin_amdgcn_perm(0xf1d9c5b5u, 0xa6998d81u, sel);
    const uint32_t m = ((idx & 0x08080808u) >> 3) * 0xffu;
    return (hi & m) | (lo & ~m);
}
__device__ __forceinline__ float sb(uint32_t v, int i) { return (float) (int8_t) (v >> (8 * i)); }
__device__ __forceinline__ float ub(uint32_t v, int i) { return (float) ((v >> (8 * i)) & 0xff); }

template <class P> __device__ __forceinline__ void scale_min_k4(int j, P q, float & d, float & m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

// ---------------------------------------------------------------- 64-element dots
// x: the thread's 64 inputs; xs0/xs1: sums of x[0..31], x[32..63] (for the K-quant mins)

// weights live in global memory (VRAM or pinned host): address-space-1 pointers make the compiler emit global_load
// (scalar base + offset, vmcnt only) instead of flat_load
#ifdef __HIP_DEVICE_COMPILE__
#define AE_AS1 __attribute__((address_space(1)))
typedef const AE_AS1 uint8_t G8;
typedef const AE_AS1 __half GH;
__device__ __forceinline__ float h2f(G8 * p) { return __half2float(*(GH *) p); }
#else
#define AE_AS1
typedef const uint8_t G8;
#endif
typedef const AE_AS1 uint16_t G16;
typedef const AE_AS1 int8_t GS8;
typedef const AE_AS1 uint2 G2;
typedef const AE_AS1 uint4 G4;
typedef const AE_AS1 float4 GF4;

template <int T> struct Dot;

template <> struct Dot<Q4_K> {
    static __device__ __forceinline__ float f(const uint8_t * row, int c, const float * x, float xs0, float xs1) {
        G8 * rg = (G8 *) row;
        G8 * b = rg + (c >> 2) * 144; const int p = c & 3;
        const float d = h2f(b), dm = h2f(b + 2);
        float s0, m0, s1, m1;
        scale_min_k4(2 * p, b + 4, s0, m0); scale_min_k4(2 * p + 1, b + 4, s1, m1);
        const uint4 q0 = *(G4 *) (b + 16 + 32 * p), q1 = *(G4 *) (b + 32 + 32 * p);
        const uint32_t q[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
        float a = 0.f, h = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t lo = q[i] & 0x0f0f0f0fu, hi = (q[i] >> 4) & 0x0f0f0f0fu;
#pragma unroll
            for (int j = 0; j < 4; ++j) { a = fmaf(ub(lo, j), x[4 * i + j], a); h = fmaf(ub(hi, j), x[32 + 4 * i + j], h); }
        }
        return d * (s0 * a + s1 * h) - dm * (m0 * xs0 + m1 * xs1);
    }
};

template <> struct Dot<Q5_K> {
    static __device__ __forceinline__ float f(const uint8_t * row, int c, const float * x, float xs0, float xs1) {
        G8 * rg = (G8 *) row;
        G8 * b = rg + (c >> 2) * 176; const int p = c & 3;
        const float d = h2f(b), dm = h2f(b + 2);
        float s0, m0, s1, m1;
        scale_min_k4(2 * p, b + 4, s0, m0); scale_min_k4(2 * p + 1, b + 4, s1, m1);
        const uint4 h0 = *(G4 *) (b + 16), h1 = *(G4 *) (b + 32);
        const uint4 q0 = *(G4 *) (b + 48 + 32 * p), q1 = *(G4 *) (b + 64 + 32 * p);
        const uint32_t q[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
        const uint32_t qh[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
        float a = 0.f, h = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t hb0 = ((qh[i] >> (2 * p)) & 0x01010101u) << 4, hb1 = ((qh[i] >> (2 * p + 1)) & 0x01010101u) << 4;
            const uint32_t lo = (q[i] & 0x0f0f0f0fu) | hb0, hi = ((q[i] >> 4) & 0x0f0f0f0fu) | hb1;
#pragma unroll
            for (int j = 0; j < 4; ++j) { a = fmaf(ub(lo, j), x[4 * i + j], a); h = fmaf(ub(hi, j), x[32 + 4 * i + j], h); }
        }
        return d * (s0 * a + s1 * h) - dm * (m0 * xs0 + m1 * xs1);
    }
};

// Q6_K: 210-byte blocks (ql[128] | qh[64] | int8 scales[16] | d), only 2-byte aligned -> 16-bit loads.
// chunk p of the block: half n = p>>1 (128 values), part hi = p&1: values [64 hi, 64 hi + 64) of the half;
// x[0..31] use ql[0..31] and qh bits 4hi+0..1, x[32..63] ql[32..63] and qh bits 4hi+2..3 (nibble hi of ql)
template <> struct Dot<Q6_K> {
    static __device__ __forceinline__ float f(const uint8_t * row, int c, const float * x, float, float) {
        G8 * rg = (G8 *) row;
        G8 * b = rg + (c >> 2) * 210; const int p = c & 3, n = p >> 1, hi = p & 1;
        G16 * ql = (G16 *) (b + 64 * n);
        G16 * qh = (G16 *) (b + 128 + 32 * n);
        GS8 * scp = (GS8 *) (b + 192 + 8 * n + 4 * hi);
        const float d = h2f(b + 208);
        float a0 = 0.f, a1 = 0.f, b0 = 0.f, b1 = 0.f;
        const int sh = 4 * hi;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t la = (uint32_t) ql[2 * i] | ((uint32_t) ql[2 * i + 1] << 16);
            const uint32_t lb = (uint32_t) ql[16 + 2 * i] | ((uint32_t) ql[16 + 2 * i + 1] << 16);
            const uint32_t h = (uint32_t) qh[2 * i] | ((uint32_t) qh[2 * i + 1] << 16);
            const uint32_t va = ((la >> sh) & 0x0f0f0f0fu) | (((h >> sh) & 0x03030303u) << 4);
            const uint32_t vb = ((lb >> sh) & 0x0f0f0f0fu) | (((h >> (sh + 2)) & 0x03030303u) << 4);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float wa = ub(va, j) - 32.f, wb = ub(vb, j) - 32.f;
                if (i < 4) { a0 = fmaf(wa, x[4 * i + j], a0); b0 = fmaf(wb, x[32 + 4 * i + j], b0); }
                else       { a1 = fmaf(wa, x[4 * i + j], a1); b1 = fmaf(wb, x[32 + 4 * i + j], b1); }
            }
        }
        return d * (scp[0] * a0 + scp[1] * a1 + scp[2] * b0 + scp[3] * b1);
    }
};

template <> struct Dot<IQ4_XS> {
    static __device__ __forceinline__ float f(const uint8_t * row, int c, const float * x, float xs0, float xs1) {
        G8 * rg = (G8 *) row;
        G8 * b = rg + (c >> 2) * 136; const int p = c & 3;
        const float d = h2f(b);
        const uint32_t sh = *(G16 *) (b + 2), sl = b[4 + p];
        const int ls0 = (sl & 0xf) | (((sh >> (4 * p)) & 3) << 4);
        const int ls1 = (sl >> 4) | (((sh >> (4 * p + 2)) & 3) << 4);
        G2 * qp = (G2 *) (b + 8 + 32 * p);
        const uint2 u0 = qp[0], u1 = qp[1], u2 = qp[2], u3 = qp[3];
        const uint32_t q[8] = {u0.x, u0.y, u1.x, u1.y, u2.x, u2.y, u3.x, u3.y};
        float a = 0.f, h = 0.f;   // sums of (kvalue + 128) * x
#pragma unroll
        for (int i = 0; i < 4; ++i) {   // sub-block 0: bytes 0..15, low nibbles -> x[0..15], high -> x[16..31]
            const uint32_t lo = iq4u_lookup4(q[i] & 0x0f0f0f0fu), hi = iq4u_lookup4((q[i] >> 4) & 0x0f0f0f0fu);
#pragma unroll
            for (int j = 0; j < 4; ++j) { a = fmaf(ub(lo, j), x[4 * i + j], a); a = fmaf(ub(hi, j), x[16 + 4 * i + j], a); }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t lo = iq4u_lookup4(q[4 + i] & 0x0f0f0f0fu), hi = iq4u_lookup4((q[4 + i] >> 4) & 0x0f0f0f0fu);
#pragma unroll
            for (int j = 0; j < 4; ++j) { h = fmaf(ub(lo, j), x[32 + 4 * i + j], h); h = fmaf(ub(hi, j), x[48 + 4 * i + j], h); }
        }
        return d * ((ls0 - 32) * (a - 128.f * xs0) + (ls1 - 32) * (h - 128.f * xs1));
    }
};

template <> struct Dot<Q8_0> {
    static __device__ __forceinline__ float f(const uint8_t * row, int c, const float * x, float, float) {
        G8 * rg = (G8 *) row;
        float r = 0.f;
#pragma unroll
        for (int bl = 0; bl < 2; ++bl) {
            G8 * b = rg + (2 * c + bl) * 34;
            G16 * q = (G16 *) (b + 2);
            float a = 0.f;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const uint32_t v = q[i];
                a = fmaf(sb(v, 0), x[32 * bl + 2 * i], a); a = fmaf(sb(v, 1), x[32 * bl + 2 * i + 1], a);
            }
            r += h2f(b) * a;
        }
        return r;
    }
};

template <> struct Dot<BF16> {
    static __device__ __forceinline__ float f(const uint8_t * row, int c, const float * x, float, float) {
        G8 * rg = (G8 *) row;
        G4 * p = (G4 *) (rg + c * 128);
        float a = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint4 v = p[i]; const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                a = fmaf(__uint_as_float(w[j] << 16), x[8 * i + 2 * j], a);
                a = fmaf(__uint_as_float(w[j] & 0xffff0000u), x[8 * i + 2 * j + 1], a);
            }
        }
        return a;
    }
};

template <> struct Dot<F32> {
    static __device__ __forceinline__ float f(const uint8_t * row, int c, const float * x, float, float) {
        G8 * rg = (G8 *) row;
        GF4 * p = (GF4 *) (rg + c * 256);
        float a = 0.f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float4 v = p[i];
            a = fmaf(v.x, x[4 * i], a); a = fmaf(v.y, x[4 * i + 1], a); a = fmaf(v.z, x[4 * i + 2], a); a = fmaf(v.w, x[4 * i + 3], a);
        }
        return a;
    }
};

template <int XF> __device__ __forceinline__ void load_x(const float * x, int c, float * xr, float & xs0, float & xs1) {
    const float4 * p = (const float4 *) (x + 64 * c);
#pragma unroll
    for (int i = 0; i < 16; ++i) { const float4 v = p[i]; xr[4 * i] = v.x; xr[4 * i + 1] = v.y; xr[4 * i + 2] = v.z; xr[4 * i + 3] = v.w; }
    if (XF == 1) {
#pragma unroll
        for (int i = 0; i < 64; ++i) xr[i] = silu(xr[i]);
    }
    xs0 = 0.f; xs1 = 0.f;
#pragma unroll
    for (int i = 0; i < 32; ++i) { xs0 += xr[i]; xs1 += xr[32 + i]; }
}

// reduce over C consecutive threads (C power of two, <= 128); the group's first thread gets the sum
template <int C> __device__ __forceinline__ float group_sum(float v, float * red) {
    if constexpr (C <= 32) {
        return wsum<C>(v);
    } else {
        v = wsum<32>(v);
        const int w = threadIdx.x >> 5;
        if ((threadIdx.x & 31) == 0) red[w] = v;
        __syncthreads();
        float s = 0.f;
        if ((threadIdx.x % C) == 0) {
#pragma unroll
            for (int i = 0; i < C / 32; ++i) s += red[w + i];
        }
        __syncthreads();
        return s;
    }
}

}  // namespace k

// ---------------------------------------------------------------- 16-value dequantization (batched GEMM tiles)
// out[0..16) = row[e0 .. e0+16), e0 a multiple of 16. Byte / 16-bit loads only: blocks are not 4-byte aligned in every type.
namespace k {
template <int T> struct Deq;

template <> struct Deq<F32> { static __device__ __forceinline__ void f(const uint8_t * row, int e0, float * o, int = 0) {
    const float * p = (const float *) row + e0;
#pragma unroll
    for (int i = 0; i < 16; ++i) o[i] = p[i]; } };
template <> struct Deq<BF16> { static __device__ __forceinline__ void f(const uint8_t * row, int e0, float * o, int = 0) {
    const uint16_t * p = (const uint16_t *) row + e0;
#pragma unroll
    for (int i = 0; i < 16; ++i) o[i] = __uint_as_float(((uint32_t) p[i]) << 16); } };
template <> struct Deq<F16> { static __device__ __forceinline__ void f(const uint8_t * row, int e0, float * o, int = 0) {
    const __half * p = (const __half *) row + e0;
#pragma unroll
    for (int i = 0; i < 16; ++i) o[i] = __half2float(p[i]); } };
template <> struct Deq<Q8_0> { static __device__ __forceinline__ void f(const uint8_t * row, int e0, float * o, int = 0) {
    const uint8_t * b = row + (e0 >> 5) * 34; const int l0 = e0 & 31;
    const float d = __half2float(*(const __half *) b);
#pragma unroll
    for (int i = 0; i < 16; ++i) o[i] = d * (float) (int8_t) b[2 + l0 + i]; } };
template <> struct Deq<Q4_K> { static __device__ __forceinline__ void f(const uint8_t * row, int e0, float * o, int = 0) {
    G8 * b = (G8 *) row + (e0 >> 8) * 144; const int r = e0 & 255, j = r >> 6, half = (r >> 5) & 1, l0 = r & 31;
    const uint4 hdr = *(G4 *) b;
    const uint32_t dm = hdr.x, S0 = hdr.y, S1 = hdr.z, S2 = hdr.w;
    const int sh = 16 * (j & 1);
    const uint32_t a = S0 >> sh, bm = S1 >> sh, cc = S2 >> sh;
    uint32_t sc_u, mn_u;
    if (j < 2) { sc_u = half ? ((a >> 8) & 63) : (a & 63); mn_u = half ? ((bm >> 8) & 63) : (bm & 63); }
    else {
        sc_u = half ? (((cc >> 8) & 0xF) | ((a >> 10) & 0x30)) : ((cc & 0xF) | ((a >> 2) & 0x30));
        mn_u = half ? (((cc >> 12) & 0xF) | ((bm >> 10) & 0x30)) : (((cc >> 4) & 0xF) | ((bm >> 2) & 0x30));
    }
    const float d = __half2float(__ushort_as_half((unsigned short) (dm & 0xffff))) * (float) sc_u;
    const float m = __half2float(__ushort_as_half((unsigned short) (dm >> 16))) * (float) mn_u;
    const uint4 qv = *(G4 *) (b + 16 + 32 * j + l0);
    const uint32_t w[4] = {qv.x, qv.y, qv.z, qv.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t q = half ? ((w[i] >> 4) & 0x0f0f0f0fu) : (w[i] & 0x0f0f0f0fu);
        o[4 * i + 0] = fmaf(d, (float) (q & 0xffu), -m);
        o[4 * i + 1] = fmaf(d, (float) ((q >> 8) & 0xffu), -m);
        o[4 * i + 2] = fmaf(d, (float) ((q >> 16) & 0xffu), -m);
        o[4 * i + 3] = fmaf(d, (float) (q >> 24), -m);
    } } };
template <> struct Deq<Q5_K> { static __device__ __forceinline__ void f(const uint8_t * row, int e0, float * o, int = 0) {
    G8 * b = (G8 *) row + (e0 >> 8) * 176; const int r = e0 & 255, j = r >> 6, half = (r >> 5) & 1, l0 = r & 31;
    const uint4 hdr = *(G4 *) b;
    const uint32_t dm = hdr.x, S0 = hdr.y, S1 = hdr.z, S2 = hdr.w;
    const int sh = 16 * (j & 1);
    const uint32_t a = S0 >> sh, bm = S1 >> sh, cc = S2 >> sh;
    uint32_t sc_u, mn_u;
    if (j < 2) { sc_u = half ? ((a >> 8) & 63) : (a & 63); mn_u = half ? ((bm >> 8) & 63) : (bm & 63); }
    else {
        sc_u = half ? (((cc >> 8) & 0xF) | ((a >> 10) & 0x30)) : ((cc & 0xF) | ((a >> 2) & 0x30));
        mn_u = half ? (((cc >> 12) & 0xF) | ((bm >> 10) & 0x30)) : (((cc >> 4) & 0xF) | ((bm >> 2) & 0x30));
    }
    const float d = __half2float(__ushort_as_half((unsigned short) (dm & 0xffff))) * (float) sc_u;
    const float m = __half2float(__ushort_as_half((unsigned short) (dm >> 16))) * (float) mn_u;
    const uint4 qhv = *(G4 *) (b + 16 + l0), qlv = *(G4 *) (b + 48 + 32 * j + l0);
    const uint32_t qh[4] = {qhv.x, qhv.y, qhv.z, qhv.w}, ql[4] = {qlv.x, qlv.y, qlv.z, qlv.w};
    const int hb = 2 * j + half;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t q = (half ? ((ql[i] >> 4) & 0x0f0f0f0fu) : (ql[i] & 0x0f0f0f0fu)) | (((qh[i] >> hb) & 0x01010101u) << 4);
        o[4 * i + 0] = fmaf(d, (float) (q & 0xffu), -m);
        o[4 * i + 1] = fmaf(d, (float) ((q >> 8) & 0xffu), -m);
        o[4 * i + 2] = fmaf(d, (float) ((q >> 16) & 0xffu), -m);
        o[4 * i + 3] = fmaf(d, (float) (q >> 24), -m);
    } } };
template <> struct Deq<Q6_K> { static __device__ __forceinline__ void f(const uint8_t * row, int e0, float * o, int = 0) {
    const uint8_t * b = row + (e0 >> 8) * 210; const int r = e0 & 255, n = r >> 7, qq = (r >> 5) & 3, l0 = r & 31;
    const uint8_t * ql = b + 64 * n + (qq & 1) * 32 + l0, * qh = b + 128 + 32 * n + l0;
    const int8_t sc = (int8_t) b[192 + 8 * n + (l0 >> 4) + 2 * qq];
    const float d = __half2float(*(const __half *) (b + 208)) * sc;
    const int sh = 2 * qq, nib = qq >> 1;
#pragma unroll
    for (int i = 0; i < 16; ++i) o[i] = d * (float) ((int) ((nib ? ql[i] >> 4 : ql[i] & 15) | (((qh[i] >> sh) & 3) << 4)) - 32); } };
template <> struct Deq<IQ4_XS> { static __device__ __forceinline__ void f(const uint8_t * row, int e0, float * o, int = 0) {
    const uint8_t * b = row + (e0 >> 8) * 136; const int r = e0 & 255, ib = r >> 5, hi = (r >> 4) & 1;
    const uint16_t sh = (uint16_t) b[2] | ((uint16_t) b[3] << 8);
    const int ls = ((b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 15) | (((sh >> (2 * ib)) & 3) << 4);
    const float dl = __half2float(*(const __half *) b) * (float) (ls - 32);
    const uint8_t * q = b + 8 + 16 * ib;
    constexpr int8_t kv[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
#pragma unroll
    for (int i = 0; i < 16; ++i) o[i] = dl * (float) kv[hi ? q[i] >> 4 : q[i] & 15]; } };
}  // namespace k
