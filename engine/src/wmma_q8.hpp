// RDNA4 (gfx1200) coalesced int8 WMMA + dot4 hybrid GEMMs for small-batch wide verification (n <= 32).
// - Pre-quantizes activation rows X[n][K] once to XQ32 (int8 + scale + sum per 32 values).
// - Dense GEMM (n <= 32): 4 waves (128 thr) = 64 rows x 16 tokens; each wave cooperatively loads its 16 rows
//   coalesced (4 lanes/row -> 32-64 B contiguous per row) into a tiny wave-local LDS buffer (1 KiB/wave, 0 barriers),
//   then runs v_wmma_i32_16x16x16_iu8_w32_gfx12 directly against int8 X in LDS.
// - MoE GEMM (n <= 32): cnt <= 4 runs direct dot4 (D8<T>, zero LDS, ~90-100% of 300 GB/s floor);
//   cnt > 4 runs the same coalesced int8 WMMA path.
#pragma once
#include "q8.hpp"
#include <hip/hip_runtime.h>
#include <cstdint>

namespace bk {
namespace wq8 {
using namespace k;

typedef int i32x2 __attribute__((ext_vector_type(2)));
typedef int i32x8 __attribute__((ext_vector_type(8)));

struct XQ32 { int q[8]; float d, s; };   // 40 bytes per 32 values

__global__ __launch_bounds__(256) void quant_x32_k(const float * __restrict__ X, int ldx, XQ32 * __restrict__ Xq, int nb, int nx) {
    const int blk = blockIdx.x * 32 + (threadIdx.x >> 3), sub = threadIdx.x & 7;
    if (blk >= nx * nb) return;
    const int t = blk / nb, u = blk - t * nb;
    const float4 f = ((const float4 *) (X + (size_t) t * ldx + 32 * u))[sub];
    const float am = dmax<8>(fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w))));
    const float sm = dsum<8>((f.x + f.y) + (f.z + f.w));
    const float id = am > 0.f ? 127.0f / am : 0.f;
    XQ32 * dst = Xq + blk;
    dst->q[sub] = pack4(f.x * id, f.y * id, f.z * id, f.w * id);
    if (sub == 0) { dst->d = am * (1.0f / 127.0f); dst->s = sm; }
}

// Fused SwiGLU + orthonormal H32 WHT + per-32 int8 quantization straight from gu[nx][2*nff] -> Xq[nx][nff/32]
// Eliminates b_act DRAM write+read and replaces 3 kernels (swiglu + wht32 + quant_x32) with 1!
__global__ __launch_bounds__(256) void swiglu_wht32_quant_k(const float * __restrict__ gu, XQ32 * __restrict__ Xq, int nff, int nb, int nx) {
    const int blk = blockIdx.x * 32 + (threadIdx.x >> 3), sub = threadIdx.x & 7;
    if (blk >= nx * nb) return;
    const int t = blk / nb, u = blk - t * nb;
    const float * gr = gu + (size_t) t * 2 * nff + 32 * u;
    const float4 gv = ((const float4 *) gr)[sub];
    const float4 uv = ((const float4 *) (gr + nff))[sub];
    float v0 = silu(gv.x) * uv.x, v1 = silu(gv.y) * uv.y, v2 = silu(gv.z) * uv.z, v3 = silu(gv.w) * uv.w;
    wht32_8(v0, v1, v2, v3, sub);
    constexpr float inv = 0.1767766952966369f;   // 1 / sqrt(32)
    const float am = dmax<8>(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
    const float sm = dsum<8>((v0 + v1) + (v2 + v3));
    const float id = am > 0.f ? 127.0f / am : 0.f;
    XQ32 * dst = Xq + blk;
    dst->q[sub] = pack4(v0 * id, v1 * id, v2 * id, v3 * id);
    if (sub == 0) { dst->d = am * (inv / 127.0f); dst->s = sm * inv; }
}

__device__ __forceinline__ float rdl_f(float v, int l) {
    return __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), l));
}

template <bool SignA>
__device__ __forceinline__ i32x8 wmma_iu8(i32x2 a, i32x2 b, i32x8 c) {
#if defined(__GFX12__)
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(SignA, a, true, b, c, false);
#else
    (void) a; (void) b; return c;
#endif
}

__device__ __forceinline__ void accum_scales(float * facc, i32x8 ia, float dw, float dx, int lane) {
    const bool hi = lane >= 16;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float w_lo = rdl_f(dw, i);
        const float w_hi = rdl_f(dw, 8 + i);
        facc[i] = fmaf((hi ? w_hi : w_lo) * dx, (float) ia[i], facc[i]);
    }
}

__device__ __forceinline__ void accum_scales_min(float * facc, i32x8 ia, float dw, float mw, float dx, float sx, int lane) {
    const bool hi = lane >= 16;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float w_lo = rdl_f(dw, i), w_hi = rdl_f(dw, 8 + i);
        const float m_lo = rdl_f(mw, i), m_hi = rdl_f(mw, 8 + i);
        facc[i] = fmaf((hi ? w_hi : w_lo) * dx, (float) ia[i], fmaf(-(hi ? m_hi : m_lo), sx, facc[i]));
    }
}

// Wave-local 1 KiB LDS staging buffer for 16 rows x 64 K-values (16 int32 dwords per row, +2 stride avoids bank conflicts).
constexpr int AW_LD = 18;   // dwords per row (16 used, 2 padding) -> 16 * 18 * 4 = 1152 B/wave

template <int T> struct Step256;

// Q8_0R: 272 B / 256 vals = 16 B scales + 256 B int8s (4 x 64 B chunks).
// Coalesced load: 4 lanes/row x uint4 (16 B) = 64 B contiguous per row, 8 rows/iter x 2 iters = 16 rows!
template <> struct Step256<Q8_0R> {
    static constexpr bool NEED_SUM = false;
    static __device__ __forceinline__ void run(const uint8_t * Wbase, size_t rb, int, int k0, int r_base, int nrow,
                                               const int * Xs_q, const float * Xs_d, const float *, int * Aw,
                                               float * facc, int lane) {
        const int l16 = lane & 15, kh2 = (lane >> 4) * 2;
        const int sub4 = lane & 3, r8 = lane >> 2;   // 4 lanes/row, 8 rows in parallel
        const size_t blk_off = (size_t) (k0 >> 8) * 272;
        // Load all 8 f16 scales for row l16 (16 bytes contiguous in lanes 0..15)
        uint32_t dd[4] = {0, 0, 0, 0};
        if (lane < 16 && r_base + l16 < nrow) {
            const uint4 s4 = *(G4 *) (Wbase + (size_t) (r_base + l16) * rb + blk_off);
            dd[0] = s4.x; dd[1] = s4.y; dd[2] = s4.z; dd[3] = s4.w;
        }
        const uint8_t * row0 = (r_base + r8 < nrow) ? Wbase + (size_t) (r_base + r8) * rb + blk_off + 16 : nullptr;
        const uint8_t * row1 = (r_base + 8 + r8 < nrow) ? Wbase + (size_t) (r_base + 8 + r8) * rb + blk_off + 16 : nullptr;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            uint4 v0 = {0, 0, 0, 0}, v1 = {0, 0, 0, 0};
            if (row0) v0 = *(G4 *) (row0 + 64 * p + 16 * sub4);
            if (row1) v1 = *(G4 *) (row1 + 64 * p + 16 * sub4);
            int * d0 = Aw + r8 * AW_LD + 4 * sub4;
            d0[0] = (int) v0.x; d0[1] = (int) v0.y; d0[2] = (int) v0.z; d0[3] = (int) v0.w;
            int * d1 = Aw + (8 + r8) * AW_LD + 4 * sub4;
            d1[0] = (int) v1.x; d1[1] = (int) v1.y; d1[2] = (int) v1.z; d1[3] = (int) v1.w;
            asm volatile("" ::: "memory");
            const int * ap = Aw + l16 * AW_LD;
            {   // sub-block 2*p
                const int u = 2 * p;
                const i32x2 a0 = {ap[kh2], ap[kh2 + 1]};
                const i32x2 a1 = {ap[4 + kh2], ap[4 + kh2 + 1]};
                const int * xp = Xs_q + l16 * 64 + u * 8;
                const i32x2 b0 = {xp[kh2], xp[kh2 + 1]};
                const i32x2 b1 = {xp[4 + kh2], xp[4 + kh2 + 1]};
                i32x8 ia = {0, 0, 0, 0, 0, 0, 0, 0};
                ia = wmma_iu8<true>(a0, b0, ia);
                ia = wmma_iu8<true>(a1, b1, ia);
                accum_scales(facc, ia, lo_h(dd[p]), Xs_d[l16 * 8 + u], lane);
            }
            {   // sub-block 2*p + 1
                const int u = 2 * p + 1;
                const i32x2 a0 = {ap[8 + kh2], ap[8 + kh2 + 1]};
                const i32x2 a1 = {ap[12 + kh2], ap[12 + kh2 + 1]};
                const int * xp = Xs_q + l16 * 64 + u * 8;
                const i32x2 b0 = {xp[kh2], xp[kh2 + 1]};
                const i32x2 b1 = {xp[4 + kh2], xp[4 + kh2 + 1]};
                i32x8 ia = {0, 0, 0, 0, 0, 0, 0, 0};
                ia = wmma_iu8<true>(a0, b0, ia);
                ia = wmma_iu8<true>(a1, b1, ia);
                accum_scales(facc, ia, hi_h(dd[p]), Xs_d[l16 * 8 + u], lane);
            }
        }
    }
};

// Q4_K: 144 B / 256 vals = 16 B header + 128 B qs (4 x 32 B chunks, each holds low+high nibbles = 64 vals).
// Coalesced load: 4 lanes/row x uint2 (8 B) = 32 B contiguous per row, 8 rows/iter x 2 iters = 16 rows!
template <> struct Step256<Q4_K> {
    static constexpr bool NEED_SUM = true;
    static __device__ __forceinline__ void run(const uint8_t * Wbase, size_t rb, int, int k0, int r_base, int nrow,
                                               const int * Xs_q, const float * Xs_d, const float * Xs_s, int * Aw,
                                               float * facc, int lane) {
        const int l16 = lane & 15, kh2 = (lane >> 4) * 2;
        const int sub4 = lane & 3, r8 = lane >> 2;
        const size_t blk_off = (size_t) (k0 >> 8) * 144;
        uint32_t dm = 0, S0 = 0, S1 = 0, S2 = 0;
        const bool valid_hdr = lane < 16 && r_base + l16 < nrow;
        if (valid_hdr) {
            const uint4 hdr = *(G4 *) (Wbase + (size_t) (r_base + l16) * rb + blk_off);
            dm = hdr.x; S0 = hdr.y; S1 = hdr.z; S2 = hdr.w;
        }
        const float d = valid_hdr ? lo_h(dm) : 0.f, dmin = valid_hdr ? hi_h(dm) : 0.f;
        const uint8_t * row0 = (r_base + r8 < nrow) ? Wbase + (size_t) (r_base + r8) * rb + blk_off + 16 : nullptr;
        const uint8_t * row1 = (r_base + 8 + r8 < nrow) ? Wbase + (size_t) (r_base + 8 + r8) * rb + blk_off + 16 : nullptr;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            uint2 q0 = {0, 0}, q1 = {0, 0};
            if (row0) q0 = *(G2 *) (row0 + 32 * p + 8 * sub4);
            if (row1) q1 = *(G2 *) (row1 + 32 * p + 8 * sub4);
            int * d0 = Aw + r8 * AW_LD;
            d0[2 * sub4 + 0] = (int) (q0.x & 0x0f0f0f0fu);
            d0[2 * sub4 + 1] = (int) (q0.y & 0x0f0f0f0fu);
            d0[8 + 2 * sub4 + 0] = (int) ((q0.x >> 4) & 0x0f0f0f0fu);
            d0[8 + 2 * sub4 + 1] = (int) ((q0.y >> 4) & 0x0f0f0f0fu);
            int * d1 = Aw + (8 + r8) * AW_LD;
            d1[2 * sub4 + 0] = (int) (q1.x & 0x0f0f0f0fu);
            d1[2 * sub4 + 1] = (int) (q1.y & 0x0f0f0f0fu);
            d1[8 + 2 * sub4 + 0] = (int) ((q1.x >> 4) & 0x0f0f0f0fu);
            d1[8 + 2 * sub4 + 1] = (int) ((q1.y >> 4) & 0x0f0f0f0fu);
            asm volatile("" ::: "memory");
            float sc0 = 0.f, sc1 = 0.f, m0 = 0.f, m1 = 0.f;
            if (valid_hdr) k4_scales(p, S0, S1, S2, sc0, sc1, m0, m1);
            const int * ap = Aw + l16 * AW_LD;
            {
                const int u = 2 * p;
                const i32x2 a0 = {ap[kh2], ap[kh2 + 1]};
                const i32x2 a1 = {ap[4 + kh2], ap[4 + kh2 + 1]};
                const int * xp = Xs_q + l16 * 64 + u * 8;
                const i32x2 b0 = {xp[kh2], xp[kh2 + 1]};
                const i32x2 b1 = {xp[4 + kh2], xp[4 + kh2 + 1]};
                i32x8 ia = {0, 0, 0, 0, 0, 0, 0, 0};
                ia = wmma_iu8<false>(a0, b0, ia);
                ia = wmma_iu8<false>(a1, b1, ia);
                accum_scales_min(facc, ia, d * sc0, dmin * m0, Xs_d[l16 * 8 + u], Xs_s[l16 * 8 + u], lane);
            }
            {
                const int u = 2 * p + 1;
                const i32x2 a0 = {ap[8 + kh2], ap[8 + kh2 + 1]};
                const i32x2 a1 = {ap[12 + kh2], ap[12 + kh2 + 1]};
                const int * xp = Xs_q + l16 * 64 + u * 8;
                const i32x2 b0 = {xp[kh2], xp[kh2 + 1]};
                const i32x2 b1 = {xp[4 + kh2], xp[4 + kh2 + 1]};
                i32x8 ia = {0, 0, 0, 0, 0, 0, 0, 0};
                ia = wmma_iu8<false>(a0, b0, ia);
                ia = wmma_iu8<false>(a1, b1, ia);
                accum_scales_min(facc, ia, d * sc1, dmin * m1, Xs_d[l16 * 8 + u], Xs_s[l16 * 8 + u], lane);
            }
        }
    }
};

// Q5_K: 176 B / 256 vals = 16 B hdr + 32 B qh + 128 B qs
template <> struct Step256<Q5_K> {
    static constexpr bool NEED_SUM = true;
    static __device__ __forceinline__ void run(const uint8_t * Wbase, size_t rb, int, int k0, int r_base, int nrow,
                                               const int * Xs_q, const float * Xs_d, const float * Xs_s, int * Aw,
                                               float * facc, int lane) {
        const int l16 = lane & 15, kh2 = (lane >> 4) * 2;
        const int sub4 = lane & 3, r8 = lane >> 2;
        const size_t blk_off = (size_t) (k0 >> 8) * 176;
        uint32_t dm = 0, S0 = 0, S1 = 0, S2 = 0;
        const bool valid_hdr = lane < 16 && r_base + l16 < nrow;
        if (valid_hdr) {
            const uint4 hdr = *(G4 *) (Wbase + (size_t) (r_base + l16) * rb + blk_off);
            dm = hdr.x; S0 = hdr.y; S1 = hdr.z; S2 = hdr.w;
        }
        const float d = valid_hdr ? lo_h(dm) : 0.f, dmin = valid_hdr ? hi_h(dm) : 0.f;
        const uint8_t * row0 = (r_base + r8 < nrow) ? Wbase + (size_t) (r_base + r8) * rb + blk_off : nullptr;
        const uint8_t * row1 = (r_base + 8 + r8 < nrow) ? Wbase + (size_t) (r_base + 8 + r8) * rb + blk_off : nullptr;
        uint2 h0 = {0, 0}, h1 = {0, 0};
        if (row0) h0 = *(G2 *) (row0 + 16 + 8 * sub4);
        if (row1) h1 = *(G2 *) (row1 + 16 + 8 * sub4);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            uint2 q0 = {0, 0}, q1 = {0, 0};
            if (row0) q0 = *(G2 *) (row0 + 48 + 32 * p + 8 * sub4);
            if (row1) q1 = *(G2 *) (row1 + 48 + 32 * p + 8 * sub4);
            const uint32_t hb0x = h0.x >> (2 * p), hb0y = h0.y >> (2 * p);
            const uint32_t hb1x = h1.x >> (2 * p), hb1y = h1.y >> (2 * p);
            int * d0 = Aw + r8 * AW_LD;
            d0[2 * sub4 + 0] = (int) ((q0.x & 0x0f0f0f0fu) | ((hb0x & 0x01010101u) << 4));
            d0[2 * sub4 + 1] = (int) ((q0.y & 0x0f0f0f0fu) | ((hb0y & 0x01010101u) << 4));
            d0[8 + 2 * sub4 + 0] = (int) (((q0.x >> 4) & 0x0f0f0f0fu) | ((hb0x & 0x02020202u) << 3));
            d0[8 + 2 * sub4 + 1] = (int) (((q0.y >> 4) & 0x0f0f0f0fu) | ((hb0y & 0x02020202u) << 3));
            int * d1 = Aw + (8 + r8) * AW_LD;
            d1[2 * sub4 + 0] = (int) ((q1.x & 0x0f0f0f0fu) | ((hb1x & 0x01010101u) << 4));
            d1[2 * sub4 + 1] = (int) ((q1.y & 0x0f0f0f0fu) | ((hb1y & 0x01010101u) << 4));
            d1[8 + 2 * sub4 + 0] = (int) (((q1.x >> 4) & 0x0f0f0f0fu) | ((hb1x & 0x02020202u) << 3));
            d1[8 + 2 * sub4 + 1] = (int) (((q1.y >> 4) & 0x0f0f0f0fu) | ((hb1y & 0x02020202u) << 3));
            asm volatile("" ::: "memory");
            float sc0 = 0.f, sc1 = 0.f, m0 = 0.f, m1 = 0.f;
            if (valid_hdr) k4_scales(p, S0, S1, S2, sc0, sc1, m0, m1);
            const int * ap = Aw + l16 * AW_LD;
            {
                const int u = 2 * p;
                const i32x2 a0 = {ap[kh2], ap[kh2 + 1]};
                const i32x2 a1 = {ap[4 + kh2], ap[4 + kh2 + 1]};
                const int * xp = Xs_q + l16 * 64 + u * 8;
                const i32x2 b0 = {xp[kh2], xp[kh2 + 1]};
                const i32x2 b1 = {xp[4 + kh2], xp[4 + kh2 + 1]};
                i32x8 ia = {0, 0, 0, 0, 0, 0, 0, 0};
                ia = wmma_iu8<false>(a0, b0, ia);
                ia = wmma_iu8<false>(a1, b1, ia);
                accum_scales_min(facc, ia, d * sc0, dmin * m0, Xs_d[l16 * 8 + u], Xs_s[l16 * 8 + u], lane);
            }
            {
                const int u = 2 * p + 1;
                const i32x2 a0 = {ap[8 + kh2], ap[8 + kh2 + 1]};
                const i32x2 a1 = {ap[12 + kh2], ap[12 + kh2 + 1]};
                const int * xp = Xs_q + l16 * 64 + u * 8;
                const i32x2 b0 = {xp[kh2], xp[kh2 + 1]};
                const i32x2 b1 = {xp[4 + kh2], xp[4 + kh2 + 1]};
                i32x8 ia = {0, 0, 0, 0, 0, 0, 0, 0};
                ia = wmma_iu8<false>(a0, b0, ia);
                ia = wmma_iu8<false>(a1, b1, ia);
                accum_scales_min(facc, ia, d * sc1, dmin * m1, Xs_d[l16 * 8 + u], Xs_s[l16 * 8 + u], lane);
            }
        }
    }
};

// Q6_KR: ql[K/2] | qh[K/4] | sc[K/16] | d[K/256]. Coalesced 4 lanes/row!
template <> struct Step256<Q6_KR> {
    static constexpr bool NEED_SUM = false;
    static __device__ __forceinline__ void run(const uint8_t * Wbase, size_t rb, int KR, int k0, int r_base, int nrow,
                                               const int * Xs_q, const float * Xs_d, const float *, int * Aw,
                                               float * facc, int lane) {
        const int l16 = lane & 15, kh2 = (lane >> 4) * 2;
        const int sub4 = lane & 3, r8 = lane >> 2;
        const int c0 = k0 >> 6;
        const bool valid_hdr = lane < 16 && r_base + l16 < nrow;
        G8 * rh = valid_hdr ? (G8 *) (Wbase + (size_t) (r_base + l16) * rb) : nullptr;
        float d = 0.f;
        if (rh) {
            const uint32_t dw = keep(*(G32 *) (rh + (KR >> 1) + (KR >> 2) + (KR >> 4) + 4 * (c0 >> 3)));
            d = (c0 & 4) ? hi_h(dw) : lo_h(dw);
        }
        G8 * row0 = (r_base + r8 < nrow) ? (G8 *) (Wbase + (size_t) (r_base + r8) * rb) : nullptr;
        G8 * row1 = (r_base + 8 + r8 < nrow) ? (G8 *) (Wbase + (size_t) (r_base + 8 + r8) * rb) : nullptr;
#pragma unroll
        for (int dc = 0; dc < 4; ++dc) {
            const int c = c0 + dc;
            const uint32_t qh0 = row0 ? *(G32 *) (row0 + (KR >> 1) + 16 * c + 4 * sub4) : 0u;
            const uint32_t qh1 = row1 ? *(G32 *) (row1 + (KR >> 1) + 16 * c + 4 * sub4) : 0u;
            const uint32_t a0_lo = row0 ? *(G32 *) (row0 + 32 * c + 4 * sub4) : 0u;
            const uint32_t a0_hi = row0 ? *(G32 *) (row0 + 32 * c + 16 + 4 * sub4) : 0u;
            const uint32_t a1_lo = row1 ? *(G32 *) (row1 + 32 * c + 4 * sub4) : 0u;
            const uint32_t a1_hi = row1 ? *(G32 *) (row1 + 32 * c + 16 + 4 * sub4) : 0u;
            int * d0 = Aw + r8 * AW_LD;
            d0[0 + sub4]  = (int) ((a0_lo & 0x0f0f0f0fu) | __builtin_amdgcn_perm(0u, 0x1000f0e0u, qh0 & 0x03030303u));
            d0[4 + sub4]  = (int) ((a0_hi & 0x0f0f0f0fu) | __builtin_amdgcn_perm(0u, 0x1000f0e0u, (qh0 >> 2) & 0x03030303u));
            d0[8 + sub4]  = (int) (((a0_lo >> 4) & 0x0f0f0f0fu) | __builtin_amdgcn_perm(0u, 0x1000f0e0u, (qh0 >> 4) & 0x03030303u));
            d0[12 + sub4] = (int) (((a0_hi >> 4) & 0x0f0f0f0fu) | __builtin_amdgcn_perm(0u, 0x1000f0e0u, (qh0 >> 6) & 0x03030303u));
            int * d1 = Aw + (8 + r8) * AW_LD;
            d1[0 + sub4]  = (int) ((a1_lo & 0x0f0f0f0fu) | __builtin_amdgcn_perm(0u, 0x1000f0e0u, qh1 & 0x03030303u));
            d1[4 + sub4]  = (int) ((a1_hi & 0x0f0f0f0fu) | __builtin_amdgcn_perm(0u, 0x1000f0e0u, (qh1 >> 2) & 0x03030303u));
            d1[8 + sub4]  = (int) (((a1_lo >> 4) & 0x0f0f0f0fu) | __builtin_amdgcn_perm(0u, 0x1000f0e0u, (qh1 >> 4) & 0x03030303u));
            d1[12 + sub4] = (int) (((a1_hi >> 4) & 0x0f0f0f0fu) | __builtin_amdgcn_perm(0u, 0x1000f0e0u, (qh1 >> 6) & 0x03030303u));
            asm volatile("" ::: "memory");
            const uint32_t scw = rh ? keep(*(G32 *) (rh + (KR >> 1) + (KR >> 2) + 4 * c)) : 0u;
            const int * ap = Aw + l16 * AW_LD;
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const i32x2 a = {ap[4 * g + kh2], ap[4 * g + kh2 + 1]};
                const int u = dc * 2 + (g >> 1);
                const int * xp = Xs_q + l16 * 64 + u * 8 + (g & 1) * 4;
                const i32x2 b0 = {xp[kh2], xp[kh2 + 1]};
                i32x8 ia = {0, 0, 0, 0, 0, 0, 0, 0};
                ia = wmma_iu8<true>(a, b0, ia);
                const float dw = rh ? d * (float) (int8_t) ((scw >> (8 * g)) & 0xff) : 0.f;
                accum_scales(facc, ia, dw, Xs_d[l16 * 8 + u], lane);
            }
        }
    }
};

// HQ3: 104 B / 256 vals = 8 B hdr + 8 x 12 B packed 3-bit sub-blocks.
// Coalesced: 2 lanes/row load 12 B each (= 24 B = 2 sub-blocks = 64 vals!), 16 rows in ONE shot!
template <> struct Step256<HQ3> {
    static constexpr bool NEED_SUM = false;
    static __device__ __forceinline__ void run(const uint8_t * Wbase, size_t rb, int, int k0, int r_base, int nrow,
                                               const int * Xs_q, const float * Xs_d, const float *, int * Aw,
                                               float * facc, int lane) {
        const int l16 = lane & 15, kh2 = (lane >> 4) * 2;
        const int sub2 = lane & 1, r16 = lane >> 1;   // 2 lanes/row, all 16 rows in parallel!
        const size_t blk_off = (size_t) (k0 >> 8) * 104;
        uint32_t dsh = 0, sl = 0;
        const bool valid_hdr = lane < 16 && r_base + l16 < nrow;
        if (valid_hdr) {
            const uint2 hdr = *(G2 *) (Wbase + (size_t) (r_base + l16) * rb + blk_off);
            dsh = hdr.x; sl = hdr.y;
        }
        const float d = valid_hdr ? lo_h(dsh) : 0.f;
        const uint32_t sh = dsh >> 16;
        G8 * row = (r_base + r16 < nrow) ? (G8 *) (Wbase + (size_t) (r_base + r16) * rb + blk_off + 8) : nullptr;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            int w8[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            if (row) {
                G32 * qp = (G32 *) (row + 24 * p + 12 * sub2);
                hq3_unpack32(qp[0], qp[1], qp[2], w8);
            }
            int * dst = Aw + r16 * AW_LD + 8 * sub2;
#pragma unroll
            for (int i = 0; i < 8; ++i) dst[i] = w8[i];
            asm volatile("" ::: "memory");
            const int * ap = Aw + l16 * AW_LD;
            {
                const int u = 2 * p;
                const i32x2 a0 = {ap[kh2], ap[kh2 + 1]};
                const i32x2 a1 = {ap[4 + kh2], ap[4 + kh2 + 1]};
                const int * xp = Xs_q + l16 * 64 + u * 8;
                const i32x2 b0 = {xp[kh2], xp[kh2 + 1]};
                const i32x2 b1 = {xp[4 + kh2], xp[4 + kh2 + 1]};
                i32x8 ia = {0, 0, 0, 0, 0, 0, 0, 0};
                ia = wmma_iu8<true>(a0, b0, ia);
                ia = wmma_iu8<true>(a1, b1, ia);
                const uint32_t ls = ((sl >> (4 * u)) & 0xfu) | (((sh >> (2 * u)) & 3u) << 4);
                accum_scales(facc, ia, valid_hdr ? d * (float) ls : 0.f, Xs_d[l16 * 8 + u], lane);
            }
            {
                const int u = 2 * p + 1;
                const i32x2 a0 = {ap[8 + kh2], ap[8 + kh2 + 1]};
                const i32x2 a1 = {ap[12 + kh2], ap[12 + kh2 + 1]};
                const int * xp = Xs_q + l16 * 64 + u * 8;
                const i32x2 b0 = {xp[kh2], xp[kh2 + 1]};
                const i32x2 b1 = {xp[4 + kh2], xp[4 + kh2 + 1]};
                i32x8 ia = {0, 0, 0, 0, 0, 0, 0, 0};
                ia = wmma_iu8<true>(a0, b0, ia);
                ia = wmma_iu8<true>(a1, b1, ia);
                const uint32_t ls = ((sl >> (4 * u)) & 0xfu) | (((sh >> (2 * u)) & 3u) << 4);
                accum_scales(facc, ia, valid_hdr ? d * (float) ls : 0.f, Xs_d[l16 * 8 + u], lane);
            }
        }
    }
};

// IQ4_XS: 136 B / 256 vals = 8 B hdr + 8 x 16 B sub-blocks (4 x 32 B chunks).
// Coalesced: 4 lanes/row x uint2 (8 B) = 32 B contiguous per row!
template <> struct Step256<IQ4_XS> {
    static constexpr bool NEED_SUM = false;
    static __device__ __forceinline__ void run(const uint8_t * Wbase, size_t rb, int, int k0, int r_base, int nrow,
                                               const int * Xs_q, const float * Xs_d, const float *, int * Aw,
                                               float * facc, int lane) {
        const int l16 = lane & 15, kh2 = (lane >> 4) * 2;
        const int sub4 = lane & 3, r8 = lane >> 2;
        const size_t blk_off = (size_t) (k0 >> 8) * 136;
        uint32_t dsh = 0, sl = 0;
        const bool valid_hdr = lane < 16 && r_base + l16 < nrow;
        if (valid_hdr) {
            const uint2 hdr = *(G2 *) (Wbase + (size_t) (r_base + l16) * rb + blk_off);
            dsh = hdr.x; sl = hdr.y;
        }
        const float d = valid_hdr ? lo_h(dsh) : 0.f;
        const uint32_t sh = dsh >> 16;
        G8 * row0 = (r_base + r8 < nrow) ? (G8 *) (Wbase + (size_t) (r_base + r8) * rb + blk_off + 8) : nullptr;
        G8 * row1 = (r_base + 8 + r8 < nrow) ? (G8 *) (Wbase + (size_t) (r_base + 8 + r8) * rb + blk_off + 8) : nullptr;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            // sub4 0..1 -> sub-block 2*p (bytes 0..15), sub4 2..3 -> sub-block 2*p+1 (bytes 16..31)
            const int half = sub4 >> 1, off2 = (sub4 & 1) * 2;
            uint2 q0 = {0, 0}, q1 = {0, 0};
            if (row0) q0 = *(G2 *) (row0 + 32 * p + 8 * sub4);
            if (row1) q1 = *(G2 *) (row1 + 32 * p + 8 * sub4);
            int lo0, hi0, lo1, hi1;
            iq4_lut8(q0.x, lo0, hi0); iq4_lut8(q0.y, lo1, hi1);
            int * d0 = Aw + r8 * AW_LD + 8 * half;
            d0[off2] = lo0; d0[off2 + 1] = lo1; d0[4 + off2] = hi0; d0[4 + off2 + 1] = hi1;
            iq4_lut8(q1.x, lo0, hi0); iq4_lut8(q1.y, lo1, hi1);
            int * d1 = Aw + (8 + r8) * AW_LD + 8 * half;
            d1[off2] = lo0; d1[off2 + 1] = lo1; d1[4 + off2] = hi0; d1[4 + off2 + 1] = hi1;
            asm volatile("" ::: "memory");
            const int * ap = Aw + l16 * AW_LD;
            {
                const int u = 2 * p;
                const i32x2 a0 = {ap[kh2], ap[kh2 + 1]};
                const i32x2 a1 = {ap[4 + kh2], ap[4 + kh2 + 1]};
                const int * xp = Xs_q + l16 * 64 + u * 8;
                const i32x2 b0 = {xp[kh2], xp[kh2 + 1]};
                const i32x2 b1 = {xp[4 + kh2], xp[4 + kh2 + 1]};
                i32x8 ia = {0, 0, 0, 0, 0, 0, 0, 0};
                ia = wmma_iu8<true>(a0, b0, ia);
                ia = wmma_iu8<true>(a1, b1, ia);
                const int ls = (int) (((sl >> (4 * u)) & 0xfu) | (((sh >> (2 * u)) & 3u) << 4)) - 32;
                accum_scales(facc, ia, valid_hdr ? d * (float) ls : 0.f, Xs_d[l16 * 8 + u], lane);
            }
            {
                const int u = 2 * p + 1;
                const i32x2 a0 = {ap[8 + kh2], ap[8 + kh2 + 1]};
                const i32x2 a1 = {ap[12 + kh2], ap[12 + kh2 + 1]};
                const int * xp = Xs_q + l16 * 64 + u * 8;
                const i32x2 b0 = {xp[kh2], xp[kh2 + 1]};
                const i32x2 b1 = {xp[4 + kh2], xp[4 + kh2 + 1]};
                i32x8 ia = {0, 0, 0, 0, 0, 0, 0, 0};
                ia = wmma_iu8<true>(a0, b0, ia);
                ia = wmma_iu8<true>(a1, b1, ia);
                const int ls = (int) (((sl >> (4 * u)) & 0xfu) | (((sh >> (2 * u)) & 3u) << 4)) - 32;
                accum_scales(facc, ia, valid_hdr ? d * (float) ls : 0.f, Xs_d[l16 * 8 + u], lane);
            }
        }
    }
};

// Load pre-quantized XQ32 for 16 tokens x 256 K-values into LDS (128 threads, 4 waves).
template <bool NeedSum, class XRowIdx>
__device__ __forceinline__ void load_xq256_128(int ntok, int u0, int nb, XRowIdx && xrow_idx, const XQ32 * __restrict__ Xq,
                                               int * Xs_q, float * Xs_d, float * Xs_s) {
    const int tid = threadIdx.x;
    for (int i = tid; i < 16 * 64; i += 128) {
        const int sub = i & 7, blk = i >> 3, t = blk >> 3, u = blk & 7;
        if (t < ntok) {
            const XQ32 * p = Xq + (size_t) xrow_idx(t) * nb + u0 + u;
            Xs_q[i] = p->q[sub];
            if (sub == 0) {
                Xs_d[t * 8 + u] = p->d;
                if constexpr (NeedSum) Xs_s[t * 8 + u] = p->s;
            }
        } else {
            Xs_q[i] = 0;
            if (sub == 0) {
                Xs_d[t * 8 + u] = 0.f;
                if constexpr (NeedSum) Xs_s[t * 8 + u] = 0.f;
            }
        }
    }
}

// Coalesced int8 WMMA dense GEMM: 64 rows x 16 tokens per block (4 waves = 128 threads, ~9.5 KiB LDS, reads pre-quantized Xq).
template <int T>
__global__ __launch_bounds__(128) void gemm_q8_k(const uint8_t * __restrict__ W, size_t rb, int K, int rows,
                                                 const XQ32 * __restrict__ Xq, float * __restrict__ Y, int ldy,
                                                 int n, float alpha, float beta, float * __restrict__ part) {
    __shared__ __attribute__((aligned(16))) int Xs_q[16 * 64];
    __shared__ float Xs_d[16 * 8];
    __shared__ float Xs_s[Step256<T>::NEED_SUM ? 16 * 8 : 1];
    __shared__ __attribute__((aligned(16))) int Aw[4 * 16 * AW_LD];
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, l16 = lane & 15, kh8 = (lane >> 4) * 8;
    const int r0 = blockIdx.x * 64, t0 = blockIdx.y * 16;
    const int nrow = min(64, rows - r0), ntok = min(16, n - t0);
    const int kc = K / gridDim.z, kb = blockIdx.z * kc, nb = K >> 5;
    const uint8_t * Wblk = W + (size_t) r0 * rb;
    int * my_aw = Aw + w * 16 * AW_LD;
    float facc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int k0 = kb; k0 < kb + kc; k0 += 256) {
        load_xq256_128<Step256<T>::NEED_SUM>(ntok, k0 >> 5, nb, [&](int t) { return t0 + t; }, Xq, Xs_q, Xs_d, Xs_s);
        __syncthreads();
        Step256<T>::run(Wblk, rb, K, k0, w * 16, nrow, Xs_q, Xs_d, Xs_s, my_aw, facc, lane);
        __syncthreads();
    }
    const bool split = gridDim.z > 1;
    float * pz = part + (size_t) blockIdx.z * n * rows;
    const int t = l16;
    if (t < ntok) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = w * 16 + kh8 + i;
            if (r < nrow) {
                if (split) pz[(size_t) (t0 + t) * rows + r0 + r] = facc[i];
                else {
                    float * y = Y + (size_t) (t0 + t) * ldy + r0 + r;
                    *y = beta != 0.f ? alpha * facc[i] + beta * *y : alpha * facc[i];
                }
            }
        }
    }
}

// Direct coalesced dot4 dense GEMM reading pre-quantized XQ32: C lanes/row, zero LDS, zero barriers, zero split-K!
// TN is compile-time (8 or 16) with #pragma unroll so acc[TN] stays 100% in VGPRs (no scratch spills!).
template <int T, int C, int TN>
__global__ __launch_bounds__(128) void gemm_dot4_xq_k(const uint8_t * __restrict__ W, size_t rb, int K, int rows,
                                                      const XQ32 * __restrict__ Xq, float * __restrict__ Y, int ldy,
                                                      int n, float alpha, float beta) {
    constexpr int RPW = 32 / C;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int sub = lane & (C - 1), grp = lane / C;
    const int r = (blockIdx.x * 4 + w) * RPW + grp;
    const int t0 = blockIdx.y * TN;
    if (r >= rows) return;
    const int ntok = min(TN, n - t0);
    const int nch = K >> 6, nb = K >> 5;
    const uint8_t * wr = W + (size_t) r * rb;
    float acc[TN];
#pragma unroll
    for (int t = 0; t < TN; ++t) acc[t] = 0.f;

    for (int c = sub; c < nch; c += C) {
        WC wc; D8<T>::ld(wr, K, c, wc);
#pragma unroll
        for (int t = 0; t < TN; ++t) {
            if (t < ntok) {
                const XQ32 * p0 = Xq + (size_t) (t0 + t) * nb + 2 * c;
                const XQ32 * p1 = p0 + 1;
                XQ x;
#pragma unroll
                for (int i = 0; i < 8; ++i) { x.q[i] = p0->q[i]; x.q[8 + i] = p1->q[i]; }
                x.d0 = p0->d; x.s0 = p0->s; x.d1 = p1->d; x.s1 = p1->s;
                acc[t] += D8<T>::dot(wc, x);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < TN; ++t) {
        if (t < ntok) {
            const float v = dsum<C>(acc[t]);
            if (sub == 0) {
                float * y = Y + (size_t) (t0 + t) * ldy + r;
                *y = beta != 0.f ? alpha * v + beta * *y : alpha * v;
            }
        }
    }
}

// Direct coalesced dot4 dense GEMM with LDS X-staging (1 launch total, zero quant_x32_k overhead, zero scratch spills!):
// 128 threads (4 waves), C = 4 lanes per row (4 x 64 = 256 K-values = 1 super-block!), 32 rows per block.
// TN is compile-time (8 or 16) so acc[TN] stays 100% in VGPRs with #pragma unroll.
template <int T, int TN>
__global__ __launch_bounds__(128) void gemm_dot4_lds_k(const uint8_t * __restrict__ W, size_t rb, int K, int rows,
                                                       const float * __restrict__ X, int ldx, float * __restrict__ Y, int ldy,
                                                       int n, float alpha, float beta, float * __restrict__ part) {
    __shared__ __attribute__((aligned(16))) int Xs_q[TN * 64];
    __shared__ float Xs_d[TN * 8];
    __shared__ float Xs_s[TN * 8];
    const int tid = threadIdx.x, sub = tid & 3, r_in_b = tid >> 2;   // 32 rows/block, 4 lanes/row
    const int r0 = blockIdx.x * 32, t0 = blockIdx.y * TN;
    const int r = r0 + r_in_b, ntok = min(TN, n - t0);
    const int kc = K / gridDim.z, kb = blockIdx.z * kc;
    const uint8_t * wr = r < rows ? W + (size_t) r * rb : nullptr;
    float acc[TN];
#pragma unroll
    for (int t = 0; t < TN; ++t) acc[t] = 0.f;

    for (int k0 = kb; k0 < kb + kc; k0 += 256) {
        // 128 threads stage ntok x 256 floats -> per-32 int8 + scale + sum in LDS (8 threads per 32-elem sub-block)
        for (int i = tid; i < ntok * 64; i += 128) {
            const int s8 = i & 7, blk = i >> 3, t = blk >> 3, u = blk & 7;
            const float4 f = ((const float4 *) (X + (size_t) (t0 + t) * ldx + k0 + 32 * u))[s8];
            const float am = dmax<8>(fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w))));
            const float sm = dsum<8>((f.x + f.y) + (f.z + f.w));
            const float id = am > 0.f ? 127.0f / am : 0.f;
            Xs_q[t * 64 + u * 8 + s8] = pack4(f.x * id, f.y * id, f.z * id, f.w * id);
            if (s8 == 0) { Xs_d[t * 8 + u] = am * (1.0f / 127.0f); Xs_s[t * 8 + u] = sm; }
        }
        __syncthreads();
        if (wr) {
            WC wc; D8<T>::ld(wr, K, (k0 >> 6) + sub, wc);
            const int u0 = 2 * sub;
#pragma unroll
            for (int t = 0; t < TN; ++t) {
                if (t < ntok) {
                    XQ x;
                    const int * qp = Xs_q + t * 64 + u0 * 8;
#pragma unroll
                    for (int i = 0; i < 16; ++i) x.q[i] = qp[i];
                    x.d0 = Xs_d[t * 8 + u0]; x.d1 = Xs_d[t * 8 + u0 + 1];
                    x.s0 = Xs_s[t * 8 + u0]; x.s1 = Xs_s[t * 8 + u0 + 1];
                    acc[t] += D8<T>::dot(wc, x);
                }
            }
        }
        __syncthreads();
    }
    if (wr) {
        const bool split = gridDim.z > 1;
        float * pz = part + (size_t) blockIdx.z * n * rows;
#pragma unroll
        for (int t = 0; t < TN; ++t) {
            if (t < ntok) {
                const float v = dsum<4>(acc[t]);
                if (sub == 0) {
                    if (split) pz[(size_t) (t0 + t) * rows + r] = v;
                    else {
                        float * y = Y + (size_t) (t0 + t) * ldy + r;
                        *y = beta != 0.f ? alpha * v + beta * *y : alpha * v;
                    }
                }
            }
        }
    }
}

// Hybrid dot4 / coalesced int8-WMMA MoE GEMM: 64 rows per block (128 threads = 4 waves).
template <int T>
__global__ __launch_bounds__(128) void gemm_moe_q8_k(const uint8_t * const * __restrict__ ta, const uint8_t * const * __restrict__ tb,
                                                     size_t rb, int K, int rows, const int * __restrict__ off, const int * __restrict__ list,
                                                     const XQ32 * __restrict__ Xq, int xdiv, float * __restrict__ Y, int ldy) {
    const int e = blockIdx.y;
    const int beg = off[e], cnt = off[e + 1] - beg;
    if (cnt == 0) return;
    int R0 = blockIdx.x * 64, yoff = 0;
    const uint8_t * base;
    if (R0 >= rows) { if (!tb) return; base = tb[e]; R0 -= rows; yoff = rows; } else base = ta[e];
    const int nrow = min(64, rows - R0);
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int nb = K >> 5;

    if (cnt <= 4) {
        const int sub = lane & 7, r_in_w = lane >> 3;
        int ents[4], xrows[4];
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            ents[t] = t < cnt ? list[beg + t] : 0;
            xrows[t] = ents[t] / xdiv;
        }
        const int nch = K >> 6;
        if (nch == 8) {
            XQ x[4];
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                if (t < cnt) {
                    const XQ32 * p0 = Xq + (size_t) xrows[t] * nb + 2 * sub;
                    const XQ32 * p1 = p0 + 1;
#pragma unroll
                    for (int i = 0; i < 8; ++i) { x[t].q[i] = p0->q[i]; x[t].q[8 + i] = p1->q[i]; }
                    x[t].d0 = p0->d; x[t].s0 = p0->s; x[t].d1 = p1->d; x[t].s1 = p1->s;
                }
            }
#pragma unroll
            for (int rp = 0; rp < 4; ++rp) {
                const int r = rp * 16 + w * 4 + r_in_w;
                if (r >= nrow) continue;
                const uint8_t * wr = base + (size_t) (R0 + r) * rb;
                WC wc; D8<T>::ld(wr, K, sub, wc);
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    if (t < cnt) {
                        const float v = dsum<8>(D8<T>::dot(wc, x[t]));
                        if (sub == 0) Y[(size_t) ents[t] * ldy + yoff + R0 + r] = v;
                    }
                }
            }
        } else {
            for (int rp = 0; rp < 4; ++rp) {
                const int r = rp * 16 + w * 4 + r_in_w;
                if (r >= nrow) continue;
                const uint8_t * wr = base + (size_t) (R0 + r) * rb;
                float acc[4] = {0.f, 0.f, 0.f, 0.f};
                for (int c = sub; c < nch; c += 8) {
                    WC wc; D8<T>::ld(wr, K, c, wc);
#pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        if (t < cnt) {
                            XQ x;
                            const XQ32 * p0 = Xq + (size_t) xrows[t] * nb + 2 * c;
                            const XQ32 * p1 = p0 + 1;
#pragma unroll
                            for (int i = 0; i < 8; ++i) { x.q[i] = p0->q[i]; x.q[8 + i] = p1->q[i]; }
                            x.d0 = p0->d; x.s0 = p0->s; x.d1 = p1->d; x.s1 = p1->s;
                            acc[t] += D8<T>::dot(wc, x);
                        }
                    }
                }
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    if (t < cnt) {
                        const float v = dsum<8>(acc[t]);
                        if (sub == 0) Y[(size_t) ents[t] * ldy + yoff + R0 + r] = v;
                    }
                }
            }
        }
        return;
    }

    __shared__ __attribute__((aligned(16))) int Xs_q[16 * 64];
    __shared__ float Xs_d[16 * 8];
    __shared__ float Xs_s[Step256<T>::NEED_SUM ? 16 * 8 : 1];
    __shared__ __attribute__((aligned(16))) int Aw[4 * 16 * AW_LD];
    const int l16 = lane & 15, kh8 = (lane >> 4) * 8;
    const uint8_t * Wblk = base + (size_t) R0 * rb;
    int * my_aw = Aw + w * 16 * AW_LD;
    for (int tt = 0; tt < cnt; tt += 16) {
        const int ntok = min(16, cnt - tt);
        const int * li = list + beg + tt;
        float facc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int k0 = 0; k0 < K; k0 += 256) {
            load_xq256_128<Step256<T>::NEED_SUM>(ntok, k0 >> 5, nb, [&](int t) { return li[t] / xdiv; }, Xq, Xs_q, Xs_d, Xs_s);
            __syncthreads();
            Step256<T>::run(Wblk, rb, K, k0, w * 16, nrow, Xs_q, Xs_d, Xs_s, my_aw, facc, lane);
            __syncthreads();
        }
        const int t = l16;
        if (t < ntok) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = w * 16 + kh8 + i;
                if (r < nrow) Y[(size_t) li[t] * ldy + yoff + R0 + r] = facc[i];
            }
        }
    }
}

}  // namespace wq8
}  // namespace bk
