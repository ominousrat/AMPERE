// Gated-delta-net recurrence for long prompt batches: gdn_rec_cs_k's arithmetic (batch.hip) with a third of its instructions per token.
//   gdn_prep_k   per token and head what all of the head's waves recomputed: 1 / |k|, 1 / |q|, the update gate and the state decay
//   gdn_rec_la_k a wave owns CPW of the state's 128 columns: the column sums share one butterfly (same order of additions as wsum), and the
//                next token but one is loaded as soon as a token is done, so no token waits for memory
// Ordinary launches without barriers; loops bounded by n.
#pragma once
#include "q8.hpp"

namespace pgdn {
using namespace k;
constexpr int DK = 128;

// V sums over the wave's 32 lanes in wsum's order (16, 8, 4, 2, 1): afterwards v[0] of lanes 32 / V * i .. is the sum of value i
template <int V, int M = 16> __device__ __forceinline__ void fly(float * v) {
    if constexpr (V > 1) { xp_step<M, V>(v); fly<V / 2, M / 2>(v); }
    else { v[0] += xsh<M>(v[0]); if constexpr (M > 1) fly<1, M / 2>(v); }
}

// one wave = token t, key head kh; writes rec[t * nv + h] = {1 / |k|, 1 / |q|, update gate, decay} for the value heads h = kh, kh + nk, ..
__global__ __launch_bounds__(256) void gdn_prep_k(const float * __restrict__ conv, int nch, const float * __restrict__ big, int ldb,
                                                         const float * __restrict__ dt, const float * __restrict__ ssm_a, float4 * __restrict__ rec, int nk, int nv,
                                                         float eps, int n) {
    const int lane = threadIdx.x & 31, i = blockIdx.x * 8 + (threadIdx.x >> 5), t = i / nk, kh = i % nk;
    if (t >= n) return;
    const float * cr = conv + (size_t) t * nch;
    const float4 q = ((const float4 *) (cr + kh * DK))[lane], kk = ((const float4 *) (cr + nk * DK + kh * DK))[lane];
    const float qn = rsqrtf(wsum<32>(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w) + eps);
    const float kn = rsqrtf(wsum<32>(kk.x * kk.x + kk.y * kk.y + kk.z * kk.z + kk.w * kk.w) + eps);
    const int h = kh + lane * nk;
    if (h >= nv) return;
    const float * ba = big + (size_t) t * ldb + nch + nv * DK;
    float a = ba[nv + h] + dt[h];
    a = a > 20.0f ? a : log1pf(__expf(a));
    rec[(size_t) t * nv + h] = make_float4(kn, qn, sigm(ba[h]), __expf(a * ssm_a[h]));
}

template <int CPW>
__global__ __launch_bounds__(256) void gdn_rec_la_k(const float * __restrict__ conv, int nch, const float4 * __restrict__ rec, const float * __restrict__ sin,
                                                    float * __restrict__ sout, float * __restrict__ out, int nk, int nv, int n) {
    static_assert(CPW == 4 || CPW == 8, "columns per wave");
    constexpr int VL = 32 / CPW;                                      // after the butterfly column c's sum is in lanes VL c .. + VL - 1
    const int h = blockIdx.x, kh = h % nk, lane = threadIdx.x & 31, w = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    const int c0 = blockIdx.y * 8 * CPW + w * CPW;
    const float4 * sp = (const float4 *) (sin + (size_t) h * DK * DK) + lane;
    float4 S[CPW];
#pragma unroll
    for (int c = 0; c < CPW; ++c) S[c] = sp[(size_t) (c0 + c) * (DK / 4)];
    const float hs = rsqrtf((float) DK);
    struct Tok { float4 q, k, r; float4 v[CPW / 4]; };
    auto load = [&](int t, Tok & x) {
        const float * cr = conv + (size_t) t * nch;
        x.q = ((GF4 *) (cr + kh * DK))[lane]; x.k = ((GF4 *) (cr + nk * DK + kh * DK))[lane];
        x.r = *(GF4 *) (rec + (size_t) t * nv + h);
#pragma unroll
        for (int i = 0; i < CPW / 4; ++i) x.v[i] = ((GF4 *) (cr + 2 * nk * DK + h * DK + c0))[i];
    };
    auto step = [&](int t, const Tok & x) {
        const float4 kk = x.k, q = x.q; const float kn = x.r.x, qn = x.r.y, beta = x.r.z, decay = x.r.w;
        float s[CPW];
#pragma unroll
        for (int c = 0; c < CPW; ++c) {
            S[c].x *= decay; S[c].y *= decay; S[c].z *= decay; S[c].w *= decay;
            s[c] = S[c].x * kk.x + S[c].y * kk.y + S[c].z * kk.z + S[c].w * kk.w;
        }
        fly<CPW>(s);
#pragma unroll
        for (int c = 0; c < CPW; ++c) {
            const float4 & v4 = x.v[c / 4]; const float vr = c % 4 == 0 ? v4.x : c % 4 == 1 ? v4.y : c % 4 == 2 ? v4.z : v4.w;
            const float sk = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(s[0]), c * VL)) * kn;
            const float dl = (vr - sk) * beta * kn;
            S[c].x += kk.x * dl; S[c].y += kk.y * dl; S[c].z += kk.z * dl; S[c].w += kk.w * dl;
        }
#pragma unroll
        for (int c = 0; c < CPW; ++c) s[c] = S[c].x * q.x + S[c].y * q.y + S[c].z * q.z + S[c].w * q.w;
        fly<CPW>(s);
        if (lane % VL == 0) out[(size_t) t * nv * DK + h * DK + c0 + lane / VL] = s[0] * qn * hs;
    };
    Tok a, b;
    load(0, a); load(min(1, n - 1), b);
    int t = 0;
    for (; t + 1 < n; t += 2) {                                       // two register sets, reloaded right after their last use
        step(t, a); load(min(t + 2, n - 1), a);
        step(t + 1, b); load(min(t + 3, n - 1), b);
    }
    if (t < n) step(t, a);
    float4 * dp = (float4 *) (sout + (size_t) h * DK * DK) + lane;
#pragma unroll
    for (int c = 0; c < CPW; ++c) dp[(size_t) (c0 + c) * (DK / 4)] = S[c];
}

}  // namespace pgdn
