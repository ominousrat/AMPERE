// Prompt attention on the RDNA4 matrix cores (v_wmma_f32_16x16x16_f16), an ordinary launch: bounded loops, no waiting on other blocks.
// One block (8 waves) = one kv head and TOK = 16 prompt tokens over the cache positions 0 .. pos0 + t: 128 query rows, 16 per wave
// (2 tokens x G = 8 query heads). Per step of P = 32 positions:
//   stage    every wave decodes 4 K rows and 4 V rows to f16 in LDS, K as [position][dim], V as [dim][position]
//   K Q^T    A = K rows, B = the wave's query rows: the scores come out as the A fragment (query row in the lane, positions in the vector)
//            that P V wants, so softmax and P V stay in the wave's registers: no partial sums in LDS, two barriers per step
//   softmax  running maximum and sum per row; the accumulated output is rescaled only when a row's maximum rises
//   P V      16 column tiles, f32 accumulation
// then output = P V / sum * sigmoid(gate), as attn_g_k. q, K, V and P enter the products as f16 like in mattn.hpp.
#pragma once
#include "kv.hpp"
#include <cfloat>

namespace pattn {
using namespace k;

#ifdef __HIP_DEVICE_COMPILE__
#define AE_WAVES(n) __attribute__((amdgpu_waves_per_eu(n)))   // at least n waves per SIMD: at most 1536 / n registers each
#else
#define AE_WAVES(n)
#endif

constexpr int HD = 256, G = 8, U = 16, PT = 2, P = PT * U, TOK = 16;
typedef _Float16 h2 __attribute__((ext_vector_type(2)));
typedef _Float16 h4 __attribute__((ext_vector_type(4)));
typedef _Float16 h8 __attribute__((ext_vector_type(8)));
typedef float f8 __attribute__((ext_vector_type(8)));

struct Lds {   // 36.5 KiB: three blocks per WGP; the padding spreads neighbouring rows over the LDS banks
    alignas(16) _Float16 k[P][HD + 8];
    alignas(16) _Float16 v[HD][P + 8];
};

__device__ __forceinline__ h2 as_h2(uint32_t v) { union { uint32_t u; h2 h; } x; x.u = v; return x.h; }
// two unsigned bytes of x (picked by sel, the odd selector bytes take the constant) as exact halves: 0x6400 | b is 1024 + b
__device__ __forceinline__ h2 two_bytes(uint32_t x, uint32_t sel, float bias) {
    return as_h2(__builtin_amdgcn_perm(0x64646464u, x, sel)) - (h2) {(_Float16) (1024.f + bias), (_Float16) (1024.f + bias)};
}
__device__ __forceinline__ _Float16 kv_scale(const KVR & r, int lane) { const h2 d = as_h2(r.s); return lane & 4 ? d.y : d.x; }

// values [8 lane, 8 lane + 8) of a row; the products are rounded once, as (f16) (d * q) in f32
template <int T> __device__ __forceinline__ h8 dec_row(const KVR & r, int lane) {
    h8 o;
    if constexpr (T == KV_Q8) {
        const _Float16 d = kv_scale(r, lane); const h2 dd = {d, d};
        const uint32_t a = r.a ^ 0x80808080u, b = r.b ^ 0x80808080u;
        o.s01 = two_bytes(a, 0x04010400u, 128.f) * dd; o.s23 = two_bytes(a, 0x04030402u, 128.f) * dd;
        o.s45 = two_bytes(b, 0x04010400u, 128.f) * dd; o.s67 = two_bytes(b, 0x04030402u, 128.f) * dd;
    } else if constexpr (T == KV_Q4) {
        const _Float16 d = kv_scale(r, lane); const h2 dd = {d, d};
        const uint32_t e = r.a & 0x0f0f0f0fu, h = (r.a >> 4) & 0x0f0f0f0fu;
        const h2 e0 = two_bytes(e, 0x04010400u, 8.f) * dd, e1 = two_bytes(e, 0x04030402u, 8.f) * dd;
        const h2 o0 = two_bytes(h, 0x04010400u, 8.f) * dd, o1 = two_bytes(h, 0x04030402u, 8.f) * dd;
        o = (h8) {e0.x, o0.x, e0.y, o0.y, e1.x, o1.x, e1.y, o1.y};
    } else { o.s01 = as_h2(r.a); o.s23 = as_h2(r.b); o.s45 = as_h2(r.c); o.s67 = as_h2(r.d); }
    return o;
}
// the same 8 values of four rows, transposed: put(i, {row 0, row 1, row 2, row 3})
template <int T, class PUT> __device__ __forceinline__ void dec_col(const KVR (&r)[4], int lane, PUT && put) {
    if constexpr (T == KV_Q4) {
        const h2 d01 = {kv_scale(r[0], lane), kv_scale(r[1], lane)}, d23 = {kv_scale(r[2], lane), kv_scale(r[3], lane)};
        const h2 bias = {(_Float16) 1032.f, (_Float16) 1032.f};
        uint32_t e[4], o[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) { e[j] = r[j].a & 0x0f0f0f0fu; o[j] = (r[j].a >> 4) & 0x0f0f0f0fu; }
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const uint32_t sel = 0x0c000c00u | (uint32_t) b | (uint32_t) (4 + b) << 16;   // byte b of two rows, zero-extended
            h4 x, y;
            x.xy = (as_h2(__builtin_amdgcn_perm(e[1], e[0], sel) | 0x64006400u) - bias) * d01;
            x.zw = (as_h2(__builtin_amdgcn_perm(e[3], e[2], sel) | 0x64006400u) - bias) * d23;
            y.xy = (as_h2(__builtin_amdgcn_perm(o[1], o[0], sel) | 0x64006400u) - bias) * d01;
            y.zw = (as_h2(__builtin_amdgcn_perm(o[3], o[2], sel) | 0x64006400u) - bias) * d23;
            put(2 * b, x); put(2 * b + 1, y);
        }
    } else {
        h8 v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = dec_row<T>(r[j], lane);
#pragma unroll
        for (int i = 0; i < 8; ++i) put(i, (h4) {v[0][i], v[1][i], v[2][i], v[3][i]});
    }
}
// v holds one value per matrix row (row = lane % 16); every lane gets the values of rows 8 (lane / 16) .. + 7
__device__ __forceinline__ f8 rows8(float v, int lane) {
    f8 o; const int x = __float_as_int(v); const bool up = lane & 16;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float a = __int_as_float(__builtin_amdgcn_readlane(x, i)), b = __int_as_float(__builtin_amdgcn_readlane(x, 8 + i));
        o[i] = up ? b : a;
    }
    return o;
}

template <int TK, int TV>
__global__ __launch_bounds__(256) AE_WAVES(6) void pattn_k(const float * __restrict__ q, const uint8_t * __restrict__ kc, const uint8_t * __restrict__ vc,
                                               const float * __restrict__ qkv, int ld, float * __restrict__ out, int pos0, int n, int nh, int nkv) {
    __shared__ Lds S;
    const int tid = threadIdx.x, lane = tid & 31, l16 = lane & 15, kh8 = (lane >> 4) * 8;
    const int w = __builtin_amdgcn_readfirstlane(tid >> 5);         // known uniform: row addresses and branches stay scalar
    const int gg = blockIdx.x, tg = gridDim.y - 1 - blockIdx.y;     // the longest blocks start first
    const int t0 = tg * TOK + 2 * w;                                // matrix row r: token t0 + r / 8, query head gg * G + r % 8
    const int pend = pos0 + min(n, tg * TOK + TOK);                 // positions any of the block's tokens sees
    const bool act = t0 < n;                                        // wave-uniform
    const int rt = t0 + (l16 >> 3), lim = pos0 + rt;                // this lane's row: its token and the last position it sees
    const unsigned kb = kv_row_bytes(TK), vb = kv_row_bytes(TV);
    h8 qb[HD / U];
    {
        const bool ok = rt < n;                                     // rows past the prompt: zero queries, never written
        const float scale = ok ? 1.4426950408889634f / 16.f : 0.f;  // log2(e) / sqrt(HD): the weights are exp2(score)
        const float * qp = q + ((size_t) (ok ? rt : 0) * nh + gg * G + (l16 & 7)) * HD + kh8;
#pragma unroll
        for (int s = 0; s < HD / U; ++s)
#pragma unroll
            for (int i = 0; i < 8; ++i) qb[s][i] = (_Float16) (qp[U * s + i] * scale);
    }
    f8 o[HD / U];
#pragma unroll
    for (int c = 0; c < HD / U; ++c) o[c] = (f8) {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float m = -FLT_MAX, l = 0.f;
    for (int p = 0; p < pend; p += P) {
        {
            KVR rk[4], rv[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const size_t row = (size_t) min(p + 4 * w + j, pend - 1) * nkv + gg;
                rk[j] = kv_ld<TK>(kc + row * kb, lane); rv[j] = kv_ld<TV>(vc + row * vb, lane);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) *(h8 *) &S.k[4 * w + j][8 * lane] = dec_row<TK>(rk[j], lane);
            dec_col<TV>(rv, lane, [&](int i, h4 x) { *(h4 *) &S.v[8 * lane + i][4 * w] = x; });
        }
        __syncthreads();
        if (act) {
            f8 s[PT];
#pragma unroll
            for (int u = 0; u < PT; ++u) s[u] = (f8) {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int d = 0; d < HD / U; ++d)        // two independent chains, so the LDS loads overlap
#pragma unroll
                for (int u = 0; u < PT; ++u)
                    s[u] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(*(const h8 *) &S.k[u * U + l16][d * U + kh8], qb[d], s[u]);
            if (p + P - 1 > pos0 + t0) {   // wave-uniform: the step reaches past the wave's first token
                const int room = lim - p - kh8;
#pragma unroll
                for (int u = 0; u < PT; ++u)
#pragma unroll
                    for (int i = 0; i < 8; ++i) s[u][i] = u * U + i > room ? -FLT_MAX : s[u][i];
            }
            float mx = -FLT_MAX;
#pragma unroll
            for (int u = 0; u < PT; ++u)
#pragma unroll
                for (int i = 0; i < 8; ++i) mx = fmaxf(mx, s[u][i]);
            mx = fmaxf(mx, xsh<16>(mx));
            if (__builtin_amdgcn_ballot_w32(mx > m)) {
                const float mn = fmaxf(m, mx), c = __builtin_amdgcn_exp2f(m - mn);
                const f8 cr = rows8(c, lane);
                m = mn; l *= c;
#pragma unroll
                for (int ct = 0; ct < HD / U; ++ct) o[ct] *= cr;
            }
            h8 pr[PT];
            float es = 0.f;
#pragma unroll
            for (int u = 0; u < PT; ++u)
#pragma unroll
                for (int i = 0; i < 8; ++i) { const float e = __builtin_amdgcn_exp2f(s[u][i] - m); pr[u][i] = (_Float16) e; es += e; }
            l += es + xsh<16>(es);
#pragma unroll
            for (int u = 0; u < PT; ++u)
#pragma unroll
                for (int ct = 0; ct < HD / U; ++ct)
                    o[ct] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(pr[u], *(const h8 *) &S.v[ct * U + l16][u * U + kh8], o[ct]);
        }
        __syncthreads();
    }
    if (!act) return;
    const f8 inv = rows8(1.0f / l, lane);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int row = kh8 + i, t = t0 + (row >> 3), h = gg * G + (row & 7);
        if (t >= n) continue;
        const float * g = qkv + (size_t) t * ld + h * 2 * HD + HD + l16;
        float * y = out + ((size_t) t * nh + h) * HD + l16;
#pragma unroll
        for (int ct = 0; ct < HD / U; ++ct) y[ct * U] = o[ct][i] * inv[i] * sigm(g[ct * U]);
    }
}

}  // namespace pattn
