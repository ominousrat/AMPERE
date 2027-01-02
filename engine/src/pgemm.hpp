// Prompt GEMMs on the RDNA4 matrix cores: quantized weights times the activations of hundreds to thousands of tokens, ordinary launches.
// batch.hip's 64 x 64 tiles decode the weights again for every 64 tokens and load the f32 activations again for every 64 rows, which is more
// than the L2 cache delivers at the full matrix rate. Here one block (8 waves) has 16 RT rows by up to 16 TT tokens. Per step of TK values:
//   stage    one weight decode and one activation load per tile, as f16 rows in LDS
//   product  each wave keeps its RW row tiles x TW token tiles of 16 x 16 in registers (f32) and adds TK / 16 WMMAs to each
// Same f16 operands and the same order of additions as tile_gemm without a K split: bit-identical results.
#pragma once
#include "wmma_compat.hpp"
#include "q8.hpp"

namespace pgemm {
using namespace k;

constexpr int U = 16, NW = 8;
typedef _Float16 h2 __attribute__((ext_vector_type(2)));
typedef _Float16 h8 __attribute__((ext_vector_type(8)));
typedef float f8 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ h2 as_h2(uint32_t v) { union { uint32_t u; h2 h; } x; x.u = v; return x.h; }
__device__ __forceinline__ uint32_t as_u32(h2 v) { union { uint32_t u; h2 h; } x; x.h = v; return x.u; }

// ---------------------------------------------------------------- 32 weights row[e0 .. e0 + 32) (e0 a multiple of 32) as halves,
// each the f16 rounding of Deq<T>'s value
template <int T> struct Dec32 {
    static __device__ __forceinline__ void f(const uint8_t * row, int e0, int KR, h8 (&o)[4]) {
        float v[32];
        Deq<T>::f(row, e0, v, KR); Deq<T>::f(row, e0 + 16, v + 16, KR);
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int i = 0; i < 8; ++i) o[j][i] = (_Float16) v[8 * j + i];
    }
};
// 32 int8 with one f16 scale: 0x6400 | b is the half 1024 + b, so two values take a byte shuffle, an exact subtraction and one rounded product
template <> struct Dec32<Q8_0R> {
    static __device__ __forceinline__ void f(const uint8_t * row, int e0, int, h8 (&o)[4]) {
        G8 * sb = (G8 *) row + (e0 >> 8) * 272; const int r = e0 & 255;
        const uint32_t ds = keep(*(G32 *) (sb + 4 * (r >> 6)));
        const h2 d = as_h2(ds); const _Float16 dv = r & 32 ? d.y : d.x; const h2 dd = {dv, dv}, bias = {(_Float16) 1152.f, (_Float16) 1152.f};
        const uint4 q0 = *(G4 *) (sb + 16 + r), q1 = *(G4 *) (sb + 32 + r);
        const uint32_t w[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t a = w[2 * j] ^ 0x80808080u, b = w[2 * j + 1] ^ 0x80808080u;
            o[j].s01 = (as_h2(__builtin_amdgcn_perm(0x64646464u, a, 0x04010400u)) - bias) * dd;
            o[j].s23 = (as_h2(__builtin_amdgcn_perm(0x64646464u, a, 0x04030402u)) - bias) * dd;
            o[j].s45 = (as_h2(__builtin_amdgcn_perm(0x64646464u, b, 0x04010400u)) - bias) * dd;
            o[j].s67 = (as_h2(__builtin_amdgcn_perm(0x64646464u, b, 0x04030402u)) - bias) * dd;
        }
    }
};
// 3-bit codes of the levels +-14, 45, 79, 127 with one scale: the 8 halves are computed once and looked up bytewise
template <> struct Dec32<HQ3> {
    static __device__ __forceinline__ void f(const uint8_t * row, int e0, int, h8 (&o)[4]) {
        G8 * b = (G8 *) row + (e0 >> 8) * 104; const int sub = (e0 >> 5) & 7;
        const uint32_t dsh = *(G32 *) b, sl = *(G32 *) (b + 4);
        const uint32_t ls = ((sl >> (4 * sub)) & 0xfu) | ((((dsh >> 16) >> (2 * sub)) & 3u) << 4);
        const float sc = lo_h(dsh) * (float) ls;
        G32 * qp = (G32 *) (b + 8 + 12 * sub);
        const uint32_t qa = qp[0], qb = qp[1], qc = qp[2];
        const uint32_t m01 = as_u32((h2) {(_Float16) (sc * 14.f), (_Float16) (sc * 45.f)}), m23 = as_u32((h2) {(_Float16) (sc * 79.f), (_Float16) (sc * 127.f)});
        // byte tables of the 8 codes (-127, -79, -45, -14, 14, 45, 79, 127): low bytes l1:l0, high bytes h1:h0
        const uint32_t l1 = __builtin_amdgcn_perm(m23, m01, 0x06040200u), l0 = __builtin_amdgcn_perm(m23, m01, 0x00020406u);
        const uint32_t h1 = __builtin_amdgcn_perm(m23, m01, 0x07050301u), h0 = __builtin_amdgcn_perm(m23, m01, 0x01030507u) ^ 0x80808080u;
        constexpr uint32_t M = 0x07070707u;
        const uint32_t c[8] = {qa & M, (qa >> 3) & M, qb & M, (qb >> 3) & M, qc & M, (qc >> 3) & M,
                               ((qa >> 6) & 0x03030303u) | ((qc >> 4) & 0x04040404u), ((qb >> 6) & 0x03030303u) | ((qc >> 5) & 0x04040404u)};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t al = __builtin_amdgcn_perm(l1, l0, c[2 * j]), ah = __builtin_amdgcn_perm(h1, h0, c[2 * j]);
            const uint32_t bl = __builtin_amdgcn_perm(l1, l0, c[2 * j + 1]), bh = __builtin_amdgcn_perm(h1, h0, c[2 * j + 1]);
            o[j].s01 = as_h2(__builtin_amdgcn_perm(ah, al, 0x05010400u)); o[j].s23 = as_h2(__builtin_amdgcn_perm(ah, al, 0x07030602u));
            o[j].s45 = as_h2(__builtin_amdgcn_perm(bh, bl, 0x05010400u)); o[j].s67 = as_h2(__builtin_amdgcn_perm(bh, bl, 0x07030602u));
        }
    }
};

// 8 activations, loaded now and converted later
template <class XT> struct X8;
template <> struct X8<float> {
    float4 u, v;
    __device__ __forceinline__ void ld(const float * p) { u = *(GF4 *) p; v = *(GF4 *) (p + 4); }
    __device__ __forceinline__ h8 get() const {
        return (h8) {(_Float16) u.x, (_Float16) u.y, (_Float16) u.z, (_Float16) u.w, (_Float16) v.x, (_Float16) v.y, (_Float16) v.z, (_Float16) v.w};
    }
};
template <> struct X8<_Float16> {
    uint4 u;
    __device__ __forceinline__ void ld(const _Float16 * p) { u = *(G4 *) p; }
    __device__ __forceinline__ h8 get() const { h8 o; o.s01 = as_h2(u.x); o.s23 = as_h2(u.y); o.s45 = as_h2(u.z); o.s67 = as_h2(u.w); return o; }
};

template <int RT, int TT, int TK> struct Lds {   // the padding spreads neighbouring rows over the LDS banks
    alignas(16) _Float16 a[RT * U][TK + 8];      // weights [row][k]
    alignas(16) _Float16 b[TT * U][TK + 8];      // activations [token][k]
};

// WROW(r) -> const uint8_t *: weight row r < nrow; XROW(t) -> const XT * (float or _Float16, 16-byte aligned): activations of token t < ntok;
// nrow <= 16 RT and ntok <= 16 TT are block-uniform. FIN(acc, r0, t0) gets each working wave's results: acc[i][j][q] is row r0 + 16 i + q
// (8 rows per lane) of token t0 + 16 j (one per lane); rows >= nrow and tokens >= ntok hold garbage
template <int T, int RT, int TT, int TK, int RW, class XT, class WROW, class XROW, class FIN>
__device__ __forceinline__ void tile(Lds<RT, TT, TK> & S, int K, int nrow, int ntok, WROW && wrow, XROW && xrow, FIN && fin) {
    constexpr int NG = RT / RW, WG = NW / NG, TW = TT / WG, KS = TK / U;     // row groups, waves per row group, token tiles per wave
    constexpr int KA = TK / 32, NA = RT * U * KA / 256, KB = TK / 8, NB = TT * U * KB / 256;
    static_assert(NG * WG == NW && WG * TW == TT && NA >= 1 && NB >= 1, "tile shape");
    const int tid = threadIdx.x, lane = tid & 31, l16 = lane & 15, kh8 = (lane >> 4) * 8;
    const int w = __builtin_amdgcn_readfirstlane(tid >> 5), rg = w % NG, tb0 = w / NG * TW;
    const int nrt = (nrow + U - 1) / U, ntt = (ntok + U - 1) / U;
    const bool act = rg * RW < nrt && tb0 < ntt;                             // wave-uniform
    f8 acc[RW][TW];
#pragma unroll
    for (int i = 0; i < RW; ++i)
#pragma unroll
        for (int j = 0; j < TW; ++j) acc[i][j] = (f8) {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const XT * xp[NB];                                                       // this lane's activation rows, 8 values of each per step
#pragma unroll
    for (int i = 0; i < NB; ++i) xp[i] = xrow(min((tid + 256 * i) / KB, ntok - 1)) + tid % KB * 8;
    for (int k0 = 0; k0 < K; k0 += TK) {
        // rows and tokens past the end repeat the last one (their results are never stored): no branches, so all loads are in flight together
        X8<XT> x[NB];
#pragma unroll
        for (int i = 0; i < NB; ++i) x[i].ld(xp[i] + k0);
#pragma unroll
        for (int i = 0; i < NA; ++i) {
            const int g = tid + 256 * i, r = g / KA, e = g % KA * 32;
            h8 o[4];
            Dec32<T>::f(wrow(min(r, nrow - 1)), k0 + e, K, o);
#pragma unroll
            for (int j = 0; j < 4; ++j) *(h8 *) &S.a[r][e + 8 * j] = o[j];
        }
#pragma unroll
        for (int i = 0; i < NB; ++i) *(h8 *) &S.b[(tid + 256 * i) / KB][tid % KB * 8] = x[i].get();
        __syncthreads();
        if (act) {
            h8 a[RW][KS];
#pragma unroll
            for (int i = 0; i < RW; ++i)
#pragma unroll
                for (int s = 0; s < KS; ++s) a[i][s] = *(const h8 *) &S.a[(rg * RW + i) * U + l16][s * U + kh8];
#pragma unroll
            for (int j = 0; j < TW; ++j) {
                if (tb0 + j >= ntt) break;                                   // wave-uniform
#pragma unroll
                for (int s = 0; s < KS; ++s) {
                    const h8 b = *(const h8 *) &S.b[(tb0 + j) * U + l16][s * U + kh8];
#pragma unroll
                    for (int i = 0; i < RW; ++i) acc[i][j] = ae_wmma::wmma_f32_16x16x16_f16(a[i][s], b, acc[i][j]);
                }
            }
        }
        __syncthreads();
    }
    if (act) fin(acc, rg * RW * U + kh8, tb0 * U + l16);
}
// the plain result: yout(t, r, count, v) for rows r .. r + 7 of token t, of which the first `count` exist
template <int RW, int TW, class YOUT>
__device__ __forceinline__ void emit(const f8 (&acc)[RW][TW], int r0, int t0, int nrow, int ntok, YOUT && yout) {
#pragma unroll
    for (int j = 0; j < TW; ++j) {
        const int t = t0 + j * U;
        if (t >= ntok) continue;
#pragma unroll
        for (int i = 0; i < RW; ++i) yout(t, r0 + i * U, min(8, nrow - r0 - i * U), acc[i][j]);
    }
}

template <int T, int RT, int TT, int TK, int RW, class XT>
__global__ __launch_bounds__(256) void gemm_k(const uint8_t * __restrict__ W, size_t rb, int K, int rows, const XT * __restrict__ X, int ldx,
                                              float * __restrict__ Y, int ldy, int n, float alpha, float beta) {
    __shared__ Lds<RT, TT, TK> S;
    const int r0 = blockIdx.x * RT * U, t0 = blockIdx.y * TT * U, nrow = min(RT * U, rows - r0), ntok = min(TT * U, n - t0);
    tile<T, RT, TT, TK, RW, XT>(S, K, nrow, ntok, [&](int r) { return W + (size_t) (r0 + r) * rb; }, [&](int t) { return X + (size_t) (t0 + t) * ldx; },
        [&](const auto & acc, int ra, int ta) {
            emit(acc, ra, ta, nrow, ntok, [&](int t, int r, int c, const f8 & v) {
                float * y = Y + (size_t) (t0 + t) * ldy + r0 + r;
#pragma unroll
                for (int i = 0; i < 8; ++i) if (i < c) y[i] = beta != 0.f ? alpha * v[i] + beta * y[i] : alpha * v[i];
            });
        });
}

// expert e = blockIdx.y works on the entries list[off[e] .. off[e + 1]): entry v reads activation row v >> xsh and writes output row v.
// Rows 0 .. rows - 1 come from ta[e], rows .. 2 rows - 1 (when tb is given: rows must be a multiple of 16 RT) from tb[e]
template <int T, int RT, int TT, int TK, class XT>
__global__ __launch_bounds__(256) void gemm_moe_k(const uint8_t * const * __restrict__ ta, const uint8_t * const * __restrict__ tb, size_t rb, int K,
                                                  int rows, const int * __restrict__ off, const int * __restrict__ list, const XT * __restrict__ X,
                                                  int ldx, int xsh, float * __restrict__ Y, int ldy) {
    __shared__ Lds<RT, TT, TK> S;
    const int e = blockIdx.y, beg = off[e], cnt = off[e + 1] - beg;
    if (cnt == 0) return;
    int R0 = blockIdx.x * RT * U, yoff = 0;
    const uint8_t * base;
    if (R0 >= rows) { if (!tb) return; base = tb[e]; R0 -= rows; yoff = rows; } else base = ta[e];
    const int nrow = min(RT * U, rows - R0);
    for (int tt = 0; tt < cnt; tt += TT * U) {
        const int * li = list + beg + tt; const int ntok = min(TT * U, cnt - tt);
        tile<T, RT, TT, TK, 1, XT>(S, K, nrow, ntok, [&](int r) { return base + (size_t) (R0 + r) * rb; }, [&](int t) { return X + (size_t) (li[t] >> xsh) * ldx; },
            [&](const auto & acc, int ra, int ta) {
                emit(acc, ra, ta, nrow, ntok, [&](int t, int r, int c, const f8 & v) {
                    float * y = Y + (size_t) li[t] * ldy + yoff + R0 + r;
#pragma unroll
                    for (int i = 0; i < 8; ++i) if (i < c) y[i] = v[i];
                });
            });
    }
}

// ---------------------------------------------------------------- hyper-connections of a prompt batch
// hc_pre_k with the normalised streams as halves: rout = rin + 2 sigmoid(inj) add, xn = rout / rms * wn. Block (stream, token), so the streams
// of a token share its `add` row in the cache; E = 256 EV values per stream, EV per thread in registers
template <int EV>
__global__ __launch_bounds__(256) void hc_pre_h_k(const float * __restrict__ rin, float * __restrict__ rout, const float * __restrict__ add,
                                                  const float * __restrict__ inj, int ld_inj, const float * __restrict__ wn, _Float16 * __restrict__ xn, int HC, float eps) {
    __shared__ float red[32];
    constexpr int E = 256 * EV;
    const int s = blockIdx.x, t = blockIdx.y, d0 = threadIdx.x;
    const size_t o = ((size_t) t * HC + s) * E;
    const float sc = add ? 2.0f * sigm(inj[(size_t) t * ld_inj + s]) : 0.f;
    float v[EV], ss = 0.f;
#pragma unroll
    for (int i = 0; i < EV; ++i) v[i] = rin[o + d0 + 256 * i];
    if (add) {
#pragma unroll
        for (int i = 0; i < EV; ++i) v[i] += add[(size_t) t * E + d0 + 256 * i] * sc;
    }
#pragma unroll
    for (int i = 0; i < EV; ++i) { rout[o + d0 + 256 * i] = v[i]; ss += v[i] * v[i]; }
    const float inv = rsqrtf(bsum(ss, red) / E + eps);
#pragma unroll
    for (int i = 0; i < EV; ++i) xn[o + d0 + 256 * i] = (_Float16) (v[i] * inv * wn[s * E + d0 + 256 * i]);
}

// the up projection (rows: 4 streams x E) and hc_mix in one: xm[t][d] = 1/4 sum_s xn[t][s][d] sigmoid((W x_t)[s E + d]), so the gates (four
// times the model width per token) never go through memory. Block = 32 dims x 16 TT tokens; a wave holds the four streams of 16 dims
template <int T, int TT, int TK, class XT, class YT>
__global__ __launch_bounds__(256) void hc_up_mix_k(const uint8_t * __restrict__ W, size_t rb, int K, const XT * __restrict__ X, int ldx,
                                                   const _Float16 * __restrict__ xn, YT * __restrict__ xm, int E, int n) {
    constexpr int HC = 4;
    __shared__ Lds<2 * HC, TT, TK> S;
    const int d0 = blockIdx.x * 2 * U, t0 = blockIdx.y * TT * U, ntok = min(TT * U, n - t0);
    tile<T, 2 * HC, TT, TK, HC, XT>(S, K, 2 * HC * U, ntok,
        [&](int r) { return W + ((size_t) (r / U % HC) * E + d0 + r / (HC * U) * U + r % U) * rb; },   // row tiles: streams 0..3 of dims 0..15, then of 16..31
        [&](int t) { return X + (size_t) (t0 + t) * ldx; },
        [&](const auto & acc, int ra, int ta) {
            const int d = d0 + ra / (HC * U) * U + ra % U;
            constexpr int TW = sizeof(acc[0]) / sizeof(f8);
#pragma unroll
            for (int j = 0; j < TW; ++j) {
                const int t = ta + j * U;
                if (t >= ntok) continue;
                const _Float16 * xr = xn + (size_t) (t0 + t) * HC * E + d;
                X8<_Float16> x[HC];
#pragma unroll
                for (int s = 0; s < HC; ++s) x[s].ld(xr + (size_t) s * E);
                f8 a = (f8) {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int s = 0; s < HC; ++s) {
                    const h8 v = x[s].get();
#pragma unroll
                    for (int i = 0; i < 8; ++i) a[i] += (float) v[i] * __builtin_amdgcn_rcpf(1.0f + __expf(-acc[s][j][i]));
                }
                YT * y = xm + (size_t) (t0 + t) * E + d;
#pragma unroll
                for (int i = 0; i < 8; ++i) y[i] = (YT) (a[i] * (1.0f / HC));
            }
        });
}

}  // namespace pgemm
