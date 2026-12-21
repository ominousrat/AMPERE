// Decode-megakernel attention on the RDNA4 matrix cores (v_wmma_f32_16x16x16_f16).
// One block (8 waves) handles one kv head's G = 8 query heads for nt <= N tokens over the cache positions [p0, p1):
// query row r = 8 n + h (R = 8 N rows, RT = ceil(R / 16) row tiles). Per tile of 16 positions:
//   decode  the K and V rows to f16 LDS tiles (the next tile's raw loads are issued before this tile's math)
//   QK      S = Q K^T by WMMA; the 16 head-dim steps are split over the waves (8 / RT waves per row tile), partial
//           tiles to LDS
//   softmax 8 threads per row add the partials, mask (position < p1, position <= pos0 + n), online max / sum; the
//           probabilities go to LDS as f16, the row's rescale factor to LDS
//   PV      O = c O + P V by WMMA, each wave owning 2 RT of the row tile's 16 column tiles
// and the result is the unnormalised partial of the split: out(n, h)[d] = O, [HD] = running max, [HD + 1] = sum.
// q, K, V and P enter the WMMAs as f16 (f32 accumulation). Self-contained: engine/test/mattn_test.hip checks it.
#pragma once
#include "kv.hpp"
#include <cfloat>

namespace mattn {
using namespace k;

constexpr int HD = 256, G = 8, U = 16, LDK = HD + 8, LDP = U + 8;
typedef _Float16 h8 __attribute__((ext_vector_type(8)));
typedef float f8 __attribute__((ext_vector_type(8)));

template <int MAX_N>
struct ScratchT {   // 26.4 KiB (MAX_N=4) / 28.0 KiB (MAX_N=8)
    alignas(16) _Float16 k[U][LDK];   // K tile [position][dim]
    alignas(16) _Float16 v[U][LDK];   // V tile [position][dim]
    float sp[8][16 * 16];        // QK partial tiles, one per wave [row][position]
    alignas(16) _Float16 p[8 * MAX_N][LDP];  // probabilities [row][position]
    float c[8 * MAX_N];          // per-row rescale of O for this tile
    int stop;
};
using Scratch = ScratchT<4>;
using Scratch8 = ScratchT<8>;

__device__ __forceinline__ float xsh8(float v, int m) { return __shfl_xor(v, m, 32); }

// SM: returns the Scratch in LDS (a file-scope __shared__ object, so the accesses stay LDS instructions)
// QROW(n, h) -> const float *: token n's query of head h (HD values); KROW(pos) / VROW(pos) -> const uint8_t *: the cache
// rows of this kv head; OUT(n, h) -> float *: the partial (HD values, max, sum); STOP() -> bool: block-uniform abort
// (polled every 64 tiles). Optional anc_mask[N]: when non-null, cache positions p >= pos0 are visible to token sn iff
// bit (p - pos0) is set in anc_mask[sn] (all prefix positions p < pos0 remain visible).
// Optional sel_pos[n_sel]: when non-null, [p0, p1) indexes into sel_pos[] (QSA top-2048 sparse positions).
template <int N, int TK, int TV, class SM, class QR, class KR, class VR, class OUT, class ST>
__device__ __forceinline__ void attn(int nt, int pos0, int p0, int p1, SM && sm, QR && qrow, KR && krow, VR && vrow, OUT && out, ST && stop,
                                     const unsigned * anc_mask = nullptr, const int * sel_pos = nullptr) {
    static_assert(N == 1 || N == 2 || N == 3 || N == 4 || N == 8, "N must be 1..4 or 8");
    constexpr int R = 8 * N, RT = (R + 15) / 16, WPT = 8 / RT, KSW = 16 / WPT, CT = 16 / WPT;
    constexpr int SP = R > 32 ? 2 : 1;
    auto & S = sm();
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int l16 = lane & 15, kh8 = (lane >> 4) * 8;
    const int rt = w % RT, kg = w / RT;   // QK / PV: this wave's row tile and its share (head-dim steps / column tiles)
    const float scale = rsqrtf((float) HD);
    // Q A-fragments: row rt*16 + l16, head-dim steps kg*KSW .. +KSW
    h8 qa[KSW];
    {
        const int r = rt * 16 + l16, n = r >> 3, hh = r & 7;
#pragma unroll
        for (int i = 0; i < KSW; ++i) {
            const int d0 = (kg * KSW + i) * 16 + kh8;
#pragma unroll
            for (int j = 0; j < 8; ++j) qa[i][j] = (_Float16) 0.f;
            if (n < nt && r < R) {
                const auto q = qrow(n, hh) + d0;   // keeps the row pointer's address space
#pragma unroll
                for (int j = 0; j < 8; ++j) qa[i][j] = (_Float16) (q[j] * scale);
            }
        }
    }
    f8 o[CT];
#pragma unroll
    for (int c = 0; c < CT; ++c) o[c] = (f8) {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    // softmax thread: row sr = (tid >> 3) + 32*sp, positions 2 sc .. +1 (8 threads per row; rows >= R idle)
    const int sr0 = tid >> 3, sc2 = 2 * (tid & 7);
    float m[SP], l[SP];
    unsigned amask[SP];
#pragma unroll
    for (int sp = 0; sp < SP; ++sp) {
        m[sp] = -FLT_MAX; l[sp] = 0.f;
        const int sn = (sr0 + 32 * sp) >> 3;
        amask[sp] = (anc_mask && sn < nt) ? anc_mask[sn] : 0u;
    }
    const bool tree = anc_mask != nullptr;
    // decode: waves 0..3 own K rows 4 w .. +3, waves 4..7 V rows 4 (w - 4) .. +3 of the tile
    const bool isk = w < 4;
    const int dr = 4 * (w & 3);
    // two register buffers of raw rows: tile t's loads are issued while tile t - 2 is computed (the loop is unrolled by
    // two so the buffers stay registers)
    KVR ra[4], rb[4];
    auto issue = [&](int p, KVR (&raw)[4]) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int idx = max(p0, min(p + dr + j, p1 - 1));
            const int pj = sel_pos ? sel_pos[idx] : idx;
            if (isk) raw[j] = kv_ld<TK>(krow(pj), lane);
            else raw[j] = kv_ld<TV>(vrow(pj), lane);
        }
    };
    auto tile = [&](int p, KVR (&raw)[4]) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float f[8];
            if (isk) kv_dec<TK>(raw[j], lane, f); else kv_dec<TV>(raw[j], lane, f);
            h8 hv;
#pragma unroll
            for (int i = 0; i < 8; ++i) hv[i] = (_Float16) f[i];
            *(h8 *) (isk ? &S.k[dr + j][8 * lane] : &S.v[dr + j][8 * lane]) = hv;
        }
        if (p + 2 * U < p1) issue(p + 2 * U, raw);
        __syncthreads();
        // QK partial: row tile rt, head-dim steps kg*KSW ..
        {
            f8 a = (f8) {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int i = 0; i < KSW; ++i) {
                const h8 b = *(const h8 *) &S.k[l16][(kg * KSW + i) * 16 + kh8];
                a = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(qa[i], b, a);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) S.sp[w][(kh8 + i) * 16 + l16] = a[i];
        }
        __syncthreads();
        // softmax: row sr of row tile sr / 16 (partials of waves rt' = sr / 16, kg = 0 .. WPT - 1, in that order)
#pragma unroll
        for (int sp = 0; sp < SP; ++sp) {
            const int sr = sr0 + 32 * sp, sn = sr >> 3;
            const bool srow = sr < R && sn < nt;
            const int srt = sr >> 4, rr = sr & 15;
            float s0 = 0.f, s1 = 0.f;
            if (sr < R) {
#pragma unroll
                for (int g = 0; g < WPT; ++g) {
                    const float2 v = *(const float2 *) &S.sp[g * RT + srt][rr * 16 + sc2];
                    s0 += v.x; s1 += v.y;
                }
            }
            const int i0 = p + sc2, i1 = i0 + 1;
            const int pa0 = (sel_pos && i0 < p1) ? sel_pos[i0] : i0;
            const int pa1 = (sel_pos && i1 < p1) ? sel_pos[i1] : i1;
            bool ok0, ok1;
            if (!tree) {
                const int lim = pos0 + sn;
                ok0 = srow && i0 < p1 && pa0 <= lim;
                ok1 = srow && i1 < p1 && pa1 <= lim;
            } else {
                const unsigned am = amask[sp];
                ok0 = srow && i0 < p1 && (pa0 < pos0 || ((am >> (pa0 - pos0)) & 1u) != 0u);
                ok1 = srow && i1 < p1 && (pa1 < pos0 || ((am >> (pa1 - pos0)) & 1u) != 0u);
            }
            float mx = fmaxf(ok0 ? s0 : -FLT_MAX, ok1 ? s1 : -FLT_MAX);
            mx = fmaxf(mx, xsh8(mx, 1)); mx = fmaxf(mx, xsh8(mx, 2)); mx = fmaxf(mx, xsh8(mx, 4));
            const float mn = fmaxf(m[sp], mx);
            const float c = mn == -FLT_MAX ? 1.f : __expf(m[sp] - mn);
            const float e0 = ok0 ? __expf(s0 - mn) : 0.f, e1 = ok1 ? __expf(s1 - mn) : 0.f;
            float es = e0 + e1;
            es += xsh8(es, 1); es += xsh8(es, 2); es += xsh8(es, 4);
            l[sp] = l[sp] * c + es; m[sp] = mn;
            if (sr < 32 * SP) {
                S.p[sr][sc2] = (_Float16) e0; S.p[sr][sc2 + 1] = (_Float16) e1;
                if ((tid & 7) == 0) S.c[sr] = c;
            }
        }
        __syncthreads();
        // PV: column tiles kg*CT .. of row tile rt
        {
            const h8 a = *(const h8 *) &S.p[rt * 16 + l16][kh8];
            float cr[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) cr[i] = S.c[rt * 16 + kh8 + i];
#pragma unroll
            for (int c = 0; c < CT; ++c) {
                const int d = (kg * CT + c) * 16 + l16;
                h8 b;
#pragma unroll
                for (int i = 0; i < 8; ++i) b[i] = S.v[kh8 + i][d];
#pragma unroll
                for (int i = 0; i < 8; ++i) o[c][i] *= cr[i];
                o[c] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, o[c]);
            }
        }
        __syncthreads();
    };
    if (p0 < p1) issue(p0, ra);
    if (p0 + U < p1) issue(p0 + U, rb);
    int it = 0;
    for (int p = p0; p < p1; p += 2 * U) {
        if ((++it & 31) == 0) {
            if (tid == 0) S.stop = stop() ? 1 : 0;
            __syncthreads();
            if (S.stop) break;
        }
        tile(p, ra);
        if (p + U < p1) tile(p + U, rb);   // block-uniform
    }
    // partials: lane holds dim (kg*CT + c)*16 + l16 of rows rt*16 + kh8 + i
#pragma unroll
    for (int c = 0; c < CT; ++c) {
        const int d = (kg * CT + c) * 16 + l16;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = rt * 16 + kh8 + i, n = r >> 3;
            if (r < R && n < nt) out(n, r & 7)[d] = o[c][i];
        }
    }
#pragma unroll
    for (int sp = 0; sp < SP; ++sp) {
        const int sr = sr0 + 32 * sp, sn = sr >> 3;
        if (sr < R && sn < nt && (tid & 7) == 0) { const auto po = out(sn, sr & 7); po[HD] = m[sp]; po[HD + 1] = l[sp]; }
    }
}

}  // namespace mattn
