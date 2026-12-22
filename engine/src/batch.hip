// Batched kernels (prefill / verification) for Qwen4-35B-A3B on RDNA4. See batch.hpp.
// Semantics follow the decode megakernel (mega.hip) op for op; batched prefill is checked against token-by-token decode.
#include "batch.hpp"
#include "quant.hpp"
#include "q8.hpp"
#include "wmma_q8.hpp"
#include "kv.hpp"
#include <algorithm>
#include <cstdlib>

namespace bk {
using namespace k;

// The RX 9060 XT notices the end of a launch of 128 k or 128 k - 1 blocks (k <= 5) only at the next ~14 us poll, or ~60 us beside a running host
// copy, whatever the kernel computes; 126 or 129 blocks are seen at once [verified 2026-12-21, ADR-0008]. So avoid those counts: kernels that
// return at once for blocks past their range get one more column.
static bool slow_blocks(size_t n) { return n < 768 && (n + 1) % 128 <= 1; }
static unsigned pad1(size_t n) { while (slow_blocks(n)) ++n; return (unsigned) n; }
static dim3 pad_x(unsigned x, unsigned y) { return dim3(slow_blocks((size_t) x * y) ? x + 1 : x, y); }

// ---------------------------------------------------------------- tiled GEMM with dequantization
constexpr int TM = 64, TK = 64;

#if defined(__GFX12__)
// RDNA4 matrix cores: v_wmma_f32_16x16x16_f16 (wave32). Fragment layout on gfx12: lane l holds A row l%16 and B column
// l%16 at K = 8*(l/16) .. +7; the f32 result holds column l%16, rows 8*(l/16) .. +7.
typedef _Float16 h8 __attribute__((ext_vector_type(8)));
typedef float f8 __attribute__((ext_vector_type(8)));
#define AE_WMMA 1

// 64-row x TN-token tile; W dequantized to f16 in LDS (row-major in K), X staged as f16 (token-major in K).
// TN 64: wave w owns row block w&3 and token blocks 2*(w>>2) + {0, 1}.
// TN 32: wave w owns row block w&3 and token block w>>2 (all 8 waves busy, no K-split reduction, reads W once for 17..32 tok!).
// TN 16: wave w owns row block w&3 and the K half w>>2 of each step; the halves are summed through LDS at the end.
template <int T, int TN, class WRow, class XRow, class YOut>
__device__ __forceinline__ void tile_gemm(int kb, int K, int KR, int nrow, int ntok, WRow && wrow, XRow && xrow, YOut && yout) {
    constexpr int LD = TK + 8;                       // halves; 144-byte rows keep 16-byte alignment, spread banks
    constexpr int NB = TN == 64 ? 2 : 1;
    __shared__ __attribute__((aligned(16))) _Float16 As[TM * LD];
    __shared__ __attribute__((aligned(16))) _Float16 Bs[TN * LD];
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int rb = w & 3, l16 = lane & 15, kh8 = (lane >> 4) * 8;
    f8 acc[NB];
#pragma unroll
    for (int j = 0; j < NB; ++j) acc[j] = (f8) {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const int ar = tid >> 2, ap = tid & 3;
    const uint8_t * arow = ar < nrow ? wrow(ar) : nullptr;
    for (int k0 = kb; k0 < K; k0 += TK) {
        {
            float v[16];
            if (arow) Deq<T>::f(arow, k0 + 16 * ap, v, KR);
            else {
#pragma unroll
                for (int i = 0; i < 16; ++i) v[i] = 0.f;
            }
            h8 lo, hi;
#pragma unroll
            for (int i = 0; i < 8; ++i) { lo[i] = (_Float16) v[i]; hi[i] = (_Float16) v[8 + i]; }
            *(h8 *) &As[ar * LD + 16 * ap] = lo; *(h8 *) &As[ar * LD + 16 * ap + 8] = hi;
        }
        for (int i = tid; i < TN * 16; i += 256) {
            const int t = i >> 4, q = i & 15;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (t < ntok) v = ((const float4 *) (xrow(t) + k0))[q];
            _Float16 * d = &Bs[t * LD + 4 * q];
            d[0] = (_Float16) v.x; d[1] = (_Float16) v.y; d[2] = (_Float16) v.z; d[3] = (_Float16) v.w;
        }
        __syncthreads();
        if constexpr (TN == 64) {
#pragma unroll
            for (int kk = 0; kk < TK; kk += 16) {
                const h8 a = *(const h8 *) &As[(rb * 16 + l16) * LD + kk + kh8];
#pragma unroll
                for (int j = 0; j < NB; ++j) {
                    const int tb = 2 * (w >> 2) + j;
                    const h8 b = *(const h8 *) &Bs[(tb * 16 + l16) * LD + kk + kh8];
                    acc[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, acc[j]);
                }
            }
        } else if constexpr (TN == 32) {
            const int tb = w >> 2;
#pragma unroll
            for (int kk = 0; kk < TK; kk += 16) {
                const h8 a = *(const h8 *) &As[(rb * 16 + l16) * LD + kk + kh8];
                const h8 b = *(const h8 *) &Bs[(tb * 16 + l16) * LD + kk + kh8];
                acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, acc[0]);
            }
        } else {
#pragma unroll
            for (int kk = (w >> 2) * 32; kk < (w >> 2) * 32 + 32; kk += 16) {
                const h8 a = *(const h8 *) &As[(rb * 16 + l16) * LD + kk + kh8];
                const h8 b = *(const h8 *) &Bs[l16 * LD + kk + kh8];
                acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, acc[0]);
            }
        }
        __syncthreads();
    }
    if constexpr (TN == 16) {
        float * red = (float *) As;                  // 4 waves x 32 lanes x 8 (4 KiB, As is 9 KiB)
        if (w >= 4) {
#pragma unroll
            for (int i = 0; i < 8; ++i) red[((w - 4) * 32 + lane) * 8 + i] = acc[0][i];
        }
        __syncthreads();
        if (w < 4) {
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[0][i] += red[(w * 32 + lane) * 8 + i];
        }
    }
#pragma unroll
    for (int j = 0; j < NB; ++j) {
        if (TN == 16 && w >= 4) break;
        const int t = (TN == 64 ? (2 * (w >> 2) + j) * 16 : TN == 32 ? (w >> 2) * 16 : 0) + l16;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = rb * 16 + kh8 + i;
            if (r < nrow && t < ntok) yout(t, r, acc[j][i]);
        }
    }
    if constexpr (TN == 16) __syncthreads();   // red aliases As: the next tile (MoE token loop) rewrites it
}
#else
// one 64-row x TN-token output tile; W rows dequantized into LDS once per K step, X rows staged transposed
template <int T, int TN, class WRow, class XRow, class YOut>
__device__ __forceinline__ void tile_gemm(int kb, int K, int KR, int nrow, int ntok, WRow && wrow, XRow && xrow, YOut && yout) {
    constexpr int TPT = TN / 16;
    __shared__ float As[TK][TM + 4];
    __shared__ float Bs[TK][TN + 4];
    const int tid = threadIdx.x, ty = tid >> 4, tx = tid & 15;
    float acc[4][TPT];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < TPT; ++j) acc[i][j] = 0.f;
    const int ar = tid >> 2, ap = tid & 3;
    const uint8_t * arow = ar < nrow ? wrow(ar) : nullptr;
    for (int k0 = kb; k0 < K; k0 += TK) {
        {
            float v[16];
            if (arow) Deq<T>::f(arow, k0 + 16 * ap, v, KR);
            else {
#pragma unroll
                for (int i = 0; i < 16; ++i) v[i] = 0.f;
            }
#pragma unroll
            for (int i = 0; i < 16; ++i) As[16 * ap + i][ar] = v[i];
        }
        for (int i = tid; i < TN * 16; i += 256) {
            const int t = i >> 4, q = i & 15;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (t < ntok) v = ((const float4 *) (xrow(t) + k0))[q];
            Bs[4 * q][t] = v.x; Bs[4 * q + 1][t] = v.y; Bs[4 * q + 2][t] = v.z; Bs[4 * q + 3][t] = v.w;
        }
        __syncthreads();
#pragma unroll 8
        for (int kk = 0; kk < TK; ++kk) {
            const float4 a = *(const float4 *) &As[kk][ty * 4];
            float b[TPT];
#pragma unroll
            for (int j = 0; j < TPT; ++j) b[j] = Bs[kk][tx * TPT + j];
#pragma unroll
            for (int j = 0; j < TPT; ++j) {
                acc[0][j] = fmaf(a.x, b[j], acc[0][j]); acc[1][j] = fmaf(a.y, b[j], acc[1][j]);
                acc[2][j] = fmaf(a.z, b[j], acc[2][j]); acc[3][j] = fmaf(a.w, b[j], acc[3][j]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < TPT; ++j) {
            const int r = ty * 4 + i, t = tx * TPT + j;
            if (r < nrow && t < ntok) yout(t, r, acc[i][j]);
        }
}

#endif

template <int T, int TN>
__global__ __launch_bounds__(256) void gemm_k(const uint8_t * __restrict__ W, size_t rb, int K, int rows, const float * __restrict__ X, int ldx,
                                              float * __restrict__ Y, int ldy, int n, float alpha, float beta, float * __restrict__ part) {
    const int r0 = blockIdx.x * TM, t0 = blockIdx.y * TN;
    const int nrow = min(TM, rows - r0), ntok = min(TN, n - t0);
    // split-K (gridDim.z > 1): each split writes its partial sums to part[z][token][row]; split_sum adds them in order
    // (deterministic, unlike atomics: the same prompt gives the same logits)
    const int kc = K / gridDim.z, kb = blockIdx.z * kc;
    const bool split = gridDim.z > 1;
    float * pz = part + (size_t) blockIdx.z * n * rows;
    tile_gemm<T, TN>(kb, kb + kc, K, nrow, ntok,
        [&](int r) { return W + (size_t) (r0 + r) * rb; },
        [&](int t) { return X + (size_t) (t0 + t) * ldx; },
        [&](int t, int r, float v) {
            if (split) pz[(size_t) (t0 + t) * rows + r0 + r] = v;
            else { float * y = Y + (size_t) (t0 + t) * ldy + r0 + r; *y = beta != 0.f ? alpha * v + beta * *y : alpha * v; }
        });
}

template <int T, int TN>
__global__ __launch_bounds__(256) void gemm_moe_k(const uint8_t * const * __restrict__ ta, const uint8_t * const * __restrict__ tb, size_t rb, int K,
                                                  int rows, const int * __restrict__ off, const int * __restrict__ list, const float * __restrict__ X,
                                                  int ldx, int xdiv, float * __restrict__ Y, int ldy) {
    const int e = blockIdx.y;
    const int beg = off[e], cnt = off[e + 1] - beg;
    if (cnt == 0) return;
    int R0 = blockIdx.x * TM, yoff = 0;
    const uint8_t * base;
    if (R0 >= rows) { if (!tb) return; base = tb[e]; R0 -= rows; yoff = rows; } else base = ta[e];
    const int nrow = min(TM, rows - R0);
    for (int tt = 0; tt < cnt; tt += TN) {
        const int ntok = min(TN, cnt - tt);
        const int * li = list + beg + tt;
        tile_gemm<T, TN>(0, K, K, nrow, ntok,
            [&](int r) { return base + (size_t) (R0 + r) * rb; },
            [&](int t) { return X + (size_t) (li[t] / xdiv) * ldx; },
            [&](int t, int r, float v) { Y[(size_t) li[t] * ldy + yoff + R0 + r] = v; });
    }
}

__global__ void split_sum_k(const float * __restrict__ part, int sp, int n, int rows, float * __restrict__ Y, int ldy, float alpha, float beta) {
    const size_t i = (size_t) blockIdx.x * 256 + threadIdx.x, tot = (size_t) n * rows;
    if (i >= tot) return;
    float a = 0.f;
    for (int z = 0; z < sp; ++z) a += part[(size_t) z * tot + i];
    float * y = Y + (i / rows) * ldy + i % rows;
    *y = beta != 0.f ? alpha * a + beta * *y : alpha * a;
}
static float * g_part = nullptr; static size_t g_part_n = 0;
static wq8::XQ32 * g_xq = nullptr; static size_t g_xq_n = 0;
static int g_wide_q8 = -1;
static bool use_wide_q8() {
    if (g_wide_q8 < 0) g_wide_q8 = !(getenv("AE_WIDE_Q8") && atoi(getenv("AE_WIDE_Q8")) == 0);
    return g_wide_q8 == 1;
}
static bool ensure_xq(hipStream_t st, size_t need) {
    if (need <= g_xq_n) return true;
    (void) hipStreamSynchronize(st);
    if (g_xq) (void) hipFree(g_xq);
    const size_t cap = std::max<size_t>(need, 32768);   // ~1.3 MB covers n<=32 dense & MoE
    if (hipMalloc(&g_xq, cap * sizeof(wq8::XQ32)) != hipSuccess) { g_xq = nullptr; g_xq_n = 0; return false; }
    g_xq_n = cap;
    return true;
}

#define BK_TYPES(X) X(F32) X(F16) X(BF16) X(Q8_0) X(Q4_K) X(Q5_K) X(Q6_K) X(IQ4_XS) X(Q8_0R) X(Q6_KR) X(HQ3)
#define BK_Q8_TYPES(X) X(Q4_K) X(Q5_K) X(IQ4_XS) X(Q8_0R) X(Q6_KR) X(HQ3)

void gemm(hipStream_t st, int type, const uint8_t * W, size_t rb, int K, int rows, const float * X, int ldx, float * Y, int ldy, int n, float alpha,
          float beta) {
    if (n <= 0 || rows <= 0) return;
    if (K % TK) abort();
    // Fast coalesced dot4 path for n <= 8 (DFlash2 block-8 / narrow wide verify: ~9.7 ms vs 12.6 ms, zero split-K)
    if (n <= 8 && (K % 256) == 0 && (K == 256 || K == 512 || K >= 2048) && use_wide_q8()) {
        const bool q8_ok = type == Q4_K || type == Q5_K || type == IQ4_XS || type == Q8_0R || type == Q6_KR || type == HQ3;
        const int nb = K >> 5;
        if (q8_ok && ensure_xq(st, (size_t) n * nb)) {
            wq8::quant_x32_k<<<pad1(((size_t) n * nb + 31) / 32), 256, 0, st>>>(X, ldx, g_xq, nb, n);
#define CQ(TT) case TT: \
    if (K == 256)      wq8::gemm_dot4_xq_k<TT, 4, 8><<<(rows + 31) / 32, 128, 0, st>>>(W, rb, K, rows, g_xq, Y, ldy, n, alpha, beta); \
    else if (K == 512) wq8::gemm_dot4_xq_k<TT, 8, 8><<<(rows + 15) / 16, 128, 0, st>>>(W, rb, K, rows, g_xq, Y, ldy, n, alpha, beta); \
    else               wq8::gemm_dot4_xq_k<TT, 32, 8><<<(rows + 3) / 4, 128, 0, st>>>(W, rb, K, rows, g_xq, Y, ldy, n, alpha, beta); \
    return;
            switch (type) { BK_Q8_TYPES(CQ) default: break; }
#undef CQ
        }
    }
    const int tn = n <= 16 ? 16 : n <= 32 ? 32 : 64;
    dim3 grid((rows + TM - 1) / TM, (n + tn - 1) / tn);
    // under-filled grid (few rows, long K: hc down-projections, router, ssm_out, wo): split K so ~256 blocks run
    const int tiles = grid.x * grid.y, ksteps = K / TK;
    if (tiles < 128 && ksteps >= 8) {
        int sp = std::min((256 + tiles - 1) / tiles, ksteps / 4);
        while (ksteps % sp) --sp;
        const size_t need = (size_t) sp * n * rows;
        if (sp > 1 && need > g_part_n) {   // grows once to the largest split GEMM (sized on the first, largest batches)
            (void) hipStreamSynchronize(st);
            if (g_part) (void) hipFree(g_part);
            if (hipMalloc(&g_part, need * sizeof(float)) != hipSuccess) { g_part = nullptr; g_part_n = 0; sp = 1; }
            else g_part_n = need;
        }
        if (sp > 1) grid.z = sp;
    }
#define C(TT) case TT: if (tn == 16) gemm_k<TT, 16><<<grid, 256, 0, st>>>(W, rb, K, rows, X, ldx, Y, ldy, n, alpha, beta, g_part); \
                       else if (tn == 32) gemm_k<TT, 32><<<grid, 256, 0, st>>>(W, rb, K, rows, X, ldx, Y, ldy, n, alpha, beta, g_part); \
                       else gemm_k<TT, 64><<<grid, 256, 0, st>>>(W, rb, K, rows, X, ldx, Y, ldy, n, alpha, beta, g_part); break;
    switch (type) { BK_TYPES(C) default: abort(); }
#undef C
    if (grid.z > 1) {
        const size_t tot = (size_t) n * rows;
        split_sum_k<<<pad1((tot + 255) / 256), 256, 0, st>>>(g_part, (int) grid.z, n, rows, Y, ldy, alpha, beta);
    }
}

void gemm_reserve(size_t floats) {
    if (floats > g_part_n) {
        (void) hipDeviceSynchronize();
        if (g_part) (void) hipFree(g_part);
        if (hipMalloc(&g_part, floats * sizeof(float)) != hipSuccess) { g_part = nullptr; g_part_n = 0; } else g_part_n = floats;
    }
    (void) ensure_xq(0, 32768);
}

void gemm_moe(hipStream_t st, int type, const uint8_t * const * ta, const uint8_t * const * tb, size_t rb, int K, int rows, const int * off,
              const int * list, int n_expert, const float * X, int ldx, int xdiv, float * Y, int ldy, int max_per_expert, int nx) {
    if (K % TK) abort();
    // Hybrid dot4 (cnt <= 4) + coalesced int8-WMMA (cnt > 4) MoE fast path for wide verification (n <= 32, nx <= 256):
    // reaches ~88-100% of 300 GB/s hardware floor (moe n=15: 28.5 -> 14.7 ms!).
    if (nx > 0 && nx <= 256 && (K % 256) == 0 && use_wide_q8()) {
        const bool q8_ok = type == HQ3 || type == Q4_K || type == Q5_K || type == IQ4_XS || type == Q8_0R || type == Q6_KR;
        const int nb = K >> 5;
        if (q8_ok && ensure_xq(st, (size_t) nx * nb)) {
            wq8::quant_x32_k<<<pad1(((size_t) nx * nb + 31) / 32), 256, 0, st>>>(X, ldx, g_xq, nb, nx);
            dim3 grid(((tb ? 2 : 1) * rows + 63) / 64, n_expert);
#define CM(TT) case TT: wq8::gemm_moe_q8_k<TT><<<grid, 128, 0, st>>>(ta, tb, rb, K, rows, off, list, g_xq, xdiv, Y, ldy); return;
            switch (type) { BK_Q8_TYPES(CM) default: break; }
#undef CM
        }
    }
    // 64-token tiles from ~9 tokens per expert on average (n >= 288): 16-token tiles decode the weights 4x as often
    // [verified 2026-12-21: 288..512 tokens +19..28%, 256 tokens -1%]
    const bool small = max_per_expert <= 8;
    dim3 grid(((tb ? 2 : 1) * rows + TM - 1) / TM, n_expert);
#define C(TT) case TT: if (small) gemm_moe_k<TT, 16><<<grid, 256, 0, st>>>(ta, tb, rb, K, rows, off, list, X, ldx, xdiv, Y, ldy); \
                       else gemm_moe_k<TT, 64><<<grid, 256, 0, st>>>(ta, tb, rb, K, rows, off, list, X, ldx, xdiv, Y, ldy); break;
    switch (type) { BK_TYPES(C) default: abort(); }
#undef C
}

// ---------------------------------------------------------------- hyper-connections
__global__ __launch_bounds__(256) void hc_pre_k(const float * __restrict__ rin, float * __restrict__ rout, const float * __restrict__ add,
                                                const float * __restrict__ inj, int ld_inj, const float * __restrict__ wn, float * __restrict__ xn,
                                                int E, int HC, float eps) {
    __shared__ float red[32];
    const int t = blockIdx.x, s = blockIdx.y;
    const size_t o = ((size_t) t * HC + s) * E;
    const float sc = add ? 2.0f * sigm(inj[(size_t) t * ld_inj + s]) : 0.f;
    float ss = 0.f;
    for (int d = threadIdx.x; d < E; d += 256) {
        float v = rin[o + d];
        if (add) v += add[(size_t) t * E + d] * sc;
        rout[o + d] = v; ss += v * v;
    }
    const float inv = rsqrtf(bsum(ss, red) / E + eps);
    for (int d = threadIdx.x; d < E; d += 256) xn[o + d] = rout[o + d] * inv * wn[s * E + d];
}
void hc_pre(hipStream_t st, const float * rin, float * rout, const float * add, const float * inj, int ld_inj, const float * wn, float * xn,
            int n, int E, int HC, float eps) {
    hc_pre_k<<<dim3(n, HC), 256, 0, st>>>(rin, rout, add, inj, ld_inj, wn, xn, E, HC, eps);
}

__global__ void silu_rows_k(const float * __restrict__ x, int ldx, float * __restrict__ y, int ldy, int cols) {
    const int t = blockIdx.x;
    for (int i = threadIdx.x; i < cols; i += 256) y[(size_t) t * ldy + i] = silu(x[(size_t) t * ldx + i]);
}
void silu_rows(hipStream_t st, const float * x, int ldx, float * y, int ldy, int cols, int n) { silu_rows_k<<<n, 256, 0, st>>>(x, ldx, y, ldy, cols); }

__global__ void hc_mix_k(const float * __restrict__ xn, const float * __restrict__ gate, float * __restrict__ xm, int E, int HC) {
    const int t = blockIdx.y, d = blockIdx.x * 256 + threadIdx.x;
    if (d >= E) return;
    float a = 0.f;
    for (int s = 0; s < HC; ++s) { const size_t i = ((size_t) t * HC + s) * E + d; a += xn[i] * sigm(gate[i]); }
    xm[(size_t) t * E + d] = a / HC;
}
void hc_mix(hipStream_t st, const float * xn, const float * gate, float * xm, int n, int E, int HC) {
    hc_mix_k<<<pad_x((E + 255) / 256, n), 256, 0, st>>>(xn, gate, xm, E, HC);
}

__global__ void hc_init_k(float * __restrict__ res, const float * __restrict__ emb, int E, int HC) {
    const int t = blockIdx.y, d = blockIdx.x * 256 + threadIdx.x;
    if (d >= E) return;
    const float v = emb[(size_t) t * E + d];
    for (int s = 0; s < HC; ++s) res[((size_t) t * HC + s) * E + d] = v;
}
void hc_init(hipStream_t st, float * res, const float * emb, int n, int E, int HC) { hc_init_k<<<pad_x((E + 255) / 256, n), 256, 0, st>>>(res, emb, E, HC); }

// ---------------------------------------------------------------- gated delta net
// window (oldest first) cs[0..2][ch] -> outputs for n tokens -> final window to cn (may alias cs: read before written)
__global__ void gdn_conv_k(const float * __restrict__ x, int ldx, const float * cs, float * cn, const float * __restrict__ w, float * __restrict__ out,
                           int nch, int n, float * __restrict__ save_x, float * __restrict__ save_ba, int nv, int nv_dk) {
    const int ch = blockIdx.x * 256 + threadIdx.x;
    if (ch >= nch) return;
    float s0 = cs[ch], s1 = cs[nch + ch], s2 = cs[2 * nch + ch];
    const float4 ww = *(const float4 *) (w + 4 * ch);
    for (int t = 0; t < n; ++t) {
        const float xv = x[(size_t) t * ldx + ch];
        if (save_x) save_x[(size_t) t * nch + ch] = xv;
        if (save_ba && ch < 2 * nv) save_ba[(size_t) t * (2 * nv) + ch] = x[(size_t) t * ldx + nch + nv_dk + ch];
        out[(size_t) t * nch + ch] = silu(ww.x * s0 + ww.y * s1 + ww.z * s2 + ww.w * xv);
        s0 = s1; s1 = s2; s2 = xv;
    }
    cn[ch] = s0; cn[nch + ch] = s1; cn[2 * nch + ch] = s2;
}
void gdn_conv(hipStream_t st, const float * x, int ldx, const float * cs, float * cn, const float * w, float * out, int nch, int n,
              float * save_x, float * save_ba, int nv, int nv_dk) {
    gdn_conv_k<<<(nch + 255) / 256, 256, 0, st>>>(x, ldx, cs, cn, w, out, nch, n, save_x, save_ba, nv, nv_dk);
}

// Fused multi-layer GDN conv rollback: recomputes conv_state[s_out] and overwrites x_buf[0..m) in-place with conv outputs
__global__ __launch_bounds__(256) void gdn_conv_rb_k(const RbLayer * __restrict__ layers, int s_in, int s_out, int nch, int m) {
    const int ch = blockIdx.x * 256 + threadIdx.x;
    if (ch >= nch) return;
    const RbLayer L = layers[blockIdx.y];
    const float * cs = L.conv_state + (size_t) s_in * 3 * nch;
    float * cn = L.conv_state + (size_t) s_out * 3 * nch;
    float s0 = cs[ch], s1 = cs[nch + ch], s2 = cs[2 * nch + ch];
    const float4 ww = *(const float4 *) (L.conv_w + 4 * ch);
    for (int t = 0; t < m; ++t) {
        const float xv = L.x_buf[(size_t) t * nch + ch];
        L.x_buf[(size_t) t * nch + ch] = silu(ww.x * s0 + ww.y * s1 + ww.z * s2 + ww.w * xv);
        s0 = s1; s1 = s2; s2 = xv;
    }
    cn[ch] = s0; cn[nch + ch] = s1; cn[2 * nch + ch] = s2;
}

// Fused multi-layer GDN state-only advance: advances state[s_in] -> state[s_out] over m tokens using saved conv/ba (no output/norm)
template <int CPW>
__global__ __launch_bounds__(256) void gdn_rec_rb_k(const RbLayer * __restrict__ layers, int s_in, int s_out, int nch, int nk, int nv, float eps, int m) {
    constexpr int DK = 128;
    const int h = blockIdx.x, kh = h % nk, lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int c0 = blockIdx.y * 8 * CPW + w * CPW;
    const RbLayer L = layers[blockIdx.z];
    const size_t sz = (size_t) nv * DK * DK;
    const float4 * sp = (const float4 *) (L.state + (size_t) s_in * sz + (size_t) h * DK * DK) + lane;
    float4 * dp = (float4 *) (L.state + (size_t) s_out * sz + (size_t) h * DK * DK) + lane;
    float4 S[CPW];
#pragma unroll
    for (int c = 0; c < CPW; ++c) S[c] = sp[(size_t) (c0 + c) * (DK / 4)];
    const float ah = L.ssm_a[h], dth = L.dt[h];
    for (int t = 0; t < m; ++t) {
        const float * cr = L.x_buf + (size_t) t * nch;
        const float4 kk = ((const float4 *) (cr + nk * DK + kh * DK))[lane];
        const float kn = rsqrtf(wsum<32>(kk.x * kk.x + kk.y * kk.y + kk.z * kk.z + kk.w * kk.w) + eps);
        const float * ba = L.ba_buf + (size_t) t * (2 * nv);
        const float beta = sigm(ba[h]);
        float a = ba[nv + h] + dth;
        a = a > 20.0f ? a : log1pf(__expf(a));
        const float decay = __expf(a * ah);
        const float * vr = cr + 2 * nk * DK + h * DK + c0;
#pragma unroll
        for (int c = 0; c < CPW; ++c) {
            float4 sv = S[c];
            sv.x *= decay; sv.y *= decay; sv.z *= decay; sv.w *= decay;
            const float sk = wsum<32>(sv.x * kk.x + sv.y * kk.y + sv.z * kk.z + sv.w * kk.w) * kn;
            const float dl = (vr[c] - sk) * beta * kn;
            sv.x += kk.x * dl; sv.y += kk.y * dl; sv.z += kk.z * dl; sv.w += kk.w * dl;
            S[c] = sv;
        }
    }
#pragma unroll
    for (int c = 0; c < CPW; ++c) dp[(size_t) (c0 + c) * (DK / 4)] = S[c];
}
void gdn_rollback(hipStream_t st, const RbLayer * layers_d, int n_recr, int s_in, int s_out, int nch, int nk, int nv, float eps, int m) {
    if (n_recr <= 0 || m <= 0) return;
    gdn_conv_rb_k<<<dim3((nch + 255) / 256, n_recr), 256, 0, st>>>(layers_d, s_in, s_out, nch, m);
    constexpr int CPW = 4;
    gdn_rec_rb_k<CPW><<<dim3(nv, 128 / (8 * CPW), n_recr), 256, 0, st>>>(layers_d, s_in, s_out, nch, nk, nv, eps, m);
}

// Path-indexed GDN rollback for tree accept: reads x_buf[path.idx[t]] -> writes compacted conv at x_buf[t] (safe since path.idx[t] >= t)
__global__ __launch_bounds__(256) void gdn_conv_rb_path_k(const RbLayer * __restrict__ layers, int s_in, int s_out, int nch, TreePath path) {
    const int ch = blockIdx.x * 256 + threadIdx.x;
    if (ch >= nch) return;
    const RbLayer L = layers[blockIdx.y];
    const float * cs = L.conv_state + (size_t) s_in * 3 * nch;
    float * cn = L.conv_state + (size_t) s_out * 3 * nch;
    float s0 = cs[ch], s1 = cs[nch + ch], s2 = cs[2 * nch + ch];
    const float4 ww = *(const float4 *) (L.conv_w + 4 * ch);
    for (int t = 0; t < path.m; ++t) {
        const float xv = L.x_buf[(size_t) path.idx[t] * nch + ch];
        L.x_buf[(size_t) t * nch + ch] = silu(ww.x * s0 + ww.y * s1 + ww.z * s2 + ww.w * xv);
        s0 = s1; s1 = s2; s2 = xv;
    }
    cn[ch] = s0; cn[nch + ch] = s1; cn[2 * nch + ch] = s2;
}
template <int CPW>
__global__ __launch_bounds__(256) void gdn_rec_rb_path_k(const RbLayer * __restrict__ layers, int s_in, int s_out, int nch, int nk, int nv, float eps, TreePath path) {
    constexpr int DK = 128;
    const int h = blockIdx.x, kh = h % nk, lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int c0 = blockIdx.y * 8 * CPW + w * CPW;
    const RbLayer L = layers[blockIdx.z];
    const size_t sz = (size_t) nv * DK * DK;
    const float4 * sp = (const float4 *) (L.state + (size_t) s_in * sz + (size_t) h * DK * DK) + lane;
    float4 * dp = (float4 *) (L.state + (size_t) s_out * sz + (size_t) h * DK * DK) + lane;
    float4 S[CPW];
#pragma unroll
    for (int c = 0; c < CPW; ++c) S[c] = sp[(size_t) (c0 + c) * (DK / 4)];
    const float ah = L.ssm_a[h], dth = L.dt[h];
    for (int t = 0; t < path.m; ++t) {
        const float * cr = L.x_buf + (size_t) t * nch;
        const float4 kk = ((const float4 *) (cr + nk * DK + kh * DK))[lane];
        const float kn = rsqrtf(wsum<32>(kk.x * kk.x + kk.y * kk.y + kk.z * kk.z + kk.w * kk.w) + eps);
        const float * ba = L.ba_buf + (size_t) path.idx[t] * (2 * nv);
        const float beta = sigm(ba[h]);
        float a = ba[nv + h] + dth;
        a = a > 20.0f ? a : log1pf(__expf(a));
        const float decay = __expf(a * ah);
        const float * vr = cr + 2 * nk * DK + h * DK + c0;
#pragma unroll
        for (int c = 0; c < CPW; ++c) {
            float4 sv = S[c];
            sv.x *= decay; sv.y *= decay; sv.z *= decay; sv.w *= decay;
            const float sk = wsum<32>(sv.x * kk.x + sv.y * kk.y + sv.z * kk.z + sv.w * kk.w) * kn;
            const float dl = (vr[c] - sk) * beta * kn;
            sv.x += kk.x * dl; sv.y += kk.y * dl; sv.z += kk.z * dl; sv.w += kk.w * dl;
            S[c] = sv;
        }
    }
#pragma unroll
    for (int c = 0; c < CPW; ++c) dp[(size_t) (c0 + c) * (DK / 4)] = S[c];
}
void gdn_rollback_path(hipStream_t st, const RbLayer * layers_d, int n_recr, int s_in, int s_out, int nch, int nk, int nv, float eps, TreePath path) {
    if (n_recr <= 0 || path.m <= 0) return;
    gdn_conv_rb_path_k<<<dim3((nch + 255) / 256, n_recr), 256, 0, st>>>(layers_d, s_in, s_out, nch, path);
    constexpr int CPW = 4;
    gdn_rec_rb_path_k<CPW><<<dim3(nv, 128 / (8 * CPW), n_recr), 256, 0, st>>>(layers_d, s_in, s_out, nch, nk, nv, eps, path);
}

// Compact accepted tree branch KV rows in-place: pos0 + path.idx[k] -> pos0 + k (safe since path.idx[k] >= k)
__global__ __launch_bounds__(256) void kv_compact_k(KvLayers kv, int pos0, unsigned kb, unsigned vb, int nkv, TreePath path) {
    const int la = blockIdx.x;
    const unsigned krow = (unsigned) nkv * kb, vrow = (unsigned) nkv * vb;
    uint8_t * kc = kv.kc[la], * vc = kv.vc[la];
    for (int t = 1; t < path.m; ++t) {
        const int src = path.idx[t];
        if (src != t) {
            const uint4 * ks = (const uint4 *) (kc + (size_t) (pos0 + src) * krow);
            uint4 * kd = (uint4 *) (kc + (size_t) (pos0 + t) * krow);
            for (unsigned i = threadIdx.x; i < krow / 16; i += 256) kd[i] = ks[i];
            const uint4 * vs = (const uint4 *) (vc + (size_t) (pos0 + src) * vrow);
            uint4 * vd = (uint4 *) (vc + (size_t) (pos0 + t) * vrow);
            for (unsigned i = threadIdx.x; i < vrow / 16; i += 256) vd[i] = vs[i];
        }
        __syncthreads();
    }
}
void kv_compact(hipStream_t st, KvLayers kv, int pos0, unsigned kb, unsigned vb, int nkv, TreePath path) {
    if (kv.n_attn <= 0 || path.m <= 1) return;
    bool need = false;
    for (int t = 1; t < path.m; ++t) if (path.idx[t] != t) { need = true; break; }
    if (!need) return;
    kv_compact_k<<<kv.n_attn, 256, 0, st>>>(kv, pos0, kb, vb, nkv, path);
}

// Copy accepted tree branch DFlash2 features into the feature ring
__global__ __launch_bounds__(256) void feat_compact_k(const float * __restrict__ src, float * __restrict__ dst,
                                                      int pos0, int ntap_e, int fr_mask, TreePath path) {
    const int t = blockIdx.x;
    const float4 * s = (const float4 *) (src + (size_t) path.idx[t] * ntap_e);
    float4 * d = (float4 *) (dst + (size_t) ((pos0 + t) & fr_mask) * ntap_e);
    for (int i = threadIdx.x; i < ntap_e / 4; i += 256) d[i] = s[i];
}
void feat_compact(hipStream_t st, const float * tree_feat, float * feat_ring, int pos0, int ntap_e, int fr_mask, TreePath path) {
    if (!tree_feat || !feat_ring || path.m <= 0) return;
    feat_compact_k<<<path.m, 256, 0, st>>>(tree_feat, feat_ring, pos0, ntap_e, fr_mask, path);
}

// one block per v head; wave w owns state columns j in [16w, 16w+16), lane the rows i in [4 lane, 4 lane + 4)
__global__ __launch_bounds__(256) void gdn_rec_k(const float * __restrict__ conv, int nch, const float * __restrict__ big, int ldb,
                                                 const float * __restrict__ dt, const float * __restrict__ ssm_a, const float * __restrict__ sin,
                                                 float * __restrict__ sout, const float * __restrict__ nw, float * __restrict__ out, int nk, int nv,
                                                 float eps, int n) {
    constexpr int DK = 128;
    __shared__ float so[DK]; __shared__ float red[32];
    const int h = blockIdx.x, kh = h % nk, lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const float4 * sp = (const float4 *) (sin + (size_t) h * DK * DK) + lane;
    float4 * dp = (float4 *) (sout + (size_t) h * DK * DK) + lane;
    float4 S[16];
#pragma unroll
    for (int c = 0; c < 16; ++c) S[c] = sp[(size_t) (16 * w + c) * (DK / 4)];
    const float hs = rsqrtf((float) DK);
    for (int t = 0; t < n; ++t) {
        const float * cr = conv + (size_t) t * nch;
        const float4 q = ((const float4 *) (cr + kh * DK))[lane];
        const float4 kk = ((const float4 *) (cr + nk * DK + kh * DK))[lane];
        const float qn = rsqrtf(wsum<32>(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w) + eps);
        const float kn = rsqrtf(wsum<32>(kk.x * kk.x + kk.y * kk.y + kk.z * kk.z + kk.w * kk.w) + eps);
        const float * br = big + (size_t) t * ldb;
        const float * ba = br + nch + nv * DK;
        const float beta = sigm(ba[h]);
        float a = ba[nv + h] + dt[h];
        a = a > 20.0f ? a : log1pf(__expf(a));
        const float decay = __expf(a * ssm_a[h]);
        const float * vr = cr + 2 * nk * DK + h * DK + 16 * w;
#pragma unroll
        for (int c = 0; c < 16; ++c) {
            float4 sv = S[c];
            sv.x *= decay; sv.y *= decay; sv.z *= decay; sv.w *= decay;
            const float sk = wsum<32>(sv.x * kk.x + sv.y * kk.y + sv.z * kk.z + sv.w * kk.w) * kn;
            const float dl = (vr[c] - sk) * beta * kn;
            sv.x += kk.x * dl; sv.y += kk.y * dl; sv.z += kk.z * dl; sv.w += kk.w * dl;
            const float o = wsum<32>(sv.x * q.x + sv.y * q.y + sv.z * q.z + sv.w * q.w) * qn;
            S[c] = sv;
            if (lane == 0) so[16 * w + c] = o * hs;
        }
        __syncthreads();
        const float ov = threadIdx.x < DK ? so[threadIdx.x] : 0.f;
        const float inv = rsqrtf(bsum(ov * ov, red) / DK + eps);
        if (threadIdx.x < DK) {
            const float z = br[nch + h * DK + threadIdx.x];
            out[(size_t) t * nv * DK + h * DK + threadIdx.x] = ov * inv * nw[threadIdx.x] * sigm(z);
        }
        __syncthreads();
    }
#pragma unroll
    for (int c = 0; c < 16; ++c) dp[(size_t) (16 * w + c) * (DK / 4)] = S[c];
}
// Column-split recurrence: the delta rule updates each value column j of a head's state independently given the
// token's q, k, v, so block (h, cs) owns columns [cs * 8 * CPW, +8 * CPW) and wave w CPW of them. gdn_rec_k had 32
// blocks for the whole GPU, 16 columns per wave and two block barriers per token (for the output norm over the
// head's 128 columns); here 4x the blocks, 4 columns per wave and no barrier: the waves run their token loops freely.
// Writes the unnormalised o * hs; gdn_norm_k applies the head norm and the gate afterwards.
template <int CPW>
__global__ __launch_bounds__(256) void gdn_rec_cs_k(const float * __restrict__ conv, int nch, const float * __restrict__ big, int ldb,
                                                    const float * __restrict__ dt, const float * __restrict__ ssm_a, const float * __restrict__ sin,
                                                    float * __restrict__ sout, float * __restrict__ out, int nk, int nv, float eps, int n) {
    constexpr int DK = 128;
    const int h = blockIdx.x, kh = h % nk, lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int c0 = blockIdx.y * 8 * CPW + w * CPW;   // this wave's first column
    const float4 * sp = (const float4 *) (sin + (size_t) h * DK * DK) + lane;
    float4 * dp = (float4 *) (sout + (size_t) h * DK * DK) + lane;
    float4 S[CPW];
#pragma unroll
    for (int c = 0; c < CPW; ++c) S[c] = sp[(size_t) (c0 + c) * (DK / 4)];
    const float hs = rsqrtf((float) DK), ah = ssm_a[h], dth = dt[h];
    for (int t = 0; t < n; ++t) {
        const float * cr = conv + (size_t) t * nch;
        const float4 q = ((const float4 *) (cr + kh * DK))[lane];
        const float4 kk = ((const float4 *) (cr + nk * DK + kh * DK))[lane];
        const float qn = rsqrtf(wsum<32>(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w) + eps);
        const float kn = rsqrtf(wsum<32>(kk.x * kk.x + kk.y * kk.y + kk.z * kk.z + kk.w * kk.w) + eps);
        const float * ba = big + (size_t) t * ldb + nch + nv * DK;
        const float beta = sigm(ba[h]);
        float a = ba[nv + h] + dth;
        a = a > 20.0f ? a : log1pf(__expf(a));
        const float decay = __expf(a * ah);
        const float * vr = cr + 2 * nk * DK + h * DK + c0;
        float * op = out + (size_t) t * nv * DK + h * DK + c0;
#pragma unroll
        for (int c = 0; c < CPW; ++c) {
            float4 sv = S[c];
            sv.x *= decay; sv.y *= decay; sv.z *= decay; sv.w *= decay;
            const float sk = wsum<32>(sv.x * kk.x + sv.y * kk.y + sv.z * kk.z + sv.w * kk.w) * kn;
            const float dl = (vr[c] - sk) * beta * kn;
            sv.x += kk.x * dl; sv.y += kk.y * dl; sv.z += kk.z * dl; sv.w += kk.w * dl;
            const float o = wsum<32>(sv.x * q.x + sv.y * q.y + sv.z * q.z + sv.w * q.w) * qn;
            S[c] = sv;
            if (lane == 0) op[c] = o * hs;
        }
    }
#pragma unroll
    for (int c = 0; c < CPW; ++c) dp[(size_t) (c0 + c) * (DK / 4)] = S[c];
}
// in place: out[t][h][:] = o * rsqrt(mean(o^2) + eps) * nw * sigmoid(z), one block of 128 threads per (token, head)
__global__ __launch_bounds__(128) void gdn_norm_k(const float * __restrict__ big, int ldb, int nch, const float * __restrict__ nw,
                                                  float * __restrict__ out, int nv, float eps) {
    constexpr int DK = 128;
    __shared__ float red[32];
    const int t = blockIdx.x / nv, h = blockIdx.x % nv, d = threadIdx.x;
    float * o = out + (size_t) t * nv * DK + h * DK;
    const float ov = o[d];
    const float inv = rsqrtf(bsum(ov * ov, red) / DK + eps);
    o[d] = ov * inv * nw[d] * sigm(big[(size_t) t * ldb + nch + h * DK + d]);
}
static int g_gdn_split = -1;   // -1: from AE_GDN_SPLIT (default on), 0: gdn_rec_k, 1: column split
void gdn_split_mode(int m) { g_gdn_split = m; }

void gdn_rec(hipStream_t st, const float * conv, int nch, const float * big, int ldb, const float * dt, const float * a, const float * sin,
             float * sout, const float * nw, float * out, int nk, int nv, float eps, int n) {
    if (g_gdn_split < 0) g_gdn_split = !(getenv("AE_GDN_SPLIT") && atoi(getenv("AE_GDN_SPLIT")) == 0);
    if (g_gdn_split == 1) {
        constexpr int CPW = 4;
        gdn_rec_cs_k<CPW><<<dim3(nv, 128 / (8 * CPW)), 256, 0, st>>>(conv, nch, big, ldb, dt, a, sin, sout, out, nk, nv, eps, n);
        gdn_norm_k<<<n * nv, 128, 0, st>>>(big, ldb, nch, nw, out, nv, eps);
        return;
    }
    gdn_rec_k<<<nv, 256, 0, st>>>(conv, nch, big, ldb, dt, a, sin, sout, nw, out, nk, nv, eps, n);
}

// ---------------------------------------------------------------- attention
__global__ __launch_bounds__(256) void attn_prep_k(const float * __restrict__ qkv, int ld, const float * __restrict__ qnw,
                                                   const float * __restrict__ knw, float * __restrict__ qo, uint8_t * __restrict__ kc,
                                                   uint8_t * __restrict__ vc, int tk, int tv, int pos0, int nh, int nkv, int nrot, float base, float eps,
                                                   const int * __restrict__ rp) {
    constexpr int HD = 256;
    __shared__ float red[32]; __shared__ float buf[HD];
    const int t = blockIdx.x, b = blockIdx.y, d = threadIdx.x, pos = pos0 + t;
    const float * r = qkv + (size_t) t * ld;
    if (b >= nh + nkv) {
        const int gg = b - nh - nkv;
        kv_store(vc + ((size_t) pos * nkv + gg) * kv_row_bytes(tv), tv, d, r[nh * 2 * HD + nkv * HD + gg * HD + d]);
        return;
    }
    const bool isq = b < nh;
    float v = isq ? r[b * 2 * HD + d] : r[nh * 2 * HD + (b - nh) * HD + d];
    const float inv = rsqrtf(bsum(v * v, red) / HD + eps);
    v = v * inv * (isq ? qnw[d] : knw[d]);
    buf[d] = v;
    __syncthreads();
    if (d < nrot) {
        const int half = nrot / 2, i = d % half;
        const float th = (rp ? rp[3 * t + i % 3] : pos) * powf(base, -2.0f * i / nrot);
        float sn, cs; sincosf(th, &sn, &cs);
        const float x0 = buf[i], x1 = buf[i + half];
        v = d < half ? x0 * cs - x1 * sn : x0 * sn + x1 * cs;
    }
    if (isq) qo[((size_t) t * nh + b) * HD + d] = v;
    else kv_store(kc + ((size_t) pos * nkv + (b - nh)) * kv_row_bytes(tk), tk, d, v);
}
void attn_prep(hipStream_t st, const float * qkv, int ld, const float * qnw, const float * knw, float * q, uint8_t * kc, uint8_t * vc,
               int tk, int tv, int pos0, int n, int nh, int nkv, int hd, int nrot, float base, float eps, const int * rp) {
    if (hd != 256) abort();
    attn_prep_k<<<dim3(n, nh + 2 * nkv), 256, 0, st>>>(qkv, ld, qnw, knw, q, kc, vc, tk, tv, pos0, nh, nkv, nrot, base, eps, rp);
}

// one wave per (head, token): online softmax over the cache positions [0, pos0 + t]
__global__ __launch_bounds__(256) void attn_k(const float * __restrict__ q, const uint8_t * __restrict__ kc, const uint8_t * __restrict__ vc,
                                              int tk, int tv, const float * __restrict__ qkv, int ld, float * __restrict__ out, int pos0, int n,
                                              int nh, int nkv) {
    constexpr int HD = 256, PL = HD / 32;
    const int h = blockIdx.x, lane = threadIdx.x & 31, t = blockIdx.y * 8 + (threadIdx.x >> 5);
    if (t >= n) return;
    const int gq = h / (nh / nkv), np = pos0 + t + 1;
    const float scale = rsqrtf((float) HD);
    float qr[PL], acc[PL];
#pragma unroll
    for (int i = 0; i < PL; ++i) { qr[i] = q[((size_t) t * nh + h) * HD + lane * PL + i] * scale; acc[i] = 0.f; }
    float m = -FLT_MAX, l = 0.f;
    const unsigned kb = kv_row_bytes(tk), vb = kv_row_bytes(tv);
    for (int p = 0; p < np; ++p) {
        float kv[PL];
        kv_load8(kc + ((size_t) p * nkv + gq) * kb, tk, lane, kv);
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < PL; ++i) s += qr[i] * kv[i];
        s = dsum<32>(s);
        const float mn = fmaxf(m, s), c0 = __expf(m - mn), e = __expf(s - mn);
        l = l * c0 + e;
        kv_load8(vc + ((size_t) p * nkv + gq) * vb, tv, lane, kv);
#pragma unroll
        for (int i = 0; i < PL; ++i) acc[i] = acc[i] * c0 + e * kv[i];
        m = mn;
    }
    const float * gr = qkv + (size_t) t * ld + h * 2 * HD + HD;
#pragma unroll
    for (int i = 0; i < PL; ++i) out[((size_t) t * nh + h) * HD + lane * PL + i] = acc[i] / l * sigm(gr[lane * PL + i]);
}
// split-KV (flash-decoding) for few tokens over a long cache: attn_k gives each (head, token) one wave that walks every
// cache position serially, so a 16-token verify at 10k context had 32 blocks on the GPU and cost ~60 ms over the 10
// attention layers. Here block z covers cache positions [z * chunk, (z + 1) * chunk) of every token's causal range and
// writes the unnormalised partial (acc[HD], running max m, sum l); attn_combine_k merges the splits.
constexpr int ATT_SPLIT_MAX = 32, ATT_SPLIT_NMAX = 32, ATT_PART = 256 + 2;
__global__ __launch_bounds__(256) void attn_split_k(const float * __restrict__ q, const uint8_t * __restrict__ kc, const uint8_t * __restrict__ vc,
                                                    int tk, int tv, float * __restrict__ part, int pos0, int n, int nh, int nkv, int chunk) {
    constexpr int HD = 256, PL = HD / 32;
    const int h = blockIdx.x, lane = threadIdx.x & 31, t = blockIdx.y * 8 + (threadIdx.x >> 5), z = blockIdx.z;
    if (t >= n) return;
    const int gq = h / (nh / nkv), np = pos0 + t + 1;
    const int p0 = z * chunk, p1 = min(np, p0 + chunk);
    float * pr = part + (((size_t) z * n + t) * nh + h) * ATT_PART;
    float acc[PL];
#pragma unroll
    for (int i = 0; i < PL; ++i) acc[i] = 0.f;
    float m = -FLT_MAX, l = 0.f;
    if (p0 < p1) {
        const float scale = rsqrtf((float) HD);
        float qr[PL];
#pragma unroll
        for (int i = 0; i < PL; ++i) qr[i] = q[((size_t) t * nh + h) * HD + lane * PL + i] * scale;
        const unsigned kb = kv_row_bytes(tk), vb = kv_row_bytes(tv);
        for (int p = p0; p < p1; ++p) {
            float kv[PL];
            kv_load8(kc + ((size_t) p * nkv + gq) * kb, tk, lane, kv);
            float sc = 0.f;
#pragma unroll
            for (int i = 0; i < PL; ++i) sc += qr[i] * kv[i];
            sc = dsum<32>(sc);
            const float mn = fmaxf(m, sc), c0 = __expf(m - mn), e = __expf(sc - mn);
            l = l * c0 + e;
            kv_load8(vc + ((size_t) p * nkv + gq) * vb, tv, lane, kv);
#pragma unroll
            for (int i = 0; i < PL; ++i) acc[i] = acc[i] * c0 + e * kv[i];
            m = mn;
        }
    }
#pragma unroll
    for (int i = 0; i < PL; ++i) pr[lane * PL + i] = acc[i];
    if (lane == 0) { pr[HD] = m; pr[HD + 1] = l; }
}
// one block per (token, head), one thread per dimension
__global__ __launch_bounds__(256) void attn_combine_k(const float * __restrict__ part, int ns, const float * __restrict__ qkv, int ld,
                                                      float * __restrict__ out, int n, int nh) {
    constexpr int HD = 256;
    const int t = blockIdx.x / nh, h = blockIdx.x % nh, d = threadIdx.x;
    const size_t stride = (size_t) n * nh * ATT_PART;
    const float * p = part + ((size_t) t * nh + h) * ATT_PART;
    float M = -FLT_MAX;
    for (int z = 0; z < ns; ++z) M = fmaxf(M, p[z * stride + HD]);
    float L = 0.f, o = 0.f;
    for (int z = 0; z < ns; ++z) {
        const float * pz = p + z * stride;
        if (pz[HD + 1] == 0.f) continue;   // empty split (beyond this token's causal range)
        const float w = __expf(pz[HD] - M);
        L += pz[HD + 1] * w; o += pz[d] * w;
    }
    const float g = qkv[(size_t) t * ld + h * 2 * HD + HD + d];
    out[((size_t) t * nh + h) * HD + d] = o / L * sigm(g);
}
// GQA-grouped attention: one wave = one token's G = nh / nkv query heads, which share kv head g. Per cache position
// the K and V rows are dequantized once (not once per head), the G partial dot products are reduced together by one
// butterfly (9 cross-lane steps for 8 heads, instead of 5 per head) and broadcast with readlane, and a head's running
// max is rescaled only when it rises (uniform branch). About 3x fewer instructions per (head, position) than attn_k,
// which ran at ~6% of the fp32 peak. part == nullptr: write the output; else the unnormalised partials of split z.
__device__ __forceinline__ float rdl(float v, int l) { return __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), l)); }
template <int G>
__global__ __launch_bounds__(256) void attn_g_k(const float * __restrict__ q, const uint8_t * __restrict__ kc, const uint8_t * __restrict__ vc,
                                                int tk, int tv, const float * __restrict__ qkv, int ld, float * __restrict__ out,
                                                float * __restrict__ part, int pos0, int n, int nh, int nkv, int chunk,
                                                const int * __restrict__ sel_pos, int n_sel) {
    static_assert(G == 8, "the butterfly below reduces 8 heads");
    constexpr int HD = 256, PL = HD / 32;
    const int g = blockIdx.x, lane = threadIdx.x & 31, t = blockIdx.y * 8 + (threadIdx.x >> 5), z = blockIdx.z;
    if (t >= n) return;
    const int np = sel_pos ? n_sel : (pos0 + t + 1);
    const int lim_pos = pos0 + t;
    const int p0 = z * chunk, p1 = min(np, p0 + chunk);
    const float scale = rsqrtf((float) HD);
    float qr[G][PL], acc[G][PL], m[G], l[G];
#pragma unroll
    for (int r = 0; r < G; ++r) {
        m[r] = -FLT_MAX; l[r] = 0.f;
#pragma unroll
        for (int i = 0; i < PL; ++i) { qr[r][i] = q[((size_t) t * nh + g * G + r) * HD + lane * PL + i] * scale; acc[r][i] = 0.f; }
    }
    const unsigned kb = kv_row_bytes(tk), vb = kv_row_bytes(tv);
    const bool b4 = lane & 16, b3 = lane & 8, b2 = lane & 4;
    for (int idx = p0; idx < p1; ++idx) {
        const int p = sel_pos ? sel_pos[idx] : idx;
        if (sel_pos && p > lim_pos) continue;
        float kr[PL], vr[PL];
        kv_load8(kc + ((size_t) p * nkv + g) * kb, tk, lane, kr);
        kv_load8(vc + ((size_t) p * nkv + g) * vb, tv, lane, vr);
        float s[G];
#pragma unroll
        for (int r = 0; r < G; ++r) {
            float a = 0.f;
#pragma unroll
            for (int i = 0; i < PL; ++i) a += qr[r][i] * kr[i];
            s[r] = a;
        }
        // butterfly: after it, lane L holds the full sum of head ((L >> 4) & 1) * 4 + ((L >> 3) & 1) * 2 + ((L >> 2) & 1)
        float u4[4], u2[2];
#pragma unroll
        for (int j = 0; j < 4; ++j) u4[j] = (b4 ? s[j + 4] : s[j]) + xsh<16>(b4 ? s[j] : s[j + 4]);
#pragma unroll
        for (int j = 0; j < 2; ++j) u2[j] = (b3 ? u4[j + 2] : u4[j]) + xsh<8>(b3 ? u4[j] : u4[j + 2]);
        float v = (b2 ? u2[1] : u2[0]) + xsh<4>(b2 ? u2[0] : u2[1]);
        v += xsh<2>(v); v += xsh<1>(v);
#pragma unroll
        for (int r = 0; r < G; ++r) {
            const float sc = rdl(v, (((r >> 2) & 1) << 4) | (((r >> 1) & 1) << 3) | ((r & 1) << 2));
            if (sc > m[r]) {   // uniform: sc and m[r] are the same in every lane
                const float c = __expf(m[r] - sc);
                l[r] *= c;
#pragma unroll
                for (int i = 0; i < PL; ++i) acc[r][i] *= c;
                m[r] = sc;
            }
            const float e = __expf(sc - m[r]);
            l[r] += e;
#pragma unroll
            for (int i = 0; i < PL; ++i) acc[r][i] += e * vr[i];
        }
    }
#pragma unroll
    for (int r = 0; r < G; ++r) {
        const int h = g * G + r;
        if (part) {
            float * pr = part + (((size_t) z * n + t) * nh + h) * ATT_PART;
#pragma unroll
            for (int i = 0; i < PL; ++i) pr[lane * PL + i] = acc[r][i];
            if (lane == 0) { pr[HD] = m[r]; pr[HD + 1] = l[r]; }
        } else {
            const float * gr = qkv + (size_t) t * ld + h * 2 * HD + HD;
#pragma unroll
            for (int i = 0; i < PL; ++i) out[((size_t) t * nh + h) * HD + lane * PL + i] = acc[r][i] / l[r] * sigm(gr[lane * PL + i]);
        }
    }
}
static int g_att_group = -1;   // -1: from AE_ATTN_GROUP (default on), 0: per-head kernels, 1: grouped
void attn_group_mode(int m) { g_att_group = m; }

static float * g_att = nullptr;
static int g_att_mode = -1;   // -1: auto, 0: never split, 1: always split (tests)
void attn_split_mode(int m) { g_att_mode = m; }

void attn_reserve() {   // once, 8.4 MB: [ATT_SPLIT_MAX][ATT_SPLIT_NMAX][nh <= 16][HD + 2]
    if (!g_att && hipMalloc(&g_att, sizeof(float) * ATT_SPLIT_MAX * ATT_SPLIT_NMAX * 16 * ATT_PART) != hipSuccess) g_att = nullptr;
}
void attn(hipStream_t st, const float * q, const uint8_t * kc, const uint8_t * vc, int tk, int tv, const float * qkv, int ld, float * out,
          int pos0, int n, int nh, int nkv, int hd, const int * sel_pos, int n_sel) {
    if (hd != 256) abort();
    const int npmax = sel_pos ? n_sel : (pos0 + n);
    if (g_att_group < 0) g_att_group = !(getenv("AE_ATTN_GROUP") && atoi(getenv("AE_ATTN_GROUP")) == 0);
    const bool grouped = (sel_pos != nullptr || g_att_group == 1) && nkv > 0 && nh == 8 * nkv;
    const int min_np = grouped ? 256 : 1024, per = grouped ? 128 : 256;
    int ns = 1;
    if (n <= ATT_SPLIT_NMAX && g_att_mode != 0 && (g_att_mode == 1 || npmax >= min_np))
        ns = std::clamp((npmax + per - 1) / per, 2, ATT_SPLIT_MAX);
    if (ns > 1 && !g_att) attn_reserve();
    if (ns > 1 && (!g_att || nh > 16)) ns = 1;
    if (ns <= 1) {
        if (grouped) attn_g_k<8><<<dim3(nkv, (n + 7) / 8, 1), 256, 0, st>>>(q, kc, vc, tk, tv, qkv, ld, out, nullptr, pos0, n, nh, nkv, npmax, sel_pos, n_sel);
        else attn_k<<<dim3(nh, (n + 7) / 8), 256, 0, st>>>(q, kc, vc, tk, tv, qkv, ld, out, pos0, n, nh, nkv);
        return;
    }
    const int chunk = (npmax + ns - 1) / ns;
    if (grouped) attn_g_k<8><<<dim3(nkv, (n + 7) / 8, ns), 256, 0, st>>>(q, kc, vc, tk, tv, qkv, ld, out, g_att, pos0, n, nh, nkv, chunk, sel_pos, n_sel);
    else attn_split_k<<<dim3(nh, (n + 7) / 8, ns), 256, 0, st>>>(q, kc, vc, tk, tv, g_att, pos0, n, nh, nkv, chunk);
    attn_combine_k<<<n * nh, 256, 0, st>>>(g_att, ns, qkv, ld, out, n, nh);
}

// ---------------------------------------------------------------- QSA Lightning Indexer (kpool=4, top-512 pools = 2048 pos)
namespace {
constexpr int QSA_H = 4, QSA_D = 128, QSA_KP = 4, QSA_TOPP = 512, QSA_RAW = 64;

__device__ __forceinline__ float qsa_rms_rope128(float v, const float * nw, int t, int pos, int nrot, float base, float eps, float * sh,
                                                 const int * rp = nullptr) {
    float sq = v * v;
    sq += __shfl_xor(sq, 1, 32); sq += __shfl_xor(sq, 2, 32);
    sq += __shfl_xor(sq, 4, 32); sq += __shfl_xor(sq, 8, 32); sq += __shfl_xor(sq, 16, 32);
    const int w = t >> 5, l = t & 31;
    if (l == 0) sh[w] = sq;
    __syncthreads();
    const float tot = sh[0] + sh[1] + sh[2] + sh[3];
    v = v * rsqrtf(tot / (float) QSA_D + eps) * nw[t];
    sh[4 + t] = v;
    __syncthreads();
    if (t < nrot) {
        const int half = nrot / 2, i = t % half;
        const float th = (float) (rp ? rp[i % 3] : pos) * powf(base, -2.0f * (float) i / (float) nrot);
        float sn, cs; sincosf(th, &sn, &cs);
        const float x0 = sh[4 + i], x1 = sh[4 + i + half];
        v = t < half ? x0 * cs - x1 * sn : x0 * sn + x1 * cs;
    }
    __syncthreads();
    return v;
}
}  // namespace

__global__ __launch_bounds__(128)
void qsa_q_norm_rope_k(float * __restrict__ qk, int ld, const float * __restrict__ qn,
                       int pos0, int n, int nrot, float base, float eps, const int * __restrict__ rp) {
    __shared__ float sh[4 + QSA_D];
    const int b = blockIdx.x, tok = b / QSA_H, h = b % QSA_H, t = threadIdx.x;
    if (tok >= n) return;
    float * row = qk + (size_t) tok * ld + h * QSA_D;
    row[t] = qsa_rms_rope128(row[t], qn, t, pos0 + tok, nrot, base, eps, sh, rp ? rp + 3 * tok : nullptr);
}

__global__ __launch_bounds__(128)
void qsa_pool_update_k(const float * __restrict__ qk, int ld, const float * __restrict__ kn,
                       __half * __restrict__ kp, const __half * __restrict__ kraw,
                       int pos0, int n, int p_first, int n_new_p, int nrot, float base, float eps,
                       const int * __restrict__ rp) {
    __shared__ float sh[4 + QSA_D];
    const int pi = blockIdx.x, t = threadIdx.x;
    if (pi >= n_new_p) return;
    const int p = p_first + pi;
    float sum = 0.f;
#pragma unroll
    for (int j = 0; j < QSA_KP; ++j) {
        const int pos = p * QSA_KP + j;
        if (pos >= pos0) sum += qk[(size_t) (pos - pos0) * ld + QSA_H * QSA_D + t];
        else sum += __half2float(kraw[(size_t) (pos & (QSA_RAW - 1)) * QSA_D + t]);
    }
    const float v = qsa_rms_rope128(sum * 0.25f, kn, t, p * QSA_KP, nrot, base, eps, sh, rp ? rp + 3 * (p * QSA_KP - pos0) : nullptr);
    kp[(size_t) p * QSA_D + t] = __float2half(v);
}

__global__ __launch_bounds__(128)
void qsa_save_raw_k(const float * __restrict__ qk, int ld, __half * __restrict__ kraw, int pos0, int n, int start_i) {
    const int i = start_i + blockIdx.x, t = threadIdx.x;
    if (i >= n) return;
    const int pos = pos0 + i;
    kraw[(size_t) (pos & (QSA_RAW - 1)) * QSA_D + t] = __float2half(qk[(size_t) i * ld + QSA_H * QSA_D + t]);
}

void qsa_prep_pool(hipStream_t st, float * idx_qk, int ld, const float * qn, const float * kn, __half * kp, __half * kraw,
                   int pos0, int n, int nrot, float base, float eps, const int * rp) {
    if (n <= 0) return;
    // 1. Finalize any pools whose 4th member (4p+3) lies in [pos0, pos0 + n) BEFORE overwriting kraw ring
    const int p_first = pos0 / QSA_KP;
    const int p_end = (pos0 + n) / QSA_KP;
    const int n_new_p = p_end - p_first;
    if (n_new_p > 0)
        qsa_pool_update_k<<<n_new_p, 128, 0, st>>>(idx_qk, ld, kn, kp, kraw, pos0, n, p_first, n_new_p, nrot, base, eps, rp);
    // 2. Save up to last QSA_RAW raw keys into kraw ring
    const int keep = std::min(n, QSA_RAW);
    qsa_save_raw_k<<<keep, 128, 0, st>>>(idx_qk, ld, kraw, pos0, n, n - keep);
    // 3. Norm + RoPE idx_q in place (needed when scoring wide verify)
    if (pos0 / QSA_KP > QSA_TOPP && n <= 64)
        qsa_q_norm_rope_k<<<n * QSA_H, 128, 0, st>>>(idx_qk, ld, qn, pos0, n, nrot, base, eps, rp);
}

__global__ __launch_bounds__(256)
void qsa_score_batch_k(const float * __restrict__ idx_q, int ld, const __half * __restrict__ kp,
                       float * __restrict__ scores, unsigned * __restrict__ hist0, int nt, int n_pool) {
    using h8 = _Float16 __attribute__((ext_vector_type(8)));
    using f8 = float __attribute__((ext_vector_type(8)));
    __shared__ unsigned lh[256];
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    lh[tid] = 0u;
    __syncthreads();
    const int l16 = lane & 15, kh8 = (lane >> 4) * 8;
    const int nq = nt * QSA_H;
    constexpr float inv_sq = 0.08838834764831845f;
    const int stride = gridDim.x * 8 * 16;
    for (int p0 = (blockIdx.x * 8 + w) * 16; p0 < n_pool; p0 += stride) {
        const int p = p0 + l16;
        const bool valid = p < n_pool;
        const _Float16 * krow = valid ? (const _Float16 *) (kp + (size_t) p * QSA_D) : nullptr;
        h8 kb[8];
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            if (valid) kb[ks] = *(const h8 *) (krow + ks * 16 + kh8);
            else { for (int j = 0; j < 8; ++j) kb[ks][j] = (_Float16) 0.f; }
        }
        float best = 0.f;
        for (int rbase = 0; rbase < nq; rbase += 16) {
            f8 a = {0,0,0,0,0,0,0,0};
            const int r = rbase + l16;
            const int tok = r / QSA_H, hh = r % QSA_H;
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                h8 qa;
                const int d0 = ks * 16 + kh8;
                if (r < nq) {
                    const float * qr = idx_q + (size_t) tok * ld + hh * QSA_D + d0;
                    for (int j = 0; j < 8; ++j) qa[j] = (_Float16) qr[j];
                } else {
                    for (int j = 0; j < 8; ++j) qa[j] = (_Float16) 0.f;
                }
                a = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(qa, kb[ks], a);
            }
            const float s0 = fmaxf(a[0], 0.f) + fmaxf(a[1], 0.f) + fmaxf(a[2], 0.f) + fmaxf(a[3], 0.f);
            const float s1 = fmaxf(a[4], 0.f) + fmaxf(a[5], 0.f) + fmaxf(a[6], 0.f) + fmaxf(a[7], 0.f);
            best = fmaxf(best, fmaxf(s0, s1));
        }
        best = fmaxf(best, __shfl_xor(best, 16, 32)) * inv_sq;
        if (lane < 16 && valid) {
            scores[p] = best;
            const unsigned k = best > 0.f ? __float_as_uint(best) : 0u;
            atomicAdd(&lh[(k >> 23) & 255u], 1u);
        }
    }
    __syncthreads();
    if (lh[tid]) atomicAdd(&hist0[tid], lh[tid]);
}

__global__ __launch_bounds__(256)
void qsa_select_batch_k(const float * __restrict__ scores, const unsigned * __restrict__ hist0,
                        int * __restrict__ sel_pos, int * __restrict__ n_sel_out,
                        int n_pool, int pos0, int nt) {
    __shared__ unsigned sh_h[256], sh_cut0, sh_cut1, sh_above0, sh_cnt;
    const int t = threadIdx.x;
    sh_h[t] = hist0[t];
    __syncthreads();
    if (t == 0) {
        unsigned acc = 0; int b0 = 0;
        for (int b = 255; b >= 0; --b) {
            if (acc + sh_h[b] >= (unsigned) QSA_TOPP) { b0 = b; break; }
            acc += sh_h[b];
        }
        sh_cut0 = (unsigned) b0; sh_above0 = acc;
    }
    __syncthreads();
    const unsigned c0 = sh_cut0;
    sh_h[t] = 0;
    __syncthreads();
    for (int p = t; p < n_pool; p += 256) {
        const float s = scores[p];
        const unsigned k = s > 0.f ? __float_as_uint(s) : 0u;
        if (((k >> 23) & 255u) == c0) atomicAdd(&sh_h[(k >> 15) & 255u], 1u);
    }
    __syncthreads();
    if (t == 0) {
        unsigned acc = sh_above0; int b1 = 0;
        for (int b = 255; b >= 0; --b) {
            if (acc + sh_h[b] >= (unsigned) QSA_TOPP) { b1 = b; break; }
            acc += sh_h[b];
        }
        sh_cut1 = (unsigned) b1; sh_cnt = 0;
    }
    __syncthreads();
    const unsigned cut_key = (c0 << 23) | (sh_cut1 << 15);
    const unsigned cut_hi = cut_key + (1u << 15);
    for (int p = t; p < n_pool; p += 256) {
        const float s = scores[p];
        const unsigned k = s > 0.f ? __float_as_uint(s) : 0u;
        if (k >= cut_hi) {
            const unsigned slot = atomicAdd(&sh_cnt, 1u);
            if (slot < (unsigned) QSA_TOPP) {
                const int base = p * QSA_KP;
                sel_pos[slot * 4 + 0] = base + 0; sel_pos[slot * 4 + 1] = base + 1;
                sel_pos[slot * 4 + 2] = base + 2; sel_pos[slot * 4 + 3] = base + 3;
            }
        }
    }
    __syncthreads();
    for (int p = t; p < n_pool; p += 256) {
        const float s = scores[p];
        const unsigned k = s > 0.f ? __float_as_uint(s) : 0u;
        if (k >= cut_key && k < cut_hi) {
            const unsigned slot = atomicAdd(&sh_cnt, 1u);
            if (slot < (unsigned) QSA_TOPP) {
                const int base = p * QSA_KP;
                sel_pos[slot * 4 + 0] = base + 0; sel_pos[slot * 4 + 1] = base + 1;
                sel_pos[slot * 4 + 2] = base + 2; sel_pos[slot * 4 + 3] = base + 3;
            }
        }
    }
    __syncthreads();
    const int n_kept = min(QSA_TOPP, (int) sh_cnt) * QSA_KP;
    const int tail0 = n_pool * QSA_KP, n_tail = (pos0 + nt) - tail0;
    for (int i = t; i < n_tail; i += 256) sel_pos[n_kept + i] = tail0 + i;
    if (t == 0 && n_sel_out) *n_sel_out = n_kept + n_tail;
}

void qsa_select(hipStream_t st, const float * idx_q, int ld, const __half * kp, float * scores, unsigned * hist,
                int * sel_pos, int * n_sel_d, int pos0, int n) {
    const int n_pool = pos0 / QSA_KP;
    if (n_pool <= QSA_TOPP) return;
    (void) hipMemsetAsync(hist, 0, 256 * sizeof(unsigned), st);
    qsa_score_batch_k<<<32, 256, 0, st>>>(idx_q, ld, kp, scores, hist, n, n_pool);
    qsa_select_batch_k<<<1, 256, 0, st>>>(scores, hist, sel_pos, n_sel_d, n_pool, pos0, n);
}

__global__ __launch_bounds__(128)
void qsa_compact_k(QsaLayers ql, int pos0, TreePath path, int nrot, float base, float eps, int roff) {
    __shared__ float sh[4 + QSA_D];
    const int a = blockIdx.x, t = threadIdx.x;
    if (a >= ql.n_attn) return;
    __half * kraw = ql.kraw[a];
    __half * kp = ql.kp[a];
    const float * kn = ql.kn[a];
    __half tmp[8];
    for (int i = 0; i < path.m; ++i) tmp[i] = kraw[(size_t) ((pos0 + path.idx[i]) & (QSA_RAW - 1)) * QSA_D + t];
    __syncthreads();
    for (int i = 0; i < path.m; ++i) kraw[(size_t) ((pos0 + i) & (QSA_RAW - 1)) * QSA_D + t] = tmp[i];
    __syncthreads();
    const int p_first = pos0 / QSA_KP, p_end = (pos0 + path.m) / QSA_KP;
    for (int p = p_first; p < p_end; ++p) {
        float sum = 0.f;
#pragma unroll
        for (int j = 0; j < QSA_KP; ++j)
            sum += __half2float(kraw[(size_t) ((p * QSA_KP + j) & (QSA_RAW - 1)) * QSA_D + t]);
        kp[(size_t) p * QSA_D + t] = __float2half(qsa_rms_rope128(sum * 0.25f, kn, t, p * QSA_KP + roff, nrot, base, eps, sh));
    }
}

void qsa_compact(hipStream_t st, QsaLayers ql, int pos0, TreePath path, int nrot, float base, float eps, int roff) {
    if (ql.n_attn <= 0 || path.m <= 0) return;
    qsa_compact_k<<<ql.n_attn, 128, 0, st>>>(ql, pos0, path, nrot, base, eps, roff);
}

// ---------------------------------------------------------------- MoE
// the best k experts of each row; their softmax weights are normalized over the best kn >= k (k < kn: fewer experts than the model's own number)
__global__ __launch_bounds__(256) void topk_k(const float * __restrict__ lg, int ld, int ne, int k, int kn, int * __restrict__ ids, float * __restrict__ w,
                                              unsigned * __restrict__ counts) {
    __shared__ float sv[8]; __shared__ int si[8]; __shared__ float selv[16]; __shared__ int seli[16];
    const int t = blockIdx.x, tid = threadIdx.x;
    const float * x = lg + (size_t) t * ld;
    float cur = tid < ne ? x[tid] : -FLT_MAX;
    for (int j = 0; j < kn; ++j) {
        float bv = cur; int bi = tid;
#pragma unroll
        for (int msk = 16; msk > 0; msk >>= 1) {
            const float ov = __shfl_xor(bv, msk, 32); const int oi = __shfl_xor(bi, msk, 32);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if ((tid & 31) == 0) { sv[tid >> 5] = bv; si[tid >> 5] = bi; }
        __syncthreads();
        if (tid == 0) {
            float b = sv[0]; int b2 = si[0];
            for (int i = 1; i < 8; ++i) if (sv[i] > b || (sv[i] == b && si[i] < b2)) { b = sv[i]; b2 = si[i]; }
            selv[j] = b; seli[j] = b2;
        }
        __syncthreads();
        if (tid == seli[j]) cur = -FLT_MAX;
        __syncthreads();
    }
    if (tid == 0) {
        float mx = selv[0], sum = 0.f;
        for (int j = 0; j < kn; ++j) sum += __expf(selv[j] - mx);
        for (int j = 0; j < k; ++j) {
            ids[(size_t) t * k + j] = seli[j]; w[(size_t) t * (k + 1) + j] = __expf(selv[j] - mx) / sum;
            if (counts) atomicAdd(&counts[seli[j]], 1u);
        }
        w[(size_t) t * (k + 1) + k] = sigm(x[ne]);
    }
}
void topk(hipStream_t st, const float * logits, int ld, int ne, int k, int kn, int * ids, float * w, unsigned * counts, int n) {
    if (ne > 256 || kn > 16 || k > kn) abort();
    topk_k<<<n, 256, 0, st>>>(logits, ld, ne, k, kn, ids, w, counts);
}

__global__ __launch_bounds__(256) void group_k(const int * __restrict__ ids, int n_ent, int ne, int * __restrict__ cnt, int * __restrict__ off,
                                               int * __restrict__ list) {
    __shared__ int c[256], cur[257];
    for (int e = threadIdx.x; e < ne; e += 256) c[e] = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < n_ent; i += 256) atomicAdd(&c[ids[i]], 1);
    __syncthreads();
    if (threadIdx.x == 0) { int s = 0; for (int e = 0; e < ne; ++e) { cur[e] = s; off[e] = s; cnt[e] = c[e]; s += c[e]; } off[ne] = s; }
    __syncthreads();
    for (int i = threadIdx.x; i < n_ent; i += 256) list[atomicAdd(&cur[ids[i]], 1)] = i;
}
void group(hipStream_t st, const int * ids, int n_ent, int n_expert, int * cnt, int * off, int * list) {
    if (n_expert > 256) abort();
    group_k<<<1, 256, 0, st>>>(ids, n_ent, n_expert, cnt, off, list);
}

__global__ void swiglu_k(const float * __restrict__ gu, float * __restrict__ act, int nff) {
    const int i = blockIdx.y, j = blockIdx.x * 256 + threadIdx.x;
    if (j >= nff) return;
    act[(size_t) i * nff + j] = silu(gu[(size_t) i * 2 * nff + j]) * gu[(size_t) i * 2 * nff + nff + j];
}
void swiglu(hipStream_t st, const float * gu, float * act, int nff, int n) { swiglu_k<<<pad_x((nff + 255) / 256, n), 256, 0, st>>>(gu, act, nff); }

__global__ __launch_bounds__(256) void swiglu_wht32_k(const float * __restrict__ gu, float * __restrict__ act, int nff, int nb, int nx) {
    const int blk = blockIdx.x * 32 + (threadIdx.x >> 3), sub = threadIdx.x & 7;
    if (blk >= nx * nb) return;
    const int t = blk / nb, u = blk - t * nb;
    const float * gr = gu + (size_t) t * 2 * nff + 32 * u;
    const float4 gv = ((const float4 *) gr)[sub];
    const float4 uv = ((const float4 *) (gr + nff))[sub];
    float v0 = silu(gv.x) * uv.x, v1 = silu(gv.y) * uv.y, v2 = silu(gv.z) * uv.z, v3 = silu(gv.w) * uv.w;
    wht32_8(v0, v1, v2, v3, sub);
    constexpr float inv = 0.1767766952966369f;
    ((float4 *) (act + (size_t) t * nff + 32 * u))[sub] = make_float4(v0 * inv, v1 * inv, v2 * inv, v3 * inv);
}
void swiglu_wht32(hipStream_t st, const float * gu, float * act, int nff, int n) {
    if (n <= 0 || nff <= 0) return;
    const int nb = nff >> 5;
    swiglu_wht32_k<<<pad1(((size_t) n * nb + 31) / 32), 256, 0, st>>>(gu, act, nff, nb, n);
}
void swiglu_wht32_gemm_moe(hipStream_t st, int type, const uint8_t * const * tab_d, size_t rb, int K, int rows,
                           const int * off, const int * list, int n_expert, const float * gu, float * act, float * Y, int ldy,
                           int max_per_expert, int nx) {
    if (nx > 0 && nx <= 256 && (K % 256) == 0 && use_wide_q8()) {
        const bool q8_ok = type == HQ3 || type == Q4_K || type == Q5_K || type == IQ4_XS || type == Q8_0R || type == Q6_KR;
        const int nb = K >> 5;
        if (q8_ok && ensure_xq(st, (size_t) nx * nb)) {
            wq8::swiglu_wht32_quant_k<<<pad1(((size_t) nx * nb + 31) / 32), 256, 0, st>>>(gu, g_xq, K, nb, nx);
            dim3 grid((rows + 63) / 64, n_expert);
#define CM(TT) case TT: wq8::gemm_moe_q8_k<TT><<<grid, 128, 0, st>>>(tab_d, nullptr, rb, K, rows, off, list, g_xq, 1, Y, ldy); return;
            switch (type) { BK_Q8_TYPES(CM) default: break; }
#undef CM
        }
    }
    swiglu_wht32(st, gu, act, K, nx);
    gemm_moe(st, type, tab_d, nullptr, rb, K, rows, off, list, n_expert, act, K, 1, Y, ldy, max_per_expert, nx);
}

__global__ void moe_combine_k(const float * __restrict__ dn, const float * __restrict__ sh, const float * __restrict__ w, float * __restrict__ out,
                              int E, int k) {
    const int t = blockIdx.y, d = blockIdx.x * 256 + threadIdx.x;
    if (d >= E) return;
    const float * wt = w + (size_t) t * (k + 1);
    float a = 0.f;
    for (int s = 0; s < k; ++s) a += wt[s] * dn[((size_t) t * k + s) * E + d];
    out[(size_t) t * E + d] = a + wt[k] * sh[(size_t) t * E + d];
}
void moe_combine(hipStream_t st, const float * dn, const float * sh, const float * w, float * out, int E, int k, int n) {
    moe_combine_k<<<pad_x((E + 255) / 256, n), 256, 0, st>>>(dn, sh, w, out, E, k);
}

// ---------------------------------------------------------------- PLE
// per token: comb = rin + add * 2 sigmoid(inj); gate[s] from rmsnorm(key) . rmsnorm(comb); ig[s] = 1 / rms(val * gate[s])
__global__ __launch_bounds__(256) void ple_gate_k(const float * __restrict__ rin, const float * __restrict__ add, const float * __restrict__ inj,
                                                  int ld_inj, const float * __restrict__ kv, int ldkv, const float * __restrict__ wk,
                                                  const float * __restrict__ wq, float * __restrict__ gates, int E, int HC, float eps) {
    __shared__ float red[32];
    const int t = blockIdx.x;
    const float * key = kv + (size_t) t * ldkv, * val = key + (size_t) HC * E;
    float sv = 0.f;
    for (int d = threadIdx.x; d < E; d += 256) sv += val[d] * val[d];
    sv = bsum(sv, red);
    for (int s = 0; s < HC; ++s) {
        const float sc = add ? 2.0f * sigm(inj[(size_t) t * ld_inj + s]) : 0.f;
        const float * r = rin + ((size_t) t * HC + s) * E;
        float sk = 0.f, sq = 0.f;
        for (int d = threadIdx.x; d < E; d += 256) {
            float c = r[d]; if (add) c += add[(size_t) t * E + d] * sc;
            sk += key[s * E + d] * key[s * E + d]; sq += c * c;
        }
        sk = bsum(sk, red); sq = bsum(sq, red);
        const float ik = rsqrtf(sk / E + eps), iq = rsqrtf(sq / E + eps);
        float dt = 0.f;
        for (int d = threadIdx.x; d < E; d += 256) {
            float c = r[d]; if (add) c += add[(size_t) t * E + d] * sc;
            dt += key[s * E + d] * ik * wk[s * E + d] * c * iq * wq[s * E + d];
        }
        dt = bsum(dt, red);
        if (threadIdx.x == 0) {
            const float scv = dt / sqrtf((float) E), mag = sqrtf(fmaxf(fabsf(scv), 1e-6f));
            const float gt = sigm(scv > 0.f ? mag : (scv < 0.f ? -mag : 0.f));
            gates[(size_t) t * 8 + s] = gt;
            gates[(size_t) t * 8 + 4 + s] = rsqrtf(sv * gt * gt / E + eps);
        }
    }
}
// per channel, tokens in order: dilated causal conv over the normed gated values (history: (kern-1)*dil, oldest first)
__global__ void ple_conv_k(const float * __restrict__ rin, float * __restrict__ rout, const float * __restrict__ add, const float * __restrict__ inj,
                           int ld_inj, const float * __restrict__ kv, int ldkv, const float * __restrict__ wc, const __half * __restrict__ cw,
                           const float * __restrict__ hin, float * __restrict__ hout, const float * __restrict__ gates, int n, int E, int HC,
                           int kern, int dil, float * __restrict__ save_xn) {
    const int nch = HC * E, ch = blockIdx.x * 256 + threadIdx.x;
    if (ch >= nch) return;
    const int s = ch / E, d = ch % E, hl = (kern - 1) * dil;
    float h[16];
    for (int i = 0; i < hl; ++i) h[i] = hin[(size_t) i * nch + ch];
    float w[8];
    for (int i = 0; i < kern; ++i) w[i] = __half2float(cw[(size_t) ch * kern + i]);
    for (int t = 0; t < n; ++t) {
        float c = rin[(size_t) t * nch + ch];
        if (add) c += add[(size_t) t * E + d] * 2.0f * sigm(inj[(size_t) t * ld_inj + s]);
        const float gv = kv[(size_t) t * ldkv + (size_t) HC * E + d] * gates[(size_t) t * 8 + s];
        const float xn = gv * gates[(size_t) t * 8 + 4 + s] * wc[ch];
        if (save_xn) save_xn[(size_t) t * nch + ch] = xn;
        float o = w[kern - 1] * xn;
        for (int kk = 0; kk < kern - 1; ++kk) o += w[kk] * h[kk * dil];
        for (int i = 0; i < hl - 1; ++i) h[i] = h[i + 1];
        h[hl - 1] = xn;
        rout[(size_t) t * nch + ch] = c + gv + silu(o);
    }
    for (int i = 0; i < hl; ++i) hout[(size_t) i * nch + ch] = h[i];
}
__global__ void ple_rb_k(const float * __restrict__ hin, float * __restrict__ hout, const float * __restrict__ save_xn, int m, int nch, int hl) {
    const int ch = blockIdx.x * 256 + threadIdx.x;
    if (ch >= nch) return;
    for (int i = 0; i < hl; ++i) {
        const int idx = m + i;
        hout[(size_t) i * nch + ch] = idx < hl ? hin[(size_t) idx * nch + ch] : save_xn[(size_t) (idx - hl) * nch + ch];
    }
}
void ple(hipStream_t st, const float * rin, float * rout, const float * add, const float * inj, int ld_inj, const float * kv, int ldkv,
         const float * wk, const float * wq, const float * wc, const __half * cw, const float * hin, float * hout, float * gates, int n, int E, int HC, int kern,
         int dil, float eps, float * save_xn) {
    if ((kern - 1) * dil > 16 || kern > 8) abort();
    ple_gate_k<<<n, 256, 0, st>>>(rin, add, inj, ld_inj, kv, ldkv, wk, wq, gates, E, HC, eps);
    ple_conv_k<<<(HC * E + 255) / 256, 256, 0, st>>>(rin, rout, add, inj, ld_inj, kv, ldkv, wc, cw, hin, hout, gates, n, E, HC, kern, dil, save_xn);
}
__global__ void ple_rb_path_k(const float * __restrict__ hin, float * __restrict__ hout, const float * __restrict__ save_xn,
                              TreePath path, int nch, int hl) {
    const int ch = blockIdx.x * 256 + threadIdx.x;
    if (ch >= nch) return;
    for (int i = 0; i < hl; ++i) {
        const int idx = path.m + i;
        hout[(size_t) i * nch + ch] = idx < hl ? hin[(size_t) idx * nch + ch] : save_xn[(size_t) path.idx[idx - hl] * nch + ch];
    }
}
void ple_rollback(hipStream_t st, const float * hin, float * hout, const float * save_xn, int m, int E, int HC, int kern, int dil) {
    const int nch = HC * E, hl = (kern - 1) * dil;
    if (m <= 0 || hl <= 0) return;
    ple_rb_k<<<(nch + 255) / 256, 256, 0, st>>>(hin, hout, save_xn, m, nch, hl);
}
void ple_rollback_path(hipStream_t st, const float * hin, float * hout, const float * save_xn, TreePath path, int E, int HC, int kern, int dil) {
    const int nch = HC * E, hl = (kern - 1) * dil;
    if (path.m <= 0 || hl <= 0) return;
    ple_rb_path_k<<<(nch + 255) / 256, 256, 0, st>>>(hin, hout, save_xn, path, nch, hl);
}

// ---------------------------------------------------------------- misc
__global__ __launch_bounds__(1024) void argmax_rows_k(const float * __restrict__ x, int ld, int cols, int * __restrict__ out) {
    __shared__ float sv[32]; __shared__ int si[32];
    const float * r = x + (size_t) blockIdx.x * ld;
    float bv = -FLT_MAX; int bi = 0;
    for (int i = threadIdx.x; i < cols; i += 1024) if (r[i] > bv) { bv = r[i]; bi = i; }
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
        out[blockIdx.x] = bi;
    }
}
void argmax_rows(hipStream_t st, const float * x, int ld, int cols, int * out, int n) { argmax_rows_k<<<n, 1024, 0, st>>>(x, ld, cols, out); }


__global__ __launch_bounds__(256) void wht32_k(float * __restrict__ X, size_t nblk) {
    const size_t i = (size_t) blockIdx.x * 256 + threadIdx.x;
    if (i >= nblk * 8) return;
    const int sub = (int) (i & 7);
    float4 * p = (float4 *) X + i;
    float4 v = *p;
    float a = v.x, b = v.y, c = v.z, d = v.w;
    wht32_8(a, b, c, d, sub);
    constexpr float inv = 0.1767766952966369f;   // 1 / sqrt(32)
    *p = make_float4(a * inv, b * inv, c * inv, d * inv);
}
void wht32(hipStream_t st, float * X, int K, int n) {
    if (n <= 0 || K <= 0) return;
    const size_t nblk = (size_t) n * (size_t) (K >> 5);
    const size_t nt = nblk * 8;
    wht32_k<<<pad1((nt + 255) / 256), 256, 0, st>>>(X, nblk);
}

// ---------------------------------------------------------------- DFlash2 injection (prefill)
__global__ __launch_bounds__(256) void rms_rows_k(const float * __restrict__ x, int ldx, const float * __restrict__ w, float * __restrict__ y,
                                                  int ldy, int E, float eps) {
    __shared__ float red[8];
    const float * xr = x + (size_t) blockIdx.x * ldx;
    float a = 0.f;
    for (int d = threadIdx.x; d < E; d += 256) a += xr[d] * xr[d];
    a = dsum<32>(a);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = a;
    __syncthreads();
    float t = 0.f;
    for (int i = 0; i < 8; ++i) t += red[i];
    const float inv = rsqrtf(t / E + eps);
    for (int d = threadIdx.x; d < E; d += 256) y[(size_t) blockIdx.x * ldy + d] = xr[d] * inv * w[d];
}
void rms_rows(hipStream_t st, const float * x, int ldx, const float * w, float * y, int ldy, int n, int E, float eps) {
    if (n > 0) rms_rows_k<<<n, 256, 0, st>>>(x, ldx, w, y, ldy, E, eps);
}
// one block per position, one wave per (layer, k / v, head) row of 128 values (lane: values 4 lane .. 4 lane + 3)
__global__ __launch_bounds__(256) void df_kv_k(const float * __restrict__ kv, int ld, int pos0, DfKV p, float eps, float base, int ring) {
    const int t = blockIdx.x, lane = threadIdx.x & 31, pos = pos0 + t;
    for (int r = threadIdx.x >> 5; r < 20; r += 8) {
        const int l = r / 4, isv = (r / 2) & 1, h = r & 1;
        const float4 f = ((const float4 *) (kv + (size_t) t * ld + l * 512 + isv * 256 + h * 128))[lane];
        float v[4] = {f.x, f.y, f.z, f.w};
        if (!isv) {
            const float ss = dsum<32>(v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]);
            const float inv = rsqrtf(ss / 128.0f + eps);
            const float4 w = ((const float4 *) p.kn[l])[lane];
            v[0] *= inv * w.x; v[1] *= inv * w.y; v[2] *= inv * w.z; v[3] *= inv * w.w;
            const bool hi = lane >= 16;
#pragma unroll
            for (int j = 0; j < 4; ++j) {   // NEOX pairs (i, i + 64): the partner value sits 16 lanes away
                const float o = xsh<16>(v[j]);
                const int i = (4 * lane + j) & 63;
                const float th = (float) pos * powf(base, -2.0f * (float) i / 128.0f);
                float sn, cs; sincosf(th, &sn, &cs);
                v[j] = hi ? o * sn + v[j] * cs : v[j] * cs - o * sn;
            }
        }
        __half * dst = (isv ? p.vc[l] : p.kc[l]) + ((size_t) (pos & (ring - 1)) * 2 + h) * 128 + 4 * lane;
        dst[0] = __float2half(v[0]); dst[1] = __float2half(v[1]); dst[2] = __float2half(v[2]); dst[3] = __float2half(v[3]);
    }
}
void df_kv_store(hipStream_t st, const float * kv, int ld, int n, int pos0, const DfKV & p, float eps, float base, int ring) {
    if (n > 0) df_kv_k<<<n, 256, 0, st>>>(kv, ld, pos0, p, eps, base, ring);
}

// ---------------------------------------------------------------- SERE functional expert fingerprinting
// One block (256 threads) per expert e in [0, n_expert): computes silu(gate_e * z_p) * (up_e * z_p) for p=0..15
// (16 probe vectors in probes_d[16][E], already H32-rotated if te_gu == HQ3), then projects through 32 strided rows
// of down_e to produce a 512-dim permutation-invariant functional output signature out_d[e][512].
template <int TGU, int TD>
__global__ __launch_bounds__(256) void sere_sketch_k(
    const uint8_t * const * __restrict__ gtab, const uint8_t * const * __restrict__ utab,
    const uint8_t * const * __restrict__ dtab, size_t rbe_gu, size_t rbe_d, int E, int NFF,
    const float * __restrict__ probes, float * __restrict__ out)
{
    constexpr int S = 16, M = 32;   // 16 probes x 32 strided output rows = 512-dim signature
    __shared__ float hbuf[512];     // hidden activation for current probe p
    const int e = blockIdx.x, tid = threadIdx.x;
    const uint8_t * gp = gtab[e], * up = utab[e], * dp = dtab[e];
    for (int p = 0; p < S; ++p) {
        const float * z = probes + (size_t) p * E;
        // Each thread computes 2 rows of gate & up (NFF = 512, 256 threads -> 2 rows/thread)
        for (int r = tid; r < NFF; r += 256) {
            float gv = 0.f, uv = 0.f;
            const uint8_t * gr = gp + (size_t) r * rbe_gu;
            const uint8_t * ur = up + (size_t) r * rbe_gu;
            for (int k0 = 0; k0 < E; k0 += 16) {
                float gw[16], uw[16];
                Deq<TGU>::f(gr, k0, gw, E);
                Deq<TGU>::f(ur, k0, uw, E);
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const float zv = z[k0 + j];
                    gv += gw[j] * zv; uv += uw[j] * zv;
                }
            }
            hbuf[r] = silu(gv) * uv;
        }
        __syncthreads();
        if constexpr (TD == HQ3) {
            // Apply H32 WHT to hbuf[0..512) in-place (8 threads/32-block, 128 threads total)
            if (tid < 128) {
                const int sub = tid & 7, blk = tid >> 3;
                float * hp = hbuf + 32 * blk + 4 * sub;
                float v0 = hp[0], v1 = hp[1], v2 = hp[2], v3 = hp[3];
                wht32_8(v0, v1, v2, v3, sub);
                constexpr float inv = 0.1767766952966369f;
                hp[0] = v0 * inv; hp[1] = v1 * inv; hp[2] = v2 * inv; hp[3] = v3 * inv;
            }
            __syncthreads();
        }
        // 32 strided output rows of down_e: 8 threads per output row (32 * 8 = 256 threads)
        const int row_i = tid >> 3, lane8 = tid & 7;
        const int row = row_i * (E / M);
        const uint8_t * dr = dp + (size_t) row * rbe_d;
        float acc = 0.f;
        for (int k0 = lane8 * 16; k0 < NFF; k0 += 128) {
            float dw[16];
            Deq<TD>::f(dr, k0, dw, NFF);
#pragma unroll
            for (int j = 0; j < 16; ++j) acc += dw[j] * hbuf[k0 + j];
        }
        acc = dsum<8>(acc);
        if (lane8 == 0) out[(size_t) e * (S * M) + p * M + row_i] = acc;
        __syncthreads();
    }
}

void sere_sketch(hipStream_t st, int te_gu, int te_d, const uint8_t * const * gtab, const uint8_t * const * utab,
                 const uint8_t * const * dtab, size_t rbe_gu, size_t rbe_d, int E, int NFF, int n_expert,
                 const float * probes_d, float * out_d) {
    if (NFF > 512) abort();
#define SK(T1, T2) sere_sketch_k<T1, T2><<<n_expert, 256, 0, st>>>(gtab, utab, dtab, rbe_gu, rbe_d, E, NFF, probes_d, out_d)
    if (te_gu == HQ3 && te_d == HQ3) SK(HQ3, HQ3);
    else if (te_gu == IQ4_XS && te_d == IQ4_XS) SK(IQ4_XS, IQ4_XS);
    else if (te_gu == Q4_K && te_d == Q4_K) SK(Q4_K, Q4_K);
    else if (te_gu == Q5_K && te_d == Q5_K) SK(Q5_K, Q5_K);
    else abort();
#undef SK
}

}  // namespace bk
