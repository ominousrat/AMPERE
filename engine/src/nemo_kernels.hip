// See nemo_kernels.hpp. The maths follow third_party/llama.cpp/src/models/nemochonk.cpp.
#include "nemo_kernels.hpp"
#include "pgemm.hpp"
#include <cfloat>
#ifdef AE_EMU          // engine/test/emu: the same kernels on the CPU
static int g_emu_order = 0;
#define LA(kern, grid, thr, ...) emu::launch(grid, thr, g_emu_order, [=] { kern(__VA_ARGS__); })
#else
#define LA(kern, grid, thr, ...) kern<<<grid, thr, 0, st>>>(__VA_ARGS__)
#endif

namespace nk {
using namespace k;
enum { MXFP4 = 39 };
typedef const AE_AS1 uint32_t __attribute__((aligned(1))) GU32;   // MXFP4 blocks are 17 bytes: unaligned dwords

// ---------------------------------------------------------------- MXFP4: exponent byte, then 16 bytes: low nibbles = values 0..15, high = 16..31
// code -> 0 1 2 3 4 6 8 12 and the negatives, as int8
__device__ __forceinline__ float mx_scale(uint32_t e) { return e < 2 ? 0.f : __uint_as_float((e - 1) << 23); }
// 32 values of block b as floats
__device__ __forceinline__ void mx_dec(const uint8_t * row, int b, float * o) {
    G8 * p = (G8 *) row + 17 * b;
    const float d = mx_scale(p[0]);
    GU32 * q = (GU32 *) (p + 1);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t w = q[i];
        const uint32_t lo = __builtin_amdgcn_perm(0x0c080604u, 0x03020100u, w & 0x07070707u), hi = __builtin_amdgcn_perm(0x0c080604u, 0x03020100u, (w >> 4) & 0x07070707u);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float a = d * ub(lo, j), h = d * ub(hi, j);
            o[4 * i + j] = (w >> (8 * j + 3)) & 1 ? -a : a;
            o[16 + 4 * i + j] = (w >> (8 * j + 7)) & 1 ? -h : h;
        }
    }
}
}  // namespace nk
namespace k {
template <> struct Deq<nk::MXFP4> { static __device__ __forceinline__ void f(const uint8_t * row, int e0, float * o, int = 0) {
    float v[32]; nk::mx_dec(row, e0 >> 5, v);
#pragma unroll
    for (int i = 0; i < 16; ++i) o[i] = v[(e0 & 16) + i]; } };
}
namespace pgemm {
template <> struct Dec32<nk::MXFP4> { static __device__ __forceinline__ void f(const uint8_t * row, int e0, int, h8 (&o)[4]) {
    float v[32]; nk::mx_dec(row, e0 >> 5, v);
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < 8; ++i) o[j][i] = (_Float16) v[8 * j + i]; } };
}
namespace nk {

__device__ __forceinline__ float relu2(float x) { const float v = fmaxf(16.f * tanhf(x * (1.f / 16.f)), 0.f); return v * v; }

// ---------------------------------------------------------------- hyper-connections (block = token)
__global__ __launch_bounds__(256) void hc_k(float * __restrict__ S, const float * __restrict__ u, HcArgs a, float eps, int init) {
    __shared__ float red[32];
    const int t = blockIdx.x, d0 = threadIdx.x;
    constexpr int M = E / 256;
    float s[HC][M];
    float * St = S + (size_t) t * HC * E;
    const float * ut = u + (size_t) t * E;
#pragma unroll
    for (int i = 0; i < M; ++i) {
        const int d = d0 + 256 * i;
        if (init) { s[0][i] = s[1][i] = s[2][i] = ut[d]; }
        else {
            const float o0 = St[d], o1 = St[E + d], o2 = St[2 * E + d], v = ut[d];
#pragma unroll
            for (int r = 0; r < HC; ++r) s[r][i] = a.mix[3 * r] * o0 + a.mix[3 * r + 1] * o1 + a.mix[3 * r + 2] * o2 + a.w[r] * v;
        }
#pragma unroll
        for (int r = 0; r < HC; ++r) St[r * E + d] = s[r][i];
    }
    for (int j = 0; j < 2; ++j) {
        if (!a.x[j]) continue;
        float v[M], ss = 0.f;
#pragma unroll
        for (int i = 0; i < M; ++i) { v[i] = a.r[j][0] * s[0][i] + a.r[j][1] * s[1][i] + a.r[j][2] * s[2][i]; ss += v[i] * v[i]; }
        const float inv = rsqrtf(bsum(ss, red) / E + eps);
        float * x = a.x[j] + (size_t) t * E;
#pragma unroll
        for (int i = 0; i < M; ++i) x[d0 + 256 * i] = v[i] * inv * a.nw[j][d0 + 256 * i];
    }
}
void hc_step(hipStream_t st, float * S, const float * u, const HcArgs & a, int n, float eps, bool init) { LA(hc_k, (n), 256, S, u, a, eps, init); }

// ---------------------------------------------------------------- routing (block = token): kn passes of arg-max over 512 scores, two per thread
__global__ __launch_bounds__(256) void route_k(const float * __restrict__ lg, const float * __restrict__ bias, int kn, int k, float scale, int * __restrict__ ids, float * __restrict__ w) {
    __shared__ float sv[8]; __shared__ int si[8]; __shared__ float p[NX]; __shared__ float sel[KMAX]; __shared__ int best;
    const int t = blockIdx.x, i0 = threadIdx.x, wv = i0 >> 5;
    float s[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) { const int e = i0 + 256 * j; const float v = sigm(lg[(size_t) t * RL + e]); p[e] = v; s[j] = v + bias[e]; }
    __syncthreads();
    for (int q = 0; q < kn; ++q) {
        float bv = s[0]; int bi = i0;
        if (s[1] > bv) { bv = s[1]; bi = i0 + 256; }
#pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            const float ov = __shfl_xor(bv, m, 32); const int oi = __shfl_xor(bi, m, 32);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if ((i0 & 31) == 0) { sv[wv] = bv; si[wv] = bi; }
        __syncthreads();
        if (i0 == 0) {
            bv = sv[0]; bi = si[0];
            for (int i = 1; i < 8; ++i) if (sv[i] > bv || (sv[i] == bv && si[i] < bi)) { bv = sv[i]; bi = si[i]; }
            best = bi; sel[q] = p[bi];
            if (q < k) ids[t * k + q] = bi;
        }
        __syncthreads();
        const int b = best;
        if (b == i0) s[0] = -FLT_MAX;
        if (b == i0 + 256) s[1] = -FLT_MAX;
        __syncthreads();
    }
    if (i0 == 0) {
        float sum = 0.f;
        for (int q = 0; q < kn; ++q) sum += sel[q];
        const float f = scale / fmaxf(sum, 6.103515625e-5f);
        for (int q = 0; q < k; ++q) w[t * k + q] = sel[q] * f;
    }
}
void route(hipStream_t st, const float * lg, const float * bias, int kn, int k, float scale, int * ids, float * w, int n) { LA(route_k, (n), 256, lg, bias, kn, k, scale, ids, w); }

// ---------------------------------------------------------------- experts, few tokens each: f32 dots
constexpr int NT = 4;      // tokens served by one decode of the weights
// one row per thread; block = (256 rows, expert)
__global__ __launch_bounds__(256) void ex_up_k(const ExJob * __restrict__ job, const int * __restrict__ tok, const float * __restrict__ xl, float * __restrict__ act) {
    __shared__ float X[NT][L];
    const int e = blockIdx.y, r = blockIdx.x * 256 + threadIdx.x, beg = job->off[e], end = job->off[e + 1];
    const uint8_t * row = job->up[e] + (size_t) r * MX_UP;
    for (int i0 = beg; i0 < end; i0 += NT) {
        const int m = min(NT, end - i0);
        for (int j = 0; j < m; ++j) { const float * x = xl + (size_t) tok[i0 + j] * RL; for (int i = threadIdx.x; i < L; i += 256) X[j][i] = x[i]; }
        __syncthreads();
        float a[NT] = {0.f, 0.f, 0.f, 0.f};
        for (int b = 0; b < L / 32; ++b) {
            float v[32]; mx_dec(row, b, v);
#pragma unroll
            for (int j = 0; j < NT; ++j) if (j < m) {
#pragma unroll
                for (int i = 0; i < 32; ++i) a[j] = fmaf(v[i], X[j][32 * b + i], a[j]);
            }
        }
#pragma unroll
        for (int j = 0; j < NT; ++j) if (j < m) act[(size_t) (i0 + j) * FF + r] = relu2(a[j]);
        __syncthreads();
    }
}
// four threads per row (1024 values each); block = (64 rows, expert)
__global__ __launch_bounds__(256) void ex_dn_k(const ExJob * __restrict__ job, const int * __restrict__ dst, const float * __restrict__ act, float * __restrict__ dn) {
    const int e = blockIdx.y, r = blockIdx.x * 64 + (threadIdx.x >> 2), sg = threadIdx.x & 3, beg = job->off[e], end = job->off[e + 1];
    const uint8_t * row = job->dn[e] + (size_t) r * MX_DN;
    for (int i0 = beg; i0 < end; i0 += NT) {
        const int m = min(NT, end - i0);
        float a[NT] = {0.f, 0.f, 0.f, 0.f};
        for (int b = sg * (FF / 128); b < (sg + 1) * (FF / 128); ++b) {
            float v[32]; mx_dec(row, b, v);
#pragma unroll
            for (int j = 0; j < NT; ++j) if (j < m) {
                const float4 * x = (const float4 *) (act + (size_t) (i0 + j) * FF + 32 * b);
#pragma unroll
                for (int i = 0; i < 8; ++i) { const float4 f = x[i]; a[j] = fmaf(v[4 * i], f.x, a[j]); a[j] = fmaf(v[4 * i + 1], f.y, a[j]); a[j] = fmaf(v[4 * i + 2], f.z, a[j]); a[j] = fmaf(v[4 * i + 3], f.w, a[j]); }
            }
        }
#pragma unroll
        for (int j = 0; j < NT; ++j) if (j < m) { const float s = wsum<4>(a[j]); if (sg == 0) dn[(size_t) dst[i0 + j] * L + r] = s; }
    }
}
// ---------------------------------------------------------------- the same with integer dot products: the codes are small integers, the activations int8 per
// 32 values (as for every dense matrix, see q8.hpp). Bound by memory bandwidth, not by the latency of one load after the other
struct QB { int q[8]; float d; };      // 32 activations
typedef uint32_t u32x4_ __attribute__((ext_vector_type(4)));
typedef const AE_AS1 u32x4_ __attribute__((aligned(1))) GU128;
__device__ __forceinline__ int mx_i8(uint32_t c) {      // four codes (low nibble of every byte) -> four int8
    const uint32_t i = c & 0x07070707u, p = __builtin_amdgcn_perm(0x0c080604u, 0x03020100u, i), n = __builtin_amdgcn_perm(0xf4f8fafcu, 0xfdfeff00u, i);
    return (int) __builtin_amdgcn_perm(n, p, 0x03020100u | ((c & 0x08080808u) >> 1));
}
__device__ __forceinline__ uint32_t bytes_at(uint32_t hi, uint32_t lo, int n) { return (lo >> (8 * n)) | (hi << (32 - 8 * n)); }
// two blocks (34 bytes; reads 36): w[0..7] pairs with the first QB's dwords, w[8..15] with the second's
struct MX2 { int w[16]; float d0, d1; };
__device__ __forceinline__ void mx_ld2(const uint8_t * row, int pair, MX2 & o) {
    G8 * p = (G8 *) row + 34 * pair;
    const u32x4_ a = *(GU128 *) p, b = *(GU128 *) (p + 16); const uint32_t last = *(GU32 *) (p + 32);
    const uint32_t D[9] = {a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3], last};
    o.d0 = mx_scale(D[0] & 0xff); o.d1 = mx_scale((D[4] >> 8) & 0xff);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t u = bytes_at(D[i + 1], D[i], 1), v = bytes_at(D[i + 5], D[i + 4], 2);
        o.w[i] = mx_i8(u); o.w[4 + i] = mx_i8(u >> 4); o.w[8 + i] = mx_i8(v); o.w[12 + i] = mx_i8(v >> 4);
    }
}
__device__ __forceinline__ int idot4(int w, int x, int acc) { return __builtin_amdgcn_sudot4(true, w, true, x, acc, false); }
template <class P> __device__ __forceinline__ float mx_dot2(const MX2 & m, P x) {      // x: two QBs
    int a = 0, b = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) { a = idot4(m.w[i], x[0].q[i], a); b = idot4(m.w[8 + i], x[1].q[i], b); }
    return m.d0 * x[0].d * (float) a + m.d1 * x[1].d * (float) b;
}
// 32 floats held by 8 lanes (4 each) -> their dword of the QB; the scale is the same in all 8
__device__ __forceinline__ int quant8(float a, float b, float c, float d, float & scale) {
    float m = fmaxf(fmaxf(fabsf(a), fabsf(b)), fmaxf(fabsf(c), fabsf(d)));
#pragma unroll
    for (int s = 4; s > 0; s >>= 1) m = fmaxf(m, __shfl_xor(m, s, 32));
    const float id = m > 0.f ? 127.f / m : 0.f; scale = m * (1.f / 127.f);
    return ((int) rintf(a * id) & 0xff) | (((int) rintf(b * id) & 0xff) << 8) | (((int) rintf(c * id) & 0xff) << 16) | (int) ((unsigned) (int) rintf(d * id) << 24);
}
// block = (64 rows, expert), four lanes per row with 3 of its 12 block pairs each; the 64 results leave as two QBs
__global__ __launch_bounds__(256) void ex_up_q(const ExJob * __restrict__ job, const int * __restrict__ tok, const float * __restrict__ xl, QB * __restrict__ act) {
    __shared__ QB X[NT][L / 32]; __shared__ float V[NT][64];
    const int e = blockIdx.y, id = threadIdx.x, lr = id >> 2, r = blockIdx.x * 64 + lr, c = id & 3, beg = job->off[e], end = job->off[e + 1];
    const uint8_t * row = job->up[e] + (size_t) r * MX_UP;
    for (int i0 = beg; i0 < end; i0 += NT) {
        const int m = min(NT, end - i0), sub = id & 7;
        for (int j = 0; j < m; ++j) if (id < L / 4) {
            const float4 f = ((const float4 *) (xl + (size_t) tok[i0 + j] * RL))[id]; QB & x = X[j][id >> 3]; float s;
            x.q[sub] = quant8(f.x, f.y, f.z, f.w, s); if (sub == 0) x.d = s;
        }
        __syncthreads();
        float a[NT] = {0.f, 0.f, 0.f, 0.f};
        MX2 w[3];
#pragma unroll
        for (int q = 0; q < 3; ++q) mx_ld2(row, c + 4 * q, w[q]);
#pragma unroll
        for (int q = 0; q < 3; ++q)
#pragma unroll
            for (int j = 0; j < NT; ++j) if (j < m) a[j] += mx_dot2(w[q], &X[j][2 * (c + 4 * q)]);
#pragma unroll
        for (int j = 0; j < NT; ++j) if (j < m) { const float s = wsum<4>(a[j]); if (c == 0) V[j][lr] = relu2(s); }
        __syncthreads();
        {   // every lane takes part in the wave operations, those of tokens that exist store
            const int j = id >> 4, b = (id >> 3) & 1; const float * f = &V[j & (NT - 1)][32 * b + 4 * sub]; float s;
            const int q = quant8(f[0], f[1], f[2], f[3], s);
            if (j < m) { QB & y = act[(size_t) (i0 + j) * (FF / 32) + 2 * blockIdx.x + b]; y.q[sub] = q; if (sub == 0) y.d = s; }
        }
        __syncthreads();
    }
}
// block = (16 rows, expert), sixteen lanes per row with 4 of its 64 block pairs each
__global__ __launch_bounds__(256) void ex_dn_q(const ExJob * __restrict__ job, const int * __restrict__ dst, const QB * __restrict__ act, float * __restrict__ dn) {
    const int e = blockIdx.y, r = blockIdx.x * 16 + (threadIdx.x >> 4), c = threadIdx.x & 15, beg = job->off[e], end = job->off[e + 1];
    const uint8_t * row = job->dn[e] + (size_t) r * MX_DN;
    for (int i0 = beg; i0 < end; i0 += NT) {
        const int m = min(NT, end - i0);
        float a[NT] = {0.f, 0.f, 0.f, 0.f};
        MX2 w[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) mx_ld2(row, c + 16 * q, w[q]);
#pragma unroll
        for (int q = 0; q < 4; ++q)
#pragma unroll
            for (int j = 0; j < NT; ++j) if (j < m) a[j] += mx_dot2(w[q], act + (size_t) (i0 + j) * (FF / 32) + 2 * (c + 16 * q));
#pragma unroll
        for (int j = 0; j < NT; ++j) if (j < m) { const float s = wsum<16>(a[j]); if (c == 0) dn[(size_t) dst[i0 + j] * L + r] = s; }
    }
}
// ---------------------------------------------------------------- experts, many tokens each: the matrix cores (64 rows x 64 tokens per block and step)
__global__ __launch_bounds__(256) void ex_up_w(const ExJob * __restrict__ job, const int * __restrict__ tok, const float * __restrict__ xl, float * __restrict__ act) {
    __shared__ pgemm::Lds<4, 4, 128> S;
    const int e = blockIdx.y, R0 = blockIdx.x * 64, beg = job->off[e], cnt = job->off[e + 1] - beg;
    const uint8_t * W = job->up[e];
    for (int tt = 0; tt < cnt; tt += 64) {
        const int nt = min(64, cnt - tt), i0 = beg + tt;
        pgemm::tile<MXFP4, 4, 4, 128, 1, float>(S, L, 64, nt, [&](int r) { return W + (size_t) (R0 + r) * MX_UP; }, [&](int t) { return xl + (size_t) tok[i0 + t] * RL; },
            [&](const auto & acc, int ra, int ta) { pgemm::emit(acc, ra, ta, 64, nt, [&](int t, int r, int c, const pgemm::f8 & v) {
                float * y = act + (size_t) (i0 + t) * FF + R0 + r;
#pragma unroll
                for (int i = 0; i < 8; ++i) if (i < c) y[i] = relu2(v[i]); }); });
    }
}
__global__ __launch_bounds__(256) void ex_dn_w(const ExJob * __restrict__ job, const int * __restrict__ dst, const float * __restrict__ act, float * __restrict__ dn) {
    __shared__ pgemm::Lds<4, 4, 128> S;
    const int e = blockIdx.y, R0 = blockIdx.x * 64, beg = job->off[e], cnt = job->off[e + 1] - beg;
    const uint8_t * W = job->dn[e];
    for (int tt = 0; tt < cnt; tt += 64) {
        const int nt = min(64, cnt - tt), i0 = beg + tt;
        pgemm::tile<MXFP4, 4, 4, 128, 1, float>(S, FF, 64, nt, [&](int r) { return W + (size_t) (R0 + r) * MX_DN; }, [&](int t) { return act + (size_t) (i0 + t) * FF; },
            [&](const auto & acc, int ra, int ta) { pgemm::emit(acc, ra, ta, 64, nt, [&](int t, int r, int c, const pgemm::f8 & v) {
                float * y = dn + (size_t) dst[i0 + t] * L + R0 + r;
#pragma unroll
                for (int i = 0; i < 8; ++i) if (i < c) y[i] = v[i]; }); });
    }
}
void experts(hipStream_t st, const ExJob * job, int ne, const int * tok, const int * dst, const float * xl, float * act, float * dn, int mode) {
    if (ne <= 0) return;
    if (mode == EX_WIDE) {
        LA(ex_up_w, (dim3(FF / 64, ne)), 256, job, tok, xl, act);
        LA(ex_dn_w, (dim3(L / 64, ne)), 256, job, dst, act, dn);
    } else if (mode == EX_INT8) {
        LA(ex_up_q, (dim3(FF / 64, ne)), 256, job, tok, xl, (QB *) act);
        LA(ex_dn_q, (dim3(L / 16, ne)), 256, job, dst, (const QB *) act, dn);
    } else {
        LA(ex_up_k, (dim3(FF / 256, ne)), 256, job, tok, xl, act);
        LA(ex_dn_k, (dim3(L / 64, ne)), 256, job, dst, act, dn);
    }
}

__global__ __launch_bounds__(256) void combine_k(const float * __restrict__ dn, const float * __restrict__ w, const float * __restrict__ nw, float * __restrict__ x, int k, float eps) {
    __shared__ float red[32];
    const int t = blockIdx.x, d0 = threadIdx.x;
    float v[L / 256], ss = 0.f;
#pragma unroll
    for (int i = 0; i < L / 256; ++i) {
        float a = 0.f;
        for (int s = 0; s < k; ++s) a += w[t * k + s] * dn[((size_t) t * k + s) * L + d0 + 256 * i];
        v[i] = a; ss += a * a;
    }
    const float inv = rsqrtf(bsum(ss, red) / L + eps);
#pragma unroll
    for (int i = 0; i < L / 256; ++i) x[(size_t) t * L + d0 + 256 * i] = v[i] * inv * nw[d0 + 256 * i];
}
void combine(hipStream_t st, const float * dn, const float * w, const float * nw, float * x, int k, int n, float eps) { LA(combine_k, (n), 256, dn, w, nw, x, k, eps); }

__global__ void act_k(float * x, size_t n) { const size_t i = (size_t) blockIdx.x * 256 + threadIdx.x; if (i < n) x[i] = relu2(x[i]); }
void act(hipStream_t st, float * x, size_t n) { LA(act_k, ((unsigned) ((n + 255) / 256)), 256, x, n); }

// ---------------------------------------------------------------- gated delta product
// conv over the last 4 tokens, silu, unit q and k. Block = (head, token); channels: q [GH][GD], k [GR][GH][GD], v [GR][GH][GV]
__device__ __forceinline__ float conv_at(const float * qkv, const float * cs, const float * cw, int t, int c) {
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) { const int u = t - 3 + j; s += cw[4 * c + j] * (u < 0 ? cs[(size_t) (3 + u) * GC + c] : qkv[(size_t) u * GL + c]); }
    return silu(s);
}
__global__ __launch_bounds__(256) void gdp_conv_k(const float * __restrict__ qkv, const float * __restrict__ cs, const float * __restrict__ cw, float * __restrict__ out) {
    __shared__ float red[2][4];
    const int h = blockIdx.x, t = blockIdx.y, i = threadIdx.x & 127, hf = threadIdx.x >> 7, w = i >> 5;
    float * o = out + (size_t) t * GC;
    // four unit vectors (q, k0, k1, k2), two per half of the block
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int c = (2 * p + hf) * GH * GD + h * GD + i;
        const float v = conv_at(qkv, cs, cw, t, c);
        const float s = wsum<32>(v * v);
        if ((i & 31) == 0) red[hf][w] = s;
        __syncthreads();
        const float n = red[hf][0] + red[hf][1] + red[hf][2] + red[hf][3];
        o[c] = v * rsqrtf(n + 1e-6f);
        __syncthreads();
    }
    if (threadIdx.x < GR * GV) { const int c = 4 * GH * GD + (threadIdx.x / GV) * GH * GV + h * GV + threadIdx.x % GV; o[c] = conv_at(qkv, cs, cw, t, c); }
}
// the state's rows stay in registers over the whole batch: thread = (row of 64, 32 of its 128 columns). Block = head
__global__ __launch_bounds__(256) void gdp_rec_k(const float * __restrict__ c, const float * __restrict__ g, const float * sin, float * sout,
                                                 const float * __restrict__ a, const float * __restrict__ dt, float * __restrict__ out, int n) {
    const int h = blockIdx.x, r = threadIdx.x >> 2, sg = threadIdx.x & 3;
    constexpr int C = GD / 4;
    float s[C];
    const float4 * si = (const float4 *) (sin + ((size_t) h * GV + r) * GD + sg * C);
#pragma unroll
    for (int i = 0; i < C / 4; ++i) { const float4 v = si[i]; s[4 * i] = v.x; s[4 * i + 1] = v.y; s[4 * i + 2] = v.z; s[4 * i + 3] = v.w; }
    for (int t = 0; t < n; ++t) {
        const float * ct = c + (size_t) t * GC, * gt = g + (size_t) t * GL;
        const float x = gt[GH * GV + h] + dt[h];
        const float dec = __expf(a[h] * (x > 20.f ? x : log1pf(__expf(x))));      // softplus
#pragma unroll
        for (int i = 0; i < C; ++i) s[i] *= dec;
        for (int q = 0; q < GR; ++q) {
            const float4 * kp = (const float4 *) (ct + (1 + q) * GH * GD + h * GD + sg * C);
            float k[C], d = 0.f;
#pragma unroll
            for (int i = 0; i < C / 4; ++i) { const float4 v = kp[i]; k[4 * i] = v.x; k[4 * i + 1] = v.y; k[4 * i + 2] = v.z; k[4 * i + 3] = v.w; }
#pragma unroll
            for (int i = 0; i < C; ++i) d = fmaf(s[i], k[i], d);
            const float beta = sigm(gt[GH * GV + GH + q * GH + h]);
            const float e = (ct[4 * GH * GD + q * GH * GV + h * GV + r] - wsum<4>(d)) * beta;
#pragma unroll
            for (int i = 0; i < C; ++i) s[i] = fmaf(e, k[i], s[i]);
        }
        const float4 * qp = (const float4 *) (ct + h * GD + sg * C);
        float d = 0.f;
#pragma unroll
        for (int i = 0; i < C / 4; ++i) { const float4 v = qp[i]; d = fmaf(s[4 * i], v.x, d); d = fmaf(s[4 * i + 1], v.y, d); d = fmaf(s[4 * i + 2], v.z, d); d = fmaf(s[4 * i + 3], v.w, d); }
        d = wsum<4>(d);
        if (sg == 0) out[(size_t) t * GH * GV + h * GV + r] = d * 0.08838834764831845f;   // 1 / sqrt(128)
    }
    float4 * so = (float4 *) (sout + ((size_t) h * GV + r) * GD + sg * C);
#pragma unroll
    for (int i = 0; i < C / 4; ++i) so[i] = make_float4(s[4 * i], s[4 * i + 1], s[4 * i + 2], s[4 * i + 3]);
}
// out = rmsnorm per head(o * silu(gate)) * nw; block = (4 heads, token)
__global__ __launch_bounds__(256) void gdp_fin_k(const float * __restrict__ o, const float * __restrict__ g, const float * __restrict__ nw, float * __restrict__ out, float eps) {
    __shared__ float red[8];
    const int c = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y, w = threadIdx.x >> 5;
    const float v = o[(size_t) t * GH * GV + c] * silu(g[(size_t) t * GL + c]);
    const float s = wsum<32>(v * v);
    if ((threadIdx.x & 31) == 0) red[w] = s;
    __syncthreads();
    out[(size_t) t * GH * GV + c] = v * rsqrtf((red[w & ~1] + red[w | 1]) / GV + eps) * nw[c];
}
// the last 3 rows of [window | tokens]
__global__ void gdp_win_k(const float * qkv, const float * cs, float * cn, int n) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= GC) return;
    float v[3];    // read first: cn may be cs
#pragma unroll
    for (int j = 0; j < 3; ++j) { const int u = n - 3 + j; v[j] = u < 0 ? cs[(size_t) (3 + u) * GC + c] : qkv[(size_t) u * GL + c]; }
#pragma unroll
    for (int j = 0; j < 3; ++j) cn[(size_t) j * GC + c] = v[j];
}
// all of the above for one head and a few tokens: block = head. The head's channels: q [GD] | k [GR][GD] | v [GR][GV]
__device__ __forceinline__ int head_ch(int h, int i) {
    return i < 4 * GD ? (i / GD) * GH * GD + h * GD + i % GD : 4 * GH * GD + ((i - 4 * GD) / GV) * GH * GV + h * GV + (i - 4 * GD) % GV;
}
__global__ __launch_bounds__(256) void gdp_one_k(const float * __restrict__ qkv, const float * cs, float * cn, const float * __restrict__ cw, const float * sin, float * sout,
                                                 const float * __restrict__ a, const float * __restrict__ dt, const float * __restrict__ nw, float * __restrict__ out, int n, float eps) {
    constexpr int C = GD / 4, HCH = 4 * GD + GR * GV;      // 704 channels
    __shared__ float X[HCH + 64]; __shared__ float red[2][4];
    const int h = blockIdx.x, i0 = threadIdx.x, r = i0 >> 2, sg = i0 & 3, i7 = i0 & 127, hf = i0 >> 7;
    const float * g = qkv + GC;
    float s[C];
    const float4 * si = (const float4 *) (sin + ((size_t) h * GV + r) * GD + sg * C);
#pragma unroll
    for (int i = 0; i < C / 4; ++i) { const float4 v = si[i]; s[4 * i] = v.x; s[4 * i + 1] = v.y; s[4 * i + 2] = v.z; s[4 * i + 3] = v.w; }
    for (int t = 0; t < n; ++t) {
#pragma unroll
        for (int p = 0; p < 2; ++p) {      // four unit vectors, two per half of the block
            const int j = (2 * p + hf) * GD + i7;
            const float v = conv_at(qkv, cs, cw, t, head_ch(h, j)), q = wsum<32>(v * v);
            if ((i7 & 31) == 0) red[hf][i7 >> 5] = q;
            __syncthreads();
            X[j] = v * rsqrtf(red[hf][0] + red[hf][1] + red[hf][2] + red[hf][3] + 1e-6f);
            __syncthreads();
        }
        if (i0 < GR * GV) X[4 * GD + i0] = conv_at(qkv, cs, cw, t, head_ch(h, 4 * GD + i0));
        __syncthreads();
        const float * gt = g + (size_t) t * GL;
        const float x = gt[GH * GV + h] + dt[h];
        const float dec = __expf(a[h] * (x > 20.f ? x : log1pf(__expf(x))));
#pragma unroll
        for (int i = 0; i < C; ++i) s[i] *= dec;
        for (int q = 0; q < GR; ++q) {
            const float * k = X + (1 + q) * GD + sg * C;
            float d = 0.f;
#pragma unroll
            for (int i = 0; i < C; ++i) d = fmaf(s[i], k[i], d);
            const float e = (X[4 * GD + q * GV + r] - wsum<4>(d)) * sigm(gt[GH * GV + GH + q * GH + h]);
#pragma unroll
            for (int i = 0; i < C; ++i) s[i] = fmaf(e, k[i], s[i]);
        }
        float d = 0.f;
#pragma unroll
        for (int i = 0; i < C; ++i) d = fmaf(s[i], X[sg * C + i], d);
        d = wsum<4>(d) * 0.08838834764831845f * silu(gt[h * GV + r]);      // 1 / sqrt(128); all four threads of a row hold the same value
        const float q = wsum<32>(sg == 0 ? d * d : 0.f);
        if ((i0 & 31) == 0) X[HCH + (i0 >> 5)] = q;
        __syncthreads();
        if (sg == 0) {
            float ss = 0.f;
#pragma unroll
            for (int i = 0; i < 8; ++i) ss += X[HCH + i];
            out[(size_t) t * GH * GV + h * GV + r] = d * rsqrtf(ss / GV + eps) * nw[h * GV + r];
        }
        __syncthreads();
    }
    float4 * so = (float4 *) (sout + ((size_t) h * GV + r) * GD + sg * C);
#pragma unroll
    for (int i = 0; i < C / 4; ++i) so[i] = make_float4(s[4 * i], s[4 * i + 1], s[4 * i + 2], s[4 * i + 3]);
    for (int i = i0; i < HCH; i += 256) {      // the last 3 rows of [window | tokens]; read first: cn may be cs
        const int c = head_ch(h, i); float v[3];
#pragma unroll
        for (int j = 0; j < 3; ++j) { const int u = n - 3 + j; v[j] = u < 0 ? cs[(size_t) (3 + u) * GC + c] : qkv[(size_t) u * GL + c]; }
#pragma unroll
        for (int j = 0; j < 3; ++j) cn[(size_t) j * GC + c] = v[j];
    }
}
void gdp(hipStream_t st, const float * qkv, const float * cs, float * cn, const float * cw, const float * sin, float * sout,
         const float * a, const float * dt, const float * nw, float * c, float * o, float * out, int n, float eps) {
    if (n <= 8) { LA(gdp_one_k, (GH), 256, qkv, cs, cn, cw, sin, sout, a, dt, nw, out, n, eps); return; }
    const float * g = qkv + GC;
    LA(gdp_conv_k, (dim3(GH, n)), 256, qkv, cs, cw, c);
    LA(gdp_win_k, ((GC + 255) / 256), 256, qkv, cs, cn, n);
    LA(gdp_rec_k, (GH), 256, c, g, sin, sout, a, dt, o, n);
    LA(gdp_fin_k, (dim3(GH * GV / 256, n)), 256, o, g, nw, out, eps);
}

// ---------------------------------------------------------------- attention
__global__ __launch_bounds__(256) void kv_store_k(const float * __restrict__ q, int ld, IdxW iw, __half * __restrict__ kc, __half * __restrict__ vc, __half * __restrict__ ic, int pos0, float eps) {
    __shared__ float red[32];
    const int t = blockIdx.x, d = threadIdx.x;
    const float * r = q + (size_t) t * ld + AH * AD; const size_t p = (size_t) pos0 + t;
    kc[p * AD + d] = __float2half(r[d]); vc[p * AD + d] = __float2half(r[AD + d]);
    const float x = d < ID ? r[2 * AD + d] : 0.f;
    const float mean = bsum(x, red) / ID, y = d < ID ? x - mean : 0.f;
    const float inv = rsqrtf(bsum(y * y, red) / ID + eps);
    if (d < ID) ic[p * ID + d] = __float2half(y * inv * iw.kn[d] + iw.kb[d]);
}
void kv_store(hipStream_t st, const float * q, int ld, const IdxW & iw, __half * kc, __half * vc, __half * ic, int pos0, int n, float eps) { LA(kv_store_k, (n), 256, q, ld, iw, kc, vc, ic, pos0, eps); }

__global__ __launch_bounds__(256) void idx_q_k(const float * __restrict__ x, IdxW iw, float * __restrict__ y, float eps) {   // layer norm of the indexer's query input
    __shared__ float red[32];
    const float * r = x + (size_t) blockIdx.x * E; const int d0 = threadIdx.x;
    float s = 0.f, v = 0.f;
    for (int d = d0; d < E; d += 256) s += r[d];
    const float m = bsum(s, red) / E;
    for (int d = d0; d < E; d += 256) v += (r[d] - m) * (r[d] - m);
    const float inv = rsqrtf(bsum(v, red) / E + eps);
    for (int d = d0; d < E; d += 256) y[(size_t) blockIdx.x * E + d] = (r[d] - m) * inv * iw.qn[d] + iw.qb[d];
}
void idx_q(hipStream_t st, const float * x, const IdxW & iw, float * y, int n, float eps) { LA(idx_q_k, (n), 256, x, iw, y, eps); }

// score[t][p] = sum_h relu(q_h . key_p) w_h; one position per thread, block = (256 positions, token)
__global__ __launch_bounds__(256) void idx_score_k(const float * __restrict__ q, const float * __restrict__ w, const __half * __restrict__ ic, float * __restrict__ score, int pos0, int ctx) {
    __shared__ float Q[IH][ID];
    const int t = blockIdx.y, p = blockIdx.x * 256 + threadIdx.x;
    for (int i = threadIdx.x; i < IH * ID; i += 256) Q[i / ID][i % ID] = q[(size_t) t * IH * ID + i];
    __syncthreads();
    if (p > pos0 + t) return;
    const uint4 * kp = (const uint4 *) (ic + (size_t) p * ID);
    float a[IH] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 4
    for (int j = 0; j < ID / 8; ++j) {
        const uint4 u = kp[j]; const __half * h = (const __half *) &u;
#pragma unroll
        for (int i = 0; i < 8; ++i) { const float v = __half2float(h[i]);
#pragma unroll
            for (int m = 0; m < IH; ++m) a[m] = fmaf(v, Q[m][8 * j + i], a[m]); }
    }
    float s = 0.f;
#pragma unroll
    for (int m = 0; m < IH; ++m) s += fmaxf(a[m], 0.f) * w[t * IH + m] * 0.04419417382415922f;   // 1 / sqrt(4 * 128)
    score[(size_t) t * ctx + p] = s;
}
// the TOPK positions with the best scores, in order of position (fewer than TOPK positions: all of them, the rest -1). Radix select on the sortable
// bits, 8 at a time; of equal scores at the limit the earliest positions win. Block = token
__global__ __launch_bounds__(256) void idx_top_k(const float * __restrict__ score, int * __restrict__ sel, int pos0, int ctx) {
    __shared__ unsigned hist[256]; __shared__ unsigned cnt[2][256]; __shared__ unsigned lim, need;
    const int t = blockIdx.x, id = threadIdx.x, np = pos0 + t + 1;
    const float * s = score + (size_t) t * ctx; int * o = sel + (size_t) t * TOPK;
    if (np <= TOPK) { for (int i = id; i < TOPK; i += 256) o[i] = i < np ? i : -1; return; }
    auto key = [&](int p) { const unsigned u = __float_as_uint(s[p]); return u & 0x80000000u ? ~u : u | 0x80000000u; };
    if (id == 0) { lim = 0; need = TOPK; }
    __syncthreads();
    for (int sh = 24; sh >= 0; sh -= 8) {
        hist[id] = 0;
        __syncthreads();
        const unsigned pre = lim;
        for (int p = id; p < np; p += 256) { const unsigned k = key(p); if (sh == 24 || (k >> (sh + 8)) == (pre >> (sh + 8))) atomicAdd(&hist[(k >> sh) & 255], 1u); }
        __syncthreads();
        if (id == 0) {
            unsigned nd = need; int b = 255;
            for (; b > 0 && hist[b] < nd; --b) nd -= hist[b];
            lim = pre | ((unsigned) b << sh); need = nd;       // keys above lim's prefix are in; `need` more have it
        }
        __syncthreads();
    }
    const unsigned lm = lim, nd = need;
    const int per = (np + 255) / 256, p0 = id * per, p1 = min(np, p0 + per);
    unsigned gt = 0, eq = 0;
    for (int p = p0; p < p1; ++p) { const unsigned k = key(p); gt += k > lm; eq += k == lm; }
    cnt[0][id] = gt; cnt[1][id] = eq;
    __syncthreads();
    unsigned g = 0, q = 0;
    for (int i = 0; i < id; ++i) { g += cnt[0][i]; q += cnt[1][i]; }
    unsigned at = g + min(q, nd);
    for (int p = p0; p < p1; ++p) { const unsigned k = key(p); bool in = k > lm; if (k == lm) { in = q < nd; ++q; } if (in && at < (unsigned) TOPK) o[at++] = p; }
}
void idx_select(hipStream_t st, const float * q, const float * w, const __half * ic, float * score, int * sel, int pos0, int n, int ctx) {
    LA(idx_score_k, (dim3((pos0 + n + 255) / 256, n)), 256, q, w, ic, score, pos0, ctx);
    LA(idx_top_k, (n), 256, score, sel, pos0, ctx);
}

// 16 heads x 16 lanes, 16 values per lane; one softmax pass with a running maximum. Block = token
__global__ __launch_bounds__(256) void attn_k(const float * __restrict__ qkvi, int ld, const __half * __restrict__ kc, const __half * __restrict__ vc, const int * __restrict__ sel, float * __restrict__ out, int pos0) {
    const int t = blockIdx.x, h = threadIdx.x >> 4, l = threadIdx.x & 15;
    const float * qp = qkvi + (size_t) t * ld + h * AD + l * 16;
    const int * sp = sel ? sel + (size_t) t * TOPK : nullptr;
    const int np = sel ? min(TOPK, pos0 + t + 1) : pos0 + t + 1;
    float q[16], a[16], mx = -FLT_MAX, sw = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) { q[i] = qp[i] * (1.f / 16.f); a[i] = 0.f; }     // 1 / sqrt(256)
    constexpr int B = 4;
    for (int i0 = 0; i0 < np; i0 += B) {
        uint4 kr[B][2], vr[B][2];
#pragma unroll
        for (int b = 0; b < B; ++b) {
            const int i = min(i0 + b, np - 1); const size_t p = (size_t) (sp ? sp[i] : i) * AD + l * 16;
            kr[b][0] = *(G4 *) (kc + p); kr[b][1] = *(G4 *) (kc + p + 8); vr[b][0] = *(G4 *) (vc + p); vr[b][1] = *(G4 *) (vc + p + 8);
        }
#pragma unroll
        for (int b = 0; b < B; ++b) {
            if (i0 + b >= np) break;
            const __half * kh = (const __half *) kr[b], * vh = (const __half *) vr[b];
            float s = 0.f;
#pragma unroll
            for (int i = 0; i < 16; ++i) s = fmaf(q[i], __half2float(kh[i]), s);
            s = wsum<16>(s);
            if (s > mx) {
                const float f = __expf(mx - s);
                sw *= f; mx = s;
#pragma unroll
                for (int i = 0; i < 16; ++i) a[i] *= f;
            }
            const float w = __expf(s - mx);
            sw += w;
#pragma unroll
            for (int i = 0; i < 16; ++i) a[i] = fmaf(w, __half2float(vh[i]), a[i]);
        }
    }
    float * o = out + (size_t) t * AH * AD + h * AD + l * 16;
    const float inv = 1.f / sw;
#pragma unroll
    for (int i = 0; i < 16; ++i) o[i] = a[i] * inv;
}
void attn(hipStream_t st, const float * q, int ld, const __half * kc, const __half * vc, const int * sel, float * out, int pos0, int n) { LA(attn_k, (n), 256, q, ld, kc, vc, sel, out, pos0); }

}  // namespace nk
