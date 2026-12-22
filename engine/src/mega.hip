// AMPERE decode megakernel for Qwen4-35B-A3B (gfx1200, wave32): 1..TMAX tokens per launch, each weight read once.
// All blocks are co-resident and walk the same phase sequence; a phase splits its work over the blocks and ends in a
// grid barrier. Matvec inputs are quantized to int8 per 32 values (q8.hpp): a thread keeps its 64-value chunk of every
// token's input in registers and dots it with each weight chunk it loads, so a launch of n tokens (draft verification)
// costs one pass over the weights instead of n. Phases with a token-to-token dependency (delta-net recurrence, PLE
// history) loop over the tokens inside the phase; the MoE runs over the union of the tokens' experts.
#define MK_AS
#include "mega.hpp"
#include "mattn.hpp"
#include <cstring>
#include <type_traits>
#include "quant.hpp"
#include "q8.hpp"
#include "kv.hpp"

#ifndef AE_PH
#define AE_PH __forceinline__
#endif
#ifndef AE_SLEEP
#define AE_SLEEP 8   // barrier poll interval (s_sleep units of 64 clocks): 1 congested the L2 channel of the counter (75 vs 81 t/s)
#endif

namespace mk {

__constant__ Glob gk;   // the model and the scratch buffers: read with scalar loads from every phase

// The kernel is one function: values derived from the thread id or from gk that do not change across the layer loop
// would be hoisted out of it and kept live through every phase (hundreds of registers, spilled to scratch). Each phase
// takes fresh opaque copies (AE_G, tid()), so its values live only inside the phase.
__device__ __forceinline__ const Glob & gl() { int z = 0; asm volatile("" : "+s"(z)); return (&gk)[z]; }
__device__ __forceinline__ unsigned tid() { unsigned v = __builtin_amdgcn_workitem_id_x(); asm volatile("" : "+v"(v)); return v; }
__device__ __forceinline__ unsigned bid() { unsigned v = blockIdx.x; asm volatile("" : "+s"(v)); return v; }
__device__ __forceinline__ unsigned nbl() { unsigned v = gk.ncb; asm volatile("" : "+s"(v)); return v; }   // compute blocks
#define AE_G const Glob & g = gl()

using namespace k;

constexpr int NT = 256;
constexpr int E = 2048;   // n_embd
constexpr int HC = 4;     // hyper-connection streams
constexpr int HD = 256;   // attention head dim
constexpr int DK = 128;   // delta-net head dim
constexpr int NFF = 512;  // expert ffn
constexpr int LO = 256;   // hc low rank
constexpr int HKS = 8, HKW = HC * E / HKS, HMR = mk::HC_MAXR;   // hc_down: K-slices, values per slice, max rows of W_di
constexpr int XQB = TMAX * XSL * NFF;   // staged int8 inputs: TMAX x 4096 (dense) or TMAX x 9 slots x 512 (expert down)
constexpr int XDB = XQB / 32;         // their (scale, sum) per 32 values
constexpr int PCAP = 1024;            // deferred-reduction partials
#ifndef AE_MATT_WMMA
#define AE_MATT_WMMA 1                // attention on the matrix cores (mattn.hpp); 0: the per-head FMA loop below
#endif
#ifndef AE_MATT_MIN
#define AE_MATT_MIN 1024              // ... from this many cache positions (below, both take ~30 us a layer: short contexts
#endif                                // keep the FMA loop's exact results)
constexpr int MAXU = TMAX * MAXK + 1; // distinct experts of a launch + the shared one

struct Smem {
    float red[64]; int ired[8];
    float sc[HC], gate[HC], ig[HC];
    int nu;
    int mark[256];
    unsigned long long tps[12]; int tp_ph, tp_n;
    int last;
    int tt;              // the token ple_apply works on
    unsigned long long t_dead;   // wall clock after which this launch is abandoned (desktop safety)
    union {   // per-phase scratch; the staged inputs are dead once every thread holds its chunks (mv8_t syncs before part)
        struct {
            int8_t xq[XQB] __attribute__((aligned(16))); float2 xds[XDB] __attribute__((aligned(16)));
            // the routing of a layer, alive from route() to down_t(): behind the staged inputs, which are the only other scratch of these phases
            // (and mv, which is smaller)
            int ids[TMAX][MAXK]; float wts[TMAX][MAXK + 1]; int umask[MAXU], uslot[MAXU][TMAX]; const uint8_t * ug[MAXU], * ud[MAXU];
        };
        struct { float part[PCAP]; int prow[PCAP]; } mv;
        struct { float q[TMAX][DK], k[TMAX][DK], v[TMAX][DK], o[TMAX][DK]; float beta[TMAX], decay[TMAX]; } gd;
        float sacc[8][HD];
        struct { float m[TMAX * 8 * 32], l[TMAX * 8 * 32]; } am;   // attention merge: per (token, head, split)
        struct { float k[4][8][32]; float v[4][8][32]; } akv;      // cooperative KV decode scratch (8 KiB, bank-conflict-free)
        mattn::Scratch wa;                                         // attention on the matrix cores (26 KiB)
        struct { float mx[NT]; float v[1024]; int i[1024]; int n; float thr; } tk;   // draft: top-k selection
        float dsc[256];   // draft: gate * predecessor row
        struct { unsigned h[256]; unsigned cut0, cut1, above0, cnt; float sh[4 + QSA_D]; } qsa;
    };
};

__shared__ Smem s;   // file scope: every phase addresses it with LDS instructions (a reference parameter would make them flat)

// token n's copy of a per-token scratch buffer
template <class P> __device__ __forceinline__ P tnp(P p, int n) {
    return reinterpret_cast<P>(reinterpret_cast<uintptr_t>(p) + (uintptr_t) n * (uintptr_t) gk.tsb);
}
#define TN(p, n) tnp(p, n)
#define TB(p) tnp(p, s.tt)
// a launch past its deadline: long loops stop (only loops without a block barrier inside, so stopping per wave is safe)
// and the host reports an error. A hung persistent kernel cannot be killed and takes the desktop GPU down with it.
// the clock read is a message to the shader processor (slow): hot loops check it only every 64th pass (dead_every)
__device__ __forceinline__ bool dead() {
    if (wall_clock64() <= s.t_dead) return false;
    __hip_atomic_store(&gk.in->err, 2, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    return true;
}
__device__ __forceinline__ bool dead_every(int & n) { return ((++n) & 63) == 0 && dead(); }
#define VG nbl()
#define VB bid()

// values every lane agrees on (types, row counts, flags read from memory): keep them in scalar registers, so loops and
// switches that contain barriers are not compiled as divergent code (that deadlocks the block)
__device__ __forceinline__ int uni(int v) { return __builtin_amdgcn_readfirstlane(v); }

// ---------------------------------------------------------------- grid barrier
enum Ph { PH_START, PH_PLE, PH_HCD_A, PH_HCU_A, PH_QKVZ, PH_GDN, PH_GDN_OUT, PH_QKV, PH_APREP, PH_ASPLIT, PH_AOUT,
          PH_HCD_F, PH_HCU_F, PH_ROUTER, PH_GATEUP, PH_DOWN, PH_HEAD_HCD, PH_HEAD_HCU, PH_OUTPUT, PH_N };
#define TPI(ph) const bool tp_ = g.trace && bid() == 1 && tid() == 0; \
    if (tp_) { s.tp_ph = (ph); s.tp_n = 1; s.tps[0] = wall_clock64(); }
#define TP(dep) do { if (tp_ && s.tp_n < 12) s.tps[s.tp_n++] = (unsigned long long) ((dep) != 12345.f) * wall_clock64(); } while (0)

// L2 prefetch of this block's first rows of the next phase's matrix, issued while the barrier spins (waves 1..7)
__device__ __forceinline__ unsigned pf_range(const uint8_t * p, unsigned bytes) {
    unsigned a = 0;
    for (unsigned o = (tid() - 32) * 128; o < bytes; o += (NT - 32) * 128) a += *(const unsigned *) (p + o);
    return a;
}
__device__ __forceinline__ unsigned pf_mat(const MatD * m, int C, int hcup) {
    const int rows = uni(m->rows); const unsigned rb = uni(m->rb); const int G = nbl(), b = bid();
    const uint8_t * d = m->d;
    unsigned a = 0;
    if (hcup == 2) {   // hc_down (split-K): this block's rows of its K-slice (its first work item)
        const int K = uni(m->K), ng = max(1, G / HKS), rpg = (rows + ng - 1) / ng;
        if (b >= HKS * ng) return 0;
        const int ks = b % HKS, rg = b / HKS, r0 = rg * rpg, r1 = min(rows, r0 + rpg);
        const unsigned sb = rb / (unsigned) (K / 256) * (HKW / 256), lpr = (sb + 127) / 128;
        const uint8_t * base = d + (size_t) ks * sb;
        for (unsigned i = tid() - 32; i < (unsigned) (r1 - r0) * lpr; i += NT - 32)
            a += *(const unsigned *) (base + (size_t) (r0 + i / lpr) * rb + (i % lpr) * 128);
        return a;
    }
    if (hcup) {   // hc_up: block b handles d in [b E / G, (b+1) E / G) of every stream
        const int d0 = b * E / G, d1 = (b + 1) * E / G;
        for (int st = 0; st < HC; ++st) a += pf_range(d + (size_t) (st * E + d0) * rb, (d1 - d0) * rb);
        return a;
    }
    const int RPI = NT / C, R = rows / G >= 2 * RPI ? 2 : 1, RW = R * RPI, nit = (rows + RW - 1) / RW;
    unsigned tot = 0;
    const unsigned cap = uni(gk.pfcap);
    for (int it = b; it < nit && tot < cap; it += G) {
        const int n = min(RW, rows - it * RW);
        a += pf_range(d + (size_t) it * RW * rb, n * rb); tot += n * rb;
    }
    return a;
}

__device__ __forceinline__ void gsync(unsigned & target, int ph = 0, const MatD * pm = nullptr, int C = 32, int hcup = 0,
                                      const void * pr = nullptr, unsigned prn = 0) {
    AE_G;
    target += nbl();
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    unsigned pfa = 0;
    if (g.prefetch && tid() >= 32) {
        if (pm) pfa = pf_mat(pm, C, hcup);
        else if (pr) pfa = pf_range((const uint8_t *) pr, prn);
    }
    if (g.trace && bid() == 1 && tid() == 0 && s.tp_n > 0) {
        unsigned long long * d = g.trace + 4096 + 2047 * 256 + s.tp_ph * 12;
        for (int k = 0; k < s.tp_n; ++k) d[k] += s.tps[k];
        s.tp_n = 0;
    }
    if (tid() == 0) {
        if (__hip_atomic_load(&g.in->err, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) == 0) {
            if (bid() < 256) __hip_atomic_store(&g.in->prog[bid()], (int) (target / nbl()), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            if (g.trace && bid() < 256) g.trace[4096 + (target / nbl()) * 256 + bid()] = wall_clock64();
            __hip_atomic_fetch_add(g.bar, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            unsigned spins = 0;
            while (__hip_atomic_load(g.bar, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < target) {
                __builtin_amdgcn_s_sleep(AE_SLEEP);
                if ((++spins & 1023) == 0) {   // a block never arrived: give up instead of hanging the desktop GPU
                    if (dead() || __hip_atomic_load(&g.in->err, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)) break;
                    if (spins > (1u << 22)) {
                        int z = 0;
                        __hip_atomic_compare_exchange_strong(&g.in->err, &z, 1, __ATOMIC_RELAXED, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                        break;
                    }
                }
            }
        }
    }
    __syncthreads();
    asm volatile("" :: "v"(pfa));
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    if (g.trace && bid() == 0 && tid() == 0) {
        const unsigned long long t = wall_clock64();
        const unsigned i = target / nbl();
        g.trace[2 * i] = ph; g.trace[2 * i + 1] = t;
    }
}

// ---------------------------------------------------------------- block reductions
__device__ __forceinline__ float bsum(float v) {
    v = dsum<32>(v);
    const int w = tid() >> 5, l = tid() & 31;
    __syncthreads();
    if (l == 0) s.red[w] = v;
    __syncthreads();
    float t = l < (NT >> 5) ? s.red[l] : 0.f;
    return dsum<32>(t);
}
__device__ __forceinline__ void bsum2(float & a, float & b) {
    a = dsum<32>(a); b = dsum<32>(b);
    const int w = tid() >> 5, l = tid() & 31;
    __syncthreads();
    if (l == 0) { s.red[w] = a; s.red[8 + w] = b; }
    __syncthreads();
    a = dsum<32>(l < 8 ? s.red[l] : 0.f); b = dsum<32>(l < 8 ? s.red[8 + l] : 0.f);
}
__device__ __forceinline__ void bsum4(float * v) {
    for (int i = 0; i < 4; ++i) v[i] = dsum<32>(v[i]);
    const int w = tid() >> 5, l = tid() & 31;
    __syncthreads();
    if (l == 0) for (int i = 0; i < 4; ++i) s.red[i * 8 + w] = v[i];
    __syncthreads();
    for (int i = 0; i < 4; ++i) { float t = l < 8 ? s.red[i * 8 + l] : 0.f; v[i] = dsum<32>(t); }
}
__device__ __forceinline__ void bsum8(float * v) {
    for (int i = 0; i < 8; ++i) v[i] = dsum<32>(v[i]);
    const int w = tid() >> 5, l = tid() & 31;
    __syncthreads();
    if (l == 0) for (int i = 0; i < 8; ++i) s.red[i * 8 + w] = v[i];
    __syncthreads();
    for (int i = 0; i < 8; ++i) { float t = l < 8 ? s.red[i * 8 + l] : 0.f; v[i] = dsum<32>(t); }
}

__device__ __forceinline__ void ld64(AE_GL const float * p, float * xr) {
    AE_GL const float4 * q = (AE_GL const float4 *) p;
#pragma unroll
    for (int i = 0; i < 16; ++i) { const float4 v = q[i]; xr[4 * i] = v.x; xr[4 * i + 1] = v.y; xr[4 * i + 2] = v.z; xr[4 * i + 3] = v.w; }
}

// ---------------------------------------------------------------- int8 input staging
// quantize nt vectors xp(n)[0..K) into s.xq (int8, token n at n*K) / s.xds ((scale, sum) per 32 values)
// 8 threads cooperate per 32-value block (coalesced 128B float4 loads across lanes)
template <class XPF> __device__ __forceinline__ void stage8(XPF && xp, int K, int nt) {
    const int nb = K >> 5;
    const int tot = nt * nb * 8;
    for (int i = tid(); i < tot; i += NT) {
        const int sub = i & 7, blk = i >> 3, n = blk / nb, b = blk - n * nb;
        const float4 f = ((AE_GL const float4 *) (xp(n) + 32 * b))[sub];
        const float am = dmax<8>(fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w))));
        const float sm = dsum<8>((f.x + f.y) + (f.z + f.w));
        const float id = am > 0.f ? 127.0f / am : 0.f;
        ((int *) (s.xq + n * K + 32 * b))[sub] = pack4(f.x * id, f.y * id, f.z * id, f.w * id);
        if (sub == 0) s.xds[n * nb + b] = make_float2(am * (1.0f / 127.0f), sm);
    }
    __syncthreads();
}
// orthonormal H32-rotated int8 input staging: 8 threads cooperate per 32-value block (coalesced float4 loads)
template <class XPF> __device__ __forceinline__ void stage8_wht(XPF && xp, int K, int nt) {
    const int nb = K >> 5;
    const int tot = nt * nb * 8;
    constexpr float inv = 0.1767766952966369f;   // 1 / sqrt(32)
    for (int i = tid(); i < tot; i += NT) {
        const int sub = i & 7, blk = i >> 3, n = blk / nb, b = blk - n * nb;
        const float4 f = ((AE_GL const float4 *) (xp(n) + 32 * b))[sub];
        float v0 = f.x, v1 = f.y, v2 = f.z, v3 = f.w;
        wht32_8(v0, v1, v2, v3, sub);
        const float am = dmax<8>(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
        const float sm = dsum<8>((v0 + v1) + (v2 + v3));
        const float id = am > 0.f ? 127.0f / am : 0.f;
        ((int *) (s.xq + n * K + 32 * b))[sub] = pack4(v0 * id, v1 * id, v2 * id, v3 * id);
        if (sub == 0) s.xds[n * nb + b] = make_float2(am * (inv / 127.0f), sm * inv);
    }
    __syncthreads();
}
// chunk c (64 values) of the staged vector at byte offset qoff / (scale, sum) offset doff
__device__ __forceinline__ void ldx_at(int qoff, int doff, int c, XQ & x) {
    const int4 * p = (const int4 *) (s.xq + qoff + 64 * c);
    const int4 a = p[0], b = p[1], cc = p[2], d = p[3];
    x.q[0] = a.x; x.q[1] = a.y; x.q[2] = a.z; x.q[3] = a.w; x.q[4] = b.x; x.q[5] = b.y; x.q[6] = b.z; x.q[7] = b.w;
    x.q[8] = cc.x; x.q[9] = cc.y; x.q[10] = cc.z; x.q[11] = cc.w; x.q[12] = d.x; x.q[13] = d.y; x.q[14] = d.z; x.q[15] = d.w;
    const float4 ds = *(const float4 *) (s.xds + doff + 2 * c);
    x.d0 = ds.x; x.s0 = ds.y; x.d1 = ds.z; x.s1 = ds.w;
}
template <int N> __device__ __forceinline__ void ldxn(int nt, int K, int c, XQ * x) {
#pragma unroll
    for (int n = 0; n < N; ++n) { if (n < nt) ldx_at(n * K, n * (K >> 5), c, x[n]); else xq_zero(x[n]); }
}

// ---------------------------------------------------------------- generic matvec over 1..N tokens
// rows split over the blocks (R rows per thread per pass); C threads per row, thread c holds chunk c of every token's
// input (x[N]); out(n, r, value, slot) for each token n and row r. C >= 64 (K >= 4096) adds the wave partials in LDS.
// tokens a row serves (bit n = token n): every token, or (MoE) the tokens routed to the row's expert
struct AllTok { __device__ __forceinline__ unsigned operator()(int) const { return ~0u; } };
template <int TY, int N, class TM>
__device__ __forceinline__ void d8_row(const uint8_t * row, int K, int c, const XQ * x, float * acc, int r, TM & tm) {
    if constexpr (std::is_same_v<TM, AllTok>) D8<TY>::template f<N>(row, K, c, x, acc);
    else D8<TY>::template fm<N>(row, K, c, x, acc, tm(r));
}
template <int TY, int C, int R, int N, class RP, class OUT, class TM = AllTok>
__device__ __forceinline__ void mv8_t(int nrows, int K, const XQ * x, RP && rowp, OUT && out, TM tm = TM{}) {
    constexpr int RPI = NT / C, RW = R * RPI, V = R * N;
    nrows = uni(nrows);
    const int c = tid() % C, gi = tid() / C, lane = tid() & 31;
    const int nit = (nrows + RW - 1) / RW;
    if ((int) VB >= nit) return;   // block-uniform
    if constexpr (C <= 32) {
        int dk = 0;
        for (int it = VB; it < nit; it += VG) {
            if (dead_every(dk)) break;
            float acc[V];
#pragma unroll
            for (int i = 0; i < V; ++i) acc[i] = 0.f;
#pragma unroll
            for (int k = 0; k < R; ++k) {
                const int r = it * RW + k * RPI + gi;
                if (r < nrows) d8_row<TY, N>(rowp(r), K, c, x, acc + k * N, r, tm);
            }
            xp_run<V, C>(acc);
            if (XP<V, C>::writer(lane)) {
                const int b0 = XP<V, C>::base(lane);
#pragma unroll
                for (int j = 0; j < XP<V, C>::OUT; ++j) {
                    const int idx = b0 + j, k = idx / N, n = idx % N, r = it * RW + k * RPI + gi;
                    if (r < nrows) out(n, r, acc[j], j);
                }
            }
        }
    } else {
        constexpr int W = C / 32, CAP = PCAP / W;
        static_assert(RW * N <= CAP, "partials");
        const int wg = (tid() % C) >> 5;
        int nl = 0;
        __syncthreads();   // s.mv overlays the staged inputs the block has just read
        auto flush = [&]() {
            __syncthreads();
            for (int i = tid(); i < nl; i += NT) {
                float a = 0.f;
#pragma unroll
                for (int w = 0; w < W; ++w) a += s.mv.part[i * W + w];
                const int pr = s.mv.prow[i];
                if (pr >= 0) out(pr & 3, pr >> 2, a, 0);
            }
            __syncthreads();
            nl = 0;
        };
        for (int it = VB; it < nit; it += VG) {
            if (nl + RW * N > CAP) flush();
            float acc[V];
#pragma unroll
            for (int i = 0; i < V; ++i) acc[i] = 0.f;
#pragma unroll
            for (int k = 0; k < R; ++k) {
                const int r = it * RW + k * RPI + gi;
                if (r < nrows) d8_row<TY, N>(rowp(r), K, c, x, acc + k * N, r, tm);
            }
            xp_run<V, 32>(acc);
            if (XP<V, 32>::writer(lane)) {
                const int b0 = XP<V, 32>::base(lane);
#pragma unroll
                for (int j = 0; j < XP<V, 32>::OUT; ++j) {
                    const int idx = b0 + j, k = idx / N, n = idx % N, r = it * RW + k * RPI + gi;
                    const int ls = nl + (k * RPI + gi) * N + n;
                    s.mv.part[ls * W + wg] = acc[j];
                    if (wg == 0) s.mv.prow[ls] = r < nrows ? (r << 2) | n : -1;
                }
            }
            nl += RW * N;
        }
        flush();
    }
}

template <int TY, int C, int N, class RP, class OUT, class TM = AllTok>
__device__ __forceinline__ void mv8_r(int nrows, int K, const XQ * x, RP && rowp, OUT && out, TM tm = TM{}) {
    constexpr int RPI = NT / C;
    const int per = uni(nrows) / (int) VG;
    if constexpr (N == 1) { if (per >= 4 * RPI) { mv8_t<TY, C, 4, N>(nrows, K, x, rowp, out, tm); return; } }
    if (per >= 2 * RPI) mv8_t<TY, C, 2, N>(nrows, K, x, rowp, out, tm);
    else mv8_t<TY, C, 1, N>(nrows, K, x, rowp, out, tm);
}

#define AE_DENSE(ty, F) switch (uni(ty)) { \
        case Q8_0R: F(Q8_0R); break; case Q5_K: F(Q5_K); break; case Q6_KR: F(Q6_KR); break; \
        case Q4_K: F(Q4_K); break; case IQ4_XS: F(IQ4_XS); break; default: break; }

template <int C, int N, class OUT>
__device__ __forceinline__ void mv8(const MatD & m, const XQ * x, OUT && out) {
    const uint8_t * d = m.d; const unsigned rb = uni(m.rb); const int K = uni(m.K), rows = uni(m.rows);
    auto rp = [&](int r) { return d + (size_t) r * rb; };
#define F(T) mv8_r<T, C, N>(rows, K, x, rp, out)
    AE_DENSE(m.type, F)
#undef F
}

// x staged from global, then one matrix (K = 64 C)
template <int C, int N, class XPF, class OUT>
__device__ AE_PH void mv8_plain(int nt, const MatD & m, XPF && xp, OUT && out) {
    stage8(xp, uni(m.K), nt);
    XQ x[N];
    ldxn<N>(nt, uni(m.K), tid() % C, x);
    mv8<C, N>(m, x, out);
}

__device__ __forceinline__ float4 f4fma(float4 a, float s, float4 b) { return make_float4(fmaf(a.x, s, b.x), fmaf(a.y, s, b.y), fmaf(a.z, s, b.z), fmaf(a.w, s, b.w)); }
__device__ __forceinline__ float4 f4mul(float4 a, float4 b) { return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w); }

// ---------------------------------------------------------------- hc mixer, part 1 (split-K)
// r = rin + add * 2 sigmoid(inj[s]) per stream s (-> rout) and xr = r * wn (-> xn, not normalized: a stream's 1 / rms is
// one scalar for the whole stream, so hc_up applies it to the finished dot products and to xn). W_di is cut into HKS
// K-slices of HKW values (two per stream) x row groups: block (slice ks, group rg) dots its rows' slice with the int8
// xr of the slice and writes the partial sums hcp[ks][row][n]; the rg == 0 block of a slice also stores rout / xn of
// the slice and its partial sum of r^2 (hcss[ks][n]). A block reads 1024 input values per token instead of all 8192.
template <int TY, int N>
__device__ AE_PH void hc_down_t(int nt, AE_GL const float * rin, AE_GL float * rout, AE_GL const float * add, AE_GL const float * inj,
                               AE_GL const float * wn, const MatD & wdi, AE_GL float * xn, AE_GL float * hcp, AE_GL float * hcss) {
    const int t = tid(), lane = t & 31, w = t >> 5;
    const int rows = uni(wdi.rows), K = uni(wdi.K), G = (int) VG, ng = max(1, G / HKS), rpg = (rows + ng - 1) / ng;
    const unsigned rb = uni(wdi.rb), sb = rb / (unsigned) (K / 256) * (HKW / 256);   // bytes of a row's slice
    const uint8_t * wd = wdi.d;
    for (int wi = VB; wi < HKS * ng; wi += G) {   // block-uniform
        const int ks = wi % HKS, rg = wi / HKS, st = ks / (HKS / HC), k0 = ks * HKW;
        const bool wr = rg == 0;
        const float4 wv = ((AE_GL const float4 *) (wn + k0))[t];
        float4 r[N], ad[N]; float ij[N];   // unconditional loads (every token slot exists): no waits under branches
#pragma unroll
        for (int n = 0; n < N; ++n) {
            r[n] = ((AE_GL const float4 *) (TN(rin, n) + k0))[t];
            ad[n] = make_float4(0.f, 0.f, 0.f, 0.f); ij[n] = 0.f;
            if (add) { ad[n] = ((AE_GL const float4 *) (TN(add, n) + k0 % E))[t]; ij[n] = TN(inj, n)[st]; }
        }
#pragma unroll
        for (int n = 0; n < N; ++n) {
            if (add) r[n] = f4fma(ad[n], 2.0f * sigm(ij[n]), r[n]);
            if (n >= nt) r[n] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
        float ss[N];
#pragma unroll
        for (int n = 0; n < N; ++n) {
            ss[n] = r[n].x * r[n].x + r[n].y * r[n].y + r[n].z * r[n].z + r[n].w * r[n].w;
            if (n >= nt) continue;
            const float4 v = f4mul(r[n], wv);
            if (wr) { ((AE_GL float4 *) (TN(rout, n) + k0))[t] = r[n]; ((AE_GL float4 *) (TN(xn, n) + k0))[t] = v; }
            const float am = dmax<8>(fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
            const float sm = dsum<8>((v.x + v.y) + (v.z + v.w));
            const float id = am > 0.f ? 127.0f / am : 0.f;
            ((int *) s.xq)[n * (HKW / 4) + t] = pack4(v.x * id, v.y * id, v.z * id, v.w * id);
            if ((t & 7) == 0) s.xds[n * (HKW / 32) + t / 8] = make_float2(am * (1.0f / 127.0f), sm);
        }
        if (wr) {
#pragma unroll
            for (int n = 0; n < N; ++n) { const float v = dsum<32>(ss[n]); if (lane == 0) s.red[N * w + n] = v; }
        }
        __syncthreads();
        if (wr && t < nt) {
            float a = 0.f;
            for (int ww = 0; ww < NT / 32; ++ww) a += s.red[N * ww + t];
            hcss[ks * TMAX + t] = a;
        }
        constexpr int C = HKW / 64, RPI = NT / C, R = 4, RW = R * RPI, V = R * N;
        const int c = t % C, gi = t / C;
        XQ x[N];
#pragma unroll
        for (int n = 0; n < N; ++n) { if (n < nt) ldx_at(n * HKW, n * (HKW / 32), c, x[n]); else xq_zero(x[n]); }
        const int r0 = rg * rpg, r1 = min(rows, r0 + rpg);
        for (int rr = r0; rr < r1; rr += RW) {   // block-uniform
            float acc[V];
#pragma unroll
            for (int i = 0; i < V; ++i) acc[i] = 0.f;
#pragma unroll
            for (int k = 0; k < R; ++k) {
                const int row = rr + k * RPI + gi;
                if (row < r1) D8<TY>::template f<N>(wd + (size_t) row * rb + (size_t) ks * sb, HKW, c, x, acc + k * N);
            }
            xp_run<V, C>(acc);
            if (XP<V, C>::writer(lane)) {
                const int b0 = XP<V, C>::base(lane);
#pragma unroll
                for (int j = 0; j < XP<V, C>::OUT; ++j) {
                    const int idx = b0 + j, k = idx / N, n = idx % N, row = rr + k * RPI + gi;
                    if (row < r1 && n < nt) hcp[((size_t) ks * HMR + row) * TMAX + n] = acc[j];
                }
            }
        }
        __syncthreads();   // this slice's LDS is dead (next work item, or a stage8 after the mixer)
    }
}

#define AE_HCD(ty, F) switch (uni(ty)) { \
        case Q8_0R: F(Q8_0R); break; case Q5_K: F(Q5_K); break; case Q4_K: F(Q4_K); break; case IQ4_XS: F(IQ4_XS); break; default: break; }
template <int N>
__device__ __forceinline__ void hc_down(int nt, AE_GL const float * rin, AE_GL float * rout, AE_GL const float * add, AE_GL const float * inj,
                                        AE_GL const float * wn, const MatD & wdi, int ph = -1) {
    AE_G;
    const bool tp_ = ph >= 0 && g.trace && bid() == 1 && tid() == 0;
    if (tp_) { s.tp_ph = ph; s.tp_n = 1; s.tps[0] = wall_clock64(); }
#define F(T) hc_down_t<T, N>(nt, rin, rout, add, inj, wn, wdi, g.xn, g.hcp, g.hcss)
    AE_HCD(wdi.type, F)   // types whose 256-value blocks stand alone (the host checks; Q6_KR rows are not sliceable)
#undef F
    TP(0.f);
}

// ---------------------------------------------------------------- hc mixer, part 2
// hc_up input: the streams' 1 / rms from the slices' sums of r^2; li = sum over the slices of inv(stream) * partial / HC.
// silu(li[0..LO)) is staged as int8 per 32 rows (one wave, thread t = row t) and taken as matvec chunks (4 threads per
// row); rows LO..lrows (the next mixer's inject gates) are written to li by block 0.
template <int N>
__device__ __forceinline__ void hcu_stage(int nt, AE_GL const float * hcp, AE_GL const float * hcss, float eps, AE_GL float * li,
                                          int lrows, XQ * x, float (&inv)[HC][N]) {
    static_assert(TMAX == 4 && NT == LO, "hcp rows are float4 over the tokens; one thread per row");
    const int t = tid(), lane = t & 31, w = t >> 5;
#pragma unroll
    for (int s4 = 0; s4 < HC; ++s4) {
        const float4 a = ((AE_GL const float4 *) hcss)[2 * s4], b = ((AE_GL const float4 *) hcss)[2 * s4 + 1];
        const float tt[4] = {a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w};
#pragma unroll
        for (int n = 0; n < N; ++n) inv[s4][n] = rsqrtf(tt[n] / E + eps);
    }
    // row t and (block 0, t < lrows - LO) inject row LO + t: every load in one round trip
    const bool ij = (int) VB == 0 && t < lrows - LO;
    float4 p[HKS], q[HKS];
#pragma unroll
    for (int ks = 0; ks < HKS; ++ks) {
        p[ks] = ((AE_GL const float4 *) hcp)[ks * HMR + t];
        if (ij) q[ks] = ((AE_GL const float4 *) hcp)[ks * HMR + LO + (t & 7)];
    }
    auto li_row = [&](const float4 * pp, float * v) {
#pragma unroll
        for (int n = 0; n < N; ++n) v[n] = 0.f;
#pragma unroll
        for (int ks = 0; ks < HKS; ++ks) {
            const float pv[4] = {pp[ks].x, pp[ks].y, pp[ks].z, pp[ks].w};
#pragma unroll
            for (int n = 0; n < N; ++n) v[n] += inv[ks / (HKS / HC)][n] * pv[n];
        }
#pragma unroll
        for (int n = 0; n < N; ++n) v[n] *= 1.0f / HC;
    };
    {
        float v[N]; li_row(p, v);
#pragma unroll
        for (int n = 0; n < N; ++n) {
            const float y = n < nt ? silu(v[n]) : 0.f;
            const float am = dmax<32>(fabsf(y)), sm = dsum<32>(y);
            const float id = am > 0.f ? 127.0f / am : 0.f;
            s.xq[n * LO + t] = (int8_t) (int) rintf(y * id);
            if (lane == 0) s.xds[n * (LO / 32) + w] = make_float2(am * (1.0f / 127.0f), sm);
        }
        if (ij) {
            float u[N]; li_row(q, u);
#pragma unroll
            for (int n = 0; n < N; ++n) if (n < nt) TN(li, n)[LO + t] = u[n];
        }
    }
    __syncthreads();
    ldxn<N>(nt, LO, t & 3, x);
}

// gate = W_up . silu(li[0..LO)), xm[d] = 1/HC sum_s xn[s][d] * sigmoid(gate[s*E+d]); 16 threads per d (4 streams x 4
// chunks), block b handles d in [b E / G, (b+1) E / G)
template <int TY, int N>
__device__ AE_PH void hc_up_t(int nt, const MatD & wup, AE_GL float * xm, AE_GL float * li, int lrows, AE_GL float * cap, int pos0, int ph) {
    AE_G;
    const bool tp_ = ph >= 0 && g.trace && bid() == 1 && tid() == 0;
    if (tp_) { s.tp_ph = ph; s.tp_n = 1; s.tps[0] = wall_clock64(); }
    const int c = tid() & 3, st = (tid() >> 2) & 3, dl = tid() >> 4, lane = tid() & 31;
    const int d0 = (int) (VB * E / VG), d1 = (int) ((VB + 1) * E / VG);
    XQ x[N]; float inv[HC][N];
    hcu_stage<N>(nt, g.hcp, g.hcss, g.eps, li, uni(lrows), x, inv);
    float iv[N];   // this thread's stream
#pragma unroll
    for (int n = 0; n < N; ++n) iv[n] = st == 0 ? inv[0][n] : st == 1 ? inv[1][n] : st == 2 ? inv[2][n] : inv[3][n];
    TP(x[0].d0);
    float lastm = 0.f;
    const uint8_t * wd = wup.d; const unsigned rb = uni(wup.rb);
    constexpr int R = 4, V = R * N;
    for (int db = d0; db < d1; db += 16 * R) {
        float acc[V];
#pragma unroll
        for (int i = 0; i < V; ++i) acc[i] = 0.f;
#pragma unroll
        for (int k = 0; k < R; ++k) {
            const int d = db + 16 * k + dl;
            if (d < d1) D8<TY>::template f<N>(wd + (size_t) (st * E + d) * rb, LO, c, x, acc + k * N);
        }
        xp_run<V, 4>(acc);
        const int b0 = XP<V, 4>::base(lane);
#pragma unroll
        for (int j = 0; j < XP<V, 4>::OUT; ++j) {
            const int idx = b0 + j, k = idx / N, n = idx % N, d = db + 16 * k + dl;
            const bool ok = d < d1 && n < nt;
            float m = ok ? TN(g.xn, n)[st * E + d] * iv[n] * sigm(acc[j]) : 0.f;
            m += xsh<4>(m); m += xsh<8>(m);   // the 4 streams
            lastm += m;
            if (ok && st == 0 && XP<V, 4>::writer(lane)) {
                TN(xm, n)[d] = m * (1.0f / HC);
                if (cap) cap[(size_t) ((pos0 + n) & (df::FR - 1)) * (df::NTAP * E) + d] = m * (1.0f / HC);   // DFlash2 feature
            }
        }
        if (db == d0) TP(lastm);
    }
    TP(lastm);
}
template <int N>
__device__ __forceinline__ void hc_up(int nt, const MatD & wup, AE_GL float * xm, AE_GL float * li, int lrows, AE_GL float * cap = nullptr,
                                      int pos0 = 0, int ph = -1) {
#define F(T) hc_up_t<T, N>(nt, wup, xm, li, lrows, cap, pos0, ph)
    AE_DENSE(wup.type, F)
#undef F
}

// ---------------------------------------------------------------- stacked matrices (qkvz + beta/alpha, q + k + v)
template <int N>
__device__ AE_PH void mv_seg(int nt, const MatS & m, AE_GL const float * x, AE_GL float * y,
                             const MatD * ex = nullptr, AE_GL float * ey = nullptr) {
    const int K = uni(m.m[0].K);
    stage8([&](int n) { return TN(x, n); }, K, nt);
    XQ xr[N];
    ldxn<N>(nt, K, tid() % 32, xr);
    int off = 0;
    for (int i = 0; i < uni(m.n); ++i) {
        AE_GL float * yo = y + off;
        mv8<32, N>(m.m[i], xr, [&](int n, int r, float v, int) { if (n < nt) TN(yo, n)[r] = v; });
        off += uni(m.m[i].rows);
    }
    if (ex && ey && uni(ex->rows) > 0)
        mv8<32, N>(*ex, xr, [&](int n, int r, float v, int) { if (n < nt) TN(ey, n)[r] = v; });
}

// ---------------------------------------------------------------- gated delta net
// one block per v head; the head's state stays in registers across the launch's tokens (wave w owns rows [16w, 16w+16),
// lane the columns [4 lane, 4 lane + 4)). Every load of the launch's tokens is issued up front and their conv, norms,
// beta and decay are computed in parallel; only the state recurrence runs token by token (no block barrier inside),
// then the gated RMSNorm of every token. Token n reads the conv window [slot window, inputs of tokens 0..n] and writes
// window and state to ring slot (slot + n + 1): keeping m tokens after a verification is slot += m.
template <int V> __device__ __forceinline__ void bsumv(float * v) {   // block sums of V <= 8 values; every thread gets them
    xp_run<V, 32>(v);
    const int w = tid() >> 5, lane = tid() & 31;
    __syncthreads();   // s.red may still be read by an earlier reduction
    if (XP<V, 32>::writer(lane)) {
        const int b0 = XP<V, 32>::base(lane);
#pragma unroll
        for (int j = 0; j < XP<V, 32>::OUT; ++j) s.red[w * V + b0 + j] = v[j];
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < V; ++i) {
        float a = 0.f;
#pragma unroll
        for (int ww = 0; ww < NT / 32; ++ww) a += s.red[ww * V + i];
        v[i] = a;
    }
}
__device__ AE_PH void gdn(int nt, const LayerD & l) {
    AE_G;
    const int nch = 2 * g.nk * DK + g.nv * DK;
    const int s0 = uni(g.in->slot);
    const size_t ssz = (size_t) g.nv * DK * DK;
    AE_GL const float * cs = l.conv_state + (size_t) s0 * 3 * nch;
    const int t = tid(), lane = t & 31, w = t >> 5;
    for (int h = VB; h < g.nv; h += VG) {
        const int kh = h % g.nk;
        const bool own_qk = h < g.nk;   // each q/k channel is shifted by exactly one block
        // every load of the prologue first (the conv-window stores below could alias them, so nothing is reordered)
        const bool qv = t < DK;   // q and v channel t, else k channel t - DK
        const int c0 = qv ? kh * DK + t : g.nk * DK + kh * DK + t - DK, c1 = 2 * g.nk * DK + h * DK + (t & (DK - 1));
        float x0[3 + TMAX], x1[3 + TMAX], zr[TMAX];   // unconditional loads (every token slot exists): a load
#pragma unroll                                     // under a branch is waited for before the branch closes
        for (int i = 0; i < 3; ++i) { x0[i] = cs[(size_t) i * nch + c0]; x1[i] = cs[(size_t) i * nch + c1]; }
#pragma unroll
        for (int n = 0; n < TMAX; ++n) {
            AE_GL const float * bn = TN(g.big, n);
            x0[3 + n] = bn[c0]; x1[3 + n] = bn[c1]; zr[n] = bn[nch + h * DK + (t & (DK - 1))];
        }
        const float4 w0 = *(AE_GL const float4 *) (l.conv_w + 4 * c0), w1 = *(AE_GL const float4 *) (l.conv_w + 4 * c1);
        AE_GL const float * ba = TN(g.big, min(t, TMAX - 1)) + nch + g.nv * DK;
        const float sb_ = ba[h], sa_ = ba[g.nv + h], dt_ = l.dt[h], aa_ = l.ssm_a[h];
        const float wn = l.ssm_norm[t & (DK - 1)];
        // then the convolutions, the window stores and the per-token scalars
        float red[2 * TMAX];   // per token: sum of q^2 (0..TMAX), of k^2 (TMAX..)
        float zg[TMAX];        // sigmoid(z) of channel t (t < DK)
#pragma unroll
        for (int n = 0; n < TMAX; ++n) {
            red[n] = red[TMAX + n] = 0.f; zg[n] = 0.f;
            if (n >= nt) continue;
            const float y0 = silu(w0.x * x0[n] + w0.y * x0[n + 1] + w0.z * x0[n + 2] + w0.w * x0[n + 3]);
            AE_GL float * cn = l.conv_state + (size_t) ((s0 + n + 1) % NSL) * 3 * nch;
            if (own_qk) { cn[c0] = x0[n + 1]; cn[nch + c0] = x0[n + 2]; cn[2 * nch + c0] = x0[n + 3]; }
            if (qv) {
                s.gd.q[n][t] = y0; red[n] = y0 * y0;
                s.gd.v[n][t] = silu(w1.x * x1[n] + w1.y * x1[n + 1] + w1.z * x1[n + 2] + w1.w * x1[n + 3]);
                cn[c1] = x1[n + 1]; cn[nch + c1] = x1[n + 2]; cn[2 * nch + c1] = x1[n + 3];
                zg[n] = sigm(zr[n]);
            } else { s.gd.k[n][t - DK] = y0; red[TMAX + n] = y0 * y0; }
        }
        if (t < nt) {
            s.gd.beta[t] = sigm(sb_);
            float aa = sa_ + dt_;
            aa = aa > 20.0f ? aa : log1pf(__expf(aa));
            s.gd.decay[t] = __expf(aa * aa_);
        }
        // the state (prefetched into L2 by the barrier before this phase) arrives during the reductions' barriers
        AE_GL const float4 * sb = (AE_GL const float4 *) (l.state + (size_t) s0 * ssz + (size_t) h * DK * DK) + lane;
        float4 S[16];
#pragma unroll
        for (int c = 0; c < 16; ++c) S[c] = sb[(size_t) (16 * w + c) * (DK / 4)];
        bsumv<2 * TMAX>(red);   // its barriers also publish the q / k / v rows and the scalars
        for (int n = 0; n < nt; ++n) {
            const float qn = rsqrtf(red[n] + g.eps), kn = rsqrtf(red[TMAX + n] + g.eps);
            const float beta = s.gd.beta[n], decay = s.gd.decay[n];
            const float4 q4 = ((const float4 *) s.gd.q[n])[lane], k4 = ((const float4 *) s.gd.k[n])[lane];
            AE_GL float4 * ob = (AE_GL float4 *) (l.state + (size_t) ((s0 + n + 1) % NSL) * ssz + (size_t) h * DK * DK) + lane;
            float p[16];
#pragma unroll
            for (int c = 0; c < 16; ++c) {
                S[c].x *= decay; S[c].y *= decay; S[c].z *= decay; S[c].w *= decay;
                p[c] = S[c].x * k4.x + S[c].y * k4.y + S[c].z * k4.z + S[c].w * k4.w;
            }
            xp_run<16, 32>(p);   // lanes 2r, 2r + 1 hold row 16 w + r's S . k
            const float dl = (s.gd.v[n][16 * w + lane / 2] - p[0] * kn) * beta * kn;
#pragma unroll
            for (int c = 0; c < 16; ++c) {
                const float d = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(dl), 2 * c));
                S[c].x += k4.x * d; S[c].y += k4.y * d; S[c].z += k4.z * d; S[c].w += k4.w * d;
                ob[(size_t) (16 * w + c) * (DK / 4)] = S[c];
                p[c] = S[c].x * q4.x + S[c].y * q4.y + S[c].z * q4.z + S[c].w * q4.w;
            }
            xp_run<16, 32>(p);
            if ((lane & 1) == 0) s.gd.o[n][16 * w + lane / 2] = p[0] * qn * rsqrtf((float) DK);
        }
        // gated RMSNorm of every token: rmsnorm(o) * w * sigmoid(z)
        __syncthreads();
        float ov[TMAX], sq[TMAX];
#pragma unroll
        for (int n = 0; n < TMAX; ++n) { ov[n] = (t < DK && n < nt) ? s.gd.o[n][t] : 0.f; sq[n] = ov[n] * ov[n]; }
        bsumv<TMAX>(sq);
        if (t < DK) {
#pragma unroll
            for (int n = 0; n < TMAX; ++n) if (n < nt) TN(g.gdn_o, n)[h * DK + t] = ov[n] * rsqrtf(sq[n] / DK + g.eps) * wn * zg[n];
        }
        __syncthreads();   // the block's next head reuses s.gd
    }
}

// ---------------------------------------------------------------- attention
// q -> qbuf (normed, roped), k, v -> cache at pos0 + n; one block per (token, q head / kv head / v head)
__device__ AE_PH void attn_prep(int nt, const LayerD & l, int pos0, int roff) {
    AE_G;
    const int t = tid(), nh = g.n_head, nkv = g.n_kv, nu = nh + 2 * nkv;
    const int tk = uni(g.kv_k), tv = uni(g.kv_v);
    const unsigned kb = kv_row_bytes(tk), vb = kv_row_bytes(tv);
    for (int u = VB; u < nt * nu; u += VG) {
        const int n = u / nu, b = u % nu, pos = pos0 + n;
        const float * big = TN(g.big, n);
        if (b >= nh + nkv) {
            const int gg = b - nh - nkv;
            kv_store(l.vc + ((size_t) pos * nkv + gg) * vb, tv, t, big[nh * 2 * HD + nkv * HD + gg * HD + t]);
            continue;
        }
        const bool isq = b < nh;
        float v = isq ? big[b * 2 * HD + t] : big[nh * 2 * HD + (b - nh) * HD + t];
        const float inv = rsqrtf(bsum(v * v) / HD + g.eps);
        v = v * inv * (isq ? l.q_norm[t] : l.k_norm[t]);
        s.sacc[0][t] = v;
        __syncthreads();
        if (t < g.n_rot) {
            const int half = g.n_rot / 2, i = t % half;
            const float th = (pos + roff) * powf(g.rope_base, -2.0f * i / g.n_rot);
            float sn, cs; sincosf(th, &sn, &cs);
            const float x0 = s.sacc[0][i], x1 = s.sacc[0][i + half];
            v = t < half ? x0 * cs - x1 * sn : x0 * sn + x1 * cs;
        }
        __syncthreads();
        if (isq) TN(g.qbuf, n)[b * HD + t] = v;
        else kv_store(l.kc + ((size_t) pos * nkv + (b - nh)) * kb, tk, t, v);
    }
}

// split-k attention: unit = (kv head, split of the positions); wave w is q head kv*8 + w, lane holds dims
// [8 lane, 8 lane + 8) for every token; token n sees positions <= pos0 + n. The position loop loads the K and V rows
// of U positions before using any (one memory latency per U positions). Partials [token][head][split][2 + HD]; the
// last split of a kv head to finish merges its heads (no extra grid barrier).
__device__ __forceinline__ int attn_ns(int npos, int nkv, int cap) {   // splits per kv head: >= ~16 positions each
    return max(1, min(min(cap, (int) VG / nkv), (npos + 15) / 16));
}
constexpr int PS = HD + 4;   // partial of one (token, head, split): acc[HD] | max | sum | 2 pad (16-byte rows)

// ---------------------------------------------------------------- QSA Lightning Indexer (decode<1..4>)
__device__ __forceinline__ float qsa_rms_rope128(float v, AE_GL const float * nw, int t, int pos, int nrot, float base, float eps) {
    const float sq = dsum<32>(v * v);
    const int w = t >> 5, l = t & 31;
    if (t < QSA_D && l == 0) s.qsa.sh[w] = sq;
    __syncthreads();
    const float tot = s.qsa.sh[0] + s.qsa.sh[1] + s.qsa.sh[2] + s.qsa.sh[3];
    if (t < QSA_D) {
        v = v * rsqrtf(tot / (float) QSA_D + eps) * nw[t];
        s.qsa.sh[4 + t] = v;
    }
    __syncthreads();
    if (t < nrot) {
        const int half = nrot / 2, i = t % half;
        const float th = (float) pos * powf(base, -2.0f * (float) i / (float) nrot);
        float sn, cs; sincosf(th, &sn, &cs);
        const float x0 = s.qsa.sh[4 + i], x1 = s.qsa.sh[4 + i + half];
        v = t < half ? x0 * cs - x1 * sn : x0 * sn + x1 * cs;
    }
    __syncthreads();
    return v;
}

__device__ AE_PH void qsa_prep(int nt, const LayerD & l, int pos0, int roff) {
    AE_G;
    const int t = tid();
    const int p_first = pos0 / QSA_KPOOL, p_end = (pos0 + nt) / QSA_KPOOL, n_new_p = p_end - p_first;
    const bool need_q = p_first > QSA_TOPP;
    const int n_q = need_q ? (nt * QSA_H) : 0;
    if (VB == 0 && need_q) g.idx_hist[t] = 0u;
    const int tot = nt + n_new_p + n_q;
    for (int u = VB; u < tot; u += VG) {
        if (u < nt) {
            if (t < QSA_D) l.idx_kraw[(size_t) ((pos0 + u) & (QSA_RAW - 1)) * QSA_D + t] =
                __float2half(TN(g.idx_buf, u)[QSA_H * QSA_D + t]);
        } else if (u < nt + n_new_p) {
            const int p = p_first + (u - nt);
            float sum = 0.f;
            if (t < QSA_D) {
#pragma unroll
                for (int j = 0; j < QSA_KPOOL; ++j) {
                    const int pos = p * QSA_KPOOL + j;
                    if (pos >= pos0) sum += TN(g.idx_buf, pos - pos0)[QSA_H * QSA_D + t];
                    else sum += __half2float(l.idx_kraw[(size_t) (pos & (QSA_RAW - 1)) * QSA_D + t]);
                }
            }
            const float v = qsa_rms_rope128(sum * 0.25f, l.idx_kn, t, p * QSA_KPOOL + roff, g.n_rot, g.rope_base, g.eps);
            if (t < QSA_D) l.idx_kp[(size_t) p * QSA_D + t] = __float2half(v);
        } else {
            const int qi = u - nt - n_new_p, tok = qi / QSA_H, h = qi % QSA_H;
            float v = t < QSA_D ? TN(g.idx_buf, tok)[h * QSA_D + t] : 0.f;
            v = qsa_rms_rope128(v, l.idx_qn, t, pos0 + tok + roff, g.n_rot, g.rope_base, g.eps);
            if (t < QSA_D) TN(g.idx_buf, tok)[h * QSA_D + t] = v;
        }
    }
}

__device__ AE_PH void qsa_score(int nt, const LayerD & l, int n_pool) {
    AE_G;
    using h8 = mattn::h8;
    using f8 = mattn::f8;
    const int t = tid(), lane = t & 31, w = t >> 5;
    s.qsa.h[t] = 0u;
    __syncthreads();
    const int l16 = lane & 15, kh8 = (lane >> 4) * 8;
    const int nq = nt * QSA_H;   // <= 16 (single WMMA row tile!)
    h8 qa0[8];
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        const int d0 = ks * 16 + kh8;
        const int t0 = l16 / QSA_H, h0 = l16 % QSA_H;
#pragma unroll
        for (int j = 0; j < 8; ++j)
            qa0[ks][j] = l16 < nq ? (_Float16) TN(g.idx_buf, t0)[h0 * QSA_D + d0 + j] : (_Float16) 0.f;
    }
    constexpr float inv_sq = 0.08838834764831845f;
    const int stride = (int) VG * 8 * 16;
    int dk = 0;
    for (int p0 = ((int) VB * 8 + w) * 16; p0 < n_pool; p0 += stride) {
        if (dead_every(dk)) break;
        const int p = p0 + l16;
        const bool valid = p < n_pool;
        f8 a0 = {0,0,0,0,0,0,0,0};
        AE_GL const _Float16 * krow = valid ? (AE_GL const _Float16 *) (l.idx_kp + (size_t) p * QSA_D) : nullptr;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            h8 b;
            if (valid) b = *(AE_GL const h8 *) (krow + ks * 16 + kh8);
            else { for (int j = 0; j < 8; ++j) b[j] = (_Float16) 0.f; }
            a0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(qa0[ks], b, a0);
        }
        const float s0 = fmaxf(a0[0], 0.f) + fmaxf(a0[1], 0.f) + fmaxf(a0[2], 0.f) + fmaxf(a0[3], 0.f);
        const float s1 = fmaxf(a0[4], 0.f) + fmaxf(a0[5], 0.f) + fmaxf(a0[6], 0.f) + fmaxf(a0[7], 0.f);
        float best = fmaxf(s0, s1);
        best = fmaxf(best, xsh<16>(best)) * inv_sq;
        if (lane < 16 && valid) {
            g.idx_scores[p] = best;
            const unsigned k = best > 0.f ? __float_as_uint(best) : 0u;
            atomicAdd(&s.qsa.h[(k >> 23) & 255u], 1u);
        }
    }
    __syncthreads();
    if (s.qsa.h[t]) atomicAdd(&g.idx_hist[t], s.qsa.h[t]);
}

__device__ AE_PH void qsa_select(int nt, int pos0) {
    AE_G;
    const int t = tid(), n_pool = pos0 / QSA_KPOOL;
    s.qsa.h[t] = g.idx_hist[t];
    __syncthreads();
    if (t == 0) {
        unsigned acc = 0; int b0 = 0;
        for (int b = 255; b >= 0; --b) {
            if (acc + s.qsa.h[b] >= (unsigned) QSA_TOPP) { b0 = b; break; }
            acc += s.qsa.h[b];
        }
        s.qsa.cut0 = (unsigned) b0; s.qsa.above0 = acc;
    }
    __syncthreads();
    const unsigned c0 = s.qsa.cut0;
    s.qsa.h[t] = 0u;
    __syncthreads();
    for (int p = t; p < n_pool; p += NT) {
        const float sc = g.idx_scores[p];
        const unsigned k = sc > 0.f ? __float_as_uint(sc) : 0u;
        if (((k >> 23) & 255u) == c0) atomicAdd(&s.qsa.h[(k >> 15) & 255u], 1u);
    }
    __syncthreads();
    if (t == 0) {
        unsigned acc = s.qsa.above0; int b1 = 0;
        for (int b = 255; b >= 0; --b) {
            if (acc + s.qsa.h[b] >= (unsigned) QSA_TOPP) { b1 = b; break; }
            acc += s.qsa.h[b];
        }
        s.qsa.cut1 = (unsigned) b1; s.qsa.cnt = 0u;
    }
    __syncthreads();
    const unsigned cut_key = (c0 << 23) | (s.qsa.cut1 << 15);
    const unsigned cut_hi = cut_key + (1u << 15);
    for (int p = t; p < n_pool; p += NT) {
        const float sc = g.idx_scores[p];
        const unsigned k = sc > 0.f ? __float_as_uint(sc) : 0u;
        if (k >= cut_hi) {
            const unsigned slot = atomicAdd(&s.qsa.cnt, 1u);
            if (slot < (unsigned) QSA_TOPP) {
                const int base = p * QSA_KPOOL;
                g.idx_sel[slot * 4 + 0] = base + 0; g.idx_sel[slot * 4 + 1] = base + 1;
                g.idx_sel[slot * 4 + 2] = base + 2; g.idx_sel[slot * 4 + 3] = base + 3;
            }
        }
    }
    __syncthreads();
    for (int p = t; p < n_pool; p += NT) {
        const float sc = g.idx_scores[p];
        const unsigned k = sc > 0.f ? __float_as_uint(sc) : 0u;
        if (k >= cut_key && k < cut_hi) {
            const unsigned slot = atomicAdd(&s.qsa.cnt, 1u);
            if (slot < (unsigned) QSA_TOPP) {
                const int base = p * QSA_KPOOL;
                g.idx_sel[slot * 4 + 0] = base + 0; g.idx_sel[slot * 4 + 1] = base + 1;
                g.idx_sel[slot * 4 + 2] = base + 2; g.idx_sel[slot * 4 + 3] = base + 3;
            }
        }
    }
    __syncthreads();
    const int n_kept = min(QSA_TOPP, (int) s.qsa.cnt) * QSA_KPOOL;
    const int tail0 = n_pool * QSA_KPOOL, n_tail = (pos0 + nt) - tail0;
    if (t < n_tail) g.idx_sel[n_kept + t] = tail0 + t;
    if (t == 0) *g.idx_nsel = n_kept + n_tail;
}

template <int N, int TK, int TV>
__device__ __forceinline__ void attn_unit(int nt, const LayerD & l, int pos0, int gg, int sp, int NS, bool use_qsa) {
    AE_G;
    constexpr int PL = 8, U = 4;
    const int nkv = g.n_kv, gq = g.n_head / nkv;
    const int npos = use_qsa ? uni(*g.idx_nsel) : (pos0 + nt), per = (npos + NS - 1) / NS;
    const int lane = tid() & 31, w = tid() >> 5, h = gg * gq + w;
    const unsigned kb = kv_row_bytes(TK), vb = kv_row_bytes(TV);
    const float scale = rsqrtf((float) HD);
    const int p0 = sp * per, p1 = min(npos, p0 + per);
#if AE_MATT_WMMA
    if (uni(gq) == mattn::G && (use_qsa || npos >= AE_MATT_MIN)) {
        const uint8_t * kb0 = l.kc + (size_t) gg * kb, * vb0 = l.vc + (size_t) gg * vb;
        const size_t ks = (size_t) nkv * kb, vs = (size_t) nkv * vb;
        const int * sel = use_qsa ? (const int *) g.idx_sel : nullptr;
        mattn::attn<N, TK, TV>(nt, pos0, p0, p1, [] () -> mattn::Scratch & { return s.wa; },
            [&](int n, int hh) { return TN(g.qbuf, n) + (gg * gq + hh) * HD; },
            [&](int p) { return kb0 + (size_t) p * ks; }, [&](int p) { return vb0 + (size_t) p * vs; },
            [&](int n, int hh) { return TN(g.part, n) + ((size_t) (gg * gq + hh) * NS + sp) * PS; }, [] { return dead(); }, nullptr, sel);
        return;
    }
#endif
    float q[N][PL], acc[N][PL], m[N], ls[N];
#pragma unroll
    for (int n = 0; n < N; ++n) {
        m[n] = -FLT_MAX; ls[n] = 0.f;
#pragma unroll
        for (int i = 0; i < PL; ++i) { q[n][i] = n < nt ? TN(g.qbuf, n)[h * HD + PL * lane + i] * scale : 0.f; acc[n][i] = 0.f; }
    }
    const uint8_t * kbase = l.kc + (size_t) gg * kb, * vbase = l.vc + (size_t) gg * vb;
    const size_t kst = (size_t) nkv * kb, vst = (size_t) nkv * vb;
    // Waves 0..3 cooperatively load+decode K for U positions, waves 4..7 load+decode V into bank-conflict-free LDS
    // (8x fewer global KV loads/dequants per block, keeping all 8 query heads sharing one decode pass).
    int dk = 0;
    for (int p = p0; p < p1; p += U) {
        if ((++dk & 63) == 0) {
            if (tid() == 0) s.last = dead() ? 1 : 0;
            __syncthreads();
            if (s.last) break;
        }
        if (w < U) {
            const int j = w, pj = max(0, min(p + j, p1 - 1));
            const KVR kr = kv_ld<TK>(kbase + (size_t) pj * kst, lane);
            float tmp[PL];
            kv_dec<TK>(kr, lane, tmp);
#pragma unroll
            for (int i = 0; i < PL; ++i) s.akv.k[j][i][lane] = tmp[i];
        } else {
            const int j = w - U, pj = max(0, min(p + j, p1 - 1));
            const KVR vr = kv_ld<TV>(vbase + (size_t) pj * vst, lane);
            float tmp[PL];
            kv_dec<TV>(vr, lane, tmp);
#pragma unroll
            for (int i = 0; i < PL; ++i) s.akv.v[j][i][lane] = tmp[i];
        }
        __syncthreads();
        float sc[N][U];
#pragma unroll
        for (int j = 0; j < U; ++j)
#pragma unroll
            for (int n = 0; n < N; ++n) {
                float a = 0.f;
#pragma unroll
                for (int i = 0; i < PL; ++i) a += q[n][i] * s.akv.k[j][i][lane];
                sc[n][j] = dsum<32>(a);
            }
#pragma unroll
        for (int n = 0; n < N; ++n) {
            if (n >= nt) break;
            float mx = m[n];
            bool ok[U];
#pragma unroll
            for (int j = 0; j < U; ++j) { ok[j] = p + j < p1 && p + j <= pos0 + n; if (ok[j]) mx = fmaxf(mx, sc[n][j]); }
            const float c0 = __expf(m[n] - mx);
            float e[U], es = 0.f;
#pragma unroll
            for (int j = 0; j < U; ++j) { e[j] = ok[j] ? __expf(sc[n][j] - mx) : 0.f; es += e[j]; }
            ls[n] = ls[n] * c0 + es;
#pragma unroll
            for (int i = 0; i < PL; ++i) {
                float a = acc[n][i] * c0;
#pragma unroll
                for (int j = 0; j < U; ++j) a += e[j] * s.akv.v[j][i][lane];
                acc[n][i] = a;
            }
            m[n] = mx;
        }
        __syncthreads();
    }
#pragma unroll
    for (int n = 0; n < N; ++n) {
        if (n >= nt) break;
        AE_GL float * o = TN(g.part, n) + ((size_t) h * NS + sp) * PS;
        AE_GL float4 * o4 = (AE_GL float4 *) (o + PL * lane);
        o4[0] = make_float4(acc[n][0], acc[n][1], acc[n][2], acc[n][3]); o4[1] = make_float4(acc[n][4], acc[n][5], acc[n][6], acc[n][7]);
        if (lane == 0) { o[HD] = m[n]; o[HD + 1] = ls[n]; }
    }
}

// slice sp of kv head gg's outputs (all NS splits are done): out = sum over splits of exp(m_s - M) acc_s / L, gated.
// Every split block of the head merges 1 / NS of the (token, head, 4 dims) groups.
__device__ __forceinline__ void attn_merge(int nt, int gg, int NS, int sp) {
    AE_G;
    const int gq = g.n_head / g.n_kv;
    // per (token, head): split weights exp(m - M) / L into LDS (each block for itself: nt * gq * NS loads)
    const int nm = nt * gq * NS;
    for (int i = tid(); i < nm; i += NT) {
        const int n = i / (gq * NS), r = i % (gq * NS);   // r = head * NS + split
        AE_GL const float * ps = TN(g.part, n) + ((size_t) gg * gq * NS + r) * PS + HD;
        const float2 ml = *(AE_GL const float2 *) ps;
        s.am.m[i] = ml.x; s.am.l[i] = ml.y;
    }
    __syncthreads();
    if ((int) tid() < nt * gq) {
        float * mm = s.am.m + tid() * NS; const float * ll = s.am.l + tid() * NS;
        float M = -FLT_MAX;
        for (int k = 0; k < NS; ++k) if (ll[k] > 0.f) M = fmaxf(M, mm[k]);
        float L = 0.f;
        for (int k = 0; k < NS; ++k) { const float c = ll[k] > 0.f ? __expf(mm[k] - M) : 0.f; mm[k] = c; L += c * ll[k]; }
        const float iL = 1.0f / L;
        for (int k = 0; k < NS; ++k) mm[k] *= iL;
    }
    __syncthreads();
    const int ng = nt * gq * (HD / 4), g0 = sp * ng / NS, g1 = (sp + 1) * ng / NS;
    for (int i = g0 + tid(); i < g1; i += NT) {
        const int n = i / (gq * HD / 4), hh = (i / (HD / 4)) % gq, d4 = i % (HD / 4);
        AE_GL const float4 * pp = (AE_GL const float4 *) (TN(g.part, n) + (size_t) (gg * gq + hh) * NS * PS) + d4;
        const float * wv = s.am.m + (n * gq + hh) * NS;
        float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int k0 = 0; k0 < NS; k0 += 8) {   // 8 loads in flight per thread
            float4 v[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) v[j] = pp[(size_t) min(k0 + j, NS - 1) * (PS / 4)];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float c = k0 + j < NS ? wv[k0 + j] : 0.f;
                a.x += c * v[j].x; a.y += c * v[j].y; a.z += c * v[j].z; a.w += c * v[j].w;
            }
        }
        const int hd = (gg * gq + hh) * HD + 4 * d4;
        const float4 gt = *(AE_GL const float4 *) (TN(g.big, n) + (gg * gq + hh) * 2 * HD + HD + 4 * d4);
        *(AE_GL float4 *) (TN(g.qbuf, n) + hd) = make_float4(a.x * sigm(gt.x), a.y * sigm(gt.y), a.z * sigm(gt.z), a.w * sigm(gt.w));
    }
}

// la = index of this attention layer in the launch: the split counters only grow within a launch (zeroed in phase 0)
template <int N>
__device__ AE_PH void attn_split(int nt, const LayerD & l, int pos0, int la, bool use_qsa) {
    AE_G;
    const int nkv = g.n_kv;
    const int npos = use_qsa ? uni(*g.idx_nsel) : (pos0 + nt);
    const int NS = uni(attn_ns(npos, nkv, g.attn_splits));   // nkv * NS <= blocks: one unit per block at most
    const int tk = uni(g.kv_k), tv = uni(g.kv_v);
    const int u = VB;
    if (u >= nkv * NS) return;
    const int gg = u / NS, sp = u % NS;
#define AE_KV2(TK) switch (tv) { \
        case KV_Q8: attn_unit<N, TK, KV_Q8>(nt, l, pos0, gg, sp, NS, use_qsa); break; \
        case KV_Q4: attn_unit<N, TK, KV_Q4>(nt, l, pos0, gg, sp, NS, use_qsa); break; \
        default: attn_unit<N, TK, KV_F16>(nt, l, pos0, gg, sp, NS, use_qsa); break; }
    switch (tk) { case KV_Q8: AE_KV2(KV_Q8) break; case KV_Q4: AE_KV2(KV_Q4) break; default: AE_KV2(KV_F16) break; }
#undef AE_KV2
    // wait for the head's other splits (all blocks are co-resident), then merge this block's slice
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    if (tid() == 0) {
        const int target = (la + 1) * NS;
        __hip_atomic_fetch_add(&g.attn_cnt[gg], 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        unsigned spins = 0;
        while (__hip_atomic_load(&g.attn_cnt[gg], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < target) {
            __builtin_amdgcn_s_sleep(2);
            if ((++spins & 1023) == 0 && (spins > (1u << 22) || dead())) break;
        }
    }
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    attn_merge(nt, gg, NS, sp);
}

// ---------------------------------------------------------------- MoE
// routing of every token (wave n ranks token n's logits: n_norm rounds of a wave arg-max, lower index wins ties; the
// best n_used run, their softmax weights stay normalized over all n_norm, see ADR-0009), then the
// union of the selected experts in id order: s.umask[u] = tokens using expert u, s.uslot[u][n] = its slot in token n's
// top-k; u = s.nu is the shared expert (every token, slot n_used). Every block computes the same thing.
__device__ AE_PH void route(int nt, int il, const LayerD & l) {
    AE_G;
    const int t = tid(), lane = t & 31, w = t >> 5, nu = g.n_used, nn = max(nu, g.n_norm), ne = g.n_expert;
    if (w < nt) {
        const float * lg = TN(g.logits_r, w);
        float v[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = lg[lane * 8 + i];
        int myid = 0; float myv = -FLT_MAX;
        for (int k = 0; k < nn; ++k) {
            float bv = v[0]; int bi = 0;
#pragma unroll
            for (int i = 1; i < 8; ++i) if (v[i] > bv) { bv = v[i]; bi = i; }
            const float mv = dmax<32>(bv);
            int cand = bv == mv ? lane * 8 + bi : 0x7fffffff;
            cand = min(cand, xsh_i<1>(cand)); cand = min(cand, xsh_i<2>(cand)); cand = min(cand, xsh_i<4>(cand));
            cand = min(cand, xsh_i<8>(cand)); cand = min(cand, xsh_i<16>(cand));
#pragma unroll
            for (int i = 0; i < 8; ++i) if (lane * 8 + i == cand) v[i] = -FLT_MAX;
            if (lane == k) { myid = cand; myv = mv; }
        }
        const float xv = lane < nn ? myv : -FLT_MAX;
        const float mx = dmax<32>(xv), e = lane < nn ? __expf(xv - mx) : 0.f, sum = dsum<32>(e);
        if (lane < nu) { s.ids[w][lane] = myid; s.wts[w][lane] = e / sum; }
        if (lane == 0) s.wts[w][nu] = sigm(lg[ne]);
    }
    if (t < 256) s.mark[t] = 0;
    __syncthreads();
    if (t < nt * nu) {
        const int n = t / nu, k = t % nu, e = s.ids[n][k];
        atomicOr(&s.mark[e], 1 << n);
        if (VB == 0) {
            g.in->ids[n][il * MAXK + k] = e;
            if (g.counts) atomicAdd(&g.counts[(size_t) il * ne + e], 1u);
        }
    }
    __syncthreads();
    const int mk = t < ne ? s.mark[t] : 0, has = mk != 0;
    const unsigned long long bal = __ballot(has);
    const int below = __popcll(bal & ((1ull << lane) - 1ull));
    if (lane == 0) s.ired[w] = __popcll(bal);
    __syncthreads();
    int off = 0;
    for (int i = 0; i < w; ++i) off += s.ired[i];
    const int u = off + below;
    if (has) {
        s.umask[u] = mk;
        s.ug[u] = l.gtab[t]; s.ud[u] = l.dtab[t];
    }
    __syncthreads();
    if (t < 256) s.mark[t] = has ? u : -1;
    if (t == 0) {
        int tot = 0;
        for (int i = 0; i < NT / 32; ++i) tot += s.ired[i];
        s.nu = tot;
        s.umask[tot] = (1 << nt) - 1;
        s.ud[tot] = l.sh_down.d;   // down_t reads every expert's pointer from LDS (a select with a constant-memory
                                   // address made it one flat load that waited for all outstanding loads)
        for (int n = 0; n < TMAX; ++n) s.uslot[tot][n] = nu;
    }
    __syncthreads();
    if (t < nt * nu) { const int n = t / nu, k = t % nu; s.uslot[s.mark[s.ids[n][k]]][n] = k; }
    __syncthreads();
}

// gate / up rows of the union's experts and of the shared expert: h[n][slot][0..NFF) = gate, [NFF..2NFF) = up (raw)
template <int N>
__device__ AE_PH void gate_up(int nt, const LayerD & l) {
    AE_G;
    XQ x[N];
    ldxn<N>(nt, E, tid() % 32, x);   // xm, staged at the start of the phase
    const unsigned rbe = uni(l.rbe_gu);
    // utab[e] is always contiguous after gtab[e] (place_experts, x_upd, ov_revert, phase 0): one LDS pointer lookup
    auto rp = [&](int r) { const int u = r >> 10; return s.ug[u] + (size_t) (r & 1023) * rbe; };
    auto out = [&](int n, int r, float v, int) {
        const int u = r >> 10;
        if (n < nt && ((s.umask[u] >> n) & 1)) TN(g.h, n)[s.uslot[u][n] * 2 * NFF + (r & 1023)] = v;
    };
    const int nr = s.nu * 2 * NFF;
    // an expert's rows are dotted only with the tokens routed to it (1.6 of 4 on average); a row is one wave's
    auto tm = [&](int r) { return (unsigned) __builtin_amdgcn_readfirstlane(s.umask[r >> 10]); };
    switch (uni(l.te_gu)) {
        case HQ3: mv8_r<HQ3, 32, N>(nr, E, x, rp, out, tm); break;
        case IQ4_XS: mv8_r<IQ4_XS, 32, N>(nr, E, x, rp, out, tm); break;
        case Q4_K: mv8_r<Q4_K, 32, N>(nr, E, x, rp, out, tm); break;
        case Q5_K: mv8_r<Q5_K, 32, N>(nr, E, x, rp, out, tm); break;
        default: break;
    }
    const uint8_t * sg = l.sh_gate.d, * su = l.sh_up.d; const unsigned rbs = uni(l.sh_gate.rb);
    auto rps = [&](int r) { return r < NFF ? sg + (size_t) r * rbs : su + (size_t) (r - NFF) * rbs; };
    auto outs = [&](int n, int r, float v, int) { if (n < nt) TN(g.h, n)[g.n_used * 2 * NFF + r] = v; };
#define F(T) mv8_r<T, 32, N>(2 * NFF, E, x, rps, outs)
    AE_DENSE(l.sh_gate.type, F)
#undef F
}

// ffn_out[n][r] = sum over the union's experts u of token n: w[n][slot] * down_u[r] . act[n][slot] (+ the shared one).
// act = silu(gate) * up, staged as int8 per (token, slot); thread = (row slot rs, chunk c of the 512 inputs); the
// routing weight is folded into the input scales (0 for tokens that do not use u), so the sum over experts happens
// in registers. The LDS holds XSL slots of every token: with more experts than that the slots go in groups, one after the other.
template <int TE, int TS, int N>
__device__ AE_PH void down_t(int nt, const LayerD & l) {
    AE_G;
    const int ns = g.n_used + 1;
    constexpr int NB = NFF / 32;
    const int c = tid() & 7, rs = tid() >> 3, lane = tid() & 31;
    const int r0 = (int) (VB * E / VG), r1 = (int) ((VB + 1) * E / VG);
    constexpr int R = 2, V = R * N;
    float acc[V];
#pragma unroll
    for (int i = 0; i < V; ++i) acc[i] = 0.f;
    const unsigned rbd = uni(l.rbe_d), rbs = uni(l.sh_down.rb);
    const int nU = s.nu;
    for (int lo = 0; lo < ns; lo += XSL) {   // slots lo .. lo + gs - 1; one group up to 8 experts per token
        const int gs = min(XSL, ns - lo);
        if (lo) __syncthreads();   // every thread is done with the previous group's inputs
        // 8 threads cooperate per 32-value block: one coalesced 128B float4 load per 8 threads instead of
        // 128B-strided loads across lanes (cuts down_t activation staging from ~9 us/layer)
        const int tot = nt * gs * NB * 8;
        for (int i = tid(); i < tot; i += NT) {
            const int sub = i & 7, blk = i >> 3, pr = blk / NB, b = blk % NB, n = pr / gs, sl = lo + pr % gs;
            const float * hp = TN(g.h, n) + sl * 2 * NFF + 32 * b;
            const float4 gv = ((const float4 *) hp)[sub], uv = ((const float4 *) (hp + NFF))[sub];
            float v0 = silu(gv.x) * uv.x, v1 = silu(gv.y) * uv.y, v2 = silu(gv.z) * uv.z, v3 = silu(gv.w) * uv.w;
            if constexpr (TE == HQ3) wht32_8(v0, v1, v2, v3, sub);
            const float am = dmax<8>(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
            const float sm = dsum<8>((v0 + v1) + (v2 + v3));
            const float id = am > 0.f ? 127.0f / am : 0.f;
            ((int *) (s.xq + pr * NFF + 32 * b))[sub] = pack4(v0 * id, v1 * id, v2 * id, v3 * id);
            if (sub == 0) {
                constexpr float inv = TE == HQ3 ? 0.1767766952966369f : 1.0f;
                s.xds[pr * NB + b] = make_float2(am * (inv / 127.0f), sm * inv);
            }
        }
        __syncthreads();
        // expert u's rows (weights expanded once), then each of its tokens' inputs, one at a time (few live registers)
        auto expert = [&](auto ty, int u, unsigned rb) {
            using D = D8<decltype(ty)::value>;
            int um = s.umask[u];
            if (ns > XSL) {   // only the tokens that have u in this group
#pragma unroll
                for (int n = 0; n < N; ++n) if (((um >> n) & 1) && (unsigned) (s.uslot[u][n] - lo) >= (unsigned) gs) um &= ~(1 << n);
                if (!um) return;
            }
            const uint8_t * base = s.ud[u];
            WC w[R];
#pragma unroll
            for (int k = 0; k < R; ++k) { const int r = r0 + rs + 32 * k; if (r < r1) D::ld(base + (size_t) r * rb, NFF, c, w[k]); }
#pragma unroll
            for (int n = 0; n < N; ++n) {
                if (n >= nt || !((um >> n) & 1)) continue;
                const int sl = s.uslot[u][n], pr = n * gs + sl - lo;
                XQ x; ldx_at(pr * NFF, pr * NB, c, x);
                const float wt = s.wts[n][sl];
                x.d0 *= wt; x.d1 *= wt; x.s0 *= wt; x.s1 *= wt;
#pragma unroll
                for (int k = 0; k < R; ++k) if (r0 + rs + 32 * k < r1) acc[k * N + n] += D::dot(w[k], x);
            }
        };
        int dk = 0;
        for (int u = 0; u < nU; ++u) {
            if (dead_every(dk)) break;
            expert(std::integral_constant<int, TE>(), u, rbd);
        }
        if (lo + XSL >= ns) expert(std::integral_constant<int, TS>(), nU, rbs);   // its slot is the last one
    }
    xp_run<V, 8>(acc);
    if (XP<V, 8>::writer(lane)) {
        const int b0 = XP<V, 8>::base(lane);
#pragma unroll
        for (int j = 0; j < XP<V, 8>::OUT; ++j) {
            const int idx = b0 + j, k = idx / N, n = idx % N, r = r0 + rs + 32 * k;
            if (r < r1 && n < nt) TN(g.ffn_out, n)[r] = acc[j];
        }
    }
}
#define AE_DOWN_TS(TE) switch (ts) { \
        case Q8_0R: down_t<TE, Q8_0R, N>(nt, l); break; case Q5_K: down_t<TE, Q5_K, N>(nt, l); break; \
        case Q6_KR: down_t<TE, Q6_KR, N>(nt, l); break; case Q4_K: down_t<TE, Q4_K, N>(nt, l); break; default: break; }
template <int N>
__device__ __forceinline__ void moe_down(int nt, const LayerD & l) {
    const int te = uni(l.te_d), ts = uni(l.sh_down.type);
    switch (te) {
        case HQ3: AE_DOWN_TS(HQ3) break;
        case Q4_K: AE_DOWN_TS(Q4_K) break;
        case Q5_K: AE_DOWN_TS(Q5_K) break;
        case IQ4_XS: AE_DOWN_TS(IQ4_XS) break;
        default: break;
    }
}

// ---------------------------------------------------------------- PLE (layer 1)
// res_out = comb + gated + silu(conv(rmsnorm(gated))), comb = res_in + add * 2*sigmoid(inj); token s.tt
__device__ AE_PH void ple_apply(const LayerD & l, AE_GL const float * rin, AE_GL float * rout, AE_GL const float * add, AE_GL const float * inj) {
    AE_G;
    const float * key = TB(g.ple_kv), * val = TB(g.ple_kv) + HC * E;
    if (tid() < HC) s.sc[tid()] = add ? 2.0f * sigm(inj[tid()]) : 0.f;
    __syncthreads();
    float sk[4] = {0, 0, 0, 0}, sq[4] = {0, 0, 0, 0};
    for (int i = 0; i < HC * E / NT; ++i) {
        const int e = tid() + i * NT, st = i / (E / NT);
        float r = rin[e]; if (add) r += add[e % E] * s.sc[st];
        sk[st] += key[e] * key[e]; sq[st] += r * r;
    }
    bsum4(sk); bsum4(sq);
    float dt[4] = {0, 0, 0, 0}, ik[4], iq[4];
    for (int i = 0; i < 4; ++i) { ik[i] = rsqrtf(sk[i] / E + g.eps); iq[i] = rsqrtf(sq[i] / E + g.eps); }
    float sv = 0.f;
    for (int i = 0; i < HC * E / NT; ++i) {
        const int e = tid() + i * NT, st = i / (E / NT);
        float r = rin[e]; if (add) r += add[e % E] * s.sc[st];
        dt[st] += key[e] * ik[st] * l.ple_nk[e] * r * iq[st] * l.ple_nq[e];
    }
    for (int d = tid(); d < E; d += NT) sv += val[d] * val[d];
    bsum4(dt);
    sv = bsum(sv);
    if (tid() < HC) {
        const float sc = dt[tid()] / sqrtf((float) E);
        const float mag = sqrtf(fmaxf(fabsf(sc), 1e-6f));
        const float gt = sigm(sc > 0.f ? mag : (sc < 0.f ? -mag : 0.f));
        s.gate[tid()] = gt;
        s.ig[tid()] = rsqrtf(sv * gt * gt / E + g.eps);
    }
    __syncthreads();
    const int kern = g.ple_kern, dil = g.ple_dil, hl = (kern - 1) * dil, nch = HC * E;
    // history ring: token s.tt reads slot (slot + tt), writes slot (slot + tt + 1); each channel stays with one block
    const int s0 = uni(g.in->slot), tk = uni(s.tt);
    const float * hin = l.ple_hist + (size_t) ((s0 + tk) % NSL) * hl * nch;
    float * hout = l.ple_hist + (size_t) ((s0 + tk + 1) % NSL) * hl * nch;
    const int sl = (nch + VG - 1) / VG;
    for (int ch = VB * sl + tid(); ch < min(nch, (int) (VB + 1) * sl); ch += NT) {
        const int st = ch / E, d = ch % E;
        float r = rin[ch]; if (add) r += add[d] * s.sc[st];
        const float gv = val[d] * s.gate[st];
        const float xn = gv * s.ig[st] * l.ple_nc[ch];
        float o = __half2float(l.ple_cw[ch * kern + kern - 1]) * xn;
        for (int kk = 0; kk < kern - 1; ++kk) o += __half2float(l.ple_cw[ch * kern + kk]) * hin[(size_t) (kk * dil) * nch + ch];
        for (int i = 0; i < hl - 1; ++i) hout[(size_t) i * nch + ch] = hin[(size_t) (i + 1) * nch + ch];
        hout[(size_t) (hl - 1) * nch + ch] = xn;
        rout[ch] = r + gv + silu(o);
    }
}

// ---------------------------------------------------------------- output head
// logits of every token (the 0.5 GiB matrix is read once per launch) and each token's arg-max (ties -> lower index)
template <int N>
__device__ AE_PH void output(int nt) {
    AE_G;
    XQ x[N];
    ldxn<N>(nt, E, tid() % 32, x);   // xm, staged by the caller
    float bv = -FLT_MAX; int bi = 0, bn = -1;
    auto out = [&](int n, int r, float v, int) {
        if (n < nt) { TN(g.logits, n)[r] = v; if (v > bv) { bv = v; bi = r; bn = n; } }
    };
    const uint8_t * d = g.output.d; const unsigned rb = uni(g.output.rb); const int rows = uni(g.output.rows);
    auto rp = [&](int r) { return d + (size_t) r * rb; };
#define F(T) mv8_r<T, 32, N>(rows, E, x, rp, out)
    AE_DENSE(g.output.type, F)
#undef F
    unsigned uu = __float_as_uint(bv); uu = (uu & 0x80000000u) ? ~uu : (uu | 0x80000000u);
    const unsigned long long key = ((unsigned long long) uu << 32) | (0xffffffffu - (unsigned) bi);
#pragma unroll
    for (int n = 0; n < N; ++n) {
        unsigned long long kk = bn == n ? key : 0ull;
#pragma unroll
        for (int m = 16; m > 0; m >>= 1) { const unsigned long long o = __shfl_xor(kk, m, 32); kk = o > kk ? o : kk; }
        if ((tid() & 31) == 0 && n < nt && kk) atomicMax(TN(g.amax, n), kk);
    }
}

// ---------------------------------------------------------------- the kernel
#ifndef AE_WPE
#define AE_WPE 8   // waves per EU: 192 VGPRs per thread
#endif

template <int N>
__device__ __forceinline__ void run(int nt, int want_head) {
    AE_G;
    unsigned target = 0;
    const int pos0 = g.in->pos, roff = g.in->rope_off;
    AE_GL float * res[2] = {g.res0, g.res1};
    int cur = 0;
    int pl = -1;
    for (int il = 0; il < g.n_layer; ++il) if (uni(g.L[il].ple)) pl = il;

    // phase 0: expert-cache moves decided by the host between steps; the hc residual starts as copies of the embedding;
    // the PLE inputs move to device memory (pinned host memory is read once, not by every block)
    if (bid() == 0) {
        const int nup = g.in->n_upd;
        for (int i = tid(); i < nup; i += NT) {
            const TabUpd u = g.in->upd[i];
            const LayerD & l = g.L[u.layer];
            const uint8_t * b = (const uint8_t *) u.base;
            ((const uint8_t **) l.gtab)[u.expert] = b; ((const uint8_t **) l.utab)[u.expert] = b + l.e_sg;
            ((const uint8_t **) l.dtab)[u.expert] = b + 2 * l.e_sg;
        }
        if (tid() < N) *TN(g.amax, tid()) = 0ull;
        if (tid() < 64) g.attn_cnt[tid()] = 0;
        if (tid() == 0 && g.trace) { g.trace[0] = PH_N; g.trace[1] = wall_clock64(); }
    }
    for (int n = 0; n < nt; ++n) {
        const int sl = (HC * E + nbl() - 1) / nbl();
        AE_GL float * r0 = TN(res[0], n); AE_GL const float * em = g.in->emb[n];
        for (int e = bid() * sl + tid(); e < min(HC * E, (int) (bid() + 1) * sl); e += NT) r0[e] = em[e % E];
        if (pl >= 0) {
            const int sp = (E + nbl() - 1) / nbl();
            for (int e = bid() * sp + tid(); e < min(E, (int) (bid() + 1) * sp); e += NT) TN(g.ple_in, n)[e] = g.in->ple[n][e];
        }
    }
    gsync(target, PH_START, uni(g.L[0].ple) ? nullptr : &g.L[0].hc_attn_di, 128, 2);

    AE_GL const float * add = nullptr; AE_GL const float * inj = nullptr;
    int la = 0;   // attention layers so far
    for (int il = 0; il < g.n_layer; ++il) {
        const Glob & g = gl();   // shadows run's copy: nothing read from it outlives the layer
        const LayerD & l = g.L[il];
        if (uni(l.ple)) {
            for (int n = 0; n < nt; ++n) {
                __syncthreads(); if (tid() == 0) s.tt = n; __syncthreads();
                ple_apply(l, TB(res[cur]), TB(res[cur ^ 1]), add ? TB(add) : nullptr, inj ? TB(inj) : nullptr);
            }
            cur ^= 1; add = nullptr;
            gsync(target, PH_PLE, &l.hc_attn_di, 128, 2);
        }
        hc_down<N>(nt, res[cur], res[cur ^ 1], add, inj, l.hc_attn_norm, l.hc_attn_di, PH_HCD_A); cur ^= 1;
        if (il == 0 && pl >= 0)   // the PLE key / value projections (read by layer pl)
            mv8_plain<32, N>(nt, g.L[pl].ple_kv, [&](int n) { return TN(g.ple_in, n); },
                             [&](int n, int r, float v, int) { if (n < nt) TN(g.ple_kv, n)[r] = v; });
        gsync(target, PH_HCD_A, &l.hc_attn_up, 32, 1);
        {
            const int cp = uni(l.cap);
            hc_up<N>(nt, l.hc_attn_up, g.xm, g.li_a, l.hc_attn_di.rows, g.feat && cp >= 0 ? g.feat + cp * E : nullptr, pos0, PH_HCU_A);
        }
        gsync(target, PH_HCU_A, g.npf ? nullptr : uni(l.recr) ? &l.qkvz_ba.m[0] : &l.wqkv.m[0]);
        if (uni(l.recr)) {
            mv_seg<N>(nt, l.qkvz_ba, g.xm, g.big);
            gsync(target, PH_QKVZ, nullptr, 32, 0,   // prefetch: this block's head state (one head per block)
                  !g.npf && (int) bid() < g.nv ? l.state + (size_t) uni(g.in->slot) * g.nv * DK * DK + (size_t) bid() * DK * DK : nullptr,
                  DK * DK * 4);
            gdn(nt, l);
            gsync(target, PH_GDN, g.npf ? nullptr : &l.ssm_out, 64);
            mv8_plain<64, N>(nt, l.ssm_out, [&](int n) { return TN(g.gdn_o, n); },
                             [&](int n, int r, float v, int) { if (n < nt) TN(g.blk_out, n)[r] = v; });
        } else {
            const bool has_qsa = uni(g.qsa_on) != 0 && l.idx_kp != nullptr && uni(l.idx_qk.rows) > 0;
            mv_seg<N>(nt, l.wqkv, g.xm, g.big, has_qsa ? &l.idx_qk : nullptr, g.idx_buf);
            gsync(target, PH_QKV);
            attn_prep(nt, l, pos0, roff);
            if (has_qsa) qsa_prep(nt, l, pos0, roff);
            gsync(target, PH_APREP);
            const bool use_qsa = has_qsa && (pos0 / QSA_KPOOL) > QSA_TOPP;
            if (use_qsa) {
                qsa_score(nt, l, pos0 / QSA_KPOOL);
                gsync(target, PH_ASPLIT);
                if (VB == 0) qsa_select(nt, pos0);
                gsync(target, PH_ASPLIT);
            }
            attn_split<N>(nt, l, pos0, la++, use_qsa);
            gsync(target, PH_ASPLIT, g.npf ? nullptr : &l.wo, 64);
            mv8_plain<64, N>(nt, l.wo, [&](int n) { return TN(g.qbuf, n); },
                             [&](int n, int r, float v, int) { if (n < nt) TN(g.blk_out, n)[r] = v; });
        }
        gsync(target, l.recr ? PH_GDN_OUT : PH_AOUT, &l.hc_ffn_di, 128, 2);
        hc_down<N>(nt, res[cur], res[cur ^ 1], g.blk_out, g.li_a + LO, l.hc_ffn_norm, l.hc_ffn_di, PH_HCD_F); cur ^= 1;
        gsync(target, PH_HCD_F, &l.hc_ffn_up, 32, 1);
        hc_up<N>(nt, l.hc_ffn_up, g.xm, g.li_f, l.hc_ffn_di.rows, nullptr, 0, PH_HCU_F);
        gsync(target, PH_HCU_F, g.npf ? nullptr : &l.router);
        mv8_plain<32, N>(nt, l.router, [&](int n) { return TN(g.xm, n); },
                         [&](int n, int r, float v, int) { if (n < nt) TN(g.logits_r, n)[r] = v; });
        gsync(target, PH_ROUTER);
        if (uni(l.te_gu) == HQ3) stage8_wht([&](int n) { return TN(g.xm, n); }, E, nt);
        else stage8([&](int n) { return TN(g.xm, n); }, E, nt);
        route(nt, il, l);
        gate_up<N>(nt, l);
        gsync(target, PH_GATEUP);
        moe_down<N>(nt, l);
        gsync(target, PH_DOWN, il + 1 < g.n_layer ? (uni(g.L[il + 1].ple) ? nullptr : &g.L[il + 1].hc_attn_di) : (want_head ? &g.head_down : nullptr), 128, 2);
        add = g.ffn_out; inj = g.li_f + LO;
    }
    if (!want_head) return;
    hc_down<N>(nt, res[cur], res[cur ^ 1], add, inj, g.head_norm, g.head_down); cur ^= 1;
    gsync(target, PH_HEAD_HCD, &g.head_up, 32, 1);
    hc_up<N>(nt, g.head_up, g.xm, g.li_a, g.head_down.rows);
    gsync(target, PH_HEAD_HCU, &g.output);
    stage8([&](int n) { return TN(g.xm, n); }, E, nt);
    output<N>(nt);
    gsync(target, PH_OUTPUT);
    if (bid() == 0 && tid() < nt) {
        const unsigned long long k = *TN(g.amax, (int) tid());
        g.in->tok[tid()] = (int) (0xffffffffu - (unsigned) (k & 0xffffffffull));
    }
}

// ---------------------------------------------------------------- prefetch blocks
// Blocks [nbl(), nbl() + npf) take no part in the phases or the grid barriers: they follow the barrier counter and
// stream the weights of the next bandwidth-bound phases into the caches while the latency-bound phases before them
// (hc mixer, gdn core, attention) leave DRAM idle; the 32 MB Infinity Cache serves such a re-read about 3x faster than
// DRAM. Each wave runs on its own (no block barrier). Nothing waits for these blocks: if one cannot become resident,
// it starts after the compute blocks are done, finds every window over and returns.
__device__ __forceinline__ unsigned pf_bar() { return __hip_atomic_load(gk.bar, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
__device__ bool pf_wait(unsigned k) {   // until the compute blocks have all passed barrier k; false: the launch failed
    const unsigned want = k * nbl();
    for (unsigned spins = 1; pf_bar() < want; ++spins) {
        __builtin_amdgcn_s_sleep(4);
        if ((spins & 255) == 0 && (wall_clock64() > s.t_dead ||
                                   __hip_atomic_load(&gk.in->err, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM))) return false;
    }
    return true;
}
// one 4-byte load per 128-byte line of [p, p + bytes), the prefetch blocks interleaved line by line so the front moves
// through the matrix in the order the phase reads it; dropped once the compute blocks have passed barrier `until`
__device__ __forceinline__ void pf_stream(const void * p, size_t bytes, unsigned until, unsigned & acc) {
    constexpr int U = 16;
    const size_t step = (size_t) uni(gk.npf) * NT * 128;
    const unsigned lim = until * nbl();
    const uint8_t * b = (const uint8_t *) p;
    if (bytes < 4) return;
    for (size_t o = ((size_t) (bid() - nbl()) * NT + tid()) * 128; o < bytes; o += U * step) {
        if (pf_bar() >= lim) return;
        unsigned v[U];
#pragma unroll
        for (int u = 0; u < U; ++u) v[u] = *(const unsigned *) (b + min(o + u * step, bytes - 4));   // no branch per load
#pragma unroll
        for (int u = 0; u < U; ++u) acc += v[u];
    }
}
__device__ __forceinline__ size_t mbytes(const MatD & m) { return (size_t) uni(m.rows) * uni(m.rb); }
// the compute blocks' barrier schedule (run): kb = barriers before a layer's hc_down (attention side); then hc_up,
// the qkv(z) matvec from kb + 2, gdn (kb + 3) or attn_prep / attn_split (kb + 3, kb + 4), the out matvec from ko
// (kb + 4 or kb + 5), hc_down / hc_up (ffn), router (ko + 3), gate_up (ko + 4), down (ko + 5)
__device__ void prefetcher() {
    AE_G;
    unsigned acc = 0, kb = 1;   // PH_START
    const size_t ssz = (size_t) g.nv * DK * DK;
    const int s0 = uni(g.in->slot);
    for (int il = 0; il < g.n_layer; ++il) {
        const LayerD & l = g.L[il];
        if (uni(l.ple)) ++kb;
        const bool recr = uni(l.recr);
        const unsigned ko = kb + (recr ? 4 : 5);
        if (!pf_wait(kb)) break;   // the hc mixer runs: the qkv(z) weights (read kb + 2 .. kb + 3)
        const MatS & m = recr ? l.qkvz_ba : l.wqkv;
        for (int i = 0; i < uni(m.n); ++i) pf_stream(m.m[i].d, mbytes(m.m[i]), kb + 3, acc);
        if (recr) pf_stream(l.state + (size_t) s0 * ssz, ssz * 4, kb + 4, acc);   // read by gdn (kb + 3 .. kb + 4)
        if (!pf_wait(kb + 2)) break;   // the qkv(z) matvec runs: the out matrix (ko .. ko + 1)
        pf_stream((recr ? l.ssm_out : l.wo).d, mbytes(recr ? l.ssm_out : l.wo), ko + 1, acc);
        if (!pf_wait(kb + 3)) break;   // gdn / attention runs: the ffn side's hc matrices, the router, the shared expert
        pf_stream(l.hc_ffn_di.d, mbytes(l.hc_ffn_di), ko + 2, acc);
        pf_stream(l.hc_ffn_up.d, mbytes(l.hc_ffn_up), ko + 3, acc);
        pf_stream(l.router.d, mbytes(l.router), ko + 4, acc);
        pf_stream(l.sh_gate.d, mbytes(l.sh_gate), ko + 5, acc);
        pf_stream(l.sh_up.d, mbytes(l.sh_up), ko + 5, acc);
        pf_stream(l.sh_down.d, mbytes(l.sh_down), ko + 6, acc);
        kb = ko + 6;
    }
    asm volatile("" :: "v"(acc));
}

__global__ __launch_bounds__(NT, AE_WPE) void decode(int want_head) {
    AE_G;
    if (tid() == 0) { s.tp_n = 0; s.t_dead = wall_clock64() + g.deadline; s.tt = 0; }
    __syncthreads();
    if (bid() >= nbl()) { prefetcher(); return; }
    const int nt = uni(g.in->nt);
    if (nt == 1) run<1>(1, want_head);
    else run<TMAX>(nt, want_head);
}

// ================================================================ DFlash2 drafter
// A second persistent kernel on the same blocks, barrier counter, deadline and error report (launch_draft). Semantics
// follow llama.cpp src/models/dflash.cpp (injection, block layers), dflash2.cpp (block conv, selector) and
// common/speculative.cpp (the lattice walk, done by the host). Matvecs use the decode kernel's int8 path (K = 2048).
__constant__ DGlob dk;
__device__ __forceinline__ const DGlob & dgl() { int z = 0; asm volatile("" : "+s"(z)); return (&dk)[z]; }
#define AE_D const DGlob & D = dgl()

enum { PD_IN = 20, PD_KV, PD_ST, PD_AIN, PD_QKV, PD_QK, PD_ATT, PD_AM, PD_WO, PD_FIN, PD_GU, PD_DN, PD_HEAD, PD_TK, PD_TKM, PD_N };

__device__ __forceinline__ float sel4(const float * a, int n) { return n == 0 ? a[0] : n == 1 ? a[1] : n == 2 ? a[2] : a[3]; }
template <int N> __device__ __forceinline__ float selN(const float * a, int n) {
    if constexpr (N <= 4) return sel4(a, n);
    else return n < 4 ? sel4(a, n) : (n == 4 ? a[4] : n == 5 ? a[5] : n == 6 ? a[6] : a[7]);
}
__device__ __forceinline__ void ld32(AE_GL const float * p, float * v) {
    AE_GL const float4 * q = (AE_GL const float4 *) p;
#pragma unroll
    for (int j = 0; j < 8; ++j) { const float4 f = q[j]; v[4 * j] = f.x; v[4 * j + 1] = f.y; v[4 * j + 2] = f.z; v[4 * j + 3] = f.w; }
}
__device__ __forceinline__ void h16(const uint4 & a, const uint4 & b, float * o) {   // 16 halves (two uint4) to floats
    const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) { o[2 * i] = lo_h(w[i]); o[2 * i + 1] = hi_h(w[i]); }
}
__device__ __forceinline__ void st_h4(AE_GL __half * dst, const float * v) {
    union { __half2 h[2]; uint2 u; } pk;
    pk.h[0] = __floats2half2_rn(v[0], v[1]); pk.h[1] = __floats2half2_rn(v[2], v[3]);
    *(AE_GL uint2 *) dst = pk.u;
}

// staging from a coalesced float4 functor: val4(n, b, sub) returns values [32 b + 4 sub .. +3) of token n
template <class VF4> __device__ __forceinline__ void stage8v4(VF4 && val4, int K, int nt) {
    __syncthreads();   // a previous matvec's threads may still read s.xq
    const int nb = K >> 5;
    const int tot = nt * nb * 8;
    for (int i = tid(); i < tot; i += NT) {
        const int sub = i & 7, blk = i >> 3, n = blk / nb, b = blk - n * nb;
        const float4 f = val4(n, b, sub);
        const float am = dmax<8>(fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w))));
        const float sm = dsum<8>((f.x + f.y) + (f.z + f.w));
        const float id = am > 0.f ? 127.0f / am : 0.f;
        ((int *) (s.xq + n * K + 32 * b))[sub] = pack4(f.x * id, f.y * id, f.z * id, f.w * id);
        if (sub == 0) s.xds[n * nb + b] = make_float2(am * (1.0f / 127.0f), sm);
    }
    __syncthreads();
}
// Low-VGPR LDS-reading matvec for N = 8 tokens (K = 2048, C = 32 lanes/row, R = 4/2 rows/pass):
// cuts LDS reads 4x and boosts weight MLP while keeping draft_kernel8 at 4 blocks/CU.
template <int TY, int R, class OUT>
__device__ __forceinline__ void mv8_lds8_r(int nrows, int K, const uint8_t * d, unsigned rb, int nt, OUT && out) {
    constexpr int C = 32, RPI = NT / C, RW = R * RPI, V = R * 8;
    nrows = uni(nrows);
    const int c = tid() & 31, gi = tid() >> 5, lane = c;
    const int nit = (nrows + RW - 1) / RW;
    if ((int) VB >= nit) return;
    int dk = 0;
    for (int it = VB; it < nit; it += VG) {
        if (dead_every(dk)) break;
        float acc[V];
#pragma unroll
        for (int i = 0; i < V; ++i) acc[i] = 0.f;
        WC wc[R];
#pragma unroll
        for (int k = 0; k < R; ++k) {
            const int r = it * RW + k * RPI + gi;
            if (r < nrows) D8<TY>::ld(d + (size_t) r * rb, K, c, wc[k]);
        }
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            if (n < nt) {
                XQ x; ldx_at(n * K, n * (K >> 5), c, x);
#pragma unroll
                for (int k = 0; k < R; ++k) {
                    if (it * RW + k * RPI + gi < nrows) acc[k * 8 + n] = D8<TY>::dot(wc[k], x);
                }
            }
        }
        xp_run<V, 32>(acc);
        if (XP<V, 32>::writer(lane)) {
            const int b0 = XP<V, 32>::base(lane);
#pragma unroll
            for (int j = 0; j < XP<V, 32>::OUT; ++j) {
                const int idx = b0 + j, k = idx / 8, n = idx % 8, r = it * RW + k * RPI + gi;
                if (r < nrows && n < nt) out(n, r, acc[j], 0);
            }
        }
    }
}
template <int TY, class OUT>
__device__ __forceinline__ void mv8_lds8_t(int nrows, int K, const uint8_t * d, unsigned rb, int nt, OUT && out) {
    if (uni(nrows) >= (int) VG * 32) mv8_lds8_r<TY, 4>(nrows, K, d, rb, nt, out);
    else mv8_lds8_r<TY, 2>(nrows, K, d, rb, nt, out);
}
template <class OUT> __device__ __forceinline__ void mv8_lds8(const MatD & m, int nt, OUT && out) {
    switch (uni(m.type)) {
        case Q4_K:   mv8_lds8_t<Q4_K>(m.rows, m.K, m.d, m.rb, nt, out); break;
        case Q5_K:   mv8_lds8_t<Q5_K>(m.rows, m.K, m.d, m.rb, nt, out); break;
        case Q8_0R:  mv8_lds8_t<Q8_0R>(m.rows, m.K, m.d, m.rb, nt, out); break;
        case Q6_KR:  mv8_lds8_t<Q6_KR>(m.rows, m.K, m.d, m.rb, nt, out); break;
        case IQ4_XS: mv8_lds8_t<IQ4_XS>(m.rows, m.K, m.d, m.rb, nt, out); break;
    }
}

// the staged inputs (K = 2048) times one matrix
template <int N, class OUT> __device__ __forceinline__ void dmv(int nt, const MatD & m, OUT && out) {
    if constexpr (N <= 4) {
        XQ x[N];
        ldxn<N>(nt, E, tid() % 32, x);
        mv8<32, N>(m, x, out);
    } else {
        mv8_lds8(m, nt, out);
    }
}
__device__ __forceinline__ float4 f4add(float4 a, float4 b) { return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }
// 1 / rms of nt (<= N) rows of E values using coalesced float4 loads (xv4(n, d4): float4 d4 of row n)
template <int N, class XV4> __device__ __forceinline__ void rmsN_f4(XV4 && xv4, int nt, float eps, float * inv) {
    float v[N];
#pragma unroll
    for (int n = 0; n < N; ++n) {
        v[n] = 0.f;
        if (n < nt) {
            float a = 0.f;
            for (int d4 = tid(); d4 < E / 4; d4 += NT) {
                const float4 u = xv4(n, d4);
                a += u.x * u.x + u.y * u.y + u.z * u.z + u.w * u.w;
            }
            v[n] = a;
        }
    }
    if constexpr (N <= 4) bsum4(v);
    else bsum8(v);
#pragma unroll
    for (int n = 0; n < N; ++n) inv[n] = rsqrtf(v[n] / E + eps);
}
// vectorized block conv over 4 consecutive channels [4 d4 .. 4 d4 + 3] (all share group d4 >> 2)
__device__ __forceinline__ float4 dconv4(AE_GL const float * x, AE_GL const float * dyn, AE_GL const float * base, int side, int t, int d4) {
    const int gi = d4 >> 2;
    AE_GL const float * dy = dyn + t * df::DYN + 256 * side;
    const float4 bs0 = ((AE_GL const float4 *) (base + 4096 * side))[d4];
    const float4 x0 = ((AE_GL const float4 *) (x + t * E))[d4];
    const float c0 = dy[gi];
    float4 r = make_float4((c0 + bs0.x) * x0.x, (c0 + bs0.y) * x0.y, (c0 + bs0.z) * x0.z, (c0 + bs0.w) * x0.w);
    if (t > 0) {
        const float4 bs1 = ((AE_GL const float4 *) (base + 4096 * side + 2048))[d4];
        const float4 x1 = ((AE_GL const float4 *) (x + (t - 1) * E))[d4];
        const float c1 = dy[128 + gi];
        r.x += (c1 + bs1.x) * x1.x; r.y += (c1 + bs1.y) * x1.y; r.z += (c1 + bs1.z) * x1.z; r.w += (c1 + bs1.w) * x1.w;
    }
    return r;
}
// NEOX rope over a 128-value head held as 4 values per lane (lane l: values 4l .. 4l + 3; pairs (i, i + 64))
__device__ __forceinline__ void rope128(float * v, int lane, int pos, float base) {
    const bool hi = lane >= 16;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float o = xsh<16>(v[j]);
        const int i = (4 * lane + j) & 63;
        const float th = (float) pos * powf(base, -2.0f * (float) i / 128.0f);
        float sn, cs; sincosf(th, &sn, &cs);
        v[j] = hi ? o * sn + v[j] * cs : v[j] * cs - o * sn;
    }
}
// a layer's input (float4): the block embeddings (layer 0) or the previous layer's ffn conv (side 1) plus its residual
__device__ __forceinline__ float4 d_xin4(const DGlob & D, int l, int n, int d4) {
    if (l == 0) return ((AE_GL const float4 *) (D.x0 + n * E))[d4];
    return f4add(dconv4(D.fo, D.dyn2, D.L[l - 1].conv_f_base, 1, n, d4), ((AE_GL const float4 *) (D.finp + n * E))[d4]);
}

// ---- injection: g = rmsnorm(fc . features) * enc_norm; per layer k = rope(k_norm(wk g)), v = wv g into the ring
template <int N> __device__ AE_PH void d_inj_fc(int ni, int ip, int nb) {
    AE_D;
    {   // the block's embeddings to device memory (every block reads them twice)
        const int tot = nb * E, sl = (tot + (int) nbl() - 1) / (int) nbl();
        for (int e = (int) bid() * sl + (int) tid(); e < min(tot, ((int) bid() + 1) * sl); e += NT) D.x0[e] = D.in->emb[e / E][e % E];
    }
    for (int k = 0; k < df::NTAP; ++k) {
        if (ni == 0) break;
        AE_GL const float * f0 = D.feat + k * E;
        stage8v4([&](int n, int b, int sub) {
            return ((AE_GL const float4 *) (f0 + (size_t) ((ip + n) & (df::FR - 1)) * (df::NTAP * E) + 32 * b))[sub];
        }, E, ni);
        dmv<N>(ni, D.fc[k], [&](int n, int r, float v, int) {
            if (n < ni) { AE_GL float * y = D.ginj + n * E + r; *y = k ? *y + v : v; } });
    }
}
template <int N> __device__ AE_PH void d_inj_kv(int ni) {
    AE_D;
    float inv[N];
    rmsN_f4<N>([&](int n, int d4) { return ((AE_GL const float4 *) (D.ginj + n * E))[d4]; }, ni, D.eps, inv);
    stage8v4([&](int n, int b, int sub) {
        const float iv = selN<N>(inv, n);
        const float4 f = ((AE_GL const float4 *) (D.ginj + n * E + 32 * b))[sub];
        const float4 w = ((AE_GL const float4 *) (D.enc_norm + 32 * b))[sub];
        return make_float4(f.x * iv * w.x, f.y * iv * w.y, f.z * iv * w.z, f.w * iv * w.w);
    }, E, ni);
    dmv<N>(ni, D.inj_kv, [&](int n, int r, float v, int) { if (n < ni) D.kvraw[n * (df::NL * 4 * df::HD) + r] = v; });
}
__device__ AE_PH void d_inj_store(int ni, int ip) {
    AE_D;
    const int lane = tid() & 31, nwv = (int) nbl() * 8;
    constexpr int PER = df::NL * 2 * df::NKV;   // rows per token: layer x (k, v) x head
    for (int u = (int) bid() * 8 + (int) (tid() >> 5); u < ni * PER; u += nwv) {
        const int n = u / PER, r = u % PER, l = uni(r / (2 * df::NKV)), kv = (r / df::NKV) & 1, h = r % df::NKV, p = ip + n;
        const DLayer & L = D.L[l];
        const float4 f = ((AE_GL const float4 *) (D.kvraw + n * (df::NL * 4 * df::HD) + l * 4 * df::HD + kv * 2 * df::HD + h * df::HD))[lane];
        float v[4] = {f.x, f.y, f.z, f.w};
        if (kv == 0) {
            const float ss = dsum<32>(v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]);
            const float inv = rsqrtf(ss / df::HD + D.eps);
            const float4 w = ((AE_GL const float4 *) L.k_norm)[lane];
            v[0] *= inv * w.x; v[1] *= inv * w.y; v[2] *= inv * w.z; v[3] *= inv * w.w;
            rope128(v, lane, p, D.rope_base);
        }
        st_h4((kv ? L.vc : L.kc) + ((size_t) (p & (df::RING - 1)) * df::NKV + h) * df::HD + 4 * lane, v);
    }
}

// ---- block layers
template <int N> __device__ AE_PH void d_attn_in(int nb, int l) {   // attention norm, conv projection
    AE_D; const DLayer & L = D.L[l];
    float inv[N];
    rmsN_f4<N>([&](int n, int d4) { return d_xin4(D, l, n, d4); }, nb, D.eps, inv);
    const bool wr = bid() == 0;
    stage8v4([&](int n, int b, int sub) {
        const float iv = selN<N>(inv, n);
        const int d4 = 8 * b + sub;
        const float4 x = d_xin4(D, l, n, d4);
        const float4 w = ((AE_GL const float4 *) L.attn_norm)[d4];
        const float4 o = make_float4(x.x * iv * w.x, x.y * iv * w.y, x.z * iv * w.z, x.w * iv * w.w);
        if (wr) { ((AE_GL float4 *) (D.x + n * E))[d4] = x; ((AE_GL float4 *) (D.xn + n * E))[d4] = o; }
        return o;
    }, E, nb);
    dmv<N>(nb, L.conv_a, [&](int n, int r, float v, int) { if (n < nb) D.dyn[n * df::DYN + r] = v; });
}
template <int N> __device__ AE_PH void d_qkv(int nb, int l) {     // conv (side 0), q / k / v
    AE_D; const DLayer & L = D.L[l];
    stage8v4([&](int n, int b, int sub) {
        return dconv4(D.xn, D.dyn, L.conv_a_base, 0, n, 8 * b + sub);
    }, E, nb);
    dmv<N>(nb, L.wqkv, [&](int n, int r, float v, int) { if (n < nb) D.qkv[n * df::QKV + r] = v; });
}
__device__ AE_PH void d_qk(int nb, int l, int pos) {   // q / k head norms and rope; k, v of the block into the ring
    AE_D; const DLayer & L = D.L[l];
    const int lane = tid() & 31, nwv = (int) nbl() * 8;
    constexpr int PER = df::NH + 2 * df::NKV;
    for (int u = (int) bid() * 8 + (int) (tid() >> 5); u < nb * PER; u += nwv) {
        const int n = u / PER, h = u % PER, p = pos + n;
        const float4 f = ((AE_GL const float4 *) (D.qkv + n * df::QKV + h * df::HD))[lane];
        float v[4] = {f.x, f.y, f.z, f.w};
        if (h < df::NH + df::NKV) {
            const float ss = dsum<32>(v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]);
            const float inv = rsqrtf(ss / df::HD + D.eps);
            const float4 w = ((AE_GL const float4 *) (h < df::NH ? L.q_norm : L.k_norm))[lane];
            v[0] *= inv * w.x; v[1] *= inv * w.y; v[2] *= inv * w.z; v[3] *= inv * w.w;
            rope128(v, lane, p, D.rope_base);
        }
        if (h < df::NH) {
            const float sc = 0.088388347648318f;   // 1 / sqrt(HD)
            ((AE_GL float4 *) (D.q + n * (df::NH * df::HD) + h * df::HD))[lane] = make_float4(v[0] * sc, v[1] * sc, v[2] * sc, v[3] * sc);
        } else {
            const int isv = h >= df::NH + df::NKV, hh = (h - df::NH) % df::NKV;
            st_h4((isv ? L.vc : L.kc) + ((size_t) (p & (df::RING - 1)) * df::NKV + hh) * df::HD + 4 * lane, v);
        }
    }
}
// split attention: unit = (kv head, split of the keys) per block; thread = (query qi = token * 8 + head in the group,
// 16-value slice); the query at position pos + t sees keys (pos + t - WIN, pos + t]. Partials [t][head][split][HD + 4]
constexpr int DPS = df::HD + 4;
__device__ AE_PH void d_attn(int nb, int l, int pos, int ns) {
    AE_D; const DLayer & L = D.L[l];
    const int u = bid();
    if (u >= df::NKV * ns) return;   // block-uniform
    const int hk = u / ns, sp = u % ns;
    const int k0 = max(0, pos - df::WIN + 1), nk = pos + nb - k0;
    const int a = k0 + sp * nk / ns, b = k0 + (sp + 1) * nk / ns;
    const int qi = tid() >> 3, sub = tid() & 7, h = hk * 8 + (qi & 7);
    AE_GL const __half * kc = L.kc + hk * df::HD + 16 * sub, * vc = L.vc + hk * df::HD + 16 * sub;
    for (int t0 = 0; t0 < nb; t0 += 4) {
        const int t = t0 + (qi >> 3), qp = pos + t;
        const bool live = t < nb;
        float q[16], acc[16];
        {
            AE_GL const float4 * qq = (AE_GL const float4 *) (D.q + (live ? t : 0) * (df::NH * df::HD) + h * df::HD + 16 * sub);
#pragma unroll
            for (int i = 0; i < 4; ++i) { const float4 f = qq[i]; q[4 * i] = f.x; q[4 * i + 1] = f.y; q[4 * i + 2] = f.z; q[4 * i + 3] = f.w; }
        }
#pragma unroll
        for (int i = 0; i < 16; ++i) acc[i] = 0.f;
        float m = -INFINITY, ls = 0.f;
        int dk = 0;
        for (int kp = a; kp < b; kp += 4) {
            if (dead_every(dk)) break;
            uint4 kr[4][2], vr[4][2];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const size_t o = (size_t) (min(kp + j, b - 1) & (df::RING - 1)) * (df::NKV * df::HD);
                kr[j][0] = *(AE_GL const uint4 *) (kc + o); kr[j][1] = *(AE_GL const uint4 *) (kc + o + 8);
                vr[j][0] = *(AE_GL const uint4 *) (vc + o); vr[j][1] = *(AE_GL const uint4 *) (vc + o + 8);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float kf[16];
                h16(kr[j][0], kr[j][1], kf);
                float sd = 0.f;
#pragma unroll
                for (int i = 0; i < 16; ++i) sd += q[i] * kf[i];
                sd = dsum<8>(sd);
                const int kk = kp + j;
                if (live && kk < b && kk <= qp && kk > qp - df::WIN) {
                    const float mn = fmaxf(m, sd), cr = __expf(m - mn), pe = __expf(sd - mn);
                    float vf[16];
                    h16(vr[j][0], vr[j][1], vf);
                    ls = ls * cr + pe;
#pragma unroll
                    for (int i = 0; i < 16; ++i) acc[i] = acc[i] * cr + pe * vf[i];
                    m = mn;
                }
            }
        }
        if (live) {
            AE_GL float * pp = D.part + ((size_t) (t * df::NH + h) * df::NS + sp) * DPS;
#pragma unroll
            for (int i = 0; i < 4; ++i) ((AE_GL float4 *) (pp + 16 * sub))[i] = make_float4(acc[4 * i], acc[4 * i + 1], acc[4 * i + 2], acc[4 * i + 3]);
            if (sub == 0) { pp[df::HD] = m; pp[df::HD + 1] = ls; }
        }
    }
}
__device__ AE_PH void d_amerge(int nb, int ns) {   // one wave per (token, head)
    AE_D;
    const int lane = tid() & 31, nwv = (int) nbl() * 8;
    for (int u = (int) bid() * 8 + (int) (tid() >> 5); u < nb * df::NH; u += nwv) {
        AE_GL const float * pp = D.part + (size_t) u * df::NS * DPS;
        float M = -INFINITY;
        for (int j = 0; j < ns; ++j) M = fmaxf(M, pp[j * DPS + df::HD]);
        float ls = 0.f, o[4] = {0.f, 0.f, 0.f, 0.f};
        for (int j = 0; j < ns; ++j) {
            const float mj = pp[j * DPS + df::HD];
            const float w = mj == -INFINITY ? 0.f : __expf(mj - M);
            ls += w * pp[j * DPS + df::HD + 1];
            const float4 a = ((AE_GL const float4 *) (pp + j * DPS))[lane];
            o[0] += w * a.x; o[1] += w * a.y; o[2] += w * a.z; o[3] += w * a.w;
        }
        const float il = ls > 0.f ? 1.0f / ls : 0.f;
        ((AE_GL float4 *) (D.att + u * df::HD))[lane] = make_float4(o[0] * il, o[1] * il, o[2] * il, o[3] * il);
    }
}
template <int N> __device__ AE_PH void d_wo(int nb, int l) {
    AE_D; const DLayer & L = D.L[l];
    stage8v4([&](int n, int b, int sub) {
        return ((AE_GL const float4 *) (D.att + n * E + 32 * b))[sub];
    }, E, nb);
    dmv<N>(nb, L.wo, [&](int n, int r, float v, int) { if (n < nb) D.cur[n * E + r] = v; });
}
template <int N> __device__ AE_PH void d_ffn_in(int nb, int l) {   // conv (side 1) + residual, ffn norm, conv projection
    AE_D; const DLayer & L = D.L[l];
    auto fin4 = [&](int n, int d4) {
        return f4add(dconv4(D.cur, D.dyn, L.conv_a_base, 1, n, d4), ((AE_GL const float4 *) (D.x + n * E))[d4]);
    };
    float inv[N];
    rmsN_f4<N>(fin4, nb, D.eps, inv);
    const bool wr = bid() == 0;
    stage8v4([&](int n, int b, int sub) {
        const float iv = selN<N>(inv, n);
        const int d4 = 8 * b + sub;
        const float4 x = fin4(n, d4);
        const float4 w = ((AE_GL const float4 *) L.ffn_norm)[d4];
        const float4 o = make_float4(x.x * iv * w.x, x.y * iv * w.y, x.z * iv * w.z, x.w * iv * w.w);
        if (wr) { ((AE_GL float4 *) (D.finp + n * E))[d4] = x; ((AE_GL float4 *) (D.xn + n * E))[d4] = o; }
        return o;
    }, E, nb);
    dmv<N>(nb, L.conv_f, [&](int n, int r, float v, int) { if (n < nb) D.dyn2[n * df::DYN + r] = v; });
}
template <int N> __device__ AE_PH void d_gu(int nb, int l) {   // conv (side 0), gate | up
    AE_D; const DLayer & L = D.L[l];
    stage8v4([&](int n, int b, int sub) {
        return dconv4(D.xn, D.dyn2, L.conv_f_base, 0, n, 8 * b + sub);
    }, E, nb);
    dmv<N>(nb, L.wgu, [&](int n, int r, float v, int) { if (n < nb) D.gu[n * (2 * df::FF) + r] = v; });
}
template <int N> __device__ AE_PH void d_down(int nb, int l) {   // silu(gate) * up, down (three column chunks)
    AE_D; const DLayer & L = D.L[l];
    for (int k = 0; k < 3; ++k) {
        stage8v4([&](int n, int b, int sub) {
            const float4 gv = ((AE_GL const float4 *) (D.gu + n * (2 * df::FF) + 2048 * k + 32 * b))[sub];
            const float4 uv = ((AE_GL const float4 *) (D.gu + n * (2 * df::FF) + df::FF + 2048 * k + 32 * b))[sub];
            return make_float4(silu(gv.x) * uv.x, silu(gv.y) * uv.y, silu(gv.z) * uv.z, silu(gv.w) * uv.w);
        }, E, nb);
        dmv<N>(nb, L.down[k], [&](int n, int r, float v, int) {
            if (n < nb) { AE_GL float * y = D.fo + n * E + r; *y = k ? *y + v : v; } });
    }
}

// ---- head: final norm of block positions 1 .. nb-1, the target's lm head, the selector gate
template <int N> __device__ AE_PH void d_head(int nt) {
    AE_D;
    float inv[N];
    rmsN_f4<N>([&](int n, int d4) { return d_xin4(D, df::NL, n + 1, d4); }, nt, D.eps, inv);
    stage8v4([&](int n, int b, int sub) {
        const float iv = selN<N>(inv, n);
        const int d4 = 8 * b + sub;
        const float4 x = d_xin4(D, df::NL, n + 1, d4);
        const float4 w = ((AE_GL const float4 *) D.out_norm)[d4];
        return make_float4(x.x * iv * w.x, x.y * iv * w.y, x.z * iv * w.z, x.w * iv * w.w);
    }, E, nt);
    const int V = D.n_vocab;
    if constexpr (N <= 4) {
        XQ x[N];
        ldxn<N>(nt, E, tid() % 32, x);
        mv8<32, N>(D.output, x, [&](int n, int r, float v, int) { if (n < nt) D.logits[(size_t) n * V + r] = v; });
        mv8<32, N>(D.sel_hidden, x, [&](int n, int r, float v, int) { if (n < nt) D.gate[n * df::RANK + r] = v; });
    } else {
        mv8_lds8(D.output, nt, [&](int n, int r, float v, int) { if (n < nt) D.logits[(size_t) n * V + r] = v; });
        mv8_lds8(D.sel_hidden, nt, [&](int n, int r, float v, int) { if (n < nt) D.gate[n * df::RANK + r] = v; });
    }
}
// top-k of each logits row, stage 1: unit = (row, slice) per block. Threshold = the 16th largest per-thread maximum
// (every top-16 value reaches it, and at least 16 values do); the values reaching it are ranked in LDS.
__device__ AE_PH void d_topk(int nt, int S) {
    AE_D;
    const int u = bid();
    if (u >= nt * S) return;   // block-uniform
    const int t = u / S, sl = u % S, V = D.n_vocab;
    const int lo = (int) ((long long) sl * V / S), hi = (int) ((long long) (sl + 1) * V / S);
    AE_GL const float * row = D.logits + (size_t) t * V;
    float mx = -INFINITY;
    for (int i = lo + (int) tid(); i < hi; i += NT) mx = fmaxf(mx, row[i]);
    __syncthreads();
    s.tk.mx[tid()] = mx;
    if (tid() == 0) { s.tk.n = 0; s.tk.thr = -INFINITY; }
    __syncthreads();
    int rk = 0;
    for (int j = 0; j < NT; ++j) { const float o = s.tk.mx[j]; rk += (o > mx) || (o == mx && j < (int) tid()); }
    if (rk == df::TOPK - 1) s.tk.thr = mx;
    __syncthreads();
    const float thr = s.tk.thr;
    for (int i = lo + (int) tid(); i < hi; i += NT) {
        const float v = row[i];
        if (v >= thr) { const int k = atomicAdd(&s.tk.n, 1); if (k < 1024) { s.tk.v[k] = v; s.tk.i[k] = i; } }
    }
    __syncthreads();
    const int n = min(s.tk.n, 1024);
    AE_GL float * ov = D.tkv + (t * df::TKS + sl) * df::TOPK; AE_GL int * oi = D.tki + (t * df::TKS + sl) * df::TOPK;
    for (int k = tid(); k < n; k += NT) {
        const float v = s.tk.v[k];
        int r = 0;
        for (int j = 0; j < n; ++j) { const float o = s.tk.v[j]; r += (o > v) || (o == v && j < k); }
        if (r < df::TOPK) { ov[r] = v; oi[r] = s.tk.i[k]; }
    }
    for (int r = n + (int) tid(); r < df::TOPK; r += NT) { ov[r] = -INFINITY; oi[r] = 0; }
}
// stage 2: one block per row ranks the slices' candidates: cand_v / cand_i in descending order
__device__ AE_PH void d_topk_merge(int nt, int S) {
    AE_D;
    const int t = bid();
    if (t >= nt) return;   // block-uniform
    const int n = S * df::TOPK;
    __syncthreads();
    for (int k = tid(); k < n; k += NT) { s.tk.v[k] = D.tkv[t * df::TKS * df::TOPK + k]; s.tk.i[k] = D.tki[t * df::TKS * df::TOPK + k]; }
    __syncthreads();
    for (int k = tid(); k < n; k += NT) {
        const float v = s.tk.v[k];
        int r = 0;
        for (int j = 0; j < n; ++j) { const float o = s.tk.v[j]; r += (o > v) || (o == v && j < k); }
        if (r < df::TOPK) { D.cand_v[t * df::TOPK + r] = v; D.cand_i[t * df::TOPK + r] = s.tk.i[k]; }
    }
}
// selector lattice: score[k][j] = succ(cand_j) . (pred_k * gate) + logit(cand_j). Position 1's predecessor is the
// anchor (all k alike), position i > 1's are the candidates of position i - 1. Unit = (position, predecessor) per block.
__device__ __forceinline__ float q8row(AE_GL const uint8_t * row, int r) {   // value r of a Q8_0 row
    const AE_GL uint8_t * bl = row + 34 * (r >> 5);
    const unsigned short dh = (unsigned short) (bl[0] | (bl[1] << 8));
    return __half2float(__ushort_as_half(dh)) * (float) (int8_t) bl[2 + (r & 31)];
}
__device__ AE_PH void d_scores(int nt) {
    AE_D;
    for (int u = bid(); u < nt * df::TOPK; u += nbl()) {
        const int t = u / df::TOPK, k = u % df::TOPK;
        const int pid = t == 0 ? D.in->anchor : D.cand_i[(t - 1) * df::TOPK + k];
        __syncthreads();
        if (tid() < df::RANK) s.dsc[tid()] = q8row(D.sel_prev + (size_t) pid * 272, tid()) * D.gate[t * df::RANK + tid()];
        __syncthreads();
        const int j = tid() >> 4, sub = tid() & 15;
        const int cid = D.cand_i[t * df::TOPK + j];
        AE_GL const uint8_t * row = D.sel_next + (size_t) cid * 272;
        float a = 0.f;
#pragma unroll
        for (int i = 0; i < 16; ++i) a += q8row(row, 16 * sub + i) * s.dsc[16 * sub + i];
        a = dsum<16>(a);
        if (sub == 0) {
            D.in->lat[t][df::TOPK + k * df::TOPK + j] = a + D.cand_v[t * df::TOPK + j];
            if (k == 0) D.in->lat[t][j] = (float) cid;
        }
    }
}

template <int N>
__device__ __forceinline__ void draft_run() {
    unsigned target = 0;
    int ni, ip, nb, pos;
    { AE_D; ni = uni(D.in->n_inj); ip = uni(D.in->inj_pos); nb = uni(D.in->nb); pos = uni(D.in->pos); }
    d_inj_fc<N>(ni, ip, nb);
    gsync(target, PD_IN);
    if (ni > 0) {
        d_inj_kv<N>(ni); gsync(target, PD_KV);
        d_inj_store(ni, ip); gsync(target, PD_ST);
    }
    if (nb == 0) return;
    const int nk = pos + nb - max(0, pos - df::WIN + 1);
    const int ns = max(1, min(min(df::NS, (int) nbl() / df::NKV), (nk + 63) / 64));
    for (int l = 0; l < df::NL; ++l) {
        d_attn_in<N>(nb, l); gsync(target, PD_AIN);
        d_qkv<N>(nb, l); gsync(target, PD_QKV);
        d_qk(nb, l, pos); gsync(target, PD_QK);
        d_attn(nb, l, pos, ns); gsync(target, PD_ATT);
        d_amerge(nb, ns); gsync(target, PD_AM);
        d_wo<N>(nb, l); gsync(target, PD_WO);
        d_ffn_in<N>(nb, l); gsync(target, PD_FIN);
        d_gu<N>(nb, l); gsync(target, PD_GU);
        d_down<N>(nb, l); gsync(target, PD_DN);
    }
    if (nb < 2) return;
    d_head<N>(nb - 1); gsync(target, PD_HEAD);
    const int S = max(1, min(df::TKS, (int) nbl() / (nb - 1)));
    d_topk(nb - 1, S); gsync(target, PD_TK);
    d_topk_merge(nb - 1, S); gsync(target, PD_TKM);
    d_scores(nb - 1);
}

__global__ __launch_bounds__(NT, AE_WPE) void draft_kernel() {
    if (tid() == 0) { s.tp_n = 0; s.t_dead = wall_clock64() + gk.deadline; s.tt = 0; }
    if (bid() == 0 && tid() == 0 && gk.trace) { gk.trace[0] = PD_N; gk.trace[1] = wall_clock64(); }
    __syncthreads();
    draft_run<TMAX>();
}

__global__ __launch_bounds__(NT, AE_WPE) void draft_kernel8() {
    if (tid() == 0) { s.tp_n = 0; s.t_dead = wall_clock64() + gk.deadline; s.tt = 0; }
    if (bid() == 0 && tid() == 0 && gk.trace) { gk.trace[0] = PD_N; gk.trace[1] = wall_clock64(); }
    __syncthreads();
    draft_run<df::BMAX>();
}

static void upload_glob(hipStream_t st, const Glob & gh, int nblocks) {
    static Glob last; static bool have = false;
    Glob t = gh; t.want_head = 0;   // passed as the kernel argument
    t.ncb = nblocks;
    if (!have || memcmp(&last, &t, sizeof(Glob)) != 0) {
        last = t; have = true;
        (void) hipMemcpyToSymbolAsync(HIP_SYMBOL(gk), &last, sizeof(Glob), 0, hipMemcpyHostToDevice, st);
    }
}

void launch_decode(hipStream_t st, const Glob & gh, int nblocks) {
    upload_glob(st, gh, nblocks);
    (void) hipMemsetAsync(gh.bar, 0, sizeof(unsigned), st);
    decode<<<nblocks + gh.npf, NT, 0, st>>>(gh.want_head);   // the prefetch blocks after the compute blocks
}

void launch_draft(hipStream_t st, const Glob & gh, const DGlob & dh, int nblocks, bool wide8) {
    static DGlob last; static bool have = false;
    if (!have || memcmp(&last, &dh, sizeof(DGlob)) != 0) {
        last = dh; have = true;
        (void) hipMemcpyToSymbolAsync(HIP_SYMBOL(dk), &last, sizeof(DGlob), 0, hipMemcpyHostToDevice, st);
    }
    upload_glob(st, gh, nblocks);   // the draft uses the decode kernel's barrier counter, deadline and error report
    (void) hipMemsetAsync(gh.bar, 0, sizeof(unsigned), st);
    if (wide8) draft_kernel8<<<nblocks, NT, 0, st>>>();
    else draft_kernel<<<nblocks, NT, 0, st>>>();
}

int max_blocks_per_cu() {
    int n = 0;
    if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&n, decode, NT, 0) != hipSuccess) return 1;
    return n;
}
int max_draft8_blocks_per_cu() {
    int n = 0;
    if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&n, draft_kernel8, NT, 0) != hipSuccess) return 1;
    return n;
}

}  // namespace mk
