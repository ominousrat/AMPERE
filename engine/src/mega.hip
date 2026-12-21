// AMPERE decode megakernel for Qwen4-35B-A3B (gfx1200, wave32): 1..TMAX tokens per launch, each weight read once.
// All blocks are co-resident and walk the same phase sequence; a phase splits its work over the blocks and ends in a
// grid barrier. Matvec inputs are quantized to int8 per 32 values (q8.hpp): a thread keeps its 64-value chunk of every
// token's input in registers and dots it with each weight chunk it loads, so a launch of n tokens (draft verification)
// costs one pass over the weights instead of n. Phases with a token-to-token dependency (delta-net recurrence, PLE
// history) loop over the tokens inside the phase; the MoE runs over the union of the tokens' experts.
#define MK_AS
#include "mega.hpp"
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
__device__ __forceinline__ unsigned nbl() { unsigned v = gridDim.x; asm volatile("" : "+s"(v)); return v; }
#define AE_G const Glob & g = gl()

using namespace k;

constexpr int NT = 256;
constexpr int E = 2048;   // n_embd
constexpr int HC = 4;     // hyper-connection streams
constexpr int HD = 256;   // attention head dim
constexpr int DK = 128;   // delta-net head dim
constexpr int NFF = 512;  // expert ffn
constexpr int LO = 256;   // hc low rank
constexpr int XQB = TMAX * 9 * NFF;   // staged int8 inputs: TMAX x 4096 (dense) or TMAX x 9 slots x 512 (expert down)
constexpr int XDB = XQB / 32;         // their (scale, sum) per 32 values
constexpr int PCAP = 1024;            // deferred-reduction partials
constexpr int MAXU = TMAX * 8 + 1;    // distinct experts of a launch + the shared one

struct Smem {
    float red[64]; int ired[8];
    float sc[HC], gate[HC], ig[HC];
    int ids[TMAX][8]; float wts[TMAX][9];
    int nu; int umask[MAXU], uslot[MAXU][TMAX];
    const uint8_t * ug[MAXU], * uu[MAXU], * ud[MAXU];
    int mark[256];
    unsigned long long tps[12]; int tp_ph, tp_n;
    int last;
    int tt;              // the token ple_apply works on
    unsigned long long t_dead;   // wall clock after which this launch is abandoned (desktop safety)
    union {   // per-phase scratch; the staged inputs are dead once every thread holds its chunks (mv8_t syncs before part)
        struct { int8_t xq[XQB] __attribute__((aligned(16))); float2 xds[XDB] __attribute__((aligned(16))); };
        struct { float part[PCAP]; int prow[PCAP]; } mv;
        struct { float q[DK], k[DK], v[DK], o[DK]; float beta, decay, qn, kn; } gd;
        float sacc[8][HD];
        struct { float m[TMAX * 8 * 32], l[TMAX * 8 * 32]; } am;   // attention merge: per (token, head, split)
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
    if (hcup) {   // hc_up: block b handles d in [b E / G, (b+1) E / G) of every stream
        const int d0 = b * E / G, d1 = (b + 1) * E / G;
        for (int st = 0; st < HC; ++st) a += pf_range(d + (size_t) (st * E + d0) * rb, (d1 - d0) * rb);
        return a;
    }
    const int RPI = NT / C, R = rows / G >= 2 * RPI ? 2 : 1, RW = R * RPI, nit = (rows + RW - 1) / RW;
    unsigned tot = 0;
    for (int it = b; it < nit && tot < 49152; it += G) {
        const int n = min(RW, rows - it * RW);
        a += pf_range(d + (size_t) it * RW * rb, n * rb); tot += n * rb;
    }
    return a;
}

__device__ __forceinline__ void gsync(unsigned & target, int ph = 0, const MatD * pm = nullptr, int C = 32, int hcup = 0) {
    AE_G;
    target += nbl();
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    unsigned pfa = 0;
    if (g.prefetch && pm && tid() >= 32) pfa = pf_mat(pm, C, hcup);
    if (g.trace && bid() == 1 && tid() == 0 && s.tp_n > 0) {
        unsigned long long * d = g.trace + 4096 + 2047 * 256 + s.tp_ph * 12;
        for (int k = 0; k < s.tp_n; ++k) d[k] += s.tps[k];
        s.tp_n = 0;
    }
    if (tid() == 0) {
        if (bid() < 256) __hip_atomic_store(&g.in->prog[bid()], (int) (target / nbl()), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        if (g.trace && bid() < 256) g.trace[4096 + (target / nbl()) * 256 + bid()] = wall_clock64();
        __hip_atomic_fetch_add(g.bar, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        unsigned spins = 0;
        while (__hip_atomic_load(g.bar, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < target) {
            __builtin_amdgcn_s_sleep(AE_SLEEP);
            if ((++spins & 1023) == 0) {   // a block never arrived: give up instead of hanging the desktop GPU
                if (spins > (1u << 22) || dead() || __hip_atomic_load(&g.in->err, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)) {
                    __hip_atomic_store(&g.in->err, 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                    break;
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

__device__ __forceinline__ void ld64(AE_GL const float * p, float * xr) {
    AE_GL const float4 * q = (AE_GL const float4 *) p;
#pragma unroll
    for (int i = 0; i < 16; ++i) { const float4 v = q[i]; xr[4 * i] = v.x; xr[4 * i + 1] = v.y; xr[4 * i + 2] = v.z; xr[4 * i + 3] = v.w; }
}

// ---------------------------------------------------------------- int8 input staging
// quantize nt vectors xp(n)[0..K) into s.xq (int8, token n at n*K) / s.xds ((scale, sum) per 32 values)
template <class XPF> __device__ __forceinline__ void stage8(XPF && xp, int K, int nt) {
    const int nb = K >> 5;
    for (int i = tid(); i < nt * nb; i += NT) {
        const int n = i / nb, b = i - n * nb;
        AE_GL const float4 * p = (AE_GL const float4 *) (xp(n) + 32 * b);
        float v[32];
#pragma unroll
        for (int j = 0; j < 8; ++j) { const float4 f = p[j]; v[4 * j] = f.x; v[4 * j + 1] = f.y; v[4 * j + 2] = f.z; v[4 * j + 3] = f.w; }
        int q[8]; float d, sm;
        quant32(v, q, d, sm);
        int4 * o = (int4 *) (s.xq + n * K + 32 * b);
        o[0] = make_int4(q[0], q[1], q[2], q[3]); o[1] = make_int4(q[4], q[5], q[6], q[7]);
        s.xds[n * nb + b] = make_float2(d, sm);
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
template <int TY, int C, int R, int N, class RP, class OUT>
__device__ __forceinline__ void mv8_t(int nrows, int K, const XQ * x, RP && rowp, OUT && out) {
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
                if (r < nrows) D8<TY>::template f<N>(rowp(r), K, c, x, acc + k * N);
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
                if (r < nrows) D8<TY>::template f<N>(rowp(r), K, c, x, acc + k * N);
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

template <int TY, int C, int N, class RP, class OUT>
__device__ __forceinline__ void mv8_r(int nrows, int K, const XQ * x, RP && rowp, OUT && out) {
    constexpr int RPI = NT / C;
    const int per = uni(nrows) / (int) VG;
    if constexpr (N == 1) { if (per >= 4 * RPI) { mv8_t<TY, C, 4, N>(nrows, K, x, rowp, out); return; } }
    if (per >= 2 * RPI) mv8_t<TY, C, 2, N>(nrows, K, x, rowp, out);
    else mv8_t<TY, C, 1, N>(nrows, K, x, rowp, out);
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

// ---------------------------------------------------------------- hc mixer, part 1
// res_out = res_in + add * 2*sigmoid(inj) (per stream), xn = rmsnorm(res_out[s]) * wn; li = W_di . xn / HC
// thread t owns chunk c = t % 128 (64 values of stream c / 32: one stream per wave) for the norm and the matvec
template <int N>
__device__ AE_PH void hc_down(int nt, AE_GL const float * rin, AE_GL float * rout, AE_GL const float * add, AE_GL const float * inj,
                             AE_GL const float * wn, const MatD & wdi, AE_GL float * li) {
    AE_G;
    const int c = tid() % 128, st = c / 32;
    const bool mine = tid() < 128 && c % (int) VG == (int) VB;
    XQ x[N];
#pragma unroll
    for (int n = 0; n < N; ++n) {
        if (n >= nt) { xq_zero(x[n]); continue; }
        float xr[64];
        ld64(TN(rin, n) + 64 * c, xr);
        if (add) {
            const float sc = 2.0f * sigm(TN(inj, n)[st]);
            AE_GL const float4 * a4 = (AE_GL const float4 *) (TN(add, n) + (64 * c) % E);
#pragma unroll
            for (int i = 0; i < 16; ++i) { const float4 a = a4[i]; xr[4 * i] += a.x * sc; xr[4 * i + 1] += a.y * sc; xr[4 * i + 2] += a.z * sc; xr[4 * i + 3] += a.w * sc; }
        }
        float ss = 0.f;
#pragma unroll
        for (int i = 0; i < 64; ++i) ss += xr[i] * xr[i];
        ss = dsum<32>(ss);   // the wave is one stream
        if (mine) {
            AE_GL float4 * r4 = (AE_GL float4 *) (TN(rout, n) + 64 * c);
#pragma unroll
            for (int i = 0; i < 16; ++i) r4[i] = make_float4(xr[4 * i], xr[4 * i + 1], xr[4 * i + 2], xr[4 * i + 3]);
        }
        const float inv = rsqrtf(ss / E + g.eps);
        AE_GL const float4 * w4 = (AE_GL const float4 *) (wn + 64 * c);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float4 w = w4[i];
            xr[4 * i] *= inv * w.x; xr[4 * i + 1] *= inv * w.y; xr[4 * i + 2] *= inv * w.z; xr[4 * i + 3] *= inv * w.w;
        }
        if (mine) {
            AE_GL float4 * x4 = (AE_GL float4 *) (TN(g.xn, n) + 64 * c);
#pragma unroll
            for (int i = 0; i < 16; ++i) x4[i] = make_float4(xr[4 * i], xr[4 * i + 1], xr[4 * i + 2], xr[4 * i + 3]);
        }
        quant64(xr, x[n]);
    }
    mv8<128, N>(wdi, x, [&](int n, int r, float v, int) {
        if (n < nt) { v *= 1.0f / HC; TN(li, n)[r] = v; if (r < LO) TN(g.li_s, n)[r] = silu(v); } });
}

// ---------------------------------------------------------------- hc mixer, part 2
// gate = W_up . silu(li[0..LO)), xm[d] = 1/HC sum_s xn[s][d] * sigmoid(gate[s*E+d]); 16 threads per d (4 streams x 4
// chunks), block b handles d in [b E / G, (b+1) E / G)
template <int TY, int N>
__device__ AE_PH void hc_up_t(int nt, const MatD & wup, AE_GL float * xm) {
    AE_G;
    const int c = tid() & 3, st = (tid() >> 2) & 3, dl = tid() >> 4, lane = tid() & 31;
    const int d0 = (int) (VB * E / VG), d1 = (int) ((VB + 1) * E / VG);
    XQ x[N];
#pragma unroll
    for (int n = 0; n < N; ++n) {
        if (n >= nt) { xq_zero(x[n]); continue; }
        float xr[64];
        ld64(TN(g.li_s, n) + 64 * c, xr);
        quant64(xr, x[n]);
    }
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
            float m = ok ? TN(g.xn, n)[st * E + d] * sigm(acc[j]) : 0.f;
            m += xsh<4>(m); m += xsh<8>(m);   // the 4 streams
            if (ok && st == 0 && XP<V, 4>::writer(lane)) TN(xm, n)[d] = m * (1.0f / HC);
        }
    }
}
template <int N>
__device__ __forceinline__ void hc_up(int nt, const MatD & wup, AE_GL float * xm) {
#define F(T) hc_up_t<T, N>(nt, wup, xm)
    AE_DENSE(wup.type, F)
#undef F
}

// ---------------------------------------------------------------- stacked matrices (qkvz + beta/alpha, q + k + v)
template <int N>
__device__ AE_PH void mv_seg(int nt, const MatS & m, AE_GL const float * x, AE_GL float * y) {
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
}

// ---------------------------------------------------------------- gated delta net
// one block per v head; the head's state stays in registers across the launch's tokens (wave w owns columns
// [16w, 16w+16), lane the rows [4 lane, 4 lane + 4)). Token n reads the conv window [slot window, inputs of tokens
// 0..n] and writes window and state to ring slot (slot + n + 1): keeping m tokens after a verification is slot += m.
__device__ AE_PH void gdn(int nt, const LayerD & l) {
    AE_G;
    const int nch = 2 * g.nk * DK + g.nv * DK;
    const int s0 = uni(g.in->slot);
    const size_t ssz = (size_t) g.nv * DK * DK;
    const float * cs = l.conv_state + (size_t) s0 * 3 * nch;
    const int t = tid(), lane = t & 31, w = t >> 5;
    for (int h = VB; h < g.nv; h += VG) {
        const int kh = h % g.nk;
        const float4 * sb = (const float4 *) (l.state + (size_t) s0 * ssz + (size_t) h * DK * DK) + lane;
        float4 S[16];
#pragma unroll
        for (int c = 0; c < 16; ++c) S[c] = sb[(size_t) (16 * w + c) * (DK / 4)];
        for (int n = 0; n < nt; ++n) {
            const int so = (s0 + n + 1) % NSL;
            float * cn = l.conv_state + (size_t) so * 3 * nch;
            auto xin = [&](int idx, int ch) -> float { return idx < 3 ? cs[(size_t) idx * nch + ch] : TN(g.big, idx - 3)[ch]; };
            auto conv1 = [&](int ch, bool shift) {
                const float4 ww = *(const float4 *) (l.conv_w + 4 * ch);
                const float w0 = xin(n, ch), w1 = xin(n + 1, ch), w2 = xin(n + 2, ch), xv = xin(n + 3, ch);
                if (shift) { cn[ch] = w1; cn[nch + ch] = w2; cn[2 * nch + ch] = xv; }
                return silu(ww.x * w0 + ww.y * w1 + ww.z * w2 + ww.w * xv);
            };
            const bool own_qk = h < g.nk;   // each q/k channel is shifted by exactly one block
            float qq = 0.f, kq = 0.f;
            if (t < DK) { const float v = conv1(kh * DK + t, own_qk); s.gd.q[t] = v; qq = v * v; }
            else        { const float v = conv1(g.nk * DK + kh * DK + t - DK, own_qk); s.gd.k[t - DK] = v; kq = v * v; }
            if (t < DK) s.gd.v[t] = conv1(2 * g.nk * DK + h * DK + t, true);
            bsum2(qq, kq);
            const float * bigs = TN(g.big, n);
            if (t == 0) {
                const float * ba = bigs + nch + g.nv * DK;
                s.gd.qn = rsqrtf(qq + g.eps); s.gd.kn = rsqrtf(kq + g.eps);
                s.gd.beta = sigm(ba[h]);
                float a = ba[g.nv + h] + l.dt[h];
                a = a > 20.0f ? a : log1pf(__expf(a));
                s.gd.decay = __expf(a * l.ssm_a[h]);
            }
            __syncthreads();
            const float kn = s.gd.kn, qn = s.gd.qn, beta = s.gd.beta, decay = s.gd.decay;
            const float4 q4 = ((const float4 *) s.gd.q)[lane], k4 = ((const float4 *) s.gd.k)[lane];
            float4 * ob = (float4 *) (l.state + (size_t) so * ssz + (size_t) h * DK * DK) + lane;
#pragma unroll
            for (int c = 0; c < 16; ++c) {
                const int j = 16 * w + c;
                float4 sv = S[c];
                sv.x *= decay; sv.y *= decay; sv.z *= decay; sv.w *= decay;
                const float sk = dsum<32>(sv.x * k4.x + sv.y * k4.y + sv.z * k4.z + sv.w * k4.w) * kn;
                const float dl = (s.gd.v[j] - sk) * beta * kn;
                sv.x += k4.x * dl; sv.y += k4.y * dl; sv.z += k4.z * dl; sv.w += k4.w * dl;
                const float o = dsum<32>(sv.x * q4.x + sv.y * q4.y + sv.z * q4.z + sv.w * q4.w) * qn;
                S[c] = sv;
                ob[(size_t) j * (DK / 4)] = sv;
                if (lane == 0) s.gd.o[j] = o * rsqrtf((float) DK);
            }
            // gated RMSNorm of the head: rmsnorm(o) * w * sigmoid(z)
            __syncthreads();
            const float ov = t < DK ? s.gd.o[t] : 0.f;
            const float inv = rsqrtf(bsum(ov * ov) / DK + g.eps);
            if (t < DK) TN(g.gdn_o, n)[h * DK + t] = ov * inv * l.ssm_norm[t] * sigm(bigs[nch + h * DK + t]);
            __syncthreads();
        }
    }
}

// ---------------------------------------------------------------- attention
// q -> qbuf (normed, roped), k, v -> cache at pos0 + n; one block per (token, q head / kv head / v head)
__device__ AE_PH void attn_prep(int nt, const LayerD & l, int pos0) {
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
            const float th = pos * powf(g.rope_base, -2.0f * i / g.n_rot);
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
__device__ __forceinline__ int attn_ns(int npos, int nkv, int cap) {   // splits per kv head: >= ~48 positions each
    return max(1, min(min(cap, (int) VG / nkv), (npos + 47) / 48));
}
constexpr int PS = HD + 4;   // partial of one (token, head, split): acc[HD] | max | sum | 2 pad (16-byte rows)

template <int N, int TK, int TV>
__device__ __forceinline__ void attn_unit(int nt, const LayerD & l, int pos0, int gg, int sp, int NS) {
    AE_G;
    constexpr int PL = 8, U = N == 1 ? 4 : 2;
    const int nkv = g.n_kv, gq = g.n_head / nkv;
    const int npos = pos0 + nt, per = (npos + NS - 1) / NS;
    const int lane = tid() & 31, w = tid() >> 5, h = gg * gq + w;
    const unsigned kb = kv_row_bytes(TK), vb = kv_row_bytes(TV);
    const float scale = rsqrtf((float) HD);
    const int p0 = sp * per, p1 = min(npos, p0 + per);
    float q[N][PL], acc[N][PL], m[N], ls[N];
#pragma unroll
    for (int n = 0; n < N; ++n) {
        m[n] = -FLT_MAX; ls[n] = 0.f;
#pragma unroll
        for (int i = 0; i < PL; ++i) { q[n][i] = n < nt ? TN(g.qbuf, n)[h * HD + PL * lane + i] * scale : 0.f; acc[n][i] = 0.f; }
    }
    const uint8_t * kbase = l.kc + (size_t) gg * kb, * vbase = l.vc + (size_t) gg * vb;
    const size_t kst = (size_t) nkv * kb, vst = (size_t) nkv * vb;
    // K and V rows of U positions, loaded one group ahead (positions past p1 re-read row p1 - 1 and are masked)
    KVR kr[U], vr[U];
    auto fetch = [&](int p) {
#pragma unroll
        for (int j = 0; j < U; ++j) {
            const int pj = max(0, min(p + j, p1 - 1));
            kr[j] = kv_ld<TK>(kbase + (size_t) pj * kst, lane);
            vr[j] = kv_ld<TV>(vbase + (size_t) pj * vst, lane);
        }
    };
    fetch(p0);
    int dk = 0;
    for (int p = p0; p < p1; p += U) {
        if (dead_every(dk)) break;
        float kv[U][PL], vv[U][PL];
#pragma unroll
        for (int j = 0; j < U; ++j) { kv_dec<TK>(kr[j], lane, kv[j]); kv_dec<TV>(vr[j], lane, vv[j]); }
        fetch(p + U);
        float sc[N][U];
#pragma unroll
        for (int j = 0; j < U; ++j)
#pragma unroll
            for (int n = 0; n < N; ++n) {
                float a = 0.f;
#pragma unroll
                for (int i = 0; i < PL; ++i) a += q[n][i] * kv[j][i];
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
                for (int j = 0; j < U; ++j) a += e[j] * vv[j][i];
                acc[n][i] = a;
            }
            m[n] = mx;
        }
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
__device__ AE_PH void attn_split(int nt, const LayerD & l, int pos0, int la) {
    AE_G;
    const int nkv = g.n_kv;
    const int NS = uni(attn_ns(pos0 + nt, nkv, g.attn_splits));   // nkv * NS <= blocks: one unit per block at most
    const int tk = uni(g.kv_k), tv = uni(g.kv_v);
    const int u = VB;
    if (u >= nkv * NS) return;
    const int gg = u / NS, sp = u % NS;
#define AE_KV2(TK) switch (tv) { \
        case KV_Q8: attn_unit<N, TK, KV_Q8>(nt, l, pos0, gg, sp, NS); break; \
        case KV_Q4: attn_unit<N, TK, KV_Q4>(nt, l, pos0, gg, sp, NS); break; \
        default: attn_unit<N, TK, KV_F16>(nt, l, pos0, gg, sp, NS); break; }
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
// routing of every token (wave n ranks token n's logits: 8 rounds of a wave arg-max, lower index wins ties), then the
// union of the selected experts in id order: s.umask[u] = tokens using expert u, s.uslot[u][n] = its slot in token n's
// top-k; u = s.nu is the shared expert (every token, slot n_used). Every block computes the same thing.
__device__ AE_PH void route(int nt, int il, const LayerD & l) {
    AE_G;
    const int t = tid(), lane = t & 31, w = t >> 5, nu = g.n_used, ne = g.n_expert;
    if (w < nt) {
        const float * lg = TN(g.logits_r, w);
        float v[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = lg[lane * 8 + i];
        int myid = 0; float myv = -FLT_MAX;
        for (int k = 0; k < nu; ++k) {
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
        const float xv = lane < nu ? myv : -FLT_MAX;
        const float mx = dmax<32>(xv), e = lane < nu ? __expf(xv - mx) : 0.f, sum = dsum<32>(e);
        if (lane < nu) { s.ids[w][lane] = myid; s.wts[w][lane] = e / sum; }
        if (lane == 0) s.wts[w][nu] = sigm(lg[ne]);
    }
    if (t < 256) s.mark[t] = 0;
    __syncthreads();
    if (t < nt * nu) {
        const int n = t / nu, k = t % nu, e = s.ids[n][k];
        atomicOr(&s.mark[e], 1 << n);
        if (VB == 0) {
            g.in->ids[n][il * 8 + k] = e;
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
        s.ug[u] = l.gtab[t]; s.uu[u] = l.utab[t] - (size_t) NFF * l.rbe_gu; s.ud[u] = l.dtab[t];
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
    auto rp = [&](int r) { const int u = r >> 10, rr = r & 1023; return (rr < NFF ? s.ug[u] : s.uu[u]) + (size_t) rr * rbe; };
    auto out = [&](int n, int r, float v, int) {
        const int u = r >> 10;
        if (n < nt && ((s.umask[u] >> n) & 1)) TN(g.h, n)[s.uslot[u][n] * 2 * NFF + (r & 1023)] = v;
    };
    const int nr = s.nu * 2 * NFF;
    switch (uni(l.te_gu)) {
        case IQ4_XS: mv8_r<IQ4_XS, 32, N>(nr, E, x, rp, out); break;
        case Q4_K: mv8_r<Q4_K, 32, N>(nr, E, x, rp, out); break;
        case Q5_K: mv8_r<Q5_K, 32, N>(nr, E, x, rp, out); break;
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
// in registers.
template <int TE, int TS, int N>
__device__ AE_PH void down_t(int nt, const LayerD & l) {
    AE_G;
    const int ns = g.n_used + 1;
    constexpr int NB = NFF / 32;
    for (int i = tid(); i < nt * ns * NB; i += NT) {
        const int pr = i / NB, b = i % NB, n = pr / ns, sl = pr % ns;
        const float * hp = TN(g.h, n) + sl * 2 * NFF + 32 * b;
        float v[32];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float4 gv = ((const float4 *) hp)[j], uv = ((const float4 *) (hp + NFF))[j];
            v[4 * j] = silu(gv.x) * uv.x; v[4 * j + 1] = silu(gv.y) * uv.y; v[4 * j + 2] = silu(gv.z) * uv.z; v[4 * j + 3] = silu(gv.w) * uv.w;
        }
        int q[8]; float d, sm;
        quant32(v, q, d, sm);
        int4 * o = (int4 *) (s.xq + pr * NFF + 32 * b);
        o[0] = make_int4(q[0], q[1], q[2], q[3]); o[1] = make_int4(q[4], q[5], q[6], q[7]);
        s.xds[pr * NB + b] = make_float2(d, sm);
    }
    __syncthreads();
    const int c = tid() & 7, rs = tid() >> 3, lane = tid() & 31;
    const int r0 = (int) (VB * E / VG), r1 = (int) ((VB + 1) * E / VG);
    constexpr int R = 2, V = R * N;
    float acc[V];
#pragma unroll
    for (int i = 0; i < V; ++i) acc[i] = 0.f;
    const unsigned rbd = uni(l.rbe_d), rbs = uni(l.sh_down.rb);
    const int nU = s.nu;
    // expert u's rows (weights expanded once), then each of its tokens' inputs, one at a time (few live registers)
    auto expert = [&](auto ty, int u, unsigned rb) {
        using D = D8<decltype(ty)::value>;
        const int um = s.umask[u];
        const uint8_t * base = s.ud[u];
        WC w[R];
#pragma unroll
        for (int k = 0; k < R; ++k) { const int r = r0 + rs + 32 * k; if (r < r1) D::ld(base + (size_t) r * rb, NFF, c, w[k]); }
#pragma unroll
        for (int n = 0; n < N; ++n) {
            if (n >= nt || !((um >> n) & 1)) continue;
            const int sl = s.uslot[u][n], pr = n * ns + sl;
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
    expert(std::integral_constant<int, TS>(), nU, rbs);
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
        case Q6_KR: down_t<TE, Q6_KR, N>(nt, l); break; default: break; }
template <int N>
__device__ __forceinline__ void moe_down(int nt, const LayerD & l) {
    const int te = uni(l.te_d), ts = uni(l.sh_down.type);
    switch (te) {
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
    const int pos0 = g.in->pos;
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
    gsync(target, PH_START, uni(g.L[0].ple) ? nullptr : &g.L[0].hc_attn_di, 128);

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
            gsync(target, PH_PLE, &l.hc_attn_di, 128);
        }
        hc_down<N>(nt, res[cur], res[cur ^ 1], add, inj, l.hc_attn_norm, l.hc_attn_di, g.li_a); cur ^= 1;
        if (il == 0 && pl >= 0)   // the PLE key / value projections (read by layer pl)
            mv8_plain<32, N>(nt, g.L[pl].ple_kv, [&](int n) { return TN(g.ple_in, n); },
                             [&](int n, int r, float v, int) { if (n < nt) TN(g.ple_kv, n)[r] = v; });
        gsync(target, PH_HCD_A, &l.hc_attn_up, 32, 1);
        hc_up<N>(nt, l.hc_attn_up, g.xm);
        gsync(target, PH_HCU_A, uni(l.recr) ? &l.qkvz_ba.m[0] : &l.wqkv.m[0]);
        if (uni(l.recr)) {
            mv_seg<N>(nt, l.qkvz_ba, g.xm, g.big);
            gsync(target, PH_QKVZ);
            gdn(nt, l);
            gsync(target, PH_GDN, &l.ssm_out, 64);
            mv8_plain<64, N>(nt, l.ssm_out, [&](int n) { return TN(g.gdn_o, n); },
                             [&](int n, int r, float v, int) { if (n < nt) TN(g.blk_out, n)[r] = v; });
        } else {
            mv_seg<N>(nt, l.wqkv, g.xm, g.big);
            gsync(target, PH_QKV);
            attn_prep(nt, l, pos0);
            gsync(target, PH_APREP);
            attn_split<N>(nt, l, pos0, la++);
            gsync(target, PH_ASPLIT, &l.wo, 64);
            mv8_plain<64, N>(nt, l.wo, [&](int n) { return TN(g.qbuf, n); },
                             [&](int n, int r, float v, int) { if (n < nt) TN(g.blk_out, n)[r] = v; });
        }
        gsync(target, l.recr ? PH_GDN_OUT : PH_AOUT, &l.hc_ffn_di, 128);
        hc_down<N>(nt, res[cur], res[cur ^ 1], g.blk_out, g.li_a + LO, l.hc_ffn_norm, l.hc_ffn_di, g.li_f); cur ^= 1;
        gsync(target, PH_HCD_F, &l.hc_ffn_up, 32, 1);
        hc_up<N>(nt, l.hc_ffn_up, g.xm);
        gsync(target, PH_HCU_F, &l.router);
        mv8_plain<32, N>(nt, l.router, [&](int n) { return TN(g.xm, n); },
                         [&](int n, int r, float v, int) { if (n < nt) TN(g.logits_r, n)[r] = v; });
        gsync(target, PH_ROUTER);
        stage8([&](int n) { return TN(g.xm, n); }, E, nt);
        route(nt, il, l);
        gate_up<N>(nt, l);
        gsync(target, PH_GATEUP);
        moe_down<N>(nt, l);
        gsync(target, PH_DOWN, il + 1 < g.n_layer ? (uni(g.L[il + 1].ple) ? nullptr : &g.L[il + 1].hc_attn_di) : (want_head ? &g.head_down : nullptr), 128);
        add = g.ffn_out; inj = g.li_f + LO;
    }
    if (!want_head) return;
    hc_down<N>(nt, res[cur], res[cur ^ 1], add, inj, g.head_norm, g.head_down, g.li_a); cur ^= 1;
    gsync(target, PH_HEAD_HCD, &g.head_up, 32, 1);
    hc_up<N>(nt, g.head_up, g.xm);
    gsync(target, PH_HEAD_HCU, &g.output);
    stage8([&](int n) { return TN(g.xm, n); }, E, nt);
    output<N>(nt);
    gsync(target, PH_OUTPUT);
    if (bid() == 0 && tid() < nt) {
        const unsigned long long k = *TN(g.amax, (int) tid());
        g.in->tok[tid()] = (int) (0xffffffffu - (unsigned) (k & 0xffffffffull));
    }
}

__global__ __launch_bounds__(NT, AE_WPE) void decode(int want_head) {
    AE_G;
    if (tid() == 0) { s.tp_n = 0; s.t_dead = wall_clock64() + g.deadline; s.tt = 0; }
    __syncthreads();
    const int nt = uni(g.in->nt);
    if (nt == 1) run<1>(1, want_head);
    else run<TMAX>(nt, want_head);
}

void launch_decode(hipStream_t st, const Glob & gh, int nblocks) {
    static Glob last; static bool have = false;
    Glob t = gh; t.want_head = 0;   // passed as the kernel argument
    if (!have || memcmp(&last, &t, sizeof(Glob)) != 0) {
        last = t; have = true;
        (void) hipMemcpyToSymbolAsync(HIP_SYMBOL(gk), &last, sizeof(Glob), 0, hipMemcpyHostToDevice, st);
    }
    (void) hipMemsetAsync(gh.bar, 0, sizeof(unsigned), st);
    decode<<<nblocks, NT, 0, st>>>(gh.want_head);
}

int max_blocks_per_cu() {
    int n = 0;
    if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&n, decode, NT, 0) != hipSuccess) return 1;
    return n;
}

}  // namespace mk
