// AMPERE decode megakernel for Qwen4-35B-A3B (gfx1200, wave32).
// All blocks are co-resident and walk the same phase sequence; a phase splits its work over the blocks
// and ends in a grid barrier. Matvec threads keep one 64-element input chunk in registers; inputs that
// need a cheap transform (hc combine + RMSNorm, gated norm, attention merge) are built while loading.
#include "mega.hpp"
#include <cstring>
#include "quant.hpp"

#ifndef AE_SHFIRST
#define AE_SHFIRST 0
#endif
#ifndef AE_SPF
#define AE_SPF 0   // s_prefetch_data showed no effect on gfx1200 (scalar cache only?)
#endif
#ifndef AE_SLEEP
#define AE_SLEEP 8   // barrier poll interval (s_sleep units of 64 clocks): 1 congested the L2 channel of the counter (75 vs 81 t/s)
#endif

namespace mk {

__constant__ Glob g;   // the model and the scratch buffers: read with scalar loads from every phase

using namespace k;

constexpr int NT = 256;
constexpr int E = 2048;   // n_embd
constexpr int HC = 4;     // hyper-connection streams
constexpr int HD = 256;   // attention head dim
constexpr int DK = 128;   // delta-net head dim
constexpr int NFF = 512;  // expert ffn
constexpr int LO = 256;   // hc low rank

constexpr int PCAP = 1024;   // deferred-reduction partials
struct Smem {
    float red[64];
    float sc[HC], inv[HC], gate[HC], ig[HC];
    int ids[16]; float wts[16];
    const uint8_t * gb[8], * ub[8];
    float lg[NT] __attribute__((aligned(16)));   // router logits (topk)
    float cv[8 * (NT / 32)]; int ci[8 * (NT / 32)];   // per-wave top-8 candidates
    unsigned long long tps[12]; int tp_ph, tp_n;   // AE_TRACE in-phase stamps   // the routed experts' gate / up bases (resolved once per phase)
    float sm[8], sl[8];
    int last;
    int tt;              // the token this pass of a phase works on (multi-token launches)
    unsigned long long t_dead;   // wall clock after which this launch is abandoned (desktop safety)
    int vb, vg;          // this block's rank among the blocks working on token tt, and their number
    float xs[9 * NFF];   // the phase's input vector, staged once per block (instead of every thread reading it from L2)
    union {
        float sacc[8][HD];
        struct { float part[PCAP]; int prow[PCAP]; } mv;
        struct { float q[DK], k[DK], v[DK], o[DK]; float beta, decay, qn, kn; } gd;
        float dn[64 * 9];
    };
};

__shared__ Smem s;   // file scope: every phase addresses it with LDS instructions (a reference parameter would make them flat)

// token s.tt's copy of a per-token scratch buffer
template <class P> __device__ __forceinline__ P tbp(P p) {
    return reinterpret_cast<P>(reinterpret_cast<uintptr_t>(p) + (uintptr_t) s.tt * (uintptr_t) g.tsb);
}
#define TB(p) tbp(p)
// a launch past its deadline: long loops stop (only loops without a block barrier inside, so stopping per wave is safe)
// and the host reports an error. A hung persistent kernel cannot be killed and takes the desktop GPU down with it.
// the clock read is a message to the shader processor (slow): hot loops check it only every 64th pass (dead_every)
__device__ __forceinline__ bool dead() {
    if (wall_clock64() <= s.t_dead) return false;
    __hip_atomic_store(&g.in->err, 2, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    return true;
}

__device__ __forceinline__ bool dead_every(int & n) { return ((++n) & 63) == 0 && dead(); }
// phases split their work over the blocks given to the current token (all of them, or a share when tokens run side by side)
#define VG ((unsigned) s.vg)
#define VB ((unsigned) s.vb)

// values every lane agrees on (types, row counts, flags read from memory): keep them in scalar registers, so loops and
// switches that contain barriers are not compiled as divergent code (that deadlocks the block)
__device__ __forceinline__ int uni(int v) { return __builtin_amdgcn_readfirstlane(v); }

// ---------------------------------------------------------------- grid barrier
enum Ph { PH_START, PH_PLE, PH_HCD_A, PH_HCU_A, PH_QKVZ, PH_GDN, PH_GDN_OUT, PH_QKV, PH_APREP, PH_ASPLIT, PH_AOUT,
          PH_HCD_F, PH_HCU_F, PH_ROUTER, PH_GATEUP, PH_DOWN, PH_HEAD_HCD, PH_HEAD_HCU, PH_OUTPUT, PH_N };
// AE_TRACE: in-phase timestamps of block 1 (accumulated over the layers), slots [ph][12]
// (kept in LDS, added to g.trace by the next barrier: a global read-modify-write per stamp would distort the intervals)
#define TPI(ph) const bool tp_ = g.trace && blockIdx.x == 1 && threadIdx.x == 0; \
    if (tp_) { s.tp_ph = (ph); s.tp_n = 1; s.tps[0] = wall_clock64(); }
#define TP(dep) do { if (tp_ && s.tp_n < 12) s.tps[s.tp_n++] = (unsigned long long) ((dep) != 12345.f) * wall_clock64(); } while (0)

// L2 prefetch of this block's first rows of the next phase's matrix, issued while the barrier spins (waves 1..7)
__device__ __forceinline__ unsigned pf_range(const uint8_t * p, unsigned bytes) {
#if AE_SPF
    // gfx12 s_prefetch_data: no destination register, nothing waits on it; each wave covers 4 KiB pieces
    const int w = (threadIdx.x >> 5) - 1;   // waves 1..7
    for (unsigned o = uni(w) * 4096u; o < bytes; o += 7 * 4096u) __builtin_amdgcn_s_prefetch_data(p + o, 31);
    return 0;
#else
    unsigned a = 0;
    for (unsigned o = (threadIdx.x - 32) * 128; o < bytes; o += (NT - 32) * 128) a += *(const unsigned *) (p + o);
    return a;
#endif
}
__device__ __forceinline__ unsigned pf_mat(const MatD * m, int C, int hcup) {
    const int rows = uni(m->rows); const unsigned rb = uni(m->rb); const int G = gridDim.x, b = blockIdx.x;
    const uint8_t * d = m->d;
    unsigned a = 0;
    if (hcup) {   // hc_up: block b handles d in [64b, 64b+64) of every stream
        if (b < E / 64) for (int st = 0; st < HC; ++st) a += pf_range(d + (size_t) (st * E + b * 64) * rb, 64 * rb);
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
    target += gridDim.x;
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    unsigned pfa = 0;
    if (g.prefetch && pm && threadIdx.x >= 32) pfa = pf_mat(pm, C, hcup);
    if (g.trace && blockIdx.x == 1 && threadIdx.x == 0 && s.tp_n > 0) {
        unsigned long long * d = g.trace + 4096 + 2047 * 256 + s.tp_ph * 12;
        for (int k = 0; k < s.tp_n; ++k) d[k] += s.tps[k];
        s.tp_n = 0;
    }
    if (threadIdx.x == 0) {
        if (blockIdx.x < 256) __hip_atomic_store(&g.in->prog[blockIdx.x], (int) (target / gridDim.x), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        if (g.trace && blockIdx.x < 256) g.trace[4096 + (target / gridDim.x) * 256 + blockIdx.x] = wall_clock64();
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
    if (g.trace && blockIdx.x == 0 && threadIdx.x == 0) {
        const unsigned long long t = wall_clock64();
        const unsigned i = target / gridDim.x;
        g.trace[2 * i] = ph; g.trace[2 * i + 1] = t;
    }
}

// ---------------------------------------------------------------- block reductions
__device__ __forceinline__ float bsum(float v) {
    v = wsum<32>(v);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) s.red[w] = v;
    __syncthreads();
    float t = l < (NT >> 5) ? s.red[l] : 0.f;
    return wsum<32>(t);
}
// 4 sums at once
__device__ __forceinline__ void bsum4(float * v) {
    for (int i = 0; i < 4; ++i) v[i] = wsum<32>(v[i]);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) for (int i = 0; i < 4; ++i) s.red[i * 8 + w] = v[i];
    __syncthreads();
    for (int i = 0; i < 4; ++i) { float t = l < 8 ? s.red[i * 8 + l] : 0.f; v[i] = wsum<32>(t); }
}

// ---------------------------------------------------------------- generic matvec phase
template <int C> __device__ __forceinline__ float gsum(float v) {
    if constexpr (C <= 32) {
        return wsum<C>(v);
    } else {
        v = wsum<32>(v);
        const int w = threadIdx.x >> 5;
        __syncthreads();
        if ((threadIdx.x & 31) == 0) s.red[w] = v;
        __syncthreads();
        float r = 0.f;
        if ((threadIdx.x % C) == 0) {
#pragma unroll
            for (int i = 0; i < C / 32; ++i) r += s.red[w + i];
        }
        return r;
    }
}

// one matvec phase: rows split over the blocks; R independent rows per thread per pass (memory-level parallelism);
// C >= 64 (K >= 4096) reduces through LDS once per batch of rows instead of once per row
template <int T, int C, int R, class XL, class RP, class OUT>
__device__ __forceinline__ void mv_t(int nrows, XL && xl, RP && rowp, OUT && out) {
    constexpr int RPI = NT / C, RW = R * RPI;
    nrows = uni(nrows);
    const int c = threadIdx.x % C, g = threadIdx.x / C;
    const int nit = (nrows + RW - 1) / RW;
    if ((int) VB >= nit) return;   // block-uniform
    float xr[64];
    xl(c, xr);
    float xs0 = 0.f, xs1 = 0.f;
#pragma unroll
    for (int i = 0; i < 32; ++i) { xs0 += xr[i]; xs1 += xr[32 + i]; }
    if constexpr (C <= 32) {
        int dk = 0;
        for (int it = VB; it < nit; it += VG) {
            if (dead_every(dk)) break;
            float v[R];
#pragma unroll
            for (int k = 0; k < R; ++k) {
                const int r = it * RW + k * RPI + g;
                v[k] = r < nrows ? Dot<T>::f(rowp(r), c, xr, xs0, xs1) : 0.f;
            }
#pragma unroll
            for (int k = 0; k < R; ++k) {
                const int r = it * RW + k * RPI + g;
                v[k] = wsum<C>(v[k]);
                if (c == 0 && r < nrows) out(r, v[k]);
            }
        }
    } else {
        constexpr int W = C / 32, CAP = PCAP / W;
        const int wg = (threadIdx.x % C) >> 5;
        int nl = 0;
        auto flush = [&]() {
            __syncthreads();
            for (int i = threadIdx.x; i < nl; i += NT) {
                float a = 0.f;
#pragma unroll
                for (int w = 0; w < W; ++w) a += s.mv.part[i * W + w];
                if (s.mv.prow[i] >= 0) out(s.mv.prow[i], a);
            }
            __syncthreads();
            nl = 0;
        };
        for (int it = VB; it < nit; it += VG) {
            if (nl + RW > CAP) flush();
            float v[R];
#pragma unroll
            for (int k = 0; k < R; ++k) {
                const int r = it * RW + k * RPI + g;
                v[k] = r < nrows ? Dot<T>::f(rowp(r), c, xr, xs0, xs1) : 0.f;
            }
#pragma unroll
            for (int k = 0; k < R; ++k) {
                const int r = it * RW + k * RPI + g, lr = nl + k * RPI + g;
                v[k] = wsum<32>(v[k]);
                if ((threadIdx.x & 31) == 0) s.mv.part[lr * W + wg] = v[k];
                if (c == 0) s.mv.prow[lr] = r < nrows ? r : -1;
            }
            nl += RW;
        }
        flush();
    }
}

template <int T, int C, class XL, class RP, class OUT>
__device__ __forceinline__ void mv_r(int nrows, XL && xl, RP && rowp, OUT && out) {
    constexpr int RPI = NT / C;
    nrows = uni(nrows);
    const int per_block = nrows / (int) VG;
#ifdef AE_R4
    if (per_block >= 4 * RPI) mv_t<T, C, 4>(nrows, xl, rowp, out); else
#endif
    if (per_block >= 2 * RPI) mv_t<T, C, 2>(nrows, xl, rowp, out);
    else mv_t<T, C, 1>(nrows, xl, rowp, out);
}

template <int C, class XL, class OUT>
__device__ __forceinline__ void mv(const MatD & m, int nrows, XL && xl, OUT && out) {
    auto rp = [&](int r) { return m.d + (size_t) r * m.rb; };
    switch (uni(m.type)) {
        case Q4_K:   mv_r<Q4_K, C>(nrows, xl, rp, out); break;
        case Q5_K:   mv_r<Q5_K, C>(nrows, xl, rp, out); break;
        case Q6_K:   mv_r<Q6_K, C>(nrows, xl, rp, out); break;
        case IQ4_XS: mv_r<IQ4_XS, C>(nrows, xl, rp, out); break;
        case Q8_0:   mv_r<Q8_0, C>(nrows, xl, rp, out); break;
        case BF16:   mv_r<BF16, C>(nrows, xl, rp, out); break;
        case F32:    mv_r<F32, C>(nrows, xl, rp, out); break;
        default: break;
    }
}

__device__ __forceinline__ void ld64(const float * p, float * xr) {
    const float4 * q = (const float4 *) p;
#pragma unroll
    for (int i = 0; i < 16; ++i) { const float4 v = q[i]; xr[4 * i] = v.x; xr[4 * i + 1] = v.y; xr[4 * i + 2] = v.z; xr[4 * i + 3] = v.w; }
}

__device__ __forceinline__ void stage(const float * x, int n) {   // n % 4 == 0, n <= 9 * NFF
    for (int i = threadIdx.x; i < n / 4; i += NT) ((float4 *) s.xs)[i] = ((const float4 *) x)[i];
    __syncthreads();
}
__device__ __forceinline__ void lds64(const float * p, float * xr) {
    const float4 * q = (const float4 *) p;
#pragma unroll
    for (int i = 0; i < 16; ++i) { const float4 v = q[i]; xr[4 * i] = v.x; xr[4 * i + 1] = v.y; xr[4 * i + 2] = v.z; xr[4 * i + 3] = v.w; }
}
#define XS_LOADER [&](int c, float * xr) { lds64(s.xs + 64 * c, xr); }

// ---------------------------------------------------------------- hc mixer, part 1
// res_out = res_in + add * 2*sigmoid(inj) (per stream), xn = rmsnorm(res_out[s]) * wn; li = W_di . xn / HC
__device__ __attribute__((noinline)) void hc_down(const float * rin, float * rout, const float * add, const float * inj, const float * wn,
                        const MatD & wdi, float * li) {
    // thread t owns chunk c = t % 128 (64 values, stream c / 32: one stream per wave) for the stats and for the matvec
    const int c = threadIdx.x % 128, st = c / 32, lane = threadIdx.x & 31;
    const float sc = add ? 2.0f * sigm(inj[st]) : 0.f;
    float xr[64];
    ld64(rin + 64 * c, xr);
    if (add) {
        const float4 * a4 = (const float4 *) (add + (64 * c) % E);
#pragma unroll
        for (int i = 0; i < 16; ++i) { const float4 a = a4[i]; xr[4 * i] += a.x * sc; xr[4 * i + 1] += a.y * sc; xr[4 * i + 2] += a.z * sc; xr[4 * i + 3] += a.w * sc; }
    }
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 64; ++i) ss += xr[i] * xr[i];
    ss = wsum<32>(ss);
    if (lane == 0 && threadIdx.x < 128) s.red[st] = ss;
    // this block's chunks of the new residual
    const bool mine = threadIdx.x < 128 && c % (int) VG == (int) VB;
    if (mine) {
        float4 * r4 = (float4 *) (rout + 64 * c);
#pragma unroll
        for (int i = 0; i < 16; ++i) r4[i] = make_float4(xr[4 * i], xr[4 * i + 1], xr[4 * i + 2], xr[4 * i + 3]);
    }
    __syncthreads();
    const float inv = rsqrtf(s.red[st] / E + g.eps);
    {
        const float4 * w4 = (const float4 *) (wn + 64 * c);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float4 w = w4[i];
            xr[4 * i] *= inv * w.x; xr[4 * i + 1] *= inv * w.y; xr[4 * i + 2] *= inv * w.z; xr[4 * i + 3] *= inv * w.w;
        }
    }
    if (mine) {
        float4 * x4 = (float4 *) (TB(g.xn) + 64 * c);
#pragma unroll
        for (int i = 0; i < 16; ++i) x4[i] = make_float4(xr[4 * i], xr[4 * i + 1], xr[4 * i + 2], xr[4 * i + 3]);
    }
    const float scale = 1.0f / HC;
    mv<128>(wdi, wdi.rows,
        [&](int, float * x) {
#pragma unroll
            for (int i = 0; i < 64; ++i) x[i] = xr[i];
        },
        [&](int r, float v) { v *= scale; li[r] = v; if (r < LO) TB(g.li_s)[r] = silu(v); });
}

// ---------------------------------------------------------------- hc mixer, part 2
// gate = W_up . silu(li[0..LO)), xm[d] = 1/HC sum_s xn[s][d] * sigmoid(gate[s*E+d]); 16 threads per d (4 streams x 4 chunks)
template <int T>
__device__ void hc_up_t(const MatD & wup, const float * li, float * xm) {
    constexpr int R = 4, DPI = NT / 16;   // 16 threads per d (4 streams x 4 chunks), R d per thread
    const int c = threadIdx.x & 3, st = (threadIdx.x >> 2) & 3, dl = threadIdx.x >> 4;
    const int nit = E / (DPI * R);
    if ((int) VB >= nit) return;
    TPI(PH_HCU_A);
    float xr[64];
    ld64(TB(g.li_s) + 64 * c, xr);   // silu(li[0..LO)), from hc_down
    TP(xr[0]);
    float xs0 = 0.f, xs1 = 0.f;
#pragma unroll
    for (int i = 0; i < 32; ++i) { xs0 += xr[i]; xs1 += xr[32 + i]; }
    TP(xs0);
    int dk = 0;
    for (int it = VB; it < nit; it += VG) {
        if (dead_every(dk)) break;
        float v[R];
#pragma unroll
        for (int k = 0; k < R; ++k) {
            const int d = (it * R + k) * DPI + dl;
            v[k] = Dot<T>::f(wup.d + (size_t) (st * E + d) * wup.rb, c, xr, xs0, xs1);
        }
        TP(v[0] + v[3]);
#pragma unroll
        for (int k = 0; k < R; ++k) {
            const int d = (it * R + k) * DPI + dl;
            const float vv = wsum<4>(v[k]);
            float m = TB(g.xn)[st * E + d] * sigm(vv);
            m += __shfl_xor(m, 4, 32); m += __shfl_xor(m, 8, 32);
            if ((threadIdx.x & 15) == 0) xm[d] = m * (1.0f / HC);
            TP(m);
        }
    }
}
__device__ __attribute__((noinline)) void hc_up(const MatD & wup, const float * li, float * xm) {
    switch (uni(wup.type)) {
        case Q4_K: hc_up_t<Q4_K>(wup, li, xm); break;
        case Q5_K: hc_up_t<Q5_K>(wup, li, xm); break;
        case Q6_K: hc_up_t<Q6_K>(wup, li, xm); break;
        case IQ4_XS: hc_up_t<IQ4_XS>(wup, li, xm); break;
        case Q8_0: hc_up_t<Q8_0>(wup, li, xm); break;
        default: break;
    }
}

// ---------------------------------------------------------------- gated delta net
// token tk of the launch: the conv window is [slot window (3), inputs of tokens 0..tk] (earlier tokens' inputs come from
// their own scratch, so no block reads a window another block is writing); window and state after tk go to slot s0+tk+1
__device__ __attribute__((noinline)) void gdn(const LayerD & l) {
    const int nch = 2 * g.nk * DK + g.nv * DK;
    const int s0 = uni(g.in->slot), tk = uni(s.tt);
    const float * cs = l.conv_state + (size_t) s0 * 3 * nch;
    float * cn = l.conv_state + (size_t) ((s0 + tk + 1) % NSL) * 3 * nch;
    const size_t ssz = (size_t) g.nv * DK * DK;
    const float * stin = l.state + (size_t) ((s0 + tk) % NSL) * ssz;
    float * stout = l.state + (size_t) ((s0 + tk + 1) % NSL) * ssz;
    auto xin = [&](int idx, int ch) -> float {   // idx 0..2: the slot window, 3 + j: token j's input
        return idx < 3 ? cs[(size_t) idx * nch + ch]
                       : ((const float *) ((uintptr_t) g.big + (uintptr_t) (idx - 3) * (uintptr_t) g.tsb))[ch];
    };
    const float * ba = TB(g.big) + nch + g.nv * DK;
    const int t = threadIdx.x, lane = t & 31, w = t >> 5;
    const int CS = 1;   // one block per head: the gated norm needs the whole head
    const int ncol = DK / CS;
    for (int u = VB; u < g.nv * CS; u += VG) {
        const int h = u / CS, part = u % CS, kh = h % g.nk, j0 = part * ncol;
        auto conv1 = [&](int ch, bool shift) {
            const float4 ww = *(const float4 *) (l.conv_w + 4 * ch);
            const float w0 = xin(tk, ch), w1 = xin(tk + 1, ch), w2 = xin(tk + 2, ch), xv = xin(tk + 3, ch);
            if (shift) { cn[ch] = w1; cn[nch + ch] = w2; cn[2 * nch + ch] = xv; }
            return silu(ww.x * w0 + ww.y * w1 + ww.z * w2 + ww.w * xv);
        };
        const bool own_qk = h < g.nk && part == 0;   // each q/k channel is shifted by exactly one block
        float qq = 0.f, kq = 0.f;
        if (t < DK) { const float v = conv1(kh * DK + t, own_qk); s.gd.q[t] = v; qq = v * v; }
        else        { const float v = conv1(g.nk * DK + kh * DK + t - DK, own_qk); s.gd.k[t - DK] = v; kq = v * v; }
        if (t < ncol) s.gd.v[t] = conv1(2 * g.nk * DK + h * DK + j0 + t, true);
        qq = bsum(qq); kq = bsum(kq);
        if (t == 0) {
            s.gd.qn = rsqrtf(qq + g.eps); s.gd.kn = rsqrtf(kq + g.eps);
            s.gd.beta = sigm(ba[h]);
            float a = ba[g.nv + h] + l.dt[h];
            a = a > 20.0f ? a : log1pf(__expf(a));
            s.gd.decay = __expf(a * l.ssm_a[h]);
        }
        __syncthreads();
        const float kn = s.gd.kn, qn = s.gd.qn, beta = s.gd.beta, decay = s.gd.decay;
        const float4 q4 = ((const float4 *) s.gd.q)[lane], k4 = ((const float4 *) s.gd.k)[lane];
        const int per_w = ncol / 8;   // columns per wave
        const float4 * base = (const float4 *) (stin + (size_t) h * DK * DK) + lane;
        float4 * obase = (float4 *) (stout + (size_t) h * DK * DK) + lane;
        for (int jj = 0; jj < per_w; jj += 4) {
            float4 st[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) st[k] = base[(size_t) (j0 + w * per_w + jj + k) * (DK / 4)];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int j = j0 + w * per_w + jj + k;
                float4 sv = st[k];
                sv.x *= decay; sv.y *= decay; sv.z *= decay; sv.w *= decay;
                const float sk = wsum<32>(sv.x * k4.x + sv.y * k4.y + sv.z * k4.z + sv.w * k4.w) * kn;
                const float dl = (s.gd.v[j - j0] - sk) * beta * kn;
                sv.x += k4.x * dl; sv.y += k4.y * dl; sv.z += k4.z * dl; sv.w += k4.w * dl;
                const float o = wsum<32>(sv.x * q4.x + sv.y * q4.y + sv.z * q4.z + sv.w * q4.w) * qn;
                obase[(size_t) j * (DK / 4)] = sv;
                if (lane == 0) s.gd.o[j] = o * rsqrtf((float) DK);
            }
        }
        // gated RMSNorm of the head: rmsnorm(o) * w * sigmoid(z)
        __syncthreads();
        const float ov = t < DK ? s.gd.o[t] : 0.f;
        const float inv = rsqrtf(bsum(ov * ov) / DK + g.eps);
        if (t < DK) TB(g.gdn_o)[h * DK + t] = ov * inv * l.ssm_norm[t] * sigm(TB(g.big)[nch + h * DK + t]);
        __syncthreads();
    }
}

// ssm_out . (gated-normed delta-net output, see gdn)
__device__ __attribute__((noinline)) void gdn_out(const LayerD & l) {
    stage(TB(g.gdn_o), l.ssm_out.K);
    mv<64>(l.ssm_out, l.ssm_out.rows, XS_LOADER, [&](int r, float v) { TB(g.blk_out)[r] = v; });
}

// ---------------------------------------------------------------- attention
// q -> qbuf (normed, roped), k, v -> cache at pos; one block per q head / kv head / v head
__device__ __attribute__((noinline)) void attn_prep(const LayerD & l, int pos) {
    const int t = threadIdx.x;
    const int nh = g.n_head, nkv = g.n_kv;
    for (int b = VB; b < nh + 2 * nkv; b += VG) {
        if (b >= nh + nkv) {
            const int gg = b - nh - nkv;
            l.vc[((size_t) pos * nkv + gg) * HD + t] = __float2half(TB(g.big)[nh * 2 * HD + nkv * HD + gg * HD + t]);
            continue;
        }
        const bool isq = b < nh;
        float v = isq ? TB(g.big)[b * 2 * HD + t] : TB(g.big)[nh * 2 * HD + (b - nh) * HD + t];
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
        if (isq) TB(g.qbuf)[b * HD + t] = v;
        else l.kc[((size_t) pos * nkv + (b - nh)) * HD + t] = __float2half(v);
    }
}

// split-k attention; partials [nh][NS][2 + HD]
__device__ __attribute__((noinline)) void attn_split(const LayerD & l, int pos) {
    constexpr int PL = HD / 32;
    const int nh = g.n_head, nkv = g.n_kv, NS = max(1, min(g.attn_splits, (int) VG / nh));   // ~one unit per block
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int nkvp = pos + 1, per = (nkvp + NS - 1) / NS;
    const float scale = rsqrtf((float) HD);
    for (int u = VB; u < nh * NS; u += VG) {
        const int h = u / NS, sp = u % NS, gq = h / (nh / nkv);
        const int p0 = sp * per, p1 = min(nkvp, p0 + per);
        float qr[PL];
#pragma unroll
        for (int i = 0; i < PL; ++i) qr[i] = TB(g.qbuf)[h * HD + lane * PL + i] * scale;
        float m = -FLT_MAX, lsum = 0.f, acc[PL];
#pragma unroll
        for (int i = 0; i < PL; ++i) acc[i] = 0.f;
        for (int p = p0 + w; p < p1; p += 8) {
            if (((p - p0) & 255) == 0 && dead()) break;
            const uint4 kr = *(const uint4 *) (l.kc + ((size_t) p * nkv + gq) * HD + lane * PL);
            const __half * kh = (const __half *) &kr;
            float sc = 0.f;
#pragma unroll
            for (int i = 0; i < PL; ++i) sc += qr[i] * __half2float(kh[i]);
            sc = wsum<32>(sc);
            const float mn = fmaxf(m, sc), c0 = __expf(m - mn), e = __expf(sc - mn);
            lsum = lsum * c0 + e;
            const uint4 vr = *(const uint4 *) (l.vc + ((size_t) p * nkv + gq) * HD + lane * PL);
            const __half * vh = (const __half *) &vr;
#pragma unroll
            for (int i = 0; i < PL; ++i) acc[i] = acc[i] * c0 + e * __half2float(vh[i]);
            m = mn;
        }
        __syncthreads();
        if (lane == 0) { s.sm[w] = m; s.sl[w] = lsum; }
#pragma unroll
        for (int i = 0; i < PL; ++i) s.sacc[w][lane * PL + i] = acc[i];
        __syncthreads();
        float M = -FLT_MAX;
        for (int i = 0; i < 8; ++i) M = fmaxf(M, s.sm[i]);
        float * o = TB(g.part) + ((size_t) h * NS + sp) * (HD + 2);
        for (int d = threadIdx.x; d < HD; d += NT) {
            float a = 0.f;
            for (int i = 0; i < 8; ++i) if (s.sl[i] > 0.f) a += __expf(s.sm[i] - M) * s.sacc[i][d];
            o[2 + d] = a;
        }
        if (threadIdx.x == 0) {
            float L = 0.f;
            for (int i = 0; i < 8; ++i) if (s.sl[i] > 0.f) L += __expf(s.sm[i] - M) * s.sl[i];
            o[0] = M; o[1] = L;
        }
        // the last split of this head to finish merges all of them (no extra grid barrier)
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        __syncthreads();
        if (threadIdx.x == 0) s.last = atomicAdd(&TB(g.attn_cnt)[h], 1) == NS - 1;
        __syncthreads();
        if (s.last) {
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
            const float * p = TB(g.part) + (size_t) h * NS * (HD + 2);
            for (int d = threadIdx.x; d < HD; d += NT) {
                float Mx = -FLT_MAX;
                for (int sp = 0; sp < NS; ++sp) if (p[sp * (HD + 2) + 1] > 0.f) Mx = fmaxf(Mx, p[sp * (HD + 2)]);
                float L = 0.f, a = 0.f;
                for (int sp = 0; sp < NS; ++sp) {
                    const float * ps = p + sp * (HD + 2);
                    if (ps[1] > 0.f) { const float cc = __expf(ps[0] - Mx); L += cc * ps[1]; a += cc * ps[2 + d]; }
                }
                TB(g.qbuf)[h * HD + d] = a / L * sigm(TB(g.big)[h * 2 * HD + HD + d]);
            }
            if (threadIdx.x == 0) TB(g.attn_cnt)[h] = 0;
        }
    }
}

// wo . (merged attention * sigmoid(gate), see attn_split)
__device__ __attribute__((noinline)) void attn_out(const LayerD & l) {
    stage(TB(g.qbuf), l.wo.K);
    mv<64>(l.wo, l.wo.rows, XS_LOADER, [&](int r, float v) { TB(g.blk_out)[r] = v; });
}

// ---------------------------------------------------------------- MoE
// softmax top-k on wave 0 -> s.ids / s.wts (normalised), s.wts[k] = sigmoid(shared gate)
// router top-k: every thread ranks one logit against all (lower index wins ties, as a sequential arg-max would); the
// renormalised top-k softmax only needs the k selected logits. Also stages xm for gate_up (independent loads, overlapped).
__device__ __attribute__((noinline)) void topk(unsigned * counts, int il) {
    TPI(PH_GATEUP);
    const int t = threadIdx.x, ne = g.n_expert, nu = g.n_used;
    const float v = t < ne ? TB(g.logits_r)[t] : -FLT_MAX;
    TP(v);
    for (int i = t; i < E / 4; i += NT) ((float4 *) s.xs)[i] = ((const float4 *) TB(g.xm))[i];
    s.lg[t] = v;
    __syncthreads();
    TP(s.lg[5]);
    // 1) every wave sorts its 32 logits (bitonic, best first: larger value, then lower index)
    const int lane = t & 31, w = t >> 5;
    float bv = v; int bi = t;
#pragma unroll 1
    for (int k = 2; k <= 32; k <<= 1) {
#pragma unroll 1
        for (int j = k >> 1; j > 0; j >>= 1) {
            const float ov = __shfl_xor(bv, j, 32); const int oi = __shfl_xor(bi, j, 32);
            const bool ob = ov > bv || (ov == bv && oi < bi);
            const bool keep_best = ((lane & j) == 0) == ((lane & k) == 0 || k == 32);
            if (keep_best ? ob : !ob) { bv = ov; bi = oi; }
        }
    }
    TP(bv);
    if (lane < 8) { s.cv[w * 8 + lane] = bv; s.ci[w * 8 + lane] = bi; }
    __syncthreads();
    TP(s.cv[3]);
    // 2) wave 0 ranks the 8 waves' top-8 candidates
    if (w == 0) {
        const int nc = 8 * (NT / 32);
        for (int c0 = lane; c0 < nc; c0 += 32) {
            const float cv = s.cv[c0]; const int ci = s.ci[c0];
            int rank = 0;
#pragma unroll 8
            for (int j = 0; j < nc; ++j) { const float o = s.cv[j]; rank += (o > cv) | ((o == cv) & (s.ci[j] < ci)); }
            if (rank < nu) { s.ids[rank] = ci; s.wts[rank] = cv; }
        }
    }
    __syncthreads();
    TP(s.wts[0]);
    if (t < 32) {
        const float x = t < nu ? s.wts[t] : -FLT_MAX;
        const float m = wmax(x), e = t < nu ? __expf(x - m) : 0.f, sum = wsum<32>(e);
        if (t < nu) s.wts[t] = e / sum;
        if (t == 0) s.wts[nu] = sigm(TB(g.logits_r)[ne]);
    }
    __syncthreads();
    if (VB == 0 && t < nu) {
        TB(g.moe_ids)[t] = s.ids[t];
        g.in->ids[s.tt][il * 8 + t] = s.ids[t];
        if (counts) counts[s.ids[t]]++;
    }
    if (VB == 0 && t <= nu) TB(g.moe_w)[t] = s.wts[t];
    TP(s.wts[1]);
}

// gu[slot][0..NFF) = gate rows, gu[slot][NFF..2NFF) = up rows (raw); the shared expert is slot n_used
template <int TE>
__device__ void gate_up_routed(const LayerD & l) {
    const int nr = g.n_used * 2 * NFF;
    mv_r<TE, 32>(nr, XS_LOADER,
        [&](int r) {
            const int slot = r / (2 * NFF), rr = r % (2 * NFF);
            return (rr < NFF ? s.gb[slot] : s.ub[slot]) + (size_t) rr * l.rbe_gu;
        },
        [&](int r, float v) { TB(g.h)[r] = v; });
}
template <int TS>
__device__ void gate_up_shared(const LayerD & l) {
    const int nr = g.n_used * 2 * NFF;
    mv_r<TS, 32>(2 * NFF, XS_LOADER,
        [&](int r) { return r < NFF ? l.sh_gate.d + (size_t) r * l.sh_gate.rb : l.sh_up.d + (size_t) (r - NFF) * l.sh_up.rb; },
        [&](int r, float v) { TB(g.h)[nr + r] = v; });
}

#ifndef AE_DR
#define AE_DR 4
#endif
constexpr int DR = AE_DR;   // rows per thread per pass in down
// out[r] = sum_slot w[slot] * down_slot[r] . (silu(gate) * up)[slot]; thread = (slot, chunk), 72 threads per row, 3 rows per pass
template <int TE, int TS>
__device__ void down_t(const LayerD & l) {
    constexpr int C = NFF / 64;                 // 8 chunks
    const int ns = g.n_used + 1, per_row = ns * C, rows_pp = NT / per_row;
    const int t = threadIdx.x, rs = t / per_row, slot = (t % per_row) / C, c = t % C;
    const bool act = rs < rows_pp;
    const int RB = min(64, (E + (int) VG - 1) / (int) VG);   // rows per block-unit (balanced over the grid)
    const int nunits = (E + RB - 1) / RB;
    if ((int) VB >= nunits) return;
    TPI(PH_DOWN);
    float xr[64], xs0 = 0.f, xs1 = 0.f, w = 0.f;
    const uint8_t * base = nullptr; unsigned rb = 0; bool sh = false;
    for (int i = t; i < ns * NFF / 4; i += NT) {
        const int sl = (4 * i) / NFF, j = (4 * i) % NFF;
        const float4 gv = *(const float4 *) (TB(g.h) + sl * 2 * NFF + j), uv = *(const float4 *) (TB(g.h) + sl * 2 * NFF + NFF + j);
        ((float4 *) s.xs)[i] = make_float4(silu(gv.x) * uv.x, silu(gv.y) * uv.y, silu(gv.z) * uv.z, silu(gv.w) * uv.w);
    }
    __syncthreads();
    if (act) {
        lds64(s.xs + slot * NFF + 64 * c, xr);
#pragma unroll
        for (int i = 0; i < 32; ++i) { xs0 += xr[i]; xs1 += xr[32 + i]; }
        w = TB(g.moe_w)[slot];
        sh = slot == g.n_used;
        base = sh ? l.sh_down.d : l.dtab[TB(g.moe_ids)[slot]];
        rb = sh ? l.sh_down.rb : l.rbe_d;
    }
    TP(xs0);
    for (int u = VB; u < nunits; u += VG) {
        const int r0 = u * RB, re = min(r0 + RB, E);
        int dk = 0;
        for (int rr = 0; rr < RB; rr += DR * rows_pp) {
            if (dead_every(dk)) break;
            float v[DR];
#pragma unroll
            for (int k = 0; k < DR; ++k) {
                const int r = r0 + rr + k * rows_pp + rs;
                v[k] = 0.f;
                if (act && r < re) v[k] = w * (sh ? Dot<TS>::f(base + (size_t) r * rb, c, xr, xs0, xs1) : Dot<TE>::f(base + (size_t) r * rb, c, xr, xs0, xs1));
            }
#pragma unroll
            for (int k = 0; k < DR; ++k) {
                const int r = r0 + rr + k * rows_pp + rs;
                const float vv = wsum<C>(v[k]);
                if (act && c == 0 && r < re) s.dn[(r - r0) * 9 + slot] = vv;
            }
            TP(v[0]);
        }
        __syncthreads();
        for (int i = t; i < re - r0; i += NT) {
            float a = 0.f;
            for (int k = 0; k < ns; ++k) a += s.dn[i * 9 + k];
            TB(g.ffn_out)[r0 + i] = a;
        }
        __syncthreads();
    }
}

__device__ __attribute__((noinline)) void moe_gate_up(const LayerD & l) {
    if (threadIdx.x < g.n_used) { const int e = s.ids[threadIdx.x]; s.gb[threadIdx.x] = l.gtab[e]; s.ub[threadIdx.x] = l.utab[e] - (size_t) NFF * l.rbe_gu; }
    __syncthreads();   // xm was staged by topk
    switch (uni(l.te_gu)) {
        case Q4_K: gate_up_routed<Q4_K>(l); break;
        case Q5_K: gate_up_routed<Q5_K>(l); break;
        case Q6_K: gate_up_routed<Q6_K>(l); break;
        case IQ4_XS: gate_up_routed<IQ4_XS>(l); break;
        default: break;
    }
    switch (uni(l.sh_gate.type)) {
        case Q8_0: gate_up_shared<Q8_0>(l); break;
        case Q4_K: gate_up_shared<Q4_K>(l); break;
        case Q5_K: gate_up_shared<Q5_K>(l); break;
        case Q6_K: gate_up_shared<Q6_K>(l); break;
        default: break;
    }
}
#define AE_DOWN_TS(TE) switch (ts) { \
        case Q8_0: down_t<TE, Q8_0>(l); break; case Q4_K: down_t<TE, Q4_K>(l); break; \
        case Q5_K: down_t<TE, Q5_K>(l); break; case Q6_K: down_t<TE, Q6_K>(l); break; default: break; }
__device__ __attribute__((noinline)) void moe_down(const LayerD & l) {
    const int te = uni(l.te_d), ts = uni(l.sh_down.type);
    switch (te) {
        case Q4_K: AE_DOWN_TS(Q4_K) break;
        case Q5_K: AE_DOWN_TS(Q5_K) break;
        case Q6_K: AE_DOWN_TS(Q6_K) break;
        case IQ4_XS: AE_DOWN_TS(IQ4_XS) break;
        default: break;
    }
}

// ---------------------------------------------------------------- PLE (layer 1)
// res_out = comb + gated + silu(conv(rmsnorm(gated))), comb = res_in + add * 2*sigmoid(inj)
__device__ __attribute__((noinline)) void ple_apply(const LayerD & l, const float * rin, float * rout, const float * add, const float * inj) {
    const float * key = TB(g.ple_kv), * val = TB(g.ple_kv) + HC * E;
    if (threadIdx.x < HC) s.sc[threadIdx.x] = add ? 2.0f * sigm(inj[threadIdx.x]) : 0.f;
    __syncthreads();
    float sk[4] = {0, 0, 0, 0}, sq[4] = {0, 0, 0, 0};
    for (int i = 0; i < HC * E / NT; ++i) {
        const int e = threadIdx.x + i * NT, st = i / (E / NT);
        float r = rin[e]; if (add) r += add[e % E] * s.sc[st];
        sk[st] += key[e] * key[e]; sq[st] += r * r;
    }
    bsum4(sk); bsum4(sq);
    float dt[4] = {0, 0, 0, 0}, ik[4], iq[4];
    for (int i = 0; i < 4; ++i) { ik[i] = rsqrtf(sk[i] / E + g.eps); iq[i] = rsqrtf(sq[i] / E + g.eps); }
    float sv = 0.f;
    for (int i = 0; i < HC * E / NT; ++i) {
        const int e = threadIdx.x + i * NT, st = i / (E / NT);
        float r = rin[e]; if (add) r += add[e % E] * s.sc[st];
        dt[st] += key[e] * ik[st] * l.ple_nk[e] * r * iq[st] * l.ple_nq[e];
    }
    for (int d = threadIdx.x; d < E; d += NT) sv += val[d] * val[d];
    bsum4(dt);
    sv = bsum(sv);
    if (threadIdx.x < HC) {
        const float sc = dt[threadIdx.x] / sqrtf((float) E);
        const float mag = sqrtf(fmaxf(fabsf(sc), 1e-6f));
        const float gt = sigm(sc > 0.f ? mag : (sc < 0.f ? -mag : 0.f));
        s.gate[threadIdx.x] = gt;
        s.ig[threadIdx.x] = rsqrtf(sv * gt * gt / E + g.eps);
    }
    __syncthreads();
    const int kern = g.ple_kern, dil = g.ple_dil, hl = (kern - 1) * dil, nch = HC * E;
    // history ring: token s.tt reads slot (slot + tt), writes slot (slot + tt + 1); each channel stays with one block
    const int s0 = uni(g.in->slot), tk = uni(s.tt);
    const float * hin = l.ple_hist + (size_t) ((s0 + tk) % NSL) * hl * nch;
    float * hout = l.ple_hist + (size_t) ((s0 + tk + 1) % NSL) * hl * nch;
    const int sl = (nch + VG - 1) / VG;
    for (int ch = VB * sl + threadIdx.x; ch < min(nch, (int) (VB + 1) * sl); ch += NT) {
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

__device__ __attribute__((noinline)) void mv_plain(const MatD & m, const float * x, float * y) {
    stage(x, m.K);
    mv<32>(m, m.rows, XS_LOADER, [&](int r, float v) { y[r] = v; });
}
__device__ __attribute__((noinline)) void mv_seg(const MatS & m, const float * x, float * y) {
    stage(x, m.m[0].K);
    int off = 0;
    for (int i = 0; i < uni(m.n); ++i) {
        float * yo = y + off;
        mv<32>(m.m[i], m.m[i].rows, XS_LOADER, [&](int r, float v) { yo[r] = v; });
        off += m.m[i].rows;
    }
}
__device__ __attribute__((noinline)) void mv_output() {
    float bv = -FLT_MAX; int bi = 0;
    stage(TB(g.xm), E);
    mv<32>(g.output, g.output.rows, XS_LOADER,
           [&](int r, float v) { TB(g.logits)[r] = v; if (v > bv) { bv = v; bi = r; } });
    // order-preserving float key, ties -> lower index
    unsigned u = __float_as_uint(bv); u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    unsigned long long key = ((unsigned long long) u << 32) | (0xffffffffu - (unsigned) bi);
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) { const unsigned long long o = __shfl_xor(key, m, 32); key = o > key ? o : key; }
    if ((threadIdx.x & 31) == 0) atomicMax(TB(g.amax), key);
}

// output head for nt > 1 tokens: each pass over a group of rows dots them with every token's input while the rows
// are still in the cache (the 0.5 GiB matrix is read from memory once, not nt times)
template <int T>
__device__ void mv_output_multi_t(int nt) {
    constexpr int C = 32, RPI = NT / C, R = 4, RW = R * RPI;
    const int nrows = uni(g.output.rows), c = threadIdx.x % C, gi = threadIdx.x / C;
    const int nit = (nrows + RW - 1) / RW;
    float bv[TMAX]; int bi[TMAX];
#pragma unroll
    for (int t = 0; t < TMAX; ++t) { bv[t] = -FLT_MAX; bi[t] = 0; }
    for (int it = VB; it < nit; it += VG) {
#pragma unroll
        for (int t = 0; t < TMAX; ++t) {
            if (t >= nt) break;
            const uintptr_t off = (uintptr_t) t * (uintptr_t) g.tsb;
            float xr[64];
            ld64((const float *) ((uintptr_t) g.xm + off) + 64 * c, xr);
            float xs0 = 0.f, xs1 = 0.f;
#pragma unroll
            for (int i = 0; i < 32; ++i) { xs0 += xr[i]; xs1 += xr[32 + i]; }
            float v[R];
#pragma unroll
            for (int k = 0; k < R; ++k) {
                const int r = it * RW + k * RPI + gi;
                v[k] = r < nrows ? Dot<T>::f(g.output.d + (size_t) r * g.output.rb, c, xr, xs0, xs1) : 0.f;
            }
            float * lg = (float *) ((uintptr_t) g.logits + off);
#pragma unroll
            for (int k = 0; k < R; ++k) {
                const int r = it * RW + k * RPI + gi;
                const float vv = wsum<C>(v[k]);
                if (c == 0 && r < nrows) { lg[r] = vv; if (vv > bv[t]) { bv[t] = vv; bi[t] = r; } }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < TMAX; ++t) {
        if (t >= nt) break;
        unsigned u = __float_as_uint(bv[t]); u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
        unsigned long long key = ((unsigned long long) u << 32) | (0xffffffffu - (unsigned) bi[t]);
#pragma unroll
        for (int m = 16; m > 0; m >>= 1) { const unsigned long long o = __shfl_xor(key, m, 32); key = o > key ? o : key; }
        if ((threadIdx.x & 31) == 0) atomicMax((unsigned long long *) ((uintptr_t) g.amax + (uintptr_t) t * (uintptr_t) g.tsb), key);
    }
}
__device__ __attribute__((noinline)) void mv_output_multi(int nt) {
    switch (uni(g.output.type)) {
        case Q4_K:   mv_output_multi_t<Q4_K>(nt); break;
        case Q5_K:   mv_output_multi_t<Q5_K>(nt); break;
        case Q6_K:   mv_output_multi_t<Q6_K>(nt); break;
        case IQ4_XS: mv_output_multi_t<IQ4_XS>(nt); break;
        case Q8_0:   mv_output_multi_t<Q8_0>(nt); break;
        case BF16:   mv_output_multi_t<BF16>(nt); break;
        case F32:    mv_output_multi_t<F32>(nt); break;
        default: break;
    }
}

// ---------------------------------------------------------------- the kernel
#ifndef AE_WPE
#define AE_WPE 8   // waves per EU: 192 VGPRs per thread (12 -> 120 VGPRs spilled heavily)
#endif
__global__ __launch_bounds__(NT, AE_WPE) void decode(int want_head) {
    unsigned target = 0;
    if (threadIdx.x == 0) { s.tp_n = 0; s.t_dead = wall_clock64() + g.deadline; }
    __syncthreads();
    const int pos0 = g.in->pos, nt = uni(g.in->nt);
    float * res[2] = {g.res0, g.res1};
    int cur = 0;
    // run a phase once per token of the launch (a matrix re-read for the next token mostly hits the cache)
#define FOR_T(...) for (int t_ = 0; t_ < nt; ++t_) { \
        __syncthreads(); if (threadIdx.x == 0) { s.tt = t_; s.vb = blockIdx.x; s.vg = gridDim.x; } __syncthreads(); __VA_ARGS__; }
    // tokens side by side: token t gets blocks [t*G/nt, (t+1)*G/nt) (phases without a token-to-token dependency)
#define FOR_TP(...) { \
        const int t_ = (int) (blockIdx.x * nt / gridDim.x); \
        const int b0 = (t_ * (int) gridDim.x + nt - 1) / nt, b1 = ((t_ + 1) * (int) gridDim.x + nt - 1) / nt; \
        __syncthreads(); if (threadIdx.x == 0) { s.tt = t_; s.vb = blockIdx.x - b0; s.vg = b1 - b0; } __syncthreads(); __VA_ARGS__; }
#define TBN(p) ((p) ? TB(p) : nullptr)

    // phase 0: the hc residual starts as copies of the embedding; the PLE key/value projections
    if (blockIdx.x == 0) {   // expert-cache moves decided by the host between steps
        const int nu = g.in->n_upd;
        for (int i = threadIdx.x; i < nu; i += NT) {
            const TabUpd u = g.in->upd[i];
            const LayerD & l = g.L[u.layer];
            const uint8_t * b = (const uint8_t *) u.base;
            ((const uint8_t **) l.gtab)[u.expert] = b; ((const uint8_t **) l.utab)[u.expert] = b + l.e_sg;
            ((const uint8_t **) l.dtab)[u.expert] = b + 2 * l.e_sg;
        }
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        for (int t = 0; t < nt; ++t) *(unsigned long long *) ((uintptr_t) g.amax + (uintptr_t) t * (uintptr_t) g.tsb) = 0ull;
        if (g.trace) { g.trace[0] = PH_N; g.trace[1] = wall_clock64(); }
    }
    {
        int pl = -1;
        for (int il = 0; il < g.n_layer; ++il) if (uni(g.L[il].ple)) pl = il;
        FOR_T(
            const int sl = (HC * E + gridDim.x - 1) / gridDim.x;
            float * r0 = TB(res[0]); const float * em = g.in->emb[t_];
            for (int e = blockIdx.x * sl + threadIdx.x; e < min(HC * E, (int) (blockIdx.x + 1) * sl); e += NT) r0[e] = em[e % E];
            if (pl >= 0) mv_plain(g.L[pl].ple_kv, g.in->ple[t_], TB(g.ple_kv)))
    }
    gsync(target, PH_START, uni(g.L[0].ple) ? nullptr : &g.L[0].hc_attn_di, 128);

    const float * add = nullptr; const float * inj = nullptr;
    for (int il = 0; il < g.n_layer; ++il) {
        const LayerD & l = g.L[il];
        if (uni(l.ple)) {
            FOR_T(ple_apply(l, TB(res[cur]), TB(res[cur ^ 1]), TBN(add), TBN(inj)));
            cur ^= 1; add = nullptr;
            gsync(target, PH_PLE, &l.hc_attn_di, 128);
        }
        FOR_TP(hc_down(TB(res[cur]), TB(res[cur ^ 1]), TBN(add), TBN(inj), l.hc_attn_norm, l.hc_attn_di, TB(g.li_a))); cur ^= 1;
        gsync(target, PH_HCD_A, &l.hc_attn_up, 32, 1);
        FOR_TP(hc_up(l.hc_attn_up, TB(g.li_a), TB(g.xm)));
        gsync(target, PH_HCU_A, uni(l.recr) ? &l.qkvz_ba.m[0] : &l.wqkv.m[0]);
        if (uni(l.recr)) {
            FOR_TP(mv_seg(l.qkvz_ba, TB(g.xm), TB(g.big)));
            gsync(target, PH_QKVZ);
            FOR_T(gdn(l));
            gsync(target, PH_GDN, &l.ssm_out, 64);
            FOR_TP(gdn_out(l));
        } else {
            FOR_TP(mv_seg(l.wqkv, TB(g.xm), TB(g.big)));
            gsync(target, PH_QKV);
            FOR_TP(attn_prep(l, pos0 + t_));
            gsync(target, PH_APREP);
            FOR_TP(attn_split(l, pos0 + t_));
            gsync(target, PH_ASPLIT, &l.wo, 64);
            FOR_TP(attn_out(l));
        }
        gsync(target, l.recr ? PH_GDN_OUT : PH_AOUT, &l.hc_ffn_di, 128);
        FOR_TP(hc_down(TB(res[cur]), TB(res[cur ^ 1]), TB(g.blk_out), TB(g.li_a) + LO, l.hc_ffn_norm, l.hc_ffn_di, TB(g.li_f))); cur ^= 1;
        gsync(target, PH_HCD_F, &l.hc_ffn_up, 32, 1);
        FOR_TP(hc_up(l.hc_ffn_up, TB(g.li_f), TB(g.xm)));
        gsync(target, PH_HCU_F, &l.router);
        FOR_TP(mv_plain(l.router, TB(g.xm), TB(g.logits_r)));
        gsync(target, PH_ROUTER);
        FOR_TP(topk(g.counts ? g.counts + (size_t) il * g.n_expert : nullptr, il); moe_gate_up(l));
        gsync(target, PH_GATEUP);
        FOR_TP(moe_down(l));
        gsync(target, PH_DOWN, il + 1 < g.n_layer ? (uni(g.L[il + 1].ple) ? nullptr : &g.L[il + 1].hc_attn_di) : (want_head ? &g.head_down : nullptr), 128);
        add = g.ffn_out; inj = g.li_f + LO;
    }
    if (!want_head) return;
    FOR_TP(hc_down(TB(res[cur]), TB(res[cur ^ 1]), TB(add), TB(inj), g.head_norm, g.head_down, TB(g.li_a))); cur ^= 1;
    gsync(target, PH_HEAD_HCD, &g.head_up, 32, 1);
    FOR_TP(hc_up(g.head_up, TB(g.li_a), TB(g.xm)));
    gsync(target, PH_HEAD_HCU, &g.output);
    if (nt == 1) { __syncthreads(); if (threadIdx.x == 0) s.tt = 0; __syncthreads(); mv_output(); }
    else { FOR_TP(mv_output()); }
    gsync(target, PH_OUTPUT);
    if (blockIdx.x == 0 && threadIdx.x < nt) {
        const unsigned long long k = *(const unsigned long long *) ((uintptr_t) g.amax + (uintptr_t) threadIdx.x * (uintptr_t) g.tsb);
        g.in->tok[threadIdx.x] = (int) (0xffffffffu - (unsigned) (k & 0xffffffffull));
    }
#undef FOR_T
#undef TBN
}

void launch_decode(hipStream_t st, const Glob & gh, int nblocks) {
    static Glob last; static bool have = false;
    Glob t = gh; t.want_head = 0;   // passed as the kernel argument
    if (!have || memcmp(&last, &t, sizeof(Glob)) != 0) {
        last = t; have = true;
        (void) hipMemcpyToSymbolAsync(HIP_SYMBOL(g), &last, sizeof(Glob), 0, hipMemcpyHostToDevice, st);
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
