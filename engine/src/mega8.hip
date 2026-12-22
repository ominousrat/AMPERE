// Persistent decode megakernel for nt = 1..8 tokens (WMAX = 8), separate TU so decode<1..4> in mega.hip keeps its
// exact register/LDS layout. Uses R=4/R=2 batched-row LDS-reading matvecs (4x fewer LDS reads + 4x weight MLP),
// 2-half K=4096 dense & K=512 MoE down, mattn::attn<8>, zero VGPR spills at 32 blocks (1 block/CU, desktop-safe),
// and single-slot recurrent state write to (slot+1)%NSL + compact rollback input save for ~0.5 ms partial accept.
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
#define AE_SLEEP 8
#endif

namespace mk {

namespace m8 {

using namespace k;

__constant__ Glob gk8;

__device__ __forceinline__ const Glob & gl() { int z = 0; asm volatile("" : "+s"(z)); return (&gk8)[z]; }
__device__ __forceinline__ unsigned tid() { unsigned v = __builtin_amdgcn_workitem_id_x(); asm volatile("" : "+v"(v)); return v; }
__device__ __forceinline__ unsigned bid() { unsigned v = blockIdx.x; asm volatile("" : "+s"(v)); return v; }
__device__ __forceinline__ unsigned nbl() { unsigned v = gk8.ncb; asm volatile("" : "+s"(v)); return v; }
#define AE_G8 const Glob & g = gl()
#define VG8 nbl()
#define VB8 bid()

constexpr int NT = 256;
constexpr int N8 = WMAX;        // 8
constexpr int E = 2048;
constexpr int HC = 4;
constexpr int HD = 256;
constexpr int DK = 128;
constexpr int NFF = 512;
constexpr int LO = 256;
constexpr int HKS = 8, HKW = HC * E / HKS, HMR = mk::HC_MAXR;
constexpr int XQB8 = N8 * XSL * (NFF / 2);   // 18432 B (covers K=2048 x 8 = 16384 B and down_t8 half = 18432 B)
constexpr int XDB8 = XQB8 / 32;            // 576 float2 = 4608 B
constexpr int MAXU8 = N8 * MAXK + 1;       // 129

enum Ph8 { PH_START, PH_PLE, PH_HCD_A, PH_HCU_A, PH_QKVZ, PH_GDN, PH_GDN_OUT, PH_QKV, PH_APREP, PH_ASPLIT, PH_AOUT,
           PH_HCD_F, PH_HCU_F, PH_ROUTER, PH_GATEUP, PH_DOWN, PH_HEAD_HCD, PH_HEAD_HCU, PH_OUTPUT, PH_N };

struct Smem8 {
    float red[128];
    int ired[8];
    float sc[HC], gate[HC], ig[HC];
    int nu, last;
    unsigned long long t_dead;
    union {
        struct {
            int8_t xq[XQB8] __attribute__((aligned(16))); float2 xds[XDB8] __attribute__((aligned(16)));
            // the routing of a layer, alive from route8() to down_t8(): behind the staged inputs and rt, the only other scratch of these phases
            uint16_t ids[N8][MAXK]; float wts[N8][MAXK + 1]; uint8_t umask[MAXU8], uslot[MAXU8][N8]; const uint8_t * ug[MAXU8], * ud[MAXU8];
        };
        struct {
            float q[N8][DK], k[N8][DK], v[N8][DK], o[N8][DK];
            float rk[N8][DK], rq[N8][DK];
            float beta[N8], decay[N8], A[N8], D[N8][N8], gkk[N8][N8], gkq[N8][N8];
        } gd;
        float sacc[8][HD];
        struct { float m[N8 * 8 * 24], l[N8 * 8 * 24]; } am;
        mattn::Scratch8 wa;
        struct { int mark[256]; float escore[256]; uint8_t kept[256]; float wmax[16]; int wwin[16]; } rt;
        struct { unsigned h[256]; unsigned cut0, cut1, above0, cnt; float sh[4 + QSA_D]; } qsa;
    };
};
static_assert(sizeof(Smem8) <= 32768, "Smem8 must stay <= 32 KiB");

__shared__ Smem8 s;

template <class P> __device__ __forceinline__ P tnp(P p, int n) {
    return reinterpret_cast<P>(reinterpret_cast<uintptr_t>(p) + (uintptr_t) n * (uintptr_t) gk8.tsb);
}
#define TN8(p, n) tnp(p, n)

__device__ __forceinline__ bool dead() {
    if (wall_clock64() <= s.t_dead) return false;
    __hip_atomic_store(&gk8.in->err, 2, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    return true;
}
__device__ __forceinline__ bool dead_every(int & n) { return ((++n) & 63) == 0 && dead(); }
__device__ __forceinline__ int uni(int v) { return __builtin_amdgcn_readfirstlane(v); }

// ---------------------------------------------------------------- grid barrier
__device__ __forceinline__ unsigned pf_range(const uint8_t * p, unsigned bytes) {
    unsigned a = 0;
    for (unsigned o = (tid() - 32) * 128; o < bytes; o += (NT - 32) * 128) a += *(const unsigned *) (p + o);
    return a;
}
__device__ __forceinline__ unsigned pf_mat(const MatD * m, int C, int hcup) {
    const int rows = uni(m->rows); const unsigned rb = uni(m->rb); const int G = nbl(), b = bid();
    const uint8_t * d = m->d;
    unsigned a = 0;
    if (hcup == 2) {
        const int K = uni(m->K), ng = max(1, G / HKS), rpg = (rows + ng - 1) / ng;
        if (b >= HKS * ng) return 0;
        const int ks = b % HKS, rg = b / HKS, r0 = rg * rpg, r1 = min(rows, r0 + rpg);
        const unsigned sb = rb / (unsigned) (K / 256) * (HKW / 256), lpr = (sb + 127) / 128;
        const uint8_t * base = d + (size_t) ks * sb;
        for (unsigned i = tid() - 32; i < (unsigned) (r1 - r0) * lpr; i += NT - 32)
            a += *(const unsigned *) (base + (size_t) (r0 + i / lpr) * rb + (i % lpr) * 128);
        return a;
    }
    if (hcup) {
        const int d0 = b * E / G, d1 = (b + 1) * E / G;
        for (int st = 0; st < HC; ++st) a += pf_range(d + (size_t) (st * E + d0) * rb, (d1 - d0) * rb);
        return a;
    }
    const int RPI = NT / C, RW = (rows / G >= 4 * RPI ? 4 : (rows / G >= 2 * RPI ? 2 : 1)) * RPI;
    const int nit = (rows + RW - 1) / RW;
    unsigned tot = 0;
    const unsigned cap = uni(gk8.pfcap);
    for (int it = b; it < nit && tot < cap; it += G) {
        const int n = min(RW, rows - it * RW);
        a += pf_range(d + (size_t) it * RW * rb, n * rb); tot += n * rb;
    }
    return a;
}

__device__ __forceinline__ void gsync(unsigned & target, int ph = 0, const MatD * pm = nullptr, int C = 32, int hcup = 0,
                                      const void * pr = nullptr, unsigned prn = 0) {
    AE_G8;
    target += nbl();
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    unsigned pfa = 0;
    if (g.prefetch && tid() >= 32) {
        if (pm) pfa = pf_mat(pm, C, hcup);
        else if (pr) pfa = pf_range((const uint8_t *) pr, prn);
    }
    if (tid() == 0) {
        if (__hip_atomic_load(&g.in->err, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) == 0) {
            if (bid() < 256) __hip_atomic_store(&g.in->prog[bid()], (int) (target / nbl()), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            if (g.trace && bid() < 256) g.trace[4096 + (target / nbl()) * 256 + bid()] = wall_clock64();
            __hip_atomic_fetch_add(g.bar, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            unsigned spins = 0;
            while (__hip_atomic_load(g.bar, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < target) {
                __builtin_amdgcn_s_sleep(AE_SLEEP);
                if ((++spins & 1023) == 0) {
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

// ---------------------------------------------------------------- reductions & staging
__device__ __forceinline__ float bsum(float v) {
    v = dsum<32>(v);
    const int w = tid() >> 5, l = tid() & 31;
    __syncthreads();
    if (l == 0) s.red[w] = v;
    __syncthreads();
    return dsum<32>(l < 8 ? s.red[l] : 0.f);
}
__device__ __forceinline__ void bsum4(float * v) {
    for (int i = 0; i < 4; ++i) v[i] = dsum<32>(v[i]);
    const int w = tid() >> 5, l = tid() & 31;
    __syncthreads();
    if (l == 0) for (int i = 0; i < 4; ++i) s.red[i * 8 + w] = v[i];
    __syncthreads();
    for (int i = 0; i < 4; ++i) v[i] = dsum<32>(l < 8 ? s.red[i * 8 + l] : 0.f);
}
template <int V> __device__ __forceinline__ void bsumv(float * v) {
    xp_run<V, 32>(v);
    const int w = tid() >> 5, lane = tid() & 31;
    __syncthreads();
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
        for (int ww = 0; ww < 8; ++ww) a += s.red[ww * V + i];
        v[i] = a;
    }
}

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
template <class XPF> __device__ __forceinline__ void stage8_wht(XPF && xp, int K, int nt) {
    const int nb = K >> 5;
    const int tot = nt * nb * 8;
    constexpr float inv = 0.1767766952966369f;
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
__device__ __forceinline__ void ldx_at(int qoff, int doff, int c, XQ & x) {
    const int4 * p = (const int4 *) (s.xq + qoff + 64 * c);
    const int4 a = p[0], b = p[1], cc = p[2], d = p[3];
    x.q[0] = a.x; x.q[1] = a.y; x.q[2] = a.z; x.q[3] = a.w; x.q[4] = b.x; x.q[5] = b.y; x.q[6] = b.z; x.q[7] = b.w;
    x.q[8] = cc.x; x.q[9] = cc.y; x.q[10] = cc.z; x.q[11] = cc.w; x.q[12] = d.x; x.q[13] = d.y; x.q[14] = d.z; x.q[15] = d.w;
    const float4 ds = *(const float4 *) (s.xds + doff + 2 * c);
    x.d0 = ds.x; x.s0 = ds.y; x.d1 = ds.z; x.s1 = ds.w;
}

// ---------------------------------------------------------------- batched-row LDS-reading matvec (C=32, K_stage=2048)
// Loads R weight rows at once, then streams each active token's XQ once from LDS across all R rows (R x fewer LDS reads).
struct AllTok8 { __device__ __forceinline__ unsigned operator()(int) const { return 0xffu; } };

template <int TY, int R, class RP, class OUT, class TM = AllTok8>
__device__ __forceinline__ void mv8_lds_t(int nrows, int K_full, int c_off, int nt, RP && rowp, OUT && out, TM tm = TM{}) {
    constexpr int C = 32, RPI = NT / C, RW = R * RPI, V = R * N8;
    nrows = uni(nrows);
    const int c = tid() & 31, gi = tid() >> 5, lane = c;
    const int nit = (nrows + RW - 1) / RW;
    if ((int) VB8 >= nit) return;
    int dk = 0;
    for (int it = VB8; it < nit; it += VG8) {
        if (dead_every(dk)) break;
        float acc[V];
#pragma unroll
        for (int i = 0; i < V; ++i) acc[i] = 0.f;
        WC wc[R];
        unsigned msk[R];
        unsigned all_m = 0u;
#pragma unroll
        for (int k = 0; k < R; ++k) {
            const int r = it * RW + k * RPI + gi;
            if (r < nrows) {
                D8<TY>::ld(rowp(r), K_full, c_off + c, wc[k]);
                msk[k] = tm(r);
                all_m |= msk[k];
            } else {
                msk[k] = 0u;
            }
        }
#pragma unroll
        for (int n = 0; n < N8; ++n) {
            if (n < nt && ((all_m >> n) & 1u)) {
                XQ x; ldx_at(n * E, n * (E >> 5), c, x);
#pragma unroll
                for (int k = 0; k < R; ++k) {
                    if ((msk[k] >> n) & 1u) acc[k * N8 + n] = D8<TY>::dot(wc[k], x);
                }
            }
        }
        xp_run<V, 32>(acc);
        if (XP<V, 32>::writer(lane)) {
            const int b0 = XP<V, 32>::base(lane);
#pragma unroll
            for (int j = 0; j < XP<V, 32>::OUT; ++j) {
                const int idx = b0 + j, k = idx / N8, n = idx % N8, r = it * RW + k * RPI + gi;
                if (r < nrows && n < nt) out(n, r, acc[j]);
            }
        }
    }
}

template <int TY, class RP, class OUT, class TM = AllTok8>
__device__ __forceinline__ void mv8_lds_auto(int nrows, int K_full, int c_off, int nt, RP && rowp, OUT && out, TM tm = TM{}) {
    constexpr int RPI = NT / 32;
    const int per = uni(nrows) / (int) VG8;
    if (per >= 4 * RPI) mv8_lds_t<TY, 4>(nrows, K_full, c_off, nt, rowp, out, tm);
    else if (per >= 2 * RPI) mv8_lds_t<TY, 2>(nrows, K_full, c_off, nt, rowp, out, tm);
    else mv8_lds_t<TY, 1>(nrows, K_full, c_off, nt, rowp, out, tm);
}

#define AE_DENSE8(ty, F) switch (uni(ty)) { \
        case Q8_0R: F(Q8_0R); break; case Q5_K: F(Q5_K); break; case Q6_KR: F(Q6_KR); break; \
        case Q4_K: F(Q4_K); break; case IQ4_XS: F(IQ4_XS); break; default: break; }

template <class OUT>
__device__ __forceinline__ void mv8_mat(const MatD & m, int c_off, int nt, OUT && out) {
    const uint8_t * d = m.d; const unsigned rb = uni(m.rb); const int K = uni(m.K), rows = uni(m.rows);
    auto rp = [&](int r) { return d + (size_t) r * rb; };
#define F(T) mv8_lds_auto<T>(rows, K, c_off, nt, rp, out)
    AE_DENSE8(m.type, F)
#undef F
}

template <class XPF, class OUT>
__device__ AE_PH void mv8_plain2k(int nt, const MatD & m, XPF && xp, OUT && out) {
    stage8(xp, E, nt);
    mv8_mat(m, 0, nt, out);
}

// K = 4096 dense matvec in two K = 2048 halves (fits in 20.5 KiB LDS, reads each weight byte once)
template <class XPF>
__device__ AE_PH void mv8_plain4k(int nt, const MatD & m, XPF && xp, AE_GL float * y) {
    stage8([&](int n) { return xp(n); }, E, nt);
    mv8_mat(m, 0, nt, [&](int n, int r, float v) { TN8(y, n)[r] = v; });
    __syncthreads();
    stage8([&](int n) { return xp(n) + E; }, E, nt);
    mv8_mat(m, 32, nt, [&](int n, int r, float v) { TN8(y, n)[r] += v; });
}

__device__ AE_PH void mv_seg8(int nt, const MatS & m, AE_GL const float * x, AE_GL float * y,
                              const MatD * ex = nullptr, AE_GL float * ey = nullptr) {
    stage8([&](int n) { return TN8(x, n); }, E, nt);
    int off = 0;
    for (int i = 0; i < uni(m.n); ++i) {
        AE_GL float * yo = y + off;
        mv8_mat(m.m[i], 0, nt, [&](int n, int r, float v) { TN8(yo, n)[r] = v; });
        off += uni(m.m[i].rows);
    }
    if (ex && ey && uni(ex->rows) > 0)
        mv8_mat(*ex, 0, nt, [&](int n, int r, float v) { TN8(ey, n)[r] = v; });
}

__device__ __forceinline__ float4 f4fma(float4 a, float s, float4 b) { return make_float4(fmaf(a.x, s, b.x), fmaf(a.y, s, b.y), fmaf(a.z, s, b.z), fmaf(a.w, s, b.w)); }
__device__ __forceinline__ float4 f4mul(float4 a, float4 b) { return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w); }

// ---------------------------------------------------------------- hc mixer, part 1 (split-K, R=2 rows/pass)
template <int TY>
__device__ AE_PH void hc_down_t8(int nt, AE_GL const float * rin, AE_GL float * rout, AE_GL const float * add, AE_GL const float * inj,
                                 AE_GL const float * wn, const MatD & wdi, AE_GL float * xn, AE_GL float * hcp, AE_GL float * hcss) {
    const int t = tid(), lane = t & 31, w = t >> 5;
    const int rows = uni(wdi.rows), K = uni(wdi.K), G = (int) VG8, ng = max(1, G / HKS), rpg = (rows + ng - 1) / ng;
    const unsigned rb = uni(wdi.rb), sb = rb / (unsigned) (K / 256) * (HKW / 256);
    const uint8_t * wd = wdi.d;
    for (int wi = VB8; wi < HKS * ng; wi += G) {
        const int ks = wi % HKS, rg = wi / HKS, st = ks / (HKS / HC), k0 = ks * HKW;
        const bool wr = rg == 0;
        const float4 wv = ((AE_GL const float4 *) (wn + k0))[t];
        float ss[N8];
#pragma unroll
        for (int n = 0; n < N8; ++n) {
            float4 rn = make_float4(0.f, 0.f, 0.f, 0.f);
            if (n < nt) {
                rn = ((AE_GL const float4 *) (TN8(rin, n) + k0))[t];
                if (add) {
                    const float4 ad = ((AE_GL const float4 *) (TN8(add, n) + k0 % E))[t];
                    rn = f4fma(ad, 2.0f * sigm(TN8(inj, n)[st]), rn);
                }
            }
            ss[n] = rn.x * rn.x + rn.y * rn.y + rn.z * rn.z + rn.w * rn.w;
            if (n >= nt) continue;
            const float4 v = f4mul(rn, wv);
            if (wr) { ((AE_GL float4 *) (TN8(rout, n) + k0))[t] = rn; ((AE_GL float4 *) (TN8(xn, n) + k0))[t] = v; }
            const float am = dmax<8>(fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
            const float sm = dsum<8>((v.x + v.y) + (v.z + v.w));
            const float id = am > 0.f ? 127.0f / am : 0.f;
            ((int *) s.xq)[n * (HKW / 4) + t] = pack4(v.x * id, v.y * id, v.z * id, v.w * id);
            if ((t & 7) == 0) s.xds[n * (HKW / 32) + t / 8] = make_float2(am * (1.0f / 127.0f), sm);
        }
        if (wr) {
#pragma unroll
            for (int n = 0; n < N8; ++n) { const float v = dsum<32>(ss[n]); if (lane == 0) s.red[N8 * w + n] = v; }
        }
        __syncthreads();
        if (wr && t < nt) {
            float a = 0.f;
            for (int ww = 0; ww < 8; ++ww) a += s.red[N8 * ww + t];
            hcss[ks * N8 + t] = a;
        }
        constexpr int C = HKW / 64, RPI = NT / C, R = 2, RW = R * RPI, V = R * N8;   // C=16, RPI=16, RW=32, V=16
        const int c = t & 15, gi = t >> 4;
        const int r0 = rg * rpg, r1 = min(rows, r0 + rpg);
        for (int rr = r0; rr < r1; rr += RW) {
            float acc[V];
#pragma unroll
            for (int i = 0; i < V; ++i) acc[i] = 0.f;
            WC wc[R];
#pragma unroll
            for (int k = 0; k < R; ++k) {
                const int row = rr + k * RPI + gi;
                if (row < r1) D8<TY>::ld(wd + (size_t) row * rb + (size_t) ks * sb, HKW, c, wc[k]);
            }
#pragma unroll
            for (int n = 0; n < N8; ++n) {
                if (n < nt) {
                    XQ x; ldx_at(n * HKW, n * (HKW / 32), c, x);
#pragma unroll
                    for (int k = 0; k < R; ++k) {
                        if (rr + k * RPI + gi < r1) acc[k * N8 + n] = D8<TY>::dot(wc[k], x);
                    }
                }
            }
            xp_run<V, C>(acc);
            if (XP<V, C>::writer(lane)) {
                const int b0 = XP<V, C>::base(lane);
#pragma unroll
                for (int j = 0; j < XP<V, C>::OUT; ++j) {
                    const int idx = b0 + j, k = idx / N8, n = idx % N8, row = rr + k * RPI + gi;
                    if (row < r1 && n < nt) hcp[((size_t) ks * HMR + row) * N8 + n] = acc[j];
                }
            }
        }
        __syncthreads();
    }
}
#define AE_HCD8(ty, F) switch (uni(ty)) { \
        case Q8_0R: F(Q8_0R); break; case Q5_K: F(Q5_K); break; case Q4_K: F(Q4_K); break; case IQ4_XS: F(IQ4_XS); break; default: break; }
__device__ __forceinline__ void hc_down8(int nt, AE_GL const float * rin, AE_GL float * rout, AE_GL const float * add, AE_GL const float * inj,
                                         AE_GL const float * wn, const MatD & wdi) {
    AE_G8;
#define F(T) hc_down_t8<T>(nt, rin, rout, add, inj, wn, wdi, g.xn, g.hcp8, g.hcss8)
    AE_HCD8(wdi.type, F)
#undef F
}

// ---------------------------------------------------------------- hc mixer, part 2 (R=2 cols/pass)
__device__ __forceinline__ void hcu_stage8(int nt, AE_GL const float * hcp, AE_GL const float * hcss, float eps, AE_GL float * li,
                                           int lrows, float (&inv)[HC][N8]) {
    const int t = tid(), lane = t & 31, w = t >> 5;
#pragma unroll
    for (int s4 = 0; s4 < HC; ++s4) {
        const float4 a0 = ((AE_GL const float4 *) hcss)[(2 * s4) * 2 + 0];
        const float4 a1 = ((AE_GL const float4 *) hcss)[(2 * s4) * 2 + 1];
        const float4 b0 = ((AE_GL const float4 *) hcss)[(2 * s4 + 1) * 2 + 0];
        const float4 b1 = ((AE_GL const float4 *) hcss)[(2 * s4 + 1) * 2 + 1];
        inv[s4][0] = rsqrtf((a0.x + b0.x) / E + eps); inv[s4][1] = rsqrtf((a0.y + b0.y) / E + eps);
        inv[s4][2] = rsqrtf((a0.z + b0.z) / E + eps); inv[s4][3] = rsqrtf((a0.w + b0.w) / E + eps);
        inv[s4][4] = rsqrtf((a1.x + b1.x) / E + eps); inv[s4][5] = rsqrtf((a1.y + b1.y) / E + eps);
        inv[s4][6] = rsqrtf((a1.z + b1.z) / E + eps); inv[s4][7] = rsqrtf((a1.w + b1.w) / E + eps);
    }
    const bool ij = (int) VB8 == 0 && t < lrows - LO;
    float v[N8] = {0, 0, 0, 0, 0, 0, 0, 0}, u[N8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int ks = 0; ks < HKS; ++ks) {
        const int st = ks / (HKS / HC);
        const float4 p0 = ((AE_GL const float4 *) hcp)[(ks * HMR + t) * 2 + 0];
        const float4 p1 = ((AE_GL const float4 *) hcp)[(ks * HMR + t) * 2 + 1];
        v[0] += inv[st][0] * p0.x; v[1] += inv[st][1] * p0.y; v[2] += inv[st][2] * p0.z; v[3] += inv[st][3] * p0.w;
        v[4] += inv[st][4] * p1.x; v[5] += inv[st][5] * p1.y; v[6] += inv[st][6] * p1.z; v[7] += inv[st][7] * p1.w;
        if (ij) {
            const float4 q0 = ((AE_GL const float4 *) hcp)[(ks * HMR + LO + (t & 7)) * 2 + 0];
            const float4 q1 = ((AE_GL const float4 *) hcp)[(ks * HMR + LO + (t & 7)) * 2 + 1];
            u[0] += inv[st][0] * q0.x; u[1] += inv[st][1] * q0.y; u[2] += inv[st][2] * q0.z; u[3] += inv[st][3] * q0.w;
            u[4] += inv[st][4] * q1.x; u[5] += inv[st][5] * q1.y; u[6] += inv[st][6] * q1.z; u[7] += inv[st][7] * q1.w;
        }
    }
#pragma unroll
    for (int n = 0; n < N8; ++n) {
        const float y = n < nt ? silu(v[n] * (1.0f / HC)) : 0.f;
        const float am = dmax<32>(fabsf(y)), sm = dsum<32>(y);
        const float id = am > 0.f ? 127.0f / am : 0.f;
        s.xq[n * LO + t] = (int8_t) (int) rintf(y * id);
        if (lane == 0) s.xds[n * (LO / 32) + w] = make_float2(am * (1.0f / 127.0f), sm);
    }
    if (ij) {
#pragma unroll
        for (int n = 0; n < N8; ++n) if (n < nt) TN8(li, n)[LO + t] = u[n] * (1.0f / HC);
    }
    __syncthreads();
}

template <int TY>
__device__ AE_PH void hc_up_t8(int nt, const MatD & wup, AE_GL float * xm, AE_GL float * li, int lrows, AE_GL float * cap, int pos0) {
    AE_G8;
    const int c = tid() & 3, st = (tid() >> 2) & 3, dl = tid() >> 4, lane = tid() & 31;
    const int d0 = (int) (VB8 * E / VG8), d1 = (int) ((VB8 + 1) * E / VG8);
    float inv[HC][N8];
    hcu_stage8(nt, g.hcp8, g.hcss8, g.eps, li, uni(lrows), inv);
    float iv[N8];
#pragma unroll
    for (int n = 0; n < N8; ++n) iv[n] = st == 0 ? inv[0][n] : st == 1 ? inv[1][n] : st == 2 ? inv[2][n] : inv[3][n];
    const uint8_t * wd = wup.d; const unsigned rb = uni(wup.rb);
    constexpr int R = 2, V = R * N8;
    for (int db = d0; db < d1; db += 16 * R) {
        float acc[V];
#pragma unroll
        for (int i = 0; i < V; ++i) acc[i] = 0.f;
        WC wc[R];
#pragma unroll
        for (int k = 0; k < R; ++k) {
            const int d = db + 16 * k + dl;
            if (d < d1) D8<TY>::ld(wd + (size_t) (st * E + d) * rb, LO, c, wc[k]);
        }
#pragma unroll
        for (int n = 0; n < N8; ++n) {
            if (n < nt) {
                XQ x; ldx_at(n * LO, n * (LO / 32), c, x);
#pragma unroll
                for (int k = 0; k < R; ++k) {
                    if (db + 16 * k + dl < d1) acc[k * N8 + n] = D8<TY>::dot(wc[k], x);
                }
            }
        }
        xp_run<V, 4>(acc);
        const int b0 = XP<V, 4>::base(lane);
#pragma unroll
        for (int j = 0; j < XP<V, 4>::OUT; ++j) {
            const int idx = b0 + j, k = idx / N8, n = idx % N8, d = db + 16 * k + dl;
            const bool ok = d < d1 && n < nt;
            float m = ok ? TN8(g.xn, n)[st * E + d] * iv[n] * sigm(acc[j]) : 0.f;
            m += xsh<4>(m); m += xsh<8>(m);
            if (ok && st == 0 && XP<V, 4>::writer(lane)) {
                TN8(xm, n)[d] = m * (1.0f / HC);
                if (cap) {
                    const size_t fidx = uni(g.in->is_tree) ? (size_t) n : (size_t) ((pos0 + n) & (df::FR - 1));
                    cap[fidx * (df::NTAP * E) + d] = m * (1.0f / HC);
                }
            }
        }
    }
}
__device__ __forceinline__ void hc_up8(int nt, const MatD & wup, AE_GL float * xm, AE_GL float * li, int lrows, AE_GL float * cap = nullptr,
                                       int pos0 = 0) {
#define F(T) hc_up_t8<T>(nt, wup, xm, li, lrows, cap, pos0)
    AE_DENSE8(wup.type, F)
#undef F
}

// ---------------------------------------------------------------- gated delta net (linear single-slot OR exact TreeWY)
__device__ AE_PH void gdn8(int nt, const LayerD & l) {
    AE_G8;
    const int nch = 2 * g.nk * DK + g.nv * DK;
    const int s0 = uni(g.in->slot), s1 = (s0 + 1) % NSL;
    const size_t ssz = (size_t) g.nv * DK * DK;
    const bool is_tree = uni(g.in->is_tree) != 0;
    AE_GL const float * cs = l.conv_state + (size_t) s0 * 3 * nch;
    AE_GL float * cn = l.conv_state + (size_t) s1 * 3 * nch;
    const bool save_rb = uni(g.save_rb) != 0 && l.rb_gdn_x != nullptr && l.rb_gdn_ba != nullptr;
    const int t = tid(), lane = t & 31, w = t >> 5;
    for (int h = VB8; h < g.nv; h += VG8) {
        const int kh = h % g.nk;
        const bool own_qk = h < g.nk;
        const bool qv = t < DK;
        const int c0 = qv ? kh * DK + t : g.nk * DK + kh * DK + t - DK;
        const int c1 = 2 * g.nk * DK + h * DK + (t & (DK - 1));
        float x0[3 + N8], x1[3 + N8], zr[N8];
#pragma unroll
        for (int i = 0; i < 3; ++i) { x0[i] = cs[(size_t) i * nch + c0]; x1[i] = cs[(size_t) i * nch + c1]; }
#pragma unroll
        for (int n = 0; n < N8; ++n) {
            AE_GL const float * bn = TN8(g.big, n);
            x0[3 + n] = bn[c0]; x1[3 + n] = bn[c1]; zr[n] = bn[nch + h * DK + (t & (DK - 1))];
        }
        const float4 w0 = *(AE_GL const float4 *) (l.conv_w + 4 * c0), w1 = *(AE_GL const float4 *) (l.conv_w + 4 * c1);
        AE_GL const float * ba = TN8(g.big, min(t, N8 - 1)) + nch + g.nv * DK;
        const float sb_ = ba[h], sa_ = ba[g.nv + h], dt_ = l.dt[h], aa_ = l.ssm_a[h];
        const float wn = l.ssm_norm[t & (DK - 1)];
        float red[2 * N8];
        float zg[N8];
#pragma unroll
        for (int n = 0; n < N8; ++n) {
            red[n] = red[N8 + n] = 0.f; zg[n] = 0.f;
            if (n >= nt) continue;
            if (save_rb) {
                if (own_qk) l.rb_gdn_x[(size_t) n * nch + c0] = x0[3 + n];
                if (qv) l.rb_gdn_x[(size_t) n * nch + c1] = x1[3 + n];
            }
            const int i0 = is_tree ? ((int) g.in->conv_src[n][0] + 3) : n;
            const int i1 = is_tree ? ((int) g.in->conv_src[n][1] + 3) : (n + 1);
            const int i2 = is_tree ? ((int) g.in->conv_src[n][2] + 3) : (n + 2);
            const int i3 = is_tree ? ((int) g.in->conv_src[n][3] + 3) : (n + 3);
            const float y0 = silu(w0.x * x0[i0] + w0.y * x0[i1] + w0.z * x0[i2] + w0.w * x0[i3]);
            if (qv) {
                s.gd.q[n][t] = y0; red[n] = y0 * y0;
                s.gd.v[n][t] = silu(w1.x * x1[i0] + w1.y * x1[i1] + w1.z * x1[i2] + w1.w * x1[i3]);
                zg[n] = sigm(zr[n]);
            } else { s.gd.k[n][t - DK] = y0; red[N8 + n] = y0 * y0; }
        }
        if (!is_tree) {
            if (own_qk) { cn[c0] = x0[nt]; cn[nch + c0] = x0[nt + 1]; cn[2 * nch + c0] = x0[nt + 2]; }
            if (qv) { cn[c1] = x1[nt]; cn[nch + c1] = x1[nt + 1]; cn[2 * nch + c1] = x1[nt + 2]; }
        }
        if (t < nt) {
            if (save_rb) {
                l.rb_gdn_ba[(size_t) t * (2 * g.nv) + h] = sb_;
                l.rb_gdn_ba[(size_t) t * (2 * g.nv) + g.nv + h] = sa_;
            }
            s.gd.beta[t] = sigm(sb_);
            float aa = sa_ + dt_;
            aa = aa > 20.0f ? aa : log1pf(__expf(aa));
            s.gd.decay[t] = __expf(aa * aa_);
        }
        AE_GL const float4 * sb = (AE_GL const float4 *) (l.state + (size_t) s0 * ssz + (size_t) h * DK * DK) + lane;
        float4 S[16];
#pragma unroll
        for (int c = 0; c < 16; ++c) S[c] = sb[(size_t) (16 * w + c) * (DK / 4)];
        bsumv<2 * N8>(red);
        if (!is_tree) {
            for (int n = 0; n < nt; ++n) {
                const float qn = rsqrtf(red[n] + g.eps), kn = rsqrtf(red[N8 + n] + g.eps);
                const float beta = s.gd.beta[n], decay = s.gd.decay[n];
                const float4 q4 = ((const float4 *) s.gd.q[n])[lane], k4 = ((const float4 *) s.gd.k[n])[lane];
                float p[16];
#pragma unroll
                for (int c = 0; c < 16; ++c) {
                    S[c].x *= decay; S[c].y *= decay; S[c].z *= decay; S[c].w *= decay;
                    p[c] = S[c].x * k4.x + S[c].y * k4.y + S[c].z * k4.z + S[c].w * k4.w;
                }
                xp_run<16, 32>(p);
                const float dl = (s.gd.v[n][16 * w + lane / 2] - p[0] * kn) * beta * kn;
#pragma unroll
                for (int c = 0; c < 16; ++c) {
                    const float d = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(dl), 2 * c));
                    S[c].x += k4.x * d; S[c].y += k4.y * d; S[c].z += k4.z * d; S[c].w += k4.w * d;
                    p[c] = S[c].x * q4.x + S[c].y * q4.y + S[c].z * q4.z + S[c].w * q4.w;
                }
                xp_run<16, 32>(p);
                if ((lane & 1) == 0) s.gd.o[n][16 * w + lane / 2] = p[0] * qn * rsqrtf((float) DK);
            }
            AE_GL float4 * ob = (AE_GL float4 *) (l.state + (size_t) s1 * ssz + (size_t) h * DK * DK) + lane;
#pragma unroll
            for (int c = 0; c < 16; ++c) ob[(size_t) (16 * w + c) * (DK / 4)] = S[c];
        } else {
            // Exact division-free TreeWY recurrence over arbitrary tree topology (verified < 1e-6 vs per-branch GDN)
            if (qv) { for (int n = 0; n < nt; ++n) s.gd.q[n][t] *= rsqrtf(red[n] + g.eps); }
            else    { for (int n = 0; n < nt; ++n) s.gd.k[n][t - DK] *= rsqrtf(red[N8 + n] + g.eps); }
            if (t == 0) {
                for (int n = 0; n < nt; ++n) {
                    const int p = g.in->parent[n];
                    const float dn = s.gd.decay[n];
                    s.gd.A[n] = p >= 0 ? dn * s.gd.A[p] : dn;
                    s.gd.D[n][n] = 1.0f;
                    const unsigned pm = p >= 0 ? g.in->anc_mask[p] : 0u;
                    for (int a = 0; a < n; ++a) s.gd.D[a][n] = ((pm >> a) & 1u) ? dn * s.gd.D[a][p] : 0.f;
                }
            }
            __syncthreads();
            for (int n = 0; n < nt; ++n) {
                const float4 k4 = ((const float4 *) s.gd.k[n])[lane];
                const float4 q4 = ((const float4 *) s.gd.q[n])[lane];
                float pk[16], pq[16];
#pragma unroll
                for (int c = 0; c < 16; ++c) {
                    pk[c] = S[c].x * k4.x + S[c].y * k4.y + S[c].z * k4.z + S[c].w * k4.w;
                    pq[c] = S[c].x * q4.x + S[c].y * q4.y + S[c].z * q4.z + S[c].w * q4.w;
                }
                xp_run<16, 32>(pk);
                xp_run<16, 32>(pq);
                if ((lane & 1) == 0) {
                    s.gd.rk[n][16 * w + lane / 2] = pk[0];
                    s.gd.rq[n][16 * w + lane / 2] = pq[0];
                }
            }
            if (w < nt) {
                const float4 kn = ((const float4 *) s.gd.k[w])[lane];
                const float4 qn = ((const float4 *) s.gd.q[w])[lane];
                const unsigned am = g.in->anc_mask[w];
                for (int a = 0; a <= w; ++a) {
                    if (!((am >> a) & 1u)) continue;
                    const float4 ka = ((const float4 *) s.gd.k[a])[lane];
                    const float dk = dsum<32>(ka.x * kn.x + ka.y * kn.y + ka.z * kn.z + ka.w * kn.w);
                    const float dq = dsum<32>(ka.x * qn.x + ka.y * qn.y + ka.z * qn.z + ka.w * qn.w);
                    if (lane == 0) { s.gd.gkk[a][w] = dk; s.gd.gkq[a][w] = dq; }
                }
            }
            __syncthreads();
            if (t < DK) {
                float u[N8];
                const float inv_sq = rsqrtf((float) DK);
                for (int n = 0; n < nt; ++n) {
                    const unsigned am = g.in->anc_mask[n];
                    float sk = s.gd.A[n] * s.gd.rk[n][t];
                    for (int a = 0; a < n; ++a) {
                        if ((am >> a) & 1u) sk += s.gd.D[a][n] * s.gd.gkk[a][n] * u[a];
                    }
                    u[n] = s.gd.beta[n] * (s.gd.v[n][t] - sk);
                    float ov = s.gd.A[n] * s.gd.rq[n][t];
                    for (int a = 0; a <= n; ++a) {
                        if ((am >> a) & 1u) ov += s.gd.D[a][n] * s.gd.gkq[a][n] * u[a];
                    }
                    s.gd.o[n][t] = ov * inv_sq;
                }
            }
        }
        __syncthreads();
        float ov[N8], sq[N8];
#pragma unroll
        for (int n = 0; n < N8; ++n) { ov[n] = (t < DK && n < nt) ? s.gd.o[n][t] : 0.f; sq[n] = ov[n] * ov[n]; }
        bsumv<N8>(sq);
        if (t < DK) {
#pragma unroll
            for (int n = 0; n < N8; ++n) if (n < nt) TN8(g.gdn_o, n)[h * DK + t] = ov[n] * rsqrtf(sq[n] / DK + g.eps) * wn * zg[n];
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------- attention (WMMA mattn::attn<8>, supports tree RoPE + ancestor mask)
__device__ AE_PH void attn_prep8(int nt, const LayerD & l, int pos0, int roff) {
    AE_G8;
    const int t = tid(), nh = g.n_head, nkv = g.n_kv, nu = nh + 2 * nkv;
    const int tk = uni(g.kv_k), tv = uni(g.kv_v);
    const bool is_tree = uni(g.in->is_tree) != 0;
    const unsigned kb = kv_row_bytes(tk), vb = kv_row_bytes(tv);
    for (int u = VB8; u < nt * nu; u += VG8) {
        const int n = u / nu, b = u % nu, pos = pos0 + n;
        const int rpos = (is_tree ? (pos0 + g.in->depth[n]) : pos) + roff;
        const float * big = TN8(g.big, n);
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
            const float th = rpos * powf(g.rope_base, -2.0f * i / g.n_rot);
            float sn, cs; sincosf(th, &sn, &cs);
            const float x0 = s.sacc[0][i], x1 = s.sacc[0][i + half];
            v = t < half ? x0 * cs - x1 * sn : x0 * sn + x1 * cs;
        }
        __syncthreads();
        if (isq) TN8(g.qbuf, n)[b * HD + t] = v;
        else kv_store(l.kc + ((size_t) pos * nkv + (b - nh)) * kb, tk, t, v);
    }
}

__device__ __forceinline__ int attn_ns8(int npos, int nkv, int cap) {
    return max(1, min(min(min(cap, 24), (int) VG8 / nkv), (npos + 15) / 16));
}
constexpr int PS = HD + 4;

// ---------------------------------------------------------------- QSA Lightning Indexer (top-512 pools = 2048 KV pos)
__device__ __forceinline__ float qsa_rms_rope128_8(float v, AE_GL const float * nw, int t, int pos, int nrot, float base, float eps) {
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

__device__ AE_PH void qsa_prep8(int nt, const LayerD & l, int pos0, int roff) {
    AE_G8;
    const int t = tid();
    const bool is_tree = uni(g.in->is_tree) != 0;
    const int p_first = pos0 / QSA_KPOOL;
    const int p_end = (pos0 + nt) / QSA_KPOOL;
    const int n_new_p = is_tree ? 0 : (p_end - p_first);
    const bool need_q = p_first > QSA_TOPP;
    const int n_q = need_q ? (nt * QSA_H) : 0;
    if (VB8 == 0 && need_q) g.idx_hist[t] = 0u;
    const int tot = nt + n_new_p + n_q;
    for (int u = VB8; u < tot; u += VG8) {
        if (u < nt) {
            if (t < QSA_D) l.idx_kraw[(size_t) ((pos0 + u) & (QSA_RAW - 1)) * QSA_D + t] =
                __float2half(TN8(g.idx_buf, u)[QSA_H * QSA_D + t]);
        } else if (u < nt + n_new_p) {
            const int p = p_first + (u - nt);
            float sum = 0.f;
            if (t < QSA_D) {
#pragma unroll
                for (int j = 0; j < QSA_KPOOL; ++j) {
                    const int pos = p * QSA_KPOOL + j;
                    if (pos >= pos0) sum += TN8(g.idx_buf, pos - pos0)[QSA_H * QSA_D + t];
                    else sum += __half2float(l.idx_kraw[(size_t) (pos & (QSA_RAW - 1)) * QSA_D + t]);
                }
            }
            const float v = qsa_rms_rope128_8(sum * 0.25f, l.idx_kn, t, p * QSA_KPOOL + roff, g.n_rot, g.rope_base, g.eps);
            if (t < QSA_D) l.idx_kp[(size_t) p * QSA_D + t] = __float2half(v);
        } else {
            const int qi = u - nt - n_new_p, tok = qi / QSA_H, h = qi % QSA_H;
            const int rpos = (is_tree ? (pos0 + g.in->depth[tok]) : (pos0 + tok)) + roff;
            float v = t < QSA_D ? TN8(g.idx_buf, tok)[h * QSA_D + t] : 0.f;
            v = qsa_rms_rope128_8(v, l.idx_qn, t, rpos, g.n_rot, g.rope_base, g.eps);
            if (t < QSA_D) TN8(g.idx_buf, tok)[h * QSA_D + t] = v;
        }
    }
}

__device__ AE_PH void qsa_score8(int nt, const LayerD & l, int n_pool) {
    AE_G8;
    using h8 = mattn::h8;
    using f8 = mattn::f8;
    const int t = tid(), lane = t & 31, w = t >> 5;
    s.qsa.h[t] = 0u;
    __syncthreads();
    const int l16 = lane & 15, kh8 = (lane >> 4) * 8;
    const int nq = nt * QSA_H;
    h8 qa0[8], qa1[8];
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        const int d0 = ks * 16 + kh8;
        const int r0 = l16, r1 = 16 + l16;
        const int t0 = r0 / QSA_H, h0 = r0 % QSA_H, t1 = r1 / QSA_H, h1 = r1 % QSA_H;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            qa0[ks][j] = r0 < nq ? (_Float16) TN8(g.idx_buf, t0)[h0 * QSA_D + d0 + j] : (_Float16) 0.f;
            qa1[ks][j] = r1 < nq ? (_Float16) TN8(g.idx_buf, t1)[h1 * QSA_D + d0 + j] : (_Float16) 0.f;
        }
    }
    constexpr float inv_sq = 0.08838834764831845f;
    const int stride = (int) VG8 * 8 * 16;
    int dk = 0;
    for (int p0 = ((int) VB8 * 8 + w) * 16; p0 < n_pool; p0 += stride) {
        if (dead_every(dk)) break;
        const int p = p0 + l16;
        const bool valid = p < n_pool;
        f8 a0 = {0,0,0,0,0,0,0,0}, a1 = {0,0,0,0,0,0,0,0};
        AE_GL const _Float16 * krow = valid ? (AE_GL const _Float16 *) (l.idx_kp + (size_t) p * QSA_D) : nullptr;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            h8 b;
            if (valid) b = *(AE_GL const h8 *) (krow + ks * 16 + kh8);
            else { for (int j = 0; j < 8; ++j) b[j] = (_Float16) 0.f; }
            a0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(qa0[ks], b, a0);
            if (nq > 16) a1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(qa1[ks], b, a1);
        }
        const float s0 = fmaxf(a0[0], 0.f) + fmaxf(a0[1], 0.f) + fmaxf(a0[2], 0.f) + fmaxf(a0[3], 0.f);
        const float s1 = fmaxf(a0[4], 0.f) + fmaxf(a0[5], 0.f) + fmaxf(a0[6], 0.f) + fmaxf(a0[7], 0.f);
        float best = fmaxf(s0, s1);
        if (nq > 16) {
            const float s2 = fmaxf(a1[0], 0.f) + fmaxf(a1[1], 0.f) + fmaxf(a1[2], 0.f) + fmaxf(a1[3], 0.f);
            const float s3 = fmaxf(a1[4], 0.f) + fmaxf(a1[5], 0.f) + fmaxf(a1[6], 0.f) + fmaxf(a1[7], 0.f);
            best = fmaxf(best, fmaxf(s2, s3));
        }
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

__device__ AE_PH void qsa_select8(int nt, int pos0) {
    AE_G8;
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

template <int TK, int TV>
__device__ __forceinline__ void attn_unit8(int nt, const LayerD & l, int pos0, int gg, int sp, int NS, bool use_qsa) {
    AE_G8;
    const int nkv = g.n_kv, gq = g.n_head / nkv;
    const int npos = use_qsa ? uni(*g.idx_nsel) : (pos0 + nt);
    const int per = (npos + NS - 1) / NS;
    const unsigned kb = kv_row_bytes(TK), vb = kv_row_bytes(TV);
    const int p0 = sp * per, p1 = min(npos, p0 + per);
    const uint8_t * kb0 = l.kc + (size_t) gg * kb, * vb0 = l.vc + (size_t) gg * vb;
    const size_t ks = (size_t) nkv * kb, vs = (size_t) nkv * vb;
    const unsigned * am = uni(g.in->is_tree) ? (const unsigned *) g.in->anc_mask : nullptr;
    const int * sel = use_qsa ? (const int *) g.idx_sel : nullptr;
    mattn::attn<N8, TK, TV>(nt, pos0, p0, p1, [] () -> mattn::Scratch8 & { return s.wa; },
        [&](int n, int hh) { return TN8(g.qbuf, n) + (gg * gq + hh) * HD; },
        [&](int p) { return kb0 + (size_t) p * ks; }, [&](int p) { return vb0 + (size_t) p * vs; },
        [&](int n, int hh) { return TN8(g.part, n) + ((size_t) (gg * gq + hh) * NS + sp) * PS; }, [] { return dead(); }, am, sel);
}

__device__ __forceinline__ void attn_merge8(int nt, int gg, int NS, int sp) {
    AE_G8;
    const int gq = g.n_head / g.n_kv;
    const int nm = nt * gq * NS;
    for (int i = tid(); i < nm; i += NT) {
        const int n = i / (gq * NS), r = i % (gq * NS);
        AE_GL const float * ps = TN8(g.part, n) + ((size_t) gg * gq * NS + r) * PS + HD;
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
        AE_GL const float4 * pp = (AE_GL const float4 *) (TN8(g.part, n) + (size_t) (gg * gq + hh) * NS * PS) + d4;
        const float * wv = s.am.m + (n * gq + hh) * NS;
        float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int k0 = 0; k0 < NS; k0 += 8) {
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
        const float4 gt = *(AE_GL const float4 *) (TN8(g.big, n) + (gg * gq + hh) * 2 * HD + HD + 4 * d4);
        *(AE_GL float4 *) (TN8(g.qbuf, n) + hd) = make_float4(a.x * sigm(gt.x), a.y * sigm(gt.y), a.z * sigm(gt.z), a.w * sigm(gt.w));
    }
}

__device__ AE_PH void attn_split8(int nt, const LayerD & l, int pos0, int la, bool use_qsa) {
    AE_G8;
    const int nkv = g.n_kv;
    const int npos = use_qsa ? uni(*g.idx_nsel) : (pos0 + nt);
    const int NS = uni(attn_ns8(npos, nkv, g.attn_splits));
    const int tk = uni(g.kv_k), tv = uni(g.kv_v);
    const int u = VB8;
    if (u >= nkv * NS) return;
    const int gg = u / NS, sp = u % NS;
#define AE_KV2(TK) switch (tv) { \
        case KV_Q8: attn_unit8<TK, KV_Q8>(nt, l, pos0, gg, sp, NS, use_qsa); break; \
        case KV_Q4: attn_unit8<TK, KV_Q4>(nt, l, pos0, gg, sp, NS, use_qsa); break; \
        default: attn_unit8<TK, KV_F16>(nt, l, pos0, gg, sp, NS, use_qsa); break; }
    switch (tk) { case KV_Q8: AE_KV2(KV_Q8) break; case KV_Q4: AE_KV2(KV_Q4) break; default: AE_KV2(KV_F16) break; }
#undef AE_KV2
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
    attn_merge8(nt, gg, NS, sp);
}

// ---------------------------------------------------------------- MoE (route BEFORE stage8 so s.mark overlays s.xq cleanly)
__device__ AE_PH void route8(int nt, int il, const LayerD & l) {
    AE_G8;
    const int t = tid(), lane = t & 31, w = t >> 5, nu = g.n_used, nn = max(nu, g.n_norm), ne = g.n_expert;
    if (w < nt) {
        const float * lg = TN8(g.logits_r, w);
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
        if (lane < nu) { s.ids[w][lane] = (uint16_t) myid; s.wts[w][lane] = e / sum; }
        if (lane == 0) s.wts[w][nu] = sigm(lg[ne]);
    }
    if (t < 256) { s.rt.mark[t] = 0; s.rt.escore[t] = 0.f; s.rt.kept[t] = 0; }
    __syncthreads();
    // Mode A (AE_SERE_COLD=1: draft tokens w>0 only -> exact anchor; =2: all tokens including anchor):
    // reroute cold PCIe experts to their functionally closest VRAM-resident neighbor.
    const int scold = uni(g.sere_cold);
    if (scold > 0 && g.sere_vram && g.sere_sim && w >= (scold >= 2 ? 0 : 1) && w < nt && lane == 0) {
        const uint8_t * vm = g.sere_vram + (size_t) il * 256;
        const uint8_t * sm = g.sere_sim + (size_t) il * 256 * 8;
        for (int k = 0; k < nu; ++k) {
            const int e = (int) s.ids[w][k];
            if (vm[e]) continue;
            int rep = -1;
            for (int j = 0; j < 8; ++j) {
                const int nb = (int) sm[e * 8 + j];
                if (vm[nb]) { rep = nb; break; }
            }
            if (rep < 0) continue;
            int dup = -1;
            for (int k2 = 0; k2 < nu; ++k2) if (k2 != k && s.wts[w][k2] > 0.f && (int) s.ids[w][k2] == rep) { dup = k2; break; }
            if (dup >= 0) { s.wts[w][dup] += s.wts[w][k]; s.wts[w][k] = 0.f; s.ids[w][k] = (uint16_t) rep; }
            else s.ids[w][k] = (uint16_t) rep;
        }
    }
    __syncthreads();
    if (t < nt * nu) {
        const int n = t / nu, k = t % nu, e = (int) s.ids[n][k];
        if (s.wts[n][k] > 0.f) {
            atomicOr(&s.rt.mark[e], 1 << n);
            if (uni(g.moe_budget) > 0) {
                const float vbon = (g.sere_vram && g.sere_vram[(size_t) il * 256 + e]) ? 0.15f : 0.0f;
                atomicAdd(&s.rt.escore[e], s.wts[n][k] + (n == 0 ? 10.0f : vbon));
            }
        }
    }
    __syncthreads();
    // Mode B (AE_MOE_BUDGET=B): cap unique routed experts/layer to B in parallel across all 256 threads, keeping
    // anchor token 0's experts + highest aggregate weight; SERE-reroute dropped tail experts to closest kept neighbor.
    const int budget = uni(g.moe_budget);
    if (budget > 0 && g.sere_sim) {
        const bool my_act = (t < ne) && (s.rt.mark[t] != 0);
        const int wa = (int) __popcll(__ballot(my_act));
        if (lane == 0) s.ired[w] = wa;
        __syncthreads();
        int tot_act = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) tot_act += s.ired[i];
        if (tot_act > budget) {
            float my_sc = my_act ? s.rt.escore[t] : -1.0f;
            uint8_t my_kept = 0;
            for (int c = 0; c < budget; ++c) {
                const int p = (c & 1) * 8;
                const float wm = dmax<32>(my_sc);
                const unsigned long long bm = __ballot(my_sc == wm && wm >= 0.f);
                if (lane == 0) {
                    s.rt.wmax[p + w] = wm;
                    s.rt.wwin[p + w] = bm ? (w * 32 + __ffsll(bm) - 1) : 1024;
                }
                __syncthreads();
                float bv = -1.0f; int win = 1024;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float rv = s.rt.wmax[p + i];
                    if (rv > bv) { bv = rv; win = s.rt.wwin[p + i]; }
                }
                if (bv < 0.f) break;
                if (t == win) { my_kept = 1; my_sc = -1.0f; }
            }
            if (t < ne) s.rt.kept[t] = my_kept;
        } else {
            if (t < ne) s.rt.kept[t] = my_act ? 1 : 0;
        }
        __syncthreads();
        if (w > 0 && w < nt && lane == 0) {
            const uint8_t * sm = g.sere_sim + (size_t) il * 256 * 8;
            float lost = 0.f;   // weight of the dropped experts
            for (int k = 0; k < nu; ++k) {
                if (s.wts[w][k] <= 0.f) continue;
                const int e = (int) s.ids[w][k];
                if (s.rt.kept[e]) continue;
                int rep = -1;
                for (int j = 0; j < 8; ++j) {
                    const int nb = (int) sm[e * 8 + j];
                    if (s.rt.kept[nb]) { rep = nb; break; }
                }
                if (rep >= 0) {
                    int dup = -1;
                    for (int k2 = 0; k2 < nu; ++k2) if (k2 != k && s.wts[w][k2] > 0.f && (int) s.ids[w][k2] == rep) { dup = k2; break; }
                    if (dup >= 0) { s.wts[w][dup] += s.wts[w][k]; s.wts[w][k] = 0.f; s.ids[w][k] = (uint16_t) rep; }
                    else s.ids[w][k] = (uint16_t) rep;
                } else {
                    lost += s.wts[w][k]; s.wts[w][k] = 0.f;
                }
            }
            if (lost > 0.f) {
                float smw = 0.f; int live = 0;
                for (int k = 0; k < nu; ++k) { smw += s.wts[w][k]; if (s.wts[w][k] > 0.f) live = k; }
                const uint16_t lid = s.ids[w][live];
                if (smw > 0.f) {
                    const float inv = (smw + lost) / smw;
                    for (int k = 0; k < nu; ++k) {
                        s.wts[w][k] *= inv;
                        if (s.wts[w][k] <= 0.f) s.ids[w][k] = lid;
                    }
                }
            }
        }
        __syncthreads();
        if (t < 256) s.rt.mark[t] = 0;
        __syncthreads();
        if (t < nt * nu) {
            const int n = t / nu, k = t % nu, e = (int) s.ids[n][k];
            if (s.wts[n][k] > 0.f) atomicOr(&s.rt.mark[e], 1 << n);
        }
        __syncthreads();
    }
    if (t < nt * nu && VB8 == 0) {
        const int n = t / nu, k = t % nu, e = (int) s.ids[n][k];
        g.in->ids[n][il * MAXK + k] = e;
        if (g.counts && s.wts[n][k] > 0.f) atomicAdd(&g.counts[(size_t) il * ne + e], 1u);
    }
    const int mk = t < ne ? s.rt.mark[t] : 0, has = mk != 0;
    const unsigned long long bal = __ballot(has);
    const int below = __popcll(bal & ((1ull << lane) - 1ull));
    if (lane == 0) s.ired[w] = __popcll(bal);
    __syncthreads();
    int off = 0;
    for (int i = 0; i < w; ++i) off += s.ired[i];
    const int u = off + below;
    if (has) {
        s.umask[u] = (uint8_t) mk;
        s.ug[u] = l.gtab[t]; s.ud[u] = l.dtab[t];
    }
    __syncthreads();
    if (t < 256) s.rt.mark[t] = has ? u : -1;
    if (t == 0) {
        int tot = 0;
        for (int i = 0; i < 8; ++i) tot += s.ired[i];
        s.nu = tot;
        s.umask[tot] = (uint8_t) ((1 << nt) - 1);
        s.ud[tot] = l.sh_down.d;
        for (int n = 0; n < N8; ++n) s.uslot[tot][n] = (uint8_t) nu;
    }
    __syncthreads();
    if (t < nt * nu) {
        const int n = t / nu, k = t % nu;
        if (s.wts[n][k] > 0.f) s.uslot[s.rt.mark[(int) s.ids[n][k]]][n] = (uint8_t) k;
    }
    __syncthreads();
}

__device__ AE_PH void gate_up8(int nt, const LayerD & l) {
    AE_G8;
    const unsigned rbe = uni(l.rbe_gu);
    auto rp = [&](int r) { const int u = r >> 10; return s.ug[u] + (size_t) (r & 1023) * rbe; };
    auto out = [&](int n, int r, float v) {
        const int u = r >> 10;
        if (n < nt && ((s.umask[u] >> n) & 1u)) TN8(g.h, n)[(int) s.uslot[u][n] * 2 * NFF + (r & 1023)] = v;
    };
    const int nr = s.nu * 2 * NFF;
    auto tm = [&](int r) { return (unsigned) __builtin_amdgcn_readfirstlane((int) s.umask[r >> 10]); };
    switch (uni(l.te_gu)) {
        case HQ3:    mv8_lds_auto<HQ3>(nr, E, 0, nt, rp, out, tm); break;
        case IQ4_XS: mv8_lds_auto<IQ4_XS>(nr, E, 0, nt, rp, out, tm); break;
        case Q4_K:   mv8_lds_auto<Q4_K>(nr, E, 0, nt, rp, out, tm); break;
        case Q5_K:   mv8_lds_auto<Q5_K>(nr, E, 0, nt, rp, out, tm); break;
        default: break;
    }
    const uint8_t * sg = l.sh_gate.d, * su = l.sh_up.d; const unsigned rbs = uni(l.sh_gate.rb);
    auto rps = [&](int r) { return r < NFF ? sg + (size_t) r * rbs : su + (size_t) (r - NFF) * rbs; };
    auto outs = [&](int n, int r, float v) { if (n < nt) TN8(g.h, n)[g.n_used * 2 * NFF + r] = v; };
#define F(T) mv8_lds_auto<T>(2 * NFF, E, 0, nt, rps, outs)
    AE_DENSE8(l.sh_gate.type, F)
#undef F
}

// 2-half MoE down projection (half 0: [0..256), half 1: [256..512)): fits 23.0 KiB LDS, reads each weight byte once
// (with more than 8 experts per token once per group of XSL slots that has the expert, see down_t)
template <int TE, int TS>
__device__ AE_PH void down_t8(int nt, const LayerD & l) {
    AE_G8;
    const int ns = g.n_used + 1;
    constexpr int HH = NFF / 2;     // 256
    constexpr int NB = HH / 32;     // 8
    const int c = tid() & 3, rs = tid() >> 2, lane = tid() & 31;
    const int r0 = (int) (VB8 * E / VG8), r1 = (int) ((VB8 + 1) * E / VG8);
    const unsigned rbd = uni(l.rbe_d), rbs = uni(l.sh_down.rb);
    const int nU = s.nu;
    for (int rbase = r0; rbase < r1; rbase += 64) {
        const int r = rbase + rs;
        float acc[N8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int half = 0; half < 2; ++half)
        for (int lo = 0; lo < ns; lo += XSL) {   // slots lo .. lo + gs - 1; one group up to 8 experts per token
            __syncthreads();
            const int gs = min(XSL, ns - lo), tot = nt * gs * NB * 8;
            for (int i = tid(); i < tot; i += NT) {
                const int sub = i & 7, blk = i >> 3, pr = blk / NB, b = blk % NB, n = pr / gs, sl = lo + pr % gs;
                const float * hp = TN8(g.h, n) + sl * 2 * NFF + half * HH + 32 * b;
                const float4 gv = ((const float4 *) hp)[sub], uv = ((const float4 *) (hp + NFF))[sub];
                float v0 = silu(gv.x) * uv.x, v1 = silu(gv.y) * uv.y, v2 = silu(gv.z) * uv.z, v3 = silu(gv.w) * uv.w;
                if constexpr (TE == HQ3) wht32_8(v0, v1, v2, v3, sub);
                const float am = dmax<8>(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
                const float sm = dsum<8>((v0 + v1) + (v2 + v3));
                const float id = am > 0.f ? 127.0f / am : 0.f;
                ((int *) (s.xq + pr * HH + 32 * b))[sub] = pack4(v0 * id, v1 * id, v2 * id, v3 * id);
                if (sub == 0) {
                    constexpr float inv = TE == HQ3 ? 0.1767766952966369f : 1.0f;
                    s.xds[pr * NB + b] = make_float2(am * (inv / 127.0f), sm * inv);
                }
            }
            __syncthreads();
            const int cw = half * 4 + c;
            auto expert = [&](auto ty, int u, unsigned rb) {
                using D = D8<decltype(ty)::value>;
                unsigned um = (unsigned) s.umask[u];
                if (ns > XSL) {   // only the tokens that have u in this group
#pragma unroll
                    for (int n = 0; n < N8; ++n) if (((um >> n) & 1u) && (unsigned) ((int) s.uslot[u][n] - lo) >= (unsigned) gs) um &= ~(1u << n);
                    if (!um) return;
                }
                const uint8_t * base = s.ud[u];
                WC wc;
                if (r < r1) D::ld(base + (size_t) r * rb, NFF, cw, wc);
#pragma unroll
                for (int n = 0; n < N8; ++n) {
                    if (n >= nt || !((um >> n) & 1u)) continue;
                    const int sl = (int) s.uslot[u][n], pr = n * gs + sl - lo;
                    XQ x; ldx_at(pr * HH, pr * NB, c, x);
                    const float wt = s.wts[n][sl];
                    x.d0 *= wt; x.d1 *= wt; x.s0 *= wt; x.s1 *= wt;
                    if (r < r1) acc[n] += D::dot(wc, x);
                }
            };
            int dk = 0;
            for (int u = 0; u < nU; ++u) {
                if (dead_every(dk)) break;
                expert(std::integral_constant<int, TE>(), u, rbd);
            }
            if (lo + XSL >= ns) expert(std::integral_constant<int, TS>(), nU, rbs);   // its slot is the last one
        }
        xp_run<N8, 4>(acc);
        const int b0 = XP<N8, 4>::base(lane);
#pragma unroll
        for (int j = 0; j < XP<N8, 4>::OUT; ++j) {
            const int n = b0 + j;
            if (r < r1 && n < nt) TN8(g.ffn_out, n)[r] = acc[j];
        }
    }
}
#define AE_DOWN8_TS(TE) switch (ts) { \
        case Q8_0R: down_t8<TE, Q8_0R>(nt, l); break; case Q5_K: down_t8<TE, Q5_K>(nt, l); break; \
        case Q6_KR: down_t8<TE, Q6_KR>(nt, l); break; case Q4_K: down_t8<TE, Q4_K>(nt, l); break; default: break; }
__device__ __forceinline__ void moe_down8(int nt, const LayerD & l) {
    const int te = uni(l.te_d), ts = uni(l.sh_down.type);
    switch (te) {
        case HQ3:    AE_DOWN8_TS(HQ3) break;
        case Q4_K:   AE_DOWN8_TS(Q4_K) break;
        case Q5_K:   AE_DOWN8_TS(Q5_K) break;
        case IQ4_XS: AE_DOWN8_TS(IQ4_XS) break;
        default: break;
    }
}

// ---------------------------------------------------------------- PLE (layer 1): linear single-slot OR tree-indexed conv + rb_ple_xn
__device__ AE_PH void ple_apply8(int nt, const LayerD & l, AE_GL const float * rin0, AE_GL float * rout0,
                                 AE_GL const float * add0, AE_GL const float * inj0) {
    AE_G8;
    const int kern = g.ple_kern, dil = g.ple_dil, hl = (kern - 1) * dil, nch = HC * E;
    const int s0 = uni(g.in->slot), s1 = (s0 + 1) % NSL;
    const bool is_tree = uni(g.in->is_tree) != 0;
    AE_GL const float * hin = l.ple_hist + (size_t) s0 * hl * nch;
    AE_GL float * hout = l.ple_hist + (size_t) s1 * hl * nch;
    AE_GL float * xnb = g.rb_ple_xn;
    const int sl = (nch + VG8 - 1) / VG8;
    for (int n = 0; n < nt; ++n) {
        AE_GL const float * rin = TN8(rin0, n);
        AE_GL float * rout = TN8(rout0, n);
        AE_GL const float * add = add0 ? TN8(add0, n) : nullptr;
        AE_GL const float * inj = inj0 ? TN8(inj0, n) : nullptr;
        AE_GL const float * key = TN8(g.ple_kv, n), * val = key + HC * E;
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
        for (int ch = VB8 * sl + tid(); ch < min(nch, (int) (VB8 + 1) * sl); ch += NT) {
            const int st = ch / E, d = ch % E;
            float r = rin[ch]; if (add) r += add[d] * s.sc[st];
            const float gv = val[d] * s.gate[st];
            const float xn = gv * s.ig[st] * l.ple_nc[ch];
            xnb[(size_t) n * nch + ch] = xn;
            float o = __half2float(l.ple_cw[ch * kern + kern - 1]) * xn;
            for (int kk = 0; kk < kern - 1; ++kk) {
                float hv;
                if (!is_tree) {
                    const int idx = kk * dil + n;
                    hv = idx < hl ? hin[(size_t) idx * nch + ch] : xnb[(size_t) (idx - hl) * nch + ch];
                } else {
                    const int src = (int) g.in->ple_src[n][kk];
                    hv = src < 0 ? hin[(size_t) (hl + src) * nch + ch] : xnb[(size_t) src * nch + ch];
                }
                o += __half2float(l.ple_cw[ch * kern + kk]) * hv;
            }
            rout[ch] = r + gv + silu(o);
        }
        __syncthreads();
    }
    if (!is_tree) {
        for (int ch = VB8 * sl + tid(); ch < min(nch, (int) (VB8 + 1) * sl); ch += NT) {
            for (int i = 0; i < hl; ++i) {
                const int idx = nt + i;
                hout[(size_t) i * nch + ch] = idx < hl ? hin[(size_t) idx * nch + ch] : xnb[(size_t) (idx - hl) * nch + ch];
            }
        }
    }
}

// ---------------------------------------------------------------- output head (R=4 rows/pass -> 4x fewer LDS reads!)
__device__ AE_PH void output8(int nt) {
    AE_G8;
    float bv = -FLT_MAX; int bi = 0; int bn = -1;
    const int lane = tid() & 31;
    // With R=4 (V=32, C=32): XP<32,32>::OUT=1, every lane writes ONE fixed token n = lane & 7!
    auto out = [&](int n, int r, float v) {
        if (n < nt) { TN8(g.logits, n)[r] = v; if (v > bv) { bv = v; bi = r; bn = n; } }
    };
    const uint8_t * d = g.output.d; const unsigned rb = uni(g.output.rb); const int rows = uni(g.output.rows);
    auto rp = [&](int r) { return d + (size_t) r * rb; };
#define F(T) mv8_lds_t<T, 4>(rows, E, 0, nt, rp, out)
    AE_DENSE8(g.output.type, F)
#undef F
    unsigned long long key = 0ull;
    if (bn >= 0 && bn < nt) {
        unsigned uu = __float_as_uint(bv); uu = (uu & 0x80000000u) ? ~uu : (uu | 0x80000000u);
        key = ((unsigned long long) uu << 32) | (0xffffffffu - (unsigned) bi);
    }
    // Lanes n, n+8, n+16, n+24 all belong to token n = lane & 7: 2 shuffles reduce within the wave
    unsigned long long o = __shfl_xor(key, 8, 32); key = o > key ? o : key;
    o = __shfl_xor(key, 16, 32); key = o > key ? o : key;
    if (lane < nt && key) atomicMax(TN8(g.amax, lane), key);
}

// ---------------------------------------------------------------- kernel body
__device__ __forceinline__ void run8(int nt, int want_head) {
    AE_G8;
    unsigned target = 0;
    const int pos0 = g.in->pos, roff = g.in->rope_off;
    AE_GL float * res[2] = {g.res0, g.res1};
    int cur = 0;
    int pl = -1;
    for (int il = 0; il < g.n_layer; ++il) if (uni(g.L[il].ple)) pl = il;

    if (bid() == 0) {
        const int nup = g.in->n_upd;
        for (int i = tid(); i < nup; i += NT) {
            const TabUpd u = g.in->upd[i];
            const LayerD & l = g.L[u.layer];
            const uint8_t * b = (const uint8_t *) u.base;
            ((const uint8_t **) l.gtab)[u.expert] = b; ((const uint8_t **) l.utab)[u.expert] = b + l.e_sg;
            ((const uint8_t **) l.dtab)[u.expert] = b + 2 * l.e_sg;
        }
        if (tid() < N8) *TN8(g.amax, (int) tid()) = 0ull;
        if (tid() < 64) g.attn_cnt[tid()] = 0;
        if (tid() == 0 && g.trace) { g.trace[0] = PH_N; g.trace[1] = wall_clock64(); }
    }
    for (int n = 0; n < nt; ++n) {
        const int sl = (HC * E + nbl() - 1) / nbl();
        AE_GL float * r0 = TN8(res[0], n); AE_GL const float * em = g.in->emb[n];
        for (int e = bid() * sl + tid(); e < min(HC * E, (int) (bid() + 1) * sl); e += NT) r0[e] = em[e % E];
        if (pl >= 0) {
            const int sp = (E + nbl() - 1) / nbl();
            for (int e = bid() * sp + tid(); e < min(E, (int) (bid() + 1) * sp); e += NT) TN8(g.ple_in, n)[e] = g.in->ple[n][e];
        }
    }
    gsync(target, PH_START, uni(g.L[0].ple) ? nullptr : &g.L[0].hc_attn_di, 128, 2);

    AE_GL const float * add = nullptr; AE_GL const float * inj = nullptr;
    int la = 0;
    for (int il = 0; il < g.n_layer; ++il) {
        const Glob & g = gl();
        const LayerD & l = g.L[il];
        if (uni(l.ple)) {
            ple_apply8(nt, l, res[cur], res[cur ^ 1], add, inj);
            cur ^= 1; add = nullptr;
            gsync(target, PH_PLE, &l.hc_attn_di, 128, 2);
        }
        hc_down8(nt, res[cur], res[cur ^ 1], add, inj, l.hc_attn_norm, l.hc_attn_di); cur ^= 1;
        if (il == 0 && pl >= 0)
            mv8_plain2k(nt, g.L[pl].ple_kv, [&](int n) { return TN8(g.ple_in, n); },
                        [&](int n, int r, float v) { if (n < nt) TN8(g.ple_kv, n)[r] = v; });
        gsync(target, PH_HCD_A, &l.hc_attn_up, 32, 1);
        {
            const int cp = uni(l.cap);
            AE_GL float * fbase = uni(g.in->is_tree) ? g.tree_feat : g.feat;
            hc_up8(nt, l.hc_attn_up, g.xm, g.li_a, l.hc_attn_di.rows, fbase && cp >= 0 ? fbase + cp * E : nullptr, pos0);
        }
        gsync(target, PH_HCU_A, uni(l.recr) ? &l.qkvz_ba.m[0] : &l.wqkv.m[0]);
        if (uni(l.recr)) {
            mv_seg8(nt, l.qkvz_ba, g.xm, g.big);
            gsync(target, PH_QKVZ, nullptr, 32, 0,
                  (int) bid() < g.nv ? l.state + (size_t) uni(g.in->slot) * g.nv * DK * DK + (size_t) bid() * DK * DK : nullptr,
                  DK * DK * 4);
            gdn8(nt, l);
            gsync(target, PH_GDN, &l.ssm_out, 32);
            mv8_plain4k(nt, l.ssm_out, [&](int n) { return TN8(g.gdn_o, n); }, g.blk_out);
        } else {
            const bool has_qsa = uni(g.qsa_on) != 0 && l.idx_kp != nullptr && uni(l.idx_qk.rows) > 0;
            mv_seg8(nt, l.wqkv, g.xm, g.big, has_qsa ? &l.idx_qk : nullptr, g.idx_buf);
            gsync(target, PH_QKV);
            attn_prep8(nt, l, pos0, roff);
            if (has_qsa) qsa_prep8(nt, l, pos0, roff);
            gsync(target, PH_APREP);
            const bool use_qsa = has_qsa && (pos0 / QSA_KPOOL) > QSA_TOPP;
            if (use_qsa) {
                qsa_score8(nt, l, pos0 / QSA_KPOOL);
                gsync(target, PH_ASPLIT);
                if (VB8 == 0) qsa_select8(nt, pos0);
                gsync(target, PH_ASPLIT);
            }
            attn_split8(nt, l, pos0, la++, use_qsa);
            gsync(target, PH_ASPLIT, &l.wo, 32);
            mv8_plain4k(nt, l.wo, [&](int n) { return TN8(g.qbuf, n); }, g.blk_out);
        }
        gsync(target, l.recr ? PH_GDN_OUT : PH_AOUT, &l.hc_ffn_di, 128, 2);
        hc_down8(nt, res[cur], res[cur ^ 1], g.blk_out, g.li_a + LO, l.hc_ffn_norm, l.hc_ffn_di); cur ^= 1;
        gsync(target, PH_HCD_F, &l.hc_ffn_up, 32, 1);
        hc_up8(nt, l.hc_ffn_up, g.xm, g.li_f, l.hc_ffn_di.rows);
        gsync(target, PH_HCU_F, &l.router);
        mv8_plain2k(nt, l.router, [&](int n) { return TN8(g.xm, n); },
                    [&](int n, int r, float v) { if (n < nt) TN8(g.logits_r, n)[r] = v; });
        gsync(target, PH_ROUTER);
        route8(nt, il, l);
        if (uni(l.te_gu) == HQ3) stage8_wht([&](int n) { return TN8(g.xm, n); }, E, nt);
        else stage8([&](int n) { return TN8(g.xm, n); }, E, nt);
        gate_up8(nt, l);
        gsync(target, PH_GATEUP);
        moe_down8(nt, l);
        gsync(target, PH_DOWN, il + 1 < g.n_layer ? (uni(g.L[il + 1].ple) ? nullptr : &g.L[il + 1].hc_attn_di) : (want_head ? &g.head_down : nullptr), 128, 2);
        add = g.ffn_out; inj = g.li_f + LO;
    }
    if (!want_head) return;
    hc_down8(nt, res[cur], res[cur ^ 1], add, inj, g.head_norm, g.head_down); cur ^= 1;
    gsync(target, PH_HEAD_HCD, &g.head_up, 32, 1);
    hc_up8(nt, g.head_up, g.xm, g.li_a, g.head_down.rows);
    gsync(target, PH_HEAD_HCU, &g.output);
    stage8([&](int n) { return TN8(g.xm, n); }, E, nt);
    output8(nt);
    gsync(target, PH_OUTPUT);
    if (bid() == 0 && tid() < nt) {
        const unsigned long long k = *TN8(g.amax, (int) tid());
        g.in->tok[tid()] = (int) (0xffffffffu - (unsigned) (k & 0xffffffffull));
    }
}

__global__ __launch_bounds__(NT, 6) void decode8(int want_head) {
    AE_G8;
    if (tid() == 0) { s.t_dead = wall_clock64() + g.deadline; }
    __syncthreads();
    const int nt = uni(g.in->nt);
    run8(nt, want_head);
}

}  // namespace m8

void launch_decode8(hipStream_t st, const Glob & gh, int nblocks) {
    static Glob last; static bool have = false;
    Glob t = gh; t.want_head = 0; t.ncb = nblocks;
    if (!have || memcmp(&last, &t, sizeof(Glob)) != 0) {
        last = t; have = true;
        (void) hipMemcpyToSymbolAsync(HIP_SYMBOL(m8::gk8), &last, sizeof(Glob), 0, hipMemcpyHostToDevice, st);
    }
    (void) hipMemsetAsync(gh.bar, 0, sizeof(unsigned), st);
    m8::decode8<<<nblocks, m8::NT, 0, st>>>(gh.want_head);
}

int max_decode8_blocks_per_cu() {
    int n = 0;
    if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&n, m8::decode8, m8::NT, 0) != hipSuccess) return 0;
    return n;
}

}  // namespace mk
