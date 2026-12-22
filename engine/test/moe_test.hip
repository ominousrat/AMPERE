// The expert step of the decode kernels (staging, routing, gate / up, down) with up to 16 experts per token (docs/decisions/ADR-0010). The kernels take
// more than 8 experts in groups; the step is linear in the experts, so a token's N experts at once must give the best 8 plus the other N - 8:
//   out(N) = out(best 8, weights over N) + (weight share of the others) * out(the others alone, no shared expert)
// 8 and fewer are the kernels' long-used path; a checksum of those results is printed, to compare two versions of the sources.
//   GPU (ask the owner before the first run of a changed kernel):
//     mkdir -p engine/build/emu && python3 engine/test/emu/ref.py engine/build/emu
//     /opt/rocm/bin/hipcc -O3 -std=c++20 --offload-arch=gfx1200 -I engine/src -I engine/build/emu engine/test/moe_test.hip -o engine/build/moe_test
//     tools/gpu_run.sh 60 engine/build/moe_test
//   CPU: engine/test/emu/run.sh;  moe_test <thread order> [part parts]
#include "moe.hpp"
#include "harness.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
using namespace mk;

constexpr int NE = 256, NW = 13, FF = 512, NEMB = 2048, SLOTS = 17, NMAX = 16;   // NW: different experts' weights (expert e has set e % NW)
constexpr int O_LG = 0, O_XM = 260 * 4, O_OUT = O_XM + NEMB * 4, O_H = O_OUT + NEMB * 4, TSB = (O_H + SLOTS * 2 * FF * 4 + 4095) / 4096 * 4096;   // a token's buffers

template <int N> __device__ __forceinline__ void step4(int nt, const LayerD & l) {
    const Glob & g = r4::gl();
    if (r4::uni(l.te_gu) == k::HQ3) r4::stage8_wht([&](int n) { return r4::tnp(g.xm, n); }, NEMB, nt);
    else r4::stage8([&](int n) { return r4::tnp(g.xm, n); }, NEMB, nt);
    r4::route(nt, 0, l); r4::gate_up<N>(nt, l); __syncthreads(); r4::moe_down<N>(nt, l);
}
__global__ __launch_bounds__(256) void step4_k(int nt, const LayerD * l) {
    if (threadIdx.x == 0) r4::s.t_dead = wall_clock64() + 200000000ull;   // 2 s
    __syncthreads();
    if (nt == 1) step4<1>(1, *l); else step4<TMAX>(nt, *l);   // the two versions decode() uses
}
__global__ __launch_bounds__(256) void step8_k(int nt, const LayerD * l) {
    const Glob & g = r8::gl();
    if (threadIdx.x == 0) r8::s.t_dead = wall_clock64() + 200000000ull;
    __syncthreads();
    r8::route8(nt, 0, *l);
    if (r8::uni(l->te_gu) == k::HQ3) r8::stage8_wht([&](int n) { return r8::tnp(g.xm, n); }, NEMB, nt);
    else r8::stage8([&](int n) { return r8::tnp(g.xm, n); }, NEMB, nt);
    r8::gate_up8(nt, *l); __syncthreads(); r8::moe_down8(nt, *l);
}

static std::mt19937 g_rng(5);
static size_t row_bytes(int t, int K) { return (size_t) K / 256 * (t == k::HQ3 ? 104 : t == k::IQ4_XS ? 136 : t == k::Q4_K ? 144 : 272); }
static std::vector<uint8_t> weights(int t, int K, int rows) {   // random bytes with sane scales
    const size_t bb = row_bytes(t, 256); std::vector<uint8_t> v(row_bytes(t, K) * rows); for (auto & b : v) b = (uint8_t) g_rng();
    for (size_t o = 0; o < v.size(); o += bb) {
        const int nd = t == k::Q8_0R ? 8 : t == k::Q4_K ? 2 : 1;
        for (int i = 0; i < nd; ++i) { const float unit = t == k::Q8_0R ? 4e-4f : t == k::Q4_K ? 1.5e-4f : 3e-5f; const _Float16 d = (_Float16) (unit * (1.f + (float) (g_rng() % 256) / 256.f)); memcpy(&v[o + 2 * i], &d, 2); }
    }
    return v;
}
static uint8_t * put(const std::vector<uint8_t> & v) { uint8_t * p = A<uint8_t>(v.size()); up(p, v.data(), v.size()); return p; }

static uint8_t * d_tok; static LayerD * d_l; static Inputs * d_in; static LayerD hl;
static void setup(int te, int ts) {
    release(); d_tok = A<uint8_t>((size_t) WMAX * TSB); d_l = A<LayerD>(1); d_in = A<Inputs>(1);
    const size_t rg = row_bytes(te, NEMB), rd = row_bytes(te, FF);
    const uint8_t * gu = put(weights(te, NEMB, 2 * FF * NW)), * dn = put(weights(te, FF, NEMB * NW));
    std::vector<const uint8_t *> g(NE), d(NE); for (int e = 0; e < NE; ++e) { g[e] = gu + (e % NW) * 2 * FF * rg; d[e] = dn + (e % NW) * NEMB * rd; }
    const uint8_t ** gt = A<const uint8_t *>(NE), ** dt = A<const uint8_t *>(NE); up(gt, g.data(), NE * 8); up(dt, d.data(), NE * 8);
    hl = {}; hl.gtab = gt; hl.dtab = dt; hl.te_gu = hl.te_d = te; hl.rbe_gu = (unsigned) rg; hl.rbe_d = (unsigned) rd;
    hl.sh_gate = {put(weights(ts, NEMB, FF)), ts, NEMB, FF, (unsigned) row_bytes(ts, NEMB)}; hl.sh_up = {put(weights(ts, NEMB, FF)), ts, NEMB, FF, (unsigned) row_bytes(ts, NEMB)};
    hl.sh_down = {put(weights(ts, FF, NEMB)), ts, FF, NEMB, (unsigned) row_bytes(ts, FF)}; up(d_l, &hl, sizeof hl);
}

// one step: logits lg [nt][NE + 1], input xm [nt][NEMB] -> the experts' output [nt][NEMB]
static std::vector<float> run(bool wide, int nt, int nu, int nn, const std::vector<float> & lg, const std::vector<float> & xm) {
    const int nb = EMU && wide ? 1 : 32;   // blocks; down_t's rows need at least 32
    std::vector<uint8_t> t((size_t) WMAX * TSB, 0xff);   // NaN: a token or slot nobody wrote shows up
    for (int n = 0; n < nt; ++n) { memcpy(&t[(size_t) n * TSB + O_LG], &lg[n * (NE + 1)], (NE + 1) * 4); memcpy(&t[(size_t) n * TSB + O_XM], &xm[n * NEMB], NEMB * 4); }
    if (nb > 1) for (int n = 0; n < nt; ++n) memset(&t[(size_t) n * TSB + O_H], 0, SLOTS * 2 * FF * 4);   // the first launch's down step may read h early
    up(d_tok, t.data(), t.size());
    Glob g; memset(&g, 0, sizeof g);
    g.n_layer = 1; g.n_expert = NE; g.n_used = nu; g.n_norm = nn; g.ncb = nb; g.tsb = TSB; g.in = d_in;
    g.logits_r = (float *) (d_tok + O_LG); g.xm = (float *) (d_tok + O_XM); g.ffn_out = (float *) (d_tok + O_OUT); g.h = (float *) (d_tok + O_H);
#ifdef AE_EMU
    r4::gk = g; r8::gk8 = g;
#else
    if (wide) CK(hipMemcpyToSymbol(HIP_SYMBOL(r8::gk8), &g, sizeof g)); else CK(hipMemcpyToSymbol(HIP_SYMBOL(r4::gk), &g, sizeof g));
#endif
    // the engine has a grid barrier between gate / up and down; here the second launch reads what every block of the first one wrote
    for (int i = 0; i < (nb > 1 ? 2 : 1); ++i) { if (wide) RUN((step8_k), nb, 256, nt, d_l); else RUN((step4_k), nb, 256, nt, d_l); }
    down(t.data(), d_tok, t.size());
    std::vector<float> o((size_t) nt * NEMB); for (int n = 0; n < nt; ++n) memcpy(&o[n * NEMB], &t[(size_t) n * TSB + O_OUT], NEMB * 4);
    for (int n = nt; n < WMAX; ++n) for (int i = 0; i < NEMB * 4; ++i) if (t[(size_t) n * TSB + O_OUT + i] != 0xff) { printf("FAIL: wrote token %d of %d\n", n, nt); ++g_bad; return o; }
    return o;
}

static unsigned long long g_sum = 1469598103934665603ull;   // FNV-1a over the results with up to 8 experts
static void test(bool wide, int nt, int nu, bool alike) {
    std::normal_distribution<float> nd; std::vector<float> lg((size_t) nt * (NE + 1)), xm((size_t) nt * NEMB);
    for (int n = 0; n < nt; ++n) {
        for (int e = 0; e <= NE; ++e) lg[n * (NE + 1) + e] = alike && n ? lg[e] + 0.3f * nd(g_rng) : 1.5f * nd(g_rng);   // alike: the tokens share most experts
        for (int i = 0; i < NEMB; ++i) xm[n * NEMB + i] = nd(g_rng);
    }
    const std::vector<float> all = run(wide, nt, nu, nu, lg, xm);
    if (nu <= 8) {
        for (float v : all) if (!std::isfinite(v)) { printf("FAIL: not a number\n"); ++g_bad; return; }
        const unsigned char * p = (const unsigned char *) all.data(); for (size_t i = 0; i < all.size() * 4; ++i) g_sum = (g_sum ^ p[i]) * 1099511628211ull;
        return;
    }
    const std::vector<float> a = run(wide, nt, 8, nu, lg, xm);
    std::vector<float> lb = lg; std::vector<double> share(nt);
    for (int n = 0; n < nt; ++n) {
        float * x = &lb[n * (NE + 1)]; int o[NE]; std::iota(o, o + NE, 0); std::stable_sort(o, o + NE, [&](int i, int j) { return x[i] > x[j]; });
        double s = 0, r = 0; for (int j = 0; j < nu; ++j) { const double e = exp((double) x[o[j]] - x[o[0]]); s += e; if (j >= 8) r += e; }
        share[n] = r / s; for (int j = 0; j < 8; ++j) x[o[j]] = -1e30f; x[NE] = -1e30f;
    }
    const std::vector<float> b = run(wide, nt, nu - 8, nu - 8, lb, xm);
    double worst = 0, part = 1;
    for (int n = 0; n < nt; ++n) {
        double e = 0, m = 0, q = 0;
        for (int i = 0; i < NEMB; ++i) { const double w = a[n * NEMB + i] + share[n] * b[n * NEMB + i], d = all[n * NEMB + i] - w; e += d * d; m += w * w; q += share[n] * share[n] * b[n * NEMB + i] * b[n * NEMB + i]; }
        worst = std::max(worst, std::isfinite(e) && m > 0 ? sqrt(e / m) : 1e9); part = std::min(part, sqrt(q / m));
    }
    if (!(worst < 3e-6) || part < 1e-2) { printf("FAIL %s: %d tokens, %d experts, types %d / %d, alike %d: off by %.2e (the experts after the 8th: %.2f of the output)\n", wide ? "decode8" : "decode", nt, nu, hl.te_d, hl.sh_down.type, alike, worst, part); ++g_bad; }
}

int main(int argc, char ** argv) {
#ifdef AE_EMU
    g_order = argc > 1 ? atoi(argv[1]) : 0;
#endif
    const int part = argc > 3 ? atoi(argv[2]) : 0, parts = argc > 3 ? atoi(argv[3]) : 1;
    open_device((size_t) 64 << 20);
    int n = 0, i = 0; const int types[4][2] = {{k::HQ3, k::Q8_0R}, {k::IQ4_XS, k::Q8_0R}, {k::Q4_K, k::Q4_K}, {k::HQ3, k::Q4_K}};
    for (auto & t : types) for (int wide = 0; wide < 2; ++wide) {
        if (i++ % parts != part) continue;
        g_rng.seed(100 + i); setup(t[0], t[1]);
        for (int nt : wide ? std::vector<int>{5, 8} : std::vector<int>{1, 2, 3, 4}) for (int nu : {6, 8, 9, 12, 16}) { if (EMU && wide && nt == 5 && nu != 12) continue; test(wide, nt, nu, (nt + nu) % 2); ++n; }
    }
    printf("expert step: %d cases, %d failed, checksum of the results with up to 8 experts %016llx\n%s\n", n, g_bad, g_sum, g_bad ? "FAIL" : "ok");
    return g_bad != 0;
}
