// Expert routing with fewer or more experts per token (docs/decisions/ADR-0009, ADR-0010): route() / route8() of the decode kernels and topk_k of the batched path,
// copied out of the engine's sources by emu/ref.py, against a plain sort on the host. Every launch is two blocks with a few KB of input.
//   GPU (ask the owner before the first run of a changed kernel):
//     mkdir -p engine/build/emu && python3 engine/test/emu/ref.py engine/build/emu
//     /opt/rocm/bin/hipcc -O3 -std=c++20 --offload-arch=gfx1200 -I engine/src -I engine/build/emu engine/test/route_test.hip -o engine/build/route_test
//     tools/gpu_run.sh 60 engine/build/route_test
//   CPU: engine/test/emu/run.sh
#include "route.hpp"
#include "harness.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
using namespace mk;

constexpr int NE = 256, NL = 3, IL = 1, MAXU = WMAX * MAXK + 1, TSB = 4096;   // the routing is tested as layer IL of NL; TSB: bytes between two tokens' logits
struct Out {   // a block's routing result, copied out of its LDS
    int nu, ids[WMAX][MAXK]; float w[WMAX][MAXK + 1]; int umask[MAXU], uslot[MAXU][WMAX]; const uint8_t * ug[MAXU], * ud[MAXU];
};

template <bool WIDE> __global__ __launch_bounds__(256) void route_k(int nt, const LayerD * l, Out * out) {
    auto copy = [&](auto & s, int nu) {
        if (threadIdx.x != 0) return;
        Out & o = out[blockIdx.x]; o.nu = s.nu;
        for (int n = 0; n < nt; ++n) { for (int k = 0; k < nu; ++k) o.ids[n][k] = (int) s.ids[n][k]; for (int k = 0; k <= nu; ++k) o.w[n][k] = s.wts[n][k]; }
        for (int u = 0; u <= s.nu; ++u) {   // not the entries the routing leaves unset: slots of tokens that do not use expert u, the shared expert's ug
            o.umask[u] = (int) s.umask[u]; o.ud[u] = s.ud[u]; if (u < s.nu) o.ug[u] = s.ug[u];
            for (int n = 0; n < nt; ++n) if (s.umask[u] >> n & 1) o.uslot[u][n] = (int) s.uslot[u][n];
        }
    };
    if constexpr (WIDE) { r8::route8(nt, IL, *l); copy(r8::s, r8::gl().n_used); }
    else { r4::route(nt, IL, *l); copy(r4::s, r4::gl().n_used); }
}

struct Best { int id[16]; float w[16], shared; };   // the nn best experts of a token (higher logit first, then the lower id), softmax over these nn
static Best best(const float * lg, int nn) {
    int o[NE]; std::iota(o, o + NE, 0); std::stable_sort(o, o + NE, [&](int a, int b) { return lg[a] > lg[b]; });
    double sum = 0; for (int j = 0; j < nn; ++j) sum += exp((double) lg[o[j]] - lg[o[0]]);
    Best b{}; for (int j = 0; j < nn; ++j) { b.id[j] = o[j]; b.w[j] = (float) (exp((double) lg[o[j]] - lg[o[0]]) / sum); }
    b.shared = (float) (1 / (1 + exp(-(double) lg[NE]))); return b;
}
static bool near(float a, float b) { return fabsf(a - b) <= 2e-6f * fabsf(b) + 1e-9f; }

static std::mt19937 g_rng(11);
static void logits(float * x, int kind) {   // 0: spread out, 1: steps of 0.5 (many ties), 2: nearly flat, 3: all equal
    std::normal_distribution<float> nd(0.f, kind == 2 ? 0.05f : 1.5f);
    for (int i = 0; i <= NE; ++i) x[i] = kind == 3 ? 1.25f : kind == 1 ? roundf(nd(g_rng) * 2.f) / 2.f : nd(g_rng);
}

struct Dev { float * lg; unsigned * counts; Inputs * in; const uint8_t ** gtab, ** dtab; uint8_t * sim, * vram; LayerD * l; Out * out; int * ids; float * w; };
static Dev d; static LayerD hl; static std::vector<const uint8_t *> hg(NE), hd(NE); static std::vector<uint8_t> hsim(NL * NE * 8), hvram(NL * NE);

static void setup() {   // what does not change between the launches
    d = {A<float>(WMAX * TSB / 4), A<unsigned>(NL * NE), A<Inputs>(1), A<const uint8_t *>(NE), A<const uint8_t *>(NE), A<uint8_t>(NL * NE * 8), A<uint8_t>(NL * NE),
         A<LayerD>(1), A<Out>(2), A<int>(WMAX * MAXK), A<float>(WMAX * (MAXK + 1))};
    for (int e = 0; e < NE; ++e) { hg[e] = (const uint8_t *) (uintptr_t) (0x10000 + e * 64); hd[e] = (const uint8_t *) (uintptr_t) (0x90000 + e * 64); }   // only compared
    for (int i = 0; i < NL * NE; ++i) {   // 8 different neighbors, never the expert itself
        hvram[i] = g_rng() % 2; int k = 0;
        while (k < 8) { const uint8_t c = g_rng() % NE; if (c != i % NE && std::find(&hsim[i * 8], &hsim[i * 8] + k, c) == &hsim[i * 8] + k) hsim[i * 8 + k++] = c; }
    }
    hl = {}; hl.gtab = d.gtab; hl.dtab = d.dtab; hl.sh_down.d = (const uint8_t *) (uintptr_t) 0xf0000;
    up(d.gtab, hg.data(), NE * 8); up(d.dtab, hd.data(), NE * 8); up(d.sim, hsim.data(), hsim.size()); up(d.vram, hvram.data(), hvram.size()); up(d.l, &hl, sizeof hl);
}

// nu experts run, weights over the best nn (0: the field left at 0). cold / budget: route8's modes that swap or drop experts of the tokens after the first
static void test(bool wide, int nt, int nu, int nn, int kind, int cold = 0, int budget = 0) {
    std::vector<float> lg(WMAX * TSB / 4, NAN); for (int n = 0; n < nt; ++n) logits(&lg[n * TSB / 4], kind);
    std::vector<unsigned> cnt(NL * NE, 0); std::vector<Out> o(2); memset(o.data(), 0x5a, 2 * sizeof(Out)); up(d.out, o.data(), 2 * sizeof(Out));
    up(d.lg, lg.data(), lg.size() * 4); up(d.counts, cnt.data(), cnt.size() * 4);
    Glob g; memset(&g, 0, sizeof g);
    g.n_layer = NL; g.n_expert = NE; g.n_used = nu; g.n_norm = nn; g.tsb = TSB; g.logits_r = d.lg; g.counts = d.counts; g.in = d.in;
    if (cold || budget) { g.sere_sim = d.sim; g.sere_vram = d.vram; g.sere_cold = cold; g.moe_budget = budget; }
#ifdef AE_EMU
    r4::gk = g; r8::gk8 = g;
#else
    if (wide) CK(hipMemcpyToSymbol(HIP_SYMBOL(r8::gk8), &g, sizeof g)); else CK(hipMemcpyToSymbol(HIP_SYMBOL(r4::gk), &g, sizeof g));
#endif
    if (wide) RUN((route_k<true>), 2, 256, nt, d.l, d.out); else RUN((route_k<false>), 2, 256, nt, d.l, d.out);
    down(o.data(), d.out, 2 * sizeof(Out)); down(cnt.data(), d.counts, cnt.size() * 4);
    static Inputs in; down(&in, d.in, sizeof in);

    int bad = 0; const Out & r = o[0]; const int mm = std::max(nu, nn);
    bad += memcmp(&o[0], &o[1], sizeof(Out)) != 0;   // every block computes the same thing
    unsigned mask[NE] = {}, use[NE] = {};
    for (int n = 0; n < nt; ++n) {
        const Best b = best(&lg[n * TSB / 4], mm); const bool moved = (cold && n > 0) || (cold > 1) || (budget && n > 0);
        float sum = 0.f, want = 0.f; int live = 0;
        for (int k = 0; k < nu; ++k) {
            const int e = r.ids[n][k]; const float w = r.w[n][k];
            sum += w; want += b.w[k]; live += w > 0.f;
            if (!moved) bad += e != b.id[k] || !near(w, b.w[k]);
            else if (cold && w > 0.f && !hvram[IL * NE + e]) {   // still in RAM: an own expert none of whose neighbors is in VRAM
                bool own = false, nb = false; for (int j = 0; j < nu; ++j) own |= b.id[j] == e; for (int j = 0; j < 8; ++j) nb |= hvram[IL * NE + hsim[(IL * NE + e) * 8 + j]];
                bad += !own || nb;
            }
            bad += in.ids[n][IL * MAXK + k] != e;
            if (w > 0.f || !wide) { mask[e] |= 1u << n; ++use[e]; }
        }
        bad += !near(r.w[n][nu], b.shared);
        if (live) bad += fabsf(sum - want) > 1e-5f * want;   // swapped or dropped experts leave a token's total weight as it was
    }
    int u = 0;   // the union in id order
    for (int e = 0; e < NE; ++e) {
        bad += cnt[IL * NE + e] != use[e] || cnt[e] || cnt[2 * NE + e];
        if (!mask[e]) continue;
        if (u < r.nu) {
            bad += (unsigned) r.umask[u] != mask[e] || r.ug[u] != hg[e] || r.ud[u] != hd[e];
            for (int n = 0; n < nt; ++n) if (mask[e] >> n & 1) bad += r.uslot[u][n] < 0 || r.uslot[u][n] >= nu || r.ids[n][r.uslot[u][n]] != e;
        }
        ++u;
    }
    bad += r.nu != u || (budget && u > std::max(budget, nu));
    if (u == r.nu) { bad += r.umask[u] != (1 << nt) - 1 || r.ud[u] != hl.sh_down.d; for (int n = 0; n < nt; ++n) bad += r.uslot[u][n] != nu; }   // the shared expert

    if (!wide && !cold && !budget) {   // the batched path on the same logits
        std::fill(cnt.begin(), cnt.end(), 0); up(d.counts, cnt.data(), cnt.size() * 4);
        RUN((rb::topk_k), nt, 256, d.lg, TSB / 4, NE, nu, mm, d.ids, d.w, d.counts);
        int ids[WMAX * MAXK]; float w[WMAX * (MAXK + 1)]; down(ids, d.ids, sizeof(int) * nt * nu); down(w, d.w, sizeof(float) * nt * (nu + 1)); down(cnt.data(), d.counts, cnt.size() * 4);
        for (int n = 0; n < nt; ++n) {
            const Best b = best(&lg[n * TSB / 4], mm);
            for (int k = 0; k < nu; ++k) bad += ids[n * nu + k] != b.id[k] || !near(w[n * (nu + 1) + k], b.w[k]);
            bad += !near(w[n * (nu + 1) + nu], b.shared);
        }
        for (int e = 0; e < NE; ++e) bad += cnt[e] != use[e];
    }
    if (bad) { printf("FAIL %s: %d tokens, %d experts, weights over %d, logits %d, cold %d, budget %d: %d errors\n", wide ? "route8" : "route", nt, nu, mm, kind, cold, budget, bad); ++g_bad; }
}

int main(int argc, char ** argv) {
#ifdef AE_EMU
    g_order = argc > 1 ? atoi(argv[1]) : 0;
#endif
    open_device((size_t) 1 << 20); setup();
    int n = 0;
    for (int wide = 0; wide < 2; ++wide) for (int nt = 1; nt <= (wide ? WMAX : TMAX); ++nt) for (int nu = 1; nu <= MAXK; ++nu) for (int nn : {0, 8, 16}) test(wide, nt, nu, nn, n++ % 4);
    printf("routing: %d cases, %d failed\n", n, g_bad); fflush(stdout);
    int m = 0; const int before = g_bad;
    if (!g_bad) for (int nt = 2; nt <= WMAX; ++nt) for (int nu : {16, 8, 6, 1}) for (int nn : {8, 16}) {
        test(true, nt, nu, nn, m++ % 4, 1); test(true, nt, nu, nn, m++ % 4, 2); test(true, nt, nu, nn, m++ % 4, 0, nu); test(true, nt, nu, nn, m++ % 4, 0, nu + 5);
    }
    printf("swapped and dropped experts: %d cases, %d failed\n%s\n", m, g_bad - before, g_bad ? "FAIL" : "ok");
    return g_bad != 0;
}
