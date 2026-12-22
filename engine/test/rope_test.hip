// Rotary positions with images (Qwen M-RoPE, docs/decisions/ADR-0011): queries, keys and indexer keys of the batched kernels and of both
// megakernels against an f64 reference, for text, for an image in the middle, and for text behind an image. The batched kernels with a table
// that says "text" must give the same bits as without a table.
//   GPU (ask the owner before the first run of a changed kernel):
//     mkdir -p engine/build/emu && python3 engine/test/emu/ref.py engine/build/emu
//     /opt/rocm/bin/hipcc -O3 -std=c++20 --offload-arch=gfx1200 -I engine/src -I engine/build/emu engine/test/rope_test.hip -o engine/build/rope_test
//     tools/gpu_run.sh 60 engine/build/rope_test
//   CPU: engine/test/emu/run.sh
#include "rope.hpp"
#include "harness.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <random>
using namespace mk; using k::KV_F16;

constexpr int NH = 16, NKV = 2, NROT = 64, HDIM = 256, CTX = 2560, QKV = NH * 2 * HDIM + 2 * NKV * HDIM, IDX = (QSA_H + 1) * QSA_D, LD = QKV + IDX;
constexpr float BASE = 1e7f, EPS = 1e-6f;
typedef std::array<int, 3> P3;

__global__ __launch_bounds__(256) void prep4_k(int nt, const LayerD * l, int pos0, int roff) { r4::attn_prep(nt, *l, pos0, roff); __syncthreads(); r4::qsa_prep(nt, *l, pos0, roff); }
__global__ __launch_bounds__(256) void prep8_k(int nt, const LayerD * l, int pos0, int roff) { r8::attn_prep8(nt, *l, pos0, roff); __syncthreads(); r8::qsa_prep8(nt, *l, pos0, roff); }

// rms norm, weights, rotation of the first NROT values: frequency i of 32 turns by component i % 3 of the position
static std::vector<double> ref(const double * x, const float * w, int d, P3 p) {
    double s = 0; for (int i = 0; i < d; ++i) s += x[i] * x[i];
    const double inv = 1.0 / sqrt(s / d + EPS); std::vector<double> v(d); for (int i = 0; i < d; ++i) v[i] = x[i] * inv * w[i];
    std::vector<double> o = v;
    for (int i = 0; i < NROT / 2; ++i) { const double th = p[i % 3] * pow((double) BASE, -2.0 * i / NROT), c = cos(th), n = sin(th); o[i] = v[i] * c - v[i + 32] * n; o[i + 32] = v[i] * n + v[i + 32] * c; }
    return o;
}
static double g_worst = 0;
static void cmp(const char * what, const std::vector<double> & w, const float * g, double tol) {
    double e = 0, m = 0; for (size_t i = 0; i < w.size(); ++i) { e += (g[i] - w[i]) * (g[i] - w[i]); m += w[i] * w[i]; }
    const double r = std::isfinite(e) ? sqrt(e / m) : 1e9; g_worst = std::max(g_worst, r);
    if (!(r < tol)) { if (++g_bad < 10) printf("FAIL %s: off by %.2e\n", what, r); }
}
static std::vector<float> halves(const __half * d, size_t n) { std::vector<__half> h(n); down(h.data(), d, n * 2); std::vector<float> f(n); for (size_t i = 0; i < n; ++i) f[i] = __half2float(h[i]); return f; }

enum { BATCH, MEGA, MEGA8 };
struct Res { std::vector<float> q, k, kp, iq; };
// n tokens at cache position pos0; at(p): rotary position of cache position p; use_table: hand the batched kernels a table
template <class F> static Res run(int path, int pos0, int n, F at, bool table, unsigned seed, int depth_of_last = -1) {
    std::mt19937 rng(seed); std::normal_distribution<float> nd; release();
    std::vector<float> x((size_t) n * LD), w(HDIM), raw((size_t) QSA_RAW * QSA_D); for (auto & v : x) v = nd(rng); for (auto & v : w) v = 1.f + 0.2f * nd(rng); for (auto & v : raw) v = nd(rng);
    std::vector<__half> rh(raw.size()); for (size_t i = 0; i < raw.size(); ++i) { rh[i] = __float2half(raw[i]); raw[i] = __half2float(rh[i]); }
    float * nw = A<float>(HDIM); up(nw, w.data(), HDIM * 4);
    uint8_t * kc = A<uint8_t>((size_t) CTX * NKV * 512), * vc = A<uint8_t>((size_t) CTX * NKV * 512);
    __half * kp = A<__half>((size_t) CTX / 4 * QSA_D), * kraw = A<__half>(rh.size()); up(kraw, rh.data(), rh.size() * 2);
    Res r; r.q.resize((size_t) n * NH * HDIM); r.iq.resize((size_t) n * QSA_H * QSA_D);
    const int pf = pos0 / 4, np = (pos0 + n) / 4 - pf; const bool tree = depth_of_last >= 0;
    if (path == BATCH) {
        float * d = A<float>(x.size()), * q = A<float>(r.q.size()); up(d, x.data(), x.size() * 4);
        std::vector<int> t; for (int p = pos0 - 3; p < pos0 + n; ++p) for (int c : at(std::max(p, 0))) t.push_back(c);
        int * td = A<int>(t.size()); up(td, t.data(), t.size() * 4); const int * rp = table ? td + 9 : nullptr;
        RUN((rb::attn_prep_k), dim3(n, NH + 2 * NKV), 256, d, LD, nw, nw, q, kc, vc, KV_F16, KV_F16, pos0, NH, NKV, NROT, BASE, EPS, rp);
        if (np > 0) RUN((rb::qsa_pool_update_k), np, 128, d + QKV, LD, nw, kp, kraw, pos0, n, pf, np, NROT, BASE, EPS, rp);
        RUN((rb::qsa_q_norm_rope_k), n * QSA_H, 128, d + QKV, LD, nw, pos0, n, NROT, BASE, EPS, rp);
        down(r.q.data(), q, r.q.size() * 4); std::vector<float> back(x.size()); down(back.data(), d, x.size() * 4);
        for (int i = 0; i < n; ++i) memcpy(&r.iq[(size_t) i * QSA_H * QSA_D], &back[(size_t) i * LD + QKV], QSA_H * QSA_D * 4);
    } else {
        const size_t tsb = ((size_t) (LD + NH * HDIM) * 4 + 4095) / 4096 * 4096; const int nb = 4;
        uint8_t * tk = A<uint8_t>(tsb * WMAX); std::vector<uint8_t> h(tsb * WMAX, 0xff); for (int i = 0; i < n; ++i) memcpy(&h[i * tsb], &x[(size_t) i * LD], LD * 4); up(tk, h.data(), h.size());
        LayerD l{}; l.q_norm = l.k_norm = l.idx_qn = l.idx_kn = nw; l.kc = kc; l.vc = vc; l.idx_kp = kp; l.idx_kraw = kraw; LayerD * dl = A<LayerD>(1); up(dl, &l, sizeof l);
        std::vector<Inputs> in(1); memset(in.data(), 0, sizeof(Inputs)); in[0].pos = pos0; in[0].nt = n; in[0].is_tree = tree; for (int i = 0; i < n; ++i) in[0].depth[i] = i; if (tree) in[0].depth[n - 1] = depth_of_last;
        Inputs * di = A<Inputs>(1); up(di, in.data(), sizeof(Inputs));
        Glob g; memset(&g, 0, sizeof g); g.n_layer = 1; g.n_head = NH; g.n_kv = NKV; g.n_rot = NROT; g.kv_k = g.kv_v = KV_F16; g.eps = EPS; g.rope_base = BASE; g.ncb = nb; g.tsb = tsb; g.in = di;
        g.big = (float *) tk; g.idx_buf = (float *) tk + QKV; g.qbuf = (float *) tk + LD; g.idx_hist = A<unsigned>(256);
#ifdef AE_EMU
        r4::gk = g; r8::gk8 = g;
#else
        if (path == MEGA8) CK(hipMemcpyToSymbol(HIP_SYMBOL(r8::gk8), &g, sizeof g)); else CK(hipMemcpyToSymbol(HIP_SYMBOL(r4::gk), &g, sizeof g));
#endif
        const int roff = at(pos0)[0] - pos0;
        if (path == MEGA8) RUN((prep8_k), nb, 256, n, dl, pos0, roff); else RUN((prep4_k), nb, 256, n, dl, pos0, roff);
        down(h.data(), tk, h.size());
        for (int i = 0; i < n; ++i) { memcpy(&r.q[(size_t) i * NH * HDIM], &h[i * tsb + LD * 4], NH * HDIM * 4); memcpy(&r.iq[(size_t) i * QSA_H * QSA_D], &h[i * tsb + QKV * 4], QSA_H * QSA_D * 4); }
    }
    r.k = halves((__half *) kc + (size_t) pos0 * NKV * HDIM, (size_t) n * NKV * HDIM);
    if (np > 0 && !tree) r.kp = halves(kp + (size_t) pf * QSA_D, (size_t) np * QSA_D);
    // the reference; the kernels' f32 angle (position * powf) loses about 1e-7 of itself
    const double tol = 2e-5 + 2e-7 * pos0;
    auto rot = [&](int i) { return tree && i == n - 1 ? at(pos0 + depth_of_last) : at(pos0 + i); };
    auto dbl = [&](const float * p, int d) { return std::vector<double>(p, p + d); };
    for (int i = 0; i < n; ++i) {
        const float * b = &x[(size_t) i * LD];
        for (int j = 0; j < NH; ++j) cmp("query", ref(dbl(b + j * 2 * HDIM, HDIM).data(), w.data(), HDIM, rot(i)), &r.q[((size_t) i * NH + j) * HDIM], tol);
        for (int j = 0; j < NKV; ++j) cmp("key", ref(dbl(b + NH * 2 * HDIM + j * HDIM, HDIM).data(), w.data(), HDIM, rot(i)), &r.k[((size_t) i * NKV + j) * HDIM], 5e-4);
        if (path == BATCH || pf > QSA_TOPP) for (int j = 0; j < QSA_H; ++j) cmp("indexer query", ref(dbl(b + QKV + j * QSA_D, QSA_D).data(), w.data(), QSA_D, rot(i)), &r.iq[((size_t) i * QSA_H + j) * QSA_D], tol);
    }
    for (int p = 0; p < (int) r.kp.size() / QSA_D; ++p) {
        std::vector<double> m(QSA_D, 0.0);
        for (int j = 0; j < 4; ++j) { const int c = (pf + p) * 4 + j; for (int d = 0; d < QSA_D; ++d) m[d] += 0.25 * (c >= pos0 ? x[(size_t) (c - pos0) * LD + QKV + QSA_H * QSA_D + d] : raw[(size_t) (c & (QSA_RAW - 1)) * QSA_D + d]); }
        cmp("pooled key", ref(m.data(), w.data(), QSA_D, at((pf + p) * 4)), &r.kp[(size_t) p * QSA_D], 5e-4);
    }
    return r;
}

int main(int argc, char ** argv) {
#ifdef AE_EMU
    g_order = argc > 1 ? atoi(argv[1]) : 0;
#endif
    (void) argc; (void) argv; open_device((size_t) 64 << 20);
    auto text = [](int p) { return P3{p, p, p}; };
    // an image of gw x gh tokens at cache position p0, as ae_engine::batch_rope lays it out
    auto image = [](int p0, int gw, int gh) { return [=](int p) {
        if (p < p0) return P3{p, p, p};
        const int k = p - p0; if (k < gw * gh) return P3{p0, p0 + k / gw, p0 + k % gw};
        const int q = p - gw * gh + std::max(gw, gh); return P3{q, q, q}; }; };
    int cases = 0; unsigned seed = 1;
    for (int pos0 : {0, 5, 130}) for (int n : {1, 3, 8, 21}) {
        const Res a = run(BATCH, pos0, n, text, false, seed, -1), b = run(BATCH, pos0, n, text, true, seed, -1); ++seed; cases += 2;
        if (a.q != b.q || a.k != b.k || a.kp != b.kp || a.iq != b.iq) { ++g_bad; printf("FAIL: a table of text positions changes the bits (position %d, %d tokens)\n", pos0, n); }
    }
    for (int pos0 : {0, 17, 30, 42, 47, 48, 49, 51}) for (int n : {2, 13, 40}) { run(BATCH, pos0, n, image(20, 7, 4), true, seed++); run(BATCH, pos0, n, image(18, 3, 11), true, seed++); cases += 2; }
    for (int pos0 : {52, 53, 55, 200, 2060, 2063}) {   // the megakernels: text, no offset and behind the image
        for (int n = 1; n <= TMAX; ++n) { run(MEGA, pos0, n, text, false, seed++); run(MEGA, pos0, n, image(20, 7, 4), false, seed++); cases += 2; }
        for (int n : {1, 5, 8}) { run(MEGA8, pos0, n, text, false, seed++); run(MEGA8, pos0, n, image(20, 7, 4), false, seed++); cases += 2; }
        run(MEGA8, pos0, 6, image(20, 7, 4), false, seed++, 3); ++cases;   // a draft tree: the last node sits at depth 3
    }
    printf("rotary positions: %d cases, %d failed, worst relative error %.1e\n%s\n", cases, g_bad, g_worst, g_bad ? "FAIL" : "ok");
    return g_bad != 0;
}
