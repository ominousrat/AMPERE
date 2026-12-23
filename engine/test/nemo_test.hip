// NemoChonk kernels (engine/src/nemo_kernels.hip) against f64 references on random data. Small, finite launches, one at a time.
//   GPU: engine/build_nemo.sh test && tools/gpu_run.sh 60 engine/build/nemo_test        CPU emulator: engine/build_nemo.sh emu
#include "nemo_kernels.hip"
#include "harness.hpp"
#include <algorithm>
#include <cmath>
#include <random>
using namespace nk;
#ifdef AE_EMU
static hipStream_t g_st;
static void settle(const char *) {}
#endif
static std::mt19937 rng(5);
typedef std::vector<float> V; typedef std::vector<double> W;
static V rnd(size_t n, float s = 1.f) { std::normal_distribution<float> d(0.f, s); V v(n); for (auto & x : v) x = d(rng); return v; }
template <class T> static T * put(const std::vector<T> & v) { T * p = A<T>(v.size()); up(p, v.data(), v.size() * sizeof(T)); return p; }
static V get(const float * d, size_t n) { V v(n); down(v.data(), d, n * 4); return v; }
static void cmp(const char * what, const W & w, const V & g, double tol) {
    double e = 0, m = 0; for (size_t i = 0; i < w.size(); ++i) { e += (g[i] - w[i]) * (g[i] - w[i]); m += w[i] * w[i]; }
    const double r = std::isfinite(e) && m > 0 ? sqrt(e / m) : 1e9; const bool ok = r < tol; g_bad += !ok; printf("%-4s %-34s relative error %.1e\n", ok ? "ok" : "FAIL", what, r);
}
static void expect(const char * what, bool ok) { g_bad += !ok; printf("%-4s %s\n", ok ? "ok" : "FAIL", what); }
static double sg(double x) { return 1 / (1 + exp(-x)); }
static double r2(double x) { const double v = std::max(16 * tanh(x / 16), 0.0); return v * v; }

static void t_hc() {
    release(); const int n = 3; V S = rnd(n * 3 * E), u = rnd(n * E), m = rnd(9), w = rnd(3), r0 = rnd(3), r1 = rnd(3), n0 = rnd(E), n1 = rnd(E);
    for (int init = 0; init < 2; ++init) {
        release(); float * dS = put(S), * x0 = A<float>(n * E), * x1 = A<float>(n * E); HcArgs a{}; a.mix = put(m); a.w = put(w); a.r[0] = put(r0); a.r[1] = put(r1); a.nw[0] = put(n0); a.nw[1] = put(n1); a.x[0] = x0; a.x[1] = x1;
        hc_step(g_st, dS, put(u), a, n, 1e-5f, init); settle("hc");
        W s(S.size()), y0(n * E), y1(n * E);
        for (int t = 0; t < n; ++t) for (int d = 0; d < E; ++d) for (int i = 0; i < 3; ++i) {
            double v = w[i] * (double) u[t * E + d]; for (int j = 0; j < 3; ++j) v += m[3 * i + j] * (double) S[(t * 3 + j) * E + d]; s[(t * 3 + i) * E + d] = init ? u[t * E + d] : v; }
        auto rd = [&](const V & r, const V & nw, W & y) { for (int t = 0; t < n; ++t) { double q = 0; for (int d = 0; d < E; ++d) { double v = 0; for (int i = 0; i < 3; ++i) v += r[i] * s[(t * 3 + i) * E + d]; y[t * E + d] = v; q += v * v; }
            for (int d = 0; d < E; ++d) y[t * E + d] *= nw[d] / sqrt(q / E + 1e-5); } };
        rd(r0, n0, y0); rd(r1, n1, y1); cmp(init ? "streams, first layer" : "streams", s, get(dS, s.size()), 1e-6); cmp("  read 1", y0, get(x0, y0.size()), 2e-6); cmp("  read 2", y1, get(x1, y1.size()), 2e-6);
    }
}
static void t_route() {
    for (int kn : {10, 12}) { release(); const int n = 5, k = kn == 10 ? 8 : 12; V lg = rnd(n * RL), b = rnd(NX, 0.1f); int * ids = A<int>(n * k); float * w = A<float>(n * k);
        route(g_st, put(lg), put(b), kn, k, 3.16f, ids, w, n); settle("route"); std::vector<int> gi(n * k); down(gi.data(), ids, gi.size() * 4); W ww(n * k); bool ok = true;
        for (int t = 0; t < n; ++t) { std::vector<int> o(NX); for (int i = 0; i < NX; ++i) o[i] = i; auto key = [&](int i) { return sg(lg[t * RL + i]) + b[i]; };
            std::sort(o.begin(), o.end(), [&](int x, int y) { return key(x) > key(y); }); double s = 0; for (int i = 0; i < kn; ++i) s += sg(lg[t * RL + o[i]]);
            for (int i = 0; i < k; ++i) { ok &= gi[t * k + i] == o[i]; ww[t * k + i] = sg(lg[t * RL + o[i]]) / s * 3.16; } }
        expect("routed experts", ok); cmp("  their weights", ww, get(w, n * k), 1e-6); }
}
static void t_experts() {
    const double kv[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    for (int mode : {EX_F32, EX_INT8, EX_WIDE}) { const bool wide = mode == EX_WIDE;
        release(); const int ne = 2, n = wide ? (EMU ? 40 : 70) : 6, off0 = 32;   // the matrices start 32-byte aligned, rows and blocks at any byte
        std::vector<uint8_t> f(off0 + (size_t) ne * FF * L / 32 * 17 * 2 + 4); for (size_t i = 0; i < f.size(); ++i) f[i] = (uint8_t) rng();
        const size_t MB = (size_t) FF * MX_UP; for (size_t i = off0; i + 4 < f.size(); i += 17) f[i] = (uint8_t) (119 + rng() % 5);      // exponents
        auto val = [&](size_t base, size_t rb, int r, int c) { const uint8_t * b = &f[base + r * rb + c / 32 * 17]; const int j = c % 32; const int q = j < 16 ? b[1 + j] & 15 : b[1 + j - 16] >> 4; return kv[q] * ldexp(1.0, b[0] - 128); };
        uint8_t * df = put(f); V x = rnd(n * RL); std::vector<int> tok, dst; ExJob J{}; std::vector<int> own;
        for (int e = 0; e < ne; ++e) { J.up[e] = df + off0 + e * 2 * MB; J.dn[e] = J.up[e] + MB; J.off[e] = (int) tok.size(); for (int t = 0; t < n; ++t) if (e == 0 || t % 5 != 2) { tok.push_back(t); dst.push_back(t * ne + e); own.push_back(e); } }
        J.off[ne] = (int) tok.size(); ExJob * dj = A<ExJob>(1); up(dj, &J, sizeof J); V zero(n * ne * L, 0.f); float * act = A<float>(tok.size() * FF), * dn = put(zero);
        experts(g_st, dj, ne, put(tok), put(dst), put(x), act, dn, mode); settle("experts");
        W wa(tok.size() * FF), wd(zero.size(), 0.0);
        std::vector<std::vector<double>> U(ne), DN(ne);
        for (int e = 0; e < ne; ++e) { U[e].resize((size_t) FF * L); DN[e].resize((size_t) FF * L); for (int r = 0; r < FF; ++r) for (int c = 0; c < L; ++c) U[e][(size_t) r * L + c] = val(off0 + e * 2 * MB, MX_UP, r, c); for (int r = 0; r < L; ++r) for (int c = 0; c < FF; ++c) DN[e][(size_t) r * FF + c] = val(off0 + e * 2 * MB + MB, MX_DN, r, c); }
        for (size_t i = 0; i < tok.size(); ++i) { const int e = own[i];
            for (int r = 0; r < FF; ++r) { double s = 0; for (int c = 0; c < L; ++c) s += U[e][(size_t) r * L + c] * x[tok[i] * RL + c]; wa[i * FF + r] = r2(s); }
            for (int r = 0; r < L; ++r) { double s = 0; for (int c = 0; c < FF; ++c) s += DN[e][(size_t) r * FF + c] * wa[i * FF + c]; wd[(size_t) dst[i] * L + r] = s; } }
        if (mode != EX_INT8) cmp(wide ? "experts up, matrix cores" : "experts up", wa, get(act, wa.size()), wide ? 2e-3 : 2e-6);
        cmp(mode == EX_INT8 ? "experts up and down, int8" : "  down", wd, get(dn, wd.size()), wide ? 3e-3 : mode ? 1.5e-2 : 3e-6);
    }
    release(); const int n = 3, k = 8; V dn = rnd(n * k * L), w = rnd(n * k), nw = rnd(L); float * x = A<float>(n * L); combine(g_st, put(dn), put(w), put(nw), x, k, n, 1e-5f); settle("combine"); W y(n * L);
    for (int t = 0; t < n; ++t) { double q = 0; for (int d = 0; d < L; ++d) { double v = 0; for (int s = 0; s < k; ++s) v += w[t * k + s] * (double) dn[(size_t) (t * k + s) * L + d]; y[t * L + d] = v; q += v * v; } for (int d = 0; d < L; ++d) y[t * L + d] *= nw[d] / sqrt(q / L + 1e-5); }
    cmp("expert sum and norm", y, get(x, n * L), 2e-6);
    V a = rnd(1000, 8.f); float * da = put(a); act(g_st, da, 1000); settle("act"); W wa; for (float v : a) wa.push_back(r2(v)); cmp("clamped relu squared", wa, get(da, 1000), 1e-6);
}
static void t_gdp() {
    constexpr int GH = nk::GH;
    for (int n : {1, 2, 8, 9}) {
        release(); V q = rnd((size_t) n * GL), cs = rnd(3 * GC), cw = rnd(4 * GC, .5f), s0 = rnd((size_t) GH * GV * GD, .1f), a = rnd(GH, .1f), dt = rnd(GH), nw = rnd(GH * GV); for (auto & v : a) v = -fabsf(v);
        float * st = put(s0), * win = put(cs), * c = A<float>((size_t) n * GC), * o = A<float>(n * GH * GV), * out = A<float>(n * GH * GV);
        gdp(g_st, put(q), win, win, put(cw), st, st, put(a), put(dt), put(nw), c, o, out, n, 1e-5f); settle("gdp");      // in place, as for prompts
        W C((size_t) n * GC), M(s0.begin(), s0.end()), y(n * GH * GV), wn(3 * GC); auto at = [&](int t, int ch) -> double { return t < 0 ? cs[(size_t) (3 + t) * GC + ch] : q[(size_t) t * GL + ch]; };
        for (int t = 0; t < n; ++t) for (int ch = 0; ch < GC; ++ch) { double v = 0; for (int j = 0; j < 4; ++j) v += cw[4 * ch + j] * at(t - 3 + j, ch); C[(size_t) t * GC + ch] = v * sg(v); }
        for (int j = 0; j < 3; ++j) for (int ch = 0; ch < GC; ++ch) wn[(size_t) j * GC + ch] = at(n - 3 + j, ch);
        for (int t = 0; t < n; ++t) for (int v = 0; v < 4 * GH; ++v) { double s = 0; double * p = &C[(size_t) t * GC + v * GD]; for (int i = 0; i < GD; ++i) s += p[i] * p[i]; for (int i = 0; i < GD; ++i) p[i] /= sqrt(s + 1e-6); }
        for (int h = 0; h < GH; ++h) for (int t = 0; t < n; ++t) {
            double * m = &M[(size_t) h * GV * GD]; const double * ct = &C[(size_t) t * GC]; const float * gt = &q[(size_t) t * GL + GC];
            const double dec = exp(a[h] * log1p(exp((double) gt[GH * GV + h] + dt[h]))); for (int i = 0; i < GV * GD; ++i) m[i] *= dec;
            for (int s = 0; s < GR; ++s) { const double * k = ct + (1 + s) * GH * GD + h * GD, * v = ct + 4 * GH * GD + s * GH * GV + h * GV; const double b = sg(gt[GH * GV + GH + s * GH + h]);
                for (int j = 0; j < GV; ++j) { double d = 0; for (int i = 0; i < GD; ++i) d += m[j * GD + i] * k[i]; d = (v[j] - d) * b; for (int i = 0; i < GD; ++i) m[j * GD + i] += d * k[i]; } }
            double ss = 0; double * yo = &y[t * GH * GV + h * GV];
            for (int j = 0; j < GV; ++j) { double d = 0; for (int i = 0; i < GD; ++i) d += m[j * GD + i] * ct[h * GD + i]; const double z = gt[h * GV + j]; yo[j] = d / sqrt(128.0) * z * sg(z); ss += yo[j] * yo[j]; }
            for (int j = 0; j < GV; ++j) yo[j] *= nw[h * GV + j] / sqrt(ss / GV + 1e-5);
        }
        char b[64]; snprintf(b, sizeof b, "recurrence, %d tokens", n); cmp(b, y, get(out, y.size()), 2e-5); cmp("  state", M, get(st, M.size()), 1e-5); cmp("  window", wn, get(win, wn.size()), 1e-7);
    }
}
static void t_attn() {
    const int LDQ = AH * AD + 2 * AD + ID;
    for (int pos0 : {0, 37, 2300}) {
        release(); const int n = 3, ctx = 2560; const bool sp = pos0 > TOPK; V q = rnd(n * LDQ), kn = rnd(ID), kb = rnd(ID), qn = rnd(E), qb = rnd(E), kc = rnd((size_t) ctx * AD), vc = rnd((size_t) ctx * AD), ic = rnd((size_t) ctx * ID);
        auto half = [](V & v) { std::vector<__half> h(v.size()); for (size_t i = 0; i < v.size(); ++i) { h[i] = __float2half(v[i]); v[i] = __half2float(h[i]); } return h; };
        __half * dk = put(half(kc)), * dv = put(half(vc)), * di = put(half(ic)); IdxW iw{put(kn), put(kb), put(qn), put(qb)}; float * dq = put(q);
        kv_store(g_st, dq, LDQ, iw, dk, dv, di, pos0, n, 1e-6f); settle("kv_store");
        W wi; std::vector<__half> gi(n * ID); down(gi.data(), di + (size_t) pos0 * ID, gi.size() * 2); V gf; for (auto h : gi) gf.push_back(__half2float(h));
        for (int t = 0; t < n; ++t) { const float * r = &q[t * LDQ + AH * AD]; double m = 0, v = 0; for (int i = 0; i < ID; ++i) m += r[2 * AD + i]; m /= ID; for (int i = 0; i < ID; ++i) v += (r[2 * AD + i] - m) * (r[2 * AD + i] - m);
            for (int i = 0; i < ID; ++i) { wi.push_back((r[2 * AD + i] - m) / sqrt(v / ID + 1e-6) * kn[i] + kb[i]); ic[(size_t) (pos0 + t) * ID + i] = gf[t * ID + i]; }
            for (int i = 0; i < AD; ++i) { kc[(size_t) (pos0 + t) * AD + i] = __half2float(__float2half(r[i])); vc[(size_t) (pos0 + t) * AD + i] = __half2float(__float2half(r[AD + i])); } }
        cmp("index keys", wi, gf, 1e-3);
        std::vector<std::vector<int>> keep(n); int * sel = nullptr;
        if (sp) {
            V x = rnd(n * E), iq = rnd(n * IH * ID), pw = rnd(n * IH); float * y = A<float>(n * E); idx_q(g_st, put(x), iw, y, n, 1e-6f); settle("idx_q"); W wy;
            for (int t = 0; t < n; ++t) { double m = 0, v = 0; for (int i = 0; i < E; ++i) m += x[t * E + i]; m /= E; for (int i = 0; i < E; ++i) v += (x[t * E + i] - m) * (x[t * E + i] - m); for (int i = 0; i < E; ++i) wy.push_back((x[t * E + i] - m) / sqrt(v / E + 1e-6) * qn[i] + qb[i]); }
            cmp("index query norm", wy, get(y, n * E), 1e-5);
            for (int i = 0; i < IH; ++i) pw[i] = 0.f;      // token 0: all scores equal, the earliest positions must win
            float * sc = A<float>((size_t) n * ctx); sel = A<int>(n * TOPK); idx_select(g_st, put(iq), put(pw), di, sc, sel, pos0, n, ctx); settle("idx_select"); std::vector<int> gs(n * TOPK); down(gs.data(), sel, gs.size() * 4); bool ok = true;
            for (int t = 0; t < n; ++t) { const int np = pos0 + t + 1; std::vector<std::pair<double, int>> s(np); for (int p = 0; p < np; ++p) { double v = 0; for (int h = 0; h < IH; ++h) { double d = 0; for (int i = 0; i < ID; ++i) d += iq[(t * IH + h) * ID + i] * (double) ic[(size_t) p * ID + i]; v += std::max(d, 0.0) * pw[t * IH + h]; } s[p] = {-v, p}; }
                std::sort(s.begin(), s.end()); std::vector<int> w; for (int i = 0; i < TOPK; ++i) w.push_back(s[i].second); std::sort(w.begin(), w.end()); std::vector<int> gg(gs.begin() + t * TOPK, gs.begin() + (t + 1) * TOPK); int diff = 0; for (int p : w) diff += !std::binary_search(gg.begin(), gg.end(), p); ok &= std::is_sorted(gg.begin(), gg.end()) && diff <= (t ? 1 : 0); keep[t] = gg; }
            expect("2048 keys chosen by the indexer", ok);
        } else for (int t = 0; t < n; ++t) for (int p = 0; p <= pos0 + t; ++p) keep[t].push_back(p);
        float * out = A<float>(n * AH * AD); attn(g_st, dq, LDQ, dk, dv, sel, out, pos0, n); settle("attn"); W y;
        for (int t = 0; t < n; ++t) for (int h = 0; h < AH; ++h) { std::vector<double> s; double mx = -1e30; for (int p : keep[t]) { double d = 0; for (int i = 0; i < AD; ++i) d += q[t * LDQ + h * AD + i] * (double) kc[(size_t) p * AD + i]; s.push_back(d / 16); mx = std::max(mx, d / 16); }
            double z = 0; for (auto & v : s) { v = exp(v - mx); z += v; } for (int i = 0; i < AD; ++i) { double v = 0; for (size_t j = 0; j < s.size(); ++j) v += s[j] * vc[(size_t) keep[t][j] * AD + i]; y.push_back(v / z); } }
        char b[64]; snprintf(b, sizeof b, "attention at position %d", pos0); cmp(b, y, get(out, y.size()), 1e-5);
    }
}
int main(int argc, char ** argv) {
#ifdef AE_EMU
    g_emu_order = argc > 2 ? atoi(argv[2]) : 0;
#endif
    const int part = argc > 1 ? atoi(argv[1]) : -1; open_device((size_t) 256 << 20);
    if (part < 0 || part == 0) { t_hc(); t_route(); } if (part < 0 || part == 1) t_experts(); if (part < 0 || part == 2) t_gdp(); if (part < 0 || part == 3) t_attn();
    printf(g_bad ? "%d FAILED\n" : "all ok\n", g_bad); return g_bad ? 1 : 0;
}
