// pattn::pattn_k on the CPU emulator against an f64 reference: usage t_pattn <part> <parts>
#include "pattn.hpp"
using namespace k;
constexpr int HD = 256, NH = 16, NKV = 2;
static void put(uint8_t * row, int t, std::mt19937 & rng, float * dec) {
    auto sc = [&](int g) { __half h; memcpy(&h, row + 2 * g, 2); return __half2float(h); };
    auto set = [&](int i, float f) { __half h = __float2half(f); memcpy(row + 2 * i, &h, 2); };
    const float u = 0.2f + (rng() % 1000) * 0.0008f;
    if (t == KV_Q8) { for (int g = 0; g < 8; ++g) set(g, (0.2f + (rng() % 1000) * 0.0008f) / 127.f); for (int i = 0; i < HD; ++i) { const int q = (int) (rng() % 255) - 127; row[16 + i] = (uint8_t) q; dec[i] = sc(i / 32) * q; } }
    else if (t == KV_Q4) { for (int g = 0; g < 8; ++g) set(g, (rng() & 1 ? 1 : -1) * (0.2f + (rng() % 1000) * 0.0008f) / 8.f);
        for (int i = 0; i < HD; ++i) { const int q = rng() % 16; uint8_t & b = row[16 + i / 2]; b = i & 1 ? (b & 15) | q << 4 : q; dec[i] = sc(i / 32) * (q - 8); } }
    else for (int i = 0; i < HD; ++i) { set(i, u * ((int) (rng() % 2001) - 1000) * 0.001f); dec[i] = sc(i); }
}
template <int TK, int TV> static double run(int n, int pos0, int order, bool front, float amp) {
    std::mt19937 rng(n * 1000 + pos0 + 7 * order); const int np = pos0 + n; const unsigned kb = kv_row_bytes(TK), vb = kv_row_bytes(TV); const int ld = NH * 2 * HD + 2 * NKV * HD + 3;
    emu::Buf K((size_t) np * NKV * kb, front), V((size_t) np * NKV * vb, front), Q((size_t) n * NH * HD * 4, front), X((size_t) n * ld * 4, front), O((size_t) n * NH * HD * 4, front);
    std::vector<float> kd((size_t) np * NKV * HD), vd(kd.size()); std::normal_distribution<float> nd(0, amp);
    for (int r = 0; r < np * NKV; ++r) { put(K.as<uint8_t>() + (size_t) r * kb, TK, rng, &kd[(size_t) r * HD]); put(V.as<uint8_t>() + (size_t) r * vb, TV, rng, &vd[(size_t) r * HD]); }
    for (int i = 0; i < n * NH * HD; ++i) { Q.as<float>()[i] = nd(rng); O.as<float>()[i] = NAN; } for (int i = 0; i < n * ld; ++i) X.as<float>()[i] = nd(rng);
    emu::launch(dim3(NKV, (n + pattn::TOK - 1) / pattn::TOK), 256, order, [&] { pattn::pattn_k<TK, TV>(Q.as<float>(), K.as<uint8_t>(), V.as<uint8_t>(), X.as<float>(), ld, O.as<float>(), pos0, n, NH, NKV); });
    double worst = 0; std::vector<double> s(np), o(HD);
    for (int t = 0; t < n; ++t) for (int h = 0; h < NH; ++h) {
        const float * q = Q.as<float>() + ((size_t) t * NH + h) * HD; const int g = h / 8; double m = -1e300, l = 0; std::fill(o.begin(), o.end(), 0.);
        for (int p = 0; p <= pos0 + t; ++p) { double a = 0; const float * kk = &kd[((size_t) p * NKV + g) * HD]; for (int d = 0; d < HD; ++d) a += (double) q[d] / 16. * kk[d]; s[p] = a; m = std::max(m, a); }
        for (int p = 0; p <= pos0 + t; ++p) { const double e = exp(s[p] - m); l += e; const float * v = &vd[((size_t) p * NKV + g) * HD]; for (int d = 0; d < HD; ++d) o[d] += e * v[d]; }
        for (int d = 0; d < HD; ++d) { const double r = o[d] / l / (1 + exp(-(double) X.as<float>()[(size_t) t * ld + h * 2 * HD + HD + d])), e = fabs(O.as<float>()[((size_t) t * NH + h) * HD + d] - r); if (!(e <= worst)) worst = e; }
    }
    return worst;
}
int main(int argc, char ** argv) {
    const int part = argc > 1 ? atoi(argv[1]) : 0, parts = argc > 2 ? atoi(argv[2]) : 1; int bad = 0, c = 0; double w = 0;
    for (int n : {1, 2, 3, 15, 16, 17, 33, 47}) for (int pos0 : {0, 1, 30, 31, 32, 129, 500}) {
        if (c++ % parts != part) continue;
        const int ord = c % 3; const bool fr = c & 1; const float amp = c % 4 == 0 ? 6.f : 1.5f;
        const double e[4] = {run<KV_Q8, KV_Q4>(n, pos0, ord, fr, amp), run<KV_Q8, KV_Q8>(n, pos0, (ord + 1) % 3, !fr, amp), run<KV_F16, KV_F16>(n, pos0, ord, fr, amp), run<KV_Q4, KV_Q4>(n, pos0, ord, !fr, amp)};
        for (double x : e) { w = std::max(w, x); if (!(x < 4e-3)) { ++bad; printf("n %d pos0 %d: q8/q4 %.1e q8/q8 %.1e f16 %.1e q4/q4 %.1e\n", n, pos0, e[0], e[1], e[2], e[3]); break; } }
    }
    printf("part %d: %d cases, worst error %.2e %s\n", part, c, w, bad ? "FAIL" : "ok"); return bad;
}
