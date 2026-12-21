// emulator check: mattn::attn (proven on the GPU by engine/test/mattn_test.hip) against an f64 reference
#include "mattn.hpp"
using namespace k;
constexpr int HD = 256, G = 8, PS = HD + 4;
__shared__ mattn::Scratch8 g_s;
template <int N, int TK, int TV>
void kern(int nt, int pos0, int p0, int p1, const float * q, const uint8_t * kc, const uint8_t * vc, float * out) {
    const unsigned kb = kv_row_bytes(TK), vb = kv_row_bytes(TV);
    mattn::attn<N, TK, TV>(nt, pos0, p0, p1, [] () -> mattn::Scratch8 & { return g_s; },
        [&](int n, int h) { return q + ((size_t) n * G + h) * HD; }, [&](int p) { return kc + (size_t) p * kb; }, [&](int p) { return vc + (size_t) p * vb; },
        [&](int n, int h) { return out + ((size_t) n * G + h) * PS; }, [] { return false; });
}
static void kv_put(uint8_t * row, int t, std::mt19937 & rng, float * dec) {
    if (t == KV_Q8) { for (int g = 0; g < 8; ++g) { __half h = __float2half((0.2f + (rng() % 100) * 0.008f) / 127.f); memcpy(row + 2 * g, &h, 2); }
        for (int i = 0; i < HD; ++i) { const int q = (int) (rng() % 255) - 127; row[16 + i] = (uint8_t) q; __half h; memcpy(&h, row + 2 * (i / 32), 2); dec[i] = __half2float(h) * q; } }
    else { for (int g = 0; g < 8; ++g) { __half h = __float2half((rng() & 1 ? 1 : -1) * (0.2f + (rng() % 100) * 0.008f) / 8.f); memcpy(row + 2 * g, &h, 2); }
        for (int i = 0; i < HD; ++i) { const int q = rng() % 16; uint8_t & b = row[16 + i / 2]; b = i & 1 ? (b & 15) | q << 4 : q; __half h; memcpy(&h, row + 2 * (i / 32), 2); dec[i] = __half2float(h) * (q - 8); } }
}
int main() {
    std::mt19937 rng(3); int bad = 0;
    for (int c = 0; c < 6; ++c) {
        const int nt = 1 + c % 4, pos0 = 37 * c, np = pos0 + nt;
        emu::Buf K((size_t) np * 272), V((size_t) np * 144), Q(4 * G * HD * 4), O(4 * G * PS * 4);
        std::vector<float> kd(np * HD), vd(np * HD); std::normal_distribution<float> nd(0, 3.f);
        for (int p = 0; p < np; ++p) { kv_put(K.as<uint8_t>() + p * 272, KV_Q8, rng, &kd[p * HD]); kv_put(V.as<uint8_t>() + p * 144, KV_Q4, rng, &vd[p * HD]); }
        for (int i = 0; i < 4 * G * HD; ++i) Q.as<float>()[i] = nd(rng);
        emu::launch(1, 256, c % 3, [&] { kern<4, KV_Q8, KV_Q4>(nt, pos0, 0, np, Q.as<float>(), K.as<uint8_t>(), V.as<uint8_t>(), O.as<float>()); });
        double worst = 0;
        for (int n = 0; n < nt; ++n) for (int h = 0; h < G; ++h) {
            std::vector<double> s(pos0 + n + 1), o(HD, 0.); double m = -1e300, l = 0; const float * q = Q.as<float>() + (n * G + h) * HD;
            for (int p = 0; p <= pos0 + n; ++p) { double a = 0; for (int d = 0; d < HD; ++d) a += (double) (_Float16) (q[d] / 16.f) * (_Float16) kd[p * HD + d]; s[p] = a; m = std::max(m, a); }
            for (int p = 0; p <= pos0 + n; ++p) { const double e = exp(s[p] - m); l += e; for (int d = 0; d < HD; ++d) o[d] += e * vd[p * HD + d]; }
            const float * g = O.as<float>() + (n * G + h) * PS;
            for (int d = 0; d < HD; ++d) worst = std::max(worst, fabs(g[d] / g[HD + 1] - o[d] / l));
        }
        printf("nt %d pos0 %3d order %d: max error %.2e  (wmma %ld, wave ops %ld, barriers %ld)\n", nt, pos0, c % 3, worst, emu::n_wmma, emu::n_wave, emu::n_barrier); bad += !(worst < 2e-3);
    }
    printf(bad ? "FAIL\n" : "ok\n"); return bad;
}
