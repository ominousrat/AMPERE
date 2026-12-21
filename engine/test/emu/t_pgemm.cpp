// pgemm kernels against batch.hip's gemm_k / gemm_moe_k on the emulator: results must be bit-identical. t_pgemm <part> <parts>
#include "pgemm.hpp"
#include "ref.hpp"
using namespace k;
static size_t row_bytes(int t, int K) { return t == Q4_K ? K / 256 * 144 : t == Q5_K ? K / 256 * 176 : t == IQ4_XS ? K / 256 * 136 : t == HQ3 ? K / 256 * 104 : t == Q8_0R ? K / 256 * 272 : t == Q6_KR ? q6kr_row_bytes(K) : (size_t) K * 4; }
static void fill(uint8_t * p, size_t n, int type, int K, int rows, std::mt19937 & rng) {
    for (size_t i = 0; i < n; ++i) p[i] = (uint8_t) rng();
    auto h = [&](uint8_t * q, float f) { __half x = __float2half(f); memcpy(q, &x, 2); }; const size_t rb = row_bytes(type, K); auto u = [&] { return (0.3f + (rng() % 1000) * 0.001f) * 1e-3f; };
    for (int r = 0; r < rows; ++r) for (int b = 0; b < K / 256; ++b) {
        uint8_t * row = p + r * rb;
        if (type == Q4_K) { h(row + b * 144, u()); h(row + b * 144 + 2, u()); } else if (type == Q5_K) { h(row + b * 176, u()); h(row + b * 176 + 2, u()); }
        else if (type == IQ4_XS) h(row + b * 136, u()); else if (type == HQ3) h(row + b * 104, u());
        else if (type == Q8_0R) for (int g = 0; g < 8; ++g) h(row + b * 272 + 2 * g, u()); else if (type == Q6_KR) h(row + K / 2 + K / 4 + K / 16 + 2 * b, u());
    }
    if (type == F32) for (size_t i = 0; i < n / 4; ++i) ((float *) p)[i] = ((int) (rng() % 2001) - 1000) * 1e-3f;
}
static int bad, cases;
template <class F> static void cmp(const char * what, const float * a, const float * b, size_t n, F && info) {
    size_t d = 0, at = 0; for (size_t i = 0; i < n; ++i) if (memcmp(a + i, b + i, 4)) { if (!d++) at = i; }
    ++cases; if (d) { ++bad; printf("%s ", what); info(); printf(": %zu of %zu differ, first at %zu: %g vs %g\n", d, n, at, a[at], b[at]); }
}
template <int T, int RT, int TT, int TKS, int RW, class XT> static void dense(int K, int rows, int n, int order, float alpha, float beta) {
    std::mt19937 rng(K + rows * 7 + n); const size_t rb = row_bytes(T, K); const int ldx = K + 8, ldy = rows + 5; const bool fr = order & 1;
    emu::Buf W(rows * rb, fr), X((size_t) n * ldx * 4 - 32, fr), XH((size_t) n * ldx * 2 - 16, fr), Y((size_t) n * ldy * 4 - 20, fr), Z((size_t) n * ldy * 4 - 20, fr);
    fill(W.as<uint8_t>(), rows * rb, T, K, rows, rng); std::normal_distribution<float> nd(0, 1);
    for (int i = 0; i < n * ldx - 8; ++i) { X.as<float>()[i] = nd(rng); XH.as<_Float16>()[i] = (_Float16) X.as<float>()[i]; } for (int i = 0; i < n * ldy - 5; ++i) Y.as<float>()[i] = Z.as<float>()[i] = nd(rng);
    emu::launch(dim3((rows + 63) / 64, (n + 63) / 64), 256, 0, [&] { ref::gemm_k<T, 64>(W.as<uint8_t>(), rb, K, rows, X.as<float>(), ldx, Y.as<float>(), ldy, n, alpha, beta, nullptr); });
    const XT * xp = sizeof(XT) == 2 ? (const XT *) XH.p : (const XT *) X.p;
    emu::launch(dim3((rows + RT * 16 - 1) / (RT * 16), (n + TT * 16 - 1) / (TT * 16)), 256, order, [&] { pgemm::gemm_k<T, RT, TT, TKS, RW, XT>(W.as<uint8_t>(), rb, K, rows, xp, ldx, Z.as<float>(), ldy, n, alpha, beta); });
    cmp("dense", Y.as<float>(), Z.as<float>(), n * ldy - 5, [&] { printf("type %d RT %d TT %d TK %d RW %d X%zu K %d rows %d n %d", T, RT, TT, TKS, RW, sizeof(XT) * 8, K, rows, n); });
}
template <int T, int RT, int TT, int TKS, class XT> static void moe(int K, int rows, int n, bool two, int xsh, int order) {
    std::mt19937 rng(K + rows * 3 + n + two); const size_t rb = row_bytes(T, K); const int E = 7, ldx = K, ldy = rows * (two ? 2 : 1); const bool fr = order & 1; const int nx = n << xsh;   // nx entries, n activation rows
    emu::Buf W(2 * E * rows * rb, fr), X((size_t) n * ldx * 4, fr), XH((size_t) n * ldx * 2, fr), Y((size_t) nx * ldy * 4, fr), Z((size_t) nx * ldy * 4, fr), O((E + 1) * 4, fr), Li(nx * 4, fr), Ta(E * 8, fr), Tb(E * 8, fr);
    fill(W.as<uint8_t>(), 2 * E * rows * rb, T, K, 2 * E * rows, rng); std::normal_distribution<float> nd(0, 1);
    for (int i = 0; i < n * ldx; ++i) { X.as<float>()[i] = nd(rng); XH.as<_Float16>()[i] = (_Float16) X.as<float>()[i]; } for (int i = 0; i < nx * ldy; ++i) Y.as<float>()[i] = Z.as<float>()[i] = 77.f;
    for (int e = 0; e < E; ++e) { Ta.as<const uint8_t *>()[e] = W.as<uint8_t>() + 2 * e * rows * rb; Tb.as<const uint8_t *>()[e] = W.as<uint8_t>() + (2 * e + 1) * rows * rb; }
    std::vector<int> ex(nx), c(E + 1, 0); for (int i = 0; i < nx; ++i) { ex[i] = rng() % 3 ? rng() % 2 : 2 + rng() % (E - 3); ++c[ex[i] + 1]; }   // two popular experts, the last one empty
    for (int e = 0; e < E; ++e) c[e + 1] += c[e]; for (int e = 0; e <= E; ++e) O.as<int>()[e] = c[e]; { auto q = c; for (int i = 0; i < nx; ++i) Li.as<int>()[q[ex[i]]++] = i; }
    const unsigned tot = rows * (two ? 2 : 1);
    emu::launch(dim3((tot + 63) / 64, E), 256, 0, [&] { ref::gemm_moe_k<T, 64>(Ta.as<const uint8_t *>(), two ? Tb.as<const uint8_t *>() : nullptr, rb, K, rows, O.as<int>(), Li.as<int>(), X.as<float>(), ldx, 1 << xsh, Y.as<float>(), ldy); });
    const XT * xp = sizeof(XT) == 2 ? (const XT *) XH.p : (const XT *) X.p;
    emu::launch(dim3((tot + RT * 16 - 1) / (RT * 16), E), 256, order, [&] { pgemm::gemm_moe_k<T, RT, TT, TKS, XT>(Ta.as<const uint8_t *>(), two ? Tb.as<const uint8_t *>() : nullptr, rb, K, rows, O.as<int>(), Li.as<int>(), xp, ldx, xsh, Z.as<float>(), ldy); });
    cmp("moe", Y.as<float>(), Z.as<float>(), nx * ldy, [&] { printf("type %d RT %d TT %d X%zu K %d rows %d n %d two %d xsh %d (largest expert %d)", T, RT, TT, sizeof(XT) * 8, K, rows, n, two, xsh, c[1]); });
}
int main(int argc, char ** argv) {
    const int part = argc > 1 ? atoi(argv[1]) : 0, parts = argc > 2 ? atoi(argv[2]) : 1; int c = 0;
#define RUN(...) do { if (c++ % parts == part) { __VA_ARGS__; } } while (0)
    for (int n : {1, 15, 16, 17, 64, 100, 256, 300}) for (int rows : {1, 16, 100, 128, 260}) {
        const int o = c % 3; const float al = c % 4 == 3 ? 0.25f : 1.f, be = c % 5 == 4 ? 1.f : 0.f;
        RUN(dense<Q4_K, 8, 16, 64, 2, float>(512, rows, n, o, al, be)); RUN(dense<Q4_K, 8, 8, 64, 2, _Float16>(256, rows, n, o, al, be)); RUN(dense<Q8_0R, 8, 16, 64, 2, float>(512, rows, n, o, al, be));
        RUN(dense<Q6_KR, 8, 8, 64, 2, float>(256, rows, n, o, al, be)); RUN(dense<HQ3, 8, 16, 64, 2, _Float16>(256, rows, n, o, al, be)); RUN(dense<Q5_K, 8, 16, 64, 2, float>(256, rows, n, o, al, be)); RUN(dense<IQ4_XS, 8, 8, 64, 1, float>(256, rows, n, o, al, be));
    }
    for (int n : {1, 9, 40, 130, 420}) for (int rows : {128, 160, 512}) {
        const int o = c % 3;
        RUN(moe<HQ3, 8, 16, 64, float>(256, rows, n, rows % 128 == 0, 3, o)); RUN(moe<HQ3, 8, 8, 64, _Float16>(512, rows, n, false, 0, o)); RUN(moe<IQ4_XS, 8, 16, 64, float>(256, rows, n, rows % 128 == 0, 1, o)); RUN(moe<Q4_K, 8, 16, 64, _Float16>(256, rows, n, false, 0, o));
    }
    printf("part %d: %d comparisons, %d differ %s\n", part, cases, bad, bad ? "FAIL" : "ok"); return bad;
}
