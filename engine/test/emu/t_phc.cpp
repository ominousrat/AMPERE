// pgemm::hc_pre_h_k and hc_up_mix_k against hc_pre_k + gemm_k + hc_mix_k (with xn rounded to halves) on the emulator: bit-identical
#include "pgemm.hpp"
#include "ref.hpp"
using namespace k;
int main(int argc, char ** argv) {
    const int part = argc > 1 ? atoi(argv[1]) : 0, parts = argc > 2 ? atoi(argv[2]) : 1; int c = 0, bad = 0, cases = 0;
    constexpr int HC = 4, E = 512, K = 256;
    for (int n : {1, 7, 8, 9, 100, 128, 129, 200, 256, 300}) for (int ty : {(int) Q6_KR, (int) Q8_0R}) {
        if (c++ % parts != part) continue;
        const int order = c % 3; const bool fr = c & 1, withadd = c % 4 != 0; std::mt19937 rng(n + ty); std::normal_distribution<float> nd(0, 1);
        const size_t rb = ty == Q6_KR ? q6kr_row_bytes(K) : 272; const int HCE = HC * E, ldi = 11;
        emu::Buf W(HCE * rb, fr), X((size_t) n * K * 4, fr), R0((size_t) n * HCE * 4, fr), R1((size_t) n * HCE * 4, fr), R2((size_t) n * HCE * 4, fr), Ad((size_t) n * E * 4, fr), In((size_t) n * ldi * 4, fr), Wn(HCE * 4, fr);
        emu::Buf N1((size_t) n * HCE * 4, fr), N2((size_t) n * HCE * 2, fr), Ga((size_t) n * HCE * 4, fr), M1((size_t) n * E * 4, fr), M2((size_t) n * E * 4, fr), M3((size_t) n * E * 4, fr), M4((size_t) n * E * 2, fr);
        for (size_t i = 0; i < HCE * rb; ++i) W.as<uint8_t>()[i] = (uint8_t) rng();
        auto h = [&](uint8_t * q, float f) { __half x = __float2half(f); memcpy(q, &x, 2); };
        for (int r = 0; r < HCE; ++r) { uint8_t * row = W.as<uint8_t>() + r * rb; if (ty == Q6_KR) h(row + K / 2 + K / 4 + K / 16, 0.004f); else for (int g = 0; g < 8; ++g) h(row + 2 * g, 0.001f + g * 1e-4f); }
        auto rnd = [&](emu::Buf & b, size_t m) { for (size_t i = 0; i < m; ++i) b.as<float>()[i] = nd(rng); };
        rnd(X, n * K); rnd(R0, n * HCE); rnd(Ad, n * E); rnd(In, n * ldi); rnd(Wn, HCE);
        const float * ad = withadd ? Ad.as<float>() : nullptr;
        emu::launch(dim3(n, HC), 256, 0, [&] { ref::hc_pre_k(R0.as<float>(), R1.as<float>(), ad, In.as<float>(), ldi, Wn.as<float>(), N1.as<float>(), E, HC, 1e-6f); });
        emu::launch(dim3(HC, n), 256, order, [&] { pgemm::hc_pre_h_k<E / 256>(R0.as<float>(), R2.as<float>(), ad, In.as<float>(), ldi, Wn.as<float>(), N2.as<_Float16>(), HC, 1e-6f); });
        bool ok = !memcmp(R1.p, R2.p, (size_t) n * HCE * 4); if (!ok) printf("rout differs\n");
        for (int i = 0; i < n * HCE; ++i) { const _Float16 a = (_Float16) N1.as<float>()[i]; if (memcmp(&a, N2.as<_Float16>() + i, 2)) { printf("xn differs at %d\n", i); ok = false; break; } N1.as<float>()[i] = (float) a; }
        auto ref = [&]<int T>() {
            emu::launch(dim3(HCE / 64, (n + 63) / 64), 256, 0, [&] { ref::gemm_k<T, 64>(W.as<uint8_t>(), rb, K, HCE, X.as<float>(), K, Ga.as<float>(), HCE, n, 1.f, 0.f, nullptr); });
            emu::launch(dim3(E / 256, n), 256, 0, [&] { ref::hc_mix_k(N1.as<float>(), Ga.as<float>(), M1.as<float>(), E, HC); });
            emu::launch(dim3(E / 32, (n + 127) / 128), 256, order, [&] { pgemm::hc_up_mix_k<T, 8, 64, float, float>(W.as<uint8_t>(), rb, K, X.as<float>(), K, N2.as<_Float16>(), M2.as<float>(), E, n); });
            emu::launch(dim3(E / 32, (n + 255) / 256), 256, order, [&] { pgemm::hc_up_mix_k<T, 16, 64, float, float>(W.as<uint8_t>(), rb, K, X.as<float>(), K, N2.as<_Float16>(), M3.as<float>(), E, n); });
            emu::launch(dim3(E / 32, (n + 127) / 128), 256, order, [&] { pgemm::hc_up_mix_k<T, 8, 64, float, _Float16>(W.as<uint8_t>(), rb, K, X.as<float>(), K, N2.as<_Float16>(), M4.as<_Float16>(), E, n); });
        };
        if (ty == Q6_KR) ref.template operator()<Q6_KR>(); else ref.template operator()<Q8_0R>();
        for (int i = 0; i < n * E; ++i) {
            const float a = M1.as<float>()[i]; const _Float16 ah = (_Float16) a;
            if (memcmp(&a, M2.as<float>() + i, 4) || memcmp(&a, M3.as<float>() + i, 4) || memcmp(&ah, M4.as<_Float16>() + i, 2)) { printf("xm differs at token %d dim %d: %g %g %g %g\n", i / E, i % E, a, M2.as<float>()[i], M3.as<float>()[i], (float) M4.as<_Float16>()[i]); ok = false; break; }
        }
        ++cases; if (!ok) { ++bad; printf("  (n %d type %d)\n", n, ty); }
    }
    printf("part %d: %d cases, %d differ %s\n", part, cases, bad, bad ? "FAIL" : "ok"); return bad;
}
