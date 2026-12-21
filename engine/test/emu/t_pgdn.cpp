// pgdn (prep + look-ahead recurrence) against batch.hip's gdn_rec_cs_k on the emulator: outputs and final state must be bit-identical
#include "pgdn.hpp"
#include "ref.hpp"
int main(int argc, char ** argv) {
    const int part = argc > 1 ? atoi(argv[1]) : 0, parts = argc > 2 ? atoi(argv[2]) : 1; int c = 0, bad = 0, cases = 0;
    for (int n : {1, 2, 3, 4, 7, 8, 31, 40}) for (int shape = 0; shape < 3; ++shape) for (int order = 0; order < 3; ++order) {
        if (c++ % parts != part) continue;
        const int nk = shape == 0 ? 2 : 4, nv = shape == 2 ? 4 : 8, DK = 128, nch = 2 * nk * DK + nv * DK, ldb = nch + nv * DK + 2 * nv + 4; const bool fr = order == 1; std::mt19937 rng(n * 10 + shape); std::normal_distribution<float> nd(0, 1);
        emu::Buf C((size_t) n * nch * 4, fr), B((size_t) n * ldb * 4, fr), D(nv * 4, fr), A(nv * 4, fr), S0((size_t) nv * DK * DK * 4, fr), S1(S0.len - 8192, fr), S2(S0.len - 8192, fr), S3(S0.len - 8192, fr), O1((size_t) n * nv * DK * 4, fr), O2(O1.len - 8192, fr), O3(O1.len - 8192, fr), R((size_t) n * nv * 16, fr);
        for (int i = 0; i < n * nch; ++i) C.as<float>()[i] = nd(rng); for (int i = 0; i < n * ldb; ++i) B.as<float>()[i] = nd(rng); for (int i = 0; i < nv; ++i) { D.as<float>()[i] = nd(rng); A.as<float>()[i] = -0.5f - (rng() % 100) * 0.01f; } for (int i = 0; i < nv * DK * DK; ++i) S0.as<float>()[i] = nd(rng);
        const size_t no = (size_t) n * nv * DK, ns = (size_t) nv * DK * DK; for (size_t i = 0; i < no; ++i) O1.as<float>()[i] = O2.as<float>()[i] = O3.as<float>()[i] = 77.f;
        emu::launch(dim3(nv, 4), 256, 0, [&] { ref::gdn_rec_cs_k<4>(C.as<float>(), nch, B.as<float>(), ldb, D.as<float>(), A.as<float>(), S0.as<float>(), S1.as<float>(), O1.as<float>(), nk, nv, 1e-6f, n); });
        emu::launch((n * nk + 7) / 8, 256, order, [&] { pgdn::gdn_prep_k(C.as<float>(), nch, B.as<float>(), ldb, D.as<float>(), A.as<float>(), R.as<float4>(), nk, nv, 1e-6f, n); });
        emu::launch(dim3(nv, 4), 256, order, [&] { pgdn::gdn_rec_la_k<4>(C.as<float>(), nch, R.as<float4>(), S0.as<float>(), S2.as<float>(), O2.as<float>(), nk, nv, n); });
        memcpy(S3.p, S0.p, ns * 4);   // in place, as a state may be updated in its own slot
        emu::launch(dim3(nv, 2), 256, order, [&] { pgdn::gdn_rec_la_k<8>(C.as<float>(), nch, R.as<float4>(), S3.as<float>(), S3.as<float>(), O3.as<float>(), nk, nv, n); });
        const bool ok = !memcmp(O1.p, O2.p, no * 4) && !memcmp(O1.p, O3.p, no * 4) && !memcmp(S1.p, S2.p, ns * 4) && !memcmp(S1.p, S3.p, ns * 4); ++cases;
        if (!ok) { ++bad; double w = 0; for (size_t i = 0; i < no; ++i) w = std::max(w, (double) fabsf(O1.as<float>()[i] - O2.as<float>()[i])); printf("n %d nk %d nv %d order %d differs (out %g)\n", n, nk, nv, order, w); }
    }
    printf("part %d: %d cases, %d differ %s\n", part, cases, bad, bad ? "FAIL" : "ok"); return bad;
}
