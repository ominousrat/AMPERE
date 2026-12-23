// Timing of the launches of one NemoChonk decode step on random data (no model): engine/build_nemo.sh bench && tools/gpu_run.sh 60 engine/build/nemo_bench [n]
#include "nemo_kernels.hpp"
#include "batch.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>
using namespace nk;
#define HC(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e_)); exit(1); } } while (0)
static size_t rbytes(int type, int K) { return (size_t) K / 256 * (type == 108 ? 272 : type == 13 ? 176 : 144); }
static uint8_t * dev(size_t n, bool rnd = false) {
    uint8_t * d; HC(hipMalloc(&d, n)); if (!rnd) { HC(hipMemset(d, 0, n)); return d; }
    std::vector<uint8_t> h(n); for (size_t i = 0; i < n; i += 4) { const int v = rand() & 0x3b3b3b3b; memcpy(&h[i], &v, std::min<size_t>(4, n - i)); } HC(hipMemcpy(d, h.data(), n, hipMemcpyHostToDevice)); return d; }
int main(int argc, char ** argv) {
    const int n = argc > 1 ? atoi(argv[1]) : 1; hipStream_t st; HC(hipStreamCreate(&st)); hipEvent_t a, b; HC(hipEventCreate(&a)); HC(hipEventCreate(&b));
    const int R = 96, LAY = 6; double total = 0, fl = 0; float * X = (float *) dev((size_t) n * 12288 * 4), * Y = (float *) dev((size_t) n * 262144 * 4);
    auto run = [&](const char * nm, double bytes, int per, const std::function<void(int)> & f) {
        float ms = 0; for (int p = 0; p < 2; ++p) { HC(hipEventRecord(a, st)); for (int i = 0; i < R; ++i) f(i % LAY); HC(hipEventRecord(b, st)); HC(hipEventSynchronize(b)); HC(hipEventElapsedTime(&ms, a, b)); }
        const double us = 1e3 * ms / R, lo = bytes / 300e3; total += us * per / 1e3; fl += lo * per / 1e3; printf("%-26s %7.1f us  (floor %6.1f)  x %2d = %5.2f ms\n", nm, us, lo, per, us * per / 1e3); fflush(stdout); };
    struct Sh { const char * nm; int rows, K, type, per; };
    for (const Sh & s : {Sh{"q|k|v|gate", GL, E, 13, 32}, {"recurrence out", E, 1536, 13, 32}, {"attention q|k|v|i", 4736, E, 13, 8}, {"attention out", E, 4096, 13, 8}, {"router | latent down", RL, E, 108, 28},
                         {"shared up", FF, E, 13, 28}, {"shared down", E, FF, 13, 28}, {"latent up", E, L, 13, 28}, {"lm_head", 262144, E, 13, 1}}) {
        const size_t rb = rbytes(s.type, s.K), sz = rb * s.rows; const int lay = s.rows > 100000 ? 1 : LAY; uint8_t * W = dev(sz * lay, true);
        run(s.nm, (double) sz, s.per, [&](int l) { bk::gemm(st, s.type, W + sz * (l % lay), rb, s.K, s.rows, X, s.K, Y, s.rows, n, 1.f, 0.f); }); HC(hipFree(W));
    }
    float * S = (float *) dev((size_t) n * 3 * E * 4), * q = (float *) dev((size_t) n * GL * 4), * cs = (float *) dev(3 * GC * 4), * cw = (float *) dev(4 * GC * 4), * ss = (float *) dev((size_t) GH * GV * GD * 4), * v = (float *) dev(65536), * out = (float *) dev((size_t) n * 65536);
    HcArgs h{}; h.mix = h.w = h.r[0] = h.r[1] = h.nw[0] = h.nw[1] = v; h.x[0] = X; h.x[1] = Y;
    run("streams", 0, 68, [&](int) { hc_step(st, S, X, h, n, 1e-5f, false); });
    run("recurrence", 0, 32, [&](int) { gdp(st, q, cs, cs, cw, ss, ss, v, v, v, Y, Y, out, n, 1e-5f); });
    int * ids; HC(hipHostMalloc(&ids, 4096 * 4)); run("route", 0, 28, [&](int) { route(st, X, v, 10, 8, 3.f, ids, out, n); });
    run("act", 0, 28, [&](int) { act(st, X, (size_t) n * FF); });
    run("combine", 0, 28, [&](int) { combine(st, Y, v, v, out, 8, n, 1e-5f); });
    const size_t MB = (size_t) FF * MX_UP; uint8_t * ex = dev(MB * 2 * 8 * LAY + 64, true); ExJob * J; HC(hipHostMalloc(&J, sizeof(ExJob) * LAY)); int * tok; HC(hipHostMalloc(&tok, 4096 * 4)); float * ac = (float *) dev((size_t) n * 8 * FF * 4);
    for (int l = 0; l < LAY; ++l) for (int e = 0; e < 9; ++e) { if (e < 8) { J[l].up[e] = ex + (size_t) (l * 8 + e) * 2 * MB; J[l].dn[e] = J[l].up[e] + MB; } J[l].off[e] = e * n; }
    for (int i = 0; i < 8 * n; ++i) tok[i] = i % n; int * dst = tok + 2048; for (int i = 0; i < 8 * n; ++i) dst[i] = i;
    run("8 experts, f32", 16.0 * MB, 0, [&](int l) { experts(st, &J[l], 8, tok, dst, X, ac, Y, EX_F32); });
    run("8 experts, int8", 16.0 * MB, 28, [&](int l) { experts(st, &J[l], 8, tok, dst, X, ac, Y, EX_INT8); });
    run("empty-ish launch", 0, 0, [&](int) { act(st, X, 1); });
    printf("total %.2f ms, bandwidth floor %.2f ms\n", total, fl);
}
