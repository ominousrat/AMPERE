// mattn::attn (decode-megakernel attention on WMMA) against an f64 reference on random caches.
// hipcc -O2 -std=c++20 --offload-arch=gfx1200 -I engine/src engine/test/mattn_test.hip -o engine/build/mattn_test
#include "mattn.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include <algorithm>
using namespace k;

#define HC(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e_)); exit(1); } } while (0)
constexpr int HD = 256, G = 8, PS = HD + 4;

__shared__ mattn::Scratch8 g_s;

template <int N, int TK, int TV>
__global__ __launch_bounds__(256) void kern(int nt, int pos0, int p0, int p1, const float * q, const uint8_t * kc, const uint8_t * vc, float * out) {
    const unsigned kb = kv_row_bytes(TK), vb = kv_row_bytes(TV);
    mattn::attn<N, TK, TV>(nt, pos0, p0, p1, [] () -> mattn::Scratch8 & { return g_s; },
        [&](int n, int h) { return q + ((size_t) n * G + h) * HD; },
        [&](int p) { return kc + (size_t) p * kb; }, [&](int p) { return vc + (size_t) p * vb; },
        [&](int n, int h) { return out + ((size_t) n * G + h) * PS; }, [] { return false; });
}

static float h2f(uint16_t h) { return (float) *(const _Float16 *) &h; }
static uint16_t f2h(float f) { _Float16 h = (_Float16) f; return *(uint16_t *) &h; }
// random row of type t; returns the decoded values
static void make_row(int t, std::mt19937 & rng, uint8_t * row, float * dec, float amp) {
    std::uniform_int_distribution<int> b8(-127, 127), b4(0, 15);
    std::uniform_real_distribution<float> u(0.2f, 1.0f), nv(-1.f, 1.f);
    if (t == KV_F16) {
        for (int i = 0; i < HD; ++i) { const uint16_t h = f2h(amp * nv(rng)); ((uint16_t *) row)[i] = h; dec[i] = h2f(h); }
    } else if (t == KV_Q8) {
        for (int g = 0; g < 8; ++g) ((uint16_t *) row)[g] = f2h(amp * u(rng) / 127.f);
        for (int i = 0; i < HD; ++i) { const int q = b8(rng); row[16 + i] = (uint8_t) (int8_t) q; dec[i] = h2f(((uint16_t *) row)[i / 32]) * q; }
    } else {
        for (int g = 0; g < 8; ++g) ((uint16_t *) row)[g] = f2h(amp * u(rng) / 8.f * (rng() & 1 ? 1 : -1));
        for (int j = 0; j < HD / 2; ++j) {
            const int a = b4(rng), b = b4(rng);
            row[16 + j] = (uint8_t) (a | (b << 4));
            dec[2 * j] = h2f(((uint16_t *) row)[(2 * j) / 32]) * (a - 8); dec[2 * j + 1] = h2f(((uint16_t *) row)[(2 * j + 1) / 32]) * (b - 8);
        }
    }
}

template <int N, int TK, int TV>
static int run(std::mt19937 & rng, int nt, int pos0, int p0, int p1, float qamp, double & worst) {
    const int npos = pos0 + nt;
    const unsigned kb = kv_row_bytes(TK), vb = kv_row_bytes(TV);
    std::vector<uint8_t> K((size_t) npos * kb), V((size_t) npos * vb);
    std::vector<float> Kd((size_t) npos * HD), Vd((size_t) npos * HD), Q((size_t) N * G * HD);
    for (int p = 0; p < npos; ++p) { make_row(TK, rng, &K[(size_t) p * kb], &Kd[(size_t) p * HD], 1.f); make_row(TV, rng, &V[(size_t) p * vb], &Vd[(size_t) p * HD], 1.f); }
    std::normal_distribution<float> nd(0.f, qamp);
    for (auto & x : Q) x = nd(rng);
    uint8_t * dk, * dv; float * dq, * dout;
    HC(hipMalloc(&dk, K.size())); HC(hipMalloc(&dv, V.size())); HC(hipMalloc(&dq, Q.size() * 4)); HC(hipMalloc(&dout, (size_t) N * G * PS * 4));
    HC(hipMemcpy(dk, K.data(), K.size(), hipMemcpyHostToDevice)); HC(hipMemcpy(dv, V.data(), V.size(), hipMemcpyHostToDevice));
    HC(hipMemcpy(dq, Q.data(), Q.size() * 4, hipMemcpyHostToDevice)); HC(hipMemset(dout, 0xff, (size_t) N * G * PS * 4));
    kern<N, TK, TV><<<1, 256>>>(nt, pos0, p0, p1, dq, dk, dv, dout);
    HC(hipDeviceSynchronize());
    std::vector<float> O((size_t) N * G * PS); HC(hipMemcpy(O.data(), dout, O.size() * 4, hipMemcpyDeviceToHost));
    HC(hipFree(dk)); HC(hipFree(dv)); HC(hipFree(dq)); HC(hipFree(dout));
    int bad = 0;
    for (int n = 0; n < nt; ++n)
        for (int h = 0; h < G; ++h) {
            const float * q = &Q[((size_t) n * G + h) * HD];
            const int hi = std::min(p1 - 1, pos0 + n);
            double m = -1e300; std::vector<double> sc;
            for (int p = p0; p <= hi; ++p) {
                double s = 0; for (int d = 0; d < HD; ++d) s += (double) q[d] * Kd[(size_t) p * HD + d];
                s /= 16.0; sc.push_back(s); m = std::max(m, s);
            }
            const float * o = &O[((size_t) n * G + h) * PS];
            if (sc.empty()) {   // nothing visible in this split: sum 0
                if (o[HD + 1] != 0.f) { if (bad++ < 5) printf("  n %d h %d: empty split, sum %g\n", n, h, o[HD + 1]); }
                continue;
            }
            double l = 0; std::vector<double> ref(HD, 0.0);
            for (size_t i = 0; i < sc.size(); ++i) {
                const double e = std::exp(sc[i] - m); l += e;
                for (int d = 0; d < HD; ++d) ref[d] += e * Vd[(size_t) (p0 + i) * HD + d];
            }
            double err = 0, mag = 0;
            for (int d = 0; d < HD; ++d) { const double r = ref[d] / l, g = o[d] / o[HD + 1]; err = std::max(err, std::fabs(r - g)); mag = std::max(mag, std::fabs(r)); }
            const double lse_r = m + std::log(l), lse_g = o[HD] + std::log((double) o[HD + 1]);
            const double rel = err / std::max(mag, 1e-6), dl = std::fabs(lse_r - lse_g);
            worst = std::max(worst, rel);
            if (!(rel < 2e-2) || !(dl < 2e-2 * std::max(1.0, std::fabs(lse_r)))) {
                if (bad++ < 5) printf("  n %d h %d: rel err %.3g, lse %.4f vs %.4f\n", n, h, rel, lse_r, lse_g);
            }
        }
    return bad;
}

template <int N>
static int cases(std::mt19937 & rng, int & nc, double & worst) {
    int bad = 0;
    struct R { int pos0, p0, p1; } rs[] = {{0, 0, 1}, {3, 0, 3 + N}, {20, 0, 20 + N}, {20, 5, 21}, {100, 101, 100 + N}, {100, 37, 54},
                                          {300, 0, 300 + N}, {517, 260, 517 + N}, {2000, 1000, 1520}, {4096, 4090, 4096 + N}};
    for (const R & r : rs)
        for (int nt = 1; nt <= N; ++nt) {
            const int p1 = std::min(r.p1, r.pos0 + nt);
            if (r.p0 >= p1 && !(r.p0 < r.pos0 + N)) continue;
            for (float qa : {0.5f, 3.0f}) {
                int b = 0;
                b += run<N, KV_Q8, KV_Q4>(rng, nt, r.pos0, r.p0, std::max(r.p0, p1), qa, worst);
                b += run<N, KV_Q8, KV_Q8>(rng, nt, r.pos0, r.p0, std::max(r.p0, p1), qa, worst);
                b += run<N, KV_F16, KV_F16>(rng, nt, r.pos0, r.p0, std::max(r.p0, p1), qa, worst);
                b += run<N, KV_Q4, KV_Q4>(rng, nt, r.pos0, r.p0, std::max(r.p0, p1), qa, worst);
                nc += 4;
                if (b) printf("FAIL N %d nt %d pos0 %d range [%d, %d) q amp %.1f: %d bad\n", N, nt, r.pos0, r.p0, p1, qa, b);
                bad += b;
            }
        }
    return bad;
}

// megakernel shape: 2 kv heads x NS splits as blocks over npos positions, N tokens (q8_0 K, q4_0 V)
template <int N>
__global__ __launch_bounds__(256) void kern_grid(int nt, int pos0, int NS, const float * q, const uint8_t * kc, const uint8_t * vc, float * out) {
    const int gg = blockIdx.x / NS, sp = blockIdx.x % NS, npos = pos0 + nt, per = (npos + NS - 1) / NS;
    const int p0 = sp * per, p1 = min(npos, p0 + per);
    mattn::attn<N, KV_Q8, KV_Q4>(nt, pos0, p0, p1, [] () -> mattn::Scratch8 & { return g_s; },
        [&](int n, int h) { return q + (((size_t) n * 2 + gg) * G + h) * HD; },
        [&](int p) { return kc + ((size_t) p * 2 + gg) * 272; }, [&](int p) { return vc + ((size_t) p * 2 + gg) * 144; },
        [&](int n, int h) { return out + ((((size_t) n * 2 + gg) * G + h) * NS + sp) * PS; }, [] { return false; });
}
static void timing(int npos) {
    uint8_t * kc, * vc; float * q, * out;
    HC(hipMalloc(&kc, (size_t) npos * 2 * 272)); HC(hipMalloc(&vc, (size_t) npos * 2 * 144));
    HC(hipMemset(kc, 0x11, (size_t) npos * 2 * 272)); HC(hipMemset(vc, 0x11, (size_t) npos * 2 * 144));
    HC(hipMalloc(&q, 8 * 2 * G * HD * 4)); HC(hipMemset(q, 0, 8 * 2 * G * HD * 4)); HC(hipMalloc(&out, 8 * 2 * G * 20 * PS * 4));
    hipEvent_t a, b; HC(hipEventCreate(&a)); HC(hipEventCreate(&b));
    for (int nt : {1, 4, 8}) {
        const int NS = std::max(1, std::min(20, (npos + 15) / 16));
        auto go = [&] {
            if (nt == 1) kern_grid<1><<<2 * NS, 256>>>(1, npos - 1, NS, q, kc, vc, out);
            else if (nt == 4) kern_grid<4><<<2 * NS, 256>>>(4, npos - 4, NS, q, kc, vc, out);
            else kern_grid<8><<<2 * NS, 256>>>(8, npos - 8, NS, q, kc, vc, out);
        };
        for (int i = 0; i < 3; ++i) go();
        HC(hipEventRecord(a)); for (int i = 0; i < 50; ++i) go(); HC(hipEventRecord(b)); HC(hipEventSynchronize(b));
        float ms; HC(hipEventElapsedTime(&ms, a, b));
        printf("timing: %d positions, %d tokens, %d blocks: %.1f us per layer (incl. ~4 us launch)\n", npos, nt, 2 * NS, 1000 * ms / 50);
    }
    HC(hipFree(kc)); HC(hipFree(vc)); HC(hipFree(q)); HC(hipFree(out));
}

int main(int argc, char ** argv) {
    if (argc > 1) { for (int i = 1; i < argc; ++i) timing(atoi(argv[i])); return 0; }
    std::mt19937 rng(1234);
    int nc = 0, bad = 0; double worst = 0;
    bad += cases<1>(rng, nc, worst); bad += cases<2>(rng, nc, worst); bad += cases<3>(rng, nc, worst); bad += cases<4>(rng, nc, worst);
    bad += cases<8>(rng, nc, worst);
    printf("%d cases, worst relative error %.3g: %s\n", nc, worst, bad ? "FAILED" : "all ok");
    return bad ? 1 : 0;
}
