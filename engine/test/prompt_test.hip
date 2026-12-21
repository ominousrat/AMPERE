// The prompt kernels of pgemm.hpp, pgdn.hpp and pattn.hpp against the production kernels of batch.hip: small shapes first (a mismatch stops the
// run), then timings at 4096 tokens with the model's shapes. Every launch is waited for; one that is not done after 3 s ends the program.
//   GPU (ask the owner before the first run of a changed kernel):
//     /opt/rocm/bin/hipcc -O3 -std=c++20 --offload-arch=gfx1200 -I engine/src engine/test/prompt_test.hip -o engine/build/prompt_test
//     tools/gpu_run.sh 60 engine/build/prompt_test
//   CPU: engine/test/emu/run.sh runs this same program on the emulator (few tokens, an unmapped page behind every buffer)
#include "pgemm.hpp"
#include "pgdn.hpp"
#include "pattn.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#ifdef AE_EMU
#include "ref.hpp"   // the production kernels, copied out of batch.hip by emu/ref.py
#else
#include "../src/batch.hip"
#include <unistd.h>
namespace ref = bk;
#endif
using namespace k;

static int g_bad = 0, g_reps = 1;
static double now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
#define UNP(...) __VA_ARGS__
#ifdef AE_EMU
constexpr bool EMU = true;
static int g_order = 0;
static std::vector<emu::Buf *> g_bufs;
static void open_device(size_t) {}
static void release() { for (auto * b : g_bufs) delete b; g_bufs.clear(); }
template <class T> static T * A(size_t n) { g_bufs.push_back(new emu::Buf((n * sizeof(T) + 15) / 16 * 16)); return (T *) g_bufs.back()->p; }
static void up(void * d, const void * h, size_t n) { memcpy(d, h, n); }
static void down(void * h, const void * d, size_t n) { memcpy(h, d, n); }
#define RUN(kern, grid, thr, ...) emu::launch(grid, thr, g_order, [&] { UNP kern(__VA_ARGS__); })
#else
constexpr bool EMU = false;
#define CK(x) do { const hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e_)); exit(2); } } while (0)
static hipStream_t g_st; static uint8_t * g_arena; static size_t g_cap, g_off;
static void open_device(size_t bytes) {
    size_t fr = 0, tot = 0; CK(hipMemGetInfo(&fr, &tot));
    if (fr < bytes + ((size_t) 5 << 29)) { fprintf(stderr, "only %zu MiB of VRAM free: need %zu MiB and the 2.5 GiB desktop reserve\n", fr >> 20, bytes >> 20); exit(2); }
    CK(hipStreamCreate(&g_st)); CK(hipMalloc(&g_arena, bytes)); g_cap = bytes;
}
static void release() { g_off = 0; }
template <class T> static T * A(size_t n) {
    T * p = (T *) (g_arena + g_off); g_off += (n * sizeof(T) + 4095) / 4096 * 4096;
    if (g_off > g_cap) { fprintf(stderr, "test arena too small\n"); exit(2); }
    return p;
}
static void up(void * d, const void * h, size_t n) { CK(hipMemcpy(d, h, n, hipMemcpyHostToDevice)); }
static void down(void * h, const void * d, size_t n) { CK(hipMemcpy(h, d, n, hipMemcpyDeviceToHost)); }
static void settle(const char * what) {
    const double t0 = now();
    for (;;) {
        const hipError_t e = hipStreamQuery(g_st);
        if (e == hipSuccess) return;
        if (e != hipErrorNotReady) CK(e);
        if (now() - t0 > 3000) { fprintf(stderr, "%s: not finished after 3 s, giving up\n", what); fflush(nullptr); _exit(4); }
    }
}
#define RUN(kern, grid, thr, ...) do { UNP kern<<<grid, thr, 0, g_st>>>(__VA_ARGS__); settle(#kern); } while (0)
#endif

// ---------------------------------------------------------------- random inputs and the comparison
__device__ __forceinline__ uint32_t mix32(uint32_t x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; return x ^ x >> 16; }
__global__ void bits_k(uint32_t * p, size_t n, uint32_t seed) {
    for (size_t i = (size_t) blockIdx.x * 256 + threadIdx.x; i < n; i += (size_t) gridDim.x * 256) p[i] = mix32((uint32_t) i * 2654435761u + seed);
}
__global__ void floats_k(float * p, _Float16 * h, size_t n, uint32_t seed, float amp) {   // uniform in (-amp, amp), as f32 and / or f16
    for (size_t i = (size_t) blockIdx.x * 256 + threadIdx.x; i < n; i += (size_t) gridDim.x * 256) {
        const float v = ((int) (mix32((uint32_t) i * 2654435761u + seed) >> 8) - 8388608) * (amp / 8388608.f);
        if (p) p[i] = v; if (h) h[i] = (_Float16) v;
    }
}
__global__ void scales_k(uint8_t * p, size_t n, size_t stride, float s) {   // n positive halves s / 2 .. s, stride bytes apart
    for (size_t i = (size_t) blockIdx.x * 256 + threadIdx.x; i < n; i += (size_t) gridDim.x * 256) *(_Float16 *) (p + i * stride) = (_Float16) (s * (0.5f + (mix32((uint32_t) i) & 1023) / 2048.f));
}
__global__ void diff_k(const float * a, const float * b, size_t n, unsigned * res) {
    unsigned c = 0; float m = 0.f;
    for (size_t i = (size_t) blockIdx.x * 256 + threadIdx.x; i < n; i += (size_t) gridDim.x * 256) {
        const float d = fabsf(a[i] - b[i]); c += __float_as_uint(a[i]) != __float_as_uint(b[i]); m = d <= m ? m : d == d ? d : FLT_MAX;
    }
    atomicAdd(res, c); atomicMax(res + 1, __float_as_uint(m));
}
static unsigned blocks(size_t n) { return (unsigned) std::min<size_t>((n + 255) / 256, 2048); }
static uint32_t g_seed = 1;
static float * floats(size_t n, float amp, _Float16 ** half = nullptr) {
    float * p = A<float>(n); if (half) *half = A<_Float16>(n);
    RUN((floats_k), blocks(n), 256, p, half ? *half : nullptr, n, g_seed += 77, amp); return p;
}
static uint8_t * rows_of(size_t count, size_t stride, int nscale, float s) {   // random bytes whose rows start with nscale halves
    uint8_t * p = A<uint8_t>(count * stride); const size_t w = count * stride / 4;
    RUN((bits_k), blocks(w), 256, (uint32_t *) p, w, g_seed += 77);
    for (int i = 0; i < nscale; ++i) RUN((scales_k), blocks(count), 256, p + 2 * i, count, stride, s);
    return p;
}
template <int T> static uint8_t * weights(size_t rows, int K, size_t & rb) {
    const size_t nb = K / 256;
    if constexpr (T == Q6_KR) {
        rb = q6kr_row_bytes(K); uint8_t * p = rows_of(rows, rb, 0, 0.f);
        for (size_t b = 0; b < nb; ++b) RUN((scales_k), blocks(rows), 256, p + K / 2 + K / 4 + K / 16 + 2 * b, rows, rb, 1e-3f);
        return p;
    } else {
        const size_t bs = T == Q4_K ? 144 : T == HQ3 ? 104 : 272;
        rb = nb * bs; return rows_of(rows * nb, bs, T == Q4_K ? 2 : T == HQ3 ? 1 : 8, 1e-3f);
    }
}
// tol 0: every bit; else the largest absolute difference
static void same(const char * what, const float * a, const float * b, size_t n, float tol) {
    unsigned r[4] = {0, 0, 0, 0}, * d = A<unsigned>(4); up(d, r, sizeof r);
    RUN((diff_k), blocks(n), 256, a, b, n, d); down(r, d, sizeof r);
    float m; memcpy(&m, r + 1, 4);
    const bool ok = tol == 0.f ? r[0] == 0 : m <= tol;
    if (!ok) { ++g_bad; printf("  FAIL %s: %u of %zu values differ, by up to %g\n", what, r[0], n, m); }
    else if (g_reps > 1 && r[0]) printf("  %s: largest difference %.1e\n", what, m);
}
template <class F> static double best(F && f) { double b = 1e30; for (int i = 0; i < g_reps; ++i) { const double t = now(); f(); b = std::min(b, now() - t); } return b; }
static void show(const char * name, double old, std::initializer_list<std::pair<const char *, double>> v) {
    if (g_reps == 1) return;
    printf("%-34s now %7.2f ms ", name, old);
    for (auto & x : v) printf("| %s %6.2f ms (%.1fx) ", x.first, x.second, old / x.second);
    printf("\n"); fflush(stdout);
}

// ---------------------------------------------------------------- the kernels
template <int T> static void dense(const char * name, int rows, int K, int n) {
    release(); size_t rb; const uint8_t * W = weights<T>(rows, K, rb);
    _Float16 * XH; const float * X = floats((size_t) n * K, 1.f, &XH); const size_t ny = (size_t) n * rows; float * Y = A<float>(ny), * Z = A<float>(ny);
    const double o = best([&] { RUN((ref::gemm_k<T, 64>), dim3((rows + 63) / 64, (n + 63) / 64), 256, W, rb, K, rows, X, K, Y, rows, n, 1.f, 0.f, nullptr); });
    double a = 0;
    if constexpr (T != Q6_KR) {   // Q6_KR spills registers with 256-token tiles
        a = best([&] { RUN((pgemm::gemm_k<T, 8, 16, 64, 2, float>), dim3((rows + 127) / 128, (n + 255) / 256), 256, W, rb, K, rows, X, K, Z, rows, n, 1.f, 0.f); });
        same(name, Y, Z, ny, 0.f);
    }
    const double b = best([&] { RUN((pgemm::gemm_k<T, 8, 8, 64, 2, float>), dim3((rows + 127) / 128, (n + 127) / 128), 256, W, rb, K, rows, X, K, Z, rows, n, 1.f, 0.f); });
    same(name, Y, Z, ny, 0.f);
    const double c = best([&] { RUN((pgemm::gemm_k<T, 8, T == Q6_KR ? 8 : 16, 64, 2, _Float16>), dim3((rows + 127) / 128, (n + (T == Q6_KR ? 127 : 255)) / (T == Q6_KR ? 128 : 256)), 256, W, rb, K, rows, XH, K, Z, rows, n, 1.f, 0.f); });
    same(name, Y, Z, ny, 0.f);
    if (a > 0) show(name, o, {{"256 tokens", a}, {"128 tokens", b}, {"f16 input", c}}); else show(name, o, {{"128 tokens", b}, {"f16 input", c}});
}
static void experts(int ne, int E, int nff, int n) {
    constexpr int used = 8; const int nx = n * used;
    std::mt19937 rng(n); std::vector<int> off(ne + 1, 0), li; std::vector<std::vector<int>> by(ne);
    for (int t = 0; t < n; ++t) for (int s = 0; s < used;) {   // skewed: the most popular expert gets ~6x the average
        const int e = std::min(ne - 1, (int) (ne * powf((rng() >> 8) / 16777216.f, 1.5f)));
        if (!by[e].empty() && by[e].back() >= t * used) continue;
        by[e].push_back(t * used + s++);
    }
    for (int e = 0; e < ne; ++e) { off[e + 1] = off[e] + (int) by[e].size(); li.insert(li.end(), by[e].begin(), by[e].end()); }
    for (int part = 0; part < 2; ++part) {   // gate + up, then down
        release(); const char * name = part ? "experts down" : "experts gate + up";
        const int K = part ? nff : E, rows = part ? E : nff, nt = part ? 1 : 2; size_t rb; const uint8_t * W = weights<HQ3>((size_t) ne * nt * rows, K, rb);
        std::vector<const uint8_t *> ha(ne), hb(ne); for (int e = 0; e < ne; ++e) { ha[e] = W + (size_t) e * nt * rows * rb; hb[e] = ha[e] + (size_t) rows * rb; }
        auto ** ta = A<const uint8_t *>(ne), ** tb = A<const uint8_t *>(ne); up(ta, ha.data(), ne * 8); up(tb, hb.data(), ne * 8); if (part) tb = nullptr;
        int * po = A<int>(ne + 1), * pl = A<int>(nx); up(po, off.data(), (ne + 1) * 4); up(pl, li.data(), nx * 4);
        _Float16 * XH; const float * X = floats((size_t) (part ? nx : n) * K, 1.f, &XH); const int ldy = nt * rows; const size_t ny = (size_t) nx * ldy; float * Y = A<float>(ny), * Z = A<float>(ny);
        const double o = best([&] { RUN((ref::gemm_moe_k<HQ3, 64>), dim3((ldy + 63) / 64, ne), 256, ta, tb, rb, K, rows, po, pl, X, K, part ? 1 : used, Y, ldy); });
        const dim3 g((ldy + 127) / 128, ne); const int xs = part ? 0 : 3;
        const double a = best([&] { RUN((pgemm::gemm_moe_k<HQ3, 8, 16, 64, float>), g, 256, ta, tb, rb, K, rows, po, pl, X, K, xs, Z, ldy); }); same(name, Y, Z, ny, 0.f);
        const double b = best([&] { RUN((pgemm::gemm_moe_k<HQ3, 8, 8, 64, float>), g, 256, ta, tb, rb, K, rows, po, pl, X, K, xs, Z, ldy); }); same(name, Y, Z, ny, 0.f);
        const double c = best([&] { RUN((pgemm::gemm_moe_k<HQ3, 8, 16, 64, _Float16>), g, 256, ta, tb, rb, K, rows, po, pl, XH, K, xs, Z, ldy); }); same(name, Y, Z, ny, 0.f);
        show(name, o, {{"256 tokens", a}, {"128 tokens", b}, {"f16 input", c}});
    }
}
static void hyper(int n) {
    constexpr int E = 2048, HC = 4, LO = 256, LD = 264; const float eps = 1e-6f; const size_t nr = (size_t) n * HC * E;
    release(); size_t rb; const uint8_t * W = weights<Q6_KR>(HC * E, LO, rb);
    const float * rin = floats(nr, 1.f), * add = floats((size_t) n * E, 1.f), * inj = floats((size_t) n * LD, 1.f), * wn = floats(HC * E, 1.f), * X = floats((size_t) n * LO, 1.f);
    float * r1 = A<float>(nr), * xn = A<float>(nr), * gate = A<float>(nr), * m1 = A<float>((size_t) n * E);
    const double o1 = best([&] { RUN((ref::hc_pre_k), dim3(n, HC), 256, rin, r1, add, inj, LD, wn, xn, E, HC, eps); });
    const double o2 = best([&] {
        RUN((ref::gemm_k<Q6_KR, 64>), dim3(HC * E / 64, (n + 63) / 64), 256, W, rb, LO, HC * E, X, LO, gate, HC * E, n, 1.f, 0.f, nullptr);
        RUN((ref::hc_mix_k), dim3(E / 256, n), 256, xn, gate, m1, E, HC);
    });
    float * r2 = A<float>(nr), * m2 = A<float>((size_t) n * E); _Float16 * xh = A<_Float16>(nr);
    const double a1 = best([&] { RUN((pgemm::hc_pre_h_k<E / 256>), dim3(HC, n), 256, rin, r2, add, inj, LD, wn, xh, HC, eps); });
    const double a2 = best([&] { RUN((pgemm::hc_up_mix_k<Q6_KR, 8, 64, float, float>), dim3(E / 32, (n + 127) / 128), 256, W, rb, LO, X, LO, xh, m2, E, n); });
    same("hyper-connections: streams", r1, r2, nr, 1e-6f); same("hyper-connections: mix", m1, m2, (size_t) n * E, 2e-3f);
    show("hyper-connections: add + norm", o1, {{"f16 output", a1}}); show("hyper-connections: up + mix", o2, {{"in one kernel", a2}});
}
static void gdn(int n) {
    constexpr int NK = 16, NV = 32, DK = 128, NCH = 2 * NK * DK + NV * DK, LDB = NCH + NV * DK + 2 * NV; const float eps = 1e-6f; const size_t no = (size_t) n * NV * DK, ns = (size_t) NV * DK * DK;
    release(); std::vector<float> ha(NV); for (int h = 0; h < NV; ++h) ha[h] = -0.02f * (h + 1);
    const float * conv = floats((size_t) n * NCH, 1.f), * big = floats((size_t) n * LDB, 1.f), * dt = floats(NV, 1.f), * s0 = floats(ns, 0.1f); float * a = A<float>(NV); up(a, ha.data(), NV * 4);
    float * s1 = A<float>(ns), * o1 = A<float>(no), * s2 = A<float>(ns), * o2 = A<float>(no); float4 * rec = A<float4>((size_t) n * NV);
    const double o = best([&] { RUN((ref::gdn_rec_cs_k<4>), dim3(NV, 4), 256, conv, NCH, big, LDB, dt, a, s0, s1, o1, NK, NV, eps, n); });
    const double p = best([&] { RUN((pgdn::gdn_prep_k), (n * NK + 7) / 8, 256, conv, NCH, big, LDB, dt, a, rec, NK, NV, eps, n); });
    // the compiler may fuse a product and a sum differently in the two kernels: equal to the last bits, not bit for bit
    const double x = best([&] { RUN((pgdn::gdn_rec_la_k<4>), dim3(NV, 4), 256, conv, NCH, rec, s0, s2, o2, NK, NV, n); }); same("recurrence, 4 columns", o1, o2, no, 1e-4f); same("state, 4 columns", s1, s2, ns, 1e-4f);
    const double y = best([&] { RUN((pgdn::gdn_rec_la_k<8>), dim3(NV, 2), 256, conv, NCH, rec, s0, s2, o2, NK, NV, n); }); same("recurrence, 8 columns", o1, o2, no, 1e-4f); same("state, 8 columns", s1, s2, ns, 1e-4f);
    show("recurrence", o, {{"4 columns", p + x}, {"8 columns", p + y}});
}
static void attention(int pos0, int n) {
    constexpr int NH = 16, NKV = 2, HD = 256, LD = NH * 2 * HD + 2 * NKV * HD; const size_t np = pos0 + n, no = (size_t) n * NH * HD;
    release(); const uint8_t * kc = rows_of(np * NKV, 272, 8, 1.f / 127), * vc = rows_of(np * NKV, 144, 8, 1.f / 8);
    const float * q = floats(no, 2.f), * qkv = floats((size_t) n * LD, 1.f); float * o1 = A<float>(no), * o2 = A<float>(no);
    const double o = best([&] { RUN((ref::attn_g_k<8>), dim3(NKV, (n + 7) / 8, 1), 256, q, kc, vc, KV_Q8, KV_Q4, qkv, LD, o1, nullptr, pos0, n, NH, NKV, pos0 + n, nullptr, 0); });
    const double a = best([&] { RUN((pattn::pattn_k<KV_Q8, KV_Q4>), dim3(NKV, (n + 15) / 16), 256, q, kc, vc, qkv, LD, o2, pos0, n, NH, NKV); });
    same("attention", o1, o2, no, 3e-3f); char s[64]; snprintf(s, sizeof s, "attention, %d tokens before", pos0); show(s, o, {{"matrix cores", a}});
}

int main(int argc, char ** argv) {
    const int n = argc > 1 ? atoi(argv[1]) : EMU ? 40 : 4096;
#ifdef AE_EMU
    g_order = argc > 2 ? atoi(argv[2]) : 0;
#endif
    open_device((size_t) 900 << 20);
    for (int m : {1, 17, 100, 300}) {
        if (EMU && m > 100) break;
        dense<Q4_K>("Q4_K", 260, 512, m); dense<Q8_0R>("Q8_0R", 260, 512, m); dense<Q6_KR>("Q6_KR", 260, 256, m);
        experts(16, 512, 256, m); hyper(std::min(m, EMU ? 17 : m)); gdn(m); attention(m + 30, m);
        printf("%d tokens: %s\n", m, g_bad ? "FAIL" : "ok"); fflush(stdout);
        if (g_bad) return 1;
    }
    g_reps = EMU ? 2 : 4;
    const int d = EMU ? 32 : 1;   // the emulator gets smaller matrices
    printf("%d tokens, best of %d:\n", n, g_reps);
    dense<Q4_K>("12352 x 2048 Q4_K (recurrent in)", 12352 / d, EMU ? 512 : 2048, n); dense<Q4_K>("9216 x 2048 Q4_K (attention in)", 9216 / d, EMU ? 512 : 2048, n);
    dense<Q4_K>("2048 x 4096 Q4_K (block out)", 2048 / d, EMU ? 512 : 4096, n); dense<Q8_0R>("260 x 8192 Q8_0R (streams down)", 260, EMU ? 512 : 8192, n);
    dense<Q8_0R>("2048 x 512 Q8_0R (shared down)", 2048 / d, 512, n); dense<Q6_KR>("8192 x 256 Q6_KR (streams up)", 8192 / d, 256, n);
    experts(EMU ? 16 : 256, EMU ? 512 : 2048, EMU ? 256 : 512, n); hyper(n); gdn(n); for (int p : {0, 1, 2}) attention(p * n, n);
    printf(g_bad ? "FAILED\n" : "all results agree\n");
    return g_bad != 0;
}
