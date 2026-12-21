// Standalone timing of bk::gemm / gemm_moe at verify widths on the model's shapes (no model needed), and a bit-identity
// check of the in-GEMM split-K reduction against split_sum_k: gemm_bench check | gemm_bench [n [fused]] | gemm_bench moe
// hipcc -O2 -std=c++20 --offload-arch=gfx1200 -I engine/src engine/test/gemm_bench.hip engine/src/batch.hip -o engine/build/gemm_bench
#include "batch.hpp"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cstring>
#include <cmath>
#include <algorithm>
#define HC(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e_)); exit(1); } } while (0)
struct Shape { const char * nm; int rows, K, type, calls; };
static size_t rbytes(int type, int K) {
    switch (type) { case 108: return (size_t) K / 256 * 272; case 114: return ((size_t) K / 256 * 210 + 15) / 16 * 16; case 12: return (size_t) K / 256 * 144;
                    case 23: return (size_t) K / 256 * 136; case 0: return (size_t) K * 4; case 123: return (size_t) K / 256 * 104; default: abort(); }
}
static void fill(uint8_t * d, size_t bytes, int type) {   // random bytes, f16 scales kept finite (top byte & 0x3b)
    std::vector<uint8_t> h(bytes); for (auto & b : h) b = (uint8_t) (rand() & 0x3b);
    if (type == 0) { float * f = (float *) h.data(); for (size_t i = 0; i < bytes / 4; ++i) f[i] = (rand() % 2001 - 1000) * 1e-3f; }
    HC(hipMemcpy(d, h.data(), bytes, hipMemcpyHostToDevice));
}
// bit-identity of the in-GEMM split-K sums against split_sum_k, ragged shapes included
static int check() {
    struct C { int rows, K, type, n; } cs[] = {{260, 8192, 108, 15}, {12352, 2048, 12, 3}, {8192, 256, 114, 16}, {2048, 4096, 12, 1},
                                               {100, 448, 0, 7}, {77, 320, 0, 16}, {130, 2048, 23, 5}, {257, 2048, 108, 15}};
    float * X, * Y; HC(hipMalloc(&X, 16 * 8192 * 4)); HC(hipMalloc(&Y, 16 * 16384 * 4));
    std::vector<float> hx(16 * 8192); for (auto & v : hx) v = (rand() % 2001 - 1000) * 1e-3f;
    HC(hipMemcpy(X, hx.data(), hx.size() * 4, hipMemcpyHostToDevice));
    int bad = 0;
    for (const C & c : cs) {
        const size_t rb = rbytes(c.type, c.K); uint8_t * W; HC(hipMalloc(&W, rb * c.rows)); fill(W, rb * c.rows, c.type);
        std::vector<float> ref, out;
        for (int sg : {0, 1}) {   // 0: the separate split_sum kernel (the reference), 1: partials added in the GEMM
            bk::gemm_fused_split(sg != 0);
            HC(hipMemset(Y, 0, 16 * 16384 * 4));
            bk::gemm(0, c.type, W, rb, c.K, c.rows, X, c.K, Y, c.rows, c.n);
            HC(hipDeviceSynchronize());
            out.assign((size_t) c.n * c.rows, 0.f); HC(hipMemcpy(out.data(), Y, out.size() * 4, hipMemcpyDeviceToHost));
            if (sg == 0) ref = out;
            else if (memcmp(ref.data(), out.data(), out.size() * 4)) { ++bad; double md = 0; for (size_t i = 0; i < out.size(); ++i) md = std::max(md, (double) fabs(out[i] - ref[i]));
                int nd = 0, first = -1; for (size_t i = 0; i < out.size(); ++i) if (out[i] != ref[i]) { if (first < 0) first = (int) i; ++nd; }
                printf("  %d differ, first idx %d (tok %d row %d) %g vs %g\n", nd, first, first / c.rows, first % c.rows, out[first], ref[first]);
                printf("MISMATCH rows %d K %d type %d n %d max diff %g\n", c.rows, c.K, c.type, c.n, md); }
        }
        double s = 0; for (float v : ref) s += fabs(v);
        printf("check rows %5d K %5d type %3d n %2d: |y| %.4g ok\n", c.rows, c.K, c.type, c.n, s / ref.size());
        HC(hipFree(W));
    }
    HC(hipFree(X)); HC(hipFree(Y)); bk::gemm_fused_split(true);
    printf(bad ? "FAILED %d\n" : "all bit-identical\n", bad);
    return bad;
}
// MoE: n tokens x 8 slots over 256 experts (random distinct per token), HQ3 experts: gate|up (1024 x 2048), down (2048 x 512)
static void moe(int n) {
    const int NE = 256, NU = 8, E = 2048, FF = 512, type = 123;
    const size_t rbg = rbytes(type, E), rbd = rbytes(type, FF), eg = rbg * FF, ed = rbd * E;
    const int LAY = 2;   // distinct weight sets (no L2 reuse between repetitions)
    uint8_t * Wg, * Wu, * Wd; HC(hipMalloc(&Wg, eg * NE * LAY)); HC(hipMalloc(&Wu, eg * NE * LAY)); HC(hipMalloc(&Wd, ed * NE * LAY));
    fill(Wg, eg * NE * LAY, type); fill(Wu, eg * NE * LAY, type); fill(Wd, ed * NE * LAY, type);
    std::vector<const uint8_t *> hg(NE * LAY), hu(NE * LAY), hd(NE * LAY);
    for (int i = 0; i < NE * LAY; ++i) { hg[i] = Wg + i * eg; hu[i] = Wu + i * eg; hd[i] = Wd + i * ed; }
    const uint8_t ** tg, ** tu, ** td; HC(hipMalloc(&tg, NE * LAY * 8)); HC(hipMalloc(&tu, NE * LAY * 8)); HC(hipMalloc(&td, NE * LAY * 8));
    HC(hipMemcpy(tg, hg.data(), NE * LAY * 8, hipMemcpyHostToDevice)); HC(hipMemcpy(tu, hu.data(), NE * LAY * 8, hipMemcpyHostToDevice));
    HC(hipMemcpy(td, hd.data(), NE * LAY * 8, hipMemcpyHostToDevice));
    // routing: token t picks 8 distinct experts, skewed (half from a hot set of 32)
    std::vector<std::vector<int>> per(NE); srand(7);
    for (int t = 0; t < n; ++t) { std::vector<int> ch; while ((int) ch.size() < NU) { int e = rand() % 2 ? rand() % 32 : rand() % NE;
        if (std::find(ch.begin(), ch.end(), e) == ch.end()) ch.push_back(e); } for (int k = 0; k < NU; ++k) per[ch[k]].push_back(t * NU + k); }
    std::vector<int> off(NE + 1, 0), list; int used = 0, maxper = 0;
    for (int e = 0; e < NE; ++e) { off[e] = (int) list.size(); for (int v : per[e]) list.push_back(v); used += !per[e].empty(); maxper = std::max(maxper, (int) per[e].size()); }
    off[NE] = (int) list.size();
    int * doff, * dlist; HC(hipMalloc(&doff, off.size() * 4)); HC(hipMalloc(&dlist, list.size() * 4));
    HC(hipMemcpy(doff, off.data(), off.size() * 4, hipMemcpyHostToDevice)); HC(hipMemcpy(dlist, list.data(), list.size() * 4, hipMemcpyHostToDevice));
    float * X, * GU, * A, * D; HC(hipMalloc(&X, n * E * 4)); HC(hipMalloc(&GU, n * NU * 2 * FF * 4)); HC(hipMalloc(&A, n * NU * FF * 4)); HC(hipMalloc(&D, n * NU * E * 4));
    HC(hipMemset(X, 0, n * E * 4)); HC(hipMemset(A, 0, n * NU * FF * 4));
    hipEvent_t a, b; HC(hipEventCreate(&a)); HC(hipEventCreate(&b)); float ms1, ms2;
    const int R = 64;
    for (int pass = 0; pass < 2; ++pass) {
        HC(hipEventRecord(a));
        for (int i = 0; i < R; ++i) { const int l = i % LAY;
            bk::gemm_moe(0, type, tg + l * NE, tu + l * NE, rbg, E, FF, doff, dlist, NE, X, E, NU, GU, 2 * FF, 0); }
        HC(hipEventRecord(b)); HC(hipEventSynchronize(b)); HC(hipEventElapsedTime(&ms1, a, b));
        HC(hipEventRecord(a));
        for (int i = 0; i < R; ++i) { const int l = i % LAY;
            bk::gemm_moe(0, type, td + l * NE, nullptr, rbd, FF, E, doff, dlist, NE, A, FF, 1, D, E, 0); }
        HC(hipEventRecord(b)); HC(hipEventSynchronize(b)); HC(hipEventElapsedTime(&ms2, a, b));
    }
    const double us1 = 1000.0 * ms1 / R, us2 = 1000.0 * ms2 / R, f1 = used * 2.0 * eg / 300e3, f2 = used * (double) ed / 300e3;
    printf("moe n=%d: %d experts (max %d tok): gate_up %.1f us (floor %.1f), down %.1f us (floor %.1f); x40 layers = %.2f ms (floor %.2f)\n",
           n, used, maxper, us1, f1, us2, f2, 40 * (us1 + us2) / 1000, 40 * (f1 + f2) / 1000);
    HC(hipFree(Wg)); HC(hipFree(Wu)); HC(hipFree(Wd)); HC(hipFree(X)); HC(hipFree(GU)); HC(hipFree(A)); HC(hipFree(D));
}
int main(int argc, char ** argv) {
    if (argc > 1 && !strcmp(argv[1], "check")) return check();
    if (argc > 1 && !strcmp(argv[1], "moe")) { for (int n : {4, 15}) moe(n); return 0; }
    const int n = argc > 1 ? atoi(argv[1]) : 15;
    if (argc > 2) bk::gemm_fused_split(atoi(argv[2]) != 0);
    const Shape sh[] = {{"hc_down 260x8192 Q8R", 260, 8192, 108, 81}, {"gdn_qkvz 12352x2048 Q4K", 12352, 2048, 12, 30},
                        {"hc_up 8192x256 Q6KR", 8192, 256, 114, 81}, {"gdn_out 2048x4096 Q4K", 2048, 4096, 12, 30},
                        {"512x2048 Q8R", 512, 2048, 108, 80}, {"router 257x2048 Q8R", 257, 2048, 108, 40},
                        {"2048x512 Q8R", 2048, 512, 108, 40}, {"attn_qkv 9216x2048 Q4K", 9216, 2048, 12, 10},
                        {"tiny 64x256 Q8R", 64, 256, 108, 0}, {"tiny-split 64x4096 Q8R", 64, 4096, 108, 0}};
    float * X, * Y; HC(hipMalloc(&X, 16 * 8192 * 4)); HC(hipMalloc(&Y, 16 * 16384 * 4));
    std::vector<float> hx(16 * 8192); for (auto & v : hx) v = (rand() % 2001 - 1000) * 1e-3f;
    HC(hipMemcpy(X, hx.data(), hx.size() * 4, hipMemcpyHostToDevice));
    hipStream_t st; HC(hipStreamCreate(&st)); hipEvent_t a, b; HC(hipEventCreate(&a)); HC(hipEventCreate(&b));
    double tot = 0, totf = 0;
    for (const Shape & s : sh) {
        const size_t rb = rbytes(s.type, s.K), bytes = rb * s.rows;
        const int copies = (int) std::max<size_t>(1, (256u << 20) / bytes);   // rotate through 256 MiB: no L2 reuse
        uint8_t * W; HC(hipMalloc(&W, bytes * copies)); HC(hipMemset(W, 0x11, bytes * copies));
        for (int i = 0; i < 5; ++i) bk::gemm(st, s.type, W + (i % copies) * bytes, rb, s.K, s.rows, X, s.K, Y, s.rows, n);
        HC(hipStreamSynchronize(st));
        const int R = 200;
        HC(hipEventRecord(a, st));
        for (int i = 0; i < R; ++i) bk::gemm(st, s.type, W + (i % copies) * bytes, rb, s.K, s.rows, X, s.K, Y, s.rows, n);
        HC(hipEventRecord(b, st)); HC(hipEventSynchronize(b));
        float ms; HC(hipEventElapsedTime(&ms, a, b));
        const double us = 1000.0 * ms / R, floor = bytes / 300e3;   // 300 GB/s in bytes per us
        printf("%-26s %7.1f us  (%5.1f GB/s, floor %5.1f us)  x%d = %.2f ms (floor %.2f)\n", s.nm, us, bytes / us / 1e3, floor, s.calls,
               us * s.calls / 1000, floor * s.calls / 1000);
        tot += us * s.calls / 1000; totf += floor * s.calls / 1000;
        HC(hipFree(W));
    }
    printf("n=%d total %.2f ms, floor %.2f ms\n", n, tot, totf);
}
