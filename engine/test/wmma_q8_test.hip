// Standalone correctness & timing test for wmma_q8.hpp (register-direct int8 WMMA + hybrid dot4 MoE on gfx1200).
// Compares against bk::gemm / bk::gemm_moe on every supported quant type (Q8_0R, Q4_K, Q5_K, Q6_KR, HQ3, IQ4_XS),
// then benchmarks dense n=15 and MoE n=4,8,15 shapes.
// hipcc -O3 -std=c++20 --offload-arch=gfx1200 -I engine/src engine/test/wmma_q8_test.hip engine/src/batch.hip -o engine/build/wmma_q8_test
#include "batch.hpp"
#include "wmma_q8.hpp"
#include "hostquant.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>

#define HC(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e_)); exit(1); } } while (0)

static size_t rbytes(int type, int K) {
    switch (type) {
        case k::Q8_0R: return (size_t) K / 256 * 272;
        case k::Q6_KR: return k::q6kr_row_bytes(K);
        case k::Q4_K:  return (size_t) K / 256 * 144;
        case k::Q5_K:  return (size_t) K / 256 * 176;
        case k::IQ4_XS: return (size_t) K / 256 * 136;
        case k::HQ3:   return (size_t) K / 256 * 104;
        default: abort();
    }
}

static void make_weights(int type, int rows, int K, std::vector<uint8_t> & out) {
    const size_t rb = rbytes(type, K);
    out.assign((size_t) rows * rb, 0);
    std::vector<float> row(K);
    for (int r = 0; r < rows; ++r) {
        for (int j = 0; j < K; ++j) row[j] = ((rand() % 2001) - 1000) * 1e-3f;
        uint8_t * dst = out.data() + (size_t) r * rb;
        if (type == k::Q8_0R) {
            hq::quant_q8_0r_row(row.data(), dst, K);
        } else if (type == k::Q4_K) {
            hq::quant_q4_k_row(row.data(), nullptr, dst, K);
        } else if (type == k::Q5_K) {
            hq::quant_q5_k_row(row.data(), nullptr, dst, K);
        } else if (type == k::HQ3) {
            hq::quant_hq3_row(row.data(), dst, K);
        } else {
            // valid random bytes with safe finite f16 scales
            for (size_t i = 0; i < rb; ++i) dst[i] = (uint8_t) (rand() & 0x3b);
            if (type == k::Q6_KR) {
                for (int c = 0; c < K / 256; ++c) {
                    __half h = __float2half(0.02f);
                    memcpy(dst + (K >> 1) + (K >> 2) + (K >> 4) + 2 * c, &h, 2);
                }
            } else if (type == k::IQ4_XS) {
                for (int c = 0; c < K / 256; ++c) {
                    __half h = __float2half(0.01f);
                    memcpy(dst + c * 136, &h, 2);
                }
            }
        }
    }
}

static float * g_part_t = nullptr; static size_t g_part_tn = 0;
static bk::wq8::XQ32 * g_xq_t = nullptr; static size_t g_xq_tn = 0;
__global__ void split_sum_t(const float * __restrict__ part, int sp, int n, int rows, float * __restrict__ Y, int ldy, float alpha, float beta) {
    const size_t i = (size_t) blockIdx.x * 256 + threadIdx.x, tot = (size_t) n * rows;
    if (i >= tot) return;
    float a = 0.f;
    for (int z = 0; z < sp; ++z) a += part[(size_t) z * tot + i];
    float * y = Y + (i / rows) * ldy + i % rows;
    *y = beta != 0.f ? alpha * a + beta * *y : alpha * a;
}

template <int T>
static void run_gemm_q8(hipStream_t st, const uint8_t * W, size_t rb, int K, int rows, const float * X, int ldx, float * Y, int ldy, int n,
                        float alpha = 1.f, float beta = 0.f) {
    const int nb = K >> 5;
    const size_t xqn = (size_t) n * nb;
    if (xqn > g_xq_tn) {
        if (g_xq_t) HC(hipFree(g_xq_t));
        HC(hipMalloc(&g_xq_t, xqn * sizeof(bk::wq8::XQ32))); g_xq_tn = xqn;
    }
    bk::wq8::quant_x32_k<<<(unsigned) ((xqn + 31) / 32), 256, 0, st>>>(X, ldx, g_xq_t, nb, n);
    dim3 grid((rows + 63) / 64, (n + 15) / 16);
    const int tiles = grid.x * grid.y, ksteps = K / 256;
    if (tiles < 128 && ksteps >= 2) {
        int sp = std::min((128 + tiles - 1) / tiles, ksteps);
        while (ksteps % sp) --sp;
        const size_t need = (size_t) sp * n * rows;
        if (sp > 1 && need > g_part_tn) {
            if (g_part_t) HC(hipFree(g_part_t));
            HC(hipMalloc(&g_part_t, need * 4)); g_part_tn = need;
        }
        if (sp > 1) grid.z = sp;
    }
    bk::wq8::gemm_q8_k<T><<<grid, 128, 0, st>>>(W, rb, K, rows, g_xq_t, Y, ldy, n, alpha, beta, g_part_t);
    if (grid.z > 1) {
        const size_t tot = (size_t) n * rows;
        split_sum_t<<<(unsigned) ((tot + 255) / 256), 256, 0, st>>>(g_part_t, (int) grid.z, n, rows, Y, ldy, alpha, beta);
    }
}

template <int T>
static void run_gemm_dot4(hipStream_t st, const uint8_t * W, size_t rb, int K, int rows, const float * X, int ldx, float * Y, int ldy, int n,
                          float alpha = 1.f, float beta = 0.f) {
    const int nb = K >> 5;
    const size_t xqn = (size_t) n * nb;
    if (xqn > g_xq_tn) {
        if (g_xq_t) HC(hipFree(g_xq_t));
        HC(hipMalloc(&g_xq_t, xqn * sizeof(bk::wq8::XQ32))); g_xq_tn = xqn;
    }
    bk::wq8::quant_x32_k<<<(unsigned) ((xqn + 31) / 32), 256, 0, st>>>(X, ldx, g_xq_t, nb, n);
    const bool t8 = n <= 8;
    const int TN = t8 ? 8 : 16;
    const int gy = (n + TN - 1) / TN;
    if (K == 256) {
        constexpr int C = 4, RPB = 4 * (32 / C);
        if (t8) bk::wq8::gemm_dot4_xq_k<T, C, 8><<<dim3((rows + RPB - 1) / RPB, gy), 128, 0, st>>>(W, rb, K, rows, g_xq_t, Y, ldy, n, alpha, beta);
        else    bk::wq8::gemm_dot4_xq_k<T, C, 16><<<dim3((rows + RPB - 1) / RPB, gy), 128, 0, st>>>(W, rb, K, rows, g_xq_t, Y, ldy, n, alpha, beta);
    } else if (K == 512) {
        constexpr int C = 8, RPB = 4 * (32 / C);
        if (t8) bk::wq8::gemm_dot4_xq_k<T, C, 8><<<dim3((rows + RPB - 1) / RPB, gy), 128, 0, st>>>(W, rb, K, rows, g_xq_t, Y, ldy, n, alpha, beta);
        else    bk::wq8::gemm_dot4_xq_k<T, C, 16><<<dim3((rows + RPB - 1) / RPB, gy), 128, 0, st>>>(W, rb, K, rows, g_xq_t, Y, ldy, n, alpha, beta);
    } else {
        constexpr int C = 32, RPB = 4 * (32 / C);
        if (t8) bk::wq8::gemm_dot4_xq_k<T, C, 8><<<dim3((rows + RPB - 1) / RPB, gy), 128, 0, st>>>(W, rb, K, rows, g_xq_t, Y, ldy, n, alpha, beta);
        else    bk::wq8::gemm_dot4_xq_k<T, C, 16><<<dim3((rows + RPB - 1) / RPB, gy), 128, 0, st>>>(W, rb, K, rows, g_xq_t, Y, ldy, n, alpha, beta);
    }
}

template <int T>
static bool check_dense(hipStream_t st, const char * name, int rows, int K, int n) {
    const size_t rb = rbytes(T, K);
    std::vector<uint8_t> hw; make_weights(T, rows, K, hw);
    std::vector<float> hx((size_t) n * K);
    for (float & v : hx) v = ((rand() % 2001) - 1000) * 1e-3f;
    uint8_t * dW; float * dX, * dYref, * dYnew;
    HC(hipMalloc(&dW, hw.size())); HC(hipMalloc(&dX, hx.size() * 4));
    HC(hipMalloc(&dYref, (size_t) n * rows * 4)); HC(hipMalloc(&dYnew, (size_t) n * rows * 4));
    HC(hipMemcpy(dW, hw.data(), hw.size(), hipMemcpyHostToDevice));
    HC(hipMemcpy(dX, hx.data(), hx.size() * 4, hipMemcpyHostToDevice));
    bk::gemm(st, T, dW, rb, K, rows, dX, K, dYref, rows, n);
    run_gemm_q8<T>(st, dW, rb, K, rows, dX, K, dYnew, rows, n);
    HC(hipStreamSynchronize(st));
    std::vector<float> a((size_t) n * rows), b((size_t) n * rows);
    HC(hipMemcpy(a.data(), dYref, a.size() * 4, hipMemcpyDeviceToHost));
    HC(hipMemcpy(b.data(), dYnew, b.size() * 4, hipMemcpyDeviceToHost));
    double num = 0, den = 0, mx = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        double d = fabs(a[i] - b[i]); mx = std::max(mx, d);
        num += d * d; den += (double) a[i] * a[i];
    }
    double rel = sqrt(num / std::max(den, 1e-12));
    bool ok = rel < 0.015;   // int8 activation quantization noise is ~0.3-0.5% RMS
    printf("%s dense %-8s %4dx%4d n=%2d: rel_l2=%.5f max_abs=%.4f\n", ok ? "PASS" : "FAIL", name, rows, K, n, rel, mx);
    HC(hipFree(dW)); HC(hipFree(dX)); HC(hipFree(dYref)); HC(hipFree(dYnew));
    return ok;
}

static bool check_moe(hipStream_t st, int n) {
    const int NE = 32, NU = 8, E = 2048, FF = 512, T = k::HQ3;
    const size_t rbg = rbytes(T, E), rbd = rbytes(T, FF), eg = rbg * FF, ed = rbd * E;
    std::vector<uint8_t> wg, wu, wd;
    make_weights(T, NE * FF, E, wg); make_weights(T, NE * FF, E, wu); make_weights(T, NE * E, FF, wd);
    uint8_t * dWg, * dWu, * dWd;
    HC(hipMalloc(&dWg, wg.size())); HC(hipMalloc(&dWu, wu.size())); HC(hipMalloc(&dWd, wd.size()));
    HC(hipMemcpy(dWg, wg.data(), wg.size(), hipMemcpyHostToDevice));
    HC(hipMemcpy(dWu, wu.data(), wu.size(), hipMemcpyHostToDevice));
    HC(hipMemcpy(dWd, wd.data(), wd.size(), hipMemcpyHostToDevice));
    std::vector<const uint8_t *> hg(NE), hu(NE), hd(NE);
    for (int e = 0; e < NE; ++e) { hg[e] = dWg + e * eg; hu[e] = dWu + e * eg; hd[e] = dWd + e * ed; }
    const uint8_t ** tg, ** tu, ** td;
    HC(hipMalloc(&tg, NE * 8)); HC(hipMalloc(&tu, NE * 8)); HC(hipMalloc(&td, NE * 8));
    HC(hipMemcpy(tg, hg.data(), NE * 8, hipMemcpyHostToDevice));
    HC(hipMemcpy(tu, hu.data(), NE * 8, hipMemcpyHostToDevice));
    HC(hipMemcpy(td, hd.data(), NE * 8, hipMemcpyHostToDevice));
    // Skewed routing so some experts have cnt=1..4 (dot4 path) and some have cnt=5..18 (WMMA path)
    std::vector<std::vector<int>> per(NE);
    for (int t = 0; t < n; ++t) {
        std::vector<int> ch;
        ch.push_back(0); // expert 0 always gets all n tokens (tests cnt=n > 4!)
        while ((int) ch.size() < NU) {
            int e = 1 + (rand() % (NE - 1));
            if (std::find(ch.begin(), ch.end(), e) == ch.end()) ch.push_back(e);
        }
        for (int s = 0; s < NU; ++s) per[ch[s]].push_back(t * NU + s);
    }
    std::vector<int> off(NE + 1), list;
    for (int e = 0; e < NE; ++e) { off[e] = (int) list.size(); for (int v : per[e]) list.push_back(v); }
    off[NE] = (int) list.size();
    int * doff, * dlist; HC(hipMalloc(&doff, off.size() * 4)); HC(hipMalloc(&dlist, list.size() * 4));
    HC(hipMemcpy(doff, off.data(), off.size() * 4, hipMemcpyHostToDevice));
    HC(hipMemcpy(dlist, list.data(), list.size() * 4, hipMemcpyHostToDevice));
    std::vector<float> hx(n * E), ha(n * NU * FF);
    for (float & v : hx) v = ((rand() % 2001) - 1000) * 1e-3f;
    for (float & v : ha) v = ((rand() % 2001) - 1000) * 1e-3f;
    float * dX, * dA, * dGUref, * dGUnew, * dDref, * dDnew;
    HC(hipMalloc(&dX, hx.size() * 4)); HC(hipMalloc(&dA, ha.size() * 4));
    HC(hipMalloc(&dGUref, n * NU * 2 * FF * 4)); HC(hipMalloc(&dGUnew, n * NU * 2 * FF * 4));
    HC(hipMalloc(&dDref, n * NU * E * 4)); HC(hipMalloc(&dDnew, n * NU * E * 4));
    HC(hipMemcpy(dX, hx.data(), hx.size() * 4, hipMemcpyHostToDevice));
    HC(hipMemcpy(dA, ha.data(), ha.size() * 4, hipMemcpyHostToDevice));
    bk::wq8::XQ32 * dXq; HC(hipMalloc(&dXq, sizeof(bk::wq8::XQ32) * std::max(n * (E / 32), n * NU * (FF / 32))));

    bk::gemm_moe(st, T, tg, tu, rbg, E, FF, doff, dlist, NE, dX, E, NU, dGUref, 2 * FF, 0);
    bk::wq8::quant_x32_k<<<(n * (E / 32) + 31) / 32, 256, 0, st>>>(dX, E, dXq, E / 32, n);
    bk::wq8::gemm_moe_q8_k<T><<<dim3((2 * FF + 63) / 64, NE), 128, 0, st>>>(tg, tu, rbg, E, FF, doff, dlist, dXq, NU, dGUnew, 2 * FF);

    bk::gemm_moe(st, T, td, nullptr, rbd, FF, E, doff, dlist, NE, dA, FF, 1, dDref, E, 0);
    bk::wq8::quant_x32_k<<<(n * NU * (FF / 32) + 31) / 32, 256, 0, st>>>(dA, FF, dXq, FF / 32, n * NU);
    bk::wq8::gemm_moe_q8_k<T><<<dim3((E + 63) / 64, NE), 128, 0, st>>>(td, nullptr, rbd, FF, E, doff, dlist, dXq, 1, dDnew, E);
    HC(hipStreamSynchronize(st));

    auto cmp = [](const char * tag, float * da, float * db, size_t cnt) {
        std::vector<float> a(cnt), b(cnt);
        HC(hipMemcpy(a.data(), da, cnt * 4, hipMemcpyDeviceToHost));
        HC(hipMemcpy(b.data(), db, cnt * 4, hipMemcpyDeviceToHost));
        double num = 0, den = 0;
        for (size_t i = 0; i < cnt; ++i) { double d = a[i] - b[i]; num += d * d; den += (double) a[i] * a[i]; }
        double rel = sqrt(num / std::max(den, 1e-12));
        bool ok = rel < 0.015;
        printf("%s moe %-8s: rel_l2=%.5f\n", ok ? "PASS" : "FAIL", tag, rel);
        return ok;
    };
    bool ok = cmp("gate_up", dGUref, dGUnew, (size_t) n * NU * 2 * FF) && cmp("down", dDref, dDnew, (size_t) n * NU * E);
    HC(hipFree(dWg)); HC(hipFree(dWu)); HC(hipFree(dWd)); HC(hipFree(tg)); HC(hipFree(tu)); HC(hipFree(td));
    HC(hipFree(doff)); HC(hipFree(dlist)); HC(hipFree(dX)); HC(hipFree(dA)); HC(hipFree(dGUref)); HC(hipFree(dGUnew));
    HC(hipFree(dDref)); HC(hipFree(dDnew)); HC(hipFree(dXq));
    return ok;
}

static void bench_all(hipStream_t st, int n) {
    struct Shape { const char * nm; int rows, K, type, calls; };
    const Shape sh[] = {{"hc_down 260x8192 Q8R", 260, 8192, k::Q8_0R, 81}, {"gdn_qkvz 12352x2048 Q4K", 12352, 2048, k::Q4_K, 30},
                        {"hc_up 8192x256 Q6KR", 8192, 256, k::Q6_KR, 81}, {"gdn_out 2048x4096 Q4K", 2048, 4096, k::Q4_K, 30},
                        {"512x2048 Q8R", 512, 2048, k::Q8_0R, 80}, {"router 257x2048 Q8R", 257, 2048, k::Q8_0R, 40},
                        {"2048x512 Q8R", 2048, 512, k::Q8_0R, 40}, {"attn_qkv 9216x2048 Q4K", 9216, 2048, k::Q4_K, 10}};
    float * X, * Y; HC(hipMalloc(&X, 32 * 8192 * 4)); HC(hipMalloc(&Y, 32 * 16384 * 4));
    std::vector<float> hx(32 * 8192); for (auto & v : hx) v = (rand() % 2001 - 1000) * 1e-3f;
    HC(hipMemcpy(X, hx.data(), hx.size() * 4, hipMemcpyHostToDevice));
    hipEvent_t a, b; HC(hipEventCreate(&a)); HC(hipEventCreate(&b));
    double tot = 0, totf = 0;
    printf("\n--- Dense GEMM dot4 (n=%d) ---\n", n);
    for (const Shape & s : sh) {
        const size_t rb = rbytes(s.type, s.K), bytes = rb * s.rows;
        const int copies = (int) std::max<size_t>(1, (256u << 20) / bytes);
        uint8_t * W; HC(hipMalloc(&W, bytes * copies)); HC(hipMemset(W, 0x11, bytes * copies));
        auto launch = [&](int idx) {
            const uint8_t * wp = W + (idx % copies) * bytes;
            if (s.type == k::Q8_0R) run_gemm_dot4<k::Q8_0R>(st, wp, rb, s.K, s.rows, X, s.K, Y, s.rows, n);
            else if (s.type == k::Q4_K) run_gemm_dot4<k::Q4_K>(st, wp, rb, s.K, s.rows, X, s.K, Y, s.rows, n);
            else if (s.type == k::Q6_KR) run_gemm_dot4<k::Q6_KR>(st, wp, rb, s.K, s.rows, X, s.K, Y, s.rows, n);
        };
        for (int i = 0; i < 5; ++i) launch(i);
        HC(hipStreamSynchronize(st));
        const int R = 200;
        HC(hipEventRecord(a, st));
        for (int i = 0; i < R; ++i) launch(i);
        HC(hipEventRecord(b, st)); HC(hipEventSynchronize(b));
        float ms; HC(hipEventElapsedTime(&ms, a, b));
        const double us = 1000.0 * ms / R, floor = bytes / 300e3;
        printf("%-26s %7.1f us  (%5.1f GB/s, floor %5.1f us)  x%d = %.2f ms (floor %.2f)\n",
               s.nm, us, bytes / us / 1e3, floor, s.calls, us * s.calls / 1000, floor * s.calls / 1000);
        tot += us * s.calls / 1000; totf += floor * s.calls / 1000;
        HC(hipFree(W));
    }
    printf("n=%d total %.2f ms, floor %.2f ms\n", n, tot, totf);
    HC(hipFree(X)); HC(hipFree(Y));
}

static void bench_moe(hipStream_t st, int n) {
    const int NE = 256, NU = 8, E = 2048, FF = 512, type = k::HQ3;
    const size_t rbg = rbytes(type, E), rbd = rbytes(type, FF), eg = rbg * FF, ed = rbd * E;
    const int LAY = 2;
    uint8_t * Wg, * Wu, * Wd;
    HC(hipMalloc(&Wg, eg * NE * LAY)); HC(hipMalloc(&Wu, eg * NE * LAY)); HC(hipMalloc(&Wd, ed * NE * LAY));
    HC(hipMemset(Wg, 0x11, eg * NE * LAY)); HC(hipMemset(Wu, 0x11, eg * NE * LAY)); HC(hipMemset(Wd, 0x11, ed * NE * LAY));
    std::vector<const uint8_t *> hg(NE * LAY), hu(NE * LAY), hd(NE * LAY);
    for (int i = 0; i < NE * LAY; ++i) { hg[i] = Wg + i * eg; hu[i] = Wu + i * eg; hd[i] = Wd + i * ed; }
    const uint8_t ** tg, ** tu, ** td;
    HC(hipMalloc(&tg, NE * LAY * 8)); HC(hipMalloc(&tu, NE * LAY * 8)); HC(hipMalloc(&td, NE * LAY * 8));
    HC(hipMemcpy(tg, hg.data(), NE * LAY * 8, hipMemcpyHostToDevice));
    HC(hipMemcpy(tu, hu.data(), NE * LAY * 8, hipMemcpyHostToDevice));
    HC(hipMemcpy(td, hd.data(), NE * LAY * 8, hipMemcpyHostToDevice));
    std::vector<std::vector<int>> per(NE); srand(7);
    for (int t = 0; t < n; ++t) {
        std::vector<int> ch;
        while ((int) ch.size() < NU) {
            int e = rand() % 2 ? rand() % 32 : rand() % NE;
            if (std::find(ch.begin(), ch.end(), e) == ch.end()) ch.push_back(e);
        }
        for (int s = 0; s < NU; ++s) per[ch[s]].push_back(t * NU + s);
    }
    std::vector<int> off(NE + 1), list; int used = 0, maxper = 0;
    for (int e = 0; e < NE; ++e) {
        off[e] = (int) list.size();
        for (int v : per[e]) list.push_back(v);
        used += !per[e].empty(); maxper = std::max(maxper, (int) per[e].size());
    }
    off[NE] = (int) list.size();
    int * doff, * dlist; HC(hipMalloc(&doff, off.size() * 4)); HC(hipMalloc(&dlist, list.size() * 4));
    HC(hipMemcpy(doff, off.data(), off.size() * 4, hipMemcpyHostToDevice));
    HC(hipMemcpy(dlist, list.data(), list.size() * 4, hipMemcpyHostToDevice));
    float * X, * GU, * A, * D;
    HC(hipMalloc(&X, n * E * 4)); HC(hipMalloc(&GU, n * NU * 2 * FF * 4));
    HC(hipMalloc(&A, n * NU * FF * 4)); HC(hipMalloc(&D, n * NU * E * 4));
    HC(hipMemset(X, 0, n * E * 4)); HC(hipMemset(A, 0, n * NU * FF * 4));
    bk::wq8::XQ32 * dXq; HC(hipMalloc(&dXq, sizeof(bk::wq8::XQ32) * std::max(n * (E / 32), n * NU * (FF / 32))));
    hipEvent_t a, b; HC(hipEventCreate(&a)); HC(hipEventCreate(&b)); float ms1, ms2;
    const int R = 64;
    for (int pass = 0; pass < 2; ++pass) {
        HC(hipEventRecord(a, st));
        for (int i = 0; i < R; ++i) {
            const int l = i % LAY;
            bk::wq8::quant_x32_k<<<(n * (E / 32) + 31) / 32, 256, 0, st>>>(X, E, dXq, E / 32, n);
            bk::wq8::gemm_moe_q8_k<type><<<dim3((2 * FF + 63) / 64, NE), 128, 0, st>>>(tg + l * NE, tu + l * NE, rbg, E, FF, doff, dlist, dXq, NU, GU, 2 * FF);
        }
        HC(hipEventRecord(b, st)); HC(hipEventSynchronize(b)); HC(hipEventElapsedTime(&ms1, a, b));
        HC(hipEventRecord(a, st));
        for (int i = 0; i < R; ++i) {
            const int l = i % LAY;
            bk::wq8::quant_x32_k<<<(n * NU * (FF / 32) + 31) / 32, 256, 0, st>>>(A, FF, dXq, FF / 32, n * NU);
            bk::wq8::gemm_moe_q8_k<type><<<dim3((E + 63) / 64, NE), 128, 0, st>>>(td + l * NE, nullptr, rbd, FF, E, doff, dlist, dXq, 1, D, E);
        }
        HC(hipEventRecord(b, st)); HC(hipEventSynchronize(b)); HC(hipEventElapsedTime(&ms2, a, b));
    }
    const double us1 = 1000.0 * ms1 / R, us2 = 1000.0 * ms2 / R, f1 = used * 2.0 * eg / 300e3, f2 = used * (double) ed / 300e3;
    printf("moe_q8 n=%2d: %d experts (max %d tok): gate_up %.1f us (floor %.1f), down %.1f us (floor %.1f); x40 layers = %.2f ms (floor %.2f)\n",
           n, used, maxper, us1, f1, us2, f2, 40 * (us1 + us2) / 1000, 40 * (f1 + f2) / 1000);
    HC(hipFree(Wg)); HC(hipFree(Wu)); HC(hipFree(Wd)); HC(hipFree(tg)); HC(hipFree(tu)); HC(hipFree(td));
    HC(hipFree(doff)); HC(hipFree(dlist)); HC(hipFree(X)); HC(hipFree(GU)); HC(hipFree(A)); HC(hipFree(D)); HC(hipFree(dXq));
}

int main() {
    srand(123);
    hipStream_t st; HC(hipStreamCreate(&st));
    bool ok = true;
    ok &= check_dense<k::Q8_0R>(st, "Q8_0R", 260, 2048, 15);
    ok &= check_dense<k::Q8_0R>(st, "Q8_0R", 257, 8192, 7);
    ok &= check_dense<k::Q4_K>(st, "Q4_K", 512, 2048, 15);
    ok &= check_dense<k::Q4_K>(st, "Q4_K", 300, 4096, 19);
    ok &= check_dense<k::Q5_K>(st, "Q5_K", 512, 2048, 15);
    ok &= check_dense<k::Q6_KR>(st, "Q6_KR", 512, 256, 15);
    ok &= check_dense<k::HQ3>(st, "HQ3", 512, 2048, 15);
    ok &= check_dense<k::IQ4_XS>(st, "IQ4_XS", 512, 2048, 15);
    ok &= check_moe(st, 15);
    ok &= check_moe(st, 20);
    if (!ok) return 1;
    bench_all(st, 15);
    bench_all(st, 8);
    printf("\n--- MoE GEMM hybrid dot4 + int8 WMMA ---\n");
    for (int n : {4, 8, 15, 24}) bench_moe(st, n);
    return 0;
}
