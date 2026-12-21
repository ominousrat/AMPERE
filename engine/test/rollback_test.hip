// Standalone test for zero-replay wide-verify rollback (bk::gdn_rollback + bk::ple_rollback):
// verifies bit-exactness against running full gdn_conv + gdn_rec + ple on the accepted prefix m < n,
// and times the 30-layer rollback kernel on gfx1200.
// hipcc -O3 -std=c++20 --offload-arch=gfx1200 -I engine/src engine/test/rollback_test.hip engine/src/batch.hip -o engine/build/rollback_test
#include "batch.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>

#define HC(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e_)); exit(1); } } while (0)

static void rand_f(std::vector<float> & v, float scale = 0.5f) {
    for (float & x : v) x = ((rand() % 2001) - 1000) * 1e-3f * scale;
}

int main() {
    srand(42);
    const int n_recr = 30, nk = 16, nv = 32, dk = 128, nch = 2 * nk * dk + nv * dk;
    const int ldb = nch + nv * dk + 2 * nv + 4;
    const int N = 16, E = 2048, HC_ = 4, kern = 4, dil = 3, hl = (kern - 1) * dil;
    const float eps = 1e-6f;
    hipStream_t st; HC(hipStreamCreate(&st));

    // --- 1. PLE rollback bit-exact test
    {
        const int ldkv = HC_ * E + E;
        std::vector<float> h_rin(N * HC_ * E), h_kv(N * ldkv), h_wk(HC_ * E), h_wq(HC_ * E), h_wc(HC_ * E), h_hin(hl * HC_ * E);
        rand_f(h_rin); rand_f(h_kv); rand_f(h_wk); rand_f(h_wq); rand_f(h_wc); rand_f(h_hin);
        std::vector<__half> h_cw(HC_ * E * kern);
        for (auto & x : h_cw) x = __float2half(((rand() % 2001) - 1000) * 1e-3f);
        float * d_rin, * d_rout, * d_kv, * d_wk, * d_wq, * d_wc, * d_hin, * d_hout_full, * d_hout_ref, * d_hout_rb, * d_gates, * d_save;
        __half * d_cw;
        auto mal = [](auto *& p, size_t n) { HC(hipMalloc(&p, n * sizeof(*p))); };
        mal(d_rin, h_rin.size()); mal(d_rout, h_rin.size()); mal(d_kv, h_kv.size());
        mal(d_wk, h_wk.size()); mal(d_wq, h_wq.size()); mal(d_wc, h_wc.size());
        mal(d_hin, h_hin.size()); mal(d_hout_full, h_hin.size()); mal(d_hout_ref, h_hin.size()); mal(d_hout_rb, h_hin.size());
        mal(d_gates, N * 8); mal(d_save, N * HC_ * E); mal(d_cw, h_cw.size());
        HC(hipMemcpy(d_rin, h_rin.data(), h_rin.size() * 4, hipMemcpyHostToDevice));
        HC(hipMemcpy(d_kv, h_kv.data(), h_kv.size() * 4, hipMemcpyHostToDevice));
        HC(hipMemcpy(d_wk, h_wk.data(), h_wk.size() * 4, hipMemcpyHostToDevice));
        HC(hipMemcpy(d_wq, h_wq.data(), h_wq.size() * 4, hipMemcpyHostToDevice));
        HC(hipMemcpy(d_wc, h_wc.data(), h_wc.size() * 4, hipMemcpyHostToDevice));
        HC(hipMemcpy(d_hin, h_hin.data(), h_hin.size() * 4, hipMemcpyHostToDevice));
        HC(hipMemcpy(d_cw, h_cw.data(), h_cw.size() * 2, hipMemcpyHostToDevice));
        // Full N-token pass saving xn
        bk::ple(st, d_rin, d_rout, nullptr, nullptr, 0, d_kv, ldkv, d_wk, d_wq, d_wc, d_cw, d_hin, d_hout_full, d_gates, N, E, HC_, kern, dil, eps, d_save);
        for (int m : {1, 3, 7, 9, 12, 15}) {
            bk::ple(st, d_rin, d_rout, nullptr, nullptr, 0, d_kv, ldkv, d_wk, d_wq, d_wc, d_cw, d_hin, d_hout_ref, d_gates, m, E, HC_, kern, dil, eps);
            bk::ple_rollback(st, d_hin, d_hout_rb, d_save, m, E, HC_, kern, dil);
            HC(hipStreamSynchronize(st));
            std::vector<float> a(h_hin.size()), b(h_hin.size());
            HC(hipMemcpy(a.data(), d_hout_ref, a.size() * 4, hipMemcpyDeviceToHost));
            HC(hipMemcpy(b.data(), d_hout_rb, b.size() * 4, hipMemcpyDeviceToHost));
            if (memcmp(a.data(), b.data(), a.size() * 4) != 0) {
                fprintf(stderr, "FAIL: PLE rollback mismatch at m=%d\n", m); return 1;
            }
        }
        printf("PASS: PLE rollback bit-identical across m={1,3,7,9,12,15}\n");
        HC(hipFree(d_rin)); HC(hipFree(d_rout)); HC(hipFree(d_kv)); HC(hipFree(d_wk)); HC(hipFree(d_wq)); HC(hipFree(d_wc));
        HC(hipFree(d_hin)); HC(hipFree(d_hout_full)); HC(hipFree(d_hout_ref)); HC(hipFree(d_hout_rb));
        HC(hipFree(d_gates)); HC(hipFree(d_save)); HC(hipFree(d_cw));
    }

    // --- 2. GDN rollback bit-exact test (2 layers for accuracy, then 30 layers for timing)
    {
        const int NL = 2;
        const size_t csz = 3 * (size_t) nch, ssz = (size_t) nv * dk * dk;
        std::vector<float> h_big(N * ldb), h_cw(4 * nch), h_dt(nv), h_a(nv), h_nw(dk), h_cs(csz), h_st(ssz);
        rand_f(h_big, 0.3f); rand_f(h_cw, 0.2f); rand_f(h_dt, 0.2f); rand_f(h_a, 0.2f);
        for (float & x : h_a) x = -fabsf(x) - 0.1f;
        rand_f(h_nw, 0.5f); rand_f(h_cs, 0.2f); rand_f(h_st, 0.1f);
        float * d_big, * d_conv, * d_go, * d_nw;
        HC(hipMalloc(&d_big, h_big.size() * 4)); HC(hipMalloc(&d_conv, N * nch * 4));
        HC(hipMalloc(&d_go, N * nv * dk * 4)); HC(hipMalloc(&d_nw, dk * 4));
        HC(hipMemcpy(d_big, h_big.data(), h_big.size() * 4, hipMemcpyHostToDevice));
        HC(hipMemcpy(d_nw, h_nw.data(), dk * 4, hipMemcpyHostToDevice));
        std::vector<bk::RbLayer> rbl(NL);
        std::vector<float *> cs_ref(NL), st_ref(NL);
        for (int l = 0; l < NL; ++l) {
            float * cw, * dt, * sa, * cs, * S, * xb, * bab;
            HC(hipMalloc(&cw, 4 * nch * 4)); HC(hipMalloc(&dt, nv * 4)); HC(hipMalloc(&sa, nv * 4));
            HC(hipMalloc(&cs, 5 * csz * 4)); HC(hipMalloc(&S, 5 * ssz * 4));
            HC(hipMalloc(&xb, N * nch * 4)); HC(hipMalloc(&bab, N * 2 * nv * 4));
            HC(hipMalloc(&cs_ref[l], csz * 4)); HC(hipMalloc(&st_ref[l], ssz * 4));
            HC(hipMemcpy(cw, h_cw.data(), 4 * nch * 4, hipMemcpyHostToDevice));
            HC(hipMemcpy(dt, h_dt.data(), nv * 4, hipMemcpyHostToDevice));
            HC(hipMemcpy(sa, h_a.data(), nv * 4, hipMemcpyHostToDevice));
            HC(hipMemcpy(cs + 2 * csz, h_cs.data(), csz * 4, hipMemcpyHostToDevice));
            HC(hipMemcpy(S + 2 * ssz, h_st.data(), ssz * 4, hipMemcpyHostToDevice));
            rbl[l] = bk::RbLayer{cw, dt, sa, cs, S, xb, bab};
        }
        bk::RbLayer * rbl_d; HC(hipMalloc(&rbl_d, NL * sizeof(bk::RbLayer)));
        HC(hipMemcpy(rbl_d, rbl.data(), NL * sizeof(bk::RbLayer), hipMemcpyHostToDevice));
        for (int m : {1, 4, 9, 15}) {
            // Re-run N-token forward pass saving x_buf/ba_buf (since rollback overwrites x_buf in-place)
            for (int l = 0; l < NL; ++l) {
                bk::gdn_conv(st, d_big, ldb, rbl[l].conv_state + 2 * csz, rbl[l].conv_state + 3 * csz, rbl[l].conv_w, d_conv, nch, N,
                             rbl[l].x_buf, rbl[l].ba_buf, nv, nv * dk);
                bk::gdn_rec(st, d_conv, nch, d_big, ldb, rbl[l].dt, rbl[l].ssm_a, rbl[l].state + 2 * ssz, rbl[l].state + 3 * ssz, d_nw, d_go, nk, nv, eps, N);
            }
            // Reference: run prefix m from slot 2 -> ref
            for (int l = 0; l < NL; ++l) {
                bk::gdn_conv(st, d_big, ldb, rbl[l].conv_state + 2 * csz, cs_ref[l], rbl[l].conv_w, d_conv, nch, m);
                bk::gdn_rec(st, d_conv, nch, d_big, ldb, rbl[l].dt, rbl[l].ssm_a, rbl[l].state + 2 * ssz, st_ref[l], d_nw, d_go, nk, nv, eps, m);
            }
            // Rollback: slot 2 -> slot 3 over m tokens
            bk::gdn_rollback(st, rbl_d, NL, 2, 3, nch, nk, nv, eps, m);
            HC(hipStreamSynchronize(st));
            for (int l = 0; l < NL; ++l) {
                std::vector<float> a(csz), b(csz), sa(ssz), sb(ssz);
                HC(hipMemcpy(a.data(), cs_ref[l], csz * 4, hipMemcpyDeviceToHost));
                HC(hipMemcpy(b.data(), rbl[l].conv_state + 3 * csz, csz * 4, hipMemcpyDeviceToHost));
                if (memcmp(a.data(), b.data(), csz * 4) != 0) {
                    fprintf(stderr, "FAIL: GDN conv_state rollback mismatch at l=%d m=%d\n", l, m); return 1;
                }
                HC(hipMemcpy(sa.data(), st_ref[l], ssz * 4, hipMemcpyDeviceToHost));
                HC(hipMemcpy(sb.data(), rbl[l].state + 3 * ssz, ssz * 4, hipMemcpyDeviceToHost));
                if (memcmp(sa.data(), sb.data(), ssz * 4) != 0) {
                    float md = 0.f; for (size_t i = 0; i < ssz; ++i) md = fmaxf(md, fabsf(sa[i] - sb[i]));
                    fprintf(stderr, "FAIL: GDN state rollback mismatch at l=%d m=%d (max diff %g)\n", l, m, md); return 1;
                }
            }
        }
        printf("PASS: GDN conv_state + state rollback bit-identical across m={1,4,9,15}\n");
        for (int l = 0; l < NL; ++l) {
            HC(hipFree((void *) rbl[l].conv_w)); HC(hipFree((void *) rbl[l].dt)); HC(hipFree((void *) rbl[l].ssm_a));
            HC(hipFree(rbl[l].conv_state)); HC(hipFree(rbl[l].state)); HC(hipFree(rbl[l].x_buf)); HC(hipFree(rbl[l].ba_buf));
            HC(hipFree(cs_ref[l])); HC(hipFree(st_ref[l]));
        }
        HC(hipFree(rbl_d)); HC(hipFree(d_big)); HC(hipFree(d_conv)); HC(hipFree(d_go)); HC(hipFree(d_nw));
    }

    // --- 3. Timing of full 30-layer GDN rollback
    {
        const size_t csz = 3 * (size_t) nch, ssz = (size_t) nv * dk * dk;
        float * cw, * dt, * sa, * cs, * S, * xb, * bab;
        HC(hipMalloc(&cw, 4 * nch * 4)); HC(hipMalloc(&dt, nv * 4)); HC(hipMalloc(&sa, nv * 4));
        HC(hipMalloc(&cs, (size_t) n_recr * 2 * csz * 4)); HC(hipMalloc(&S, (size_t) n_recr * 2 * ssz * 4));
        HC(hipMalloc(&xb, (size_t) n_recr * N * nch * 4)); HC(hipMalloc(&bab, (size_t) n_recr * N * 2 * nv * 4));
        HC(hipMemset(cw, 0, 4 * nch * 4)); HC(hipMemset(dt, 0, nv * 4)); HC(hipMemset(sa, 0, nv * 4));
        HC(hipMemset(cs, 0, (size_t) n_recr * 2 * csz * 4)); HC(hipMemset(S, 0, (size_t) n_recr * 2 * ssz * 4));
        HC(hipMemset(xb, 0, (size_t) n_recr * N * nch * 4)); HC(hipMemset(bab, 0, (size_t) n_recr * N * 2 * nv * 4));
        std::vector<bk::RbLayer> rbl(n_recr);
        for (int l = 0; l < n_recr; ++l)
            rbl[l] = bk::RbLayer{cw, dt, sa, cs + (size_t) l * 2 * csz, S + (size_t) l * 2 * ssz,
                                 xb + (size_t) l * N * nch, bab + (size_t) l * N * 2 * nv};
        bk::RbLayer * rbl_d; HC(hipMalloc(&rbl_d, n_recr * sizeof(bk::RbLayer)));
        HC(hipMemcpy(rbl_d, rbl.data(), n_recr * sizeof(bk::RbLayer), hipMemcpyHostToDevice));
        hipEvent_t e0, e1; HC(hipEventCreate(&e0)); HC(hipEventCreate(&e1));
        for (int m : {1, 4, 8, 15}) {
            for (int i = 0; i < 3; ++i) bk::gdn_rollback(st, rbl_d, n_recr, 0, 1, nch, nk, nv, eps, m);
            HC(hipStreamSynchronize(st));
            const int R = 20;
            HC(hipEventRecord(e0, st));
            for (int i = 0; i < R; ++i) bk::gdn_rollback(st, rbl_d, n_recr, 0, 1, nch, nk, nv, eps, m);
            HC(hipEventRecord(e1, st)); HC(hipEventSynchronize(e1));
            float ms; HC(hipEventElapsedTime(&ms, e0, e1));
            printf("30-layer GDN rollback m=%2d: %.3f ms\n", m, ms / R);
        }
        HC(hipFree(cw)); HC(hipFree(dt)); HC(hipFree(sa)); HC(hipFree(cs)); HC(hipFree(S)); HC(hipFree(xb)); HC(hipFree(bab)); HC(hipFree(rbl_d));
    }
    return 0;
}
