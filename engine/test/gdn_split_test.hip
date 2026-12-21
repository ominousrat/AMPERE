// Standalone check of bk::gdn_rec's column-split path against the original one-block-per-head kernel: outputs and the
// final recurrent state, Qwen4 sizes (nk 16, nv 32, 128-dim heads), random inputs.
// Build: hipcc -O2 -std=c++20 --offload-arch=gfx1200 -I engine/src engine/test/gdn_split_test.hip engine/src/batch.hip -o engine/build/gdn_split_test
#include "batch.hpp"
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { printf("HIP error %s at %d\n", hipGetErrorString(e_), __LINE__); return 2; } } while (0)

static double maxdiff(const std::vector<float> & a, const std::vector<float> & b, double & mag, bool & finite) {
    double w = 0; mag = 0; finite = true;
    for (size_t i = 0; i < a.size(); ++i) {
        finite = finite && std::isfinite(b[i]);
        w = std::max(w, (double) std::fabs(a[i] - b[i])); mag = std::max(mag, (double) std::fabs(a[i]));
    }
    return w;
}

static int run(int n, std::mt19937 & rng) {
    const int nk = 16, nv = 32, DK = 128, nch = 2 * nk * DK + nv * DK, ldb = nch + nv * DK + 2 * nv + 4;
    std::normal_distribution<float> N(0.f, 1.f);
    std::vector<float> conv((size_t) n * nch), big((size_t) n * ldb), dt(nv), a(nv), s0((size_t) nv * DK * DK), nw(DK);
    for (auto & x : conv) x = N(rng);
    for (auto & x : big) x = N(rng);
    for (auto & x : dt) x = 0.5f * N(rng);
    for (auto & x : a) x = -std::fabs(N(rng));
    for (auto & x : s0) x = 0.1f * N(rng);
    for (auto & x : nw) x = 1.f + 0.1f * N(rng);
    float * dc, * db, * ddt, * da, * ds0, * dnw, * s1a, * s1b, * oa, * ob;
    const size_t on = (size_t) n * nv * DK;
    CK(hipMalloc(&dc, conv.size() * 4)); CK(hipMalloc(&db, big.size() * 4)); CK(hipMalloc(&ddt, nv * 4)); CK(hipMalloc(&da, nv * 4));
    CK(hipMalloc(&ds0, s0.size() * 4)); CK(hipMalloc(&dnw, DK * 4)); CK(hipMalloc(&s1a, s0.size() * 4)); CK(hipMalloc(&s1b, s0.size() * 4));
    CK(hipMalloc(&oa, on * 4)); CK(hipMalloc(&ob, on * 4));
    CK(hipMemcpy(dc, conv.data(), conv.size() * 4, hipMemcpyHostToDevice)); CK(hipMemcpy(db, big.data(), big.size() * 4, hipMemcpyHostToDevice));
    CK(hipMemcpy(ddt, dt.data(), nv * 4, hipMemcpyHostToDevice)); CK(hipMemcpy(da, a.data(), nv * 4, hipMemcpyHostToDevice));
    CK(hipMemcpy(ds0, s0.data(), s0.size() * 4, hipMemcpyHostToDevice)); CK(hipMemcpy(dnw, nw.data(), DK * 4, hipMemcpyHostToDevice));
    bk::gdn_split_mode(0); bk::gdn_rec(0, dc, nch, db, ldb, ddt, da, ds0, s1a, dnw, oa, nk, nv, 1e-6f, n);
    bk::gdn_split_mode(1); bk::gdn_rec(0, dc, nch, db, ldb, ddt, da, ds0, s1b, dnw, ob, nk, nv, 1e-6f, n);
    CK(hipDeviceSynchronize());
    std::vector<float> o1(on), o2(on), t1(s0.size()), t2(s0.size());
    CK(hipMemcpy(o1.data(), oa, on * 4, hipMemcpyDeviceToHost)); CK(hipMemcpy(o2.data(), ob, on * 4, hipMemcpyDeviceToHost));
    CK(hipMemcpy(t1.data(), s1a, t1.size() * 4, hipMemcpyDeviceToHost)); CK(hipMemcpy(t2.data(), s1b, t2.size() * 4, hipMemcpyDeviceToHost));
    double mo, ms; bool fo, fs;
    const double dout = maxdiff(o1, o2, mo, fo), dst = maxdiff(t1, t2, ms, fs);
    const bool ok = fo && fs && dout <= 1e-4 * std::max(1.0, mo) && dst <= 1e-4 * std::max(1.0, ms);
    printf("%s gdn split vs one-block  n %4d  out max |diff| %.2e (max %.2f)  state max |diff| %.2e (max %.2f)\n", ok ? "ok  " : "FAIL", n, dout, mo, dst, ms);
    for (float * p : {dc, db, ddt, da, ds0, dnw, s1a, s1b, oa, ob}) hipFree(p);
    return ok ? 0 : 1;
}

int main() {
    std::mt19937 rng(11);
    int bad = 0;
    for (int n : {1, 2, 4, 15, 16, 64, 300}) bad += run(n, rng);
    printf(bad ? "%d FAILED\n" : "all passed\n", bad);
    return bad ? 1 : 0;
}
