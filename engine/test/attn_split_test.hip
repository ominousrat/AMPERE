// Standalone check of bk::attn's split-KV path against the serial kernel (same inputs, small sizes).
// Build: hipcc -O2 -std=c++20 --offload-arch=gfx1200 -I engine/src engine/test/attn_split_test.hip engine/src/batch.hip -o engine/build/attn_split_test
#include "batch.hpp"
#include "kv.hpp"
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { printf("HIP error %s at %d\n", hipGetErrorString(e_), __LINE__); return 2; } } while (0)

__global__ void fill_kv(const float * src, uint8_t * cache, int t) {   // one block per (position, kv head) row
    const int row = blockIdx.x;
    k::kv_store(cache + (size_t) row * k::kv_row_bytes(t), t, threadIdx.x, src[(size_t) row * 256 + threadIdx.x]);
}

static int run(int t, const char * name, int pos0, int n, std::mt19937 & rng) {
    const int nh = 16, nkv = 2, HD = 256, P = pos0 + n, ld = nh * 2 * HD + 2 * nkv * HD;
    std::normal_distribution<float> N(0.f, 1.f);
    std::vector<float> kf((size_t) P * nkv * HD), vf(kf.size()), q((size_t) n * nh * HD), qkv((size_t) n * ld);
    for (auto & x : kf) x = N(rng);
    for (auto & x : vf) x = N(rng);
    for (auto & x : q) x = 2.f * N(rng);
    for (auto & x : qkv) x = N(rng);
    float * dkf, * dvf, * dq, * dqkv, * o0, * o1; uint8_t * kc, * vc;
    const size_t rb = k::kv_row_bytes(t);
    CK(hipMalloc(&dkf, kf.size() * 4)); CK(hipMalloc(&dvf, vf.size() * 4)); CK(hipMalloc(&dq, q.size() * 4)); CK(hipMalloc(&dqkv, qkv.size() * 4));
    CK(hipMalloc(&kc, (size_t) P * nkv * rb)); CK(hipMalloc(&vc, (size_t) P * nkv * rb));
    CK(hipMalloc(&o0, q.size() * 4)); CK(hipMalloc(&o1, q.size() * 4));
    CK(hipMemcpy(dkf, kf.data(), kf.size() * 4, hipMemcpyHostToDevice)); CK(hipMemcpy(dvf, vf.data(), vf.size() * 4, hipMemcpyHostToDevice));
    CK(hipMemcpy(dq, q.data(), q.size() * 4, hipMemcpyHostToDevice)); CK(hipMemcpy(dqkv, qkv.data(), qkv.size() * 4, hipMemcpyHostToDevice));
    fill_kv<<<P * nkv, 256>>>(dkf, kc, t); fill_kv<<<P * nkv, 256>>>(dvf, vc, t);
    CK(hipDeviceSynchronize());
    bk::attn_split_mode(0); bk::attn(0, dq, kc, vc, t, t, dqkv, ld, o0, pos0, n, nh, nkv, HD);
    bk::attn_split_mode(1); bk::attn(0, dq, kc, vc, t, t, dqkv, ld, o1, pos0, n, nh, nkv, HD);
    CK(hipDeviceSynchronize());
    std::vector<float> a(q.size()), b(q.size());
    CK(hipMemcpy(a.data(), o0, a.size() * 4, hipMemcpyDeviceToHost)); CK(hipMemcpy(b.data(), o1, b.size() * 4, hipMemcpyDeviceToHost));
    double worst = 0, mag = 0; bool finite = true;
    for (size_t i = 0; i < a.size(); ++i) {
        finite = finite && std::isfinite(b[i]);
        worst = std::max(worst, (double) std::fabs(a[i] - b[i])); mag = std::max(mag, (double) std::fabs(a[i]));
    }
    const bool ok = finite && worst <= 1e-4 * std::max(1.0, mag);
    printf("%s split vs serial  kv %-5s pos0 %5d n %2d  max |diff| %.2e (max |out| %.2f)\n", ok ? "ok  " : "FAIL", name, pos0, n, worst, mag);
    hipFree(dkf); hipFree(dvf); hipFree(dq); hipFree(dqkv); hipFree(kc); hipFree(vc); hipFree(o0); hipFree(o1);
    return ok ? 0 : 1;
}

int main() {
    std::mt19937 rng(7);
    int bad = 0;
    const struct { int t; const char * n; } types[] = {{k::KV_F16, "f16"}, {k::KV_Q8, "q8_0"}, {k::KV_Q4, "q4_0"}};
    for (auto & ty : types)
        for (int pos0 : {0, 7, 300, 2999})
            for (int n : {1, 5, 16})
                bad += run(ty.t, ty.n, pos0, n, rng);
    printf(bad ? "%d FAILED\n" : "all passed\n", bad);
    return bad ? 1 : 0;
}
