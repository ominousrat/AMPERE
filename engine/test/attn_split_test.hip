// Standalone check of bk::attn (serial and split-KV paths) against a reference kernel: the original one-position-per-step
// loop, copied here verbatim so a change to the shared attn_range cannot hide behind itself.
// Build: hipcc -O2 -std=c++20 --offload-arch=gfx1200 -I engine/src engine/test/attn_split_test.hip engine/src/batch.hip -o engine/build/attn_split_test
#include "batch.hpp"
#include "kv.hpp"
#include "q8.hpp"
#include "quant.hpp"
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { printf("HIP error %s at %d\n", hipGetErrorString(e_), __LINE__); return 2; } } while (0)

__global__ void fill_kv(const float * src, uint8_t * cache, int t) {   // one block per (position, kv head) row
    const int row = blockIdx.x;
    k::kv_store(cache + (size_t) row * k::kv_row_bytes(t), t, threadIdx.x, src[(size_t) row * 256 + threadIdx.x]);
}

__global__ __launch_bounds__(256) void attn_ref_k(const float * __restrict__ q, const uint8_t * __restrict__ kc, const uint8_t * __restrict__ vc,
                                                  int tk, int tv, const float * __restrict__ qkv, int ld, float * __restrict__ out, int pos0, int n,
                                                  int nh, int nkv) {
    using namespace k;
    constexpr int HD = 256, PL = HD / 32;
    const int h = blockIdx.x, lane = threadIdx.x & 31, t = blockIdx.y * 8 + (threadIdx.x >> 5);
    if (t >= n) return;
    const int gq = h / (nh / nkv), np = pos0 + t + 1;
    const float scale = rsqrtf((float) HD);
    float qr[PL], acc[PL];
    for (int i = 0; i < PL; ++i) { qr[i] = q[((size_t) t * nh + h) * HD + lane * PL + i] * scale; acc[i] = 0.f; }
    float m = -FLT_MAX, l = 0.f;
    const unsigned kb = kv_row_bytes(tk), vb = kv_row_bytes(tv);
    for (int p = 0; p < np; ++p) {
        float kv[PL];
        kv_load8(kc + ((size_t) p * nkv + gq) * kb, tk, lane, kv);
        float s = 0.f;
        for (int i = 0; i < PL; ++i) s += qr[i] * kv[i];
        s = dsum<32>(s);
        const float mn = fmaxf(m, s), c0 = __expf(m - mn), e = __expf(s - mn);
        l = l * c0 + e;
        kv_load8(vc + ((size_t) p * nkv + gq) * vb, tv, lane, kv);
        for (int i = 0; i < PL; ++i) acc[i] = acc[i] * c0 + e * kv[i];
        m = mn;
    }
    const float * gr = qkv + (size_t) t * ld + h * 2 * HD + HD;
    for (int i = 0; i < PL; ++i) out[((size_t) t * nh + h) * HD + lane * PL + i] = acc[i] / l * sigm(gr[lane * PL + i]);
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
    attn_ref_k<<<dim3(nh, (n + 7) / 8), 256>>>(dq, kc, vc, t, t, dqkv, ld, o0, pos0, n, nh, nkv);
    CK(hipDeviceSynchronize());
    std::vector<float> ref(q.size()), b(q.size());
    CK(hipMemcpy(ref.data(), o0, ref.size() * 4, hipMemcpyDeviceToHost));
    int bad = 0;
    for (int variant = 0; variant < 4; ++variant) {   // {per-head, grouped} x {serial (prefill), split (wide verify)}
        const int mode = variant & 1, grp = variant >> 1;
        bk::attn_group_mode(grp); bk::attn_split_mode(mode); bk::attn(0, dq, kc, vc, t, t, dqkv, ld, o1, pos0, n, nh, nkv, HD);
        CK(hipDeviceSynchronize());
        CK(hipMemcpy(b.data(), o1, b.size() * 4, hipMemcpyDeviceToHost));
        double worst = 0, mag = 0; bool finite = true;
        for (size_t i = 0; i < ref.size(); ++i) {
            finite = finite && std::isfinite(b[i]);
            worst = std::max(worst, (double) std::fabs(ref[i] - b[i])); mag = std::max(mag, (double) std::fabs(ref[i]));
        }
        const bool ok = finite && worst <= 1e-4 * std::max(1.0, mag);
        bad += !ok;
        printf("%s %-7s %-6s vs reference  kv %-5s pos0 %5d n %2d  max |diff| %.2e (max |out| %.2f)\n", ok ? "ok  " : "FAIL", grp ? "grouped" : "head", mode ? "split" : "serial",
               name, pos0, n, worst, mag);
    }
    hipFree(dkf); hipFree(dvf); hipFree(dq); hipFree(dqkv); hipFree(kc); hipFree(vc); hipFree(o0); hipFree(o1);
    return bad;
}

int main() {
    std::mt19937 rng(7);
    int bad = 0;
    const struct { int t; const char * n; } types[] = {{k::KV_F16, "f16"}, {k::KV_Q8, "q8_0"}, {k::KV_Q4, "q4_0"}};
    for (auto & ty : types)
        for (int pos0 : {0, 2, 7, 300, 2999})
            for (int n : {1, 3, 5, 16, 40})
                bad += run(ty.t, ty.n, pos0, n, rng);
    printf(bad ? "%d FAILED\n" : "all passed\n", bad);
    return bad ? 1 : 0;
}
