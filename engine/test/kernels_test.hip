// Standalone checks of the decode megakernel's device building blocks against host references (no model needed):
//   - D8<T>::f<N>: int8-activation dot products of every weight layout (incl. the repacked Q8_0R / Q6_KR)
//   - xp_run / XP: the transposing wave reduction
//   - kv_store / kv_load8: the KV-cache codecs (f16, q8_0, q4_0)
// Small single-launch kernels without loops that wait on anything (safe to run on the desktop GPU).
//   hipcc -O3 -std=c++20 --offload-arch=gfx1200 -Isrc test/kernels_test.hip -o build/kernels_test && build/kernels_test
#include "quant.hpp"
#include "q8.hpp"
#include "kv.hpp"
#include "hostquant.hpp"
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>

using namespace k;

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "%s: %s\n", #x, hipGetErrorString(e_)); exit(2); } } while (0)

static int fails = 0;

// ---------------------------------------------------------------- D8
// one wave per row, lane = 64-value chunk; x quantized on the device exactly as the megakernel does (quant64)
template <int T, int N>
__global__ void k_d8(const uint8_t * W, size_t rb, int K, int rows, const float * X, float * out) {
    const int lane = threadIdx.x & 31, r = blockIdx.x;
    float acc[N];
    for (int n = 0; n < N; ++n) acc[n] = 0.f;
    if (lane < K / 64) {
        XQ x[N];
        for (int n = 0; n < N; ++n) quant64(X + (size_t) n * K + 64 * lane, x[n]);
        D8<T>::template f<N>(W + (size_t) r * rb, K, lane, x, acc);
    }
    for (int n = 0; n < N; ++n) {
        const float v = dsum<32>(acc[n]);
        if (lane == 0) out[(size_t) n * rows + r] = v;
    }
}

static uint16_t h16(float f) { return hq::f32_to_fp16(f); }

// random source blocks of GGUF type t (row of K values); f16 scale fields set to sane values
static std::vector<uint8_t> rand_row(int t, int K, std::mt19937 & rng) {
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_real_distribution<float> sc(0.002f, 0.02f);
    size_t bs = 0, bv = 256;
    switch (t) { case 8: bs = 34; bv = 32; break; case 12: bs = 144; break; case 13: bs = 176; break; case 14: bs = 210; break; case 23: bs = 136; break; }
    std::vector<uint8_t> r(K / bv * bs);
    for (auto & b : r) b = (uint8_t) byte(rng);
    for (int b = 0; b < (int) (K / bv); ++b) {
        uint8_t * p = r.data() + b * bs;
        uint16_t d = h16(sc(rng)), dm = h16(sc(rng));
        switch (t) {
            case 8: memcpy(p, &d, 2); for (int i = 0; i < 32; ++i) if (p[2 + i] == 0x80) p[2 + i] = 0x81; break;
            case 12: case 13: memcpy(p, &d, 2); memcpy(p + 2, &dm, 2); break;
            case 14: memcpy(p + 208, &d, 2); break;
            case 23: memcpy(p, &d, 2); break;
        }
    }
    return r;
}

// host mirror of quant32 (the device's rounding: rintf of v * 127 / amax)
static void quant_ref(const float * v, float * xq, float & sum) {
    float am = 0.f, sm = 0.f;
    for (int i = 0; i < 32; ++i) { am = std::max(am, std::fabs(v[i])); sm += v[i]; }
    const float d = am / 127.0f, id = am > 0.f ? 127.0f / am : 0.f;
    for (int i = 0; i < 32; ++i) xq[i] = d * std::nearbyint(v[i] * id);
    sum = sm;
}

template <int T, int N>
static void test_d8(const char * name, int src_type, int K, int rows, std::mt19937 & rng) {
    std::vector<uint8_t> src; size_t rb_src = 0;
    for (int r = 0; r < rows; ++r) { auto row = rand_row(src_type, K, rng); rb_src = row.size(); src.insert(src.end(), row.begin(), row.end()); }
    std::vector<uint8_t> dev; size_t rb = 0;
    const int ty = hq::dense_layout(src_type, K, rows, rb_src, src.data(), dev, rb);
    if (ty != T) { printf("FAIL %s: layout %d, expected %d\n", name, ty, T); ++fails; return; }
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> X((size_t) N * K);
    for (auto & v : X) v = nd(rng);
    for (int i = 0; i < K; i += 97) X[i] *= 8.f;   // a few outliers per token
    uint8_t * dW; float * dX, * dO;
    CK(hipMalloc(&dW, dev.size())); CK(hipMalloc(&dX, X.size() * 4)); CK(hipMalloc(&dO, (size_t) N * rows * 4));
    CK(hipMemcpy(dW, dev.data(), dev.size(), hipMemcpyHostToDevice)); CK(hipMemcpy(dX, X.data(), X.size() * 4, hipMemcpyHostToDevice));
    k_d8<T, N><<<rows, 32>>>(dW, rb, K, rows, dX, dO);
    CK(hipGetLastError()); CK(hipDeviceSynchronize());
    std::vector<float> O((size_t) N * rows);
    CK(hipMemcpy(O.data(), dO, O.size() * 4, hipMemcpyDeviceToHost));
    CK(hipFree(dW)); CK(hipFree(dX)); CK(hipFree(dO));
    // references: exact float x, and x as quantized (the K-quant min terms use the exact float sums, like the device)
    double worst_q = 0, worst_f = 0;
    std::vector<float> w(K), xq(K), sums(K / 32);
    for (int n = 0; n < N; ++n) {
        const float * x = X.data() + (size_t) n * K;
        for (int b = 0; b < K / 32; ++b) quant_ref(x + 32 * b, xq.data() + 32 * b, sums[b]);
        for (int r = 0; r < rows; ++r) {
            hq::deq_row((uint32_t) src_type, src.data() + r * rb_src, w.data(), K);
            double ref_f = 0, ref_q = 0, mag = 0;
            if (src_type == 12 || src_type == 13) {   // w = a_b q - m_b per 32 values
                for (int i = 0; i < K; ++i) { ref_f += (double) w[i] * x[i]; ref_q += (double) w[i] * xq[i]; mag += std::fabs((double) w[i] * x[i]); }
                // the device subtracts m_b * sum(x) (exact float sum), not m_b * sum(xq)
                const size_t bs = src_type == 12 ? 144 : 176;
                for (int sb = 0; sb < K / 256; ++sb) {
                    const uint8_t * blk = src.data() + r * rb_src + sb * bs;
                    const float dmin = hq::rd16(blk + 2);
                    for (int j = 0; j < 8; ++j) {
                        uint8_t scv, mv; hq::scale_min_k4(j, blk + 4, scv, mv);
                        const float mb = dmin * mv;
                        double sq = 0; for (int i = 0; i < 32; ++i) sq += xq[sb * 256 + 32 * j + i];
                        ref_q += -(double) mb * (sums[sb * 8 + j] - sq);   // device: - mb * sum(x) instead of - mb * sum(xq)
                    }
                }
            } else {
                for (int i = 0; i < K; ++i) { ref_f += (double) w[i] * x[i]; ref_q += (double) w[i] * xq[i]; mag += std::fabs((double) w[i] * x[i]); }
            }
            const double got = O[(size_t) n * rows + r];
            worst_q = std::max(worst_q, std::fabs(got - ref_q) / (mag + 1e-9));
            worst_f = std::max(worst_f, std::fabs(got - ref_f) / (mag + 1e-9));
        }
    }
    const bool ok = worst_q < 1e-4 && worst_f < 2e-2;
    printf("%s %-24s K=%-5d N=%d  err vs quantized-x ref %.2e, vs float ref %.2e\n", ok ? "ok  " : "FAIL", name, K, N, worst_q, worst_f);
    if (!ok) ++fails;
}

// ---------------------------------------------------------------- xp_run
template <int V, int W>
__global__ void k_xp(const float * in, float * out) {   // in[lane][V]; out[v] = sum over lanes of group 0..W
    const int lane = threadIdx.x & 31;
    float v[V];
    for (int i = 0; i < V; ++i) v[i] = in[lane * V + i];
    xp_run<V, W>(v);
    if (XP<V, W>::writer(lane)) {
        const int b0 = XP<V, W>::base(lane);
        for (int j = 0; j < XP<V, W>::OUT; ++j) out[(lane / W) * V + b0 + j] = v[j];
    }
}
template <int V, int W>
static void test_xp(std::mt19937 & rng) {
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    std::vector<float> in(32 * V), out(32 / W * V, -12345.f);
    for (auto & v : in) v = u(rng);
    float * di, * dO;
    CK(hipMalloc(&di, in.size() * 4)); CK(hipMalloc(&dO, out.size() * 4));
    CK(hipMemcpy(di, in.data(), in.size() * 4, hipMemcpyHostToDevice)); CK(hipMemcpy(dO, out.data(), out.size() * 4, hipMemcpyHostToDevice));
    k_xp<V, W><<<1, 32>>>(di, dO); CK(hipGetLastError()); CK(hipDeviceSynchronize());
    CK(hipMemcpy(out.data(), dO, out.size() * 4, hipMemcpyDeviceToHost)); CK(hipFree(di)); CK(hipFree(dO));
    double worst = 0;
    for (int gq = 0; gq < 32 / W; ++gq)
        for (int i = 0; i < V; ++i) {
            double r = 0; for (int l = 0; l < W; ++l) r += in[(gq * W + l) * V + i];
            worst = std::max(worst, std::fabs(r - out[gq * V + i]));
        }
    const bool ok = worst < 1e-5;
    printf("%s xp_run<V=%d, W=%d>  max err %.2e\n", ok ? "ok  " : "FAIL", V, W, worst);
    if (!ok) ++fails;
}

// ---------------------------------------------------------------- kv codec
__global__ void k_kv(int t, const float * in, uint8_t * row, float * out) {
    kv_store(row, t, threadIdx.x, in[threadIdx.x]);
    __syncthreads();
    if (threadIdx.x < 32) {
        float o[8]; kv_load8(row, t, threadIdx.x, o);
        for (int i = 0; i < 8; ++i) out[8 * threadIdx.x + i] = o[i];
    }
}
static void test_kv(int t, const char * name, std::mt19937 & rng) {
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> in(256), out(256);
    for (auto & v : in) v = nd(rng);
    in[37] = -5.f; in[200] = 4.f;
    float * di, * dO; uint8_t * dr;
    CK(hipMalloc(&di, 1024)); CK(hipMalloc(&dO, 1024)); CK(hipMalloc(&dr, 512));
    CK(hipMemcpy(di, in.data(), 1024, hipMemcpyHostToDevice));
    k_kv<<<1, 256>>>(t, di, dr, dO); CK(hipGetLastError()); CK(hipDeviceSynchronize());
    CK(hipMemcpy(out.data(), dO, 1024, hipMemcpyDeviceToHost));
    CK(hipFree(di)); CK(hipFree(dO)); CK(hipFree(dr));
    // expected: ggml-style quantization of each 32-block
    double worst = 0, worst_rel = 0;
    for (int b = 0; b < 8; ++b) {
        const float * v = in.data() + 32 * b;
        float am = 0.f, mx = 0.f;
        for (int i = 0; i < 32; ++i) if (std::fabs(v[i]) > am) { am = std::fabs(v[i]); mx = v[i]; }
        for (int i = 0; i < 32; ++i) {
            float e;
            if (t == KV_Q8) { const float d = hq::fp16_to_f32(h16(am / 127.f)); e = d * std::nearbyint(v[i] * 127.f / am); }
            else if (t == KV_Q4) {
                const float d = mx / -8.f, id = d != 0.f ? 1.f / d : 0.f;
                const int q = std::min(15, std::max(0, (int) (v[i] * id + 8.5f)));
                e = hq::fp16_to_f32(h16(d)) * (q - 8);
            } else e = hq::fp16_to_f32(h16(v[i]));
            worst = std::max(worst, (double) std::fabs(out[32 * b + i] - e));
            worst_rel = std::max(worst_rel, (double) std::fabs(out[32 * b + i] - v[i]) / am);
        }
    }
    const double lim = t == KV_Q4 ? 0.13 : t == KV_Q8 ? 0.005 : 0.001;
    const bool ok = worst < 1e-3 && worst_rel < lim;
    printf("%s kv %-5s  max err vs ggml-style %.2e, vs float %.3f of block max\n", ok ? "ok  " : "FAIL", name, worst, worst_rel);
    if (!ok) ++fails;
}

int main() {
    std::mt19937 rng(1234);
    test_d8<Q4_K, 1>("Q4_K", 12, 2048, 64, rng);
    test_d8<Q4_K, 4>("Q4_K", 12, 2048, 64, rng);
    test_d8<Q4_K, 4>("Q4_K (down)", 12, 512, 64, rng);
    test_d8<Q5_K, 1>("Q5_K", 13, 2048, 64, rng);
    test_d8<Q5_K, 4>("Q5_K", 13, 2048, 64, rng);
    test_d8<IQ4_XS, 1>("IQ4_XS", 23, 2048, 64, rng);
    test_d8<IQ4_XS, 4>("IQ4_XS", 23, 2048, 64, rng);
    test_d8<IQ4_XS, 4>("IQ4_XS (down)", 23, 512, 64, rng);
    test_d8<Q8_0R, 1>("Q8_0 -> Q8_0R", 8, 2048, 64, rng);
    test_d8<Q8_0R, 4>("Q8_0 -> Q8_0R", 8, 2048, 64, rng);
    test_d8<Q8_0R, 4>("Q8_0 -> Q8_0R (down)", 8, 512, 64, rng);
    test_d8<Q6_KR, 1>("Q6_K -> Q6_KR", 14, 2048, 64, rng);
    test_d8<Q6_KR, 4>("Q6_K -> Q6_KR", 14, 2048, 64, rng);
    test_d8<Q6_KR, 4>("Q6_K -> Q6_KR (hc_up)", 14, 256, 64, rng);
    test_d8<Q6_KR, 1>("Q6_K -> Q6_KR (hc_up)", 14, 256, 64, rng);
    test_xp<1, 32>(rng); test_xp<2, 32>(rng); test_xp<4, 32>(rng); test_xp<8, 32>(rng);
    test_xp<4, 8>(rng); test_xp<8, 8>(rng); test_xp<16, 8>(rng); test_xp<2, 8>(rng);
    test_xp<4, 4>(rng); test_xp<16, 4>(rng); test_xp<1, 4>(rng); test_xp<8, 4>(rng);
    test_kv(KV_F16, "f16", rng); test_kv(KV_Q8, "q8_0", rng); test_kv(KV_Q4, "q4_0", rng);
    printf(fails ? "%d FAILED\n" : "all passed\n", fails);
    return fails ? 1 : 0;
}
