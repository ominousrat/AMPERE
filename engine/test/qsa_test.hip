// Standalone test for Qwen4 QSA Lightning Indexer (pool update, ReLU scoring, 2-stage radix top-512,
// and sparse mattn::attn<8> over 64k context with linear + TreeWY masks).
// Build & run via tools/gpu_run.sh:
//   hipcc -O3 -std=c++20 --offload-arch=gfx1200 engine/test/qsa_test.hip -o /tmp/qsa_test && tools/gpu_run.sh 30 /tmp/qsa_test
#include "../src/mattn.hpp"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define HC(x) do { hipError_t e = (x); if (e != hipSuccess) { fprintf(stderr, "HIP err %d at %d: %s\n", (int)e, __LINE__, hipGetErrorString(e)); exit(1); } } while (0)

constexpr int IDIM = 128;
constexpr int IH = 4;
constexpr int KPOOL = 4;
constexpr int TOP_P = 512;

// Key mapping for non-negative float score: top 16 bits of IEEE754 float (sign bit is 0 -> 0..32767 monotonic!)
// Coarse pass: bits [30:23] (8-bit exponent, 256 bins); fine pass: bits [22:15] (top 8 mantissa bits, 256 bins)
__device__ __forceinline__ unsigned score_key(float s) {
    return s > 0.f ? __float_as_uint(s) : 0u;
}

// Zero-LDS RDNA4 WMMA QSA Lightning Indexer scorer:
// Each wave holds all Q[nt*4][128] in registers (qa0[8], qa1[8]), then streams 16 pools/step via coalesced 16B loads
// and v_wmma_f32_16x16x16_f16_w32_gfx12 (0 LDS, 1 shuffle per 16 pools!).
__global__ __launch_bounds__(256)
void qsa_score_k(const float * __restrict__ q, const __half * __restrict__ kp,
                 float * __restrict__ scores, unsigned * __restrict__ hist0,
                 int nt, int n_pool) {
    using h8 = mattn::h8;
    using f8 = mattn::f8;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int l16 = lane & 15, kh8 = (lane >> 4) * 8;
    const int nq = nt * IH;   // <= 32 rows (2 WMMA row tiles of 16)
    h8 qa0[8], qa1[8];
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        const int d0 = ks * 16 + kh8;
        const int r0 = l16, r1 = 16 + l16;
        for (int j = 0; j < 8; ++j) {
            qa0[ks][j] = r0 < nq ? (_Float16) q[r0 * IDIM + d0 + j] : (_Float16) 0.f;
            qa1[ks][j] = r1 < nq ? (_Float16) q[r1 * IDIM + d0 + j] : (_Float16) 0.f;
        }
    }
    constexpr float inv_sq = 0.08838834764831845f;
    const int stride = gridDim.x * 8 * 16;
    for (int p0 = (blockIdx.x * 8 + w) * 16; p0 < n_pool; p0 += stride) {
        const int p = p0 + l16;
        const bool valid = p < n_pool;
        f8 a0 = {0,0,0,0,0,0,0,0}, a1 = {0,0,0,0,0,0,0,0};
        const _Float16 * krow = valid ? (const _Float16 *) (kp + (size_t) p * IDIM) : nullptr;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            h8 b;
            if (valid) b = *(const h8 *) (krow + ks * 16 + kh8);
            else { for (int j = 0; j < 8; ++j) b[j] = (_Float16) 0.f; }
            a0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(qa0[ks], b, a0);
            if (nq > 16) a1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(qa1[ks], b, a1);
        }
        // In WMMA output: lane owns column l16 (= pool p) and rows kh8 + 0..7 (= 2 consecutive tokens x 4 heads)
        const float s0 = fmaxf(a0[0], 0.f) + fmaxf(a0[1], 0.f) + fmaxf(a0[2], 0.f) + fmaxf(a0[3], 0.f);
        const float s1 = fmaxf(a0[4], 0.f) + fmaxf(a0[5], 0.f) + fmaxf(a0[6], 0.f) + fmaxf(a0[7], 0.f);
        float best = fmaxf(s0, s1);
        if (nq > 16) {
            const float s2 = fmaxf(a1[0], 0.f) + fmaxf(a1[1], 0.f) + fmaxf(a1[2], 0.f) + fmaxf(a1[3], 0.f);
            const float s3 = fmaxf(a1[4], 0.f) + fmaxf(a1[5], 0.f) + fmaxf(a1[6], 0.f) + fmaxf(a1[7], 0.f);
            best = fmaxf(best, fmaxf(s2, s3));
        }
        best = fmaxf(best, __shfl_xor(best, 16, 32)) * inv_sq;
        if (lane < 16 && valid) {
            scores[p] = best;
            const unsigned k = score_key(best);
            atomicAdd(&hist0[(k >> 23) & 255u], 1u);
        }
    }
}

// 1-block 2-stage radix top-K selector over scores[0..n_pool): finds exact top TOP_P pools + tail
__global__ __launch_bounds__(256)
void qsa_select_k(const float * __restrict__ scores, const unsigned * __restrict__ hist0,
                  int * __restrict__ sel_pos, int * __restrict__ n_sel_out,
                  int n_pool, int pos0, int nt) {
    __shared__ unsigned sh_h[256], sh_cut0, sh_cut1, sh_above0, sh_rem, sh_cnt;
    const int t = threadIdx.x;
    sh_h[t] = hist0[t];
    __syncthreads();
    if (t == 0) {
        unsigned acc = 0; int b0 = 0;
        for (int b = 255; b >= 0; --b) {
            if (acc + sh_h[b] >= (unsigned) TOP_P) { b0 = b; break; }
            acc += sh_h[b];
        }
        sh_cut0 = (unsigned) b0;
        sh_above0 = acc;
    }
    __syncthreads();
    const unsigned c0 = sh_cut0;
    sh_h[t] = 0;
    __syncthreads();
    for (int p = t; p < n_pool; p += 256) {
        const unsigned k = score_key(scores[p]);
        if (((k >> 23) & 255u) == c0) atomicAdd(&sh_h[(k >> 15) & 255u], 1u);
    }
    __syncthreads();
    if (t == 0) {
        unsigned acc = sh_above0; int b1 = 0;
        for (int b = 255; b >= 0; --b) {
            if (acc + sh_h[b] >= (unsigned) TOP_P) { b1 = b; break; }
            acc += sh_h[b];
        }
        sh_cut1 = (unsigned) b1;
        sh_rem = (unsigned) TOP_P - acc;
        sh_cnt = 0;
    }
    __syncthreads();
    const unsigned cut_key = (c0 << 23) | (sh_cut1 << 15);
    const unsigned cut_hi = cut_key + (1u << 15);
    // Pass A: emit strictly above cut_key (key >= cut_hi)
    for (int p = t; p < n_pool; p += 256) {
        const unsigned k = score_key(scores[p]);
        if (k >= cut_hi) {
            const unsigned slot = atomicAdd(&sh_cnt, 1u);
            if (slot < (unsigned) TOP_P) {
                const int base = p * KPOOL;
                sel_pos[slot * 4 + 0] = base + 0;
                sel_pos[slot * 4 + 1] = base + 1;
                sel_pos[slot * 4 + 2] = base + 2;
                sel_pos[slot * 4 + 3] = base + 3;
            }
        }
    }
    __syncthreads();
    // Pass B: fill remaining ties inside [cut_key, cut_hi)
    for (int p = t; p < n_pool; p += 256) {
        const unsigned k = score_key(scores[p]);
        if (k >= cut_key && k < cut_hi) {
            const unsigned slot = atomicAdd(&sh_cnt, 1u);
            if (slot < (unsigned) TOP_P) {
                const int base = p * KPOOL;
                sel_pos[slot * 4 + 0] = base + 0;
                sel_pos[slot * 4 + 1] = base + 1;
                sel_pos[slot * 4 + 2] = base + 2;
                sel_pos[slot * 4 + 3] = base + 3;
            }
        }
    }
    __syncthreads();
    const int n_kept = min(TOP_P, (int) sh_cnt) * KPOOL;
    const int tail0 = n_pool * KPOOL, n_tail = (pos0 + nt) - tail0;
    if (t < n_tail) sel_pos[n_kept + t] = tail0 + t;
    if (t == 0) *n_sel_out = n_kept + n_tail;
}

__shared__ mattn::Scratch8 g_sm;

__global__ __launch_bounds__(256)
void sparse_mattn_k(const float * q, const uint8_t * kc, const uint8_t * vc,
                    const int * sel_pos, int n_sel, int pos0, int nt,
                    const unsigned * anc_mask, float * out) {
    const int gg = blockIdx.x;
    const unsigned kb = k::kv_row_bytes(k::KV_Q8), vb = k::kv_row_bytes(k::KV_Q4);
    const uint8_t * kb0 = kc + (size_t) gg * kb, * vb0 = vc + (size_t) gg * vb;
    const size_t ks = (size_t) 2 * kb, vs = (size_t) 2 * vb;
    mattn::attn<8, k::KV_Q8, k::KV_Q4>(
        nt, pos0, 0, n_sel, []() -> mattn::Scratch8 & { return g_sm; },
        [&](int n, int hh) { return q + ((size_t) n * 16 + gg * 8 + hh) * 256; },
        [&](int p) { return kb0 + (size_t) p * ks; },
        [&](int p) { return vb0 + (size_t) p * vs; },
        [&](int n, int hh) { return out + ((size_t) n * 16 + gg * 8 + hh) * 260; },
        [] { return false; }, anc_mask, sel_pos);
}

static uint32_t rng_s = 0x12345678u;
static float frand() {
    rng_s ^= rng_s << 13; rng_s ^= rng_s >> 17; rng_s ^= rng_s << 5;
    return ((float) (rng_s & 0xffffu) / 32768.f) - 1.0f;
}

int main() {
    const int pos0 = 63090;
    const int nt = 8;
    const int n_pool = pos0 / KPOOL;   // 15772
    const int npos = pos0 + nt;        // 63098

    // 1. Test QSA scoring + 2-stage radix top-512 selection at 63k context
    std::vector<float> hq(nt * IH * IDIM);
    for (float & v : hq) v = frand();
    std::vector<__half> hkp((size_t) n_pool * IDIM);
    for (int p = 0; p < n_pool; ++p) {
        // Plant 512 high-signal pools with varying strengths so top-512 is unambiguous
        const float boost = (p % 29 == 7) ? 2.5f : 0.4f;
        for (int d = 0; d < IDIM; ++d) hkp[(size_t) p * IDIM + d] = __float2half(frand() * boost);
    }

    // CPU exact scores
    std::vector<float> ref_sc(n_pool, 0.f);
    for (int p = 0; p < n_pool; ++p) {
        float best = 0.f;
        for (int n = 0; n < nt; ++n) {
            float sc = 0.f;
            for (int h = 0; h < IH; ++h) {
                float d = 0.f;
                for (int i = 0; i < IDIM; ++i)
                    d += hq[(n * IH + h) * IDIM + i] * __half2float(hkp[(size_t) p * IDIM + i]);
                if (d > 0.f) sc += d;
            }
            sc /= sqrtf((float) IDIM);
            if (sc > best) best = sc;
        }
        ref_sc[p] = best;
    }

    float * dq = nullptr, * dsc = nullptr;
    __half * dkp = nullptr;
    unsigned * dhist = nullptr;
    int * dsel = nullptr, * dnsel = nullptr;
    HC(hipMalloc(&dq, hq.size() * 4));
    HC(hipMalloc(&dkp, hkp.size() * 2));
    HC(hipMalloc(&dsc, n_pool * 4));
    HC(hipMalloc(&dhist, 256 * 4));
    HC(hipMalloc(&dsel, (TOP_P * 4 + 64) * 4));
    HC(hipMalloc(&dnsel, 4));
    HC(hipMemcpy(dq, hq.data(), hq.size() * 4, hipMemcpyHostToDevice));
    HC(hipMemcpy(dkp, hkp.data(), hkp.size() * 2, hipMemcpyHostToDevice));

    HC(hipMemset(dhist, 0, 256 * 4));
    qsa_score_k<<<32, 256>>>(dq, dkp, dsc, dhist, nt, n_pool);
    qsa_select_k<<<1, 256>>>(dsc, dhist, dsel, dnsel, n_pool, pos0, nt);
    HC(hipDeviceSynchronize());

    std::vector<float> gsc(n_pool);
    HC(hipMemcpy(gsc.data(), dsc, n_pool * 4, hipMemcpyDeviceToHost));
    float max_sc_err = 0.f;
    for (int p = 0; p < n_pool; ++p) max_sc_err = fmaxf(max_sc_err, fabsf(gsc[p] - ref_sc[p]));

    int h_nsel = 0;
    HC(hipMemcpy(&h_nsel, dnsel, 4, hipMemcpyDeviceToHost));
    std::vector<int> hsel(h_nsel);
    HC(hipMemcpy(hsel.data(), dsel, h_nsel * 4, hipMemcpyDeviceToHost));

    // Verify exact top-512 recall (within 15-bit float key tie tolerance)
    std::vector<float> sorted_sc = ref_sc;
    std::nth_element(sorted_sc.begin(), sorted_sc.begin() + TOP_P, sorted_sc.end(), std::greater<float>());
    const float kth = sorted_sc[TOP_P - 1];
    int below_kth = 0;
    for (int i = 0; i < TOP_P; ++i) {
        const int p = hsel[i * 4] / 4;
        if (ref_sc[p] < kth - 1e-3f) ++below_kth;
    }
    const int exp_nsel = TOP_P * 4 + (npos - n_pool * 4);
    printf("QSA score/select @ 63k ctx: n_sel=%d (exp %d), max_score_err=%.2e, below_kth=%d\n",
           h_nsel, exp_nsel, max_sc_err, below_kth);
    if (h_nsel != exp_nsel || max_sc_err > 2e-3f || below_kth > 0) {
        fprintf(stderr, "FAIL: QSA score/select mismatch!\n");
        return 1;
    }

    // Benchmark QSA score + select latency at 63k ctx
    hipEvent_t e0, e1; HC(hipEventCreate(&e0)); HC(hipEventCreate(&e1));
    HC(hipEventRecord(e0));
    for (int r = 0; r < 50; ++r) {
        HC(hipMemsetAsync(dhist, 0, 256 * 4, 0));
        qsa_score_k<<<32, 256>>>(dq, dkp, dsc, dhist, nt, n_pool);
        qsa_select_k<<<1, 256>>>(dsc, dhist, dsel, dnsel, n_pool, pos0, nt);
    }
    HC(hipEventRecord(e1)); HC(hipEventSynchronize(e1));
    float ms = 0.f; HC(hipEventElapsedTime(&ms, e0, e1));
    printf("QSA score+select latency (63k ctx, nt=8): %.2f us/layer (%.3f ms / 10 layers)\n",
           ms * 1000.f / 50.f, ms / 5.f);

    // 2. Test sparse mattn::attn<8> against exact f64 reference (both linear and TreeWY anc_mask)
    const unsigned kb = k::kv_row_bytes(k::KV_Q8), vb = k::kv_row_bytes(k::KV_Q4);
    std::vector<uint8_t> hkc((size_t) npos * 2 * kb), hvc((size_t) npos * 2 * vb);
    std::vector<float> hqa(nt * 16 * 256);
    for (float & v : hqa) v = frand() * 0.5f;
    // Fill KV cache with valid Q8_0 / Q4_0 blocks
    for (int p = 0; p < npos; ++p) {
        for (int g = 0; g < 2; ++g) {
            uint8_t * kr = hkc.data() + ((size_t) p * 2 + g) * kb;
            uint8_t * vr = hvc.data() + ((size_t) p * 2 + g) * vb;
            for (int b = 0; b < 8; ++b) {
                __half sc = __float2half(0.02f);
                memcpy(kr + b * 34, &sc, 2);
                for (int i = 0; i < 32; ++i) kr[b * 34 + 2 + i] = (uint8_t) (int8_t) ((p * 7 + b * 3 + i) % 31 - 15);
                memcpy(vr + b * 18, &sc, 2);
                for (int i = 0; i < 16; ++i) vr[b * 18 + 2 + i] = (uint8_t) (((p + i) & 15) | (((p + b + i) & 15) << 4));
            }
        }
    }
    uint8_t * dkc = nullptr, * dvc = nullptr;
    float * dqa = nullptr, * dout = nullptr;
    unsigned * dam = nullptr;
    HC(hipMalloc(&dkc, hkc.size())); HC(hipMalloc(&dvc, hvc.size()));
    HC(hipMalloc(&dqa, hqa.size() * 4)); HC(hipMalloc(&dout, nt * 16 * 260 * 4));
    HC(hipMalloc(&dam, 8 * 4));
    HC(hipMemcpy(dkc, hkc.data(), hkc.size(), hipMemcpyHostToDevice));
    HC(hipMemcpy(dvc, hvc.data(), hvc.size(), hipMemcpyHostToDevice));
    HC(hipMemcpy(dqa, hqa.data(), hqa.size() * 4, hipMemcpyHostToDevice));
    unsigned ham[8] = {0x01, 0x03, 0x07, 0x05, 0x0f, 0x15, 0x23, 0x47};
    HC(hipMemcpy(dam, ham, 8 * 4, hipMemcpyHostToDevice));

    for (int is_tree = 0; is_tree < 2; ++is_tree) {
        sparse_mattn_k<<<2, 256>>>(dqa, dkc, dvc, dsel, h_nsel, pos0, nt, is_tree ? dam : nullptr, dout);
        HC(hipDeviceSynchronize());
        std::vector<float> hout(nt * 16 * 260);
        HC(hipMemcpy(hout.data(), dout, hout.size() * 4, hipMemcpyDeviceToHost));
        double worst_rel = 0.0;
        for (int n = 0; n < nt; ++n) {
            for (int h = 0; h < 16; ++h) {
                const int gg = h / 8;
                std::vector<double> scores(h_nsel, -1e30);
                double mx = -1e30;
                for (int ii = 0; ii < h_nsel; ++ii) {
                    const int p = hsel[ii];
                    const bool ok = !is_tree ? (p <= pos0 + n) : (p < pos0 || ((ham[n] >> (p - pos0)) & 1u) != 0u);
                    if (!ok) continue;
                    const uint8_t * kr = hkc.data() + ((size_t) p * 2 + gg) * kb;
                    double dot = 0.0;
                    for (int b = 0; b < 8; ++b) {
                        __half sc; memcpy(&sc, kr + b * 34, 2);
                        const double d = (double) __half2float(sc);
                        for (int i = 0; i < 32; ++i)
                            dot += (double) hqa[(n * 16 + h) * 256 + b * 32 + i] * d * (double) (int8_t) kr[b * 34 + 2 + i];
                    }
                    scores[ii] = dot / sqrt(256.0);
                    mx = std::max(mx, scores[ii]);
                }
                std::vector<double> oref(256, 0.0);
                double lsum = 0.0;
                for (int ii = 0; ii < h_nsel; ++ii) {
                    if (scores[ii] <= -1e20) continue;
                    const double w = exp(scores[ii] - mx);
                    lsum += w;
                    const int p = hsel[ii];
                    const uint8_t * vr = hvc.data() + ((size_t) p * 2 + gg) * vb;
                    for (int b = 0; b < 8; ++b) {
                        __half sc; memcpy(&sc, vr + b * 18, 2);
                        const double d = (double) __half2float(sc);
                        for (int i = 0; i < 16; ++i) {
                            const uint8_t byte = vr[b * 18 + 2 + i];
                            oref[b * 32 + i]      += w * d * (double) ((int)(byte & 15) - 8);
                            oref[b * 32 + 16 + i] += w * d * (double) ((int)(byte >> 4) - 8);
                        }
                    }
                }
                const float * go = hout.data() + (n * 16 + h) * 260;
                const float gl = go[257];
                double num = 0.0, den = 0.0;
                for (int d = 0; d < 256; ++d) {
                    const double gv = (double) go[d] / (double) gl;
                    const double rv = oref[d] / lsum;
                    num += (gv - rv) * (gv - rv);
                    den += rv * rv;
                }
                worst_rel = std::max(worst_rel, sqrt(num / (den + 1e-12)));
            }
        }
        printf("sparse mattn<8> (%s, 63k ctx -> %d pos): worst rel err = %.3e\n",
               is_tree ? "TreeWY" : "linear", h_nsel, worst_rel);
        if (worst_rel > 5e-3) { fprintf(stderr, "FAIL: sparse mattn err too high!\n"); return 1; }
    }

    // Compare sparse (2058 pos) vs dense (63098 pos) mattn<8> latency
    HC(hipEventRecord(e0));
    for (int r = 0; r < 20; ++r) sparse_mattn_k<<<2, 256>>>(dqa, dkc, dvc, dsel, h_nsel, pos0, nt, nullptr, dout);
    HC(hipEventRecord(e1)); HC(hipEventSynchronize(e1));
    float ms_sp = 0.f; HC(hipEventElapsedTime(&ms_sp, e0, e1));

    HC(hipEventRecord(e0));
    for (int r = 0; r < 5; ++r) sparse_mattn_k<<<2, 256>>>(dqa, dkc, dvc, nullptr, npos, pos0, nt, nullptr, dout);
    HC(hipEventRecord(e1)); HC(hipEventSynchronize(e1));
    float ms_dn = 0.f; HC(hipEventElapsedTime(&ms_dn, e0, e1));

    printf("mattn<8> @ 63k ctx (2 blocks, unsplit): dense=%.1f us/layer vs QSA-sparse=%.1f us/layer (%.1fx speedup!)\n",
           ms_dn * 1000.f / 5.f, ms_sp * 1000.f / 20.f, (ms_dn / 5.f) / (ms_sp / 20.f));
    printf("ALL QSA TESTS PASSED!\n");
    return 0;
}
