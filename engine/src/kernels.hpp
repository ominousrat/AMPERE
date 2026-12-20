#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <cstddef>

namespace k {
enum { F32 = 0, F16 = 1, Q8_0 = 8, Q4_K = 12, Q5_K = 13, Q6_K = 14, IQ4_NL = 20, IQ4_XS = 23, BF16 = 30 };

void launch_matvec(hipStream_t s, int type, const uint8_t * W, size_t rb, int K, const float * x, float * y, int nrows,
                   float alpha, int accum, int silu_x);
void launch_hc_pre(hipStream_t st, float * res, const float * add, const float * inj, const float * w, float * xn, int n, int hc, float eps);
void launch_hc_mix_out(hipStream_t st, const float * xn, const float * gate, float * out, int n, int hc);
void launch_hc_init(hipStream_t st, float * res, const float * emb, int n, int hc);
void launch_hc_post(hipStream_t st, float * res, const float * add, const float * inj, int n, int hc);
void launch_moe_topk(hipStream_t st, const float * logits, int ne, int k, int * ids, float * wts, unsigned * counts);
void launch_moe_gate_up(hipStream_t st, int te, int ts, const uint8_t * const * gtab, const uint8_t * const * utab, const uint8_t * sg,
                        const uint8_t * su, const int * ids, const float * x, float * h, int nff, size_t rbe, size_t rbs, int k);
void launch_moe_down(hipStream_t st, int te, int ts, const uint8_t * const * dtab, const uint8_t * sd, const int * ids, const float * wts,
                     const float * h, float * out, int nff, int n, size_t rbe, size_t rbs, int k);
void launch_ssm_conv(hipStream_t st, const float * x, float * state, const float * w, float * out, int nch);
void launch_gdn(hipStream_t st, const float * conv, const float * ba, const float * dt, const float * a, float * state, float * o,
                const float * z, const float * nw, float * out, int nk, int nv, float eps);
void launch_attn(hipStream_t st, const float * qkv, const float * qnw, const float * knw, float * qbuf, __half * kc, __half * vc,
                 const int * pos, float * part, float * out, int nh, int nkv, int hd, int nrot, float base, float eps, int NS);
void launch_ple(hipStream_t st, float * res, const float * kv, const float * wk, const float * wq, const float * wc, const __half * cw,
                float * hist, int n, int hc, int kern, int dil, float eps);
void launch_argmax(hipStream_t st, const float * x, int n, int * out);
void launch_topk(hipStream_t st, const float * x, int n, int K, float temp, unsigned long long * keys, float * lse, void * scratch);
}  // namespace k
