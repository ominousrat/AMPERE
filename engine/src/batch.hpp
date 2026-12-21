// Batched (many-token) kernels: prompt prefill and speculative verification for Qwen4-35B-A3B.
// Activations are row-major [token][dim] fp32. Weight GEMMs dequantize 64-row tiles once per 64 tokens.
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>

namespace bk {

// Y[t][r] = alpha * W[r] . X[t] + beta * Y[t][r]   (r < rows, t < n), W rows of rb bytes, K values
void gemm(hipStream_t st, int type, const uint8_t * W, size_t rb, int K, int rows, const float * X, int ldx, float * Y, int ldy, int n,
          float alpha = 1.f, float beta = 0.f);
// scratch allocated up front (a graph capture must not allocate): split-K partials of >= floats values; split attention
void gemm_reserve(size_t floats);
void attn_reserve();
// split-K GEMMs add their partials in the last split block (default) or in a separate split_sum kernel (tests)
void gemm_fused_split(bool on);
// grouped MoE GEMM over the experts' token lists:
// for expert e, list entries i in [off[e], off[e+1]): ent = list[i] (token * nslot + slot);
// x row = X + (ent / xdiv) * ldx, y row = Y + ent * ldy; rows [0, rows) of tab_a[e] (and rows [rows, 2 rows) of tab_b[e] if given,
// written at Y + rows)
void gemm_moe(hipStream_t st, int type, const uint8_t * const * tab_a, const uint8_t * const * tab_b, size_t rb, int K, int rows,
              const int * off, const int * list, int n_expert, const float * X, int ldx, int xdiv, float * Y, int ldy, int max_per_expert);

// hc mixer, part 1 (per token, per stream): rout = rin + add * 2 sigmoid(inj[t][s]) (add, inj optional), xn = rmsnorm(rout) * wn
void hc_pre(hipStream_t st, const float * rin, float * rout, const float * add, const float * inj, int ld_inj, const float * wn, float * xn,
            int n, int E, int HC, float eps);
// li_s[t][i] = silu(li[t][i]) (i < lo) for hc_up
void silu_rows(hipStream_t st, const float * x, int ldx, float * y, int ldy, int cols, int n);
// xm[t][d] = 1/HC sum_s xn[t][s][d] * sigmoid(gate[t][s][d])
void hc_mix(hipStream_t st, const float * xn, const float * gate, float * xm, int n, int E, int HC);
void hc_init(hipStream_t st, float * res, const float * emb, int n, int E, int HC);

// gated delta net: conv over the tokens (state window in cs, final window to cn), then the recurrence and the gated norm
void gdn_conv(hipStream_t st, const float * x, int ldx, const float * cs, float * cn, const float * w, float * out, int nch, int n);
void gdn_rec(hipStream_t st, const float * conv, int nch, const float * big, int ldb, const float * dt, const float * a, const float * sin,
             float * sout, const float * nw, float * out, int nk, int nv, float eps, int n);
// gdn_rec's column-split kernels: -1 from AE_GDN_SPLIT (default on), 0 the one-block-per-head kernel, 1 split (tests)
void gdn_split_mode(int m);

// attention: q/k norm + rope, k/v into the cache at pos0 + t; causal attention over the cache; * sigmoid(gate)
// (kc / vc: cache rows of k::kv_row_bytes(tk / tv) bytes, kv.hpp layouts)
void attn_prep(hipStream_t st, const float * qkv, int ld, const float * qnw, const float * knw, float * q, uint8_t * kc, uint8_t * vc,
               int tk, int tv, int pos0, int n, int nh, int nkv, int hd, int nrot, float base, float eps);
void attn(hipStream_t st, const float * q, const uint8_t * kc, const uint8_t * vc, int tk, int tv, const float * qkv, int ld, float * out,
          int pos0, int n, int nh, int nkv, int hd);
// attn's split-KV path (<= 16 tokens over >= 1024 cache positions): -1 auto (default), 0 never, 1 always (tests)
void attn_split_mode(int m);
// GQA-grouped attention kernels (8 query heads per kv head): -1 from AE_ATTN_GROUP (default on), 0 off, 1 on (tests)
void attn_group_mode(int m);

// MoE routing per token: ids[t][k], w[t][0..k) normalised softmax of the selected, w[t][k] = sigmoid(shared gate)
void topk(hipStream_t st, const float * logits, int ld, int ne, int k, int * ids, float * w, unsigned * counts, int n);
// expert -> list of (token * k + slot) entries; cnt/off sized n_expert (+1)
void group(hipStream_t st, const int * ids, int n_ent, int n_expert, int * cnt, int * off, int * list);
// act[i][j] = silu(gu[i][j]) * gu[i][nff + j]
void swiglu(hipStream_t st, const float * gu, float * act, int nff, int n);
// out[t][d] = sum_{s<k} w[t][s] * dn[t*k+s][d] + w[t][k] * sh[t][d]
void moe_combine(hipStream_t st, const float * dn, const float * sh, const float * w, float * out, int E, int k, int n);

// PLE (n-gram embedding) layer: gate per token and stream, then the dilated conv over the tokens
void ple(hipStream_t st, const float * rin, float * rout, const float * add, const float * inj, int ld_inj, const float * kv, int ldkv,
         const float * wk, const float * wq, const float * wc, const __half * cw, const float * hin, float * hout, float * gates, int n, int E, int HC, int kern,
         int dil, float eps);

void argmax_rows(hipStream_t st, const float * x, int ld, int cols, int * out, int n);

// y[t] = x[t] / rms(x[t]) * w   (n rows of E values)
void rms_rows(hipStream_t st, const float * x, int ldx, const float * w, float * y, int ldy, int n, int E, float eps);
// in-place orthonormal Walsh-Hadamard transform on every 32-element block of X[n][K]
void wht32(hipStream_t st, float * X, int K, int n);
// DFlash2 injection of n positions from pos0: per draft layer l, the k rows (rms norm per head, kn[l], NEOX rope over
// the 128-value head) and v rows at kv[t][l * 512: k heads, then v heads] into the f16 rings kc[l] / vc[l] [ring][2][128]
struct DfKV { const float * kn[5]; __half * kc[5], * vc[5]; };
void df_kv_store(hipStream_t st, const float * kv, int ld, int n, int pos0, const DfKV & p, float eps, float base, int ring);

}  // namespace bk
