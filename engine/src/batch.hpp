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
// grouped MoE GEMM over the experts' token lists:
// for expert e, list entries i in [off[e], off[e+1]): ent = list[i] (token * nslot + slot);
// x row = X + (ent / xdiv) * ldx, y row = Y + ent * ldy; rows [0, rows) of tab_a[e] (and rows [rows, 2 rows) of tab_b[e] if given,
// written at Y + rows)
void gemm_moe(hipStream_t st, int type, const uint8_t * const * tab_a, const uint8_t * const * tab_b, size_t rb, int K, int rows,
              const int * off, const int * list, int n_expert, const float * X, int ldx, int xdiv, float * Y, int ldy, int max_per_expert,
              int nx = 0);

// hc mixer, part 1 (per token, per stream): rout = rin + add * 2 sigmoid(inj[t][s]) (add, inj optional), xn = rmsnorm(rout) * wn
void hc_pre(hipStream_t st, const float * rin, float * rout, const float * add, const float * inj, int ld_inj, const float * wn, float * xn,
            int n, int E, int HC, float eps);
// li_s[t][i] = silu(li[t][i]) (i < lo) for hc_up
void silu_rows(hipStream_t st, const float * x, int ldx, float * y, int ldy, int cols, int n);
// xm[t][d] = 1/HC sum_s xn[t][s][d] * sigmoid(gate[t][s][d])
void hc_mix(hipStream_t st, const float * xn, const float * gate, float * xm, int n, int E, int HC);
void hc_init(hipStream_t st, float * res, const float * emb, int n, int E, int HC);

// gated delta net: conv over the tokens (state window in cs, final window to cn), then the recurrence and the gated norm
// Optional save_x [n][nch] and save_ba [n][2*nv] capture the raw inputs for zero-replay partial rollback of wide verifies.
void gdn_conv(hipStream_t st, const float * x, int ldx, const float * cs, float * cn, const float * w, float * out, int nch, int n,
              float * save_x = nullptr, float * save_ba = nullptr, int nv = 0, int nv_dk = 0);
void gdn_rec(hipStream_t st, const float * conv, int nch, const float * big, int ldb, const float * dt, const float * a, const float * sin,
             float * sout, const float * nw, float * out, int nk, int nv, float eps, int n);
// Zero-replay partial rollback of all GDN layers from ring slot s_in to s_out over the accepted prefix m < n:
// updates conv_state[s_out] and state[s_out] in two fused launches (overwriting x_buf in-place with conv).
struct RbLayer {
    const float * conv_w, * dt, * ssm_a;
    float * conv_state;   // [NSL][3][nch]
    float * state;        // [NSL][nv][128][128]
    float * x_buf;        // [wide_max][nch]
    float * ba_buf;       // [wide_max][2*nv]
};
struct TreePath { int m; int idx[8]; };   // strictly increasing accepted node indices in 0..7 (idx[0] == 0)
struct KvLayers { int n_attn; uint8_t * kc[16]; uint8_t * vc[16]; };
void gdn_rollback(hipStream_t st, const RbLayer * layers_d, int n_recr, int s_in, int s_out, int nch, int nk, int nv, float eps, int m);
void gdn_rollback_path(hipStream_t st, const RbLayer * layers_d, int n_recr, int s_in, int s_out, int nch, int nk, int nv, float eps, TreePath path);
void kv_compact(hipStream_t st, KvLayers kv, int pos0, unsigned kb, unsigned vb, int nkv, TreePath path);
void feat_compact(hipStream_t st, const float * tree_feat, float * feat_ring, int pos0, int ntap_e, int fr_mask, TreePath path);
// gdn_rec's column-split kernels: -1 from AE_GDN_SPLIT (default on), 0 the one-block-per-head kernel, 1 split (tests)
void gdn_split_mode(int m);

// attention: q/k norm + rope, k/v into the cache at pos0 + t; causal attention over the cache; * sigmoid(gate)
// (kc / vc: cache rows of k::kv_row_bytes(tk / tv) bytes, kv.hpp layouts)
// rp (attn_prep, qsa_prep_pool): null = text, rotary position = cache position. Else 3 ints per token (time, row, column) from token 0 on,
// and rp[-9 .. -1] for the 3 tokens before it; rotary frequency i turns by component i % 3 (Qwen's interleaved M-RoPE)
void attn_prep(hipStream_t st, const float * qkv, int ld, const float * qnw, const float * knw, float * q, uint8_t * kc, uint8_t * vc,
               int tk, int tv, int pos0, int n, int nh, int nkv, int hd, int nrot, float base, float eps, const int * rp = nullptr);
void attn(hipStream_t st, const float * q, const uint8_t * kc, const uint8_t * vc, int tk, int tv, const float * qkv, int ld, float * out,
          int pos0, int n, int nh, int nkv, int hd, const int * sel_pos = nullptr, int n_sel = 0);
// QSA Lightning Indexer (batched prefill / wide-verify / tree accept)
struct QsaLayers {
    int n_attn;
    const float * kn[16];
    __half * kp[16];
    __half * kraw[16];
};
void qsa_prep_pool(hipStream_t st, float * idx_qk, int ld, const float * qn, const float * kn, __half * kp, __half * kraw,
                   int pos0, int n, int nrot, float base, float eps, const int * rp = nullptr);
void qsa_select(hipStream_t st, const float * idx_q, int ld, const __half * kp, float * scores, unsigned * hist,
                int * sel_pos, int * n_sel_d, int pos0, int n);
void qsa_compact(hipStream_t st, QsaLayers ql, int pos0, TreePath path, int nrot, float base, float eps, int roff = 0);
// attn's split-KV path (<= 16 tokens over >= 1024 cache positions): -1 auto (default), 0 never, 1 always (tests)
void attn_split_mode(int m);
// GQA-grouped attention kernels (8 query heads per kv head): -1 from AE_ATTN_GROUP (default on), 0 off, 1 on (tests)
void attn_group_mode(int m);

// MoE routing per token: ids[t][k], w[t][0..k) normalised softmax of the selected, w[t][k] = sigmoid(shared gate)
void topk(hipStream_t st, const float * logits, int ld, int ne, int k, int kn, int * ids, float * w, unsigned * counts, int n);
// expert -> list of (token * k + slot) entries; cnt/off sized n_expert (+1)
void group(hipStream_t st, const int * ids, int n_ent, int n_expert, int * cnt, int * off, int * list);
// act[i][j] = silu(gu[i][j]) * gu[i][nff + j]
void swiglu(hipStream_t st, const float * gu, float * act, int nff, int n);
// Fused swiglu + orthonormal H32 WHT (for HQ3 experts / shared down): avoids extra launch and intermediate DRAM pass
void swiglu_wht32(hipStream_t st, const float * gu, float * act, int nff, int n);
// Fused swiglu + H32 WHT + gemm_moe(down) for HQ3 when nx <= 256 (eliminates b_act DRAM traffic + 2 launches/layer!)
void swiglu_wht32_gemm_moe(hipStream_t st, int type, const uint8_t * const * tab_d, size_t rb, int K, int rows,
                           const int * off, const int * list, int n_expert, const float * gu, float * act, float * Y, int ldy,
                           int max_per_expert, int nx);
// out[t][d] = sum_{s<k} w[t][s] * dn[t*k+s][d] + w[t][k] * sh[t][d]
void moe_combine(hipStream_t st, const float * dn, const float * sh, const float * w, float * out, int E, int k, int n);

// PLE (n-gram embedding) layer: gate per token and stream, then the dilated conv over the tokens
// Optional save_xn [n][HC*E] captures the per-token normed gated values for zero-replay partial rollback.
void ple(hipStream_t st, const float * rin, float * rout, const float * add, const float * inj, int ld_inj, const float * kv, int ldkv,
         const float * wk, const float * wq, const float * wc, const __half * cw, const float * hin, float * hout, float * gates, int n, int E, int HC, int kern,
         int dil, float eps, float * save_xn = nullptr);
void ple_rollback(hipStream_t st, const float * hin, float * hout, const float * save_xn, int m, int E, int HC, int kern, int dil);
void ple_rollback_path(hipStream_t st, const float * hin, float * hout, const float * save_xn, TreePath path, int E, int HC, int kern, int dil);

void argmax_rows(hipStream_t st, const float * x, int ld, int cols, int * out, int n);

// y[t] = x[t] / rms(x[t]) * w   (n rows of E values)
void rms_rows(hipStream_t st, const float * x, int ldx, const float * w, float * y, int ldy, int n, int E, float eps);
// in-place orthonormal Walsh-Hadamard transform on every 32-element block of X[n][K]
void wht32(hipStream_t st, float * X, int K, int n);
// DFlash2 injection of n positions from pos0: per draft layer l, the k rows (rms norm per head, kn[l], NEOX rope over
// the 128-value head) and v rows at kv[t][l * 512: k heads, then v heads] into the f16 rings kc[l] / vc[l] [ring][2][128]
struct DfKV { const float * kn[5]; __half * kc[5], * vc[5]; };
void df_kv_store(hipStream_t st, const float * kv, int ld, int n, int pos0, const DfKV & p, float eps, float base, int ring);

// SERE functional expert fingerprinting: evaluates each expert's MLP on S=16 probe inputs and projects down_e onto
// 32 strided output channels -> F[n_expert][S * 32] (512-dim permutation-invariant functional signature).
void sere_sketch(hipStream_t st, int te_gu, int te_d, const uint8_t * const * gtab, const uint8_t * const * utab,
                 const uint8_t * const * dtab, size_t rbe_gu, size_t rbe_d, int E, int NFF, int n_expert,
                 const float * probes_d, float * out_d);

}  // namespace bk
