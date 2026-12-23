// Kernels for NemoChonk (gated-delta-product recurrence, attention with a key indexer, 3 hyper-connection streams, latent MoE with MXFP4 experts).
// Every kernel is an ordinary launch whose loops are bounded by its arguments; nothing persistent, nothing that waits for the host.
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>

namespace nk {

constexpr int E = 3072, HC = 3, L = 768, FF = 4096, NX = 512, KMAX = 16;             // width, streams, latent, expert FFN, experts per layer
constexpr int GH = 24, GD = 128, GV = 64, GR = 3, GC = GH * (GD + GR * (GD + GV));   // recurrence: heads, key / value size, householder steps, conv channels
constexpr int GG = GH * GV + GH + GH * GR;                                          // gate | alpha | beta rows
constexpr int GL = GC + GG, RL = NX + L;                                             // rows of the stacked matrices: q | k | v | gate.., router | latent
constexpr int AH = 16, AD = 256, IH = 4, ID = 128, TOPK = 2048;                      // attention heads and size, indexer heads and size, keys kept
constexpr int MX_UP = L / 32 * 17, MX_DN = FF / 32 * 17;                             // bytes per MXFP4 row

// S' = mix S + w u (u == null: S' = the embedding in all streams), then up to two reads x = rmsnorm(sum_s r[s] S'[s]) * norm
struct HcArgs { const float * mix, * w; const float * r[2], * nw[2]; float * x[2]; };
void hc_step(hipStream_t st, float * S, const float * u, const HcArgs & a, int n, float eps, bool init);

// ids[t][k], w[t][k] (best k of kn by sigmoid(logit) + bias; weights sigmoid / sum over kn * scale); ids go to host-visible memory
// (rows of logits and xl below: stride RL)
void route(hipStream_t st, const float * logits, const float * bias, int kn, int k, float scale, int * ids, float * w, int n);

// a chunk of experts: expert j has activations rows (compact entries) off[j] .. off[j + 1]; entry i reads latent row tok[i], writes act row i and
// output row dst[i]. up / dn: MXFP4 matrices as they are in the file
// mode: EX_F32 float dots; EX_INT8 the activations rounded to int8 per 32 (act then holds those, matrices need 2 readable bytes behind them); EX_WIDE matrix cores
enum { EX_F32, EX_INT8, EX_WIDE };
struct ExJob { const uint8_t * up[NX], * dn[NX]; int off[NX + 1]; };
void experts(hipStream_t st, const ExJob * job, int ne, const int * tok, const int * dst, const float * xl, float * act, float * dn, int mode);
// x[t] = rmsnorm(sum_s w[t][s] dn[t * k + s]) * nw
void combine(hipStream_t st, const float * dn, const float * w, const float * nw, float * x, int k, int n, float eps);
// relu(16 tanh(x / 16))^2 in place
void act(hipStream_t st, float * x, size_t n);

// recurrence over qkvg [n][GL]: conv + silu + norms -> c; state update and read -> o; gate and norm -> out. cs / cn: conv window [3][GC],
// sin / sout [GH][GV][GD] (each pair may be the same memory). Up to 8 tokens: one launch, c and o unused
void gdp(hipStream_t st, const float * qkvg, const float * cs, float * cn, const float * cw, const float * sin, float * sout,
         const float * a, const float * dt, const float * nw, float * c, float * o, float * out, int n, float eps);

// attention: k, v rows of qkvi [n][16 * 256 | 256 | 256 | 128] into the caches at pos0, then causal attention over them (all keys, or sel[t][0 .. TOPK))
struct IdxW { const float * kn, * kb, * qn, * qb; };
void kv_store(hipStream_t st, const float * qkvi, int ld, const IdxW & iw, __half * kc, __half * vc, __half * ic, int pos0, int n, float eps);
void idx_q(hipStream_t st, const float * x, const IdxW & iw, float * y, int n, float eps);
void idx_select(hipStream_t st, const float * q, const float * w, const __half * ic, float * score, int * sel, int pos0, int n, int ctx);
void attn(hipStream_t st, const float * qkvi, int ld, const __half * kc, const __half * vc, const int * sel, float * out, int pos0, int n);

}  // namespace nk
