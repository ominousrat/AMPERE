// Persistent decode megakernel: one launch per token, grid barriers between the phases of all layers.
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>

namespace mk {

struct TabUpd { int layer, expert; unsigned long long base; };

struct Inputs {        // pinned, device-mapped: written by the host before each step
    float emb[2048];
    float ple[2048];
    int pos;
    int tok;
    int err;
    int n_upd;           // expert-table updates applied at the start of the step
    TabUpd upd[64];
    int ids[64 * 8];     // out: the routed experts of every layer
    int prog[256];       // debug: the last barrier each block reached
};

struct MatD { const uint8_t * d; int type, K, rows; unsigned rb; };
// rows of several tensors with the same K stacked in order; a new segment wherever the quant type changes
struct MatS { MatD m[4]; int n; };

struct LayerD {
    int recr, ple;
    const float * hc_attn_norm, * hc_ffn_norm;
    MatD hc_attn_di, hc_attn_up, hc_ffn_di, hc_ffn_up;
    MatS qkvz_ba; MatD ssm_out;
    const float * conv_w, * dt, * ssm_a, * ssm_norm;
    float * conv_state;   // [2][conv_k-1][nch], ping-pong by token parity
    float * state;        // [nv][128 j][128 i]
    MatS wqkv; MatD wo;
    const float * q_norm, * k_norm;
    __half * kc, * vc;
    MatD router, sh_gate, sh_up, sh_down;
    int te_gu, te_d; unsigned rbe_gu, rbe_d;
    unsigned e_sg;        // bytes of one expert's gate (= up) slice in this layer: the slot holds gate | up | down
    const uint8_t * const * gtab, * const * utab, * const * dtab;
    MatD ple_kv;
    const float * ple_nk, * ple_nq, * ple_nc;
    const __half * ple_cw;
    float * ple_hist;     // [(kern-1)*dil][hc*n_embd]
};

struct Glob {
    int n_layer, n_expert, n_used, n_head, n_kv, n_rot, nk, nv, n_vocab, attn_splits, ple_kern, ple_dil;
    float eps, rope_base;
    const LayerD * L;
    MatD head_down, head_up, output;
    const float * head_norm;
    float * res0, * res1, * xn, * li_a, * li_f, * li_s, * xm, * big, * gdn_o, * blk_out, * qbuf, * part, * logits_r, * h, * ffn_out,
          * logits, * ple_kv, * moe_w;
    int * moe_ids;
    int * attn_cnt;   // [n_head] split counters (zero between steps)
    unsigned * counts;
    unsigned long long * amax;
    unsigned * bar;
    Inputs * in;
    int want_head;
    int prefetch;      // L2 prefetch of the next phase during barrier waits
    unsigned exp_sg;   // bytes of one expert's gate (= up) slice: base, base+sg, base+2sg
    unsigned long long * trace;   // AE_TRACE: [2*barrier] = phase, wall clock (block 0)
};

void launch_decode(hipStream_t st, const Glob & g, int nblocks);
int max_blocks_per_cu();

}  // namespace mk
