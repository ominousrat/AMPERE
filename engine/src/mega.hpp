// Persistent decode megakernel: one launch per 1..TMAX tokens, grid barriers between the phases of all layers.
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>

// In the megakernel's device code (mega.hip defines MK_AS) the pointer fields carry their address space: AE_GL =
// global (device or device-mapped host memory: plain loads instead of flat ones, whose waits also stall on LDS),
// AE_CN = constant (the layer table: scalar loads). Elsewhere they are plain pointers; the layout is the same.
#if defined(MK_AS) && defined(__HIP_DEVICE_COMPILE__)
#define AE_GL __attribute__((address_space(1)))
#define AE_CN __attribute__((address_space(4)))
#else
#define AE_GL
#define AE_CN
#endif

namespace mk {

struct TabUpd { int layer, expert; unsigned long long base; };

// One launch runs nt <= TMAX consecutive tokens (decode: 1; draft verification: up to TMAX). The recurrent state
// (GDN conv window, GDN state, PLE history) lives in a ring of NSL slots: token t of a launch reads slot (slot+t) and
// writes slot (slot+t+1), so after verification keeping m tokens is just slot += m (no copies, nothing to undo).
constexpr int TMAX = 4, NSL = TMAX + 1;

struct Inputs {        // pinned, device-mapped: written by the host before each step
    float emb[TMAX][2048];
    float ple[TMAX][2048];
    int pos;             // position of token 0
    int nt;              // tokens in this launch
    int slot;            // state slot token 0 reads
    int tok[TMAX];       // out: arg-max after each token (when the head runs)
    int err;
    int n_upd;           // expert-table updates applied at the start of the step
    TabUpd upd[64];
    int ids[TMAX][64 * 8];   // out: the routed experts of every layer, per token
    int prog[256];       // debug: the last barrier each block reached
};

struct MatD { const uint8_t * d; int type, K, rows; unsigned rb; };
// rows of several tensors with the same K stacked in order; a new segment wherever the quant type changes
struct MatS { MatD m[4]; int n; };

struct LayerD {
    int recr, ple;
    AE_GL const float * hc_attn_norm, * hc_ffn_norm;
    MatD hc_attn_di, hc_attn_up, hc_ffn_di, hc_ffn_up;
    MatS qkvz_ba; MatD ssm_out;
    AE_GL const float * conv_w, * dt, * ssm_a, * ssm_norm;
    AE_GL float * conv_state;   // [NSL][conv_k-1][nch]
    AE_GL float * state;        // [NSL][nv][128 j][128 i]
    MatS wqkv; MatD wo;
    AE_GL const float * q_norm, * k_norm;
    AE_GL uint8_t * kc, * vc;   // KV cache rows [pos][n_kv] in the g.kv_k / g.kv_v layouts (kv.hpp)
    MatD router, sh_gate, sh_up, sh_down;
    int te_gu, te_d; unsigned rbe_gu, rbe_d;
    unsigned e_sg;        // bytes of one expert's gate (= up) slice in this layer: the slot holds gate | up | down
    const uint8_t * const AE_GL * gtab, * const AE_GL * utab, * const AE_GL * dtab;
    MatD ple_kv;
    AE_GL const float * ple_nk, * ple_nq, * ple_nc;
    AE_GL const __half * ple_cw;
    AE_GL float * ple_hist;     // [NSL][(kern-1)*dil][hc*n_embd]
};

struct Glob {
    int n_layer, n_expert, n_used, n_head, n_kv, n_rot, nk, nv, n_vocab, attn_splits, ple_kern, ple_dil;
    int kv_k, kv_v;      // KV cache types (k::KV_F16 / KV_Q8 / KV_Q4)
    float eps, rope_base;
    AE_CN const LayerD * L;
    MatD head_down, head_up, output;
    AE_GL const float * head_norm;
    // per-token scratch: token t's copy of every buffer below (through moe_ids, attn_cnt, amax) is at + t * tsb bytes
    unsigned long long tsb;
    AE_GL float * res0, * res1, * xn, * li_a, * li_f, * li_s, * xm, * big, * gdn_o, * blk_out, * qbuf, * part, * logits_r, * h, * ffn_out,
          * logits, * ple_kv, * moe_w, * ple_in;
    AE_GL int * moe_ids;
    AE_GL int * attn_cnt;   // [n_kv] split arrivals of the launch so far (zeroed in phase 0; token 0 copy)
    AE_GL unsigned * counts;
    AE_GL unsigned long long * amax;
    AE_GL unsigned * bar;
    AE_GL Inputs * in;
    int want_head;
    int prefetch;      // L2 prefetch of the next phase during barrier waits
    unsigned long long deadline;   // wall-clock ticks (100 MHz) a launch may run before every loop gives up (in->err = 2)
    unsigned exp_sg;   // bytes of one expert's gate (= up) slice: base, base+sg, base+2sg
    AE_GL unsigned long long * trace;   // AE_TRACE: [2*barrier] = phase, wall clock (block 0)
};

void launch_decode(hipStream_t st, const Glob & g, int nblocks);
int max_blocks_per_cu();

}  // namespace mk
