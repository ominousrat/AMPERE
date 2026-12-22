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
constexpr int HC_MAXR = 264;   // rows of an hc_down (W_di) matrix: low rank 256 + one inject gate per stream

struct TabUpd { int layer, expert; unsigned long long base; };

// One launch runs nt <= TMAX consecutive tokens in decode() (decode: 1; draft verification: up to TMAX) or
// nt <= WMAX in decode8() (wide persistent megakernel for 5..8 tokens). The recurrent state (GDN conv window, GDN
// state, PLE history) lives in a ring of NSL slots: decode() writes slot (slot+t+1) per token; decode8() writes the
// final state to (slot+1)%NSL and saves compact rollback inputs so partial accept advances only GDN/PLE in ~0.5 ms.
constexpr int TMAX = 4, NSL = TMAX + 1, WMAX = 8;
constexpr int MAXK = 16;               // most experts per token (--experts-per-token): size of the routing tables
constexpr int XSL = 9;                 // expert slots of a token whose inputs fit the LDS at once in the down step (8 routed + the shared one)
// Qwen4 QSA Lightning Indexer (trained top-2048 block-sparse attention, kpool = 4 -> top-512 pools)
constexpr int QSA_H = 4, QSA_D = 128, QSA_KPOOL = 4, QSA_TOPP = 512, QSA_RAW = 64;

struct Inputs {        // pinned, device-mapped: written by the host before each step
    float emb[WMAX][2048];
    float ple[WMAX][2048];
    int pos;             // position of token 0
    int nt;              // tokens in this launch
    int slot;            // state slot token 0 reads
    int tok[WMAX];       // out: arg-max after each token (when the head runs)
    int err;
    int n_upd;           // expert-table updates applied at the start of the step
    TabUpd upd[256];
    int ids[WMAX][64 * MAXK];   // out: the routed experts of every layer, per token
    int prog[256];       // debug: the last barrier each block reached
    // Tree verification topology (used by decode8 when is_tree != 0; topological order parent[n] < n, parent[0] = -1)
    int is_tree;
    int parent[WMAX];
    int depth[WMAX];
    unsigned anc_mask[WMAX];
    int8_t conv_src[WMAX][4];   // GDN conv1d source indices in -3..7 (-3..-1 = conv_state[0..2], 0..7 = node x)
    int8_t ple_src[WMAX][3];    // PLE dilated conv tap indices (< 0: hin[hl + src], >= 0: node xnb[src])
    int rope_off;               // rotary position minus cache position (<= 0: an image takes fewer rotary positions than tokens)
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
    MatD idx_qk;                // QSA indexer: [512 q_proj ; 128 k_proj] x 2048 in Q8_0R (rows == 0 when absent)
    AE_GL const float * idx_qn, * idx_kn;   // [QSA_D] F32 RMSNorm weights
    AE_GL __half * idx_kp;      // [ctx / QSA_KPOOL][QSA_D] FP16 pooled + normed + rotated indexer keys
    AE_GL __half * idx_kraw;    // [QSA_RAW][QSA_D] FP16 ring of recent raw indexer keys (pos & (QSA_RAW-1))
    MatD router, sh_gate, sh_up, sh_down;
    int te_gu, te_d; unsigned rbe_gu, rbe_d;
    unsigned e_sg;        // bytes of one expert's gate (= up) slice in this layer: the slot holds gate | up | down
    const uint8_t * const AE_GL * gtab, * const AE_GL * utab, * const AE_GL * dtab;
    MatD ple_kv;
    AE_GL const float * ple_nk, * ple_nq, * ple_nc;
    AE_GL const __half * ple_cw;
    AE_GL float * ple_hist;     // [NSL][(kern-1)*dil][hc*n_embd]
    AE_GL float * rb_gdn_x;     // decode8 rollback save: [wide_max][nch] (GDN layers)
    AE_GL float * rb_gdn_ba;    // decode8 rollback save: [wide_max][2*nv] (GDN layers)
    int cap;                    // DFlash2 tap index of this layer's attention-mix output (-1: none)
};

// DFlash2 block drafter (see launch_draft): shapes of the Qwen4-35B-A3B draft (checked at load)
namespace df {
constexpr int NL = 5, NTAP = 5;     // draft layers; target layers whose attention-mix output feeds it
constexpr int BMAX = 8;             // max draft block tokens (anchor + up to 7 drafts)
constexpr int FR = 64;              // feature ring: the target's captured features of the last FR positions
constexpr int RING = 4096;          // draft KV ring in positions (>= window + block)
constexpr int WIN = 2048;           // sliding window
constexpr int HD = 128, NH = 16, NKV = 2, FF = 6144, RANK = 256, TOPK = 16;
constexpr int QKV = NH * HD + 2 * NKV * HD;   // 2560: q | k | v rows of a layer
constexpr int DYN = 512;            // conv coefficients per token: 128 groups x 2 taps x 2 sides
constexpr int NS = 20;              // attention splits per kv head (at most)
constexpr int TKS = 64;             // top-k slices per logits row (at most)
constexpr int LAT = TOPK + TOPK * TOPK;   // lattice row: candidate ids | scores [predecessor][candidate]
}

struct DInputs {        // pinned, device-mapped: written by the host before each draft launch
    float emb[df::BMAX][2048];   // block token embeddings: the anchor, then masks
    int n_inj;                   // feature-ring positions to inject first (<= TMAX)
    int inj_pos;                 // the first of them
    int pos;                     // block: position of the anchor
    int nb;                      // block tokens (anchor + drafts, <= df::BMAX); 0 = injection only
    int anchor;                  // anchor token (the selector's predecessor of block position 1)
    float lat[df::BMAX][df::LAT]; // out: lattice row of block position 1 + t
};

struct DLayer {
    MatD conv_a, wqkv, wo, conv_f, wgu, down[3];   // down: three column chunks of 2048 (Q8_0R views)
    AE_GL const float * attn_norm, * ffn_norm, * q_norm, * k_norm, * conv_a_base, * conv_f_base;
    AE_GL __half * kc, * vc;   // KV ring [RING][NKV][HD]
};

struct DGlob {
    DLayer L[df::NL];
    MatD fc[df::NTAP];      // fc column chunk k (2048 values of tap k)
    MatD inj_kv;            // per layer: k rows (NKV*HD), then v rows
    MatD sel_hidden, output;
    AE_GL const float * enc_norm, * out_norm;
    AE_GL const uint8_t * sel_prev, * sel_next;   // Q8_0 rows of RANK values (272 bytes), indexed by token id
    AE_GL float * feat;     // [FR][NTAP * 2048] target features by position
    // scratch, [TMAX][...] rows
    AE_GL float * x0, * ginj, * kvraw, * x, * xn, * dyn, * dyn2, * qkv, * q, * part, * att, * cur, * finp, * gu, * fo, * logits, * gate;
    AE_GL float * tkv; AE_GL int * tki;           // top-k partials [TMAX][TKS][TOPK]
    AE_GL float * cand_v; AE_GL int * cand_i;     // [TMAX][TOPK]
    AE_GL DInputs * in;
    int n_vocab;
    float eps, rope_base;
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
          * logits, * ple_kv, * moe_w, * ple_in, * idx_buf;
    AE_GL int * moe_ids;
    AE_GL int * attn_cnt;   // [n_kv] split arrivals of the launch so far (zeroed in phase 0; token 0 copy)
    AE_GL unsigned * counts;
    AE_GL unsigned long long * amax;
    AE_GL unsigned * bar;
    AE_GL Inputs * in;
    int want_head;
    int prefetch;      // L2 prefetch of the next phase during barrier waits
    int ncb, npf;      // compute blocks (the phases, the grid barriers); prefetch blocks after them (decode only)
    unsigned pfcap;    // bytes of the next phase's matrix one block prefetches during a barrier (AE_PFCAP)
    unsigned long long deadline;   // wall-clock ticks (100 MHz) a launch may run before every loop gives up (in->err = 2)
    unsigned exp_sg;   // bytes of one expert's gate (= up) slice: base, base+sg, base+2sg
    AE_GL unsigned long long * trace;   // AE_TRACE: [2*barrier] = phase, wall clock (block 0)
    AE_GL float * feat;   // DFlash2: the feature ring (DGlob::feat) the layers with cap >= 0 write; null when off
    AE_GL float * tree_feat;       // decode8 tree verify: temp [WMAX][df::NTAP * 2048] features before accept_tree
    AE_GL float * hcp, * hcss;     // hc_down partials: [8 K-slices][HC_MAXR rows][TMAX], sums of r^2 [8][TMAX]
    AE_GL float * hcp8, * hcss8;   // decode8 hc_down partials: [8][HC_MAXR][WMAX], [8][WMAX]
    AE_GL float * rb_ple_xn;       // decode8 PLE rollback save: [wide_max][hc*n_embd]
    int save_rb;                   // decode8: save GDN/PLE rollback inputs for partial accept
    // SERE / MoE-Spec (opt-in via AE_SERE_COLD / AE_MOE_BUDGET): functional top-8 neighbor table + VRAM residency mask
    AE_GL const uint8_t * sere_sim;    // [n_layer][256][8] top-8 similar expert IDs per expert
    AE_GL const uint8_t * sere_vram;   // [n_layer][256] 1 if expert is VRAM/overlay-resident, 0 if cold PCIe
    int sere_cold;                     // 1: reroute cold PCIe experts to best VRAM neighbor in decode8
    int moe_budget;                    // >0: cap unique routed experts/layer in decode8 (anchor token 0 always kept)
    // QSA Lightning Indexer scratch (active when qsa_on != 0 and pos0 / QSA_KPOOL > QSA_TOPP)
    int qsa_on;
    int n_norm;                        // routing (fills a gap in the struct): the weights are normalized over the n_norm best experts, of which n_used run (0: n_used)
    AE_GL float * idx_scores;          // [ctx / QSA_KPOOL] F32 pool scores
    AE_GL unsigned * idx_hist;         // [256] coarse exponent histogram
    AE_GL int * idx_sel;               // [QSA_TOPP * QSA_KPOOL + 64] selected KV positions
    AE_GL int * idx_nsel;              // [1] count of selected KV positions
};

void launch_decode(hipStream_t st, const Glob & g, int nblocks);
void launch_decode8(hipStream_t st, const Glob & g, int nblocks);
// one draft launch: inject in->n_inj feature-ring positions into the draft KV, then (in->nb > 0) the block forward,
// the draft head's top-k and the selector lattice (in->lat). Uses g's barrier, deadline and error report.
void launch_draft(hipStream_t st, const Glob & g, const DGlob & d, int nblocks, bool wide8 = false);
int max_blocks_per_cu();
int max_draft8_blocks_per_cu();
int max_decode8_blocks_per_cu();

}  // namespace mk
