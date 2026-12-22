// AMPERE engine: a model-specific HIP inference engine for Qwen4-35B-A3B (qwen4exp) on RDNA4.
// No ggml / llama.cpp at runtime. See docs/decisions/ADR-0002-custom-hip-engine.md.
#include "engine.hpp"
#include "gguf.hpp"
#include "kernels.hpp"
#include "mega.hpp"
#include "hostquant.hpp"
#include "batch.hpp"
#include "kv.hpp"

#include <mutex>
#include <algorithm>
#include <atomic>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <chrono>
#include <cmath>
#include <map>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

#define HC(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "HIP error %s at %s:%d: %s\n", hipGetErrorString(e_), __FILE__, __LINE__, #x); abort(); } } while (0)

namespace {

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

}  // namespace

struct Mat {           // a device matrix (one or more GGUF tensors stacked by rows)
    uint8_t * d = nullptr;
    int type = 0, K = 0, rows = 0;
    size_t rb = 0;
};

struct MatG {         // a stack of tensors with the same K; one Mat per run of equal quant types
    Mat m[4]; int n = 0, rows = 0;
};

struct Layer {
    bool recr = false, ple = false;
    // hyper-connection mixers
    float * hc_attn_norm, * hc_ffn_norm;
    Mat hc_attn_di, hc_attn_up, hc_ffn_di, hc_ffn_up;
    // gated delta net
    MatG qkvz_ba; Mat ssm_out;
    float * conv_w = nullptr, * dt = nullptr, * ssm_a = nullptr, * ssm_norm = nullptr;
    float * conv_state = nullptr, * state = nullptr;
    // attention
    MatG wqkv; Mat wo;
    float * q_norm = nullptr, * k_norm = nullptr;
    uint8_t * kc = nullptr, * vc = nullptr;   // KV cache rows [pos][n_kv] (kv.hpp layouts)
    Mat idx_qk; float * idx_qn = nullptr, * idx_kn = nullptr;
    __half * idx_kp = nullptr, * idx_kraw = nullptr;
    // ffn
    Mat router;   // F32 [n_expert + 1 rows]: router, shared-expert gate
    Mat sh_gate, sh_up, sh_down;
    int te_gu = 0, te_d = 0; size_t rbe_gu = 0, rbe_d = 0;
    const uint8_t ** gtab = nullptr, ** utab = nullptr, ** dtab = nullptr;  // device tables [n_expert]
    // ple
    Mat ple_kv; float * ple_nk = nullptr, * ple_nq = nullptr, * ple_nc = nullptr; __half * ple_cw = nullptr; float * ple_hist = nullptr;
};

using Inputs = mk::Inputs;

struct ae_engine {
    gguf::File f;
    // hparams
    int n_embd = 2048, hc = 4, n_layer = 40, n_vocab = 0, n_expert = 256, n_used = 8, n_ff_exp = 512, n_ff_sh = 512;
    int n_norm = 8;   // the routing weights are normalized over this many: the model's own experts per token, or n_used if more of them run
    void set_experts_per_token();
    int n_head = 16, n_kv = 2, head_dim = 256, n_rot = 64, ssm_nk = 16, ssm_nv = 32, ssm_dk = 128, conv_k = 4, hc_lo = 256;
    float eps = 1e-6f, rope_base = 1e7f;
    int ctx = 4096, attn_splits = 32;
    int kv_k = k::KV_F16, kv_v = k::KV_F16;   // KV cache types (AE_KV_K / AE_KV_V: f16, q8_0, q4_0)
    // ple
    int ple_layer = 1, ple_ngram = 3, ple_per_gram = 8, ple_heads = 16, ple_dim = 128, ple_kern = 4; int64_t ple_eos = 0;
    std::vector<int64_t> ple_mult, ple_off, ple_vocab;
    const gguf::Tensor * t_ple = nullptr, * t_embd = nullptr;
    std::vector<int> history;  // tokens fed so far (for the PLE n-grams)
    // images of the active slot by cache position: n = gw * gh tokens (any id, by convention the model's image token) whose
    // embeddings come from the vision encoder. Rotary positions (Qwen M-RoPE): token k of an image is (t, t + k / gw, t + k % gw)
    // and the text after it goes on at t + max(gw, gh), so text positions fall behind the cache positions
    struct ImgSpan { int p0, n, gw, gh; std::shared_ptr<const std::vector<float>> emb; };
    std::vector<ImgSpan> imgs;
    void add_image(int p0, int gw, int gh, const float * emb);
    int rope_lag(int p) const {   // cache position minus rotary position, for text at cache position p
        int d = 0; for (const auto & s : imgs) if (s.p0 + s.n <= p) d += s.n - std::max(s.gw, s.gh);
        return d;
    }
    const ImgSpan * image_at(int p) const { for (const auto & s : imgs) if (p >= s.p0 && p < s.p0 + s.n) return &s; return nullptr; }
    int mega_rope_off() const;
    int * rp_h = nullptr, * rp_d = nullptr; int rp_cap = 0;   // batch(): rotary positions of 3 tokens before the batch and of its tokens
    const int * batch_rope(int pos0, int n);

    std::vector<Layer> L;
    float * hc_head_norm = nullptr; Mat head_down, head_up, output;

    // scratch
    float * res, * xn, * li_a, * li_f, * gate, * xm, * big, * conv_out, * gdn_o, * gdn_out, * blk_out, * qbuf, * part, * attn_out;
    float * logits_r, * wts, * h, * ffn_out, * logits; int * ids; unsigned * counts;
    Inputs * in = nullptr; Inputs * in_d = nullptr;
    void * tabset_d = nullptr;   // per layer: the expert tables and the gate/up/down stride (apply_table_updates)
    std::vector<float> logits_host;
    // sampling: top-K keys and log-sum-exp of up to TKR logits rows, written by the GPU into pinned memory (ae_topk)
    static constexpr int TKR = 8;
    unsigned long long * tk_keys = nullptr; float * tk_lse = nullptr; void * tk_scratch = nullptr;
    const float * tk_row[TKR] = {}; int tk_n = 0, tk_K = 0; float tk_temp = 0.f;   // rows held (tk_n = 0: none)
    struct Ckpt { std::vector<std::vector<uint8_t>> bufs; std::vector<int> history; std::vector<ImgSpan> imgs; int df_done = 0; bool ok = false; };
    std::vector<Ckpt> ckpt = std::vector<Ckpt>(8);
    struct Slot {
        std::vector<uint8_t *> kc, vc;   // [n_layer], non-null on attention layers
        std::vector<__half *> idx_kp, idx_kraw;   // QSA indexer pooled + raw tail caches
        uint8_t * rec_buf = nullptr;     // contiguous 1-slice recurrent backup (only when n_slots > 1)
        __half * df_kc[mk::df::NL] = {};
        __half * df_vc[mk::df::NL] = {};
        float * df_feat = nullptr;
        std::vector<int> history;
        std::vector<ImgSpan> imgs;
        int sslot = 0;
        int df_done = 0;
        float dt_f = 0.5f, dt_tok = 0.f, dt_ms = 0.f;
    };
    int n_slots = 1, cur_slot = 0;
    size_t rec_bytes = 0, slot_bytes = 0;
    std::vector<Slot> slots;
    std::vector<mk::LayerD *> Ld_slots;
    void select_slot(int target);
    // every device buffer that holds per-sequence recurrent state: (pointer, bytes)
    int sslot = 0;            // the state-ring slot the next token reads (mk::NSL slots)
    int last_nt = 0;          // tokens of the last verify launch (accept() keeps a prefix)
    float * lsel = nullptr;   // the logits row ae_logits / ae_topk read
    std::vector<std::pair<void *, size_t>> state_bufs() const {
        std::vector<std::pair<void *, size_t>> v;
        const size_t nch = (size_t) 2 * ssm_nk * ssm_dk + (size_t) ssm_nv * ssm_dk;
        for (auto & l : L) {
            if (l.recr) {
                const size_t cz = (size_t) (conv_k - 1) * nch, sz = (size_t) ssm_nv * ssm_dk * ssm_dk;
                v.push_back({l.conv_state + sslot * cz, sizeof(float) * cz}); v.push_back({l.state + sslot * sz, sizeof(float) * sz});
            }
            if (l.ple) { const size_t pz = (size_t) (ple_kern - 1) * ple_ngram * hc * n_embd; v.push_back({l.ple_hist + sslot * pz, sizeof(float) * pz}); }
            if (!l.recr && l.idx_kraw) v.push_back({l.idx_kraw, sizeof(__half) * mk::QSA_RAW * mk::QSA_D});
        }
        return v;
    }

    hipStream_t st;
    hipGraphExec_t g_full = nullptr, g_nohead = nullptr;
    bool use_graph = true, use_mega = true; int mega_blocks = 0;
    mk::Glob mg{}; mk::LayerD * Ld = nullptr; float * res1 = nullptr, * ple_kv = nullptr, * moe_w = nullptr; int * moe_ids = nullptr;
    unsigned long long * amax = nullptr; unsigned * bar = nullptr;
    std::vector<void *> dev_allocs; std::vector<void *> host_allocs;
    size_t dev_bytes = 0, bank_bytes = 0, cold_bytes = 0; int n_hot = 0, n_cold = 0;
    std::string model_path;
    void (*dump_layer)(ae_engine *, int) = nullptr;
    // AE_PROFILE=1: time launch groups with events (no graph), printed at exit
    bool prof = false;
    struct PE { const char * name; hipEvent_t a, b; };
    std::vector<PE> pev; size_t pev_n = 0;
    std::map<std::string, std::pair<double, long>> ptime;
    const char * pcur = nullptr;
    void P(const char * name) {
        if (!prof) return;
        if (pcur) { HC(hipEventRecord(pev[pev_n - 1].b, st)); }
        pcur = name;
        if (!name) return;
        if (pev_n == pev.size()) { PE e{}; HC(hipEventCreate(&e.a)); HC(hipEventCreate(&e.b)); pev.push_back(e); }
        pev[pev_n].name = name; HC(hipEventRecord(pev[pev_n].a, st)); ++pev_n;
    }
    void P_collect() {
        if (!prof) return;
        P(nullptr);
        HC(hipStreamSynchronize(st));
        for (size_t i = 0; i < pev_n; ++i) { float ms; HC(hipEventElapsedTime(&ms, pev[i].a, pev[i].b)); auto & t = ptime[pev[i].name]; t.first += ms; t.second++; }
        pev_n = 0;
    }
    void P_print(int steps) {
        if (!prof || steps == 0) return;
        double tot = 0; for (auto & [k, v] : ptime) tot += v.first;
        std::vector<std::pair<double, std::string>> v; for (auto & [k, x] : ptime) v.push_back({x.first, k});
        std::sort(v.rbegin(), v.rend());
        fprintf(stderr, "ae profile (%d steps, %.3f ms/step in kernels):\n", steps, tot / steps);
        for (auto & [ms, k] : v) fprintf(stderr, "  %-14s %8.3f ms/step %5.1f%%  (%ld launches)\n", k.c_str(), ms / steps, 100 * ms / tot, ptime[k].second / steps);
    }
    int prof_steps = 0;

    template <class T> T * dalloc(size_t n) {
        void * p; HC(hipMalloc(&p, n * sizeof(T))); HC(hipMemset(p, 0, n * sizeof(T)));
        dev_allocs.push_back(p); dev_bytes += n * sizeof(T); return (T *) p;
    }
    void * dupload(const void * src, size_t n) {
        void * p; HC(hipMalloc(&p, n)); HC(hipMemcpy(p, src, n, hipMemcpyHostToDevice)); dev_allocs.push_back(p); dev_bytes += n; return p;
    }
    float * f32(const std::string & name, const gguf::File * F = nullptr) {
        const auto & t = (F ? *F : f).need(name);
        if (t.type != gguf::F32) throw std::runtime_error(name + " is not F32");
        return (float *) dupload(t.data, t.nbytes);
    }
    // stack tensors with the same type and row length into one device matrix
    Mat mat(std::initializer_list<std::string> names, const gguf::File * F = nullptr) {
        Mat m; std::vector<const gguf::Tensor *> ts;
        for (auto & n : names) { ts.push_back(&(F ? *F : f).need(n)); }
        m.type = ts[0]->type; m.K = (int) ts[0]->ne[0];
        for (auto * t : ts) {
            if ((int) t->type != m.type || t->ne[0] != m.K) throw std::runtime_error("cannot stack " + t->name);
            m.rows += (int) t->nrows();
        }
        upload(m, ts);
        return m;
    }
    // the tensors' rows, stacked, in the layout the kernels read (hq::dense_layout: Q8_0 / Q6_K repacked, F32 / BF16 as Q8_0R)
    void upload(Mat & m, const std::vector<const gguf::Tensor *> & ts) {
        const int src_type = m.type;
        const size_t rb_src = gguf::row_bytes(src_type, m.K);
        std::vector<uint8_t> all; all.reserve((size_t) m.rows * rb_src);
        for (auto * t : ts) all.insert(all.end(), t->data, t->data + t->nbytes);
        std::vector<uint8_t> out; size_t rb = 0;
        m.type = hq::dense_layout(src_type, m.K, (size_t) m.rows, rb_src, all.data(), out, rb);
        m.rb = rb;
        HC(hipMalloc(&m.d, out.size())); dev_allocs.push_back(m.d); dev_bytes += out.size();
        HC(hipMemcpy(m.d, out.data(), out.size(), hipMemcpyHostToDevice));
    }
    // rotate a matrix's rows by orthonormal H32 per 32-value block and upload as Q8_0R (matches HQ3 activation staging)
    Mat mat_wht32(const std::string & name) {
        const gguf::Tensor & t = f.need(name);
        Mat m; m.type = k::Q8_0R; m.K = (int) t.ne[0]; m.rows = (int) t.nrows();
        if (m.K % 256 != 0) throw std::runtime_error("mat_wht32: K not multiple of 256 for " + name);
        const size_t rb_src = gguf::row_bytes(t.type, m.K), rb_dst = (size_t) m.K / 256 * 272;
        m.rb = rb_dst;
        std::vector<uint8_t> out((size_t) m.rows * rb_dst);
        std::vector<float> x(m.K);
        for (int r = 0; r < m.rows; ++r) {
            hq::deq_row(t.type, t.data + (size_t) r * rb_src, x.data(), m.K);
            hq::wht32_row(x.data(), m.K);
            hq::quant_q8_0r_row(x.data(), out.data() + (size_t) r * rb_dst, m.K);
        }
        HC(hipMalloc(&m.d, out.size())); dev_allocs.push_back(m.d); dev_bytes += out.size();
        HC(hipMemcpy(m.d, out.data(), out.size(), hipMemcpyHostToDevice));
        return m;
    }
    MatG matg(std::initializer_list<std::string> names) {
        MatG g; std::vector<std::string> run; int rt = -1;
        auto flush = [&]() {
            if (run.empty()) return;
            if (g.n == 4) throw std::runtime_error("too many type segments in a stacked matrix");
            Mat m; std::vector<const gguf::Tensor *> ts;
            for (auto & n : run) ts.push_back(&f.need(n));
            m.type = ts[0]->type; m.K = (int) ts[0]->ne[0];
            for (auto * t : ts) m.rows += (int) t->nrows();
            upload(m, ts);
            g.m[g.n++] = m; g.rows += m.rows; run.clear();
        };
        int K = -1;
        for (auto & n : names) {
            const auto & t = f.need(n);
            if (K >= 0 && t.ne[0] != K) throw std::runtime_error("cannot stack " + n + ": row length differs");
            K = (int) t.ne[0];
            if ((int) t.type != rt) { flush(); rt = (int) t.type; }
            run.push_back(n);
        }
        flush();
        return g;
    }
    // Convert BF16/F16/F32 tensor pair [q_proj ; k_proj] into one stacked Q8_0R matrix for the QSA Lightning Indexer
    Mat mat_q8_bf16_pair(const std::string & qn, const std::string & kn) {
        const auto & tq = f.need(qn), & tk = f.need(kn);
        const int K = (int) tq.ne[0], rq = (int) tq.nrows(), rk = (int) tk.nrows(), rows = rq + rk;
        if ((int) tk.ne[0] != K || K % 256 != 0) throw std::runtime_error("QSA indexer shape mismatch");
        const size_t rb = (size_t) (K / 256) * 272;
        std::vector<uint8_t> out((size_t) rows * rb);
        auto conv_tensor = [&](const gguf::Tensor & t, int r_off) {
            const int nr = (int) t.nrows();
            std::vector<float> rowf(K);
            for (int r = 0; r < nr; ++r) {
                if (t.type == 30) {   // BF16
                    const uint16_t * src = (const uint16_t *) t.data + (size_t) r * K;
                    for (int i = 0; i < K; ++i) { uint32_t u = (uint32_t) src[i] << 16; memcpy(&rowf[i], &u, 4); }
                } else if (t.type == gguf::F16) {
                    const __half * src = (const __half *) t.data + (size_t) r * K;
                    for (int i = 0; i < K; ++i) rowf[i] = __half2float(src[i]);
                } else if (t.type == gguf::F32) {
                    memcpy(rowf.data(), (const float *) t.data + (size_t) r * K, (size_t) K * 4);
                } else {
                    throw std::runtime_error("unsupported QSA indexer tensor type " + std::to_string(t.type));
                }
                uint8_t * dst = out.data() + (size_t) (r_off + r) * rb;
                for (int sb = 0; sb < K / 256; ++sb) {
                    uint8_t * blk = dst + (size_t) sb * 272;
                    __half * sc = (__half *) blk;
                    int8_t * qs = (int8_t *) (blk + 16);
                    for (int g = 0; g < 8; ++g) {
                        const float * p = rowf.data() + sb * 256 + g * 32;
                        float am = 0.f;
                        for (int i = 0; i < 32; ++i) am = std::max(am, fabsf(p[i]));
                        const float d = am * (1.0f / 127.0f), id = am > 0.f ? (127.0f / am) : 0.f;
                        sc[g] = __float2half(d);
                        for (int i = 0; i < 32; ++i) qs[g * 32 + i] = (int8_t) std::clamp((int) lroundf(p[i] * id), -127, 127);
                    }
                }
            }
        };
        conv_tensor(tq, 0);
        conv_tensor(tk, rq);
        Mat m; m.type = k::Q8_0R; m.K = K; m.rows = rows; m.rb = rb;
        HC(hipMalloc(&m.d, out.size())); dev_allocs.push_back(m.d); dev_bytes += out.size();
        HC(hipMemcpy(m.d, out.data(), out.size(), hipMemcpyHostToDevice));
        return m;
    }

    void load(const std::string & path, int ctx_, double reserve_gib);
    void validate_types();
    void requant(const std::string & path);
    void requant_experts(const std::string & path);
    void gtt_check(size_t pin_bytes);
    void place_experts(double reserve_gib);
    // adaptive expert cache (megakernel path): VRAM slots + pinned slots, moves applied between steps
    struct Pend { int id, vs, victim, ps, stage; hipEvent_t ev; };
    struct OvPend { int id, slot; hipEvent_t ev; };
    size_t x_per = 0, x_sg = 0, x_chunk = 1; std::vector<uint8_t *> x_bank; uint8_t * x_cold_h = nullptr, * x_cold_d = nullptr;
    std::vector<int> x_vslot, x_pslot; std::vector<char> x_busy; std::vector<float> x_score; std::vector<int> x_spare, x_spare_next; std::vector<Pend> x_pend;
    std::vector<std::vector<const uint8_t *>> h_gtab, h_utab, h_dtab;   // host mirror of the device expert tables
    std::vector<size_t> x_layer_sg;
    // overlay cache tier: uses the idle batch-buffer arena (b_arena) during decode; pinned copies stay valid so
    // eviction needs no D2H copy and batch() only restores the overwritten table entries
    uint8_t * b_arena = nullptr; size_t b_arena_bytes = 0;
    uint8_t * x_ov_base = nullptr;   // fixed base of the prefill arena (never swapped by swap_arena())
    bool x_ov_on = true; int x_ov_n = 0;
    std::vector<int> x_ovslot, x_ov_owner; std::vector<char> x_ov_busy;
    std::vector<int> x_ov_free, x_ov_free_next; std::vector<OvPend> x_ov_pend;
    std::vector<hipEvent_t> x_events; hipStream_t x_cs = nullptr; bool x_on = false; int x_inflight = 64; float x_decay = 0.99f, x_hyst = 0.0f;
    long x_hits = 0, x_miss = 0, x_prom = 0; int x_steps = 0;
    int pending_cache_nt = 0;   // deferred cache_step (overlapped with draft_kernel when DFlash2 runs)
    int pre_tok = -1; std::vector<int> pre_tail; std::vector<float> pre_emb, pre_ple;   // anchor gathered during draft
    uint8_t * x_vptr(int s) const { return x_bank[s / x_chunk] + (s % x_chunk) * x_per; }
    uint8_t * x_ov_ptr(int s) const { return x_ov_base + (size_t) s * x_per; }
    void x_upd(int id, const uint8_t * base) {
        if (in->n_upd >= 256) throw std::runtime_error("expert table update overflow");
        const int il = id / n_expert, ex = id % n_expert;
        const size_t sg = x_layer_sg[il];
        h_gtab[il][ex] = base; h_utab[il][ex] = base + sg; h_dtab[il][ex] = base + 2 * sg;
        in->upd[in->n_upd++] = mk::TabUpd{il, ex, (unsigned long long) base};
    }
    void ov_kick(int budget);
    void ov_revert();
    // prompt streaming: while a batch computes the layers before it, a layer's experts that live in pinned RAM are copied into batch buffers
    // that are idle by then (ps_*: a ring of expert-sized slots), and the batch's own expert tables point at the copies. The GEMMs re-read an
    // expert once per 64 tokens, at ~10 GB/s in place over PCIe: ~470 of the ~860 ms the experts of a 4096-token batch took.
    // Copies start with a layer's long kernel (GDN recurrence or attention): short launches beside a running copy can take 50 us longer each.
    struct PsSlot { uint8_t * p; int rel; };   // rel: the slot is free from ps_go[rel] on
    std::vector<PsSlot> ps_ring; size_t ps_head = 0; int ps_next = 0, ps_rec = -1, ps_min = 896; long ps_n = 0;
    std::vector<hipEvent_t> ps_go, ps_ready;   // per layer: its long kernel starts (compute stream) | its experts are staged (copy stream)
    const uint8_t ** ps_tab_h = nullptr, ** ps_tab_d = nullptr;   // [n_layer][gate, up, down][n_expert]
    void ps_begin(int ncap);
    void ps_pump(int must);
    void cache_step(int nt = 1);
    void flush_cache_step();
    // AE_WSTAT=1 (debug): distribution of the renormalised routing weights in the batched path
    bool wstat_on = getenv("AE_WSTAT") != nullptr;
    double ws_rank[16] = {}, ws_lt[16][6] = {}, ws_keep[4] = {}; long ws_n = 0;
    std::vector<double> ws_lay = std::vector<double>(128, 0.0); std::vector<long> ws_layn = std::vector<long>(128, 0);
    void wstat_add(int il, int n) {
        static const float th[6] = {0.02f, 0.03f, 0.05f, 0.08f, 0.10f, 0.15f};
        static const float mass[4] = {0.80f, 0.90f, 0.95f, 0.98f};
        std::vector<float> w((size_t) n * (n_used + 1));
        HC(hipMemcpyAsync(w.data(), b_w, w.size() * 4, hipMemcpyDeviceToHost, st)); HC(hipStreamSynchronize(st));
        for (int t = 0; t < n; ++t) {
            const float * x = &w[(size_t) t * (n_used + 1)];
            float c = 0.f; int kept[4] = {0, 0, 0, 0};
            for (int j = 0; j < n_used; ++j) {
                ws_rank[j] += x[j];
                for (int q = 0; q < 6; ++q) ws_lt[j][q] += x[j] < th[q];
                for (int q = 0; q < 4; ++q) if (c < mass[q]) ++kept[q];
                c += x[j];
            }
            for (int q = 0; q < 4; ++q) ws_keep[q] += kept[q];
            ws_lay[il] += x[n_used - 1] + (n_used > 1 ? x[n_used - 2] : 0.f); ++ws_layn[il];
            ++ws_n;
        }
    }
    void wstat_print() const {
        if (!ws_n) return;
        fprintf(stderr, "ae wstat (%ld token-layers): mean weight by rank:", ws_n);
        for (int j = 0; j < n_used; ++j) fprintf(stderr, " %.3f", ws_rank[j] / ws_n);
        fprintf(stderr, "\n  share below 0.02 / 0.03 / 0.05 / 0.08 / 0.10 / 0.15 by rank:\n");
        for (int j = 0; j < n_used; ++j) {
            fprintf(stderr, "    rank %d:", j);
            for (int q = 0; q < 6; ++q) fprintf(stderr, " %.3f", ws_lt[j][q] / ws_n);
            fprintf(stderr, "\n");
        }
        fprintf(stderr, "  experts kept for routed mass 0.80 / 0.90 / 0.95 / 0.98: %.2f %.2f %.2f %.2f\n", ws_keep[0] / ws_n,
                ws_keep[1] / ws_n, ws_keep[2] / ws_n, ws_keep[3] / ws_n);
        fprintf(stderr, "  mass of the two weakest by layer:");
        for (int il = 0; il < n_layer; ++il) fprintf(stderr, " %d:%.3f", il, ws_lay[il] / std::max(1L, ws_layn[il]));
        fprintf(stderr, "\n");
    }
    // distinct experts per layer in a launch of nt tokens (the verify launch reads each once)
    double x_uni[8] = {}; long x_unin[8] = {};
    int prefetch_on = getenv("AE_PREFETCH") ? atoi(getenv("AE_PREFETCH")) : 1;
    double st_t[4] = {}; long st_n = 0;   // host time per step: inputs, launch, kernel wait, cache bookkeeping
    double gi_t[2] = {}; long gi_n = 0;   // gather_inputs: PLE readahead requests, row reads + dequantization
    double nt_t[mk::WMAX] = {}; long nt_n[mk::WMAX] = {};   // kernel wait and launches by token count (ae_timing)
    void cache_print() const {
        if (dt_trees) fprintf(stderr, "ae: draft tree calibration at strength %.2f after %ld trees (0 = raw probabilities, 1 = as fitted)\n", dt_f, dt_trees);
        if (x_hits + x_miss) fprintf(stderr, "ae: expert cache %.1f%% hits (%.1f misses/token), %ld promotions\n",
                                     100.0 * x_hits / (x_hits + x_miss), (double) x_miss / std::max(1, x_steps), x_prom);
        if (st_n) fprintf(stderr, "ae: host us/step: inputs %.1f, launch %.1f, kernel wait %.1f, cache %.1f\n", 1e6 * st_t[0] / st_n,
                          1e6 * st_t[1] / st_n, 1e6 * st_t[2] / st_n, 1e6 * st_t[3] / st_n);
        if (gi_n) fprintf(stderr, "ae: inputs us/call: PLE readahead %.1f, rows + dequant %.1f\n", 1e6 * gi_t[0] / gi_n, 1e6 * gi_t[1] / gi_n);
        bool any = false;
        for (int i = 0; i < 8; ++i) if (x_unin[i]) {
            if (!any) fprintf(stderr, "ae: distinct experts per layer by launch tokens:"); any = true;
            fprintf(stderr, " %d: %.2f", i + 1, x_uni[i] / x_unin[i]);
        }
        if (any) fprintf(stderr, "\n");
        wstat_print();
    }
    void build_mega();
    std::vector<double> tr_sum = std::vector<double>(48, 0.0); std::vector<long> tr_n = std::vector<long>(48, 0); int tr_steps = 0;
    unsigned long long * trace_h = nullptr;
    static constexpr size_t TRN = 4096 + 2048 * 256;
    std::vector<double> tr_amin = std::vector<double>(48, 0.0), tr_amax = tr_amin, tr_amean = tr_amin;
    std::vector<long> tr_last = std::vector<long>(256, 0);
    std::vector<int> lay_miss = std::vector<int>(64, 0);
    double tr_mt[6] = {}; long tr_mn[6] = {}; double tr_dint[20 * 12] = {};
    void trace_collect(bool draft = false) {
        HC(hipMemcpy(trace_h, mg.trace, TRN * 8, hipMemcpyDeviceToHost));
        const int G = std::min(mega_blocks, 256);
        int n_gu = 0, n_dn = 0;
        for (int i = 1; i < 2048; ++i) {
            if (trace_h[2 * i + 1] == 0 || trace_h[2 * i + 1] < trace_h[2 * i - 1]) break;
            const int ph = (int) trace_h[2 * i];
            const double t0 = (double) trace_h[2 * i - 1];
            tr_sum[ph] += (trace_h[2 * i + 1] - t0) / 100.0;   // 100 MHz -> us
            tr_n[ph]++;
            const unsigned long long * a = trace_h + 4096 + (size_t) i * 256;
            double mn = 1e30, mx = -1e30, sum = 0; int last = 0;
            for (int b = 0; b < G; ++b) { const double v = (a[b] - t0) / 100.0; mn = std::min(mn, v); sum += v; if (v > mx) { mx = v; last = b; } }
            tr_amin[ph] += mn; tr_amax[ph] += mx; tr_amean[ph] += sum / G; tr_last[last]++;
            if (ph == 14 || ph == 15) {   // gate_up / down by the number of host-resident experts of the layer
                const int il = ph == 14 ? n_gu++ : n_dn++;
                const int m = il < n_layer ? std::min(lay_miss[il], 2) : 0;
                tr_mt[(ph - 14) * 3 + m] += (trace_h[2 * i + 1] - t0) / 100.0; tr_mn[(ph - 14) * 3 + m]++;
            }
        }
        {   // down-phase internal stamps of block 1 (accumulated over the layers): deltas
            for (int ph = 0; ph < 20; ++ph) {
                const unsigned long long * tp = trace_h + 4096 + 2047 * 256 + ph * 12;
                for (int k = 1; k < 12 && tp[k]; ++k) tr_dint[ph * 12 + k] += (double) (tp[k] - tp[k - 1]) / 100.0;
            }
        }
        HC(hipMemset(mg.trace, 0, TRN * 8));
        if (!draft) ++tr_steps;
    }
    void trace_print() {
        if (!tr_steps) return;
        static const char * nm[] = {"start", "ple", "hc_down_attn", "hc_up_attn", "gdn_qkvz", "gdn_core", "gdn_out", "attn_qkv", "attn_prep",
                                    "attn_split", "attn_out", "hc_down_ffn", "hc_up_ffn", "router", "topk+gate_up", "down", "head_hc_down",
                                    "head_hc_up", "output", "", "D in+fc", "D inj_kv", "D inj_store", "D attn_in", "D qkv", "D qk", "D attn",
                                    "D amerge", "D wo", "D ffn_in", "D gate_up", "D down", "D head", "D topk", "D topk_merge"};
        double tot = 0; for (int i = 0; i < 19; ++i) tot += tr_sum[i];
        fprintf(stderr, "ae trace (%d steps, %.3f ms/step):\n", tr_steps, tot / tr_steps / 1000);
        for (int i = 0; i < 19; ++i) if (tr_n[i]) fprintf(stderr, "  %-14s %7.3f ms/step %5.1f%%  %6.2f us/phase\n", nm[i], tr_sum[i] / tr_steps / 1000,
                                                       100 * tr_sum[i] / tot, tr_sum[i] / tr_n[i]);
        if (df_launches) {
            double dt = 0; for (int i = 20; i < 35; ++i) dt += tr_sum[i];
            fprintf(stderr, "  draft kernel: %.3f ms/launch in traced phases (%ld launches)\n", dt / df_launches / 1000, df_launches);
            for (int i = 20; i < 35; ++i) if (tr_n[i]) fprintf(stderr, "  %-14s %7.3f ms/launch %6.2f us/phase\n", nm[i], tr_sum[i] / df_launches / 1000, tr_sum[i] / tr_n[i]);
        }
        fprintf(stderr, "  block arrival after phase start (us): min / mean / max\n");
        for (int i = 0; i < 19; ++i) if (tr_n[i]) fprintf(stderr, "  %-14s %7.2f %7.2f %7.2f\n", nm[i], tr_amin[i] / tr_n[i], tr_amean[i] / tr_n[i], tr_amax[i] / tr_n[i]);
        for (int p = 0; p < 2; ++p) {
            fprintf(stderr, "  %s by host experts in the layer:", p ? "down" : "gate_up");
            for (int m = 0; m < 3; ++m) if (tr_mn[p * 3 + m]) fprintf(stderr, "  %d%s: %.2f us (%.1f%%)", m, m == 2 ? "+" : "", tr_mt[p * 3 + m] / tr_mn[p * 3 + m], 100.0 * tr_mn[p * 3 + m] / (tr_mn[p * 3] + tr_mn[p * 3 + 1] + tr_mn[p * 3 + 2]));
            fprintf(stderr, "\n");
        }
        for (int ph = 0; ph < 19; ++ph) {
            if (tr_dint[ph * 12 + 1] == 0) continue;
            fprintf(stderr, "  %-14s internals (block 1, us/phase):", nm[ph]);
            for (int k = 1; k < 12; ++k) fprintf(stderr, " %.2f", tr_dint[ph * 12 + k] / tr_n[ph]);
            fprintf(stderr, "\n");
        }
        fprintf(stderr, "  last-arriving block counts:");
        for (int b = 0; b < 256; ++b) if (tr_last[b]) fprintf(stderr, " %d:%ld", b, tr_last[b]);
        fprintf(stderr, "\n");
    }
    // DFlash2 block drafter (AE_DFLASH2=draft.gguf): the target captures the attention-mix output of the tapped layers
    // into a feature ring; a draft launch injects the new positions into the draft's KV ring, runs the block
    // [anchor, mask x n_max] and leaves the selector lattice, which draft() walks greedily
    bool df_on = false; int df_vocab = 0, df_block_max = mk::TMAX;
    float df_conf = 0.4f;   // the draft stops where the walk's confidence (product of its steps' local probabilities) drops below
    gguf::File dff;
    mk::DGlob dg{};
    mk::DInputs * din = nullptr, * din_d = nullptr;
    std::vector<int> df_taps;
    std::vector<float> df_mask_emb;
    int df_mask = 0, df_done = 0;   // positions below df_done are in the draft KV
    float df_eps = 1e-6f, df_base = 1e7f;
    Mat df_fc, df_injkv;            // for the batched injection (prefill)
    float * df_encn = nullptr; float * df_kn[mk::df::NL] = {}; __half * df_kc[mk::df::NL] = {}, * df_vc[mk::df::NL] = {};
    double df_ms = 0; long df_launches = 0;
    void load_draft(const std::string & path);
    void draft_launch(int n_inj, int inj_pos, int nb, int pos, int anchor);
    int draft(int anchor, int n_max, int * out);
    int draft_tree(int anchor, int max_nodes, int * toks, int * parents);
    // Calibration of the draft tree (draft_tree): its strength, per slot, and the tree awaiting its outcome: position
    // (dt_H < 0: none), size and expected acceptances. accept() settles it with the number of draft tokens that stood; a
    // verify of something else (n-gram drafts, or a tree the caller cut short) only drops it.
    float dt_f = 0.5f, dt_pred = 0.f; int dt_H = -1, dt_n = 0; long dt_trees = 0;
    void settle_tree(int pos, int n, int stood) {
        if (dt_H == pos && dt_n == n) {
            if (dt_calib) dt_f = std::clamp(dt_f + 0.1f * (dt_pred - (float) stood), 0.f, 1.5f);
            ++dt_trees; tree_rate(1.f + (float) stood, dt_cost);
        }
        dt_H = -1;
    }
    // What a draft token has to bring in (draft_tree): the tokens per ms of the last ~32 DFlash2 steps of this slot, with the costs draft_tree
    // reckons with. Steps on n-gram drafts do not count: their speed says nothing about the text between two copies
    float dt_tok = 0.f, dt_ms = 0.f, dt_cost = 0.f; bool dt_calib = true;
    void tree_rate(float tokens, float ms) { dt_tok += tokens - dt_tok / 32.f; dt_ms += ms - dt_ms / 32.f; }
    bool wait_kernel(const char * what, int nbl, bool allow_retry = false);
    void set_inputs(int tok);
    int step(int tok, bool head);
    void launch(const int * toks, int nt, bool head);
    void launch8(const int * toks, int nt, bool head);
    int verify(const int * toks, int n, int * out);
    int verify_tree(const int * toks, const int * parents, int n, int * out);
    void accept(int m);
    void accept_tree(const int * path, int m);
    int ple_row_ids(int tok, const int * hist, int n_hist, int64_t * rows) const;
    void gather_inputs(const int * toks, int n, float * emb, float * ple);
    void gather_inputs_tree(const int * toks, const int * parents, int n, float * emb, float * ple);
    // batched path (prefill / verification): up to nb tokens per call
    int nb = 0, nb_out = 0, ldli = 0, ldb = 0, ldkv = 0;
    float * b_emb = nullptr, * b_ple = nullptr, * hb_in = nullptr, * b_res[2] = {}, * b_xn = nullptr, * b_gate = nullptr, * b_lia = nullptr,
          * b_lif = nullptr, * b_lis = nullptr, * b_xm = nullptr, * b_big = nullptr, * b_conv = nullptr, * b_go = nullptr, * b_q = nullptr,
          * b_att = nullptr, * b_blk = nullptr, * b_rl = nullptr, * b_w = nullptr, * b_gu = nullptr, * b_act = nullptr, * b_dn = nullptr,
          * b_shgu = nullptr, * b_shact = nullptr, * b_sh = nullptr, * b_ffn = nullptr, * b_plekv = nullptr, * b_pleg = nullptr, * b_logits = nullptr;
    int * b_ids = nullptr, * m_cnt = nullptr, * m_off = nullptr, * m_list = nullptr, * b_amax = nullptr;
    std::vector<int> b_amax_h;
    int b_last_out = 0;
    void alloc_batch(int n);
    void apply_table_updates();
    int batch(const int * toks, int n, int n_out, bool keep_overlay = false, bool save_rb = false);
    // wide verification (AE_WIDE_VERIFY, default 16 tokens, up to 32): drafts longer than the megakernel's TMAX go through the
    // batched path on a small arena of its own, so the overlay expert cache in the big arena (b_arena) stays live.
    // The ring slot the launch started from is left intact (batch() writes slot + 1). Default rollback (AE_WIDE_REPLAY=fast)
    // saves per-token GDN/PLE inputs during verify_wide and advances only the recurrent states over m < n (~0.5 ms vs 14-92 ms
    // full-model replay); AE_WIDE_REPLAY=mega|batch selects the older replay paths.
    struct BatchArena {
        int nb = 0, nb_out = 0; size_t arena_bytes = 0; uint8_t * arena = nullptr;
        float * emb = nullptr, * ple = nullptr, * hb_in = nullptr, * res[2] = {}, * xn = nullptr, * gate = nullptr, * lia = nullptr,
              * lif = nullptr, * lis = nullptr, * xm = nullptr, * big = nullptr, * conv = nullptr, * go = nullptr, * q = nullptr,
              * att = nullptr, * blk = nullptr, * rl = nullptr, * w = nullptr, * gu = nullptr, * act = nullptr, * dn = nullptr,
              * shgu = nullptr, * shact = nullptr, * sh = nullptr, * ffn = nullptr, * plekv = nullptr, * pleg = nullptr, * logits = nullptr;
        int * ids = nullptr, * mcnt = nullptr, * moff = nullptr, * mlist = nullptr, * amax = nullptr;
        std::vector<int> amax_h;
    } wa;
    void swap_arena();
    int wide_max = 0;              // 0: off
    int wide_replay_mode = 0;      // 0: fast (zero-replay state advance), 1: mega, 2: batch
    float * rb_gdn_x = nullptr, * rb_gdn_ba = nullptr, * rb_ple_xn = nullptr;
    bk::RbLayer * rb_layers_d = nullptr;
    int rb_n_recr = 0, rb_ple_layer = -1;
    std::vector<int> rb_recr_idx;
    void alloc_wide_rb();
    bool last_wide = false, last_mega8 = false, last_tree = false, mega8_on = false;
    int mega_blocks8 = 32;
    bool qsa_on = false;
    float * qsa_scores = nullptr; unsigned * qsa_hist = nullptr; int * qsa_sel = nullptr, * qsa_nsel = nullptr;
    int sere_cold = 0, moe_budget = 0;
    uint8_t * d_sere_sim = nullptr, * d_sere_vram = nullptr;
    std::vector<uint8_t> h_sere_vram;
    void init_sere();
    void sync_sere_vram();
    int w_pos0 = 0, w_sslot0 = 0, rb_cap = 0; std::vector<int> w_toks; float * w_logits = nullptr;
    long w_n = 0, w_replays = 0; double w_ms = 0, w_replay_ms = 0;
    int verify_wide(const int * toks, int n, int * out);
    void replay(const int * toks, int m);
    void df_inject_batch(int p0, int n);
    void df_catch_up();
    void save_counts();
    std::string counts_path() const;
    // prompt progress, readable from another thread while batch() runs: an event after each layer tells how far the GPU is
    std::mutex pg_mu; std::vector<hipEvent_t> pg_ev; double pg_done = 0; int pg_n = 0, pg_rec = 0, pg_hit = 0;
    void pg_begin(int n);
    void pg_layer(int il);
    void pg_end();
    double progress();
};

std::string ae_engine::counts_path() const {
    std::string b = model_path.substr(model_path.find_last_of('/') + 1);
    auto p = b.find("-00001-of-"); if (p != std::string::npos) b = b.substr(0, p);
    if (b.size() > 5 && b.substr(b.size() - 5) == ".gguf") b = b.substr(0, b.size() - 5);
    const char * home = getenv("HOME");
    return std::string(home ? home : ".") + "/.cache/ampere/engine-" + b + "-counts.bin";
}

// ------------------------------------------------------------------ load-time re-quantization (lossy; AE_REQUANT=off)
// The trunk's dense weights and the lm_head are read in full by every launch, so fewer bits make every step faster and
// the freed VRAM holds more experts. Default (with the model's importance matrix, ~/models-ampere/<model>.imatrix.gguf
// or AE_IMATRIX): Q4_K for the lm_head and the attention / DeltaNet projections; the hyper-connection mixers and the
// shared expert stay as in the file, as they cost the most quality per byte saved. Measured against the file's weights
// on teacher-forced text [verified 2026-12-21]: KL 0.074 / 0.050 / 0.090 (prose / code / German), top-1 agreement
// 87-92%, verify launches of 1-4 tokens 10.4-17.6 ms against 12.0-19.5 ms. For scale, two exact builds that differ only
// in summation order already differ by KL 0.02-0.03. AE_REQUANT_SKIP= (empty) converts those two groups too (KL 0.096 /
// 0.060 / 0.105, ~0.7 ms faster per launch); AE_REQUANT_TYPE=q5_K converts everything to 5.5 bits (KL 0.075 / 0.057 /
// 0.079); AE_REQUANT=off keeps the file's weights. Without an imatrix nothing is converted unless AE_REQUANT names the
// groups ("dense", "output", "dense,output"). hq::quant_q4_k_row's imatrix-weighted error is within 0-4% of
// llama-quantize's on these tensors. The converted tensors are cached in ~/.cache/ampere (keyed by model, imatrix and
// settings) and mapped from there.
static std::string model_stem(const std::string & path) {
    std::string b = path.substr(path.find_last_of('/') + 1);
    const auto sp = b.find("-00001-of-");
    if (sp != std::string::npos) return b.substr(0, sp);
    return b.size() > 5 && b.substr(b.size() - 5) == ".gguf" ? b.substr(0, b.size() - 5) : b;
}
static bool file_id(const std::string & p, uint64_t & h) {   // mixes size and mtime of p into h (FNV-1a)
    struct stat st; if (stat(p.c_str(), &st) != 0) return false;
    auto mix = [&](const void * d, size_t n) { for (size_t i = 0; i < n; ++i) { h ^= ((const uint8_t *) d)[i]; h *= 1099511628211ull; } };
    mix(p.data(), p.size()); mix(&st.st_size, sizeof st.st_size); mix(&st.st_mtim.tv_sec, sizeof st.st_mtim.tv_sec);
    return true;
}
void ae_engine::requant(const std::string & path) {
    const char * ev = getenv("AE_REQUANT");
    const std::string mode = ev && *ev ? ev : "auto";
    if (mode == "off" || mode == "0" || mode == "none") return;
    const bool explicit_groups = mode != "auto";
    const bool g_dense = !explicit_groups || mode.find("dense") != std::string::npos;
    const bool g_out = !explicit_groups || mode.find("output") != std::string::npos;
    const char * home = getenv("HOME");
    const std::string stem = model_stem(path);
    const std::string im = getenv("AE_IMATRIX") ? getenv("AE_IMATRIX") : std::string(home ? home : ".") + "/models-ampere/" + stem + ".imatrix.gguf";
    struct stat ist;
    const bool have_im = stat(im.c_str(), &ist) == 0;
    if (!have_im && !explicit_groups) {
        fprintf(stderr, "ae: no importance matrix (%s): the weights stay as they are (AE_REQUANT=dense,output converts "
                        "without one, at about 5x the quality loss)\n", im.c_str());
        return;
    }
    // target: Q4_K (default) or Q5_K (AE_REQUANT_TYPE=q5_K); AE_REQUANT_SKIP: comma list of name parts to leave alone
    // (default with Q4_K: the hyper-connection mixers and the shared expert; set it empty to convert those as well)
    const char * tv = getenv("AE_REQUANT_TYPE");
    const bool q4 = !(tv && (!strcmp(tv, "q5_K") || !strcmp(tv, "q5_k") || !strcmp(tv, "q5")));
    const int tgt = q4 ? 12 : 13, tbb = q4 ? 144 : 176;
    std::vector<std::string> skips;
    const char * skv = getenv("AE_REQUANT_SKIP");
    if (const char * sk = skv ? skv : q4 ? "hc_,shexp" : "")
        for (std::string x = sk; !x.empty();) {
            const auto c = x.find(','); const std::string p = x.substr(0, c);
            if (!p.empty()) skips.push_back(p);
            x = c == std::string::npos ? "" : x.substr(c + 1);
        }
    // what to convert (ampere/quantize.py group_of + plan)
    static const char * never[] = {"per_layer_token_embd", "token_embd", "_norm", "ffn_gate_inp", "indexer", "ssm_conv1d", "ple_"};
    std::vector<gguf::Tensor *> todo;
    size_t before = 0, after = 0;
    for (auto & [name, t] : f.tensors) {
        bool skip = false;
        for (const char * x : never) skip = skip || name.find(x) != std::string::npos;
        for (const auto & x : skips) skip = skip || name.find(x) != std::string::npos;
        if (skip) continue;
        bool want = false;
        if (name == "output.weight") want = g_out;
        else if (name.rfind("blk.", 0) == 0) {
            const int il = atoi(name.c_str() + 4);
            const bool exps = name.find("_exps.weight") != std::string::npos;
            want = g_dense && il < n_layer && !exps;
        }
        if (!want || t.type == gguf::F32 || t.ne[0] % 256 != 0 || t.nrows() < 2 || t.ne[2] != 1) continue;
        if (t.type != 8 && t.type != 14 && !(q4 && t.type == 13)) continue;   // more bits than the target only
        todo.push_back(&t);
        before += t.nbytes; after += (size_t) t.nrows() * (t.ne[0] / 256) * tbb;
    }
    if (todo.empty()) return;
    uint64_t key = 1469598103934665603ull;
    file_id(path, key);
    if (have_im) file_id(im, key);
    std::string ver = "qk-v2|" + mode + "|" + std::to_string(tgt) + "|" + std::to_string(todo.size());
    for (const auto & x : skips) ver += "|" + x;
    for (char c : ver) { key ^= (uint8_t) c; key *= 1099511628211ull; }
    char kh[32]; snprintf(kh, sizeof kh, "%016llx", (unsigned long long) key);
    const std::string dir = std::string(home ? home : ".") + "/.cache/ampere", cpath = dir + "/" + stem + (q4 ? "-q4k-" : "-q5k-") + kh + ".bin";
    // layout: "AERQ", u32 version, u64 key, u32 n, then per tensor u64 offset, u64 bytes; data at 4096-aligned offsets
    std::vector<uint64_t> off(todo.size()), len(todo.size());
    uint64_t pos = (24 + 16 * todo.size() + 4095) / 4096 * 4096;
    for (size_t i = 0; i < todo.size(); ++i) {
        len[i] = (uint64_t) todo[i]->nrows() * (todo[i]->ne[0] / 256) * tbb;
        off[i] = pos; pos = (pos + len[i] + 4095) / 4096 * 4096;
    }
    const uint64_t total = pos;
    auto map_cache = [&]() -> const uint8_t * {
        const int fd = ::open(cpath.c_str(), O_RDONLY);
        if (fd < 0) return nullptr;
        struct stat st; fstat(fd, &st);
        if ((uint64_t) st.st_size != total) { ::close(fd); return nullptr; }
        void * p = mmap(nullptr, total, PROT_READ, MAP_SHARED, fd, 0);
        ::close(fd);
        if (p == MAP_FAILED) return nullptr;
        const uint8_t * b = (const uint8_t *) p;
        uint32_t ver_, n_; uint64_t key_;
        memcpy(&ver_, b + 4, 4); memcpy(&key_, b + 8, 8); memcpy(&n_, b + 16, 4);
        bool ok = memcmp(b, "AERQ", 4) == 0 && ver_ == 1 && key_ == key && n_ == todo.size();
        for (size_t i = 0; ok && i < todo.size(); ++i) {
            uint64_t o, l; memcpy(&o, b + 24 + 16 * i, 8); memcpy(&l, b + 32 + 16 * i, 8);
            ok = o == off[i] && l == len[i];
        }
        if (!ok) { munmap(p, total); return nullptr; }
        f.maps.push_back({p, total});
        return b;
    };
    const double t0 = now();
    const uint8_t * cb = map_cache();
    const bool cached = cb != nullptr;
    if (!cached) {
        gguf::File I;
        if (have_im) I.open_split(im);
        mkdir(dir.c_str(), 0755);
        const std::string tmp = cpath + ".tmp";
        FILE * fo = fopen(tmp.c_str(), "wb");
        if (!fo) throw std::runtime_error("re-quantization: cannot write " + tmp);
        std::vector<uint8_t> hdr(off[0], 0);
        memcpy(hdr.data(), "AERQ", 4); const uint32_t v1 = 1, n = (uint32_t) todo.size();
        memcpy(hdr.data() + 4, &v1, 4); memcpy(hdr.data() + 8, &key, 8); memcpy(hdr.data() + 16, &n, 4);
        for (size_t i = 0; i < todo.size(); ++i) { memcpy(hdr.data() + 24 + 16 * i, &off[i], 8); memcpy(hdr.data() + 32 + 16 * i, &len[i], 8); }
        bool ok = fwrite(hdr.data(), 1, hdr.size(), fo) == hdr.size();
        const int nth = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
        int n_imp = 0;
        for (size_t i = 0; ok && i < todo.size(); ++i) {
            const gguf::Tensor & t = *todo[i];
            const int K = (int) t.ne[0]; const int64_t R = t.nrows();
            const size_t rbs = gguf::row_bytes(t.type, K), rbd = (size_t) K / 256 * tbb;
            std::vector<float> imp;
            if (have_im)
                if (const gguf::Tensor * s2 = I.get(t.name + ".in_sum2"); s2 && s2->type == gguf::F32 && s2->ne[0] == K)
                    if (const gguf::Tensor * c = I.get(t.name + ".counts"); c && c->type == gguf::F32) {
                        const float cnt = std::max(((const float *) c->data)[0], 1.f);
                        imp.resize(K);
                        for (int k = 0; k < K; ++k) imp[k] = ((const float *) s2->data)[k] / cnt;
                        ++n_imp;
                    }
            std::vector<uint8_t> out((size_t) R * rbd);
            std::atomic<int64_t> next{0};
            auto work = [&]() {
                std::vector<float> x(K);
                for (int64_t r0; (r0 = next.fetch_add(64)) < R;)
                    for (int64_t r = r0; r < std::min(R, r0 + 64); ++r) {
                        hq::deq_row(t.type, t.data + r * rbs, x.data(), K);
                        (q4 ? hq::quant_q4_k_row : hq::quant_q5_k_row)(x.data(), imp.empty() ? nullptr : imp.data(), out.data() + r * rbd, K);
                    }
            };
            std::vector<std::thread> th;
            for (int k = 0; k < nth; ++k) th.emplace_back(work);
            for (auto & x : th) x.join();
            const long pad = (long) (i + 1 < todo.size() ? off[i + 1] : total) - (long) (off[i] + len[i]);
            ok = fwrite(out.data(), 1, out.size(), fo) == out.size();
            if (ok && pad > 0) { std::vector<uint8_t> z((size_t) pad, 0); ok = fwrite(z.data(), 1, z.size(), fo) == z.size(); }
        }
        ok = (fclose(fo) == 0) && ok;
        if (!ok || rename(tmp.c_str(), cpath.c_str()) != 0) { unlink(tmp.c_str()); throw std::runtime_error("re-quantization: writing " + cpath + " failed (disk full?)"); }
        fprintf(stderr, "ae: re-quantized %zu tensors to %s (%d with importance weights from %s) in %.1fs\n",
                todo.size(), q4 ? "Q4_K" : "Q5_K", n_imp, have_im ? im.c_str() : "nowhere", now() - t0);
        cb = map_cache();
        if (!cb) throw std::runtime_error("re-quantization: cannot map " + cpath);
    }
    for (size_t i = 0; i < todo.size(); ++i) { todo[i]->type = (uint32_t) tgt; todo[i]->data = cb + off[i]; todo[i]->nbytes = len[i]; }
    fprintf(stderr, "ae: dense%s weights as %s: %zu tensors, %.2f -> %.2f GiB%s (AE_REQUANT=off keeps them as in the file)\n",
            g_out ? " + lm_head" : "", q4 ? "Q4_K" : "Q5_K", todo.size(), before / 1073741824.0, after / 1073741824.0,
            cached ? ", from the cache" : "");
}

// ------------------------------------------------------------------ load-time HQ3 expert compression (exp/hq3-experts)
// Orthonormal H32 rotation + 3-bit Gaussian Lloyd-Max + 6-bit unsigned sub-scales (104 B / 256 values = 3.25 bpw).
// Shrinks UD-IQ4_XS routed experts 16.25 -> 12.19 GiB so all 10,240 experts fit in VRAM with zero PCIe misses.
// Controlled by AE_EXP_QUANT (default: "hq3"; "off" disables), AE_EXP_SKIP (comma-separated tensor-name substrings,
// e.g. "down" or "blk.0.,blk.39."), and AE_EXP_NO_IMATRIX=1 (disable per-expert imatrix LDLQ).
void ae_engine::requant_experts(const std::string & path) {
    const char * ev = getenv("AE_EXP_QUANT");
    const std::string mode = ev && *ev ? ev : "hq3";
    if (mode == "off" || mode == "0" || mode == "none") return;
    if (mode != "hq3") throw std::runtime_error("AE_EXP_QUANT=" + mode + ": supported values are hq3, off");
    std::vector<std::string> skips;
    if (const char * sk = getenv("AE_EXP_SKIP"))
        for (std::string x = sk; !x.empty();) {
            const auto c = x.find(','); const std::string p = x.substr(0, c);
            if (!p.empty()) skips.push_back(p);
            x = c == std::string::npos ? "" : x.substr(c + 1);
        }
    const char * home = getenv("HOME");
    const std::string stem = model_stem(path);
    const std::string im = getenv("AE_IMATRIX") ? getenv("AE_IMATRIX") : std::string(home ? home : ".") + "/models-ampere/" + stem + ".imatrix.gguf";
    struct stat ist;
    const bool no_im = getenv("AE_EXP_NO_IMATRIX") && atoi(getenv("AE_EXP_NO_IMATRIX")) != 0;
    const bool have_im = !no_im && stat(im.c_str(), &ist) == 0;
    std::vector<gguf::Tensor *> todo;
    size_t before = 0, after = 0;
    for (int il = 0; il < n_layer; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        for (const char * kind : {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"}) {
            const std::string nm = p + kind;
            bool skip = false;
            for (const auto & x : skips) if (nm.find(x) != std::string::npos) skip = true;
            if (skip) continue;
            auto it = f.tensors.find(nm);
            if (it == f.tensors.end()) continue;
            gguf::Tensor & t = it->second;
            if (!hq::deq_supported(t.type) || t.ne[0] % 256 != 0) continue;
            todo.push_back(&t);
            before += t.nbytes;
            after += (size_t) t.nrows() * (t.ne[0] / 256) * 104;
        }
    }
    if (todo.empty()) return;
    uint64_t key = 1469598103934665603ull;
    file_id(path, key);
    if (have_im) file_id(im, key);
    std::string ver = (have_im ? "hq3-v2-ldlq|" : "hq3-v1|") + std::to_string(todo.size());
    for (const auto & x : skips) ver += "|" + x;
    for (char c : ver) { key ^= (uint8_t) c; key *= 1099511628211ull; }
    char kh[32]; snprintf(kh, sizeof kh, "%016llx", (unsigned long long) key);
    const std::string dir = std::string(home ? home : ".") + "/.cache/ampere", cpath = dir + "/" + stem + "-exps-hq3-" + kh + ".bin";
    std::vector<uint64_t> off(todo.size()), len(todo.size());
    uint64_t pos = (24 + 16 * todo.size() + 4095) / 4096 * 4096;
    for (size_t i = 0; i < todo.size(); ++i) {
        len[i] = (uint64_t) todo[i]->nrows() * (todo[i]->ne[0] / 256) * 104;
        off[i] = pos; pos = (pos + len[i] + 4095) / 4096 * 4096;
    }
    const uint64_t total = pos;
    auto map_cache = [&]() -> const uint8_t * {
        const int fd = ::open(cpath.c_str(), O_RDONLY);
        if (fd < 0) return nullptr;
        struct stat st; fstat(fd, &st);
        if ((uint64_t) st.st_size != total) { ::close(fd); return nullptr; }
        void * p = mmap(nullptr, total, PROT_READ, MAP_SHARED, fd, 0);
        ::close(fd);
        if (p == MAP_FAILED) return nullptr;
        const uint8_t * b = (const uint8_t *) p;
        uint32_t ver_, n_; uint64_t key_;
        memcpy(&ver_, b + 4, 4); memcpy(&key_, b + 8, 8); memcpy(&n_, b + 16, 4);
        bool ok = memcmp(b, "AERQ", 4) == 0 && ver_ == 1 && key_ == key && n_ == todo.size();
        for (size_t i = 0; ok && i < todo.size(); ++i) {
            uint64_t o, l; memcpy(&o, b + 24 + 16 * i, 8); memcpy(&l, b + 32 + 16 * i, 8);
            ok = o == off[i] && l == len[i];
        }
        if (!ok) { munmap(p, total); return nullptr; }
        f.maps.push_back({p, total});
        return b;
    };
    const double t0 = now();
    const uint8_t * cb = map_cache();
    const bool cached = cb != nullptr;
    if (!cached) {
        gguf::File I;
        if (have_im) I.open_split(im);
        mkdir(dir.c_str(), 0755);
        const std::string tmp = cpath + ".tmp";
        FILE * fo = fopen(tmp.c_str(), "wb");
        if (!fo) throw std::runtime_error("HQ3 expert compression: cannot write " + tmp);
        std::vector<uint8_t> hdr(off[0], 0);
        memcpy(hdr.data(), "AERQ", 4); const uint32_t v1 = 1, n = (uint32_t) todo.size();
        memcpy(hdr.data() + 4, &v1, 4); memcpy(hdr.data() + 8, &key, 8); memcpy(hdr.data() + 16, &n, 4);
        for (size_t i = 0; i < todo.size(); ++i) { memcpy(hdr.data() + 24 + 16 * i, &off[i], 8); memcpy(hdr.data() + 32 + 16 * i, &len[i], 8); }
        bool ok = fwrite(hdr.data(), 1, hdr.size(), fo) == hdr.size();
        const int nth = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
        int n_ldlq = 0;
        for (size_t i = 0; ok && i < todo.size(); ++i) {
            const gguf::Tensor & t = *todo[i];
            const int K = (int) t.ne[0];
            const int64_t R_exp = t.ne[1], n_exp = t.ne[2];
            const size_t rbs = gguf::row_bytes(t.type, K), rbd = (size_t) K / 256 * 104;
            const gguf::Tensor * s2 = nullptr, * ct = nullptr;
            if (have_im && n_exp > 0) {
                const auto * ts2 = I.get(t.name + ".in_sum2");
                const auto * tct = I.get(t.name + ".counts");
                if (ts2 && tct && ts2->type == gguf::F32 && tct->type == gguf::F32 &&
                    ts2->ne[0] == K && ts2->ne[1] == n_exp && tct->ne[0] * tct->ne[1] == n_exp) {
                    s2 = ts2; ct = tct; ++n_ldlq;
                }
            }
            std::vector<uint8_t> out((size_t) t.nrows() * rbd);
            std::atomic<int64_t> next{0};
            auto work = [&]() {
                std::vector<float> x(K), imp(K);
                std::vector<hq::Hq3BlockH> hb(K / 32);
                for (int64_t e; (e = next.fetch_add(1)) < n_exp;) {
                    const bool use_im = s2 && ct && ((const float *) ct->data)[e] > 0.f;
                    if (use_im) {
                        const float inv_c = 1.0f / ((const float *) ct->data)[e];
                        const float * s2e = (const float *) s2->data + (size_t) e * K;
                        for (int k = 0; k < K; ++k) imp[k] = s2e[k] * inv_c;
                        for (int b = 0; b < K / 32; ++b) hq::hq3_build_hess(imp.data() + 32 * b, hb[b]);
                    }
                    const int64_t rbase = e * R_exp;
                    for (int64_t r = 0; r < R_exp; ++r) {
                        const int64_t gr = rbase + r;
                        hq::deq_row(t.type, t.data + gr * rbs, x.data(), K);
                        if (use_im) hq::quant_hq3_row_ldlq(x.data(), imp.data(), hb.data(), out.data() + gr * rbd, K);
                        else hq::quant_hq3_row(x.data(), out.data() + gr * rbd, K);
                    }
                }
            };
            std::vector<std::thread> th;
            for (int k = 0; k < nth; ++k) th.emplace_back(work);
            for (auto & x : th) x.join();
            const long pad = (long) (i + 1 < todo.size() ? off[i + 1] : total) - (long) (off[i] + len[i]);
            ok = fwrite(out.data(), 1, out.size(), fo) == out.size();
            if (ok && pad > 0) { std::vector<uint8_t> z((size_t) pad, 0); ok = fwrite(z.data(), 1, z.size(), fo) == z.size(); }
        }
        ok = (fclose(fo) == 0) && ok;
        if (!ok || rename(tmp.c_str(), cpath.c_str()) != 0) { unlink(tmp.c_str()); throw std::runtime_error("HQ3 expert compression: writing " + cpath + " failed"); }
        fprintf(stderr, "ae: compressed %zu expert tensors to HQ3%s (%d with per-expert imatrix LDLQ) in %.1fs\n",
                todo.size(), have_im ? "-LDLQ" : "", n_ldlq, now() - t0);
        cb = map_cache();
        if (!cb) throw std::runtime_error("HQ3 expert compression: cannot map " + cpath);
    }
    for (size_t i = 0; i < todo.size(); ++i) { todo[i]->type = (uint32_t) hq::HQ3; todo[i]->data = cb + off[i]; todo[i]->nbytes = len[i]; }
    fprintf(stderr, "ae: routed experts as HQ3%s (H32 + 3-bit Lloyd-Max): %zu tensors, %.2f -> %.2f GiB%s (AE_EXP_QUANT=off disables)\n",
            have_im ? "-LDLQ" : "", todo.size(), before / 1073741824.0, after / 1073741824.0, cached ? ", from the cache" : "");
}

// AE_EXPERTS_PER_TOKEN=k (--experts-per-token): only the best k of the model's n_used experts run per token: less to read, lossy. Their weights stay
// normalized over the model's own number, so the dropped experts' share is left out, not handed to the kept ones (ADR-0009: with 6 of 8 experts
// perplexity rises by 1.5% instead of 8.4%). A k above the model's own number runs more experts, with the weights normalized over all k (ADR-0010)
void ae_engine::set_experts_per_token() {
    const int own = n_used;
    const int most = std::min(mk::MAXK, n_expert);   // the tables of route() / route8()
    if (own < 1 || own > most) throw std::runtime_error("the engine runs 1 to " + std::to_string(most) + " experts per token, this model wants " + std::to_string(own));
    n_norm = own;
    if (const char * v = getenv("AE_EXPERTS_PER_TOKEN"); v && *v) {
        char * end; const long k = strtol(v, &end, 10);
        if (*end || k < 1 || k > most) throw std::runtime_error(std::string("AE_EXPERTS_PER_TOKEN=") + v + ": must be 1 to " + std::to_string(most));
        n_used = (int) k; n_norm = std::max(own, n_used);
    }
    if (n_used < own) fprintf(stderr, "ae: %d of %d experts per token (lossy)\n", n_used, own);
    if (n_used > own) fprintf(stderr, "ae: %d experts per token, the model was trained with %d\n", n_used, own);
}

void ae_engine::load(const std::string & path, int ctx_, double reserve_gib) {
    model_path = path;
    const double t0 = now();
    f.open(path);
    if (f.getv("general.architecture") == nullptr || f.getv("general.architecture")->s != "qwen4exp")
        throw std::runtime_error("not a qwen4exp model");
    const std::string a = "qwen4exp.";
    n_embd = (int) f.geti(a + "embedding_length");
    hc = (int) f.geti(a + "hyper_connection.count");
    hc_lo = (int) f.geti(a + "hyper_connection.low_rank");
    n_layer = (int) f.geti(a + "block_count") - (int) f.geti(a + "nextn_predict_layers", 0);
    n_expert = (int) f.geti(a + "expert_count"); n_used = (int) f.geti(a + "expert_used_count");
    set_experts_per_token();
    n_ff_exp = (int) f.geti(a + "expert_feed_forward_length"); n_ff_sh = (int) f.geti(a + "expert_shared_feed_forward_length");
    n_head = (int) f.geti(a + "attention.head_count"); n_kv = (int) f.geti(a + "attention.head_count_kv");
    head_dim = (int) f.geti(a + "attention.key_length"); n_rot = (int) f.geti(a + "rope.dimension_count");
    rope_base = (float) f.getf(a + "rope.freq_base"); eps = (float) f.getf(a + "attention.layer_norm_rms_epsilon");
    ssm_dk = (int) f.geti(a + "ssm.state_size"); ssm_nk = (int) f.geti(a + "ssm.group_count"); ssm_nv = (int) f.geti(a + "ssm.time_step_rank");
    conv_k = (int) f.geti(a + "ssm.conv_kernel");
    ple_ngram = (int) f.geti(a + "ple.ngram_size"); ple_per_gram = (int) f.geti(a + "ple.heads_per_ngram");
    ple_kern = (int) f.geti(a + "ple.conv_kernel"); ple_eos = f.geti(a + "ple.eos_token_id");
    ple_dim = (int) f.geti(a + "embedding_length_per_layer_input");
    ple_mult = f.getv(a + "ple.layer_multipliers")->ai; ple_off = f.getv(a + "ple.head_offsets")->ai; ple_vocab = f.getv(a + "ple.head_vocab_sizes")->ai;
    ple_heads = (int) ple_off.size();
    ple_layer = (int) f.getv(a + "ple.layers")->ai.at(0);
    const auto & recr = f.getv(a + "attention.recurrent_layers")->ai;
    if (n_embd != 2048 || hc != 4 || ssm_dk != 128 || head_dim != 256 || n_ff_exp != 512 || ple_heads * ple_dim != n_embd)
        throw std::runtime_error("unexpected qwen4exp shape: the engine is specialised for Qwen4-35B-A3B");
    requant(path);
    requant_experts(path);
    ctx = ctx_;
    auto kvt = [](const char * env) {
        const char * v = getenv(env);
        if (!v || !*v || !strcmp(v, "f16")) return (int) k::KV_F16;
        if (!strcmp(v, "q8_0")) return (int) k::KV_Q8;
        if (!strcmp(v, "q4_0")) return (int) k::KV_Q4;
        throw std::runtime_error(std::string(env) + "=" + v + ": KV cache types are f16, q8_0, q4_0");
    };
    kv_k = kvt("AE_KV_K"); kv_v = kvt("AE_KV_V");
    if (head_dim != 256 || n_head / n_kv != 8) throw std::runtime_error("attention shape: the engine needs head_dim 256 and 8 q heads per kv head");
    t_embd = &f.need("token_embd.weight"); t_ple = &f.need("per_layer_token_embd.weight");
    n_vocab = (int) t_embd->ne[1];
    if (!hq::deq_supported(t_embd->type)) throw std::runtime_error("token_embd type " + std::to_string(t_embd->type) + " not supported");
    if (!hq::deq_supported(t_ple->type)) throw std::runtime_error("per_layer_token_embd type " + std::to_string(t_ple->type) + " not supported");
    {   // random row gathers: no readahead around each fault
        const uintptr_t a = (uintptr_t) t_ple->data, pg = a & ~(uintptr_t) 4095;
        madvise((void *) pg, a + t_ple->nbytes - pg, MADV_RANDOM);
    }

    HC(hipSetDevice(0));
    HC(hipStreamCreateWithFlags(&st, hipStreamNonBlocking));

    n_slots = std::clamp(getenv("AE_USERS") ? atoi(getenv("AE_USERS")) : 1, 1, 16);
    slots.assign(n_slots, Slot{});
    for (int s = 0; s < n_slots; ++s) {
        slots[s].kc.assign(n_layer, nullptr);
        slots[s].vc.assign(n_layer, nullptr);
        slots[s].idx_kp.assign(n_layer, nullptr);
        slots[s].idx_kraw.assign(n_layer, nullptr);
    }
    ckpt.resize(std::max<size_t>(8, (size_t) n_slots));

    qsa_on = !(getenv("AE_QSA") && strcmp(getenv("AE_QSA"), "0") == 0);
    bool any_qsa = false;
    for (int il = 0; il < n_layer; ++il)
        if (!recr.at(il) && f.get("blk." + std::to_string(il) + ".indexer.q_proj.weight") != nullptr) { any_qsa = true; break; }
    qsa_on = qsa_on && any_qsa;

    L.resize(n_layer);
    for (int il = 0; il < n_layer; ++il) {
        Layer & l = L[il]; const std::string p = "blk." + std::to_string(il) + ".";
        l.recr = recr.at(il) != 0; l.ple = il == ple_layer;
        l.hc_attn_norm = f32(p + "hc_attn_norm.weight"); l.hc_ffn_norm = f32(p + "hc_ffn_norm.weight");
        l.hc_attn_di = mat({p + "hc_attn_down_inject.weight"}); l.hc_attn_up = mat({p + "hc_attn_up.weight"});
        l.hc_ffn_di = mat({p + "hc_ffn_down_inject.weight"}); l.hc_ffn_up = mat({p + "hc_ffn_up.weight"});
        if (l.recr) {
            l.qkvz_ba = matg({p + "attn_qkv_gate.weight", p + "ssm_beta_alpha.weight"});
            l.ssm_out = mat({p + "ssm_out.weight"});
            l.conv_w = f32(p + "ssm_conv1d.weight"); l.dt = f32(p + "ssm_dt.bias"); l.ssm_a = f32(p + "ssm_a");
            l.ssm_norm = f32(p + "ssm_norm.weight");
            const int nch = 2 * ssm_nk * ssm_dk + ssm_nv * ssm_dk;
            l.conv_state = dalloc<float>((size_t) mk::NSL * (conv_k - 1) * nch);   // [slot][k-1][nch]
            l.state = dalloc<float>((size_t) mk::NSL * ssm_nv * ssm_dk * ssm_dk);
        } else {
            l.wqkv = matg({p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight"});
            l.wo = mat({p + "attn_output.weight"});
            l.q_norm = f32(p + "attn_q_norm.weight"); l.k_norm = f32(p + "attn_k_norm.weight");
            const size_t kb = (size_t) ctx * n_kv * k::kv_row_bytes(kv_k);
            const size_t vb = (size_t) ctx * n_kv * k::kv_row_bytes(kv_v);
            for (int s = 0; s < n_slots; ++s) {
                slots[s].kc[il] = dalloc<uint8_t>(kb);
                slots[s].vc[il] = dalloc<uint8_t>(vb);
                slot_bytes += kb + vb;
            }
            l.kc = slots[0].kc[il]; l.vc = slots[0].vc[il];
            if (qsa_on && f.get(p + "indexer.q_proj.weight") && f.get(p + "indexer.k_proj.weight")) {
                l.idx_qk = mat_q8_bf16_pair(p + "indexer.q_proj.weight", p + "indexer.k_proj.weight");
                l.idx_qn = f32(p + "indexer.q_norm.weight");
                l.idx_kn = f32(p + "indexer.k_norm.weight");
                const size_t kpn = (size_t) ((ctx + mk::QSA_KPOOL - 1) / mk::QSA_KPOOL) * mk::QSA_D;
                const size_t krn = (size_t) mk::QSA_RAW * mk::QSA_D;
                for (int s = 0; s < n_slots; ++s) {
                    slots[s].idx_kp[il] = dalloc<__half>(kpn);
                    slots[s].idx_kraw[il] = dalloc<__half>(krn);
                    slot_bytes += (kpn + krn) * sizeof(__half);
                }
                l.idx_kp = slots[0].idx_kp[il]; l.idx_kraw = slots[0].idx_kraw[il];
            }
        }
        l.router = mat({p + "ffn_gate_inp.weight", p + "ffn_gate_inp_shexp.weight"});
        const bool gu_hq3 = f.need(p + "ffn_gate_exps.weight").type == (uint32_t) k::HQ3;
        const bool d_hq3 = f.need(p + "ffn_down_exps.weight").type == (uint32_t) k::HQ3;
        l.sh_gate = gu_hq3 ? mat_wht32(p + "ffn_gate_shexp.weight") : mat({p + "ffn_gate_shexp.weight"});
        l.sh_up = gu_hq3 ? mat_wht32(p + "ffn_up_shexp.weight") : mat({p + "ffn_up_shexp.weight"});
        l.sh_down = d_hq3 ? mat_wht32(p + "ffn_down_shexp.weight") : mat({p + "ffn_down_shexp.weight"});
        if (l.ple) {
            l.ple_kv = mat({p + "ple_key.weight", p + "ple_value.weight"});
            l.ple_nk = f32(p + "ple_norm_key.weight"); l.ple_nq = f32(p + "ple_norm_query.weight"); l.ple_nc = f32(p + "ple_norm_conv.weight");
            const auto & cw = f.need(p + "ple_conv1d.weight");
            if (cw.type != gguf::F16 && cw.type != gguf::BF16 && cw.type != gguf::F32) throw std::runtime_error("ple_conv1d is not F16, BF16 or F32");
            const int nw = (int) (cw.ne[0] * cw.nrows());
            std::vector<float> wf(nw); std::vector<uint16_t> wh(nw);   // the kernel reads F16
            hq::deq_row(cw.type, cw.data, wf.data(), nw);
            for (int i = 0; i < nw; ++i) wh[i] = hq::f32_to_fp16(wf[i]);
            l.ple_cw = (__half *) dupload(cw.type == gguf::F16 ? (const void *) cw.data : wh.data(), (size_t) nw * 2);
            l.ple_hist = dalloc<float>((size_t) mk::NSL * (ple_kern - 1) * ple_ngram * hc * n_embd);
        }
    }
    if (n_slots > 1) {
        rec_bytes = 0;
        for (const auto & b : state_bufs()) rec_bytes += b.second;
        for (int s = 0; s < n_slots; ++s) {
            slots[s].rec_buf = dalloc<uint8_t>(rec_bytes);
            slot_bytes += rec_bytes;
        }
    }
    hc_head_norm = f32("output_hc_norm.weight");
    head_down = mat({"output_hc_down.weight"}); head_up = mat({"output_hc_up.weight"});
    output = mat({"output.weight"});

    const int nch = 2 * ssm_nk * ssm_dk + ssm_nv * ssm_dk;
    res = dalloc<float>(hc * n_embd); xn = dalloc<float>(hc * n_embd); gate = dalloc<float>(hc * n_embd);
    li_a = dalloc<float>(hc_lo + hc); li_f = dalloc<float>(hc_lo + hc); xm = dalloc<float>(n_embd);
    big = dalloc<float>(16384); conv_out = dalloc<float>(nch); gdn_o = dalloc<float>(ssm_nv * ssm_dk); gdn_out = dalloc<float>(ssm_nv * ssm_dk);
    blk_out = dalloc<float>(n_embd); qbuf = dalloc<float>(n_head * head_dim);
    part = dalloc<float>((size_t) n_head * attn_splits * (head_dim + 2)); attn_out = dalloc<float>(n_head * head_dim);
    logits_r = dalloc<float>(n_expert + 1); wts = dalloc<float>(n_used + 1); ids = dalloc<int>(n_used);
    h = dalloc<float>((n_used + 1) * 2 * n_ff_exp); ffn_out = dalloc<float>(n_embd); logits = dalloc<float>(n_vocab);
    counts = dalloc<unsigned>((size_t) n_layer * n_expert);
    HC(hipHostMalloc((void **) &in, sizeof(Inputs), hipHostMallocMapped)); memset(in, 0, sizeof(Inputs)); host_allocs.push_back(in);
    HC(hipHostGetDevicePointer((void **) &in_d, in, 0));
    logits_host.resize(n_vocab);
    if (qsa_on) {
        qsa_scores = dalloc<float>((size_t) ((ctx + mk::QSA_KPOOL - 1) / mk::QSA_KPOOL));
        qsa_hist = dalloc<unsigned>(256);
        qsa_sel = dalloc<int>(mk::QSA_TOPP * mk::QSA_KPOOL + 64);
        qsa_nsel = dalloc<int>(1);
        fprintf(stderr, "ae: QSA Lightning Indexer enabled (kpool=%d, top_k=%d, active above %d tokens; AE_QSA=0 disables)\n",
                mk::QSA_KPOOL, mk::QSA_TOPP * mk::QSA_KPOOL, mk::QSA_TOPP * mk::QSA_KPOOL);
    }
    HC(hipHostMalloc((void **) &tk_keys, (64 * sizeof(unsigned long long) + sizeof(float)) * TKR, 0)); host_allocs.push_back(tk_keys);
    tk_lse = (float *) (tk_keys + 64 * TKR);
    tk_scratch = dalloc<uint8_t>((size_t) ((n_vocab + 1023) / 1024 + 2) * 64 * 8 * 2 + (size_t) ((n_vocab + 1023) / 1024) * 8);

    const double t1 = now();
    {   // batched-path scratch before the expert bank takes the rest of the VRAM
        const int ub = getenv("AE_UBATCH") ? atoi(getenv("AE_UBATCH")) : 1024;   // 1024: ~1000 t/s prefill, ~0.25 GiB of expert bank
        // wide verification arena first (swapped out of the members), then the prefill arena the overlay cache reuses
        const int wv = getenv("AE_WIDE_VERIFY") ? atoi(getenv("AE_WIDE_VERIFY")) : 32;
        const char * wr = getenv("AE_WIDE_REPLAY");
        if (wr && strcmp(wr, "mega") == 0) wide_replay_mode = 1;
        else if (wr && strcmp(wr, "batch") == 0) wide_replay_mode = 2;
        else wide_replay_mode = 0;
        if (wv > mk::TMAX) {
            alloc_batch(std::min(wv, 32)); swap_arena(); wide_max = wa.nb;
        }
        if (wide_replay_mode == 0) alloc_wide_rb();
        if (ub > 0) alloc_batch(ub);
    }
    if (const char * dp = getenv("AE_DFLASH2"); dp && *dp) load_draft(dp);   // before the expert bank takes the rest
    place_experts(reserve_gib);
    validate_types();
    fprintf(stderr, "ae: dense %.2f GiB in %.1fs, experts %d in VRAM (%.2f GiB) + %d pinned (%.2f GiB) in %.1fs\n",
            dev_bytes / 1073741824.0, t1 - t0, n_hot, bank_bytes / 1073741824.0, n_cold, cold_bytes / 1073741824.0, now() - t1);
    prof = getenv("AE_PROFILE") != nullptr;
    const char * mode = getenv("AE_MODE");
    // the per-op graph path cannot follow the state ring (multi-token launches); per-phase timing: AE_TRACE, AE_BPROF
    if ((mode && strcmp(mode, "graph") == 0) || prof) throw std::runtime_error("AE_MODE=graph / AE_PROFILE were removed: use AE_TRACE=1 or AE_BPROF=1");
    use_mega = true; use_graph = false;
    init_sere();
    build_mega();
}

// every matrix must have a quant type the megakernel phase it runs in can read (unsupported types used to be skipped silently)
void ae_engine::validate_types() {
    auto in = [](int t, std::initializer_list<int> ok) { for (int o : ok) if (o == t) return true; return false; };
    const auto dense = {(int) k::Q8_0R, (int) k::Q4_K, (int) k::Q5_K, (int) k::Q6_KR, (int) k::IQ4_XS};
    std::string bad;
    auto chk = [&](const char * what, int il, int t, std::initializer_list<int> ok) {
        if (!in(t, ok)) bad += std::string(" ") + what + "@" + std::to_string(il) + "=type" + std::to_string(t);
    };
    for (int il = 0; il < n_layer; ++il) {
        const Layer & l = L[il];
        chk("hc_attn_down_inject", il, l.hc_attn_di.type, dense); chk("hc_ffn_down_inject", il, l.hc_ffn_di.type, dense);
        chk("hc_attn_up", il, l.hc_attn_up.type, dense);
        chk("hc_ffn_up", il, l.hc_ffn_up.type, dense);
        if (l.recr) { for (int i = 0; i < l.qkvz_ba.n; ++i) chk("qkvz_ba", il, l.qkvz_ba.m[i].type, dense); chk("ssm_out", il, l.ssm_out.type, dense); }
        else { for (int i = 0; i < l.wqkv.n; ++i) chk("wqkv", il, l.wqkv.m[i].type, dense); chk("attn_output", il, l.wo.type, dense); }
        chk("router", il, l.router.type, dense);
        chk("ffn_gate_up_exps", il, l.te_gu, {k::Q4_K, k::Q5_K, k::IQ4_XS, k::HQ3});
        chk("ffn_down_exps", il, l.te_d, {k::Q4_K, k::Q5_K, k::IQ4_XS, k::HQ3});
        chk("ffn_gate_shexp", il, l.sh_gate.type, dense);
        if (l.sh_up.type != l.sh_gate.type) bad += " ffn_up_shexp/ffn_gate_shexp types differ@" + std::to_string(il);
        chk("ffn_down_shexp", il, l.sh_down.type, {k::Q8_0R, k::Q5_K, k::Q6_KR, k::Q4_K});
        if (l.ple) chk("ple_kv", il, l.ple_kv.type, dense);
    }
    chk("output_hc_down", -1, head_down.type, dense);
    chk("output_hc_up", -1, head_up.type, dense);
    chk("output", -1, output.type, dense);
    if (!bad.empty()) throw std::runtime_error("quant types the engine cannot run yet:" + bad);
}

// pinned (GTT) host memory past ~14 GiB of the 15.2 GiB limit kills the context with device-lost on the RX 9060 XT
// (docs/research, 2026-12-05): refuse a placement that leaves less than AE_GTT_MARGIN GiB (default 2.5) of GTT free
void ae_engine::gtt_check(size_t pin_bytes) {
    char bus[64] = {};
    if (hipDeviceGetPCIBusId(bus, sizeof bus, 0) != hipSuccess) return;
    for (char * c = bus; *c; ++c) *c = (char) tolower(*c);
    auto rd = [&](const char * f) -> double {
        const std::string p = std::string("/sys/bus/pci/devices/") + bus + "/" + f;
        FILE * fp = fopen(p.c_str(), "r"); if (!fp) return -1; unsigned long long v = 0; if (fscanf(fp, "%llu", &v) != 1) v = 0; fclose(fp); return (double) v;
    };
    const double tot = rd("mem_info_gtt_total"), used = rd("mem_info_gtt_used");
    if (tot <= 0) return;   // not an amdgpu device (or no sysfs): nothing to check
    const double margin = (getenv("AE_GTT_MARGIN") ? atof(getenv("AE_GTT_MARGIN")) : 2.5) * 1073741824.0;
    const double gib = 1073741824.0;
    fprintf(stderr, "ae: GTT %.2f GiB used of %.2f, pinning %.2f GiB of cold experts\n", used / gib, tot / gib, pin_bytes / gib);
    if (used + (double) pin_bytes > tot - margin)
        throw std::runtime_error("the cold experts need " + std::to_string(pin_bytes / gib).substr(0, 5) + " GiB of pinned memory, but only " +
                                 std::to_string((tot - margin - used) / gib).substr(0, 5) + " GiB of GTT is free after the margin: use a smaller quant, "
                                 "a lower --reserve, or lower AE_GTT_MARGIN at your own risk");
}

void ae_engine::place_experts(double reserve_gib) {
    // per expert: gate + up + down slices
    std::vector<const gguf::Tensor *> tg(n_layer), tu(n_layer), td(n_layer);
    size_t per = 0;
    for (int il = 0; il < n_layer; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        tg[il] = &f.need(p + "ffn_gate_exps.weight"); tu[il] = &f.need(p + "ffn_up_exps.weight"); td[il] = &f.need(p + "ffn_down_exps.weight");
        L[il].te_gu = tg[il]->type; L[il].te_d = td[il]->type;
        L[il].rbe_gu = gguf::row_bytes(tg[il]->type, tg[il]->ne[0]); L[il].rbe_d = gguf::row_bytes(td[il]->type, td[il]->ne[0]);
        if (tg[il]->type != tu[il]->type) throw std::runtime_error("gate/up expert types differ");
    }
    auto esz = [&](int il) { return (tg[il]->nbytes + tu[il]->nbytes + td[il]->nbytes) / n_expert; };
    for (int il = 0; il < n_layer; ++il) per = std::max(per, esz(il));

    // score: own usage counts if saved (--learn), the llama.cpp GPU-mode hot map as their tie-break or alone, else expert order
    std::vector<double> score((size_t) n_layer * n_expert, 0.0);
    {
        const char * hot = getenv("AE_HOT_MAP");
        // AE_COUNTS=0: ignore the learned counts (the hot map or expert order decides)
        const bool use_counts = !(getenv("AE_COUNTS") && atoi(getenv("AE_COUNTS")) == 0);
        FILE * fc = use_counts ? fopen(counts_path().c_str(), "rb") : nullptr; bool ok = false, from_counts = false;
        if (fc) {
            int32_t hdr[3];
            if (fread(hdr, 4, 3, fc) == 3 && hdr[0] == 0x41454354 && hdr[1] == n_layer && hdr[2] == n_expert) {
                std::vector<uint32_t> c((size_t) n_layer * n_expert);
                if (fread(c.data(), 4, c.size(), fc) == c.size()) { for (size_t i = 0; i < c.size(); ++i) score[i] = c[i]; ok = from_counts = true; }
            }
            fclose(fc);
        }
        if (hot) {   // the hot map alone, or under learned counts as the tie-break (+0.5: below one routed token)
            const double hw = from_counts ? 0.5 : 1.0;
            FILE * fh = fopen(hot, "rb");
            int32_t hdr[3];
            if (fh && fread(hdr, 4, 3, fh) == 3 && hdr[0] == 0x4d4f4543 && hdr[2] == n_expert) {
                std::vector<int32_t> row(n_expert);
                for (int il = 0; il < std::min<int>(hdr[1], n_layer); ++il)
                    if (fread(row.data(), 4, n_expert, fh) == (size_t) n_expert)
                        for (int e = 0; e < n_expert; ++e) score[(size_t) il * n_expert + e] += row[e] >= 0 ? hw : 0.0;
                ok = true;
            }
            if (fh) fclose(fh);
        }
        fprintf(stderr, "ae: expert ranking from %s\n", !ok ? "nothing (no counts / hot map)" : from_counts ? (counts_path() + (hot ? " (hot map as tie-break)" : "")).c_str() : hot);
    }
    size_t free_b, total_b; HC(hipMemGetInfo(&free_b, &total_b));
    const double scratch = 0.25 * 1073741824.0;  // graph, workspace, fragmentation
    double avail = (double) free_b - reserve_gib * 1073741824.0 - scratch;
    if (const char * mx = getenv("AE_MAX_HOT")) avail = std::min(avail, atof(mx) * per);
    long nh = avail > 0 ? (long) (avail / per) : 0;
    nh = std::min<long>(nh, (long) n_layer * n_expert);

    std::vector<int> order((size_t) n_layer * n_expert);
    std::iota(order.begin(), order.end(), 0);
    // tie-break spreads the bank evenly over layers and experts
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        if (score[a] != score[b]) return score[a] > score[b];
        return (a % n_expert) < (b % n_expert);
    });
    x_on = getenv("AE_CACHE") == nullptr || atoi(getenv("AE_CACHE")) != 0;
    const long spare = (x_on && nh < (long) n_layer * n_expert) ? std::min<long>(nh / 4, getenv("AE_CACHE_SPARE") ? atol(getenv("AE_CACHE_SPARE")) : 128) : 0;
    if (getenv("AE_CACHE_INFLIGHT")) x_inflight = atoi(getenv("AE_CACHE_INFLIGHT"));
    if (getenv("AE_CACHE_DECAY")) x_decay = (float) atof(getenv("AE_CACHE_DECAY"));
    if (getenv("AE_CACHE_HYST")) x_hyst = (float) atof(getenv("AE_CACHE_HYST"));
    if (getenv("AE_PP_STREAM")) ps_min = atoi(getenv("AE_PP_STREAM"));   // smallest streamed prompt batch; 0: read cold experts in place
    std::vector<char> hot((size_t) n_layer * n_expert, 0);
    for (long i = 0; i < nh - spare; ++i) hot[order[i]] = 1;
    n_hot = (int) (nh - spare); n_cold = n_layer * n_expert - n_hot;
    x_vslot.assign((size_t) n_layer * n_expert, -1); x_pslot.assign((size_t) n_layer * n_expert, -1);
    x_score.assign((size_t) n_layer * n_expert, 0.f); x_busy.assign((size_t) n_layer * n_expert, 0);
    for (size_t i = 0; i < score.size(); ++i) x_score[i] = (float) std::min(score[i], 1.0) * 0.5f;   // a small head start for the ranked set
    for (long s = n_hot; s < nh; ++s) x_spare.push_back((int) s);

    // one VRAM bank (in chunks of up to 1 GiB) and one pinned host bank
    const size_t chunk_n = std::max<size_t>(1, (1ull << 30) / per);
    std::vector<uint8_t *> bank;
    for (long i = 0; i < nh; i += chunk_n) {
        const size_t n = std::min<size_t>(chunk_n, nh - i);
        void * p; HC(hipMalloc(&p, n * per)); dev_allocs.push_back(p); bank.push_back((uint8_t *) p); bank_bytes += n * per;
    }
    uint8_t * cold = nullptr, * cold_d = nullptr;
    if (n_cold > 0) gtt_check((size_t) n_cold * per);
    if (n_cold > 0) {
        unsigned fl = hipHostMallocMapped | hipHostMallocPortable;
        if (getenv("AE_COLD_COHERENT") == nullptr) fl |= hipHostMallocNonCoherent;
        HC(hipHostMalloc((void **) &cold, (size_t) n_cold * per, fl)); host_allocs.push_back(cold);
        HC(hipHostGetDevicePointer((void **) &cold_d, cold, 0));
        cold_bytes = (size_t) n_cold * per;
    }
    std::vector<const uint8_t *> gt(n_expert), ut(n_expert), dt(n_expert);
    h_gtab.assign(n_layer, std::vector<const uint8_t *>(n_expert, nullptr));
    h_utab.assign(n_layer, std::vector<const uint8_t *>(n_expert, nullptr));
    h_dtab.assign(n_layer, std::vector<const uint8_t *>(n_expert, nullptr));
    x_layer_sg.assign(n_layer, 0);
    // overlay tier over the idle batch buffers (b_arena): keeps pinned copies valid, zero D2H on eviction
    x_ov_base = b_arena;
    x_ov_on = (getenv("AE_OV_CACHE") == nullptr || atoi(getenv("AE_OV_CACHE")) != 0) && x_ov_base != nullptr && per > 0 && n_cold > 0;
    x_ov_n = x_ov_on ? std::min(n_cold, (int) (b_arena_bytes / per)) : 0;
    x_ovslot.assign((size_t) n_layer * n_expert, -1);
    x_ov_owner.assign(std::max(0, x_ov_n), -1);
    x_ov_busy.assign((size_t) n_layer * n_expert, 0);
    x_ov_free.clear(); x_ov_free_next.clear();
    std::vector<char> in_ov_init((size_t) n_layer * n_expert, 0);
    if (x_ov_n > 0) {
        int placed = 0;
        for (size_t k = 0; k < order.size() && placed < x_ov_n; ++k) {
            const int id = order[k];
            if (!hot[id]) { in_ov_init[id] = 1; ++placed; }
        }
    }
    x_per = per; x_sg = tg[0]->nbytes / n_expert; x_chunk = chunk_n; x_bank = bank; x_cold_h = cold; x_cold_d = cold_d;
    long ih = 0, ic = 0, iov = 0;
    std::vector<uint8_t> stage(per);
    for (int il = 0; il < n_layer; ++il) {
        const size_t sg = tg[il]->nbytes / n_expert, sd = td[il]->nbytes / n_expert;
        x_layer_sg[il] = sg;
        for (int e = 0; e < n_expert; ++e) {
            const int id = il * n_expert + e;
            uint8_t * dst_d;
            const bool is_hot = hot[id];
            if (is_hot) {
                x_vslot[id] = (int) ih;
                dst_d = bank[ih / chunk_n] + (ih % chunk_n) * per; ++ih;
                memcpy(stage.data(), tg[il]->data + e * sg, sg); memcpy(stage.data() + sg, tu[il]->data + e * sg, sg);
                memcpy(stage.data() + 2 * sg, td[il]->data + e * sd, sd);
                HC(hipMemcpy(dst_d, stage.data(), 2 * sg + sd, hipMemcpyHostToDevice));
            } else {
                x_pslot[id] = (int) ic;
                uint8_t * dst_h = cold + ic * per;
                uint8_t * cold_ptr = cold_d + ic * per;
                ++ic;
                memcpy(dst_h, tg[il]->data + e * sg, sg); memcpy(dst_h + sg, tu[il]->data + e * sg, sg);
                memcpy(dst_h + 2 * sg, td[il]->data + e * sd, sd);
                if (in_ov_init[id] && iov < x_ov_n) {
                    const int s = (int) iov++;
                    dst_d = b_arena + (size_t) s * per;
                    HC(hipMemcpy(dst_d, dst_h, 2 * sg + sd, hipMemcpyHostToDevice));
                    x_ovslot[id] = s; x_ov_owner[s] = id;
                } else {
                    dst_d = cold_ptr;
                }
            }
            gt[e] = dst_d; ut[e] = dst_d + sg; dt[e] = dst_d + 2 * sg;
        }
        h_gtab[il] = gt; h_utab[il] = ut; h_dtab[il] = dt;
        L[il].gtab = (const uint8_t **) dupload(gt.data(), n_expert * sizeof(void *));
        L[il].utab = (const uint8_t **) dupload(ut.data(), n_expert * sizeof(void *));
        L[il].dtab = (const uint8_t **) dupload(dt.data(), n_expert * sizeof(void *));
    }
    for (int s = (int) iov; s < x_ov_n; ++s) x_ov_free.push_back(s);
    if (x_ov_n > 0) fprintf(stderr, "ae: overlay cache %ld/%d experts in %.2f GiB idle batch buffers (AE_OV_CACHE=0 disables)\n",
                            iov, x_ov_n, b_arena_bytes / 1073741824.0);
    if (x_on || x_ov_n > 0) { HC(hipStreamCreateWithFlags(&x_cs, hipStreamNonBlocking)); }
}

// revert every overlay slot back to its pinned host copy so batch() can overwrite b_arena safely
void ae_engine::ov_revert() {
    if (!x_ov_on && in->n_upd == 0) return;
    if (x_cs) HC(hipStreamSynchronize(x_cs));
    for (auto & p : x_ov_pend) { x_ov_busy[p.id] = 0; x_events.push_back(p.ev); }
    x_ov_pend.clear();
    std::vector<char> dirty(n_layer, 0);
    for (int i = 0; i < in->n_upd; ++i) dirty[in->upd[i].layer] = 1;
    in->n_upd = 0;
    if (x_ov_on && x_ov_n > 0) {
        for (size_t id = 0; id < x_ovslot.size(); ++id) {
            if (x_ovslot[id] < 0) continue;
            const int il = (int) (id / n_expert), ex = (int) (id % n_expert);
            const size_t sg = x_layer_sg[il];
            const uint8_t * base = x_cold_d + (size_t) x_pslot[id] * x_per;
            h_gtab[il][ex] = base; h_utab[il][ex] = base + sg; h_dtab[il][ex] = base + 2 * sg;
            x_ovslot[id] = -1;
            dirty[il] = 1;
        }
        std::fill(x_ov_owner.begin(), x_ov_owner.end(), -1);
        x_ov_free.clear(); x_ov_free_next.clear();
        for (int s = 0; s < x_ov_n; ++s) x_ov_free.push_back(s);
    }
    bool any = false;
    for (int il = 0; il < n_layer; ++il) {
        if (!dirty[il]) continue;
        any = true;
        HC(hipMemcpyAsync((void *) L[il].gtab, h_gtab[il].data(), n_expert * sizeof(void *), hipMemcpyHostToDevice, st));
        HC(hipMemcpyAsync((void *) L[il].utab, h_utab[il].data(), n_expert * sizeof(void *), hipMemcpyHostToDevice, st));
        HC(hipMemcpyAsync((void *) L[il].dtab, h_dtab[il].data(), n_expert * sizeof(void *), hipMemcpyHostToDevice, st));
    }
    if (any) HC(hipStreamSynchronize(st));
}

// start async H2D refill of free overlay slots with the highest-scoring cold experts
void ae_engine::ov_kick(int budget) {
    if (!x_ov_on || x_ov_n <= 0 || !x_cs || x_ov_free.empty() || budget <= 0) return;
    const int lim = std::min({budget, (int) x_ov_free.size(), std::max(0, 64 - (int) x_ov_pend.size())});
    if (lim <= 0) return;
    std::vector<std::pair<float, int>> top; top.reserve(lim + 1);
    for (size_t id = 0; id < x_vslot.size(); ++id) {
        if (x_vslot[id] >= 0 || x_ovslot[id] >= 0 || x_pslot[id] < 0 || x_busy[id] || x_ov_busy[id]) continue;
        const float sc = x_score[id];
        if ((int) top.size() < lim) {
            top.push_back({sc, (int) id});
            if ((int) top.size() == lim) std::make_heap(top.begin(), top.end(), std::greater<>());
        } else if (sc > top.front().first) {
            std::pop_heap(top.begin(), top.end(), std::greater<>());
            top.back() = {sc, (int) id};
            std::push_heap(top.begin(), top.end(), std::greater<>());
        }
    }
    std::sort(top.begin(), top.end(), std::greater<>());
    for (auto & [sc, id] : top) {
        if (x_ov_free.empty() || x_ov_pend.size() >= 64) break;
        const int slot = x_ov_free.back(); x_ov_free.pop_back();
        if (x_events.empty()) { hipEvent_t ev; HC(hipEventCreateWithFlags(&ev, hipEventDisableTiming)); x_events.push_back(ev); }
        hipEvent_t ev = x_events.back(); x_events.pop_back();
        x_ov_busy[id] = 1;
        HC(hipMemcpyAsync(x_ov_ptr(slot), x_cold_h + (size_t) x_pslot[id] * x_per, x_per, hipMemcpyHostToDevice, x_cs));
        HC(hipEventRecord(ev, x_cs));
        x_ov_pend.push_back(OvPend{id, slot, ev});
    }
}

// start of a streamed prompt batch: the ring holds b_emb and the tail of b_ple (idle once the inputs are consumed; the first ncap rows of b_ple
// collect the DFlash2 features) and b_plekv (idle after the PLE layer), in the order they become free
void ae_engine::pg_begin(int n) {
    std::lock_guard<std::mutex> g(pg_mu);
    if (pg_ev.empty()) { pg_ev.resize(n_layer); for (auto & e : pg_ev) HC(hipEventCreateWithFlags(&e, hipEventDisableTiming)); }
    pg_n = n; pg_rec = pg_hit = 0;
}
void ae_engine::pg_layer(int il) {
    std::lock_guard<std::mutex> g(pg_mu);
    HC(hipEventRecord(pg_ev[il], st)); pg_rec = il + 1;
}
void ae_engine::pg_end() {
    std::lock_guard<std::mutex> g(pg_mu);
    pg_done += pg_n; pg_n = pg_rec = pg_hit = 0;
}
// prompt tokens batch() has processed since the load; the running batch counts by the share of its layers the GPU has finished
double ae_engine::progress() {
    std::lock_guard<std::mutex> g(pg_mu);
    while (pg_hit < pg_rec && hipEventQuery(pg_ev[pg_hit]) == hipSuccess) ++pg_hit;
    return pg_done + (double) pg_n * pg_hit / n_layer;
}

void ae_engine::ps_begin(int ncap) {
    if (ps_go.empty()) {
        ps_go.resize(n_layer); ps_ready.resize(n_layer);
        for (auto & e : ps_go) HC(hipEventCreateWithFlags(&e, hipEventDisableTiming));
        for (auto & e : ps_ready) HC(hipEventCreateWithFlags(&e, hipEventDisableTiming));
        const size_t nt = (size_t) n_layer * 3 * n_expert;
        HC(hipHostMalloc((void **) &ps_tab_h, nt * sizeof(void *), 0)); host_allocs.push_back(ps_tab_h);
        ps_tab_d = dalloc<const uint8_t *>(nt);
    }
    ps_ring.clear(); ps_head = 0; ps_next = 0; ps_rec = -1;
    auto area = [&](float * p, size_t skip, size_t cnt, int rel) {
        uint8_t * b = (uint8_t *) p + (skip * sizeof(float) + 255) / 256 * 256, * end = (uint8_t *) (p + cnt);
        for (; b + x_per <= end; b += x_per) ps_ring.push_back({b, rel});
    };
    area(b_emb, 0, (size_t) nb * n_embd, 0);
    area(b_ple, (size_t) ncap * n_embd, (size_t) nb * ple_heads * ple_dim, 0);
    area(b_plekv, 0, (size_t) nb * (hc * n_embd + n_embd), ple_layer);
}

// stage layers in order as far as their slots are free by the last recorded ps_go event, which the copies wait for; layer `must` is next to
// run: stage what fits and leave the rest in RAM. The compute stream waits for ps_ready[il] before it reads layer il's experts.
void ae_engine::ps_pump(int must) {
    const uint8_t * lo = x_cold_d, * hi = x_cold_d + (size_t) n_cold * x_per;
    for (; ps_next < n_layer; ++ps_next) {
        const int il = ps_next;
        std::vector<int> cold;
        for (int e = 0; e < n_expert; ++e) if (h_gtab[il][e] >= lo && h_gtab[il][e] < hi) cold.push_back(e);
        size_t room = 0;
        while (room < std::min(cold.size(), ps_ring.size()) && ps_ring[(ps_head + room) % ps_ring.size()].rel <= ps_rec) ++room;
        if (room < std::min(cold.size(), ps_ring.size()) && il != must && il != 0) return;
        if (room < cold.size()) {   // the most used ones first
            std::stable_sort(cold.begin(), cold.end(), [&](int a, int b) { return x_score[il * n_expert + a] > x_score[il * n_expert + b]; });
            cold.resize(room);
        }
        std::sort(cold.begin(), cold.end(), [&](int a, int b) { return h_gtab[il][a] < h_gtab[il][b]; });
        const uint8_t ** tab = ps_tab_h + (size_t) il * 3 * n_expert;
        std::copy(h_gtab[il].begin(), h_gtab[il].end(), tab);
        std::copy(h_utab[il].begin(), h_utab[il].end(), tab + n_expert);
        std::copy(h_dtab[il].begin(), h_dtab[il].end(), tab + 2 * n_expert);
        if (!cold.empty()) HC(hipStreamWaitEvent(x_cs, ps_go[ps_rec], 0));
        for (size_t i = 0; i < cold.size();) {   // one copy per run of experts that are neighbours on both sides
            uint8_t * dst = ps_ring[(ps_head + i) % ps_ring.size()].p; const uint8_t * src = h_gtab[il][cold[i]];
            size_t m = 0;
            for (; i + m < cold.size(); ++m) {
                PsSlot & s = ps_ring[(ps_head + i + m) % ps_ring.size()]; const int e = cold[i + m];
                if (s.p != dst + m * x_per || h_gtab[il][e] != src + m * x_per) break;
                s.rel = il + 1; tab[e] = s.p; tab[n_expert + e] = s.p + x_layer_sg[il]; tab[2 * n_expert + e] = s.p + 2 * x_layer_sg[il];
            }
            HC(hipMemcpyAsync(dst, x_cold_h + (src - x_cold_d), m * x_per, hipMemcpyHostToDevice, x_cs));
            i += m;
        }
        ps_head += cold.size(); ps_n += (long) cold.size();
        HC(hipMemcpyAsync(ps_tab_d + (size_t) il * 3 * n_expert, tab, 3 * n_expert * sizeof(void *), hipMemcpyHostToDevice, x_cs));
        HC(hipEventRecord(ps_ready[il], x_cs));
    }
}

void ae_engine::flush_cache_step() {
    if (pending_cache_nt <= 0) return;
    const int nt = pending_cache_nt; pending_cache_nt = 0;
    const double t0 = now();
    cache_step(nt);
    if (sere_cold && d_sere_vram) sync_sere_vram();
    st_t[3] += now() - t0;
}

// between steps: score the experts the step routed to, finish/start moves between the pinned, overlay and VRAM slots
void ae_engine::cache_step(int nt) {
    ++x_steps;
    in->n_upd = 0;
    for (auto & s : x_score) s *= x_decay;
    std::vector<int> cold_used;
    if (nt >= 1 && nt <= 8) {
        for (int il = 0; il < n_layer; ++il) {
            int u[8 * mk::MAXK]; int nu = 0;
            for (int tt = 0; tt < nt; ++tt)
                for (int j = 0; j < n_used; ++j) {
                    const int e = in->ids[tt][il * mk::MAXK + j]; bool seen = false;
                    for (int q = 0; q < nu; ++q) seen = seen || u[q] == e;
                    if (!seen) u[nu++] = e;
                }
            x_uni[nt - 1] += nu;
        }
        x_unin[nt - 1] += n_layer;
    }
    for (int tt = 0; tt < nt; ++tt)
    for (int il = 0; il < n_layer; ++il)
        for (int j = 0; j < n_used; ++j) {
            const int id = il * n_expert + in->ids[tt][il * mk::MAXK + j];
            x_score[id] += 1.0f;
            const bool hit = x_vslot[id] >= 0 || x_ovslot[id] >= 0;
            if (hit) ++x_hits; else { ++x_miss; cold_used.push_back(id); }
            if (tt == 0 && j == 0) lay_miss[il] = 0;
            if (!hit) ++lay_miss[il];
        }
    if (!x_on && x_ov_n <= 0) return;
    // slots freed by the moves applied in the last step can be reused now
    for (int s : x_spare_next) x_spare.push_back(s);
    x_spare_next.clear();
    for (int s : x_ov_free_next) x_ov_free.push_back(s);
    x_ov_free_next.clear();
    // 1. Drain completed overlay H2D copies (zero D2H needed)
    std::vector<int> just_ov;
    for (size_t i = 0; i < x_ov_pend.size();) {
        if (in->n_upd >= 240) break;
        OvPend & p = x_ov_pend[i];
        if (hipEventQuery(p.ev) != hipSuccess) { ++i; continue; }
        x_upd(p.id, x_ov_ptr(p.slot));
        x_ovslot[p.id] = p.slot; x_ov_owner[p.slot] = p.id; x_ov_busy[p.id] = 0;
        just_ov.push_back(p.slot);
        ++x_prom;
        x_events.push_back(p.ev); x_ov_pend.erase(x_ov_pend.begin() + i);
    }
    // 2. Single scan to gather up to 64 lowest-scoring non-busy main-bank victims (avoids O(N^2) scans)
    int need_v = 0;
    for (auto & p : x_pend) if (p.stage == 0) ++need_v;
    std::vector<int> victims;
    float min_hot = 1e30f;
    if (x_on) {
        const int cap = std::max(1, need_v);
        std::vector<std::pair<float, int>> vh; vh.reserve(cap + 1);
        for (size_t id = 0; id < x_vslot.size(); ++id) {
            if (x_vslot[id] < 0) continue;
            const float sc = x_score[id];
            if (sc < min_hot) min_hot = sc;
            if (!x_busy[id]) {
                if ((int) vh.size() < cap) {
                    vh.push_back({sc, (int) id});
                    if ((int) vh.size() == cap) std::make_heap(vh.begin(), vh.end());
                } else if (sc < vh.front().first) {
                    std::pop_heap(vh.begin(), vh.end());
                    vh.back() = {sc, (int) id};
                    std::push_heap(vh.begin(), vh.end());
                }
            }
        }
        std::sort(vh.begin(), vh.end());
        victims.reserve(vh.size());
        for (auto & [sc, id] : vh) victims.push_back(id);
    }
    size_t vi = 0;
    for (size_t i = 0; i < x_pend.size();) {
        Pend & p = x_pend[i];
        if (in->n_upd >= 240) break;   // leave room in the 256-entry update buffer
        if (hipEventQuery(p.ev) != hipSuccess) { ++i; continue; }
        if (p.stage == 0) {                       // copy into VRAM done: switch the expert, send a victim to its pinned slot
            x_upd(p.id, x_vptr(p.vs)); x_vslot[p.id] = p.vs;
            p.ps = x_pslot[p.id]; x_pslot[p.id] = -1;
            int vic = -1;
            while (vi < victims.size()) {
                const int cand = victims[vi++];
                if (cand != p.id && !x_busy[cand] && x_vslot[cand] >= 0) { vic = cand; break; }
            }
            p.victim = vic;
            if (p.victim < 0) { x_busy[p.id] = 0; x_events.push_back(p.ev); x_pend.erase(x_pend.begin() + i); continue; }
            x_busy[p.victim] = 1;
            HC(hipMemcpyAsync(x_cold_h + (size_t) p.ps * x_per, x_vptr(x_vslot[p.victim]), x_per, hipMemcpyDeviceToHost, x_cs));
            HC(hipEventRecord(p.ev, x_cs));
            p.stage = 1; ++x_prom; ++i;
        } else {                                  // victim saved: point it at the pinned copy, free its VRAM slot after this step
            x_upd(p.victim, x_cold_d + (size_t) p.ps * x_per);
            x_spare_next.push_back(x_vslot[p.victim]);
            x_vslot[p.victim] = -1; x_pslot[p.victim] = p.ps;
            x_busy[p.id] = 0; x_busy[p.victim] = 0;
            x_events.push_back(p.ev); x_pend.erase(x_pend.begin() + i);
        }
    }
    if (!cold_used.empty()) {
        std::sort(cold_used.begin(), cold_used.end(), [&](int a, int b) { return x_score[a] > x_score[b]; });
        cold_used.erase(std::unique(cold_used.begin(), cold_used.end()), cold_used.end());
        // 3. Evict cold overlay experts if a missed expert beats them (zero D2H!)
        // Never evict a slot promoted in step 1 of this same call (avoids duplicate in->upd races in phase 0).
        if (x_ov_on && x_ov_n > 0) {
            std::vector<char> skip_slot(x_ov_n, 0);
            for (int s : just_ov) skip_slot[s] = 1;
            std::vector<std::pair<float, int>> ov_vic;
            ov_vic.reserve(x_ov_n);
            for (int s = 0; s < x_ov_n; ++s) {
                if (skip_slot[s]) continue;
                const int owner = x_ov_owner[s];
                if (owner >= 0 && !x_ov_busy[owner] && !x_busy[owner]) ov_vic.push_back({x_score[owner], s});
            }
            std::sort(ov_vic.begin(), ov_vic.end());
            size_t oi = 0;
            for (int id : cold_used) {
                if (x_busy[id] || x_ov_busy[id] || x_pslot[id] < 0 || x_ovslot[id] >= 0 || x_vslot[id] >= 0) continue;
                if (!x_ov_free.empty() && x_ov_pend.size() < 64) {
                    const int slot = x_ov_free.back(); x_ov_free.pop_back();
                    if (x_events.empty()) { hipEvent_t ev; HC(hipEventCreateWithFlags(&ev, hipEventDisableTiming)); x_events.push_back(ev); }
                    hipEvent_t ev = x_events.back(); x_events.pop_back();
                    x_ov_busy[id] = 1;
                    HC(hipMemcpyAsync(x_ov_ptr(slot), x_cold_h + (size_t) x_pslot[id] * x_per, x_per, hipMemcpyHostToDevice, x_cs));
                    HC(hipEventRecord(ev, x_cs));
                    x_ov_pend.push_back(OvPend{id, slot, ev});
                } else if (oi < ov_vic.size() && in->n_upd < 240 && x_score[id] > ov_vic[oi].first * (1.0f + x_hyst)) {
                    const int slot = ov_vic[oi++].second;
                    const int vic = x_ov_owner[slot];
                    x_upd(vic, x_cold_d + (size_t) x_pslot[vic] * x_per);
                    x_ovslot[vic] = -1; x_ov_owner[slot] = -1;
                    x_ov_free_next.push_back(slot);
                }
            }
        }
        // 4. Main-bank promotions for remaining cold misses
        if (x_on) {
            for (int id : cold_used) {
                if ((int) x_pend.size() >= x_inflight || x_spare.empty()) break;
                if (x_score[id] <= min_hot * (1.0f + x_hyst)) break;
                if (x_busy[id] || x_ov_busy[id] || x_pslot[id] < 0 || x_ovslot[id] >= 0) continue;
                Pend p{}; p.id = id; x_busy[id] = 1; p.vs = x_spare.back(); x_spare.pop_back(); p.stage = 0;
                if (x_events.empty()) { hipEvent_t ev; HC(hipEventCreateWithFlags(&ev, hipEventDisableTiming)); x_events.push_back(ev); }
                p.ev = x_events.back(); x_events.pop_back();
                HC(hipMemcpyAsync(x_vptr(p.vs), x_cold_h + (size_t) x_pslot[id] * x_per, x_per, hipMemcpyHostToDevice, x_cs));
                HC(hipEventRecord(p.ev, x_cs));
                x_pend.push_back(p);
            }
        }
    }
    // 5. Post-batch refill of any remaining free overlay slots
    if (x_ov_on && !x_ov_free.empty()) ov_kick(64);
}

static mk::MatD md(const Mat & m) { return mk::MatD{m.d, m.type, m.K, m.rows, (unsigned) m.rb}; }
static mk::MatS mds(const MatG & g) { mk::MatS s{}; s.n = g.n; for (int i = 0; i < g.n; ++i) s.m[i] = md(g.m[i]); return s; }

void ae_engine::sync_sere_vram() {
    if (!d_sere_vram) return;
    const size_t N = (size_t) n_layer * n_expert;
    if (h_sere_vram.size() != N) h_sere_vram.resize(N);
    for (size_t id = 0; id < N; ++id) h_sere_vram[id] = (x_vslot[id] >= 0 || x_ovslot[id] >= 0) ? 1u : 0u;
    HC(hipMemcpyAsync(d_sere_vram, h_sere_vram.data(), N, hipMemcpyHostToDevice, st));
}

void ae_engine::init_sere() {
    sere_cold = getenv("AE_SERE_COLD") ? atoi(getenv("AE_SERE_COLD")) : 0;
    moe_budget = getenv("AE_MOE_BUDGET") ? atoi(getenv("AE_MOE_BUDGET")) : 0;
    if (moe_budget > 0) moe_budget = std::max(moe_budget, n_used);   // the first token keeps all its experts
    if (!sere_cold && moe_budget <= 0) return;
    if (n_expert != 256) { fprintf(stderr, "ae: SERE requires n_expert == 256 (got %d); disabled\n", n_expert); sere_cold = 0; moe_budget = 0; return; }
    const double t0 = now();
    const size_t sim_bytes = (size_t) n_layer * 256 * 8;
    std::vector<uint8_t> sim(sim_bytes, 0);
    const char * home = getenv("HOME");
    const std::string dir = std::string(home ? home : ".") + "/.cache/ampere";
    const std::string cpath = dir + "/" + model_stem(model_path) + "-sere-v1.bin";
    bool loaded = false;
    if (FILE * fp = fopen(cpath.c_str(), "rb")) {
        uint32_t hdr[4] = {};
        if (fread(hdr, 4, 4, fp) == 4 && hdr[0] == 0x53455245u && hdr[1] == 1u && hdr[2] == (uint32_t) n_layer && hdr[3] == 256u) {
            if (fread(sim.data(), 1, sim_bytes, fp) == sim_bytes) loaded = true;
        }
        fclose(fp);
    }
    double avg_cos1 = 0.0, avg_cos4 = 0.0;
    if (!loaded) {
        constexpr int S = 16, M = 32, D = S * M;
        std::vector<float> probes((size_t) S * n_embd);
        uint64_t rng = 0x9e3779b97f4a7c15ull;
        for (size_t i = 0; i < probes.size(); ++i) {
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            probes[i] = ((rng * 0x2545F4914F6CDD1Dull) >> 63) ? 1.0f : -1.0f;
        }
        if (L[0].te_gu == k::HQ3) {
            for (int p = 0; p < S; ++p) hq::wht32_row(probes.data() + (size_t) p * n_embd, n_embd);
        }
        float * probes_d = nullptr, * out_d = nullptr;
        HC(hipMalloc(&probes_d, probes.size() * 4));
        HC(hipMalloc(&out_d, (size_t) 256 * D * 4));
        HC(hipMemcpy(probes_d, probes.data(), probes.size() * 4, hipMemcpyHostToDevice));
        std::vector<float> F((size_t) 256 * D);
        for (int il = 0; il < n_layer; ++il) {
            bk::sere_sketch(st, L[il].te_gu, L[il].te_d, L[il].gtab, L[il].utab, L[il].dtab,
                            L[il].rbe_gu, L[il].rbe_d, n_embd, n_ff_exp, n_expert, probes_d, out_d);
            HC(hipMemcpyAsync(F.data(), out_d, F.size() * 4, hipMemcpyDeviceToHost, st));
            HC(hipStreamSynchronize(st));
            for (int e = 0; e < 256; ++e) {
                float * v = F.data() + (size_t) e * D;
                double ss = 0.0;
                for (int d = 0; d < D; ++d) ss += (double) v[d] * v[d];
                const float inv = ss > 1e-12 ? (float) (1.0 / sqrt(ss)) : 0.f;
                for (int d = 0; d < D; ++d) v[d] *= inv;
            }
            for (int e = 0; e < 256; ++e) {
                const float * ve = F.data() + (size_t) e * D;
                std::pair<float, int> best[8];
                for (int j = 0; j < 8; ++j) best[j] = {-2.f, (e + 1 + j) & 255};
                for (int f = 0; f < 256; ++f) {
                    if (f == e) continue;
                    const float * vf = F.data() + (size_t) f * D;
                    float dot = 0.f;
                    for (int d = 0; d < D; ++d) dot += ve[d] * vf[d];
                    if (dot > best[7].first) {
                        best[7] = {dot, f};
                        for (int j = 7; j > 0 && best[j].first > best[j - 1].first; --j) std::swap(best[j], best[j - 1]);
                    }
                }
                for (int j = 0; j < 8; ++j) sim[((size_t) il * 256 + e) * 8 + j] = (uint8_t) best[j].second;
                avg_cos1 += best[0].first; avg_cos4 += best[3].first;
            }
        }
        HC(hipFree(probes_d)); HC(hipFree(out_d));
        avg_cos1 /= (n_layer * 256.0); avg_cos4 /= (n_layer * 256.0);
        mkdir(dir.c_str(), 0755);
        if (FILE * fp = fopen(cpath.c_str(), "wb")) {
            uint32_t hdr[4] = {0x53455245u, 1u, (uint32_t) n_layer, 256u};
            fwrite(hdr, 4, 4, fp); fwrite(sim.data(), 1, sim_bytes, fp); fclose(fp);
        }
    }
    d_sere_sim = (uint8_t *) dupload(sim.data(), sim_bytes);
    d_sere_vram = dalloc<uint8_t>((size_t) n_layer * n_expert);
    sync_sere_vram();
    HC(hipStreamSynchronize(st));
    if (loaded) fprintf(stderr, "ae: SERE loaded from cache (cold=%d, budget=%d)\n", sere_cold, moe_budget);
    else fprintf(stderr, "ae: SERE built in %.2fs (top1 cos=%.3f, top4 cos=%.3f, cold=%d, budget=%d)\n",
                 now() - t0, avg_cos1, avg_cos4, sere_cold, moe_budget);
}

void ae_engine::build_mega() {
    std::vector<mk::LayerD> ld(n_layer);
    for (int il = 0; il < n_layer; ++il) {
        const Layer & l = L[il]; mk::LayerD & d = ld[il];
        d = mk::LayerD{};
        d.recr = l.recr; d.ple = l.ple;
        d.hc_attn_norm = l.hc_attn_norm; d.hc_ffn_norm = l.hc_ffn_norm;
        d.hc_attn_di = md(l.hc_attn_di); d.hc_attn_up = md(l.hc_attn_up); d.hc_ffn_di = md(l.hc_ffn_di); d.hc_ffn_up = md(l.hc_ffn_up);
        d.qkvz_ba = mds(l.qkvz_ba); d.ssm_out = md(l.ssm_out);
        d.conv_w = l.conv_w; d.dt = l.dt; d.ssm_a = l.ssm_a; d.ssm_norm = l.ssm_norm; d.conv_state = l.conv_state; d.state = l.state;
        d.wqkv = mds(l.wqkv); d.wo = md(l.wo); d.q_norm = l.q_norm; d.k_norm = l.k_norm; d.kc = l.kc; d.vc = l.vc;
        d.idx_qk = md(l.idx_qk); d.idx_qn = l.idx_qn; d.idx_kn = l.idx_kn; d.idx_kp = l.idx_kp; d.idx_kraw = l.idx_kraw;
        d.router = md(l.router); d.sh_gate = md(l.sh_gate); d.sh_up = md(l.sh_up); d.sh_down = md(l.sh_down);
        d.te_gu = l.te_gu; d.te_d = l.te_d; d.rbe_gu = (unsigned) l.rbe_gu; d.rbe_d = (unsigned) l.rbe_d;
        d.e_sg = (unsigned) (f.need("blk." + std::to_string(il) + ".ffn_gate_exps.weight").nbytes / n_expert);
        d.gtab = l.gtab; d.utab = l.utab; d.dtab = l.dtab;
        d.ple_kv = md(l.ple_kv); d.ple_nk = l.ple_nk; d.ple_nq = l.ple_nq; d.ple_nc = l.ple_nc; d.ple_cw = l.ple_cw; d.ple_hist = l.ple_hist;
        const int ri = il < (int) rb_recr_idx.size() ? rb_recr_idx[il] : -1;
        const int nch = 2 * ssm_nk * ssm_dk + ssm_nv * ssm_dk;
        d.rb_gdn_x = (ri >= 0 && rb_gdn_x) ? rb_gdn_x + (size_t) ri * rb_cap * nch : nullptr;
        d.rb_gdn_ba = (ri >= 0 && rb_gdn_ba) ? rb_gdn_ba + (size_t) ri * rb_cap * (2 * ssm_nv) : nullptr;
        d.cap = -1;
        for (size_t k = 0; k < df_taps.size(); ++k) if (df_taps[k] == il) d.cap = (int) k;
    }
    Ld_slots.resize(n_slots);
    for (int s = 0; s < n_slots; ++s) {
        for (int il = 0; il < n_layer; ++il) {
            if (!L[il].recr) {
                ld[il].kc = slots[s].kc[il]; ld[il].vc = slots[s].vc[il];
                ld[il].idx_kp = slots[s].idx_kp[il]; ld[il].idx_kraw = slots[s].idx_kraw[il];
            }
        }
        Ld_slots[s] = (mk::LayerD *) dupload(ld.data(), ld.size() * sizeof(mk::LayerD));
    }
    Ld = Ld_slots[0];
    res1 = dalloc<float>(hc * n_embd); ple_kv = dalloc<float>(hc * n_embd + n_embd);
    moe_w = dalloc<float>(n_used + 1); moe_ids = dalloc<int>(n_used);
    amax = dalloc<unsigned long long>(1); bar = dalloc<unsigned>(1);
    mk::Glob & g = mg;
    g.n_layer = n_layer; g.n_expert = n_expert; g.n_used = n_used; g.n_head = n_head; g.n_kv = n_kv; g.n_rot = n_rot;
    g.nk = ssm_nk; g.nv = ssm_nv; g.n_vocab = n_vocab; g.attn_splits = attn_splits; g.ple_kern = ple_kern; g.ple_dil = ple_ngram;
    g.eps = eps; g.rope_base = rope_base; g.L = Ld; g.kv_k = kv_k; g.kv_v = kv_v;
    g.head_down = md(head_down); g.head_up = md(head_up); g.output = md(output); g.head_norm = hc_head_norm;
    {   // per-token scratch arena: token t's buffers at + t * tsb
        size_t off = 0;
        std::vector<std::pair<void **, size_t>> lay;
        auto F = [&](float *& p, size_t n) { lay.push_back({(void **) &p, n * 4}); };
        F(g.res0, hc * n_embd); F(g.res1, hc * n_embd); F(g.xn, hc * n_embd); F(g.li_a, hc_lo + hc); F(g.li_f, hc_lo + hc); F(g.li_s, 256);
        F(g.xm, n_embd); F(g.big, 16384); F(g.gdn_o, ssm_nv * ssm_dk); F(g.blk_out, n_embd); F(g.qbuf, n_head * head_dim);
        F(g.part, (size_t) n_head * attn_splits * (head_dim + 4)); F(g.logits_r, n_expert + 1); F(g.h, (n_used + 1) * 2 * n_ff_exp);
        F(g.ffn_out, n_embd); F(g.logits, n_vocab); F(g.ple_kv, hc * n_embd + n_embd); F(g.moe_w, n_used + 1); F(g.ple_in, n_embd);
        F(g.idx_buf, (mk::QSA_H + 1) * mk::QSA_D);
        lay.push_back({(void **) &g.moe_ids, sizeof(int) * n_used}); lay.push_back({(void **) &g.attn_cnt, sizeof(int) * 64});
        lay.push_back({(void **) &g.amax, 8});
        std::vector<size_t> offs;
        for (auto & e : lay) { offs.push_back(off); off += (e.second + 255) / 256 * 256; }
        g.tsb = off;
        uint8_t * arena = dalloc<uint8_t>(off * mk::WMAX);
        HC(hipMemset(arena, 0, off * mk::WMAX));
        for (size_t i = 0; i < lay.size(); ++i) *lay[i].first = arena + offs[i];
        if (getenv("AE_DEBUG")) fprintf(stderr, "ae: token arena %p, %zu bytes/token x %d\n", (void *) arena, off, mk::WMAX);
        logits = g.logits; lsel = logits;   // token 0's logits are the ones sampling reads after a step
    }
    g.exp_sg = (unsigned) x_sg;
    g.counts = counts; g.bar = bar; g.in = in_d;
    g.feat = df_on ? dg.feat : nullptr;
    g.tree_feat = df_on ? dalloc<float>((size_t) mk::WMAX * mk::df::NTAP * n_embd) : nullptr;
    g.rb_ple_xn = rb_ple_xn;
    g.save_rb = 0;
    g.sere_sim = d_sere_sim;
    g.sere_vram = d_sere_vram;
    g.sere_cold = sere_cold;
    g.moe_budget = moe_budget;
    g.n_norm = n_norm;
    g.qsa_on = qsa_on ? 1 : 0;
    g.idx_scores = qsa_scores;
    g.idx_hist = qsa_hist;
    g.idx_sel = qsa_sel;
    g.idx_nsel = qsa_nsel;
    {   // hc_down runs split-K over 8 slices of 1024 values: rows of 256-value blocks that stand alone (not Q6_KR)
        auto hcd_ok = [&](const mk::MatD & m) { return m.K == hc * n_embd && m.rows >= 256 && m.rows <= mk::HC_MAXR && m.type != k::Q6_KR; };
        bool ok = hcd_ok(g.head_down);
        for (int il = 0; il < n_layer; ++il) ok = ok && hcd_ok(ld[il].hc_attn_di) && hcd_ok(ld[il].hc_ffn_di);
        if (!ok) throw std::runtime_error("hc_down matrices: unsupported shape or type for the split-K mixer");
        g.hcp = dalloc<float>((size_t) 8 * mk::HC_MAXR * mk::TMAX); g.hcss = dalloc<float>((size_t) 8 * mk::TMAX);
        HC(hipMemset(g.hcp, 0, (size_t) 8 * mk::HC_MAXR * mk::TMAX * 4)); HC(hipMemset(g.hcss, 0, (size_t) 8 * mk::TMAX * 4));
        g.hcp8 = dalloc<float>((size_t) 8 * mk::HC_MAXR * mk::WMAX); g.hcss8 = dalloc<float>((size_t) 8 * mk::WMAX);
        HC(hipMemset(g.hcp8, 0, (size_t) 8 * mk::HC_MAXR * mk::WMAX * 4)); HC(hipMemset(g.hcss8, 0, (size_t) 8 * mk::WMAX * 4));
    }
    g.deadline = (unsigned long long) (getenv("AE_DEADLINE_MS") ? atof(getenv("AE_DEADLINE_MS")) : 2000.0) * 100000ull;   // 100 MHz clock
    hipDeviceProp_t pr; HC(hipGetDeviceProperties(&pr, 0));
    const int per_cu = mk::max_blocks_per_cu();
    const int per_cu8 = mk::max_decode8_blocks_per_cu();
    // leave room for the desktop's own waves: a block that cannot become resident would stall every grid barrier
    // measured on the RX 9060 XT (16 WGPs, 4 fit): 32 -> 84, 40 -> 86.5, 48 -> 84.5 t/s; 56+ were not all co-resident with the desktop
    int want = getenv("AE_BLOCKS") ? atoi(getenv("AE_BLOCKS")) : pr.multiProcessorCount * std::clamp(2 * per_cu - 3, 2, 5) / 2;
    mega_blocks = std::max(1, std::min(want, pr.multiProcessorCount * per_cu));
    // decode8 uses 32 blocks (2 blocks/WGP = 1 block/CU on RX 9060 XT): zero VGPR spills, exact 32-head GDN & 8x4 HC mapping,
    // and leaves 50% of every WGP free for the desktop compositor.
    const int want8 = getenv("AE_BLOCKS8") ? atoi(getenv("AE_BLOCKS8")) : std::min(mega_blocks, pr.multiProcessorCount * std::min(per_cu8, 2));
    mega_blocks8 = std::max(1, std::min(want8, pr.multiProcessorCount * per_cu8));
    mega8_on = !(getenv("AE_MEGA8") && strcmp(getenv("AE_MEGA8"), "0") == 0) &&
               per_cu8 > 0 && mega_blocks8 >= 8 && rb_layers_d != nullptr && rb_ple_xn != nullptr;
    // prefetch blocks (mk::prefetcher): beside the compute blocks, within what fits next to the desktop (see above)
    g.pfcap = getenv("AE_PFCAP") ? (unsigned) atoi(getenv("AE_PFCAP")) : 49152u;
    g.npf = std::clamp(getenv("AE_PFB") ? atoi(getenv("AE_PFB")) : 0, 0, std::max(0, std::min(16, pr.multiProcessorCount * per_cu - mega_blocks)));
    if (getenv("AE_TRACE")) { g.trace = dalloc<unsigned long long>(TRN); HC(hipHostMalloc((void **) &trace_h, TRN * 8, 0)); }
    fprintf(stderr, "ae: megakernel %d blocks + %d prefetch blocks (%d CUs, %d blocks/CU fit, draft8 %d blocks/CU, decode8 %d blocks [%d/CU] %s)\n",
            mega_blocks, g.npf, pr.multiProcessorCount, per_cu, mk::max_draft8_blocks_per_cu(), mega_blocks8, per_cu8, mega8_on ? "on" : "off");
    if (n_slots > 1) fprintf(stderr, "ae: %d user slots (%.2f GiB KV + state)\n", n_slots, slot_bytes / 1073741824.0);
}

void ae_engine::select_slot(int target) {
    if (target < 0 || target >= n_slots) throw std::runtime_error("slot out of range");
    if (target == cur_slot) return;
    if (last_nt != 0) throw std::runtime_error("cannot switch slot with unaccepted verify tokens");
    flush_cache_step();
    pre_tok = -1;
    Slot & old = slots[cur_slot];
    size_t off = 0;
    for (const auto & b : state_bufs()) {
        HC(hipMemcpyAsync(old.rec_buf + off, b.first, b.second, hipMemcpyDeviceToDevice, st));
        off += b.second;
    }
    old.history = std::move(history);
    old.imgs = std::move(imgs);
    old.sslot = sslot;
    old.df_done = df_done; old.dt_f = dt_f; old.dt_tok = dt_tok; old.dt_ms = dt_ms;
    cur_slot = target;
    sslot = 0;
    last_nt = 0;
    b_last_out = 0;
    lsel = logits;
    Slot & nw = slots[target];
    history = std::move(nw.history);
    imgs = std::move(nw.imgs);
    df_done = nw.df_done; dt_f = nw.dt_f; dt_tok = nw.dt_tok; dt_ms = nw.dt_ms; tk_n = 0;
    off = 0;
    for (const auto & b : state_bufs()) {
        HC(hipMemcpyAsync(b.first, nw.rec_buf + off, b.second, hipMemcpyDeviceToDevice, st));
        off += b.second;
    }
    for (int il = 0; il < n_layer; ++il) {
        if (!L[il].recr) {
            L[il].kc = nw.kc[il];
            L[il].vc = nw.vc[il];
            L[il].idx_kp = nw.idx_kp[il];
            L[il].idx_kraw = nw.idx_kraw[il];
        }
    }
    Ld = Ld_slots[target];
    mg.L = Ld;
    if (df_on) {
        for (int l = 0; l < mk::df::NL; ++l) {
            dg.L[l].kc = df_kc[l] = nw.df_kc[l];
            dg.L[l].vc = df_vc[l] = nw.df_vc[l];
        }
        dg.feat = mg.feat = nw.df_feat;
    }
}

// the PLE table rows of token tok after hist[0..n_hist) (ctx[0] = tok, ctx[s] = s-th predecessor; an EOS or the
// sequence start cuts the window); n-gram hashing as in the model's ple.* keys
int ae_engine::ple_row_ids(int tok, const int * hist, int n_hist, int64_t * rows) const {
    int64_t c[8];
    c[0] = tok; bool cut = false;
    for (int s = 1; s < ple_ngram; ++s) {
        const int i = n_hist - s;
        const int64_t t = cut || i < 0 ? -1 : hist[i];
        cut = cut || t < 0 || t == ple_eos;
        c[s] = cut ? ple_eos : t;
    }
    int nr = 0;
    for (int ng = 2; ng <= ple_ngram; ++ng) {
        uint64_t mixed = (uint64_t) c[0] * (uint64_t) ple_mult[0];
        for (int j = 1; j < ng; ++j) mixed ^= (uint64_t) c[j] * (uint64_t) ple_mult[j];
        for (int g = 0; g < ple_per_gram; ++g) {
            const int hi = (ng - 2) * ple_per_gram + g;
            rows[nr++] = (int64_t) (mixed % (uint64_t) ple_vocab[hi]) + ple_off[hi];
        }
    }
    return nr;
}

// emb == nullptr: forget the images that start at cache position p0 or later (the caller is about to write a new prompt there)
void ae_engine::add_image(int p0, int gw, int gh, const float * emb) {
    if (p0 < 0) throw std::runtime_error("image: bad position");
    while (!imgs.empty() && imgs.back().p0 >= p0) imgs.pop_back();
    if (!emb) return;
    if (gw < 1 || gh < 1 || (int64_t) gw * gh > ctx - p0) throw std::runtime_error("image: does not fit the context");
    if (!imgs.empty() && imgs.back().p0 + imgs.back().n > p0) throw std::runtime_error("image: overlaps another one");
    const int n = gw * gh;
    imgs.push_back(ImgSpan{p0, n, gw, gh, std::make_shared<const std::vector<float>>(emb, emb + (size_t) n * n_embd)});
}

// the megakernels know one offset for all their tokens and for the indexer pools (4 tokens, placed at their first one) they
// complete, so the 3 tokens before them must be text too; batch() takes any mix
int ae_engine::mega_rope_off() const {
    if (imgs.empty()) return 0;
    const int pos0 = (int) history.size();
    if (pos0 / mk::QSA_KPOOL * mk::QSA_KPOOL < imgs.back().p0 + imgs.back().n)
        throw std::runtime_error("an image and the 3 tokens after it must go through ae_batch");
    return -rope_lag(pos0);
}

const int * ae_engine::batch_rope(int pos0, int n) {
    if (imgs.empty()) return nullptr;
    for (int i = 0; i < n + 3; ++i) {
        const int p = std::max(0, pos0 - 3 + i); int * r = rp_h + 3 * i;
        if (const ImgSpan * s = image_at(p)) { const int t = s->p0 - rope_lag(s->p0), k = p - s->p0; r[0] = t; r[1] = t + k / s->gw; r[2] = t + k % s->gw; }
        else r[0] = r[1] = r[2] = p - rope_lag(p);
    }
    HC(hipMemcpyAsync(rp_d, rp_h, sizeof(int) * 3 * (n + 3), hipMemcpyHostToDevice, st));
    return rp_d + 9;
}

    // embedding and PLE rows of n tokens following the history, dequantized into emb[n][E] / ple[n][heads*dim]
void ae_engine::gather_inputs(const int * toks, int n, float * emb, float * ple) {
    const size_t rb = gguf::row_bytes(t_ple->type, ple_dim), erb = gguf::row_bytes(t_embd->type, n_embd);
    const size_t tlen = std::min<size_t>(history.size(), (size_t) ple_ngram);
    std::vector<int> h(history.end() - tlen, history.end());
    const int h0 = (int) h.size();
    for (int i = 0; i < n; ++i) if (toks[i] < 0 || toks[i] >= n_vocab) throw std::runtime_error("token out of range");
    int i0 = 0;
    if (n >= 1 && pre_tok == toks[0] && pre_tail == h) {
        memcpy(emb, pre_emb.data(), (size_t) n_embd * sizeof(float));
        memcpy(ple, pre_ple.data(), (size_t) ple_heads * ple_dim * sizeof(float));
        i0 = 1;
    }
    pre_tok = -1;
    if (i0 >= n) return;
    h.insert(h.end(), toks, toks + n);
    std::vector<int64_t> rows((size_t) n * 64);
    std::vector<int> nr(n);
    for (int i = i0; i < n; ++i) nr[i] = ple_row_ids(toks[i], h.data(), h0 + i, rows.data() + (size_t) i * 64);
    // the table (11+ GiB) is mostly not in the page cache: start all the reads at once instead of faulting them in one by one
    const double g0 = now();
    for (int i = i0; i < n; ++i)
        for (int j = 0; j < nr[i]; ++j) {
            const uintptr_t a = (uintptr_t) (t_ple->data + (size_t) rows[(size_t) i * 64 + j] * rb), pg = a & ~(uintptr_t) 4095;
            madvise((void *) pg, a + rb - pg, MADV_WILLNEED);
        }
    const double g1 = now();
    for (int i = i0; i < n; ++i) {
        const int p = (int) history.size() + i;
        if (const ImgSpan * im = imgs.empty() ? nullptr : image_at(p)) memcpy(emb + (size_t) i * n_embd, im->emb->data() + (size_t) (p - im->p0) * n_embd, sizeof(float) * n_embd);
        else hq::deq_row(t_embd->type, t_embd->data + (size_t) toks[i] * erb, emb + (size_t) i * n_embd, n_embd);
        for (int j = 0; j < nr[i]; ++j)
            hq::deq_row(t_ple->type, t_ple->data + (size_t) rows[(size_t) i * 64 + j] * rb, ple + (size_t) i * ple_heads * ple_dim + j * ple_dim, ple_dim);
    }
    gi_t[0] += g1 - g0; gi_t[1] += now() - g1; ++gi_n;
}

void ae_engine::gather_inputs_tree(const int * toks, const int * parents, int n, float * emb, float * ple) {
    const size_t rb = gguf::row_bytes(t_ple->type, ple_dim), erb = gguf::row_bytes(t_embd->type, n_embd);
    const size_t tlen = std::min<size_t>(history.size(), (size_t) ple_ngram);
    std::vector<int> base_h(history.end() - tlen, history.end());
    for (int i = 0; i < n; ++i) if (toks[i] < 0 || toks[i] >= n_vocab) throw std::runtime_error("token out of range");
    int i0 = 0;
    if (n >= 1 && pre_tok == toks[0] && pre_tail == base_h) {
        memcpy(emb, pre_emb.data(), (size_t) n_embd * sizeof(float));
        memcpy(ple, pre_ple.data(), (size_t) ple_heads * ple_dim * sizeof(float));
        i0 = 1;
    }
    pre_tok = -1;
    if (i0 >= n) return;
    std::vector<int64_t> rows((size_t) n * 64);
    std::vector<int> nr(n);
    std::vector<int> h_i;
    for (int i = i0; i < n; ++i) {
        int anc[mk::WMAX], alen = 0;
        for (int p = parents[i]; p >= 0; p = parents[p]) anc[alen++] = toks[p];
        h_i = base_h;
        for (int k = alen - 1; k >= 0; --k) h_i.push_back(anc[k]);
        nr[i] = ple_row_ids(toks[i], h_i.data(), (int) h_i.size(), rows.data() + (size_t) i * 64);
    }
    const double g0 = now();
    for (int i = i0; i < n; ++i)
        for (int j = 0; j < nr[i]; ++j) {
            const uintptr_t a = (uintptr_t) (t_ple->data + (size_t) rows[(size_t) i * 64 + j] * rb), pg = a & ~(uintptr_t) 4095;
            madvise((void *) pg, a + rb - pg, MADV_WILLNEED);
        }
    const double g1 = now();
    for (int i = i0; i < n; ++i) {
        hq::deq_row(t_embd->type, t_embd->data + (size_t) toks[i] * erb, emb + (size_t) i * n_embd, n_embd);
        for (int j = 0; j < nr[i]; ++j)
            hq::deq_row(t_ple->type, t_ple->data + (size_t) rows[(size_t) i * 64 + j] * rb, ple + (size_t) i * ple_heads * ple_dim + j * ple_dim, ple_dim);
    }
    gi_t[0] += g1 - g0; gi_t[1] += now() - g1; ++gi_n;
}

// one megakernel launch over toks[0..nt) (nt <= mk::TMAX) from the current slot; the history and slot are advanced by
// the caller (step: 1 token; verify: provisional, see accept)
void ae_engine::launch(const int * toks, int nt, bool head) {
    tk_n = 0;
    if ((int) history.size() + nt > ctx) throw std::runtime_error("context full");
    const int roff = mega_rope_off();
    flush_cache_step();
    const double ts0 = now();
    gather_inputs(toks, nt, &in->emb[0][0], &in->ple[0][0]);
    in->pos = (int) history.size(); in->nt = nt; in->slot = sslot; in->rope_off = roff;
    mg.want_head = head ? 1 : 0;
    mg.prefetch = prefetch_on;
    const double ts1 = now();
    double ts2 = ts1;
    for (;;) {
        memset(in->prog, 0, (size_t) std::min(mega_blocks, 256) * sizeof(int));
        mk::launch_decode(st, mg, mega_blocks);
        ts2 = now();
        if (wait_kernel("step", mega_blocks, mega_blocks > 16)) break;
        const int next = std::max(16, mega_blocks - 8);
        fprintf(stderr, "ae: step retrying with %d blocks (down from %d) due to desktop GPU co-residency contention\n", next, mega_blocks);
        mega_blocks = next;
    }
    const double ts3 = now();
    // Defer cache_step so it runs in parallel with draft_kernel when DFlash2 drafts the next block.
    pending_cache_nt = nt;
    st_t[0] += ts1 - ts0; st_t[1] += ts2 - ts1; st_t[2] += ts3 - ts2; ++st_n;
    nt_t[nt - 1] += ts3 - ts2; ++nt_n[nt - 1];
    if (mg.trace) {   // AE_TRACE_NT=n: only launches of n tokens are traced
        static const int tnt = getenv("AE_TRACE_NT") ? atoi(getenv("AE_TRACE_NT")) : 0;
        if (tnt == 0 || tnt == nt) trace_collect(); else HC(hipMemset(mg.trace, 0, TRN * 8));
    }
    lsel = logits;
}

// Persistent wide megakernel launch over toks[0..nt) (nt <= mk::WMAX); writes final state to (sslot+1)%NSL
// and saves compact rollback inputs so accept(m < nt) advances only GDN/PLE in ~0.5 ms.
void ae_engine::launch8(const int * toks, int nt, bool head) {
    tk_n = 0;
    if ((int) history.size() + nt > ctx) throw std::runtime_error("context full");
    const int roff = mega_rope_off();
    flush_cache_step();
    const double ts0 = now();
    gather_inputs(toks, nt, &in->emb[0][0], &in->ple[0][0]);
    in->is_tree = 0;
    in->pos = (int) history.size(); in->nt = nt; in->slot = sslot; in->rope_off = roff;
    mg.want_head = head ? 1 : 0;
    mg.prefetch = prefetch_on;
    mg.save_rb = (wide_replay_mode == 0 && rb_layers_d != nullptr) ? 1 : 0;
    const double ts1 = now();
    double ts2 = ts1;
    for (;;) {
        memset(in->prog, 0, (size_t) std::min(mega_blocks8, 256) * sizeof(int));
        mk::launch_decode8(st, mg, mega_blocks8);
        ts2 = now();
        if (wait_kernel("step8", mega_blocks8, mega_blocks8 > 16)) break;
        const int next = std::max(16, mega_blocks8 - 8);
        fprintf(stderr, "ae: step8 retrying with %d blocks (down from %d) due to desktop GPU co-residency contention\n", next, mega_blocks8);
        mega_blocks8 = next;
    }
    const double ts3 = now();
    pending_cache_nt = nt;
    st_t[0] += ts1 - ts0; st_t[1] += ts2 - ts1; st_t[2] += ts3 - ts2; ++st_n;
    nt_t[nt - 1] += ts3 - ts2; ++nt_n[nt - 1];
    if (mg.trace) {
        static const int tnt = getenv("AE_TRACE_NT") ? atoi(getenv("AE_TRACE_NT")) : 0;
        if (tnt == 0 || tnt == nt) trace_collect(); else HC(hipMemset(mg.trace, 0, TRN * 8));
    }
    lsel = logits;
}

// wait for a megakernel launch (decode or draft) on st; a launch that does not finish is reported, not waited on
bool ae_engine::wait_kernel(const char * what, int nbl, bool allow_retry) {
    static const int wait_us = getenv("AE_WAIT_US") ? atoi(getenv("AE_WAIT_US")) : 0;
    const double t0 = now();
    const int nb_show = std::min(nbl, 256);
    while (hipStreamQuery(st) == hipErrorNotReady) {
        if (now() - t0 > 5.0) {
            fprintf(stderr, "ae: %s stuck (err=%d), last barrier per block:", what, in->err);
            for (int b = 0; b < nb_show; ++b) fprintf(stderr, " %d", in->prog[b]);
            fprintf(stderr, "\n");
            abort();
        }
        if (wait_us > 0) usleep((useconds_t) wait_us);
#if defined(__x86_64__) || defined(__i386__)
        else __builtin_ia32_pause();
#endif
    }
    HC(hipStreamSynchronize(st));
    if (in->err == 2) { in->err = 0; throw std::runtime_error(std::string(what) + ": megakernel launch passed its deadline (AE_DEADLINE_MS) and was abandoned"); }
    if (in->err) {
        fprintf(stderr, "ae: %s barrier timeout (err=%d), last barrier per block:", what, in->err);
        for (int b = 0; b < nb_show; ++b) fprintf(stderr, " %d", in->prog[b]);
        fprintf(stderr, "\n");
        in->err = 0;
        if (allow_retry) return false;
        throw std::runtime_error(std::string(what) + ": megakernel barrier timeout (blocks not co-resident?)");
    }
    return true;
}

int ae_engine::step(int tok, bool head) {
    launch(&tok, 1, head);
    history.push_back(tok);
    sslot = (sslot + 1) % mk::NSL;
    last_nt = 0;
    return head ? in->tok[0] : -1;
}

// draft verification: logits (and arg-max out[i]) after each of toks[0..n); then accept(m) keeps toks[0..m)
int ae_engine::verify(const int * toks, int n, int * out) {
    static const bool force_mega8 = getenv("AE_MEGA8") && strcmp(getenv("AE_MEGA8"), "force") == 0;
    if (mega8_on && n >= 1 && n <= mk::WMAX && (n > mk::TMAX || force_mega8)) {
        const int pos0 = (int) history.size(), s0 = sslot;
        launch8(toks, n, true);
        history.insert(history.end(), toks, toks + n);
        last_nt = n; last_wide = false; last_mega8 = true;
        w_pos0 = pos0; w_sslot0 = s0; w_toks.assign(toks, toks + n);
        for (int i = 0; i < n; ++i) out[i] = in->tok[i];
        return n;
    }
    if (n > mk::TMAX && wide_max > 0) return verify_wide(toks, n, out);
    if (n < 1 || n > mk::TMAX) throw std::runtime_error("verify: 1..TMAX tokens");
    launch(toks, n, true);
    history.insert(history.end(), toks, toks + n);
    last_nt = n; last_wide = false; last_mega8 = false;
    for (int i = 0; i < n; ++i) out[i] = in->tok[i];
    return n;
}
void ae_engine::accept(int m) {
    if (m < 1 || m > last_nt) throw std::runtime_error("accept: 1..n of the last verify");
    settle_tree((int) history.size() - last_nt, last_nt, m - 1);
    if (last_wide || last_mega8) {
        const bool was_wide = last_wide;
        last_wide = false; last_mega8 = false;
        const int n = last_nt; last_nt = 0;
        if (m == n) {
            if (!was_wide) sslot = (w_sslot0 + 1) % mk::NSL;
            return;
        }
        if (wide_replay_mode == 0 && rb_layers_d != nullptr) {
            // Zero-replay partial rollback: advance only GDN/PLE recurrent states from untouched slot w_sslot0 to
            // (w_sslot0 + 1) % NSL over the kept prefix 0..m (target KV and DFlash2 KV are positional and already valid).
            const double t0 = now();
            const int s_in = w_sslot0, s_out = (w_sslot0 + 1) % mk::NSL;
            const int nch = 2 * ssm_nk * ssm_dk + ssm_nv * ssm_dk;
            if (rb_ple_layer >= 0) {
                Layer & lp = L[rb_ple_layer];
                const size_t pz = (size_t) (ple_kern - 1) * ple_ngram * hc * n_embd;
                bk::ple_rollback(st, lp.ple_hist + s_in * pz, lp.ple_hist + s_out * pz, rb_ple_xn, m, n_embd, hc, ple_kern, ple_ngram);
            }
            bk::gdn_rollback(st, rb_layers_d, rb_n_recr, s_in, s_out, nch, ssm_nk, ssm_nv, eps, m);
            HC(hipStreamSynchronize(st));
            history.resize(w_pos0 + m); sslot = s_out; df_done = std::min(df_done, w_pos0 + m);
            w_replay_ms += 1e3 * (now() - t0); ++w_replays;
            return;
        }
        // rewind to the state before the launch (ring slot w_sslot0 is untouched) and replay the kept prefix
        history.resize(w_pos0); sslot = w_sslot0; df_done = std::min(df_done, w_pos0);
        const double t0 = now();
        replay(w_toks.data(), m);
        w_replay_ms += 1e3 * (now() - t0); ++w_replays;
        return;
    }
    history.resize(history.size() - (last_nt - m));
    sslot = (sslot + m) % mk::NSL;
    last_nt = 0;
}

int ae_engine::verify_tree(const int * toks, const int * parents, int n, int * out) {
    tk_n = 0;
    if (n < 1 || n > mk::WMAX) throw std::runtime_error("verify_tree: 1..WMAX nodes");
    if (parents[0] != -1) throw std::runtime_error("verify_tree: parents[0] must be -1");
    bool is_lin = true;
    for (int i = 1; i < n; ++i) {
        if (parents[i] < 0 || parents[i] >= i) throw std::runtime_error("verify_tree: parents must be topologically sorted");
        if (parents[i] != i - 1) is_lin = false;
    }
    if (is_lin) return verify(toks, n, out);
    if (!mega8_on) throw std::runtime_error("verify_tree: requires decode8 (AE_MEGA8=1)");
    if ((int) history.size() + n > ctx) throw std::runtime_error("context full");
    const int roff = mega_rope_off();
    flush_cache_step();
    const int pos0 = (int) history.size(), s0 = sslot;
    const double ts0 = now();
    gather_inputs_tree(toks, parents, n, &in->emb[0][0], &in->ple[0][0]);
    in->is_tree = 1;
    in->pos = pos0; in->nt = n; in->slot = s0; in->rope_off = roff;
    for (int i = 0; i < n; ++i) {
        in->parent[i] = parents[i];
        in->depth[i] = i == 0 ? 0 : in->depth[parents[i]] + 1;
        unsigned m = 0u;
        for (int c = i; c >= 0; c = parents[c]) m |= (1u << c);
        in->anc_mask[i] = m;
        const int p1 = parents[i], p2 = p1 >= 0 ? parents[p1] : -1, p3 = p2 >= 0 ? parents[p2] : -1;
        in->conv_src[i][3] = (int8_t) i;
        if (p1 < 0) { in->conv_src[i][2] = -1; in->conv_src[i][1] = -2; in->conv_src[i][0] = -3; }
        else {
            in->conv_src[i][2] = (int8_t) p1;
            if (p2 < 0) { in->conv_src[i][1] = -1; in->conv_src[i][0] = -2; }
            else { in->conv_src[i][1] = (int8_t) p2; in->conv_src[i][0] = p3 >= 0 ? (int8_t) p3 : (int8_t) -1; }
        }
        for (int kk = 0; kk < ple_kern - 1; ++kk) {
            const int lag = (ple_kern - 1 - kk) * ple_ngram;
            if (in->depth[i] >= lag) {
                int cur = i;
                for (int s = 0; s < lag; ++s) cur = parents[cur];
                in->ple_src[i][kk] = (int8_t) cur;
            } else {
                in->ple_src[i][kk] = (int8_t) (in->depth[i] - lag);
            }
        }
    }
    mg.want_head = 1; mg.prefetch = prefetch_on; mg.save_rb = 1;
    const double ts1 = now();
    double ts2 = ts1;
    for (;;) {
        memset(in->prog, 0, (size_t) std::min(mega_blocks8, 256) * sizeof(int));
        mk::launch_decode8(st, mg, mega_blocks8);
        ts2 = now();
        if (wait_kernel("step8_tree", mega_blocks8, mega_blocks8 > 16)) break;
        const int next = std::max(16, mega_blocks8 - 8);
        fprintf(stderr, "ae: step8_tree retrying with %d blocks (down from %d) due to desktop GPU co-residency contention\n", next, mega_blocks8);
        mega_blocks8 = next;
    }
    const double ts3 = now();
    in->is_tree = 0;
    pending_cache_nt = n;
    st_t[0] += ts1 - ts0; st_t[1] += ts2 - ts1; st_t[2] += ts3 - ts2; ++st_n;
    nt_t[n - 1] += ts3 - ts2; ++nt_n[n - 1];
    lsel = logits;
    last_nt = n; last_wide = false; last_mega8 = false; last_tree = true;
    w_pos0 = pos0; w_sslot0 = s0; w_toks.assign(toks, toks + n);
    for (int i = 0; i < n; ++i) out[i] = in->tok[i];
    return n;
}

void ae_engine::accept_tree(const int * path, int m) {
    if (!last_tree) { accept(m); return; }
    if (m < 1 || m > last_nt || path[0] != 0) throw std::runtime_error("accept_tree: invalid path");
    bk::TreePath tp{}; tp.m = m;
    for (int i = 0; i < m; ++i) {
        if (path[i] < 0 || path[i] >= last_nt || (i > 0 && path[i] <= path[i - 1]))
            throw std::runtime_error("accept_tree: path must be strictly increasing");
        tp.idx[i] = path[i];
    }
    settle_tree(w_pos0, last_nt, m - 1);
    const double t0 = now();
    const int s_in = w_sslot0, s_out = (w_sslot0 + 1) % mk::NSL;
    const int nch = 2 * ssm_nk * ssm_dk + ssm_nv * ssm_dk;
    bk::KvLayers kvl{}; kvl.n_attn = 0;
    for (int il = 0; il < n_layer; ++il) {
        if (!L[il].recr && kvl.n_attn < 16) { kvl.kc[kvl.n_attn] = L[il].kc; kvl.vc[kvl.n_attn] = L[il].vc; ++kvl.n_attn; }
    }
    bk::kv_compact(st, kvl, w_pos0, k::kv_row_bytes(kv_k), k::kv_row_bytes(kv_v), n_kv, tp);
    if (qsa_on) {
        bk::QsaLayers ql{}; ql.n_attn = 0;
        for (int il = 0; il < n_layer; ++il) {
            if (!L[il].recr && L[il].idx_kp && ql.n_attn < 16) {
                ql.kn[ql.n_attn] = L[il].idx_kn; ql.kp[ql.n_attn] = L[il].idx_kp; ql.kraw[ql.n_attn] = L[il].idx_kraw;
                ++ql.n_attn;
            }
        }
        bk::qsa_compact(st, ql, w_pos0, tp, n_rot, rope_base, eps, in->rope_off);
    }
    if (df_on && mg.tree_feat && mg.feat)
        bk::feat_compact(st, mg.tree_feat, mg.feat, w_pos0, mk::df::NTAP * n_embd, mk::df::FR - 1, tp);
    if (rb_ple_layer >= 0) {
        Layer & lp = L[rb_ple_layer];
        const size_t pz = (size_t) (ple_kern - 1) * ple_ngram * hc * n_embd;
        bk::ple_rollback_path(st, lp.ple_hist + s_in * pz, lp.ple_hist + s_out * pz, rb_ple_xn, tp, n_embd, hc, ple_kern, ple_ngram);
    }
    bk::gdn_rollback_path(st, rb_layers_d, rb_n_recr, s_in, s_out, nch, ssm_nk, ssm_nv, eps, tp);
    HC(hipStreamSynchronize(st));
    for (int i = 0; i < m; ++i) history.push_back(w_toks[path[i]]);
    sslot = s_out;
    last_tree = false; last_nt = 0;
    w_replay_ms += 1e3 * (now() - t0); ++w_replays;
}

void ae_engine::swap_arena() {
    using std::swap;
    swap(nb, wa.nb); swap(nb_out, wa.nb_out); swap(b_arena_bytes, wa.arena_bytes); swap(b_arena, wa.arena);
    swap(b_emb, wa.emb); swap(b_ple, wa.ple); swap(hb_in, wa.hb_in); swap(b_res[0], wa.res[0]); swap(b_res[1], wa.res[1]);
    swap(b_xn, wa.xn); swap(b_gate, wa.gate); swap(b_lia, wa.lia); swap(b_lif, wa.lif); swap(b_lis, wa.lis); swap(b_xm, wa.xm);
    swap(b_big, wa.big); swap(b_conv, wa.conv); swap(b_go, wa.go); swap(b_q, wa.q); swap(b_att, wa.att); swap(b_blk, wa.blk);
    swap(b_rl, wa.rl); swap(b_w, wa.w); swap(b_gu, wa.gu); swap(b_act, wa.act); swap(b_dn, wa.dn); swap(b_shgu, wa.shgu);
    swap(b_shact, wa.shact); swap(b_sh, wa.sh); swap(b_ffn, wa.ffn); swap(b_plekv, wa.plekv); swap(b_pleg, wa.pleg);
    swap(b_logits, wa.logits); swap(b_ids, wa.ids); swap(m_cnt, wa.mcnt); swap(m_off, wa.moff); swap(m_list, wa.mlist);
    swap(b_amax, wa.amax); swap(b_amax_h, wa.amax_h);
}

static size_t row_chunk_bytes(int type, int K) {
    if (type == k::Q8_0R) return (size_t) (K / 256) * 272;
    if (type == k::Q5_K) return (size_t) (K / 256) * 176;
    if (type == k::Q4_K) return (size_t) (K / 256) * 144;
    throw std::runtime_error("unsupported column-chunk layout type " + std::to_string(type));
}

// DFlash2: inject n feature-ring positions starting at p0 in one batched pass on the wide arena (keeps b_arena overlay intact)
void ae_engine::df_inject_batch(int p0, int n) {
    namespace D = mk::df;
    if (!df_on || n <= 0 || wide_max <= 0) return;
    const int E = n_embd, ldf = D::NTAP * E;
    swap_arena();
    try {
        bk::DfKV kp{};
        for (int l = 0; l < D::NL; ++l) { kp.kn[l] = df_kn[l]; kp.kc[l] = df_kc[l]; kp.vc[l] = df_vc[l]; }
        int rem = n, cur = p0;
        while (rem > 0) {
            const int r0 = cur & (D::FR - 1);
            const int m = std::min({rem, nb, D::FR - r0});
            const float * fp = dg.feat + (size_t) r0 * ldf;
            for (int k = 0; k < D::NTAP; ++k)
                bk::gemm(st, df_fc.type, df_fc.d + (size_t) k * row_chunk_bytes(df_fc.type, E), df_fc.rb, E, E, fp + k * E, ldf, b_ple, E, m,
                         1.f, k ? 1.f : 0.f);
            bk::rms_rows(st, b_ple, E, df_encn, b_emb, E, m, E, df_eps);
            bk::gemm(st, df_injkv.type, df_injkv.d, df_injkv.rb, df_injkv.K, df_injkv.rows, b_emb, E, b_big, ldb, m);
            bk::df_kv_store(st, b_big, ldb, m, cur, kp, df_eps, df_base, D::RING);
            cur += m; rem -= m;
        }
    } catch (...) { swap_arena(); throw; }
    swap_arena();
}

// DFlash2: inject the feature-ring positions the megakernel consumed since the last draft() (n-gram drafts skip it)
// into the draft KV, so a batched pass that injects its own positions leaves no hole behind it
void ae_engine::df_catch_up() {
    if (!df_on) return;
    const int H = (int) history.size();
    int p0 = std::max(df_done, H - (mk::df::FR - mk::TMAX));
    if (H - p0 > mk::TMAX && wide_max > 0) {
        df_inject_batch(p0, H - p0);
        p0 = H;
    } else {
        while (p0 < H) { const int k = std::min(mk::TMAX, H - p0); draft_launch(k, p0, 0, 0, 0); p0 += k; }
    }
    df_done = std::max(df_done, H);
}

void ae_engine::alloc_wide_rb() {
    rb_cap = std::max(wide_max, mk::WMAX);
    const int nch = 2 * ssm_nk * ssm_dk + ssm_nv * ssm_dk;
    rb_recr_idx.assign(n_layer, -1);
    rb_n_recr = 0; rb_ple_layer = -1;
    for (int il = 0; il < n_layer; ++il) {
        if (L[il].recr) rb_recr_idx[il] = rb_n_recr++;
        if (L[il].ple) rb_ple_layer = il;
    }
    const size_t x_stride = (size_t) rb_cap * nch;
    const size_t ba_stride = (size_t) rb_cap * (2 * ssm_nv);
    rb_gdn_x = dalloc<float>((size_t) rb_n_recr * x_stride);
    rb_gdn_ba = dalloc<float>((size_t) rb_n_recr * ba_stride);
    if (rb_ple_layer >= 0) rb_ple_xn = dalloc<float>((size_t) rb_cap * hc * n_embd);
    std::vector<bk::RbLayer> h(rb_n_recr);
    for (int il = 0; il < n_layer; ++il) {
        const int ri = rb_recr_idx[il];
        if (ri < 0) continue;
        h[ri] = bk::RbLayer{L[il].conv_w, L[il].dt, L[il].ssm_a, L[il].conv_state, L[il].state,
                            rb_gdn_x + (size_t) ri * x_stride, rb_gdn_ba + (size_t) ri * ba_stride};
    }
    rb_layers_d = (bk::RbLayer *) dupload(h.data(), h.size() * sizeof(bk::RbLayer));
}

int ae_engine::verify_wide(const int * toks, int n, int * out) {
    if (n < 1 || n > wide_max) throw std::runtime_error("verify: too many tokens for the wide path (AE_WIDE_VERIFY)");
    flush_cache_step();
    df_catch_up();
    const int pos0 = (int) history.size(), s0 = sslot;
    const double t0 = now();
    swap_arena();
    try { batch(toks, n, n, true, wide_replay_mode == 0 && rb_layers_d != nullptr); }
    catch (...) { swap_arena(); b_last_out = 0; throw; }
    for (int i = 0; i < n; ++i) out[i] = b_amax_h[i];
    w_logits = b_logits;
    swap_arena();
    b_last_out = 0;   // ae_batch_select reads the prefill arena's rows, which this did not write
    last_nt = n; last_wide = true; w_pos0 = pos0; w_sslot0 = s0; w_toks.assign(toks, toks + n);
    lsel = w_logits + (size_t) (n - 1) * n_vocab;
    w_ms += 1e3 * (now() - t0); ++w_n;
    return n;
}

// consume toks[0..m) from the current slot without logits (rollback of a wide verify)
void ae_engine::replay(const int * toks, int m) {
    if (m <= 0) return;
    if (wide_replay_mode == 1) {
        for (int i = 0; i < m;) {
            const int k = std::min(mk::TMAX, m - i);
            launch(toks + i, k, false);
            history.insert(history.end(), toks + i, toks + i + k);
            sslot = (sslot + k) % mk::NSL;
            i += k;
        }
        last_nt = 0;
        return;
    }
    swap_arena();
    try { batch(toks, m, 0, true); }
    catch (...) { swap_arena(); b_last_out = 0; throw; }
    swap_arena();
    b_last_out = 0;
}

// ------------------------------------------------------------------ DFlash2 drafter

void ae_engine::load_draft(const std::string & path) {
    namespace D = mk::df;
    const double t0 = now();
    dff.open(path);
    const gguf::File & F = dff;
    if (!F.getv("general.architecture") || F.getv("general.architecture")->s != "dflash") throw std::runtime_error(path + ": not a DFlash draft");
    const std::string a = "dflash.";
    auto need_i = [&](const std::string & k, int64_t want) {
        const int64_t v = F.geti(a + k, -12345);
        if (v != want) throw std::runtime_error("DFlash2 draft: " + k + " = " + std::to_string(v) + ", the engine needs " + std::to_string(want));
    };
    need_i("block_count", D::NL); need_i("embedding_length", n_embd); need_i("feed_forward_length", D::FF);
    need_i("attention.head_count", D::NH); need_i("attention.head_count_kv", D::NKV); need_i("attention.key_length", D::HD);
    need_i("selector_rank", D::RANK); need_i("selector_top_k", D::TOPK); need_i("conv_kernel_size", 2); need_i("conv_group_size", 16);
    need_i("attention.sliding_window", D::WIN); need_i("rope.dimension_count", D::HD);
    if (F.geti(a + "attention.causal", 0) != 1) throw std::runtime_error("DFlash2 draft: the engine needs causal block attention");
    const int df_bsz = (int) F.geti(a + "block_size", 0);
    if (df_bsz < mk::TMAX) throw std::runtime_error("DFlash2 draft: block size below the engine's block");
    df_block_max = std::clamp(df_bsz, mk::TMAX, mk::df::BMAX);
    if (const auto * sec = F.getv(a + "rope.dimension_sections"); sec && !(sec->ai.size() >= 1 && sec->ai[0] == D::HD / 2))
        throw std::runtime_error("DFlash2 draft: rope sections other than [64, 0, 0, 0] (plain NEOX over the head)");
    const auto * tl = F.getv(a + "target_layers");
    if (!tl || (int) tl->ai.size() != D::NTAP) throw std::runtime_error("DFlash2 draft: needs 5 target layers");
    df_taps.clear();
    for (auto v : tl->ai) {
        if (v < 0 || v >= n_layer) throw std::runtime_error("DFlash2 draft: target layer out of range");
        df_taps.push_back((int) v);
    }
    df_base = (float) F.getf(a + "rope.freq_base"); df_eps = (float) F.getf(a + "attention.layer_norm_rms_epsilon");
    df_mask = (int) F.geti("tokenizer.ggml.mask_token_id", -1);
    if (df_mask < 0 || df_mask >= n_vocab) throw std::runtime_error("DFlash2 draft: no mask token");
    if (F.need("selector_successor.weight").ne[1] != n_vocab) throw std::runtime_error("DFlash2 draft: vocabulary differs from the target's");
    // load-time requantization of DFlash2 draft weights (AE_DF_REQUANT: q5_K default, q4_K, or off).
    // Lossless for the target model's output: every draft token is still verified by the target.
    {
        const char * ev = getenv("AE_DF_REQUANT");
        const std::string mode = ev && *ev ? ev : "q5_K";
        if (mode != "off" && mode != "0" && mode != "none") {
            const bool q4 = !(mode == "q5_K" || mode == "q5_k" || mode == "q5");
            const int tgt = q4 ? 12 : 13, tbb = q4 ? 144 : 176;
            std::vector<gguf::Tensor *> todo;
            size_t before = 0, after = 0;
            for (auto & [name, t] : dff.tensors) {
                if (name == "selector_predecessor.weight" || name == "selector_successor.weight") continue;
                if (name.find("_norm") != std::string::npos || name.find("_base") != std::string::npos) continue;
                if (t.ne[0] % 256 != 0 || t.nrows() < 2 || t.ne[2] != 1) continue;
                if (!hq::deq_supported(t.type)) continue;
                if (t.type != 8 && t.type != 14 && t.type != 30 && t.type != 0 && t.type != 1 && !(q4 && t.type == 13)) continue;
                todo.push_back(&t);
                before += t.nbytes; after += (size_t) t.nrows() * (t.ne[0] / 256) * tbb;
            }
            if (!todo.empty()) {
                uint64_t key = 1469598103934665603ull;
                file_id(path, key);
                const std::string ver = "df-rq-v1|" + std::to_string(tgt) + "|" + std::to_string(todo.size());
                for (char c : ver) { key ^= (uint8_t) c; key *= 1099511628211ull; }
                char kh[32]; snprintf(kh, sizeof kh, "%016llx", (unsigned long long) key);
                const char * home = getenv("HOME");
                const std::string dir = std::string(home ? home : ".") + "/.cache/ampere";
                const std::string cpath = dir + "/" + model_stem(path) + (q4 ? "-df-q4k-" : "-df-q5k-") + kh + ".bin";
                std::vector<uint64_t> off(todo.size()), len(todo.size());
                uint64_t pos = (24 + 16 * todo.size() + 4095) / 4096 * 4096;
                for (size_t i = 0; i < todo.size(); ++i) {
                    len[i] = (uint64_t) todo[i]->nrows() * (todo[i]->ne[0] / 256) * tbb;
                    off[i] = pos; pos = (pos + len[i] + 4095) / 4096 * 4096;
                }
                const uint64_t total = pos;
                auto map_cache = [&]() -> const uint8_t * {
                    const int fd = ::open(cpath.c_str(), O_RDONLY);
                    if (fd < 0) return nullptr;
                    struct stat st; fstat(fd, &st);
                    if ((uint64_t) st.st_size != total) { ::close(fd); return nullptr; }
                    void * p = mmap(nullptr, total, PROT_READ, MAP_SHARED, fd, 0);
                    ::close(fd);
                    if (p == MAP_FAILED) return nullptr;
                    const uint8_t * b = (const uint8_t *) p;
                    uint32_t ver_, n_; uint64_t key_;
                    memcpy(&ver_, b + 4, 4); memcpy(&key_, b + 8, 8); memcpy(&n_, b + 16, 4);
                    bool ok = memcmp(b, "AERQ", 4) == 0 && ver_ == 1 && key_ == key && n_ == todo.size();
                    for (size_t i = 0; ok && i < todo.size(); ++i) {
                        uint64_t o, l; memcpy(&o, b + 24 + 16 * i, 8); memcpy(&l, b + 32 + 16 * i, 8);
                        ok = o == off[i] && l == len[i];
                    }
                    if (!ok) { munmap(p, total); return nullptr; }
                    dff.maps.push_back({p, total});
                    return b;
                };
                const uint8_t * cb = map_cache();
                const bool cached = cb != nullptr;
                if (!cached) {
                    mkdir(dir.c_str(), 0755);
                    const std::string tmp = cpath + ".tmp";
                    FILE * fo = fopen(tmp.c_str(), "wb");
                    if (!fo) throw std::runtime_error("draft re-quantization: cannot write " + tmp);
                    std::vector<uint8_t> hdr(off[0], 0);
                    memcpy(hdr.data(), "AERQ", 4); const uint32_t v1 = 1, n = (uint32_t) todo.size();
                    memcpy(hdr.data() + 4, &v1, 4); memcpy(hdr.data() + 8, &key, 8); memcpy(hdr.data() + 16, &n, 4);
                    for (size_t i = 0; i < todo.size(); ++i) { memcpy(hdr.data() + 24 + 16 * i, &off[i], 8); memcpy(hdr.data() + 32 + 16 * i, &len[i], 8); }
                    bool ok = fwrite(hdr.data(), 1, hdr.size(), fo) == hdr.size();
                    const int nth = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
                    for (size_t i = 0; ok && i < todo.size(); ++i) {
                        const gguf::Tensor & t = *todo[i];
                        const int K = (int) t.ne[0]; const int64_t R = t.nrows();
                        const size_t rbs = gguf::row_bytes(t.type, K), rbd = (size_t) K / 256 * tbb;
                        std::vector<uint8_t> out((size_t) R * rbd);
                        std::atomic<int64_t> next{0};
                        auto work = [&]() {
                            std::vector<float> x(K);
                            for (int64_t r0; (r0 = next.fetch_add(64)) < R;)
                                for (int64_t r = r0; r < std::min(R, r0 + 64); ++r) {
                                    hq::deq_row(t.type, t.data + r * rbs, x.data(), K);
                                    (q4 ? hq::quant_q4_k_row : hq::quant_q5_k_row)(x.data(), nullptr, out.data() + r * rbd, K);
                                }
                        };
                        std::vector<std::thread> th;
                        for (int k = 0; k < nth; ++k) th.emplace_back(work);
                        for (auto & x : th) x.join();
                        const long pad = (long) (i + 1 < todo.size() ? off[i + 1] : total) - (long) (off[i] + len[i]);
                        ok = fwrite(out.data(), 1, out.size(), fo) == out.size();
                        if (ok && pad > 0) { std::vector<uint8_t> z((size_t) pad, 0); ok = fwrite(z.data(), 1, z.size(), fo) == z.size(); }
                    }
                    ok = (fclose(fo) == 0) && ok;
                    if (!ok || rename(tmp.c_str(), cpath.c_str()) != 0) { unlink(tmp.c_str()); throw std::runtime_error("draft re-quantization: writing " + cpath + " failed"); }
                    cb = map_cache();
                    if (!cb) throw std::runtime_error("draft re-quantization: cannot map " + cpath);
                }
                for (size_t i = 0; i < todo.size(); ++i) { todo[i]->type = (uint32_t) tgt; todo[i]->data = cb + off[i]; todo[i]->nbytes = len[i]; }
                fprintf(stderr, "ae: DFlash2 draft weights as %s: %zu tensors, %.2f -> %.2f GiB%s (AE_DF_REQUANT=off disables)\n",
                        q4 ? "Q4_K" : "Q5_K", todo.size(), before / 1073741824.0, after / 1073741824.0, cached ? ", from the cache" : "");
            }
        }
    }
    // a draft matrix in the kernels' layout (K = 2048 everywhere; Q8_0R / Q5_K / Q4_K so column chunks are plain offsets)
    auto dm = [&](std::initializer_list<std::string> names) {
        Mat m = mat(names, &F);
        if (m.type != k::Q8_0R && m.type != k::Q4_K && m.type != k::Q5_K)
            throw std::runtime_error("DFlash2 draft: matrix " + *names.begin() + " is not Q8_0R/Q5_K/Q4_K");
        return m;
    };
    auto view = [](const Mat & m, int k) { Mat v = m; v.d = m.d + (size_t) k * row_chunk_bytes(m.type, 2048); v.K = 2048; return v; };
    mk::DGlob & d = dg;
    d = mk::DGlob{};
    for (int l = 0; l < D::NL; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        mk::DLayer & L = d.L[l];
        L.conv_a = md(dm({p + "attn_conv_proj.weight"})); L.wqkv = md(dm({p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight"}));
        L.wo = md(dm({p + "attn_output.weight"})); L.conv_f = md(dm({p + "ffn_conv_proj.weight"}));
        L.wgu = md(dm({p + "ffn_gate.weight", p + "ffn_up.weight"}));
        const Mat dn = dm({p + "ffn_down.weight"});
        if (dn.K != 3 * 2048) throw std::runtime_error("DFlash2 draft: ffn_down shape");
        for (int k = 0; k < 3; ++k) L.down[k] = md(view(dn, k));
        if (L.conv_a.rows != D::DYN || L.conv_f.rows != D::DYN || L.wqkv.rows != D::QKV || L.wgu.rows != 2 * D::FF || L.wo.rows != n_embd)
            throw std::runtime_error("DFlash2 draft: layer shapes");
        L.attn_norm = f32(p + "attn_norm.weight", &F); L.ffn_norm = f32(p + "ffn_norm.weight", &F);
        L.q_norm = f32(p + "attn_q_norm.weight", &F); L.k_norm = df_kn[l] = f32(p + "attn_k_norm.weight", &F);
        L.conv_a_base = f32(p + "attn_conv_base", &F); L.conv_f_base = f32(p + "ffn_conv_base", &F);
        const size_t dkvn = (size_t) D::RING * D::NKV * D::HD;
        for (int s = 0; s < n_slots; ++s) {
            slots[s].df_kc[l] = dalloc<__half>(dkvn);
            slots[s].df_vc[l] = dalloc<__half>(dkvn);
            slot_bytes += 2 * dkvn * sizeof(__half);
        }
        L.kc = df_kc[l] = slots[0].df_kc[l]; L.vc = df_vc[l] = slots[0].df_vc[l];
    }
    df_fc = dm({"fc.weight"});
    if (df_fc.K != D::NTAP * 2048 || df_fc.rows != n_embd) throw std::runtime_error("DFlash2 draft: fc shape");
    for (int k = 0; k < D::NTAP; ++k) d.fc[k] = md(view(df_fc, k));
    {
        std::vector<const gguf::Tensor *> ts;
        for (int l = 0; l < D::NL; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            ts.push_back(&F.need(p + "attn_k.weight")); ts.push_back(&F.need(p + "attn_v.weight"));
        }
        df_injkv.type = ts[0]->type; df_injkv.K = (int) ts[0]->ne[0]; df_injkv.rows = 0;
        for (auto * t : ts) { if ((int) t->type != df_injkv.type || t->ne[0] != df_injkv.K) throw std::runtime_error("DFlash2 draft: k / v types differ"); df_injkv.rows += (int) t->nrows(); }
        upload(df_injkv, ts);
        d.inj_kv = md(df_injkv);
    }
    d.sel_hidden = md(dm({"selector_hidden.weight"}));
    d.output = md(output);
    if (d.output.K != 2048 || d.sel_hidden.rows != D::RANK) throw std::runtime_error("DFlash2 draft: head shapes");
    for (const char * nm : {"selector_predecessor.weight", "selector_successor.weight"}) {
        const auto & t = F.need(nm);
        if (t.type != gguf::Q8_0 || t.ne[0] != D::RANK) throw std::runtime_error(std::string("DFlash2 draft: ") + nm + " is not Q8_0 rows of 256");
        (nm[9] == 'p' ? d.sel_prev : d.sel_next) = (const uint8_t *) dupload(t.data, t.nbytes);
    }
    d.enc_norm = df_encn = f32("enc.output_norm.weight", &F); d.out_norm = f32("output_norm.weight", &F);
    const size_t dfeatn = (size_t) D::FR * D::NTAP * n_embd;
    for (int s = 0; s < n_slots; ++s) {
        slots[s].df_feat = dalloc<float>(dfeatn);
        slot_bytes += dfeatn * sizeof(float);
    }
    d.feat = slots[0].df_feat;
    const size_t T = mk::df::BMAX, E = n_embd;
    d.x0 = dalloc<float>(T * E); d.ginj = dalloc<float>(T * E); d.kvraw = dalloc<float>(T * D::NL * 4 * D::HD);
    d.x = dalloc<float>(T * E); d.xn = dalloc<float>(T * E); d.dyn = dalloc<float>(T * D::DYN); d.dyn2 = dalloc<float>(T * D::DYN);
    d.qkv = dalloc<float>(T * D::QKV); d.q = dalloc<float>(T * D::NH * D::HD);
    d.part = dalloc<float>(T * D::NH * D::NS * (D::HD + 4)); d.att = dalloc<float>(T * E); d.cur = dalloc<float>(T * E);
    d.finp = dalloc<float>(T * E); d.gu = dalloc<float>(T * 2 * D::FF); d.fo = dalloc<float>(T * E);
    d.logits = dalloc<float>(T * n_vocab); d.gate = dalloc<float>(T * D::RANK);
    d.tkv = dalloc<float>(T * D::TKS * D::TOPK); d.tki = dalloc<int>(T * D::TKS * D::TOPK);
    d.cand_v = dalloc<float>(T * D::TOPK); d.cand_i = dalloc<int>(T * D::TOPK);
    HC(hipHostMalloc((void **) &din, sizeof(mk::DInputs), hipHostMallocMapped)); memset(din, 0, sizeof(mk::DInputs)); host_allocs.push_back(din);
    HC(hipHostGetDevicePointer((void **) &din_d, din, 0));
    d.in = din_d; d.n_vocab = n_vocab; d.eps = df_eps; d.rope_base = df_base;
    df_conf = getenv("AE_DF_CONF") ? (float) atof(getenv("AE_DF_CONF")) : 0.3f;
    {   // the draft head scores the first df_vocab token ids only: its lm_head pass takes time (2.71 ms for a launch over all 248320, 2.07 with
        // 98304, 1.94 with 65536), and verification still covers the whole vocabulary (AE_DF_VOCAB, 0 = all). A token beyond them always ends the accepted
        // draft: 65536 miss 2 to 3% of English and code, 98304 under 0.5%; German misses 20 / 14% (docs/decisions/ADR-0012)
        const int want = getenv("AE_DF_VOCAB") ? atoi(getenv("AE_DF_VOCAB")) : 98304;
        df_vocab = want <= 0 ? n_vocab : std::clamp(want, 4096, n_vocab);
        d.n_vocab = df_vocab; d.output.rows = df_vocab;
    }
    df_mask_emb.resize(n_embd);
    hq::deq_row(t_embd->type, t_embd->data + (size_t) df_mask * gguf::row_bytes(t_embd->type, n_embd), df_mask_emb.data(), n_embd);
    df_on = true; df_done = 0;
    fprintf(stderr, "ae: DFlash2 draft %s: taps", path.c_str());
    for (int v : df_taps) fprintf(stderr, " %d", v);
    fprintf(stderr, ", mask %d, rope base %g, block %d, draft vocabulary %d, loaded in %.1fs\n", df_mask, df_base, df_block_max, df_vocab, now() - t0);
}

void ae_engine::draft_launch(int n_inj, int inj_pos, int nb, int pos, int anchor) {
    tk_n = 0;
    if (n_inj <= 0 && nb <= 0) return;
    din->n_inj = n_inj; din->inj_pos = inj_pos; din->nb = nb; din->pos = pos; din->anchor = anchor;
    if (nb > 0) {
        if (anchor < 0 || anchor >= n_vocab) throw std::runtime_error("draft: anchor token out of range");
        hq::deq_row(t_embd->type, t_embd->data + (size_t) anchor * gguf::row_bytes(t_embd->type, n_embd), din->emb[0], n_embd);
        for (int i = 1; i < nb; ++i) memcpy(din->emb[i], df_mask_emb.data(), sizeof(float) * n_embd);
    }
    const double t0 = now();
    const bool wide8 = nb > mk::TMAX || n_inj > mk::TMAX;
    memset(in->prog, 0, (size_t) std::min(mega_blocks, 256) * sizeof(int));
    mk::launch_draft(st, mg, dg, mega_blocks, wide8);
    // Overlap deferred cache bookkeeping and anchor PLE gather with draft_kernel execution.
    flush_cache_step();
    if (nb > 0 && anchor >= 0 && anchor < n_vocab) {
        const size_t tlen = std::min<size_t>(history.size(), (size_t) ple_ngram);
        pre_tail.assign(history.end() - tlen, history.end());
        pre_emb.resize(n_embd); pre_ple.resize(ple_heads * ple_dim);
        memcpy(pre_emb.data(), din->emb[0], (size_t) n_embd * sizeof(float));
        int64_t rows[64];
        const int nr = ple_row_ids(anchor, pre_tail.data(), (int) pre_tail.size(), rows);
        const size_t rb = gguf::row_bytes(t_ple->type, ple_dim);
        for (int j = 0; j < nr; ++j) {
            const uintptr_t a = (uintptr_t) (t_ple->data + (size_t) rows[j] * rb), pg = a & ~(uintptr_t) 4095;
            madvise((void *) pg, a + rb - pg, MADV_WILLNEED);
        }
        for (int j = 0; j < nr; ++j)
            hq::deq_row(t_ple->type, t_ple->data + (size_t) rows[j] * rb, pre_ple.data() + j * ple_dim, ple_dim);
        pre_tok = anchor;
    }
    while (!wait_kernel("draft", mega_blocks, mega_blocks > 16)) {
        const int next = std::max(16, mega_blocks - 8);
        fprintf(stderr, "ae: draft retrying with %d blocks (down from %d) due to desktop GPU co-residency contention\n", next, mega_blocks);
        mega_blocks = next;
        memset(in->prog, 0, (size_t) std::min(mega_blocks, 256) * sizeof(int));
        mk::launch_draft(st, mg, dg, mega_blocks, wide8);
    }
    df_ms += 1e3 * (now() - t0); ++df_launches;
    if (mg.trace) trace_collect(true);
}

// n_max (<= min(df_block_max, verify_max) - 1) draft tokens after anchor, the token at position history.size() (not consumed yet);
// returns how many were written to out. n_max = 0: only bring the draft KV up to date.
int ae_engine::draft(int anchor, int n_max, int * out) {
    namespace D = mk::df;
    if (!df_on) throw std::runtime_error("draft: no DFlash2 draft loaded (AE_DFLASH2)");
    const int H = (int) history.size();
    const int vmax = std::max({mk::TMAX, mega8_on ? mk::WMAX : 0, wide_max});
    const int max_d = std::min(df_block_max, vmax) - 1;
    n_max = std::clamp(n_max, 0, max_d);
    // the target features of positions [df_done, H) are still in the ring (the last FR - WMAX positions at most)
    int p0 = std::max(df_done, H - (D::FR - mk::WMAX));
    const int inj_lim = (n_max + 1 > mk::TMAX) ? D::BMAX : mk::TMAX;
    if (H - p0 > inj_lim && wide_max > 0) {
        df_inject_batch(p0, H - p0);
        p0 = H;
    } else {
        while (H - p0 > inj_lim) { draft_launch(inj_lim, p0, 0, 0, 0); p0 += inj_lim; }
    }
    const int nb = n_max > 0 ? n_max + 1 : 0;
    draft_launch(H - p0, p0, nb, H, anchor);
    df_done = H;
    if (nb == 0) return 0;
    static const bool use_viterbi = !(getenv("AE_DF_VITERBI") && atoi(getenv("AE_DF_VITERBI")) == 0);
    static const bool use_rate = !(getenv("AE_DF_RATE") && atoi(getenv("AE_DF_RATE")) == 0);
    if (use_viterbi && n_max > 1) {
        // Exact Viterbi DP over the 16x16 log-probability selector lattice: finds the maximum-joint-probability trajectory
        // of every length 1..n_max. For n_max > TMAX - 1 (Block-8), selects the draft length k maximizing expected
        // accepted tokens / ms (using measured launch costs, jumping the N=4->5 cliff only when Block-8 beats N=4).
        float dp[16][D::TOPK];
        int prev[16][D::TOPK];
        int best_j[16];
        float best_p[16];
        const float log_cut = df_conf > 0.f ? logf(df_conf) : -1e30f;
        int conf_len = 0;
        for (int t = 0; t < n_max; ++t) {
            const float * row = din->lat[t];
            if (t == 0) {
                const float * sc = row + D::TOPK;   // predecessor 0 = anchor
                float mx = sc[0];
                for (int j = 1; j < D::TOPK; ++j) mx = std::max(mx, sc[j]);
                float z = 0.f;
                for (int j = 0; j < D::TOPK; ++j) z += expf(sc[j] - mx);
                const float lz = mx + logf(z);
                int bj = 0;
                for (int j = 0; j < D::TOPK; ++j) {
                    dp[0][j] = sc[j] - lz; prev[0][j] = 0;
                    if (dp[0][j] > dp[0][bj]) bj = j;
                }
                best_j[0] = bj; best_p[0] = expf(dp[0][bj]);
                if (dp[0][bj] >= log_cut) conf_len = 1;
            } else {
                for (int j = 0; j < D::TOPK; ++j) { dp[t][j] = -1e30f; prev[t][j] = 0; }
                for (int k = 0; k < D::TOPK; ++k) {
                    const float base = dp[t - 1][k];
                    const float * sc = row + D::TOPK + k * D::TOPK;
                    float mx = sc[0];
                    for (int j = 1; j < D::TOPK; ++j) mx = std::max(mx, sc[j]);
                    float z = 0.f;
                    for (int j = 0; j < D::TOPK; ++j) z += expf(sc[j] - mx);
                    const float lz = mx + logf(z);
                    for (int j = 0; j < D::TOPK; ++j) {
                        const float v = base + (sc[j] - lz);
                        if (v > dp[t][j]) { dp[t][j] = v; prev[t][j] = k; }
                    }
                }
                int bj = 0;
                for (int j = 1; j < D::TOPK; ++j) if (dp[t][j] > dp[t][bj]) bj = j;
                best_j[t] = bj; best_p[t] = expf(dp[t][bj]);
                if (conf_len == t && dp[t][bj] >= log_cut) conf_len = t + 1;
            }
        }
        int best_len = conf_len;
        if (use_rate && n_max >= mk::TMAX) {
            static const float prior_ms[8] = {9.8f, 12.6f, 14.1f, 15.6f, 19.2f, 20.8f, 22.0f, 23.2f};
            const float d_ms = df_launches >= 3 ? (float) (df_ms / df_launches) : 2.3f;
            auto vcost = [&](int k) -> float {
                const int w = std::min(k, mk::WMAX - 1);
                float c = (nt_n[w] >= 3) ? (float) (1e3 * nt_t[w] / nt_n[w]) : prior_ms[w];
                if (k >= mk::TMAX) c += 0.40f;   // expected partial rollback overhead
                return c + d_ms;
            };
            float gain = 1.0f;
            best_len = 0;
            float best_rate = gain / vcost(0);
            for (int t = 0; t < n_max; ++t) {
                gain += best_p[t];
                const float r = gain / vcost(t + 1);
                if (best_p[t] >= 0.08f && r > best_rate) {
                    best_rate = r;
                    best_len = t + 1;
                }
            }
        }
        int idx[16];
        for (int t = best_len - 1, cur = (best_len > 0 ? best_j[best_len - 1] : 0); t >= 0; --t) { idx[t] = cur; cur = prev[t][cur]; }
        for (int t = 0; t < best_len; ++t) out[t] = (int) din->lat[t][idx[t]];
        return best_len;
    }
    // greedy walk fallback (AE_DF_VITERBI=0 or n_max == 1)
    int pred = 0, n = 0;
    float conf = 1.f;
    for (int t = 0; t < n_max; ++t) {
        const float * row = din->lat[t], * sc = row + D::TOPK + pred * D::TOPK;
        int best = 0;
        for (int j = 1; j < D::TOPK; ++j) if (sc[j] > sc[best]) best = j;
        float z = 0.f;
        for (int j = 0; j < D::TOPK; ++j) z += expf(sc[j] - sc[best]);
        conf /= z;
        if (conf < df_conf) break;
        pred = best;
        out[n++] = (int) row[best];
    }
    return n;
}

// Best-first Diffusion Draft Tree (DDTree) over DFlash2's 16x16 selector lattice (up to max_nodes <= WMAX = 8):
// greedily adds highest joint-probability nodes (provably maximizing E[accepted tokens] for every tree size k <= max_nodes),
// then selects the tree size k in 1..max_nodes that pays best at the current average speed.
int ae_engine::draft_tree(int anchor, int max_nodes, int * toks_out, int * parents_out) {
    namespace D = mk::df;
    if (!df_on) throw std::runtime_error("draft_tree: no DFlash2 draft loaded (AE_DFLASH2)");
    const int vmax = std::max({mk::TMAX, mega8_on ? mk::WMAX : 0, wide_max});
    max_nodes = std::clamp(max_nodes, 1, std::min({df_block_max, vmax, mk::WMAX}));
    const int H = (int) history.size();
    int p0 = std::max(df_done, H - (D::FR - mk::WMAX));
    const int inj_lim = (max_nodes > mk::TMAX) ? D::BMAX : mk::TMAX;
    if (H - p0 > inj_lim && wide_max > 0) {
        df_inject_batch(p0, H - p0);
        p0 = H;
    } else {
        while (H - p0 > inj_lim) { draft_launch(inj_lim, p0, 0, 0, 0); p0 += inj_lim; }
    }
    const int nb = max_nodes > 1 ? max_nodes : 0;
    draft_launch(H - p0, p0, nb, H, anchor);
    df_done = H;
    toks_out[0] = anchor; parents_out[0] = -1;
    if (max_nodes <= 1) return 1;

    static const bool use_tree = !(getenv("AE_DDTREE") && atoi(getenv("AE_DDTREE")) == 0);
    // The selector is overconfident: of the candidates it gives 0.55, 0.40 stand; of those at 0.75, 0.53. Taken at face
    // value that buys verify tokens which do not pay. How much depends on the text (German prose a lot, code hardly), so
    // the logistic correction of each edge (fitted on 1800 draft launches) is applied at a strength dt_f that follows
    // predicted minus observed acceptances (settle_tree): docs/decisions/ADR-0007. AE_DF_CALIB=0: raw probabilities.
    static const bool calib = !(getenv("AE_DF_CALIB") && atoi(getenv("AE_DF_CALIB")) == 0);
    const float c1 = 1.f - 0.32f * dt_f, c0 = -0.747f * dt_f, ct = -0.036f * dt_f;
    auto calibrated = [&](float lp, int t) -> float {
        const float p = std::min(expf(lp), 1.f - 1e-6f);
        return -log1pf(expf(-(c1 * (lp - log1pf(-p)) + c0 + ct * t)));
    };
    const int T = max_nodes - 1;
    int cands[mk::WMAX][D::TOPK];
    float lprobs[mk::WMAX][D::TOPK][D::TOPK];
    for (int t = 0; t < T; ++t) {
        const float * row = din->lat[t];
        for (int j = 0; j < D::TOPK; ++j) cands[t][j] = (int) row[j];
        const int nk = (t == 0) ? 1 : D::TOPK;
        for (int k = 0; k < nk; ++k) {
            const float * sc = row + D::TOPK + k * D::TOPK;
            float mx = sc[0];
            for (int j = 1; j < D::TOPK; ++j) mx = std::max(mx, sc[j]);
            float z = 0.f;
            for (int j = 0; j < D::TOPK; ++j) z += expf(sc[j] - mx);
            const float lz = mx + logf(z);
            for (int j = 0; j < D::TOPK; ++j) lprobs[t][k][j] = calib ? calibrated(sc[j] - lz, t) : sc[j] - lz;
        }
    }

    int n_nodes = 1;
    float node_p[mk::WMAX]; node_p[0] = 1.0f;
    if (!use_tree || !mega8_on) {
        float dp[mk::WMAX][D::TOPK]; int prev[mk::WMAX][D::TOPK]; int bj_arr[mk::WMAX];
        for (int t = 0; t < T; ++t) {
            if (t == 0) {
                int bj = 0;
                for (int j = 0; j < D::TOPK; ++j) { dp[0][j] = lprobs[0][0][j]; prev[0][j] = 0; if (dp[0][j] > dp[0][bj]) bj = j; }
                bj_arr[0] = bj;
            } else {
                for (int j = 0; j < D::TOPK; ++j) { dp[t][j] = -1e30f; prev[t][j] = 0; }
                for (int k = 0; k < D::TOPK; ++k)
                    for (int j = 0; j < D::TOPK; ++j) {
                        const float v = dp[t - 1][k] + lprobs[t][k][j];
                        if (v > dp[t][j]) { dp[t][j] = v; prev[t][j] = k; }
                    }
                int bj = 0;
                for (int j = 1; j < D::TOPK; ++j) if (dp[t][j] > dp[t][bj]) bj = j;
                bj_arr[t] = bj;
            }
        }
        int idx[mk::WMAX];
        for (int t = T - 1, cur = bj_arr[T - 1]; t >= 0; --t) { idx[t] = cur; cur = prev[t][cur]; }
        for (int t = 0; t < T; ++t) {
            toks_out[t + 1] = cands[t][idx[t]]; parents_out[t + 1] = t; node_p[t + 1] = expf(dp[t][idx[t]]);
        }
        n_nodes = max_nodes;
    } else {
        struct Cand { float lp; int par, t, j, tid; };
        std::vector<Cand> pool; pool.reserve(128);
        for (int j = 0; j < D::TOPK; ++j) pool.push_back({lprobs[0][0][j], 0, 0, j, cands[0][j]});
        while (n_nodes < max_nodes && !pool.empty()) {
            int bi = 0;
            for (int i = 1; i < (int) pool.size(); ++i) if (pool[i].lp > pool[bi].lp) bi = i;
            const Cand best = pool[bi];
            pool[bi] = pool.back(); pool.pop_back();
            bool dup = false;
            for (int i = 1; i < n_nodes; ++i) if (parents_out[i] == best.par && toks_out[i] == best.tid) { dup = true; break; }
            if (dup) continue;
            const int nid = n_nodes++;
            toks_out[nid] = best.tid; parents_out[nid] = best.par; node_p[nid] = expf(best.lp);
            if (best.t + 1 < T) {
                const int nt2 = best.t + 1;
                for (int j2 = 0; j2 < D::TOPK; ++j2)
                    pool.push_back({best.lp + lprobs[nt2][best.j][j2], nid, nt2, j2, cands[nt2][j2]});
            }
        }
    }

    // Smooth monotonic cost curve scaled by measured N=4 / N=8 latency (avoids jagged per-width cold-miss noise
    // causing draft_tree to prematurely truncate N=8 down to N=7 or N=4).
    static const float base_ms[8] = {9.5f, 12.4f, 13.9f, 15.4f, 18.6f, 19.6f, 20.6f, 21.6f};
    const float sc_lo = (nt_n[3] >= 3) ? std::clamp((float) (1e3 * nt_t[3] / nt_n[3]) / base_ms[3], 0.85f, 1.5f) : 1.0f;
    float sc_hi = sc_lo;
    {
        double wsum = 0.0, tsum = 0.0;
        for (int w = 4; w < mk::WMAX; ++w) {
            if (nt_n[w] > 0) { tsum += 1e3 * nt_t[w]; wsum += (double) nt_n[w] * base_ms[w]; }
        }
        if (wsum > 0.0) sc_hi = std::clamp((float) (tsum / wsum), 0.85f, 1.6f);
    }
    const float d_ms = df_launches >= 3 ? (float) (df_ms / df_launches) : (max_nodes > 4 ? 2.2f : 1.5f);
    auto vcost = [&](int k, bool lin) -> float {
        const int w = std::min(k - 1, mk::WMAX - 1);
        float c;
        if (lin && k <= mk::TMAX) c = base_ms[w] * sc_lo;
        else if (k <= mk::TMAX) c = base_ms[w] * sc_hi + 1.8f;   // non-linear N<=4 tree runs on decode8 + rollback
        else c = base_ms[w] * sc_hi + 0.55f;                     // decode8 + tree accept rollback
        return c + d_ms;
    };
    // The size: a step of k tokens is worth its expected tokens minus its time at the current average speed. Over many steps that makes the
    // most tokens per ms. The best ratio of each step alone does not (AE_DF_SIZE=step, the rule before ADR-0012): it buys tokens
    // that do not pay where the draft is unsure, and too few where it is sure
    static const bool per_step = getenv("AE_DF_SIZE") && !strcmp(getenv("AE_DF_SIZE"), "step");
    if (dt_ms <= 0.f) { dt_ms = 12.f * vcost(3, true); dt_tok = 12.f * 2.2f; }   // the first steps
    const float rate = dt_tok / dt_ms;
    float gain = 0.f, best = 0.f;
    int best_k = 0;
    bool lin = true;
    for (int k = 1; k <= n_nodes; ++k) {
        if (k > 1 && parents_out[k - 1] != k - 2) lin = false;
        gain += node_p[k - 1];
        const float c = vcost(k, lin), v = per_step ? gain / c : gain - rate * c;
        if (k == 1 || ((calib || node_p[k - 1] >= 0.04f) && v > best)) { best = v; best_k = k; dt_cost = c; }
    }
    dt_H = best_k > 1 ? H : -1; dt_n = best_k; dt_pred = 0.f; dt_calib = calib;
    if (best_k == 1) tree_rate(1.f, dt_cost);
    for (int i = 1; i < best_k; ++i) dt_pred += node_p[i];
    return best_k;
}

void ae_engine::save_counts() {
    if (getenv("AE_LEARN") == nullptr) return;   // only learn the expert ranking when asked (benchmarks stay comparable)
    std::vector<uint32_t> c((size_t) n_layer * n_expert);
    HC(hipMemcpy(c.data(), counts, c.size() * 4, hipMemcpyDeviceToHost));
    // add to the saved counts
    std::vector<uint32_t> old(c.size(), 0);
    FILE * fo = fopen(counts_path().c_str(), "rb");
    if (fo) { int32_t hdr[3]; if (fread(hdr, 4, 3, fo) == 3 && hdr[0] == 0x41454354 && hdr[1] == n_layer && hdr[2] == n_expert) { if (fread(old.data(), 4, old.size(), fo) != old.size()) std::fill(old.begin(), old.end(), 0); } fclose(fo); }
    uint64_t tot = 0; for (size_t i = 0; i < c.size(); ++i) { c[i] += old[i]; tot += c[i]; }
    if (tot == 0) return;
    const std::string p = counts_path(), tmp = p + ".tmp";
    FILE * fw = fopen(tmp.c_str(), "wb"); if (!fw) return;
    const int32_t hdr[3] = {0x41454354, n_layer, n_expert};
    fwrite(hdr, 4, 3, fw); fwrite(c.data(), 4, c.size(), fw);
    if (fclose(fw) == 0) rename(tmp.c_str(), p.c_str());
}

// ------------------------------------------------------------------ batched path (prefill / verification)

void ae_engine::alloc_batch(int n) {
    nb = n; nb_out = std::min(n, 32);
    const int HCE = hc * n_embd, nqk = ssm_nk * ssm_dk, nch = 2 * nqk + ssm_nv * ssm_dk, nffe = n_ff_exp;
    ldli = (hc_lo + hc + 3) / 4 * 4;
    ldb = std::max(nch + ssm_nv * ssm_dk + 2 * ssm_nv, n_head * 2 * head_dim + 2 * n_kv * head_dim);
    ldb = std::max(ldb, mk::df::NL * 4 * mk::df::HD);   // DFlash2 injection rows (b_big)
    ldb = (ldb + 3) / 4 * 4;
    ldkv = hc * n_embd + n_embd;
    const size_t N = (size_t) n, NE = N * n_used;
    HC(hipHostMalloc((void **) &hb_in, sizeof(float) * N * (n_embd + ple_heads * ple_dim), 0)); host_allocs.push_back(hb_in);
    // Pack all transient batch buffers into one arena (b_arena) so the overlay expert cache can reuse them during decode.
    size_t off = 0;
    auto A = [&](auto *& ptr, size_t cnt) {
        const size_t b = cnt * sizeof(*ptr);
        const size_t at = off;
        off += (b + 255) / 256 * 256;
        return at;
    };
    size_t o_emb = A(b_emb, N * n_embd), o_ple = A(b_ple, N * ple_heads * ple_dim);
    size_t o_res0 = A(b_res[0], N * HCE), o_res1 = A(b_res[1], N * HCE), o_xn = A(b_xn, N * HCE), o_gate = A(b_gate, N * HCE);
    size_t o_lia = A(b_lia, N * ldli), o_lif = A(b_lif, N * ldli), o_lis = A(b_lis, N * hc_lo), o_xm = A(b_xm, N * n_embd);
    size_t o_big = A(b_big, N * ldb), o_conv = A(b_conv, N * nch), o_go = A(b_go, N * ssm_nv * ssm_dk);
    size_t o_q = A(b_q, N * n_head * head_dim), o_att = A(b_att, N * n_head * head_dim), o_blk = A(b_blk, N * n_embd);
    size_t o_rl = A(b_rl, N * ldli), o_ids = A(b_ids, NE), o_w = A(b_w, N * (n_used + 1));
    size_t o_mcnt = A(m_cnt, n_expert), o_moff = A(m_off, n_expert + 1), o_mlist = A(m_list, NE);
    size_t o_gu = A(b_gu, NE * 2 * nffe), o_act = A(b_act, NE * nffe), o_dn = A(b_dn, NE * n_embd);
    size_t o_shgu = A(b_shgu, N * 2 * n_ff_sh), o_shact = A(b_shact, N * n_ff_sh), o_sh = A(b_sh, N * n_embd), o_ffn = A(b_ffn, N * n_embd);
    size_t o_plekv = A(b_plekv, N * ldkv), o_pleg = A(b_pleg, N * 8);
    b_arena_bytes = off;
    b_arena = dalloc<uint8_t>(b_arena_bytes);
    auto P = [&](auto *& ptr, size_t at) { ptr = (std::remove_reference_t<decltype(ptr)>) (b_arena + at); };
    P(b_emb, o_emb); P(b_ple, o_ple);
    P(b_res[0], o_res0); P(b_res[1], o_res1); P(b_xn, o_xn); P(b_gate, o_gate);
    P(b_lia, o_lia); P(b_lif, o_lif); P(b_lis, o_lis); P(b_xm, o_xm);
    P(b_big, o_big); P(b_conv, o_conv); P(b_go, o_go);
    P(b_q, o_q); P(b_att, o_att); P(b_blk, o_blk);
    P(b_rl, o_rl); P(b_ids, o_ids); P(b_w, o_w);
    P(m_cnt, o_mcnt); P(m_off, o_moff); P(m_list, o_mlist);
    P(b_gu, o_gu); P(b_act, o_act); P(b_dn, o_dn);
    P(b_shgu, o_shgu); P(b_shact, o_shact); P(b_sh, o_sh); P(b_ffn, o_ffn);
    P(b_plekv, o_plekv); P(b_pleg, o_pleg);
    if (n > rp_cap) {
        HC(hipHostMalloc((void **) &rp_h, sizeof(int) * 3 * (N + 3), 0)); host_allocs.push_back(rp_h);
        rp_d = dalloc<int>(3 * (N + 3)); rp_cap = n;
    }
    b_logits = dalloc<float>((size_t) nb_out * n_vocab); b_amax = dalloc<int>(nb_out); b_amax_h.assign(nb_out, 0);
    if (ldli < n_expert + 1) throw std::runtime_error("router rows exceed the li stride");
}

// expert-table moves staged for the next megakernel step: a batch must see them too (the old pinned slot may be reused).
// One kernel applies the staged list from the mapped input block, as the megakernel's phase 0 does (it was 3 copies and
// a stream sync per move: ~6 ms before a wide verify after a decode step's promotions). in->upd is rewritten only by the
// next cache_step, after this batch's final sync.
struct TabSet { const uint8_t ** g, ** u, ** d; unsigned long long sg; };
__global__ void tab_upd_k(const mk::TabUpd * __restrict__ upd, int n, const TabSet * __restrict__ ts) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const mk::TabUpd u = upd[i];
        const TabSet t = ts[u.layer];
        const uint8_t * b = (const uint8_t *) u.base;
        t.g[u.expert] = b; t.u[u.expert] = b + t.sg; t.d[u.expert] = b + 2 * t.sg;
    }
}
void ae_engine::apply_table_updates() {
    if (in->n_upd == 0) return;
    if (!tabset_d) {
        std::vector<TabSet> h(n_layer);
        for (int il = 0; il < n_layer; ++il)
            h[il] = TabSet{(const uint8_t **) L[il].gtab, (const uint8_t **) L[il].utab, (const uint8_t **) L[il].dtab,
                           (unsigned long long) (f.need("blk." + std::to_string(il) + ".ffn_gate_exps.weight").nbytes / n_expert)};
        tabset_d = dupload(h.data(), h.size() * sizeof(TabSet));
    }
    tab_upd_k<<<1, 256, 0, st>>>(in_d->upd, in->n_upd, (const TabSet *) tabset_d);
    in->n_upd = 0;
}

// n tokens at positions history.size() ..; logits (and arg-max) for the last n_out tokens; returns the arg-max of the last
int ae_engine::batch(const int * toks, int n, int n_out, bool keep_overlay, bool save_rb) {
    tk_n = 0;
    if (n <= 0) return -1;
    if (n > nb) throw std::runtime_error("batch larger than AE_UBATCH");
    if (n_out < 0 || n_out > std::min(n, nb_out)) throw std::runtime_error("too many logit rows requested");
    const int pos0 = (int) history.size();
    if (pos0 + n > ctx) throw std::runtime_error("context full");
    static const bool loopt = getenv("AE_LOOPT") && atoi(getenv("AE_LOOPT"));
    using clk = std::chrono::steady_clock;
    auto tms = [](clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    const clk::time_point lt0 = clk::now();
    HC(hipStreamSynchronize(st));
    const clk::time_point lt1 = clk::now();
    flush_cache_step();
    pre_tok = -1;
    if (!keep_overlay) ov_revert();   // the wide-verify arena does not overlap the overlay slots
    apply_table_updates();
    const int E = n_embd, HCE = hc * E, PD = ple_heads * ple_dim;
    const int nqk = ssm_nk * ssm_dk, nch = 2 * nqk + ssm_nv * ssm_dk;
    float * hemb = hb_in, * hple = hb_in + (size_t) n * E;
    gather_inputs(toks, n, hemb, hple);
    HC(hipMemcpyAsync(b_emb, hemb, sizeof(float) * n * E, hipMemcpyHostToDevice, st));
    HC(hipMemcpyAsync(b_ple, hple, sizeof(float) * n * PD, hipMemcpyHostToDevice, st));
    const int * rp = batch_rope(pos0, n);
    // AE_BPROF=1: synchronise after each phase and print where a batch spends its time
    static const bool prof = getenv("AE_BPROF") && atoi(getenv("AE_BPROF"));
    std::map<std::string, double> gprof;
    double pt[8] = {0}; const char * pn[8] = {"dense gemm", "moe gemm", "gdn", "attn", "hc/norm", "router/group", "head", "upload"};
    auto t_prev = std::chrono::steady_clock::now();
    auto P = [&](int c) {
        if (!prof) return;
        HC(hipStreamSynchronize(st));
        auto t = std::chrono::steady_clock::now(); pt[c] += std::chrono::duration<double, std::milli>(t - t_prev).count(); t_prev = t;
    };
    auto G = [&](const Mat & m, const float * x, int ldx, float * y, int ldy, int rows_n, float alpha = 1.f) {
        P(4);
        bk::gemm(st, m.type, m.d, m.rb, m.K, m.rows, x, ldx, y, ldy, rows_n, alpha);
        if (prof) {
            const double before = pt[0]; P(0);
            char key[64]; snprintf(key, sizeof key, "%6d x %5d t%d", m.rows, m.K, m.type);
            gprof[key] += pt[0] - before;
        }
    };
    P(7);
    const bool gtest = n <= 16 && getenv("AE_GRAPHTEST") && atoi(getenv("AE_GRAPHTEST"));   // timing experiment only (corrupts state)
    if (gtest) { bk::gemm_reserve(1 << 21); bk::attn_reserve(); }
    auto gt0 = std::chrono::steady_clock::now();
    if (loopt && n <= 16 && !gtest) { HC(hipStreamSynchronize(st)); gt0 = std::chrono::steady_clock::now(); }
    if (gtest) { HC(hipStreamSynchronize(st)); gt0 = std::chrono::steady_clock::now(); HC(hipStreamBeginCapture(st, hipStreamCaptureModeRelaxed)); }
    bk::hc_init(st, b_res[0], b_emb, n, E, hc);
    for (auto & l : L) if (l.ple) G(l.ple_kv, b_ple, PD, b_plekv, ldkv, n);
    int cur = 0;
    const float * add = nullptr, * inj = nullptr;
    const int maxper = n * n_used / n_expert;   // the average: picks the token tile of the expert GEMMs
    // DFlash2: the draft sees the last WIN positions only, so only the batch's last ncap tokens are injected; their fc
    // projection accumulates tap by tap in b_ple (free once the PLE projections above are done)
    const int ncap = df_on ? std::min(n, mk::df::WIN) : 0, c0 = n - ncap;
    const bool stream = ps_min > 0 && n >= ps_min && !keep_overlay && x_cs && n_cold > 0;
    const bool track = !keep_overlay && !gtest;   // prompts, not draft verification
    if (track) pg_begin(n);
    if (stream) ps_begin(ncap);
    auto go = [&](int il) { if (stream) { HC(hipEventRecord(ps_go[il], st)); ps_rec = il; ps_pump(-1); } };
    for (int il = 0; il < n_layer; ++il) {
        Layer & l = L[il];
        if (l.ple) {
            const size_t pz = (size_t) (ple_kern - 1) * ple_ngram * hc * n_embd;
            bk::ple(st, b_res[cur], b_res[cur ^ 1], add, inj, ldli, b_plekv, ldkv, l.ple_nk, l.ple_nq, l.ple_nc, l.ple_cw, l.ple_hist + sslot * pz,
                    l.ple_hist + ((sslot + 1) % mk::NSL) * pz, b_pleg, n, E, hc,
                    ple_kern, ple_ngram, eps, save_rb ? rb_ple_xn : nullptr);
            cur ^= 1; add = nullptr;
        }
        bk::hc_pre(st, b_res[cur], b_res[cur ^ 1], add, inj, ldli, l.hc_attn_norm, b_xn, n, E, hc, eps); cur ^= 1;
        G(l.hc_attn_di, b_xn, HCE, b_lia, ldli, n, 1.0f / hc);
        bk::silu_rows(st, b_lia, ldli, b_lis, hc_lo, hc_lo, n);
        G(l.hc_attn_up, b_lis, hc_lo, b_gate, HCE, n);
        bk::hc_mix(st, b_xn, b_gate, b_xm, n, E, hc);
        if (ncap) {
            const auto t = std::find(df_taps.begin(), df_taps.end(), il);
            if (t != df_taps.end()) {
                const int k = (int) (t - df_taps.begin());
                bk::gemm(st, df_fc.type, df_fc.d + (size_t) k * row_chunk_bytes(df_fc.type, 2048), df_fc.rb, 2048, n_embd, b_xm + (size_t) c0 * E, E, b_ple, E, ncap,
                         1.f, k ? 1.f : 0.f);
            }
        }
        if (l.recr) {
            int off = 0;
            for (int i = 0; i < l.qkvz_ba.n; ++i) { G(l.qkvz_ba.m[i], b_xm, E, b_big + off, ldb, n); off += l.qkvz_ba.m[i].rows; }
            const float * cs = l.conv_state + (size_t) sslot * (conv_k - 1) * nch;
            float * cn = l.conv_state + (size_t) ((sslot + 1) % mk::NSL) * (conv_k - 1) * nch;
            P(4);
            const int ri = save_rb ? rb_recr_idx[il] : -1;
            float * sx = ri >= 0 ? rb_gdn_x + (size_t) ri * rb_cap * nch : nullptr;
            float * sba = ri >= 0 ? rb_gdn_ba + (size_t) ri * rb_cap * (2 * ssm_nv) : nullptr;
            bk::gdn_conv(st, b_big, ldb, cs, cn, l.conv_w, b_conv, nch, n, sx, sba, ssm_nv, ssm_nv * ssm_dk);
            const size_t sz = (size_t) ssm_nv * ssm_dk * ssm_dk;
            go(il);
            bk::gdn_rec(st, b_conv, nch, b_big, ldb, l.dt, l.ssm_a, l.state + sslot * sz, l.state + ((sslot + 1) % mk::NSL) * sz, l.ssm_norm, b_go,
                        ssm_nk, ssm_nv, eps, n);
            P(2);
            G(l.ssm_out, b_go, ssm_nv * ssm_dk, b_blk, E, n);
        } else {
            int off = 0;
            for (int i = 0; i < l.wqkv.n; ++i) { G(l.wqkv.m[i], b_xm, E, b_big + off, ldb, n); off += l.wqkv.m[i].rows; }
            const int idx_off = off;
            const bool layer_qsa = qsa_on && l.idx_kp != nullptr && l.idx_qk.rows > 0;
            if (layer_qsa) G(l.idx_qk, b_xm, E, b_big + idx_off, ldb, n);
            P(4);
            bk::attn_prep(st, b_big, ldb, l.q_norm, l.k_norm, b_q, l.kc, l.vc, kv_k, kv_v, pos0, n, n_head, n_kv, head_dim, n_rot, rope_base, eps, rp);
            const int * sel_p = nullptr; int n_sel = 0;
            if (layer_qsa) {
                bk::qsa_prep_pool(st, b_big + idx_off, ldb, l.idx_qn, l.idx_kn, l.idx_kp, l.idx_kraw, pos0, n, n_rot, rope_base, eps, rp);
                if (pos0 / mk::QSA_KPOOL > mk::QSA_TOPP && n <= 64) {
                    bk::qsa_select(st, b_big + idx_off, ldb, l.idx_kp, qsa_scores, qsa_hist, qsa_sel, qsa_nsel, pos0, n);
                    sel_p = qsa_sel;
                    n_sel = mk::QSA_TOPP * mk::QSA_KPOOL + (pos0 + n - (pos0 / mk::QSA_KPOOL) * mk::QSA_KPOOL);
                }
            }
            go(il);
            bk::attn(st, b_q, l.kc, l.vc, kv_k, kv_v, b_big, ldb, b_att, pos0, n, n_head, n_kv, head_dim, sel_p, n_sel);
            P(3);
            G(l.wo, b_att, n_head * head_dim, b_blk, E, n);
        }
        bk::hc_pre(st, b_res[cur], b_res[cur ^ 1], b_blk, b_lia + hc_lo, ldli, l.hc_ffn_norm, b_xn, n, E, hc, eps); cur ^= 1;
        G(l.hc_ffn_di, b_xn, HCE, b_lif, ldli, n, 1.0f / hc);
        bk::silu_rows(st, b_lif, ldli, b_lis, hc_lo, hc_lo, n);
        G(l.hc_ffn_up, b_lis, hc_lo, b_gate, HCE, n);
        bk::hc_mix(st, b_xn, b_gate, b_xm, n, E, hc);
        G(l.router, b_xm, E, b_rl, ldli, n);
        P(4);
        bk::topk(st, b_rl, ldli, n_expert, n_used, n_norm, b_ids, b_w, counts + (size_t) il * n_expert, n);
        if (wstat_on) wstat_add(il, n);
        bk::group(st, b_ids, n * n_used, n_expert, m_cnt, m_off, m_list);
        P(5);
        const uint8_t * const * gtab = l.gtab, * const * utab = l.utab, * const * dtab = l.dtab;
        if (stream) {
            ps_pump(il); HC(hipStreamWaitEvent(st, ps_ready[il], 0));
            gtab = ps_tab_d + (size_t) il * 3 * n_expert; utab = gtab + n_expert; dtab = utab + n_expert;
        }
        if (l.te_gu == k::HQ3) bk::wht32(st, b_xm, E, n);
        bk::gemm_moe(st, l.te_gu, gtab, utab, l.rbe_gu, E, n_ff_exp, m_off, m_list, n_expert, b_xm, E, n_used, b_gu, 2 * n_ff_exp, maxper, n);
        if (l.te_d == k::HQ3) {
            bk::swiglu_wht32_gemm_moe(st, l.te_d, dtab, l.rbe_d, n_ff_exp, E, m_off, m_list, n_expert, b_gu, b_act, b_dn, E, maxper, n * n_used);
        } else {
            bk::swiglu(st, b_gu, b_act, n_ff_exp, n * n_used);
            bk::gemm_moe(st, l.te_d, dtab, nullptr, l.rbe_d, n_ff_exp, E, m_off, m_list, n_expert, b_act, n_ff_exp, 1, b_dn, E, maxper, n * n_used);
        }
        P(1);
        G(l.sh_gate, b_xm, E, b_shgu, 2 * n_ff_sh, n);
        G(l.sh_up, b_xm, E, b_shgu + n_ff_sh, 2 * n_ff_sh, n);
        if (l.te_d == k::HQ3) bk::swiglu_wht32(st, b_shgu, b_shact, n_ff_sh, n);
        else bk::swiglu(st, b_shgu, b_shact, n_ff_sh, n);
        G(l.sh_down, b_shact, n_ff_sh, b_sh, E, n);
        bk::moe_combine(st, b_dn, b_sh, b_w, b_ffn, E, n_used, n);
        add = b_ffn; inj = b_lif + hc_lo;
        if (track && n >= 256) pg_layer(il);
    }
    clk::time_point lt3 = clk::now();
    if (loopt && !gtest && n <= 16) { HC(hipStreamSynchronize(st)); lt3 = clk::now(); }
    if (gtest) {
        static hipGraphExec_t ge = nullptr;
        hipGraph_t gr;
        HC(hipStreamEndCapture(st, &gr));
        auto t1 = std::chrono::steady_clock::now();
        const char * how = "update";
        if (ge) {
            hipGraphNode_t en = nullptr; hipGraphExecUpdateResult ur;
            if (hipGraphExecUpdate(ge, gr, &en, &ur) != hipSuccess) { (void) hipGetLastError(); HC(hipGraphExecDestroy(ge)); ge = nullptr; how = "re-instantiate"; }
        } else how = "instantiate";
        if (!ge) HC(hipGraphInstantiate(&ge, gr, nullptr, nullptr, 0));
        auto t2 = std::chrono::steady_clock::now();
        size_t nn = 0; HC(hipGraphGetNodes(gr, nullptr, &nn));
        HC(hipGraphLaunch(ge, st)); HC(hipStreamSynchronize(st));
        auto t3 = std::chrono::steady_clock::now();
        HC(hipGraphLaunch(ge, st)); HC(hipStreamSynchronize(st));
        auto t4 = std::chrono::steady_clock::now();
        auto D = [](auto x, auto y) { return std::chrono::duration<double, std::milli>(y - x).count(); };
        fprintf(stderr, "ae graph n=%d: %zu nodes, capture %.2f, %s %.2f, launch+run %.2f, replay %.2f ms\n", n, nn, D(gt0, t1), how, D(t1, t2),
                D(t2, t3), D(t3, t4));
        HC(hipGraphDestroy(gr));
    }
    P(4);
    if (prof) {
        std::vector<std::pair<double, std::string>> v; for (auto & kv : gprof) v.push_back({kv.second, kv.first});
        std::sort(v.rbegin(), v.rend());
        for (size_t i = 0; i < v.size() && i < 12; ++i) fprintf(stderr, "  gemm %s: %.2f ms\n", v[i].second.c_str(), v[i].first);
    }
    if (prof) { fprintf(stderr, "ae batch %d:", n); for (int c = 0; c < 8; ++c) fprintf(stderr, " %s %.1f", pn[c], pt[c]); fprintf(stderr, " ms\n"); }
    if (ncap) {   // draft injection: g = rmsnorm(fc . features) * enc_norm, then per draft layer k / v into the KV ring
        bk::rms_rows(st, b_ple, E, df_encn, b_emb, E, ncap, E, df_eps);
        bk::gemm(st, df_injkv.type, df_injkv.d, df_injkv.rb, df_injkv.K, df_injkv.rows, b_emb, E, b_big, ldb, ncap);
        bk::DfKV kp{};
        for (int l = 0; l < mk::df::NL; ++l) { kp.kn[l] = df_kn[l]; kp.kc[l] = df_kc[l]; kp.vc[l] = df_vc[l]; }
        bk::df_kv_store(st, b_big, ldb, ncap, pos0 + c0, kp, df_eps, df_base, mk::df::RING);
        df_done = pos0 + n;
    }
    history.insert(history.end(), toks, toks + n);
    sslot = (sslot + 1) % mk::NSL; last_nt = 0; lsel = logits;
    b_last_out = n_out;
    if (n_out == 0) { HC(hipStreamSynchronize(st)); if (track) pg_end(); if (x_ov_on && x_ov_n > 0) ov_kick(64); return -1; }
    const int t0 = n - n_out;
    bk::hc_pre(st, b_res[cur] + (size_t) t0 * HCE, b_res[cur ^ 1] + (size_t) t0 * HCE, add + (size_t) t0 * E, inj + (size_t) t0 * ldli, ldli,
               hc_head_norm, b_xn, n_out, E, hc, eps);
    G(head_down, b_xn, HCE, b_lia, ldli, n_out, 1.0f / hc);
    bk::silu_rows(st, b_lia, ldli, b_lis, hc_lo, hc_lo, n_out);
    G(head_up, b_lis, hc_lo, b_gate, HCE, n_out);
    bk::hc_mix(st, b_xn, b_gate, b_xm, n_out, E, hc);
    G(output, b_xm, E, b_logits, n_vocab, n_out);
    bk::argmax_rows(st, b_logits, n_vocab, n_vocab, b_amax, n_out);
    // the last row is the one sampling reads by default (ae_logits / ae_topk)
    HC(hipMemcpyAsync(logits, b_logits + (size_t) (n_out - 1) * n_vocab, sizeof(float) * n_vocab, hipMemcpyDeviceToDevice, st));
    HC(hipMemcpyAsync(b_amax_h.data(), b_amax, sizeof(int) * n_out, hipMemcpyDeviceToHost, st));
    HC(hipStreamSynchronize(st));
    if (track) pg_end();
    if (loopt && n <= 16)
        fprintf(stderr, "ae batch n=%d: wait-prev %.2f, pre %.2f, loop %.2f, post %.2f ms\n", n, tms(lt0, lt1), tms(lt1, gt0), tms(gt0, lt3), tms(lt3, clk::now()));
    if (x_ov_on && x_ov_n > 0) ov_kick(64);
    return b_amax_h[n_out - 1];
}

// ------------------------------------------------------------------ C API

extern "C" {

ae_engine * ae_load(const char * path, int ctx, double reserve_gib) {
    try { auto * e = new ae_engine(); e->load(path, ctx, reserve_gib); return e; }
    catch (const std::exception & ex) { fprintf(stderr, "ae_load: %s\n", ex.what()); return nullptr; }
}
int ae_step(ae_engine * e, int tok, int want_logits) {
    try { return e->step(tok, want_logits != 0); }
    catch (const std::exception & ex) { fprintf(stderr, "ae_step: %s\n", ex.what()); return -2; }
}
const float * ae_logits(ae_engine * e) {
    HC(hipMemcpy(e->logits_host.data(), e->lsel, e->n_vocab * sizeof(float), hipMemcpyDeviceToHost));
    return e->logits_host.data();
}
int ae_n_vocab(ae_engine * e) { return e->n_vocab; }
int ae_n_past(ae_engine * e) { return (int) e->history.size(); }
void ae_reset(ae_engine * e) {
    e->flush_cache_step(); e->pre_tok = -1;
    HC(hipStreamSynchronize(e->st));
    e->history.clear(); e->imgs.clear(); e->sslot = 0; e->last_nt = 0; e->last_wide = false; e->last_mega8 = false; e->last_tree = false; e->df_done = 0;
    for (auto & l : e->L) {
        if (l.recr) {
            HC(hipMemset(l.conv_state, 0, sizeof(float) * mk::NSL * (e->conv_k - 1) * (2 * e->ssm_nk * e->ssm_dk + e->ssm_nv * e->ssm_dk)));
            HC(hipMemset(l.state, 0, sizeof(float) * mk::NSL * e->ssm_nv * e->ssm_dk * e->ssm_dk));
        }
        if (l.ple) HC(hipMemset(l.ple_hist, 0, sizeof(float) * mk::NSL * (e->ple_kern - 1) * e->ple_ngram * e->hc * e->n_embd));
    }
}
int ae_verify(ae_engine * e, const int * toks, int n, int * out) {
    try { return e->verify(toks, n, out); }
    catch (const std::exception & ex) { fprintf(stderr, "ae_verify: %s\n", ex.what()); return -2; }
}
int ae_accept(ae_engine * e, int m) {
    try { e->accept(m); return 0; }
    catch (const std::exception & ex) { fprintf(stderr, "ae_accept: %s\n", ex.what()); return -2; }
}
int ae_verify_max(ae_engine * e) { return std::max({mk::TMAX, e->mega8_on ? mk::WMAX : 0, e->wide_max}); }
// wide verification counters: verifies, their ms, replays (partial accepts), their ms
void ae_wide_stats(ae_engine * e, double * out) { out[0] = (double) e->w_n; out[1] = e->w_ms; out[2] = (double) e->w_replays; out[3] = e->w_replay_ms; }
int ae_verify_select(ae_engine * e, int i) {   // logits row i of the last verify becomes the one ae_logits / ae_topk read
    if (i < 0 || i >= e->last_nt) return -1;
    if (e->last_wide) { e->lsel = e->w_logits + (size_t) i * e->n_vocab; return 0; }
    e->lsel = (float *) ((uintptr_t) e->mg.logits + (uintptr_t) i * e->mg.tsb);
    return 0;
}
void ae_free(ae_engine * e) {
    if (!e) return;
    // nothing may still run on the memory freed below: sync compute first so in->ids is valid for flush_cache_step,
    // then sync again so any async copies flush_cache_step enqueued on x_cs finish before hipFree / hipHostFree.
    (void) hipDeviceSynchronize();
    e->flush_cache_step();
    (void) hipDeviceSynchronize();
    e->P_print(e->prof_steps);
    e->trace_print();
    e->cache_print();
    e->save_counts();
    for (void * p : e->dev_allocs) (void) hipFree(p);
    for (void * p : e->host_allocs) (void) hipHostFree(p);
    delete e;
}
void ae_set_dump(ae_engine *, void (*)(ae_engine *, int)) {
    fprintf(stderr, "ae: per-layer dumps went with the graph path; compare logits instead (ampere-engine --logits, tools/engine_ref.py --logits)\n");
}
const float * ae_debug_res(ae_engine * e, float * host) {  // the hc residual [hc][n_embd]
    HC(hipStreamSynchronize(e->st));
    HC(hipMemcpy(host, e->res, sizeof(float) * e->hc * e->n_embd, hipMemcpyDeviceToHost));
    return host;
}
// Sampling walks the rows of a verify until a draft falls: the first call computes the next rows too (one
// synchronisation instead of one per row) and the later ones read them from tk_keys. Every launch that writes logits
// drops the held rows (tk_n = 0).
int ae_topk(ae_engine * e, int K, float temp, int * ids, float * logits, float * lse) {
    if (K < 1 || K > 64 || !(temp > 0.f)) return -1;
    int r = -1;
    if (e->tk_K == K && e->tk_temp == temp)
        for (int i = 0; i < e->tk_n; ++i) if (e->tk_row[i] == e->lsel) { r = i; break; }
    if (r < 0) {
        const char * base = e->last_wide ? (const char *) e->w_logits : (const char *) e->mg.logits;
        const size_t stride = e->last_wide ? (size_t) e->n_vocab * sizeof(float) : (size_t) e->mg.tsb;
        int i0 = -1;   // the row of the unaccepted verify that is selected (-1: a single row, e.g. of a step)
        if (e->last_nt > 1 && stride > 0)
            for (int i = 0; i < e->last_nt; ++i) if ((const float *) (base + (size_t) i * stride) == e->lsel) { i0 = i; break; }
        const int m = i0 < 0 ? 1 : std::min(ae_engine::TKR, e->last_nt - i0);
        e->tk_n = 0;
        for (int i = 0; i < m; ++i) {
            const float * x = i0 < 0 ? e->lsel : (const float *) (base + (size_t) (i0 + i) * stride);
            k::launch_topk(e->st, x, e->n_vocab, K, temp, e->tk_keys + 64 * i, e->tk_lse + i, e->tk_scratch);
            e->tk_row[i] = x;
        }
        HC(hipStreamSynchronize(e->st));
        e->tk_n = m; e->tk_K = K; e->tk_temp = temp; r = 0;
    }
    const unsigned long long * keys = e->tk_keys + 64 * r;
    *lse = e->tk_lse[r];
    for (int i = 0; i < K; ++i) {
        unsigned u = (unsigned) (keys[i] >> 32); u = (u & 0x80000000u) ? (u & 0x7fffffffu) : ~u;
        float v; memcpy(&v, &u, 4);
        ids[i] = (int) (0xffffffffu - (unsigned) (keys[i] & 0xffffffffull)); logits[i] = v;
    }
    return K;
}
// checkpoints of the recurrent state (host memory, ~63 MiB each for Qwen4-35B-A3B) under ids 0..4095; the attention KV
// is positional and not copied: loading one is only valid while the slot's KV still holds the same prefix (the caller
// tracks that, see ampere/native/gen.py)
int ae_state_save(ae_engine * e, int slot) {
    if (slot < 0 || slot >= 4096) return -1;
    if (slot >= (int) e->ckpt.size()) e->ckpt.resize(slot + 1);
    if (e->last_nt != 0) return -1;   // unaccepted verify tokens
    auto & c = e->ckpt[slot]; auto bufs = e->state_bufs();
    HC(hipStreamSynchronize(e->st));
    c.bufs.resize(bufs.size());
    for (size_t i = 0; i < bufs.size(); ++i) { c.bufs[i].resize(bufs[i].second); HC(hipMemcpy(c.bufs[i].data(), bufs[i].first, bufs[i].second, hipMemcpyDeviceToHost)); }
    c.history = e->history; c.imgs = e->imgs; c.df_done = e->df_done; c.ok = true;
    return 0;
}
int ae_state_load(ae_engine * e, int slot) {
    if (slot < 0 || slot >= (int) e->ckpt.size() || !e->ckpt[slot].ok) return -1;
    e->flush_cache_step(); e->pre_tok = -1; e->last_nt = 0; e->last_wide = false; e->last_mega8 = false; e->last_tree = false;
    auto & c = e->ckpt[slot]; auto bufs = e->state_bufs();
    HC(hipStreamSynchronize(e->st));
    for (size_t i = 0; i < bufs.size(); ++i) HC(hipMemcpy(bufs[i].first, c.bufs[i].data(), bufs[i].second, hipMemcpyHostToDevice));
    e->history = c.history; e->imgs = c.imgs;
    e->df_done = std::min(c.df_done, (int) e->history.size());   // the draft KV of earlier positions is still valid (see draft())
    return (int) e->history.size();
}
int ae_state_drop(ae_engine * e, int slot) {   // frees a checkpoint's host memory
    if (slot < 0 || slot >= (int) e->ckpt.size()) return -1;
    auto & c = e->ckpt[slot];
    std::vector<std::vector<uint8_t>>().swap(c.bufs); std::vector<int>().swap(c.history); c.imgs.clear(); c.ok = false;
    return 0;
}
int ae_n_ctx(ae_engine * e) { return e->ctx; }
int ae_n_slots(ae_engine * e) { return e->n_slots; }
int ae_slot_select(ae_engine * e, int slot) {
    try { e->select_slot(slot); return 0; }
    catch (const std::exception & ex) { fprintf(stderr, "ae_slot_select: %s\n", ex.what()); return -1; }
}
int ae_draft(ae_engine * e, int anchor, int n_max, int * out) {
    try { return e->draft(anchor, n_max, out); }
    catch (const std::exception & ex) { fprintf(stderr, "ae_draft: %s\n", ex.what()); return -2; }
}
int ae_draft_max(ae_engine * e) { return e->df_on ? std::min(e->df_block_max, ae_verify_max(e)) - 1 : 0; }
// draft timing: launches, total ms; and the last lattice (block positions 1 .. n, [16 ids | 16 x 16 scores] each)
void ae_draft_stats(ae_engine * e, double * out) { out[0] = (double) e->df_launches; out[1] = e->df_ms; }
int ae_draft_lattice(ae_engine * e, float * out, int n) {
    if (!e->df_on) return -1;
    const int m = std::min(n, mk::df::BMAX);
    for (int t = 0; t < m; ++t) memcpy(out + (size_t) t * mk::df::LAT, e->din->lat[t], sizeof(float) * mk::df::LAT);
    return m;
}
int ae_draft_tree(ae_engine * e, int anchor, int max_nodes, int * toks, int * parents) {
    try { return e->draft_tree(anchor, max_nodes, toks, parents); }
    catch (const std::exception & ex) { fprintf(stderr, "ae_draft_tree: %s\n", ex.what()); return -2; }
}
int ae_verify_tree(ae_engine * e, const int * toks, const int * parents, int n, int * out) {
    try { return e->verify_tree(toks, parents, n, out); }
    catch (const std::exception & ex) { fprintf(stderr, "ae_verify_tree: %s\n", ex.what()); return -2; }
}
int ae_accept_tree(ae_engine * e, const int * path, int m) {
    try { e->accept_tree(path, m); return 0; }
    catch (const std::exception & ex) { fprintf(stderr, "ae_accept_tree: %s\n", ex.what()); return -2; }
}
int ae_batch(ae_engine * e, const int * toks, int n, int n_out) {
    try { return e->batch(toks, n, n_out); }
    catch (const std::exception & ex) { fprintf(stderr, "ae_batch: %s\n", ex.what()); return -2; }
}
int ae_batch_max(ae_engine * e) { return e->nb; }
double ae_progress(ae_engine * e) { return e->progress(); }
int ae_image(ae_engine * e, int pos, int gw, int gh, const float * emb) {
    try { e->add_image(pos, gw, gh, emb); return 0; }
    catch (const std::exception & ex) { fprintf(stderr, "ae_image: %s\n", ex.what()); return -2; }
}
int ae_n_embd(ae_engine * e) { return e->n_embd; }
int ae_batch_argmax(ae_engine * e, int * out) {
    for (int i = 0; i < e->b_last_out; ++i) out[i] = e->b_amax_h[i];
    return e->b_last_out;
}
int ae_batch_select(ae_engine * e, int i) {   // logits row i of the last batch becomes the one ae_logits / ae_topk read
    if (i < 0 || i >= e->b_last_out) return -1;
    e->lsel = e->b_logits + (size_t) i * e->n_vocab;
    return 0;
}
// Runs the pending cache bookkeeping first, so only the thread that drives the engine may call this.
void ae_stats(ae_engine * e, double * out) {
    e->flush_cache_step();
    out[0] = (double) e->x_hits; out[1] = (double) e->x_miss; out[2] = (double) e->x_prom; out[3] = e->x_steps; out[4] = e->n_hot; out[5] = e->n_cold;
}
// cumulative launch timing (milliseconds): out[0] launches, out[1] kernel wait, out[2] input gathering, out[3] cache
// bookkeeping, then per token count i = 1..TMAX: out[2 + 2i] launches, out[3 + 2i] kernel wait. Writes at most n values
// and returns how many there are.
int ae_timing(ae_engine * e, double * out, int n) {
    double v[4 + 2 * mk::WMAX];
    v[0] = (double) e->st_n; v[1] = 1e3 * e->st_t[2]; v[2] = 1e3 * e->st_t[0]; v[3] = 1e3 * e->st_t[3];
    for (int i = 0; i < mk::WMAX; ++i) { v[4 + 2 * i] = (double) e->nt_n[i]; v[5 + 2 * i] = 1e3 * e->nt_t[i]; }
    const int m = (int) (sizeof(v) / sizeof(v[0]));
    for (int i = 0; i < std::min(n, m); ++i) out[i] = v[i];
    return m;
}
// PCI address of the engine's GPU ("0000:03:00.0"), for clock readings from sysfs
int ae_pci_bus_id(ae_engine *, char * buf, int n) {
    if (hipDeviceGetPCIBusId(buf, n, 0) != hipSuccess) { if (n > 0) buf[0] = 0; return -1; }
    return 0;
}
void ae_info(ae_engine * e, double * out) {  // dense GiB, bank GiB, cold GiB, hot experts, cold experts, experts used per token
    out[0] = e->dev_bytes / 1073741824.0; out[1] = e->bank_bytes / 1073741824.0; out[2] = e->cold_bytes / 1073741824.0;
    out[3] = e->n_hot; out[4] = e->n_cold; out[5] = e->n_used;
}

}  // extern "C"
