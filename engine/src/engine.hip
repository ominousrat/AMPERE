// AMPERE engine: a model-specific HIP inference engine for Qwen4-35B-A3B (qwen4exp) on RDNA4.
// No ggml / llama.cpp at runtime. See docs/decisions/ADR-0002-custom-hip-engine.md.
#include "engine.hpp"
#include "gguf.hpp"
#include "kernels.hpp"
#include "mega.hpp"
#include "hostquant.hpp"
#include "batch.hpp"

#include <algorithm>
#include <sys/mman.h>
#include <chrono>
#include <cmath>
#include <map>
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
    __half * kc = nullptr, * vc = nullptr;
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
    int n_head = 16, n_kv = 2, head_dim = 256, n_rot = 64, ssm_nk = 16, ssm_nv = 32, ssm_dk = 128, conv_k = 4, hc_lo = 256;
    float eps = 1e-6f, rope_base = 1e7f;
    int ctx = 4096, attn_splits = 16;
    // ple
    int ple_layer = 1, ple_ngram = 3, ple_per_gram = 8, ple_heads = 16, ple_dim = 128, ple_kern = 4; int64_t ple_eos = 0;
    std::vector<int64_t> ple_mult, ple_off, ple_vocab;
    const gguf::Tensor * t_ple = nullptr, * t_embd = nullptr;
    std::vector<int> history;  // tokens fed so far (for the PLE n-grams)

    std::vector<Layer> L;
    float * hc_head_norm = nullptr; Mat head_down, head_up, output;

    // scratch
    float * res, * xn, * li_a, * li_f, * gate, * xm, * big, * conv_out, * gdn_o, * gdn_out, * blk_out, * qbuf, * part, * attn_out;
    float * logits_r, * wts, * h, * ffn_out, * logits; int * ids; unsigned * counts;
    Inputs * in = nullptr; Inputs * in_d = nullptr;
    std::vector<float> logits_host;
    unsigned long long * tk_keys = nullptr; float * tk_lse = nullptr; void * tk_scratch = nullptr;
    struct Ckpt { std::vector<std::vector<uint8_t>> bufs; std::vector<int> history; bool ok = false; };
    std::vector<Ckpt> ckpt = std::vector<Ckpt>(8);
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
    float * f32(const std::string & name) {
        const auto & t = f.need(name);
        if (t.type != gguf::F32) throw std::runtime_error(name + " is not F32");
        return (float *) dupload(t.data, t.nbytes);
    }
    // stack tensors with the same type and row length into one device matrix
    Mat mat(std::initializer_list<std::string> names) {
        Mat m; size_t tot = 0; std::vector<const gguf::Tensor *> ts;
        for (auto & n : names) { ts.push_back(&f.need(n)); }
        m.type = ts[0]->type; m.K = (int) ts[0]->ne[0]; m.rb = gguf::row_bytes(m.type, m.K);
        for (auto * t : ts) {
            if ((int) t->type != m.type || t->ne[0] != m.K) throw std::runtime_error("cannot stack " + t->name);
            tot += t->nbytes; m.rows += (int) t->nrows();
        }
        HC(hipMalloc(&m.d, tot)); dev_allocs.push_back(m.d); dev_bytes += tot;
        size_t o = 0;
        for (auto * t : ts) { HC(hipMemcpy(m.d + o, t->data, t->nbytes, hipMemcpyHostToDevice)); o += t->nbytes; }
        return m;
    }
    MatG matg(std::initializer_list<std::string> names) {
        MatG g; std::vector<std::string> run; int rt = -1;
        auto flush = [&]() {
            if (run.empty()) return;
            if (g.n == 4) throw std::runtime_error("too many type segments in a stacked matrix");
            Mat m; size_t tot = 0; std::vector<const gguf::Tensor *> ts;
            for (auto & n : run) ts.push_back(&f.need(n));
            m.type = ts[0]->type; m.K = (int) ts[0]->ne[0]; m.rb = gguf::row_bytes(m.type, m.K);
            for (auto * t : ts) { tot += t->nbytes; m.rows += (int) t->nrows(); }
            HC(hipMalloc(&m.d, tot)); dev_allocs.push_back(m.d); dev_bytes += tot;
            size_t o = 0;
            for (auto * t : ts) { HC(hipMemcpy(m.d + o, t->data, t->nbytes, hipMemcpyHostToDevice)); o += t->nbytes; }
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
    void mvg(const MatG & m, const float * x, float * y) {
        int off = 0;
        for (int i = 0; i < m.n; ++i) { mv(m.m[i], x, y + off); off += m.m[i].rows; }
    }
    void mv(const Mat & m, const float * x, float * y, float alpha = 1.f, int accum = 0, int silu_x = 0, int rows = -1) {
        k::launch_matvec(st, m.type, m.d, m.rb, m.K, x, y, rows < 0 ? m.rows : rows, alpha, accum, silu_x);
    }

    void load(const std::string & path, int ctx_, double reserve_gib);
    void validate_types();
    void gtt_check(size_t pin_bytes);
    void place_experts(double reserve_gib);
    // adaptive expert cache (megakernel path): VRAM slots + pinned slots, moves applied between steps
    struct Pend { int id, vs, victim, ps, stage; hipEvent_t ev; };
    size_t x_per = 0, x_sg = 0, x_chunk = 1; std::vector<uint8_t *> x_bank; uint8_t * x_cold_h = nullptr, * x_cold_d = nullptr;
    std::vector<int> x_vslot, x_pslot; std::vector<char> x_busy; std::vector<float> x_score; std::vector<int> x_spare, x_spare_next; std::vector<Pend> x_pend;
    std::vector<hipEvent_t> x_events; hipStream_t x_cs = nullptr; bool x_on = false; int x_inflight = 64; float x_decay = 0.99f, x_hyst = 0.0f;
    long x_hits = 0, x_miss = 0, x_prom = 0; int x_steps = 0;
    uint8_t * x_vptr(int s) const { return x_bank[s / x_chunk] + (s % x_chunk) * x_per; }
    void x_upd(int id, const uint8_t * base) {
        if (in->n_upd >= 64) throw std::runtime_error("expert table update overflow");
        in->upd[in->n_upd++] = mk::TabUpd{id / n_expert, id % n_expert, (unsigned long long) base};
    }
    void cache_step(int nt = 1);
    int prefetch_on = getenv("AE_PREFETCH") ? atoi(getenv("AE_PREFETCH")) : 1;
    double st_t[4] = {}; long st_n = 0;   // host time per step: inputs, launch, kernel wait, cache bookkeeping
    double nt_t[mk::TMAX] = {}; long nt_n[mk::TMAX] = {};   // kernel wait and launches by token count (ae_timing)
    void cache_print() const {
        if (x_hits + x_miss) fprintf(stderr, "ae: expert cache %.1f%% hits (%.1f misses/token), %ld promotions\n",
                                     100.0 * x_hits / (x_hits + x_miss), (double) x_miss / std::max(1, x_steps), x_prom);
        if (st_n) fprintf(stderr, "ae: host us/step: inputs %.1f, launch %.1f, kernel wait %.1f, cache %.1f\n", 1e6 * st_t[0] / st_n,
                          1e6 * st_t[1] / st_n, 1e6 * st_t[2] / st_n, 1e6 * st_t[3] / st_n);
    }
    void record(bool head);
    void build_graphs();
    void build_mega();
    std::vector<double> tr_sum = std::vector<double>(32, 0.0); std::vector<long> tr_n = std::vector<long>(32, 0); int tr_steps = 0;
    unsigned long long * trace_h = nullptr;
    static constexpr size_t TRN = 4096 + 2048 * 256;
    std::vector<double> tr_amin = std::vector<double>(32, 0.0), tr_amax = tr_amin, tr_amean = tr_amin;
    std::vector<long> tr_last = std::vector<long>(256, 0);
    std::vector<int> lay_miss = std::vector<int>(64, 0);
    double tr_mt[6] = {}; long tr_mn[6] = {}; double tr_dint[20 * 12] = {};
    void trace_collect() {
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
        ++tr_steps;
    }
    void trace_print() {
        if (!tr_steps) return;
        static const char * nm[] = {"start", "ple", "hc_down_attn", "hc_up_attn", "gdn_qkvz", "gdn_core", "gdn_out", "attn_qkv", "attn_prep",
                                    "attn_split", "attn_out", "hc_down_ffn", "hc_up_ffn", "router", "topk+gate_up", "down", "head_hc_down",
                                    "head_hc_up", "output"};
        double tot = 0; for (int i = 0; i < 19; ++i) tot += tr_sum[i];
        fprintf(stderr, "ae trace (%d steps, %.3f ms/step):\n", tr_steps, tot / tr_steps / 1000);
        for (int i = 0; i < 19; ++i) if (tr_n[i]) fprintf(stderr, "  %-14s %7.3f ms/step %5.1f%%  %6.2f us/phase\n", nm[i], tr_sum[i] / tr_steps / 1000,
                                                       100 * tr_sum[i] / tot, tr_sum[i] / tr_n[i]);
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
    void set_inputs(int tok);
    int step(int tok, bool head);
    void launch(const int * toks, int nt, bool head);
    int verify(const int * toks, int n, int * out);
    void accept(int m);
    int ple_row_ids(int tok, const int * hist, int n_hist, int64_t * rows) const;
    void gather_inputs(const int * toks, int n, float * emb, float * ple);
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
    int batch(const int * toks, int n, int n_out);
    void save_counts();
    std::string counts_path() const;
};

std::string ae_engine::counts_path() const {
    std::string b = model_path.substr(model_path.find_last_of('/') + 1);
    auto p = b.find("-00001-of-"); if (p != std::string::npos) b = b.substr(0, p);
    if (b.size() > 5 && b.substr(b.size() - 5) == ".gguf") b = b.substr(0, b.size() - 5);
    const char * home = getenv("HOME");
    return std::string(home ? home : ".") + "/.cache/ampere/engine-" + b + "-counts.bin";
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
    ctx = ctx_;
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
            l.kc = dalloc<__half>((size_t) ctx * n_kv * head_dim); l.vc = dalloc<__half>((size_t) ctx * n_kv * head_dim);
        }
        l.router = mat({p + "ffn_gate_inp.weight", p + "ffn_gate_inp_shexp.weight"});
        l.sh_gate = mat({p + "ffn_gate_shexp.weight"}); l.sh_up = mat({p + "ffn_up_shexp.weight"}); l.sh_down = mat({p + "ffn_down_shexp.weight"});
        if (l.ple) {
            l.ple_kv = mat({p + "ple_key.weight", p + "ple_value.weight"});
            l.ple_nk = f32(p + "ple_norm_key.weight"); l.ple_nq = f32(p + "ple_norm_query.weight"); l.ple_nc = f32(p + "ple_norm_conv.weight");
            const auto & cw = f.need(p + "ple_conv1d.weight");
            if (cw.type != gguf::F16) throw std::runtime_error("ple_conv1d is not F16");
            l.ple_cw = (__half *) dupload(cw.data, cw.nbytes);
            l.ple_hist = dalloc<float>((size_t) mk::NSL * (ple_kern - 1) * ple_ngram * hc * n_embd);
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
    HC(hipHostMalloc((void **) &in, sizeof(Inputs), hipHostMallocMapped)); memset(in, 0, sizeof(Inputs));
    HC(hipHostGetDevicePointer((void **) &in_d, in, 0));
    logits_host.resize(n_vocab);
    tk_keys = dalloc<unsigned long long>(64); tk_lse = dalloc<float>(1);
    tk_scratch = dalloc<uint8_t>((size_t) ((n_vocab + 1023) / 1024 + 2) * 64 * 8 * 2 + (size_t) ((n_vocab + 1023) / 1024) * 8);

    const double t1 = now();
    {   // batched-path scratch before the expert bank takes the rest of the VRAM
        const int ub = getenv("AE_UBATCH") ? atoi(getenv("AE_UBATCH")) : 1024;   // 1024: ~1000 t/s prefill, ~0.25 GiB of expert bank
        if (ub > 0) alloc_batch(ub);
    }
    place_experts(reserve_gib);
    validate_types();
    fprintf(stderr, "ae: dense %.2f GiB in %.1fs, experts %d in VRAM (%.2f GiB) + %d pinned (%.2f GiB) in %.1fs\n",
            dev_bytes / 1073741824.0, t1 - t0, n_hot, bank_bytes / 1073741824.0, n_cold, cold_bytes / 1073741824.0, now() - t1);
    prof = getenv("AE_PROFILE") != nullptr;
    const char * mode = getenv("AE_MODE");
    // the per-op graph path cannot follow the state ring (multi-token launches); per-phase timing: AE_TRACE, AE_BPROF
    if ((mode && strcmp(mode, "graph") == 0) || prof) throw std::runtime_error("AE_MODE=graph / AE_PROFILE were removed: use AE_TRACE=1 or AE_BPROF=1");
    use_mega = true; use_graph = false;
    build_mega();
}

// every matrix must have a quant type the megakernel phase it runs in can read (unsupported types used to be skipped silently)
void ae_engine::validate_types() {
    auto in = [](int t, std::initializer_list<int> ok) { for (int o : ok) if (o == t) return true; return false; };
    const auto dense = {(int) k::F32, (int) k::BF16, (int) k::Q8_0, (int) k::Q4_K, (int) k::Q5_K, (int) k::Q6_K, (int) k::IQ4_XS};
    std::string bad;
    auto chk = [&](const char * what, int il, int t, std::initializer_list<int> ok) {
        if (!in(t, ok)) bad += std::string(" ") + what + "@" + std::to_string(il) + "=type" + std::to_string(t);
    };
    for (int il = 0; il < n_layer; ++il) {
        const Layer & l = L[il];
        chk("hc_attn_down_inject", il, l.hc_attn_di.type, dense); chk("hc_ffn_down_inject", il, l.hc_ffn_di.type, dense);
        chk("hc_attn_up", il, l.hc_attn_up.type, {k::Q4_K, k::Q5_K, k::Q6_K, k::IQ4_XS, k::Q8_0});
        chk("hc_ffn_up", il, l.hc_ffn_up.type, {k::Q4_K, k::Q5_K, k::Q6_K, k::IQ4_XS, k::Q8_0});
        if (l.recr) { for (int i = 0; i < l.qkvz_ba.n; ++i) chk("qkvz_ba", il, l.qkvz_ba.m[i].type, dense); chk("ssm_out", il, l.ssm_out.type, dense); }
        else { for (int i = 0; i < l.wqkv.n; ++i) chk("wqkv", il, l.wqkv.m[i].type, dense); chk("attn_output", il, l.wo.type, dense); }
        chk("router", il, l.router.type, dense);
        chk("ffn_gate_up_exps", il, l.te_gu, {k::Q4_K, k::Q5_K, k::Q6_K, k::IQ4_XS});
        chk("ffn_down_exps", il, l.te_d, {k::Q4_K, k::Q5_K, k::Q6_K, k::IQ4_XS});
        chk("ffn_gate_shexp", il, l.sh_gate.type, {k::Q8_0, k::Q4_K, k::Q5_K, k::Q6_K});
        if (l.sh_up.type != l.sh_gate.type) bad += " ffn_up_shexp/ffn_gate_shexp types differ@" + std::to_string(il);
        chk("ffn_down_shexp", il, l.sh_down.type, {k::Q8_0, k::Q4_K, k::Q5_K, k::Q6_K});
        if (l.ple) chk("ple_kv", il, l.ple_kv.type, dense);
    }
    chk("output_hc_down", -1, head_down.type, dense);
    chk("output_hc_up", -1, head_up.type, {k::Q4_K, k::Q5_K, k::Q6_K, k::IQ4_XS, k::Q8_0});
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

    // score: own usage counts if saved, else the llama.cpp GPU-mode hot map, else expert order
    std::vector<double> score((size_t) n_layer * n_expert, 0.0);
    {
        const char * hot = getenv("AE_HOT_MAP");
        FILE * fc = hot ? nullptr : fopen(counts_path().c_str(), "rb"); bool ok = false;
        if (fc) {
            int32_t hdr[3];
            if (fread(hdr, 4, 3, fc) == 3 && hdr[0] == 0x41454354 && hdr[1] == n_layer && hdr[2] == n_expert) {
                std::vector<uint32_t> c((size_t) n_layer * n_expert);
                if (fread(c.data(), 4, c.size(), fc) == c.size()) { for (size_t i = 0; i < c.size(); ++i) score[i] = c[i]; ok = true; }
            }
            fclose(fc);
        }
        if (!ok && hot) {
            FILE * fh = fopen(hot, "rb");
            int32_t hdr[3];
            if (fh && fread(hdr, 4, 3, fh) == 3 && hdr[0] == 0x4d4f4543 && hdr[2] == n_expert) {
                std::vector<int32_t> row(n_expert);
                for (int il = 0; il < std::min<int>(hdr[1], n_layer); ++il)
                    if (fread(row.data(), 4, n_expert, fh) == (size_t) n_expert)
                        for (int e = 0; e < n_expert; ++e) score[(size_t) il * n_expert + e] = row[e] >= 0 ? 1.0 : 0.0;
                ok = true;
            }
            if (fh) fclose(fh);
        }
        fprintf(stderr, "ae: expert ranking from %s\n", !ok ? "nothing (no counts / hot map)" : hot ? hot : counts_path().c_str());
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
    const long spare = x_on ? std::min<long>(nh / 4, getenv("AE_CACHE_SPARE") ? atol(getenv("AE_CACHE_SPARE")) : 128) : 0;
    if (getenv("AE_CACHE_INFLIGHT")) x_inflight = atoi(getenv("AE_CACHE_INFLIGHT"));
    if (getenv("AE_CACHE_DECAY")) x_decay = (float) atof(getenv("AE_CACHE_DECAY"));
    if (getenv("AE_CACHE_HYST")) x_hyst = (float) atof(getenv("AE_CACHE_HYST"));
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
    long ih = 0, ic = 0;
    std::vector<uint8_t> stage(per);
    for (int il = 0; il < n_layer; ++il) {
        const size_t sg = tg[il]->nbytes / n_expert, sd = td[il]->nbytes / n_expert;
        for (int e = 0; e < n_expert; ++e) {
            uint8_t * dst_d;
            const bool is_hot = hot[(size_t) il * n_expert + e];
            if (is_hot) { x_vslot[(size_t) il * n_expert + e] = (int) ih; dst_d = bank[ih / chunk_n] + (ih % chunk_n) * per; ++ih; }
            else { x_pslot[(size_t) il * n_expert + e] = (int) ic; dst_d = cold_d + ic * per; }
            if (is_hot) {
                memcpy(stage.data(), tg[il]->data + e * sg, sg); memcpy(stage.data() + sg, tu[il]->data + e * sg, sg);
                memcpy(stage.data() + 2 * sg, td[il]->data + e * sd, sd);
                HC(hipMemcpy(dst_d, stage.data(), 2 * sg + sd, hipMemcpyHostToDevice));
            } else {
                uint8_t * dst_h = cold + ic * per; ++ic;
                memcpy(dst_h, tg[il]->data + e * sg, sg); memcpy(dst_h + sg, tu[il]->data + e * sg, sg);
                memcpy(dst_h + 2 * sg, td[il]->data + e * sd, sd);
            }
            gt[e] = dst_d; ut[e] = dst_d + sg; dt[e] = dst_d + 2 * sg;
        }
        L[il].gtab = (const uint8_t **) dupload(gt.data(), n_expert * sizeof(void *));
        L[il].utab = (const uint8_t **) dupload(ut.data(), n_expert * sizeof(void *));
        L[il].dtab = (const uint8_t **) dupload(dt.data(), n_expert * sizeof(void *));
    }
    x_per = per; x_sg = tg[0]->nbytes / n_expert; x_chunk = chunk_n; x_bank = bank; x_cold_h = cold; x_cold_d = cold_d;
    if (x_on) { HC(hipStreamCreateWithFlags(&x_cs, hipStreamNonBlocking)); }
}

// between steps: score the experts the step routed to, finish/start moves between the pinned and the VRAM slots
void ae_engine::cache_step(int nt) {
    ++x_steps;
    in->n_upd = 0;
    for (auto & s : x_score) s *= x_decay;
    std::vector<int> cold_used;
    for (int tt = 0; tt < nt; ++tt)
    for (int il = 0; il < n_layer; ++il)
        for (int j = 0; j < n_used; ++j) {
            const int id = il * n_expert + in->ids[tt][il * 8 + j];
            x_score[id] += 1.0f;
            if (x_vslot[id] >= 0) ++x_hits; else { ++x_miss; cold_used.push_back(id); }
            if (j == 0) lay_miss[il] = 0;
            if (x_vslot[id] < 0) ++lay_miss[il];
        }
    if (!x_on) return;
    // slots freed by the moves applied in the last step can be reused now
    for (int s : x_spare_next) x_spare.push_back(s);
    x_spare_next.clear();
    auto victim = [&](int except) {
        int best = -1; float bs = 1e30f;
        for (size_t id = 0; id < x_vslot.size(); ++id) {
            if (x_vslot[id] < 0 || (int) id == except) continue;
            if (!x_busy[id] && x_score[id] < bs) { bs = x_score[id]; best = (int) id; }
        }
        return best;
    };
    for (size_t i = 0; i < x_pend.size();) {
        Pend & p = x_pend[i];
        if (in->n_upd >= 60) break;   // the step applies at most 64 table moves
        if (hipEventQuery(p.ev) != hipSuccess) { ++i; continue; }
        if (p.stage == 0) {                       // copy into VRAM done: switch the expert, send a victim to its pinned slot
            x_upd(p.id, x_vptr(p.vs)); x_vslot[p.id] = p.vs;
            p.ps = x_pslot[p.id]; x_pslot[p.id] = -1;
            p.victim = victim(p.id);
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
    if (cold_used.empty()) return;
    std::sort(cold_used.begin(), cold_used.end(), [&](int a, int b) { return x_score[a] > x_score[b]; });
    cold_used.erase(std::unique(cold_used.begin(), cold_used.end()), cold_used.end());
    float min_hot = 1e30f;
    for (size_t id = 0; id < x_vslot.size(); ++id) if (x_vslot[id] >= 0) min_hot = std::min(min_hot, x_score[id]);
    for (int id : cold_used) {
        if ((int) x_pend.size() >= x_inflight || x_spare.empty()) break;
        if (x_score[id] <= min_hot * (1.0f + x_hyst)) break;
        if (x_busy[id] || x_pslot[id] < 0) continue;
        Pend p{}; p.id = id; x_busy[id] = 1; p.vs = x_spare.back(); x_spare.pop_back(); p.stage = 0;
        if (x_events.empty()) { hipEvent_t ev; HC(hipEventCreateWithFlags(&ev, hipEventDisableTiming)); x_events.push_back(ev); }
        p.ev = x_events.back(); x_events.pop_back();
        HC(hipMemcpyAsync(x_vptr(p.vs), x_cold_h + (size_t) x_pslot[id] * x_per, x_per, hipMemcpyHostToDevice, x_cs));
        HC(hipEventRecord(p.ev, x_cs));
        x_pend.push_back(p);
    }
}

// one decode step; the head (final mixer, output matrix, argmax) only when the token's logits are needed
void ae_engine::record(bool head) {
    const int n = n_embd;
    P("hc_init"); k::launch_hc_init(st, res, in_d->emb[0], n, hc);
    for (int il = 0; il < n_layer; ++il) {
        Layer & l = L[il];
        const float * prev_out = il == 0 ? nullptr : ffn_out;
        if (l.ple) {
            P("ple"); k::launch_hc_post(st, res, prev_out, li_f + hc_lo, n, hc);
            mv(l.ple_kv, in_d->ple[0], big);
            k::launch_ple(st, res, big, l.ple_nk, l.ple_nq, l.ple_nc, l.ple_cw, l.ple_hist, n, hc, ple_kern, ple_ngram, eps);
            prev_out = nullptr;
        }
        P("hc_pre"); k::launch_hc_pre(st, res, prev_out, li_f + hc_lo, l.hc_attn_norm, xn, n, hc, eps);
        P("hc_down"); mv(l.hc_attn_di, xn, li_a, 1.0f / hc);
        P("hc_up"); mv(l.hc_attn_up, li_a, gate, 1.f, 0, 1);
        P("hc_mix"); k::launch_hc_mix_out(st, xn, gate, xm, n, hc);
        if (l.recr) {
            const int nqk = ssm_nk * ssm_dk, nv = ssm_nv * ssm_dk, nch = 2 * nqk + nv;
            P("gdn_qkvz"); mvg(l.qkvz_ba, xm, big);
            P("gdn_core"); k::launch_ssm_conv(st, big, l.conv_state, l.conv_w, conv_out, nch);
            k::launch_gdn(st, conv_out, big + nch + nv, l.dt, l.ssm_a, l.state, gdn_o, big + nch, l.ssm_norm, gdn_out, ssm_nk, ssm_nv, eps);
            P("gdn_out"); mv(l.ssm_out, gdn_out, blk_out);
        } else {
            P("attn_qkv"); mvg(l.wqkv, xm, big);
            P("attn_core"); k::launch_attn(st, big, l.q_norm, l.k_norm, qbuf, l.kc, l.vc, &in_d->pos, part, attn_out, n_head, n_kv, head_dim, n_rot,
                           rope_base, eps, attn_splits);
            P("attn_out"); mv(l.wo, attn_out, blk_out);
        }
        P("hc_pre"); k::launch_hc_pre(st, res, blk_out, li_a + hc_lo, l.hc_ffn_norm, xn, n, hc, eps);
        P("hc_down"); mv(l.hc_ffn_di, xn, li_f, 1.0f / hc);
        P("hc_up"); mv(l.hc_ffn_up, li_f, gate, 1.f, 0, 1);
        P("hc_mix"); k::launch_hc_mix_out(st, xn, gate, xm, n, hc);
        P("router"); mv(l.router, xm, logits_r);
        P("topk"); k::launch_moe_topk(st, logits_r, n_expert, n_used, ids, wts, counts + (size_t) il * n_expert);
        P("moe_gate_up"); k::launch_moe_gate_up(st, l.te_gu, l.sh_gate.type, l.gtab, l.utab, l.sh_gate.d, l.sh_up.d, ids, xm, h, n_ff_exp, l.rbe_gu, l.sh_gate.rb, n_used);
        P("moe_down"); k::launch_moe_down(st, l.te_d, l.sh_down.type, l.dtab, l.sh_down.d, ids, wts, h, ffn_out, n_ff_exp, n, l.rbe_d, l.sh_down.rb, n_used);
        if (dump_layer) dump_layer(this, il);
    }
    if (!head) return;  // prompt tokens: the residual restarts from the embedding at the next token
    P("head_mix"); k::launch_hc_pre(st, res, ffn_out, li_f + hc_lo, hc_head_norm, xn, n, hc, eps);
    mv(head_down, xn, li_a, 1.0f / hc);
    mv(head_up, li_a, gate, 1.f, 0, 1);
    k::launch_hc_mix_out(st, xn, gate, xm, n, hc);
    P("output"); mv(output, xm, logits);
    P("argmax");
    k::launch_argmax(st, logits, n_vocab, &in_d->tok[0]);
}

void ae_engine::build_graphs() {
    for (int hd = 0; hd < 2; ++hd) {
        hipGraph_t g;
        HC(hipStreamBeginCapture(st, hipStreamCaptureModeRelaxed));
        record(hd == 1);
        HC(hipStreamEndCapture(st, &g));
        HC(hipGraphInstantiate(hd ? &g_full : &g_nohead, g, nullptr, nullptr, 0));
        HC(hipGraphDestroy(g));
    }
}


static mk::MatD md(const Mat & m) { return mk::MatD{m.d, m.type, m.K, m.rows, (unsigned) m.rb}; }
static mk::MatS mds(const MatG & g) { mk::MatS s{}; s.n = g.n; for (int i = 0; i < g.n; ++i) s.m[i] = md(g.m[i]); return s; }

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
        d.router = md(l.router); d.sh_gate = md(l.sh_gate); d.sh_up = md(l.sh_up); d.sh_down = md(l.sh_down);
        d.te_gu = l.te_gu; d.te_d = l.te_d; d.rbe_gu = (unsigned) l.rbe_gu; d.rbe_d = (unsigned) l.rbe_d;
        d.e_sg = (unsigned) (f.need("blk." + std::to_string(il) + ".ffn_gate_exps.weight").nbytes / n_expert);
        d.gtab = l.gtab; d.utab = l.utab; d.dtab = l.dtab;
        d.ple_kv = md(l.ple_kv); d.ple_nk = l.ple_nk; d.ple_nq = l.ple_nq; d.ple_nc = l.ple_nc; d.ple_cw = l.ple_cw; d.ple_hist = l.ple_hist;
    }
    Ld = (mk::LayerD *) dupload(ld.data(), ld.size() * sizeof(mk::LayerD));
    res1 = dalloc<float>(hc * n_embd); ple_kv = dalloc<float>(hc * n_embd + n_embd);
    moe_w = dalloc<float>(n_used + 1); moe_ids = dalloc<int>(n_used);
    amax = dalloc<unsigned long long>(1); bar = dalloc<unsigned>(1);
    mk::Glob & g = mg;
    g.n_layer = n_layer; g.n_expert = n_expert; g.n_used = n_used; g.n_head = n_head; g.n_kv = n_kv; g.n_rot = n_rot;
    g.nk = ssm_nk; g.nv = ssm_nv; g.n_vocab = n_vocab; g.attn_splits = attn_splits; g.ple_kern = ple_kern; g.ple_dil = ple_ngram;
    g.eps = eps; g.rope_base = rope_base; g.L = Ld;
    g.head_down = md(head_down); g.head_up = md(head_up); g.output = md(output); g.head_norm = hc_head_norm;
    {   // per-token scratch arena: token t's buffers at + t * tsb
        size_t off = 0;
        std::vector<std::pair<void **, size_t>> lay;
        auto F = [&](float *& p, size_t n) { lay.push_back({(void **) &p, n * 4}); };
        F(g.res0, hc * n_embd); F(g.res1, hc * n_embd); F(g.xn, hc * n_embd); F(g.li_a, hc_lo + hc); F(g.li_f, hc_lo + hc); F(g.li_s, 256);
        F(g.xm, n_embd); F(g.big, 16384); F(g.gdn_o, ssm_nv * ssm_dk); F(g.blk_out, n_embd); F(g.qbuf, n_head * head_dim);
        F(g.part, (size_t) n_head * attn_splits * (head_dim + 2)); F(g.logits_r, n_expert + 1); F(g.h, (n_used + 1) * 2 * n_ff_exp);
        F(g.ffn_out, n_embd); F(g.logits, n_vocab); F(g.ple_kv, hc * n_embd + n_embd); F(g.moe_w, n_used + 1);
        lay.push_back({(void **) &g.moe_ids, sizeof(int) * n_used}); lay.push_back({(void **) &g.attn_cnt, sizeof(int) * 64});
        lay.push_back({(void **) &g.amax, 8});
        std::vector<size_t> offs;
        for (auto & e : lay) { offs.push_back(off); off += (e.second + 255) / 256 * 256; }
        g.tsb = off;
        uint8_t * arena = dalloc<uint8_t>(off * mk::TMAX);
        HC(hipMemset(arena, 0, off * mk::TMAX));
        for (size_t i = 0; i < lay.size(); ++i) *lay[i].first = arena + offs[i];
        if (getenv("AE_DEBUG")) fprintf(stderr, "ae: token arena %p, %zu bytes/token x %d\n", (void *) arena, off, mk::TMAX);
        logits = g.logits; lsel = logits;   // token 0's logits are the ones sampling reads after a step
    }
    g.exp_sg = (unsigned) x_sg;
    g.counts = counts; g.bar = bar; g.in = in_d;
    g.deadline = (unsigned long long) (getenv("AE_DEADLINE_MS") ? atof(getenv("AE_DEADLINE_MS")) : 2000.0) * 100000ull;   // 100 MHz clock
    hipDeviceProp_t pr; HC(hipGetDeviceProperties(&pr, 0));
    const int per_cu = mk::max_blocks_per_cu();
    // leave room for the desktop's own waves: a block that cannot become resident would stall every grid barrier
    // measured on the RX 9060 XT (16 WGPs, 4 fit): 32 -> 84, 40 -> 86.5, 48 -> 84.5 t/s; 56+ were not all co-resident with the desktop
    int want = getenv("AE_BLOCKS") ? atoi(getenv("AE_BLOCKS")) : pr.multiProcessorCount * std::clamp(2 * per_cu - 3, 2, 5) / 2;
    mega_blocks = std::max(1, std::min(want, pr.multiProcessorCount * per_cu));
    if (getenv("AE_TRACE")) { g.trace = dalloc<unsigned long long>(TRN); HC(hipHostMalloc((void **) &trace_h, TRN * 8, 0)); }
    fprintf(stderr, "ae: megakernel %d blocks (%d CUs, %d blocks/CU fit)\n", mega_blocks, pr.multiProcessorCount, per_cu);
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

// embedding and PLE rows of n tokens following the history, dequantized into emb[n][E] / ple[n][heads*dim]
void ae_engine::gather_inputs(const int * toks, int n, float * emb, float * ple) {
    const size_t rb = gguf::row_bytes(t_ple->type, ple_dim), erb = gguf::row_bytes(t_embd->type, n_embd);
    std::vector<int> h(history.begin() + std::max<long>(0, (long) history.size() - ple_ngram), history.end());
    const int h0 = (int) h.size();
    for (int i = 0; i < n; ++i) if (toks[i] < 0 || toks[i] >= n_vocab) throw std::runtime_error("token out of range");
    h.insert(h.end(), toks, toks + n);
    std::vector<int64_t> rows((size_t) n * 64);
    std::vector<int> nr(n);
    for (int i = 0; i < n; ++i) nr[i] = ple_row_ids(toks[i], h.data(), h0 + i, rows.data() + (size_t) i * 64);
    // the table (11+ GiB) is mostly not in the page cache: start all the reads at once instead of faulting them in one by one
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < nr[i]; ++j) {
            const uintptr_t a = (uintptr_t) (t_ple->data + (size_t) rows[(size_t) i * 64 + j] * rb), pg = a & ~(uintptr_t) 4095;
            madvise((void *) pg, a + rb - pg, MADV_WILLNEED);
        }
    for (int i = 0; i < n; ++i) {
        hq::deq_row(t_embd->type, t_embd->data + (size_t) toks[i] * erb, emb + (size_t) i * n_embd, n_embd);
        for (int j = 0; j < nr[i]; ++j)
            hq::deq_row(t_ple->type, t_ple->data + (size_t) rows[(size_t) i * 64 + j] * rb, ple + (size_t) i * ple_heads * ple_dim + j * ple_dim, ple_dim);
    }
}

// one megakernel launch over toks[0..nt) (nt <= mk::TMAX) from the current slot; the history and slot are advanced by
// the caller (step: 1 token; verify: provisional, see accept)
void ae_engine::launch(const int * toks, int nt, bool head) {
    if ((int) history.size() + nt > ctx) throw std::runtime_error("context full");
    const double ts0 = now();
    gather_inputs(toks, nt, &in->emb[0][0], &in->ple[0][0]);
    in->pos = (int) history.size(); in->nt = nt; in->slot = sslot;
    mg.want_head = head ? 1 : 0;
    mg.prefetch = prefetch_on;
    const double ts1 = now();
    mk::launch_decode(st, mg, mega_blocks);
    const double ts2 = now();
    {
        const double t0 = now();
        while (hipStreamQuery(st) == hipErrorNotReady) {
            if (now() - t0 > 5.0) {
                fprintf(stderr, "ae: step stuck (err=%d), last barrier per block:", in->err);
                for (int b = 0; b < mega_blocks; ++b) fprintf(stderr, " %d", in->prog[b]);
                fprintf(stderr, "\n");
                abort();
            }
        }
    }
    HC(hipStreamSynchronize(st));
    if (in->err == 2) { in->err = 0; throw std::runtime_error("megakernel launch passed its deadline (AE_DEADLINE_MS) and was abandoned"); }
    if (in->err) throw std::runtime_error("megakernel barrier timeout (blocks not co-resident?)");
    const double ts3 = now();
    cache_step(nt);
    const double ts4 = now();
    st_t[0] += ts1 - ts0; st_t[1] += ts2 - ts1; st_t[2] += ts3 - ts2; st_t[3] += ts4 - ts3; ++st_n;
    nt_t[nt - 1] += ts3 - ts2; ++nt_n[nt - 1];
    if (mg.trace) trace_collect();
    lsel = logits;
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
    if (n < 1 || n > mk::TMAX) throw std::runtime_error("verify: 1..TMAX tokens");
    launch(toks, n, true);
    history.insert(history.end(), toks, toks + n);
    last_nt = n;
    for (int i = 0; i < n; ++i) out[i] = in->tok[i];
    return n;
}
void ae_engine::accept(int m) {
    if (m < 1 || m > last_nt) throw std::runtime_error("accept: 1..n of the last verify");
    history.resize(history.size() - (last_nt - m));
    sslot = (sslot + m) % mk::NSL;
    last_nt = 0;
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
    nb = n; nb_out = std::min(n, 16);
    const int HCE = hc * n_embd, nqk = ssm_nk * ssm_dk, nch = 2 * nqk + ssm_nv * ssm_dk, nffe = n_ff_exp;
    ldli = (hc_lo + hc + 3) / 4 * 4;
    ldb = std::max(nch + ssm_nv * ssm_dk + 2 * ssm_nv, n_head * 2 * head_dim + 2 * n_kv * head_dim);
    ldb = (ldb + 3) / 4 * 4;
    ldkv = hc * n_embd + n_embd;
    const size_t N = (size_t) n, NE = N * n_used;
    b_emb = dalloc<float>(N * n_embd); b_ple = dalloc<float>(N * ple_heads * ple_dim);
    HC(hipHostMalloc((void **) &hb_in, sizeof(float) * N * (n_embd + ple_heads * ple_dim), 0)); host_allocs.push_back(hb_in);
    b_res[0] = dalloc<float>(N * HCE); b_res[1] = dalloc<float>(N * HCE); b_xn = dalloc<float>(N * HCE); b_gate = dalloc<float>(N * HCE);
    b_lia = dalloc<float>(N * ldli); b_lif = dalloc<float>(N * ldli); b_lis = dalloc<float>(N * hc_lo); b_xm = dalloc<float>(N * n_embd);
    b_big = dalloc<float>(N * ldb); b_conv = dalloc<float>(N * nch); b_go = dalloc<float>(N * ssm_nv * ssm_dk);
    b_q = dalloc<float>(N * n_head * head_dim); b_att = dalloc<float>(N * n_head * head_dim); b_blk = dalloc<float>(N * n_embd);
    b_rl = dalloc<float>(N * ldli); b_ids = dalloc<int>(NE); b_w = dalloc<float>(N * (n_used + 1));
    m_cnt = dalloc<int>(n_expert); m_off = dalloc<int>(n_expert + 1); m_list = dalloc<int>(NE);
    b_gu = dalloc<float>(NE * 2 * nffe); b_act = dalloc<float>(NE * nffe); b_dn = dalloc<float>(NE * n_embd);
    b_shgu = dalloc<float>(N * 2 * n_ff_sh); b_shact = dalloc<float>(N * n_ff_sh); b_sh = dalloc<float>(N * n_embd); b_ffn = dalloc<float>(N * n_embd);
    b_plekv = dalloc<float>(N * ldkv); b_pleg = dalloc<float>(N * 8);
    b_logits = dalloc<float>((size_t) nb_out * n_vocab); b_amax = dalloc<int>(nb_out); b_amax_h.assign(nb_out, 0);
    if (ldli < n_expert + 1) throw std::runtime_error("router rows exceed the li stride");
}

// expert-table moves staged for the next megakernel step: a batch must see them too (the old pinned slot may be reused)
void ae_engine::apply_table_updates() {
    for (int i = 0; i < in->n_upd; ++i) {
        const mk::TabUpd u = in->upd[i];
        const Layer & l = L[u.layer];
        const size_t sg = f.need("blk." + std::to_string(u.layer) + ".ffn_gate_exps.weight").nbytes / n_expert;
        const uint8_t * b = (const uint8_t *) u.base, * ub = b + sg, * db = b + 2 * sg;
        HC(hipMemcpyAsync((void *) (l.gtab + u.expert), &b, sizeof(void *), hipMemcpyHostToDevice, st));
        HC(hipMemcpyAsync((void *) (l.utab + u.expert), &ub, sizeof(void *), hipMemcpyHostToDevice, st));
        HC(hipMemcpyAsync((void *) (l.dtab + u.expert), &db, sizeof(void *), hipMemcpyHostToDevice, st));
        HC(hipStreamSynchronize(st));   // the sources are stack values
    }
    in->n_upd = 0;
}

// n tokens at positions history.size() ..; logits (and arg-max) for the last n_out tokens; returns the arg-max of the last
int ae_engine::batch(const int * toks, int n, int n_out) {
    if (n <= 0) return -1;
    if (n > nb) throw std::runtime_error("batch larger than AE_UBATCH");
    if (n_out < 0 || n_out > std::min(n, nb_out)) throw std::runtime_error("too many logit rows requested");
    const int pos0 = (int) history.size();
    if (pos0 + n > ctx) throw std::runtime_error("context full");
    HC(hipStreamSynchronize(st));
    apply_table_updates();
    const int E = n_embd, HCE = hc * E, PD = ple_heads * ple_dim;
    const int nqk = ssm_nk * ssm_dk, nch = 2 * nqk + ssm_nv * ssm_dk;
    float * hemb = hb_in, * hple = hb_in + (size_t) n * E;
    gather_inputs(toks, n, hemb, hple);
    HC(hipMemcpyAsync(b_emb, hemb, sizeof(float) * n * E, hipMemcpyHostToDevice, st));
    HC(hipMemcpyAsync(b_ple, hple, sizeof(float) * n * PD, hipMemcpyHostToDevice, st));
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
    static const bool gtest = getenv("AE_GRAPHTEST") && atoi(getenv("AE_GRAPHTEST"));   // timing experiment only (corrupts state)
    if (gtest) { HC(hipStreamSynchronize(st)); HC(hipStreamBeginCapture(st, hipStreamCaptureModeRelaxed)); }
    bk::hc_init(st, b_res[0], b_emb, n, E, hc);
    for (auto & l : L) if (l.ple) G(l.ple_kv, b_ple, PD, b_plekv, ldkv, n);
    int cur = 0;
    const float * add = nullptr, * inj = nullptr;
    const int maxper = n * n_used / n_expert;   // the average: picks the token tile of the expert GEMMs
    for (int il = 0; il < n_layer; ++il) {
        Layer & l = L[il];
        if (l.ple) {
            const size_t pz = (size_t) (ple_kern - 1) * ple_ngram * hc * n_embd;
            bk::ple(st, b_res[cur], b_res[cur ^ 1], add, inj, ldli, b_plekv, ldkv, l.ple_nk, l.ple_nq, l.ple_nc, l.ple_cw, l.ple_hist + sslot * pz,
                    l.ple_hist + ((sslot + 1) % mk::NSL) * pz, b_pleg, n, E, hc,
                    ple_kern, ple_ngram, eps);
            cur ^= 1; add = nullptr;
        }
        bk::hc_pre(st, b_res[cur], b_res[cur ^ 1], add, inj, ldli, l.hc_attn_norm, b_xn, n, E, hc, eps); cur ^= 1;
        G(l.hc_attn_di, b_xn, HCE, b_lia, ldli, n, 1.0f / hc);
        bk::silu_rows(st, b_lia, ldli, b_lis, hc_lo, hc_lo, n);
        G(l.hc_attn_up, b_lis, hc_lo, b_gate, HCE, n);
        bk::hc_mix(st, b_xn, b_gate, b_xm, n, E, hc);
        if (l.recr) {
            int off = 0;
            for (int i = 0; i < l.qkvz_ba.n; ++i) { G(l.qkvz_ba.m[i], b_xm, E, b_big + off, ldb, n); off += l.qkvz_ba.m[i].rows; }
            const float * cs = l.conv_state + (size_t) sslot * (conv_k - 1) * nch;
            float * cn = l.conv_state + (size_t) ((sslot + 1) % mk::NSL) * (conv_k - 1) * nch;
            P(4);
            bk::gdn_conv(st, b_big, ldb, cs, cn, l.conv_w, b_conv, nch, n);
            const size_t sz = (size_t) ssm_nv * ssm_dk * ssm_dk;
            bk::gdn_rec(st, b_conv, nch, b_big, ldb, l.dt, l.ssm_a, l.state + sslot * sz, l.state + ((sslot + 1) % mk::NSL) * sz, l.ssm_norm, b_go,
                        ssm_nk, ssm_nv, eps, n);
            P(2);
            G(l.ssm_out, b_go, ssm_nv * ssm_dk, b_blk, E, n);
        } else {
            int off = 0;
            for (int i = 0; i < l.wqkv.n; ++i) { G(l.wqkv.m[i], b_xm, E, b_big + off, ldb, n); off += l.wqkv.m[i].rows; }
            P(4);
            bk::attn_prep(st, b_big, ldb, l.q_norm, l.k_norm, b_q, l.kc, l.vc, pos0, n, n_head, n_kv, head_dim, n_rot, rope_base, eps);
            bk::attn(st, b_q, l.kc, l.vc, b_big, ldb, b_att, pos0, n, n_head, n_kv, head_dim);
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
        bk::topk(st, b_rl, ldli, n_expert, n_used, b_ids, b_w, counts + (size_t) il * n_expert, n);
        bk::group(st, b_ids, n * n_used, n_expert, m_cnt, m_off, m_list);
        P(5);
        bk::gemm_moe(st, l.te_gu, l.gtab, l.utab, l.rbe_gu, E, n_ff_exp, m_off, m_list, n_expert, b_xm, E, n_used, b_gu, 2 * n_ff_exp, maxper);
        bk::swiglu(st, b_gu, b_act, n_ff_exp, n * n_used);
        bk::gemm_moe(st, l.te_d, l.dtab, nullptr, l.rbe_d, n_ff_exp, E, m_off, m_list, n_expert, b_act, n_ff_exp, 1, b_dn, E, maxper);
        P(1);
        G(l.sh_gate, b_xm, E, b_shgu, 2 * n_ff_sh, n);
        G(l.sh_up, b_xm, E, b_shgu + n_ff_sh, 2 * n_ff_sh, n);
        bk::swiglu(st, b_shgu, b_shact, n_ff_sh, n);
        G(l.sh_down, b_shact, n_ff_sh, b_sh, E, n);
        bk::moe_combine(st, b_dn, b_sh, b_w, b_ffn, E, n_used, n);
        add = b_ffn; inj = b_lif + hc_lo;
    }
    if (gtest) {
        hipGraph_t gr; hipGraphExec_t ge;
        HC(hipStreamEndCapture(st, &gr)); HC(hipGraphInstantiate(&ge, gr, nullptr, nullptr, 0));
        size_t nn = 0; HC(hipGraphGetNodes(gr, nullptr, &nn));
        HC(hipGraphLaunch(ge, st)); HC(hipStreamSynchronize(st));
        auto t0 = std::chrono::steady_clock::now();
        HC(hipGraphLaunch(ge, st)); HC(hipStreamSynchronize(st));
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "ae graph n=%d: %zu nodes, replay %.2f ms\n", n, nn, ms);
        HC(hipGraphExecDestroy(ge)); HC(hipGraphDestroy(gr));
    }
    P(4);
    if (prof) {
        std::vector<std::pair<double, std::string>> v; for (auto & kv : gprof) v.push_back({kv.second, kv.first});
        std::sort(v.rbegin(), v.rend());
        for (size_t i = 0; i < v.size() && i < 12; ++i) fprintf(stderr, "  gemm %s: %.2f ms\n", v[i].second.c_str(), v[i].first);
    }
    if (prof) { fprintf(stderr, "ae batch %d:", n); for (int c = 0; c < 8; ++c) fprintf(stderr, " %s %.1f", pn[c], pt[c]); fprintf(stderr, " ms\n"); }
    history.insert(history.end(), toks, toks + n);
    sslot = (sslot + 1) % mk::NSL; last_nt = 0; lsel = logits;
    b_last_out = n_out;
    if (n_out == 0) { HC(hipStreamSynchronize(st)); return -1; }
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
    e->history.clear(); e->sslot = 0; e->last_nt = 0;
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
int ae_verify_max(ae_engine *) { return mk::TMAX; }
int ae_verify_select(ae_engine * e, int i) {   // logits row i of the last verify becomes the one ae_logits / ae_topk read
    if (i < 0 || i >= e->last_nt) return -1;
    e->lsel = (float *) ((uintptr_t) e->mg.logits + (uintptr_t) i * e->mg.tsb);
    return 0;
}
void ae_free(ae_engine * e) {
    if (!e) return;
    // nothing may still run on the memory freed below: expert moves on the copy stream, and the caller must not
    // launch from another thread (the server waits for its request first: freed buffers under a launch fault the GPU)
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
int ae_topk(ae_engine * e, int K, float temp, int * ids, float * logits, float * lse) {
    if (K < 1 || K > 64 || !(temp > 0.f)) return -1;
    k::launch_topk(e->st, e->lsel, e->n_vocab, K, temp, e->tk_keys, e->tk_lse, e->tk_scratch);
    unsigned long long keys[64];
    HC(hipMemcpyAsync(keys, e->tk_keys, K * 8, hipMemcpyDeviceToHost, e->st));
    HC(hipMemcpyAsync(lse, e->tk_lse, 4, hipMemcpyDeviceToHost, e->st));
    HC(hipStreamSynchronize(e->st));
    for (int i = 0; i < K; ++i) {
        unsigned u = (unsigned) (keys[i] >> 32); u = (u & 0x80000000u) ? (u & 0x7fffffffu) : ~u;
        float v; memcpy(&v, &u, 4);
        ids[i] = (int) (0xffffffffu - (unsigned) (keys[i] & 0xffffffffull)); logits[i] = v;
    }
    return K;
}
int ae_state_save(ae_engine * e, int slot) {
    if (slot < 0 || slot >= (int) e->ckpt.size()) return -1;
    auto & c = e->ckpt[slot]; auto bufs = e->state_bufs();
    HC(hipStreamSynchronize(e->st));
    c.bufs.resize(bufs.size());
    for (size_t i = 0; i < bufs.size(); ++i) { c.bufs[i].resize(bufs[i].second); HC(hipMemcpy(c.bufs[i].data(), bufs[i].first, bufs[i].second, hipMemcpyDeviceToHost)); }
    c.history = e->history; c.ok = true;
    return 0;
}
int ae_state_load(ae_engine * e, int slot) {
    if (slot < 0 || slot >= (int) e->ckpt.size() || !e->ckpt[slot].ok) return -1;
    auto & c = e->ckpt[slot]; auto bufs = e->state_bufs();
    HC(hipStreamSynchronize(e->st));
    for (size_t i = 0; i < bufs.size(); ++i) HC(hipMemcpy(bufs[i].first, c.bufs[i].data(), bufs[i].second, hipMemcpyHostToDevice));
    e->history = c.history;
    return (int) e->history.size();
}
int ae_n_ctx(ae_engine * e) { return e->ctx; }
int ae_batch(ae_engine * e, const int * toks, int n, int n_out) {
    try { return e->batch(toks, n, n_out); }
    catch (const std::exception & ex) { fprintf(stderr, "ae_batch: %s\n", ex.what()); return -2; }
}
int ae_batch_max(ae_engine * e) { return e->nb; }
int ae_batch_argmax(ae_engine * e, int * out) {
    for (int i = 0; i < e->b_last_out; ++i) out[i] = e->b_amax_h[i];
    return e->b_last_out;
}
int ae_batch_select(ae_engine * e, int i) {   // logits row i of the last batch becomes the one ae_logits / ae_topk read
    if (i < 0 || i >= e->b_last_out) return -1;
    e->lsel = e->b_logits + (size_t) i * e->n_vocab;
    return 0;
}
void ae_stats(ae_engine * e, double * out) {
    out[0] = (double) e->x_hits; out[1] = (double) e->x_miss; out[2] = (double) e->x_prom; out[3] = e->x_steps; out[4] = e->n_hot; out[5] = e->n_cold;
}
// cumulative launch timing (milliseconds): out[0] launches, out[1] kernel wait, out[2] input gathering, out[3] cache
// bookkeeping, then per token count i = 1..TMAX: out[2 + 2i] launches, out[3 + 2i] kernel wait. Writes at most n values
// and returns how many there are.
int ae_timing(ae_engine * e, double * out, int n) {
    double v[4 + 2 * mk::TMAX];
    v[0] = (double) e->st_n; v[1] = 1e3 * e->st_t[2]; v[2] = 1e3 * e->st_t[0]; v[3] = 1e3 * e->st_t[3];
    for (int i = 0; i < mk::TMAX; ++i) { v[4 + 2 * i] = (double) e->nt_n[i]; v[5 + 2 * i] = 1e3 * e->nt_t[i]; }
    const int m = (int) (sizeof(v) / sizeof(v[0]));
    for (int i = 0; i < std::min(n, m); ++i) out[i] = v[i];
    return m;
}
// PCI address of the engine's GPU ("0000:03:00.0"), for clock readings from sysfs
int ae_pci_bus_id(ae_engine *, char * buf, int n) {
    if (hipDeviceGetPCIBusId(buf, n, 0) != hipSuccess) { if (n > 0) buf[0] = 0; return -1; }
    return 0;
}
void ae_info(ae_engine * e, double * out) {  // dense GiB, bank GiB, cold GiB, hot experts, cold experts
    out[0] = e->dev_bytes / 1073741824.0; out[1] = e->bank_bytes / 1073741824.0; out[2] = e->cold_bytes / 1073741824.0;
    out[3] = e->n_hot; out[4] = e->n_cold;
}

}  // extern "C"
