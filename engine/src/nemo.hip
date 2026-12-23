// AMPERE engine for NemoChonk-Nano-95B-A7B on RDNA4: the C API of engine.hpp in its own library (libampere_nemo.so). No ggml / llama.cpp.
//
// The experts (44.6 GiB) are larger than VRAM and RAM together, so each lives in one of three places:
//   VRAM slot  |  pinned RAM slot  |  the model file (misses go through the page cache: free RAM is a third cache that Linux takes back when needed)
// The router of a layer reads the streams before the layer's attention: its choice is known while the attention still runs, and missing experts are
// read and copied meanwhile. An expert used more often than the least used one in VRAM swaps places with it (counts decay with a half-life).
#include "engine.hpp"
#include "gguf.hpp"
#include "kernels.hpp"
#include "hostquant.hpp"
#include "batch.hpp"
#include "nemo_kernels.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include <immintrin.h>
#include <sys/stat.h>

#define HC_(x) do { const hipError_t e_ = (x); if (e_ != hipSuccess) throw std::runtime_error(std::string("HIP: ") + hipGetErrorString(e_) + " at nemo.hip:" + std::to_string(__LINE__)); } while (0)
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static double envf(const char * k, double d) { const char * v = getenv(k); return v && *v ? atof(v) : d; }
constexpr double GIB = 1073741824.0;
constexpr size_t PG = 4096;
constexpr size_t MU = (size_t) nk::FF * nk::MX_UP, MD = (size_t) nk::L * nk::MX_DN, XB = MU + MD;   // one expert: up, down
constexpr size_t RP = MU + PG, RB = 2 * RP;                                                        // a slot, in VRAM and RAM alike: both page-aligned with slack for their offset in the file
static_assert(MU == MD && MU % PG == 0, "expert matrices are whole pages");

struct Mat { uint8_t * d = nullptr; int type = 0, K = 0, rows = 0; size_t rb = 0; std::string name; };
struct Layer {
    bool recr = false; int moe = -1; bool ffn = false;
    float hc_ar[3], hc_mr[3], hc_fr[3];
    float * am, * aw, * fm, * fw;                       // mixers (device)
    float * r_a, * r_m, * r_f;                          // reads (device)
    float * n_a, * n_m = nullptr, * n_f = nullptr;      // norms
    Mat qkv, out;                                       // recurrence: q|k|v|gate|alpha|beta; attention: q|k|v|index key
    float * conv, * a, * dt, * nw;                      // recurrence
    Mat iqb, iproj; nk::IdxW iw{}; int ia = -1, ir = -1;
    Mat up, dn;                                         // dense or shared FFN
    Mat rl, lu; float * bias, * n_r;
};
struct Slot { std::vector<int> hist; float * st[2] = {}; int cur = 0; __half * kc, * vc, * ic; };
struct Ckpt { std::vector<uint8_t> d; std::vector<int> hist; };

// reads whole pages of the model files on a few threads
struct Reader {
    struct Job { int fd; off_t off; uint8_t * buf; size_t len; std::atomic<int> * left; bool cached; };
    std::deque<Job> q; std::mutex m; std::condition_variable cv; std::vector<std::thread> th; bool stop = false; std::atomic<int> err{0};
    void start(int n) {
        for (int i = 0; i < n; ++i) th.emplace_back([this] {
            for (;;) {
                Job j;
                { std::unique_lock<std::mutex> l(m); cv.wait(l, [&] { return stop || !q.empty(); }); if (q.empty()) return; j = q.front(); q.pop_front(); }
                size_t done = 0;
                if (j.cached) (void) posix_fadvise(j.fd, j.off, (off_t) j.len, POSIX_FADV_WILLNEED);   // the whole range at once, not in read-ahead windows
                while (done < j.len) {
                    const ssize_t r = pread(j.fd, j.buf + done, j.len - done, j.off + (off_t) done);
                    if (r < 0 && errno == EINTR) continue;
                    if (r <= 0) break;
                    done += (size_t) r;
                    if (done < j.len && done % PG) break;                 // the end of the file
                }
                if (done + PG <= j.len) err = 1;                          // the last page may lie past the end of the file
                j.left->fetch_sub(1, std::memory_order_release);
            }
        });
    }
    void add(const Job & j) { { std::lock_guard<std::mutex> l(m); q.push_back(j); } cv.notify_one(); }
    ~Reader() { { std::lock_guard<std::mutex> l(m); stop = true; } cv.notify_all(); for (auto & t : th) t.join(); }
};

struct ae_engine {
    gguf::File f; std::string path, err;
    int n_layer = 0, n_vocab = 0, ctx = 0, nb = 1024, n_moe = 0, k_own = 10, k_use = 10, vmax = 1, n_recr = 0, n_attn = 0;
    float eps = 1e-5f, eps_ln = 1e-6f, wscale = 1.f;
    std::vector<Layer> L; Mat head; float * n_out = nullptr, * r_out = nullptr;
    const uint8_t * emb = nullptr; size_t emb_rb = 0;
    hipStream_t st = nullptr, xs = nullptr, ds = nullptr;
    std::vector<void *> dev, host; size_t dev_bytes = 0;
    static constexpr int CH = 512;                      // tokens per pass through the attention, recurrence and FFN buffers
    static constexpr int NOUT = 16;
    // activations: whole batch
    float * S, * xa, * xm, * xf, * xl, * rx, * dnb, * w, * upd, * xh, * h_emb;
    // per pass of CH tokens
    float * qkv, * c, * o, * aout, * ffa, * iq, * ip, * score; int * sel; float * xact;
    float * sv_qkv = nullptr;         // recurrence inputs of an unaccepted verify
    int * h_ids; int * h_arg; float * logits, * h_logits; const float * lsel = nullptr;
    unsigned long long * tk_keys; float * tk_lse; void * tk_scratch;
    std::vector<Slot> slots; int slot = 0; size_t st_floats = 0;
    std::map<int, Ckpt> ck;
    int pend = 0; std::vector<int> pend_toks; int last_out = 0;
    std::atomic<double> prog{0}; double prog0 = 0;
    // experts
    struct Ex { int v = -1, r = -1, pv = -1; uint8_t cur = 0, mv = 0, rd = 0, keep = 0; double score = 0; };   // slots (pv: a copy made ahead); needed by the running layer; on its
                                                        // way from VRAM to RAM; being read ahead from the file; named by the next layer's prediction: not to be evicted
    // Prefetch: every layer also runs the next MoE layer's router on the streams as they are before its attention. It names 74% of the experts that layer will use
    // [measured 2026-12-22]; their file reads and copies start one layer early. A wrong guess costs a transfer, never a wrong result.
    struct Pre { int e, r; std::atomic<int> left{2}; }; std::deque<std::unique_ptr<Pre>> pre; std::vector<int> named; int * h_pred; int pf_max = 8, pf_k = 8; bool copied = false;
    std::vector<double> usage;       // for the ranking at the next start
    std::vector<Ex> ex; std::vector<int> fdu, fdd; std::vector<off_t> ou, od; std::vector<int> fds, fdb; bool filling = true;   // fds: O_DIRECT, fdb: through the page cache
    uint8_t * bank = nullptr; std::vector<uint8_t *> ram; int nv = 0, nr = 0;
    std::vector<int> v_own, r_own; struct Fr { int s; uint64_t seq; }; std::deque<Fr> v_free, r_free;
    struct Swap { int e, v, r; uint64_t seq; hipEvent_t ev; }; std::deque<Swap> swaps;      // ev null: waits for launch seq on the host (a copy that waits on the GPU blocks the copy engine)
    std::vector<hipEvent_t> ev_pool;
    struct Ch { uint64_t seq; hipEvent_t ev; }; std::deque<Ch> inflight; uint64_t seq = 0, done = 0;
    static constexpr int NJ = 64; nk::ExJob * jobs; int * jtok, * jdst; int jcap = 0; uint64_t job_seq[NJ] = {}; int job_at = 0;
    double inc = 1, inc_step = 1;                       // a use counts 1 now, half of that AE_HALF_LIFE tokens later (30: best of 5 .. 3000 on traces of real answers)
    bool learn = false, ex_f32 = false;
    std::unique_ptr<Reader> rd; std::thread warm; std::atomic<bool> warm_stop{false};
    int ent_cap = 0;
    // statistics
    uint64_t s_hit = 0, s_ram = 0, s_ssd = 0, s_prom = 0, s_steps = 0; double t_kern = 0, t_wait = 0, t_io = 0, t_emb = 0; uint64_t nt_n[8] = {}; double nt_ms[8] = {};

    FILE * trace = nullptr; float * tr_x, * tr_r, * tr_w, * tr_id, * tr_0; int * tr_ids; std::vector<int> tr_old;      // AE_TRACE=file: per MoE layer and token the experts used and those its router names one layer early
    void predict(int il, int n, int * ids, int k) {      // the experts layer il's router picks from the streams as they are now
        nk::HcArgs a{}; a.mix = tr_id; a.w = tr_0; a.r[0] = L[il].r_m; a.nw[0] = L[il].n_m; a.x[0] = tr_x; nk::hc_step(st, S, xa, a, n, eps, false);
        mm(L[il].rl, tr_x, nk::E, tr_r, nk::RL, n); nk::route(st, tr_r, L[il].bias, std::max(k_own, std::max(k_use, k)), k, wscale, ids, tr_w, n);
    }
    bool profile = false; double pt[8] = {}, pt0 = 0;   // AE_PROF=1: the stream is drained after every part (slower: nothing overlaps)
    void part(int k) { if (!profile) return; HC_(hipStreamSynchronize(st)); const double t = now(); if (k >= 0) pt[k] += t - pt0; pt0 = t; }
    template <class T> T * D(size_t n) { void * p; HC_(hipMalloc(&p, n * sizeof(T))); dev.push_back(p); dev_bytes += n * sizeof(T); return (T *) p; }
    template <class T> T * H(size_t n) { void * p; HC_(hipHostMalloc(&p, n * sizeof(T), hipHostMallocMapped | hipHostMallocCoherent)); host.push_back(p); return (T *) p; }

    void load(const std::string & p, int ctx_, double reserve);
    Mat mat(std::vector<std::string> names, bool rq = false);
    // re-quantization at load (lossy): importance of every input column of a matrix = its mean squared value
    int rq = 0; std::map<std::string, std::vector<float>> imp; std::map<std::string, std::pair<std::vector<double>, double>> col; std::string col_path; size_t rq_from = 0, rq_to = 0; double t_rq = 0; std::string rq_path; FILE * rq_in = nullptr, * rq_out = nullptr;      // the converted weights are kept in ~/.cache/ampere
    void collect(const Mat & m, const float * x, int ldx, int n);
    float * vec(const std::string & n, size_t want);
    void place(double reserve);
    void fill();
    void forward(const int * toks, int n, int n_out_, float * sin, float * sout, bool save);
    void attn_part(Layer & l, int il, int n, int pos, float * sin, float * sout, bool save);
    void moe(Layer & l, int n, hipEvent_t pev);
    void ffn(const Mat & up, const Mat & dn, int n);
    void mm(const Mat & m, const float * x, int ldx, float * y, int ldy, int n, float beta = 0.f) { if (!col_path.empty()) collect(m, x, ldx, n); bk::gemm(st, m.type, m.d, m.rb, m.K, m.rows, x, ldx, y, ldy, n, 1.f, beta); }
    hipEvent_t event() { if (ev_pool.empty()) { hipEvent_t e; HC_(hipEventCreateWithFlags(&e, hipEventDisableTiming)); return e; } auto e = ev_pool.back(); ev_pool.pop_back(); return e; }
    void wait_ev(hipEvent_t e, const char * what) {
        const double t0 = now();
        for (int i = 0;; ++i) {
            const hipError_t r = hipEventQuery(e);
            if (r == hipSuccess) return;
            if (r != hipErrorNotReady) HC_(r);
            if ((i & 1023) == 1023 && now() - t0 > 20) throw std::runtime_error(std::string("the GPU did not finish within 20 s: ") + what);
            _mm_pause();
        }
    }
    void poll(bool block) {      // which expert launches are done; which swapped-out experts have arrived in RAM
        while (!inflight.empty()) {
            const hipError_t r = hipEventQuery(inflight.front().ev);
            if (r == hipErrorNotReady) { if (!block) break; wait_ev(inflight.front().ev, "experts"); }
            else if (r != hipSuccess) HC_(r);
            done = inflight.front().seq; ev_pool.push_back(inflight.front().ev); inflight.pop_front(); block = false;
        }
        for (Swap & s : swaps) {
            if (s.ev) continue; if (s.seq > done) break;
            HC_(hipMemcpyAsync(ram[s.r], bank + (size_t) s.v * RB, RB, hipMemcpyDeviceToHost, ds)); s.ev = event(); HC_(hipEventRecord(s.ev, ds)); ++n_d2h;
        }
        while (!swaps.empty() && swaps.front().ev && !ex[swaps.front().e].cur && hipEventQuery(swaps.front().ev) == hipSuccess) {   // (cur: a launch still to come reads the VRAM copy)
            const Swap s = swaps.front(); swaps.pop_front(); ev_pool.push_back(s.ev);
            ex[s.e].v = -1; ex[s.e].r = s.r; ex[s.e].mv = 0; r_own[s.r] = s.e; v_own[s.v] = -1; v_free.push_back({s.v, seq});
        }
    }
    void poll_pre() {
        for (size_t i = 0; i < pre.size();) {
            Pre & p = *pre[i]; if (p.left.load(std::memory_order_acquire) > 0) { ++i; continue; }
            ex[p.e].rd = 0; ex[p.e].r = p.r; r_own[p.r] = p.e; pre.erase(pre.begin() + (long) i);
        }
    }
    void prefetch(int base, int n) {     // the experts named for the next layer (h_pred): keep what is here, read what is not
        for (int i = 0; i < n * pf_k; ++i) {
            const int e = base + h_pred[i]; if (h_pred[i] < 0 || h_pred[i] >= nk::NX) throw std::runtime_error("bad expert id"); Ex & x = ex[e];
            if (x.keep) continue; x.keep = 1; named.push_back(e); ++n_named;
            if (x.v >= 0 || x.r >= 0 || x.rd || r_free.size() < 16) continue;
            const int rv = least(r_own, 1e300); if (rv < 0) continue; const int r = take(r_free); if (r < 0) continue;
            ex[r_own[rv]].r = -1; r_own[rv] = -1; r_free.push_back({rv, seq});
            x.rd = 1; ++n_pre; auto p = std::make_unique<Pre>(); p->e = e; p->r = r; p->left = 2 * io_split; read(e, r, &p->left); pre.push_back(std::move(p));
        }
    }
    void copy_ahead() {                  // those in RAM by now: on to a free VRAM slot
        poll_pre();
        for (int e : named) { Ex & x = ex[e]; if (x.v >= 0 || x.r < 0 || x.pv >= 0 || v_free.size() < 16) continue; const int v = take(v_free); if (v < 0) break; to_vram(e, x.r, v); x.pv = v; }
    }
    void to_vram(int e, int r, int v) {
        const double t0 = now(); (void) e;
        HC_(hipMemcpyAsync(bank + (size_t) v * RB, ram[r], RB, hipMemcpyHostToDevice, xs)); copied = true; t_h2d += now() - t0; ++n_h2d;
    }
    int take(std::deque<Fr> & q) { if (q.empty() || q.front().seq > done) return -1; const int s = q.front().s; q.pop_front(); return s; }
    double st_t[5] = {}; uint64_t st_n[5] = {}, n_pre = 0, n_named = 0;      // why a layer waited: file read, read ahead still running, no RAM slot, no VRAM slot, launches
    double t_h2d = 0, t_ex = 0; uint64_t n_h2d = 0, n_d2h = 0, n_ex = 0;
    int io_split = 4;
    void read(int e, int r, std::atomic<int> * left) {      // *left: 2 * io_split
        // the fill at the start bypasses the page cache; later misses go through it: RAM nobody else needs then holds experts that fell out of the slots
        const auto & fd = filling || fdb.empty() ? fds : fdb; const bool c = !filling && !fdb.empty();
        for (int k = 0; k < 2; ++k) {                            // in pieces: the disk may be encrypted, several cores then decrypt one expert
            const off_t o = k ? od[e] : ou[e]; const size_t len = o % PG ? RP : MU, step = (len / PG + io_split - 1) / io_split * PG;
            for (int i = 0; i < io_split; ++i) { const size_t at = i * step; rd->add({fd[k ? fdd[e] : fdu[e]], (off_t) (o / PG * PG + at), ram[r] + k * RP + at, std::min(step, len - at), left, c}); }
        }
    }
    int least(const std::vector<int> & own, double below) const {    // the slot of the least used expert under `below` that the running layer does not need
        int b = -1; double s = below;
        for (int i = 0; i < (int) own.size(); ++i) if (own[i] >= 0) { const Ex & x = ex[own[i]]; if (x.score < s && !x.cur && !x.mv && !x.keep) { s = x.score; b = i; } }
        return b;
    }
    void check(int n) const { if ((int) slots[slot].hist.size() + n > ctx) throw std::runtime_error("the context is full"); }
    std::string counts_path() const { const char * h = getenv("HOME"); std::string s = path.substr(path.find_last_of('/') + 1); if (auto q = s.find("-00001-of-"); q != std::string::npos) s = s.substr(0, q);
                                      return std::string(h ? h : ".") + "/.cache/ampere/engine-" + s + "-counts.bin"; }
    void free_all();
};

void ae_engine::collect(const Mat & m, const float * x, int ldx, int n) {
    std::vector<float> h((size_t) n * ldx); HC_(hipStreamSynchronize(st)); HC_(hipMemcpy(h.data(), x, h.size() * 4, hipMemcpyDeviceToHost));
    auto & c = col[m.name]; c.first.resize(m.K); c.second += n;
    for (int t = 0; t < n; ++t) for (int i = 0; i < m.K; ++i) c.first[i] += (double) h[(size_t) t * ldx + i] * h[(size_t) t * ldx + i];
}
Mat ae_engine::mat(std::vector<std::string> names, bool want) {      // stacked by rows; Q8_0 becomes the engine's aligned layout or Q4_K / Q5_K, F32 stays
    Mat m; std::vector<uint8_t> buf; m.name = names[0];
    if (want && rq && f.need(names[0]).type == gguf::Q8_0 && f.need(names[0]).ne[0] % 256 == 0) {
        const double t0 = now(); const auto im = imp.find(m.name); const int K = m.K = (int) f.need(names[0]).ne[0]; m.type = rq == 4 ? 12 : 13; m.rb = (size_t) K / 256 * (rq == 4 ? 144 : 176);
        for (auto & n : names) { const auto & t = f.need(n); if (t.type != gguf::Q8_0 || (int) t.ne[0] != K) throw std::runtime_error("cannot stack " + n); m.rows += (int) t.nrows(); rq_from += t.nbytes; }
        const size_t total = (size_t) m.rows * m.rb; rq_to += total; m.d = D<uint8_t>(total + 64);
        if (rq_in) {       // converted by an earlier start
            buf.resize(total); if (fread(buf.data(), 1, total, rq_in) != total) throw std::runtime_error("cannot read " + rq_path + ": delete it");
            HC_(hipMemcpy(m.d, buf.data(), total, hipMemcpyHostToDevice)); t_rq += now() - t0; return m;
        }
        const float * iv = im != imp.end() && (int) im->second.size() == K ? im->second.data() : nullptr;
        for (auto & n : names) {
            const auto & t = f.need(n); const size_t at = buf.size(), rs = gguf::row_bytes(t.type, K); const int R = (int) t.nrows(); buf.resize(at + R * m.rb);
            std::atomic<int> next{0}; std::vector<std::thread> th;
            for (int k = 0; k < (int) std::max(1u, std::min(16u, std::thread::hardware_concurrency())); ++k) th.emplace_back([&] {
                std::vector<float> x(K);
                for (int r0; (r0 = next.fetch_add(32)) < R;) for (int r = r0; r < std::min(R, r0 + 32); ++r) {
                    hq::deq_row(t.type, t.data + r * rs, x.data(), K); (rq == 4 ? hq::quant_q4_k_row : hq::quant_q5_k_row)(x.data(), iv, buf.data() + at + r * m.rb, K); } });
            for (auto & x : th) x.join();
        }
        HC_(hipMemcpy(m.d, buf.data(), buf.size(), hipMemcpyHostToDevice)); t_rq += now() - t0;
        if (rq_out && fwrite(buf.data(), 1, buf.size(), rq_out) != buf.size()) { fclose(rq_out); rq_out = nullptr; (void) unlink((rq_path + ".tmp").c_str()); }
        return m;
    }
    for (auto & n : names) {
        const auto & t = f.need(n); const int K = (int) t.ne[0], rows = (int) t.nrows(); std::vector<uint8_t> o; size_t rb; int ty;
        if (t.type == gguf::F32 && names.size() == 1) { rb = (size_t) K * 4; o.assign(t.data, t.data + rb * rows); ty = 0; }
        else ty = hq::dense_layout((int) t.type, K, rows, gguf::row_bytes(t.type, K), t.data, o, rb);
        if (m.rows && (m.K != K || m.type != ty)) throw std::runtime_error("cannot stack " + n);
        m.K = K; m.type = ty; m.rb = rb; m.rows += rows; buf.insert(buf.end(), o.begin(), o.end());
    }
    m.d = D<uint8_t>(buf.size() + 64); HC_(hipMemcpy(m.d, buf.data(), buf.size(), hipMemcpyHostToDevice));
    return m;
}
float * ae_engine::vec(const std::string & n, size_t want) {
    const auto & t = f.need(n);
    if (t.type != gguf::F32 || t.nbytes != want * 4) throw std::runtime_error("unexpected shape of " + n);
    float * d = D<float>(want); HC_(hipMemcpy(d, t.data, want * 4, hipMemcpyHostToDevice)); return d;
}

void ae_engine::load(const std::string & p, int ctx_, double reserve) {
    path = p; f.open(p); ctx = ctx_;
    const std::string A = "nemochonk.";
    if (f.kv.at("general.architecture").s != "nemochonk") throw std::runtime_error("not a nemochonk model");
    n_layer = (int) f.geti(A + "block_count"); n_vocab = (int) f.need("token_embd.weight").ne[1];
    eps = (float) f.getf(A + "attention.layer_norm_rms_epsilon", 1e-5); eps_ln = (float) f.getf(A + "attention.layer_norm_epsilon", 1e-6);
    wscale = (float) f.getf(A + "expert_weights_scale", 1.0); k_own = (int) f.geti(A + "expert_used_count");
    if (f.geti(A + "embedding_length") != nk::E || f.geti(A + "moe_latent_size") != nk::L || f.geti(A + "expert_count") != nk::NX || f.geti(A + "ssm.group_count") != nk::GH ||
        f.geti(A + "attention.head_count") != nk::AH || f.geti(A + "attention.key_length") != nk::AD || f.geti(A + "attention.indexer.top_k") != nk::TOPK ||
        f.kv.at(A + "router_bias_space").s != "score" || f.getv(A + "ssm.decay_min"))
        throw std::runtime_error("this NemoChonk variant has other dimensions than the engine's kernels (Nano-95B-A7B)");
    k_use = (int) envf("AE_EXPERTS_PER_TOKEN", k_own); if (k_use < 1 || k_use > nk::KMAX) throw std::runtime_error("experts per token: 1 to 16");
    const int kn = std::max(k_own, k_use); if (k_use != k_own) fprintf(stderr, "ae: %d experts per token, the model was trained with %d\n", k_use, k_own);
    nb = std::max(16, (int) envf("AE_UBATCH", 1024)); vmax = std::max(1, std::min(16, (int) envf("AE_WIDE_VERIFY", 8)));
    learn = envf("AE_LEARN", 0) != 0; profile = envf("AE_PROF", 0) != 0; ex_f32 = envf("AE_EXPERTS_F32", 0) != 0; inc_step = std::pow(2.0, 1.0 / envf("AE_HALF_LIFE", 30));
    HC_(hipStreamCreate(&st)); HC_(hipStreamCreate(&xs)); HC_(hipStreamCreate(&ds));
    const double t0 = now();
    emb = f.need("token_embd.weight").data; emb_rb = gguf::row_bytes(f.need("token_embd.weight").type, nk::E);
    if (const char * v = getenv("AE_REQUANT_TYPE"); v && *v) rq = !strcasecmp(v, "q4_K") ? 4 : !strcasecmp(v, "q5_K") ? 5 : 0;
    if (const char * v = getenv("AE_IMATRIX_OUT")) col_path = v;
    if (const char * v = getenv("AE_IMATRIX"); rq && v && *v) {      // name, columns, f32 means
        FILE * fp = fopen(v, "rb"); if (!fp) throw std::runtime_error(std::string("cannot open ") + v);
        uint32_t h[2]; while (fread(h, 4, 2, fp) == 2 && h[0] < 256 && h[1] <= 65536) { std::string n(h[0], 0); std::vector<float> x(h[1]); if (fread(n.data(), 1, h[0], fp) != h[0] || fread(x.data(), 4, h[1], fp) != h[1]) break; imp[n] = std::move(x); }
        fclose(fp); fprintf(stderr, "ae: importance of %zu matrices from %s\n", imp.size(), v);
    }
    const char * sk = getenv("AE_REQUANT_SKIP"); const std::string skip = sk ? sk : "";
    if (rq) {
        uint64_t key = 1469598103934665603ull; auto mix = [&](const void * d, size_t n) { for (size_t i = 0; i < n; ++i) { key ^= ((const uint8_t *) d)[i]; key *= 1099511628211ull; } };
        for (auto & mp : f.maps) mix(&mp.second, sizeof mp.second);
        struct stat sb; if (stat(path.c_str(), &sb) == 0) mix(&sb.st_mtim.tv_sec, sizeof sb.st_mtim.tv_sec);
        mix(&rq, sizeof rq); mix(skip.data(), skip.size()); for (auto & [n, v] : imp) { mix(n.data(), n.size()); mix(v.data(), v.size() * 4); }
        char kh[40]; snprintf(kh, sizeof kh, "-q%dk-%016llx.bin", rq, (unsigned long long) key); rq_path = counts_path(); rq_path.replace(rq_path.rfind("-counts.bin"), std::string::npos, kh);
        char magic[8]; rq_in = fopen(rq_path.c_str(), "rb"); if (rq_in && (fread(magic, 1, 8, rq_in) != 8 || memcmp(magic, "AENEMO01", 8))) { fclose(rq_in); rq_in = nullptr; }
        if (!rq_in) { fprintf(stderr, "ae: re-quantizing the dense weights to Q%d_K (once, about half a minute)\n", rq); (void) mkdir(rq_path.substr(0, rq_path.rfind('/')).c_str(), 0755); rq_out = fopen((rq_path + ".tmp").c_str(), "wb"); if (rq_out) (void) fwrite("AENEMO01", 1, 8, rq_out); }
    }
    auto W = [&](const char * n) { return skip.find(n) == std::string::npos; };
    head = mat({"output.weight"}, W("head")); n_out = vec("output_norm.weight", nk::E); r_out = vec("hc_head_read.weight", 3);
    for (int i = 0; i < n_layer; ++i) {
        const std::string b = "blk." + std::to_string(i) + "."; auto T = [&](const char * s) { return b + s; };
        Layer l; l.recr = f.get(T("ssm_a.weight")) != nullptr;
        l.am = vec(T("hc_attn_mix.weight"), 9); l.aw = vec(T("hc_attn_write.weight"), 3); l.r_a = vec(T("hc_attn_read.weight"), 3); l.n_a = vec(T("attn_norm.weight"), nk::E);
        l.out = mat({T("attn_output.weight")}, W("out"));
        if (l.recr) {
            l.ir = n_recr++;
            l.qkv = mat({T("attn_q.weight"), T("attn_k.weight"), T("attn_v.weight"), T("attn_gate.weight"), T("ssm_alpha.weight"), T("ssm_beta.weight")}, W("qkv"));
            if (l.qkv.rows != nk::GL) throw std::runtime_error("unexpected recurrent layer shape");
            l.conv = vec(T("ssm_conv1d.weight"), 4 * nk::GC); l.a = vec(T("ssm_a.weight"), nk::GH); l.dt = vec(T("ssm_dt.bias"), nk::GH); l.nw = vec(T("ssm_norm.weight"), nk::GH * nk::GV);
        } else {
            l.ia = n_attn++;
            l.qkv = mat({T("attn_q.weight"), T("attn_k.weight"), T("attn_v.weight"), T("indexer.attn_k.weight")});
            l.iqb = mat({T("indexer.attn_q_b.weight")}); l.iproj = mat({T("indexer.proj.weight")});
            l.iw = {vec(T("indexer.k_norm.weight"), nk::ID), vec(T("indexer.k_norm.bias"), nk::ID), vec(T("indexer.q_norm.weight"), nk::E), vec(T("indexer.q_norm.bias"), nk::E)};
        }
        if (f.get(T("ffn_norm.weight"))) {
            l.ffn = true; l.fm = vec(T("hc_ffn_mix.weight"), 9); l.fw = vec(T("hc_ffn_write.weight"), 3); l.r_f = vec(T("hc_ffn_read.weight"), 3); l.n_f = vec(T("ffn_norm.weight"), nk::E);
            if (f.get(T("ffn_up_exps.weight"))) {
                l.moe = n_moe++;
                l.r_m = vec(T("hc_moe_read.weight"), 3); l.n_m = vec(T("ffn_pre_exp_norm.weight"), nk::E); l.bias = vec(T("exp_probs_b.bias"), nk::NX);
                l.rl = mat({T("ffn_gate_inp.weight"), T("ffn_latent_down.weight")}); l.lu = mat({T("ffn_latent_up.weight")}, W("lat")); l.n_r = vec(T("ffn_routed_norm.weight"), nk::L);
                l.up = mat({T("ffn_up_shexp.weight")}, W("shexp")); l.dn = mat({T("ffn_down_shexp.weight")}, W("shexp"));
                for (const char * s : {"ffn_up_exps.weight", "ffn_down_exps.weight"}) if (f.need(T(s)).type != 39) throw std::runtime_error("the experts must be MXFP4");
            } else { l.up = mat({T("ffn_up.weight")}, W("dense")); l.dn = mat({T("ffn_down.weight")}, W("dense")); }
        }
        L.push_back(l);
    }
    const double w_gib = dev_bytes / GIB;
    if (rq_in) { fclose(rq_in); rq_in = nullptr; }
    if (rq_out) { const bool ok = fclose(rq_out) == 0; rq_out = nullptr; if (!ok || rename((rq_path + ".tmp").c_str(), rq_path.c_str()) != 0) (void) unlink((rq_path + ".tmp").c_str()); }
    if (rq) fprintf(stderr, "ae: dense weights re-quantized to Q%d_K, %.2f -> %.2f GiB in %.1f s%s\n", rq, rq_from / GIB, rq_to / GIB, t_rq, imp.empty() ? ", without an importance matrix" : "");
    // where every expert lies in the files
    auto file_of = [&](const uint8_t * d, int & fd, off_t & off) {
        for (size_t i = 0; i < f.maps.size(); ++i) { const uint8_t * b = (const uint8_t *) f.maps[i].first; if (d >= b && d < b + f.maps[i].second) { fd = (int) i; off = d - b; return; } }
        throw std::runtime_error("expert outside the files");
    };
    for (size_t i = 0; i < f.maps.size(); ++i) {
        std::string q = path; if (i) { char s[16]; snprintf(s, sizeof s, "-%05d-of-", (int) i + 1); q.replace(q.find("-00001-of-"), 10, s); }
        const int fd = ::open(q.c_str(), O_RDONLY | O_DIRECT); if (fd < 0) throw std::runtime_error("cannot open " + q); fds.push_back(fd);
        if (envf("AE_PAGE_CACHE", 1) != 0) { const int b = ::open(q.c_str(), O_RDONLY); if (b < 0) throw std::runtime_error("cannot open " + q); fdb.push_back(b); }
    }
    const int nx = n_moe * nk::NX; ex.resize(nx); fdu.resize(nx); fdd.resize(nx); ou.resize(nx); od.resize(nx);
    for (int i = 0; i < n_layer; ++i) if (L[i].moe >= 0) {
        const std::string b = "blk." + std::to_string(i) + "."; const auto & u = f.need(b + "ffn_up_exps.weight"), & d = f.need(b + "ffn_down_exps.weight");
        for (int e = 0; e < nk::NX; ++e) { const int j = L[i].moe * nk::NX + e; file_of(u.data + e * MU, fdu[j], ou[j]); file_of(d.data + e * MD, fdd[j], od[j]); }
    }
    // buffers
    const size_t n = nb; const int c1 = std::min(nb, CH);
    S = D<float>(n * 3 * nk::E); xa = D<float>(n * nk::E); xm = D<float>(n * nk::E); xf = D<float>(n * nk::E); xl = D<float>(n * nk::L); rx = D<float>(n * nk::RL); xh = D<float>(n * nk::E);
    dnb = D<float>(n * k_use * nk::L); w = D<float>(n * k_use); upd = D<float>(n * nk::E);
    h_emb = H<float>(n * nk::E); h_ids = H<int>(n * k_use); h_arg = H<int>(NOUT);
    qkv = D<float>((size_t) c1 * nk::GL); c = D<float>((size_t) c1 * nk::GC); o = D<float>((size_t) c1 * nk::GH * nk::GV);
    aout = D<float>((size_t) c1 * nk::AH * nk::AD); ffa = D<float>((size_t) c1 * 12288); iq = D<float>((size_t) c1 * (nk::E + nk::IH * nk::ID)); ip = D<float>((size_t) c1 * nk::IH);
    pf_max = std::min(8, (int) envf("AE_PREFETCH", 8)); pf_k = std::min((int) nk::KMAX, k_use + (int) envf("AE_PREFETCH_EXTRA", 0)); h_pred = H<int>((size_t) 8 * nk::KMAX); usage.assign(ex.size(), 0);
    {
        const char * v = getenv("AE_TRACE"); const size_t n = v ? nb : 8; if (v) trace = fopen(v, "wb");
        tr_x = D<float>(n * nk::E); tr_r = D<float>(n * nk::RL); tr_w = D<float>(n * nk::KMAX); if (v) tr_ids = H<int>(2 * n * k_use); const float id[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1}, z[3] = {};
        tr_id = D<float>(9); tr_0 = D<float>(3); HC_(hipMemcpy(tr_id, id, 36, hipMemcpyHostToDevice)); HC_(hipMemcpy(tr_0, z, 12, hipMemcpyHostToDevice));
    }
    if (ctx > nk::TOPK) { score = D<float>((size_t) 128 * ctx); sel = D<int>((size_t) 128 * nk::TOPK); }
    if (vmax > 1) { sv_qkv = D<float>((size_t) n_recr * vmax * nk::GL); }
    logits = D<float>((size_t) NOUT * n_vocab); h_logits = H<float>(n_vocab); tk_keys = H<unsigned long long>(64); tk_lse = H<float>(1); tk_scratch = D<uint8_t>((size_t) (n_vocab / 1024 + 4) * 64 * 24);
    ent_cap = std::max(4096, 16 * k_use); xact = D<float>((size_t) ent_cap * nk::FF);
    jobs = H<nk::ExJob>(NJ); jcap = ent_cap; jtok = H<int>((size_t) NJ * jcap); jdst = H<int>((size_t) NJ * jcap);
    st_floats = (size_t) n_recr * (nk::GH * nk::GV * nk::GD + 3 * nk::GC);
    slots.resize(std::max(1, std::min(16, (int) envf("AE_USERS", 1))));
    for (auto & s : slots) {
        for (auto & q : s.st) { q = D<float>(st_floats); HC_(hipMemset(q, 0, st_floats * 4)); }
        s.kc = D<__half>((size_t) n_attn * ctx * nk::AD); s.vc = D<__half>((size_t) n_attn * ctx * nk::AD); s.ic = D<__half>((size_t) n_attn * ctx * nk::ID);
    }
    fprintf(stderr, "ae: NemoChonk, %d layers (%d recurrent, %d attention, %d MoE), dense weights %.2f GiB, buffers and KV (f16, ctx %d) %.2f GiB, %.1f s\n",
            n_layer, n_recr, n_attn, n_moe, w_gib, ctx, dev_bytes / GIB - w_gib, now() - t0);
    rd = std::make_unique<Reader>(); io_split = std::max(1, std::min(16, (int) envf("AE_IO_SPLIT", 4))); rd->start((int) envf("AE_IO_THREADS", 12));
    place(reserve); fill(); (void) kn;
}

static double sysfs(const std::string & bus, const char * n) {
    FILE * fp = fopen(("/sys/bus/pci/devices/" + bus + "/" + n).c_str(), "r"); if (!fp) return -1;
    unsigned long long v = 0; if (fscanf(fp, "%llu", &v) != 1) v = 0; fclose(fp); return (double) v;
}
static double mem_available() {
    FILE * fp = fopen("/proc/meminfo", "r"); if (!fp) return 0; char b[256]; unsigned long long kb = 0;
    while (fgets(b, sizeof b, fp)) if (sscanf(b, "MemAvailable: %llu", &kb) == 1) break;
    fclose(fp); return kb * 1024.0;
}
void ae_engine::place(double reserve) {
    char bus[64] = {}; HC_(hipDeviceGetPCIBusId(bus, sizeof bus, 0)); for (char * q = bus; *q; ++q) *q = (char) tolower(*q);
    HC_(hipDeviceSynchronize());
    const double vt = sysfs(bus, "mem_info_vram_total"), vu = sysfs(bus, "mem_info_vram_used"), gt = sysfs(bus, "mem_info_gtt_total"), gu = sysfs(bus, "mem_info_gtt_used");
    if (vt <= 0 || gt <= 0) throw std::runtime_error("cannot read the GPU memory counters");
    // 0.35 GiB: scratch the GEMMs and the runtime allocate later
    double vb = vt - vu - reserve * GIB - 0.35 * GIB; if (const double m = envf("AE_BANK_GIB", 0); m > 0) vb = std::min(vb, m * GIB);
    nv = std::min((int) (vb / RB), n_moe * nk::NX);
    if (nv < 96) throw std::runtime_error("not enough VRAM for the expert bank (" + std::to_string(vb / GIB).substr(0, 5) + " GiB free after the reserve): use a smaller --ctx or --ubatch");
    // pinned memory: 2.5 GiB of GTT stay free (more than ~14 GiB pinned loses the device), and 4 GiB of RAM for the desktop
    double rb = std::min(gt - gu - envf("AE_GTT_MARGIN", 2.5) * GIB, mem_available() - envf("AE_RAM_MARGIN", 4.0) * GIB); if (const double m = envf("AE_RAM_GIB", 0); m > 0) rb = std::min(rb, m * GIB);
    nr = std::min((int) (rb / RB), n_moe * nk::NX);
    if (nr < 64) throw std::runtime_error("not enough RAM for the expert cache");
    { void * q; HC_(hipMalloc(&q, (size_t) nv * RB)); dev.push_back(q); bank = (uint8_t *) q; }
    const int per = (int) (GIB / RB);
    for (int i = 0; i < nr; i += per) {
        const int m = std::min(per, nr - i); void * q; HC_(hipHostMalloc(&q, (size_t) m * RB, hipHostMallocMapped)); host.push_back(q);
        if ((uintptr_t) q % PG) throw std::runtime_error("pinned memory is not page-aligned");
        for (int j = 0; j < m; ++j) ram.push_back((uint8_t *) q + (size_t) j * RB);
    }
    v_own.assign(nv, -1); r_own.assign(nr, -1);
    fprintf(stderr, "ae: experts %.2f GiB: %d in VRAM (%.2f GiB), %d in pinned RAM (%.2f GiB), the rest is read from the file\n",
            ex.size() * XB / GIB, nv, nv * XB / GIB, nr, nr * RB / GIB);
}
void ae_engine::fill() {       // the most used experts of earlier runs (--learn) first, else evenly over the layers
    const double t0 = now(); std::vector<int> ord(ex.size()); std::vector<double> cn(ex.size(), 0);
    if (FILE * fp = fopen(counts_path().c_str(), "rb")) { if (fread(cn.data(), 8, cn.size(), fp) != cn.size()) std::fill(cn.begin(), cn.end(), 0); fclose(fp); }
    double mx = 0; for (double v : cn) { if (!(v >= 0) || !std::isfinite(v)) { std::fill(cn.begin(), cn.end(), 0); mx = 0; break; } mx = std::max(mx, v); }
    for (size_t i = 0; i < ord.size(); ++i) ord[i] = (int) i;
    std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return cn[a] != cn[b] ? cn[a] > cn[b] : a % nk::NX < b % nk::NX; });
    for (size_t i = 0; i < ex.size(); ++i) ex[i].score = mx > 0 ? cn[i] / mx : 0;      // (weak: what runs now soon outweighs it)
    usage = cn;
    const int vf = std::min(48, nv / 3), rf = std::min(48, nr / 3), hv = nv - vf, hr = nr - rf;     // free slots for experts in transit
    // VRAM experts pass through the RAM slots, then those are filled
    size_t at = 0;
    for (int i = 0; i < hv;) {
        const int m = std::min({hv - i, nr, 256}); std::atomic<int> left{2 * io_split * m};
        for (int j = 0; j < m; ++j) read(ord[at + j], j, &left);
        while (left.load(std::memory_order_acquire) > 0) std::this_thread::sleep_for(std::chrono::microseconds(200));
        for (int j = 0; j < m; ++j) { const int e = ord[at + j], v = i + j; to_vram(e, j, v); ex[e].v = v; v_own[v] = e; }
        HC_(hipStreamSynchronize(xs)); i += m; at += m;
    }
    const int m = (int) std::min<size_t>(hr, ord.size() - at); std::atomic<int> left{2 * io_split * m};
    for (int j = 0; j < m; ++j) { const int e = ord[at + j]; read(e, j, &left); ex[e].r = j; r_own[j] = e; }
    while (left.load(std::memory_order_acquire) > 0) std::this_thread::sleep_for(std::chrono::microseconds(200));
    if (rd->err) throw std::runtime_error("reading the experts failed");
    filling = false;
    for (int i = hv; i < nv; ++i) v_free.push_back({i, 0});
    for (int i = m; i < nr; ++i) r_free.push_back({i, 0});
    if (!fdb.empty() && mx > 0) {      // the next most used experts: into the page cache while nobody waits (at most the RAM that is free beyond the margin)
        std::vector<int> rest(ord.begin() + at + m, ord.end()); rest.resize(std::min<size_t>(rest.size(), (size_t) (std::max(0.0, mem_available() - envf("AE_RAM_MARGIN", 4.0) * GIB) / XB)));
        while (!rest.empty() && cn[rest.back()] <= 0) rest.pop_back();
        warm = std::thread([this, rest] {
            std::vector<uint8_t> b(1 << 18);
            for (int e : rest) for (int k = 0; k < 2; ++k) {
                const int fd = fdb[k ? fdd[e] : fdu[e]]; const off_t o = k ? od[e] : ou[e]; (void) posix_fadvise(fd, o, (off_t) MU, POSIX_FADV_WILLNEED);
                for (size_t q = 0; q < MU; q += b.size()) { if (warm_stop) return; (void) !pread(fd, b.data(), std::min(b.size(), MU - q), o + (off_t) q); }     // waits for the disk: one range at a time
            } });
    }
    const double gb = (at + m) * XB / 1e9;
    fprintf(stderr, "ae: read %.1f GB of experts in %.1f s%s\n", gb, now() - t0, mx > 0 ? ", ranked by earlier use" : "");
}

// ---------------------------------------------------------------- one layer's experts for n tokens (ids in h_ids)
void ae_engine::moe(Layer & l, int n, hipEvent_t pev) {      // pev: the next MoE layer's prediction is in h_pred once it is done
    const int base = l.moe * nk::NX, K = k_use;
    std::vector<int> cnt(nk::NX, 0), at(nk::NX, 0), use;
    for (int i = 0; i < n * K; ++i) { const int e = h_ids[i]; if (e < 0 || e >= nk::NX) throw std::runtime_error("bad expert id"); if (!cnt[e]++) use.push_back(e); }
    std::vector<std::vector<int>> ents(nk::NX); for (int e : use) ents[e].reserve(cnt[e]);
    for (int i = 0; i < n * K; ++i) ents[h_ids[i]].push_back(i);
    poll(false); poll_pre();
    for (int e : use) { ex[base + e].cur = 1; ex[base + e].score += inc * cnt[e]; usage[base + e] += cnt[e]; }
    std::vector<int> mine; mine.swap(named);                  // named for this layer one layer ago
    bool asked = false; auto ahead = [&] { if (asked) return; asked = true; if (pev) { wait_ev(pev, "prediction"); ev_pool.push_back(pev); prefetch(base + nk::NX, n); } };
    if (use.size() > 32) std::sort(use.begin(), use.end(), [&](int a, int b) { return cnt[a] > cnt[b]; });
    struct Item { int e, v = -1, r = -1, st = 0; std::atomic<int> left{0}; };     // st: 0 waiting, 1 reading, 2 in VRAM, 3 launched
    std::vector<std::unique_ptr<Item>> it; size_t n_left = use.size(), n_ready = 0;
    for (int e : use) {
        auto x = std::make_unique<Item>(); x->e = base + e; const Ex & q = ex[x->e];
        if (q.v >= 0) { x->st = 2; x->v = q.v; ++n_ready; s_hit += cnt[e]; } else if (q.r >= 0) s_ram += cnt[e]; else s_ssd += cnt[e];
        if (q.v < 0 && q.pv >= 0) { x->st = 2; x->v = q.pv; x->r = q.r; ex[x->e].pv = -1; ++n_ready; }
        it.push_back(std::move(x));
    }
    int prom = n > 16 ? 24 : 1 << 30;
    const double t0 = now(); double last = t0;
    // an expert's path (integer dots or matrix cores) follows from the batch and its own token count alone: results must not depend on
    // what else is loaded, and a verified draft (up to 8 tokens) must equal single steps
    auto wide = [&](int e) { return n > 8 && cnt[e - base] > 6; };
    auto launch1 = [&](bool wd) {
        if (std::none_of(it.begin(), it.end(), [&](const auto & x) { return x->st == 2 && wide(x->e) == wd; })) return;
        // the free job slot (its last launch must be done)
        const int js = job_at; while (job_seq[js] > done) poll(true);
        nk::ExJob & J = jobs[js]; int ne = 0, en = 0, mc = 0; std::vector<Item *> in;
        for (auto & x : it) if (x->st == 2 && wide(x->e) == wd) {
            const int e = x->e - base, c0 = cnt[e] - at[e]; if (ne == nk::NX || en >= jcap) break;
            const int m = std::min(c0, jcap - en); if (m < c0 && en > 0) continue;       // a list longer than a whole job is split
            J.up[ne] = bank + (size_t) x->v * RB + ou[x->e] % PG; J.dn[ne] = bank + (size_t) x->v * RB + RP + od[x->e] % PG; J.off[ne] = en;
            for (int i = 0; i < m; ++i) { const int q = ents[e][at[e] + i]; jtok[(size_t) js * jcap + en + i] = q / K; jdst[(size_t) js * jcap + en + i] = q; }
            at[e] += m; en += m; ++ne; mc = std::max(mc, m);
            if (at[e] == cnt[e]) { x->st = 3; in.push_back(x.get()); }
        }
        J.off[ne] = en;
        if (copied) { hipEvent_t ev = event(); HC_(hipEventRecord(ev, xs)); HC_(hipStreamWaitEvent(st, ev, 0)); inflight.push_back({seq, ev}); copied = false; }
        const double tl = now(); nk::experts(st, &J, ne, jtok + (size_t) js * jcap, jdst + (size_t) js * jcap, rx + nk::NX, xact, dnb, wd ? nk::EX_WIDE : ex_f32 ? nk::EX_F32 : nk::EX_INT8);
        hipEvent_t ev = event(); HC_(hipEventRecord(ev, st)); inflight.push_back({++seq, ev}); t_ex += now() - tl; ++n_ex; job_seq[js] = seq; job_at = (js + 1) % NJ;
        n_left -= in.size(); n_ready -= in.size(); last = now();
        for (Item * x : in) {
            Ex & q = ex[x->e]; q.cur = 0;
            if (q.v >= 0) continue;                                      // was in VRAM
            const int vv = prom > 0 ? least(v_own, q.score) : -1;
            if (vv >= 0 && swaps.size() < 32) {
                const int u = v_own[vv]; --prom; ++s_prom;
                bool keep = true;                                        // u moves to RAM; if this expert came from the file, only in place of a less used one
                if (q.r < 0) { const int rv = least(r_own, ex[u].score); if (rv >= 0) { ex[r_own[rv]].r = -1; r_own[rv] = -1; r_free.push_back({rv, seq}); } else keep = false; }
                else r_own[q.r] = -1;
                const int r = x->r; q.r = -1; q.v = x->v; v_own[x->v] = x->e;
                if (keep) {
                    swaps.push_back({u, vv, r, seq, nullptr}); ex[u].mv = 1;
                } else { ex[u].v = -1; v_own[vv] = -1; v_free.push_back({vv, seq}); r_free.push_back({r, seq}); }
            } else {
                v_free.push_back({x->v, seq});
                if (q.r < 0) {                                           // came from the file: stays in RAM if it is used more than the least used one there
                    const int rv = least(r_own, q.score);
                    if (rv >= 0) { ex[r_own[rv]].r = -1; r_own[rv] = -1; r_free.push_back({rv, seq}); q.r = x->r; r_own[x->r] = x->e; }
                    else r_free.push_back({x->r, seq});
                }
            }
        }
    };
    struct Drain { std::vector<std::unique_ptr<Item>> & it; ~Drain() { for (auto & x : it) while (x->left.load(std::memory_order_acquire) > 0) std::this_thread::yield(); } } drain{it};   // (an error must not free what the readers write to)
    auto launch = [&] { launch1(false); launch1(true); };
    if (n_ready && (n_ready == n_left || n <= 16)) launch();             // what is there already runs while the rest is fetched
    while (n_left) {
        bool moved = false;
        for (auto & px : it) {
            Item & x = *px;
            if (x.st == 0) {
                const Ex & q = ex[x.e]; if (q.rd) continue;                  // on its way since the last layer
                if (q.v >= 0) { x.v = q.v; x.st = 2; ++n_ready; moved = true; continue; }
                if (q.r < 0 && x.r < 0) { const int r = take(r_free); if (r < 0) continue; x.r = r; x.left = 2 * io_split; x.st = 1; read(x.e, r, &x.left); moved = true; continue; }
                x.r = q.r; x.st = 1; x.left = 0;
            }
            if (x.st == 1 && x.left.load(std::memory_order_acquire) == 0) {
                const int v = take(v_free); if (v < 0) continue;
                x.v = v; to_vram(x.e, x.r, v); x.st = 2; ++n_ready; moved = true;
            }
        }
        if (rd->err) throw std::runtime_error("reading an expert from the model file failed");
        if (n_ready && (n_ready == n_left || n_ready >= 24)) { launch(); continue; }
        if (!moved) {
            const double w0 = now(); int why = 4;
            for (auto & px : it) { const Item & x = *px; if (x.st == 3 || x.st == 2) continue; const int y = x.st == 1 ? (x.left.load() ? 0 : 3) : ex[x.e].rd ? 1 : 2; why = std::min(why, y); }
            struct Acc { ae_engine * e; int w; double t; ~Acc() { e->st_t[w] += now() - t; ++e->st_n[w]; } } acc{this, why, w0};
            ahead(); poll(false); poll_pre();
            if (n_ready && v_free.empty()) { launch(); continue; }
            if (now() - last > 20) throw std::runtime_error("fetching experts made no progress for 20 s");
            _mm_pause();
        }
    }
    ahead();
    for (int e : mine) { Ex & x = ex[e]; x.keep = 0; if (x.pv >= 0) { v_free.push_back({x.pv, seq}); x.pv = -1; } }      // (a copy nobody needed; the expert stays in RAM)
    for (int e : named) ex[e].keep = 1;
    if (pev) copy_ahead();
    t_io += now() - t0;
}

void ae_engine::ffn(const Mat & up, const Mat & dn, int n) {
    for (int i = 0; i < n; i += CH) {
        const int m = std::min(CH, n - i);
        mm(up, xf + (size_t) i * nk::E, nk::E, ffa, up.rows, m); nk::act(st, ffa, (size_t) m * up.rows); mm(dn, ffa, up.rows, upd + (size_t) i * nk::E, nk::E, m);
    }
}
void ae_engine::attn_part(Layer & l, int, int n, int pos, float * sin, float * sout, bool save) {
    constexpr size_t SS = (size_t) nk::GH * nk::GV * nk::GD, CS = 3 * nk::GC;
    if (l.recr) {
        const size_t so = l.ir * (SS + CS); float * si = sin + so, * sx = sout + so;
        for (int i = 0; i < n; i += CH) {
            const int m = std::min(CH, n - i); const float * x = xa + (size_t) i * nk::E;
            float * q = save ? sv_qkv + (size_t) l.ir * vmax * nk::GL : qkv;
            mm(l.qkv, x, nk::E, q, nk::GL, m);
            const float * s0 = i ? sx : si;
            nk::gdp(st, q, s0 + SS, sx + SS, l.conv, s0, sx, l.a, l.dt, l.nw, c, o, aout, m, eps);
            mm(l.out, aout, nk::GH * nk::GV, upd + (size_t) i * nk::E, nk::E, m);
        }
    } else {
        Slot & s = slots[slot]; __half * kc = s.kc + (size_t) l.ia * ctx * nk::AD, * vc = s.vc + (size_t) l.ia * ctx * nk::AD, * ic = s.ic + (size_t) l.ia * ctx * nk::ID;
        for (int i = 0; i < n;) {
            const bool sp = pos + i + 1 > nk::TOPK;                     // from here on only the indexer's best keys
            int m = std::min(sp ? 128 : CH, n - i); if (!sp) m = std::min(m, nk::TOPK - (pos + i));
            const float * x = xa + (size_t) i * nk::E; const int ld = l.qkv.rows;
            mm(l.qkv, x, nk::E, qkv, ld, m);
            nk::kv_store(st, qkv, ld, l.iw, kc, vc, ic, pos + i, m, eps_ln);
            if (sp) {
                float * iqq = iq + (size_t) m * nk::E;
                nk::idx_q(st, x, l.iw, iq, m, eps_ln); mm(l.iqb, iq, nk::E, iqq, nk::IH * nk::ID, m); mm(l.iproj, x, nk::E, ip, nk::IH, m);
                nk::idx_select(st, iqq, ip, ic, score, sel, pos + i, m, ctx);
            }
            nk::attn(st, qkv, ld, kc, vc, sp ? sel : nullptr, aout, pos + i, m);
            mm(l.out, aout, nk::AH * nk::AD, upd + (size_t) i * nk::E, nk::E, m);
            i += m;
        }
    }
}
void ae_engine::forward(const int * toks, int n, int nout, float * sin, float * sout, bool save) {
    const double t0 = now(); const int pos = (int) slots[slot].hist.size();
    for (int i = 0; i < n; ++i) { if (toks[i] < 0 || toks[i] >= n_vocab) throw std::runtime_error("token id out of range"); hq::deq_row(f.need("token_embd.weight").type, emb + (size_t) toks[i] * emb_rb, h_emb + (size_t) i * nk::E, nk::E); }
    t_emb += now() - t0; prog0 = prog;
    if (inc > 1e200) { for (auto & x : ex) x.score /= inc; inc = 1; }
    auto reads = [&](nk::HcArgs & a, int il) {       // what the next layer (or the head) reads from the streams
        if (il == n_layer) { a.r[0] = r_out; a.nw[0] = n_out; a.x[0] = xh; return; }
        a.r[0] = L[il].r_a; a.nw[0] = L[il].n_a; a.x[0] = xa;
        if (L[il].moe >= 0) { a.r[1] = L[il].r_m; a.nw[1] = L[il].n_m; a.x[1] = xm; }
    };
    part(-1);
    { nk::HcArgs a{}; reads(a, 0); nk::hc_step(st, S, h_emb, a, n, eps, true); }
    for (int il = 0; il < n_layer; ++il) {
        Layer & l = L[il]; hipEvent_t ev = nullptr, pev = nullptr;
        if (trace && l.moe >= 0) { HC_(hipStreamSynchronize(st)); tr_old.assign(tr_ids, tr_ids + 2 * n * k_use); }
        if (l.moe >= 0) {
            mm(l.rl, xm, nk::E, rx, nk::RL, n); nk::route(st, rx, l.bias, std::max(k_own, k_use), k_use, wscale, h_ids, w, n);
            ev = event(); HC_(hipEventRecord(ev, st));
            if (n <= pf_max && il + 1 < n_layer && L[il + 1].moe >= 0) { predict(il + 1, n, h_pred, pf_k); pev = event(); HC_(hipEventRecord(pev, st)); }
            (void) hipStreamQuery(st);
            part(0);
        }
        if (trace && il + 1 < n_layer && L[il + 1].moe >= 0) predict(il + 1, n, tr_ids, k_use);
        attn_part(l, il, n, pos, sin, sout, save); part(l.recr ? 1 : 2);
        { nk::HcArgs a{}; a.mix = l.am; a.w = l.aw; if (l.ffn) { a.r[0] = l.r_f; a.nw[0] = l.n_f; a.x[0] = xf; } else reads(a, il + 1); nk::hc_step(st, S, upd, a, n, eps, false); } part(3);
        if (trace && il + 1 < n_layer && L[il + 1].moe >= 0) predict(il + 1, n, tr_ids + n * k_use, k_use);
        if (l.ffn) {
            ffn(l.up, l.dn, n); part(4);
            if (l.moe >= 0) {
                (void) hipStreamQuery(st);
                const double t1 = now(); wait_ev(ev, "router"); ev_pool.push_back(ev); t_wait += now() - t1;
                moe(l, n, pev); part(5);
                if (trace) { const int h[4] = {l.moe, n, k_use, pos}; fwrite(h, 4, 4, trace); fwrite(h_ids, 4, (size_t) n * k_use, trace); fwrite(tr_old.data(), 4, tr_old.size(), trace); }
                nk::combine(st, dnb, w, l.n_r, xl, k_use, n, eps);
                mm(l.lu, xl, nk::L, upd, nk::E, n, 1.f); part(6);
            }
            nk::HcArgs a{}; a.mix = l.fm; a.w = l.fw; reads(a, il + 1); nk::hc_step(st, S, upd, a, n, eps, false); part(3);
        }
        prog = prog0 + (double) n * (il + 1) / n_layer;
    }
    last_out = nout;
    if (nout) { mm(head, xh + (size_t) (n - nout) * nk::E, nk::E, logits, n_vocab, nout); bk::argmax_rows(st, logits, n_vocab, n_vocab, h_arg, nout); lsel = logits + (size_t) (nout - 1) * n_vocab; }
    hipEvent_t ev = event(); HC_(hipEventRecord(ev, st)); wait_ev(ev, "step"); ev_pool.push_back(ev); prog = prog0 + n; part(7);
    for (int i = 0; i < n; ++i) inc *= inc_step;
    ++s_steps; const double dt = (now() - t0) * 1e3; t_kern += dt; if (n <= 8) { ++nt_n[n - 1]; nt_ms[n - 1] += dt; }
}
void ae_engine::free_all() {
    if (profile && s_steps) { const char * nm[8] = {"router + latent down", "recurrence", "attention", "streams", "dense / shared FFN", "experts", "combine + latent up", "head"};
        for (int i = 0; i < 8; ++i) fprintf(stderr, "ae: %-22s %8.2f ms per launch\n", nm[i], pt[i] * 1e3 / s_steps); }
    if (envf("AE_STATS", 0) != 0 && s_steps) { const char * nm[5] = {"a file read", "a read ahead", "a RAM slot", "a VRAM slot", "launches"};
        for (int i = 0; i < 5; ++i) fprintf(stderr, "ae: waiting for %-14s %7.2f ms per launch\n", nm[i], st_t[i] * 1e3 / s_steps);
        fprintf(stderr, "ae: per launch: %.1f experts named ahead, %.1f of them read ahead from the file; experts %.2f ms, router %.2f ms, all %.2f ms\n", (double) n_named / s_steps, (double) n_pre / s_steps, t_io * 1e3 / s_steps, t_wait * 1e3 / s_steps, t_kern / s_steps); }
    if (envf("AE_STATS", 0) != 0) fprintf(stderr, "ae: host time per call: copy to VRAM %.1f us (%llu), to RAM (%llu), expert launch %.1f us (%llu)\n", t_h2d * 1e6 / std::max<uint64_t>(n_h2d, 1), (unsigned long long) n_h2d,
        (unsigned long long) n_d2h, t_ex * 1e6 / std::max<uint64_t>(n_ex, 1), (unsigned long long) n_ex);
    if (st) (void) hipStreamSynchronize(st); if (xs) (void) hipStreamSynchronize(xs); if (ds) (void) hipStreamSynchronize(ds);
    if (trace) fclose(trace);
    warm_stop = true; if (warm.joinable()) warm.join();
    if (learn && !ex.empty()) { std::vector<double> c0; double sum = 0; for (double v : usage) sum += v; const double f = std::min(1.0, 20000.0 * n_moe * k_use / std::max(sum, 1.0)); for (double v : usage) c0.push_back(v * f);   // about the last 20,000 tokens
        const std::string p = counts_path(), t = p + ".tmp";
        if (FILE * fp = fopen(t.c_str(), "wb")) { const bool ok = fwrite(c0.data(), 8, c0.size(), fp) == c0.size(); if (fclose(fp) == 0 && ok) (void) rename(t.c_str(), p.c_str()); } }
    if (!col.empty()) if (FILE * fp = fopen(col_path.c_str(), "wb")) {
        for (auto & [n, c] : col) { const uint32_t h[2] = {(uint32_t) n.size(), (uint32_t) c.first.size()}; std::vector<float> v; for (double x : c.first) v.push_back((float) (x / c.second)); fwrite(h, 4, 2, fp); fwrite(n.data(), 1, n.size(), fp); fwrite(v.data(), 4, v.size(), fp); }
        fclose(fp); fprintf(stderr, "ae: importance of %zu matrices written to %s\n", col.size(), col_path.c_str());
    }
    rd.reset(); for (void * p : dev) (void) hipFree(p); for (void * p : host) (void) hipHostFree(p); for (int d : fds) ::close(d); for (int d : fdb) ::close(d); fdb.clear();
    dev.clear(); host.clear(); fds.clear();
}

// ------------------------------------------------------------------ C API (engine.hpp)
template <class F> static int guard(const char * what, F && fn) { try { return fn(); } catch (const std::exception & e) { fprintf(stderr, "ae: %s: %s\n", what, e.what()); return -2; } }
extern "C" {
void ae_free(ae_engine * e) { if (!e) return; e->free_all(); delete e; }
ae_engine * ae_load(const char * path, int ctx, double reserve) {
    auto * e = new ae_engine; if (guard("load", [&] { e->load(path, ctx, reserve); return 0; }) == 0) return e;
    e->learn = false; ae_free(e); return nullptr;
}
int ae_batch_max(ae_engine * e) { return e->nb; }
int ae_batch(ae_engine * e, const int * t, int n, int n_out) {
    return guard("batch", [&] {
        if (n < 1 || n > e->nb || n_out < 0 || n_out > std::min(n, (int) ae_engine::NOUT) || e->pend) throw std::runtime_error("bad arguments"); e->check(n);
        Slot & s = e->slots[e->slot]; float * p = s.st[s.cur]; e->forward(t, n, n_out, p, p, false); s.hist.insert(s.hist.end(), t, t + n); return n_out ? e->h_arg[n_out - 1] : -1; });
}
int ae_step(ae_engine * e, int tok, int want) { return ae_batch(e, &tok, 1, want ? 1 : 0); }
int ae_batch_argmax(ae_engine * e, int * out) { for (int i = 0; i < e->last_out; ++i) out[i] = e->h_arg[i]; return e->last_out; }
int ae_batch_select(ae_engine * e, int i) { if (i < 0 || i >= e->last_out) return -1; e->lsel = e->logits + (size_t) i * e->n_vocab; return 0; }
int ae_verify_select(ae_engine * e, int i) { return ae_batch_select(e, i); }
int ae_verify_max(ae_engine * e) { return e->vmax; }
int ae_verify(ae_engine * e, const int * t, int n, int * out) {
    return guard("verify", [&] {
        if (n < 1 || n > e->vmax || e->pend) throw std::runtime_error("bad arguments"); e->check(n);
        Slot & s = e->slots[e->slot]; e->forward(t, n, n, s.st[s.cur], s.st[s.cur ^ 1], e->vmax > 1);
        for (int i = 0; i < n; ++i) out[i] = e->h_arg[i]; e->pend = n; e->pend_toks.assign(t, t + n); return 0; });
}
int ae_accept(ae_engine * e, int m) {     // the attention keys are positional; the recurrence runs again over the kept tokens from the state before
    return guard("accept", [&] {
        if (m < 1 || m > e->pend) throw std::runtime_error("bad arguments");
        Slot & s = e->slots[e->slot];
        if (m < e->pend) {
            constexpr size_t SS = (size_t) nk::GH * nk::GV * nk::GD, CS = 3 * nk::GC;
            for (auto & l : e->L) if (l.recr) { const size_t so = l.ir * (SS + CS); const float * a = s.st[s.cur] + so; float * b = s.st[s.cur ^ 1] + so;
                nk::gdp(e->st, e->sv_qkv + (size_t) l.ir * e->vmax * nk::GL, a + SS, b + SS, l.conv, a, b, l.a, l.dt, l.nw, e->c, e->o, e->aout, m, e->eps); }
        }
        s.cur ^= 1; s.hist.insert(s.hist.end(), e->pend_toks.begin(), e->pend_toks.begin() + m); e->pend = 0; return 0; });
}
const float * ae_logits(ae_engine * e) { return guard("logits", [&] { HC_(hipMemcpy(e->h_logits, e->lsel, (size_t) e->n_vocab * 4, hipMemcpyDeviceToHost)); return 0; }) == 0 ? e->h_logits : nullptr; }
int ae_topk(ae_engine * e, int K, float temp, int * ids, float * lg, float * lse) {
    if (K < 1 || K > 64 || !(temp > 0.f) || !e->lsel) return -1;
    return guard("topk", [&] {
        k::launch_topk(e->st, e->lsel, e->n_vocab, K, temp, e->tk_keys, e->tk_lse, e->tk_scratch); HC_(hipStreamSynchronize(e->st)); *lse = *e->tk_lse;
        for (int i = 0; i < K; ++i) { unsigned u = (unsigned) (e->tk_keys[i] >> 32); u = (u & 0x80000000u) ? (u & 0x7fffffffu) : ~u; float v; memcpy(&v, &u, 4); ids[i] = (int) (0xffffffffu - (unsigned) (e->tk_keys[i] & 0xffffffffull)); lg[i] = v; }
        return K; });
}
int ae_n_vocab(ae_engine * e) { return e->n_vocab; }
int ae_n_past(ae_engine * e) { return (int) e->slots[e->slot].hist.size(); }
int ae_n_ctx(ae_engine * e) { return e->ctx; }
int ae_n_embd(ae_engine *) { return nk::E; }
int ae_n_slots(ae_engine * e) { return (int) e->slots.size(); }
int ae_slot_select(ae_engine * e, int s) { if (s < 0 || s >= (int) e->slots.size() || e->pend) return -1; e->slot = s; return 0; }
void ae_reset(ae_engine * e) { Slot & s = e->slots[e->slot]; e->pend = 0; s.hist.clear(); (void) hipStreamSynchronize(e->st); (void) hipMemset(s.st[s.cur], 0, e->st_floats * 4); }
int ae_state_save(ae_engine * e, int id) {
    return guard("state_save", [&] { if (id < 0 || id >= 4096 || e->pend) throw std::runtime_error("bad arguments"); Slot & s = e->slots[e->slot]; Ckpt & c = e->ck[id]; c.d.resize(e->st_floats * 4); c.hist = s.hist;
        HC_(hipStreamSynchronize(e->st)); HC_(hipMemcpy(c.d.data(), s.st[s.cur], c.d.size(), hipMemcpyDeviceToHost)); return 0; });
}
int ae_state_load(ae_engine * e, int id) {
    auto it = e->ck.find(id); if (it == e->ck.end()) return -1;
    return guard("state_load", [&] { Slot & s = e->slots[e->slot]; e->pend = 0; HC_(hipStreamSynchronize(e->st)); HC_(hipMemcpy(s.st[s.cur], it->second.d.data(), it->second.d.size(), hipMemcpyHostToDevice)); s.hist = it->second.hist; return 0; });
}
int ae_state_drop(ae_engine * e, int id) { return e->ck.erase(id) ? 0 : -1; }
double ae_progress(ae_engine * e) { return e->prog; }
// VRAM hits, all misses, swaps into VRAM, launches, VRAM slots, the experts elsewhere
void ae_stats(ae_engine * e, double * o) { o[0] = (double) e->s_hit; o[1] = (double) (e->s_ram + e->s_ssd); o[2] = (double) e->s_prom; o[3] = (double) e->s_steps; o[4] = e->nv; o[5] = (double) e->ex.size() - e->nv; }
void ae_tier_stats(ae_engine * e, double * o) { o[0] = (double) e->s_hit; o[1] = (double) e->s_ram; o[2] = (double) e->s_ssd; o[3] = e->t_wait * 1e3; o[4] = e->t_io * 1e3; o[5] = e->t_kern; }
void ae_info(ae_engine * e, double * o) { o[0] = e->dev_bytes / GIB; o[1] = e->nv * XB / GIB; o[2] = e->nr * RB / GIB; o[3] = e->nv; o[4] = (double) e->ex.size() - e->nv; o[5] = e->k_use; }
int ae_timing(ae_engine * e, double * o, int n) {
    double v[20] = {(double) e->s_steps, e->t_kern, e->t_emb * 1e3, e->t_io * 1e3}; for (int i = 0; i < 8; ++i) { v[4 + 2 * i] = (double) e->nt_n[i]; v[5 + 2 * i] = e->nt_ms[i]; }
    const int m = std::min(n, 20); for (int i = 0; i < m; ++i) o[i] = v[i]; return m;
}
void ae_wide_stats(ae_engine *, double * o) { o[0] = o[1] = o[2] = o[3] = 0; }
int ae_pci_bus_id(ae_engine *, char * b, int n) { return hipDeviceGetPCIBusId(b, n, 0) == hipSuccess ? 0 : -1; }
}
