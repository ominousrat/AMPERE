// Standalone verification of TreeWY Gated DeltaNet recurrence + ancestor-mask mattn::attn<8>
// against exact branch-by-branch sequential references on random 8-node trees.
// hipcc -O3 -std=c++20 --offload-arch=gfx1200 -I engine/src engine/test/treewy_test.hip -o engine/build/treewy_test
#include "q8.hpp"
#include "mattn.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include <algorithm>

using namespace k;

#define HC(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e_)); exit(1); } } while (0)

constexpr int NT = 256, N8 = 8, DK = 128, NK = 16, NV = 32, NCH = 2 * NK * DK + NV * DK;

struct TreeMeta {
    int nt;
    int parent[N8];
    unsigned anc_mask[N8];
    int8_t conv_src[N8][4];
};

struct GdnTreeSmem {
    float red[128];
    float q[N8][DK], k[N8][DK], v[N8][DK], o[N8][DK];
    float rk[N8][DK], rq[N8][DK];
    float beta[N8], decay[N8], A[N8], D[N8][N8], gkk[N8][N8], gkq[N8][N8];
};

__shared__ GdnTreeSmem gs;

template <int V> __device__ __forceinline__ void bsumv(float * v) {
    xp_run<V, 32>(v);
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    __syncthreads();
    if (XP<V, 32>::writer(lane)) {
        const int b0 = XP<V, 32>::base(lane);
#pragma unroll
        for (int j = 0; j < XP<V, 32>::OUT; ++j) gs.red[w * V + b0 + j] = v[j];
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < V; ++i) {
        float a = 0.f;
#pragma unroll
        for (int ww = 0; ww < 8; ++ww) a += gs.red[ww * V + i];
        v[i] = a;
    }
}

__global__ __launch_bounds__(NT) void gdn_treewy_k(
    TreeMeta tm,
    const float * __restrict__ cs,       // [3][NCH]
    const float * __restrict__ big,      // [N8][NCH + NV*DK + 2*NV]
    int ldb,
    const float * __restrict__ conv_w,   // [NCH][4]
    const float * __restrict__ dt,       // [NV]
    const float * __restrict__ ssm_a,    // [NV]
    const float * __restrict__ ssm_norm, // [DK]
    const float * __restrict__ state_in, // [NV][DK][DK]
    float * __restrict__ out,            // [N8][NV][DK]
    float eps)
{
    const int h = blockIdx.x, kh = h % NK;
    const int t = threadIdx.x, lane = t & 31, w = t >> 5, nt = tm.nt;
    const bool qv = t < DK;
    const int c0 = qv ? kh * DK + t : NK * DK + kh * DK + t - DK;
    const int c1 = 2 * NK * DK + h * DK + (t & (DK - 1));
    float x0[3 + N8], x1[3 + N8], zr[N8];
    for (int i = 0; i < 3; ++i) { x0[i] = cs[(size_t) i * NCH + c0]; x1[i] = cs[(size_t) i * NCH + c1]; }
    for (int n = 0; n < N8; ++n) {
        const float * bn = big + (size_t) n * ldb;
        x0[3 + n] = bn[c0]; x1[3 + n] = bn[c1]; zr[n] = bn[NCH + h * DK + (t & (DK - 1))];
    }
    const float4 w0 = *(const float4 *) (conv_w + 4 * c0), w1 = *(const float4 *) (conv_w + 4 * c1);
    const float * ba = big + (size_t) min(t, N8 - 1) * ldb + NCH + NV * DK;
    const float sb_ = ba[h], sa_ = ba[NV + h], dt_ = dt[h], aa_ = ssm_a[h];
    const float wn = ssm_norm[t & (DK - 1)];

    float red[2 * N8], zg[N8];
    for (int n = 0; n < N8; ++n) {
        red[n] = red[N8 + n] = 0.f; zg[n] = 0.f;
        if (n >= nt) continue;
        const int i0 = tm.conv_src[n][0] + 3, i1 = tm.conv_src[n][1] + 3;
        const int i2 = tm.conv_src[n][2] + 3, i3 = tm.conv_src[n][3] + 3;
        const float y0 = silu(w0.x * x0[i0] + w0.y * x0[i1] + w0.z * x0[i2] + w0.w * x0[i3]);
        if (qv) {
            gs.q[n][t] = y0; red[n] = y0 * y0;
            gs.v[n][t] = silu(w1.x * x1[i0] + w1.y * x1[i1] + w1.z * x1[i2] + w1.w * x1[i3]);
            zg[n] = sigm(zr[n]);
        } else {
            gs.k[n][t - DK] = y0; red[N8 + n] = y0 * y0;
        }
    }
    if (t < nt) {
        gs.beta[t] = sigm(sb_);
        float aa = sa_ + dt_;
        aa = aa > 20.0f ? aa : log1pf(__expf(aa));
        gs.decay[t] = __expf(aa * aa_);
    }
    const float4 * sb = (const float4 *) (state_in + (size_t) h * DK * DK) + lane;
    float4 S[16];
#pragma unroll
    for (int c = 0; c < 16; ++c) S[c] = sb[(size_t) (16 * w + c) * (DK / 4)];
    bsumv<2 * N8>(red);
    // Normalize q and k in-place, and compute cumulative decay A[n] and pairwise path decays D[a][n] (division-free!)
    if (qv) {
        for (int n = 0; n < nt; ++n) gs.q[n][t] *= rsqrtf(red[n] + eps);
    } else {
        for (int n = 0; n < nt; ++n) gs.k[n][t - DK] *= rsqrtf(red[N8 + n] + eps);
    }
    if (t == 0) {
        for (int n = 0; n < nt; ++n) {
            const int p = tm.parent[n];
            const float dn = gs.decay[n];
            gs.A[n] = p >= 0 ? dn * gs.A[p] : dn;
            gs.D[n][n] = 1.0f;
            for (int a = 0; a < n; ++a) gs.D[a][n] = (p >= 0 && ((tm.anc_mask[p] >> a) & 1u)) ? dn * gs.D[a][p] : 0.f;
        }
    }
    __syncthreads();

    // 1. S_root * k_n and S_root * q_n (S stays completely unmodified in registers!)
    for (int n = 0; n < nt; ++n) {
        const float4 k4 = ((const float4 *) gs.k[n])[lane];
        const float4 q4 = ((const float4 *) gs.q[n])[lane];
        float pk[16], pq[16];
#pragma unroll
        for (int c = 0; c < 16; ++c) {
            pk[c] = S[c].x * k4.x + S[c].y * k4.y + S[c].z * k4.z + S[c].w * k4.w;
            pq[c] = S[c].x * q4.x + S[c].y * q4.y + S[c].z * q4.z + S[c].w * q4.w;
        }
        xp_run<16, 32>(pk);
        xp_run<16, 32>(pq);
        if ((lane & 1) == 0) {
            gs.rk[n][16 * w + lane / 2] = pk[0];
            gs.rq[n][16 * w + lane / 2] = pq[0];
        }
    }
    // 2. 8x8 Gram matrices gkk[a][n] = k_a . k_n, gkq[a][n] = k_a . q_n (wave w handles node n = w)
    if (w < nt) {
        const float4 kn = ((const float4 *) gs.k[w])[lane];
        const float4 qn = ((const float4 *) gs.q[w])[lane];
        const unsigned am = tm.anc_mask[w];
        for (int a = 0; a <= w; ++a) {
            if (!((am >> a) & 1u)) continue;
            const float4 ka = ((const float4 *) gs.k[a])[lane];
            const float dk = dsum<32>(ka.x * kn.x + ka.y * kn.y + ka.z * kn.z + ka.w * kn.w);
            const float dq = dsum<32>(ka.x * qn.x + ka.y * qn.y + ka.z * qn.z + ka.w * qn.w);
            if (lane == 0) { gs.gkk[a][w] = dk; gs.gkq[a][w] = dq; }
        }
    }
    __syncthreads();

    // 3. TreeWY triangular solve for pseudo-values u[n][t] and outputs o[n][t] (128 threads = 128 dims!)
    if (t < DK) {
        float u[N8];
        const float inv_sq = rsqrtf((float) DK);
        for (int n = 0; n < nt; ++n) {
            const unsigned am = tm.anc_mask[n];
            float sk = gs.A[n] * gs.rk[n][t];
            for (int a = 0; a < n; ++a) {
                if ((am >> a) & 1u) sk += gs.D[a][n] * gs.gkk[a][n] * u[a];
            }
            u[n] = gs.beta[n] * (gs.v[n][t] - sk);
            float ov = gs.A[n] * gs.rq[n][t];
            for (int a = 0; a <= n; ++a) {
                if ((am >> a) & 1u) ov += gs.D[a][n] * gs.gkq[a][n] * u[a];
            }
            gs.o[n][t] = ov * inv_sq;
        }
    }
    __syncthreads();
    float ov[N8], sq[N8];
    for (int n = 0; n < N8; ++n) { ov[n] = (t < DK && n < nt) ? gs.o[n][t] : 0.f; sq[n] = ov[n] * ov[n]; }
    bsumv<N8>(sq);
    if (t < DK) {
        for (int n = 0; n < N8; ++n) if (n < nt) out[((size_t) n * NV + h) * DK + t] = ov[n] * rsqrtf(sq[n] / DK + eps) * wn * zg[n];
    }
}

// Reference CPU branch-by-branch exact GDN
static void gdn_ref_branch(
    const TreeMeta & tm, const float * cs, const float * big, int ldb,
    const float * conv_w, const float * dt, const float * ssm_a, const float * ssm_norm,
    const float * state_in, float * out, float eps)
{
    auto hsilu = [](double x) { return x / (1.0 + std::exp(-x)); };
    auto hsigm = [](double x) { return 1.0 / (1.0 + std::exp(-x)); };
    for (int h = 0; h < NV; ++h) {
        const int kh = h % NK;
        for (int node = 0; node < tm.nt; ++node) {
            // Reconstruct path from root 0 to node
            int path[N8], plen = 0;
            for (int cur = node; cur >= 0; cur = tm.parent[cur]) path[plen++] = cur;
            std::reverse(path, path + plen);
            // Copy initial state S and conv window for this head's channels
            std::vector<double> S(DK * DK);
            for (int i = 0; i < DK * DK; ++i) S[i] = state_in[(size_t) h * DK * DK + i];
            std::vector<double> cq(3 * DK), ck(3 * DK), cv(3 * DK);
            for (int s = 0; s < 3; ++s) {
                for (int d = 0; d < DK; ++d) {
                    cq[s * DK + d] = cs[(size_t) s * NCH + kh * DK + d];
                    ck[s * DK + d] = cs[(size_t) s * NCH + NK * DK + kh * DK + d];
                    cv[s * DK + d] = cs[(size_t) s * NCH + 2 * NK * DK + h * DK + d];
                }
            }
            std::vector<double> q(DK), kk(DK), v(DK), o(DK);
            for (int pi = 0; pi < plen; ++pi) {
                const int n = path[pi];
                const float * bn = big + (size_t) n * ldb;
                double qsq = 0, ksq = 0;
                for (int d = 0; d < DK; ++d) {
                    const int cq_i = kh * DK + d, ck_i = NK * DK + kh * DK + d, cv_i = 2 * NK * DK + h * DK + d;
                    const double xq = bn[cq_i], xk = bn[ck_i], xv = bn[cv_i];
                    const float * wq = conv_w + 4 * cq_i, * wk = conv_w + 4 * ck_i, * wv = conv_w + 4 * cv_i;
                    q[d] = hsilu(wq[0] * cq[0 * DK + d] + wq[1] * cq[1 * DK + d] + wq[2] * cq[2 * DK + d] + wq[3] * xq);
                    kk[d] = hsilu(wk[0] * ck[0 * DK + d] + wk[1] * ck[1 * DK + d] + wk[2] * ck[2 * DK + d] + wk[3] * xk);
                    v[d] = hsilu(wv[0] * cv[0 * DK + d] + wv[1] * cv[1 * DK + d] + wv[2] * cv[2 * DK + d] + wv[3] * xv);
                    for (int s = 0; s < 2; ++s) {
                        cq[s * DK + d] = cq[(s + 1) * DK + d];
                        ck[s * DK + d] = ck[(s + 1) * DK + d];
                        cv[s * DK + d] = cv[(s + 1) * DK + d];
                    }
                    cq[2 * DK + d] = xq; ck[2 * DK + d] = xk; cv[2 * DK + d] = xv;
                    qsq += q[d] * q[d]; ksq += kk[d] * kk[d];
                }
                const double qn = 1.0 / std::sqrt(qsq + eps), kn = 1.0 / std::sqrt(ksq + eps);
                for (int d = 0; d < DK; ++d) { q[d] *= qn; kk[d] *= kn; }
                const float * ba = bn + NCH + NV * DK;
                const double beta = hsigm(ba[h]);
                double aa = ba[NV + h] + dt[h];
                aa = aa > 20.0 ? aa : std::log1p(std::exp(aa));
                const double decay = std::exp(aa * ssm_a[h]);
                for (int j = 0; j < DK; ++j) {
                    double sk = 0;
                    for (int i = 0; i < DK; ++i) { S[j * DK + i] *= decay; sk += S[j * DK + i] * kk[i]; }
                    const double dl = (v[j] - sk) * beta;
                    double sq = 0;
                    for (int i = 0; i < DK; ++i) { S[j * DK + i] += kk[i] * dl; sq += S[j * DK + i] * q[i]; }
                    o[j] = sq / std::sqrt((double) DK);
                }
            }
            double osq = 0;
            for (int d = 0; d < DK; ++d) osq += o[d] * o[d];
            const double on = 1.0 / std::sqrt(osq / DK + eps);
            const float * zn = big + (size_t) node * ldb + NCH + h * DK;
            for (int d = 0; d < DK; ++d) out[((size_t) node * NV + h) * DK + d] = (float) (o[d] * on * ssm_norm[d] * hsigm(zn[d]));
        }
    }
}

static TreeMeta make_tree(const std::vector<int> & par) {
    TreeMeta tm{};
    tm.nt = (int) par.size();
    for (int n = 0; n < tm.nt; ++n) {
        tm.parent[n] = par[n];
        unsigned m = 0;
        for (int c = n; c >= 0; c = par[c]) m |= (1u << c);
        tm.anc_mask[n] = m;
        int p1 = par[n], p2 = p1 >= 0 ? par[p1] : -1, p3 = p2 >= 0 ? par[p2] : -1;
        tm.conv_src[n][3] = (int8_t) n;
        if (p1 < 0) { tm.conv_src[n][2] = -1; tm.conv_src[n][1] = -2; tm.conv_src[n][0] = -3; }
        else {
            tm.conv_src[n][2] = (int8_t) p1;
            if (p2 < 0) { tm.conv_src[n][1] = -1; tm.conv_src[n][0] = -2; }
            else {
                tm.conv_src[n][1] = (int8_t) p2;
                tm.conv_src[n][0] = p3 >= 0 ? (int8_t) p3 : (int8_t) -1;
            }
        }
    }
    return tm;
}

// Also test mattn::attn<8> with tree ancestor mask!
__shared__ mattn::Scratch8 g_ms;
__global__ __launch_bounds__(256) void mattn_tree_k(
    int nt, int pos0, int p0, int p1, const float * q, const uint8_t * kc, const uint8_t * vc,
    float * out, const unsigned * anc_mask)
{
    constexpr int G = 8, HD = 256, PS = HD + 4;
    const unsigned kb = kv_row_bytes(KV_Q8), vb = kv_row_bytes(KV_Q4);
    mattn::attn<8, KV_Q8, KV_Q4>(nt, pos0, p0, p1, [] () -> mattn::Scratch8 & { return g_ms; },
        [&](int n, int h) { return q + ((size_t) n * G + h) * HD; },
        [&](int p) { return kc + (size_t) p * kb; },
        [&](int p) { return vc + (size_t) p * vb; },
        [&](int n, int h) { return out + ((size_t) n * G + h) * PS; },
        [] { return false; }, anc_mask);
}

static float h2f(uint16_t h) { return (float) *(const _Float16 *) &h; }
static uint16_t f2h(float f) { _Float16 h = (_Float16) f; return *(uint16_t *) &h; }
static void make_kv_row(int t, std::mt19937 & rng, uint8_t * row, float * dec) {
    std::uniform_int_distribution<int> b8(-127, 127), b4(0, 15);
    std::uniform_real_distribution<float> u(0.2f, 1.0f);
    if (t == KV_Q8) {
        for (int g = 0; g < 8; ++g) ((uint16_t *) row)[g] = f2h(u(rng) / 127.f);
        for (int i = 0; i < 256; ++i) { int q = b8(rng); row[16 + i] = (uint8_t) (int8_t) q; dec[i] = h2f(((uint16_t *) row)[i / 32]) * q; }
    } else {
        for (int g = 0; g < 8; ++g) ((uint16_t *) row)[g] = f2h(u(rng) / 8.f * (rng() & 1 ? 1 : -1));
        for (int j = 0; j < 128; ++j) {
            int a = b4(rng), b = b4(rng); row[16 + j] = (uint8_t) (a | (b << 4));
            dec[2 * j] = h2f(((uint16_t *) row)[(2 * j) / 32]) * (a - 8);
            dec[2 * j + 1] = h2f(((uint16_t *) row)[(2 * j + 1) / 32]) * (b - 8);
        }
    }
}

int main() {
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.f, 0.5f);
    const int ldb = NCH + NV * DK + 2 * NV;
    std::vector<float> cs(3 * NCH), big(N8 * ldb), cw(4 * NCH), dt(NV), sa(NV), sn(DK), st(NV * DK * DK);
    for (auto & x : cs) x = nd(rng);
    for (auto & x : big) x = nd(rng);
    for (auto & x : cw) x = nd(rng) * 0.3f;
    for (auto & x : dt) x = nd(rng);
    for (auto & x : sa) x = -std::fabs(nd(rng)) - 0.1f;
    for (auto & x : sn) x = 0.5f + std::fabs(nd(rng));
    for (auto & x : st) x = nd(rng) * 0.2f;

    float * d_cs, * d_big, * d_cw, * d_dt, * d_sa, * d_sn, * d_st, * d_out;
    HC(hipMalloc(&d_cs, cs.size() * 4)); HC(hipMalloc(&d_big, big.size() * 4));
    HC(hipMalloc(&d_cw, cw.size() * 4)); HC(hipMalloc(&d_dt, dt.size() * 4));
    HC(hipMalloc(&d_sa, sa.size() * 4)); HC(hipMalloc(&d_sn, sn.size() * 4));
    HC(hipMalloc(&d_st, st.size() * 4)); HC(hipMalloc(&d_out, N8 * NV * DK * 4));
    HC(hipMemcpy(d_cs, cs.data(), cs.size() * 4, hipMemcpyHostToDevice));
    HC(hipMemcpy(d_big, big.data(), big.size() * 4, hipMemcpyHostToDevice));
    HC(hipMemcpy(d_cw, cw.data(), cw.size() * 4, hipMemcpyHostToDevice));
    HC(hipMemcpy(d_dt, dt.data(), dt.size() * 4, hipMemcpyHostToDevice));
    HC(hipMemcpy(d_sa, sa.data(), sa.size() * 4, hipMemcpyHostToDevice));
    HC(hipMemcpy(d_sn, sn.data(), sn.size() * 4, hipMemcpyHostToDevice));
    HC(hipMemcpy(d_st, st.data(), st.size() * 4, hipMemcpyHostToDevice));

    std::vector<std::vector<int>> trees = {
        {-1, 0, 1, 2, 3, 4, 5, 6},      // chain
        {-1, 0, 0, 0, 0, 0, 0, 0},      // star
        {-1, 0, 0, 1, 1, 2, 3, 5},      // balanced binary-ish
        {-1, 0, 1, 2, 0, 4, 1, 6},      // DDTree-like mixed branches
        {-1, 0, 1, 0},                  // N=4 tree
        {-1, 0, 1, 2, 1, 4},            // N=6 tree
    };
    for (int t = 0; t < 10; ++t) {
        int nt = 2 + (rng() % 7);
        std::vector<int> p(nt, -1);
        for (int i = 1; i < nt; ++i) p[i] = rng() % i;
        trees.push_back(p);
    }

    float worst_gdn = 0.f;
    for (size_t ti = 0; ti < trees.size(); ++ti) {
        TreeMeta tm = make_tree(trees[ti]);
        std::vector<float> ref(N8 * NV * DK, 0.f), got(N8 * NV * DK, 0.f);
        gdn_ref_branch(tm, cs.data(), big.data(), ldb, cw.data(), dt.data(), sa.data(), sn.data(), st.data(), ref.data(), 1e-6f);
        gdn_treewy_k<<<NV, NT>>>(tm, d_cs, d_big, ldb, d_cw, d_dt, d_sa, d_sn, d_st, d_out, 1e-6f);
        HC(hipDeviceSynchronize());
        HC(hipMemcpy(got.data(), d_out, got.size() * 4, hipMemcpyDeviceToHost));
        float md = 0.f;
        for (int i = 0; i < tm.nt * NV * DK; ++i) md = std::max(md, std::fabs(ref[i] - got[i]));
        worst_gdn = std::max(worst_gdn, md);
        if (!(md < 2e-4f)) { printf("FAIL TreeWY tree %zu (nt=%d): max_diff=%g\n", ti, tm.nt, md); return 1; }
    }
    printf("TreeWY GDN (%zu trees): worst max|diff| = %.3e  OK\n", trees.size(), worst_gdn);

    // Test mattn::attn<8> with ancestor mask across trees and contexts!
    double worst_att = 0.0;
    int att_cases = 0;
    for (int pos0 : {0, 13, 257}) {
        for (size_t ti = 0; ti < 6; ++ti) {
            TreeMeta tm = make_tree(trees[ti]);
            const int npos = pos0 + tm.nt;
            const unsigned kb = kv_row_bytes(KV_Q8), vb = kv_row_bytes(KV_Q4);
            std::vector<uint8_t> K(npos * kb), V(npos * vb);
            std::vector<float> Kd(npos * 256), Vd(npos * 256), Q(N8 * 8 * 256);
            for (int p = 0; p < npos; ++p) { make_kv_row(KV_Q8, rng, &K[p * kb], &Kd[p * 256]); make_kv_row(KV_Q4, rng, &V[p * vb], &Vd[p * 256]); }
            for (auto & x : Q) x = nd(rng) * 2.f;
            uint8_t * dk, * dv; float * dq, * dout; unsigned * dam;
            HC(hipMalloc(&dk, K.size())); HC(hipMalloc(&dv, V.size())); HC(hipMalloc(&dq, Q.size() * 4));
            HC(hipMalloc(&dout, N8 * 8 * 260 * 4)); HC(hipMalloc(&dam, N8 * 4));
            HC(hipMemcpy(dk, K.data(), K.size(), hipMemcpyHostToDevice));
            HC(hipMemcpy(dv, V.data(), V.size(), hipMemcpyHostToDevice));
            HC(hipMemcpy(dq, Q.data(), Q.size() * 4, hipMemcpyHostToDevice));
            HC(hipMemcpy(dam, tm.anc_mask, N8 * 4, hipMemcpyHostToDevice));
            mattn_tree_k<<<1, 256>>>(tm.nt, pos0, 0, npos, dq, dk, dv, dout, dam);
            HC(hipDeviceSynchronize());
            std::vector<float> O(N8 * 8 * 260);
            HC(hipMemcpy(O.data(), dout, O.size() * 4, hipMemcpyDeviceToHost));
            HC(hipFree(dk)); HC(hipFree(dv)); HC(hipFree(dq)); HC(hipFree(dout)); HC(hipFree(dam));
            for (int n = 0; n < tm.nt; ++n) {
                for (int h = 0; h < 8; ++h) {
                    const float * q = &Q[(n * 8 + h) * 256];
                    double m = -1e300;
                    std::vector<std::pair<int, double>> sc;
                    for (int p = 0; p < npos; ++p) {
                        if (p >= pos0 && !((tm.anc_mask[n] >> (p - pos0)) & 1u)) continue;
                        double s = 0; for (int d = 0; d < 256; ++d) s += (double) q[d] * Kd[p * 256 + d];
                        s /= 16.0; sc.push_back({p, s}); m = std::max(m, s);
                    }
                    double l = 0; std::vector<double> ref(256, 0.0);
                    for (auto [p, s] : sc) { double e = std::exp(s - m); l += e; for (int d = 0; d < 256; ++d) ref[d] += e * Vd[p * 256 + d]; }
                    const float * o = &O[(n * 8 + h) * 260];
                    double err = 0, mag = 0;
                    for (int d = 0; d < 256; ++d) { double r = ref[d] / l, g = o[d] / o[257]; err = std::max(err, std::fabs(r - g)); mag = std::max(mag, std::fabs(r)); }
                    double rel = err / std::max(mag, 1e-6);
                    worst_att = std::max(worst_att, rel);
                    if (!(rel < 2e-2)) { printf("FAIL mattn tree pos0=%d ti=%zu n=%d h=%d rel=%g\n", pos0, ti, n, h, rel); return 1; }
                }
            }
            ++att_cases;
        }
    }
    printf("Tree mattn<8> (%d cases): worst rel err = %.3e  OK\n", att_cases, worst_att);

    HC(hipFree(d_cs)); HC(hipFree(d_big)); HC(hipFree(d_cw)); HC(hipFree(d_dt));
    HC(hipFree(d_sa)); HC(hipFree(d_sn)); HC(hipFree(d_st)); HC(hipFree(d_out));
    return 0;
}
