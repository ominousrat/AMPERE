// ampere-engine: CLI for the AMPERE engine. Greedy generation from token ids, with timing.
//   ampere-engine -m model.gguf -p 1,2,3 [-n 128] [-c 4096] [--reserve 2.5] [--dump-dir DIR]
#include "engine.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static std::string g_dump;
static int g_tok_i = 0;
static void dump(ae_engine * e, int il) {
    static std::vector<float> buf(4 * 2048);
    ae_debug_res(e, buf.data());
    char p[512]; snprintf(p, sizeof p, "%s/t%d_l%02d.f32", g_dump.c_str(), g_tok_i, il);
    FILE * f = fopen(p, "wb"); if (f) { fwrite(buf.data(), 4, buf.size(), f); fclose(f); }
}

int main(int argc, char ** argv) {
    std::string model, prompt; int n = 64, ctx = 4096; double reserve = 2.5; std::string logits_out;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nx = [&]() { if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", a.c_str()); exit(1); } return std::string(argv[++i]); };
        if (a == "-m") model = nx(); else if (a == "-p") prompt = nx(); else if (a == "-n") n = atoi(nx().c_str());
        else if (a == "-c") ctx = atoi(nx().c_str()); else if (a == "--reserve") reserve = atof(nx().c_str());
        else if (a == "--dump-dir") g_dump = nx(); else if (a == "--logits") logits_out = nx();
        else { fprintf(stderr, "unknown arg %s\n", a.c_str()); return 1; }
    }
    if (model.empty() || prompt.empty()) { fprintf(stderr, "usage: ampere-engine -m model.gguf -p tok,tok,... [-n N] [-c ctx] [--reserve GiB]\n"); return 1; }
    std::vector<int> toks;
    for (size_t p = 0; p < prompt.size();) { size_t q = prompt.find(',', p); if (q == std::string::npos) q = prompt.size(); toks.push_back(atoi(prompt.substr(p, q - p).c_str())); p = q + 1; }
    ae_engine * e = ae_load(model.c_str(), ctx, reserve);
    if (!e) return 1;
    if (!g_dump.empty()) ae_set_dump(e, dump);
    using clk = std::chrono::steady_clock;
    auto t0 = clk::now();
    int next = -1;
    for (size_t i = 0; i < toks.size(); ++i) {
        g_tok_i = (int) i; next = ae_step(e, toks[i], i + 1 == toks.size());
        if (next < -1) { fprintf(stderr, "prompt step %zu failed\n", i); ae_free(e); return 1; }
    }
    if (!logits_out.empty()) { FILE * f = fopen(logits_out.c_str(), "wb"); fwrite(ae_logits(e), 4, ae_n_vocab(e), f); fclose(f); }
    auto t1 = clk::now();
    std::vector<int> out{next};
    for (int i = 1; i < n && next >= 0; ++i) {
        g_tok_i = (int) toks.size() + i - 1; next = ae_step(e, next, 1);
        if (next < 0) { fprintf(stderr, "generation step %d failed\n", i); ae_free(e); return 1; }
        out.push_back(next);
    }
    auto t2 = clk::now();
    const double tp = std::chrono::duration<double>(t1 - t0).count(), tg = std::chrono::duration<double>(t2 - t1).count();
    printf("tokens:");
    for (int t : out) printf(" %d", t);
    printf("\nprompt %zu tok %.3fs (%.1f t/s), gen %d tok %.3fs (%.2f t/s)\n", toks.size(), tp, toks.size() / tp, n - 1, tg, (n - 1) / tg);
    ae_free(e);
    return 0;
}
