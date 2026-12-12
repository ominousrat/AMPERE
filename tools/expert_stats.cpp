// Router statistics per routed expert, for expert pruning (tools/prune_experts.py).
//
// Runs a calibration text through the target model in chunks of -c tokens and, with MTP enabled, through the MTP block too
// (the MTP draft context catches up on every chunk with teacher forcing, so blk.<n_layer> sees its real input distribution).
// For every MoE layer and expert it accumulates, over the tokens routed to that expert:
//   cnt  number of routed tokens          sw   sum of the (renormalised) gate weights g
//   sn   sum of ||expert output||         swn  sum of g * ||expert output||   (REAP: Lasby et al. 2025, score = swn / cnt)
// read from the graph nodes ffn_moe_topk, ffn_moe_weights_norm/_scaled and ffn_moe_down via the eval callback.
//
// Build (Vulkan libs; any backend build works):
//   L=third_party/llama.cpp; g++ -O2 -std=c++17 tools/expert_stats.cpp -I$L/include -I$L/common -I$L/ggml/include \
//       -Lbuild/vulkan/bin -lllama -lllama-common -lggml -lggml-base -Wl,-rpath,$PWD/build/vulkan/bin -o build/expert_stats
// Run (no expert cache flags: the plain graph must route real expert ids):
//   AMPERE_STATS_OUT=stats.json build/expert_stats -m <model> -f calib.txt -c 2048 -b 2048 -ub 512 -ngl 99 -fa on \
//       --spec-type draft-mtp --spec-draft-n-max 1 [AMPERE_STATS_MAX_TOKENS=N]
#include "arg.h"
#include "common.h"
#include "speculative.h"
#include "log.h"
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <clocale>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

struct layer_stats {
    std::vector<double> cnt, sw, sn, swn;
    std::vector<int32_t> topk;   // [n_used x T] of the graph being computed
    std::vector<float>   w;      // [n_used x T]
    int64_t n_used = 0, T = 0;
    int64_t n_seen = 0;          // routed token rows accumulated
};

struct collector {
    int n_expert = 0;
    std::map<int, layer_stats> layers;
    std::vector<uint8_t> buf;
};

static bool split_name(const char * name, std::string & base, int & il) {
    const char * dash = strrchr(name, '-');
    if (!dash || !dash[1]) return false;
    char * end; long v = strtol(dash + 1, &end, 10);
    if (*end) return false;
    base.assign(name, dash - name); il = (int) v; return true;
}

static const uint8_t * fetch(collector & c, ggml_tensor * t) {
    const size_t n = ggml_nbytes(t);
    if (t->buffer && ggml_backend_buffer_is_host(t->buffer)) return (const uint8_t *) t->data;
    c.buf.resize(n);
    ggml_backend_tensor_get(t, c.buf.data(), 0, n);
    return c.buf.data();
}

static bool cb_eval(ggml_tensor * t, bool ask, void * ud) {
    auto & c = *(collector *) ud;
    std::string base; int il;
    if (!split_name(t->name, base, il)) return ask ? false : true;
    const bool want = base == "ffn_moe_topk" || base == "ffn_moe_weights_norm" || base == "ffn_moe_weights_scaled" || base == "ffn_moe_down";
    if (ask) return want;
    if (!want) return true;

    auto & L = c.layers[il];
    if (L.cnt.empty()) { L.cnt.assign(c.n_expert, 0); L.sw = L.sn = L.swn = L.cnt; }
    const uint8_t * d = fetch(c, t);

    if (base == "ffn_moe_topk") {
        GGML_ASSERT(t->type == GGML_TYPE_I32);
        L.n_used = t->ne[0]; L.T = t->ne[1];
        L.topk.resize(L.n_used * L.T);
        for (int64_t j = 0; j < L.T; ++j)
            for (int64_t k = 0; k < L.n_used; ++k)
                L.topk[j * L.n_used + k] = *(const int32_t *)(d + k * t->nb[0] + j * t->nb[1]);
        L.w.clear();
    } else if (base == "ffn_moe_weights_norm" || base == "ffn_moe_weights_scaled") {
        GGML_ASSERT(t->type == GGML_TYPE_F32);
        // [1, n_used, T] or [n_used, T]
        const int a = t->ne[0] == 1 ? 1 : 0;
        const int64_t nu = t->ne[a], T = t->ne[a + 1];
        GGML_ASSERT(nu == L.n_used && T == L.T);
        L.w.resize(nu * T);
        for (int64_t j = 0; j < T; ++j)
            for (int64_t k = 0; k < nu; ++k)
                L.w[j * nu + k] = *(const float *)(d + k * t->nb[a] + j * t->nb[a + 1]);
    } else {   // ffn_moe_down: [n_embd, n_used, T], before the gate weights are applied
        GGML_ASSERT(t->type == GGML_TYPE_F32);
        GGML_ASSERT(t->ne[1] == L.n_used && t->ne[2] == L.T && (int64_t) L.w.size() == L.n_used * L.T);
        for (int64_t j = 0; j < L.T; ++j) {
            for (int64_t k = 0; k < L.n_used; ++k) {
                double s = 0;
                for (int64_t i = 0; i < t->ne[0]; ++i) {
                    const float v = *(const float *)(d + i * t->nb[0] + k * t->nb[1] + j * t->nb[2]);
                    s += (double) v * v;
                }
                const double nrm = std::sqrt(s), g = L.w[j * L.n_used + k];
                const int e = L.topk[j * L.n_used + k];
                GGML_ASSERT(e >= 0 && e < c.n_expert);
                L.cnt[e] += 1; L.sw[e] += g; L.sn[e] += nrm; L.swn[e] += g * nrm;
            }
        }
        L.n_seen += L.T;
        L.topk.clear(); L.w.clear();
    }
    return true;
}

static void save(const collector & c, const char * path, int64_t n_tokens) {
    FILE * f = fopen(path, "w");
    if (!f) { LOG_ERR("cannot write %s\n", path); return; }
    fprintf(f, "{\"n_tokens\": %lld, \"n_expert\": %d, \"layers\": {", (long long) n_tokens, c.n_expert);
    bool first = true;
    for (auto & [il, L] : c.layers) {
        fprintf(f, "%s\n \"%d\": {\"n_seen\": %lld", first ? "" : ",", il, (long long) L.n_seen); first = false;
        const std::pair<const char *, const std::vector<double> *> cols[] = {{"cnt", &L.cnt}, {"sw", &L.sw}, {"sn", &L.sn}, {"swn", &L.swn}};
        for (auto & [k, v] : cols) {
            fprintf(f, ", \"%s\": [", k);
            for (size_t e = 0; e < v->size(); ++e) fprintf(f, "%s%.9g", e ? "," : "", (*v)[e]);
            fprintf(f, "]");
        }
        fprintf(f, "}");
    }
    fprintf(f, "\n}}\n");
    fclose(f);
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    common_params params;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_SPECULATIVE)) return 1;
    const char * out = getenv("AMPERE_STATS_OUT");
    if (!out) { LOG_ERR("set AMPERE_STATS_OUT=<file.json>\n"); return 1; }
    const int64_t max_tokens = getenv("AMPERE_STATS_MAX_TOKENS") ? atoll(getenv("AMPERE_STATS_MAX_TOKENS")) : INT64_MAX;

    collector col;
    params.cb_eval = cb_eval;
    params.cb_eval_user_data = &col;
    params.warmup = false;
    const auto lim = common_speculative_get_output_limits(params.n_batch, 1, common_speculative_n_max(&params.speculative));
    params.n_outputs_max = lim.total; params.n_outputs_max_per_seq = lim.per_seq;

    llama_backend_init();
    auto init_tgt = common_init_from_params(params);
    llama_model * model = init_tgt->model(); llama_context * ctx_tgt = init_tgt->context();
    if (!model || !ctx_tgt) return 1;
    {
        char v[32] = {0};
        std::string key = std::string(llama_model_meta_val_str(model, "general.architecture", v, sizeof v) > 0 ? v : "") + ".expert_count";
        llama_model_meta_val_str(model, key.c_str(), v, sizeof v);
        col.n_expert = atoi(v);
        GGML_ASSERT(col.n_expert > 0 && "model has no expert_count");
    }

    const bool use_spec = !params.speculative.types.empty();
    common_speculative_init_result_ptr spec_init;
    llama_context * ctx_dft = nullptr;
    if (use_spec) {
        common_params pd = common_base_params_to_speculative(params);
        spec_init = common_speculative_init_from_params(pd, model, ctx_tgt);
        params.speculative.draft.ctx_tgt = ctx_tgt;
        params.speculative.draft.ctx_dft = ctx_dft = spec_init->context();
    }

    std::vector<llama_token> toks = common_tokenize(ctx_tgt, params.prompt, true, true);
    const int n_chunk = (int) std::min<uint32_t>(llama_n_ctx(ctx_tgt), llama_n_batch(ctx_tgt));
    const int64_t n_total = std::min<int64_t>((int64_t) toks.size(), max_tokens);
    LOG_INF("%s: %zu tokens in the text, using %lld in chunks of %d, MTP %s\n", __func__, toks.size(), (long long) n_total, n_chunk,
            ctx_dft ? "on" : "off");

    const int64_t t0 = ggml_time_us();
    int64_t done = 0;
    for (int64_t p = 0; p < n_total; p += n_chunk) {
        const int n = (int) std::min<int64_t>(n_chunk, n_total - p);
        if (n < 16) break;
        llama_memory_clear(llama_get_memory(ctx_tgt), true);
        if (ctx_dft) llama_memory_clear(llama_get_memory(ctx_dft), true);

        // fresh per chunk (no carry-over between chunks), created before the target decode because its constructor
        // switches the target to unmasked h_nextn output (otherwise the last trunk layer only computes the output row)
        common_speculative * spec = use_spec ? common_speculative_init(params.speculative, 1) : nullptr;
        if (use_spec && !spec) { LOG_ERR("MTP init failed\n"); return 1; }
        common_batch batch(ctx_tgt);
        for (int i = 0; i < n; ++i) batch.add(toks[p + i], i, 0, i == n - 1);
        if (llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) { LOG_ERR("decode failed at %lld\n", (long long) p); return 1; }
        if (spec) {
            if (!common_speculative_process(spec, batch)) { LOG_ERR("MTP process failed at %lld\n", (long long) p); return 1; }
            common_speculative_free(spec);
        }
        done += n;
        const double s = (ggml_time_us() - t0) / 1e6;
        LOG_INF("%lld/%lld tokens, %.0f s, %.0f t/s\n", (long long) done, (long long) n_total, s, done / s);
        if ((p / n_chunk) % 10 == 9) save(col, out, done);
    }
    save(col, out, done);
    LOG_INF("wrote %s (%zu MoE layers, %lld tokens)\n", out, col.layers.size(), (long long) done);
    llama_backend_free();
    return 0;
}
