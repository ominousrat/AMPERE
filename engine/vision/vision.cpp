// Image encoder for the native engine: a small C API over llama.cpp's libmtmd (CPU build), so Python needs no copy of its structs.
// It runs on the CPU on purpose: the expert cache fills the VRAM, and the encoder (0.8 GiB) would have to push experts out.
// Built by ./ampere.sh vision-build into build/cpu/bin/libampere_vision.so.
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>

namespace {
struct Vision {
    llama_model * vocab = nullptr;   // the text model's vocabulary only: libmtmd tokenizes the image's start / end markers
    mtmd_context * ctx = nullptr;
    std::mutex mu;                   // an encode uses the context's one output buffer
    ~Vision() { if (ctx) mtmd_free(ctx); if (vocab) llama_model_free(vocab); }
};
void quiet(ggml_log_level level, const char * text, void *) { if (level == GGML_LOG_LEVEL_ERROR) fputs(text, stderr); }
int fail(char * err, int n, const char * msg) { snprintf(err, n, "%s", msg); return -1; }
}  // namespace

#ifdef _WIN32
#  define AV_API __declspec(dllexport)
#else
#  define AV_API
#endif

extern "C" {
// mmproj: the vision file; model: the text model's GGUF (first part). max_tokens: larger images are scaled down to it. NULL on error
AV_API void * av_load(const char * mmproj, const char * model, int threads, int max_tokens) {
    llama_log_set(quiet, nullptr); mtmd_helper_log_set(quiet, nullptr);
    llama_backend_init();
    auto * v = new Vision();
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true; mp.n_gpu_layers = 0;
    v->vocab = llama_model_load_from_file(model, mp);
    if (v->vocab) {
        mtmd_context_params p = mtmd_context_params_default();
        p.use_gpu = false; p.print_timings = false; p.warmup = false; p.n_threads = threads; p.image_max_tokens = max_tokens;
        v->ctx = mtmd_init_from_file(mmproj, v->vocab, p);
    }
    if (!v->ctx || !mtmd_support_vision(v->ctx) || !mtmd_decode_use_mrope(v->ctx)) { delete v; return nullptr; }
    return v;
}
AV_API void av_free(void * h) { delete (Vision *) h; }

// data: an image file (JPEG, PNG, BMP, GIF, ...). Encodes it into at most cap floats of out, rows of *n_embd values, top to bottom, *gw per
// line of *gh. Returns the number of rows (gw * gh), -1 with a message in err
AV_API int av_encode(void * h, const unsigned char * data, size_t len, float * out, size_t cap, int * gw, int * gh, int n_embd, char * err, int err_n) {
    auto * v = (Vision *) h;
    std::lock_guard<std::mutex> lock(v->mu);
    mtmd_helper_bitmap_wrapper w = mtmd_helper_bitmap_init_from_buf(v->ctx, data, len, false, mtmd_helper_init_opt_default());
    if (!w.bitmap || w.video_ctx || mtmd_bitmap_is_audio(w.bitmap)) {
        if (w.bitmap) mtmd_bitmap_free(w.bitmap);
        if (w.video_ctx) mtmd_helper_video_free(w.video_ctx);
        return fail(err, err_n, "not a readable image (JPEG, PNG, BMP and GIF work)");
    }
    mtmd_input_chunks * chunks = mtmd_input_chunks_init();
    mtmd_input_part part{nullptr, w.bitmap}; const mtmd_input_part * parts[1] = {&part};
    int rc = -1;
    if (mtmd_tokenize_from_parts(v->ctx, chunks, parts, 1, false) != 0) fail(err, err_n, "the image could not be prepared");
    else {
        const mtmd_input_chunk * c = nullptr; int n_img = 0;
        for (size_t i = 0; i < mtmd_input_chunks_size(chunks); ++i) {
            const mtmd_input_chunk * x = mtmd_input_chunks_get(chunks, i);
            if (mtmd_input_chunk_get_type(x) == MTMD_INPUT_CHUNK_TYPE_IMAGE) { c = x; ++n_img; }
        }
        if (n_img != 1) fail(err, err_n, "the vision file splits images into parts, which the engine does not support");
        else {
            const mtmd_image_tokens * it = mtmd_input_chunk_get_tokens_image(c);
            const int n = (int) mtmd_input_chunk_get_n_tokens(c);
            const mtmd_decoder_pos last = mtmd_image_tokens_get_decoder_pos(it, 0, n - 1);
            *gw = (int) last.x + 1; *gh = (int) last.y + 1;
            const mtmd_decoder_pos mid = mtmd_image_tokens_get_decoder_pos(it, 0, n / 2);
            if (*gw * *gh != n || (int) mid.y != n / 2 / *gw || (int) mid.x != n / 2 % *gw || mid.t != 0) fail(err, err_n, "unexpected image layout");
            else if ((size_t) n * n_embd > cap) fail(err, err_n, "the image has too many tokens");
            else if (mtmd_encode_chunk(v->ctx, c) != 0) fail(err, err_n, "the image encoder failed");
            else { memcpy(out, mtmd_get_output_embd(v->ctx), sizeof(float) * n * n_embd); rc = n; }
        }
    }
    mtmd_input_chunks_free(chunks); mtmd_bitmap_free(w.bitmap);
    return rc;
}
}
