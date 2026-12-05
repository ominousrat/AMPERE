// Microbenchmark: Vulkan MUL_MAT (decode-like, n=1) with weights in VRAM vs pinned host memory (read over PCIe by the GPU).
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-vulkan.h"
#include <chrono>
#include <cstdio>
#include <vector>
#include <cstring>
#include <cstdlib>
static double run(ggml_backend_t be, ggml_backend_buffer_type_t wbuft, int64_t k, int64_t rows, int reps, enum ggml_type type) {
    ggml_init_params ip = { 8*ggml_tensor_overhead() + 4096, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * w = ggml_new_tensor_2d(ctx, type, k, rows);
    ggml_backend_buffer_t wb = ggml_backend_alloc_ctx_tensors_from_buft(ctx, wbuft);
    if (!wb) { printf("alloc weights failed\n"); return -1; }
    ggml_context * ctx2 = ggml_init(ip);
    ggml_tensor * x = ggml_new_tensor_2d(ctx2, GGML_TYPE_F32, k, 1);
    ggml_backend_buffer_t xb = ggml_backend_alloc_ctx_tensors(ctx2, be);
    std::vector<float> xv(k, 0.01f); ggml_backend_tensor_set(x, xv.data(), 0, k*4);
    std::vector<uint8_t> z(ggml_nbytes(w), 0x11); ggml_backend_tensor_set(w, z.data(), 0, z.size());
    ggml_init_params gp = { 64*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * gc = ggml_init(gp);
    ggml_cgraph * g = ggml_new_graph(gc);
    ggml_tensor * y = ggml_mul_mat(gc, w, x); ggml_build_forward_expand(g, y);
    ggml_backend_buffer_t yb = ggml_backend_alloc_ctx_tensors(gc, be);
    if (!yb || !xb || !y->buffer || !x->buffer || !w->buffer) { printf("alloc fail yb=%p xb=%p y=%p x=%p w=%p\n", (void*)yb,(void*)xb,(void*)y->buffer,(void*)x->buffer,(void*)w->buffer); return -2; }
    // tensors created in gc are allocated via a gallocr in real code; simple route: allocate with backend alloc
    ggml_backend_graph_compute(be, g); ggml_backend_synchronize(be);
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; i++) ggml_backend_graph_compute(be, g);
    ggml_backend_synchronize(be);
    double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    double gbs = (double) ggml_nbytes(w) * reps / s / 1e9;
    ggml_backend_buffer_free(wb); ggml_backend_buffer_free(xb); ggml_backend_buffer_free(yb);
    return gbs;
}
int main() {
    ggml_backend_t be = ggml_backend_vk_init(0);
    if (!be) { printf("no vulkan\n"); return 1; }
    ggml_backend_dev_t dev = ggml_backend_get_device(be);
    int64_t k = 2048, rows = 128 * 1024;   // q4_K: 2048 x 131072 = ~144 MiB per mat
    for (enum ggml_type t : { GGML_TYPE_Q4_K, GGML_TYPE_Q8_0 }) {
        ggml_backend_buffer_type_t vram = ggml_backend_get_default_buffer_type(be), host = getenv("HOSTW") ? ((ggml_backend_buffer_type_t (*)()) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_host_weights_buffer_type"))() : ggml_backend_dev_host_buffer_type(dev);
        double a = run(be, vram, k, rows, 50, t); printf("%s VRAM %.1f GB/s\n", ggml_type_name(t), a); fflush(stdout);
        double b = run(be, host, k, rows, 20, t); printf("%s pinned host %.1f GB/s\n", ggml_type_name(t), b); fflush(stdout);
    }
    ggml_backend_free(be);
}
