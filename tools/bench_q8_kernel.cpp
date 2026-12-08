// Correctness + speed of the Q8_0 matrix x vector kernel (ggml-cuda/mmvq-q8-fast.cu) on the qwen4exp shapes.
// Each case runs on CUDA and is compared with the CPU backend; GGML_CUDA_Q8_FAST=0 times the generic kernel instead.
//   L=third_party/llama.cpp/ggml; g++ -O2 -std=c++17 tools/bench_q8_kernel.cpp -I$L/include -Lbuild/cuda/bin -lggml -lggml-base -lggml-cpu -lggml-cuda \
//       -Wl,-rpath,$PWD/build/cuda/bin -o build/bench_q8_kernel && build/bench_q8_kernel
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

struct result { std::vector<float> out; double us; };

static result run(ggml_backend_t backend, int ncols, int nrows, int nvec, bool gate, int n_iter) {
    ggml_context * ctx = ggml_init({ 32*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true });
    ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, ncols, nrows);
    ggml_tensor * g = gate ? ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, ncols, nrows) : nullptr;
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ncols, nvec);
    ggml_tensor * out = ggml_mul_mat(ctx, w, x);
    ggml_cgraph * graph = ggml_new_graph(ctx);
    if (gate) {
        out = ggml_swiglu_split(ctx, out, ggml_mul_mat(ctx, g, x));
    }
    ggml_build_forward_expand(graph, out);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);

    std::mt19937 rng(1);
    std::normal_distribution<float> dist(0.0f, 0.1f);
    for (ggml_tensor * t : { w, g, x }) {
        if (!t) continue;
        std::vector<float> f(ggml_nelements(t));
        for (float & v : f) v = dist(rng);
        if (t->type == GGML_TYPE_F32) {
            ggml_backend_tensor_set(t, f.data(), 0, ggml_nbytes(t));
        } else {
            std::vector<char> q(ggml_nbytes(t));
            ggml_quantize_chunk(t->type, f.data(), q.data(), 0, nrows, ncols, nullptr);
            ggml_backend_tensor_set(t, q.data(), 0, q.size());
        }
    }

    result r;
    ggml_backend_graph_compute(backend, graph);
    r.out.resize(ggml_nelements(out));
    ggml_backend_tensor_get(out, r.out.data(), 0, ggml_nbytes(out));

    std::vector<double> times;
    for (int rep = 0; rep < 5 && n_iter > 0; ++rep) {
        const int64_t t0 = ggml_time_us();
        for (int i = 0; i < n_iter; ++i) ggml_backend_graph_compute_async(backend, graph);
        ggml_backend_synchronize(backend);
        times.push_back((double) (ggml_time_us() - t0)/n_iter);
    }
    std::sort(times.begin(), times.end());
    r.us = times.empty() ? 0.0 : times[times.size()/2];
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return r;
}

int main() {
    ggml_time_init();
    ggml_backend_t cuda = ggml_backend_cuda_init(0);
    ggml_backend_t cpu  = ggml_backend_cpu_init();
    const struct { int ncols, nrows; bool gate; } shapes[] = {
        { 8192, 260, false }, { 256, 8192, false }, { 2048, 512, false }, { 512, 2048, false }, { 2048, 512, true }, { 512, 2048, true },
    };
    bool ok = true;
    for (const auto & s : shapes) {
        for (int nvec = 1; nvec <= 4; ++nvec) {
            const result a = run(cuda, s.ncols, s.nrows, nvec, s.gate, 2000);
            const result b = run(cpu,  s.ncols, s.nrows, nvec, s.gate, 0);
            double err = 0, ref = 0;
            for (size_t i = 0; i < a.out.size(); ++i) {
                err += (a.out[i] - b.out[i])*(double) (a.out[i] - b.out[i]);
                ref += b.out[i]*(double) b.out[i];
            }
            const double nmse = err/ref;
            ok = ok && nmse < 1e-6;
            printf("%5d x %5d %s vec=%d  nmse %.1e  %7.1f us\n", s.ncols, s.nrows, s.gate ? "gated" : "     ", nvec, nmse, a.us);
        }
    }
    printf(ok ? "OK\n" : "MISMATCH\n");
    return ok ? 0 : 1;
}
