// What the kernel tests share: one source runs on the GPU (one launch at a time, given up after 3 s) and, with AE_EMU, on the CPU emulator in emu/hip
#pragma once
#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#ifndef AE_EMU
#include <unistd.h>
#endif

static int g_bad = 0;
static double now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
#define UNP(...) __VA_ARGS__
#ifdef AE_EMU
constexpr bool EMU = true;
static int g_order = 0;
static std::vector<emu::Buf *> g_bufs;
static void open_device(size_t) {}
static void release() { for (auto * b : g_bufs) delete b; g_bufs.clear(); }
template <class T> static T * A(size_t n) { g_bufs.push_back(new emu::Buf((n * sizeof(T) + 15) / 16 * 16)); return (T *) g_bufs.back()->p; }
static void up(void * d, const void * h, size_t n) { memcpy(d, h, n); }
static void down(void * h, const void * d, size_t n) { memcpy(h, d, n); }
#define RUN(kern, grid, thr, ...) emu::launch(grid, thr, g_order, [&] { UNP kern(__VA_ARGS__); })
#else
constexpr bool EMU = false;
#define CK(x) do { const hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e_)); exit(2); } } while (0)
static hipStream_t g_st; static uint8_t * g_arena; static size_t g_cap, g_off;
static void open_device(size_t bytes) {
    size_t fr = 0, tot = 0; CK(hipMemGetInfo(&fr, &tot));
    if (fr < bytes + ((size_t) 5 << 29)) { fprintf(stderr, "only %zu MiB of VRAM free: need %zu MiB and the 2.5 GiB desktop reserve\n", fr >> 20, bytes >> 20); exit(2); }
    CK(hipStreamCreate(&g_st)); CK(hipMalloc(&g_arena, bytes)); g_cap = bytes;
}
static void release() { g_off = 0; }
template <class T> static T * A(size_t n) {
    T * p = (T *) (g_arena + g_off); g_off += (n * sizeof(T) + 4095) / 4096 * 4096;
    if (g_off > g_cap) { fprintf(stderr, "test arena too small\n"); exit(2); }
    return p;
}
static void up(void * d, const void * h, size_t n) { CK(hipMemcpy(d, h, n, hipMemcpyHostToDevice)); }
static void down(void * h, const void * d, size_t n) { CK(hipMemcpy(h, d, n, hipMemcpyDeviceToHost)); }
static void settle(const char * what) {
    const double t0 = now();
    for (;;) {
        const hipError_t e = hipStreamQuery(g_st);
        if (e == hipSuccess) return;
        if (e != hipErrorNotReady) CK(e);
        if (now() - t0 > 3000) { fprintf(stderr, "%s: not finished after 3 s, giving up\n", what); fflush(nullptr); _exit(4); }
    }
}
#define RUN(kern, grid, thr, ...) do { UNP kern<<<grid, thr, 0, g_st>>>(__VA_ARGS__); settle(#kern); } while (0)
#endif
