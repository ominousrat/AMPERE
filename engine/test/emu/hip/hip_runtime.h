// CPU emulator for the engine's device code (tests only): compiles the kernel headers as plain C++ and runs a block's threads as fibers.
// A wave operation (lane exchange, WMMA) waits for the wave's 32 lanes, __syncthreads for the block; a missing or divergent one is reported
// as a deadlock. __shared__ memory is wiped with NaN patterns before every block, another one in every second block: what a kernel or test takes
// from memory it never wrote differs between blocks, as on the GPU. Global buffers from emu::Buf end at an unmapped page.
#pragma once
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <functional>
#include <random>
#include <vector>
#include <sys/mman.h>
#include <unistd.h>

#define __device__
#define __host__
#define __global__ __attribute__((unused)) static
#define __constant__ static const
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __shared__ static __attribute__((section("emu_lds"), used))
extern char __start_emu_lds[] __attribute__((weak)), __stop_emu_lds[] __attribute__((weak));   // absent when no kernel uses LDS

typedef void * hipStream_t;
struct dim3 { unsigned x, y, z; constexpr dim3(unsigned a = 1, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {} };
struct EmuIdx { unsigned x, y, z; };
inline EmuIdx threadIdx, blockIdx, gridDim, blockDim;
struct alignas(8) int2 { int x, y; };
struct alignas(8) uint2 { unsigned x, y; };
struct alignas(8) float2 { float x, y; };
struct alignas(16) uint4 { unsigned x, y, z, w; };
struct alignas(16) int4 { int x, y, z, w; };
struct alignas(16) float4 { float x, y, z, w; };
inline float4 make_float4(float a, float b, float c, float d) { return {a, b, c, d}; }
inline float2 make_float2(float a, float b) { return {a, b}; }
struct __half { uint16_t b; };
inline float __half2float(__half h) { _Float16 f; memcpy(&f, &h, 2); return (float) f; }
inline __half __float2half(float f) { _Float16 h = (_Float16) f; __half r; memcpy(&r, &h, 2); return r; }
inline __half __ushort_as_half(unsigned short v) { return {v}; }
inline float __int_as_float(int v) { float f; memcpy(&f, &v, 4); return f; }
inline float __uint_as_float(unsigned v) { float f; memcpy(&f, &v, 4); return f; }
inline int __float_as_int(float v) { int i; memcpy(&i, &v, 4); return i; }
inline unsigned __float_as_uint(float v) { unsigned i; memcpy(&i, &v, 4); return i; }
inline float __expf(float x) { return expf(x); }
inline int min(int a, int b) { return a < b ? a : b; }
inline int max(int a, int b) { return a > b ? a : b; }
inline float rsqrtf(float x) { return 1.0f / sqrtf(x); }
inline unsigned atomicAdd(unsigned * p, unsigned v) { const unsigned o = *p; *p += v; return o; }   // fibers switch only at barriers and wave operations
inline float atomicAdd(float * p, float v) { const float o = *p; *p += v; return o; }
inline unsigned atomicMax(unsigned * p, unsigned v) { const unsigned o = *p; if (v > o) *p = v; return o; }
inline int atomicOr(int * p, int v) { const int o = *p; *p |= v; return o; }

extern "C" void emu_switch(void ** from, void * to);
asm(".text\n.globl emu_switch\n.type emu_switch,@function\nemu_switch:\n push %rbp\n push %rbx\n push %r12\n push %r13\n push %r14\n push %r15\n"
    " mov %rsp, (%rdi)\n mov %rsi, %rsp\n pop %r15\n pop %r14\n pop %r13\n pop %r12\n pop %rbx\n pop %rbp\n ret\n");

namespace emu {
typedef _Float16 h8 __attribute__((ext_vector_type(8)));
typedef float f8 __attribute__((ext_vector_type(8)));
constexpr int MAXT = 1024, STK = 256 * 1024;
enum State : uint8_t { READY, WAVE, BLOCK, DONE };
struct Wave { int alive, here; unsigned phase; alignas(64) char slot[2][32][64]; alignas(64) char res[2][32][32]; };
inline Wave waves[MAXT / 32];
inline void * fsp[MAXT], * msp; inline State state[MAXT]; inline int cur, nthr, alive, here;
inline const std::function<void()> * body; inline char * stacks;
inline long n_wmma, n_wave, n_barrier;   // counted per wave / per block

inline void to_main() { emu_switch(&fsp[cur], msp); }
inline void wave_release(int w) { Wave & W = waves[w]; W.here = 0; ++W.phase; for (int t = w * 32; t < std::min(nthr, w * 32 + 32); ++t) if (state[t] == WAVE) state[t] = READY; }
inline void block_release() { here = 0; for (int t = 0; t < nthr; ++t) if (state[t] == BLOCK) state[t] = READY; }
// all lanes of the wave hand in `v`; returns the phase whose slots hold everyone's value. fin(slots, results) runs once
template <class T, class F> inline unsigned meet(const T & v, F && fin) {
    static_assert(sizeof(T) <= 64);
    const int t = cur, w = t >> 5; Wave & W = waves[w]; const unsigned ph = W.phase & 1;
    memcpy(W.slot[ph][t & 31], &v, sizeof v);
    if (++W.here == W.alive) { fin(W.slot[ph], W.res[ph]); ++n_wave; wave_release(w); }
    else { state[t] = WAVE; to_main(); }
    return ph;
}
template <class T> inline T from_lane(const T & v, int l) {
    const int w = cur >> 5; const unsigned ph = meet(v, [](auto &, auto &) {});
    T r; memcpy(&r, waves[w].slot[ph][l], sizeof r); return r;
}
inline void sync() {
    if (++here == alive) { ++n_barrier; block_release(); }
    else { state[cur] = BLOCK; to_main(); }
}
inline void entry() {
    (*body)();
    const int t = cur, w = t >> 5;
    state[t] = DONE; --alive; Wave & W = waves[w]; --W.alive;
    if (W.alive > 0 && W.here == W.alive) { fprintf(stderr, "emu: lanes left a wave operation behind (block %u,%u,%u)\n", blockIdx.x, blockIdx.y, blockIdx.z); exit(3); }
    if (alive > 0 && here == alive) block_release();
    to_main(); abort();
}
// order: 0 ascending, 1 descending, 2 random thread order (a missing barrier shows up as different results)
inline void launch(dim3 grid, int threads, int order, const std::function<void()> & f) {
    if (!stacks) stacks = (char *) mmap(nullptr, (size_t) MAXT * STK, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    static std::mt19937 rng(7);
    gridDim = {grid.x, grid.y, grid.z}; blockDim = {(unsigned) threads, 1, 1}; body = &f; nthr = threads;
    std::vector<int> ord(threads);
    for (unsigned z = 0; z < grid.z; ++z) for (unsigned y = 0; y < grid.y; ++y) for (unsigned x = 0; x < grid.x; ++x) {
        blockIdx = {x, y, z};
        for (char * p = __start_emu_lds; p < __stop_emu_lds; ++p) *p = (char) ((x + y + z) & 1 ? 0xfe : 0x7e);
        alive = threads; here = 0;
        for (int w = 0; w < (threads + 31) / 32; ++w) { waves[w].alive = std::min(32, threads - 32 * w); waves[w].here = 0; }
        for (int t = 0; t < threads; ++t) {
            void ** sp = (void **) (stacks + (size_t) (t + 1) * STK - 64);
            *--sp = nullptr; *--sp = (void *) entry; for (int i = 0; i < 6; ++i) *--sp = nullptr;
            fsp[t] = sp; state[t] = READY; ord[t] = t;
        }
        if (order == 1) std::reverse(ord.begin(), ord.end());
        for (;;) {
            if (order == 2) std::shuffle(ord.begin(), ord.end(), rng);
            bool any = false, left = false;
            for (int t : ord) {
                if (state[t] == READY) { cur = t; threadIdx = {(unsigned) t, 0, 0}; any = true; emu_switch(&msp, fsp[t]); }
                left |= state[t] != DONE;
            }
            if (!left) break;
            if (!any) {
                int nw = 0, nb = 0; for (int t = 0; t < threads; ++t) { nw += state[t] == WAVE; nb += state[t] == BLOCK; }
                fprintf(stderr, "emu: deadlock in block %u,%u,%u: %d lanes wait in a wave operation, %d threads at a barrier\n", x, y, z, nw, nb); exit(3);
            }
        }
    }
}
// global memory: `bytes` usable bytes that end (or, front = true, begin) at an unmapped page
struct Buf {
    char * base; size_t len; char * p;
    explicit Buf(size_t bytes, bool front = false) {
        const size_t pg = 4096, body = (bytes + pg - 1) / pg * pg; len = body + 2 * pg;
        base = (char *) mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        mprotect(base, pg, PROT_NONE); mprotect(base + pg + body, pg, PROT_NONE);
        p = front ? base + pg : base + pg + body - bytes;
    }
    Buf(const Buf &) = delete;
    ~Buf() { munmap(base, len); }
    template <class T> T * as() { return (T *) p; }
};
}  // namespace emu

inline void __syncthreads() { emu::sync(); }
inline unsigned long long wall_clock64() { return 0; }   // the kernels' deadline never passes: the emulator is slower than the GPU
#define __HIP_MEMORY_SCOPE_SYSTEM 0
#define __hip_atomic_store(p, v, order, scope) (*(p) = (v))
inline float __shfl_xor(float v, int m, int) { return emu::from_lane(v, (emu::cur & 31) ^ m); }
inline int __shfl_xor(int v, int m, int) { return emu::from_lane(v, (emu::cur & 31) ^ m); }
inline int emu_mov_dpp(int v, int ctrl) { if (ctrl < 0x161 || ctrl > 0x16f) { fprintf(stderr, "emu: dpp control %x\n", ctrl); exit(3); } return emu::from_lane(v, (emu::cur & 31) ^ (ctrl - 0x160)); }
#define __builtin_amdgcn_mov_dpp(v, ctrl, rm, bm, bc) emu_mov_dpp(v, ctrl)
#define __builtin_amdgcn_permlanex16(old, v, lo, hi, fi, bc) emu::from_lane((int) (v), (emu::cur & 31) ^ 16)
#define __builtin_amdgcn_readlane(v, l) emu::from_lane((int) (v), (l))
#define __builtin_amdgcn_readfirstlane(v) emu::from_lane((int) (v), 0)
#define __builtin_amdgcn_exp2f(x) exp2f(x)
#define __builtin_amdgcn_rcpf(x) (1.0f / (x))
inline unsigned emu_ballot(bool b) {
    const int w = emu::cur >> 5; const unsigned ph = emu::meet((int) b, [](auto & s, auto & r) {
        unsigned m = 0; for (int l = 0; l < 32; ++l) { int v; memcpy(&v, s[l], 4); if (v) m |= 1u << l; } for (int l = 0; l < 32; ++l) memcpy(r[l], &m, 4); });
    unsigned r; memcpy(&r, emu::waves[w].res[ph][emu::cur & 31], 4); return r;
}
#define __builtin_amdgcn_ballot_w32(b) emu_ballot(b)
inline unsigned long long __ballot(bool b) { return emu_ballot(b); }
inline int __popcll(unsigned long long v) { return __builtin_popcountll(v); }
inline int __ffsll(unsigned long long v) { return __builtin_ffsll((long long) v); }
#define __builtin_amdgcn_workitem_id_x() (threadIdx.x)
inline unsigned emu_perm(unsigned hi, unsigned lo, unsigned sel) {
    unsigned r = 0; const uint64_t s = (uint64_t) hi << 32 | lo;
    for (int i = 0; i < 4; ++i) {
        const unsigned c = (sel >> (8 * i)) & 0xff; unsigned b;
        if (c < 8) b = (unsigned) (s >> (8 * c)) & 0xff;
        else if (c < 12) b = ((s >> (16 * (c - 8) + 15)) & 1) ? 0xff : 0;
        else b = c == 12 ? 0 : 0xff;
        r |= b << (8 * i);
    }
    return r;
}
#define __builtin_amdgcn_perm(a, b, c) emu_perm(a, b, c)
inline int emu_sudot4(bool sa, int a, bool sb, int b, int acc) {
    for (int i = 0; i < 4; ++i) acc += (sa ? (int) (int8_t) (a >> (8 * i)) : (a >> (8 * i)) & 0xff) * (sb ? (int) (int8_t) (b >> (8 * i)) : (b >> (8 * i)) & 0xff);
    return acc;
}
#define __builtin_amdgcn_sudot4(sa, a, sb, b, acc, clamp) emu_sudot4(sa, a, sb, b, acc)
// v_wmma_f32_16x16x16_f16 (wave32, gfx12): lane l holds A row l % 16 and B column l % 16 at K = 8 (l / 16) .. + 7; the result holds
// column l % 16, rows 8 (l / 16) .. + 7
inline emu::f8 emu_wmma(emu::h8 a, emu::h8 b, emu::f8 c) {
    struct Arg { emu::h8 a, b; emu::f8 c; } arg{a, b, c};
    const int w = emu::cur >> 5;
    const unsigned ph = emu::meet(arg, [](auto & s, auto & r) {
        ++emu::n_wmma; float A[16][16], B[16][16]; const Arg * in = (const Arg *) s;
        for (int l = 0; l < 32; ++l) for (int i = 0; i < 8; ++i) { A[l & 15][8 * (l >> 4) + i] = in[l].a[i]; B[l & 15][8 * (l >> 4) + i] = in[l].b[i]; }
        for (int l = 0; l < 32; ++l) for (int i = 0; i < 8; ++i) {
            const float * x = A[8 * (l >> 4) + i], * y = B[l & 15]; float v = in[l].c[i];
            for (int k = 0; k < 16; ++k) v = fmaf(x[k], y[k], v);
            ((float *) r[l])[i] = v;
        }
    });
    emu::f8 o; memcpy(&o, emu::waves[w].res[ph][emu::cur & 31], 32); return o;
}
#define __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c) emu_wmma(a, b, c)
