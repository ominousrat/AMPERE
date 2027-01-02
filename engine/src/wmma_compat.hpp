// RDNA4 (gfx12) + RDNA3 (gfx11) WMMA compatibility layer.
// Exposes gfx12-layout 16x16x16 WMMA operations on both gfx12 (native) and gfx11 (via permlanex16).
#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>

namespace ae_wmma {

typedef _Float16 h8  __attribute__((ext_vector_type(8)));
typedef _Float16 h16 __attribute__((ext_vector_type(16)));
typedef float    f8  __attribute__((ext_vector_type(8)));
typedef int      i32x2 __attribute__((ext_vector_type(2)));
typedef int      i32x4 __attribute__((ext_vector_type(4)));
typedef int      i32x8 __attribute__((ext_vector_type(8)));

#if defined(__GFX11__)

__device__ __forceinline__ uint32_t xswap16(uint32_t v) {
    return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, false, false);
}

__device__ __forceinline__ h16 expand_h8_to_h16(h8 v) {
    union { h8 h; uint32_t u[4]; } in;
    in.h = v;
    uint32_t p[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) p[i] = xswap16(in.u[i]);
    const bool hi = (threadIdx.x & 16) != 0;
    union { h16 h; uint32_t u[8]; } out;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        out.u[i]     = hi ? p[i]    : in.u[i];
        out.u[4 + i] = hi ? in.u[i] : p[i];
    }
    return out.h;
}

__device__ __forceinline__ i32x4 expand_i32x2_to_i32x4(i32x2 v) {
    const uint32_t u0 = (uint32_t) v[0], u1 = (uint32_t) v[1];
    const uint32_t p0 = xswap16(u0), p1 = xswap16(u1);
    const bool hi = (threadIdx.x & 16) != 0;
    i32x4 out;
    out[0] = (int) (hi ? p0 : u0);
    out[1] = (int) (hi ? p1 : u1);
    out[2] = (int) (hi ? u0 : p0);
    out[3] = (int) (hi ? u1 : p1);
    return out;
}

// Convert gfx11 WMMA accumulator layout (even rows in lanes 0..15, odd rows in lanes 16..31)
// to gfx12 layout (rows 0..7 in lanes 0..15, rows 8..15 in lanes 16..31).
__device__ __forceinline__ f8 c_gfx11_to_gfx12(f8 d) {
    const bool hi = (threadIdx.x & 16) != 0;
    f8 out;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float send = hi ? d[i] : d[4 + i];
        const float peer = __uint_as_float(xswap16(__float_as_uint(send)));
        out[2 * i]     = hi ? peer : d[i];
        out[2 * i + 1] = hi ? d[4 + i] : peer;
    }
    return out;
}

__device__ __forceinline__ i32x8 ci_gfx11_to_gfx12(i32x8 d) {
    const bool hi = (threadIdx.x & 16) != 0;
    i32x8 out;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t send = (uint32_t) (hi ? d[i] : d[4 + i]);
        const int peer = (int) xswap16(send);
        out[2 * i]     = hi ? peer : d[i];
        out[2 * i + 1] = hi ? d[4 + i] : peer;
    }
    return out;
}

#endif

__device__ __forceinline__ f8 wmma_f32_16x16x16_f16(h8 a, h8 b, f8 c) {
#if defined(__GFX12__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#elif defined(__GFX11__)
    const f8 z = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const f8 d = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(expand_h8_to_h16(a), expand_h8_to_h16(b), z);
    const f8 g = c_gfx11_to_gfx12(d);
    return c + g;
#else
    (void) a; (void) b; return c;
#endif
}

template <bool SignA>
__device__ __forceinline__ i32x8 wmma_i32_16x16x16_iu8(i32x2 a, i32x2 b, i32x8 c) {
#if defined(__GFX12__)
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(SignA, a, true, b, c, false);
#elif defined(__GFX11__)
    const i32x8 z = {0, 0, 0, 0, 0, 0, 0, 0};
    const i32x8 d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(SignA, expand_i32x2_to_i32x4(a), true, expand_i32x2_to_i32x4(b), z, false);
    const i32x8 g = ci_gfx11_to_gfx12(d);
    return c + g;
#else
    (void) a; (void) b; return c;
#endif
}

}  // namespace ae_wmma
