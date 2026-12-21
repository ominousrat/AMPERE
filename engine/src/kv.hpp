// KV-cache rows (one position of one kv head, 256 values) in f16, q8_0 or q4_0, shared by the decode megakernel and
// the batched path. Engine-internal layouts (16-byte aligned rows):
//   f16:  256 halves (512 B)
//   q8_0: 8 f16 scales (16 B) | 256 int8 (272 B);        value = d[i / 32] * q[i]
//   q4_0: 8 f16 scales (16 B) | 128 B, byte j = q[2j] | q[2j+1] << 4 (144 B); value = d[i / 32] * (q[i] - 8)
// Quantization as ggml's q8_0 / q4_0 (scale max|x| / 127; q4_0: scale = signed max / -8).
#pragma once
#include "q8.hpp"

namespace k {

enum { KV_F16 = 1, KV_Q8 = 8, KV_Q4 = 2 };

__host__ __device__ inline unsigned kv_row_bytes(int t) { return t == KV_Q8 ? 272u : t == KV_Q4 ? 144u : 512u; }

// every thread of a 256-thread block stores value d of the row (waves are the 32-value blocks); all threads must call
__device__ __forceinline__ void kv_store(uint8_t * row, int t, int d, float v) {
    const int lane = d & 31, w = d >> 5;
    if (t == KV_Q8) {
        const float am = dmax<32>(fabsf(v));
        const float id = am > 0.f ? 127.0f / am : 0.f;
        row[16 + d] = (uint8_t) (int8_t) rintf(v * id);
        if (lane == 0) ((__half *) row)[w] = __float2half(am * (1.0f / 127.0f));
    } else if (t == KV_Q4) {
        const float am = dmax<32>(fabsf(v));
        const float mx = dmax<32>(fabsf(v) == am ? v : -FLT_MAX);
        const float dd = mx * (-1.0f / 8.0f), id = dd != 0.f ? 1.0f / dd : 0.f;
        const int q = min(15, max(0, (int) (v * id + 8.5f)));
        const int qo = xsh_i<1>(q);
        if ((lane & 1) == 0) row[16 + (d >> 1)] = (uint8_t) (q | (qo << 4));
        if (lane == 0) ((__half *) row)[w] = __float2half(dd);
    } else {
        ((__half *) row)[d] = __float2half(v);
    }
}

// values [8 lane, 8 lane + 8) of a row in two steps: the raw load (issue several before using any) and the decode.
// Scales are read as whole dwords (a 16-bit load into half a register waits for every load before it).
struct KVR { uint32_t a, b, c, d, s; };
template <int T> __device__ __forceinline__ KVR kv_ld(const uint8_t * row, int lane) {
    const AE_AS1 uint8_t * rg = (const AE_AS1 uint8_t *) row;
    KVR r = {0, 0, 0, 0, 0};
    if constexpr (T == KV_Q8) {
        const uint2 q = *(const AE_AS1 uint2 *) (rg + 16 + 8 * lane);
        r.a = q.x; r.b = q.y; r.s = keep(*(const AE_AS1 uint32_t *) (rg + 4 * (lane >> 3)));
    } else if constexpr (T == KV_Q4) {
        r.a = *(const AE_AS1 uint32_t *) (rg + 16 + 4 * lane); r.s = keep(*(const AE_AS1 uint32_t *) (rg + 4 * (lane >> 3)));
    } else {
        const uint4 q = *(const AE_AS1 uint4 *) (rg + 16 * lane);
        r.a = q.x; r.b = q.y; r.c = q.z; r.d = q.w;
    }
    return r;
}
template <int T> __device__ __forceinline__ void kv_dec(const KVR & r, int lane, float * o) {
    if constexpr (T == KV_Q8) {
        const float d = (lane & 4) ? hi_h(r.s) : lo_h(r.s);
#pragma unroll
        for (int i = 0; i < 4; ++i) { o[i] = d * (float) (int8_t) (r.a >> (8 * i)); o[4 + i] = d * (float) (int8_t) (r.b >> (8 * i)); }
    } else if constexpr (T == KV_Q4) {
        const float d = (lane & 4) ? hi_h(r.s) : lo_h(r.s);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            o[2 * j] = d * (float) ((int) ((r.a >> (8 * j)) & 15) - 8);
            o[2 * j + 1] = d * (float) ((int) ((r.a >> (8 * j + 4)) & 15) - 8);
        }
    } else {
        o[0] = lo_h(r.a); o[1] = hi_h(r.a); o[2] = lo_h(r.b); o[3] = hi_h(r.b);
        o[4] = lo_h(r.c); o[5] = hi_h(r.c); o[6] = lo_h(r.d); o[7] = hi_h(r.d);
    }
}

// values [8 lane, 8 lane + 8) of a row
__device__ __forceinline__ void kv_load8(const uint8_t * row, int t, int lane, float * o) {
    if (t == KV_Q8) {
        const float d = __half2float(((const __half *) row)[lane >> 2]);
        const uint2 q = *(const uint2 *) (row + 16 + 8 * lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) { o[i] = d * (float) (int8_t) (q.x >> (8 * i)); o[4 + i] = d * (float) (int8_t) (q.y >> (8 * i)); }
    } else if (t == KV_Q4) {
        const float d = __half2float(((const __half *) row)[lane >> 2]);
        const uint32_t q = *(const uint32_t *) (row + 16 + 4 * lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            o[2 * j] = d * (float) ((int) ((q >> (8 * j)) & 15) - 8);
            o[2 * j + 1] = d * (float) ((int) ((q >> (8 * j + 4)) & 15) - 8);
        }
    } else {
        const uint4 r = *(const uint4 *) (row + 16 * lane);
        const __half * h = (const __half *) &r;
#pragma unroll
        for (int i = 0; i < 8; ++i) o[i] = __half2float(h[i]);
    }
}

}  // namespace k
