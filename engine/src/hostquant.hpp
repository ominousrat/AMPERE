// Host-side dequantization of one GGUF row (token embeddings, tests). Formats as documented in the GGUF spec
// (block layouts of the ggml quant types); written for the engine, no ggml code.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
#include <algorithm>

namespace hq {

inline float fp16_to_f32(uint16_t h) {
    const uint32_t s = (h >> 15) & 1, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    float v;
    if (e == 0) v = std::ldexp((float) m, -24);
    else if (e == 31) v = m ? NAN : INFINITY;
    else v = std::ldexp((float) (m | 0x400), (int) e - 25);
    return s ? -v : v;
}
inline float bf16_to_f32(uint16_t h) { uint32_t u = (uint32_t) h << 16; float f; memcpy(&f, &u, 4); return f; }
inline float rd16(const uint8_t * p) { uint16_t h; memcpy(&h, p, 2); return fp16_to_f32(h); }

inline const int8_t * kv_iq4nl() {
    static const int8_t t[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    return t;
}

inline void scale_min_k4(int j, const uint8_t * q, uint8_t & d, uint8_t & m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

inline void deq_q4_k(const uint8_t * b, float * y, int n) {
    for (int i = 0; i < n / 256; ++i, b += 144) {
        const float d = rd16(b), mn = rd16(b + 2);
        const uint8_t * sc = b + 4, * q = b + 16;
        int is = 0; uint8_t s, m;
        for (int j = 0; j < 256; j += 64) {
            scale_min_k4(is, sc, s, m); const float d1 = d * s, m1 = mn * m;
            scale_min_k4(is + 1, sc, s, m); const float d2 = d * s, m2 = mn * m;
            for (int l = 0; l < 32; ++l) *y++ = d1 * (q[l] & 0xF) - m1;
            for (int l = 0; l < 32; ++l) *y++ = d2 * (q[l] >> 4) - m2;
            q += 32; is += 2;
        }
    }
}

inline void deq_q5_k(const uint8_t * b, float * y, int n) {
    for (int i = 0; i < n / 256; ++i, b += 176) {
        const float d = rd16(b), mn = rd16(b + 2);
        const uint8_t * sc = b + 4, * qh = b + 16, * ql = b + 48;
        int is = 0; uint8_t u1 = 1, u2 = 2, s, m;
        for (int j = 0; j < 256; j += 64) {
            scale_min_k4(is, sc, s, m); const float d1 = d * s, m1 = mn * m;
            scale_min_k4(is + 1, sc, s, m); const float d2 = d * s, m2 = mn * m;
            for (int l = 0; l < 32; ++l) *y++ = d1 * ((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - m1;
            for (int l = 0; l < 32; ++l) *y++ = d2 * ((ql[l] >> 4) + (qh[l] & u2 ? 16 : 0)) - m2;
            ql += 32; is += 2; u1 <<= 2; u2 <<= 2;
        }
    }
}

inline void deq_q6_k(const uint8_t * b, float * y, int n) {
    for (int i = 0; i < n / 256; ++i, b += 210) {
        const uint8_t * ql = b, * qh = b + 128; const int8_t * sc = (const int8_t *) (b + 192);
        const float d = rd16(b + 208);
        for (int h = 0; h < 2; ++h) {
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int q1 = (int) ((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int q2 = (int) ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int q3 = (int) ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int q4 = (int) ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                y[l] = d * sc[is] * q1; y[l + 32] = d * sc[is + 2] * q2; y[l + 64] = d * sc[is + 4] * q3; y[l + 96] = d * sc[is + 6] * q4;
            }
            y += 128; ql += 64; qh += 32; sc += 8;
        }
    }
}

inline void deq_q8_0(const uint8_t * b, float * y, int n) {
    for (int i = 0; i < n / 32; ++i, b += 34) {
        const float d = rd16(b);
        for (int j = 0; j < 32; ++j) *y++ = d * (int8_t) b[2 + j];
    }
}

inline void deq_iq4_nl(const uint8_t * b, float * y, int n) {
    const int8_t * kv = kv_iq4nl();
    for (int i = 0; i < n / 32; ++i, b += 18) {
        const float d = rd16(b);
        for (int j = 0; j < 16; ++j) { y[j] = d * kv[b[2 + j] & 0xf]; y[j + 16] = d * kv[b[2 + j] >> 4]; }
        y += 32;
    }
}

inline void deq_iq4_xs(const uint8_t * b, float * y, int n) {
    const int8_t * kv = kv_iq4nl();
    for (int i = 0; i < n / 256; ++i, b += 136) {
        const float d = rd16(b);
        uint16_t sh; memcpy(&sh, b + 2, 2);
        const uint8_t * sl = b + 4, * q = b + 8;
        for (int ib = 0; ib < 8; ++ib) {
            const int ls = ((sl[ib / 2] >> (4 * (ib % 2))) & 0xf) | (((sh >> (2 * ib)) & 3) << 4);
            const float dl = d * (ls - 32);
            for (int j = 0; j < 16; ++j) { y[j] = dl * kv[q[j] & 0xf]; y[j + 16] = dl * kv[q[j] >> 4]; }
            y += 32; q += 16;
        }
    }
}

// one row of n values of GGUF type t
inline void deq_row(uint32_t t, const uint8_t * src, float * y, int n) {
    switch (t) {
        case 0: memcpy(y, src, (size_t) n * 4); return;
        case 1: for (int i = 0; i < n; ++i) { uint16_t h; memcpy(&h, src + 2 * i, 2); y[i] = fp16_to_f32(h); } return;
        case 30: for (int i = 0; i < n; ++i) { uint16_t h; memcpy(&h, src + 2 * i, 2); y[i] = bf16_to_f32(h); } return;
        case 8: deq_q8_0(src, y, n); return;
        case 12: deq_q4_k(src, y, n); return;
        case 13: deq_q5_k(src, y, n); return;
        case 14: deq_q6_k(src, y, n); return;
        case 20: deq_iq4_nl(src, y, n); return;
        case 23: deq_iq4_xs(src, y, n); return;
        default: throw std::runtime_error("host dequant: unsupported ggml type " + std::to_string(t));
    }
}
// ---------------------------------------------------------------- dense layouts of the engine's kernels (q8.hpp)
// f32 -> f16 bits (round to nearest even; finite inputs)
inline uint16_t f32_to_fp16(float f) {
    uint32_t x; memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u; int e = (int) ((x >> 23) & 0xff) - 127 + 15; uint32_t m = x & 0x7fffffu;
    if (e >= 31) return (uint16_t) (sign | 0x7c00u);
    if (e <= 0) {
        if (e < -10) return (uint16_t) sign;
        m |= 0x800000u; const int sh = 14 - e; uint32_t hm = m >> sh; const uint32_t rem = m & ((1u << sh) - 1), half = 1u << (sh - 1);
        if (rem > half || (rem == half && (hm & 1))) ++hm;
        return (uint16_t) (sign | hm);
    }
    uint32_t hm = m >> 13; const uint32_t rem = m & 0x1fffu;
    uint32_t out = sign | ((uint32_t) e << 10) | hm;
    if (rem > 0x1000u || (rem == 0x1000u && (hm & 1))) ++out;
    return (uint16_t) out;
}
constexpr int Q8_0R = 108, Q6_KR = 114;
inline size_t q6kr_row_bytes(int K) { return ((size_t) K / 256 * 210 + 15) / 16 * 16; }

// Q8_0 row -> Q8_0R row (per 256 values: 8 f16 scales, then the 256 int8 values)
inline void repack_q8_0_row(const uint8_t * src, uint8_t * dst, int K) {
    for (int sb = 0; sb < K / 256; ++sb) {
        const uint8_t * b = src + (size_t) sb * 8 * 34; uint8_t * o = dst + (size_t) sb * 272;
        for (int j = 0; j < 8; ++j) { memcpy(o + 2 * j, b + 34 * j, 2); memcpy(o + 16 + 32 * j, b + 34 * j + 2, 32); }
    }
}
// float row -> Q8_0R (ggml q8_0 rounding: d = max|x| / 127, q = round(x / d))
inline void quant_q8_0r_row(const float * x, uint8_t * dst, int K) {
    for (int sb = 0; sb < K / 256; ++sb) {
        uint8_t * o = dst + (size_t) sb * 272;
        for (int j = 0; j < 8; ++j) {
            const float * v = x + sb * 256 + 32 * j;
            float am = 0.f; for (int i = 0; i < 32; ++i) am = std::max(am, std::fabs(v[i]));
            const uint16_t dh = f32_to_fp16(am / 127.0f); const float d = fp16_to_f32(dh), id = d > 0.f ? 1.0f / d : 0.f;
            memcpy(o + 2 * j, &dh, 2);
            for (int i = 0; i < 32; ++i) o[16 + 32 * j + i] = (uint8_t) (int8_t) std::max(-127, std::min(127, (int) std::lrint(v[i] * id)));
        }
    }
}
// Q6_K row -> Q6_KR row (see q8.hpp: ql | qh | sc | d per row, chunks of 64 values)
inline void repack_q6_k_row(const uint8_t * src, uint8_t * dst, int K) {
    memset(dst, 0, q6kr_row_bytes(K));
    uint8_t * ql = dst, * qh = dst + K / 2, * sc = dst + K / 2 + K / 4, * dd = dst + K / 2 + K / 4 + K / 16;
    for (int b = 0; b < K / 256; ++b) {
        const uint8_t * blk = src + (size_t) b * 210, * bql = blk, * bqh = blk + 128, * bsc = blk + 192;
        uint8_t u[256];
        for (int n = 0; n < 2; ++n)
            for (int l = 0; l < 32; ++l) {
                const uint8_t h = bqh[32 * n + l];
                u[128 * n + l] = (uint8_t) ((bql[64 * n + l] & 0xF) | (((h >> 0) & 3) << 4));
                u[128 * n + l + 32] = (uint8_t) ((bql[64 * n + l + 32] & 0xF) | (((h >> 2) & 3) << 4));
                u[128 * n + l + 64] = (uint8_t) ((bql[64 * n + l] >> 4) | (((h >> 4) & 3) << 4));
                u[128 * n + l + 96] = (uint8_t) ((bql[64 * n + l + 32] >> 4) | (((h >> 6) & 3) << 4));
            }
        for (int cc = 0; cc < 4; ++cc) {
            const int c = 4 * b + cc; const uint8_t * uc = u + 64 * cc;
            for (int i = 0; i < 32; ++i) ql[32 * c + i] = (uint8_t) ((uc[i] & 15) | ((uc[32 + i] & 15) << 4));
            for (int i = 0; i < 16; ++i) {
                uint8_t v = 0;
                for (int g = 0; g < 4; ++g) v |= (uint8_t) (((uc[16 * g + i] >> 4) & 3) << (2 * g));
                qh[16 * c + i] = v;
            }
            for (int g = 0; g < 4; ++g) sc[4 * c + g] = bsc[4 * cc + g];
        }
        memcpy(dd + 2 * b, blk + 208, 2);
    }
}
// the layout a dense GGUF matrix gets on the device: Q8_0 -> Q8_0R, Q6_K -> Q6_KR, F32 / BF16 / F16 -> Q8_0R (lossy:
// int8 per 32 values; the kernels quantize the inputs to int8 anyway); other types unchanged. Returns the new type.
inline int dense_layout(int type, int K, size_t rows, size_t rb_src, const uint8_t * src, std::vector<uint8_t> & out, size_t & rb) {
    if (type == 8) {
        rb = rb_src; out.resize(rows * rb);
        for (size_t r = 0; r < rows; ++r) repack_q8_0_row(src + r * rb_src, out.data() + r * rb, K);
        return Q8_0R;
    }
    if (type == 14) {
        rb = q6kr_row_bytes(K); out.resize(rows * rb);
        for (size_t r = 0; r < rows; ++r) repack_q6_k_row(src + r * rb_src, out.data() + r * rb, K);
        return Q6_KR;
    }
    if ((type == 0 || type == 1 || type == 30) && K % 256 == 0) {
        rb = (size_t) K / 256 * 272; out.resize(rows * rb);
        std::vector<float> f(K);
        for (size_t r = 0; r < rows; ++r) { deq_row((uint32_t) type, src + r * rb_src, f.data(), K); quant_q8_0r_row(f.data(), out.data() + r * rb, K); }
        return Q8_0R;
    }
    rb = rb_src; out.assign(src, src + rows * rb_src);
    return type;
}

inline bool deq_supported(uint32_t t) { return t == 0 || t == 1 || t == 30 || t == 8 || t == 12 || t == 13 || t == 14 || t == 20 || t == 23; }

}  // namespace hq
