// Host-side dequantization of one GGUF row (token embeddings, tests). Formats as documented in the GGUF spec
// (block layouts of the ggml quant types); written for the engine, no ggml code.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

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
inline bool deq_supported(uint32_t t) { return t == 0 || t == 1 || t == 30 || t == 8 || t == 12 || t == 13 || t == 14 || t == 20 || t == 23; }

}  // namespace hq
