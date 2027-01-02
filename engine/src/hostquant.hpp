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
#include "iqgrid.hpp"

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

inline void deq_q4_0(const uint8_t * b, float * y, int n) {
    for (int i = 0; i < n / 32; ++i, b += 18) {
        const float d = rd16(b);
        for (int j = 0; j < 16; ++j) {
            y[j] = ((int) (b[2 + j] & 0xf) - 8) * d;
            y[j + 16] = ((int) (b[2 + j] >> 4) - 8) * d;
        }
        y += 32;
    }
}

inline void deq_q3_k(const uint8_t * b, float * y, int n) {
    for (int i = 0; i < n / 256; ++i, b += 110) {
        const uint8_t * hm = b, * qs = b + 32;
        uint32_t aux[4];
        memcpy(aux, b + 96, 12);
        const uint32_t kmask1 = 0x03030303u, kmask2 = 0x0f0f0f0fu;
        const uint32_t tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
        const int8_t * scales = (const int8_t *) aux;
        const float d_all = rd16(b + 108);
        int is = 0;
        uint8_t m = 1;
        const uint8_t * q = qs;
        for (int n2 = 0; n2 < 256; n2 += 128) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                float dl = d_all * (scales[is++] - 32);
                for (int l = 0; l < 16; ++l) *y++ = dl * ((int8_t) ((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4));
                dl = d_all * (scales[is++] - 32);
                for (int l = 0; l < 16; ++l) *y++ = dl * ((int8_t) ((q[l + 16] >> shift) & 3) - ((hm[l + 16] & m) ? 0 : 4));
                shift += 2; m <<= 1;
            }
            q += 32;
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

// The codebook formats IQ1_M .. IQ3_S: every group of 4 or 8 values is an entry of a grid (iqgrid.hpp) times signs times a scale.
inline float iq_sign(uint8_t s, int j) { return (s >> j) & 1 ? -1.f : 1.f; }
inline uint8_t iq_sign7(uint32_t s) { s &= 127; return (uint8_t) (s | ((uint32_t) (__builtin_popcount(s) & 1) << 7)); }   // the 8th sign makes the parity even
template <class G> inline void iq_group(const G * grid, uint8_t signs, int s0, float d, float * y) {
    const uint8_t * g = (const uint8_t *) grid;
    for (int j = 0; j < (int) sizeof(G); ++j) y[j] = d * g[j] * iq_sign(signs, s0 + j);
}

inline void deq_iq2_xxs(const uint8_t * b, float * y, int n) {
    for (int i = 0; i < n / 256; ++i, b += 66) {
        const float d = rd16(b);
        for (int ib = 0; ib < 8; ++ib) {
            const uint8_t * q = b + 2 + 8 * ib; uint32_t s; memcpy(&s, q + 4, 4);
            const float db = d * (0.5f + (s >> 28)) * 0.25f;
            for (int l = 0; l < 4; ++l, y += 8) iq_group(iq2xxs_grid + q[l], iq_sign7(s >> 7 * l), 0, db, y);
        }
    }
}

inline void deq_iq2_xs(const uint8_t * b, float * y, int n) {
    for (int i = 0; i < n / 256; ++i, b += 74) {
        const float d = rd16(b);
        for (int g = 0; g < 32; ++g, y += 8) {
            uint16_t q; memcpy(&q, b + 2 + 2 * g, 2);
            const int sc = (b[66 + g / 4] >> (g % 4 < 2 ? 0 : 4)) & 0xf;
            iq_group(iq2xs_grid + (q & 511), iq_sign7(q >> 9), 0, d * (0.5f + sc) * 0.25f, y);
        }
    }
}

inline void deq_iq2_s(const uint8_t * b, float * y, int n) {
    for (int i = 0; i < n / 256; ++i, b += 82) {
        const float d = rd16(b);
        const uint8_t * qs = b + 2, * signs = b + 34, * qh = b + 66, * scales = b + 74;
        for (int g = 0; g < 32; ++g, y += 8) {
            const int l = g % 4, sc = (scales[g / 4] >> (l < 2 ? 0 : 4)) & 0xf;
            iq_group(iq2s_grid + (qs[g] | ((qh[g / 4] << (8 - 2 * l)) & 0x300)), signs[g], 0, d * (0.5f + sc) * 0.25f, y);
        }
    }
}

inline void deq_iq3_xxs(const uint8_t * b, float * y, int n) {
    for (int i = 0; i < n / 256; ++i, b += 98) {
        const float d = rd16(b);
        for (int ib = 0; ib < 8; ++ib) {
            const uint8_t * q = b + 2 + 8 * ib; uint32_t s; memcpy(&s, b + 66 + 4 * ib, 4);
            const float db = d * (0.5f + (s >> 28)) * 0.5f;
            for (int g = 0; g < 8; ++g, y += 4) iq_group(iq3xxs_grid + q[g], iq_sign7(s >> 7 * (g / 2)), 4 * (g % 2), db, y);
        }
    }
}

inline void deq_iq3_s(const uint8_t * b, float * y, int n) {
    for (int i = 0; i < n / 256; ++i, b += 110) {
        const float d = rd16(b);
        const uint8_t * qs = b + 2, * qh = b + 66, * signs = b + 74, * scales = b + 106;
        for (int g = 0; g < 64; ++g, y += 4) {
            const int ib = g / 8, sc = (scales[ib / 2] >> (4 * (ib % 2))) & 0xf;
            iq_group(iq3s_grid + (qs[g] | (((qh[ib] >> (g % 8)) & 1) << 8)), signs[g / 2], 4 * (g % 2), d * (1 + 2 * sc), y);
        }
    }
}

inline void deq_iq1_m(const uint8_t * b, float * y, int n) {
    for (int i = 0; i < n / 256; ++i, b += 56) {
        const uint8_t * qs = b, * qh = b + 32; uint16_t sc[4]; memcpy(sc, b + 48, 8);
        const float d = fp16_to_f32((uint16_t) ((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000)));
        for (int g = 0; g < 32; ++g, y += 8) {
            const int h = (qh[g / 2] >> (4 * (g % 2))) & 0xf, s = (sc[g / 8] >> (3 * ((g / 2) % 4))) & 7;
            const int8_t * p = (const int8_t *) (iq1s_grid + (qs[g] | ((h & 7) << 8)));
            const float dl = d * (2 * s + 1), delta = h & 8 ? -0.125f : 0.125f;
            for (int j = 0; j < 8; ++j) y[j] = dl * (p[j] + delta);
        }
    }
}

inline void deq_hq3(const uint8_t * b, float * y, int n);
// one row of n values of GGUF type t
inline void deq_row(uint32_t t, const uint8_t * src, float * y, int n) {
    switch (t) {
        case 0: memcpy(y, src, (size_t) n * 4); return;
        case 1: for (int i = 0; i < n; ++i) { uint16_t h; memcpy(&h, src + 2 * i, 2); y[i] = fp16_to_f32(h); } return;
        case 2: deq_q4_0(src, y, n); return;
        case 30: for (int i = 0; i < n; ++i) { uint16_t h; memcpy(&h, src + 2 * i, 2); y[i] = bf16_to_f32(h); } return;
        case 8: deq_q8_0(src, y, n); return;
        case 11: deq_q3_k(src, y, n); return;
        case 12: deq_q4_k(src, y, n); return;
        case 13: deq_q5_k(src, y, n); return;
        case 14: deq_q6_k(src, y, n); return;
        case 16: deq_iq2_xxs(src, y, n); return;
        case 17: deq_iq2_xs(src, y, n); return;
        case 18: deq_iq3_xxs(src, y, n); return;
        case 20: deq_iq4_nl(src, y, n); return;
        case 21: deq_iq3_s(src, y, n); return;
        case 22: deq_iq2_s(src, y, n); return;
        case 29: deq_iq1_m(src, y, n); return;
        case 23: deq_iq4_xs(src, y, n); return;
        case 123: deq_hq3(src, y, n); return;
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
constexpr int Q8_0R = 108, Q6_KR = 114, HQ3 = 123;
inline size_t q6kr_row_bytes(int K) { return ((size_t) K / 256 * 210 + 15) / 16 * 16; }

// Exact 3-bit Gaussian Lloyd-Max centroids scaled to int8 [-127..127]
inline const int8_t * hq3_levels() {
    static const int8_t t[8] = {-127, -79, -45, -14, 14, 45, 79, 127};
    return t;
}
inline void wht32_inplace(float * a) {
    for (int h = 1; h < 32; h <<= 1) {
        for (int i = 0; i < 32; i += 2 * h) {
            for (int j = i; j < i + h; ++j) {
                const float u = a[j], v = a[j + h];
                a[j] = u + v;
                a[j + h] = u - v;
            }
        }
    }
    constexpr float inv = 0.1767766952966369f;   // 1 / sqrt(32)
    for (int i = 0; i < 32; ++i) a[i] *= inv;
}
inline void wht32_row(float * x, int K) {
    for (int i = 0; i < K; i += 32) wht32_inplace(x + i);
}
// HQ3: 104 bytes per 256 values (3.25 bpw) — orthonormal H32 rotation + 3-bit Lloyd-Max + 6-bit unsigned sub-scales
inline void quant_hq3_row(const float * x, uint8_t * dst, int K) {
    const int8_t * lev = hq3_levels();
    static constexpr float lf[8] = {-127.f, -79.f, -45.f, -14.f, 14.f, 45.f, 79.f, 127.f};
    auto pick = [](float v, float s) -> uint8_t {
        const float t0 = 29.5f * s, t1 = 62.0f * s, t2 = 103.0f * s;
        const float av = std::fabs(v);
        int mag = (av >= t0) + (av >= t1) + (av >= t2);   // 0..3
        return (uint8_t) (v < 0.f ? (3 - mag) : (4 + mag));
    };
    for (int sb = 0; sb < K / 256; ++sb, x += 256, dst += 104) {
        float b[256], sc[8];
        uint8_t q[256];
        for (int j = 0; j < 8; ++j) {
            float * bj = b + 32 * j;
            memcpy(bj, x + 32 * j, 32 * sizeof(float));
            wht32_inplace(bj);
            float ss = 0.f;
            for (int i = 0; i < 32; ++i) ss += bj[i] * bj[i];
            float s = std::sqrt(ss * (1.0f / 32.0f) + 1e-24f) * (2.1519f / 127.0f);
            for (int it = 0; it < 2; ++it) {
                float num = 0.f, den = 0.f;
                for (int i = 0; i < 32; ++i) {
                    const uint8_t c = pick(bj[i], s);
                    const float l = lf[c];
                    num += bj[i] * l;
                    den += l * l;
                }
                s = den > 0.f ? std::max(0.f, num / den) : 0.f;
            }
            sc[j] = s;
        }
        float mx = 0.f;
        for (int j = 0; j < 8; ++j) mx = std::max(mx, sc[j]);
        const uint16_t dh = f32_to_fp16(mx * (1.0f / 63.0f));
        const float df = fp16_to_f32(dh), idf = df > 0.f ? 1.0f / df : 0.f;
        uint16_t sh = 0;
        uint32_t sl = 0;
        for (int j = 0; j < 8; ++j) {
            const uint32_t ls = (uint32_t) std::max(0, std::min(63, (int) std::lrint(sc[j] * idf)));
            sl |= (ls & 0xfu) << (4 * j);
            sh |= (uint16_t) (((ls >> 4) & 3u) << (2 * j));
            const float sj = df * (float) ls;
            const float * bj = b + 32 * j;
            uint8_t * qj = q + 32 * j;
            for (int i = 0; i < 32; ++i) qj[i] = pick(bj[i], sj);
        }
        memcpy(dst, &dh, 2);
        memcpy(dst + 2, &sh, 2);
        memcpy(dst + 4, &sl, 4);
        // 8 sub-blocks of 32 -> 4 chunks of 24 bytes (each 32-value half = 3 uint32_t: a, b, c)
        for (int h = 0; h < 8; ++h) {
            const uint8_t * qh = q + 32 * h;
            uint32_t a = 0, bv = 0, c = 0;
            for (int j = 0; j < 4; ++j) {
                const uint32_t q0 = qh[0 + j], q1 = qh[4 + j], q2 = qh[8 + j], q3 = qh[12 + j];
                const uint32_t q4 = qh[16 + j], q5 = qh[20 + j], q6 = qh[24 + j], q7 = qh[28 + j];
                const int s = 8 * j;
                a |= (q0 | (q1 << 3) | ((q6 & 3u) << 6)) << s;
                bv |= (q2 | (q3 << 3) | ((q7 & 3u) << 6)) << s;
                c |= (q4 | (q5 << 3) | (((q6 >> 2) & 1u) << 6) | (((q7 >> 2) & 1u) << 7)) << s;
            }
            memcpy(dst + 8 + 12 * h, &a, 4);
            memcpy(dst + 12 + 12 * h, &bv, 4);
            memcpy(dst + 16 + 12 * h, &c, 4);
        }
    }
    (void) lev;
}
inline void deq_hq3(const uint8_t * b, float * y, int n) {
    const int8_t * lev = hq3_levels();
    for (int sb = 0; sb < n / 256; ++sb, b += 104, y += 256) {
        const float d = rd16(b);
        uint16_t sh; uint32_t sl;
        memcpy(&sh, b + 2, 2); memcpy(&sl, b + 4, 4);
        for (int h = 0; h < 8; ++h) {
            const uint32_t ls = ((sl >> (4 * h)) & 0xfu) | (((sh >> (2 * h)) & 3u) << 4);
            const float sc = d * (float) ls;
            uint32_t a, bv, c;
            memcpy(&a, b + 8 + 12 * h, 4);
            memcpy(&bv, b + 12 + 12 * h, 4);
            memcpy(&c, b + 16 + 12 * h, 4);
            float * yh = y + 32 * h;
            for (int j = 0; j < 4; ++j) {
                const int s = 8 * j;
                const uint32_t aj = (a >> s) & 0xffu, bj = (bv >> s) & 0xffu, cj = (c >> s) & 0xffu;
                yh[0 + j]  = sc * lev[aj & 7u];
                yh[4 + j]  = sc * lev[(aj >> 3) & 7u];
                yh[8 + j]  = sc * lev[bj & 7u];
                yh[12 + j] = sc * lev[(bj >> 3) & 7u];
                yh[16 + j] = sc * lev[cj & 7u];
                yh[20 + j] = sc * lev[(cj >> 3) & 7u];
                yh[24 + j] = sc * lev[((aj >> 6) & 3u) | (((cj >> 6) & 1u) << 2)];
                yh[28 + j] = sc * lev[((bj >> 6) & 3u) | (((cj >> 7) & 1u) << 2)];
            }
        }
    }
}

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
// ---------------------------------------------------------------- float -> Q4_K (load-time re-quantization)
// Q4_K: per 256 values f16 d, f16 dmin, 12 bytes of packed 6-bit (scale, min) pairs for the 8 sub-blocks of 32, then
// 4-bit codes (value = d * sc * q - dmin * m; layout as deq_q4_k reads it). Method: every sub-block gets a weighted
// least-squares fit x ~ s * q - o (o >= 0) over a sweep of candidate grids; the 8 scales and the 8 offsets are then
// coded in 6 bits against the f16 block scales (weighted by the sub-blocks' total weight), and the codes are redone
// with the coded scales. Weights: imp[i] * sqrt(sigma^2 + x^2) with an importance vector (mean squared activation of
// column i, from an imatrix), else sigma + |x|.
namespace q4k_detail {
inline int nint(float v) {   // round half to even for |v| < 2^22, branch-free (vectorizes)
    const float f = v + 12582912.f; int i; memcpy(&i, &f, 4); return (i & 0x007fffff) - 0x00400000;
}
inline float rnd(float v) { return (v + 12582912.f) - 12582912.f; }   // round half to even, |v| < 2^22 (vectorizes)
// best (s, o) with x ~ s * q - o, q in [0, nmax]; returns s, sets o and the codes. A candidate grid's weighted error
// comes from the sums of its least-squares fit (no second pass over the values).
inline float fit_sub(const float * x, const float * w, int n, int nmax, uint8_t * q, float & o, float rmin, float rdelta, int nstep) {
    float mn = x[0], mx = x[0], sw = 0.f, sx = 0.f, sxx = 0.f;
    for (int i = 0; i < n; ++i) { mn = std::min(mn, x[i]); mx = std::max(mx, x[i]); sw += w[i]; sx += w[i] * x[i]; sxx += w[i] * x[i] * x[i]; }
    if (mn > 0.f) mn = 0.f;
    if (mx <= mn) { memset(q, 0, n); o = -mn; return 0.f; }
    const float fmax = (float) nmax, rng = mx - mn;
    auto sums = [&](float it, float & sl, float & sl2, float & sxl) {
        float a = 0.f, b = 0.f, c = 0.f;
        for (int i = 0; i < n; ++i) {
            const float l = std::min(fmax, std::max(0.f, rnd(it * (x[i] - mn))));
            a += w[i] * l; b += w[i] * l * l; c += w[i] * l * x[i];
        }
        sl = a; sl2 = b; sxl = c;
    };
    auto err = [&](float s, float m, float sl, float sl2, float sxl) {
        return s * s * sl2 + 2.f * s * m * sl - 2.f * s * sxl + m * m * sw - 2.f * m * sx + sxx;
    };
    float bit = fmax / rng, bs = 1.f / bit, bm = mn, best;
    { float sl, sl2, sxl; sums(bit, sl, sl2, sxl); best = err(bs, bm, sl, sl2, sxl); }
    for (int k = 0; k <= nstep; ++k) {
        const float it = (rmin + rdelta * k + fmax) / rng;
        float sl, sl2, sxl; sums(it, sl, sl2, sxl);
        const float D = sw * sl2 - sl * sl;
        if (D <= 0.f) continue;
        float ts = (sw * sxl - sx * sl) / D, tm = (sl2 * sx - sl * sxl) / D;
        if (tm > 0.f) { tm = 0.f; ts = sxl / sl2; }
        const float e = err(ts, tm, sl, sl2, sxl);
        if (e < best) { best = e; bs = ts; bm = tm; bit = it; }
    }
    for (int i = 0; i < n; ++i) q[i] = (uint8_t) std::min(fmax, std::max(0.f, rnd(bit * (x[i] - mn))));
    o = -bm;
    return bs;
}
// n non-negative values v ~ d * L (L in [0, nmax]) minimizing the w-weighted squared error; returns d
inline float fit_pos(const float * v, const float * w, int n, int nmax, uint8_t * L) {
    float mx = 0.f;
    for (int i = 0; i < n; ++i) mx = std::max(mx, v[i]);
    if (mx <= 0.f) { memset(L, 0, n); return 0.f; }
    auto err_of = [&](float it) {
        const float sc = 1.f / it; float e = 0.f;
        for (int i = 0; i < n; ++i) { const int l = std::min(nmax, nint(it * v[i])); const float d = v[i] - sc * l; e += w[i] * d * d; }
        return e;
    };
    float it = nmax / mx, be = err_of(it);
    for (int k = -4; k <= 4; ++k) {
        if (k == 0) continue;
        const float t = (0.1f * k + nmax) / mx, e = err_of(t);
        if (e < be) { be = e; it = t; }
    }
    float slx = 0.f, sl2 = 0.f;
    for (int i = 0; i < n; ++i) { const int l = std::min(nmax, nint(it * v[i])); L[i] = (uint8_t) l; slx += w[i] * v[i] * l; sl2 += w[i] * l * l; }
    for (int pass = 0; pass < 5; ++pass) {   // move single codes while that improves the fit (d = slx / sl2 refit)
        int changed = 0;
        for (int i = 0; i < n; ++i) {
            const float a = slx - w[i] * v[i] * L[i], b = sl2 - w[i] * L[i] * L[i];
            if (a <= 0.f || b <= 0.f) continue;
            const int nl = std::min(nmax, nint(v[i] * b / a));
            if (nl == L[i]) continue;
            const float a2 = a + w[i] * v[i] * nl, b2 = b + w[i] * nl * nl;
            if (a2 * a2 * sl2 > slx * slx * b2) { L[i] = (uint8_t) nl; slx = a2; sl2 = b2; ++changed; }
        }
        if (!changed) break;
    }
    return sl2 > 0.f ? slx / sl2 : 0.f;
}
}  // namespace q4k_detail

// K-quant with 4-bit (Q4_K, 144 bytes per 256) or 5-bit codes (Q5_K, 176 bytes: the codes' high bits in qh)
template <int BITS>
inline void quant_qk_row(const float * x, const float * imp, uint8_t * dst, int K) {
    using namespace q4k_detail;
    constexpr int NMAX = (1 << BITS) - 1, BB = BITS == 4 ? 144 : 176;
    for (int b = 0; b < K / 256; ++b, x += 256, dst += BB) {
        float s2 = 0.f;
        for (int i = 0; i < 256; ++i) s2 += x[i] * x[i];
        const float sig2 = 2.f * s2 / 256, sig = std::sqrt(sig2);
        uint8_t L[256]; float sc[8], mo[8], sw[8], w[32];
        for (int j = 0; j < 8; ++j) {
            const float * xj = x + 32 * j;
            for (int i = 0; i < 32; ++i)
                w[i] = imp ? imp[256 * b + 32 * j + i] * std::sqrt(sig2 + xj[i] * xj[i]) : sig + std::fabs(xj[i]);
            float s = 0.f; for (int i = 0; i < 32; ++i) s += w[i];
            sw[j] = s;
            sc[j] = imp ? fit_sub(xj, w, 32, NMAX, L + 32 * j, mo[j], -0.9f, 0.05f, 36)
                        : fit_sub(xj, w, 32, NMAX, L + 32 * j, mo[j], -1.0f, 0.1f, 20);
        }
        uint8_t Ls[8], Lm[8];
        const float d = fit_pos(sc, sw, 8, 63, Ls), dm = fit_pos(mo, sw, 8, 63, Lm);
        uint8_t * scb = dst + 4;
        memset(scb, 0, 12);
        for (int j = 0; j < 8; ++j) {
            if (j < 4) { scb[j] = Ls[j]; scb[j + 4] = Lm[j]; }
            else {
                scb[j + 4] = (uint8_t) ((Ls[j] & 0xF) | ((Lm[j] & 0xF) << 4));
                scb[j - 4] |= (uint8_t) ((Ls[j] >> 4) << 6);
                scb[j] |= (uint8_t) ((Lm[j] >> 4) << 6);
            }
        }
        const uint16_t dh = f32_to_fp16(d), mh = f32_to_fp16(dm);
        memcpy(dst, &dh, 2); memcpy(dst + 2, &mh, 2);
        const float df = fp16_to_f32(dh), mf = fp16_to_f32(mh);
        for (int j = 0; j < 8; ++j) {
            uint8_t s, m; scale_min_k4(j, scb, s, m);
            const float dj = df * s, mj = mf * m;
            if (dj == 0.f) continue;   // codes stay as fitted (the sub-block decodes to -mj)
            for (int i = 0; i < 32; ++i) L[32 * j + i] = (uint8_t) std::max(0, std::min(NMAX, nint((x[32 * j + i] + mj) / dj)));
        }
        if (BITS == 4) {
            uint8_t * q = dst + 16;
            for (int c = 0; c < 4; ++c)
                for (int l = 0; l < 32; ++l) q[32 * c + l] = (uint8_t) (L[64 * c + l] | (L[64 * c + 32 + l] << 4));
        } else {   // Q5_K: qh[l] bit 2c / 2c + 1 = high bit of value l / l + 32 of chunk c; then the low nibbles as Q4_K
            uint8_t * qh = dst + 16, * q = dst + 48;
            memset(qh, 0, 32);
            for (int c = 0; c < 4; ++c)
                for (int l = 0; l < 32; ++l) {
                    const int a = L[64 * c + l], h = L[64 * c + 32 + l];
                    qh[l] |= (uint8_t) (((a >> 4) & 1) << (2 * c) | ((h >> 4) & 1) << (2 * c + 1));
                    q[32 * c + l] = (uint8_t) ((a & 15) | ((h & 15) << 4));
                }
        }
    }
}
inline void quant_q4_k_row(const float * x, const float * imp, uint8_t * dst, int K) { quant_qk_row<4>(x, imp, dst, K); }
inline void quant_q5_k_row(const float * x, const float * imp, uint8_t * dst, int K) { quant_qk_row<5>(x, imp, dst, K); }

// Per-32-element Hessian in the H32 domain for LDLQ-HQ3 compression (built once per expert from imatrix).
struct Hq3BlockH {
    float He[32][32];
    float Ur[32][32];   // upper-triangular Cholesky factor rows divided by diagonal (m > k)
    float inv_h0;
    float sw;           // sum of raw importance weights in this 32-element block
};
inline void hq3_build_hess(const float * db_in, Hq3BlockH & out) {
    double db[32], sum_raw = 0.0;
    for (int i = 0; i < 32; ++i) { db[i] = std::max((double) db_in[i], 1e-12); sum_raw += db[i]; }
    const double inv_mean = 32.0 / sum_raw;
    double wd[32];
    for (int i = 0; i < 32; ++i) wd[i] = db[i] * inv_mean;
    for (int h = 1; h < 32; h <<= 1)
        for (int i = 0; i < 32; i += 2 * h)
            for (int j = i; j < i + h; ++j) {
                const double u = wd[j], v = wd[j + h];
                wd[j] = u + v; wd[j + h] = u - v;
            }
    double Hd[32][32];
    for (int i = 0; i < 32; ++i) {
        for (int j = 0; j < 32; ++j) {
            const double val = wd[i ^ j] * (1.0 / 32.0);
            out.He[i][j] = (float) val;
            Hd[i][j] = val;
        }
        Hd[i][i] += 1e-3;
    }
    double L[32][32] = {};
    for (int i = 0; i < 32; ++i) {
        for (int j = 0; j < i; ++j) {
            double s = Hd[i][j];
            for (int p = 0; p < j; ++p) s -= L[i][p] * L[j][p];
            L[i][j] = s / L[j][j];
        }
        double s = Hd[i][i];
        for (int p = 0; p < i; ++p) s -= L[i][p] * L[i][p];
        L[i][i] = std::sqrt(std::max(s, 1e-12));
    }
    for (int k = 0; k < 32; ++k) {
        const double invd = 1.0 / L[k][k];
        for (int m = 0; m < 32; ++m) out.Ur[k][m] = m > k ? (float) (L[m][k] * invd) : 0.f;
    }
    out.inv_h0 = 1.0f;
    out.sw = (float) sum_raw;
}

// HQ3 with per-expert imatrix LDLQ error feedback in H32 domain + 1 coordinate-descent polish pass.
inline void quant_hq3_row_ldlq(const float * x, const float * imp, const Hq3BlockH * hb, uint8_t * dst, int K) {
    if (!imp || !hb) { quant_hq3_row(x, dst, K); return; }
    static constexpr float lf[8] = {-127.f, -79.f, -45.f, -14.f, 14.f, 45.f, 79.f, 127.f};
    auto pick = [](float v, float s) -> uint8_t {
        const float t0 = 29.5f * s, t1 = 62.0f * s, t2 = 103.0f * s;
        const float av = std::fabs(v);
        int mag = (av >= t0) + (av >= t1) + (av >= t2);
        return (uint8_t) (v < 0.f ? (3 - mag) : (4 + mag));
    };
    for (int sb = 0; sb < K / 256; ++sb, x += 256, imp += 256, hb += 8, dst += 104) {
        float u_all[256], sc[8], sw[8];
        uint8_t q[256];
        // Pass 1: LDLQ per sub-block + db-weighted optimal scale refit
        for (int j = 0; j < 8; ++j) {
            const float * wb = x + 32 * j;
            const float * db = imp + 32 * j;
            const Hq3BlockH & H = hb[j];
            float * u = u_all + 32 * j;
            memcpy(u, wb, 32 * sizeof(float));
            wht32_inplace(u);
            float ss = 0.f;
            for (int i = 0; i < 32; ++i) ss += u[i] * u[i];
            const float s = std::sqrt(ss * (1.0f / 32.0f) + 1e-24f) * (2.1519f / 127.0f);
            float e[32], qh[32];
            for (int k = 31; k >= 0; --k) {
                float corr = 0.f;
                for (int m = k + 1; m < 32; ++m) corr += H.Ur[k][m] * e[m];
                const uint8_t c = pick(u[k] - corr, s);
                qh[k] = lf[c];
                e[k] = s * qh[k] - u[k];
            }
            wht32_inplace(qh);
            float num = 0.f, den = 0.f;
            for (int i = 0; i < 32; ++i) {
                const float w = std::max(db[i], 1e-12f);
                num += wb[i] * qh[i] * w;
                den += qh[i] * qh[i] * w;
            }
            sc[j] = den > 0.f ? std::max(0.f, num / den) : 0.f;
            sw[j] = H.sw;
        }
        uint8_t Ls[8];
        const float d = q4k_detail::fit_pos(sc, sw, 8, 63, Ls);
        const uint16_t dh = f32_to_fp16(d);
        const float df = fp16_to_f32(dh);
        uint16_t sh = 0;
        uint32_t sl = 0;
        // Pass 2: LDLQ with quantized scales + 1 coordinate-descent polish pass
        for (int j = 0; j < 8; ++j) {
            const uint32_t ls = Ls[j];
            sl |= (ls & 0xfu) << (4 * j);
            sh |= (uint16_t) (((ls >> 4) & 3u) << (2 * j));
            const float sj = df * (float) ls;
            const float * u = u_all + 32 * j;
            const Hq3BlockH & H = hb[j];
            uint8_t * qj = q + 32 * j;
            float e[32];
            for (int k = 31; k >= 0; --k) {
                float corr = 0.f;
                for (int m = k + 1; m < 32; ++m) corr += H.Ur[k][m] * e[m];
                const uint8_t c = pick(u[k] - corr, sj);
                qj[k] = c;
                e[k] = sj * lf[c] - u[k];
            }
            for (int k = 0; k < 32; ++k) {
                float g = 0.f;
                for (int m = 0; m < 32; ++m) g += H.He[k][m] * e[m];
                const uint8_t c = pick((u[k] + e[k]) - g * H.inv_h0, sj);
                qj[k] = c;
                e[k] = sj * lf[c] - u[k];
            }
        }
        memcpy(dst, &dh, 2);
        memcpy(dst + 2, &sh, 2);
        memcpy(dst + 4, &sl, 4);
        for (int h = 0; h < 8; ++h) {
            const uint8_t * qh = q + 32 * h;
            uint32_t a = 0, bv = 0, c = 0;
            for (int j = 0; j < 4; ++j) {
                const uint32_t q0 = qh[0 + j], q1 = qh[4 + j], q2 = qh[8 + j], q3 = qh[12 + j];
                const uint32_t q4 = qh[16 + j], q5 = qh[20 + j], q6 = qh[24 + j], q7 = qh[28 + j];
                const int s = 8 * j;
                a |= (q0 | (q1 << 3) | ((q6 & 3u) << 6)) << s;
                bv |= (q2 | (q3 << 3) | ((q7 & 3u) << 6)) << s;
                c |= (q4 | (q5 << 3) | (((q6 >> 2) & 1u) << 6) | (((q7 >> 2) & 1u) << 7)) << s;
            }
            memcpy(dst + 8 + 12 * h, &a, 4);
            memcpy(dst + 12 + 12 * h, &bv, 4);
            memcpy(dst + 16 + 12 * h, &c, 4);
        }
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

inline bool deq_supported(uint32_t t) {
    return t == 0 || t == 1 || t == 2 || t == 30 || t == 8 || t == 11 || t == 12 || t == 13 || t == 14 || t == 20 || t == 23 ||
           t == 16 || t == 17 || t == 18 || t == 21 || t == 22 || t == 29;   // IQ2_XXS, IQ2_XS, IQ3_XXS, IQ3_S, IQ2_S, IQ1_M
}

}  // namespace hq
