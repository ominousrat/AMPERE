// Minimal GGUF reader: mmaps every split file, parses the key/values and the tensor table.
// Only what the engine needs: scalars, arrays of scalars, strings (array of strings: count only).
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace gguf {

enum Type : uint32_t {  // ggml_type values used by the Qwen4 files
    F32 = 0, F16 = 1, Q4_0 = 2, Q4_1 = 3, Q5_0 = 6, Q5_1 = 7, Q8_0 = 8, Q8_1 = 9,
    Q2_K = 10, Q3_K = 11, Q4_K = 12, Q5_K = 13, Q6_K = 14, Q8_K = 15,
    IQ4_NL = 20, IQ4_XS = 23, BF16 = 30,
};

// bytes per block and elements per block
inline void type_size(uint32_t t, size_t & bs, size_t & be) {
    switch (t) {
        case F32:    bs = 4;   be = 1;   return;
        case F16:    bs = 2;   be = 1;   return;
        case BF16:   bs = 2;   be = 1;   return;
        case Q4_0:   bs = 18;  be = 32;  return;
        case Q4_1:   bs = 20;  be = 32;  return;
        case Q5_0:   bs = 22;  be = 32;  return;
        case Q5_1:   bs = 24;  be = 32;  return;
        case Q8_0:   bs = 34;  be = 32;  return;
        case Q8_1:   bs = 36;  be = 32;  return;
        case Q2_K:   bs = 84;  be = 256; return;
        case Q3_K:   bs = 110; be = 256; return;
        case Q4_K:   bs = 144; be = 256; return;
        case Q5_K:   bs = 176; be = 256; return;
        case Q6_K:   bs = 210; be = 256; return;
        case Q8_K:   bs = 292; be = 256; return;
        case 16:     bs = 66;  be = 256; return;   // IQ2_XXS
        case 17:     bs = 74;  be = 256; return;   // IQ2_XS
        case 18:     bs = 98;  be = 256; return;   // IQ3_XXS
        case 19:     bs = 50;  be = 256; return;   // IQ1_S
        case IQ4_NL: bs = 18;  be = 32;  return;
        case 21:     bs = 110; be = 256; return;   // IQ3_S
        case 22:     bs = 82;  be = 256; return;   // IQ2_S
        case IQ4_XS: bs = 136; be = 256; return;
        case 29:     bs = 56;  be = 256; return;   // IQ1_M
        case 123:    bs = 104; be = 256; return;   // HQ3 (engine-internal: Hadamard-32 + 3-bit Lloyd-Max)
        case 39:     bs = 17;  be = 32;  return;   // MXFP4
        default: throw std::runtime_error("unsupported ggml type " + std::to_string(t));
    }
}
inline size_t row_bytes(uint32_t t, int64_t n) { size_t bs, be; type_size(t, bs, be); return (size_t) n / be * bs; }

struct Value {
    uint32_t type = 0;               // gguf value type
    std::string s;
    double f = 0; int64_t i = 0;
    std::vector<int64_t> ai; std::vector<double> af; size_t n_arr = 0; uint32_t arr_type = 0;
};

struct Tensor {
    std::string name;
    uint32_t type;
    int64_t ne[4] = {1, 1, 1, 1};
    int n_dims = 0;
    const uint8_t * data = nullptr;  // into the mmap
    size_t nbytes = 0;
    int64_t nrows() const { return ne[1] * ne[2] * ne[3]; }
};

struct File {
    std::map<std::string, Value> kv;
    std::map<std::string, Tensor> tensors;
    std::vector<std::pair<void *, size_t>> maps;

    ~File() { for (auto & m : maps) munmap(m.first, m.second); }

    const Tensor * get(const std::string & n) const { auto it = tensors.find(n); return it == tensors.end() ? nullptr : &it->second; }
    const Tensor & need(const std::string & n) const {
        auto * t = get(n); if (!t) throw std::runtime_error("missing tensor " + n); return *t;
    }
    int64_t geti(const std::string & k, int64_t def = -1) const { auto it = kv.find(k); return it == kv.end() ? def : it->second.i; }
    double getf(const std::string & k, double def = 0) const { auto it = kv.find(k); return it == kv.end() ? def : it->second.f; }
    const Value * getv(const std::string & k) const { auto it = kv.find(k); return it == kv.end() ? nullptr : &it->second; }

    void open_split(const std::string & path) {
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("cannot open " + path);
        struct stat st; fstat(fd, &st);
        size_t sz = st.st_size;
        void * p = mmap(nullptr, sz, PROT_READ, MAP_SHARED, fd, 0);
        ::close(fd);
        if (p == MAP_FAILED) throw std::runtime_error("mmap failed " + path);
        maps.push_back({p, sz});
        const uint8_t * b = (const uint8_t *) p; size_t o = 0;
        auto rd = [&](void * dst, size_t n) { memcpy(dst, b + o, n); o += n; };
        auto u32 = [&]() { uint32_t v; rd(&v, 4); return v; };
        auto u64 = [&]() { uint64_t v; rd(&v, 8); return v; };
        auto str = [&]() { uint64_t n = u64(); std::string s((const char *) b + o, n); o += n; return s; };
        if (memcmp(b, "GGUF", 4) != 0) throw std::runtime_error("not a GGUF: " + path);
        o = 4; uint32_t ver = u32(); (void) ver;
        uint64_t nt = u64(), nk = u64();
        uint64_t alignment = 32;
        auto scalar = [&](uint32_t t, Value & v) {
            switch (t) {
                case 0: { uint8_t x; rd(&x, 1); v.i = x; v.f = x; break; }
                case 1: { int8_t x; rd(&x, 1); v.i = x; v.f = x; break; }
                case 2: { uint16_t x; rd(&x, 2); v.i = x; v.f = x; break; }
                case 3: { int16_t x; rd(&x, 2); v.i = x; v.f = x; break; }
                case 4: { uint32_t x; rd(&x, 4); v.i = x; v.f = x; break; }
                case 5: { int32_t x; rd(&x, 4); v.i = x; v.f = x; break; }
                case 6: { float x; rd(&x, 4); v.f = x; v.i = (int64_t) x; break; }
                case 7: { uint8_t x; rd(&x, 1); v.i = x; v.f = x; break; }
                case 8: v.s = str(); break;
                case 10: { uint64_t x; rd(&x, 8); v.i = (int64_t) x; v.f = (double) x; break; }
                case 11: { int64_t x; rd(&x, 8); v.i = x; v.f = (double) x; break; }
                case 12: { double x; rd(&x, 8); v.f = x; v.i = (int64_t) x; break; }
                default: throw std::runtime_error("bad gguf value type");
            }
        };
        for (uint64_t k = 0; k < nk; ++k) {
            std::string key = str(); Value v; v.type = u32();
            if (v.type == 9) {
                v.arr_type = u32(); v.n_arr = u64();
                for (size_t j = 0; j < v.n_arr; ++j) {
                    Value e; scalar(v.arr_type, e);
                    if (v.arr_type != 8) { v.ai.push_back(e.i); v.af.push_back(e.f); }
                }
            } else {
                scalar(v.type, v);
            }
            if (key == "general.alignment") alignment = v.i;
            kv[key] = std::move(v);
        }
        std::vector<std::pair<Tensor, uint64_t>> tl;
        for (uint64_t k = 0; k < nt; ++k) {
            Tensor t; t.name = str(); t.n_dims = u32();
            for (int d = 0; d < t.n_dims; ++d) t.ne[d] = (int64_t) u64();
            t.type = u32(); uint64_t off = u64();
            tl.push_back({t, off});
        }
        size_t data0 = (o + alignment - 1) / alignment * alignment;
        for (auto & [t, off] : tl) {
            t.data = b + data0 + off;
            t.nbytes = row_bytes(t.type, t.ne[0]) * t.nrows();
            if (data0 + off + t.nbytes > sz) throw std::runtime_error("tensor out of file: " + t.name);
            tensors[t.name] = t;
        }
    }

    // opens the -00001-of-0000N.gguf name and its siblings
    void open(const std::string & path) {
        open_split(path);
        int64_t n = geti("split.count", 1);
        auto pos = path.find("-00001-of-");
        for (int64_t i = 2; i <= n; ++i) {
            if (pos == std::string::npos) throw std::runtime_error("split file name not recognised: " + path);
            char buf[16]; snprintf(buf, sizeof buf, "-%05d-of-", (int) i);
            std::string p = path; p.replace(pos, 10, buf);
            open_split(p);
        }
    }
};

}  // namespace gguf
