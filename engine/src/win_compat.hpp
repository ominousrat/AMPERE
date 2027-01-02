// Cross-platform OS compatibility helpers (Linux POSIX + Windows Win32).
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#  include <sys/stat.h>
#  ifdef OUT
#    undef OUT
#  endif
#  ifdef IN
#    undef IN
#  endif
#  ifdef min
#    undef min
#  endif
#  ifdef max
#    undef max
#  endif
#else
#  include <fcntl.h>
#  include <sys/mman.h>
#  include <sys/stat.h>
#  include <unistd.h>
#endif

namespace ae_os {

struct FileMap {
    void * ptr = nullptr;
    size_t size = 0;
#ifdef _WIN32
    HANDLE hFile = INVALID_HANDLE_VALUE;
    HANDLE hMap = nullptr;
#endif
};

inline FileMap mmap_readonly(const std::string & path) {
    FileMap m;
#ifdef _WIN32
    HANDLE hf = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                            OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (hf == INVALID_HANDLE_VALUE) return m;
    LARGE_INTEGER sz;
    if (!GetFileSizeEx(hf, &sz) || sz.QuadPart <= 0) { CloseHandle(hf); return m; }
    HANDLE hm = CreateFileMappingA(hf, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!hm) { CloseHandle(hf); return m; }
    void * p = MapViewOfFile(hm, FILE_MAP_READ, 0, 0, 0);
    if (!p) { CloseHandle(hm); CloseHandle(hf); return m; }
    m.ptr = p;
    m.size = (size_t) sz.QuadPart;
    m.hFile = hf;
    m.hMap = hm;
#else
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return m;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) { ::close(fd); return m; }
    void * p = mmap(nullptr, (size_t) st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    ::close(fd);
    if (p == MAP_FAILED) return m;
    m.ptr = p;
    m.size = (size_t) st.st_size;
#endif
    return m;
}

inline void munmap_readonly(const FileMap & m) {
    if (!m.ptr) return;
#ifdef _WIN32
    UnmapViewOfFile(m.ptr);
    if (m.hMap) CloseHandle(m.hMap);
    if (m.hFile != INVALID_HANDLE_VALUE) CloseHandle(m.hFile);
#else
    munmap(m.ptr, m.size);
#endif
}

inline void madvise_random(void * ptr, size_t len) {
#ifdef _WIN32
    (void) ptr; (void) len;
#else
    madvise(ptr, len, MADV_RANDOM);
#endif
}

inline void madvise_willneed(void * ptr, size_t len) {
#ifdef _WIN32
    WIN32_MEMORY_RANGE_ENTRY range;
    range.VirtualAddress = ptr;
    range.NumberOfBytes = len;
    PrefetchVirtualMemory(GetCurrentProcess(), 1, &range, 0);
#else
    madvise(ptr, len, MADV_WILLNEED);
#endif
}

inline bool file_stat(const std::string & path, uint64_t & size_out, int64_t & mtime_out) {
#ifdef _WIN32
    struct _stat64 st;
    if (_stat64(path.c_str(), &st) != 0) return false;
    size_out = (uint64_t) st.st_size;
    mtime_out = (int64_t) st.st_mtime;
    return true;
#else
    struct stat st;
    if (stat(path.c_str(), &st) != 0) return false;
    size_out = (uint64_t) st.st_size;
    mtime_out = (int64_t) st.st_mtim.tv_sec;
    return true;
#endif
}

inline bool file_exists(const std::string & path) {
    uint64_t s; int64_t t;
    return file_stat(path, s, t);
}

inline void mkdir_p(const std::string & dir) {
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
}

inline bool replace_file(const std::string & src, const std::string & dst) {
#ifdef _WIN32
    return MoveFileExA(src.c_str(), dst.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0;
#else
    return rename(src.c_str(), dst.c_str()) == 0;
#endif
}

inline void remove_file(const std::string & path) {
#ifdef _WIN32
    DeleteFileA(path.c_str());
#else
    unlink(path.c_str());
#endif
}

inline std::string home_dir() {
    if (const char * h = getenv("HOME"); h && *h) return h;
#ifdef _WIN32
    if (const char * u = getenv("USERPROFILE"); u && *u) return u;
#endif
    return ".";
}

inline std::string cache_dir() {
    if (const char * c = getenv("AMPERE_CACHE"); c && *c) return c;
    if (const char * x = getenv("XDG_CACHE_HOME"); x && *x) return std::string(x) + "/ampere";
    return home_dir() + "/.cache/ampere";
}

inline std::string models_ampere_dir() {
    if (const char * d = getenv("AMPERE_QUANT_DIR"); d && *d) return d;
    return home_dir() + "/models-ampere";
}

inline std::string basename_of(const std::string & path) {
    const auto p = path.find_last_of("/\\");
    return p == std::string::npos ? path : path.substr(p + 1);
}

}  // namespace ae_os
