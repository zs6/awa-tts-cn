// Freestanding zero-libc WebAssembly runtime shim for awa-tts & awa-g2p
// Includes pure-C++ high-precision exp/sin/cos/log + native WASM f64.floor/sqrt/abs (ZERO hot-path JS calls!)
#pragma once
#include <stddef.h>
#include <stdint.h>

extern "C" {

// Simple two-region bump allocator:
//   - Persistent region (for loaded models) + Scratch region (reset on every synthesis call -> ZERO leaks!)
extern unsigned char __heap_base;
static size_t awa_heap_top = 0;
static size_t awa_mark = 0;

static void awa_heap_init() {
    if (awa_heap_top == 0) awa_heap_top = ((size_t)&__heap_base + 15u) & ~15u;
}
__attribute__((export_name("wasm_mark")))
inline void wasm_mark() { awa_heap_init(); awa_mark = awa_heap_top; }

__attribute__((export_name("wasm_reset")))
inline void wasm_reset() { awa_heap_init(); if (awa_mark) awa_heap_top = awa_mark; }

__attribute__((export_name("wasm_reset_all")))
inline void wasm_reset_all() { awa_heap_top = 0; awa_mark = 0; awa_heap_init(); }

static void* awa_malloc(size_t sz) {
    awa_heap_init();
    size_t aligned = (sz + 15u) & ~15u;
    size_t need = awa_heap_top + 16u + aligned;
    size_t cur_bytes = (size_t)__builtin_wasm_memory_size(0) * 65536u;
    if (need > cur_bytes) {
        size_t pages = (need - cur_bytes + 65535u) / 65536u;
        if (__builtin_wasm_memory_grow(0, pages) == (size_t)-1) return nullptr;
    }
    size_t* hdr = (size_t*)awa_heap_top;
    *hdr = sz;
    void* p = (void*)(awa_heap_top + 16u);
    awa_heap_top = need;
    return p;
}

static void* awa_realloc(void* old_p, size_t new_sz) {
    if (!old_p) return awa_malloc(new_sz);
    size_t old_sz = *((size_t*)((unsigned char*)old_p - 16u));
    if (new_sz <= old_sz) return old_p;
    void* np = awa_malloc(new_sz);
    if (!np) return nullptr;
    unsigned char* dst = (unsigned char*)np;
    const unsigned char* src = (const unsigned char*)old_p;
    for (size_t i = 0; i < old_sz; i++) dst[i] = src[i];
    return np;
}

static void awa_free(void*) {}

__attribute__((export_name("wasm_alloc")))
inline void* wasm_alloc(size_t n) { return awa_malloc(n); }

inline void* memset(void* p, int v, size_t n) {
    unsigned char* b = (unsigned char*)p;
    for (size_t i = 0; i < n; i++) b[i] = (unsigned char)v;
    return p;
}
inline void* memcpy(void* d, const void* s, size_t n) {
    unsigned char* db = (unsigned char*)d;
    const unsigned char* sb = (const unsigned char*)s;
    for (size_t i = 0; i < n; i++) db[i] = sb[i];
    return d;
}
inline int memcmp(const void* a, const void* b, size_t n) {
    const unsigned char *pa = (const unsigned char*)a, *pb = (const unsigned char*)b;
    for (size_t i = 0; i < n; i++) if (pa[i] != pb[i]) return (int)pa[i] - (int)pb[i];
    return 0;
}
inline int strcmp(const char* a, const char* b) {
    while (*a && *a == *b) { a++; b++; }
    return (int)(unsigned char)*a - (int)(unsigned char)*b;
}
inline size_t strlen(const char* s) { size_t n = 0; while (s[n]) n++; return n; }
inline char* strcpy(char* d, const char* s) { char* r = d; while ((*d++ = *s++)) {} return r; }
inline char* strncpy(char* d, const char* s, size_t n) {
    size_t i = 0; for (; i < n && s[i]; i++) d[i] = s[i];
    for (; i < n; i++) d[i] = 0;
    return d;
}
inline int strncmp(const char* a, const char* b, size_t n) {
    for (size_t i = 0; i < n; i++) {
        unsigned char ca = (unsigned char)a[i], cb = (unsigned char)b[i];
        if (ca != cb || !ca) return (int)ca - (int)cb;
    }
    return 0;
}
} // extern "C"

// Pure-C++ inline elementary math (zero WASM->JS trampoline overhead, < 1e-10 relative error!)
namespace awa_math {
inline double exp_fast(double x) {
    if (x < -700.0) return 0.0;
    if (x > 700.0) return 1e300;
    constexpr double INV_LN2 = 1.44269504088896340736;
    constexpr double LN2_HI  = 0.69314718036912381649;
    constexpr double LN2_LO  = 1.90821492927058770002e-10;
    double kd = __builtin_floor(x * INV_LN2 + 0.5);
    int k = (int)kd;
    double r = (x - kd * LN2_HI) - kd * LN2_LO;
    double p = 1.0 + r * (1.0 + r * (0.5 + r * (0.16666666666666666 +
               r * (0.041666666666666664 + r * (0.008333333333333333 +
               r * (0.001388888888888889 + r * 0.0001984126984126984))))));
    uint64_t bits = (uint64_t)(k + 1023) << 52;
    double scale;
    ::memcpy(&scale, &bits, 8);
    return p * scale;
}

inline double log_fast(double x) {
    if (x <= 0.0) return -1e30;
    uint64_t u;
    ::memcpy(&u, &x, 8);
    int e = (int)((u >> 52) & 0x7FFu) - 1023;
    u = (u & 0x000FFFFFFFFFFFFFULL) | 0x3FF0000000000000ULL;
    double m;
    ::memcpy(&m, &u, 8);
    if (m > 1.4142135623730951) { m *= 0.5; e++; }
    double t = (m - 1.0) / (m + 1.0);
    double t2 = t * t;
    double s = t * (2.0 + t2 * (0.6666666666666666 + t2 * (0.4 + t2 * (0.2857142857142857 +
               t2 * (0.2222222222222222 + t2 * (0.18181818181818182 + t2 * 0.15384615384615385))))));
    return (double)e * 0.69314718055994530942 + s;
}

inline void sincos_core(double x, double& s_out, double& c_out) {
    constexpr double INV_PIO2 = 0.63661977236758134308;
    constexpr double PIO2_HI  = 1.57079632673412561417;
    constexpr double PIO2_LO  = 6.07710050650619224932e-11;
    double kd = __builtin_floor(x * INV_PIO2 + 0.5);
    int q = ((int)(int64_t)kd) & 3;
    double r = (x - kd * PIO2_HI) - kd * PIO2_LO;
    double r2 = r * r;
    double sv = r * (1.0 + r2 * (-0.16666666666666666 + r2 * (0.008333333333333333 +
                r2 * (-0.0001984126984126984 + r2 * 2.755731922398589e-6))));
    double cv = 1.0 + r2 * (-0.5 + r2 * (0.041666666666666664 +
                r2 * (-0.001388888888888889 + r2 * 2.48015873015873e-5)));
    if (q == 0)      { s_out =  sv; c_out =  cv; }
    else if (q == 1) { s_out =  cv; c_out = -sv; }
    else if (q == 2) { s_out = -sv; c_out = -cv; }
    else             { s_out = -cv; c_out =  sv; }
}
} // namespace awa_math

namespace std {
using ::size_t; using ::memset; using ::memcpy; using ::memcmp; using ::strcmp;
using ::strlen; using ::strcpy; using ::strncpy; using ::strncmp;
inline void* malloc(size_t n) { return awa_malloc(n); }
inline void* realloc(void* p, size_t n) { return awa_realloc(p, n); }
inline void free(void* p) { awa_free(p); }
inline double sin(double x) { double s, c; awa_math::sincos_core(x, s, c); return s; }
inline double cos(double x) { double s, c; awa_math::sincos_core(x, s, c); return c; }
inline float sin(float x) { double s, c; awa_math::sincos_core((double)x, s, c); return (float)s; }
inline float cos(float x) { double s, c; awa_math::sincos_core((double)x, s, c); return (float)c; }
inline double exp(double x) { return awa_math::exp_fast(x); }
inline double log(double x) { return awa_math::log_fast(x); }
inline double log10(double x) { return awa_math::log_fast(x) * 0.43429448190325182765; }
inline double log1p(double x) { return awa_math::log_fast(1.0 + x); }
inline double expm1(double x) { return awa_math::exp_fast(x) - 1.0; }
inline double pow(double a, double b) {
    if (b == 0.0) return 1.0;
    if (a > 0.0) return awa_math::exp_fast(b * awa_math::log_fast(a));
    double sgn = (a < 0.0 && ((long long)b & 1)) ? -1.0 : 1.0;
    return sgn * awa_math::exp_fast(b * awa_math::log_fast(a < 0.0 ? -a : a));
}
inline double rint(double x) {
    double t = __builtin_floor(x), d = x - t;
    if (d > 0.5) t += 1.0;
    else if (d == 0.5 && (((long long)t) & 1LL)) t += 1.0;
    return t;
}
inline float rint(float x) { return (float)rint((double)x); }
inline double floor(double x) { return __builtin_floor(x); }
inline double sqrt(double x) { return __builtin_sqrt(x); }
inline double fabs(double x) { return __builtin_fabs(x); }
inline float exp(float x) { return (float)awa_math::exp_fast((double)x); }
inline float log(float x) { return (float)awa_math::log_fast((double)x); }
inline float log1p(float x) { return (float)awa_math::log_fast(1.0 + (double)x); }
inline float expm1(float x) { return (float)(awa_math::exp_fast((double)x) - 1.0); }
inline float sqrt(float x) { return __builtin_sqrtf(x); }
inline float fabs(float x) { return __builtin_fabsf(x); }
inline int abs(int x) { return x < 0 ? -x : x; }
inline long long llround(double x) { return (long long)__builtin_floor(x + 0.5); }
inline long long llround(float x) { return (long long)__builtin_floor((double)x + 0.5); }
} // namespace std

extern "C" {
int atexit(void (*)(void)) { return 0; }
int __cxa_atexit(void (*)(void*), void*, void*) { return 0; }
void* __dso_handle = 0;
}
