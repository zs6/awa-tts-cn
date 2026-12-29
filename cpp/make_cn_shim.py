"""Create Chinese-fork wasm shim (based on upstream awa_wasm_shim.h) with extra std functions & zero JS imports."""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
src = os.path.join(HERE, "..", "..", "awa-tts", "src", "awa_wasm_shim.h")
s = open(src, encoding="utf-8").read()

# 1. drop JS import declarations (we implement them in C++)
old = """extern "C" {
double js_pow(double, double);
double js_round(double);
"""
new = """extern "C" {
"""
assert old in s
s = s.replace(old, new)

# 2. add string helpers after strcmp
old = """inline int strcmp(const char* a, const char* b) {
    while (*a && *a == *b) { a++; b++; }
    return (int)(unsigned char)*a - (int)(unsigned char)*b;
}
} // extern "C\""""
new = """inline int strcmp(const char* a, const char* b) {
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
} // extern "C\""""
assert old in s
s = s.replace(old, new)

# 3. std namespace additions & pure-C++ pow/llround/rint
old = """using ::size_t; using ::memset; using ::memcpy; using ::memcmp; using ::strcmp;"""
new = """using ::size_t; using ::memset; using ::memcpy; using ::memcmp; using ::strcmp;
using ::strlen; using ::strcpy; using ::strncpy; using ::strncmp;"""
assert old in s
s = s.replace(old, new)

old = """inline double pow(double a, double b) { return (a > 0.0) ? awa_math::exp_fast(b * awa_math::log_fast(a)) : js_pow(a, b); }"""
new = """inline double pow(double a, double b) {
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
inline float rint(float x) { return (float)rint((double)x); }"""
assert old in s
s = s.replace(old, new)

old = """inline long long llround(double x) { return (long long)js_round(x); }
inline long long llround(float x) { return (long long)js_round((double)x); }"""
new = """inline long long llround(double x) { return (long long)__builtin_floor(x + 0.5); }
inline long long llround(float x) { return (long long)__builtin_floor((double)x + 0.5); }"""
assert old in s
s = s.replace(old, new)


# 4. freestanding stubs for C++ static init hooks
s += """
extern "C" {
int atexit(void (*)(void)) { return 0; }
int __cxa_atexit(void (*)(void*), void*, void*) { return 0; }
void* __dso_handle = 0;
}
"""

out = os.path.join(HERE, "awa_wasm_shim.h")
open(out, "w", encoding="utf-8").write(s)
print("wrote", out, len(s), "bytes")
